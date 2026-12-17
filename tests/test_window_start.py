# Tests of how Immersa's window starts: napari maximises the window if it was maximised when it last closed, and
# nothing may resize it after that (on Windows such a resize leaves it flagged maximised but small, in the screen's
# top-left corner: immersa.py's RUN group). Each test starts Immersa in a child process with napari settings of its
# own (NAPARI_CONFIG in a temporary folder), so the settings saved by the user or by other tests don't count, and
# records the main window's events from the start. The numba warm-up is skipped: it has nothing to do with the window.
import json
import os
import subprocess
import sys
import textwrap

import pytest

pytestmark = pytest.mark.gui

CHILD = textwrap.dedent(r'''
    import json, sys
    from napari.settings import get_settings
    mode = sys.argv[1]  # 'start': report the start; 'hide_dock': hide the Immersa dock, then close (napari saves)
    settings = get_settings().application  # saved maximised, with a restored size shorter than the window's minimum
    settings.first_time, settings.save_window_geometry, settings.window_maximized = False, True, True
    settings.window_size, settings.window_position = (900, 500), (100, 100)
    settings.save_window_state = len(sys.argv) > 2
    from napari._qt.qt_event_loop import get_qapp
    from qtpy.QtCore import QEvent, QObject, QTimer, Qt
    from qtpy.QtWidgets import QDockWidget
    app = get_qapp()
    found = {"resized_while_maximised": [], "docks_at_show": None, "icon_sizes_at_show": None}

    class Watch(QObject):  # records the main window's first show, and any resize Qt makes while it is maximised
        def eventFilter(self, watched, event):  # never stops an event
            if watched.__class__.__name__ != "_QtMainWindow":
                return False
            if event.type() == QEvent.Type.Show and found["docks_at_show"] is None:
                found["docks_at_show"] = [dock.windowTitle() for dock in watched.findChildren(QDockWidget)]
                found["icon_sizes_at_show"] = sorted({size.width() for size in watched.windowIcon().availableSizes()})
            handle = watched.windowHandle()
            if (event.type() == QEvent.Type.Resize and not event.spontaneous() and handle is not None
                    and handle.windowStates() & Qt.WindowState.WindowMaximized):
                found["resized_while_maximised"].append([event.oldSize().height(), event.size().height()])
            return False

    watch = Watch()
    app.installEventFilter(watch)
    from immersa import immersa
    immersa.warm_up_numba = lambda: None

    def run():  # in place of napari.run: a second of the event loop, then the report (or the dock hidden and closed)
        def report():  # the dock's state and what was recorded, printed for the test; then the loop quits
            window = immersa.viewer.window._qt_window
            dock = [d for d in window.findChildren(QDockWidget) if d.windowTitle() == "Immersa"][0]
            found["dock"] = {"visible": dock.isVisible(), "floating": dock.isFloating(), "width": dock.width(),
                             "right": window.dockWidgetArea(dock) == Qt.DockWidgetArea.RightDockWidgetArea}
            if mode == "hide_dock":
                dock.setVisible(False)
                window.close()  # napari saves the window's state as it closes
                get_settings().save()
            print("RESULT " + json.dumps(found), flush=True)
            app.quit()
        QTimer.singleShot(1000, report)
        app.exec()

    immersa.napari.run = run
    immersa.main()
''')


def start(config, mode="start", save_window_state=False):  # Immersa started in a child process -> (found, output)
    env = dict(os.environ, NAPARI_CONFIG=str(config))
    command = [sys.executable, "-c", CHILD, mode] + (["state"] if save_window_state else [])
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=300)
    lines = [line for line in result.stdout.splitlines() if line.startswith("RESULT ")]
    assert lines, result.stdout + result.stderr
    return json.loads(lines[-1][len("RESULT "):]), result.stdout


def test_window_shown_finished(tmp_path):  # no resize of the maximised window; dock and icon there at the first show
    found, output = start(tmp_path / "settings.yaml")
    # v0.2.6 gave [[523, 610]]: the warm-up labels layer's controls raised the minimum height after napari maximised it
    assert found["resized_while_maximised"] == []
    assert "Immersa" in found["docks_at_show"]
    assert max(found["icon_sizes_at_show"]) == 256  # Immersa's icon (napari's logo goes up to 128 px)
    assert found["dock"] == dict(found["dock"], visible=True, floating=False, right=True)
    assert "Immersa window: maximised" in output  # log_window's line, for the log


def test_saved_window_state_keeps_dock(tmp_path):  # napari's Save window state on: the Immersa dock still starts shown
    config = tmp_path / "settings.yaml"
    start(config, "hide_dock", save_window_state=True)  # the dock hidden when napari saved the window's state
    found, _ = start(config, save_window_state=True)
    assert found["dock"] == dict(found["dock"], visible=True, floating=False, right=True)
    assert found["resized_while_maximised"] == []
