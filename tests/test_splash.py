# Tests of the splash (splash.py): its process shows and keeps going until its pipe closes, the main process ends or
# its limit passes, and a splash that can't be started is skipped. They need a screen, as the GUI tests do.
import os
import subprocess
import sys
import time

import pytest

from immersa import splash

pytestmark = pytest.mark.gui
psutil = pytest.importorskip("psutil")  # comes with napari


def test_quits_when_pipe_closes():  # shown until close(): then it quits at once, cleanly
    process = splash.start()
    assert process is not None
    time.sleep(2)  # long enough to have shown the window
    assert process.poll() is None, "the splash process ended by itself"
    splash.close(process)
    splash.close(process)  # closing twice does no harm
    assert process.wait(10) == 0


def test_quits_after_limit():  # it quits on its own after its limit
    started = time.monotonic()
    process = splash.start(limit=1)
    assert process.wait(30) == 0 and time.monotonic() - started >= 1


def test_quits_when_main_process_ends():  # the main process ends without closing it: the pipe closes, so it quits
    code = ("import os, sys; sys.path.insert(0, sys.argv[1]); from immersa import splash; p = splash.start(); "
            "print(p.pid, flush=True); import time; time.sleep(1.5); os._exit(0)")
    source = os.path.dirname(os.path.dirname(splash.__file__))  # the folder holding the immersa package
    helper = subprocess.run([sys.executable, "-c", code, source], capture_output=True, text=True, timeout=60)
    pid = int(helper.stdout.split()[0])
    try:
        psutil.Process(pid).wait(15)
    except psutil.NoSuchProcess:  # already gone
        pass
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE


def test_start_failure_skipped(monkeypatch):  # a splash that can't be started: None, and closing None does nothing
    def refuse(*args, **kwargs):  # stands in for subprocess.Popen: can't start anything
        raise OSError("no Python to run")
    monkeypatch.setattr(splash.subprocess, "Popen", refuse)
    assert splash.start() is None
    splash.close(None)


@pytest.mark.parametrize("fails", [False, True])
def test_command_closes_splash(monkeypatch, fails):  # the immersa command: splash shown, closed by main or on failure
    import types
    from immersa import __main__ as command
    started, calls = [], []
    real_start = splash.start
    monkeypatch.setattr(splash, "start", lambda: started.append(real_start()) or started[0])

    def main(images, on_ready=None):  # stands in for immersa.py's main (no napari)
        assert started[0].poll() is None  # the splash is up while Immersa starts
        calls.append(images)
        if fails:
            raise RuntimeError("couldn't start")
        on_ready()
    monkeypatch.setitem(sys.modules, "immersa.immersa", types.SimpleNamespace(main=main))
    if fails:
        with pytest.raises(RuntimeError):
            command.run(["a.tif"])
    else:
        command.run(["a.tif"])
    assert calls == [["a.tif"]] and started[0].wait(10) == 0
