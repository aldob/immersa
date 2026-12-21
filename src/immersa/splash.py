# splash.py
# Immersa's icon floating in the middle of the screen while Immersa starts. It is shown by a small process of its own
# (python splash.py), started by the immersa and immersa-app commands (__main__.py) before napari is imported:
# napari's import is most of the wait, and the main process is busy then (and, on the first start, compiling the numba
# functions), so a window of its own couldn't be drawn. The splash process imports only Qt, so it shows within a
# fraction of a second, and stays responsive (it pulses gently) however long the start takes. It quits when its pipe
# from the main process closes: main() closes it once Immersa's window is ready, and the operating system closes it if
# the main process ends for any reason. It also quits after SPLASH_LIMIT seconds; a click hides it.
#   Splash window:  the icon, frameless, with no background, always on top   -> centred on the screen under the mouse
#
# OVERALL FLOW
#   immersa command                         --> start() --[pipe]--> python splash.py --> _show_splash: the splash window
#   window ready (main), or the start fails --> close(process) --> pipe closed --> the splash quits
#
# CONTENTS
#    1. MAIN PROCESS             starting and closing the splash process
#    2. SPLASH PROCESS           the splash window, until the pipe closes
#
# Conventions:
#   - nothing here imports napari or the rest of Immersa; Qt is imported only in the splash process (in _show_splash)
#   - the splash is never needed: if it can't be started or shown, Immersa starts as it would without it

import os
import subprocess
import sys
import threading
import time

SPLASH_FILE = os.path.abspath(__file__)  # this file: the splash process runs it by its path
SPLASH_IMAGE = os.path.join(os.path.dirname(SPLASH_FILE), "splash.png")  # the icon, 512 x 512 px
SPLASH_SIZE = 200  # the icon's width and height on screen (logical pixels: sharp on high-DPI screens)
SPLASH_LIMIT = 300  # seconds after which the splash quits on its own, whatever happens


########################################################################################################################
###                                                                                                                  ###
###   1. MAIN PROCESS                                                                                                ###
###                                                                                                                  ###
########################################################################################################################
# start() runs this file (by its path, so the splash process needs only Qt, not however immersa would be imported) with
# the same Python, its standard input a pipe from this process and its output thrown away (it never writes to
# Immersa's console or log); on Windows with no console window of its own.
# close() closes the pipe, which the splash process takes as its cue to quit, and a background thread then waits for
# it to end (so it is never left as a finished process nobody collected).
#
# FLOW (in call order; called by __main__.py's run)
#   start()          => the splash process (None if it couldn't be started)
#   ... napari imported, numba warmed up, Immersa's window made (immersa.py's main) ...
#   close(process)   => pipe closed: the splash quits (called again by run once main returns or fails: no harm)

def start(limit=None):  # starts the splash process -> its Popen, or None if it couldn't be started
    """
    limit: seconds after which it quits on its own (None: SPLASH_LIMIT). Never raises: a splash that can't be started
    is simply not shown.
    """
    command = [sys.executable, SPLASH_FILE] + ([str(limit)] if limit is not None else [])
    try:
        return subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    except (OSError, ValueError):  # e.g. no Python executable to run (sys.executable empty)
        return None

def close(process):  # closes the splash process's pipe, so it quits; nothing for None or a pipe already closed
    if process is None or process.stdin is None or process.stdin.closed:
        return
    try:
        process.stdin.close()
    except OSError:  # it has already gone
        pass
    threading.Thread(target=process.wait, daemon=True).start()  # collects it once it has quit


########################################################################################################################
###                                                                                                                  ###
###   2. SPLASH PROCESS                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# The splash process (this file run as python splash.py [limit]) shows the icon in a label made a splash screen window
# (not a QSplashScreen, whose show() can wait up to a second for the window to appear): frameless, its background
# transparent, so only the icon floats on the screen, centred on the screen under the mouse (the one Immersa was
# started from), always on top, its opacity pulsing gently so it is seen to be working. A thread reads its standard
# input until the pipe closes (or can't be read: then the splash quits at once rather than risk staying); the window's
# timer checks for that every 100 ms and quits.
#
# FLOW (in call order)
#   _show_splash(limit)
#     1. in a thread of its own: _wait_for_close(closed)     => closed set once the pipe closes
#     2. the splash window: the icon at SPLASH_SIZE (no splash.png: returns, no splash), centred, shown, its opacity
#        pulsing
#     3. every 100 ms: closed set, or limit seconds passed   => quits

def _show_splash(limit):  # the splash window, until the pipe closes or limit seconds pass (a click hides it)
    started = time.monotonic()
    closed = threading.Event()
    threading.Thread(target=_wait_for_close, args=(closed,), daemon=True).start()
    from qtpy.QtCore import QEasingCurve, QPropertyAnimation, Qt, QTimer
    from qtpy.QtGui import QCursor, QPixmap
    from qtpy.QtWidgets import QApplication, QLabel
    app = QApplication(sys.argv[:1])
    screen = QApplication.screenAt(QCursor.pos()) or app.primaryScreen()
    ratio = screen.devicePixelRatio()
    pixmap = QPixmap(SPLASH_IMAGE)
    if pixmap.isNull():  # the image is missing: no splash
        return
    pixmap = pixmap.scaled(round(SPLASH_SIZE * ratio), round(SPLASH_SIZE * ratio), Qt.AspectRatioMode.KeepAspectRatio,
                           Qt.TransformationMode.SmoothTransformation)
    pixmap.setDevicePixelRatio(ratio)
    splash = QLabel()
    splash.setPixmap(pixmap)
    splash.setWindowFlags(Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint |
                          Qt.WindowType.WindowStaysOnTopHint)  # no frame, no taskbar button, above other windows
    splash.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)  # only the icon: its transparent parts see through
    splash.mousePressEvent = lambda event: splash.hide()  # a click hides it (the process waits for its pipe as before)
    centre = screen.availableGeometry().center()
    splash.move(centre.x() - SPLASH_SIZE // 2, centre.y() - SPLASH_SIZE // 2)
    splash.show()
    pulse = QPropertyAnimation(splash, b"windowOpacity")  # 1 -> 0.7 -> 1 every 1.6 s: it is seen to be working
    pulse.setDuration(1600)
    pulse.setKeyValues([(0.0, 1.0), (0.5, 0.7), (1.0, 1.0)])
    pulse.setEasingCurve(QEasingCurve.Type.InOutSine)
    pulse.setLoopCount(-1)
    pulse.start()
    timer = QTimer()
    timer.timeout.connect(lambda: (closed.is_set() or time.monotonic() - started > limit) and app.quit())
    timer.start(100)
    app.exec()

def _wait_for_close(closed):  # reads standard input until the pipe closes (or can't be read), then sets closed
    """
    Reads the file descriptor itself, not sys.stdin's buffered reader: a thread still waiting in that when the process
    quits (e.g. after its limit) would hold its lock and stop Python shutting down cleanly.
    """
    try:
        fd = sys.stdin.fileno()
        while os.read(fd, 1024):  # b'' at the end: the pipe closed (or the main process ended)
            pass
    except (AttributeError, OSError, ValueError):  # no standard input (None) or not readable: quit rather than stay
        pass
    closed.set()


if __name__ == "__main__":  # python splash.py [limit]: the splash process (started by start())
    try:
        _show_splash(float(sys.argv[1]) if len(sys.argv) > 1 else SPLASH_LIMIT)
    except Exception:  # never a reason to bother anyone: the splash just isn't shown
        sys.exit(1)
