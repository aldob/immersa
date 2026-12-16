# The immersa command, and python -m immersa: immersa [images ...]. Reads the command line before napari is loaded, so
# --help and --version answer at once (and without a display), then shows the splash (splash.py: Immersa's icon in the
# middle of the screen, from a process of its own, until Immersa's window is ready) and starts the app: immersa.py's
# main.
# immersa-app is the same app with no console window (a Windows GUI program, as the installer's shortcuts start it):
# whatever it prints goes to a log file, and if it fails to start, a message box says so and where the log is.
import os
import sys
import argparse
import traceback
from datetime import datetime
from importlib.metadata import version, PackageNotFoundError

def _version():  # the installed immersa's version; 'not installed' when the package is used from its folder
    try:
        return version("immersa")
    except PackageNotFoundError:
        return "not installed"

def run(argv=None):  # the immersa command; argv: its arguments (None: the command line's)
    """
    The splash is closed by main once Immersa's window is ready, and again here once main returns or fails (so it is
    gone before run_app's message box): closing it twice does no harm.
    """
    parser = argparse.ArgumentParser(prog="immersa", description="Immersa: finds nuclei and DNA damage foci in 3D "
                                     "confocal images in napari")
    parser.add_argument("images", nargs="*", help="image files to open at start-up")
    parser.add_argument("--version", action="version", version=f"immersa {_version()}")
    args = parser.parse_args(argv)
    from immersa import splash  # no napari or Qt: quick
    process = splash.start()  # the icon on screen while napari loads
    try:
        from immersa.immersa import main  # loads napari and makes the panels
        main(args.images, on_ready=lambda: splash.close(process))
    finally:
        splash.close(process)

def log_path():  # the immersa-app log: %LOCALAPPDATA%\Immersa\immersa.log on Windows, ~/.immersa/immersa.log else
    folder = (os.path.join(os.environ["LOCALAPPDATA"], "Immersa") if os.environ.get("LOCALAPPDATA")
              else os.path.join(os.path.expanduser("~"), ".immersa"))
    return os.path.join(folder, "immersa.log")

def run_app():  # the immersa-app command: run() with no console; output to the log, a message box if it fails
    """
    A GUI program has no console (sys.stdout and sys.stderr are None), so they are pointed at the log, written fresh
    at each start. An error that stops the app starting is written there too, and shown in a message box (on
    Windows; elsewhere it is only logged).
    """
    log = None
    if sys.stdout is None or sys.stderr is None:
        path = log_path()
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            log = open(path, "w", encoding="utf-8", buffering=1)  # line buffered: a crash still leaves the lines
            log.write(f"Immersa {_version()} started {datetime.now():%Y-%m-%d %H:%M:%S}\n")
            sys.stdout = sys.stdout or log
            sys.stderr = sys.stderr or log
        except OSError:  # no log: output is dropped, as a GUI program's is
            log = None
    try:
        run()
    except Exception:
        traceback.print_exc()
        _message_box("Immersa couldn't start", "Immersa couldn't start:\n\n" + traceback.format_exc(limit=3)
                     + (f"\nThe full message is in {log_path()}" if log else ""))
        raise SystemExit(1)

def _message_box(title, text):  # an error message box on Windows (ctypes: no Qt needed); elsewhere nothing
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x10)  # 0x10: the error icon

if __name__ == "__main__":
    run()
