# The immersa command, and python -m immersa: immersa [images ...]. Reads the command line before napari is loaded, so
# --help and --version answer at once (and without a display), then starts the app: immersa.py's main.
import argparse
from importlib.metadata import version, PackageNotFoundError

def _version():  # the installed immersa's version; 'not installed' when the package is used from its folder
    try:
        return version("immersa")
    except PackageNotFoundError:
        return "not installed"

def run(argv=None):  # the immersa command; argv: its arguments (None: the command line's)
    parser = argparse.ArgumentParser(prog="immersa", description="Immersa: finds nuclei and DNA damage foci in 3D "
                                     "confocal images in napari")
    parser.add_argument("images", nargs="*", help="image files to open at start-up")
    parser.add_argument("--version", action="version", version=f"immersa {_version()}")
    args = parser.parse_args(argv)
    from immersa.immersa import main  # loads napari and makes the panels
    main(args.images)

if __name__ == "__main__":
    run()
