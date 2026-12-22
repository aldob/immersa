# Shared test set-up: synthetic test images, written once per test session to a temporary folder.
#   make_image(seed)     one synthetic (channel, z, y, x) uint16 image: channel 0 nuclei, channel 1 foci inside them
#   image_folders        the session's image folders: 'imgs' (img_00.tif ...), 'samples' (ctrl_1.tif, drug A_1.tif ...)
#   harmony_archive      a synthetic Harmony 5.x archive (harmony_archive.py) and the field stacks written into it
#   harmony_archive_53   the same plates laid out as Harmony 5.3 exports them, and their stacks
import atexit
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

NO_SCREEN = None  # why the GUI tests can't run here (None: they can)


def _start_virtual_screen():  # Linux with no screen: a virtual one (Xvfb) for the GUI tests, closed when tests end
    """
    napari draws images with OpenGL, which Qt's offscreen mode doesn't have, so the GUI tests need a real (if virtual)
    X screen. Xvfb picks a free display number and writes it to the pipe given (-displayfd).
    """
    global NO_SCREEN
    if not shutil.which("Xvfb"):
        NO_SCREEN = "no screen: install Xvfb (e.g. apt install xvfb), or run on a computer with a screen"
        return
    read_end, write_end = os.pipe()
    xvfb = subprocess.Popen(["Xvfb", "-displayfd", str(write_end), "-screen", "0", "1920x1080x24", "-nolisten", "tcp"],
                            pass_fds=(write_end,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.close(write_end)
    with os.fdopen(read_end) as pipe:
        number = pipe.readline().strip()
    if not number:
        NO_SCREEN = "no screen: Xvfb didn't start"
        return
    os.environ["DISPLAY"] = f":{number}"
    atexit.register(xvfb.terminate)


if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
    _start_virtual_screen()  # before Qt starts: Qt reads DISPLAY once


def pytest_collection_modifyitems(config, items):  # the GUI tests skipped where there is no screen
    if NO_SCREEN:
        for item in items:
            if "gui" in item.keywords:
                item.add_marker(pytest.mark.skip(reason=NO_SCREEN))

SHAPE = (10, 1024, 1024)  # z, y, x: a 1024 x 1024 crop of a typical 2160 x 2160 stack
N_NUCLEI = 24
N_IMAGES = 6  # in 'imgs'
SAMPLES = ("ctrl_1", "ctrl_2", "drug A_1", "drug A_2")  # in 'samples': two samples of two images


def make_image(seed, shape=SHAPE, n_nuclei=N_NUCLEI):  # synthetic (2, z, y, x) uint16 image, the same for each seed
    """
    Channel 0: round nuclei (radius 45-65 pixels, brightness 700-1500 above a background of 100, dimmer towards the
    top and bottom slices). Channel 1: 5-40 Gaussian foci in each nucleus (peak 400-3000) on a raised nuclear
    background. Both with noise. Sizes and brightness suit the default Find nuclei and Find foci settings.
    """
    rng = np.random.default_rng(seed)
    z_len, y_len, x_len = shape
    nuclei = np.zeros((y_len, x_len), np.float32)
    foci = np.zeros(shape, np.float32)
    yy, xx = np.mgrid[-70:71, -70:71]
    zz2, yy2, xx2 = np.mgrid[-4:5, -6:7, -6:7]
    centres = []
    while len(centres) < n_nuclei:
        cy, cx = rng.integers(0, y_len), rng.integers(0, x_len)
        if all((cy - a) ** 2 + (cx - b) ** 2 > 130 ** 2 for a, b in centres):
            centres.append((cy, cx))
    for cy, cx in centres:
        r = rng.uniform(45, 65)
        disc = (yy ** 2 + xx ** 2 <= r * r).astype(np.float32) * rng.uniform(700, 1500)
        y0, x0 = cy - 70, cx - 70
        ys, xs = slice(max(y0, 0), min(y0 + 141, y_len)), slice(max(x0, 0), min(x0 + 141, x_len))
        nuclei[ys, xs] = np.maximum(nuclei[ys, xs], disc[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0])
        for _ in range(rng.integers(5, 40)):
            a, d = rng.uniform(0, 2 * np.pi), rng.uniform(0, r - 8)
            fy, fx, fz = int(cy + d * np.sin(a)), int(cx + d * np.cos(a)), rng.integers(2, z_len - 2)
            s = rng.uniform(1.2, 2.5)
            blob = rng.uniform(400, 3000) * np.exp(-(yy2 ** 2 + xx2 ** 2) / (2 * s * s)
                                                   - zz2 ** 2 / (2 * (s * 1.5) ** 2))
            if 6 <= fy < y_len - 7 and 6 <= fx < x_len - 7:
                z0, z1 = max(fz - 4, 0), min(fz + 5, z_len)
                foci[z0:z1, fy - 6:fy + 7, fx - 6:fx + 7] += blob[z0 - (fz - 4):z1 - (fz - 4)]
    profile = np.interp(np.arange(z_len), [0, (z_len - 1) / 2, z_len - 1], [0.5, 1, 0.5]).astype(np.float32)
    inside = nuclei > 0
    image = np.empty((2,) + shape, np.uint16)
    for z in range(z_len):
        image[0, z] = np.clip(100 + nuclei * profile[z] + rng.normal(0, 30, (y_len, x_len)), 0, 65535)
        image[1, z] = np.clip(100 + inside * 250 * profile[z] + foci[z] + rng.normal(0, 40, (y_len, x_len)), 0, 65535)
    return image


@pytest.fixture(scope="session")
def image_folders(tmp_path_factory):  # {'imgs': folder of img_00.tif ..., 'samples': folder of ctrl_1.tif ...}
    import tifffile
    root = tmp_path_factory.mktemp("images")
    folders = {"imgs": root / "imgs", "samples": root / "samples"}
    for folder in folders.values():
        folder.mkdir()
    for i in range(N_IMAGES):
        tifffile.imwrite(folders["imgs"] / f"img_{i:02d}.tif", make_image(i))
    for i, name in enumerate(SAMPLES):
        tifffile.imwrite(folders["samples"] / f"{name}.tif", make_image(100 + i))
    return {key: str(folder) for key, folder in folders.items()}


@pytest.fixture(scope="session")
def harmony_archive(tmp_path_factory):  # (archive folder, {(GUID, well, field, timepoint): (2, z, y, x) stack})
    from harmony_archive import make_harmony_archive
    return make_harmony_archive(str(tmp_path_factory.mktemp("harmony")))


@pytest.fixture(scope="session")
def harmony_archive_53(tmp_path_factory):  # (archive folder, stacks) as harmony_archive's, in Harmony 5.3's layout
    from harmony_archive import make_harmony_archive
    return make_harmony_archive(str(tmp_path_factory.mktemp("harmony_53")), "5.3")
