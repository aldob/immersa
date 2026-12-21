# Tests of pixel_size (immersa_pipeline_tools.py, group 4): a .tif's voxel size in µm from its OME or ImageJ metadata.
import numpy as np
import pytest

from immersa.immersa_pipeline_tools import pixel_size

tifffile = pytest.importorskip("tifffile")
DATA = np.zeros((2, 3, 16, 16), np.uint16)  # (channel, z, y, x)


def test_ome_um(tmp_path):  # OME in µm: z, y and x
    path = tmp_path / "a.ome.tif"
    tifffile.imwrite(path, DATA, metadata={"axes": "CZYX", "PhysicalSizeX": 0.299, "PhysicalSizeY": 0.299,
                                           "PhysicalSizeZ": 1.0})
    assert pixel_size(str(path)) == (1.0, 0.299, 0.299)


def test_ome_nm_no_z(tmp_path):  # OME in nm, converted to µm; no z size: None
    path = tmp_path / "b.ome.tif"
    tifffile.imwrite(path, DATA, metadata={"axes": "CZYX", "PhysicalSizeX": 150, "PhysicalSizeXUnit": "nm",
                                           "PhysicalSizeY": 150, "PhysicalSizeYUnit": "nm"})
    assert pixel_size(str(path)) == (None, pytest.approx(0.15), pytest.approx(0.15))


def test_imagej(tmp_path):  # ImageJ: resolution tags in pixels per µm (its escaped µ), and the z spacing
    path = tmp_path / "c.tif"
    tifffile.imwrite(path, DATA.transpose(1, 0, 2, 3), imagej=True, resolution=(4.0, 4.0),
                     metadata={"axes": "ZCYX", "unit": "\\u00B5m", "spacing": 0.5})
    assert pixel_size(str(path)) == (0.5, 0.25, 0.25)


def test_no_size(tmp_path):  # a plain .tif, a unit that isn't a length, or no file: None
    plain, pixels = tmp_path / "d.tif", tmp_path / "e.tif"
    tifffile.imwrite(plain, DATA)
    tifffile.imwrite(pixels, DATA.transpose(1, 0, 2, 3), imagej=True, resolution=(4.0, 4.0),
                     metadata={"axes": "ZCYX", "unit": "pixel"})
    for path in (plain, pixels, tmp_path / "missing.tif"):
        assert pixel_size(str(path)) == (None, None, None)
