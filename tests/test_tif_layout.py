# Tests of tif_layout (immersa_pipeline_tools.py, group 4): a .tif's axes and shape, read once while the file is
# unchanged (Run! lists the images, and the run's workers ask again for each), read again once it has changed.
import numpy as np
import pytest
import tifffile

from immersa import immersa_pipeline_tools as P


def counting_opens(monkeypatch):  # counts the TiffFile opens of tif_layout from now on -> the list of paths opened
    opened, real = [], tifffile.TiffFile
    def tiff_file(path, *args, **kwargs):  # stands in for tifffile.TiffFile: the path recorded, then opened
        opened.append(str(path))
        return real(path, *args, **kwargs)
    monkeypatch.setattr(P.tifffile, "TiffFile", tiff_file)
    return opened


def test_read_once_while_unchanged(tmp_path, monkeypatch):  # asked again: the same answer, the file not opened again
    path = tmp_path / "cells.tif"
    tifffile.imwrite(path, np.zeros((2, 3, 16, 16), np.uint16), ome=True, metadata={"axes": "CZYX"})
    opened = counting_opens(monkeypatch)
    assert P.tif_layout(str(path)) == ("CZYX", (2, 3, 16, 16))
    assert P.tif_layout(str(path)) == ("CZYX", (2, 3, 16, 16)) and P.timepoints(str(path)) == 1
    assert opened == [str(path)]


def test_read_again_once_changed(tmp_path, monkeypatch):  # rewritten as a time series: its new axes and timepoints
    path = tmp_path / "cells.tif"
    tifffile.imwrite(path, np.zeros((3, 16, 16), np.uint16), ome=True, metadata={"axes": "ZYX"})
    assert P.tif_layout(str(path)) == ("ZYX", (3, 16, 16))
    tifffile.imwrite(path, np.zeros((4, 2, 3, 16, 16), np.uint16), ome=True, metadata={"axes": "TCZYX"})
    opened = counting_opens(monkeypatch)
    assert P.tif_layout(str(path)) == ("TCZYX", (4, 2, 3, 16, 16)) and P.timepoints(str(path)) == 4
    assert opened == [str(path)]


def test_not_a_tif(tmp_path):  # a missing file, or one tifffile can't read: None, as before
    assert P.tif_layout(str(tmp_path / "missing.tif")) is None
    (tmp_path / "text.tif").write_text("not a tif")
    assert P.tif_layout(str(tmp_path / "text.tif")) is None


def test_read_image_changed(monkeypatch, tmp_path):  # a time series' file no longer a .tif when read: 'changed'
    monkeypatch.setattr(P, "tif_layout", lambda path: None)  # (as for a file removed or changed since it was listed)
    with pytest.raises(ValueError, match="changed since the folder was listed"):
        P.read_image(str(tmp_path / "series.tif") + " [t1]", None)
