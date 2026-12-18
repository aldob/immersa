# Tests of Find nuclei's Split nuclei (immersa.py, group 3): touching nuclei split at a second threshold, then every
# nucleus renumbered 1, 2, ... in raster order of its first voxel, after the max size test.
import numpy as np

from immersa.immersa import nucleate


def touching_pair_and_one():  # (3, 30, 40): two nuclei joined by a dim neck, then a nucleus of its own below them
    image = np.full((3, 30, 40), 100, dtype=np.uint16)
    image[:, 2:10, 2:9] = 900  # the pair: left and right, 168 voxels each
    image[:, 2:10, 10:17] = 900
    image[:, 4:8, 9] = 500  # the neck: above the threshold, below the second one
    image[:, 15:25, 5:15] = 900  # the nucleus below: 300 voxels
    return image


def first_voxel_order(mask):  # the labels in the order their first voxels come in raster order
    values = mask.ravel()[np.flatnonzero(mask)]
    _, first = np.unique(values, return_index=True)
    return values[np.sort(first)].tolist()


def test_split_pieces_numbered_in_raster_order():  # the pair's right piece is numbered before the nucleus below it
    out = nucleate(touching_pair_and_one(), threshold=200, min_size=40, max_size=0, remove_edges=False, split=80)
    assert first_voxel_order(out) == [1, 2, 3]
    assert out[0, 5, 5] == 1 and out[0, 5, 13] == 2 and out[0, 20, 10] == 3
    assert (out[:, 2:10, 2:9] == 1).all() and (out[:, 2:10, 10:17] == 2).all()


def test_split_then_max_size():  # the nucleus below is over max size: dropped, the pieces still 1 and 2
    out = nucleate(touching_pair_and_one(), threshold=200, min_size=40, max_size=200, remove_edges=False, split=80)
    assert first_voxel_order(out) == [1, 2]
    assert out[0, 5, 5] == 1 and out[0, 5, 13] == 2 and not out[:, 15:25, 5:15].any()


def test_no_split():  # Split 0: the pair is one nucleus
    out = nucleate(touching_pair_and_one(), threshold=200, min_size=40, max_size=0, remove_edges=False, split=0)
    assert first_voxel_order(out) == [1, 2]
    assert out[0, 5, 5] == out[0, 5, 13] == 1 and out[0, 20, 10] == 2
