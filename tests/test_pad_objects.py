# Tests of Pad objects' merging (immersa.py, group 8): touching objects merged by how much they touch, in 3D, after
# padding, with the smallest label of each group; the ring (Include object off), and 0 pixels (the objects kept,
# merged or not, Include object off or not); 2D labels with merging.
import numpy as np
import pytest

from immersa.immersa import _contacts, merge_touching, pad_objects


def cubes(*corners, size=4, shape=(12, 12, 24), dtype=np.uint16):  # labels with a size^3 cube at each (z, y, x) corner
    labels = np.zeros(shape, dtype)
    for label, (z, y, x) in enumerate(corners, start=1):
        labels[z:z + size, y:y + size, x:x + size] = label
    return labels


def test_touching_cubes_merge():  # two cubes face to face merge, taking the smaller label; a third alone keeps its own
    labels = cubes((4, 4, 2), (4, 4, 6), (4, 4, 16))
    out = pad_objects(labels, 0, True, merge=True, contact=1)
    assert out.dtype == labels.dtype
    assert set(np.unique(out)) == {0, 1, 3}
    assert (out[labels == 2] == 1).all() and (out[labels == 3] == 3).all()
    assert ((out > 0) == (labels > 0)).all()  # no padding with Pixels 0


@pytest.mark.parametrize("contact, merged", [(1, True), (17, True), (18, False), (100, False)])
def test_contact(contact, merged):  # 16 shared faces of a cube's 96: merged up to Contact 17 ((17 - 1) / 99 < 1 / 6)
    labels = cubes((4, 4, 2), (4, 4, 6))
    surface, a, b, shared = _contacts(labels, 2)
    assert surface[1:].tolist() == [96, 96] and (a.tolist(), b.tolist(), shared.tolist()) == ([1], [2], [16])
    assert (merge_touching(labels, contact)[2] == 1) == merged


def test_enclosed_object_merges_at_100():  # a cube inside another: its whole surface meets it, so even Contact 100
    labels = np.zeros((10, 10, 10), np.uint16)
    labels[1:9, 1:9, 1:9] = 1
    labels[4:6, 4:6, 4:6] = 2
    assert merge_touching(labels, 100).tolist() == [0, 1, 1]


def test_chain_and_z_contact():  # A touches B in x, B touches C only in z: all three merge (3D faces count)
    labels = cubes((0, 4, 2), (0, 4, 6), (4, 4, 6), (8, 4, 16))
    assert merge_touching(labels, 1).tolist() == [0, 1, 1, 1, 4]


@pytest.mark.parametrize("pixels, merged", [(0, False), (1, False), (2, True)])
def test_padding_brings_objects_together(pixels, merged):  # 4 pixels apart in x: they meet with Pixels 2 (2 x 2 = 4)
    labels = cubes((4, 4, 2), (4, 4, 10))
    out = pad_objects(labels, pixels, True, merge=True, contact=1)
    assert (set(np.unique(out)) == {0, 1}) == merged


def test_ring_after_merging():  # Include object off: the merged object's ring, the objects' own voxels left out
    labels = cubes((4, 4, 2), (4, 4, 6))
    out = pad_objects(labels, 2, False, merge=True, contact=1)
    assert (out[labels > 0] == 0).all() and set(np.unique(out)) == {0, 1}
    assert ((out > 0) | (labels > 0)).sum() == (pad_objects(labels, 2, True) > 0).sum()  # the same padded area


def test_no_merge_unchanged():  # merging off, or nothing touching: the same as padding alone
    labels = cubes((4, 4, 2), (4, 4, 14), dtype=np.uint32)
    for included in (True, False):
        plain = pad_objects(labels, 2, included)
        assert (pad_objects(labels, 2, included, merge=False, contact=1) == plain).all()
        assert (pad_objects(labels, 2, included, merge=True, contact=1) == plain).all()


def test_2d_labels():  # 2D labels: one z slice, merged in y and x, given back 2D
    labels = np.zeros((8, 12), np.uint16)
    labels[2:6, 1:5], labels[2:6, 5:9] = 1, 2
    out = pad_objects(labels, 0, True, merge=True, contact=1)
    assert out.shape == labels.shape and set(np.unique(out)) == {0, 1}


def test_no_padding_keeps_objects():  # 0 pixels, Include object off: the objects (merged with Merge objects)
    labels = np.zeros((1, 4, 8), np.uint16)
    labels[0, 1:3, 1:3], labels[0, 1:3, 3:5], labels[0, 1:3, 6:8] = 1, 2, 3  # 1 and 2 touch, 3 apart
    out = pad_objects(labels, 0, False, merge=True, contact=1)  # no ring to keep: as if Include object were on
    assert (out == pad_objects(labels, 0, True, merge=True, contact=1)).all()
    assert set(np.unique(out[labels > 0])) == {1, 3} and (out[labels == 0] == 0).all()
    assert (pad_objects(labels, 0, False) == labels).all()  # without merging: the objects as they are
