# Checks Batch analyse's measurements (immersa_pipeline_tools, groups 5-7) against independent calculations: plain
# numpy loops, scipy and scikit-image, on small synthetic labels with known shapes. No napari window is opened.
import math

import numpy as np
import pytest
from scipy import ndimage
from scipy.spatial import Delaunay

from immersa import immersa_pipeline_tools as P

skimage_measure = pytest.importorskip("skimage.measure")  # scikit-image: the reference for the morphology features


# ------------------------------------------------------------------------------------------------ synthetic results
@pytest.fixture(scope="module")
def data():  # a 2-channel image and four results: nuclei, two foci results (uint16 and uint32) and padded nuclei
    rng = np.random.default_rng(1)
    z_len, y_len, x_len = 6, 160, 200
    image = rng.integers(0, 3000, size=(2, z_len, y_len, x_len)).astype(np.uint16)
    nuclei = np.zeros((z_len, y_len, x_len), np.uint16)
    zz, yy, xx = np.mgrid[:z_len, :y_len, :x_len]
    for k, (cz, cy, cx, r) in enumerate([(3, 40, 40, 25), (3, 40, 120, 30), (2, 115, 60, 28), (3, 110, 150, 35),
                                         (3, 150, 190, 15)], 1):  # ellipses, two touching, one cut by the edge
        inside = ((yy - cy) ** 2 + (xx - cx) ** 2 * 0.8 < r * r) & (np.abs(zz - cz) <= 2)
        nuclei[inside & (nuclei == 0)] = k
    notch = nuclei[:, 35:45, 15:30]
    notch[notch == 1] = 0  # a nucleus with a notch: solidity below 1
    foci_mask = np.zeros((z_len, y_len, x_len), bool)
    for _ in range(120):  # small discs, most inside nuclei, some crossing their edges or outside
        cz, cy, cx = rng.integers(1, z_len - 1), rng.integers(5, y_len - 5), rng.integers(5, x_len - 5)
        r = rng.integers(1, 4)
        foci_mask |= ((yy - cy) ** 2 + (xx - cx) ** 2 <= r * r) & (np.abs(zz - cz) <= 1)
    foci = ndimage.label(foci_mask)[0].astype(np.uint16)
    foci2 = ndimage.label(np.roll(foci_mask, 2, axis=2))[0].astype(np.uint32)  # shifted copy: partly overlapping
    padded = ndimage.grey_dilation(nuclei, size=(1, 7, 7)).astype(np.uint16)
    results = {"Nuclei": nuclei, "Foci": foci, "Foci2": foci2, "Padded": padded}
    layers = {"Nuclei": P._Layer("Nuclei", 0), "Foci": P._Layer("Foci", 1, "Nuclei"),
              "Foci2": P._Layer("Foci2", 1, "Nuclei"), "Padded": P._Layer("Padded", 0)}
    return image, results, layers, P._ImageMeasures(image, results, layers)


def majority_parent(child, parent, label):  # the parent label holding most of a child object's voxels (ties: lower)
    values = parent[child == label]
    values = values[values > 0]
    return 0 if len(values) == 0 else int(np.bincount(values).argmax())


# ------------------------------------------------------------------------------------------------ sums and medians
@pytest.mark.parametrize("name", ["Nuclei", "Foci", "Foci2", "Padded"])
def test_sums_and_objects(data, name):  # each object's voxels and intensity sum
    image, results, layers, measures = data
    labels, channel = results[name], image[layers[name].channel]
    n = int(labels.max())
    sizes = np.bincount(labels.ravel(), minlength=n + 1)
    sums = np.bincount(labels.ravel(), weights=channel.ravel().astype(float), minlength=n + 1)
    sizes[0], sums[0] = 0, 0
    got_sizes, got_sums = measures.sums(name)
    assert np.array_equal(got_sizes, sizes) and np.allclose(got_sums, sums)
    assert np.array_equal(measures.objects(name), np.flatnonzero(sizes))


@pytest.mark.parametrize("name, channel, skip", [("Nuclei", 1, None), ("Nuclei", 1, "Foci"), ("Foci", 1, None),
                                                 ("Foci2", 0, None), ("Padded", 1, "Foci2")])
def test_medians(data, name, channel, skip):  # each object's median, leaving out another result's voxels or not
    image, results, layers, measures = data
    labels = results[name]
    got = measures.medians(name, channel, skip)
    for k in range(1, int(labels.max()) + 1):
        selected = labels == k
        if skip:
            selected &= results[skip] == 0
        want = np.median(image[channel][selected]) if selected.any() else np.nan
        assert (np.isnan(want) and np.isnan(got[k])) or want == got[k], f"label {k}"


def test_medians_float_image(data):  # medians of a float image
    image, results, _, _ = data
    nuclei = results["Nuclei"]
    got = P._label_medians(nuclei, image[1].astype(np.float32), int(nuclei.max()), nuclei, False)
    assert np.allclose(got[1:], [np.median(image[1][nuclei == k]) for k in range(1, int(nuclei.max()) + 1)])


# ------------------------------------------------------------------------------------------------ foci and nuclei
def test_majority_parents(data):  # each object's parent: the one holding most of its voxels
    _, results, _, measures = data
    got = measures.parents("Foci", "Nuclei")
    for f in range(1, int(results["Foci"].max()) + 1):
        assert got[f] == majority_parent(results["Foci"], results["Nuclei"], f), f"focus {f}"


def test_majority_tie_goes_to_lower_parent():  # a tie goes to the lower parent label
    child = np.ones((1, 1, 4), np.uint16)
    parent = np.array([[[2, 2, 1, 1]]], np.uint16)
    assert P._majority_labels(child, parent, 1)[1] == 1


def test_overlapping(data):  # which objects overlap another result's
    _, results, _, measures = data
    foci, foci2 = results["Foci"], results["Foci2"]
    want = [False] + [bool((foci2[foci == f] > 0).any()) for f in range(1, int(foci.max()) + 1)]
    assert np.array_equal(measures.overlapping("Foci", "Foci2"), want)


def test_foci_per_object(data):  # foci count, voxels and intensity per parent object
    image, results, _, measures = data
    nuclei, foci = results["Nuclei"], results["Foci"]
    parents = measures.parents("Foci", "Nuclei")
    count, voxels, total = measures.foci_per_object("Foci", "Nuclei")
    for k in range(1, int(nuclei.max()) + 1):
        mine = [f for f in range(1, int(foci.max()) + 1) if parents[f] == k]
        assert count[k] == len(mine)
        assert voxels[k] == sum((foci == f).sum() for f in mine)
        assert np.isclose(total[k], sum(image[1][foci == f].astype(float).sum() for f in mine))


@pytest.mark.parametrize("stat", ["Sum", "Median", "Mean"])
def test_intensity(data, stat):  # Calculate intensity, raw and background normalised
    image, results, _, measures = data
    nuclei, foci = results["Nuclei"], results["Foci"]
    ids = measures.objects("Foci")
    want_raw, want_bgnorm = [], []
    for f in ids:
        values = image[0][foci == f].astype(float)
        k = majority_parent(foci, nuclei, f)
        background = np.median(image[0][(nuclei == k) & (foci == 0)]) if k else np.nan
        want_raw.append({"Sum": values.sum(), "Median": np.median(values), "Mean": values.mean()}[stat])
        want_bgnorm.append({"Sum": (values - background).sum(), "Median": np.median(values) - background,
                            "Mean": (values - background).mean()}[stat])
    assert np.allclose(measures.intensity("Foci", 0, stat, False), want_raw)
    assert np.allclose(measures.intensity("Foci", 0, stat, True), want_bgnorm, equal_nan=True)


# ------------------------------------------------------------------------------------------------ morphology
def exact_solidity(rows, columns):  # pixels / pixel centres inside or on the hull of the pixel centres
    points = np.stack([rows, columns], 1)
    try:
        hull = Delaunay(points)
    except Exception:  # all in a line: the hull is the pixels themselves
        return 1.0
    gy, gx = np.mgrid[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    inside = (hull.find_simplex(np.stack([gy.ravel(), gx.ravel()], 1), tol=1e-9) >= 0).sum()
    return len(rows) / inside


def calliper_widths(rows, columns):  # widths of the pixels' corners across 3600 directions (brute force)
    corners = (np.stack([rows, columns], 1)[:, None, :]
               + np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])[None]).reshape(-1, 2)
    angles = np.linspace(0, np.pi, 3600, endpoint=False)
    projected = corners @ np.stack([np.cos(angles), np.sin(angles)])
    return projected.max(0) - projected.min(0)


@pytest.mark.parametrize("name", ["Nuclei", "Foci", "Padded"])
def test_morphology(data, name):  # the morphology features against scikit-image and exact calculations
    _, results, _, measures = data
    labels = results[name]
    features = measures.morphology(name)
    for i, k in enumerate(measures.objects(name)):
        outline = (labels == k).any(axis=0)
        props = skimage_measure.regionprops(outline.astype(np.uint8))[0]
        exact = {"Area": props.area, "Perimeter": props.perimeter,
                 "Equivalent diameter": props.equivalent_diameter_area, "Extent": props.extent,
                 "Z slices": (labels == k).any(axis=(1, 2)).sum()}
        for feature, want in exact.items():
            assert abs(features[feature][i] - want) < 1e-9, f"{feature}, object {k}"
        assert abs(features["Major axis"][i] - props.axis_major_length) < 1e-6
        assert abs(features["Minor axis"][i] - props.axis_minor_length) < 1e-6
        rows, columns = np.nonzero(outline)
        assert abs(features["Solidity"][i] - exact_solidity(rows, columns)) < 1e-9
        assert features["Solidity"][i] >= props.solidity - 1e-9  # scikit-image's hull is slightly larger
        widths = calliper_widths(rows, columns)
        assert features["Min width"][i] - widths.min() < 0.01  # brute force can only overestimate the minimum
        assert abs(features["Max length"][i] - widths.max()) < 0.01


def outline_features(mask):  # one 2D outline's features, by name
    return dict(zip(P.OUTLINE_FEATURES, P._outline_features(np.ascontiguousarray(mask), 1)))


def test_morphology_one_pixel():  # an object of one pixel
    features = outline_features(np.ones((1, 1), bool))
    assert abs(features["Min width"] - 1) < 1e-9 and abs(features["Max length"] - math.sqrt(2)) < 1e-9
    assert features["Solidity"] == 1


def test_morphology_straight_run():  # an object one pixel wide
    features = outline_features(np.ones((1, 5), bool))
    assert features["Solidity"] == 1
    assert abs(features["Min width"] - 1) < 1e-9 and abs(features["Max length"] - math.hypot(5, 1)) < 1e-9


def test_morphology_ring():  # an object with a hole
    ring = np.ones((5, 5), bool)
    ring[1:4, 1:4] = False
    assert abs(outline_features(ring)["Solidity"] - 16 / 25) < 1e-9


def test_morphology_rows_with_no_pixel():  # an object whose outline skips rows
    gap = np.zeros((5, 3), bool)
    gap[0] = gap[4] = True  # two disconnected rows
    assert abs(outline_features(gap)["Solidity"] - 6 / 15) < 1e-9


# ------------------------------------------------------------------------------------------------ names and cells
@pytest.mark.parametrize("file, want", [
    ("This_is_the_sample_name_10.tiff", ("This_is_the_sample_name", 10)), ("ctrl 10.tif", ("ctrl", 10)),
    ("ctrl-10.tif", ("ctrl", 10)), ("img10.tif", ("img10", None)), ("10.tif", ("10", None)),
    ("a_b.tif", ("a_b", None)), ("wt_r1_2h_6.tiff", ("wt_r1_2h", 6)), ("x.ome.tif", ("x", None)),
    ("drug A_03.TIF", ("drug A", 3)), ("c__5.tif", ("c", 5))])
def test_sample_name(file, want):  # file name -> (sample, image number)
    assert P.sample_name(file) == want


@pytest.mark.parametrize("value, want", [(3.0, "3"), (2.5, "2.5"), (1234.56789, "1234.5679"), (0.004567, "0.004567"),
                                         (float("nan"), ""), (3e12, "3000000000000"), (-0.0, "0"), (12.3, "12.3")])
def test_cell_text(value, want):  # numbers as written to the tables
    assert P._text(value) == want
