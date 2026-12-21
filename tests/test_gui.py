# End-to-end tests of the app: starts Immersa as the immersa command does (main), on synthetic images, then drives
# the panels, the pipeline window and batch runs as a user would, and checks the tables saved against direct calls to
# the analysis functions. Only the file dialogs and message boxes are replaced (they would wait for a person).
#
# The tests share one window and run in file order, each carrying on from the one before (as a user would). A test
# whose earlier step failed is skipped. On Linux with no screen they run in Qt's offscreen mode (conftest.py).
# Set IMMERSA_TEST_SCREENSHOTS to a folder to save screenshots of the windows there.
import csv
import json
import os
import re
import time
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import N_IMAGES, SAMPLES
from harmony_archive import PLATES, copy_metadata

pytestmark = pytest.mark.gui
tifffile = pytest.importorskip("tifffile")

SCREENSHOTS = os.environ.get("IMMERSA_TEST_SCREENSHOTS")
NUCLEI = dict(threshold=200, min_size=3000, max_size=1000000, remove_edges=True, split=0)  # the pipelines' settings
FOCI = dict(threshold=200, min_size=50, max_size=0, bgnorm=True, out_of_bounds=False, split=100)
FOCI_1 = dict(threshold=400, min_size=20, max_size=0, bgnorm=True, out_of_bounds=False, split=0)


class Messages:  # stands in for QMessageBox: records the message instead of waiting for a click
    log = []
    answer = None  # what question answers (None: Yes)
    from qtpy.QtWidgets import QMessageBox as _real
    StandardButton = _real.StandardButton

    @staticmethod
    def question(parent, title, text, *args):  # a question, recorded; answered with Messages.answer (else Yes)
        Messages.log.append(("question", title, text))
        return Messages.answer or Messages.StandardButton.Yes

    @staticmethod
    def warning(parent, title, text):  # a warning, recorded
        Messages.log.append(("warning", title, text))

    @staticmethod
    def information(parent, title, text):  # a message, recorded
        Messages.log.append(("info", title, text))


class Dialogs:  # stands in for QFileDialog: returns the path set here
    save_path = open_path = folder = None

    @staticmethod
    def getSaveFileName(*args, **kwargs):  # the save path set, as (path, filter)
        return Dialogs.save_path or "", ""

    @staticmethod
    def getOpenFileName(*args, **kwargs):  # the open path set, as (path, filter)
        return Dialogs.open_path or "", ""

    @staticmethod
    def getExistingDirectory(*args, **kwargs):  # the folder set
        return Dialogs.folder or ""


def wait(seconds, until=None):  # runs Qt's events for up to seconds, or until until() is true; -> until()'s value
    from qtpy.QtWidgets import QApplication
    application = QApplication.instance()
    start = time.time()
    while time.time() - start < seconds:
        application.processEvents()
        if until and until():
            return True
        time.sleep(0.02)
    return until() if until else True


def shot(widget, name):  # saves a screenshot of a window, if IMMERSA_TEST_SCREENSHOTS is set
    if SCREENSHOTS:
        os.makedirs(SCREENSHOTS, exist_ok=True)
        widget.grab().save(os.path.join(SCREENSHOTS, f"{name}.png"))


def read_csv(path):  # a .csv table -> list of rows (header first)
    with open(path, encoding="utf-8-sig", newline="") as file:
        return list(csv.reader(file))


def run_files(run):  # a run's own files in its output folder, without the _<pipeline>_<date>_<time> in their names
    suffix, names = run._output.suffix, []
    for name in os.listdir(run._output.folder):
        if name == suffix[1:] + ".json":
            names.append(os.path.basename(run._output.folder) + ".json")
        elif suffix in name:
            names.append(name.replace(suffix, ""))
    return sorted(names)


def run_path(run, name):  # a file of a run by its name without the suffix -> its path
    suffix, folder = run._output.suffix, run._output.folder
    if name.endswith(".json"):
        return os.path.join(folder, suffix[1:] + ".json")
    stem, extension = os.path.splitext(name)
    if stem.endswith("_incomplete"):
        return os.path.join(folder, stem[:-len("_incomplete")] + suffix + "_incomplete" + extension)
    return os.path.join(folder, stem + suffix + extension)


def object_sizes(labels):  # voxels of each object, in label order
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    return counts[counts > 0]


def foci_counts(foci, objects):  # each object's number of foci, a focus counted in the object with most of its voxels
    n = int(objects.max())
    out = np.zeros(n + 1, int)
    voxels = np.flatnonzero(foci)
    focus, owner = foci.ravel()[voxels], objects.ravel()[voxels]
    for f in np.unique(focus):
        owners = owner[focus == f]
        owners = owners[owners > 0]
        if len(owners):
            values, counts = np.unique(owners, return_counts=True)
            out[values[np.argmax(counts)]] += 1
    return out[np.flatnonzero(np.bincount(objects.ravel(), minlength=n + 1)[1:]) + 1]


def fitted_and_shown(viewer, layer):  # checks an image opened into an empty viewer: fitted, centred, middle z, drawn
    """
    The view is compared with napari's own Reset view on the same canvas: within 15% of its zoom (an image whose scale
    was set after napari fitted the view is drawn at its pixel size, e.g. 30% for 0.299 µm) and centred within 5% of
    the image's extent. The z slider is on the middle plane, and the image isn't blank (its thumbnail).
    """
    wait(0.1)
    camera = viewer.camera
    zoom, centre = camera.zoom, np.array(camera.center)
    viewer.reset_view()
    assert 0.85 <= zoom / camera.zoom <= 1.15
    extent = layer.extent.world[1] - layer.extent.world[0]
    shown = slice(-len(centre), None)  # the axes the camera shows (its centre may have fewer than the layer's)
    assert np.all(np.abs(centre - np.array(camera.center)) <= 0.05 * np.abs(extent[shown]) + 1e-6)
    axes = app_axes(layer)
    if "Z" in axes:
        z = viewer.dims.ndim - layer.ndim + axes.index("Z")
        assert viewer.dims.current_step[z] == (layer.data.shape[axes.index("Z")] - 1) // 2
    assert layer.thumbnail[..., :3].max() > 0


def app_axes(layer):  # an image layer's axes, as Immersa reads them (image_axes)
    from immersa import immersa
    return immersa.image_axes(layer)


def searched_for(app, monkeypatch):  # -> the folders find_archives is called on from now on (it still searches)
    harmony, searches = app.pipeline.harmony, []
    real = harmony.find_archives
    monkeypatch.setattr(harmony, "find_archives", lambda folder, *args, **kwargs:
                        searches.append(folder) or real(folder, *args, **kwargs))
    return searches


def need(app, *keys):  # skips the test if an earlier one didn't get far enough to leave these behind
    missing = [key for key in keys if key not in app.state]
    if missing:
        pytest.skip(f"an earlier test failed before making {', '.join(missing)}")


@pytest.fixture(scope="module")
def app(image_folders, tmp_path_factory):  # Immersa started on the first test image, as `immersa img_00.tif` does
    import napari
    from immersa import immersa
    pipeline = immersa.pipeline
    patch = pytest.MonkeyPatch()
    patch.setattr(pipeline, "QMessageBox", Messages)
    patch.setattr(pipeline, "QFileDialog", Dialogs)
    patch.setattr(pipeline.harmony, "QFileDialog", Dialogs)  # the layout window's Load and Save
    patch.setattr(pipeline.harmony, "QMessageBox", Messages)  # the no-layout question (also immersa.harmony)
    patch.setattr(napari, "run", lambda *args, **kwargs: None)  # main() returns; wait() runs Qt's events instead
    first_image = os.path.join(image_folders["imgs"], "img_00.tif")
    ready = []  # on_ready's calls (the immersa command's closes the splash)
    immersa.main([first_image], on_ready=lambda: ready.append(True))
    errors = []
    from napari.utils.notifications import notification_manager
    notification_manager.notification_ready.connect(lambda n: errors.append((str(n.severity), n.message)))
    wait(1)
    yield SimpleNamespace(module=immersa, pipeline=pipeline, viewer=immersa.viewer, batch=immersa.batch_panel,
                          ready=ready, compile=immersa.harmony_panel, errors=errors,
                          work=str(tmp_path_factory.mktemp("pipelines")),
                          folders=image_folders, state={})
    immersa.viewer.close()
    patch.undo()


# ------------------------------------------------------------------------------------------------ main window
def test_start_up(app):  # opened with the image given; main window settings for the pipeline steps to start from
    fn, ff, fp = app.module.find_nuclei_widget, app.module.find_foci_widget, app.module.pad_objects_widget
    assert app.viewer.title == "Immersa"
    assert app.ready == [True]  # on_ready called once, after start-up (the splash closed)
    from qtpy.QtWidgets import QApplication
    for icon in (QApplication.instance().windowIcon(), app.viewer.window._qt_window.windowIcon()):  # not napari's
        assert {s.width() for s in icon.availableSizes()} == {16, 24, 32, 48, 64, 128, 256}
    assert list(fn.Channel.choices) == [0, 1]  # the image given on the command line is open
    assert list(ff.Objects.choices) == ["None"]  # no labels layers yet: only None (the whole image)
    # nothing chosen for Find foci's Objects, no result to pad: those buttons greyed out, with why; Find nuclei ready
    assert ff.Objects.value is None and not ff.call_button.enabled and "objects" in ff.call_button.tooltip
    assert not fp.call_button.enabled and fn.call_button.enabled
    # main window settings that new pipeline steps must start from
    fn.Threshold.value = 210
    fn.Size.value = (2500, 900000)
    fn.remove_edges.value = True
    ff.Channel.value = 1
    ff.Threshold.value = 190
    ff.Split.value = 90
    fp.Pixels.value = 4
    assert fp.included.label == "Include object" and not fp.merge.value
    assert not fp.Contact.enabled  # greyed out while Merge objects is off
    fp.merge.value = True
    fp.Contact.value = 30
    assert fp.Contact.enabled
    from qtpy.QtWidgets import QPushButton
    headers = [w for w in app.batch.native.parentWidget().findChildren(QPushButton) if w.isCheckable()]
    assert len(headers) == 5
    headers[-2].click()  # Batch analyse opened
    headers[-1].click()  # Harmony compile opened
    app.viewer.window._qt_window.resize(1400, 900)
    wait(0.5)
    shot(app.viewer.window._qt_window, "01_main_window")
    assert not app.batch._run_button.isEnabled()
    total, start = app.pipeline.harmony.thread_counts()
    for threads in (app.batch._threads, app.compile._threads):  # both start at thread_counts' value
        assert threads.value() == start and threads.maximum() == total
    app.state["started"] = True


# ------------------------------------------------------------------------------------------------ pipeline window
def test_pipeline_window_selection(app):  # choosing and unchoosing functions, and Add only with one chosen
    need(app, "started")
    app.batch._edit()
    wait(0.5)
    pw = app.batch._window
    shot(pw, "02_pipeline_empty")
    assert not pw._add_button.isEnabled() and not pw._remove_button.isEnabled()
    functions = {t.key: h for h, t in pw._function_headers}
    functions["find_nuclei"].click(); wait(0.1)
    assert functions["find_nuclei"].isChecked() and pw._add_button.isEnabled()
    functions["find_foci"].click(); wait(0.1)
    assert functions["find_foci"].isChecked() and not functions["find_nuclei"].isChecked()
    functions["find_foci"].click(); wait(0.1)  # clicking a selected function deselects it
    assert not functions["find_foci"].isChecked() and not pw._add_button.isEnabled()
    app.state["pw"] = pw


def test_steps_inherit_settings_and_link(app):  # new steps take the main window's settings and the result above
    need(app, "pw")
    pw = app.state["pw"]
    functions = {t.key: h for h, t in pw._function_headers}
    for key in ("find_nuclei", "find_foci", "pad_objects"):
        functions[key].click(); pw._add_button.click(); wait(0.2)
    steps = pw._steps
    assert [s.type.key for s in steps] == ["find_nuclei", "find_foci", "pad_objects"]
    assert [s.settings["name_user"].value for s in steps] == ["Nuclei", "Foci", "Padded"]
    s0, s1, s2 = steps
    assert s0.settings["Threshold"].value == 210 and s0.settings["Size"].value == (2500, 900000)
    assert s0.settings["remove_edges"].value is True
    assert s1.settings["Channel"].value == 1 and s1.settings["Threshold"].value == 190
    assert s1.settings["Split"].value == 90
    assert s2.settings["Pixels"].value == 4
    assert s2.settings["merge"].value is True and s2.settings["Contact"].value == 30 and s2.settings["Contact"].enabled
    s2.settings["merge"].value = False; wait(0.05)  # the step's own Contact greyed out, keeping its value
    assert not s2.settings["Contact"].enabled and s2.settings["Contact"].value == 30
    app.module.pad_objects_widget.merge.value = False  # the main window as the later tests expect
    assert not app.module.pad_objects_widget.Contact.enabled
    assert s1.refs["Objects"] is s0 and s1.settings["Objects"].value == "Nuclei"  # nearest result above
    assert s2.refs["Objects"] is s1 and s2.settings["Objects"].value == "Foci"
    assert list(s1.settings["Objects"].choices) == ["Nuclei", "None"]  # only results above (Find foci: and None)
    assert list(s2.settings["Objects"].choices) == ["Nuclei", "Foci"]
    # Find foci's Objects None: the whole image, so its result has no parent; no flag
    s1.settings["Objects"].value = "None"; wait(0.1)
    assert s1.refs["Objects"] is app.pipeline._NO_RESULT_REF and s1.step().settings["Objects"] == "None"
    assert app.pipeline.harmony.FLAG_COLOUR not in s1.header.styleSheet()
    assert app.pipeline.result_layers([s.step() for s in steps])["Foci"].parent is None
    s1.settings["Objects"].value = "Nuclei"; wait(0.1)
    assert s1.refs["Objects"] is s0
    assert list(s0.settings["Image"].choices) == ["each image"] and not s0.settings["Image"].enabled
    assert all(s.settings.call_button is None for s in steps)
    s2.settings["Objects"].value = "Nuclei"; wait(0.1)
    assert s2.refs["Objects"] is s0
    assert s1.header.text().startswith("2. FIND FOCI") and "Foci" in s1.header.text()
    shot(pw, "03_pipeline_three_steps")
    app.state["steps"] = (s0, s1, s2)


def test_add_above_remove_and_rename(app):  # adding above a step, removing one its users flagged, renaming
    need(app, "steps")
    pw, (s0, s1, s2) = app.state["pw"], app.state["steps"]
    functions = {t.key: h for h, t in pw._function_headers}
    s1.header.click(); wait(0.1)
    assert s1.header.isChecked() and pw._remove_button.isEnabled()
    functions["find_nuclei"].click(); pw._add_button.click(); wait(0.3)  # added above the selected step
    assert [s.type.key for s in pw._steps] == ["find_nuclei", "find_nuclei", "find_foci", "pad_objects"]
    new = pw._steps[1]
    assert new.name == "Nuclei [1]"
    assert s1.refs["Objects"] is s0 and list(s1.settings["Objects"].choices) == ["Nuclei", "Nuclei [1]", "None"]
    s1.header.click(); wait(0.1)  # clicking a selected step deselects it
    assert not s1.header.isChecked() and not pw._remove_button.isEnabled()
    # removing the first Nuclei: Find foci and Pad objects lose their input and are flagged
    s0.header.click(); pw._remove_button.click(); wait(0.2)
    assert [s.name for s in pw._steps] == ["Nuclei [1]", "Foci", "Padded"]
    assert s1.refs["Objects"] is None and s2.refs["Objects"] is None
    assert s1.settings["Objects"].native.currentIndex() == -1 and s1.settings["Objects"].value is None
    assert app.pipeline.harmony.FLAG_COLOUR in s1.header.styleSheet()
    shot(pw, "04_pipeline_flagged")
    Dialogs.save_path = os.path.join(app.work, "test_pipeline.json")
    Messages.log.clear()
    pw._save(); wait(0.1)
    assert Messages.log and Messages.log[-1][1] == "Pipeline not saved" and not os.path.exists(Dialogs.save_path)
    s1.settings["Objects"].value = "Nuclei [1]"
    s2.settings["Objects"].value = "Nuclei [1]"; wait(0.1)
    assert s1.refs["Objects"] is new and s2.refs["Objects"] is new
    assert app.pipeline.harmony.FLAG_COLOUR not in s1.header.styleSheet()
    # renaming: a name in use is made unique, and the steps using it follow
    name = new.settings["name_user"]
    name.native.setText("Foci"); name.native.editingFinished.emit(); wait(0.1)
    assert new.name == "Foci [1]" and s1.settings["Objects"].value == "Foci [1]" and s1.refs["Objects"] is new
    name.native.setText("Nuclei"); name.native.editingFinished.emit(); wait(0.1)
    assert new.name == "Nuclei" and s2.settings["Objects"].value == "Nuclei"
    name.native.setText(""); name.native.editingFinished.emit(); wait(0.1)
    assert new.name == "Nuclei"  # empty: the automatic name
    app.state["steps"] = (new, s1, s2)
    app.state["renamed"] = True


def test_save_and_load_pipeline(app):  # saving; loading a good file, one with problems, one that isn't a pipeline
    need(app, "renamed")
    pw, (s0, s1, s2) = app.state["pw"], app.state["steps"]
    # the settings of the runs below
    s0.settings["Threshold"].value = 200; s0.settings["Size"].value = (3000, 1000000); s0.settings["Channel"].value = 0
    s1.settings["Threshold"].value = 200; s1.settings["Split"].value = 100; s1.settings["Size"].value = (50, 0)
    s1.settings["bgnorm"].value = True; s1.settings["out_of_bounds"].value = False
    s2.settings["Pixels"].value = 5; s2.settings["included"].value = True
    Messages.log.clear()
    Dialogs.save_path = os.path.join(app.work, "test_pipeline")  # no extension: .json is added
    pw._save(); wait(0.1)
    saved = os.path.join(app.work, "test_pipeline.json")
    assert os.path.exists(saved), Messages.log
    data = json.load(open(saved))
    assert data["immersa_pipeline"] == 2 and "napari_scipy_pipeline" not in data
    assert [s["function"] for s in data["steps"]] == ["find_nuclei", "find_foci", "pad_objects"]
    assert data["steps"][1]["settings"]["Objects"] == "Nuclei"
    assert data["steps"][0]["settings"]["Size"] == [3000, 1000000]
    assert app.batch._pipeline_path == saved and app.batch._pipeline_label.text() == "test_pipeline.json (3 steps)"
    assert "test_pipeline.json" in pw.windowTitle()
    # a file whose steps can't run: loads into the window flagged, and isn't chosen in the panel
    bad = dict(data)
    bad["steps"] = [data["steps"][1], data["steps"][0]]  # Find foci above Find nuclei
    bad_path = os.path.join(app.work, "bad_pipeline.json")
    json.dump(bad, open(bad_path, "w"))
    Dialogs.open_path = bad_path; Messages.log.clear()
    pw._load(); wait(0.2)
    assert [s.type.key for s in pw._steps] == ["find_foci", "find_nuclei"] and pw._steps[0].refs["Objects"] is None
    assert Messages.log and Messages.log[-1][1] == "Pipeline loaded with problems"
    assert app.batch._pipeline_path == saved
    # not a pipeline file
    junk = os.path.join(app.work, "junk.json")
    open(junk, "w").write('{"a": 1}')
    Dialogs.open_path = junk; Messages.log.clear()
    pw._load(); wait(0.1)
    assert Messages.log and Messages.log[-1][1] == "Pipeline not loaded" and len(pw._steps) == 2
    # the saved file again
    Dialogs.open_path = saved; Messages.log.clear()
    pw._load(); wait(0.2)
    st = pw._steps
    assert [s.name for s in st] == ["Nuclei", "Foci", "Padded"] and not Messages.log
    assert st[1].refs["Objects"] is st[0] and st[2].refs["Objects"] is st[0]
    assert st[1].settings["Channel"].value == 1 and st[0].settings["Size"].value == (3000, 1000000)
    shot(pw, "05_pipeline_loaded")
    app.state.update(saved=saved, bad=bad_path, data=data)


def test_data_steps_in_window(app):  # data steps: their inputs, flags, saving and loading
    need(app, "saved")
    pw, flag = app.state["pw"], app.pipeline.harmony.FLAG_COLOUR
    st = pw._steps
    from qtpy.QtWidgets import QLabel
    labels = [label.text() for label in pw.findChildren(QLabel)]
    assert labels.count("Image analysis") == 2 and labels.count("Data analysis") == 2  # in both columns
    assert not any("Always saved" in label for label in labels)  # no note on the default tables
    functions = {t.key: h for h, t in pw._function_headers}
    assert all(k in functions for k in ("channel_intensity", "morphology", "foci_counts", "colocalisation"))
    for header in list(functions.values()) + [s.header for s in st]:
        header.setChecked(False)
    functions["channel_intensity"].click(); pw._add_button.click(); wait(0.2)
    ci = pw._steps[-1]
    assert ci.refs["Layer"] is st[2] and ci.settings["Layer"].value == "Padded"  # nearest result above
    assert not ci.settings.native.isHidden() and ci.arrow.text() == "▼"  # a step added: expanded
    ci.arrow.click(); wait(0.05)
    assert ci.settings.native.isHidden() and ci.arrow.text() == "▶" and not ci.header.isChecked()  # not selected
    ci.arrow.click(); wait(0.05)
    assert not ci.settings.native.isHidden()
    assert not ci.settings["bgnorm"].enabled and ci.settings["bgnorm"].value is False  # Padded has no parent
    assert ci.header.text() == "4. CALCULATE INTENSITY   →   Padded"
    ci.settings["Layer"].value = "Foci"; wait(0.1)
    assert ci.refs["Layer"] is st[1] and ci.settings["bgnorm"].enabled
    ci.settings["bgnorm"].value = True
    ci.settings["Channel"].value = 1
    ci.settings["Mean"].value = False; wait(0.1)
    assert flag in ci.header.styleSheet() and "tick at least one" in ci.header.toolTip()
    for key in ("Sum", "Median", "Mean"):
        ci.settings[key].value = True
    wait(0.1)
    assert flag not in ci.header.styleSheet()
    functions["morphology"].click(); pw._add_button.click(); wait(0.2)
    pw._steps[-1].settings["Layer"].value = "Nuclei"; wait(0.1)
    assert pw._steps[-1].refs["Layer"] is st[0]
    functions["foci_counts"].click(); pw._add_button.click(); wait(0.2)
    fc = pw._steps[-1]
    assert list(fc.settings["Foci"].choices) == ["Foci"] and fc.refs["Foci"] is st[1]  # only results with a parent
    fc.settings["Thresholds"].value = "1, 5, x"; wait(0.1)
    assert flag in fc.header.styleSheet()
    fc.settings["Thresholds"].value = "1, 5, 10"; wait(0.1)
    assert flag not in fc.header.styleSheet()
    # a second foci result: in the image half, at its bottom (above the data steps); then colocalisation
    functions["find_foci"].click(); pw._add_button.click(); wait(0.2)
    f2 = pw._steps[3]
    assert f2.name == "Foci [1]" and f2.refs["Objects"] is st[2] and pw._steps[4] is ci
    assert ci.header.text().startswith("5. CALCULATE INTENSITY")  # numbered after every image step
    f2.settings["Objects"].value = "Nuclei"; f2.settings["Threshold"].value = 400; f2.settings["Split"].value = 0
    f2.settings["Channel"].value = 1; f2.settings["Size"].value = (20, 0); wait(0.1)
    functions["colocalisation"].click(); pw._add_button.click(); wait(0.2)
    co = pw._steps[-1]
    assert co.refs["Foci_A"] is f2 and co.refs["Foci_B"] is st[1]  # two different results
    co.settings["Foci_B"].value = "Foci [1]"; wait(0.1)
    assert flag in co.header.styleSheet()  # the same result twice
    co.settings["Foci_B"].value = "Foci"; wait(0.1)
    assert flag not in co.header.styleSheet()
    # a data step added with an image step selected: at the bottom of the data half; with a data step selected: above it
    st[0].header.click(); functions["morphology"].click(); pw._add_button.click(); wait(0.2)
    bottom = pw._steps[-1]
    assert bottom.type.key == "morphology" and bottom.refs["Layer"] is f2 and flag not in bottom.header.styleSheet()
    assert list(bottom.settings["Layer"].choices) == ["Nuclei", "Foci", "Padded", "Foci [1]"]  # every result
    bottom.header.click(); pw._remove_button.click(); wait(0.2)
    ci.header.click(); pw._add_button.click(); wait(0.2)  # Calculate morphology is still the function selected
    above = pw._steps[pw._steps.index(ci) - 1]
    assert above.type.key == "morphology" and pw._steps[3] is f2
    above.header.click(); pw._remove_button.click(); wait(0.2)
    assert pw._steps[0] is st[0] and pw._steps[4] is ci
    pw.resize(900, 900); wait(0.3)
    shot(pw, "06_pipeline_data_steps")
    dsaved = os.path.join(app.work, "data_pipeline.json")
    Dialogs.save_path = dsaved; Messages.log.clear()
    pw._save(); wait(0.1)
    assert os.path.exists(dsaved), Messages.log
    dd = json.load(open(dsaved))
    keys = [step["function"] for step in dd["steps"]]
    assert keys == ["find_nuclei", "find_foci", "pad_objects", "find_foci", "channel_intensity", "morphology",
                    "foci_counts", "colocalisation"]  # the image steps first
    assert "name" not in dd["steps"][4] and dd["steps"][4]["settings"]["Layer"] == "Foci"
    assert dd["steps"][7]["settings"] == {"Foci_A": "Foci [1]", "Foci_B": "Foci"} and dd["immersa_pipeline"] == 2
    assert app.batch._pipeline_path == dsaved and "(8 steps)" in app.batch._pipeline_label.text()
    # removing Foci flags the data steps that used it
    st[1].header.click(); pw._remove_button.click(); wait(0.2)
    flagged = [s.type.key for s in pw._steps if flag in s.header.styleSheet()]
    assert flagged == ["channel_intensity", "foci_counts", "colocalisation"]
    assert not ci.settings["bgnorm"].enabled and ci.settings["bgnorm"].value is False
    shot(pw, "07_pipeline_data_flagged")
    Dialogs.open_path = dsaved; Messages.log.clear()
    pw._load(); wait(0.3)
    assert [s.type.key for s in pw._steps] == keys and not Messages.log
    assert pw._steps[4].refs["Layer"] is pw._steps[1] and pw._steps[4].settings["bgnorm"].value is True
    assert all(s.settings.native.isHidden() and s.arrow.text() == "▶" for s in pw._steps)  # loaded: collapsed
    assert pw._steps[7].refs["Foci_A"] is pw._steps[3]  # Foci [1], at the bottom of the image half
    Dialogs.open_path = app.state["saved"]
    pw._load(); wait(0.2)
    app.state["dsaved"] = dsaved


def test_pipeline_file_with_old_marker(app):  # saved before the Immersa name, format 1 (before data steps)
    need(app, "data")
    old = {k: v for k, v in app.state["data"].items() if k != "immersa_pipeline"}
    old["napari_scipy_pipeline"] = 1
    path = os.path.join(app.work, "old_pipeline.json")
    json.dump(old, open(path, "w"))
    steps, notes = app.pipeline.read_pipeline(path, app.batch._step_types)
    assert [s.type.key for s in steps] == ["find_nuclei", "find_foci", "pad_objects"] and not notes


# ------------------------------------------------------------------------------------------------ Batch analyse panel
def test_panel_pipeline_and_images(app):  # the panel takes only a pipeline that can run and a folder with images
    need(app, "saved")
    batch, saved = app.batch, app.state["saved"]
    Dialogs.open_path = app.state["bad"]; app.errors.clear()
    batch._load(); wait(0.3)
    assert batch._pipeline_path == saved and app.errors  # a pipeline that can't run is refused
    Dialogs.open_path = saved
    batch._load(); wait(0.1)
    assert batch._pipeline_path == saved
    empty = os.path.join(app.work, "empty_folder")
    os.makedirs(empty, exist_ok=True)
    Dialogs.folder = empty
    batch._select_images(); wait(0.1)
    assert not batch._run_button.isEnabled() and batch._images_label.text() == "No .tif / .tiff images"
    Dialogs.folder = app.folders["imgs"]
    batch._select_images(); wait(0.1)
    assert batch._images_label.text() == f"{N_IMAGES} images" and batch._run_button.isEnabled()
    assert batch._images_label.toolTip() == app.folders["imgs"]  # the folder: in the tooltip, not the label
    shot(batch.native, "08_batch_panel_ready")
    app.state["images_chosen"] = True


# ------------------------------------------------------------------------------------------------ batch runs
def test_view_images(app, tmp_path, monkeypatch):  # View images: the folder's files listed; those chosen opened
    need(app, "images_chosen")
    batch, viewer, folder = app.batch, app.viewer, app.folders["imgs"]
    assert batch._view_button.isVisibleTo(batch.native) and batch._view_button.isEnabled()
    assert batch._on_open == viewer.open  # opened as File > Open does: pixel size and channel looks apply
    batch._view_button.click(); wait(0.2)
    window = batch._images_window
    names = [window._list.item(row).text() for row in range(window._list.count())]
    assert window.isVisible() and names == [f"img_{k:02d}.tif" for k in range(N_IMAGES)]
    assert window._status.text() == f"{N_IMAGES} images" and not window._add_button.isEnabled()
    window._filter.setText("03")
    assert [name for row, name in enumerate(names) if not window._list.item(row).isHidden()] == ["img_03.tif"]
    assert window._status.text() == f"1 of {N_IMAGES} images"
    window._filter.setText("")
    before = len(viewer.layers)
    window._list.item(1).setSelected(True)
    window._list.item(2).setSelected(True)
    assert window._add_button.isEnabled()
    shot(window, "08b_images_window")
    window._add_button.click(); wait(0.3)
    added = list(viewer.layers)[before:]
    assert [layer.name for layer in added] == ["img_01", "img_02"] and window._add_button.text() == "Add"
    for layer in added:
        assert np.array_equal(layer.data, tifffile.imread(os.path.join(folder, layer.name + ".tif")))
    window._list.itemDoubleClicked.emit(window._list.item(3)); wait(0.3)  # a double-click: that image
    assert viewer.layers[-1].name == "img_03" and len(viewer.layers) == before + 3
    # a file that can't be opened: an error, and the next one still opened
    broken = tmp_path / "broken.tif"
    broken.write_bytes(b"not a tif")
    app.errors.clear()
    window._add([str(broken), os.path.join(folder, "img_04.tif")]); wait(0.3)
    assert any("broken.tif couldn't be opened" in message for _, message in app.errors)
    assert viewer.layers[-1].name == "img_04" and window._add_button.text() == "Add"
    # more than the free memory: asked first; No opens nothing
    monkeypatch.setattr(app.pipeline, "_free_memory", lambda: 1)
    Messages.log.clear()
    Messages.answer = Messages.StandardButton.No
    count = len(viewer.layers)
    window._add([os.path.join(folder, "img_05.tif")]); wait(0.1)
    Messages.answer = None
    assert len(viewer.layers) == count and "GB is free" in Messages.log[-1][2]
    window.hide()
    for layer in list(viewer.layers)[1:]:  # as the tests before found it: the first image only
        viewer.layers.remove(layer)


def test_image_only_run(app, monkeypatch):  # a run of the image steps on 2 threads: its files and tables
    need(app, "images_chosen")
    batch, pipeline, imgs = app.batch, app.pipeline, app.folders["imgs"]
    batch._threads.setValue(2)
    listed, list_images = [], pipeline.list_images  # Run! lists the folder once: each file's header is read
    monkeypatch.setattr(pipeline, "list_images", lambda folder: listed.append(folder) or list_images(folder))
    batch._run_button.click()
    run = batch._run_window
    assert len(listed) == 1
    assert not batch._run_button.isEnabled() and batch._run_button.text() == "Running..."
    assert wait(300, lambda: not run._running and not run._saving), "run didn't finish"
    wait(0.3)
    shot(run, "09_progress_done")
    log = run._log.toPlainText()
    assert batch._run_button.isEnabled() and batch._run_button.text() == "Run!"
    assert run._bar.value() == N_IMAGES and len(run._durations) == N_IMAGES and run._n_failed == 0
    # the same analysis called directly
    expected_sizes, expected_sums, expected_counts0, padded_sizes = [], [], None, []
    for path in sorted(os.path.join(imgs, name) for name in os.listdir(imgs) if name.endswith(".tif")):
        image = tifffile.imread(path)
        nuclei = app.module.nucleate(image[0], **NUCLEI)
        foci = app.module.findfoci_combined(image[1], nuclei, **FOCI)
        padded = app.module.pad_objects(nuclei, 5, True)
        padded_sizes += object_sizes(padded).tolist()
        sizes = np.bincount(nuclei.ravel())
        sums = np.bincount(nuclei.ravel(), weights=image[0].ravel().astype(float))
        expected_sizes += sizes[1:][sizes[1:] > 0].tolist()
        expected_sums += sums[1:][sizes[1:] > 0].tolist()
        if path.endswith("img_00.tif"):
            expected_counts0 = foci_counts(foci, nuclei).tolist()
        line = [l for l in log.splitlines() if l.startswith(os.path.basename(path))]
        assert line and line[0].endswith(f"Nuclei {nuclei.max()}, Foci {foci.max()}, Padded {padded.max()}"), line
    # the output folder and file names
    out = run._output.folder
    assert os.path.dirname(out) == imgs and os.path.basename(out) == "test_pipeline"
    suffix = run._output.suffix
    assert re.fullmatch(r"_test_pipeline_\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d( \[\d+\])?", suffix)
    assert all(n.endswith(suffix + ".csv") or n in (suffix[1:] + ".json", "run_log" + suffix + ".txt")
               for n in os.listdir(out) if suffix[1:] in n)
    # each result's per-object tables are in per_<result>_analysis (Nuclei's: its properties and Foci_per_Nuclei), so
    # not saved themselves (Foci_per_Nuclei's Summary is)
    assert run_files(run) == ["Summary_Foci_per_Nuclei.csv", "per_Foci_analysis.csv", "per_Nuclei_analysis.csv",
                              "per_Padded_analysis.csv", "run_log.txt", "test_pipeline.json"]
    as_run, _ = pipeline.read_pipeline(run_path(run, "test_pipeline.json"), batch._step_types)
    source, _ = pipeline.read_pipeline(app.state["saved"], batch._step_types)
    assert [(s.type.key, s.name, s.settings) for s in as_run] == [(s.type.key, s.name, s.settings) for s in source]
    folder, suffix_1 = pipeline.make_output_folder(imgs, app.state["saved"], as_run)  # two more runs, same second
    folder_2, suffix_2 = pipeline.make_output_folder(imgs, app.state["saved"], as_run)
    assert folder == folder_2 == out and suffix_1 != suffix_2
    for s in (suffix_1, suffix_2):
        os.remove(os.path.join(folder, s[1:] + ".json"))
    log_file = open(run_path(run, "run_log.txt")).read()
    assert "img_00.tif" in log_file and f"Finished: {N_IMAGES} of {N_IMAGES}" in log_file and "tables saved" in log_file
    # the tables: per_Nuclei_analysis holds its properties and foci per nucleus
    combined = read_csv(run_path(run, "per_Nuclei_analysis.csv"))
    assert combined[0] == ["File name", "Sample", "Object", "Nuclei size", "Nuclei sum intensity",
                           "Nuclei intensity per pixel", "Foci count", "Foci mean size", "Foci mean sum intensity"]
    assert [int(r[3]) for r in combined[1:]] == expected_sizes  # in image order
    assert np.allclose([float(r[4]) for r in combined[1:]], expected_sums)
    assert np.allclose([float(r[5]) for r in combined[1:]], np.array(expected_sums) / np.array(expected_sizes),
                       rtol=1e-4)
    rows0 = [r for r in combined[1:] if r[0] == "img_00.tif"]
    assert [int(r[6]) for r in rows0] == expected_counts0 and all(r[1] == "img" for r in rows0)
    files = list(dict.fromkeys(r[0] for r in combined[1:]))
    assert files == sorted(files)
    padded = read_csv(run_path(run, "per_Padded_analysis.csv"))  # only its properties: rows too, no parent column
    assert padded[0] == ["File name", "Sample", "Object", "Padded size", "Padded sum intensity",
                         "Padded intensity per pixel"]
    assert [int(r[3]) for r in padded[1:]] == padded_sizes
    foci_table = read_csv(run_path(run, "per_Foci_analysis.csv"))  # a result with a parent: its object first
    assert foci_table[0] == ["File name", "Sample", "Object", "Nuclei object", "Foci size", "Foci sum intensity",
                             "Foci intensity per pixel"]
    summary = read_csv(run_path(run, "Summary_Foci_per_Nuclei.csv"))  # still saved: per-sample means
    counts = [int(r[6]) for r in combined[1:]]
    sizes = [float(r[7]) for r in combined[1:] if r[7] != ""]  # objects with no foci left out of the mean size
    assert summary[0][:6] == ["Sample", "n images", "n objects", "Nuclei size", "Nuclei sum intensity", "Foci count"]
    assert summary[1][:3] == ["img", str(N_IMAGES), str(len(combined) - 1)]
    assert abs(float(summary[1][5]) - np.mean(counts)) < 1e-3 and abs(float(summary[1][6]) - np.mean(sizes)) < 1e-3
    app.state["image_run"] = True


def test_images_that_fail(app, monkeypatch):  # a channel the images haven't: each image fails, the run still ends
    need(app, "image_run")
    monkeypatch.setattr(app.pipeline.harmony, "memory_warning", lambda items: f"memory is low (test, {items})")
    data = json.load(open(app.state["saved"]))
    data["steps"][1]["settings"]["Channel"] = 3
    path = os.path.join(app.work, "channel3.json")
    json.dump(data, open(path, "w"))
    Dialogs.open_path = path
    app.batch._load(); wait(0.1)
    app.batch._threads.setValue(4)
    app.batch._run_button.click()
    run = app.batch._run_window
    assert wait(120, lambda: not run._running and not run._saving)
    log = run._log.toPlainText()
    assert run._n_failed == N_IMAGES and "FAILED: the image has 2 channels, so no channel 3" in log
    assert log.count("WARNING: memory is low (test, images)") == 1  # memory low: warned once a run
    shot(run, "10_progress_failed")
    run.close()
    assert "per_Nuclei_analysis.csv" in run_files(run) and "FAILED" in open(run_path(run, "run_log.txt")).read()


def test_stop_and_close(app):  # Stop, and closing the window mid-run: both keep the _incomplete tables
    need(app, "image_run")
    batch = app.batch
    Dialogs.open_path = app.state["saved"]
    batch._load()
    batch._threads.setValue(1)
    batch._run_button.click()
    run = batch._run_window
    wait(60, lambda: len(run._durations) >= 1)
    run._button.click()  # Stop
    assert run._button.text() == "Stopping..." and not run._button.isEnabled()
    assert wait(60, lambda: not run._running and not run._saving)
    assert len(run._durations) < N_IMAGES and "Stopped:" in run._log.toPlainText() and batch._run_button.isEnabled()
    shot(run, "11_progress_stopped")
    files = run_files(run)
    assert "per_Padded_analysis_incomplete.csv" in files and "Summary_Foci_per_Nuclei_incomplete.csv" in files
    assert "per_Nuclei_analysis_incomplete.csv" in files and "per_Nuclei_analysis.csv" not in files
    assert not any(name.startswith(("Nuclei_properties", "Foci_per_Nuclei", "Padded_properties"))
                   for name in files)  # in per_<result>_analysis: none
    # closing the window while running: stops, and closes once the images being analysed are done
    batch._run_button.click()
    run = batch._run_window
    wait(10, lambda: len(run._state.started) > 0)
    run.close()
    assert run.isVisible() and run._close_when_done
    assert wait(60, lambda: not run.isVisible())
    assert batch._run_button.isEnabled()
    assert "per_Nuclei_analysis_incomplete.csv" in run_files(run)


def test_data_pipeline_run(app):  # a run with every data step on 4 threads: every table against direct calculation
    need(app, "dsaved", "images_chosen")
    batch, pipeline, folder = app.batch, app.pipeline, app.folders["samples"]
    Dialogs.open_path = app.state["dsaved"]
    batch._load(); wait(0.1)
    Dialogs.folder = folder
    batch._select_images(); wait(0.1)
    batch._threads.setValue(4)
    assert batch._pipeline_path == app.state["dsaved"] and batch._run_button.isEnabled()
    batch._run_button.click()
    run = batch._run_window
    assert wait(600, lambda: not run._running and not run._saving)
    assert run._n_failed == 0 and len(run._durations) == len(SAMPLES)
    shot(run, "12_progress_data_done")
    # Nuclei's per-object tables (properties, foci per nucleus, morphology, colocalisation) are all in
    # per_Nuclei_analysis, and Foci's (properties, channel intensities) in per_Foci_analysis: not saved themselves;
    # their Summaries are
    assert run_files(run) == sorted([
        "per_Nuclei_analysis.csv", "per_Foci_analysis.csv", "per_Padded_analysis.csv", "per_Foci [1]_analysis.csv",
        "Summary_Foci_per_Nuclei.csv", "Summary_Colocalisation_Foci [1]_with_Foci_per_Nuclei.csv",
        "Foci_thresholds_per_Nuclei.csv", "Foci_histogram_per_Nuclei.csv", "run_log.txt", "data_pipeline.json"])
    # the same analysis called directly
    paths = pipeline.list_images(folder)
    names = [os.path.basename(p) for p in paths]
    assert names == [f"{s}.tif" for s in SAMPLES]  # natural order
    half = len(SAMPLES) // 2  # ctrl images, then drug A images
    direct = {}
    for path in paths:
        image = tifffile.imread(path)
        nuclei = app.module.nucleate(image[0], **NUCLEI)
        direct[os.path.basename(path)] = (image, nuclei, app.module.findfoci_combined(image[1], nuclei, **FOCI),
                                          app.module.findfoci_combined(image[1], nuclei, **FOCI_1))
    combined = read_csv(run_path(run, "per_Nuclei_analysis.csv"))
    morphology_columns = ["Area", "Perimeter", "Equivalent diameter", "Z slices", "Circularity", "Solidity",
                          "Extent", "Max length", "Min width", "Major axis", "Minor axis", "Aspect ratio"]
    assert combined[0] == (["File name", "Sample", "Object", "Nuclei size", "Nuclei sum intensity",
                            "Nuclei intensity per pixel", "Foci count", "Foci mean size", "Foci mean sum intensity",
                            "Foci [1] count", "Foci [1] mean size", "Foci [1] mean sum intensity"] + morphology_columns
                           + ["Foci [1] overlapping Foci", "% Foci [1] overlapping Foci", "Foci overlapping Foci [1]",
                              "% Foci overlapping Foci [1]"])  # each measurement once
    assert [int(r[3]) for r in combined[1:]] == np.concatenate([object_sizes(direct[n][1]) for n in names]).tolist()
    counts = {}
    for n in names:
        image, nuclei, foci, foci_1 = direct[n]
        rows = [r for r in combined[1:] if r[0] == n]
        counts[n] = foci_counts(foci, nuclei)
        assert [int(r[6]) for r in rows] == counts[n].tolist()
        assert [int(r[9]) for r in rows] == foci_counts(foci_1, nuclei).tolist()
        assert all(r[1] == ("ctrl" if n.startswith("ctrl") else "drug A") for r in rows)
    ctrl = np.concatenate([counts[n] for n in names[:half]])
    drug = np.concatenate([counts[n] for n in names[half:]])
    thresholds = read_csv(run_path(run, "Foci_thresholds_per_Nuclei.csv"))
    assert thresholds[0] == ["Sample", "n images", "n objects", "% with >= 1 Foci", "% with >= 5 Foci",
                             "% with >= 10 Foci"]
    assert thresholds[1][:3] == ["ctrl", str(half), str(len(ctrl))]
    assert np.allclose([float(v) for v in thresholds[1][3:]], [100 * np.mean(ctrl >= k) for k in (1, 5, 10)],
                       atol=1e-3)
    histogram = read_csv(run_path(run, "Foci_histogram_per_Nuclei.csv"))
    top = max(ctrl.max(), drug.max())
    assert histogram[0] == ["Foci count", "Nuclei ctrl", "Nuclei drug A", "% Nuclei ctrl", "% Nuclei drug A"]
    assert len(histogram) == top + 2
    assert [int(r[1]) for r in histogram[1:]] == np.bincount(ctrl, minlength=top + 1).tolist()
    assert [int(r[2]) for r in histogram[1:]] == np.bincount(drug, minlength=top + 1).tolist()
    image, nuclei, foci, foci_1 = direct[names[0]]
    areas = [int((nuclei == k).any(axis=0).sum()) for k in range(1, int(nuclei.max()) + 1) if (nuclei == k).any()]
    assert [int(r[12]) for r in combined[1:] if r[0] == names[0]] == areas  # Area
    overlapping = [f for f in range(1, int(foci_1.max()) + 1) if (foci[foci_1 == f] > 0).any()]
    assert sum(int(r[24]) for r in combined[1:] if r[0] == names[0]) == len(overlapping)
    summary = read_csv(run_path(run, "Summary_Foci_per_Nuclei.csv"))
    assert [r[0] for r in summary[1:]] == ["ctrl", "drug A"]
    assert abs(float(summary[1][5]) - np.mean(ctrl)) < 1e-3  # Foci count: each sample's mean
    coloc_summary = read_csv(run_path(run, "Summary_Colocalisation_Foci [1]_with_Foci_per_Nuclei.csv"))
    assert coloc_summary[0][:3] == ["Sample", "n images", "n objects"]
    assert [r[0] for r in coloc_summary[1:]] == ["ctrl", "drug A"]
    foci_combined = read_csv(run_path(run, "per_Foci_analysis.csv"))
    assert foci_combined[0] == ["File name", "Sample", "Object", "Nuclei object", "Foci size", "Foci sum intensity",
                                "Foci intensity per pixel", "Sum channel1 bgnorm", "Median channel1 bgnorm",
                                "Mean channel1 bgnorm"]
    want, owners = [], []  # background normalised mean of the first image's first 5 foci; each focus's nucleus
    for f in range(1, int(foci.max()) + 1):
        if (foci == f).any():
            o = nuclei[foci == f]
            o = o[o > 0]
            values, n = np.unique(o, return_counts=True)
            owners.append(str(int(values[np.argmax(n)])) if len(o) else "")
            if len(want) < 5:
                k = values[np.argmax(n)]
                want.append(image[1][foci == f].mean() - np.median(image[1][(nuclei == k) & (foci == 0)]))
    first = [r for r in foci_combined[1:] if r[0] == names[0]]
    assert [r[3] for r in first] == owners
    assert np.allclose([float(r[9]) for r in first[:5]], want, atol=1e-3)
    log = open(run_path(run, "run_log.txt")).read()
    assert f"Finished: {len(SAMPLES)} of {len(SAMPLES)}" in log and "8 tables saved" in log


# ------------------------------------------------------------------------------------------------ 2D and 5D images
def test_main_window_2d_and_5d(app, tmp_path):  # the panels on a time series and 2D images, by their files' axes
    need(app, "started")
    from conftest import make_image
    stack = make_image(7, (6, 512, 512), 6)  # (2, z, y, x)
    later = make_image(8, (6, 512, 512), 6)
    series = np.stack([stack, later])  # (t, c, z, y, x)
    paths = {"series": tmp_path / "series.ome.tif", "flat": tmp_path / "flat.ome.tif", "yx": tmp_path / "yx.tif"}
    tifffile.imwrite(paths["series"], series, ome=True, photometric="minisblack", metadata={"axes": "TCZYX"})
    tifffile.imwrite(paths["flat"], stack[:, 3], ome=True, photometric="minisblack", metadata={"axes": "CYX"})
    tifffile.imwrite(paths["yx"], stack[0, 3])
    fn, module, viewer = app.module.find_nuclei_widget, app.module, app.viewer
    settings = dict(threshold=200, min_size=500, max_size=1000000, remove_edges=False, split=0)

    def find_nuclei(layer, channel):  # Find nuclei clicked on a layer's channel -> the result layer's data
        fn.Image.value = layer.name
        fn.Channel.value = channel
        fn.Threshold.value, fn.Size.value = settings["threshold"], (settings["min_size"], settings["max_size"])
        fn.remove_edges.value, fn.Split.value = settings["remove_edges"], settings["split"]
        count = len(viewer.layers)
        fn()
        assert len(viewer.layers) == count + 1
        return np.asarray(viewer.layers[-1].data)

    def open_image(path):  # opens a file, and chooses it in Find nuclei's Image (which sets its Channel choices)
        layer = viewer.open(str(path))[0]
        fn.Image.value = layer.name
        wait(0.2)
        return layer

    series_layer = open_image(paths["series"])
    assert module.image_axes(series_layer) == "TCZYX" and list(fn.Channel.choices) == [0, 1]
    viewer.dims.set_current_step(0, 1)  # the second timepoint shown
    nuclei = find_nuclei(series_layer, 0)
    assert np.array_equal(nuclei, module.nucleate(later[0], **settings))  # that timepoint's channel 0, 3D
    flat_layer = open_image(paths["flat"])
    assert module.image_axes(flat_layer) == "CYX" and list(fn.Channel.choices) == [0, 1] and fn.Channel.enabled
    nuclei = find_nuclei(flat_layer, 1)
    assert nuclei.shape == (512, 512) and np.array_equal(nuclei, module.nucleate(stack[1, 3], **settings))
    yx_layer = open_image(paths["yx"])
    assert module.image_axes(yx_layer) == "YX" and list(fn.Channel.choices) == [0] and not fn.Channel.enabled
    nuclei = find_nuclei(yx_layer, 0)
    assert np.array_equal(nuclei, module.nucleate(stack[0, 3], **settings))
    # Find foci and Pad objects on the 2D results
    ff = app.module.find_foci_widget
    ff.Image.value, ff.Objects.value, ff.Channel.value = yx_layer.name, viewer.layers[-1].name, 0
    ff()
    assert np.asarray(viewer.layers[-1].data).shape == (512, 512)
    fp = app.module.pad_objects_widget
    fp.Objects.value = viewer.layers[-1].name
    fp()
    assert np.asarray(viewer.layers[-1].data).shape == (512, 512)
    for layer in list(viewer.layers)[1:]:  # as the tests before found it: the first image only
        viewer.layers.remove(layer)


def test_find_foci_whole_image(app):  # Find foci with Objects None: the whole image as one object; Batch too
    need(app, "started")
    module, viewer, pipeline = app.module, app.viewer, app.pipeline
    ff, fn, fp = module.find_foci_widget, module.find_nuclei_widget, module.pad_objects_widget
    keys = ("Channel", "Threshold", "Size", "bgnorm", "out_of_bounds", "Split")
    before = {key: getattr(ff, key).value for key in keys}  # put back at the end, for the tests after
    image = viewer.layers[0]
    assert len(viewer.layers) == 1 and list(ff.Objects.choices) == ["None"]
    assert ff.Objects.value is None and not ff.call_button.enabled  # nothing chosen: greyed out
    ff.Objects.value = "None"  # chosen by the user
    assert ff.call_button.enabled
    settings = dict(threshold=200, min_size=50, max_size=0, bgnorm=True, out_of_bounds=False, split=100)
    ff.Image.value, ff.Channel.value, ff.Threshold.value, ff.Size.value = image.name, 1, 200, (50, 0)
    ff.bgnorm.value, ff.out_of_bounds.value, ff.Split.value = True, False, 100
    ff(); wait(0.1)
    foci, volume = viewer.layers[-1], module.get_volume(image, 1)
    expected = module.findfoci_combined(volume, np.ones(volume.shape, np.uint16), **settings)
    assert expected.max() > 0 and np.array_equal(foci.data, expected)
    assert foci.metadata["analysis"].object_id is None  # no objects layer
    # a Batch analyse step: the same foci; its result has no parent, so no foci-per-object table; saved and read back
    step_settings = dict(Channel=1, Objects="None", Threshold=200, Size=(50, 0), bgnorm=True, out_of_bounds=False,
                         Split=100)
    assert np.array_equal(module._batch_find_foci(np.asarray(image.data), {}, step_settings), expected)
    foci_type = next(t for t in module.STEP_TYPES if t.key == "find_foci")
    path = os.path.join(app.work, "whole_image.json")
    pipeline.write_pipeline(path, [pipeline.Step(foci_type, "Foci", dict(pipeline.setting_defaults(foci_type),
                                                                         **step_settings))])
    steps, _ = pipeline.read_pipeline(path, app.batch._step_types)
    assert steps[0].settings["Objects"] == "None" and not pipeline.pipeline_problems(steps)
    layers = pipeline.result_layers(steps)
    assert layers["Foci"].parent is None
    assert not [table for table in pipeline._default_tables(layers) if table.key.startswith("Foci_per")]
    assert ff.Objects.value == "None" and list(ff.Objects.choices) == [foci.name, "None"]  # the user's choice kept
    # with nothing chosen, the first objects to search in become Objects' choice (a foci layer never does)
    viewer.layers.remove(foci)
    assert ff.Objects.value == "None"
    ff.Objects.native.setCurrentIndex(-1)  # nothing chosen (as at the start)
    app.module.update_buttons()
    assert not ff.call_button.enabled
    fn.Image.value, fn.Channel.value = image.name, 0
    fn(); wait(0.1)
    assert ff.Objects.value == viewer.layers[-1].name and list(ff.Objects.choices) == [ff.Objects.value, "None"]
    assert ff.call_button.enabled and fp.call_button.enabled
    for layer in list(viewer.layers)[1:]:  # as the tests before found it: the first image only
        viewer.layers.remove(layer)
    for key, value in before.items():
        getattr(ff, key).value = value


def grid_mouse(grid, action, row=None, column=None, where="well", modifiers=None):  # a mouse event on a plate grid
    from qtpy.QtCore import QEvent, QPointF, Qt
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtWidgets import QApplication
    x0, y0, cell = grid._geometry()
    point = {"well": lambda: QPointF(x0 + (column - 0.5) * cell, y0 + (row - 0.5) * cell),
             "column": lambda: QPointF(x0 + (column - 0.5) * cell, y0 / 2),
             "row": lambda: QPointF(x0 / 2, y0 + (row - 0.5) * cell),
             "all": lambda: QPointF(x0 / 2, y0 / 2)}[where]()
    kind = {"press": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove,
            "release": QEvent.Type.MouseButtonRelease}[action]
    button = Qt.MouseButton.NoButton if action == "move" else Qt.MouseButton.LeftButton
    buttons = Qt.MouseButton.NoButton if action == "release" else Qt.MouseButton.LeftButton
    event = QMouseEvent(kind, point, grid.mapToGlobal(point), button, buttons,
                        modifiers or Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(grid, event)


def grid_click(grid, row=None, column=None, where="well", modifiers=None):  # a click (press and release) on a grid
    grid_mouse(grid, "press", row, column, where, modifiers)
    grid_mouse(grid, "release", row, column, where, modifiers)


def type_into(box, text):  # types text into a line edit (replacing what is there) and presses Enter
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    box.selectAll()
    QTest.keyClicks(box, text)
    QTest.keyClick(box, Qt.Key.Key_Return)


def edit_layout(window, counts):  # the layout the tests make in the layout window, by mouse and keyboard
    """
    Plate A: column 1 'ctrl', column 2 'drug', row B part 2 '24h' (so B1 is 'ctrl_24h'), B2 excluded. Plate B renamed
    'Plate A'. Checks the selection on the way: a drag, Ctrl-click to add and to take away, a row, the corner.
    counts: the window's counts expected, as numbers of plates, wells and images used. Returns the window's Layout.
    """
    from qtpy.QtCore import Qt
    grid, parts = window._grid, window._parts
    assert window._title.text() == "Plate A: 4 wells imaged" and not parts[0].isEnabled()
    grid_click(grid, column=1, where="column")
    assert grid.selection == {"r01c01", "r02c01"} and parts[0].isEnabled()
    type_into(parts[0], "ctrl")
    grid_click(grid, column=2, where="column")
    type_into(parts[0], "drug")
    grid_click(grid, row=2, where="row")
    assert parts[0].text() == "" and parts[0].placeholderText() == "various"  # ctrl and drug
    type_into(parts[1], "24h")
    sent = []  # the selections the grid sends: only changes while dragging, not every move
    record = lambda: sent.append(set(grid.selection))
    grid.selection_changed.connect(record)
    grid_mouse(grid, "press", 1, 1)  # a drag from A1 to B2: the four imaged wells
    grid_mouse(grid, "move", 1, 1)  # still over A1: the selection is the same, so nothing is sent
    grid_mouse(grid, "move", 2, 2)
    grid_mouse(grid, "move", 2, 2)
    grid_mouse(grid, "release", 2, 2)
    grid.selection_changed.disconnect(record)
    assert grid.selection == {"r01c01", "r01c02", "r02c01", "r02c02"}
    assert sent == [{"r01c01"}, {"r01c01", "r01c02", "r02c01", "r02c02"}]
    grid_click(grid, 1, 1)
    grid_click(grid, 2, 2, modifiers=Qt.KeyboardModifier.ControlModifier)  # Ctrl-click adds
    assert grid.selection == {"r01c01", "r02c02"}
    grid_click(grid, 1, 1, modifiers=Qt.KeyboardModifier.ControlModifier)  # and takes away
    grid_click(grid, 5, 5, modifiers=Qt.KeyboardModifier.ControlModifier)  # a well not imaged: nothing
    assert grid.selection == {"r02c02"} and window._exclude_button.text() == "Exclude"
    window._exclude_button.click()
    assert window._exclude_button.text() == "Include"
    grid_click(grid, where="all")
    assert grid.selection == {"r01c01", "r01c02", "r02c01", "r02c02"}
    assert window._counts.text() == "Used: {} plates, {} wells, {} images (1 well excluded)".format(*counts)
    header_t = next(header for header, plate in window._plate_headers if plate.name == "Time")
    header_t.click()  # no well selected: Exclude all, for the whole plate; its name then red
    assert window._exclude_button.text() == "Exclude all" and "#e5534b" not in header_t.styleSheet()
    window._exclude_button.click()
    assert window._exclude_button.text() == "Include all" and "#e5534b" in header_t.styleSheet()
    window._exclude_button.click()
    assert window._exclude_button.text() == "Exclude all" and "#e5534b" not in header_t.styleSheet()
    header_b = next(header for header, plate in window._plate_headers if plate.name == "Plate B")
    header_b.click()
    assert window._title.text() == "Plate B: 1 well imaged" and not grid.selection
    type_into(window._plate_name, "Plate A")
    names = [header.text() for header, _ in window._plate_headers]
    assert names[:2] == ["Plate A (2026-12-01 10:00)", "Plate A (2026-12-02 11:30)"]  # same names: times added
    return window._layout


def check_layout_file(path, guid_a, guid_b):  # the file edit_layout's layout is saved as
    rows = read_csv(path)
    assert rows[0] == ["Plate", "Plate A", "Measurement", guid_a]
    assert rows[2][:4] == ["A", "ctrl", "drug", ""] and rows[3][:4] == ["B", "ctrl_24h", "", ""]
    title_b = rows.index(["Plate", "Plate A", "Measurement", guid_b])
    assert rows[title_b + 3][3] == "r02c03"


# ------------------------------------------------------------------------------------------------ harmony archive
def test_harmony_archive_options(app, harmony_archive, tmp_path):  # ticking, choosing an archive, making a layout
    need(app, "image_run")
    batch = app.batch
    archive, _ = harmony_archive
    Dialogs.open_path = app.state["saved"]
    batch._load(); wait(0.1)
    # View images in the archive options' place until ticked; only one shown, Run! straight under it (no gap)
    grid_spacing = batch.native.layout().verticalSpacing()

    def straight_above_run(widget):  # widget shown, Run! the grid's spacing below it, the panel never stretched
        # (a part that grows vertically would take a tall dock's spare height: a gap above Run!, as in 0.2.7rc1)
        from qtpy.QtCore import Qt
        stretches = bool(batch.native.layout().expandingDirections() & Qt.Orientation.Vertical)
        return widget.isVisibleTo(batch.native) and not stretches and \
            batch._run_button.y() - widget.geometry().bottom() - 1 == grid_spacing

    assert straight_above_run(batch._view_button) and not batch._options.isVisibleTo(batch.native)
    batch._view_button.click(); wait(0.1)
    assert batch._images_window.isVisible()
    # the folder chosen is one of .tif images: no archive, so Run! is disabled while ticked
    choice = batch._archive
    batch._harmony_box.setChecked(True)
    assert wait(30, lambda: not choice.reading)
    wait(0.1)
    assert straight_above_run(batch._options) and not batch._view_button.isVisibleTo(batch.native)
    assert not batch._run_button.isEnabled() and not batch._images_window.isVisible()
    assert batch._images_label.text() == "Not a usable Harmony archive"
    assert not batch._edit_layout.isEnabled()  # no archive yet
    Dialogs.folder = os.path.join(archive, "hs")
    batch._select_images()
    # the progress only (a long folder name would hide it): no folder name
    assert batch._images_label.text().startswith("Reading archive...") and not batch._run_button.isEnabled()
    assert "hs" not in batch._images_label.text()
    assert wait(30, lambda: not choice.reading)
    wait(0.1)
    assert batch._images_label.text() == "3 plates, 6 wells, 11 images" and batch._run_button.isEnabled()
    assert batch._images_label.toolTip() == archive
    batch._edit_layout.click(); wait(0.3)
    window = choice._window
    edit_layout(window, (3, 5, 10))  # each timepoint counts as an image
    grid_click(window._grid, row=2, where="row")  # Plate B is shown: its row B
    window._exclude_button.click()
    assert window._counts.text() == "Used: 2 plates, 4 wells, 7 images (2 wells excluded)"
    window._exclude_button.click()  # Include: Plate B back (its missing plane is then logged in the run)
    assert window._exclude_button.text() == "Exclude"
    shot(window, "13_layout_window")
    Dialogs.save_path = str(tmp_path / "layout.csv")
    window._save(); wait(0.3)
    guid_a, guid_b = (plate[0] for plate in PLATES[:2])
    rows = read_csv(Dialogs.save_path)
    assert rows[2][:4] == ["A", "ctrl", "drug", ""] and rows[3][:4] == ["B", "ctrl_24h", "", ""]
    assert batch._layout_label.text() == "Layout: layout.csv"
    assert batch._images_label.text() == "3 plates, 5 wells, 10 images"  # what the layout uses
    summary = choice._summary
    shot(summary, "14_layout_summary")
    rows = [[summary.table.item(i, j).text() for j in range(4)] for i in range(summary.table.rowCount())]
    assert rows == [["Plate A", "ctrl", "1", "2"], ["Plate A", "drug", "1", "2"], ["Plate A", "ctrl_24h", "1", "1"],
                    ["Plate A", "r02c03", "1", "3"], ["Time", "r03c01", "1", "2"]]
    shot(batch.native, "15_batch_panel_harmony")
    # unticked, the same folder is read for .tif images (hs has none, so a hint), and the archive options greyed out
    batch._harmony_box.setChecked(False); wait(0.1)
    assert batch._images_label.text() == "A Harmony archive? Tick Harmony archive"
    assert not batch._run_button.isEnabled() and straight_above_run(batch._view_button)
    assert not batch._view_button.isEnabled()  # hs has no .tif images
    batch._harmony_box.setChecked(True)
    assert wait(30, lambda: not choice.reading)  # read again from the cache: quick
    wait(0.1)
    assert batch._run_button.isEnabled() and batch._images_label.text() == "3 plates, 5 wells, 10 images"
    assert choice.layout_path == Dialogs.save_path  # the same archive: its layout kept
    app.state["archive_chosen"] = True


def test_harmony_archive_run(app, harmony_archive, monkeypatch):  # a run on the archive's fields, against direct calls
    need(app, "archive_chosen")
    batch = app.batch
    archive, _ = harmony_archive
    searches = searched_for(app, monkeypatch)
    batch._threads.setValue(3)
    batch._run_button.click()
    assert not searches  # the measurements found when the archive was chosen: no search on the main thread
    run = batch._run_window
    assert wait(300, lambda: not run._running and not run._saving), "run didn't finish"
    shot(run, "16_progress_harmony_done")
    assert run._n_failed == 0 and len(run._durations) == 10
    assert run._output.folder == os.path.join(archive, "test_pipeline")  # in the archive folder, next to hs
    log = run._log.toPlainText()
    source = app.pipeline.harmony.HarmonySource(archive, batch._archive.layout_path)
    assert [os.path.basename(p) for p in source.images] == [
        "ctrl_Plate A_1.tiff", "ctrl_Plate A_2.tiff", "drug_Plate A_1.tiff", "drug_Plate A_2.tiff",
        "ctrl_24h_Plate A_1.tiff", "r02c03_Plate A_1.tiff", "r02c03_Plate A_2.tiff", "r02c03_Plate A_3.tiff",
        "r03c01_Time_t1_1.tiff", "r03c01_Time_t2_1.tiff"]
    for path in source.images:  # the same analysis called directly on each field, read from its planes
        image, notes = source.read(path)
        nuclei = app.module.nucleate(image[0], **NUCLEI)
        foci = app.module.findfoci_combined(image[1], nuclei, **FOCI)
        padded = app.module.pad_objects(nuclei, 5, True)
        line = [l for l in log.splitlines() if l.startswith(os.path.basename(path))]
        assert line and line[0].endswith(f"Nuclei {nuclei.max()}, Foci {foci.max()}, Padded {padded.max()}"
                                         + "".join(f"   {note}" for note in notes)), line
    assert "1 plane not found, read blank" in next(l for l in log.splitlines() if l.startswith("r02c03_Plate A_2"))
    assert "Finished: 10 of 10 images analysed, 1 with planes not found (read blank: see above)" in log
    run_log = open(run_path(run, "run_log.txt"), encoding="utf-8").read()
    assert f"Harmony archive: {archive}" in run_log and "Flatfield correction: on" in run_log
    assert f"Layout: {batch._archive.layout_path}" in run_log
    summary = read_csv(run_path(run, "Summary_Foci_per_Nuclei.csv"))
    assert [row[:2] for row in summary[1:]] == [["ctrl_Plate A", "2"], ["drug_Plate A", "2"],
                                                ["ctrl_24h_Plate A", "1"], ["r02c03_Plate A", "3"],
                                                ["r03c01_Time_t1", "1"], ["r03c01_Time_t2", "1"]]
    batch._harmony_box.setChecked(False); wait(0.1)  # as the tests before found it

# ------------------------------------------------------------------------------------------------ harmony compile
# (after the Harmony archive tests)
def test_harmony_layout_window(app, harmony_archive, tmp_path):  # the archive chosen; a layout made, saved and loaded
    need(app, "image_run")
    panel, choice = app.compile, app.compile._archive
    archive, _ = harmony_archive
    assert not panel._compile_button.isEnabled() and not panel._edit.isEnabled()
    Dialogs.folder = os.path.join(archive, "hs")  # its hs folder: the archive is still the folder above it
    app.errors.clear()
    panel._select_archive()
    assert panel._archive_label.text().startswith("Reading archive...") or not choice.reading  # in the background
    assert wait(30, lambda: not choice.reading), "archive not read"
    wait(0.1)
    # what the layout uses (no layout: every well); images: the files Compile! writes, a field each
    assert choice.folder == archive and panel._archive_label.text() == "3 plates, 6 wells, 10 images"
    assert panel._archive_label.toolTip() == archive
    assert any("fewer than 2 fields" in message for _, message in app.errors)  # the archive's warnings
    assert panel._compile_button.isEnabled() and panel._layout_label.text() == "No layout: every well, Harmony's names"
    # the output folder: the archive folder until another is chosen
    assert panel.output_folder() == archive and panel._output_label.text() == archive
    assert panel._output_button.isEnabled()
    # a folder that isn't a usable archive: the reasons, and the archive chosen before kept
    broken = tmp_path / "broken" / "hs" / "a-1-2"
    os.makedirs(broken / "images")
    (broken / "a-1.kw.txt").write_text('Version\n{"OBJECTTYPE": "MEASUREMENT", "PLATENAME": "P"}')
    Dialogs.folder = str(tmp_path / "broken")
    app.errors.clear()
    panel._select_archive()
    assert wait(30, lambda: not choice.reading)
    wait(0.1)
    message = app.errors[-1][1]
    assert "no images/index.xml" in message and "The archive chosen before (archive) is kept" in message
    assert choice.folder == archive and panel._archive_label.text() == "3 plates, 6 wells, 10 images"
    # Compile! with no layout: the question first (Cancel: nothing compiled)
    Messages.log.clear()
    Messages.answer = Messages.StandardButton.Cancel
    panel._compile_button.click(); wait(0.1)
    Messages.answer = None
    assert Messages.log and Messages.log[-1][0] == "question" and "no layout" in Messages.log[-1][1]
    assert "every well of the archive will be compiled" in Messages.log[-1][2] and panel._run_window is None
    panel._edit.click(); wait(0.3)
    window = choice._window
    assert window.isVisible()
    edit_layout(window, (3, 5, 9))
    shot(window, "13_layout_window")
    assert panel._layout_label.text() == "No layout: every well, Harmony's names"  # not saved: not used
    Dialogs.save_path = str(tmp_path / "layout.csv")
    window._save(); wait(0.3)
    assert panel._layout_label.text() == "Layout: layout.csv" and window.windowTitle() == "Layout: layout.csv"
    assert choice.layout_path == Dialogs.save_path
    guid_a, guid_b = (plate[0] for plate in PLATES[:2])
    check_layout_file(Dialogs.save_path, guid_a, guid_b)
    summary = choice._summary
    assert summary.isVisible()
    shot(summary, "14_layout_summary")
    rows = [[summary.table.item(i, j).text() for j in range(4)] for i in range(summary.table.rowCount())]
    assert rows == [["Plate A", "ctrl", "1", "2"], ["Plate A", "drug", "1", "2"], ["Plate A", "ctrl_24h", "1", "1"],
                    ["Plate A", "r02c03", "1", "3"], ["Time", "r03c01", "1", "1"]]
    # the file edited by hand, then loaded in the main window: the layout window shows it too
    file_rows = read_csv(Dialogs.save_path)
    file_rows[2][2] = "drug_1uM"
    with open(Dialogs.save_path, "w", newline="", encoding="utf-8-sig") as file:
        csv.writer(file).writerows(file_rows)
    Dialogs.open_path = Dialogs.save_path
    panel._load.click(); wait(0.2)
    assert window._layout.parts[(guid_a, "r01c02")] == ["drug", "1uM", "", ""]
    assert choice._summary is not summary and choice._summary.table.item(1, 1).text() == "drug_1uM"
    from qtpy.QtWidgets import QPushButton
    close = [b for b in window.findChildren(QPushButton) if b.text() == "Close"]
    close[0].click(); wait(0.1)
    assert not window.isVisible()  # Close hides it; Edit layout shows it again as it was
    panel._edit.click(); wait(0.2)
    assert window.isVisible() and choice._window is window
    app.state["layout"] = Dialogs.save_path


def test_harmony_view_image(app, harmony_archive):  # View image: the selected wells' images, one added to napari
    need(app, "layout")
    from qtpy.QtCore import Qt
    from immersa import immersa_harmony_tools as H
    window, viewer, grid = app.compile._archive._window, app.viewer, app.compile._archive._window._grid
    box, add = window._view_box, window._view_button
    labels = lambda: [box.itemText(i) for i in range(box.count())]

    def names_of(well):  # catalogue's image names of a well's fields (as compiled), from their planes' file names
        return [f.name[:-len(".tiff")] for f in H.catalogue(window.plates, window._layout)
                if os.path.basename(next(p for p in f.planes[0][0] if p)).startswith(well)]

    def added(index, ndim):  # Add on the entry at index: waits for its layer; checks it against the field read
        box.setCurrentIndex(index)
        name = window._view_entries[index][1]
        before = len(viewer.layers)
        add.click()
        assert wait(30, lambda: len(viewer.layers) > before), "image not added"
        layer = viewer.layers[-1]
        assert layer.name == name and layer.data.ndim == ndim and add.text() == "Add" and add.isEnabled()
        looks = layer.metadata["channel_looks"]["looks"]  # its channels' own looks (group 14), shown on channel 0
        assert len(looks) == layer.data.shape[-4] and tuple(layer.contrast_limits) == looks[0].contrast_limits
        return layer

    window._plate_headers[0][0].click(); wait(0.1)  # Plate A, nothing selected: nothing to view
    assert box.count() == 0 and not add.isEnabled()
    grid_click(grid, 1, 1)
    grid_click(grid, 2, 2, modifiers=Qt.KeyboardModifier.ControlModifier)  # and B2, excluded
    assert labels() == ["A1_1", "A1_2", "B2_1"]  # short: well and number
    red = box.itemData(2, Qt.ItemDataRole.ForegroundRole)
    assert red is not None and red.name() == "#e5534b" and box.itemData(0, Qt.ItemDataRole.ForegroundRole) is None
    tips = [box.itemData(i, Qt.ItemDataRole.ToolTipRole) for i in range(box.count())]
    assert tips[:2] == names_of("r01c01") == ["ctrl_Plate A_1", "ctrl_Plate A_2"]  # the names, as compiled
    assert tips[2].endswith("_Plate A field 1 (excluded)")
    shot(window, "13b_layout_view_image")
    layer = added(1, 4)  # (channel, z, y, x), flatfield corrected as analysed
    # the plates as Run! reads them, with their profiles (the window's are read without): the same array; without
    # the profiles, a different one (so the view is corrected)
    corrected = [H._flatfield_profiles(os.path.dirname(p.images_dir), p)[0] for p in window.plates]
    field, raw = (next(f for f in H.catalogue(plates, window._layout, flatfield=True)
                       if f.name == "ctrl_Plate A_2.tiff") for plates in (corrected, window.plates))
    assert np.array_equal(layer.data, H.read_field(field, H.FlatfieldMaps())[0][0])
    assert not np.array_equal(layer.data, H.read_field(raw, H.FlatfieldMaps())[0][0])
    assert layer.name in list(app.module.find_nuclei_widget.Image.choices)  # the panels can analyse it
    added(2, 4)  # an excluded well's image can be viewed too
    window._plate_headers[1][0].click(); wait(0.1)  # Plate B (named Plate A): field 2 has a plane missing
    grid_click(grid, 2, 3)
    assert labels() == ["B3_1", "B3_2", "B3_3"]
    assert window._view_entries[1][1] == names_of("r02c03")[1] == "r02c03_Plate A_2"
    app.errors.clear()
    added(1, 4)
    assert any("1 plane not found in the archive, shown blank" in message for _, message in app.errors)
    window._plate_headers[2][0].click(); wait(0.1)  # Time: every timepoint, as one 5D layer
    grid_click(grid, 3, 1)
    assert labels() == ["C1_1"] and box.itemData(0, Qt.ItemDataRole.ToolTipRole) == "r03c01_Time_1, 2 timepoints"
    assert added(0, 5).data.shape[0] == 2
    for layer in list(viewer.layers)[1:]:  # as the tests before found it: the first image only
        viewer.layers.remove(layer)


def test_harmony_several_plates(app):  # Ctrl / Shift-click plates: one grid; names and Exclude on each plate
    need(app, "layout")
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from immersa import immersa_harmony_tools as H
    plates = app.compile._archive.plates
    window = H.LayoutWindow(plates, H.default_layout(plates), False, lambda *args: None, app.work,
                            on_view=lambda *args: None)  # a window of its own: no saved layout is changed
    window.show(); wait(0.2)
    (head_a, a), (head_b, b), (head_t, t) = window._plate_headers
    grid, layout = window._grid, window._layout
    ctrl, shift = Qt.KeyboardModifier.ControlModifier, Qt.KeyboardModifier.ShiftModifier
    QTest.mouseClick(head_b, Qt.MouseButton.LeftButton, ctrl); wait(0.1)  # Plate A was selected: now A and B
    assert window._plates == [a, b] and head_a.isChecked() and head_b.isChecked() and not head_t.isChecked()
    assert window._title.text() == "2 plates: 5 wells imaged" and (grid.rows, grid.columns) == (16, 24)
    assert not window._view_button.isEnabled() and "Select one plate" in window._view_box.toolTip()
    grid_click(grid, row=2, where="row")  # row B: A's B1 and B2, and B's B3
    assert grid.selection == {"r02c01", "r02c02", "r02c03"}
    type_into(window._parts[0], "treated")
    shot(window, "13c_layout_several_plates")
    assert all(layout.parts[(p.guid, w)][0] == "treated" for p, w in ((a, "r02c01"), (a, "r02c02"), (b, "r02c03")))
    assert (a.guid, "r02c03") not in layout.parts and layout.parts[(a.guid, "r01c01")][0] == ""  # only those
    assert window._plate_name.text() == "" and window._plate_name.placeholderText() == "various"
    type_into(window._plate_name, "Shared")
    assert layout.plate_names[a.guid] == layout.plate_names[b.guid] == "Shared" != layout.plate_names[t.guid]
    grid_click(grid, 2, 3)  # B3: only Plate B imaged it
    window._exclude_button.click()
    assert layout.excluded == {(b.guid, "r02c03")}
    grid.selection = set(); grid.selection_changed.emit()  # no well selected: Exclude all, for both plates
    assert window._exclude_button.text() == "Exclude all"
    window._exclude_button.click()
    assert layout.excluded == {(p.guid, w) for p in (a, b) for w in p.wells}
    QTest.mouseClick(head_t, Qt.MouseButton.LeftButton, shift); wait(0.1)  # from B, the plate last clicked, to Time
    assert window._plates == [b, t]
    QTest.mouseClick(head_b, Qt.MouseButton.LeftButton, ctrl); wait(0.1)  # Ctrl-click takes one out...
    QTest.mouseClick(head_t, Qt.MouseButton.LeftButton, ctrl); wait(0.1)  # ...but the last stays
    assert window._plates == [t] and window._title.text() == "Time: 1 well imaged"
    QTest.mouseClick(head_a, Qt.MouseButton.LeftButton); wait(0.1)  # a plain click: only that plate, nothing selected
    assert window._plates == [a] and not grid.selection
    # plates sharing wells: a well excluded on one of them only (drawn with a red ring); named differently
    from dataclasses import replace
    twin = replace(a, guid="twin")
    shared = H.Layout({a.guid: "A", "twin": "A"}, {(a.guid, "r01c01"): ["ctrl", "", "", ""]}, {("twin", "r01c01")})
    grid.set_plates([a, twin], shared)
    assert grid._excluded("r01c01") == ([a, twin], 1) and grid._excluded("r01c02") == ([a, twin], 0)
    grid.grab()  # drawn without error
    window.close()


def test_harmony_compile(app, harmony_archive, monkeypatch, tmp_path):  # the archive compiled with the layout
    need(app, "layout")
    # low from the first check on (as the compile starts: a fast compile may end before a later one): warned once
    warnings = iter(["memory is low (test)"])
    monkeypatch.setattr(app.pipeline.harmony, "memory_warning", lambda items="files": next(warnings, "memory is low"))
    panel, batch = app.compile, app.batch
    archive, stacks = harmony_archive
    hs = str(tmp_path / "compiled")  # the output folder chosen: the files go there, not in the archive's folder
    os.makedirs(hs)
    Dialogs.folder = hs
    panel._output_button.click(); wait(0.1)
    assert panel.output_folder() == hs and panel._output_label.text() == hs
    assert panel._output_label.toolTip() == f"Compiled images are saved in {hs}"
    panel._threads.setValue(2)
    searches = searched_for(app, monkeypatch)
    panel._compile_button.click()
    assert not searches  # the measurements found when the archive was chosen: no search on the main thread
    run = panel._run_window
    assert not panel._compile_button.isEnabled() and panel._compile_button.text() == "Compiling..."
    assert wait(120, lambda: not run._running), "compile didn't finish"
    shot(run, "15_harmony_compile_done")
    names = ["ctrl_Plate A_1.tiff", "ctrl_Plate A_2.tiff", "drug_1uM_Plate A_1.tiff", "drug_1uM_Plate A_2.tiff",
             "ctrl_24h_Plate A_1.tiff", "r02c03_Plate A_1.tiff", "r02c03_Plate A_2.tiff", "r02c03_Plate A_3.tiff",
             "r03c01_Time_1.tiff"]
    files = [name for name in os.listdir(hs) if os.path.isfile(os.path.join(hs, name))]
    logs = [name for name in files if not name.endswith(".tiff")]
    assert sorted(set(files) - set(logs)) == sorted(names) and len(logs) == 1
    assert re.fullmatch(r"harmony_compile_log_[\d_-]+\.txt", logs[0])
    log = open(os.path.join(hs, logs[0]), encoding="utf-8").read()
    assert f"Archive: {archive}" in log and "Layout: " + app.state["layout"] in log
    assert "Warning: Plate Plate A: 2 wells have fewer than 2 fields" in log
    assert re.search(r"r02c03_Plate A_2.tiff   [\d.]+ s   1 plane not found, written blank", log)
    assert "Finished: 9 of 9 files written, 1 with blank planes" in log
    assert log.count("WARNING: memory is low") == 1 and "WARNING: memory is low (test)" in log
    guid_a = PLATES[0][0]  # always flatfield corrected: close to the planes as written, not the same
    compiled, raw = tifffile.imread(os.path.join(hs, "ctrl_Plate A_2.tiff")), stacks[(guid_a, "r01c01", 2, 1)]
    assert compiled.shape == raw.shape and not np.array_equal(compiled, raw)
    assert np.abs(compiled.astype(int) - raw).max() < 30
    # the output folder is now Batch analyse's image folder: the time series gives an image per timepoint
    assert panel._compile_button.isEnabled() and panel._compile_button.text() == "Compile!"
    assert batch._image_folder == hs and batch._images_label.text() == "10 images from 9 files"
    shot(app.viewer.window._qt_window, "16_harmony_panel")
    assert not any(name.endswith(".tiff") for name in os.listdir(archive))  # none in the archive's folder
    # Compile! again into the same folder: a popup first (Cancel: nothing written; Overwrite: compiled again)
    asked, answers = [], [False, True]
    monkeypatch.setattr(app.pipeline.harmony, "_ask", lambda parent, title, text, action:
                        asked.append((title, text, action)) or answers.pop(0))
    panel._compile_button.click(); wait(0.1)
    assert asked == [("Harmony compile: overwrite files?", "WARNING: 9 files in the output folder will be overwritten.",
                      "Overwrite")] and panel._run_window is run and not panel._running
    panel._compile_button.click()
    again = panel._run_window
    assert len(asked) == 2 and again is not run
    assert wait(120, lambda: not again._running), "compile didn't finish"
    assert again._n_failed == 0 and batch._image_folder == hs
    app.state["compiled"] = hs


def test_batch_on_compiled(app, harmony_archive):  # the pipeline run on the compiled files: a sample per well name
    need(app, "compiled")
    batch = app.batch
    _, stacks = harmony_archive
    # a compile ending while Harmony archive is ticked: unticked, as the compiled files are .tif images
    batch._harmony_box.setChecked(True)
    assert wait(30, lambda: not batch._archive.reading)
    batch.set_image_folder(app.state["compiled"]); wait(0.1)
    assert not batch._harmony_box.isChecked() and batch._images_label.text() == "10 images from 9 files"
    Dialogs.open_path = app.state["saved"]
    batch._load(); wait(0.1)
    batch._run_button.click()
    run = batch._run_window
    assert wait(300, lambda: not run._running and not run._saving), "run didn't finish"
    assert run._n_failed == 0 and len(run._durations) == 10
    summary = read_csv(run_path(run, "Summary_Foci_per_Nuclei.csv"))
    assert [row[:2] for row in summary[1:]] == [["ctrl_24h_Plate A", "1"], ["ctrl_Plate A", "2"],  # natural order
                                                ["drug_1uM_Plate A", "2"], ["r02c03_Plate A", "3"],
                                                ["r03c01_Time_t1", "1"], ["r03c01_Time_t2", "1"]]
    per = read_csv(run_path(run, "per_Nuclei_analysis.csv"))
    assert per[0][6] == "Foci count"
    image = tifffile.imread(os.path.join(app.state["compiled"], "r03c01_Time_1.tiff"))[1]  # its second timepoint
    nuclei = app.module.nucleate(image[0], **NUCLEI)
    foci = app.module.findfoci_combined(image[1], nuclei, **FOCI)
    rows = [row for row in per[1:] if row[0] == "r03c01_Time_1.tiff [t2]"]
    assert [int(row[6]) for row in rows] == foci_counts(foci, nuclei).tolist() and rows[0][1] == "r03c01_Time_t2"


def test_slow_archive_read(app, harmony_archive, monkeypatch):  # a slow search and read: progress; result by the timer
    need(app, "started")
    harmony, batch = app.pipeline.harmony, app.batch
    real_find, real_read = harmony.find_archives, harmony._read_measurements

    def slow_find(folder, progress=None):  # as many folders on a network drive: 40 searched, 1 found
        progress(40, 1)
        time.sleep(1.5)
        return real_find(folder)

    def slow_read(found, flatfield=False, progress=None):  # as a big archive on a network drive: on plate 2 of 3
        progress(1, 3)
        time.sleep(1.5)
        return real_read(found, flatfield)

    monkeypatch.setattr(harmony, "find_archives", slow_find)
    monkeypatch.setattr(harmony, "_read_measurements", slow_read)
    choice = harmony.ArchiveChoice(batch.native, "Test", True)
    choice.choose(os.path.join(harmony_archive[0], "hs"))  # 'archive' in the text is not the folder's name
    wait(1.0)  # searching, in the same place as the reading after it
    assert choice.reading_text() == "Searching for archives... 40 folders, 1 found, 1 s", choice.reading_text()
    wait(1.5)
    assert re.fullmatch(r"Reading archive\.\.\. plate 2 of 3, [23] s", choice.reading_text()), choice.reading_text()
    assert choice.reading and not choice.folder
    # nothing else happens in the app: the result is still taken in, by the timer
    assert wait(10, lambda: not choice.reading) and choice.folder == harmony_archive[0]
    assert choice.reading_text() == "" and not choice._timer.isActive()


def test_damaged_index_popup(app, harmony_archive, tmp_path, monkeypatch):  # data after an index's end: asked once
    need(app, "started")  # Cancel, Repair, and a repair that fails
    harmony, batch = app.pipeline.harmony, app.batch
    asked, answers = [], []

    def ask(parent, title, text, action):  # the popup: recorded, answered with the next of answers
        asked.append((title, text, action))
        return answers.pop(0)

    monkeypatch.setattr(harmony, "_ask", ask)
    guid_b = PLATES[1][0]
    for case in ("cancel", "repair", "fails"):
        indexes = copy_metadata(harmony_archive[0], tmp_path / case)
        whole = open(indexes[guid_b], "rb").read()
        open(indexes[guid_b], "wb").write(whole + b'="m">1</PositionZ></Image></Images></EvaluationInputData>')
        answers[:], asked[:] = [case != "cancel"], []
        if case == "fails":
            def no_space(damaged):  # e.g. a full or read-only drive
                raise OSError("no space left on device")
            monkeypatch.setattr(harmony, "repair_index", no_space)
        choice = harmony.ArchiveChoice(batch.native, "Test", True)
        choice.choose(str(tmp_path / case))
        assert wait(10, lambda: not choice.reading) and choice.folder == str(tmp_path / case)
        assert len(asked) == 1 and not answers  # asked once, also after a repair that failed
        title, text, action = asked[0]
        assert (title, action) == ("Test: damaged index files", "Repair")
        assert text == ("1 plate can't be read because its index.xml is damaged:\n\n\u2022 Plate B\n\n"
                        "Repair it? The original is kept as a backup.")
        names = sorted(plate.name for plate in choice.plates)
        if case == "repair":
            assert names == ["Plate A", "Plate B", "Time"] and open(indexes[guid_b], "rb").read() == whole
            assert os.path.exists(indexes[guid_b] + ".damaged")
            assert not any(isinstance(w, harmony.DamagedIndex) for w in choice.warnings)
        else:
            assert names == ["Plate A", "Time"] and not os.path.exists(indexes[guid_b] + ".damaged")
            assert any(isinstance(w, harmony.DamagedIndex) for w in choice.warnings)
        if case == "fails":
            assert f"Plate Plate B ({guid_b}): {indexes[guid_b]} couldn't be repaired (no space left on device)" \
                in choice.warnings
    # several plates: listed by name, with the GUID only where two share a name; past REPAIRS_LISTED, counted
    names = ["A", "B", "A"] + list("CDEFGHIJK")
    damaged = [harmony.DamagedIndex("", "", 1, 1, name, f"g{i}") for i, name in enumerate(names)]
    answers[:], asked[:] = [False], []
    assert not choice._ask_repair(damaged)
    listed = "".join(f"\u2022 {name}\n" for name in ["A (g0)", "B", "A (g2)"] + list("CDEFGHI"))
    assert asked[0][1] == ("12 plates can't be read because their index.xml is damaged:\n\n" + listed
                           + "\u2022 and 2 more\n\nRepair them? The originals are kept as backups.")


def test_output_folder(app, harmony_archive, tmp_path):  # Output folder: the archive's until one is chosen, then kept
    need(app, "started")
    archive, other, chosen = harmony_archive[0], str(tmp_path / "other"), str(tmp_path / "out")
    copy_metadata(archive, other)  # a second archive (its kw.txt and index files: enough to read it)
    os.makedirs(chosen)
    panel = app.pipeline.harmony.CompilePanel(lambda folder: None)

    def choose(folder):  # Select archive, as its button does; waits for the read
        panel._archive.choose(folder)
        assert wait(10, lambda: not panel._archive.reading) and panel._archive.folder == folder

    choose(archive)
    assert panel.output_folder() == archive  # the default: the archive's folder
    assert panel._output_label.toolTip() == f"Compiled images are saved in {archive} (the archive's folder)"
    choose(other)  # another archive: the default follows it
    assert panel.output_folder() == other and panel._output_label.text() == other
    Dialogs.folder = chosen
    panel._output_button.click(); wait(0.1)
    assert panel.output_folder() == chosen
    for folder in (archive, other):  # a folder chosen is kept, whichever archive is chosen
        choose(folder)
        assert panel.output_folder() == chosen and panel._output_label.text() == chosen



def test_side_sliders(app, tmp_path):  # z and timepoint sliders upright left of the image; channels' under it
    need(app, "started")
    from qtpy.QtCore import QPoint, Qt
    from qtpy.QtTest import QTest
    from conftest import make_image
    viewer, sliders = app.viewer, app.module.side_sliders
    assert sliders is not None, "the sliders stayed under the image"
    dims, column = sliders.dims, sliders.column
    rows = dims.slider_widgets
    assert viewer.dims.ndim == 4 and app.module.image_axes(viewer.layers[0]) == "CZYX"  # the first test image
    channel, z = rows[0], rows[1]
    assert channel.parentWidget() is dims and channel.slider.orientation() == Qt.Orientation.Horizontal
    assert z.parentWidget() is column and z.slider.orientation() == Qt.Orientation.Vertical
    assert z.slider.invertedAppearance() and dims.minimumHeight() == dims.SLIDERHEIGHT  # one row under the image
    canvas = viewer.window._qt_viewer.canvas.native
    window = viewer.window._qt_window
    assert column.mapTo(window, QPoint(0, 0)).x() < canvas.mapTo(window, QPoint(0, 0)).x()  # left of the image
    shot(window, "02b_side_sliders")
    # the same behaviour as napari's: sliding, the step shown, typing a slice, click-to-jump (0 at the bottom), play
    z.slider.setValue(3); wait(0.05)
    assert viewer.dims.current_step[1] == 3
    viewer.dims.set_current_step(1, 5); wait(0.05)
    assert z.slider.value() == 5
    type_into(z.curslice_label, "2")
    assert viewer.dims.current_step[1] == 2
    from qtpy.QtWidgets import QStyle, QStyleOptionSlider
    option = QStyleOptionSlider()
    z.slider.initStyleOption(option)
    groove = z.slider.style().subControlRect(QStyle.ComplexControl.CC_ScrollBar, option,
                                             QStyle.SubControl.SC_ScrollBarGroove, z.slider)
    x = groove.center().x()
    QTest.mouseClick(z.slider, Qt.MouseButton.LeftButton, pos=QPoint(x, groove.bottom() - 1)); wait(0.05)
    bottom = viewer.dims.current_step[1]
    QTest.mouseClick(z.slider, Qt.MouseButton.LeftButton, pos=QPoint(x, groove.top() + 1)); wait(0.05)
    top = viewer.dims.current_step[1]
    assert bottom == 0 and top == viewer.dims.nsteps[1] - 1
    viewer.dims.set_current_step(1, 0)
    QTest.mouseClick(z.play_button, Qt.MouseButton.LeftButton); wait(0.8)  # plays (napari's button acts on release)
    assert viewer.dims.current_step[1] > 0
    dims.stop(); wait(0.1)
    viewer.dims.ndisplay = 3; wait(0.2)  # 3D: z is shown, not a slider (napari hides its row)
    assert z.isHidden()
    viewer.dims.ndisplay = 2; wait(0.2)
    assert not z.isHidden()
    # a time series: napari rebuilds the rows; timepoint and z upright, channel under the image
    series = np.stack([make_image(5, (6, 512, 512), 6), make_image(6, (6, 512, 512), 6)])
    path = tmp_path / "series.ome.tif"
    tifffile.imwrite(path, series, ome=True, photometric="minisblack", metadata={"axes": "TCZYX"})
    layer = viewer.open(str(path))[0]; wait(0.2)
    rows = dims.slider_widgets
    assert viewer.dims.ndim == 5 and [row.parentWidget() is column for row in rows[:3]] == [True, False, True]
    assert rows[1].slider.orientation() == Qt.Orientation.Horizontal and dims.minimumHeight() == dims.SLIDERHEIGHT
    viewer.layers.remove(layer); wait(0.2)  # as the tests before found it: the first image only
    assert [row.parentWidget() is column for row in dims.slider_widgets[:2]] == [False, True]
    # a napari not laid out as expected: nothing changed, None (napari's sliders stay under the image)
    assert app.module.use_side_sliders(SimpleNamespace(window=SimpleNamespace())) is None
    # a window already shown: its canvas keeps its OpenGL context as it moves beside the column (it never sits in a
    # window of its own; if it did, Qt would destroy the context and make a new one once the canvas is shown again)
    import napari
    other = napari.Viewer(show=True); wait(0.3)
    gl_canvas = other.window._qt_viewer.canvas.native
    context = gl_canvas.context()
    assert gl_canvas.isValid() and context is not None
    kept = app.module.use_side_sliders(other)
    assert kept is not None and gl_canvas.isValid()
    wait(0.1)
    assert gl_canvas.context() is context
    other.close(); wait(0.2)


def test_labels_over_labels(app):  # a labels layer drawn over another (foci over nuclei): napari's depth test kept
    need(app, "started")
    import napari
    from qtpy.QtWidgets import QHBoxLayout, QWidget
    from vispy.gloo import gl
    viewer = app.viewer
    shown = [layer for layer in viewer.layers if layer.visible]
    for layer in shown:
        layer.visible = False
    below = np.zeros((6, 512, 512), np.uint16)
    below[:, 50:300, 50:300] = 1  # a nucleus, drawn as its outline
    above = np.zeros_like(below)
    above[:, 100:120, 100:120], above[:, 200:215, 150:165] = 1, 2  # foci inside it
    low, high = viewer.add_labels(below, name="below"), viewer.add_labels(above, name="above")
    low.contour = high.contour = 2  # as Immersa draws its results

    def canvas():  # the canvas as drawn now
        wait(0.2)
        return viewer.screenshot(canvas_only=True, flash=False)[..., :3].astype(int)

    low.visible = False
    alone = canvas()
    drawn = alone.max(-1) > 0
    low.visible = True
    both = canvas()
    assert drawn.sum() > 0 and (np.abs(both - alone).max(-1)[drawn] == 0).all()  # every foci pixel still drawn
    for layer in (low, high):
        viewer.layers.remove(layer)
    for layer in shown:
        layer.visible = True
    # a new OpenGL context (as when 0.2.6's side sliders moved the canvas into a window of its own): still 'lequal'
    other = napari.Viewer(show=True); wait(0.3)
    app.module.keep_depth_test(other)
    gl_canvas = other.window._qt_viewer.canvas.native
    context, layout = gl_canvas.context(), gl_canvas.parentWidget().layout()
    index, holder = layout.indexOf(gl_canvas), QWidget()
    layout.removeWidget(gl_canvas)
    QHBoxLayout(holder).addWidget(gl_canvas)
    layout.insertWidget(index, holder, 1)
    wait(0.3)
    gl_canvas.makeCurrent()
    assert gl_canvas.context() is not context and gl.glGetParameter(gl.GL_DEPTH_FUNC) == gl.GL_LEQUAL
    other.close(); wait(0.2)


def test_channel_looks(app, tmp_path):  # each channel keeps its look; a new image starts at channel 0, middle z
    need(app, "started")
    from napari.layers._layer_actions import _duplicate_layer
    viewer, module = app.viewer, app.module
    rng = np.random.default_rng(3)
    ranges = [(10, 309), (1000, 30998), (50, 2049)]  # a dim channel next to a bright one
    data = np.stack([rng.integers(low + 20, high - 20, (5, 64, 64)).astype(np.uint16) for low, high in ranges])
    for c, (low, high) in enumerate(ranges):
        data[c, 0, 0, 0], data[c, 4, 0, 0] = low, high  # the channel's ends, outside its middle plane
    path = tmp_path / "three.ome.tif"
    tifffile.imwrite(path, data, ome=True, photometric="minisblack", metadata={"axes": "CZYX"})
    viewer.dims.set_current_step(1, 4)  # somewhere else: the new image moves the sliders to its start
    layer = viewer.open(str(path))[0]; wait(0.1)
    c_axis, z_axis = viewer.dims.ndim - 4, viewer.dims.ndim - 3

    def first(c):  # channel c's first look: its middle plane's ends, the slider over the channel, grey, gamma 1
        return (float(data[c, 2].min()), float(data[c, 2].max())), (float(data[c].min()), float(data[c].max())), \
            "gray", 1.0

    def look(of=None):  # a layer's look now: limits, slider range, colour map, gamma
        of = of or layer
        return tuple(of.contrast_limits), tuple(of.contrast_limits_range), of.colormap.name, float(of.gamma)

    def show(c):  # the channel slider moved to c
        viewer.dims.set_current_step(c_axis, c); wait(0.05)

    assert (viewer.dims.current_step[c_axis], viewer.dims.current_step[z_axis]) == (0, 2)  # channel 0, middle z
    assert look() == first(0)
    for c in (1, 2, 0):  # each channel's own contrast (napari's would be 10-30998 for all three)
        show(c)
        assert look() == first(c)
    viewer.dims.set_current_step(z_axis, 0); wait(0.05)  # other sliders: the look stays (set once)
    assert look() == first(0)
    # changes kept for the channel shown, as napari's controls make them; the others untouched
    controls = viewer.window._qt_viewer.controls.widgets[layer]
    slider = controls._contrast_limits_control.contrast_limits_slider
    show(1)
    assert tuple(slider.value()) == first(1)[0]  # napari's slider follows the look
    layer.contrast_limits_range = (0, 40000)
    slider.setValue((2500, 12000)); wait(0.05)
    controls._colormap_control.colormap_combobox.setCurrentText("green")
    layer.gamma = 0.5
    edited = look()
    assert edited == ((2500, 12000), (0, 40000), "green", 0.5)
    show(2)
    assert look() == first(2) and tuple(slider.value()) == first(2)[0]
    assert controls._colormap_control.colormap_combobox.currentText() == "gray"
    show(1)
    assert look() == edited
    # continuous auto-contrast: its limits follow the plane and aren't kept; turned off, the limits shown are
    show(0)
    layer.auto_contrast = True; wait(0.05)
    for c in (1, 2, 0):
        show(c)
    assert look()[2] == "gray"  # the colour map still follows the channel
    layer.auto_contrast = False; wait(0.05)
    kept = look()
    show(1)
    assert look() == edited  # not channel 0's or 2's limits
    show(2)
    assert look() == first(2)
    show(0)
    assert look() == kept
    # a copy (napari's Duplicate): the original's looks, as its own
    viewer.layers.selection = {layer}
    _duplicate_layer(viewer.layers); wait(0.1)
    copy = viewer.layers[-1]
    assert copy.metadata["channel_looks"] is not layer.metadata["channel_looks"]
    show(1)
    assert look(copy) == edited
    copy.colormap = "magenta"
    show(2); show(1)
    assert look() == edited and look(copy)[2] == "magenta"
    viewer.layers.remove(copy)
    # a new image whose shown channel is changed before the others are shown: they keep their own first looks
    fresh = viewer.open(str(path))[0]; wait(0.1)
    fresh.colormap, fresh.gamma = "magenta", 0.6
    show(1)
    assert look(fresh) == first(1)
    # an image with no channels starts on its middle plane, its contrast from that plane; labels are left alone
    zyx = tmp_path / "zyx.tif"
    tifffile.imwrite(zyx, data[1])
    plane_layer = viewer.open(str(zyx))[0]; wait(0.1)
    assert module.image_axes(plane_layer) == "ZYX" and viewer.dims.current_step[z_axis] == 2
    assert tuple(plane_layer.contrast_limits) == first(1)[0]
    fn = app.module.find_nuclei_widget
    fn.Image.value = layer.name
    assert list(fn.Channel.choices) == [0, 1, 2]  # still one image layer, its channels in the panels
    shot(viewer.window._qt_window, "02c_channel_looks")
    for extra in (layer, fresh, plane_layer):
        viewer.layers.remove(extra)
    wait(0.1)


def test_size_max_follows_image(app):  # Find nuclei's Size max: the image's size, each time, until one is typed
    need(app, "started")
    viewer, fn = app.viewer, app.module.find_nuclei_widget
    before, size = fn.Image.value, fn.Size
    small = viewer.add_image(np.zeros((2, 16, 16), np.uint16), name="small (512 voxels)")
    big = viewer.add_image(np.zeros((4, 64, 64), np.uint16), name="big (16384 voxels)")
    fn.Image.value = small.name; wait(0.1)
    fn.Image.value = big.name; wait(0.1)
    assert size.value[1] == 4 * 64 * 64 == size.max
    size.value = (10, size.value[1])  # set by the program: not typed
    fn.Image.value = small.name; wait(0.1)
    assert size.value == (10, 2 * 16 * 16) and not size.max_typed  # the max follows the image chosen
    fn.Image.value = big.name; wait(0.1)
    assert size.value == (10, 4 * 64 * 64)  # back up for the bigger image (it used to stay at the smaller's)
    box = size.high.native  # a max typed by hand: kept for every image chosen after
    box.setText("1000")
    box.setModified(True)
    box.editingFinished.emit()
    assert size.value == (10, 1000) and size.max_typed
    for image in (small, big):
        fn.Image.value = image.name; wait(0.1)
        assert size.value == (10, 1000)  # (above the small image's 512 voxels too)
    size.max_typed = False  # as the tests before found it
    viewer.layers.remove(small)
    viewer.layers.remove(big)
    fn.Image.value = before; wait(0.1)


def test_pixel_size(app, tmp_path):  # µm: an image's pixel size as its scale; results, shapes and the scale bar too
    need(app, "started")
    from conftest import make_image
    from napari._app_model.actions._file import new_shapes
    from napari_builtins._measure_shapes import toggle_shape_measures
    viewer, module, fn = app.viewer, app.module, app.module.find_nuclei_widget
    first = [layer.source.path for layer in viewer.layers]  # put back at the end, as the tests before found them
    stack = make_image(3, (6, 512, 512), 6)  # (2, z, y, x)
    with_size, without = tmp_path / "um.ome.tif", tmp_path / "plain.tif"
    tifffile.imwrite(with_size, stack, ome=True, photometric="minisblack",
                     metadata={"axes": "CZYX", "PhysicalSizeX": 0.299, "PhysicalSizeY": 0.299, "PhysicalSizeZ": 1.5})
    tifffile.imwrite(without, stack[0])
    assert app.pipeline.pixel_size(str(with_size)) == (1.5, 0.299, 0.299)

    def units(layer):  # a layer's units, as text
        return [str(unit) for unit in layer.units]

    viewer.layers.clear(); wait(0.1)
    app.errors.clear()
    image = viewer.open(str(with_size))[0]
    assert tuple(image.scale) == (1, 1.5, 0.299, 0.299) and units(image) == ["pixel"] + ["micrometer"] * 3
    assert str(viewer.dims.units[-1]) == "micrometer"  # the scale bar (View > Scale Bar) in µm
    fitted_and_shown(viewer, image)  # the scale set before napari fits the view to the first layer
    second = viewer.open(str(with_size))[0]  # a second µm image: units consistent throughout
    assert units(second) == units(image)
    viewer.layers.remove(second)
    fn.Image.value, fn.Channel.value, fn.Threshold.value, fn.Size.value = image.name, 0, 200, (500, 1000000)
    fn(); wait(0.1)
    nuclei = viewer.layers[-1]
    assert tuple(nuclei.scale) == (1.5, 0.299, 0.299) and units(nuclei) == ["micrometer"] * 3  # as its image
    viewer.layers.selection.active = image
    new_shapes(viewer); wait(0.1)
    shapes = viewer.layers[-1]
    assert tuple(shapes.scale) == (1, 1, 1, 1) and units(shapes)[-1] == "micrometer"  # coordinates in µm
    start, end = np.array([0, 3, 10.0, 10.0]), np.array([0, 3, 10.0, 40.0])  # a line 30 µm long, drawn on the image
    shapes.add_lines(np.array([shapes.world_to_data(start), shapes.world_to_data(end)]))
    toggle_shape_measures(shapes)  # napari's Layers > Measure > shape dimensions: P in µm
    assert abs(float(shapes.features["_perimeter"].iloc[0]) - 30) < 1e-6
    app.errors.clear()
    plain = viewer.open(str(without))[0]  # no pixel size, among layers in µm: µm units at 1 µm per pixel
    assert tuple(plain.scale) == (1, 1, 1) and units(plain) == ["micrometer"] * 3
    assert any("has no pixel size: it is shown at 1 µm per pixel" in message for _, message in app.errors)
    # napari never saw layers in µm and in pixels together (its units warning)
    assert not any("Inconsistent units" in message for _, message in app.errors)
    # the first layer fitted and drawn however it comes: View image, Harmony compile's TCZYX .ome.tiff, 1 µm pixels
    viewer.layers.clear(); wait(0.1)
    module.view_harmony_image("field", stack, [], (1.5, 0.299, 0.299))
    field = viewer.layers[-1]
    assert tuple(field.scale) == (1, 1.5, 0.299, 0.299)
    fitted_and_shown(viewer, field)
    series, one_um = tmp_path / "series.ome.tiff", tmp_path / "one_um.ome.tif"
    tifffile.imwrite(series, np.stack([stack, stack]), ome=True, photometric="minisblack",
                     metadata={"axes": "TCZYX", "PhysicalSizeX": 0.299, "PhysicalSizeY": 0.299, "PhysicalSizeZ": 1.5})
    tifffile.imwrite(one_um, stack, ome=True, photometric="minisblack",
                     metadata={"axes": "CZYX", "PhysicalSizeX": 1.0, "PhysicalSizeY": 1.0, "PhysicalSizeZ": 1.0})
    for path, scale in ((series, (1, 1, 1.5, 0.299, 0.299)), (one_um, (1, 1, 1, 1))):
        viewer.layers.clear(); wait(0.1)
        layer = viewer.open(str(path))[0]
        assert tuple(layer.scale) == scale and units(layer)[-1] == "micrometer"
        fitted_and_shown(viewer, layer)
    viewer.layers.clear(); wait(0.1)  # layers in pixels first: a pixel size then isn't used (napari can't show both)
    viewer.open(str(without))
    app.errors.clear()
    image = viewer.open(str(with_size))[0]
    assert tuple(image.scale) == (1, 1, 1, 1) and units(image) == ["pixel"] * 4
    assert any("its pixel size isn't used" in message for _, message in app.errors)
    viewer.layers.clear(); wait(0.1)
    for path in first:
        viewer.open(path)
