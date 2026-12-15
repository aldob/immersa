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

pytestmark = pytest.mark.gui
tifffile = pytest.importorskip("tifffile")

SCREENSHOTS = os.environ.get("IMMERSA_TEST_SCREENSHOTS")
NUCLEI = dict(threshold=200, min_size=3000, max_size=1000000, remove_edges=True, split=0)  # the pipelines' settings
FOCI = dict(threshold=200, min_size=50, max_size=0, bgnorm=True, out_of_bounds=False, split=100)
FOCI_1 = dict(threshold=400, min_size=20, max_size=0, bgnorm=True, out_of_bounds=False, split=0)


class Messages:  # stands in for QMessageBox: records the message instead of waiting for a click
    log = []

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


def column(rows, j):  # a wide table's column j, without its header and empty cells
    return [row[j] for row in rows[1:] if j < len(row) and row[j] != ""]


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
    patch.setattr(napari, "run", lambda *args, **kwargs: None)  # main() returns; wait() runs Qt's events instead
    first_image = os.path.join(image_folders["imgs"], "img_00.tif")
    immersa.main([first_image])
    errors = []
    from napari.utils.notifications import notification_manager
    notification_manager.notification_ready.connect(lambda n: errors.append((str(n.severity), n.message)))
    wait(1)
    yield SimpleNamespace(module=immersa, pipeline=pipeline, viewer=immersa.viewer, batch=immersa.batch_panel,
                          errors=errors, work=str(tmp_path_factory.mktemp("pipelines")), folders=image_folders,
                          state={})
    immersa.viewer.close()
    patch.undo()


# ------------------------------------------------------------------------------------------------ main window
def test_start_up(app):  # opened with the image given; main window settings for the pipeline steps to start from
    fn, ff, fp = app.module.find_nuclei_widget, app.module.find_foci_widget, app.module.pad_objects_widget
    assert app.viewer.title == "Immersa"
    assert list(fn.Channel.choices) == [0, 1]  # the image given on the command line is open
    # main window settings that new pipeline steps must start from
    fn.Threshold.value = 210
    fn.Size.value = (2500, 900000)
    fn.remove_edges.value = True
    ff.Channel.value = 1
    ff.Threshold.value = 190
    ff.Split.value = 90
    fp.Pixels.value = 4
    from qtpy.QtWidgets import QPushButton
    headers = [w for w in app.batch.native.parentWidget().findChildren(QPushButton) if w.isCheckable()]
    assert len(headers) == 4
    headers[-1].click()  # Batch analyse opened
    app.viewer.window._qt_window.resize(1400, 900)
    wait(0.5)
    shot(app.viewer.window._qt_window, "01_main_window")
    assert not app.batch._run_button.isEnabled()
    app.state["started"] = True


# ------------------------------------------------------------------------------------------------ pipeline window
def test_pipeline_window_selection(app):  # choosing and unchoosing functions, and Add only with one chosen
    need(app, "started")
    app.batch._create()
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
    assert s1.refs["Objects"] is s0 and s1.settings["Objects"].value == "Nuclei"  # nearest result above
    assert s2.refs["Objects"] is s1 and s2.settings["Objects"].value == "Foci"
    assert list(s1.settings["Objects"].choices) == ["Nuclei"]  # only results above
    assert list(s2.settings["Objects"].choices) == ["Nuclei", "Foci"]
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
    assert s1.refs["Objects"] is s0 and list(s1.settings["Objects"].choices) == ["Nuclei", "Nuclei [1]"]
    s1.header.click(); wait(0.1)  # clicking a selected step deselects it
    assert not s1.header.isChecked() and not pw._remove_button.isEnabled()
    # removing the first Nuclei: Find foci and Pad objects lose their input and are flagged
    s0.header.click(); pw._remove_button.click(); wait(0.2)
    assert [s.name for s in pw._steps] == ["Nuclei [1]", "Foci", "Padded"]
    assert s1.refs["Objects"] is None and s2.refs["Objects"] is None
    assert s1.settings["Objects"].native.currentIndex() == -1 and s1.settings["Objects"].value is None
    assert app.pipeline.FLAG_COLOUR in s1.header.styleSheet()
    shot(pw, "04_pipeline_flagged")
    Dialogs.save_path = os.path.join(app.work, "test_pipeline.json")
    Messages.log.clear()
    pw._save(); wait(0.1)
    assert Messages.log and Messages.log[-1][1] == "Pipeline not saved" and not os.path.exists(Dialogs.save_path)
    s1.settings["Objects"].value = "Nuclei [1]"
    s2.settings["Objects"].value = "Nuclei [1]"; wait(0.1)
    assert s1.refs["Objects"] is new and s2.refs["Objects"] is new
    assert app.pipeline.FLAG_COLOUR not in s1.header.styleSheet()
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
    pw, flag = app.state["pw"], app.pipeline.FLAG_COLOUR
    st = pw._steps
    from qtpy.QtWidgets import QLabel
    labels = [label.text() for label in pw.findChildren(QLabel)]
    assert "Image analysis" in labels and "Data analysis" in labels
    functions = {t.key: h for h, t in pw._function_headers}
    assert all(k in functions for k in ("channel_intensity", "morphology", "foci_counts", "colocalisation"))
    for header in list(functions.values()) + [s.header for s in st]:
        header.setChecked(False)
    functions["channel_intensity"].click(); pw._add_button.click(); wait(0.2)
    ci = pw._steps[-1]
    assert ci.refs["Layer"] is st[2] and ci.settings["Layer"].value == "Padded"  # nearest result above
    assert not ci.settings["bgnorm"].enabled and ci.settings["bgnorm"].value is False  # Padded has no parent
    assert ci.header.text() == "4. CHANNEL INTENSITY   →   Padded"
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
    # a second foci result, then colocalisation
    functions["find_foci"].click(); pw._add_button.click(); wait(0.2)
    f2 = pw._steps[-1]
    assert f2.name == "Foci [1]" and f2.refs["Objects"] is st[2]
    f2.settings["Objects"].value = "Nuclei"; f2.settings["Threshold"].value = 400; f2.settings["Split"].value = 0
    f2.settings["Channel"].value = 1; f2.settings["Size"].value = (20, 0); wait(0.1)
    functions["colocalisation"].click(); pw._add_button.click(); wait(0.2)
    co = pw._steps[-1]
    assert co.refs["Foci_A"] is f2 and co.refs["Foci_B"] is st[1]  # two different results
    co.settings["Foci_B"].value = "Foci [1]"; wait(0.1)
    assert flag in co.header.styleSheet()  # the same result twice
    co.settings["Foci_B"].value = "Foci"; wait(0.1)
    assert flag not in co.header.styleSheet()
    # a data step at the top has no results above it to use
    st[0].header.click(); functions["morphology"].click(); pw._add_button.click(); wait(0.2)
    top = pw._steps[0]
    assert top.type.key == "morphology" and top.refs["Layer"] is None and flag in top.header.styleSheet()
    assert list(top.settings["Layer"].choices) == []
    top.header.click(); wait(0.05)
    pw._remove_button.click(); wait(0.2)
    assert pw._steps[0] is st[0]
    pw.resize(900, 900); wait(0.3)
    shot(pw, "06_pipeline_data_steps")
    dsaved = os.path.join(app.work, "data_pipeline.json")
    Dialogs.save_path = dsaved; Messages.log.clear()
    pw._save(); wait(0.1)
    assert os.path.exists(dsaved), Messages.log
    dd = json.load(open(dsaved))
    keys = [step["function"] for step in dd["steps"]]
    assert keys == ["find_nuclei", "find_foci", "pad_objects", "channel_intensity", "morphology", "foci_counts",
                    "find_foci", "colocalisation"]
    assert "name" not in dd["steps"][3] and dd["steps"][3]["settings"]["Layer"] == "Foci"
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
    assert pw._steps[3].refs["Layer"] is pw._steps[1] and pw._steps[3].settings["bgnorm"].value is True
    assert pw._steps[7].refs["Foci_A"] is pw._steps[6]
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
    assert not batch._run_button.isEnabled() and "no .tif" in batch._images_label.text()
    Dialogs.folder = app.folders["imgs"]
    batch._select_images(); wait(0.1)
    assert batch._images_label.text() == f"imgs ({N_IMAGES} images)" and batch._run_button.isEnabled()
    shot(batch.native, "08_batch_panel_ready")
    app.state["images_chosen"] = True


# ------------------------------------------------------------------------------------------------ batch runs
def test_image_only_run(app):  # a run of the image steps on 2 threads: its files and tables
    need(app, "images_chosen")
    batch, pipeline, imgs = app.batch, app.pipeline, app.folders["imgs"]
    batch._threads.setValue(2)
    batch._run_button.click()
    run = batch._run_window
    assert not batch._run_button.isEnabled() and batch._run_button.text() == "Running..."
    assert wait(300, lambda: not run._running and not run._saving), "run didn't finish"
    wait(0.3)
    shot(run, "09_progress_done")
    log = run._log.toPlainText()
    assert batch._run_button.isEnabled() and batch._run_button.text() == "Run!"
    assert run._bar.value() == N_IMAGES and len(run._durations) == N_IMAGES and run._n_failed == 0
    # the same analysis called directly
    expected_sizes, expected_sums, expected_counts0 = [], [], None
    for path in sorted(os.path.join(imgs, name) for name in os.listdir(imgs) if name.endswith(".tif")):
        image = tifffile.imread(path)
        nuclei = app.module.nucleate(image[0], **NUCLEI)
        foci = app.module.findfoci_combined(image[1], nuclei, **FOCI)
        padded = app.module.pad_objects(nuclei, 5, True)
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
    assert run_files(run) == ["Foci_per_Nuclei.csv", "Foci_properties.csv", "Nuclei_combined.csv",
                              "Nuclei_properties.csv", "Padded_properties.csv", "Summary_Foci_per_Nuclei.csv",
                              "run_log.txt", "test_pipeline.json"]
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
    # the tables
    properties = read_csv(run_path(run, "Nuclei_properties.csv"))
    assert properties[0] == ["Sum intensity img", "Size img", "Intensity per pixel img"]
    assert [int(v) for v in column(properties, 1)] == expected_sizes  # in image order
    assert np.allclose([float(v) for v in column(properties, 0)], expected_sums)
    per = read_csv(run_path(run, "Foci_per_Nuclei.csv"))
    assert per[0] == ["File name", "Sample", "Object", "Nuclei size", "Nuclei sum intensity", "Foci count",
                      "Foci mean size", "Foci mean sum intensity"]
    rows0 = [r for r in per[1:] if r[0] == "img_00.tif"]
    assert [int(r[5]) for r in rows0] == expected_counts0 and all(r[1] == "img" for r in rows0)
    files = list(dict.fromkeys(r[0] for r in per[1:]))
    assert files == sorted(files)
    combined = read_csv(run_path(run, "Nuclei_combined.csv"))
    assert combined[0] == ["File name", "Sample", "Object", "Nuclei size", "Nuclei sum intensity",
                           "Nuclei intensity per pixel", "Foci count", "Foci mean size", "Foci mean sum intensity"]
    assert [int(r[3]) for r in combined[1:]] == expected_sizes and [r[:5] + r[6:] for r in combined[1:]] == per[1:]
    assert np.allclose([float(r[5]) for r in combined[1:]], np.array(expected_sums) / np.array(expected_sizes),
                       rtol=1e-4)
    summary = read_csv(run_path(run, "Summary_Foci_per_Nuclei.csv"))
    counts = [int(r[5]) for r in per[1:]]
    sizes = [float(r[6]) for r in per[1:] if r[6] != ""]  # objects with no foci left out of the mean size
    assert summary[1][:3] == ["img", str(N_IMAGES), str(len(per) - 1)]
    assert abs(float(summary[1][5]) - np.mean(counts)) < 1e-3 and abs(float(summary[1][6]) - np.mean(sizes)) < 1e-3
    app.state["image_run"] = True


def test_images_that_fail(app):  # a channel the images haven't: each image fails, the run still ends with its tables
    need(app, "image_run")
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
    shot(run, "10_progress_failed")
    run.close()
    assert "Nuclei_properties.csv" in run_files(run) and "FAILED" in open(run_path(run, "run_log.txt")).read()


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
    assert "Nuclei_properties_incomplete.csv" in files and "Summary_Foci_per_Nuclei_incomplete.csv" in files
    assert "Nuclei_combined_incomplete.csv" in files and "Nuclei_properties.csv" not in files
    # closing the window while running: stops, and closes once the images being analysed are done
    batch._run_button.click()
    run = batch._run_window
    wait(10, lambda: len(run._state.started) > 0)
    run.close()
    assert run.isVisible() and run._close_when_done
    assert wait(60, lambda: not run.isVisible())
    assert batch._run_button.isEnabled()
    assert "Foci_per_Nuclei_incomplete.csv" in run_files(run)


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
    assert run_files(run) == sorted([
        "Nuclei_properties.csv", "Foci_properties.csv", "Padded_properties.csv", "Foci [1]_properties.csv",
        "Foci_per_Nuclei.csv", "Summary_Foci_per_Nuclei.csv", "sum_channel1_per_Foci_bgnorm.csv",
        "median_channel1_per_Foci_bgnorm.csv", "mean_channel1_per_Foci_bgnorm.csv", "Nuclei_morphology.csv",
        "Foci_thresholds_per_Nuclei.csv", "Foci_histogram_per_Nuclei.csv", "Nuclei_combined.csv", "Foci_combined.csv",
        "Colocalisation_Foci [1]_with_Foci_per_Nuclei.csv", "Summary_Colocalisation_Foci [1]_with_Foci_per_Nuclei.csv",
        "run_log.txt", "data_pipeline.json"])  # every table, and no _incomplete left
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
    properties = read_csv(run_path(run, "Nuclei_properties.csv"))
    assert properties[0] == ["Sum intensity ctrl", "Sum intensity drug A", "Size ctrl", "Size drug A",
                             "Intensity per pixel ctrl", "Intensity per pixel drug A"]  # by type, then sample
    assert [int(v) for v in column(properties, 2)] == np.concatenate(
        [object_sizes(direct[n][1]) for n in names[:half]]).tolist()
    assert [int(v) for v in column(properties, 3)] == np.concatenate(
        [object_sizes(direct[n][1]) for n in names[half:]]).tolist()
    per = read_csv(run_path(run, "Foci_per_Nuclei.csv"))
    assert per[0][5:] == ["Foci count", "Foci mean size", "Foci mean sum intensity", "Foci [1] count",
                          "Foci [1] mean size", "Foci [1] mean sum intensity"]
    counts = {}
    for n in names:
        image, nuclei, foci, foci_1 = direct[n]
        rows = [r for r in per[1:] if r[0] == n]
        counts[n] = foci_counts(foci, nuclei)
        assert [int(r[5]) for r in rows] == counts[n].tolist()
        assert [int(r[8]) for r in rows] == foci_counts(foci_1, nuclei).tolist()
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
    morphology = read_csv(run_path(run, "Nuclei_morphology.csv"))
    assert morphology[0][:4] == ["File name", "Sample", "Object", "Area"] and len(morphology[0]) == 3 + 12
    areas = [int((nuclei == k).any(axis=0).sum()) for k in range(1, int(nuclei.max()) + 1) if (nuclei == k).any()]
    assert [int(r[3]) for r in morphology[1:] if r[0] == names[0]] == areas
    mean = read_csv(run_path(run, "mean_channel1_per_Foci_bgnorm.csv"))
    want = []  # background normalised mean of the first image's first 5 foci
    for f in range(1, 6):
        owners = nuclei[foci == f]
        values, n = np.unique(owners[owners > 0], return_counts=True)
        k = values[np.argmax(n)]
        want.append(image[1][foci == f].mean() - np.median(image[1][(nuclei == k) & (foci == 0)]))
    assert mean[0] == ["ctrl", "drug A"] and np.allclose([float(r[0]) for r in mean[1:6]], want, atol=1e-3)
    coloc = read_csv(run_path(run, "Colocalisation_Foci [1]_with_Foci_per_Nuclei.csv"))
    assert coloc[0] == ["File name", "Sample", "Object", "Foci [1] count", "Foci [1] overlapping Foci",
                        "% Foci [1] overlapping Foci", "Foci count", "Foci overlapping Foci [1]",
                        "% Foci overlapping Foci [1]"]
    overlapping = [f for f in range(1, int(foci_1.max()) + 1) if (foci[foci_1 == f] > 0).any()]
    assert sum(int(r[4]) for r in coloc[1:] if r[0] == names[0]) == len(overlapping)
    coloc_summary = read_csv(run_path(run, "Summary_Colocalisation_Foci [1]_with_Foci_per_Nuclei.csv"))
    assert coloc_summary[0][:3] == ["Sample", "n images", "n objects"]
    assert [r[0] for r in coloc_summary[1:]] == ["ctrl", "drug A"]
    # the combined tables hold the same values as the tables they join, row for row
    combined = read_csv(run_path(run, "Nuclei_combined.csv"))
    assert combined[0] == (per[0][:5] + ["Nuclei intensity per pixel"] + per[0][5:] + morphology[0][3:]
                           + coloc[0][4:6] + coloc[0][7:])  # each measurement once
    assert len(combined) == len(per) == len(morphology) == len(coloc)
    for r, a, m, c in zip(combined[1:], per[1:], morphology[1:], coloc[1:]):
        assert r[:5] + r[6:12] == a and r[12:24] == m[3:] and r[24:26] == c[4:6] and r[26:28] == c[7:9]
        assert r[9] == c[3] and r[6] == c[6]  # the colocalisation counts left out equal Foci_per's
    assert [r[5] for r in combined[1:]] == column(properties, 4) + column(properties, 5)
    foci_combined = read_csv(run_path(run, "Foci_combined.csv"))
    assert foci_combined[0] == ["File name", "Sample", "Object", "Nuclei object", "Foci size", "Foci sum intensity",
                                "Foci intensity per pixel", "Sum channel1 bgnorm", "Median channel1 bgnorm",
                                "Mean channel1 bgnorm"]
    owners = []
    for f in range(1, int(foci.max()) + 1):
        if (foci == f).any():
            o = nuclei[foci == f]
            o = o[o > 0]
            values, n = np.unique(o, return_counts=True)
            owners.append(str(int(values[np.argmax(n)])) if len(o) else "")
    first = [r for r in foci_combined[1:] if r[0] == names[0]]
    assert [r[3] for r in first] == owners
    assert np.allclose([float(r[9]) for r in first[:5]], want, atol=1e-3)
    assert [r[9] for r in foci_combined[1:]] == column(mean, 0) + column(mean, 1)
    log = open(run_path(run, "run_log.txt")).read()
    assert f"Finished: {len(SAMPLES)} of {len(SAMPLES)}" in log and "16 tables saved" in log
