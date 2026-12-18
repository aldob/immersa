# immersa_pipeline_tools.py
# Batch analyse for immersa.py, which imports this file. A pipeline of image analysis steps (the analysis
# panels) and data analysis steps is made in a window, saved as a JSON file, and run on every .tif / .tiff image in a
# folder, or (Harmony archive ticked) on every field of a Harmony 5.x archive, read straight from its planes by
# immersa_harmony_tools.py; several images at once. The results are measured into .csv tables, saved in a folder named
# after the pipeline in the image folder (or archive folder), every file's name ending in _<pipeline>_<date>_<time>,
# with the pipeline as run.
#   Batch analyse panel: pipeline, image folder / archive, Run!, Threads       -> in the main window's dock
#   Images window:       the image folder's files, those chosen opened         -> image layers in napari
#   Pipeline window:     functions (left) added as steps of a pipeline (right) -> pipeline .json file
#   Progress window:     images complete / total, time taken and left, bar     -> .csv tables and run log
#
# OVERALL FLOW
#   Edit pipeline click    --> PipelineWindow --[Save / Load]--> pipeline .json file --> BatchPanel's pipeline
#   Load pipeline click    --> read_pipeline  -----------------------------------------> BatchPanel's pipeline
#   Select images click    --> list_images    -----------------------------------------> BatchPanel's image folder
#   View images click      --> ImagesWindow --[Add]--> on_open (immersa.py: viewer.open) --> image layers in napari
#     (Harmony archive ticked) --> harmony.HarmonySource ------------------------------> BatchPanel's image folder
#   Harmony compile ended  --> set_image_folder (called by immersa.py) ----------------> BatchPanel's image folder
#   Run! click             --> BatchRun --[worker threads]--> _analyse_image for each image --> _Output --> .csv tables
#
# CONTENTS
#    1. PIPELINE FILES           steps, step types, reading and writing pipeline files
#    2. PIPELINE WINDOW          the two-column window that makes and edits a pipeline
#    3. BATCH ANALYSE PANEL      the panel in the main window's dock, with its Harmony archive options; the images
#                                window (View images)
#    4. BATCH RUN                reading the images, running the steps in threads, the progress window
#    5. DATA ANALYSIS            the tables every pipeline makes, the data analysis steps, per_<result>_analysis
#    6. MEASUREMENTS             measuring one image's results for the tables
#    7. RESULT TABLES            the output folder, and writing the tables as the images are analysed and at the end
#
# Conventions:
#   - a "step type" is an image analysis panel (made in immersa.py, group 12) or a data analysis function
#     (group 5) as a pipeline step; a "step" is one use of it in a pipeline, with its own settings
#   - an image step's "result" is the label mask it makes, under the step's name; a step can work on the result of any
#     image step above it. Data steps make tables, not results
#   - a result's "parent" is the result whose objects it was found in: Find foci's Objects (only Find foci results have
#     one, and not with Objects None: found in the whole image). A result's "channel" is the one its intensities are
#     measured in: its step's Channel, or for Pad objects the channel of the result it pads
#   - a "sample" is an image's file name without its extension and image number: the number is a whole number at the
#     end after a last _, - or space (ctrl_10.tif, ctrl-10.tif and ctrl 10.tif are sample 'ctrl'); a name without one
#     is a sample of its own. Each timepoint of a time series is an image of its own, '<file> [t<k>]', and a sample of
#     its own: '<sample>_t<k>' (ctrl_10.tif [t2] is sample 'ctrl_t2'). A Harmony archive's field is named <well
#     name>_<plate name>_<n>.tiff, as a compiled file of it would be, so its well is its sample
#   - an image's "path" is its file's path; for a field of a Harmony archive, <archive folder>/<field's name>, a name
#     only (no file is there), read by HarmonySource.read
#   - functions starting with _ are internal; immersa.py only uses StepType and BatchPanel
#   - Harmony archives are read by immersa_harmony_tools.py (imported below), which imports neither this file nor
#     immersa.py
#   - this file never imports immersa.py, which imports it: run as a script (python or napari immersa.py), that file
#     is __main__, and importing it would load a second copy with separately compiled numba functions
#   - widgets are only touched in the main (Qt) thread; the worker threads only analyse and measure, and the writer
#     thread only writes files

import os
import re
import csv
import json
import math
import time
import queue
import inspect
import threading
import traceback
from xml.etree import ElementTree  # a .tif's OME metadata (pixel_size)
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from types import SimpleNamespace

import numpy as np
import tifffile  # reads a .tif's axes, and one timepoint of a time series
from numba import njit  # compiles the measuring loops (no parallel functions: each call runs on one thread)
from magicgui import magicgui
from napari.utils.notifications import show_error, show_warning
from qtpy.QtCore import QEventLoop, Qt, QTimer
from qtpy.QtGui import QCursor, QFontDatabase
from qtpy.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                            QLabel, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar,
                            QPushButton, QScrollArea, QSpinBox, QSplitter, QVBoxLayout, QWidget)
from superqt import QElidingLabel  # a label that shortens its text with '...' to fit (superqt comes with napari)

if __package__:  # installed: part of the immersa package
    from . import immersa_harmony_tools as harmony  # Harmony archives: each field as an image, read from its planes
else:  # run as a script by immersa.py, which put this folder on the import path
    import immersa_harmony_tools as harmony


########################################################################################################################
###                                                                                                                  ###
###   1. PIPELINE FILES                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# A pipeline is a list of steps, run top to bottom on each image. An image step is one use of an analysis panel (its
# StepType) with its own settings and a name for its result, unique in the pipeline; a data step is one use of a data
# analysis function (group 5), with its own settings and no name. A step's "inputs" are the settings that each pick the
# result of an image step above it, by that name. A pipeline file is JSON, so it can be read and edited by hand:
#   {"immersa_pipeline": 2, "saved": "2026-12-14T10:30:00",
#    "steps": [{"function": "find_nuclei", "name": "Nuclei", "settings": {"Channel": 0, "Threshold": 200, ...}},
#              {"function": "find_foci", "name": "Foci", "settings": {"Channel": 1, "Objects": "Nuclei", ...}},
#              {"function": "morphology", "settings": {"Layer": "Nuclei", "Outline": true, ...}}]}
# The settings are the panel's or function's own, by parameter name, without Image (it is each image of the folder)
# and name_user (the step's "name"); Size is [min, max]. Files of format 1 (before data steps) are read as they are.
# Files marked "napari_scipy_pipeline" (saved before the Immersa name) are read too; files are saved marked as above.
# Reading a file checks it is a pipeline file (read_pipeline); whether its steps can run is a separate check
# (pipeline_problems), so that the pipeline window can still load and fix a file whose steps can't. The steps are read
# with the image steps first and the data steps after them, each in the file's order (as the pipeline window shows
# and saves them): a file saved before the window had its two halves may have them mixed, which changes no result or
# table (the data steps' tables are made after every image step anyway), but lets each data step use any result.
#
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   write_pipeline(path, steps)        => pipeline file
#                                         called by PipelineWindow._save
#   read_pipeline(path, step types)    => steps, notes on settings missing from the file or not known
#                                         called by PipelineWindow._load, BatchPanel._load and BatchPanel._run
#     |- setting_defaults                 the settings a step type has, with their defaults
#     |- _checked_setting                 each setting's value checked against its type and limits
#   pipeline_problems(steps)           => what stops the pipeline running: no steps, or a step's problems
#                                         called where read_pipeline is, and by PipelineWindow._save
#     |- step_problems                    one step's: an input not the result of an image step above (or None,
#                                         where allowed), or without the parent it needs; a setting on that needs a
#                                         parent; its type's check
#     |- _result_layer                    each image step's result as a _Layer, for the steps below it
#   step_problems(step, results above) => one step's problems
#                                         called by pipeline_problems and PipelineWindow._refresh
#   result_layers(steps)               => each image step's result as a _Layer (its name, channel and parent)
#                                         called by BatchRun
#   unique_name(name, names taken)     => name, or name [1], name [2], ...
#                                         called by PipelineWindow._add and _rename
#   link_enabled(settings, enabled_by) => each setting greyed out while its tick box is off (e.g. Contact: Merge
#                                         objects); called by _PipelineStep and immersa.py's main
#   set_choices(dropdown, choices)     => its choices in that order, its value kept; called by PipelineWindow._refresh
#                                         and immersa.py's update_dropdowns

FILE_KEY = "immersa_pipeline"  # marks a pipeline file; its value is the file format's version
OLD_FILE_KEYS = ("napari_scipy_pipeline",)  # the marker before the Immersa name: such files are read too
FILE_VERSION = 2  # 2: data steps (with no name); 1: image steps only
FILE_FILTER = "Pipeline (*.json)"
IMAGE, CHANNEL, NAME = "Image", "Channel", "name_user"  # parameter names the steps share (if they have them)
NO_RESULT = "None"  # an input's value for no result (none_allowed: Find foci's Objects None, the whole image)

class PipelineError(Exception):  # a file that can't be read as a pipeline; the message is for the user
    pass

@dataclass(frozen=True)
class StepType:  # an image analysis panel (made by immersa.py, group 12) or a data analysis function as a step
    key: str                  # its name in pipeline files, e.g. 'find_nuclei'
    title: str                # header text, e.g. 'FIND NUCLEI'
    panel: object             # image steps: the main window's magicgui panel, new steps start from its settings; data
                              # steps: a function whose parameters are the settings (never called)
    options: dict             # the settings' widget options (a panel's @magicgui arguments)
    result_name: str = None   # image steps: the name a new step's result starts with, e.g. 'Nuclei'; None: data step
    run: object = None        # image steps: run(image array, results by name, settings) -> label mask (worker threads)
    inputs: tuple = ()        # the settings that each pick the result of an image step above, e.g. ('Objects',)
    parent: str = None        # image steps: the input whose objects its result is found in (Find foci's Objects)
    none_allowed: tuple = ()  # image steps: inputs that can be NO_RESULT, no result (Find foci's Objects: whole image)
    channel_from: str = None  # image steps with no Channel: the input whose channel its result is measured in
    needs_parent: tuple = ()  # data steps: the inputs that only take a result with a parent (a Find foci result)
    parent_only: dict = None  # data steps: setting -> input; the setting (a tick box) can only be on if the input's
                              # result has a parent
    enabled_by: dict = None   # setting -> tick box: the setting is greyed out while the tick box is off (link_enabled)
    check: object = None      # data steps: check(settings) -> problems with the other settings, e.g. nothing ticked
    tables: object = None     # data steps: tables(step, results) -> the _Tables it adds (group 5)
    tooltip: str = ""         # what it does, shown on its header in the pipeline window

@dataclass
class Step:  # one step of a pipeline: what it runs, the name of its result and its settings
    type: StepType
    name: str        # image steps: its result's name; data steps: None
    settings: dict   # parameter name -> value, as in the pipeline file but Size a tuple; inputs: a result's name

@dataclass(frozen=True)
class _Layer:  # an image step's result, as the steps below it and the tables need it
    name: str
    channel: int        # the channel its intensities are measured in
    parent: str = None  # the result whose objects it was found in (Find foci's Objects); None if it has none

def _function(step_type):  # the function whose parameters are a step type's settings (a panel's own function)
    return getattr(step_type.panel, "__wrapped__", step_type.panel)

def _setting_label(step_type, key):  # a setting's name as its widget shows it, e.g. 'Foci A' for Foci_A
    return step_type.options.get(key, {}).get("label", key.replace("_", " "))

def setting_defaults(step_type):  # the step type's settings -> their defaults (Channel 0; inputs None)
    params = inspect.signature(_function(step_type)).parameters
    defaults = {}
    for key, param in params.items():
        if key not in (IMAGE, NAME):
            defaults[key] = 0 if key == CHANNEL else None if param.default is param.empty else param.default
    return defaults

def write_pipeline(path, steps):  # saves the steps as a pipeline file (JSON)
    data = {FILE_KEY: FILE_VERSION, "saved": datetime.now().isoformat(timespec="seconds"), "steps": []}
    for step in steps:
        entry = {"function": step.type.key}
        if step.type.result_name:  # data steps have no name
            entry["name"] = step.name
        entry["settings"] = {key: list(value) if isinstance(value, tuple) else value
                             for key, value in step.settings.items()}
        data["steps"].append(entry)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
    os.replace(temporary, path)  # written whole or not at all: a failed write leaves an older file as it was

def read_pipeline(path, step_types):  # pipeline file -> (steps, notes); PipelineError if it isn't one
    """
    The steps: the image steps first, then the data steps, each in the file's order. notes: one message per setting
    missing from the file (given its default) or not known (ignored), e.g. in a file saved by another version.
    Whether the steps can run is not checked here (see pipeline_problems).
    Raises PipelineError if the file can't be read as JSON, isn't a pipeline file or is from a newer version, or if a
    step's function isn't known, an image step's name is missing or used by an earlier step, or a setting has the wrong
    type.
    """
    file = os.path.basename(path)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, UnicodeDecodeError, ValueError) as error:  # ValueError: not JSON
        raise PipelineError(f"'{file}' can't be read as a pipeline file ({error})") from None
    key = next((key for key in (FILE_KEY,) + OLD_FILE_KEYS if isinstance(data, dict) and key in data), None)
    if key is None or not isinstance(data.get("steps"), list) or not isinstance(data[key], int):
        raise PipelineError(f"'{file}' is not a pipeline file")
    if data[key] > FILE_VERSION:
        raise PipelineError(f"'{file}' was saved by a newer version of the pipeline (format {data[key]})")
    types = {step_type.key: step_type for step_type in step_types}
    steps, notes, names = [], [], set()
    for i, entry in enumerate(data["steps"], 1):
        where = f"'{file}', step {i}"
        if not isinstance(entry, dict) or entry.get("function") not in types:
            function = entry.get("function") if isinstance(entry, dict) else entry
            raise PipelineError(f"{where}: unknown function {function!r}")
        step_type, name, given = types[entry["function"]], entry.get("name"), entry.get("settings", {})
        if step_type.result_name:
            if not isinstance(name, str) or not name.strip():
                raise PipelineError(f"{where}: no result name")
            if name in names:
                raise PipelineError(f"{where}: the result name '{name}' is used by an earlier step")
            names.add(name)
            what = f"{where} ({name})"
        else:
            name, what = None, f"{where} ({step_type.title.capitalize()})"
        if not isinstance(given, dict):
            raise PipelineError(f"{where}: its settings are not a list of names and values")
        settings = {}
        for key, default in setting_defaults(step_type).items():
            if key in given:
                settings[key] = _checked_setting(step_type, key, given[key], default, what)
            else:
                settings[key] = default
                if key not in step_type.inputs:  # missing inputs are reported by pipeline_problems
                    notes.append(f"{what}: {key} isn't in the file, so it is {default}")
        notes += [f"{what}: {key} isn't a setting of {step_type.title.capitalize()}, so it is ignored"
                  for key in given if key not in settings]
        steps.append(Step(step_type, name, settings))
    return [s for s in steps if s.type.result_name] + [s for s in steps if not s.type.result_name], notes

def _checked_setting(step_type, key, value, default, where):  # a setting's value from a file, checked
    """
    Returns the value (Size as a tuple). Raises PipelineError unless it has the type of the setting's default (a whole
    number within the widget's min and max, a tick box, a pair of whole numbers >= 0, a text), Channel a whole number
    >= 0, an input a name.
    """
    whole = lambda number: isinstance(number, int) and not isinstance(number, bool)
    options = step_type.options.get(key, {})
    if key in step_type.inputs:
        ok = isinstance(value, str)
    elif key == CHANNEL:
        ok = whole(value) and value >= 0
    elif isinstance(default, bool):
        ok = isinstance(value, bool)
    elif whole(default):
        ok = whole(value) and options.get("min", -np.inf) <= value <= options.get("max", np.inf)
    elif isinstance(default, tuple):
        ok = isinstance(value, list) and len(value) == len(default) and all(whole(v) and v >= 0 for v in value)
        value = tuple(value) if ok else value
    else:
        ok = isinstance(value, type(default))
    if not ok:
        raise PipelineError(f"{where}: {key} can't be {value!r}")
    return value

def pipeline_problems(steps):  # what stops the pipeline running: a list of messages, empty if nothing
    problems = [] if steps else ["the pipeline has no steps"]
    layers = {}  # the results of the steps above the one checked: name -> _Layer
    for i, step in enumerate(steps, 1):
        what = f" '{step.name}'" if step.type.result_name else ""
        problems += [f"step {i} ({step.type.title.capitalize()}{what}): {problem}"
                     for problem in step_problems(step, layers)]
        if step.type.result_name:
            layers[step.name] = _result_layer(step, layers)
    return problems

def step_problems(step, layers):  # what stops one step running: messages; layers: the results above it, by name
    problems = []
    for key in step.type.inputs:
        name, label = step.settings.get(key), _setting_label(step.type, key)
        if name == NO_RESULT and key in step.type.none_allowed:
            continue
        if name not in layers:
            problems.append(f"{label} '{name}' isn't the result of a step above it" if name
                            else f"{label} isn't chosen")
        elif key in step.type.needs_parent and layers[name].parent is None:
            problems.append(f"{label} '{name}' has no parent objects (it isn't a result of Find foci with Objects)")
    for setting, key in (step.type.parent_only or {}).items():
        name = step.settings.get(key)
        if step.settings.get(setting) and name in layers and layers[name].parent is None:
            problems.append(f"{_setting_label(step.type, setting)} needs a result of Find foci with Objects: '{name}' "
                            f"has no parent objects")
    if step.type.check:
        problems += step.type.check(step.settings)
    return problems

def result_layers(steps):  # each image step's result as a _Layer -> {name: _Layer}, in pipeline order
    layers = {}
    for step in steps:
        if step.type.result_name:
            layers[step.name] = _result_layer(step, layers)
    return layers

def _result_layer(step, layers):  # an image step's result as a _Layer; layers: the results above it, by name
    if CHANNEL in step.settings:
        channel = step.settings[CHANNEL]
    else:  # e.g. Pad objects: the channel of the result it pads (None if that isn't chosen)
        source = layers.get(step.settings.get(step.type.channel_from))
        channel = source.channel if source else None
    parent = step.settings.get(step.type.parent) if step.type.parent else None
    return _Layer(step.name, channel, None if parent == NO_RESULT else parent)

def unique_name(name, taken):  # name if not taken, else the first of name [1], name [2], ... not taken (as napari's)
    if name not in taken:
        return name
    i = 1
    while f"{name} [{i}]" in taken:
        i += 1
    return f"{name} [{i}]"

def link_enabled(settings, enabled_by):  # greys out each setting while its tick box is off (now and on each change)
    """
    settings: a magicgui panel or a pipeline step's settings; enabled_by: setting -> tick box (a StepType's enabled_by;
    None: nothing). The setting keeps its value while greyed out (e.g. Pad objects' Contact while Merge objects is off).
    """
    for setting, box in (enabled_by or {}).items():
        def update(*_, setting=setting, box=box):  # the setting enabled exactly while its tick box is on
            settings[setting].enabled = bool(settings[box].value)
        settings[box].changed.connect(update)
        update()

def set_choices(combo, choices):  # a magicgui dropdown's choices, in this order, keeping its value if still a choice
    """
    magicgui keeps the choices a dropdown already has where they are and adds new ones at the end, so None (last in
    Find foci's Objects) would end up among the layers or results; the choices are cleared first when the order
    differs.
    """
    if list(combo.choices) == list(choices):
        return
    value = combo.value
    combo.choices = []
    combo.choices = choices
    if value in choices:
        combo.value = value


########################################################################################################################
###                                                                                                                  ###
###   2. PIPELINE WINDOW                                                                                             ###
###                                                                                                                  ###
########################################################################################################################
# The window that makes a pipeline: two columns laid out like the main window's dock. The left column is split into
# two halves by a separator, each with a header per function: Image analysis (the analysis panels) above, Data analysis
# (group 5) below. The right holds the pipeline's steps in the same two halves (Image analysis steps, a separator,
# then Data analysis steps), which scroll together; each step is a numbered header over its settings widgets: an image
# step's are its panel's, without the button (Image fixed to each image); a data step's are its function's. Steps are
# numbered in pipeline order, the image steps first. The arrow left of a step's header collapses or expands its
# settings, as the main window's headers do: a step added is expanded, the steps of a file loaded start collapsed. A
# click on a header selects it (highlighted in napari's theme colour for the current layer) or, if it was selected,
# deselects
# it; at most one per column.
#   Add (bottom right of the left column) puts the selected function in as a new step, in its own half: above the
#     selected step if that is in the same half, else at the bottom of the half. An image step's settings start from
#     the main window panel's, and its name is
#     the panel's result name made unique; a data step's settings start from its function's defaults. Each input
#     starts as the result named as the main window's choice of objects (image steps) if a step above has that name,
#     else that of the nearest image step above that it takes and the step's other inputs don't use. Find foci's
#     Objects can also be None (none_allowed: the whole image, its result then has no parent), listed last: it starts
#     as None only if no step above has a result.
#   Remove (bottom left of the right column) takes the selected step out. Steps below that used its result keep their
#     place with that input not chosen.
#   A step that can't run (step_problems) is flagged red: its header, with the reasons as the header's tooltip, and the
#     box of each input not chosen. Until every flag is gone the pipeline can't be saved. A setting that needs a
#     parent (Background normalise) is unticked and greyed out while its input's result has none, and a setting that
#     needs a tick box (Pad objects' Contact: Merge objects) is greyed out while that box is off (link_enabled).
#   Load and Save (bottom right) read and write a pipeline file. A successful save, or the load of a pipeline that can
#     run, makes it Batch analyse's pipeline (on_pipeline).
# Names are kept unique as napari keeps layer names unique: a name another step has (or 'None') gets [1], [2], ...
# added. A step keeps the steps whose results its inputs use as objects (_PipelineStep.refs), not as names, so renaming
# a step keeps the steps below using it. Closing the window only hides it: Edit pipeline shows it again as it was.
#
# FLOW (in call order)
#   Edit pipeline click     -> PipelineWindow(step types, panel width, on_pipeline)   (first click only)
#                                |- _function_list                each half's headers
#                                |- _half                         each half of the steps: its title, a hint while empty
#   function header click   -> _select_function(header)       => that header selected, the others not; Add enabled
#   Add click               -> _add()
#     1. image step: _panel_settings(step type)               => the main window panel's settings now
#        data step:  setting_defaults(step type)              => its function's defaults
#     2. image step: unique_name(result name, the steps' names) => name
#     3. _insert(position, step type, name, settings)         => _PipelineStep (expanded), in its half and the list
#          |- link_enabled                                       settings greyed out while their tick box is off
#     4. _default_refs(step, steps above, wanted names)       => the step's refs
#     5. _refresh()                                           => numbers, headers, input choices, greying and flags
#          |- step_problems                                      what stops each step running
#   step header click       -> _select_step(step)             => that step selected, the others not; Remove enabled
#   step arrow click        -> _PipelineStep.set_expanded()   => its settings shown or hidden, the arrow to match
#   Remove click            -> _remove()                      => the selected step deleted; _refresh()
#   Name box left / Enter   -> _rename(step)                  => the step's name, made unique; _refresh()
#   input chosen            -> _input_chosen(step, input, name) => the input's ref (_ref_named); _refresh()
#   other setting changed   -> _setting_changed()             => _refresh()
#   Save click              -> _save()
#     1. _commit_names(), _PipelineStep.step() for each       => steps
#     2. pipeline_problems(steps)                             (any: message, nothing saved)
#     3. write_pipeline(path, steps)                          => pipeline file
#     4. _set_path(path)                                      => file name in the window's title
#     5. on_pipeline(path, steps)                             => Batch analyse's pipeline
#   Load click              -> _load()
#     1. read_pipeline(path)                                  => steps, notes (PipelineError: message, nothing changed)
#     2. set_steps(steps)                                     => the window's steps (collapsed), inputs found by name
#     3. _set_path(path)                                      => file name in the window's title
#     4. only if no pipeline_problems: on_pipeline(path, steps)
#   window closed           -> hidden, kept as it is

FLAG_COLOUR = "#e5534b"  # red for a step that can't run: readable on napari's dark and light themes
CHANNEL_CHOICES = 4  # channels a step's Channel dropdown offers at least (more if a main window image has more)
_folders = {}  # 'pipeline' / 'images' -> the folder last used for it, where the next file dialog opens

def _start_folder(kind):  # the folder a file dialog opens in: last used for this kind, else for the other, else home
    return _folders.get(kind) or next(iter(_folders.values()), None) or os.path.expanduser("~")

def _highlight_colour():  # napari theme's 'current' colour (that of the current layer), to mark selected headers
    try:
        from napari.settings import get_settings
        from napari.utils.theme import get_theme
        try:
            theme = get_theme(get_settings().appearance.theme)
        except Exception:  # e.g. the 'system' theme where Qt can't tell dark from light
            theme = get_theme("dark")
        return theme.current.as_hex()
    except Exception:  # a napari without these: its dark theme's colour
        return "#4560c4"

def _header_style(highlight, flagged=False):  # style of a header button: as the main window's, highlighted if checked
    colour = f" color: {FLAG_COLOUR};" if flagged else ""
    return (f"QPushButton {{text-align: left; font-weight: bold; padding: 5px;{colour}}} "
            f"QPushButton:checked {{background-color: {highlight};}}")

def _header(text, highlight):  # a header button that is checked while selected
    button = QPushButton(text)
    button.setCheckable(True)
    button.setStyleSheet(_header_style(highlight))
    return button

def _divider(height=1):  # a mid-grey line, as between the main window's panels
    line = QFrame()
    line.setFixedHeight(height)
    line.setStyleSheet("background-color: #808080; border: none;")  # napari's theme hides a plain QFrame line
    return line

def _scroll_area(widget):  # widget in a frameless scroll area that resizes it to fit (scroll bars where it can't)
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setWidget(widget)
    area.setFrameShape(QFrame.Shape.NoFrame)
    return area

def _panel_settings(step_type):  # the main window panel's settings now, by parameter name (Channel 0 if none chosen)
    settings = {}
    for key in setting_defaults(step_type):
        value = step_type.panel[key].value
        settings[key] = int(value or 0) if key == CHANNEL else value
    return settings

_NO_RESULT_REF = SimpleNamespace(name=NO_RESULT)  # a _PipelineStep's ref for an input set to None (none_allowed)

def _may_have_parent(step):  # whether a _PipelineStep's result can have a parent: Find foci, its Objects not None
    return bool(step.type.parent) and step.refs.get(step.type.parent) is not _NO_RESULT_REF

class _PipelineStep:  # one step in the pipeline window: a divider, its arrow and header button, its settings widgets
    def __init__(self, step_type, name, settings, highlight, n_channels,  # settings: as Step's, inputs left out
                 expanded=True):  # expanded: its settings shown (a step added) or not (a step of a file loaded)
        self.type, self.name = step_type, name  # name: None for a data step
        self.refs = dict.fromkeys(step_type.inputs)  # input -> the _PipelineStep whose result it uses (_NO_RESULT_REF:
                                                     # None, none_allowed); None while not chosen
        self.frame = QWidget()
        layout = QVBoxLayout(self.frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)  # as between the main window's panels
        self.divider = _divider()  # hidden on the first step of its half
        # the arrow collapses and expands the settings; the header itself selects the step
        self.arrow = QPushButton()
        self.arrow.setFixedWidth(28)
        self.arrow.setStyleSheet("font-weight: bold; padding: 5px;")
        self.arrow.setToolTip("show or hide this step's settings")
        self.arrow.clicked.connect(lambda: self.set_expanded(not self.settings.native.isVisible()))
        self.header = _header("", highlight)
        header_row = QHBoxLayout()
        header_row.setSpacing(4)
        header_row.addWidget(self.arrow)
        header_row.addWidget(self.header, 1)
        # the panel's own function (or the data function) and widget options, without a button: never called
        self.settings = magicgui(_function(step_type), call_button=False, **step_type.options)
        layout.addWidget(self.divider)
        layout.addLayout(header_row)
        layout.addWidget(self.settings.native)
        self.set_expanded(expanded)
        # each input's tooltip while it isn't flagged
        self.input_tips = {key: self.settings[key].tooltip or "the result of a step above to work on"
                           for key in step_type.inputs}
        if IMAGE in self.settings.asdict():
            self.settings[IMAGE].choices = ["each image"]
            self.settings[IMAGE].enabled = False
            self.settings[IMAGE].tooltip = "the pipeline runs on each image of the folder chosen in Batch analyse"
        for key, value in settings.items():
            if key == CHANNEL:
                self.settings[key].choices = list(range(max(n_channels, value + 1)))
            self.settings[key].value = value
        if step_type.result_name:
            self.settings[NAME].value = name
            self.settings[NAME].tooltip = "the name of this step's result, by which the steps below choose it"
        link_enabled(self.settings, step_type.enabled_by)

    def set_expanded(self, expanded):  # shows (or hides) the settings; the arrow as the main window's: ▼ or ▶
        # the arrow is text, so it takes the theme's text colour (an icon can be drawn black on the dark theme)
        self.arrow.setText("▼" if expanded else "▶")
        self.settings.native.setVisible(expanded)

    def step(self):  # -> Step with the settings as the widgets show them now
        settings = {}
        for key in setting_defaults(self.type):
            if key in self.type.inputs:
                settings[key] = self.refs[key].name if self.refs[key] else None
            else:
                value = self.settings[key].value
                settings[key] = int(value) if key == CHANNEL else value
        return Step(self.type, self.name, settings)

class PipelineWindow(QWidget):  # the pipeline window: functions (left) are added as steps of the pipeline (right)
    def __init__(self, step_types, panel_width, on_pipeline, parent=None):  # on_pipeline(path, steps)
        super().__init__(parent, Qt.WindowType.Window)  # its own window; parented so it takes napari's theme
        self.setWindowTitle("Pipeline")
        self._step_types, self._on_pipeline = step_types, on_pipeline
        self._path = None  # the pipeline file last saved or loaded
        self._steps = []  # _PipelineStep, top to bottom
        self._refreshing = False  # True while _refresh sets widgets (their change events are ignored)
        self._highlight = _highlight_colour()

        # left column: Image analysis above and Data analysis below, a half each with its own scroll bar and a
        # separator between them, then Add at the bottom right
        self._function_headers = []  # (header button, step type) of both halves
        halves = QWidget()
        halves_layout = QVBoxLayout(halves)
        halves_layout.setContentsMargins(0, 0, 0, 0)
        for title, types in (("Image analysis", [t for t in step_types if t.result_name]),
                             ("Data analysis", [t for t in step_types if not t.result_name])):
            if halves_layout.count():
                halves_layout.addWidget(_divider(2))  # the separator
            label = QLabel(title)
            label.setStyleSheet("font-weight: bold;")
            halves_layout.addWidget(label)
            halves_layout.addWidget(_scroll_area(self._function_list(types)), 1)  # 1: equal heights
        self._add_button = QPushButton("Add")
        self._add_button.setEnabled(False)
        self._add_button.setToolTip("add the selected function to its half: above the selected step if it is in that "
                                    "half, else at the bottom of the half")
        self._add_button.clicked.connect(self._add)
        left = self._column(None, halves, [None, self._add_button])

        # right column: the image steps and the data steps, two halves with a separator between them that scroll
        # together (one scroll area), each with a hint while it has no step; then Remove at the bottom left, Load and
        # Save at the bottom right
        steps = QWidget()
        steps_layout = QVBoxLayout(steps)
        steps_layout.setSpacing(10)
        self._halves = {}  # True (image steps) / False (data steps) -> (the half's layout: hint, then steps; hint)
        for image, title, hint in ((True, "Image analysis", "Select an image analysis function on the left, then "
                                                            "press Add."),
                                   (False, "Data analysis", "Optional: select a data analysis function on the left, "
                                                            "then press Add.")):
            if not image:
                steps_layout.addWidget(_divider(2))  # the separator
            steps_layout.addWidget(self._half(image, title, hint))
        steps_layout.addStretch()  # keeps the steps at the top
        self._steps_area = _scroll_area(steps)
        self._remove_button = QPushButton("Remove")
        self._remove_button.setEnabled(False)
        self._remove_button.setToolTip("remove the selected step (and its result, if it makes one)")
        self._remove_button.clicked.connect(self._remove)
        load_button, save_button = QPushButton("Load"), QPushButton("Save")
        load_button.clicked.connect(self._load)
        save_button.clicked.connect(self._save)
        right = self._column("Pipeline", self._steps_area, [self._remove_button, None, load_button, save_button])

        splitter = QSplitter(Qt.Orientation.Horizontal)  # the columns' widths can be dragged
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(1, 1)  # a wider window widens the pipeline
        left_width, right_width = 220, panel_width + 40  # the settings take the main window's dock width
        splitter.setSizes([left_width, right_width])
        QVBoxLayout(self).addWidget(splitter)
        self.resize(left_width + right_width + 40, 760)

    def _half(self, image, title, hint):  # one half of the steps (image or data) -> its widget: title, hint, steps
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        label = QLabel(title)
        label.setStyleSheet("font-weight: bold;")
        hint_label = QLabel(hint)
        hint_label.setWordWrap(True)
        hint_label.setStyleSheet("color: #808080;")
        layout.addWidget(label)
        steps = QVBoxLayout()
        steps.setSpacing(10)
        steps.addWidget(hint_label)
        layout.addLayout(steps)
        self._halves[image] = (steps, hint_label)
        return widget

    def _function_list(self, step_types):  # a header per function, with dividers
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(10)
        for step_type in step_types:
            if layout.count():
                layout.addWidget(_divider())
            header = _header(step_type.title, self._highlight)
            header.setToolTip(step_type.tooltip)
            header.clicked.connect(partial(self._select_function, header))
            layout.addWidget(header)
            self._function_headers.append((header, step_type))
        layout.addStretch()  # keeps the headers at the top
        return widget

    @staticmethod
    def _column(title, contents, buttons):  # a column: title (None: none), contents, a row of buttons
        column = QWidget()
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        if title:
            label = QLabel(title)
            label.setStyleSheet("font-weight: bold;")
            layout.addWidget(label)
        layout.addWidget(contents)
        row = QHBoxLayout()
        for button in buttons:  # None: a stretch, pushing the buttons after it to the right
            row.addStretch() if button is None else row.addWidget(button)
        layout.addLayout(row)
        return column

    def _selected_function(self):  # the step type whose header is selected; None if none is
        return next((step_type for header, step_type in self._function_headers if header.isChecked()), None)

    def _selected_step(self):  # the step whose header is selected; None if none is
        return next((step for step in self._steps if step.header.isChecked()), None)

    def _select_function(self, header):  # a function header clicked (the click has already checked / unchecked it)
        for other, _ in self._function_headers:
            if other is not header:
                other.setChecked(False)
        self._add_button.setEnabled(header.isChecked())

    def _select_step(self, step):  # a step header clicked (the click has already checked / unchecked it)
        for other in self._steps:
            if other is not step:
                other.header.setChecked(False)
        self._remove_button.setEnabled(step.header.isChecked())

    def _add(self):  # Add clicked: the selected function as a new step in its half (above the selected step if there)
        step_type = self._selected_function()
        if step_type is None:
            return
        settings = _panel_settings(step_type) if step_type.result_name else setting_defaults(step_type)
        wanted = {key: settings.pop(key, None) for key in step_type.inputs}  # main window's objects layer, if any
        selected = self._selected_step()
        half = [step for step in self._steps if bool(step.type.result_name) == bool(step_type.result_name)]
        if selected in half:
            index = self._steps.index(selected)
        elif half:
            index = self._steps.index(half[-1]) + 1  # the bottom of its half
        else:  # an empty half: image steps before every data step, data steps after every image step
            index = 0 if step_type.result_name else len(self._steps)
        name = None
        if step_type.result_name:
            name = unique_name(step_type.result_name, {step.name for step in self._steps if step.name})
        step = self._insert(index, step_type, name, settings)
        self._default_refs(step, self._steps[:index], wanted)
        self._refresh()
        QTimer.singleShot(0, lambda: self._steps_area.ensureWidgetVisible(step.frame))  # once it is laid out

    @staticmethod
    def _default_refs(step, above, wanted):  # a new step's inputs: wanted's name, else the nearest unused result above
        """
        An input that can be None (none_allowed) is None only if no result above can be chosen: the main window's
        Objects is None whenever it has no labels layers, which says nothing about the pipeline.
        """
        used = []
        for key in step.type.inputs:
            candidates = [other for other in above if other.type.result_name
                          and (key not in step.type.needs_parent or _may_have_parent(other))]
            named = next((other for other in candidates if other.name == wanted.get(key)), None)
            unused = [other for other in candidates if other not in used]
            step.refs[key] = named or (unused or candidates or [None])[-1]
            if key in step.type.none_allowed and step.refs[key] is None:
                step.refs[key] = _NO_RESULT_REF
            used.append(step.refs[key])

    def _insert(self, index, step_type, name, settings,  # a new _PipelineStep at index in the list and its half
                expanded=True):  # expanded: its settings shown
        """
        index keeps the list's order: every image step before every data step (the callers see to it).
        """
        n_channels = max([CHANNEL_CHOICES] + [len(t.panel[CHANNEL].choices) for t in self._step_types
                                              if t.result_name and CHANNEL in t.panel.asdict()])
        step = _PipelineStep(step_type, name, settings, self._highlight, n_channels, expanded)
        step.header.clicked.connect(partial(self._select_step, step))
        for widget in step.settings:
            if widget.name in step_type.inputs:
                widget.changed.connect(partial(self._input_chosen, step, widget.name))
            elif widget.name == NAME:
                widget.native.editingFinished.connect(partial(self._rename, step))
            else:  # e.g. a tick box that changes whether the step can run
                widget.changed.connect(self._setting_changed)
        image = bool(step_type.result_name)
        place = sum(bool(other.type.result_name) == image for other in self._steps[:index])  # its place in its half
        self._steps.insert(index, step)
        self._halves[image][0].insertWidget(place + 1, step.frame)  # + 1: after the half's hint
        return step

    def _remove(self):  # Remove clicked: the selected step goes; inputs that used its result are left not chosen
        step = self._selected_step()
        if step is None:
            return
        self._steps.remove(step)
        step.frame.setParent(None)
        step.frame.deleteLater()
        self._remove_button.setEnabled(False)
        self._refresh()  # clears each ref to it

    def _rename(self, step):  # Name box left or Enter pressed: the step takes it, made unique ('' or auto: default)
        text = step.settings[NAME].value.strip()
        if text.lower() in ("", "auto"):
            text = step.type.result_name
        # never 'None': an input set to None (no result) must not read as this step's result
        taken = {other.name for other in self._steps if other is not step and other.name} | {NO_RESULT}
        step.name = unique_name(text, taken)
        step.settings[NAME].value = step.name
        self._refresh()

    def _commit_names(self):  # takes in any Name box still being typed in (its editingFinished not yet sent)
        for step in self._steps:
            if step.type.result_name and step.settings[NAME].value != step.name:
                self._rename(step)

    def _input_chosen(self, step, key, name):  # an input's dropdown changed by the user: its ref follows
        if self._refreshing:
            return
        step.refs[key] = self._ref_named(step, key, name, self._steps[:self._steps.index(step)])
        self._refresh()

    @staticmethod
    def _ref_named(step, key, name, above):  # the ref for an input set to name: a step above, _NO_RESULT_REF or None
        if name == NO_RESULT and key in step.type.none_allowed:
            return _NO_RESULT_REF
        return next((other for other in above if other.type.result_name and other.name == name), None)

    def _setting_changed(self, *_):  # any other setting changed by the user: flags and greying may change
        if not self._refreshing:
            self._refresh()

    def _refresh(self):  # after any change: each step's divider, input choices, greyed settings, header and flags
        self._refreshing = True
        try:
            layers = {}  # the results above the step refreshed: name -> _Layer
            for i, step in enumerate(self._steps):
                first_of_half = i == 0 or bool(self._steps[i - 1].type.result_name) != bool(step.type.result_name)
                step.divider.setVisible(not first_of_half)
                above = [other for other in self._steps[:i] if other.type.result_name]
                for key in step.type.inputs:
                    choices = [other for other in above if key not in step.type.needs_parent or _may_have_parent(other)]
                    if key in step.type.none_allowed:
                        choices.append(_NO_RESULT_REF)  # None, last (as the main window's Objects)
                    if step.refs[key] not in choices:  # its step was removed, or moved below
                        step.refs[key] = None
                    widget = step.settings[key]
                    set_choices(widget, [other.name for other in choices])
                    if step.refs[key]:
                        widget.value = step.refs[key].name
                    else:
                        widget.native.setCurrentIndex(-1)  # shown empty
                    unset = step.refs[key] is None
                    widget.native.setStyleSheet(f"border: 1px solid {FLAG_COLOUR};" if unset else "")
                    widget.tooltip = (f"choose the result of a step above: {_setting_label(step.type, key)} isn't "
                                      f"chosen" if unset else step.input_tips[key])
                for setting, key in (step.type.parent_only or {}).items():
                    allowed = step.refs[key] is not None and _may_have_parent(step.refs[key])
                    if not allowed:
                        step.settings[setting].value = False
                    step.settings[setting].enabled = allowed
                current = step.step()
                problems = step_problems(current, layers)
                if step.type.result_name:
                    layers[step.name] = _result_layer(current, layers)
                    target = step.name
                else:
                    target = ", ".join(ref.name if ref else "?" for ref in step.refs.values())
                step.header.setText(f"{i + 1}. {step.type.title}   →   {target}")
                step.header.setStyleSheet(_header_style(self._highlight, bool(problems)))
                step.header.setToolTip("\n".join(problems))
            for image, (_, hint) in self._halves.items():
                hint.setVisible(not any(bool(step.type.result_name) == image for step in self._steps))
        finally:
            self._refreshing = False

    def set_steps(self, steps):  # replaces the window's steps with these (collapsed); inputs found by name above
        for step in self._steps:
            step.frame.setParent(None)
            step.frame.deleteLater()
        self._steps = []
        self._remove_button.setEnabled(False)
        steps = [s for s in steps if s.type.result_name] + [s for s in steps if not s.type.result_name]
        for step in steps:
            settings = dict(step.settings)
            wanted = {key: settings.pop(key, None) for key in step.type.inputs}
            new = self._insert(len(self._steps), step.type, step.name, settings, expanded=False)
            for key, name in wanted.items():
                new.refs[key] = self._ref_named(new, key, name, self._steps[:-1])
        self._refresh()

    def _set_path(self, path):  # the file last saved or loaded: in the title, and where the next dialog opens
        self._path = path
        _folders["pipeline"] = os.path.dirname(path)
        self.setWindowTitle(f"Pipeline: {os.path.basename(path)}")

    def _save(self):  # Save clicked: writes the pipeline to a file, which becomes Batch analyse's pipeline
        self._commit_names()
        steps = [step.step() for step in self._steps]
        problems = pipeline_problems(steps)
        if problems:
            QMessageBox.warning(self, "Pipeline not saved", "Fix these first:\n\n" + "\n".join(problems))
            return
        start = self._path or os.path.join(_start_folder("pipeline"), "pipeline.json")
        path, _ = QFileDialog.getSaveFileName(self, "Save pipeline", start, FILE_FILTER)
        if not path:  # cancelled
            return
        if not path.lower().endswith(".json"):
            path += ".json"
        try:
            write_pipeline(path, steps)
        except OSError as error:
            QMessageBox.warning(self, "Pipeline not saved", f"'{path}' couldn't be written: {error}")
            return
        self._set_path(path)
        self._on_pipeline(path, steps)

    def _load(self):  # Load clicked: replaces the pipeline with a file's (Batch analyse's pipeline if it can run)
        path, _ = QFileDialog.getOpenFileName(self, "Load pipeline", _start_folder("pipeline"), FILE_FILTER)
        if not path:  # cancelled
            return
        try:
            steps, notes = read_pipeline(path, self._step_types)
        except PipelineError as error:
            QMessageBox.warning(self, "Pipeline not loaded", str(error))
            return
        self.set_steps(steps)
        self._set_path(path)
        problems = pipeline_problems(steps)
        if problems:
            QMessageBox.warning(self, "Pipeline loaded with problems",
                                "It can't run, or be chosen in Batch analyse, until these are fixed and it is saved "
                                "again:\n\n" + "\n".join(problems + notes))
            return
        self._on_pipeline(path, steps)
        if notes:
            QMessageBox.information(self, "Pipeline loaded", "\n".join(notes))


########################################################################################################################
###                                                                                                                  ###
###   3. BATCH ANALYSE PANEL                                                                                         ###
###                                                                                                                  ###
########################################################################################################################
# The panel in the main window's dock: Edit pipeline (the pipeline window) and Load pipeline, with the chosen pipeline
# file written underneath; Select images and the Harmony archive tick box side by side, with the chosen folder's number
# of images underneath (no folder name, which could hide the count; the folder is in the label's tooltip); View images,
# or with Harmony archive ticked the archive options in its place; then Run! and Threads. Run! is enabled once a
# pipeline that can run and a folder with images are both chosen, and not while a run is going on (or an archive is
# read). Threads is how many images are analysed at once, each on one thread, up to the computer's number of logical
# CPUs; it starts at half of them, or, with more than 8, at all but 4 (immersa_harmony_tools.py's thread_counts, as
# Harmony compile's Threads). More threads need more memory: each holds one image and its results while it works, about
# 1 GB for 4 channels of 10 x 2160 x 2160 (measured: 0.87 GB for 2 channels). Nothing limits it: a run warns once if the
# computer's free memory runs low (immersa_harmony_tools.py's memory_warning), rather than Immersa estimating what
# images and steps will take.
# Harmony archive unticked, the folder's images are its .tif / .tiff files; a folder with none that looks like an
# archive says to tick Harmony archive. Ticked, Select images chooses a Harmony 5.x archive (the archive folder, its hs
# folder or a measurement folder), and its images are its fields, read from their planes. It is ticked by hand, not
# guessed from the folder, as a folder of compiled files may sit next to (or in) an archive. Everything about the
# archive is immersa_harmony_tools.py's ArchiveChoice: reading it in the background (the label says 'Reading
# archive...', and napari keeps responding), keeping the archive chosen before when a folder can't be used, its layout,
# and the layout and summary windows; this panel only holds the widgets, kept up to date by _show_harmony each time the
# ArchiveChoice sends changed. The archive options (Edit layout and Load layout, with the layout file underneath) show
# only while Harmony archive is ticked, in View images' place (only one of them is shown, so neither mode shows the
# other's buttons greyed out or leaves a gap: the panel is a row shorter while unticked). View images (enabled once a
# folder with images is chosen) shows the images window (ImagesWindow): the folder's .tif / .tiff files by name, one
# entry per file (a time series is one), with a filter; Add, or a double-click, opens those chosen in napari as File >
# Open does (on_open, immersa.py's viewer.open: their pixel size and channel looks apply), one after another in the main
# thread (napari pauses for each: about 0.4 s for 373 MB), asking first if their data need more memory than is free. An
# archive's planes are always flatfield corrected with its profiles; with no layout, Run! first asks (a popup) whether
# to go on with every well, with Harmony's names. Ticking or unticking reads the chosen folder again in the new way. The
# tables of a run on an archive are saved in the archive folder (next to hs), as for a folder of images; the archive's
# settings and warnings are written at the start of the run log, and each image's planes not found (read blank) on its
# line.
# The panel takes the image step types from immersa.py and adds the data step types (group 5) to them.
#
# FLOW (in call order)
#   Edit pipeline click          -> _edit()                     => the pipeline window shown (made on the first click)
#   Load pipeline click          -> _load()
#     1. read_pipeline(path), pipeline_problems                  (an error or problem: message, nothing changed)
#     2. set_pipeline(path, steps)                              => the file written under the buttons, Run! updated
#   pipeline window Save / Load  -> set_pipeline(path, steps)
#   Select images click          -> _select_images()
#     ticked:   harmony.ArchiveChoice.choose(folder)            => read in the background; changed when read
#     unticked: _show_folder(folder)                            => list_images(folder): its number of images (or, if
#                                                                  it looks like an archive, a hint) written under the
#                                                                  button, Run! updated
#   Harmony compile ended        -> set_image_folder(hs folder)  => Harmony archive unticked (the compiled .tif files
#                                                                  are the images); _show_folder(folder)
#   ArchiveChoice changed        -> _show_harmony()             => ticked: the archive's totals_text (or
#                                                                  reading_text), the layout, the buttons, Run! updated
#   Harmony archive ticked / unticked -> _harmony_toggled(ticked) => View images or the archive options shown (the
#                                                                  images window hidden when ticked); the chosen
#                                                                  folder read again (choose, or _show_folder)
#   View images click            -> _view_images()              => ImagesWindow(on_open).show_folder(image folder)
#     |- set_folder(folder)                                        the folder's files listed (image_files: group 4);
#                                                                  also by _show_folder, for a window left open
#     filter typed               -> _filter_list()              => only the files whose names hold it listed
#     Add click, double-click    -> _add(paths)
#       1. _memory_needed(paths), _free_memory()                   (more than free: a question; No: nothing opened)
#       2. for each path: on_open(path)                            (an error: message; the next one opened)
#   Edit layout click            -> ArchiveChoice.edit_layout()
#   Load layout click            -> ArchiveChoice.load_layout()
#   Run! click                   -> _run()
#     1. read_pipeline, pipeline_problems                        again: the file may have changed since
#     2. ticked:   ArchiveChoice.confirm_layout('analysed')      (no layout: a popup; Cancel: no run)
#                  harmony.HarmonySource(folder chosen, layout)  => images, read (ArchiveError / LayoutError: message,
#                                                                  no run)
#        unticked: list_images(folder)                          => images, again
#     3. make_output_folder(image or archive folder, pipeline, steps) => the run's output folder and file name suffix,
#                                                                  the pipeline saved there (an error: message, no run)
#     4. BatchRun(steps, images, threads, ..., folder, suffix, read, notes).start() => progress window; Run! disabled
#          (read: HarmonySource.read, notes: its settings and warnings; unticked: none)
#   run ended                    -> _run_finished()             => Run! enabled again

def _image_count(images):  # '7 images', or '12 images from 4 files' when time series give one per timepoint
    n_files = len({image_file(path)[0] for path in images})
    text = f"{len(images)} image{'s' if len(images) != 1 else ''}"
    return text if n_files == len(images) else f"{text} from {n_files} file{'s' if n_files != 1 else ''}"

class BatchPanel:  # the Batch analyse panel; .native is its Qt widget, as for the magicgui panels
    def __init__(self, step_types, panel_width, on_view=None,  # step_types: image step types; panel_width: dock width
                 on_open=None):
        """
        on_view: the Harmony layout window's View image (immersa_harmony_tools.py's LayoutWindow; None: no such row).
        on_open(path): opens an image file in napari, for View images (None: no View images button).
        """
        self._step_types = tuple(step_types) + DATA_STEP_TYPES
        self._panel_width = panel_width
        self._pipeline_path = None  # the chosen pipeline file (None until one is chosen)
        self._chosen_folder = None  # the folder last chosen with Select images, whether or not it has images
        self._image_folder = None  # the chosen folder, if it has images (ticked: the archive's, once read and usable)
        self._window = None  # the pipeline window, made on the first Edit pipeline click
        self._images_window = None  # View images' window, made on its first click
        self._on_open = on_open
        self._run_window = None  # the progress window of the last run
        self._running = False

        self.native = QWidget()
        # ticked: the archive and layout
        self._archive = harmony.ArchiveChoice(self.native, "Batch analyse", True, on_view)
        self._archive.changed.connect(self._show_harmony)
        grid = QGridLayout(self.native)
        edit, load = QPushButton("Edit pipeline"), QPushButton("Load pipeline")
        self._select_button = QPushButton("Select images")
        edit.setToolTip("open the pipeline window, to make or change a pipeline and save it")
        load.setToolTip("choose a saved pipeline (.json) to run")
        edit.clicked.connect(self._edit)
        load.clicked.connect(self._load)
        self._select_button.clicked.connect(self._select_images)
        self._harmony_box = QCheckBox("Harmony archive")
        self._harmony_box.setToolTip("tick to analyse a Harmony 5.x archive directly: each field of each well is an "
                                     "image, read from the archive's planes, and each well a sample. Untick for a "
                                     "folder of .tif / .tiff images")
        self._harmony_box.toggled.connect(self._harmony_toggled)
        self._pipeline_label = QElidingLabel("No pipeline chosen")
        self._images_label = QElidingLabel("No image folder chosen")
        self._run_button = QPushButton("Run!")
        self._run_button.setEnabled(False)
        self._run_button.setToolTip("run the pipeline on every image of the folder or archive (needs both chosen). The "
                                    "tables are saved in a folder named after the pipeline in the image folder (or "
                                    "archive folder), their names ending in _<pipeline>_<date>_<time>, with the "
                                    "pipeline as run")
        self._run_button.clicked.connect(self._run)
        total, start = harmony.thread_counts()
        self._threads = QSpinBox()
        self._threads.setRange(1, total)
        self._threads.setValue(start)
        self._threads.setToolTip("how many images are analysed at once, each on one thread. Each thread holds its "
                                 "image and results: about 1 GB for 4 channels of 10 x 2160 x 2160, so too many "
                                 "threads can run out of memory. The run warns if the computer's memory runs low")
        threads_row = QHBoxLayout()
        for widget in (QLabel("Threads:"), self._threads, QLabel(f"/ {total}")):
            threads_row.addWidget(widget)
        threads_row.addStretch()
        # View images (unticked) or the archive options (ticked), in the same row: only one is shown (_harmony_toggled)
        self._view_button = QPushButton("View images")
        self._view_button.setToolTip("list the folder's images, to open some in napari (as File > Open does)")
        self._view_button.clicked.connect(self._view_images)
        self._view_button.setEnabled(False)  # until a folder with images is chosen
        grid.addWidget(edit, 0, 0)
        grid.addWidget(load, 0, 1)
        grid.addWidget(self._pipeline_label, 1, 0, 1, 2)
        grid.addWidget(self._select_button, 2, 0)
        grid.addWidget(self._harmony_box, 2, 1)
        grid.addWidget(self._images_label, 3, 0, 1, 2)
        grid.addWidget(self._view_button, 4, 0, 1, 2)
        grid.addWidget(self._harmony_options(), 4, 0, 1, 2)  # (a hidden widget takes no room in the grid)
        grid.addWidget(self._run_button, 5, 0, 1, 2)
        grid.addLayout(threads_row, 6, 0, 1, 2)
        self._harmony_toggled(False)

    def _harmony_options(self):  # the archive options (shown in View images' place while ticked) -> their widget
        self._options = QWidget()
        grid = QGridLayout(self._options)
        grid.setContentsMargins(0, 0, 0, 0)
        self._edit_layout, self._load_layout = QPushButton("Edit layout"), QPushButton("Load layout")
        self._edit_layout.setToolTip("open the layout window, to name the archive's plates and wells and leave "
                                       "wells out, and save it as a layout file")
        self._load_layout.setToolTip("choose a saved layout (.csv) for the archive")
        self._edit_layout.clicked.connect(self._archive.edit_layout)
        self._load_layout.clicked.connect(self._archive.load_layout)
        self._layout_label = QElidingLabel()
        grid.addWidget(self._edit_layout, 0, 0)
        grid.addWidget(self._load_layout, 0, 1)
        grid.addWidget(self._layout_label, 1, 0, 1, 2)
        return self._options

    def _edit(self):  # Edit pipeline clicked: shows the pipeline window (as it was left, if made before)
        if self._window is None:
            self._window = PipelineWindow(self._step_types, self._panel_width, self.set_pipeline,
                                          parent=self.native.window())
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()

    def _load(self):  # Load pipeline clicked: a pipeline file that can run becomes the pipeline
        path, _ = QFileDialog.getOpenFileName(self.native.window(), "Load pipeline", _start_folder("pipeline"),
                                              FILE_FILTER)
        if not path:  # cancelled
            return
        try:
            steps, notes = read_pipeline(path, self._step_types)
        except PipelineError as error:
            show_error(f"Batch analyse: {error}")
            return
        problems = pipeline_problems(steps)
        if problems:
            show_error(f"Batch analyse: '{os.path.basename(path)}' can't run: " + "; ".join(problems) +
                       ". Load it in the pipeline window to fix it.")
            return
        if notes:
            show_warning("Batch analyse: " + "; ".join(notes))
        self.set_pipeline(path, steps)

    def set_pipeline(self, path, steps):  # makes the file the pipeline (Load pipeline, or the pipeline window)
        self._pipeline_path = path
        _folders["pipeline"] = os.path.dirname(path)
        self._pipeline_label.setText(f"{os.path.basename(path)} ({len(steps)} step{'s' if len(steps) != 1 else ''})")
        self._pipeline_label.setToolTip(path)
        self._update_run_button()


    def _select_images(self):  # Select images clicked: the folder (or archive) chosen is read for its images
        harmony_on = self._harmony_box.isChecked()
        title = "Select Harmony archive" if harmony_on else "Select image folder"
        folder = QFileDialog.getExistingDirectory(self.native.window(), title, _start_folder("images"))
        if not folder:  # cancelled
            return
        _folders["images"] = folder
        self._chosen_folder = folder
        if harmony_on:
            self._archive.choose(folder)  # read in the background: _show_harmony follows
        else:
            self._show_folder(folder)

    def set_image_folder(self, folder):  # a folder of .tif images becomes the image folder (a Harmony compile's)
        _folders["images"] = folder
        self._chosen_folder = folder
        if self._harmony_box.isChecked():
            self._harmony_box.setChecked(False)  # its _harmony_toggled reads the folder as .tif images
        else:
            self._show_folder(folder)

    def _show_folder(self, folder):  # Harmony archive unticked: the folder's number of .tif images, under the button
        images = list_images(folder) if os.path.isdir(folder) else []
        self._image_folder = folder if images else None
        self._view_button.setEnabled(bool(images))
        if self._images_window is not None:  # the images window (if made) lists the new folder; none: hidden
            self._images_window.set_folder(self._image_folder)
        if images:
            self._images_label.setText(_image_count(images))
        elif harmony.looks_like_archive(folder):
            self._images_label.setText("A Harmony archive? Tick Harmony archive")
        else:
            self._images_label.setText("No .tif / .tiff images")
        self._images_label.setToolTip(folder)
        self._update_run_button()

    def _show_harmony(self):  # Harmony archive ticked: the archive's totals (or 'Reading ...') and the layout
        archive = self._archive
        self._layout_label.setText(archive.layout_text())
        self._layout_label.setToolTip(archive.layout_path or "")
        ready = bool(archive.folder) and not archive.reading
        self._edit_layout.setEnabled(ready)
        self._load_layout.setEnabled(ready)
        if not self._harmony_box.isChecked():
            return
        self._image_folder = None
        if archive.reading:
            self._images_label.setText(archive.reading_text())  # updated every 250 ms while reading
            self._images_label.setToolTip(f"{archive.reading}: the layout buttons and Run! are available once it is "
                                          f"read")
        elif archive.folder:
            if archive.totals()[2]:  # any images
                self._image_folder = archive.folder
            self._images_label.setText(archive.totals_text())
            self._images_label.setToolTip(archive.folder)
        else:
            folder = archive.refused or self._chosen_folder or ""
            self._images_label.setText("Not a usable Harmony archive" if folder else "No archive chosen")
            self._images_label.setToolTip(folder)
        self._update_run_button()

    def _harmony_toggled(self, ticked):  # Harmony archive (un)ticked: View images or options shown; folder read again
        self._view_button.setVisible(not ticked and self._on_open is not None)  # (no on_open: never shown)
        self._options.setVisible(ticked)
        if ticked and self._images_window is not None:
            self._images_window.hide()
        self._select_button.setToolTip(
            "choose a Harmony 5.x archive: the archive folder (which holds 'hs'), its hs folder or a measurement "
            "folder" if ticked else
            "choose the folder of images to run the pipeline on: each .tif / .tiff file directly in it")
        if not self._chosen_folder:
            self._show_harmony()
        elif ticked:
            self._archive.choose(self._chosen_folder)  # quick if read before: the archive is kept while unchanged
        else:
            self._show_folder(self._chosen_folder)

    def _view_images(self):  # View images clicked: the images window, listing the chosen folder (made on first click)
        if self._images_window is None:
            self._images_window = ImagesWindow(self._on_open, parent=self.native.window())
        self._images_window.show_folder(self._image_folder)

    def _update_run_button(self):  # Run! enabled only with a pipeline and an image folder chosen, and no run going on
        self._run_button.setEnabled(bool(self._pipeline_path and self._image_folder) and not self._running)

    def _run(self):  # Run! clicked: checks the pipeline and images again, makes the output folder, starts the run
        try:
            steps, _ = read_pipeline(self._pipeline_path, self._step_types)
        except PipelineError as error:
            show_error(f"Batch analyse: {error}")
            return
        problems = pipeline_problems(steps)
        if problems:
            show_error(f"Batch analyse: '{os.path.basename(self._pipeline_path)}' can't run: " + "; ".join(problems))
            return
        source = None
        if self._harmony_box.isChecked():
            if not self._archive.confirm_layout("analysed"):
                return
            try:
                source = harmony.HarmonySource(self._archive.source, self._archive.layout_path)
            except (harmony.ArchiveError, harmony.LayoutError) as error:
                show_error(f"Batch analyse: {error}")
                return
            images, out_base = source.images, source.folder  # the archive folder, not hs
            if not images:
                show_error("Batch analyse: every well is excluded by the layout")
                return
        else:
            out_base = self._image_folder
            images = list_images(out_base) if os.path.isdir(out_base) else []
            self._show_folder(out_base)
            if not images:
                show_error("Batch analyse: the image folder has no .tif / .tiff images now")
                return
        try:
            out_folder, suffix = make_output_folder(out_base, self._pipeline_path, steps)
        except OSError as error:
            show_error(f"Batch analyse: the output folder couldn't be made in '{out_base}': {error}")
            return
        title = f"{os.path.basename(self._pipeline_path)} on {self._images_label.text()}"
        self._running = True
        self._run_button.setText("Running...")
        self._update_run_button()
        self._run_window = BatchRun(steps, images, self._threads.value(), title, out_folder, suffix,
                                    self._run_finished, read=source.read if source is not None else None,
                                    notes=source.notes if source is not None else (), parent=self.native.window())
        self._run_window.show()
        self._run_window.start()

    def _run_finished(self):  # the run has ended (all images done, or stopped) and its tables are saved: Run! back
        self._running = False
        self._run_button.setText("Run!")
        self._update_run_button()


class ImagesWindow(QWidget):  # View images' window: a folder's images listed by file, those chosen opened in napari
    def __init__(self, on_open, parent=None):  # on_open(path): opens an image file in napari (BatchPanel's)
        super().__init__(parent, Qt.WindowType.Window)  # its own window; parented so it takes napari's theme
        self._on_open = on_open
        self.resize(380, 480)
        self._filter = QLineEdit()
        self._filter.setPlaceholderText("Filter by name")
        self._filter.setClearButtonEnabled(True)
        self._filter.textChanged.connect(self._filter_list)
        self._list = QListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)  # Ctrl / Shift for several
        self._list.itemSelectionChanged.connect(self._update_add)
        self._list.itemDoubleClicked.connect(lambda item: self._add([item.data(Qt.ItemDataRole.UserRole)]))
        self._status = QLabel()
        self._add_button = QPushButton("Add")
        self._add_button.setToolTip("open the images chosen in napari, as File > Open does (double-click: one image)")
        self._add_button.clicked.connect(self._add_chosen)
        close = QPushButton("Close")
        close.clicked.connect(self.hide)
        buttons = QHBoxLayout()
        buttons.addWidget(self._status, 1)
        buttons.addWidget(self._add_button)
        buttons.addWidget(close)
        layout = QVBoxLayout(self)
        layout.addWidget(self._filter)
        layout.addWidget(self._list, 1)
        layout.addLayout(buttons)
        self._update_add()

    def show_folder(self, folder):  # lists a folder's images and shows the window in front
        self.set_folder(folder)
        self.show()
        self.raise_()
        self.activateWindow()

    def set_folder(self, folder):  # lists a folder's .tif / .tiff files (image_files); None: the window hidden
        if not folder:
            self.hide()
            return
        self.setWindowTitle(f"Images: {os.path.basename(os.path.normpath(folder)) or folder}")
        self._list.clear()
        for path in image_files(folder):
            item = QListWidgetItem(os.path.basename(path))
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self._list.addItem(item)
        self._filter_list()

    def _filter_list(self):  # lists only the files whose names hold the filter's text (any case); the count shown
        text = self._filter.text().strip().lower()
        for row in range(self._list.count()):
            item = self._list.item(row)
            item.setHidden(text not in item.text().lower())
        shown = sum(not self._list.item(row).isHidden() for row in range(self._list.count()))
        total = self._list.count()
        self._status.setText(f"{shown} image{'s' if shown != 1 else ''}" if shown == total else
                             f"{shown} of {total} images")
        self._update_add()

    def _chosen(self):  # the paths of the files chosen and listed, in list order
        return [item.data(Qt.ItemDataRole.UserRole) for item in
                sorted(self._list.selectedItems(), key=self._list.row) if not item.isHidden()]

    def _update_add(self):  # Add enabled only with files chosen
        self._add_button.setEnabled(bool(self._chosen()))

    def _add_chosen(self):  # Add clicked: the files chosen opened
        self._add(self._chosen())

    def _add(self, paths):  # opens each file in napari, one after another (main thread: napari pauses for each)
        """
        Asks first if the images need more memory than is free (_memory_needed). The button reads 'Loading k of n...'
        (repainted between files: user input waits), with a wait cursor. A file that can't be opened shows an error,
        and the next one is opened.
        """
        if not paths:
            return
        needed, free = _memory_needed(paths), _free_memory()
        if free is not None and needed > free:
            answer = QMessageBox.question(
                self, "View images", f"The {len(paths)} image{'s' if len(paths) != 1 else ''} chosen need about "
                f"{needed / 1e9:.1f} GB of memory, and {free / 1e9:.1f} GB is free. Open them anyway?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))
        try:
            for k, path in enumerate(paths, 1):
                self._add_button.setText(f"Loading {k} of {len(paths)}...")
                self._add_button.setEnabled(False)
                QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)  # the text shown
                try:
                    self._on_open(path)
                except Exception as error:  # e.g. a damaged file: the next one is still opened
                    show_error(f"View images: {os.path.basename(path)} couldn't be opened ({error})")
        finally:
            QApplication.restoreOverrideCursor()
            self._add_button.setText("Add")
            self._update_add()

def _memory_needed(paths):  # bytes the images' data take in memory: from each .tif's shape and type, else its size
    total = 0
    for path in paths:
        try:
            with tifffile.TiffFile(path) as tif:
                series = tif.series[0]
                total += int(np.prod(series.shape)) * series.dtype.itemsize
        except Exception:  # not a .tif tifffile can read: its file's size (its reader reports any error)
            total += os.path.getsize(path) if os.path.isfile(path) else 0
    return total

def _free_memory():  # bytes of memory programs can still take (psutil's available); None if psutil can't say
    try:
        import psutil  # (comes with napari)
        return psutil.virtual_memory().available
    except Exception:
        return None


########################################################################################################################
###                                                                                                                  ###
###   4. BATCH RUN                                                                                                   ###
###                                                                                                                  ###
########################################################################################################################
# Runs a pipeline on a list of images, several at once, and saves the tables. A thread pool of Threads workers takes
# the images in order; a worker runs the whole pipeline on one image at a time (_analyse_image): reads the file, runs
# each image step in turn, giving it the results of the steps above, then measures the results for every table (group
# 6). The steps' and measurements' numba functions release the GIL (nogil), so the workers really run at the same time;
# they share no image data, only the run state (_RunState). A worker keeps an image's results only until they are
# measured, and hands back the measurements and the number of objects in each result.
# The progress window (BatchRun) shows the images complete (analysed or failed) out of the total, the time taken and
# an estimate of the time left, a bar with the percentage, and a line per image (also written to the run log). Its
# timer collects the finished images from a queue every 250 ms, so the workers never touch a widget, and passes their
# measurements to the writer thread, which writes the tables (_Output, group 7): one thread, so files are written in
# order and the window never waits for a file. An image that fails (e.g. it hasn't the chosen channel) is logged, its
# traceback printed to the console (once for each different error), and the run goes on without it. Stop, or closing
# the window, starts no more images; those being analysed stop after their current step (a thread can't be stopped in
# the middle of one), and a closed window closes once they have. When every image has ended, the tables are finished
# (complete, or still _incomplete if the run was stopped) before Run! is enabled again.
# Files are read as napari's viewer.open reads them: with the reader set for the file type in napari's settings, else
# with napari's own reader (where viewer.open would ask which to use), else with the only one that can read it.
# Each image is arranged as (channel, z, y, x) by its axes: the .tif's own, from its OME or ImageJ metadata, where the
# data read has the shape tifffile gives (tif_layout); else by its number of dimensions: 2D (y, x), 3D (z, y, x), 4D
# (channel, z, y, x), 5D (timepoint, channel, z, y, x). Missing axes get length 1, so a 2D image is analysed as one z
# slice. A plain .tif with no axes metadata can't tell channels from z slices, so a 3D one is taken as (z, y, x). A
# time series is listed as one image per timepoint, '<file> [t<k>]' (k = 1, 2, ...), each read on its own with
# tifffile: memory-mapped where the file allows it (uncompressed, as Harmony compile writes), so only that timepoint
# is read, else the whole file is read and the timepoint taken. A run
# on a Harmony archive is given read (HarmonySource.read) instead, which reads each field from its planes and notes
# any planes not found (read blank; logged on the image's line, and counted in the summary), and notes (the archive's
# settings and warnings), logged at the start of the run.
# A .tif's pixel size (pixel_size, from its OME or ImageJ metadata) isn't used by the run (the analysis is in voxels):
# immersa.py makes it an image layer's scale.
#
# FLOW (in call order)
#   Select images / Run! -> list_images(folder)            => the images of the .tif / .tiff files directly in it, in
#                                                             natural order: one per file, or per timepoint
#                             |- image_files(folder)          the files (also listed by View images, group 3)
#                                  |- _natural_key            img2 before img10
#                             |- timepoints(file)             its number of timepoints
#                                  |- tif_layout              the .tif's axes and shape (its metadata's, else by dims)
#   (separate) pixel_size(.tif) => (z, y, x) in µm, None where unknown; called by immersa.py's fit_layer_units
#   Run!                 -> BatchRun(steps, images, threads, title, folder, suffix, on_finished, read, notes).start()
#     0. result_layers(steps), plan_tables(steps)          => the results' channels and parents; the tables (group 5)
#        _Output(folder, tables, images).start()           => objects tables' _incomplete files (writer thread)
#        notes logged                                         (a Harmony archive's settings and warnings)
#     1. no read given: reader_for(image), once per file type => napari reader plugin, or None (tifffile)
#     2. for each image, queued on the thread pool:
#        _analyse_image(image, steps, tables, ...)         => number of objects in each result, seconds, measurements,
#                                                             the reader's notes
#          |- read_image(image, reader), or read(image)       the image array: (channel, z, y, x)
#               |- image_file                                 its file, and its timepoint for one of a time series
#               |- tif_layout / axes_for, as_tczyx            its axes; arranged as (timepoint, channel, z, y, x)
#          |- for each image step: its type's run(image array, results, settings) => its result, added to results
#          |- _ImageMeasures(image, results, layers)          the measurements, each worked out once (group 6)
#          |- for each table: its measure(measurements)    => the table's columns for this image
#     3. every 250 ms: _tick()                             => finished images logged; counts, times and bar updated
#          |- _save(_Output.add, image, measurements)         kept and written to the _incomplete files (writer)
#          |- harmony.memory_warning("images")                free memory low: logged and shown, once
#          |- _time_left                                      from the mean time per image so far and the images
#                                                             still being analysed
#     4. once every image has ended: _end_images()         => _save(_Output.finish, complete) (writer thread)
#     5. once the tables are written: _end()               => summary, Close button, on_finished (Run! enabled)
#   Stop click, or window closed while running -> _stop()  => no more images started; running ones stop after their
#                                                             current step

IMAGE_EXTENSIONS = (".tif", ".tiff")
POSITIONAL_AXES = {2: "YX", 3: "ZYX", 4: "CZYX", 5: "TCZYX"}  # an image's axes when its file doesn't give them
TIMEPOINT = re.compile(r"(.*) \[t(\d+)\]")  # one timepoint of a time series: '<file path> [t<k>]', k = 1, 2, ...

def list_images(folder):  # the images of the .tif / .tiff files directly in a folder, in natural order
    """
    One image per file, or for a time series one per timepoint: '<file path> [t1]', '<file path> [t2]', ... (see
    timepoints). Subfolders are not looked in.
    """
    images = []
    for path in image_files(folder):
        n = timepoints(path)
        images += [path] if n == 1 else [f"{path} [t{k}]" for k in range(1, n + 1)]
    return images

def image_files(folder):  # the .tif / .tiff files directly in a folder, in natural order (also for View images)
    names = [name for name in os.listdir(folder)
             if name.lower().endswith(IMAGE_EXTENSIONS) and not name.startswith(".")  # '._x.tif': macOS's, not images
             and os.path.isfile(os.path.join(folder, name))]
    return [os.path.join(folder, name) for name in sorted(names, key=_natural_key)]

def _natural_key(name):  # sort key that orders numbers by value: 'img2' before 'img10'
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name.lower())]

def image_file(path):  # an image's path -> (its file, timepoint 0, 1, ... for one of a time series, else None)
    match = TIMEPOINT.fullmatch(path)
    return (match.group(1), int(match.group(2)) - 1) if match else (path, None)

def tif_layout(path):  # a .tif's (axes, shape) as tifffile reads it (length 1 axes dropped); None if unreadable
    """
    The axes are letters of 'TCZYX' in the data's order, from the file's OME or ImageJ metadata (e.g. 'CYX' for a 2D
    image with channels). A file whose metadata gives no such axes (a plain .tif, or other letters) takes them from its
    number of dimensions (POSITIONAL_AXES); None if that isn't 2-5, or the file can't be read as a .tif.
    """
    try:
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            axes, shape = series.axes, tuple(series.shape)
    except Exception:  # not a .tif tifffile can read: the image's reader decides (and reports any error)
        return None
    if not (axes.endswith("YX") and set(axes) <= set("TCZYX") and len(set(axes)) == len(axes)):
        axes = POSITIONAL_AXES.get(len(shape))
    return (axes, shape) if axes else None

def axes_for(path, shape):  # axes of an image file's data of this shape: the .tif's own if the shape is theirs
    """
    Else by the number of dimensions (POSITIONAL_AXES). Raises ValueError for data that isn't 2D to 5D. Used by Batch
    analyse and by immersa.py's panels for image layers.
    """
    layout = tif_layout(path) if path and str(path).lower().endswith(IMAGE_EXTENSIONS) else None
    if layout and tuple(shape) == layout[1]:
        return layout[0]
    if len(shape) not in POSITIONAL_AXES:
        raise ValueError(f"the image is {len(shape)}D, not 2D to 5D")
    return POSITIONAL_AXES[len(shape)]

UM_PER_UNIT = {"µm": 1.0, "um": 1.0, "micron": 1.0, "microns": 1.0, "micrometer": 1.0, "nm": 1e-3, "nanometer": 1e-3,
               "mm": 1e3, "millimeter": 1e3, "cm": 1e4, "m": 1e6, "meter": 1e6, "Å": 1e-4}  # lengths' units, in µm

def pixel_size(path):  # a .tif's voxel size in µm -> (z, y, x), each None where the file doesn't give it
    """
    From its OME metadata (Pixels' PhysicalSizeX / Y / Z and their units, µm if none is given: Harmony compile writes
    them), else its ImageJ metadata (the X and Y resolution tags, in pixels per unit, with the unit and the z spacing
    from ImageJ's description). A unit that isn't a length (e.g. 'pixel'), a value that isn't positive, or a file that
    can't be read gives None.
    """
    def um(value, unit):  # a length in µm; None if it isn't one
        unit = (unit or "µm").replace("\\u00B5", "µ").strip()
        try:
            value = float(value) * UM_PER_UNIT[unit]
        except (KeyError, TypeError, ValueError):
            return None
        return value if value > 0 else None
    try:
        with tifffile.TiffFile(path) as tif:
            if tif.ome_metadata:
                root = ElementTree.fromstring(tif.ome_metadata)
                pixels = next((e for e in root.iter() if e.tag.rsplit("}", 1)[-1] == "Pixels"), None)
                if pixels is None:
                    return (None, None, None)
                return tuple(um(pixels.get(f"PhysicalSize{axis}"), pixels.get(f"PhysicalSize{axis}Unit"))
                             for axis in "ZYX")
            if tif.imagej_metadata:
                ij, tags = tif.imagej_metadata, tif.pages[0].tags
                unit = ij.get("unit")
                per_unit = [tags[name].value if name in tags else None for name in ("YResolution", "XResolution")]
                y, x = (um(r[1] / r[0], unit) if r and r[0] else None for r in per_unit)  # (pixels, units) per unit
                return (um(ij.get("spacing"), unit), y, x)
    except Exception:  # not a .tif tifffile can read, or metadata it can't parse: no pixel size
        pass
    return (None, None, None)

def timepoints(path):  # a .tif's number of timepoints (1 if it has no T axis, or can't be read as a .tif)
    layout = tif_layout(path)
    return layout[1][layout[0].index("T")] if layout and "T" in layout[0] else 1

def as_tczyx(data, axes):  # array with these axes -> (timepoint, channel, z, y, x) view, missing axes of length 1
    data = np.transpose(data, [axes.index(axis) for axis in "TCZYX" if axis in axes])
    for i, axis in enumerate("TCZYX"):
        if axis not in axes:
            data = np.expand_dims(data, i)
    return data

def reader_for(path):  # napari reader plugin for a file, as viewer.open picks it; None if napari's aren't found
    try:
        from napari.plugins import _npe2
        from napari.plugins.utils import get_preferred_reader
        readers = _npe2.get_readers(path)  # plugin name -> display name, of every reader that can read it
        preferred = get_preferred_reader(path)
    except Exception:  # a napari without these: read_image uses tifffile
        return None
    if preferred in readers:
        return preferred
    if "napari" in readers:
        return "napari"
    return next(iter(readers), None)

def read_image(path, reader):  # image (a file, or one timepoint of one) -> its (channel, z, y, x) array
    """
    reader: the napari reader plugin (from reader_for), or None to read the file with tifffile. A multiscale image
    gives its full resolution. A reader that gives one layer per channel (several image layers, or one with a
    channel_axis) has them stacked as channels, in the order napari would list them. The axes are the file's (see
    axes_for); missing ones get length 1, so a 2D (y, x) image gives (1, 1, y, x).
    One timepoint of a time series ('<file> [t<k>]') is read with tifffile alone: memory-mapped where the file allows
    it, so the other timepoints aren't read; else the whole file is read and the timepoint taken.
    Raises ValueError if the file holds no image, its images aren't all the same size, it isn't 2D to 5D, or (read
    whole) it holds more than one timepoint.
    """
    file, t = image_file(path)
    if t is not None:
        axes, shape = tif_layout(file)  # listed as a time series, so tifffile could read it
        try:
            data = tifffile.memmap(file)  # uncompressed and in one piece: only the pages taken below are read
        except Exception:  # compressed, tiled, ...: read whole
            data = tifffile.imread(file)
        if tuple(data.shape) != shape:
            raise ValueError("the file has changed since the folder was listed")
        data = np.take(data, t, axis=axes.index("T"))  # a copy of this timepoint only
        axes = axes.replace("T", "")
    else:
        data = _read_file(file, reader)
        axes = axes_for(file, data.shape)
    image = as_tczyx(data, axes)
    if image.shape[0] != 1:
        raise ValueError(f"the image has {image.shape[0]} timepoints: only a .tif's timepoints can be analysed one "
                         f"by one")
    return np.ascontiguousarray(image[0])

def _read_file(path, reader):  # image file -> its array as napari opens it (axes not yet known)
    """
    reader: as read_image's. Raises ValueError if the file holds no image, or its images aren't all the same size.
    """
    if reader is None:
        return np.ascontiguousarray(tifffile.imread(path))
    from napari.plugins.io import read_data_with_plugins
    layer_data, _ = read_data_with_plugins([path], plugin=reader)
    images = []
    for item in layer_data:  # (data,), (data, meta) or (data, meta, layer type)
        meta = (item[1] if len(item) > 1 else None) or {}
        if (item[2] if len(item) > 2 else "image") != "image":
            continue
        data = item[0][0] if isinstance(item[0], (list, tuple)) else item[0]  # multiscale: full resolution
        data = np.asarray(data)  # reads lazily loaded (dask, zarr) data into memory
        axis = meta.get("channel_axis")
        images.extend(np.moveaxis(data, axis, 0) if axis is not None else [data])
    if not images:
        raise ValueError("the file holds no image")
    if len(images) == 1:
        return np.ascontiguousarray(images[0])
    if any(image.shape != images[0].shape for image in images):
        raise ValueError("the file's images (one per channel) aren't all the same size")
    return np.stack(images)

class _Stopped(Exception):  # raised in a worker between two steps once Stop has been pressed
    pass

@dataclass
class _RunState:  # what the main thread and the workers share during a run
    stop: threading.Event   # set by Stop
    started: dict           # image path -> time.perf_counter() when its worker started it, while it is analysed
    lock: threading.Lock    # held while started is changed or read

def _analyse_image(path, steps, tables, layers, reader, state):  # pipeline run on one image (worker thread)
    """
    reader: the napari reader plugin or None, for read_image; or a function, reader(path) -> the image array, or
    (array, notes) (a Harmony archive's HarmonySource.read: notes on planes not found).
    Returns ({result name: number of objects}, seconds taken, {table key: the table's columns for this image}, notes:
    the reader's, [] if none). The number of objects is a result's highest label (the steps number their objects 1, 2,
    ...). The results themselves are dropped when it returns.
    Raises _Stopped if Stop is pressed before the measuring is done; any error of a step or measurement is raised as
    it is.
    """
    t0 = time.perf_counter()
    with state.lock:
        state.started[path] = t0
    try:
        image = reader(path) if callable(reader) else read_image(path, reader)
        image, notes = image if isinstance(image, tuple) else (image, [])
        results = {}
        for step in steps:
            if not step.type.result_name:  # data steps are measured below, with the default tables
                continue
            if state.stop.is_set():
                raise _Stopped()
            results[step.name] = step.type.run(image, results, step.settings)
        measures = _ImageMeasures(image, results, layers)
        chunks = {}
        for table in tables:
            if table.combined_into and not table.summary:  # not saved: per_<result>_analysis measures its columns
                continue
            if state.stop.is_set():
                raise _Stopped()
            chunks[table.key] = table.measure(measures)
        counts = {name: int(mask.max(initial=0)) for name, mask in results.items()}
        return counts, time.perf_counter() - t0, chunks, notes
    finally:
        with state.lock:
            del state.started[path]

def _clock(seconds):  # 83 -> '1:23', 3723 -> '1:02:03'
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"

class BatchRun(QWidget):  # the progress window, which also runs the pipeline on the images and saves the tables
    def __init__(self, steps, images, threads, title, folder, suffix, on_finished,  # suffix: ends each file's name
                 read=None, notes=(), parent=None):  # on_finished(): called once the tables are saved
        """
        read: read(path) -> image array, used for every image instead of napari's readers (a Harmony archive's
        HarmonySource.read); None: the files are read as napari would. notes: lines logged after the run's first.
        """
        super().__init__(parent, Qt.WindowType.Window)  # its own window; parented so it takes napari's theme
        self.setWindowTitle(f"Batch analyse: {title}")
        self._steps, self._images, self._on_finished = steps, images, on_finished
        self._read, self._notes = read, notes
        self._threads = max(1, min(threads, len(images)))  # no more threads than images
        self._layers = result_layers(steps)
        self._tables = plan_tables(steps)
        self._output = _Output(folder, suffix, self._tables, images)
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="batch-writer")  # one thread: files written in order
        self._saved = queue.Queue()  # the writer's futures that have ended, for _tick
        self._finish = None  # the writer's future of _Output.finish, once every image has ended
        self._state = _RunState(threading.Event(), {}, threading.Lock())
        self._finished = queue.Queue()  # (image path, future) of each image whose worker has ended, or was cancelled
        self._durations = []  # seconds taken by each image analysed so far
        self._n_ended = self._n_failed = 0  # ended: analysed, failed, stopped or never started
        self._n_noted = 0  # analysed images whose reader noted something (e.g. planes not found, read blank)
        self._errors_printed = set()  # messages of the errors whose traceback is printed (once each)
        self._memory_warned = False  # memory_warning logged (once a run)
        self._running = self._saving = self._close_when_done = False  # saving: images ended, tables being finished
        self._executor, self._t0, self._t_end = None, 0.0, None

        self._count_label, self._time_label = QLabel(), QLabel()
        self._time_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._bar = QProgressBar()
        self._bar.setRange(0, len(images))
        self._bar.setFormat("%p%")  # the percentage, on the bar
        self._bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # napari's theme fills the bar grey on grey, which barely shows: the theme's current-layer colour instead
        self._bar.setStyleSheet(f"QProgressBar::chunk {{background-color: {_highlight_colour()};}}")
        self._log = QPlainTextEdit()  # a line per image as it ends, then a summary
        self._log.setReadOnly(True)
        self._log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._button = QPushButton("Stop")
        self._button.setToolTip("start no more images; those being analysed stop after their current step")
        self._button.clicked.connect(self._button_clicked)
        layout = QGridLayout(self)
        layout.addWidget(self._count_label, 0, 0)
        layout.addWidget(self._time_label, 0, 1)
        layout.addWidget(self._bar, 1, 0, 1, 2)
        layout.addWidget(self._log, 2, 0, 1, 2)
        button_row = QHBoxLayout()
        button_row.addStretch()
        button_row.addWidget(self._button)
        layout.addLayout(button_row, 3, 0, 1, 2)
        self.resize(620, 340)
        self._timer = QTimer(self)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._tick)
        # quitting napari mid-run: the workers stop after their current step (Python waits for them before it exits);
        # the tables are left _incomplete
        QApplication.instance().aboutToQuit.connect(self._state.stop.set)

    def start(self):  # starts the tables and queues every image on a pool of worker threads
        self._t0 = time.perf_counter()
        self._running = True
        self._log_line(f"{len(self._images)} images, {self._threads} at a time. Tables: {self._output.folder}, names "
                       f"ending in {self._output.suffix}")
        for note in self._notes:
            self._log_line(note)
        self._save(self._output.start)
        readers = {}  # file extension -> reader, found here in the main thread (napari's plugins are set up in it)
        self._executor = ThreadPoolExecutor(self._threads, thread_name_prefix="batch")
        for path in self._images:
            file = image_file(path)[0]
            extension = os.path.splitext(file)[1].lower()
            if self._read is None and extension not in readers:
                readers[extension] = reader_for(file)
            reader = self._read if self._read is not None else readers[extension]
            future = self._executor.submit(_analyse_image, path, self._steps, self._tables, self._layers, reader,
                                           self._state)
            # called in the worker thread (or here, if cancelled): only queues it, for _tick in the main thread
            future.add_done_callback(partial(lambda path, future: self._finished.put((path, future)), path))
        self._tick()
        self._timer.start()

    def _log_line(self, text):  # a line in the window's log and in the run log file
        self._log.appendPlainText(text)
        self._writer.submit(self._output.log, text)

    def _save(self, method, *args):  # runs an _Output method in the writer thread; _tick logs its messages
        future = self._writer.submit(method, *args)
        future.add_done_callback(self._saved.put)  # called in the writer thread: only queues it
        return future

    def _tick(self):  # every 250 ms: logs ended images and written files, updates the counts, times and bar
        while True:
            try:
                path, future = self._finished.get_nowait()
            except queue.Empty:
                break
            self._n_ended += 1
            name = os.path.basename(path)
            if future.cancelled():  # never started: Stop was pressed
                continue
            error = future.exception()
            if error is None:
                counts, seconds, chunks, notes = future.result()
                self._durations.append(seconds)
                self._n_noted += bool(notes)
                self._log_line(f"{name}   {seconds:.1f} s   " +
                               ", ".join(f"{key} {count}" for key, count in counts.items()) +
                               "".join(f"   {note}" for note in notes))
                self._save(self._output.add, path, chunks)
            elif isinstance(error, _Stopped):
                self._log_line(f"{name}   stopped")
            else:
                self._n_failed += 1
                message = ("out of memory: try fewer threads" if isinstance(error, MemoryError)
                           else str(error) or type(error).__name__)
                self._log_line(f"{name}   FAILED: {message}")
                self._print_error(f"Batch analyse: {path} failed", message, error)
        finish_messages = None  # the messages of _Output.finish, once it has ended
        while True:
            try:
                future = self._saved.get_nowait()
            except queue.Empty:
                break
            error = future.exception()
            if error is not None:  # not an OSError of a table (_Output reports those): a bug
                message = f"saving FAILED: {error or type(error).__name__}"
                self._print_error("Batch analyse: saving failed", message, error)
            messages = [message] if error is not None else future.result() or []
            if future is self._finish:
                finish_messages = messages
            else:
                for message in messages:
                    self._log_line(message)
        if self._running and not self._memory_warned:
            warning = harmony.memory_warning("images")
            if warning:
                self._memory_warned = True
                self._log_line(f"WARNING: {warning}")
                show_warning(f"Batch analyse: {warning}")
        self._show_progress()
        if self._running and self._n_ended == len(self._images):
            self._end_images()
        if finish_messages is not None:
            self._end(finish_messages)

    def _print_error(self, title, message, error):  # prints an error's traceback, once for each different message
        if message not in self._errors_printed:  # for debugging; an error every image has is printed once
            self._errors_printed.add(message)
            print(f"{title} (later errors with the same message aren't printed):")
            traceback.print_exception(type(error), error, error.__traceback__)

    def _show_progress(self):  # the images complete, the time taken and left, and the bar, as they are now
        complete = len(self._durations) + self._n_failed
        failed = f" ({self._n_failed} failed)" if self._n_failed else ""
        self._count_label.setText(f"Images complete: {complete} / {len(self._images)}{failed}")
        self._bar.setValue(complete)
        if self._running:
            left = self._time_left()
            left = "estimating..." if left is None else f"~{_clock(left)}"
        elif self._saving:
            left = "saving tables..."
        else:  # ended: 0:00 if every image ended by itself, - if stopped
            left = "-" if self._state.stop.is_set() else _clock(0)
        taken = (self._t_end or time.perf_counter()) - self._t0
        self._time_label.setText(f"Time taken: {_clock(taken)}    Time left: {left}")

    def _time_left(self):  # estimated seconds until every image is analysed; None until one has been
        """
        Each image left is taken to need the mean time of those analysed so far (each timed while the others ran
        alongside it, as the rest will be), less the time already spent on those being analysed now. That work is shared
        by the threads, or by fewer if fewer images are left.
        """
        if not self._durations:
            return None
        per_image = sum(self._durations) / len(self._durations)
        now = time.perf_counter()
        with self._state.lock:
            spent = [now - start for start in self._state.started.values()]
        waiting = len(self._images) - self._n_ended - len(spent)  # queued, not yet started
        if self._state.stop.is_set():
            waiting = 0  # they will be cancelled
        work = waiting * per_image + sum(max(per_image - s, 0.0) for s in spent)
        return work / max(1, min(self._threads, waiting + len(spent)))

    def _end_images(self):  # every image has ended (or was stopped): the tables are finished in the writer thread
        self._running = False
        self._executor.shutdown(wait=False)  # every worker is idle by now
        self._saving = True
        self._button.setText("Saving...")
        self._button.setEnabled(False)
        self._button.setToolTip("the tables are being written")
        self._log_line("Saving the tables...")
        self._finish = self._save(self._output.finish, not self._state.stop.is_set())

    def _end(self, messages):  # the tables are written: summary, Close button, Run! enabled again
        self._saving = False
        self._timer.stop()
        self._t_end = time.perf_counter()
        self._show_progress()  # times shown as final
        stopped = self._state.stop.is_set()
        failed = f", {self._n_failed} failed" if self._n_failed else ""
        noted = f", {self._n_noted} with planes not found (read blank: see above)" if self._n_noted else ""
        self._log_line(f"{'Stopped' if stopped else 'Finished'}: {len(self._durations)} of {len(self._images)} images "
                       f"analysed{noted}{failed}, in {_clock(self._t_end - self._t0)}.")
        for message in messages:
            self._log_line(message)
        self._writer.shutdown(wait=False)  # after the log lines above are written
        self._button.setText("Close")
        self._button.setEnabled(True)
        self._button.setToolTip("")
        self._on_finished()
        if self._close_when_done:
            self.close()

    def _button_clicked(self):  # Stop while running, Close once ended
        if self._running:
            self._stop()
        else:
            self.close()

    def _stop(self):  # no more images started; those being analysed stop after their current step
        if not self._running or self._state.stop.is_set():
            return
        self._state.stop.set()
        self._executor.shutdown(wait=False, cancel_futures=True)  # the queued images are cancelled
        self._button.setText("Stopping...")
        self._button.setEnabled(False)
        self._log_line("Stopping: the images being analysed stop after their current step")

    def closeEvent(self, event):  # closed while running or saving: stops the run, and closes once tables are saved
        if self._running or self._saving:
            self._close_when_done = True
            self._stop()
            event.ignore()
        else:
            event.accept()


########################################################################################################################
###                                                                                                                  ###
###   5. DATA ANALYSIS                                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# The tables a run saves, as a list of _Table (plan_tables): each has a measure function that a worker runs on each
# image's results (group 6) and a kind that says how the writer lays it out (group 7). Each result's per-object
# measurements are saved as one table, a row per object:
#   per_<result>_analysis.csv     objects: for a result with a parent, first the parent object each object is in;
#                                 then the columns of each of the result's per-object tables below, side by side. A
#                                 column measuring what an earlier one did is left out (e.g. Foci_per_<result>'s size,
#                                 also in <result>_properties)
# Its part tables (per-object tables measured for it but not saved themselves: combined_into is
# per_<result>_analysis) are, for every result:
#   <result>_properties           Size, Sum intensity and Intensity per pixel (mean) of each object, in the result's
#                                 channel, raw (no background subtracted)
# and, for every result that foci are found in (the parent of one or more Find foci results):
#   Foci_per_<objects>            each object's size and sum intensity, and for each foci result found in it, its
#                                 number of foci, their mean size and their mean sum intensity (empty with no foci).
#                                 Its Summary is saved: Summary_Foci_per_<objects>.csv, each sample's means of those;
#                                 objects with no foci count as 0 foci, and are left out of the mean foci size and sum
#                                 intensity
# A focus belongs to the object holding most of its voxels (all of them, unless Out of bounds let it carry on outside
# its object or it touches a neighbouring object; a tie goes to the lower label). Sizes are in voxels (of the whole
# focus), intensities are sums over voxels. The data steps (DATA_STEP_TYPES), added in the pipeline window's Data
# analysis half, add (Foci counts: per-sample tables; the others: part tables, in per_<result>_analysis):
#   Calculate intensity    <stat>_channel<#>_per_<result>, one column for each of Sum, Median and Mean ticked: that
#                          of the chosen channel (numbered as in the panels' Channel) over each object. Background
#                          normalise (results with a parent only) first subtracts the object's parent object's
#                          background, as Find foci does: the parent object's median in that channel without the
#                          voxels of the result's objects (with them, if it has no other voxels). The column name
#                          then ends in bgnorm.
#   Calculate morphology   <result>_morphology: the features ticked (MORPHOLOGY_FEATURES) of each object's outline:
#                          its y-x shape seen from above, i.e. every pixel it covers in any z slice. In pixels.
#   Foci counts            <foci>_thresholds_per_<objects>.csv: each sample's % of objects with at least N foci, for
#                          each N in Thresholds; <foci>_histogram_per_<objects>.csv (Histogram ticked): how many
#                          objects of each sample have 0, 1, 2, ... foci, and as a %
#   Colocalisation         Colocalisation_<A>_with_<B>_per_<objects>: for each object of Foci A's parent, the number
#                          of foci of A, how many share a voxel with a focus of B, and that as a %; and the same for B
#                          with A (B's foci counted in A's parent's objects). A part table of per_<objects>_analysis;
#                          its Summary is saved (Summary_Colocalisation_<A>_with_<B>_per_<objects>.csv)
# Table kinds: "part" is a part table with no Summary (its measure gives a value per object for each column, nothing
# else); "objects" has a row per object, with its file name, sample and label: per_<result>_analysis itself, and the
# part tables that have a Summary (Foci_per_<objects> and Colocalisation's, whose Summary counts the objects);
# "thresholds" a row per sample; "histogram" a row per number of foci. Means skip empty values. Names are made safe
# for file names, and unique (case ignored).
#
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   plan_tables(steps)                 => the run's _Tables, in order, with unique file names
#                                         called by BatchRun
#     |- result_layers                    each result's channel and parent
#     |- _default_tables(results)         each result's properties; Foci_per_<objects> for each parent
#     |- for each data step: its type's tables(step, results) => its _Tables
#          _channel_intensity_tables, _morphology_tables, _foci_counts_tables, _colocalisation_tables
#     |- _combined_tables(tables, results) per_<result>_analysis for each result; its per-object tables marked as
#                                         combined into it (not saved; their Summary is)
#     |- _file_name                       each table's name with characters files can't have replaced
#   check(settings) of each data step type => problems with its settings
#                                         called by step_problems
#     _check_channel_intensity, _check_morphology, _check_foci_counts (|- _threshold_levels), _check_colocalisation
#   _measure_...(names, settings, measurements) => one table's columns for one image (group 6 does the measuring)
#                                         called by _analyse_image, through each _Table's measure
#     _measure_combined                   its source tables' columns, from their own measure functions
#   sample_name(path)                  => sample name (with _t<k> for a timepoint), image number (None if none)
#                                         called by _Output

@dataclass
class _Table:  # one output table: a .csv file (and, for some, its Summary file) in the run's output folder
    key: str            # file name without .csv, unique in the run (plan_tables makes it so)
    kind: str           # 'part', 'objects', 'thresholds' or 'histogram' (see this group's description)
    columns: list       # part: its columns (None for one with no name); objects: data columns after Object;
                        # thresholds: column names, one per N; histogram: column names (foci count, objects)
    measure: object     # measure(_ImageMeasures) -> {column: one value per object}, for one image (worker threads)
    summary: bool = False  # objects tables: also Summary_<key>.csv, each sample's means
    levels: tuple = ()  # thresholds: each N, in the order of columns
    rows: str = None    # per-object tables (part and objects): the result whose objects are its rows
    combine: tuple = () # per-object tables: what each column gives per_<rows>_analysis, as (column in its values,
                        # its name there, what it measures: tables measuring the same thing give one column)
    combined_into: object = None  # per-object tables: the _Table per_<rows>_analysis holding all their columns
                                  # (this one's own file isn't saved; its Summary, if any, is)

PROPERTY_TYPES = ["Sum intensity", "Size", "Intensity per pixel"]  # <result>_properties' columns
INTENSITY_STATS = ("Sum", "Median", "Mean")  # Calculate intensity's tick boxes
MORPHOLOGY_FEATURES = {  # Calculate morphology's tick boxes -> the features (columns) each adds, from the outline
    "Outline": ("Area", "Perimeter", "Equivalent diameter", "Z slices"),
    "Roundness": ("Circularity", "Solidity", "Extent"),
    "Lengths": ("Max length", "Min width", "Major axis", "Minor axis", "Aspect ratio"),
}

def plan_tables(steps):  # the tables a pipeline saves -> list of _Table, in order, file names unique
    layers = result_layers(steps)
    tables = _default_tables(layers)
    for step in steps:
        if step.type.tables:
            tables += step.type.tables(step, layers)
    tables += _combined_tables(tables, layers)
    taken = set()  # names in lower case: Windows and macOS don't tell Foci.csv from foci.csv
    for table in tables:
        name = key = _file_name(table.key)
        i = 1
        while key.lower() in taken or ("Summary_" + key).lower() in taken:
            key = f"{name} [{i}]"
            i += 1
        table.key = key
        taken.update({key.lower(), ("Summary_" + key).lower()})
    return tables

def _default_tables(layers):  # the tables every pipeline saves: each result's properties, foci per parent object
    tables = []
    for name in layers:
        combine = (("Size", f"{name} size", ("size",)), ("Sum intensity", f"{name} sum intensity", ("sum",)),
                   ("Intensity per pixel", f"{name} intensity per pixel", ("per pixel",)))
        tables.append(_Table(f"{name}_properties", "part", PROPERTY_TYPES, partial(_measure_properties, name),
                             rows=name, combine=combine))
    children = {}  # parent -> the foci results found in it, in pipeline order
    for layer in layers.values():
        if layer.parent:
            children.setdefault(layer.parent, []).append(layer.name)
    for parent, foci in children.items():
        combine = [(f"{parent} size", ("size",)), (f"{parent} sum intensity", ("sum",))]
        for name in foci:
            combine += [(f"{name} count", ("count", name)), (f"{name} mean size", ("mean size", name)),
                        (f"{name} mean sum intensity", ("mean sum intensity", name))]
        tables.append(_Table(f"Foci_per_{parent}", "objects", [column for column, _ in combine],
                             partial(_measure_foci_per_object, parent, foci), summary=True, rows=parent,
                             combine=_same_names(combine)))
    return tables

def _same_names(columns):  # [(column, what it measures)] -> combine entries keeping the columns' names
    return tuple((column, column, measures) for column, measures in columns)

def _combined_tables(tables, layers):  # per_<result>_analysis for each result: its per-object tables side by side
    """
    Its columns: the parent object (results with a parent), then each per-object table's columns in turn, leaving out
    those that measure what an earlier one did (e.g. Foci_per_<result>'s size, also in <result>_properties). A name
    used by an earlier column that measures something else gets [1], [2], ... added. Each source table's
    combined_into is set to it. Every result has one (its properties are always measured).
    """
    combined = []
    for name in layers:
        sources = [table for table in tables if table.rows == name]
        if not sources:
            continue
        parent = layers[name].parent
        columns = [f"{parent} object"] if parent else []
        done = {("parent object",)}
        picks = []  # (a source's measure, [(column in its values, name in the combined table)])
        for table in sources:
            taken = []
            for column, title, measures in table.combine:
                if measures not in done:
                    done.add(measures)
                    title = unique_name(title, columns)
                    columns.append(title)
                    taken.append((column, title))
            if taken:
                picks.append((table.measure, taken))
        table = _Table(f"per_{name}_analysis", "objects", columns,
                       partial(_measure_combined, name, parent, columns[0] if parent else None, picks))
        for source in sources:  # every value of theirs is in it: they aren't saved themselves
            source.combined_into = table
        combined.append(table)
    return combined

def _file_name(text):  # text made safe as a file name: characters Windows doesn't allow become _
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    return text.rstrip(". ") or "_"  # Windows drops a file name's trailing dots and spaces

def _channel_intensity_settings(Layer: str, Channel: int = 0, Sum: bool = False,  # Calculate intensity's settings
                                Median: bool = False, Mean: bool = True, bgnorm: bool = False):
    pass

CHANNEL_INTENSITY_OPTIONS = dict(  # Calculate intensity's widget options
    Layer={"widget_type": "ComboBox", "choices": [], "tooltip": "the result whose objects are measured"},
    Channel={"widget_type": "ComboBox", "choices": list(range(CHANNEL_CHOICES)),
             "tooltip": "the channel measured, numbered as in the panels' Channel"},
    Sum={"tooltip": "sum of the channel over each object's voxels -> sum_channel<#>_per_<result>.csv"},
    Median={"tooltip": "median of the channel in each object -> median_channel<#>_per_<result>.csv"},
    Mean={"tooltip": "mean of the channel in each object -> mean_channel<#>_per_<result>.csv"},
    bgnorm={"label": "Background normalise",
            "tooltip": "subtract each object's background first: its parent object's median in this channel, "
                       "without the voxels of this result's objects. Only for results of Find foci (their parent is "
                       "Find foci's Objects). The file names end in _bgnorm"},
)

def _check_channel_intensity(settings):  # Calculate intensity: at least one of Sum, Median and Mean ticked
    return [] if any(settings[stat] for stat in INTENSITY_STATS) else ["tick at least one of Sum, Median and Mean"]

def _channel_intensity_tables(step, layers):  # Calculate intensity: a part table for each of Sum, Median, Mean
    settings = step.settings
    name, channel, bgnorm = settings["Layer"], settings["Channel"], settings["bgnorm"]
    return [_Table(f"{stat.lower()}_channel{channel}_per_{name}{'_bgnorm' if bgnorm else ''}", "part", [None],
                   partial(_measure_intensity, name, channel, stat, bgnorm), rows=name,
                   combine=((None, f"{stat} channel{channel}{' bgnorm' if bgnorm else ''}",
                             ("intensity", channel, stat, bgnorm)),))
            for stat in INTENSITY_STATS if settings[stat]]

def _morphology_settings(Layer: str, Outline: bool = True, Roundness: bool = True,  # Calculate morphology's settings
                         Lengths: bool = True):
    pass

MORPHOLOGY_OPTIONS = dict(  # Calculate morphology's widget options
    Layer={"widget_type": "ComboBox", "choices": [], "tooltip": "the result whose objects are measured"},
    Outline={"tooltip": "Area (pixels the outline covers), Perimeter, Equivalent diameter (of a circle with that area) "
                        "and Z slices (how many the object spans)"},
    Roundness={"tooltip": "Circularity (4π x area / perimeter², 1 for a circle; small objects can go above 1), "
                          "Solidity (area / convex hull area, low for lobed or notched outlines) and Extent (area / "
                          "bounding box area)"},
    Lengths={"tooltip": "Max length and Min width (the largest and smallest calliper widths of the outline's pixel "
                        "edges, Feret's diameters), Major and Minor axis (of the ellipse with the same second "
                        "moments) and Aspect ratio (major / minor axis)"},
)

def _check_morphology(settings):  # Calculate morphology: at least one group of features ticked
    if any(settings[group] for group in MORPHOLOGY_FEATURES):
        return []
    return ["tick at least one of Outline, Roundness and Lengths"]

def _morphology_tables(step, layers):  # Calculate morphology: one part table of the features ticked
    name = step.settings["Layer"]
    columns = [feature for group, features in MORPHOLOGY_FEATURES.items() if step.settings[group]
               for feature in features]
    return [_Table(f"{name}_morphology", "part", columns, partial(_measure_morphology, name, columns), rows=name,
                   combine=_same_names((column, ("morphology", column)) for column in columns))]

def _foci_counts_settings(Foci: str, Thresholds: str = "1, 5, 10", Histogram: bool = True):  # Foci counts' settings
    pass

FOCI_COUNTS_OPTIONS = dict(  # Foci counts' widget options
    Foci={"widget_type": "ComboBox", "choices": [],
          "tooltip": "a result of Find foci: its foci are counted in each object of its parent (Find foci's Objects)"},
    Thresholds={"tooltip": "whole numbers separated by commas: for each N, the % of objects with at least N foci "
                           "-> <foci>_thresholds_per_<objects>.csv. Empty: no thresholds table"},
    Histogram={"tooltip": "how many objects have 0, 1, 2, ... foci, and as a % -> <foci>_histogram_per_<objects>.csv"},
)

def _threshold_levels(text):  # '1, 5, 10' -> [1, 5, 10] (sorted, no repeats); [] if empty; None if not whole numbers
    parts = [part.strip() for part in text.split(",")]
    if parts == [""]:
        return []
    if not all(part.isdigit() for part in parts):
        return None
    return sorted({int(part) for part in parts})

def _check_foci_counts(settings):  # Foci counts: Thresholds readable, and something to save
    levels = _threshold_levels(settings["Thresholds"])
    if levels is None:
        return ["Thresholds must be whole numbers separated by commas, e.g. 1, 5, 10"]
    if not levels and not settings["Histogram"]:
        return ["give Thresholds or tick Histogram: there is nothing to save"]
    return []

def _foci_counts_tables(step, layers):  # Foci counts: the thresholds and / or histogram table
    foci = step.settings["Foci"]
    objects = layers[foci].parent
    measure = partial(_measure_foci_counts, foci, objects)
    levels = _threshold_levels(step.settings["Thresholds"])
    tables = []
    if levels:
        tables.append(_Table(f"{foci}_thresholds_per_{objects}", "thresholds",
                             [f"% with >= {n} {foci}" for n in levels], measure, levels=tuple(levels)))
    if step.settings["Histogram"]:
        tables.append(_Table(f"{foci}_histogram_per_{objects}", "histogram", [f"{foci} count", objects], measure))
    return tables

def _colocalisation_settings(Foci_A: str, Foci_B: str):  # Colocalisation's settings
    pass

COLOCALISATION_OPTIONS = dict(  # Colocalisation's widget options
    Foci_A={"label": "Foci A", "widget_type": "ComboBox", "choices": [],
            "tooltip": "a result of Find foci: the table has a row for each object of its parent"},
    Foci_B={"label": "Foci B", "widget_type": "ComboBox", "choices": [],
            "tooltip": "another result of Find foci, compared with Foci A (its foci are counted in Foci A's parent's "
                       "objects)"},
)

def _check_colocalisation(settings):  # Colocalisation: Foci A and B not the same result
    if settings["Foci_A"] and settings["Foci_A"] == settings["Foci_B"]:
        return ["Foci A and Foci B are the same result: choose two"]
    return []

def _colocalisation_tables(step, layers):  # Colocalisation: one objects table, saved as its Summary
    a, b = step.settings["Foci_A"], step.settings["Foci_B"]
    objects = layers[a].parent
    combine = [(f"{a} count", ("count", a)), (f"{a} overlapping {b}", ("overlapping", a, b)),
               (f"% {a} overlapping {b}", ("% overlapping", a, b)), (f"{b} count", ("count", b)),
               (f"{b} overlapping {a}", ("overlapping", b, a)), (f"% {b} overlapping {a}", ("% overlapping", b, a))]
    return [_Table(f"Colocalisation_{a}_with_{b}_per_{objects}", "objects", [column for column, _ in combine],
                   partial(_measure_colocalisation, a, b, objects), summary=True, rows=objects,
                   combine=_same_names(combine))]

DATA_STEP_TYPES = (  # the data analysis steps, in the order the pipeline window lists them
    StepType(key="channel_intensity", title="CALCULATE INTENSITY", panel=_channel_intensity_settings,
             options=CHANNEL_INTENSITY_OPTIONS, inputs=("Layer",), parent_only={"bgnorm": "Layer"},
             check=_check_channel_intensity, tables=_channel_intensity_tables,
             tooltip="the sum, median and / or mean of a channel in each object of a result: a table for each, with "
                     "a column per sample"),
    StepType(key="morphology", title="CALCULATE MORPHOLOGY", panel=_morphology_settings, options=MORPHOLOGY_OPTIONS,
             inputs=("Layer",), check=_check_morphology, tables=_morphology_tables,
             tooltip="the shape of each object of a result, from its outline seen from above (every pixel it covers "
                     "in any z slice): a row per object"),
    StepType(key="foci_counts", title="FOCI COUNTS", panel=_foci_counts_settings, options=FOCI_COUNTS_OPTIONS,
             inputs=("Foci",), needs_parent=("Foci",), check=_check_foci_counts, tables=_foci_counts_tables,
             tooltip="for each sample, the % of objects with at least N foci, and how many objects have 0, 1, 2, "
                     "... foci"),
    StepType(key="colocalisation", title="COLOCALISATION", panel=_colocalisation_settings,
             options=COLOCALISATION_OPTIONS, inputs=("Foci_A", "Foci_B"), needs_parent=("Foci_A", "Foci_B"),
             check=_check_colocalisation, tables=_colocalisation_tables,
             tooltip="for each object, how many foci of one result share a voxel with a focus of another, both ways"),
)

def _measure_properties(name, measures):  # <result>_properties columns of one image
    sizes, sums = measures.sums(name)
    ids = measures.objects(name)
    return {"Sum intensity": sums[ids], "Size": sizes[ids], "Intensity per pixel": sums[ids] / sizes[ids]}

def _measure_foci_per_object(objects, foci_names, measures):  # Foci_per_<objects> columns of one image
    ids = measures.objects(objects)
    sizes, sums = measures.sums(objects)
    chunk = {"Object": ids, f"{objects} size": sizes[ids], f"{objects} sum intensity": sums[ids]}
    for name in foci_names:
        count, voxels, total = measures.foci_per_object(name, objects)
        with np.errstate(invalid="ignore", divide="ignore"):  # no foci: 0 / 0, an empty value
            chunk[f"{name} count"] = count[ids]
            chunk[f"{name} mean size"] = voxels[ids] / count[ids]
            chunk[f"{name} mean sum intensity"] = total[ids] / count[ids]
    return chunk

def _measure_intensity(name, channel, stat, bgnorm, measures):  # one <stat>_channel<#>_per_<result> column
    return {None: measures.intensity(name, channel, stat, bgnorm)}

def _measure_morphology(name, columns, measures):  # <result>_morphology columns of one image
    features = measures.morphology(name)
    return {"Object": measures.objects(name), **{column: features[column] for column in columns}}

def _measure_foci_counts(foci, objects, measures):  # each object's number of foci (thresholds and histogram)
    return {"count": measures.foci_per_object(foci, objects)[0][measures.objects(objects)]}

def _measure_colocalisation(a, b, objects, measures):  # Colocalisation_<A>_with_<B> columns of one image
    ids = measures.objects(objects)
    chunk = {"Object": ids}
    for one, other in ((a, b), (b, a)):
        foci = measures.objects(one)
        owner = measures.parents(one, objects)[foci]
        overlap = measures.overlapping(one, other)[foci]
        inside = owner > 0
        size = measures.n_labels(objects) + 1
        count = np.bincount(owner[inside], minlength=size)
        both = np.bincount(owner[inside & overlap], minlength=size)
        chunk[f"{one} count"] = count[ids]
        chunk[f"{one} overlapping {other}"] = both[ids]
        with np.errstate(invalid="ignore", divide="ignore"):  # no foci: 0 / 0, an empty value
            chunk[f"% {one} overlapping {other}"] = 100 * both[ids] / count[ids]
    return chunk

def _measure_combined(name, parent, parent_column, picks, measures):  # per_<result>_analysis columns of one image
    ids = measures.objects(name)
    chunk = {"Object": ids}
    if parent:  # the parent object holding most of each object's voxels; empty if none
        owner = measures.parents(name, parent)[ids].astype(np.float64)
        owner[owner == 0] = np.nan
        chunk[parent_column] = owner
    for measure, columns in picks:  # the sources' measurements are already worked out (kept by _ImageMeasures)
        values = measure(measures)
        for column, title in columns:
            chunk[title] = values[column]
    return chunk

def sample_name(path):  # image -> (sample name, image number; None if it has none)
    file, t = image_file(path)
    name = os.path.basename(file)
    for extension in (".ome.tiff", ".ome.tif", ".tiff", ".tif"):
        if name.lower().endswith(extension):
            name = name[:-len(extension)]
            break
    time = "" if t is None else f"_t{t + 1}"  # one timepoint of a time series: a sample of its own
    match = re.fullmatch(r"(.*)[_\- ](\d+)", name)  # greedy: the last _, - or space before the number
    if match and match.group(1).rstrip("_- "):
        return match.group(1).rstrip("_- ") + time, int(match.group(2))
    return name + time, None


########################################################################################################################
###                                                                                                                  ###
###   6. MEASUREMENTS                                                                                                ###
###                                                                                                                  ###
########################################################################################################################
# Measures one image's results for the tables, in the worker thread that analysed it. _ImageMeasures holds the image
# and its results, and works out each measurement the first time a table asks for it, so tables that share one (e.g.
# a result's sizes) don't repeat it. An object is a label in use (at least one voxel); arrays "by label" are indexed
# by label, 0 (background) unused. The loops over every voxel are numba functions (nogil, as the analysis steps) that
# make no copy of the image: one pass each (medians: two), ~0.03 s for 10 x 2160 x 2160. They are compiled the first
# time a run measures (about 10 s, once: numba keeps them in its disk cache), so the first run's first images are slow.
# Calculate morphology measures each object's outline: every pixel (y, x) it covers in any z slice, built from its own
# bounding box, so objects that overlap seen from above are measured apart. Area, Perimeter (scikit-image's estimate,
# from the border pixels and how their border neighbours lie), Extent, the axes (4 x the square roots of the
# eigenvalues of the pixels' covariance) and Equivalent diameter equal scikit-image's regionprops; they are worked out
# here in numba, as regionprops' Python takes ~0.5 ms an object (seconds for an image's foci). The convex hull is that
# of the pixel centres, and its area the number of pixel centres in or on it (Pick's theorem), so Solidity is 1 for
# any outline with no dents (regionprops' hull is slightly larger). Max length and Min width are measured on the hull
# of the pixels' corners (as ImageJ's Feret measures the pixel edges), so one pixel is 1 wide and √2 long.
#
# FLOW (separate methods of _ImageMeasures, each called by the _measure_ functions of group 5; "=>" is what each
# returns, worked out once per image)
#   sums(result, channel)              => voxels and sum of the channel (default: the result's own) by label
#     |- _label_sums
#   objects(result)                    => the labels in use, ascending
#   medians(result, channel, skip)     => median of the channel by label, without the voxels of skip's objects
#     |- _label_medians
#   parents(child, parent)             => by child label, the parent label holding most of its voxels
#     |- _majority_labels
#   backgrounds(result, channel)       => by label, the background of its parent object: its median without the
#                                         result's voxels (medians, parents)
#   intensity(result, channel, stat, bgnorm) => Sum / Median / Mean of each object, background subtracted if bgnorm
#   foci_per_object(foci, objects)     => by object label: number of foci, their voxels, their sum (parents, sums)
#   overlapping(a, b)                  => by a's label: whether it shares a voxel with any object of b
#     |- _overlapping
#   morphology(result)                 => each object's outline features
#     |- _morphology
#          |- _label_boxes                each object's bounding box
#          |- _outlines                   for each object: its outline, built from its box
#               |- _outline_features      the features of one outline: 1. area, axes  2. perimeter  3. convex hull
#                                         and the pixels in it  4. Max length, Min width
#                    |- _convex_hull      of the pixel centres, then of the hull's pixels' corners
#                         |- _turn           which way three points turn
#                    |- _gcd              pixel centres on each hull edge, for Pick's theorem
#                    |- _ferets           Max length and Min width (rotating callipers)

class _ImageMeasures:  # one image's results, and measurements of them, each worked out once (worker thread)
    def __init__(self, image, results, layers):  # image: (channel, z, y, x) or (z, y, x); layers: name -> _Layer
        self._image, self._results, self._layers = image, results, layers
        self._done = {}  # (measurement, arguments) -> value

    def _once(self, key, make):  # make()'s value, worked out the first time key is asked for
        if key not in self._done:
            self._done[key] = make()
        return self._done[key]

    def channel(self, c):  # one channel's 3D (z, y, x) stack; ValueError if the image hasn't it
        n_channels = self._image.shape[0] if self._image.ndim == 4 else 1
        if not 0 <= c < n_channels:
            raise ValueError(f"the image has {n_channels} channel{'s' if n_channels > 1 else ''}, so no channel {c}")
        return self._image[c] if self._image.ndim == 4 else self._image

    def n_labels(self, name):  # a result's highest label
        return self._once(("n_labels", name), lambda: int(self._results[name].max(initial=0)))

    def sums(self, name, channel=None):  # (voxels, sum of the channel) by label; channel None: the result's own
        channel = self._layers[name].channel if channel is None else channel
        return self._once(("sums", name, channel),
                          lambda: _label_sums(self._results[name], self.channel(channel), self.n_labels(name)))

    def objects(self, name):  # the labels in use (at least one voxel), ascending (int64)
        return self._once(("objects", name), lambda: np.flatnonzero(self.sums(name)[0]))

    def medians(self, name, channel, skip=None):  # median of the channel by label, without skip's objects' voxels
        def make():  # worked out on the first call
            skip_labels = self._results[skip] if skip else self._results[name]
            return _label_medians(self._results[name], self.channel(channel), self.n_labels(name), skip_labels,
                                  skip is not None)
        return self._once(("medians", name, channel, skip), make)

    def parents(self, child, parent):  # by child label, the parent label holding most of its voxels (0 if none)
        return self._once(("parents", child, parent),
                          lambda: _majority_labels(self._results[child], self._results[parent], self.n_labels(child)))

    def backgrounds(self, name, channel):  # by label, its parent object's median in the channel without name's voxels
        def make():  # worked out on the first call
            parent = self._layers[name].parent
            medians = self.medians(parent, channel, skip=name)
            if np.isnan(medians[self.objects(parent)]).any():  # a parent object that is all child voxels: with them
                medians = np.where(np.isnan(medians), self.medians(parent, channel), medians)
            return medians[self.parents(name, parent)]  # parent 0 (normally none): medians[0], NaN
        return self._once(("backgrounds", name, channel), make)

    def intensity(self, name, channel, stat, bgnorm):  # 'Sum', 'Median' or 'Mean' of the channel in each object
        sizes, sums = self.sums(name, channel)
        ids = self.objects(name)
        if stat == "Median":
            values = self.medians(name, channel)[ids]
        else:
            values = sums[ids] if stat == "Sum" else sums[ids] / sizes[ids]
        if bgnorm:  # each voxel less the background: the sum loses it once per voxel
            background = self.backgrounds(name, channel)[ids]
            values = values - background * sizes[ids] if stat == "Sum" else values - background
        return values

    def foci_per_object(self, foci, objects):  # by object label: (number of foci, their voxels, their sum)
        def make():  # worked out on the first call
            ids = self.objects(foci)
            sizes, sums = self.sums(foci)
            owner = self.parents(foci, objects)[ids]
            inside = owner > 0  # a focus with no voxel in an object (normally none) isn't counted
            size = self.n_labels(objects) + 1
            return (np.bincount(owner[inside], minlength=size),
                    np.bincount(owner[inside], weights=sizes[ids][inside], minlength=size),
                    np.bincount(owner[inside], weights=sums[ids][inside], minlength=size))
        return self._once(("foci_per_object", foci, objects), make)

    def overlapping(self, a, b):  # by a's label: whether it shares a voxel with any object of b
        return self._once(("overlapping", a, b),
                          lambda: _overlapping(self._results[a], self._results[b], self.n_labels(a)))

    def morphology(self, name):  # each object's outline features: {feature: array, in objects order}
        return self._once(("morphology", name),
                          lambda: _morphology(self._results[name], self.objects(name), self.n_labels(name)))

@njit(cache=True, nogil=True)
def _label_sums(labels, values, n_labels):  # (voxels, sum of values) by label, in one pass
    lab, val = labels.ravel(), values.ravel()
    sizes = np.zeros(n_labels + 1, np.int64)
    sums = np.zeros(n_labels + 1, np.float64)  # float64: exact for integer images up to 2**53
    for i in range(lab.size):
        k = lab[i]
        if k != 0:
            sizes[k] += 1
            sums[k] += val[i]
    return sizes, sums

@njit(cache=True, nogil=True)
def _label_medians(labels, values, n_labels, skip, use_skip):  # median of values by label, without skip's voxels
    """
    skip: labels the same shape (used only if use_skip): its object voxels are left out. Returns float64 medians by
    label (as np.median: the mean of the two middle values of an even count), NaN for a label with no voxels left.
    The values are grouped by label with a counting sort (two passes), so only the labelled voxels are copied.
    """
    lab, val, sk = labels.ravel(), values.ravel(), skip.ravel()
    counts = np.zeros(n_labels + 2, np.int64)
    for i in range(lab.size):
        k = lab[i]
        if k != 0 and not (use_skip and sk[i] != 0):
            counts[k + 1] += 1
    starts = np.cumsum(counts)  # label k's values are grouped[starts[k]:starts[k + 1]]
    grouped = np.empty(starts[-1], values.dtype)  # np.empty: every entry is written below before it is read
    fill = starts[:-1].copy()  # where each label's next value goes
    for i in range(lab.size):
        k = lab[i]
        if k != 0 and not (use_skip and sk[i] != 0):
            grouped[fill[k]] = val[i]
            fill[k] += 1
    medians = np.full(n_labels + 1, np.nan)
    for k in range(1, n_labels + 1):
        if starts[k + 1] > starts[k]:
            medians[k] = np.median(grouped[starts[k]:starts[k + 1]])
    return medians

@njit(cache=True, nogil=True)
def _majority_labels(child, parent, n_child):  # by child label, the parent label holding most of its voxels
    """
    Returns int64 by child label: 0 for a label not in use, or with no voxel in a parent object (normally none: a
    focus grows out of its object). A tie goes to the lower parent label.
    One pass notes each child's first parent and whether it has voxels in another; only those children (normally
    few, e.g. a focus across two touching nuclei) have their voxels counted per parent, in two more passes.
    """
    lc, lp = child.ravel(), parent.ravel()
    owner = np.zeros(n_child + 1, np.int64)
    mixed = np.zeros(n_child + 1, np.bool_)
    top = 0  # highest parent label seen
    for i in range(lc.size):
        c, p = lc[i], lp[i]
        if c != 0 and p != 0:
            if owner[c] == 0:
                owner[c] = p
            elif owner[c] != p:
                mixed[c] = True
            top = max(top, p)
    if not mixed.any():
        return owner
    n = 0
    for i in range(lc.size):
        if lc[i] != 0 and lp[i] != 0 and mixed[lc[i]]:
            n += 1
    base = np.int64(top) + 1
    codes = np.empty(n, np.int64)  # child * base + parent of each voxel of a mixed child in a parent object
    n = 0
    for i in range(lc.size):
        if lc[i] != 0 and lp[i] != 0 and mixed[lc[i]]:
            codes[n] = np.int64(lc[i]) * base + lp[i]
            n += 1
    codes.sort()  # by child, then parent: each run is one (child, parent) pair, lower parents first
    most = np.zeros(n_child + 1, np.int64)
    start = 0
    for j in range(1, n + 1):
        if j == n or codes[j] != codes[start]:
            c, p = codes[start] // base, codes[start] % base
            if j - start > most[c]:  # '>': a tie keeps the lower parent, met first
                most[c] = j - start
                owner[c] = p
            start = j
    return owner

@njit(cache=True, nogil=True)
def _overlapping(a, b, n_a):  # by a's label: whether any of its voxels is in an object of b, in one pass
    la, lb = a.ravel(), b.ravel()
    found = np.zeros(n_a + 1, np.bool_)
    for i in range(la.size):
        if la[i] != 0 and lb[i] != 0:
            found[la[i]] = True
    return found

def _morphology(labels, ids, n_labels):  # each object's outline features -> {feature: float64 array, in ids order}
    values = _outlines(labels, ids, _label_boxes(labels, n_labels)[ids])
    return {feature: values[:, j] for j, feature in enumerate(OUTLINE_FEATURES)}

@njit(cache=True, nogil=True)
def _label_boxes(labels, n_labels):  # bounding box by label, in one pass -> (n_labels + 1, 6) int64
    """
    Each row: z, y, x start, then z, y, x stop (one past the last). A label not in use has starts above its stops.
    """
    boxes = np.empty((n_labels + 1, 6), np.int64)
    boxes[:, :3] = np.iinfo(np.int64).max
    boxes[:, 3:] = 0
    nz, ny, nx = labels.shape
    for z in range(nz):
        for y in range(ny):
            for x in range(nx):
                k = labels[z, y, x]
                if k != 0:
                    boxes[k, 0] = min(boxes[k, 0], z)
                    boxes[k, 1] = min(boxes[k, 1], y)
                    boxes[k, 2] = min(boxes[k, 2], x)
                    boxes[k, 3] = max(boxes[k, 3], z + 1)
                    boxes[k, 4] = max(boxes[k, 4], y + 1)
                    boxes[k, 5] = max(boxes[k, 5], x + 1)
    return boxes

OUTLINE_FEATURES = ("Area", "Perimeter", "Equivalent diameter", "Z slices", "Circularity", "Solidity", "Extent",
                    "Max length", "Min width", "Major axis", "Minor axis", "Aspect ratio")  # _outlines' columns
N_OUTLINE_FEATURES = len(OUTLINE_FEATURES)  # a number numba can use
# scikit-image's perimeter weights: a border pixel's code (1 + 2 per 4-neighbour border pixel + 10 per diagonal one)
# -> its share of the perimeter: 1 along a straight edge, √2 on a diagonal, between them at a corner
PERIMETER_WEIGHTS = np.zeros(50)
PERIMETER_WEIGHTS[[5, 7, 15, 17, 25, 27]] = 1
PERIMETER_WEIGHTS[[21, 33]] = math.sqrt(2)
PERIMETER_WEIGHTS[[13, 23]] = (1 + math.sqrt(2)) / 2

@njit(cache=True, nogil=True)
def _outlines(labels, ids, boxes):  # each object's outline features -> (len(ids), 12) float64, as OUTLINE_FEATURES
    """
    boxes: each object's bounding box as (z, y, x start, z, y, x stop). An object's outline is built from its own box,
    so objects that overlap seen from above don't mix.
    """
    out = np.empty((len(ids), N_OUTLINE_FEATURES))
    for i in range(len(ids)):
        k = ids[i]
        z0, y0, x0, z1, y1, x1 = boxes[i]
        mask = np.zeros((y1 - y0, x1 - x0), np.bool_)
        z_slices = 0
        for z in range(z0, z1):
            found = False
            for y in range(y0, y1):
                for x in range(x0, x1):
                    if labels[z, y, x] == k:
                        mask[y - y0, x - x0] = True
                        found = True
            if found:
                z_slices += 1
        out[i] = _outline_features(mask, z_slices)
    return out

@njit(cache=True, nogil=True)
def _outline_features(mask, z_slices):  # 2D outline cut to its bounding box -> its features, as OUTLINE_FEATURES
    h, w = mask.shape
    # 1. area and second moments, as regionprops: the axes are 4 x the square roots of the covariance's eigenvalues
    area = 0
    sr = sc = srr = scc = src = 0.0  # sums of row, column and their products, over the pixels
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                area += 1
                sr += y
                sc += x
                srr += y * y
                scc += x * x
                src += y * x
    mr, mc = sr / area, sc / area
    var_r, var_c, cov = srr / area - mr * mr, scc / area - mc * mc, src / area - mr * mc
    half_sum, half_diff = (var_r + var_c) / 2, math.sqrt(((var_r - var_c) / 2) ** 2 + cov * cov)
    major = 4 * math.sqrt(max(half_sum + half_diff, 0.0))
    minor = 4 * math.sqrt(max(half_sum - half_diff, 0.0))
    # 2. perimeter, as scikit-image's: border pixels (not kept by an erosion with the 4-neighbour cross, outside the
    # box counting as background) weighted by how their border neighbours lie
    border = np.zeros((h, w), np.bool_)
    for y in range(h):
        for x in range(w):
            if mask[y, x]:
                border[y, x] = not (0 < y < h - 1 and 0 < x < w - 1 and mask[y - 1, x] and mask[y + 1, x]
                                    and mask[y, x - 1] and mask[y, x + 1])
    length = 0.0
    for y in range(h):
        for x in range(w):
            if border[y, x]:
                code = 1
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        ny, nx = y + dy, x + dx
                        if (dy or dx) and 0 <= ny < h and 0 <= nx < w and border[ny, nx]:
                            code += 2 if dy == 0 or dx == 0 else 10
                length += PERIMETER_WEIGHTS[code]
    # 3. convex hull of the pixel centres: that of each row's first and last pixel (rows with none skipped: an object
    # needn't be connected, e.g. a ring of Pad objects cut by a neighbour); listed in (row, column) order
    ends = np.empty((2 * h, 2), np.int64)
    n = 0
    for y in range(h):
        first, last = -1, -1
        for x in range(w):
            if mask[y, x]:
                if first < 0:
                    first = x
                last = x
        if first >= 0:
            ends[n, 0], ends[n, 1] = y, first
            n += 1
            if last != first:
                ends[n, 0], ends[n, 1] = y, last
                n += 1
    hull = _convex_hull(ends[:n])
    convex = area  # under 3 corners: all in a line, a straight run of pixels, which is its own hull
    if len(hull) >= 3:
        # Pick's theorem: a polygon with corners on whole numbers holds area + boundary / 2 + 1 of them (pixel
        # centres in or on it), where boundary counts those on its edges; in whole numbers, (2 x area + boundary) / 2
        twice_area, boundary = 0, 0
        for j in range(len(hull)):
            a, b = hull[j], hull[(j + 1) % len(hull)]
            twice_area += a[0] * b[1] - b[0] * a[1]
            boundary += _gcd(abs(b[0] - a[0]), abs(b[1] - a[1]))
        convex = (abs(twice_area) + boundary) // 2 + 1
    # 4. Max length and Min width: on the hull of the corners of the hull's pixels (in half pixels, so whole numbers)
    centres = hull if len(hull) >= 3 else ends[:n]
    corners = np.empty((4 * len(centres), 2), np.int64)
    for j in range(len(centres)):
        for c in range(4):
            corners[4 * j + c, 0] = 2 * centres[j, 0] + (1 if c & 1 else -1)
            corners[4 * j + c, 1] = 2 * centres[j, 1] + (1 if c & 2 else -1)
    order = np.argsort(corners[:, 0] * (2 * w + 3) + corners[:, 1])  # (row, column) order, as _convex_hull needs
    max_length, min_width = _ferets(_convex_hull(corners[order]))
    max_length, min_width = max_length / 2, min_width / 2  # half pixels -> pixels
    result = np.empty(N_OUTLINE_FEATURES)
    result[0], result[1], result[2], result[3] = area, length, math.sqrt(4 * area / math.pi), z_slices
    result[4] = 4 * math.pi * area / length ** 2 if length > 0 else np.nan  # Circularity
    result[5], result[6] = area / convex, area / (h * w)  # Solidity, Extent
    result[7], result[8], result[9], result[10] = max_length, min_width, major, minor
    result[11] = major / minor if minor > 0 else np.nan  # Aspect ratio
    return result

@njit(cache=True, nogil=True)
def _convex_hull(points):  # whole-number points in (row, column) order -> the corners of their convex hull, in order
    """
    Andrew's monotone chain: the chain along one side, then back along the other. Points on an edge aren't corners;
    points all in a line give its two ends.
    """
    n = len(points)
    if n < 3:
        return points.copy()
    hull = np.empty((2 * n, 2), points.dtype)
    k = 0
    for i in range(n):  # one side, from the first point to the last
        while k >= 2 and _turn(hull[k - 2], hull[k - 1], points[i]) <= 0:
            k -= 1
        hull[k] = points[i]
        k += 1
    other_side = k + 1
    for i in range(n - 2, -1, -1):  # the other side, back from the last point to the first
        while k >= other_side and _turn(hull[k - 2], hull[k - 1], points[i]) <= 0:
            k -= 1
        hull[k] = points[i]
        k += 1
    return hull[:k - 1]  # its last corner is the first again

@njit(cache=True, nogil=True)
def _turn(o, a, b):  # cross product of a - o and b - o: > 0 for a turn one way at a, < 0 the other, 0 in a line
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

@njit(cache=True, nogil=True)
def _gcd(a, b):  # greatest common divisor of two whole numbers >= 0 (Euclid's)
    while b:
        a, b = b, a % b
    return a

@njit(cache=True, nogil=True)
def _ferets(corners):  # (largest, smallest) calliper width of a convex polygon (corners in order, 3 or more)
    m = len(corners)
    largest = 0.0  # squared, until the end
    for a in range(m):
        for b in range(a + 1, m):
            largest = max(largest, (corners[a, 0] - corners[b, 0]) ** 2 + (corners[a, 1] - corners[b, 1]) ** 2)
    # rotating callipers: the narrowest width lies along an edge: for each edge, the farthest corner from its line
    smallest = np.inf
    for a in range(m):
        e0, e1 = corners[(a + 1) % m, 0] - corners[a, 0], corners[(a + 1) % m, 1] - corners[a, 1]
        farthest = 0.0
        for b in range(m):
            farthest = max(farthest, abs(e0 * (corners[b, 1] - corners[a, 1]) - e1 * (corners[b, 0] - corners[a, 0])))
        smallest = min(smallest, farthest / math.sqrt(e0 * e0 + e1 * e1))
    return math.sqrt(largest), smallest


########################################################################################################################
###                                                                                                                  ###
###   7. RESULT TABLES                                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# Each run saves into a folder in the image folder (for a Harmony archive, the archive folder) named after the pipeline
# file (made by its first run; later runs add to it). Every file a run saves has a name ending in
# '_<pipeline>_<date>_<time>' (the time Run! was clicked, to the second, with [1], [2], ... added if already used), so
# each file says which run made it:
#   <pipeline>_<date>_<time>.json             the steps run, with their settings (written from them, not copied: any
#                                             setting missing from the pipeline file is there with the default used)
#   run_log_<pipeline>_<date>_<time>.txt      the progress window's lines, written as they appear
#   <table>_<pipeline>_<date>_<time>.csv      each table (Summary_<table>_..., for a Summary)
# A table combined into per_<result>_analysis (combined_into, group 5) isn't written at all, only its Summary at the
# end. The tables are written as the images are analysed, to files whose names end in _incomplete (after the run's
# suffix: <table>_<pipeline>_<date>_<time>_incomplete.csv), so a crash or a quit loses at most the last images: the
# per-object tables (per_<result>_analysis) have each image's rows added as it ends. The per-sample tables (Summary,
# thresholds, histogram) are only written at the end. When every image has ended, every
# table is written in full, its rows in image order (the images end in any order), the summaries added, and the
# _incomplete files removed. A stopped run's tables are written the same way but keep _incomplete in their names, as
# they hold only the images analysed before Stop. Failed images are left out (the run log says which). A file that can't
# be written (e.g. open in Excel, which locks it) is reported once; the run goes on, and if it is a finished table, its
# _incomplete file is kept.
# Cells: whole numbers as they are, others to 4 decimals (4 significant figures below 0.01), empty for none; files are
# UTF-8 with a byte order mark, so Excel reads µ, ², ... right. The objects tables start with File name, Sample and
# Object (the object's label in the result); the summaries and thresholds tables with Sample, n images and n objects;
# the histograms with the number of foci.
# All of _Output's methods run in the writer thread, one at a time.
#
# FLOW (in call order; _Output's methods are called by BatchRun through _save)
#   Run! click             -> make_output_folder(image folder, pipeline file, steps) => the folder, the names' suffix;
#                                                       |- write_pipeline: the steps run saved there
#   run started            -> _Output.start()          => objects tables' _incomplete files, with their header rows
#   each line logged       -> _Output.log(text)        => line added to the run log
#   each image analysed    -> _Output.add(image, its columns)
#     1. kept, for the finished tables
#     2. _append_csv(objects table's _incomplete file, _object_rows) for each objects table
#   every image ended      -> _Output.finish(complete)
#     1. for each table, _files(table)  => its files' header and rows:
#          objects: _object_rows, and _summary; thresholds: _thresholds; histogram: _histogram;
#          combined into per_<result>_analysis: only its _summary (if any)
#        _write_csv(each file), named _incomplete if the run was stopped
#     2. only if complete: the _incomplete files of the tables written removed
#   => .csv tables and messages for the progress window (tables saved, files that couldn't be written)

INCOMPLETE = "_incomplete"  # ends the names of tables not finished yet, or of a stopped run
LOG_FILE = "run_log"  # the run log's name, before the run's suffix and .txt

def make_output_folder(image_folder, pipeline_path, steps):  # a run's output folder and names -> (folder, suffix)
    """
    The folder is <image folder>/<pipeline>, made if it isn't there (later runs of the same pipeline add to it). The
    suffix, '_<pipeline>_<date>_<time>', ends the name of each of the run's files; the steps run are saved there as
    <pipeline>_<date>_<time>.json. A suffix already used in the folder gets [1], [2], ... added.
    """
    stem = _file_name(os.path.splitext(os.path.basename(pipeline_path))[0])
    folder = os.path.join(image_folder, stem)
    os.makedirs(folder, exist_ok=True)
    stamp = base = f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    i = 1
    while os.path.exists(os.path.join(folder, f"{stem}_{stamp}.json")):
        stamp = f"{base} [{i}]"
        i += 1
    write_pipeline(os.path.join(folder, f"{stem}_{stamp}.json"), steps)  # the steps as run, defaults filled in
    return folder, f"_{stem}_{stamp}"

class _Output:  # a run's tables and run log, in its output folder (methods run in the writer thread)
    def __init__(self, folder, suffix, tables, images):  # suffix: ends every file name; images: paths, in order
        self.folder, self.suffix, self._tables, self._images = folder, suffix, tables, images
        self._names = {path: (os.path.basename(path), sample_name(path)[0]) for path in images}  # (file, sample)
        self._samples = list(dict.fromkeys(sample for _, sample in self._names.values()))  # by their first image
        self._chunks = {}  # image path -> {table key: its columns}, for each image analysed so far
        self._unwritable = set()  # files that couldn't be written (each reported once)

    def _path(self, name, incomplete=""):  # the path of a table file: <name>_<pipeline>_<date>_<time>[_incomplete].csv
        return os.path.join(self.folder, f"{name}{self.suffix}{incomplete}.csv")

    def start(self):  # writes each objects table's _incomplete file with its header row -> messages
        messages = []
        for table in self._tables:
            if table.kind == "objects" and not table.combined_into:
                path = self._path(table.key, INCOMPLETE)
                messages += self._attempt(path, partial(_write_csv, path, self._object_header(table), []))
        return messages

    def log(self, text):  # adds a line to the run log (a log that can't be written is skipped)
        try:
            with open(os.path.join(self.folder, f"{LOG_FILE}{self.suffix}.txt"), "a", encoding="utf-8") as file:
                file.write(text + "\n")
        except OSError:
            pass

    def add(self, path, chunks):  # an analysed image's columns: kept, and written to the _incomplete files -> messages
        self._chunks[path] = chunks
        messages = []
        for table in self._tables:
            if table.kind == "objects" and not table.combined_into:
                incomplete = self._path(table.key, INCOMPLETE)
                rows = self._object_rows(table, [path])
                messages += self._attempt(incomplete, partial(_append_csv, incomplete, rows))
        return messages

    def finish(self, complete):  # every table written in full, with the summaries; complete: all images ended
        suffix = "" if complete else INCOMPLETE
        messages, written = [], 0
        for table in self._tables:
            all_written = True
            for name, (header, rows) in self._files(table):
                path = self._path(name, suffix)
                try:
                    _write_csv(path, header, rows)
                    written += 1
                except OSError as error:
                    all_written = False
                    messages.append(f"{os.path.basename(path)} couldn't be written ({error}). Is it open in another "
                                    f"program?" + (" Its _incomplete file is kept." if complete else ""))
            incomplete = self._path(table.key, INCOMPLETE)
            if complete and all_written and os.path.exists(incomplete):
                try:
                    os.remove(incomplete)
                except OSError as error:
                    messages.append(f"{os.path.basename(incomplete)} couldn't be removed ({error})")
        names = "" if complete else f" (names ending in {INCOMPLETE}: the run was stopped)"
        return [f"{written} tables saved{names} in {self.folder}"] + messages

    def _attempt(self, path, write):  # runs write(); an OSError is reported once per file -> messages
        try:
            write()
            return []
        except OSError as error:
            if path in self._unwritable:
                return []
            self._unwritable.add(path)
            return [f"{os.path.basename(path)} couldn't be written ({error}). Is it open in another program? It is "
                    f"written in full when the run ends."]

    def _by_sample(self):  # sample -> its analysed images, in run order; samples with none left out
        groups = {sample: [] for sample in self._samples}
        for path in self._images:
            if path in self._chunks:
                groups[self._names[path][1]].append(path)
        return {sample: paths for sample, paths in groups.items() if paths}

    def _values(self, table, paths, column):  # one column of a table, the images' values one after another
        return np.concatenate([np.asarray(self._chunks[path][table.key][column]) for path in paths])

    def _files(self, table):  # [(file name, (header, rows))] of a finished table (only its Summary if combined)
        summary = [("Summary_" + table.key, self._summary(table))] if table.summary else []
        if table.combined_into:  # its values are in per_<result>_analysis: only its Summary (if any) is saved
            return summary
        if table.kind == "objects":
            analysed = [path for path in self._images if path in self._chunks]
            return [(table.key, (self._object_header(table), self._object_rows(table, analysed)))] + summary
        if table.kind == "thresholds":
            return [(table.key, self._thresholds(table))]
        return [(table.key, self._histogram(table))]

    @staticmethod
    def _object_header(table):  # an objects table's header row
        return ["File name", "Sample", "Object"] + table.columns

    def _object_rows(self, table, paths):  # an objects table's rows for these images: a row per object
        for path in paths:
            file, sample = self._names[path]
            chunk = self._chunks[path][table.key]
            for row in zip(*(_texts(chunk[column]) for column in ["Object"] + table.columns)):
                yield [file, sample, *row]

    def _summary(self, table):  # (header, rows) of an objects table's Summary: each sample's means
        rows = []
        for sample, paths in self._by_sample().items():
            means = [_mean(self._values(table, paths, column)) for column in table.columns]
            n_objects = len(self._values(table, paths, "Object"))
            rows.append([sample, len(paths), n_objects] + [_text(mean) for mean in means])
        return ["Sample", "n images", "n objects"] + table.columns, rows

    def _thresholds(self, table):  # (header, rows): each sample's % of objects with at least N foci, for each N
        rows = []
        for sample, paths in self._by_sample().items():
            counts = self._values(table, paths, "count")
            percent = [100 * np.count_nonzero(counts >= n) / len(counts) if len(counts) else np.nan
                       for n in table.levels]
            rows.append([sample, len(paths), len(counts)] + [_text(value) for value in percent])
        return ["Sample", "n images", "n objects"] + table.columns, rows

    def _histogram(self, table):  # (header, rows): how many objects of each sample have 0, 1, 2, ... foci, and %
        foci, objects = table.columns
        counts = {sample: self._values(table, paths, "count") for sample, paths in self._by_sample().items()}
        top = max((int(values.max()) for values in counts.values() if len(values)), default=0)
        tallies = {sample: np.bincount(values.astype(np.int64), minlength=top + 1) for sample, values in counts.items()}
        header = ([foci] + [f"{objects} {sample}" for sample in counts] +
                  [f"% {objects} {sample}" for sample in counts])
        rows = []
        for n in range(top + 1):
            percent = [100 * tallies[s][n] / len(counts[s]) if len(counts[s]) else np.nan for s in counts]
            rows.append([n] + [int(tallies[s][n]) for s in counts] + [_text(value) for value in percent])
        return header, rows

def _mean(values):  # mean of the values that aren't empty (NaN); NaN if there are none
    values = np.asarray(values, dtype=np.float64)
    values = values[~np.isnan(values)]
    return values.mean() if len(values) else np.nan

def _text(value):  # a number as a cell: whole numbers as they are, others to 4 decimals (4 figures below 0.01)
    value = float(value)
    if not math.isfinite(value):  # NaN: no value (e.g. the mean size of no foci)
        return ""
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.4f}".rstrip("0").rstrip(".") if abs(value) >= 0.01 else f"{value:.4g}"

def _texts(values):  # an array of numbers as cells (as _text; integer arrays quicker)
    values = np.asarray(values)
    if values.dtype.kind in "iub":
        return [str(value) for value in values.astype(np.int64).tolist()]
    return [_text(value) for value in values.tolist()]

def _write_csv(path, header, rows):  # a whole .csv file: written to a temporary file, then put in its place
    temporary = path + ".tmp"
    try:
        with open(temporary, "w", newline="", encoding="utf-8-sig") as file:  # utf-8-sig: Excel reads µ, ² right
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(rows)
        os.replace(temporary, path)  # fails if path is open in a program that locks it (Excel): path is kept as it was
    except OSError:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise

def _append_csv(path, rows):  # adds rows to the end of a .csv file
    with open(path, "a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
