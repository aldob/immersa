# immersa_harmony_tools.py
# Harmony archives for Immersa: reads Harmony 5.x archives (hs/<measurement GUID>/images/..., or from Harmony 5.3 a
# folder per plate, <plate folder>/Images/..., from PerkinElmer / Revvity's Harmony software: one TIFF per plane) for
# two panels. Batch analyse (immersa_pipeline_tools.py, Harmony archive ticked) analyses each field of each well as one
# (channel, z, y, x) image read straight from its planes; Harmony compile (its panel is here, imported by immersa.py)
# writes each field as one OME-TIFF, (timepoint, channel, z, y, x), into an output folder (the archive's folder unless
# another is chosen), for Batch analyse to analyse as .tif files. Both name the fields as files
# <well name>_<plate name>_<n>.tiff, so Batch analyse takes each well as a sample and each field as an image of it, and
# both use the same layout window, layout file and summary window, each panel with its own archive and layout
# (ArchiveChoice). A layout renames plates and wells and leaves wells out. Channels are the archive's, by name, in
# ChannelID order; planes are always flatfield corrected with the archive's profiles. Harmony 4.x archives are not read.
#   Harmony compile panel: archive, layout, output folder, Compile!, Threads    -> in the main window's dock
#   Layout window:         plates (left), the selected plates' wells (right)    -> layout .csv file; View image:
#                                                                                  a field as an image in napari
#   Summary window:        each plate and well name, with its wells and images  -> shown on layout save / load
#   Progress window:       files written / total, time taken and left, bar, log -> OME-TIFF files and compile log
#
# OVERALL FLOW
#   folder chosen in either panel --> ArchiveChoice.choose --[reading thread]--> _measurements, _read_measurements
#                                     --> the panel's archive: its plates, and the measurement folders found
#   Edit layout click             --> LayoutWindow --[Save / Load]--> layout .csv ----> the panel's layout, summary
#   View image Add click          --> field_image --[reading thread]--> read_field --> on_view: an image layer in
#                                     napari's viewer (immersa.py's view_harmony_image)
#   Load layout click             --> read_layout ------------------------------------> the panel's layout, summary
#   Batch analyse Run! (ticked)   --> HarmonySource(archive, layout, found) --> BatchRun, which reads each image with
#                                     HarmonySource.read on its worker threads
#   Harmony compile Compile!      --> _read_measurements(found), read_layout, catalogue, Overwrite popup --> CompileRun
#                                     --[worker threads]--> write_field for each field --> .tiff files in the output
#                                     folder --> Batch analyse's image folder
#
# CONTENTS
#    1. ARCHIVE METADATA         reading an archive's plates, wells, fields, channels and planes, and their warnings
#    2. LAYOUT                   plate and well names and wells left out: the layout file, reading and writing it
#    3. FIELDS                   each field of each well used, as one image, with its file name; counts of a layout
#    4. READING FIELDS           a field's planes as one array, with flatfield correction
#    5. LAYOUT WINDOW            the window that makes a layout, its plate grid, and the summary window
#    6. CHOOSING AN ARCHIVE      a panel's archive (read in the background), its layout and windows
#    7. HARMONY SOURCE           an archive's fields as Batch analyse's images
#    8. WRITING FIELDS           a field as an OME-TIFF file
#    9. HARMONY COMPILE PANEL    the panel in the main window's dock, and the progress window (its base: both's)
#
# Conventions:
#   - a "plate" is one measurement of an archive (its hs/<GUID> folder, or from Harmony 5.3 its plate folder: group 1);
#     a "well" is named 'r<row>c<col>', e.g. 'r01c01', as Harmony names it (rows A, B, ... and columns 1, 2, ... in the
#     layout window and file); a "field" is one imaged position of a well; a "plane" is one z slice of one channel at
#     one timepoint, one TIFF in the archive
#   - a well's "name" is its NAME_PARTS parts joined with _ (else its Harmony name); its images are named
#     <well name>_<plate name>_<n>.tiff
#   - IDs (ChannelID, FieldID, ...) are Harmony's, from the archive's index; channel 0, 1, ... is a channel's place in
#     ChannelID order, as Immersa numbers channels
#   - lengths are in µm and times in seconds
#   - functions starting with _ are internal; immersa.py uses CompilePanel and plural; immersa_pipeline_tools.py uses
#     ArchiveChoice (for the Batch analyse panel's archive), with layout_widgets and show_layout (its layout buttons),
#     HarmonySource, ArchiveError, LayoutError, looks_like_archive, threads_row (both panels' Threads), ProgressWindow
#     (both progress windows', with its memory_warning), remove_quietly (a temporary file's clean-up), start_folder and
#     remember_folder (where both files' file dialogs open), and what both files' windows share: FLAG_COLOUR,
#     highlight_colour, header_style, header_button, clock_text and plural
#   - widgets are only touched in the main (Qt) thread; an ArchiveChoice's reading thread only searches for archives and
#     reads their metadata (and repairs damaged index files once the user agrees), View image's reading thread only
#     reads a field's planes and profiles, this file's code on the worker threads (Batch analyse's and the compile's)
#     only reads planes and writes files, and the compile's writer thread only writes its log
#   - this file imports neither immersa.py nor immersa_pipeline_tools.py: the compile panel tells immersa.py where it
#     wrote, and immersa.py hands that folder to Batch analyse

import os
import re
import csv
import json
import math
import time
import queue
import threading
import traceback
import unicodedata
import xml.etree.ElementTree as ET
from xml.parsers import expat
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import tifffile  # reads the archive's planes and writes the OME-TIFF files
from napari.utils.notifications import show_error, show_warning
from qtpy.QtCore import QEvent, QObject, QPointF, QRectF, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QFontDatabase, QPainter, QPalette, QPen
from qtpy.QtWidgets import (QAbstractItemView, QApplication, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                            QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                            QSizePolicy, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout,
                            QWidget)
from superqt import QElidingLabel  # a label that shortens its text with '...' to fit (superqt comes with napari)


########################################################################################################################
###                                                                                                                  ###
###   1. ARCHIVE METADATA                                                                                            ###
###                                                                                                                  ###
########################################################################################################################
# Reads what a Harmony 5.x archive holds, without reading any image or listing its image files. Harmony writes one of
# two layouts, told apart by a measurement folder's files (_measurement_format), not by a version number:
#   "5.x"  an archive folder holds hs/, which holds a folder per measurement (a plate), named by its GUID
#   "5.3"  (from Harmony 5.3) a folder per measurement, named <plate name>__<start time>-Measurement <n>, with no hs
#          folder and no kw.txt: the plate's name (<Plate>'s Name, else PlateID), GUID (its MeasurementID) and
#          magnification are the index's, and its image files' size is unknown
# Each measurement folder holds:
#   <GUID without its last section>.kw.txt   5.x only: the measurement's keywords, a JSON object between a Version line
#                                            and Timestamp / Checksum lines (OBJECTTYPE MEASUREMENT, PLATENAME,
#                                            EXPERIMENT, MAGNIFICATION, counts, __IMAGEFILESIZE)
#   images/index.xml                         (5.3: Images/Index.xml) every plane saved: its file URL, Row, Col, FieldID,
#                                            PlaneID, ChannelID, TimepointID, PositionZ and MeasurementTimeOffset; each
#                                            channel's name, pixel size and ObjectiveMagnification (in each <Image>, or
#                                            once per channel in <Maps><Map><Entry ChannelID="x"> in newer versions,
#                                            with its FlatfieldProfile); and the plate's Name, PlateID, MeasurementID,
#                                            PlateRows, PlateColumns and MeasurementStartTime (<Plate>)
#   images/[<well folder>/]*.tiff            one TIFF per plane
#   flatfieldcorrection/*.xml                (5.3: FFC_Profile/*.xml) each channel's flatfield profile (also in
#                                            index.xml in some versions, 5.3's included)
#   Assaylayout/*.xml                        5.3 only: Harmony's own plate layout (compounds, concentrations): not read
# The folder chosen may be an archive folder, its hs folder or one measurement folder (that archive, or that plate,
# only), or a folder with archives below it, e.g. exp for exp/rep1/run1/hs and exp/rep2/hs: every archive found down to
# ARCHIVE_DEPTH folders below it (find_archives) is read, as one list of plates, so several experiments can be compiled
# or analysed at once. A 5.3 measurement folder counts as an archive of one measurement, as any measurement folder
# outside an hs folder does: the folder holding a 5.3 export's plate folders is chosen as a folder with archives below
# it, and its plates' archive is that folder (_archive_of). The search doesn't go into an archive folder (its hs folder
# may hold 100,000+ files); on a network drive it can still take a while, so the panels run it in their reading thread,
# with its progress (ArchiveChoice, group 6). Reading index.xml means no file name is guessed, and each ChannelID is
# matched to its name directly. The index is read as a stream, keeping only the values above and dropping each <Image>
# once read: a full 384-well plate (138,240 planes) takes a few seconds and little memory. Each plane's file is taken to
# be where its URL says (relative to images/); the files aren't listed or checked here (on a network drive, listing
# 100,000+ files can take minutes), but when a field is read (group 4). A measurement's Plate is kept (the cache) while
# its kw.txt (5.x) and index.xml are unchanged (same size and modification time), so reading the archive again, e.g. at
# Compile! or Run!, is quick (only the small kw.txt and flatfield files are read again).
# The index is compared with the kw.txt's counts and anything that doesn't match is returned as a warning (an
# interrupted copy, or a measurement stopped early); nothing is changed. A 5.3 plate has no kw.txt, so only the index's
# own checks are made (wells with fewer fields than the others, planes it doesn't list): a plate stopped early with
# every well equally short isn't found. A measurement that can't be read is skipped with a warning, so a folder with no
# usable measurement returns its reasons. An index.xml that is whole but has other data after its end (written over a
# longer file without being cut to its new length, by a sync client, a network drive or an interrupted copy) is found as
# such (_document_end), and its warning is a DamagedIndex, which a panel offers to repair (ArchiveChoice, group 6):
# repair_index cuts the file at its end, checks it can be read, and keeps the original beside it as <name>.damaged.
# Nothing else is repaired. Harmony 4.x archives (no hs folder, an IMAGES.sqlite database and UUID named TIFFs) are not
# read. A plate's size is its index's PlateRows x PlateColumns; an index without them (or with wells outside them) gets
# the smallest standard plate (6 to 1536 wells) holding its wells.
#
# FLOW (in call order; "=>" is what each step passes on)
#   read_archive(folder, flatfield, progress)
#     1. _measurements(folder)                         => the measurement folders: the one chosen, or those in the hs
#                                                         folder of each archive found; warnings (an ArchiveChoice
#                                                         keeps them: Compile! and Run! start at step 2)
#          |- find_archives(folder)                       the archive folders found, in path order (an ArchiveChoice
#                                                         passes its progress: folders searched, archives found)
#               |- _measurement_format                    '5.x' or '5.3' if a folder is a measurement, else None (one
#                                                         outside an hs folder counts as an archive)
#                    |- _images_dir                       its images folder (IMAGES_NAMES), without listing it
#     2. _read_measurements(measurement folders, warnings, flatfield, progress), for each measurement folder, in
#        archive and then name order:
#        _read_measurement(measurement folder)         => Plate (None if it can't be used), warnings
#          a. _read_kw(measurement folder)                the kw.txt's keywords (a kw.txt that isn't a measurement's:
#                                                         skipped; no kw.txt: 5.3 if _measurement_format says so, else
#                                                         skipped)
#          b. _images_dir, _find_index(images folder)     its index.xml, without listing the folder (none: skipped)
#          c. the cache, if the kw.txt and index.xml are unchanged => Plate, warnings: done
#          d. _read_index(index)                          planes, channels, z positions, time offsets, plate details,
#                                                         flatfield texts (|- _to_um, _to_seconds: units)
#             bad xml: _document_end(index)               whole but with data after its end: a DamagedIndex warning
#          e. 5.3: the plate's name and GUID from the index's plate details
#          f. channel names, wells, fields, planes, timepoints, voxel size; plate size (_plate_size); archive
#             folder (_archive_of), experiment, magnification (_magnification), image files' size => Plate
#          g. _cross_check(keywords, plate)               warnings
#        its GUID read before (a copy of the measurement): skipped, a warning
#        only if flatfield: _flatfield_profiles(measurement folder, plate) => a copy of the Plate with its profiles
#          |- _flatfield_texts                            profile text by ChannelID: its flatfield folder's
#                                                         (FLATFIELD_NAMES), else the index's (kept from step d)
#               |- _extract_flatfield_profiles            the profiles of one xml in the flatfield folder
#          |- _parse_flatfield_profile, _parse_profile_text   Harmony's {Key: value, ...} text, read recursively
#   => [Plate] in archive and GUID order, warnings
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   archive_root(folder)                               => the folder files and tables go in by default: the archive
#                                                         folder of an hs or measurement folder chosen, else the folder
#                                                         called by ArchiveChoice._finish and HarmonySource
#     |- _archive_of                                      a measurement's archive folder
#   looks_like_archive(folder)                         => whether it is, or leads down single subfolders to, an
#                                                         archive (no search)
#                                                         called by immersa_pipeline_tools.py's BatchPanel._show_folder
#   repair_index(DamagedIndex)                         => the original's new path; the index.xml cut at its end,
#                                                         checked with _read_index
#                                                         called by ArchiveChoice._read (its reading thread)
#   remove_quietly(path)                               => (none): the file deleted, if it is there and can be
#                                                         called by repair_index, write_field (group 8) and
#                                                         immersa_pipeline_tools.py's write_pipeline and _write_csv
#   _no_measurements(folder, warnings)                 => the message for a folder with no usable measurement, with
#                                                         the reasons (the warnings) for any found but not usable
#                                                         called by ArchiveChoice._finish, HarmonySource and
#                                                         CompilePanel._compile

HARMONY_4_NOTE = ("No Harmony 5.x measurements (folders holding a .kw.txt file and images/index.xml, or from Harmony "
                  "5.3 Images/Index.xml) were found in '{folder}'. Choose an archive folder, its hs folder, a "
                  "measurement folder, or a folder with archives up to {depth} folders below it. Harmony 4.x archives "
                  "are not supported.")
ARCHIVE_DEPTH = 5  # how many folders below the folder chosen archives are looked for
NOT_SEARCHED = ("images", "flatfieldcorrection", "ffc_profile", "assaylayout")  # a measurement's folders (lower
                                                                                # case): never searched for archives
IMAGES_NAMES = ("images", "Images")  # a measurement's images folder: 5.x's, 5.3's (tried in turn, as Linux tells
                                     # them apart)
FLATFIELD_NAMES = ("flatfieldcorrection", "FFC_Profile")  # its flatfield profiles' folder: 5.x's, 5.3's
INDEX_NAMES = ("index.xml", "Index.xml", "index.idx.xml", "Index.idx.xml")  # tried before listing the folder
URL_SEPARATOR = re.compile(r"[\\/]")  # between the folders of a plane's URL in the index: / or \
CHUNK = 1 << 20  # bytes read at a time when a damaged index.xml is checked or repaired
DAMAGED = ".damaged"  # added to the name of a repaired index.xml's original, kept beside it
TEMPORARY = ".part"  # ends a file's name while it is written

@dataclass
class Plate:  # one measurement (plate) of an archive, as its kw.txt (5.x) and images/index.xml describe it
    guid: str                     # the measurement folder's name (5.3: the index's MeasurementID)
    name: str                     # PLATENAME (the GUID if the kw.txt has none); 5.3: the index's Name, else PlateID
    images_dir: str               # its images folder
    images: dict                  # (well, FieldID, PlaneID, ChannelID, TimepointID) -> plane file path from its URL
                                  # (None: empty URL); not checked to be on disk
    time_offsets: dict            # the same keys -> seconds since the measurement started (where the index gives one)
    channel_ids: list             # the ChannelIDs in the index, ascending
    channel_names: list           # their names, in channel_ids order (a repeated name gets ' (ch<ID>)' added)
    wells: list                   # 'r01c01', ... in the index, sorted
    field_ids: dict               # well -> its FieldIDs, ascending (per well: some wells may have fewer fields)
    plane_ids: list               # PlaneIDs, ascending
    time_ids: list                # TimepointIDs, ascending
    voxel_size: list              # [x, y, z] in µm; None where unknown
    flatfield: dict               # ChannelID -> flatfield profile (dicts, lists); empty unless read with flatfield on
    rows: int                     # the plate's rows (A, B, ...) and columns (1, 2, ...): its size, not only its wells'
    columns: int
    measured: str = ""            # MeasurementStartTime as the index gives it ('' if it has none)
    archive: str = ""             # the archive folder it is in (_archive_of its measurement folder)
    experiment: str = ""          # the kw.txt's EXPERIMENT (the archive folder's name if it has none, as for 5.3)
    magnification: str = ""       # the kw.txt's MAGNIFICATION, else the index's ObjectiveMagnification (as for 5.3),
                                  # e.g. '63' ('' if neither)
    data_size: int = None         # the kw.txt's __IMAGEFILESIZE: bytes of its image files (None if it has none, as
                                  # for 5.3)
    flatfield_texts: dict = None  # ChannelID -> FlatfieldProfile text in the index (used without profiles in a
                                  # FLATFIELD_NAMES folder)

STANDARD_PLATES = [(2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (16, 24), (32, 48)]  # rows x columns, 6 to 1536 wells
_cache = {}  # measurement folder -> (signature of its kw.txt and index.xml, Plate, warnings)
_cache_lock = threading.Lock()  # held while _cache is read or changed (archives are read in background threads)

def well_position(well):  # 'r02c11' -> (2, 11): its row and column, counted from 1
    return int(well[1:3]), int(well[4:6])

def well_id(row, column):  # (2, 11) -> 'r02c11': Harmony's name for a well
    return "r%02dc%02d" % (row, column)

def plural(n, word):  # 1, 'well' -> '1 well'; 3, 'well' -> '3 wells' (the three files' counts)
    return f"{n} {word}{'' if n == 1 else 's'}"

def read_archive(folder, flatfield=False, progress=None):  # folder chosen -> ([Plate], warnings)
    """
    folder: an archive folder, its hs folder, a measurement folder, or a folder with archives below it (find_archives):
    every archive found is read, into one list of plates; a measurement (GUID) found twice is read once. flatfield:
    give each Plate its channels' flatfield profiles (each a copy of the cached Plate). progress: progress(measurements
    read, measurements), called before each measurement and at the end (from the thread reading). Returns the plates
    in archive (folder path) order, then GUID (folder name) order, and the warnings about each, as text for the user.
    An empty list means no usable Harmony 5.x measurement was found: the warnings then say why for any measurement
    found but not usable (HARMONY_4_NOTE says why none may be found). Raises OSError if the folder can't be read. Safe
    to call from several threads.
    """
    return _read_measurements(_measurements(folder), flatfield, progress)

def _measurements(folder, progress=None):  # folder chosen -> (the measurement folders to read, warnings)
    """
    The measurement folders in the hs folder of each archive found (find_archives, with its progress), or the one
    chosen. Raises OSError if the folder chosen can't be listed, or it is (or leads to) one archive whose hs folder
    can't be; with several archives, one whose hs folder can't be listed is a warning.
    """
    measurements, warnings = [], []
    archives = find_archives(folder, progress=progress)
    for archive in archives:
        if _measurement_format(archive):
            measurements.append(archive)
            continue
        hs = os.path.join(archive, "hs")
        # its measurement folders from the listing itself, which gives each entry's type on Windows, macOS and Linux
        # (hs may also hold thousands of files, e.g. files compiled into it, not each checked); a hidden folder (e.g.
        # one a Mac leaves on a shared drive) isn't a measurement
        try:
            with os.scandir(hs) as entries:
                measurements += sorted(entry.path for entry in entries
                                       if entry.is_dir() and not entry.name.startswith("."))
        except OSError as error:
            if len(archives) == 1:
                raise
            warnings.append(f"{hs} couldn't be read ({error}), so its plates are skipped")
    return measurements, warnings

def find_archives(folder, progress=None):  # folder chosen -> [archive folders found], in path order
    """
    An archive folder (holding hs), its hs folder or one measurement folder chosen: that archive (or measurement) only.
    Else its subfolders, theirs and so on are searched a level at a time, down to ARCHIVE_DEPTH folders below it. A
    folder holding hs is an archive; so is a measurement folder outside an hs folder (an archive of one measurement, as
    each 5.3 plate folder is).
    Neither is searched further; hidden folders (names starting with '.') and NOT_SEARCHED folders are skipped (not even
    checked), as is a folder below the one chosen that can't be listed. progress: progress(folders searched, archives
    found), called as each folder is listed (from the thread searching). Raises OSError if the folder chosen can't be
    listed.
    """
    folder = os.path.normpath(folder)
    if os.path.isdir(os.path.join(folder, "hs")):
        return [folder]
    if os.path.basename(folder).lower() == "hs":
        return [os.path.dirname(folder)]
    if _measurement_format(folder):
        return [folder]
    found, level, searched = [], [folder], 0
    for _ in range(ARCHIVE_DEPTH):
        below = []  # the folders of the next level down, to search
        for parent in level:
            try:
                with os.scandir(parent) as entries:
                    subfolders = [entry.path for entry in entries if entry.is_dir()
                                  and not entry.name.startswith(".") and entry.name.lower() not in NOT_SEARCHED]
            except OSError:
                if parent == folder:
                    raise
                subfolders = []
            for subfolder in subfolders:
                try:
                    archive = os.path.isdir(os.path.join(subfolder, "hs")) or _measurement_format(subfolder)
                except OSError:  # (_measurement_format lists it): skipped, as a folder that can't be listed is
                    continue
                (found if archive else below).append(subfolder)
            searched += 1
            if progress:
                progress(searched, len(found))
        level = below
    return sorted(found)

def _measurement_format(folder):  # a measurement folder -> '5.x' (a .kw.txt) or '5.3' (an index, no .kw.txt); else None
    # the images folder first: the folder is only listed (to find a .kw.txt) if it has one, and the images folder never
    # (it may hold 100,000+ files): only an index of a usual name makes a 5.3 measurement
    images_dir = _images_dir(folder)
    if images_dir is None:
        return None
    if any(name.endswith(".kw.txt") for name in os.listdir(folder)):
        return "5.x"
    return "5.3" if any(os.path.isfile(os.path.join(images_dir, name)) for name in INDEX_NAMES) else None

def _images_dir(folder):  # a measurement folder -> its images folder (IMAGES_NAMES); None if it has none
    return next((path for path in (os.path.join(folder, name) for name in IMAGES_NAMES) if os.path.isdir(path)), None)

def _read_measurements(found, flatfield=False, progress=None):  # (measurement folders, warnings) -> ([Plate], warnings)
    """
    found: _measurements' result (an ArchiveChoice's .found). Its warnings come first in those returned; flatfield,
    progress and what is returned are as read_archive's.
    """
    measurements, warnings = found
    plates, warnings = [], list(warnings)
    seen = {}  # GUID -> the measurement folder read for it: a copy elsewhere is skipped (layouts know plates by GUID)
    for i, measurement in enumerate(measurements):
        if progress:
            progress(i, len(measurements))
        guid = os.path.basename(measurement)  # its GUID until read (a 5.3 measurement's is in its index)
        try:
            plate, notes = _read_measurement(measurement)
            if plate is not None and plate.guid in seen:  # checked once read, as a 5.3 plate's GUID is its index's
                plate, notes = None, [f"Measurement {plate.guid} is in both {seen[plate.guid]} and {measurement}, so "
                                      f"the second copy is skipped"]
            if plate is not None and flatfield:
                plate, more = _flatfield_profiles(measurement, plate)
                notes = notes + more
        except (OSError, ValueError) as error:  # e.g. its index.xml can't be opened: skipped, as group 1 says
            plate, notes = None, [f"Measurement {guid} couldn't be read ({type(error).__name__}: {error}), so it is "
                                  f"skipped"]
        warnings += notes
        if plate is not None:
            plates.append(plate)
            seen[plate.guid] = measurement
    if progress:
        progress(len(measurements), len(measurements))
    return plates, warnings

def _read_measurement(measurement):  # measurement folder -> (Plate or None, warnings), from the cache if unchanged
    guid = os.path.basename(measurement)
    keywords, kw_path, warning = _read_kw(measurement, guid)
    if keywords is None and (kw_path is not None or _measurement_format(measurement) != "5.3"):
        return None, [warning] if warning else []  # not a measurement folder, or its kw.txt can't be read
    keywords = keywords or {}  # 5.3: no kw.txt (group 1)
    name = str(keywords.get('PLATENAME', guid))
    images_dir = _images_dir(measurement) or os.path.join(measurement, "images")
    index_path = _find_index(images_dir)
    if index_path is None:
        return None, [f"Plate {name} ({guid}): no images/index.xml, so it is skipped"]
    files = (kw_path, index_path) if kw_path else (index_path,)
    signature = tuple((stat.st_size, stat.st_mtime_ns) for stat in map(os.stat, files))
    with _cache_lock:
        cached = _cache.get(measurement)
    if cached is not None and cached[0] == signature:
        return cached[1], list(cached[2])
    try:
        images, channels, z_positions, time_offsets, details, texts = _read_index(index_path)
    except (ET.ParseError, KeyError, ValueError, TypeError) as error:
        end = _document_end(index_path) if isinstance(error, ET.ParseError) else None
        if end is not None:  # whole, with data after its end: a DamagedIndex, which the panel offers to repair
            extra = os.path.getsize(index_path) - end
            return None, [DamagedIndex(f"Plate {name} ({guid}): {index_path} has {plural(extra, 'byte')} of data "
                                       f"after its end (left from an older copy of the file), so it couldn't be read "
                                       f"and the plate is skipped; choosing the archive again offers to repair it",
                                       index_path, end, extra, name, guid)]
        return None, [f"Plate {name} ({guid}): {index_path} couldn't be read ({type(error).__name__}: {error}), so "
                      f"it is skipped"]
    if not kw_path:  # 5.3: the plate's name and GUID are its index's
        guid = details.get('MeasurementID') or guid
        name = details.get('Name') or details.get('PlateID') or name
    if not images:
        return None, [f"Plate {name} ({guid}): {index_path} lists no images, so it is skipped"]

    # channel names in ChannelID order (the ch number in the file names), not the kw.txt's CHANNEL order (the order
    # they were chosen in Harmony). A repeated name gets its ChannelID added, so the channels can be told apart
    channel_ids = sorted({key[3] for key in images})
    names = [channels.get(ch, {}).get('ChannelName', f"Channel {ch}") for ch in channel_ids]
    names = [n if names.count(n) == 1 else f"{n} (ch{ch})" for n, ch in zip(names, channel_ids)]
    field_sets = {}
    for key in images:
        field_sets.setdefault(key[0], set()).add(key[1])
    field_ids = {well: sorted(fields) for well, fields in field_sets.items()}

    # voxel size: x and y are the image's pixel size from the index (the measurement xml's PixelSizeX is the camera's
    # pixel, not the image's); z is the plane spacing, from the PositionZ of one stack's planes
    first = channels.get(channel_ids[0], {})
    voxel_size = [first.get('ImageResolutionX'), first.get('ImageResolutionY'), None]
    if z_positions:
        ref = next(iter(z_positions))
        stack = {key[2]: z for key, z in z_positions.items()
                 if (key[0], key[1], key[3], key[4]) == (ref[0], ref[1], ref[3], ref[4])}
        if len(stack) > 1:
            voxel_size[2] = round(abs(stack[max(stack)] - stack[min(stack)]) / (max(stack) - min(stack)), 6)
    rows, columns = _plate_size(field_ids, details.get('PlateRows'), details.get('PlateColumns'))
    archive = _archive_of(measurement)
    plate = Plate(guid=guid, name=name, images_dir=images_dir, images=images, time_offsets=time_offsets,
                  channel_ids=channel_ids, channel_names=names, wells=sorted(field_ids), field_ids=field_ids,
                  plane_ids=sorted({key[2] for key in images}), time_ids=sorted({key[4] for key in images}),
                  voxel_size=voxel_size, flatfield={}, rows=rows, columns=columns,
                  measured=details.get('MeasurementStartTime', ""), archive=archive,
                  experiment=str(keywords.get('EXPERIMENT') or "").strip() or os.path.basename(archive),
                  magnification=_magnification(keywords.get('MAGNIFICATION', first.get('ObjectiveMagnification'))),
                  data_size=_whole(keywords.get('__IMAGEFILESIZE')), flatfield_texts=texts)
    warnings = []
    if voxel_size[0] is None:
        warnings.append(f"Plate {name}: no pixel size in the index, so none is written")
    if len(plate.time_ids) > 1 and not time_offsets:
        warnings.append(f"Plate {name}: no MeasurementTimeOffset in the index, so no time intervals are written")
    warnings += _cross_check(keywords, plate)
    with _cache_lock:
        _cache[measurement] = (signature, plate, list(warnings))
    return plate, warnings

def _read_kw(measurement, guid):  # measurement folder -> (its kw.txt keywords, its path, warning)
    """
    keywords None if the folder isn't a measurement (no kw.txt, or not OBJECTTYPE MEASUREMENT; no warning) or its
    kw.txt can't be read (a warning). The kw.txt is named after the GUID without its last section; any .kw.txt is
    taken if the folder was renamed.
    """
    kw_files = sorted(name for name in os.listdir(measurement) if name.endswith(".kw.txt"))
    if not kw_files:
        return None, None, None
    kw_file = "-".join(guid.split("-")[:-1]) + ".kw.txt"
    if kw_file not in kw_files:
        kw_file = kw_files[0]
    path = os.path.join(measurement, kw_file)
    try:  # a Version line comes before the JSON, and Timestamp / Checksum lines after it: only the {...} is read
        text = Path(path).read_text(encoding="utf-8-sig")
        keywords = json.loads(text[text.find("{"):text.rfind("}") + 1])
    except (OSError, ValueError):  # (ValueError: not JSON, or not text at all)
        return None, path, f"{kw_file} in {guid} couldn't be read, so this measurement is skipped"
    if not (isinstance(keywords, dict) and keywords.get("OBJECTTYPE") == "MEASUREMENT"):
        return None, path, None
    return keywords, path, None

def _find_index(images_dir):  # images folder -> path of its index.xml (or index.idx.xml); None if none
    """
    The usual names are tried first, so the folder (which may hold every plane: 100,000+ files) is only listed for
    another case, e.g. INDEX.XML.
    """
    if not os.path.isdir(images_dir):
        return None
    for name in INDEX_NAMES:
        if os.path.isfile(os.path.join(images_dir, name)):
            return os.path.join(images_dir, name)
    with os.scandir(images_dir) as entries:
        for entry in entries:
            if entry.name.lower() in ("index.xml", "index.idx.xml"):
                return entry.path
    return None

def _tag(element):  # an xml element's tag without its namespace
    return element.tag.split('}', 1)[-1]

def _read_index(index_path):  # images/index.xml -> (planes, channels, z positions, time offsets, details, texts)
    """
    Returns, keyed by (well, FieldID, PlaneID, ChannelID, TimepointID):
        planes         the plane's file path: images folder + its URL (None if its URL is empty)
        z positions    its PositionZ in µm
        time offsets   its MeasurementTimeOffset: seconds since the measurement started
    and channels: ChannelID -> {'ChannelName': name, 'ImageResolutionX': µm, 'ImageResolutionY': µm,
    'ObjectiveMagnification': text}, each the first value found (where the index has it); details: the text of each
    element of <Plate> (Name, PlateID, MeasurementID, PlateRows, PlateColumns, MeasurementStartTime, ...);
    texts: ChannelID -> the FlatfieldProfile text of its <Entry> (if any). The file is read as a stream of end events:
    each <Image> (and <Well>) is emptied once read, so memory stays small. TimepointID is 0 if the index has none.
    Raises KeyError, ValueError or TypeError for an <Image> without the IDs, ET.ParseError for bad xml.
    """
    images_dir = os.path.dirname(index_path)
    images, channels, z_positions, time_offsets, details, texts = {}, {}, {}, {}, {}, {}
    for _, element in ET.iterparse(index_path, events=("end",)):
        if not element.tag.endswith(("Image", "Entry", "Plate", "Well")):  # quick test before the full one
            continue
        tag = _tag(element)
        if tag == 'Plate':  # the plate's own details, in <Plates>
            details.update({_tag(child): (child.text or "").strip() for child in element})
            continue
        if tag == 'Well':  # <Well> lists its <Image id="..."/>: not needed
            element.clear()
            continue
        if tag == 'Image':
            children = {_tag(child): child for child in element}
            if 'URL' not in children:  # an <Image id="..."/> reference inside <Wells>
                continue
            well = well_id(int(children['Row'].text), int(children['Col'].text))
            channel = int(children['ChannelID'].text)
            timepoint = int(children['TimepointID'].text) if 'TimepointID' in children else 0
            key = (well, int(children['FieldID'].text), int(children['PlaneID'].text), channel, timepoint)
            url = (children['URL'].text or "").strip()
            images[key] = os.path.join(images_dir, *URL_SEPARATOR.split(url)) if url else None
            if 'PositionZ' in children and children['PositionZ'].text:
                z_positions[key] = _to_um(children['PositionZ'])
            if 'MeasurementTimeOffset' in children and children['MeasurementTimeOffset'].text:
                time_offsets[key] = _to_seconds(children['MeasurementTimeOffset'])
        elif tag == 'Entry' and 'ChannelID' in element.attrib:  # newer versions: per channel, once, in <Maps>
            children = {_tag(child): child for child in element}
            channel = int(element.attrib['ChannelID'])
            if 'FlatfieldProfile' in children and children['FlatfieldProfile'].text:
                texts.setdefault(channel, children['FlatfieldProfile'].text)
        else:
            continue
        info = channels.setdefault(channel, {})
        for name in ('ChannelName', 'ImageResolutionX', 'ImageResolutionY', 'ObjectiveMagnification'):
            if name in children and name not in info and children[name].text:
                info[name] = _to_um(children[name]) if name.startswith('Image') else children[name].text.strip()
        if tag == 'Image':
            element.clear()  # read: its children are no longer needed
    return images, channels, z_positions, time_offsets, details, texts

class DamagedIndex(str):  # a warning about an index.xml with data after its end, which repair_index can cut off
    """
    The text is the warning (a str, so it goes wherever a warning does); path is the index.xml, end the bytes up to
    and including its end (the root element's end tag), extra the bytes after it; name and guid are the plate's.
    """
    def __new__(cls, text, path, end, extra, name, guid):  # the warning's text, with the rest as its attributes
        warning = super().__new__(cls, text)
        warning.path, warning.end, warning.extra, warning.name, warning.guid = path, end, extra, name, guid
        return warning

def _document_end(index_path):  # an xml that can't be read -> bytes up to its root's end, if only what follows is bad
    """
    The file is read as a stream until its root element ends: if the xml is well formed up to there and something
    other than white space follows (e.g. the last bytes of the longer file it was written over, or zeros), returns the
    number of bytes up to and including the root's end tag. None if the xml is bad within the document or is cut short
    (neither can be repaired), or if the file can't be read.
    """
    parser = expat.ParserCreate()
    depth, end_tag = 0, None  # elements open; where the root's end tag starts

    def start(name, attributes):  # an element opens: one level deeper
        nonlocal depth
        depth += 1

    def end(name):  # an element closes: one level up; at the root's end, where its end tag starts is kept
        nonlocal depth, end_tag
        depth -= 1
        if depth == 0 and end_tag is None:
            end_tag = parser.CurrentByteIndex

    parser.StartElementHandler, parser.EndElementHandler = start, end
    try:
        with open(index_path, "rb") as file:
            try:
                while end_tag is None and (chunk := file.read(CHUNK)):
                    parser.Parse(chunk, False)
            except expat.ExpatError:  # bad xml: after the root's end (then end_tag is set), or within it
                pass
            if end_tag is None:
                return None
            file.seek(end_tag)
            close = file.read(1024).find(b">")
            if close < 0:
                return None
            end = end_tag + close + 1
            file.seek(end)
            while chunk := file.read(CHUNK):
                if chunk.strip():  # (zeros aren't white space)
                    return end
    except OSError:
        return None
    return None  # only white space after the end: not this damage

def _plate_size(field_ids, rows, columns):  # (rows, columns) of a plate: the index's, else a standard plate's
    """
    rows, columns: PlateRows and PlateColumns as the index gives them (None if it doesn't). They are used if they are
    whole numbers holding every well imaged; else the smallest standard plate that does, else the wells' own extent.
    """
    last_row = max(well_position(well)[0] for well in field_ids)
    last_column = max(well_position(well)[1] for well in field_ids)
    rows, columns = _whole(rows), _whole(columns)
    if rows and columns and rows >= last_row and columns >= last_column:
        return rows, columns
    return next(((r, c) for r, c in STANDARD_PLATES if r >= last_row and c >= last_column), (last_row, last_column))

def _to_um(element):  # a length element -> µm, from its Unit (metres, as Harmony writes, if it has none or isn't known)
    factors = {"m": 1e6, "mm": 1e3, "um": 1.0, "µm": 1.0, "nm": 1e-3}
    return float(element.text) * factors.get(element.attrib.get("Unit", "m"), 1e6)

def _to_seconds(element):  # a time element -> seconds, from its Unit (seconds if it has none or isn't known)
    factors = {"s": 1.0, "ms": 1e-3, "min": 60.0, "h": 3600.0}
    return float(element.text) * factors.get(element.attrib.get("Unit", "s"), 1.0)

def _whole(value):  # a count (from the kw.txt or the index) as a whole number; None if it isn't one
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def _archive_of(measurement):  # a measurement folder -> its archive: the folder holding its hs, else the one it is in
    hs = os.path.dirname(os.path.normpath(measurement))
    return os.path.dirname(hs) if os.path.basename(hs).lower() == "hs" else hs

def _magnification(value):  # MAGNIFICATION or ObjectiveMagnification -> '63' (a whole number without '.0'); '' if none
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value or "").strip()
    return str(int(number)) if number.is_integer() else str(number)

def _cross_check(keywords, plate):  # warnings where the index and the kw.txt don't match
    """
    Compares the index's wells, fields per well, planes, timepoints, channels and files with the kw.txt's counts
    (MEASWELLS, FIELDS, PLANES, TIMEPOINTS, CHANNEL, __NROFIMAGEFILES); then finds wells with fewer fields than the
    others, and planes the index doesn't list (blank planes). keywords: the kw.txt as read ({} for 5.3: only the
    index's own checks). Whether the files are on disk is only checked when they are read.
    """
    name, images, warnings = plate.name, plate.images, []
    n_channels = len(keywords['CHANNEL']) if isinstance(keywords.get('CHANNEL'), list) else 1
    most_fields = max(len(fields) for fields in plate.field_ids.values())
    comparisons = [("wells", len(plate.wells), _whole(keywords.get('MEASWELLS'))),
                   ("fields per well", most_fields, _whole(keywords.get('FIELDS'))),
                   ("planes", len(plate.plane_ids), _whole(keywords.get('PLANES'))),
                   ("timepoints", len(plate.time_ids), _whole(keywords.get('TIMEPOINTS'))),
                   ("channels", len(plate.channel_ids), n_channels if 'CHANNEL' in keywords else None),
                   ("image files", len(images), _whole(keywords.get('__NROFIMAGEFILES')))]
    for label, in_index, in_kw in comparisons:
        if in_kw is not None and in_index != in_kw:
            warnings.append(f"Plate {name}: the index lists {in_index} {label} but the kw.txt says {in_kw}")
    short = [well for well, fields in plate.field_ids.items() if len(fields) < most_fields]
    if short:
        warnings.append(f"Plate {name}: {len(short)} wells have fewer than {most_fields} fields ("
                        + ", ".join(short[:5]) + ("..." if len(short) > 5 else "") + ")")
    expected = (sum(len(fields) for fields in plate.field_ids.values()) * len(plate.plane_ids)
                * len(plate.channel_ids) * len(plate.time_ids))
    not_indexed = expected - len(images) + sum(path is None for path in images.values())
    if not_indexed > 0:
        warnings.append(f"Plate {name}: {not_indexed} planes are not listed in the index (or have no file name), so "
                        f"they are blank")
    return warnings

def _flatfield_profiles(measurement, plate):  # -> (a copy of the Plate with its flatfield profiles, warnings)
    name, profiles, warnings = plate.name, {}, []
    try:
        texts = _flatfield_texts(measurement, plate)
    except ET.ParseError:
        texts = {}
        warnings.append(f"Plate {name}: its flatfield xml couldn't be read")
    for ch, text in texts.items():
        profile = _parse_flatfield_profile(text)
        if profile is None:
            warnings.append(f"Plate {name}: the flatfield profile of channel {ch} couldn't be read, so that channel "
                            f"is not corrected")
        else:
            profiles[ch] = profile
    if not profiles:
        warnings.append(f"Plate {name}: no flatfield profiles found, so its images are not corrected")
    return replace(plate, flatfield=profiles), warnings

def _flatfield_texts(measurement, plate):  # {ChannelID: profile text}: FLATFIELD_NAMES folder's, else the index's
    texts = {}
    for folder in FLATFIELD_NAMES:
        ff_dir = os.path.join(measurement, folder)
        if os.path.isdir(ff_dir):
            for name in sorted(os.listdir(ff_dir)):
                if name.lower().endswith(".xml"):
                    texts.update(_extract_flatfield_profiles(os.path.join(ff_dir, name)))
    return texts or dict(plate.flatfield_texts or {})

def _extract_flatfield_profiles(xml_path):  # {ChannelID: text} of an xml's <Entry ChannelID><FlatfieldProfile>
    # keyed by ChannelID: the entries are not always in ChannelID order
    profiles = {}
    for entry in ET.parse(xml_path).getroot().iter():
        if _tag(entry) == 'Entry' and 'ChannelID' in entry.attrib:
            for child in entry:
                if _tag(child) == 'FlatfieldProfile' and child.text:
                    profiles[int(entry.attrib['ChannelID'])] = child.text
    return profiles

def _parse_flatfield_profile(text):  # a flatfield profile's text -> dict; None if it can't be read
    try:
        profile, _ = _parse_profile_text(text)
    except (ValueError, IndexError):
        return None
    return profile if isinstance(profile, dict) else None

def _parse_profile_text(text, pos=0):  # Harmony's profile text from pos -> (value, position after it)
    """
    Harmony writes flatfield profiles as nested {Key: value, ...} mappings with unquoted keys and values, e.g.
        {Background: {Character: NonFlat, Mean: 551.87, Profile: {Coefficients: [[1.26], [-0.02, -0.08]],
         Dims: [1080, 1080], Origin: [539.5, 539.5], Scale: [0.00093, 0.00093], Type: Polynomial}, ...},
         Channel: 3, ChannelName: 488 long, Foreground: {...}, Version: Acapella:2013}
    {...} becomes a dict, [...] a list, a value a float where it reads as one, else a string. Raises ValueError for an
    unexpected character, IndexError for text that ends early.
    """
    while text[pos].isspace():
        pos += 1
    if text[pos] in "{[":
        closing = "}" if text[pos] == "{" else "]"
        result = {} if closing == "}" else []
        pos += 1
        while True:
            while text[pos].isspace():
                pos += 1
            if text[pos] == closing:
                return result, pos + 1
            if closing == "}":
                colon = text.index(":", pos)
                key = text[pos:colon].strip()
                value, pos = _parse_profile_text(text, colon + 1)
                result[key] = value
            else:
                value, pos = _parse_profile_text(text, pos)
                result.append(value)
            while text[pos].isspace():
                pos += 1
            if text[pos] == ",":
                pos += 1
            elif text[pos] != closing:
                raise ValueError(f"unexpected character in flatfield profile at position {pos}")
    end = pos
    while end < len(text) and text[end] not in ",}]":
        end += 1
    value = text[pos:end].strip()
    try:
        return float(value), end
    except ValueError:
        return value, end

def archive_root(folder):  # folder chosen -> the folder compiled files and Batch analyse's tables go in by default
    """
    The archive folder where the folder chosen is an hs folder or a measurement folder (_archive_of: for a measurement
    folder outside an hs folder, the folder it is in); else the folder chosen itself (an archive folder, or a folder
    with archives below it). Nothing below it is searched.
    """
    folder = os.path.normpath(folder)
    if os.path.isdir(os.path.join(folder, "hs")):
        return folder
    if os.path.basename(folder).lower() == "hs":
        return os.path.dirname(folder)
    if _measurement_format(folder):
        return _archive_of(folder)
    return folder

def looks_like_archive(folder):  # whether a folder is, or leads to, an archive: Batch analyse's hint (no search)
    """
    True if the folder is an archive, hs or measurement folder, or leads to one down a chain of folders each its
    parent's only subfolder (hidden folders don't count), up to ARCHIVE_DEPTH below it. It stops at a folder with no
    subfolder or several, so it is quick enough for Batch analyse to ask on the main thread; ticking Harmony archive
    searches every subfolder (find_archives), in the reading thread. False if a folder can't be listed.
    """
    folder = os.path.normpath(folder)
    if os.path.basename(folder).lower() == "hs":
        return True
    try:
        for _ in range(ARCHIVE_DEPTH + 1):  # the folder itself, then up to ARCHIVE_DEPTH below it
            if os.path.isdir(os.path.join(folder, "hs")) or _measurement_format(folder):
                return True
            with os.scandir(folder) as entries:
                subfolders = [entry.path for entry in entries if entry.is_dir() and not entry.name.startswith(".")]
            if len(subfolders) != 1:
                return False
            folder = subfolders[0]
    except OSError:
        return False
    return False

def repair_index(damaged):  # DamagedIndex -> path the original is kept at; the index.xml cut at its end, checked
    """
    The first damaged.end bytes are written to a temporary file beside it, which must read as an index with images
    (_read_index); then the original is renamed <name>.damaged (.damaged.2, ... if taken), and the temporary file takes
    its name. Raises ValueError if the file's size has changed since it was checked or the cut file can't be read,
    OSError if a file can't be written or renamed; either way the index.xml is left as it was.
    """
    path, part = damaged.path, damaged.path + TEMPORARY
    if os.path.getsize(path) != damaged.end + damaged.extra:
        raise ValueError("it has changed since it was checked")
    try:
        with open(path, "rb") as source, open(part, "wb") as target:
            left = damaged.end
            while left > 0:
                chunk = source.read(min(left, CHUNK))
                if not chunk:
                    raise ValueError("it has changed since it was checked")
                target.write(chunk)
                left -= len(chunk)
        try:
            images = _read_index(part)[0]
        except (ET.ParseError, KeyError, ValueError, TypeError) as error:
            raise ValueError(f"cut at its end it still can't be read ({type(error).__name__}: {error})") from None
        if not images:
            raise ValueError("cut at its end it lists no images")
        backup, n = path + DAMAGED, 1
        while os.path.exists(backup):
            n += 1
            backup = f"{path}{DAMAGED}.{n}"
        os.replace(path, backup)
    except BaseException:
        remove_quietly(part)
        raise
    try:
        os.replace(part, path)
    except OSError:
        os.replace(backup, path)  # the original back
        remove_quietly(part)
        raise
    return backup

def remove_quietly(path):  # deletes a file if it is there and can be deleted (an error that led here isn't hidden)
    try:
        os.remove(path)
    except OSError:
        pass

def _no_measurements(folder, warnings=()):  # message: no usable measurement in folder; the reasons, if warnings
    reasons = f" Measurements found but not used: {'; '.join(warnings)}." if warnings else ""
    return HARMONY_4_NOTE.format(folder=folder, depth=ARCHIVE_DEPTH) + reasons


########################################################################################################################
###                                                                                                                  ###
###   2. LAYOUT                                                                                                      ###
###                                                                                                                  ###
########################################################################################################################
# A layout names an archive's plates and wells and says which wells are left out (excluded). It is made in the layout
# window (group 5) and kept as a .csv file, which can also be edited by hand (e.g. in Excel, saved as CSV). Each plate
# can be renamed (several plates may share a name); each well's name has NAME_PARTS parts, joined with _ (empty parts
# left out), so that one part can be set for a column and another for a row. A well whose parts are all empty takes
# its Harmony name, e.g. 'r01c01'. Channels are not part of a layout: they are always the archive's (see the header).
# The file holds a block per plate, with a blank row between blocks:
#   Plate,<plate name>,Measurement,<GUID>      the plate's name (edit it to rename the plate); its GUID matches the
#                                              block to its measurement when the file is read
#   ,1,2,3,...                                 the column numbers
#   A,r01c01,r01c02,...                        a row per plate row (A, B, ...): each imaged well's name; an empty cell
#   B,...                                      for a well not imaged, or excluded
# Whatever a well's cell holds is its name (read back into parts at its underscores; anything past the last part's
# underscore stays in the last part; its Harmony name gives no parts, as for a well never named), and an imaged well
# with an empty cell is excluded (a row cut short, as Excel may save it, has empty cells at its end). A block whose
# GUID isn't in the archive is skipped, an imaged well whose row or column is missing from its block keeps its Harmony
# name, and a plate with no block keeps every well: each is a warning. A file with no plate of the archive is refused
# (LayoutError). Characters that can't be in a file name (\ / : * ? " < > |) become _ (clean_name): in the window as a
# name is set, in a well's name as a file is read, and in a plate's name from a file as its images are named.
#
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   default_layout(plates)              => Layout: Harmony's plate names, every well, Harmony's well names
#                                          called by groups 2, 3 and 6
#   well_name(layout, GUID, well)       => the well's name: its parts joined with _, else its Harmony name
#                                          called by groups 2, 3 and 5
#   clean_name(text)                    => text with characters files can't have replaced
#                                          called by groups 2, 3 and 5
#   write_layout(path, layout, plates)  => the layout .csv
#                                          called by the layout window's Save (group 5)
#     |- row_label                         1 -> 'A', 27 -> 'AA'
#   read_layout(path, plates)           => Layout, warnings (LayoutError: unreadable, or no plate of the archive)
#                                          called by Load (_load_layout_file, group 5) and _layout_or_default
#     |- _row_number                       'A' -> 1, 'AA' -> 27 (None if not a row label)
#     |- split_name                        a name -> its NAME_PARTS parts
#   _layout_or_default(path, plates)    => read_layout's Layout and warnings, or default_layout's with no file (None)
#                                          called at each Compile! / Run! (the file read again: it may have changed)

NAME_PARTS = 4  # parts of a well's name, joined with _
LAYOUT_FILTER = "Layout (*.csv)"  # the layout file dialogs' file type
NO_LAYOUT = "none (every well, Harmony's names)"  # the run log's and compile log's layout line with no layout file
UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')  # characters a file name can't hold (on Windows)

class LayoutError(Exception):  # a layout file that can't be used with the archive; the message is for the user
    pass

@dataclass
class Layout:  # names and exclusions of an archive's wells
    plate_names: dict    # GUID -> plate name (Harmony's PLATENAME unless renamed)
    parts: dict          # (GUID, well) -> its NAME_PARTS name parts (all '': the well's Harmony name)
    excluded: set        # (GUID, well) of the wells left out

    def copy(self):  # an independent copy (the window edits its own)
        return Layout(dict(self.plate_names), {key: list(parts) for key, parts in self.parts.items()},
                      set(self.excluded))

def default_layout(plates):  # [Plate] -> Layout: Harmony's names, every well
    return Layout({plate.guid: plate.name for plate in plates},
                  {(plate.guid, well): [""] * NAME_PARTS for plate in plates for well in plate.wells}, set())

def well_name(layout, guid, well):  # a well's name: its parts joined with _ (empty ones left out), else Harmony's
    return "_".join(part for part in layout.parts.get((guid, well), ()) if part) or well

def clean_name(text):  # text with characters a file name can't hold replaced by _, and outer spaces removed
    return UNSAFE.sub("_", text).strip()

def split_name(name):  # a name -> its NAME_PARTS parts, split at its underscores (the rest kept in the last part)
    parts = clean_name(name).split("_", NAME_PARTS - 1)
    return parts + [""] * (NAME_PARTS - len(parts))

def row_label(row):  # 1 -> 'A', 26 -> 'Z', 27 -> 'AA' (rows of a 1536-well plate go past Z)
    label = ""
    while row > 0:
        row, letter = divmod(row - 1, 26)
        label = chr(ord("A") + letter) + label
    return label

def _row_number(label):  # 'A' -> 1, 'AA' -> 27; None if label isn't letters
    label = label.strip().upper()
    if not label.isalpha() or not label.isascii():
        return None
    number = 0
    for letter in label:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number

def write_layout(path, layout, plates):  # writes the layout as a .csv: a block per plate (see this group's description)
    with open(path, "w", newline="", encoding="utf-8-sig") as file:  # utf-8-sig: Excel reads µ, accents, ... right
        writer = csv.writer(file)
        for i, plate in enumerate(plates):
            if i:
                writer.writerow([])
            writer.writerow(["Plate", layout.plate_names.get(plate.guid, plate.name), "Measurement", plate.guid])
            writer.writerow([""] + [str(column) for column in range(1, plate.columns + 1)])
            for row in range(1, plate.rows + 1):
                cells = []
                for column in range(1, plate.columns + 1):
                    well = well_id(row, column)
                    imaged = well in plate.field_ids and (plate.guid, well) not in layout.excluded
                    cells.append(well_name(layout, plate.guid, well) if imaged else "")
                writer.writerow([row_label(row)] + cells)

def read_layout(path, plates):  # layout .csv -> (Layout, warnings); LayoutError if it can't be used
    """
    Starts from default_layout, and takes each block whose GUID is a plate of the archive: its plate name (empty:
    Harmony's), and each imaged well's cell (text: its name, split into parts; empty, or past the end of its row:
    excluded). Text in a well not imaged is ignored. Returns warnings for blocks of other measurements, imaged wells
    whose row or column the block hasn't, text in wells not imaged, and plates with no block. Raises LayoutError for a
    file that can't be read, has no 'Plate' rows, or has no plate of the archive.
    """
    by_guid = {plate.guid: plate for plate in plates}
    layout, warnings = default_layout(plates), []
    try:
        with open(path, newline="", encoding="utf-8-sig") as file:  # utf-8-sig: drops the mark Excel adds
            rows = [[cell.strip() for cell in row] for row in csv.reader(file)]
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise LayoutError(f"'{os.path.basename(path)}' couldn't be read: {error}")
    starts = [i for i, row in enumerate(rows) if row and row[0].lower() == "plate"]
    if not starts:
        raise LayoutError(f"'{os.path.basename(path)}' isn't a layout: it has no 'Plate' rows")
    found = set()
    for n, start in enumerate(starts):
        title = rows[start] + [""] * 4
        guid, plate = title[3], by_guid.get(title[3])
        if plate is None:
            warnings.append(f"layout: plate '{title[1]}' ({guid or 'no GUID'}) isn't in this archive, so it is skipped")
            continue
        found.add(guid)
        layout.plate_names[guid] = title[1] or plate.name
        block = rows[start + 1:starts[n + 1] if n + 1 < len(starts) else len(rows)]
        header = next((row for row in block if any(row)), [])
        columns = {j: int(cell) for j, cell in enumerate(header) if j and cell.isdigit()}
        seen, stray = set(), 0
        for row in block:
            number = _row_number(row[0]) if row else None
            if number is None:
                continue
            for j, column in columns.items():
                text = row[j] if j < len(row) else ""
                well = well_id(number, column)
                if well not in plate.field_ids:
                    stray += bool(text)
                    continue
                seen.add(well)
                if not text:
                    layout.excluded.add((guid, well))
                elif clean_name(text) != well:  # (its Harmony name, as written for a well with no parts set: no parts)
                    layout.parts[(guid, well)] = split_name(text)
        if stray:
            warnings.append(f"layout: plate {layout.plate_names[guid]} has text in {stray} wells that weren't imaged, "
                            f"so it is ignored")
        missing = len(set(plate.wells) - seen)
        if missing:
            warnings.append(f"layout: plate {layout.plate_names[guid]} has no row or column for {missing} imaged "
                            f"wells, so they keep their Harmony names")
    if not found:
        raise LayoutError(f"'{os.path.basename(path)}' has no plate of this archive (no GUID matches)")
    for plate in plates:
        if plate.guid not in found:
            warnings.append(f"layout: plate {plate.name} ({plate.guid}) has no block, so every well is used with its "
                            f"Harmony name")
    return layout, warnings

def _layout_or_default(path, plates):  # -> (Layout, warnings): the layout file's (read_layout), or with no file
    return read_layout(path, plates) if path else (default_layout(plates), [])  # every well, Harmony's names


########################################################################################################################
###                                                                                                                  ###
###   3. FIELDS                                                                                                      ###
###                                                                                                                  ###
########################################################################################################################
# A field is one image for Immersa: its planes, as [timepoint][channel][plane] file paths, make a (channel, z, y, x)
# stack for each timepoint, with the channels in ChannelID order. A plane the index doesn't list is None, and read as a
# blank plane. Each field of a well not excluded is named as its file is when compiled:
#   <well name>_<plate name>_<n>.tiff
# where n is 1, 2, ... over the fields of all the wells with that well name and plate name, in plate order (archive,
# then GUID), then well order (r01c01, r01c02, ...). The Batch analyse sample is the name without _<n> (see
# immersa_pipeline_tools.py), so each well (or each group of wells named the same) is a sample, and each of its fields
# an image of it. With split_timepoints, a field of a plate with more than one timepoint becomes one entry per
# timepoint, named <well name>_<plate name>_t<k>_<n>.tiff (k = 1, 2, ... in timepoint order), so each timepoint is a
# sample of its own.
#
# The layout window's View image lists the fields of the selected wells by well and number, 'A1_1', 'A1_2', ... (the
# number counting the well's own fields), short whatever the names; a field viewed is named as above (without _t<k>
# and .tiff: it is viewed with every timepoint), or for an excluded well '<well name>_<plate name> field <k>'.
#
# FLOW (in call order; called by the panel at Compile! / Run!)
#   catalogue(plates, layout, flatfield, split_timepoints)
#     1. _numbered_fields(plates, layout)       => each field of each well not excluded, with its names and n
#          |- _plate_name                          each plate's name in image names (viewable_fields' too)
#     2. for each, (split_timepoints) each timepoint:
#        _field(plate, well, field, timepoints, name, profiles) => Field: planes and time offsets looked up by
#                                                  (well, field, plane, channel, timepoint)
#   => [Field], in plate, well, field and timepoint order
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   viewable_fields(plates, layout, plate, wells)    => [(label, image name, tooltip, excluded, well, field)] of the
#                                                       wells' fields
#                                                       called by the layout window's View image (group 5)
#     |- _numbered_fields                               the names of the fields of wells not excluded
#   field_image(plate, well, field, name)            => one Field with every timepoint and its profiles, for viewing
#                                                       called by the layout window's Add (group 5)
#     |- _field
#   images_in(plate, well, split_timepoints)         => the number of images a well gives
#                                                       called by layout_summary and layout_totals
#   layout_summary(plates, layout, split_timepoints) => [(plate name, well name, wells, images)], in catalogue order
#                                                       called by the summary window (group 5)
#   layout_totals(plates, layout, split_timepoints)  => plates, wells and images used; wells excluded
#                                                       called by the layout and summary windows (group 5) and
#                                                       ArchiveChoice.totals (group 6)

@dataclass
class Field:  # one field of one well, as one image: what is needed to read or write it
    name: str             # its file name, e.g. 'r01c01_Plate 1_3.tiff' (see this group's description)
    planes: list          # plane file paths as [timepoint][channel][plane]; None where the index lists none
    offsets: list         # seconds since the measurement started, as planes; None where unknown
    channel_names: list   # in ChannelID order
    voxel_size: list      # [x, y, z] in µm; None where unknown
    profiles: list        # flatfield profile of each channel, in ChannelID order (None: not corrected); empty with
                          # flatfield off
    images_dir: str = ""  # its plate's images folder: where a plane not found at its URL's path is looked for

def catalogue(plates, layout=None, flatfield=False, split_timepoints=False):  # wells used -> [Field] of their fields
    """
    layout: the names and wells left out (None: default_layout). flatfield: give each Field its channels' profiles (a
    channel with none is not corrected). split_timepoints: one Field per timepoint where a plate has more than one, for
    Batch analyse; else one Field per field with every timepoint.
    """
    layout = layout or default_layout(plates)
    fields = []
    for plate, well, field_id, name, plate_name, n in _numbered_fields(plates, layout):
        profiles = [plate.flatfield.get(ch) for ch in plate.channel_ids] if flatfield else []
        split = split_timepoints and len(plate.time_ids) > 1
        timepoints = [[t] for t in plate.time_ids] if split else [plate.time_ids]
        for k, times in enumerate(timepoints, 1):
            time_part = f"_t{k}" if split else ""
            fields.append(_field(plate, well, field_id, times, f"{name}_{plate_name}{time_part}_{n}.tiff", profiles))
    return fields

def _plate_name(layout, plate):  # a plate's name in its images' names: the layout's (clean_name), else its GUID
    return clean_name(layout.plate_names.get(plate.guid, plate.name)) or plate.guid

def _numbered_fields(plates, layout):  # each field of each well not excluded -> (plate, well, FieldID, names, n)
    """
    Yields (plate, well, FieldID, well name, plate name, n) in plate, well and field order, n counting the fields of
    every well with that well name and plate name so far (catalogue's numbering).
    """
    counts = {}  # (plate name, well name) -> fields named so far
    for plate in plates:
        plate_name = _plate_name(layout, plate)
        for well in plate.wells:
            if (plate.guid, well) in layout.excluded:
                continue
            name = well_name(layout, plate.guid, well)
            for field_id in plate.field_ids[well]:
                n = counts[(plate_name, name)] = counts.get((plate_name, name), 0) + 1
                yield plate, well, field_id, name, plate_name, n

def _field(plate, well, field_id, times, name, profiles):  # one field at these TimepointIDs -> Field
    planes = [[[plate.images.get((well, field_id, plane, ch, t)) for plane in plate.plane_ids]
               for ch in plate.channel_ids] for t in times]
    offsets = [[[plate.time_offsets.get((well, field_id, plane, ch, t)) for plane in plate.plane_ids]
                for ch in plate.channel_ids] for t in times]
    return Field(name, planes, offsets, list(plate.channel_names), plate.voxel_size, profiles, plate.images_dir)

def viewable_fields(plates, layout, plate, wells):  # View image's list -> [(label, name, tip, excluded, well, field)]
    """
    The fields of these wells of one plate, in well and field order: the label shown ('A1_2': the well's second
    field), the image name a viewed field gets (its file name without .tiff, or for an excluded well '<well name>_
    <plate name> field <k>'), its tooltip (the name, ' (excluded)' for an excluded well's, and the number of
    timepoints of a plate with more than one), whether its well is excluded, the well and its FieldID.
    """
    wells = set(wells)
    named = {(well, field_id): f"{name}_{plate_name}_{n}"
             for p, well, field_id, name, plate_name, n in _numbered_fields(plates, layout)
             if p is plate and well in wells}
    plate_name = _plate_name(layout, plate)
    times = f", {len(plate.time_ids)} timepoints" if len(plate.time_ids) > 1 else ""
    entries = []
    for well in plate.wells:
        if well not in wells:
            continue
        row, column = well_position(well)
        for k, field_id in enumerate(plate.field_ids[well], 1):
            label = f"{row_label(row)}{column}_{k}"
            name = named.get((well, field_id))
            if name is None:  # an excluded well: not named by catalogue
                name = f"{well_name(layout, plate.guid, well)}_{plate_name} field {k}"
                entries.append((label, name, f"{name} (excluded){times}", True, well, field_id))
            else:
                entries.append((label, name, name + times, False, well, field_id))
    return entries

def field_image(plate, well, field_id, name):  # one field with every timepoint -> Field, for viewing (flatfield on)
    return _field(plate, well, field_id, plate.time_ids, name, [plate.flatfield.get(ch) for ch in plate.channel_ids])

def images_in(plate, well, split_timepoints=False):  # the number of images (files, or Batch analyse images) of a well
    times = len(plate.time_ids) if split_timepoints and len(plate.time_ids) > 1 else 1
    return len(plate.field_ids.get(well, ())) * times

def layout_summary(plates, layout, split_timepoints=False):  # [(plate name, well name, wells, images)] used
    """
    One entry per plate name and well name, in catalogue order: wells of plates sharing a name, or sharing a well name
    within them, are counted together, as their fields are named (and analysed) together.
    """
    rows = {}
    for plate in plates:
        plate_name = _plate_name(layout, plate)
        for well in plate.wells:
            if (plate.guid, well) not in layout.excluded:
                entry = rows.setdefault((plate_name, well_name(layout, plate.guid, well)), [0, 0])
                entry[0] += 1
                entry[1] += images_in(plate, well, split_timepoints)
    return [(plate_name, name, wells, images) for (plate_name, name), (wells, images) in rows.items()]

def layout_totals(plates, layout, split_timepoints=False):  # (plates, wells, images) used, and wells excluded
    used = [(plate, well) for plate in plates for well in plate.wells if (plate.guid, well) not in layout.excluded]
    images = sum(images_in(plate, well, split_timepoints) for plate, well in used)
    return len({plate.guid for plate, _ in used}), len(used), images, sum(len(p.wells) for p in plates) - len(used)


########################################################################################################################
###                                                                                                                  ###
###   4. READING FIELDS                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# Reads a field's planes into one array, (timepoint, channel, z, y, x), with flatfield correction if the field has
# profiles. The array is made once the first plane is read, with its size and type. Each plane is read from where its
# URL says; one that isn't there is looked for by its file name anywhere in its plate's images folder (an archive
# whose URLs leave out the well folders its planes are in): PlaneFinder lists that folder the first time a plane isn't
# found (once per run and plate, so an archive whose URLs are right is never listed). A plane the index doesn't list,
# or not found either way, is left blank (0) and reported, for the run window to log. A field none of whose planes can
# be found raises FileNotFoundError. Planes are read with tifffile, which, like numpy, lets other threads run while it
# works, so several fields can be read at once, each on its own thread; each plane is decoded on that thread alone
# (maxworkers=1), as the fields are what run in parallel.
# Flatfield correction is Harmony's: corrected = (raw - Mean * B) / F + Mean, where B and F are the background and
# foreground polynomial maps (each about 1) and Mean the background mean in counts; with a background profile only, it
# is raw - Mean * (B - 1), which has been checked against Harmony's own corrected images (the division by F has not).
# The result is rounded and clipped to 0-65535 (uint16). The maps (and Mean * B) depend only on the profile and the
# image size, so FlatfieldMaps works each out once and shares it between threads; each plane then takes one array.
#
# FLOW (in call order; called by the panels' worker threads, and the layout window's reading thread for View image)
#   read_field(field, maps, finder)
#     for each timepoint, channel and plane:
#       tifffile.imread(plane file)                    => plane (not listed: noted, left blank)
#       only if it isn't there: finder.find(images folder, file name) => its path elsewhere in the folder (none:
#                                                         noted, left blank)
#       only if the channel has a profile:
#         maps.get(profile, plane size)                => (Mean, Mean * B, F map), worked out the first time
#           |- flatfield_maps                             Mean, Mean * B and the F map
#                |- _polynomial_map                       one polynomial profile over the image
#         flatfield_correction(plane, maps)            => corrected plane
#   => (timepoint, channel, z, y, x) array, the planes not found

class FlatfieldMaps:  # each flatfield profile's maps, worked out once for each image size; shared by threads
    def __init__(self):  # no maps yet
        self._maps = {}  # (id of the profile, image shape) -> (Mean, Mean * B, F map)
        self._lock = threading.Lock()  # held while the maps are looked up or added

    def get(self, profile, shape):  # flatfield_maps of a profile over images of this shape
        # the profiles are kept by their Plate for the whole run, so id() isn't reused while this is in use
        key = (id(profile), tuple(shape))
        with self._lock:
            if key not in self._maps:
                self._maps[key] = flatfield_maps(profile, shape)
            return self._maps[key]

class PlaneFinder:  # finds a plane's file by name in its images folder; each folder listed once, shared by threads
    def __init__(self):  # no folder listed yet
        self._listings = {}  # images folder -> {file name: path} of every TIFF under it
        self._lock = threading.Lock()  # held while a folder is listed, so it is listed once

    def find(self, images_dir, name):  # the path of the TIFF called name under images_dir; None if there is none
        with self._lock:
            if images_dir not in self._listings:
                listing = {}
                for folder, _, files in os.walk(images_dir):  # one listing per well folder
                    for file in files:
                        if file.lower().endswith((".tif", ".tiff")):
                            listing.setdefault(file, os.path.join(folder, file))
                self._listings[images_dir] = listing
            return self._listings[images_dir].get(name)

def read_field(field, maps, finder=None):  # Field -> ((timepoint, channel, z, y, x) array, planes not found)
    """
    maps: a FlatfieldMaps, used if the field has profiles. finder: a PlaneFinder, to look for planes not where their
    URLs say (None: not looked for). Returns the array (the first plane's type, uint16 for Harmony's planes) and a
    message for each plane not found: 'timepoint t, channel <name>, plane z is not listed in the index' (counted from
    1), or the path of a file not on disk. Raises FileNotFoundError if no plane is found.
    """
    stack, missing = None, []
    for t, channels in enumerate(field.planes):
        for c, paths in enumerate(channels):
            for z, path in enumerate(paths):
                if path is None:
                    missing.append(f"timepoint {t + 1}, channel {field.channel_names[c]}, plane {z + 1} is not listed "
                                   f"in the index")
                    continue
                try:
                    plane = tifffile.imread(path, maxworkers=1)
                except FileNotFoundError:
                    elsewhere = finder.find(field.images_dir, os.path.basename(path)) if finder else None
                    if elsewhere is None or elsewhere == path:
                        missing.append(path)
                        continue
                    plane = tifffile.imread(elsewhere, maxworkers=1)
                if stack is None:
                    stack = np.zeros((len(field.planes), len(channels), len(paths)) + plane.shape, plane.dtype)
                if field.profiles and field.profiles[c]:
                    plane = flatfield_correction(plane, maps.get(field.profiles[c], plane.shape))
                stack[t, c, z] = plane
    if stack is None:
        raise FileNotFoundError("none of this field's planes could be found")
    return stack, missing

def flatfield_maps(profile, shape):  # a channel's profile -> (background Mean, Mean * B map, F map or None)
    """
    Mean * B is the background a plane loses: a map, or Mean itself where the profile has no B map (B = 1).
    """
    background = profile.get('Background') if isinstance(profile.get('Background'), dict) else {}
    foreground = profile.get('Foreground') if isinstance(profile.get('Foreground'), dict) else {}
    try:
        mean = float(background.get('Mean', 0.0))
    except (TypeError, ValueError):
        mean = 0.0
    b_map = _polynomial_map(background.get('Profile'), shape)
    return mean, mean * (b_map if b_map is not None else 1.0), _polynomial_map(foreground.get('Profile'), shape)

def _polynomial_map(profile, shape):  # one polynomial profile over a (y, x) image -> float64 map; None if not one
    """
    None for anything but Type: Polynomial (e.g. Type: Identity). The coefficients are triangular: row k holds the
    degree k terms, and coefficient [k][j] multiplies x^(k - j) * y^j, where x and y are the pixel coordinates less
    Origin, times Scale (so they run from about -0.5 to 0.5 across the image). The profile is defined on a Dims[0] x
    Dims[1] grid; the pixel coordinates are rescaled to it, for an image binned differently.
    """
    if not isinstance(profile, dict) or profile.get('Type') != 'Polynomial':
        return None
    height, width = shape
    dims = [float(d) for d in profile.get('Dims', [width, height])]
    origin = [float(o) for o in profile.get('Origin', [(dims[0] - 1) / 2, (dims[1] - 1) / 2])]
    scale = [float(s) for s in profile.get('Scale', [1 / dims[0], 1 / dims[1]])]
    x_scaled = ((np.arange(width) + 0.5) * dims[0] / width - 0.5 - origin[0]) * scale[0]
    y_scaled = ((np.arange(height) + 0.5) * dims[1] / height - 0.5 - origin[1]) * scale[1]
    f_map = np.zeros((height, width), dtype=np.float64)
    for k, row in enumerate(profile['Coefficients']):
        for j, coefficient in enumerate(row):
            f_map += float(coefficient) * np.outer(y_scaled ** j, x_scaled ** (k - j))
    return f_map

def flatfield_correction(image, maps):  # 2D plane -> flatfield corrected plane (uint16); maps from flatfield_maps
    # (raw - Mean * B) / F + Mean, worked out in one float64 array (no F map: F = 1, and dividing by 1 changes nothing)
    mean, background, f_map = maps
    corrected = image.astype(np.float64)
    corrected -= background
    if f_map is not None:
        corrected /= f_map
    corrected += mean
    np.rint(corrected, out=corrected)
    np.clip(corrected, 0, 65535, out=corrected)
    return corrected.astype(np.uint16)


########################################################################################################################
###                                                                                                                  ###
###   5. LAYOUT WINDOW                                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# The window that makes a layout (group 2), laid out like the pipeline window: two columns.
#   Plates (left): a header per plate, as the pipeline window's functions; a repeated name gets its measurement's start
#     (date and time, to the minute) added, and a plate whose wells are all excluded is named in red. Clicking a header
#     selects that plate; Ctrl-click adds a plate to the selection (or takes it out, the last one staying) and Shift-
#     click selects every plate from the one last clicked, both keeping the wells selected, so names and exclusions can
#     be set on several plates at once. Under them, Plate name renames every selected plate (empty: each one's Harmony
#     name; 'various' while they differ). Several plates may share a name: their wells' fields are then named, and
#     analysed, together.
#   The selected plates (right): their wells as one grid of circles (PlateGrid), the size of the largest plate's (from
#     the archive's index), rows A, B, ... and columns 1, 2, ..., with a box above each column, beside each row and in
#     the corner; a well of it stands for that well on every selected plate that imaged it. Clicking a well selects it;
#     Ctrl- or Shift-click adds it to (or takes it from) the selection; dragging selects a rectangle of wells; a column
#     or row box selects the column or row (dragging across boxes selects several), and the corner box every well. Only
#     wells imaged (on any selected plate) can be selected: the others are drawn as outlines. Selected wells are filled
#     in napari's theme colour for the current layer; excluded wells in red, or ringed in red when excluded on some of
#     the selected plates only. Hovering over a well shows its name ('various names' if the plates' differ), its fields
#     and whether it is excluded, and with several plates selected, on how many it was imaged.
#     Above the grid, under the title, two lines give the selected plates' details (plate_details), the second their
#     channels, which can be long; each is cut short with '...' where the window is too narrow.
#     Under the grid, Well name has NAME_PARTS boxes: each shows the part the selected wells share on the selected
#     plates ('various' if they differ); typing in a box and pressing Enter (or leaving it) sets that part for every
#     selected well on every selected plate that imaged it (_keys), and leaves the other parts as they are. So one part
#     can be set for a column, then another for a row. Exclude leaves those wells out (Include, when all of them are
#     already out, puts them back); with no well selected, it is Exclude all (or Include all) and does the same for
#     every imaged well of the selected plates. The counts say how many of the archive's plates, wells and images are
#     used (images: files for Harmony compile; for Batch analyse, each timepoint counts).
#   View image (top right, beside the title; only if the panel gave on_view) lists the selected wells' images, by well
#     and number with each one's name as its tooltip (viewable_fields, group 3), excluded wells' too, in red, so they
#     can be checked before being left out; one plate's only (greyed out with several selected: the labels name wells,
#     not plates). Add reads the chosen one in a thread of its own (one at a time; the button says 'Loading...'),
#     flatfield corrected as Batch analyse and Harmony compile read it, with every timepoint, and hands it, with the
#     archive's pixel size, to on_view, which immersa.py makes an image layer of. Its timer collects the read every 250
#     ms, so the thread never touches a widget, and napari keeps responding while planes come over the network.
#   Load and Save (bottom right, then Close) read and write a layout file. Either makes the file the panel's layout
#     (on_layout), as the pipeline window's Load and Save make a pipeline Batch analyse's; the panel then shows the
#     summary window (SummaryWindow): each plate name and well name with its wells and images. Changes not saved stay
#     in the window, but aren't used.
# Closing the window only hides it: the panel shows it again as it was (until another archive is chosen).
#
# FLOW (in call order)
#   panel's Edit layout click   -> LayoutWindow(plates, layout, split_timepoints, on_layout, folder, on_view)
#                                    |- header_button                    a header per plate         (first click only)
#                                    |- PlateGrid                        the selected plates' wells
#   plate header click          -> _select_plate(plate)               => the selected plates (Ctrl / Shift: several);
#                                                                        selection_changed -> _refresh
#                                    |- _index_of                        plates by position
#                                    |- PlateGrid.set_plates             the grid shows them (wells kept: Ctrl / Shift)
#   Plate name left / Enter     -> _rename_plate()                    => each selected plate's name (clean_name);
#                                                                        _refresh
#   grid clicked / dragged      -> PlateGrid mouse events             => its selection; selection_changed -> _refresh
#                                                                        (a drag: only when the selection changes)
#                                    |- _hit                             what is under the mouse: well, row, column, all
#                                    |- _select_to                       the selection from where the drag began
#   Well name box left / Enter  -> _set_part(i)                       => part i of the selected wells, on each
#                                                                        selected plate that imaged them; _refresh
#                                    |- _keys                            (GUID, well) of those wells
#   Exclude / Include click     -> _exclude()                         => the selected wells (none: every well) of the
#                                                                        selected plates left out or put back
#                                    |- _keys(every=True)                (GUID, well) of those wells
#   Close click                 -> close()                            => the window hidden, as it is
#   any change                  -> _refresh()                         => headers, details, grid, name boxes, Exclude,
#                                                                        counts
#                                    |- plate_details                    the details lines under the title
#                                    |- layout_totals                    plates, wells and images used
#                                    |- _refresh_view                    View image's list and Add
#                                         |- viewable_fields             the selected wells' images: labels, names
#   Add click                   -> _view()
#     1. in a thread of its own: _read_view(plate, well, field, name) => (name, array, notes and voxel size, or the
#                                                                        error), queued
#          |- _flatfield_profiles (group 1)                              the plate's profiles (the panel's plates have
#                                                                        none); none: a warning among the notes
#          |- field_image(plate, well, field, name)                      Field with every timepoint, its profiles
#          |- read_field(field, maps, finder)                            its planes, flatfield corrected (group 4)
#     2. every 250 ms: _poll_view()                                   => on_view(name, array, notes, pixel size); an
#                                                                        error: message
#   Save click                  -> _save()
#     1. write_layout(path, layout, plates)                           => layout .csv
#     2. on_layout(path, copy of the layout)                          => the panel's layout; the panel shows
#                                                                        SummaryWindow(title, plates, layout, ...)
#   Load click                  -> _load()
#     1. _load_layout_file(window, folder, 'Layout', plates)          => path, layout: the file chosen, read_layout
#                                                                        (LayoutError: message; warnings shown)
#     2. set_layout(layout, path)                                     => the window shows it
#     3. on_layout(path, copy of the layout)

FLAG_COLOUR = "#e5534b"  # red for excluded wells and pipeline steps that can't run: readable on dark and light
WELL_COLOUR = "#8f8f8f"  # an imaged well, neither selected nor excluded
EMPTY_COLOUR = "#6a6a6a"  # the outline of a well that wasn't imaged
_folders = {}  # kind of file ('archive', 'layout'; 'images', 'pipeline': immersa_pipeline_tools.py's) -> the folder
                # last used for it, where the next file dialog opens
SEPARATOR = "  \u00b7  "  # between the items of the layout window's details line

def remember_folder(kind, folder):  # a file dialog's folder for this kind of file: the next one's starts there
    _folders[kind] = folder

def start_folder(kind, fallback=None):  # a dialog's folder: last used for this kind, else fallback, any, home
    return _folders.get(kind) or fallback or next(iter(_folders.values()), None) or os.path.expanduser("~")

def _load_layout_file(parent, folder, title, plates):  # Load: a layout file chosen and read -> (path, Layout); None
    """
    The layout window's Load and the panel's Load layout. parent: the dialog's window; folder: where it opens if no
    layout file has been used yet; title: the messages' (a file that can't be used: an error, and None; warnings
    shown). The file's folder is where the next layout dialog opens.
    """
    path, _ = QFileDialog.getOpenFileName(parent, "Load layout", start_folder("layout", folder), LAYOUT_FILTER)
    if not path:  # cancelled
        return None
    try:
        layout, warnings = read_layout(path, plates)
    except LayoutError as error:
        show_error(f"{title}: {error}")
        return None
    if warnings:
        show_warning(f"{title}: " + "; ".join(warnings))
    remember_folder("layout", os.path.dirname(path))
    return path, layout

def highlight_colour():  # napari theme's 'current' colour (that of the current layer): selected headers and wells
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

def header_style(highlight, flagged=False):  # a header's style: bold, highlighted while checked; red text if flagged
    colour = f" color: {FLAG_COLOUR};" if flagged else ""
    return (f"QPushButton {{text-align: left; font-weight: bold; padding: 5px;{colour}}} "
            f"QPushButton:checked {{background-color: {highlight};}}")

def header_button(text, highlight):  # a header button (layout and pipeline windows): checked while selected
    button = QPushButton(text)
    button.setCheckable(True)
    button.setStyleSheet(header_style(highlight))
    return button

def _number_first(text):  # a sort key: numbers in order ('10' before '63'), then other text
    try:
        return 0, float(text), text
    except ValueError:
        return 1, 0.0, text

def size_text(size):  # bytes -> e.g. 34382691856 -> '34 GB': decimal units (as macOS and disk makers count)
    for unit in ("bytes", "kB", "MB", "GB", "TB"):
        if round(size) < 1000 or unit == "TB":
            return f"{size:.0f} {unit}"
        size /= 1000

def plate_details(plates):  # -> (experiment, magnification, fields, z, date and size as one line; channels)
    """
    The first line's items are the plates' value where they share it, else its range or count: e.g. 'exp1 · 63x · 2
    fields · z=6 · 2026-12-01 · 34 GB', or '2 experiments · 20x, 63x · 1-3 fields · ...' for plates that differ. The
    second line: 'Channels: HOECHST 33342, Alexa 488', or 'Channels: various' where the plates' differ. Fields: the most
    a well has; the date: measured's, to the day; the size: the data_size of the plates that have one, added up.
    Magnification, date and size are left out where no plate has one.
    """
    def shared(values, one, several):  # one(value) if every plate has the same, else several(sorted values)
        values = sorted(set(values))
        return one(values[0]) if len(values) == 1 else several(values)
    items = [shared([p.experiment for p in plates], str, lambda v: f"{len(v)} experiments")]
    magnifications = [p.magnification for p in plates if p.magnification]
    if magnifications:
        items.append(", ".join(f"{m}x" for m in sorted(set(magnifications), key=_number_first)))  # '20x, 63x'
    items += [shared([max(len(f) for f in p.field_ids.values()) for p in plates], lambda n: plural(n, "field"),
                     lambda v: f"{v[0]}-{v[-1]} fields"),
              shared([len(p.plane_ids) for p in plates], lambda n: f"z={n}", lambda v: f"z={v[0]}-{v[-1]}")]
    channels = "Channels: " + shared([", ".join(p.channel_names) for p in plates], str, lambda v: "various")
    dates = [p.measured[:10] for p in plates if p.measured]  # '2026-12-01T10:00:00.5+01:00' -> '2026-12-01'
    if dates:
        items.append(shared(dates, str, lambda v: f"{v[0]} to {v[-1]}"))
    sizes = [p.data_size for p in plates if p.data_size is not None]
    if sizes:
        items.append(size_text(sum(sizes)))
    return SEPARATOR.join(items), channels

def _bold(text):  # a bold label: a column's title
    label = QLabel(text)
    label.setStyleSheet("font-weight: bold;")
    return label

def _point(event):  # a mouse event's position (QPointF), in Qt 6 and Qt 5
    return event.position() if hasattr(event, "position") else QPointF(event.pos())

class PlateGrid(QWidget):  # plates' wells as one grid of circles, with row, column and corner boxes, to select wells
    selection_changed = Signal()  # sent whenever the selection may have changed, and by set_plates

    def __init__(self, highlight, parent=None):  # highlight: the colour of selected wells
        super().__init__(parent)
        self.plates, self.layout = [], None  # the plates shown, and the layout giving their names and exclusions
        self.rows = self.columns = 0  # the grid's size: the largest of the plates'
        self.imaged = set()  # the wells imaged on any of the plates
        self.selection = set()  # the selected wells ('r01c01', ...): imaged ones only
        self._highlight = QColor(highlight)
        self._drag = None  # while the mouse is held: (kind, where it began, the selection before)
        # a click takes the focus, so a name still being typed in a Well name box is taken in before the selection
        # changes (its box sends editingFinished as it loses the focus)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.setMinimumSize(260, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_plates(self, plates, layout, keep=False):  # shows plates as one grid; keep: the selection (else none)
        """
        keep: wells selected stay selected if any of the plates imaged them (adding a plate to the selection keeps the
        wells chosen).
        """
        self.plates, self.layout = list(plates), layout
        self.rows, self.columns = max(p.rows for p in plates), max(p.columns for p in plates)
        self.imaged = set().union(*(p.field_ids for p in plates))
        self.selection = self.selection & self.imaged if keep else set()
        self.update()
        self.selection_changed.emit()

    def _geometry(self):  # (x0, y0, cell): where the wells start (right of the row boxes, under the column boxes), cell
        metrics = self.fontMetrics()
        x0 = metrics.horizontalAdvance("AF") + 10
        y0 = metrics.height() + 8
        cell = min((self.width() - x0 - 2) / self.columns, (self.height() - y0 - 2) / self.rows)
        return x0, y0, max(cell, 4.0)

    def _cell(self, point, clamp=False):  # (row, column) under a point, counted from 1; clamp: the nearest one
        x0, y0, cell = self._geometry()
        row, column = math.floor((point.y() - y0) / cell) + 1, math.floor((point.x() - x0) / cell) + 1
        if clamp:
            row, column = min(max(row, 1), self.rows), min(max(column, 1), self.columns)
        return row, column

    def _hit(self, point):  # what is under a point: ('all', None), ('row', r), ('column', c), ('well', (r, c)) or None
        x0, y0, _ = self._geometry()
        row, column = self._cell(point)
        rows_ok, columns_ok = 1 <= row <= self.rows, 1 <= column <= self.columns
        if point.x() < x0 and point.y() < y0:
            return ("all", None)
        if point.y() < y0 and columns_ok:
            return ("column", column)
        if point.x() < x0 and rows_ok:
            return ("row", row)
        if rows_ok and columns_ok:
            return ("well", (row, column))
        return None

    def _imaged(self, rows, columns):  # the imaged wells (on any of the plates) in these rows and columns
        return {well_id(r, c) for r in rows for c in columns if well_id(r, c) in self.imaged}

    def mousePressEvent(self, event):  # a click: starts a selection from the well, box or corner under the mouse
        if not self.plates or event.button() != Qt.MouseButton.LeftButton:
            return
        adding = bool(event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        hit = self._hit(_point(event))
        if hit is None:  # past the last row or column: a plain click clears the selection
            if not adding:
                self.selection = set()
                self.update()
                self.selection_changed.emit()
            return
        self._drag = (hit[0], hit[1], set(self.selection) if adding else set())
        self._select_to(hit[1])

    def mouseMoveEvent(self, event):  # dragging: the selection runs from where the drag began to the mouse
        if self._drag is None:
            return
        kind = self._drag[0]
        row, column = self._cell(_point(event), clamp=True)
        self._select_to({"row": row, "column": column, "well": (row, column)}.get(kind), moved=True)

    def mouseReleaseEvent(self, event):  # the drag ends
        self._drag = None

    def _select_to(self, end, moved=False):  # selection: the drag's start to end, added to the one it began with
        """
        A Ctrl / Shift-click (no drag) on wells that are all selected already takes them out of the selection instead.
        moved: the mouse moved while dragging, and a selection that hasn't changed (the mouse still over the same wells)
        isn't drawn or sent again.
        """
        kind, start, before = self._drag
        rows, columns = range(1, self.rows + 1), range(1, self.columns + 1)
        if kind == "row":
            rows = range(min(start, end), max(start, end) + 1)
        elif kind == "column":
            columns = range(min(start, end), max(start, end) + 1)
        elif kind == "well":
            rows = range(min(start[0], end[0]), max(start[0], end[0]) + 1)
            columns = range(min(start[1], end[1]), max(start[1], end[1]) + 1)
        chosen = self._imaged(rows, columns)
        selection = before - chosen if before and start == end and chosen and chosen <= before else before | chosen
        if moved and selection == self.selection:
            return
        self.selection = selection
        self.update()
        self.selection_changed.emit()

    def paintEvent(self, event):  # draws the boxes and the wells
        if not self.plates:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x0, y0, cell = self._geometry()
        palette = self.palette()
        box, text = palette.color(QPalette.ColorRole.Button), palette.color(QPalette.ColorRole.ButtonText)
        font = painter.font()
        font.setPixelSize(int(max(7, min(13, cell * 0.5))))
        painter.setFont(font)
        outline = QPen(QColor(EMPTY_COLOUR), 1)  # outlined: a theme's button colour can be its background colour
        painter.setBrush(box)
        painter.setPen(outline)
        painter.drawRect(QRectF(1.5, 1.5, x0 - 4, y0 - 4))  # the corner box: every well
        for column in range(1, self.columns + 1):
            rect = QRectF(x0 + (column - 1) * cell + 1.5, 1.5, cell - 3, y0 - 4)
            painter.setPen(outline)
            painter.drawRect(rect)
            painter.setPen(text)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(column))
        for row in range(1, self.rows + 1):
            rect = QRectF(1.5, y0 + (row - 1) * cell + 1.5, x0 - 4, cell - 3)
            painter.setPen(outline)
            painter.drawRect(rect)
            painter.setPen(text)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, row_label(row))
        radius, width = cell * 0.38, max(2.0, cell * 0.08)
        flag, imaged = QColor(FLAG_COLOUR), QColor(WELL_COLOUR)
        # an excluded well that is selected keeps its red, with a ring in the selection colour; a well excluded on some
        # of the plates only has a red ring
        selected_ring, flag_ring = QPen(self._highlight, width), QPen(flag, width)
        for row in range(1, self.rows + 1):
            for column in range(1, self.columns + 1):
                well = well_id(row, column)
                centre = QPointF(x0 + (column - 0.5) * cell, y0 + (row - 0.5) * cell)
                if well not in self.imaged:
                    painter.setPen(outline)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(centre, radius, radius)
                    continue
                imaging, n_out = self._excluded(well)
                excluded = n_out == len(imaging)  # on every plate that imaged it
                selected = well in self.selection
                fill = flag if excluded else self._highlight if selected else imaged
                painter.setPen(selected_ring if excluded and selected else flag_ring if n_out else Qt.PenStyle.NoPen)
                painter.setBrush(fill)
                painter.drawEllipse(centre, radius, radius)
        painter.end()

    def _excluded(self, well):  # (plates that imaged the well, how many of them exclude it)
        imaging = [p for p in self.plates if well in p.field_ids]
        return imaging, sum((p.guid, well) in self.layout.excluded for p in imaging)

    def event(self, event):  # hovering over a well: a tip with its name and fields
        if event.type() == QEvent.Type.ToolTip and self.plates:
            hit = self._hit(QPointF(event.pos()))
            if hit and hit[0] == "well":
                row, column = hit[1]
                well = well_id(row, column)
                if well in self.imaged:
                    imaging, n_out = self._excluded(well)
                    names = {well_name(self.layout, p.guid, well) for p in imaging}
                    name = names.pop() if len(names) == 1 else "various names"
                    fields = plural(sum(len(p.field_ids[well]) for p in imaging), "field")
                    on = f" on {plural(len(imaging), 'plate')}" if len(self.plates) > 1 else ""
                    out = (", excluded" if n_out == len(imaging) else
                           f", excluded on {n_out} of {len(imaging)} plates" if n_out else "")
                    tip = f"{row_label(row)}{column} ({well}): {name}, {fields}{on}{out}"
                else:
                    tip = f"{row_label(row)}{column} ({well}): not imaged"
                QToolTip.showText(event.globalPos(), tip, self)
            else:
                QToolTip.hideText()
            return True
        return super().event(event)

def _index_of(items, item):  # the position of this very object in a list (not of one equal to it)
    return next(i for i, other in enumerate(items) if other is item)

class LayoutWindow(QWidget):  # the layout window: plates (left), the selected plates' wells and names (right)
    def __init__(self, plates, layout, split_timepoints, on_layout, folder,  # on_layout(path, layout): at Save / Load
                 on_view=None, parent=None):
        """
        layout: the Layout to start from (the window edits its own copy). split_timepoints: count each timepoint as an
        image (Batch analyse), not each field (Harmony compile). folder: where Load and Save open until a layout file is
        used. on_view(image name, array, notes, pixel size): adds a field to napari's viewer, the array (channel, z, y,
        x), or (timepoint, channel, z, y, x) for more than one timepoint, notes the planes not found, and the pixel size
        (z, y, x) in µm, None where the archive doesn't say (on_view None: no View image row).
        """
        super().__init__(parent, Qt.WindowType.Window)  # its own window; parented so it takes napari's theme
        self.setWindowTitle("Layout")
        self.plates = plates  # the archive's plates, as read when the window was made
        self._layout, self._split = layout.copy(), split_timepoints
        self._on_layout, self._folder = on_layout, folder
        self._highlight = highlight_colour()
        self._plates = [plates[0]]  # the selected plates, in the archive's order: the grid shows them
        self._anchor = plates[0]  # the plate last clicked: a Shift-click selects from it

        # left: the plates, and the selected plate's name
        self._plate_headers = []  # (header button, Plate)
        plate_list = QWidget()
        plate_layout = QVBoxLayout(plate_list)
        plate_layout.setContentsMargins(0, 0, 0, 0)
        for plate in plates:
            header = header_button(plate.name, self._highlight)
            header.clicked.connect(partial(self._select_plate, plate))
            plate_layout.addWidget(header)
            self._plate_headers.append((header, plate))
        plate_layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(plate_list)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._plate_name = QLineEdit()
        self._plate_name.setToolTip("Plate name used in image names (empty: Harmony's)")
        self._plate_name.editingFinished.connect(self._rename_plate)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(_bold("Plates"))
        left_layout.addWidget(scroll, 1)
        left_layout.addWidget(QLabel("Plate name:"))
        left_layout.addWidget(self._plate_name)

        # right: the plate's title and View image, its wells, the well name parts, Exclude, the counts, Load and Save
        self._title = _bold("")
        self._on_view = on_view
        self._view_box, self._view_button = QComboBox(), QPushButton("Add")
        # a fixed width, so the row doesn't move as the list changes: 'Z16_99' fits (a 1536-well plate's 'AF48_99'
        # is cut short in the box, but not in the list)
        self._view_box.setMinimumContentsLength(6)
        self._view_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._view_button.setToolTip("Add the image to the viewer")
        self._view_button.clicked.connect(self._view)
        self._view_entries = []  # viewable_fields' entries behind the dropdown's labels
        self._viewing = None  # the image name being read; None when none
        self._views = queue.Queue()  # (image name, (array, notes, voxel size) or the error) of each read that has ended
        self._maps, self._finder = FlatfieldMaps(), PlaneFinder()  # shared by the reads, as by a run's workers
        self._view_timer = QTimer(self)  # runs in the main thread: collects the reads' results
        self._view_timer.setInterval(250)
        self._view_timer.timeout.connect(self._poll_view)
        # under the title: the selected plates' experiment, magnification, fields, z, date and size; then channels
        self._details, self._channels = QElidingLabel(), QElidingLabel()
        title_row = QHBoxLayout()
        title_row.addWidget(self._title, 1)
        if on_view:
            title_row.addWidget(QLabel("View image"))
            title_row.addWidget(self._view_box)
            title_row.addWidget(self._view_button)
        self._grid = PlateGrid(self._highlight)
        self._grid.setToolTip("Click wells to select them (Ctrl / Shift: several)")
        self._grid.selection_changed.connect(self._refresh)
        self._parts = []
        parts_row = QHBoxLayout()
        parts_row.addWidget(QLabel("Well name:"))
        for i in range(NAME_PARTS):
            if i:
                parts_row.addWidget(QLabel("_"))
            box = QLineEdit()
            box.setToolTip(f"Part {i + 1} of the selected wells' names (Enter to set)")
            box.editingFinished.connect(partial(self._set_part, i))
            parts_row.addWidget(box, 1)
            self._parts.append(box)
        self._exclude_button = QPushButton("Exclude all")
        self._exclude_button.setToolTip("Leave the selected wells out, or put them back")
        self._exclude_button.clicked.connect(self._exclude)
        self._counts = QLabel()
        load, save, close = QPushButton("Load"), QPushButton("Save"), QPushButton("Close")
        load.setToolTip("Load a saved layout")
        save.setToolTip("Save this layout")
        close.setToolTip("Close (changes not saved aren't used)")
        load.clicked.connect(self._load)
        save.clicked.connect(self._save)
        close.clicked.connect(self.close)
        bottom = QHBoxLayout()
        bottom.addWidget(self._exclude_button)
        bottom.addWidget(self._counts, 1)
        bottom.addWidget(load)
        bottom.addWidget(save)
        bottom.addWidget(close)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addLayout(title_row)
        right_layout.addWidget(self._details)
        right_layout.addWidget(self._channels)
        right_layout.addWidget(self._grid, 1)
        right_layout.addLayout(parts_row)
        right_layout.addLayout(bottom)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([260, 640])
        QVBoxLayout(self).addWidget(splitter)
        self.resize(940, 560)
        self._select_plate(plates[0])

    def _select_plate(self, plate):  # a plate header clicked: the plates selected (Ctrl / Shift: several), and shown
        """
        The plate a Shift-click selects from is the one last clicked without Shift. A Ctrl-click on the only plate
        selected leaves it selected. A plain click clears the well selection; Ctrl and Shift keep it.
        """
        modifiers = QApplication.keyboardModifiers()
        keep = bool(modifiers & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier))
        index = _index_of(self.plates, plate)  # plates by position: a Plate (a dataclass) can't be in a set
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            ends = sorted((_index_of(self.plates, self._anchor), index))
            chosen = set(range(ends[0], ends[1] + 1))
        elif modifiers & Qt.KeyboardModifier.ControlModifier:
            chosen = {_index_of(self.plates, p) for p in self._plates} ^ {index} or {index}
            self._anchor = plate
        else:
            chosen = {index}
            self._anchor = plate
        self._plates = [p for i, p in enumerate(self.plates) if i in chosen]
        self._grid.set_plates(self._plates, self._layout, keep)  # its selection_changed refreshes the window

    def set_layout(self, layout, path=None):  # shows this layout (a copy) in the window, from the file path if any
        self._layout = layout.copy()
        if path:
            self._set_path(path)
        self._grid.set_plates(self._plates, self._layout)

    def _set_path(self, path):  # the layout file last saved or loaded: in the title, and where the next dialog opens
        remember_folder("layout", os.path.dirname(path))
        self.setWindowTitle(f"Layout: {os.path.basename(path)}")

    def _rename_plate(self):  # Plate name left or Enter pressed: each selected plate takes it (empty: its Harmony name)
        if not self._plate_name.isModified():
            return
        self._plate_name.setModified(False)
        for plate in self._plates:
            self._layout.plate_names[plate.guid] = clean_name(self._plate_name.text()) or plate.name
        self._refresh()

    def _set_part(self, i):  # Well name box i left or Enter pressed: part i of each selected well, on each plate
        box = self._parts[i]
        if not box.isModified() or not self._grid.selection:  # (a typed change only)
            return
        box.setModified(False)
        part = clean_name(box.text())  # (an _ in it is kept: the file holds the joined name, read back at each _)
        for key in self._keys():
            self._layout.parts.setdefault(key, [""] * NAME_PARTS)[i] = part
        self._refresh()

    def _exclude(self):  # Exclude / Include clicked: the selected wells (none: every well) of the plates out, or back
        keys = self._keys(every=True)
        if keys <= self._layout.excluded:
            self._layout.excluded -= keys
        else:
            self._layout.excluded |= keys
        self._refresh()

    def _keys(self, every=False):  # (GUID, well) of the selected wells on each selected plate that imaged them
        """
        every: with no well selected, every imaged well of the selected plates (as Exclude all) instead of none.
        """
        wells = self._grid.selection
        return {(p.guid, well) for p in self._plates for well in (wells or (p.wells if every else ()))
                if well in p.field_ids}

    def _refresh(self):  # after any change: plate headers, details, grid, name boxes, Exclude, counts as they are now
        names = [self._layout.plate_names.get(plate.guid, plate.name) for plate in self.plates]
        for (header, plate), name in zip(self._plate_headers, names):
            all_out = all((plate.guid, well) in self._layout.excluded for well in plate.wells)
            header.setStyleSheet(header_style(self._highlight, flagged=all_out))  # every well excluded: in red
            repeated = names.count(name) > 1 and plate.measured
            # '2026-12-01T10:00:00.5+01:00' -> '2026-12-01 10:00' (the full time is in the tooltip)
            header.setText(f"{name} ({plate.measured[:16].replace('T', ' ')})" if repeated else name)
            header.setChecked(any(plate is p for p in self._plates))
            header.setToolTip(f"Harmony's name: {plate.name}\nMeasurement: {plate.guid}\n"
                              + (f"Experiment: {plate.experiment}\n" if plate.experiment else "")
                              + (f"Measured: {plate.measured}\n" if plate.measured else "")
                              + f"{plural(len(plate.wells), 'well')} imaged, {plate.rows} x {plate.columns} plate")
        plate_names = {self._layout.plate_names.get(p.guid, p.name) for p in self._plates}
        if not self._plate_name.hasFocus():  # setText: not a typed change (isModified off)
            self._plate_name.setText(next(iter(plate_names)) if len(plate_names) == 1 else "")
            self._plate_name.setPlaceholderText("various" if len(plate_names) > 1 else "")
        imaged = plural(len(self._grid.imaged), "well")
        self._title.setText(f"{next(iter(plate_names))}: {imaged} imaged" if len(self._plates) == 1
                            else f"{len(self._plates)} plates: {imaged} imaged")
        details, channels = plate_details(self._plates)
        self._details.setText(details)
        self._channels.setText(channels)
        self._grid.update()
        selection, keys = self._grid.selection, self._keys()
        for i, box in enumerate(self._parts):
            values = {self._layout.parts.get(key, [""] * NAME_PARTS)[i] for key in keys}
            box.setEnabled(bool(selection))
            box.setText(next(iter(values)) if len(values) == 1 else "")
            box.setPlaceholderText("various" if len(values) > 1 else "")
        keys = self._keys(every=True)
        every = "" if selection else " all"  # no well selected: the button is for the whole plates
        self._exclude_button.setText(("Include" if keys <= self._layout.excluded else "Exclude") + every)
        n_plates, n_wells, n_images, n_excluded = layout_totals(self.plates, self._layout, self._split)
        out = f" ({plural(n_excluded, 'well')} excluded)" if n_excluded else ""
        self._counts.setText(f"Used: {plural(n_plates, 'plate')}, {plural(n_wells, 'well')}, "
                             f"{plural(n_images, 'image')}{out}")
        self._refresh_view()

    def _refresh_view(self):  # View image: the selected wells' images listed (the one chosen kept), Add to match
        if self._on_view is None:
            return
        one = len(self._plates) == 1  # the list's labels name wells, not plates: one plate's images only
        entries = viewable_fields(self.plates, self._layout, self._plates[0], self._grid.selection) if one else []
        self._view_box.setToolTip("Image to view, by well and number" if one else "Select one plate to view images")
        labels = [label for label, *_ in entries]
        if labels != [self._view_box.itemText(i) for i in range(self._view_box.count())]:
            chosen = self._view_box.currentText()
            self._view_box.clear()
            self._view_box.addItems(labels)
            if chosen in labels:
                self._view_box.setCurrentIndex(labels.index(chosen))
        red = QColor(FLAG_COLOUR)
        for i, (_, _, tooltip, excluded, *_) in enumerate(entries):  # names and exclusions change with the layout
            self._view_box.setItemData(i, tooltip, Qt.ItemDataRole.ToolTipRole)
            self._view_box.setItemData(i, red if excluded else None, Qt.ItemDataRole.ForegroundRole)  # red: as the grid
        self._view_entries = entries
        self._view_box.setEnabled(bool(entries))
        self._view_button.setEnabled(bool(entries) and self._viewing is None)
        self._view_button.setText("Loading..." if self._viewing else "Add")

    def _view(self):  # Add clicked: the chosen image read in a thread (one at a time); _poll_view hands it on
        i = self._view_box.currentIndex()
        if i < 0 or self._viewing:
            return
        label, name, tooltip, excluded, well, field_id = self._view_entries[i]
        self._viewing = name
        threading.Thread(target=self._read_view, args=(self._plates[0], well, field_id, name), daemon=True).start()
        self._view_timer.start()
        self._refresh_view()

    def _read_view(self, plate, well, field_id, name):  # reads a field, flatfield corrected (reading thread); queued
        """
        Queued: (name, (array, notes, voxel size)), or (name, the error). The plate's flatfield profiles are read first:
        an ArchiveChoice's plates are read without them (they are only needed here, at Compile! and at Run!). A plate
        with none is shown as it is, its warning among the notes.
        """
        try:
            plate, warnings = _flatfield_profiles(os.path.dirname(plate.images_dir), plate)
            field = field_image(plate, well, field_id, name)
            image, notes = read_field(field, self._maps, self._finder)
            result = (image, warnings + notes, field.voxel_size)
        except Exception as error:  # e.g. no plane found, out of memory: shown by _poll_view
            result = error
        self._views.put((name, result))

    def _poll_view(self):  # every 250 ms while reading: an ended read goes to on_view (its error to a message)
        try:
            name, result = self._views.get_nowait()
        except queue.Empty:
            return
        self._view_timer.stop()
        self._viewing = None
        self._refresh_view()
        if isinstance(result, Exception):
            show_error(f"Layout: {name} couldn't be read ({str(result) or type(result).__name__})")
            return
        data, notes, voxel = result
        self._on_view(name, data[0] if data.shape[0] == 1 else data, notes,  # one timepoint: (channel, z, y, x)
                      tuple(reversed(voxel or (None, None, None))))  # the Field's [x, y, z] as (z, y, x)

    def _save(self):  # Save clicked: writes the layout to a file, which becomes the panel's layout
        path, _ = QFileDialog.getSaveFileName(self, "Save layout",
                                              os.path.join(start_folder("layout", self._folder), "layout.csv"),
                                              LAYOUT_FILTER)
        if not path:  # cancelled
            return
        try:
            write_layout(path, self._layout, self.plates)
        except OSError as error:
            show_error(f"Layout: '{os.path.basename(path)}' couldn't be written: {error}")
            return
        self._set_path(path)
        self._on_layout(path, self._layout.copy())

    def _load(self):  # Load clicked: reads a layout file into the window; it becomes the panel's layout
        chosen = _load_layout_file(self, self._folder, "Layout", self.plates)
        if chosen is None:  # cancelled, or a file that can't be used (said)
            return
        path, layout = chosen
        self.set_layout(layout, path)
        self._on_layout(path, layout.copy())

class SummaryWindow(QWidget):  # each plate name and well name of a layout, with its wells and images
    def __init__(self, title, plates, layout, split_timepoints, parent=None):  # title: the layout file's name
        super().__init__(parent, Qt.WindowType.Window)  # its own window; parented so it takes napari's theme
        self.setWindowTitle(f"Layout summary: {title}")
        rows = layout_summary(plates, layout, split_timepoints)
        n_plates, n_wells, n_images, n_excluded = layout_totals(plates, layout, split_timepoints)
        out = f"; {plural(n_excluded, 'well')} excluded" if n_excluded else ""
        totals = QLabel(f"Used: {plural(n_plates, 'plate')}, {plural(n_wells, 'well')}, "
                        f"{plural(n_images, 'image')}{out}")
        table = QTableWidget(len(rows), 4)
        table.setHorizontalHeaderLabels(["Plate", "Sample name", "Wells", "Images"])
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                item = QTableWidgetItem(str(value))
                if j >= 2:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(i, j, item)
        table.resizeColumnsToContents()
        table.horizontalHeader().setStretchLastSection(True)
        self.table = table
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        button_row = QHBoxLayout()
        button_row.addStretch()
        button_row.addWidget(close)
        layout_box = QVBoxLayout(self)
        layout_box.addWidget(totals)
        layout_box.addWidget(table, 1)
        layout_box.addLayout(button_row)
        self.resize(520, 420)


########################################################################################################################
###                                                                                                                  ###
###   6. CHOOSING AN ARCHIVE                                                                                         ###
###                                                                                                                  ###
########################################################################################################################
# What a panel needs for its archive, kept here so the panel itself only holds its widgets (ArchiveChoice). choose
# searches and reads the folder in a background thread, so napari keeps responding (each measurement is read once: group
# 1's cache keeps it until its files change); meanwhile `reading` holds the folder, and the panel shows reading_text
# (the search's progress, then the reading's, updated as it goes: the first read of a big archive on a network drive can
# take minutes; no folder name, which could hide the progress) and keeps its buttons that need the archive disabled. The
# measurement folders found are kept (found), so Compile! and Run! read them again without searching (on the main
# thread, where a search of a big folder on a network drive would freeze the window): a plate or archive added since is
# used once the folder is chosen again. Once read, the panel shows totals_text ('3 plates, 6 wells, 11 images': what the
# layout uses). Choosing again while a folder is read starts a new read, and the old one's result is dropped when it
# comes. A folder with a usable measurement becomes the archive (with several archives below it, all of them: their
# plates as one list, and totals_text starts '2 archives: '): its plates and warnings are kept (the warnings shown as a
# napari message), and if its archive_root or plates are others, the layout is cleared and its windows closed (a
# layout is for its plates). A folder that can't be used leaves the archive chosen before (if any) as it was, with an
# error message that gives the reasons for any measurement found but not usable.
# A read whose warnings include a DamagedIndex (an index.xml with data after its end, group 1) asks, in a popup, whether
# to repair those files: Repair reads the folder again, repairing them first in the reading thread (the panel says
# 'Repairing index files...'), and a file that can't be repaired is said in a warning, not asked about again; Cancel
# goes on without those plates, as for any other measurement that can't be read.
# The layout is a file (layout_path, with its Layout kept as layout): Edit layout shows the layout window (group 5) for
# the archive, made once per archive and starting from the layout in use (if any); its Save and Load, and Load layout,
# make the file the layout, show the summary window, and send changed. Each time the archive, the reading or the layout
# changes (and every 250 ms while reading), changed is sent, for the panel to update its labels and buttons. All but the
# reading thread's work run in the main (Qt) thread: the reading thread only searches and reads (and repairs index files
# after Repair), and leaves its result in a queue that a timer of the main thread empties every 250 ms (as Batch
# analyse's progress window does).
# The result isn't handed back through a Qt signal from the reading thread: such a signal isn't delivered reliably on
# every system while napari is idle, which left the layout buttons greyed until some other event came.
#
# FLOW (in call order)
#   panel: folder chosen  -> choose(folder)                => reading set; the timer started; changed
#     reading thread: _read(read number, folder, repairs)  => (read number, folder, result) put in the queue
#       |- repair_index (group 1), for each of repairs        (after Repair; a failure is a warning)
#       |- _measurements(folder, progress) (group 1)          the measurement folders found, warnings: found
#            |- _set_progress('search')                       folders searched and archives found, for reading_text
#       |- _read_measurements(found, progress) (group 1)      plates, warnings (an OSError in either: a message)
#            |- _set_progress('read')                         measurements read so far, for reading_text
#     every 250 ms: _poll()                                => changed while reading (reading_text); the timer stopped
#                                                             once the read has ended
#     _finish(read number, folder, result), from _poll        (dropped unless the latest read)
#       DamagedIndex warnings (not after a repair): _ask_repair => popup; Repair: choose(folder, repairs), done
#       usable: its archive_root, plates, warnings (shown) and found; other plates than before: _clear_layout()
#       not usable: refused; error with the reasons; the archive before kept
#       => reading cleared; changed
#   panel: Edit layout    -> edit_layout()                 => LayoutWindow(plates, layout, ...) shown (made once)
#   layout window Save / Load -> _layout_chosen(path, layout)
#   panel: Load layout    -> load_layout()
#     1. _load_layout_file (group 5)                          (LayoutError: message, nothing changed; warnings shown)
#     2. the layout window shows it; _layout_chosen(path, layout)
#   _layout_chosen(path, layout)                           => layout_path, layout; SummaryWindow shown; changed
#   panel: Compile! / Run! -> confirm_layout(action)       => no layout: a popup asks whether to go on with every
#                                                             well (then the panel reads layout_path again:
#                                                             _layout_or_default, group 2)
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   layout_widgets(archive)                                => Edit layout and Load layout buttons, connected to its
#                                                             edit_layout and load_layout, and a label for its layout
#                                                             called by CompilePanel and immersa_pipeline_tools.py's
#                                                             BatchPanel
#   show_layout(archive, edit, load, label)                => whether it is ready (a usable archive, not being read);
#                                                             the label shows its layout_text, the buttons enabled if
#                                                             ready
#                                                             called by CompilePanel._show_archive and
#                                                             immersa_pipeline_tools.py's BatchPanel._show_harmony

REPAIRS_LISTED = 10  # damaged index files listed by name in the repair popup (the rest counted)

def _ask(parent, title, text, action):  # a warning popup, action's button (e.g. 'Repair') or Cancel -> action clicked
    box = QMessageBox(QMessageBox.Icon.Warning, title, text, QMessageBox.StandardButton.Cancel, parent)
    button = box.addButton(action, QMessageBox.ButtonRole.AcceptRole)
    box.setDefaultButton(QMessageBox.StandardButton.Cancel)
    box.exec()
    return box.clickedButton() is button

class ArchiveChoice(QObject):  # a panel's archive: read in the background, its layout, the layout and summary windows
    changed = Signal()  # the archive, its reading or its layout changed: the panel updates its widgets

    def __init__(self, owner, title, split_timepoints, on_view=None):  # owner: the panel's widget; title: for messages
        """
        split_timepoints: count each timepoint of a time series as an image (Batch analyse), not each field (Harmony
        compile), in the layout window and summary. on_view: the layout window's (see LayoutWindow).
        """
        super().__init__()
        self._owner, self._title, self._split, self._on_view = owner, title, split_timepoints, on_view
        self.folder = None  # once a usable archive is read: its archive_root, where files and tables go by default
        self.source = None  # the folder as chosen (archive, hs or measurement folder, or one with archives below it)
        self.found = None  # (measurement folders, warnings) its search found: what Compile! and Run! read again
        self.plates, self.warnings = [], []  # its plates and their warnings, as read
        self.layout_path, self.layout = None, None  # the layout file and its Layout (None: every well, Harmony's)
        self.reading = None  # the folder being read; None when not reading
        self.refused = None  # the folder last chosen, if it couldn't be used (the archive before, if any, kept)
        self._repairing = False  # the latest read repairs index files first (then it doesn't offer to again)
        self._reads = 0  # the latest read's number: an earlier read's result is dropped
        self._window = self._summary = None  # the layout window (made once per archive) and the last summary window
        self._results = queue.Queue()  # (read number, folder, result) of each read that has ended, for _poll
        self._progress = ("read", 0, 0)  # the latest read's stage and counts (reading_text), set by its thread
        self._started = 0.0  # time.perf_counter() when the latest read started
        self._timer = QTimer(self)  # runs in the main thread: collects the reads' results
        self._timer.setInterval(250)
        self._timer.timeout.connect(self._poll)

    def choose(self, folder, repairs=()):  # reads the folder in a background thread; changed sent now, while, when read
        """
        repairs: DamagedIndex warnings whose index files are repaired first (in the same thread).
        """
        self._reads += 1
        self.reading, self.refused, self._repairing = folder, None, bool(repairs)
        self._progress, self._started = ("repair" if repairs else "read", 0, 0), time.perf_counter()
        threading.Thread(target=self._read, args=(self._reads, folder, tuple(repairs)), daemon=True).start()
        self._timer.start()
        self.changed.emit()

    def _read(self, number, folder, repairs):  # repairs, searches, reads (reading thread); the result in the queue
        notes = []  # repairs that failed
        for damaged in repairs:
            try:
                repair_index(damaged)
            except (OSError, ValueError) as error:
                notes.append(f"Plate {damaged.name} ({damaged.guid}): {damaged.path} couldn't be repaired ({error})")
        try:
            found = _measurements(folder, progress=partial(self._set_progress, number, "search"))
            plates, warnings = _read_measurements(found, progress=partial(self._set_progress, number, "read"))
            result = plates, notes + warnings, found
        except OSError as error:
            result = f"'{folder}' couldn't be read: {error}."
        except Exception as error:  # a bug: still a result, or the panel would show it reading for ever
            traceback.print_exc()
            result = f"'{folder}' couldn't be read ({type(error).__name__}: {error})."
        self._results.put((number, folder, result))

    def _set_progress(self, number, stage, done, total):  # (reading thread) if the latest read: where it has got to
        """
        stage 'search': done folders searched, total archives found; 'read': done measurements read, of total.
        """
        if number == self._reads:
            self._progress = (stage, done, total)  # one assignment: the main thread reads it whole

    def _poll(self):  # every 250 ms while reading (main thread): reads that have ended taken in; the label updated
        while True:
            try:
                number, folder, result = self._results.get_nowait()
            except queue.Empty:
                break
            self._finish(number, folder, result)
        if self.reading:
            self.changed.emit()  # the time and counts in reading_text
        else:
            self._timer.stop()

    def reading_text(self):  # the read's progress for the panel, by its stage; '' when not reading
        """
        After Repair, 'Repairing index files... 3 s'; while the folders below the one chosen are searched (none are for
        an archive, hs or measurement folder), 'Searching for archives... 120 folders, 2 found, 3 s'; then 'Reading
        archive... plate 2 of 5, 12 s' (no plate count for one measurement).
        """
        if not self.reading:
            return ""
        stage, done, total = self._progress
        seconds = f"{time.perf_counter() - self._started:.0f} s"
        if stage == "repair":  # the repairs come before the search and the read
            return f"Repairing index files... {seconds}"
        if stage == "search":
            return f"Searching for archives... {plural(done, 'folder')}, {total} found, {seconds}"
        plates = f" plate {min(done + 1, total)} of {total}," if total > 1 else ""
        return f"Reading archive...{plates} {seconds}"

    def _finish(self, number, folder, result):  # a read has ended (main thread, from _poll): the archive, or an error
        if number != self._reads:  # a later read has been started since (by choosing again)
            return
        self.reading = None
        if not isinstance(result, str) and not self._repairing:
            damaged = [warning for warning in result[1] if isinstance(warning, DamagedIndex)]
            if damaged and self._ask_repair(damaged):
                self.choose(folder, damaged)  # read again once repaired
                return
        kept = f" The archive chosen before ({self.name()}) is kept." if self.folder else ""
        if isinstance(result, str):
            self.refused = folder
            show_error(f"{self._title}: {result}{kept}")
        elif not result[0]:
            self.refused = folder
            show_error(f"{self._title}: {_no_measurements(folder, result[1])}{kept}")
        else:
            root = archive_root(folder)
            if (root, [p.guid for p in result[0]]) != (self.folder, [p.guid for p in self.plates]):
                self._clear_layout()  # other plates: the layout (and its window, made with the plates) is not theirs
            self.folder, self.source = root, folder
            self.plates, self.warnings, self.found = result
            if self.warnings:
                show_warning(f"{self._title}: " + "; ".join(self.warnings))
        self.changed.emit()

    def _ask_repair(self, damaged):  # a popup: the plates with damaged index files, Repair or Cancel -> Repair clicked
        """
        damaged: DamagedIndex warnings. Plates are listed by name, with the GUID where two share a name.
        """
        n, names = len(damaged), [d.name for d in damaged]
        listed = "\n".join(f"\u2022 {d.name}" + (f" ({d.guid})" if names.count(d.name) > 1 else "")
                           for d in damaged[:REPAIRS_LISTED])
        if n > REPAIRS_LISTED:
            listed += f"\n\u2022 and {n - REPAIRS_LISTED} more"
        one = n == 1
        text = (f"{plural(n, 'plate')} can't be read because {'its' if one else 'their'} index.xml is damaged:\n\n"
                f"{listed}\n\nRepair {'it' if one else 'them'}? The original{'' if one else 's'} "
                f"{'is' if one else 'are'} kept as {'a backup' if one else 'backups'}.")
        return _ask(self._owner.window(), f"{self._title}: damaged index files", text, "Repair")

    def _clear_layout(self):  # no layout, and its windows closed (another archive was chosen)
        self.layout_path = self.layout = None
        for window in (self._window, self._summary):
            if window is not None:
                window.close()
        self._window = self._summary = None

    def name(self):  # the archive's folder's name ('' if none): its archive_root's
        return (os.path.basename(os.path.normpath(self.folder)) or self.folder) if self.folder else ""

    def layout_text(self):  # the layout, as the panel writes it under its layout buttons
        if self.layout_path:
            return f"Layout: {os.path.basename(self.layout_path)}"
        return "No layout: every well, Harmony's names"

    def totals(self):  # (plates, wells, images) the layout uses, and wells excluded (layout_totals)
        return layout_totals(self.plates, self.layout or default_layout(self.plates), self._split)

    def totals_text(self):  # '3 plates, 6 wells, 11 images' the layout uses, as the panel writes it under its archive
        plates, wells, images, _ = self.totals()
        if not images:
            return "Every well is excluded by the layout"
        archives = len({plate.archive for plate in self.plates})  # several archives found: how many
        found = f"{plural(archives, 'archive')}: " if archives > 1 else ""
        return f"{found}{plural(plates, 'plate')}, {plural(wells, 'well')}, {plural(images, 'image')}"

    def edit_layout(self):  # shows the archive's layout window (as left, if made before)
        if not self.folder or self.reading:
            show_error(f"{self._title}: choose an archive first")
            return
        if self._window is None:
            self._window = LayoutWindow(self.plates, self.layout or default_layout(self.plates), self._split,
                                        self._layout_chosen, self.folder, self._on_view, parent=self._owner.window())
        self._window.show()
        self._window.raise_()
        self._window.activateWindow()

    def load_layout(self):  # a layout file that fits the archive becomes the layout (the layout window shows it too)
        if not self.folder or self.reading:
            show_error(f"{self._title}: choose an archive first")
            return
        chosen = _load_layout_file(self._owner.window(), self.folder, self._title, self.plates)
        if chosen is None:  # cancelled, or a file that can't be used (said)
            return
        path, layout = chosen
        if self._window is not None:
            self._window.set_layout(layout, path)
        self._layout_chosen(path, layout)

    def _layout_chosen(self, path, layout):  # a layout saved or loaded: the layout; the summary window shown
        self.layout_path, self.layout = path, layout
        self._summary = SummaryWindow(os.path.basename(path), self.plates, layout, self._split,
                                      parent=self._owner.window())
        self._summary.show()
        self.changed.emit()

    def confirm_layout(self, action):  # with no layout, asks (popup) whether to go on with every well; -> go on
        """
        action: what Compile! / Run! does, e.g. 'compiled'. True straight away if there is a layout.
        """
        if self.layout_path:
            return True
        answer = QMessageBox.question(
            self._owner.window(), f"{self._title}: no layout",
            f"No layout has been saved or loaded, so every well of the archive will be {action}, with Harmony's names "
            f"(e.g. r01c01_<plate>_1.tiff).\n\nGo on anyway?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        return answer == QMessageBox.StandardButton.Yes

def layout_widgets(archive):  # a panel's Edit layout and Load layout buttons (an ArchiveChoice's), and its layout label
    edit, load = QPushButton("Edit layout"), QPushButton("Load layout")
    edit.setToolTip("Name plates and wells, leave wells out")
    load.setToolTip("Load a saved layout")
    edit.clicked.connect(archive.edit_layout)
    load.clicked.connect(archive.load_layout)
    return edit, load, QElidingLabel()

def show_layout(archive, edit, load, label):  # layout_widgets' widgets as the ArchiveChoice is now -> whether ready
    label.setText(archive.layout_text())
    label.setToolTip(archive.layout_path or "")
    ready = bool(archive.folder) and not archive.reading  # (a usable archive, not being read)
    edit.setEnabled(ready)
    load.setEnabled(ready)
    return ready


########################################################################################################################
###                                                                                                                  ###
###   7. HARMONY SOURCE                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# An archive's fields as Batch analyse's images. HarmonySource reads the archive and the layout file (or takes the
# default layout without one), lists the fields (group 3) with each timepoint of a time series as an image of its own,
# and gives each one a path: <archive_root of the folder chosen>/<field's name>. No file is there: the path is a name
# for Batch analyse's tables and log (its file name and sample, as a compiled file of the field would have) and the
# key read uses to find the field. read gives the field's (channel, z, y, x) stack, read from its planes, so a run's
# tables are the same as those of a run on the compiled files, and a note for any planes not found (read as blank),
# for the run window to log with that image. The measurements found when the archive was chosen are read again (no
# search; quick: group 1's cache keeps each while its files are unchanged) and the layout file read again, as either
# may have changed.
#
# FLOW (in call order; called by the Batch analyse panel at Run!)
#   HarmonySource(folder chosen, layout file, flatfield, found)
#     1. archive_root(folder)                           => the folder its tables go in
#     2. only if found is None (not given by a panel):
#        _measurements(folder) (group 1)                => found: the measurement folders, warnings (searched now)
#     3. _read_measurements(found, flatfield)           => plates, warnings (none: ArchiveError, with the reasons)
#     4. _layout_or_default(file, plates)               => layout, warnings (LayoutError)
#     5. catalogue(plates, layout, flatfield, split_timepoints) => fields; a path for each
#   => .images (paths, in catalogue order), .notes (lines for the run log), .warnings
#   HarmonySource.read(path)                            => one field's (channel, z, y, x) stack, notes (worker threads)
#     |- read_field                                        its planes, flatfield corrected if on; planes not found

class ArchiveError(Exception):  # an archive that can't be read, or has no Harmony 5.x measurement; for the user
    pass

class HarmonySource:  # an archive's fields as Batch analyse's images: their paths, and read for each one
    def __init__(self, folder, layout_path=None, flatfield=True, found=None):  # folder: as read_archive's
        """
        layout_path: a layout file, or None for every well with Harmony's names. flatfield: correct the planes (the
        panel always does). found: the measurement folders found below folder, and their warnings, as the panel's
        ArchiveChoice found them in the background (its .found): read again, without searching; None: searched now.
        Raises ArchiveError if the folder can't be read or holds no Harmony 5.x measurement, LayoutError for a layout
        file that can't be used. With every well excluded, images is empty.
        """
        self.folder = archive_root(folder)  # Batch analyse saves its tables in <this>/<pipeline>
        try:
            if found is None:  # not given by a panel: searched now
                found = _measurements(folder)
            self.plates, archive_warnings = _read_measurements(found, flatfield)
        except OSError as error:
            raise ArchiveError(f"'{folder}' couldn't be read: {error}")
        if not self.plates:
            raise ArchiveError(_no_measurements(folder, archive_warnings))
        layout, layout_warnings = _layout_or_default(layout_path, self.plates)
        fields = catalogue(self.plates, layout, flatfield, split_timepoints=True)
        self.images = [os.path.join(self.folder, field.name) for field in fields]
        self.warnings = archive_warnings + layout_warnings
        layout_text = layout_path or NO_LAYOUT
        self.notes = [f"Harmony archive: {self.folder}", f"Layout: {layout_text}",
                      f"Flatfield correction: {'on' if flatfield else 'off'}"]
        self.notes += [f"Warning: {warning}" for warning in self.warnings]
        self._fields = dict(zip(self.images, fields))
        self._maps = FlatfieldMaps()  # each flatfield profile's maps, shared by the worker threads
        self._finder = PlaneFinder()  # finds planes not where their URLs say (lists a plate's images folder if needed)

    def read(self, path):  # one image's path -> (its field's (channel, z, y, x) stack, notes) (worker thread)
        """
        notes: ['N planes not found, read blank, e.g. <first>'] if any are missing, else []. Raises FileNotFoundError
        if none of the field's planes can be found. Each field here has one timepoint (catalogue splits time series),
        so its stack is that timepoint's.
        """
        stack, missing = read_field(self._fields[path], self._maps, self._finder)
        notes = [f"{plural(len(missing), 'plane')} not found, read blank, e.g. {missing[0]}"] if missing else []
        return stack[0], notes


########################################################################################################################
###                                                                                                                  ###
###   8. WRITING FIELDS                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# Writes a field as one OME-TIFF file, (timepoint, channel, z, y, x), with tifffile. Its OME metadata holds each
# channel's name (no colour: the archive has none), the voxel size, each plane's DeltaT (its time offset: seconds since
# the measurement started) and the TimeIncrement (the mean time between the starts of the timepoints, each timepoint's
# start being its earliest plane), where the index gives them. A file is written under a temporary name and then
# renamed, so an interrupted write never leaves a part-written .tiff for Batch analyse to find; an existing file of the
# same name is replaced. The planes are compressed with deflate (zlib: lossless, no predictor, as aicsimageio's OME-TIFF
# writer compresses), so a file with little in it, such as background, is far smaller than one full of cells. Each file
# is compressed on its worker thread alone (maxworkers=1): the fields are what run in parallel, one per thread. A
# compressed file can't be memory-mapped, so Batch analyse reads a whole time series for each of its timepoints
# (immersa_pipeline_tools.py, group 4).
# Read back (by tifffile, napari or Immersa), a file's length 1 axes are dropped, but its OME metadata keeps the axes
# that are left: e.g. a single plane with channels reads as (channel, y, x), and Immersa reads those axes from the file.
#
# FLOW (in call order; called by CompileRun's worker threads)
#   write_field(field, path, maps, finder)
#     1. read_field(field, maps, finder)               => (timepoint, channel, z, y, x) array, planes not found
#     2. _ome_metadata(field)                          => channel names, voxel size, DeltaT, TimeIncrement
#     3. tifffile.imwrite(temporary file, array, metadata), zlib compressed, then renamed to path
#   => the planes not found (written blank)

def write_field(field, path, maps, finder=None):  # Field -> OME-TIFF file at path; -> planes not found (blank)
    stack, missing = read_field(field, maps, finder)
    temporary = path + TEMPORARY
    try:
        tifffile.imwrite(temporary, stack, ome=True, photometric='minisblack', compression='zlib', maxworkers=1,
                         metadata=_ome_metadata(field))
        os.replace(temporary, path)
    except BaseException:
        remove_quietly(temporary)
        raise
    return missing

def _ome_metadata(field):  # Field -> tifffile's OME metadata for its (timepoint, channel, z, y, x) array
    metadata = {'axes': 'TCZYX', 'Channel': {'Name': list(field.channel_names)}}
    for axis, size in zip("XYZ", field.voxel_size):
        if size is not None:
            metadata[f'PhysicalSize{axis}'] = size
            metadata[f'PhysicalSize{axis}Unit'] = 'µm'
    starts = [min((offset for channel in timepoint for offset in channel if offset is not None), default=None)
              for timepoint in field.offsets]
    timed = [(t, start) for t, start in enumerate(starts) if start is not None]
    if len(timed) > 1:
        metadata['TimeIncrement'] = round((timed[-1][1] - timed[0][1]) / (timed[-1][0] - timed[0][0]), 3)
        metadata['TimeIncrementUnit'] = 's'
    # one entry per plane, in tifffile's plane order for TCZYX (z fastest, then channel, then timepoint); an empty one
    # writes a Plane without DeltaT
    planes = [{'DeltaT': offset, 'DeltaTUnit': 's'} if offset is not None else {}
              for timepoint in field.offsets for channel in timepoint for offset in channel]
    if any(planes):
        metadata['Plane'] = planes
    return metadata


########################################################################################################################
###                                                                                                                  ###
###   9. HARMONY COMPILE PANEL                                                                                       ###
###                                                                                                                  ###
########################################################################################################################
# The panel in the main window's dock, under Batch analyse: Select archive, with the plates, wells and images the layout
# uses written underneath (the images: the files Compile! writes; the search's and the reading's progress while it is
# read; the folder in the label's tooltip); Edit layout and Load layout, with the layout file underneath; Output folder,
# with the folder the files are written into beside it (right-aligned, cut short on its left with '...' where it doesn't
# fit, so the folder's own name always shows; the full path in its tooltip); then Compile! and Threads. Each plane is
# always flatfield corrected with its channel's profile from the archive (a plate with none is written as it is, with a
# warning). The archive, its reading in the background, its layout and the layout and summary windows are an
# ArchiveChoice's (group 6): the panel holds only its widgets, kept up to date by _show_archive each time the
# ArchiveChoice sends changed. The layout buttons, Output folder and Compile! are enabled once an archive is read (not
# while a compile is going on: Output folder and Compile!). Without a layout, every well is used with Harmony's names,
# once a popup has asked whether to go on. The files are written into the output folder: one chosen with Output folder
# is kept when another archive is chosen; until one is, it is the archive's folder (its archive_root: the folder chosen,
# or the archive folder of an hs or measurement folder chosen), which follows the archive. Before any file is written,
# if files of the names the compile writes are already in the output folder, a popup ('WARNING: 9 files in the output
# folder will be overwritten.') asks whether to Overwrite them or Cancel.
# Compile! reads the measurements found when the archive was chosen and the layout file again (no search; quick: an
# unchanged measurement isn't read again; the layout file may have changed), lists the fields (group 3) and opens the
# progress window (CompileRun), which writes them on Threads worker threads, a field at a time each. Threads start at
# half the computer's logical CPUs, or, with more than 8, all but 4 (thread_counts, Batch analyse's too); each holds one
# field while it works (about 0.4 GB for 4 channels of 10 x 2160 x 2160 planes). Nothing limits the memory the threads
# take: if the computer's free memory falls below LOW_MEMORY of its total while files are written, the window warns once
# (memory_warning, Batch analyse's too) that fewer threads may be needed. The window shows the files written (or failed)
# out of the total, the time taken and an estimate of the time left, a bar with the percentage, and a line per file
# (with the planes not found, written blank), also written to a compile log in the output folder:
#   harmony_compile_log_<date>_<time>.txt     the archive, layout and settings, the archive's and the layout's
#                                             warnings, a line per file, and a summary
# Its timer collects the finished files from a queue every 250 ms, so the workers never touch a widget. The log's lines
# are written by a thread of their own, in order, so the window never waits for the output folder (often on a network
# drive); a compile ends once they are all written. A file that fails is logged, its traceback printed to the console
# (once for each different error), and the compile goes on. Stop, or closing the window, starts no more files; those
# being written are finished. All of the window but the fields and their log file is ProgressWindow's, which Batch
# analyse's progress window (BatchRun) shares. When a compile ends with every file written, on_compiled(output folder)
# is called: immersa.py makes that folder Batch analyse's image folder.
#
# FLOW (in call order)
#   Select archive click   -> _select_archive()               => ArchiveChoice.choose(folder): read in the background
#   ArchiveChoice changed  -> _show_archive()                 => totals (or reading_text), layout, output folder (none
#                                                                chosen: the archive's folder) and buttons, as they are
#   Output folder click    -> _select_output()                => the folder Compile! writes into, for any archive
#   Edit layout click      -> ArchiveChoice.edit_layout()
#   Load layout click      -> ArchiveChoice.load_layout()
#   Compile! click         -> _compile()
#     0. ArchiveChoice.confirm_layout('compiled')             (no layout: a popup; Cancel: nothing done)
#     1. _read_measurements(found, flatfield=True)            => plates, warnings (found: the ArchiveChoice's; the
#                                                                cache's, if unchanged; no plates or an OSError:
#                                                                message)
#     2. _layout_or_default(layout file, plates)              => layout, warnings (LayoutError: message)
#     3. catalogue(plates, layout, flatfield)                 => fields (none: message)
#     4. output_folder()                                      => the output folder (not there: message)
#     5. _files_there(output folder, the fields' names)       => how many are there already (an OSError: message)
#        any there: _ask (group 6), a popup                   => Overwrite: on; Cancel: nothing done
#     6. CompileRun(fields, output folder, threads, ...).start() => progress window; Compile! disabled
#          for each field, queued on the thread pool:
#            write_field(field, output folder / field's name, maps, finder) => planes not found
#          every 250 ms: _tick()                              => finished files logged (the log file: by its thread);
#                                                                counts, times and bar updated
#            |- _check_memory: memory_warning()                  free memory low: logged and shown, once
#          once every file has ended: _end()                  => summary, Close button, _compile_finished
#   compile ended          -> _compile_finished(complete)     => Compile! enabled; only if complete:
#                                                                on_compiled(output folder)
#   Stop click, or window closed while running -> _stop() (ProgressWindow's) => no more files started
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   threads_row(tooltip)     => ('Threads: [n] / CPUs' row, its spin box)
#                               called by CompilePanel and immersa_pipeline_tools.py's BatchPanel
#     |- thread_counts()          (the computer's logical CPUs, the Threads to start at)
#   memory_warning(items)    => a warning if the computer's free memory is below LOW_MEMORY of its total, else None
#                               called by ProgressWindow._check_memory (both progress windows)

LOW_MEMORY = 0.1  # a run or compile warns once the computer's free memory is below this share of its total

def memory_warning(items="files"):  # a warning if the computer's free memory is low, else None: both progress windows
    """
    Free memory is what programs can still take without the computer swapping to disk (psutil's available), low below
    LOW_MEMORY of the total. Nothing is estimated: it is the memory actually free, whatever the images and steps. None
    if psutil (which comes with napari) can't say.
    """
    try:
        import psutil
        memory = psutil.virtual_memory()
    except Exception:  # no psutil, or it can't read this computer's memory: no warning
        return None
    if memory.available >= LOW_MEMORY * memory.total:
        return None
    return (f"memory is low ({memory.available / 2 ** 30:.1f} GB of {memory.total / 2 ** 30:.0f} GB free). If the "
            f"computer slows down or {items} fail with 'out of memory', use fewer threads")

def threads_row(tooltip):  # a panel's 'Threads: [n] / CPUs' row -> (its layout, the spin box): both panels'
    total, start = thread_counts()
    threads = QSpinBox()
    threads.setRange(1, total)
    threads.setValue(start)
    threads.setToolTip(tooltip)
    row = QHBoxLayout()
    for widget in (QLabel("Threads:"), threads, QLabel(f"/ {total}")):
        row.addWidget(widget)
    row.addStretch()
    return row, threads

def thread_counts():  # (the computer's logical CPUs, the Threads to start at): threads_row's
    """
    Threads start at half the logical CPUs (at least 1) on a computer with up to 8; with more, at all but 4 (12 -> 8,
    32 -> 28), which leaves 4 for napari and everything else. The CPUs are those this process may use, where Python
    can tell (3.13 and later); else all of the computer's.
    """
    total = (os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()) or 1
    return total, (total - 4 if total > 8 else max(1, total // 2))

def clock_text(seconds):  # 83 -> '1:23', 3723 -> '1:02:03' (both progress windows)
    minutes, seconds = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"

def _files_there(folder, names):  # how many of these file names the folder already holds (one listing)
    """
    Names are compared as macOS and Windows compare them: letter case ignored, and accented letters the same however
    they are encoded (macOS HFS+ and SMB shares can list é as e + an accent).
    """
    def key(name):  # a name in the form names are compared in
        return unicodedata.normalize("NFC", name).casefold()
    names = {key(name) for name in names}
    with os.scandir(folder) as entries:
        return sum(key(entry.name) in names for entry in entries)

class CompilePanel:  # the Harmony compile panel; .native is its Qt widget, as for the magicgui panels
    def __init__(self, on_compiled, on_view=None):  # on_compiled(folder): called after a compile that wrote every file
        """
        on_view: the layout window's View image (see LayoutWindow; None: no such row).
        """
        self._on_compiled = on_compiled
        self._run_window = None  # the progress window of the last compile
        self._running = False

        self.native = QWidget()
        self._archive = ArchiveChoice(self.native, "Harmony compile", False, on_view)
        self._archive.changed.connect(self._show_archive)
        grid = QGridLayout(self.native)
        select = QPushButton("Select archive")
        select.setToolTip("Select a Harmony archive")
        select.clicked.connect(self._select_archive)
        self._archive_label = QElidingLabel("No archive chosen")
        self._edit, self._load, self._layout_label = layout_widgets(self._archive)
        self._output = None  # the folder chosen with Output folder, kept for any archive; None: the archive's folder
        self._output_button = QPushButton("Output folder")
        self._output_button.setToolTip("Choose the folder the compiled images are saved in")
        self._output_button.clicked.connect(self._select_output)
        self._output_label = QElidingLabel()
        self._output_label.setElideMode(Qt.TextElideMode.ElideLeft)  # '...' on the left: the folder's name shows
        self._output_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        output_row = QHBoxLayout()
        output_row.addWidget(self._output_button)
        output_row.addWidget(self._output_label, 1)
        self._compile_button = QPushButton("Compile!")
        self._compile_button.setToolTip("Save each field as an OME-TIFF in the output folder")
        self._compile_button.clicked.connect(self._compile)
        threads, self._threads = threads_row("Fields saved at once")
        grid.addWidget(select, 0, 0, 1, 2)
        grid.addWidget(self._archive_label, 1, 0, 1, 2)
        grid.addWidget(self._edit, 2, 0)
        grid.addWidget(self._load, 2, 1)
        grid.addWidget(self._layout_label, 3, 0, 1, 2)
        grid.addLayout(output_row, 4, 0, 1, 2)
        grid.addWidget(self._compile_button, 5, 0, 1, 2)
        grid.addLayout(threads, 6, 0, 1, 2)
        self._show_archive()

    def _select_archive(self):  # Select archive clicked: the folder chosen is read as an archive in the background
        folder = QFileDialog.getExistingDirectory(self.native.window(), "Select Harmony archive",
                                                  start_folder("archive"))
        if not folder:  # cancelled
            return
        remember_folder("archive", folder)
        self._archive.choose(folder)

    def _select_output(self):  # Output folder clicked: the folder chosen is where Compile! writes, for any archive
        folder = QFileDialog.getExistingDirectory(self.native.window(), "Select output folder",
                                                  self.output_folder() or start_folder("archive"))
        if not folder:  # cancelled
            return
        self._output = os.path.normpath(folder)
        self._show_archive()

    def output_folder(self):  # where Compile! writes: the folder chosen with Output folder, else the archive's folder
        return self._output or self._archive.folder  # (None: neither)

    def _show_archive(self):  # the archive's totals (or progress), layout, output folder and buttons, as they are now
        archive = self._archive
        if archive.reading:
            self._archive_label.setText(archive.reading_text())  # updated every 250 ms while reading
            self._archive_label.setToolTip(archive.reading)
        elif archive.folder:
            self._archive_label.setText(archive.totals_text())
            self._archive_label.setToolTip(archive.folder)
        elif archive.refused:
            self._archive_label.setText("No Harmony 5.x measurements")
            self._archive_label.setToolTip(archive.refused)
        else:
            self._archive_label.setText("No archive chosen")
        ready = show_layout(archive, self._edit, self._load, self._layout_label)
        output = self.output_folder()
        self._output_label.setText(output or "The archive's folder")
        default = "" if self._output else " (the archive's folder)"
        self._output_label.setToolTip(f"Compiled images are saved in {output}{default}" if output else "")
        self._output_button.setEnabled(ready and not self._running)
        self._compile_button.setEnabled(ready and not self._running)

    def _compile(self):  # Compile! clicked: reads the archive and layout again, checks the output folder, then writes
        archive = self._archive
        if not archive.confirm_layout("compiled"):
            return
        try:
            plates, warnings = _read_measurements(archive.found, flatfield=True)  # as found when chosen: no search
        except OSError as error:
            show_error(f"Harmony compile: '{archive.folder}' couldn't be read: {error}")
            return
        if not plates:
            show_error("Harmony compile: " + _no_measurements(archive.source, warnings))
            return
        try:
            layout, notes = _layout_or_default(archive.layout_path, plates)
        except LayoutError as error:
            show_error(f"Harmony compile: {error}")
            return
        fields = catalogue(plates, layout, flatfield=True)
        if not fields:
            show_error("Harmony compile: every well is excluded by the layout: nothing to compile")
            return
        output = self.output_folder()
        if not os.path.isdir(output):
            show_error(f"Harmony compile: the output folder '{output}' isn't there: choose another")
            return
        try:
            existing = _files_there(output, [field.name for field in fields])
        except OSError as error:
            show_error(f"Harmony compile: the output folder '{output}' couldn't be read: {error}")
            return
        if existing and not _ask(self.native.window(), "Harmony compile: overwrite files?",
                                 f"WARNING: {plural(existing, 'file')} in the output folder will be overwritten.",
                                 "Overwrite"):
            return
        layout_text = archive.layout_path or NO_LAYOUT
        lines = [f"Archive: {archive.folder}", f"Layout: {layout_text}"]
        lines += [f"Warning: {warning}" for warning in warnings + notes]
        self._running = True
        self._compile_button.setText("Compiling...")
        self._show_archive()
        self._run_window = CompileRun(fields, output, self._threads.value(), archive.name(), lines,
                                      self._compile_finished, parent=self.native.window())
        self._run_window.show()
        self._run_window.start()

    def _compile_finished(self, complete):  # the compile has ended; complete: every file written (not stopped)
        self._running = False
        self._compile_button.setText("Compile!")
        self._show_archive()
        if complete:
            self._on_compiled(self._run_window.folder)

class ProgressWindow(QWidget):  # a progress window that runs items on worker threads: CompileRun's and BatchRun's
    """
    The items complete (done or failed) out of the total, the time taken and an estimate of the time left, a bar with
    the percentage, and a line per item in its log, which the writer thread also writes to the subclass's log file
    (_write_log); then Stop, which becomes Close once the run has ended. The workers only queue each item as it ends
    (_queue); _tick, every 250 ms in the main thread, takes them (_ended), so no worker touches a widget. Stop starts
    no more items (and sets _stopping, which workers can watch); closing the window while running stops the run, and
    closes the window once the run has ended. A subclass sets NAME (the start of its title and messages), ITEMS (what
    it runs: 'files', 'images') and STOPPING (logged at Stop), and gives start, _tick and _write_log.
    """
    NAME = ITEMS = STOPPING = ""

    def __init__(self, title, n_items, threads, on_finished, stop_tip, writer_name,  # stop_tip: Stop's tooltip
                 parent=None):
        """
        title: the window title, after NAME. on_finished(...): called once the run has ended. writer_name: the writer
        thread's name.
        """
        super().__init__(parent, Qt.WindowType.Window)  # its own window; parented so it takes napari's theme
        self.setWindowTitle(f"{self.NAME}: {title}")
        self._n_items, self._on_finished = n_items, on_finished
        self._threads = max(1, min(threads, n_items))  # no more threads than items
        self._writer = ThreadPoolExecutor(1, thread_name_prefix=writer_name)  # one thread: files written in order
        self._finished = queue.Queue()  # (item, future) of each item whose worker has ended, or was cancelled
        self._started = {}  # item -> time.perf_counter() when its worker started it, while it is worked on
        self._lock = threading.Lock()  # held while _started is changed or read
        self._stopping = threading.Event()  # set by Stop
        self._durations = []  # seconds taken by each item done so far
        self._n_ended = self._n_failed = 0  # ended: done, failed, stopped or never started
        self._errors_printed = set()  # messages of the errors whose traceback is printed (once each)
        self._memory_warned = False  # memory_warning logged (once a run)
        self._running = self._saving = self._close_when_done = False  # saving: items ended, files still being saved
        self._executor, self._t0, self._t_end = None, 0.0, None

        self._count_label, self._time_label = QLabel(), QLabel()
        self._time_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self._bar = QProgressBar()
        self._bar.setRange(0, n_items)
        self._bar.setFormat("%p%")  # the percentage, on the bar
        self._bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # napari's theme fills the bar grey on grey, which barely shows: the theme's current-layer colour instead
        self._bar.setStyleSheet(f"QProgressBar::chunk {{background-color: {highlight_colour()};}}")
        self._log = QPlainTextEdit()  # the settings, a line per item as it ends, then a summary
        self._log.setReadOnly(True)
        self._log.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self._button = QPushButton("Stop")
        self._button.setToolTip(stop_tip)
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

    def _begin(self, worker_name):  # the run starts: its time, and the pool of worker threads (named worker_name)
        self._t0 = time.perf_counter()
        self._running = True
        self._executor = ThreadPoolExecutor(self._threads, thread_name_prefix=worker_name)

    def _queue(self, item, function, *args):  # function(*args) queued on the workers; item handed to _tick once ended
        future = self._executor.submit(function, *args)
        # called in the worker thread (or here, if cancelled): only queues it, for _tick in the main thread
        future.add_done_callback(partial(lambda item, future: self._finished.put((item, future)), item))

    def _ended(self):  # yields (item, future) of each item ended since the last tick; those never started only counted
        while True:
            try:
                item, future = self._finished.get_nowait()
            except queue.Empty:
                return
            self._n_ended += 1
            if not future.cancelled():  # cancelled: never started, as Stop was pressed
                yield item, future

    def _log_line(self, text):  # a line in the window's log, and (by the writer thread) in the log file
        self._log.appendPlainText(text)
        self._writer.submit(self._write_log, text)

    def _failure(self, name, error, what):  # an item failed: counted and logged, its traceback printed (what failed)
        self._n_failed += 1
        message = ("out of memory: try fewer threads" if isinstance(error, MemoryError)
                   else str(error) or type(error).__name__)
        self._log_line(f"{name}   FAILED: {message}")
        self._print_error(f"{self.NAME}: {what} failed", message, error)

    def _print_error(self, title, message, error):  # prints an error's traceback, once for each different message
        if message not in self._errors_printed:  # for debugging; an error every item has is printed once
            self._errors_printed.add(message)
            print(f"{title} (later errors with the same message aren't printed):")
            traceback.print_exception(type(error), error, error.__traceback__)

    def _check_memory(self):  # while running: a warning, logged and shown once, if the computer's free memory is low
        if self._running and not self._memory_warned:
            warning = memory_warning(self.ITEMS)
            if warning:
                self._memory_warned = True
                self._log_line(f"WARNING: {warning}")
                show_warning(f"{self.NAME}: {warning}")

    def _show_progress(self):  # the items complete, the time taken and left, and the bar, as they are now
        complete = len(self._durations) + self._n_failed
        failed = f" ({self._n_failed} failed)" if self._n_failed else ""
        self._count_label.setText(f"{self.ITEMS.capitalize()} complete: {complete} / {self._n_items}{failed}")
        self._bar.setValue(complete)
        if self._running:
            left = self._time_left()
            left = "estimating..." if left is None else f"~{clock_text(left)}"
        elif self._saving:
            left = "saving tables..."
        else:  # ended: 0:00 if every item ended by itself, - if stopped
            left = "-" if self._stopping.is_set() else clock_text(0)
        taken = (self._t_end or time.perf_counter()) - self._t0
        self._time_label.setText(f"Time taken: {clock_text(taken)}    Time left: {left}")

    def _time_left(self):  # estimated seconds until every item is done; None until one has been
        """
        Each item left is taken to need the mean time of those done so far (each timed while the others ran alongside
        it, as the rest will be), less the time already spent on those being worked on now. That work is shared by the
        threads, or by fewer if fewer items are left.
        """
        if not self._durations:
            return None
        per_item = sum(self._durations) / len(self._durations)
        now = time.perf_counter()
        with self._lock:
            spent = [now - start for start in self._started.values()]
        # queued, not yet started (none once Stop is pressed: they will be cancelled)
        waiting = 0 if self._stopping.is_set() else self._n_items - self._n_ended - len(spent)
        work = waiting * per_item + sum(max(per_item - s, 0.0) for s in spent)
        return work / max(1, min(self._threads, waiting + len(spent)))

    def _run_ended(self, *args):  # the run has ended: Close in Stop's place, on_finished(*args); closed if it was asked
        self._button.setText("Close")
        self._button.setEnabled(True)
        self._button.setToolTip("")
        self._on_finished(*args)
        if self._close_when_done:
            self.close()

    def _button_clicked(self):  # Stop while running, Close once ended
        if self._running:
            self._stop()
        else:
            self.close()

    def _stop(self):  # no more items started; those being worked on are finished (or stop, as they watch _stopping)
        if not self._running or self._stopping.is_set():
            return
        self._stopping.set()
        self._executor.shutdown(wait=False, cancel_futures=True)  # the queued items are cancelled
        self._button.setText("Stopping...")
        self._button.setEnabled(False)
        self._log_line(self.STOPPING)

    def closeEvent(self, event):  # closed while running (or saving): stops the run, and closes once it has ended
        if self._running or self._saving:
            self._close_when_done = True
            self._stop()
            event.ignore()
        else:
            event.accept()

class CompileRun(ProgressWindow):  # the progress window, which also writes the fields' files on worker threads
    NAME, ITEMS, STOPPING = "Harmony compile", "files", "Stopping: the files being written are finished"

    def __init__(self, fields, folder, threads, title, lines, on_finished,  # lines: logged first
                 parent=None):
        """
        title: the window title, after NAME (the archive's name). on_finished(complete): called once every file has
        ended; complete: every file written.
        """
        super().__init__(title, len(fields), threads, on_finished, "Stop after the files being saved", "harmony-log",
                         parent)
        self.folder = folder
        self._fields, self._lines = fields, lines
        self._log_path = os.path.join(folder, f"harmony_compile_log_{datetime.now():%Y-%m-%d_%H-%M-%S}.txt")
        self._maps = FlatfieldMaps()
        self._finder = PlaneFinder()  # finds planes not where their URLs say (lists a plate's images folder if needed)
        self._n_blank = 0  # files written with planes not found (blank)
        # quitting napari mid-compile: no more files started (Python waits for those being written before it exits)
        QApplication.instance().aboutToQuit.connect(self._stop)

    def start(self):  # logs the settings and queues every field on a pool of worker threads
        self._begin("harmony")
        for line in self._lines:
            self._log_line(line)
        self._log_line(f"{plural(len(self._fields), 'file')}, {self._threads} at a time, to {self.folder}")
        for field in self._fields:
            self._queue(field, self._write, field)
        self._tick()
        self._timer.start()

    def _write(self, field):  # writes one field's file (worker thread) -> (seconds taken, planes not found)
        t0 = time.perf_counter()
        with self._lock:
            self._started[field.name] = t0
        try:
            missing = write_field(field, os.path.join(self.folder, field.name), self._maps, self._finder)
            return time.perf_counter() - t0, missing
        finally:
            with self._lock:
                del self._started[field.name]

    def _write_log(self, text):  # adds a line to the compile log file (writer thread; a line that can't be is skipped)
        try:
            with open(self._log_path, "a", encoding="utf-8") as file:
                file.write(text + "\n")
        except OSError:
            pass

    def _tick(self):  # every 250 ms: logs ended files, updates the counts, times and bar
        for field, future in self._ended():
            error = future.exception()
            if error is None:
                seconds, missing = future.result()
                self._durations.append(seconds)
                blank = ""
                if missing:
                    self._n_blank += 1
                    blank = f"   {plural(len(missing), 'plane')} not found, written blank, e.g. {missing[0]}"
                self._log_line(f"{field.name}   {seconds:.1f} s{blank}")
            else:
                self._failure(field.name, error, field.name)
        self._check_memory()
        self._show_progress()
        if self._running and self._n_ended == len(self._fields):
            self._end()

    def _end(self):  # every file has ended: summary, Close button, on_finished
        self._running = False
        self._timer.stop()
        self._executor.shutdown(wait=False)  # every worker is idle by now
        self._t_end = time.perf_counter()
        self._show_progress()  # times shown as final
        stopped, written = self._stopping.is_set(), len(self._durations)
        details = [f"{self._n_blank} with blank planes"] if self._n_blank else []
        details += [f"{self._n_failed} failed"] if self._n_failed else []
        self._log_line(f"{'Stopped' if stopped else 'Finished'}: {written} of {len(self._fields)} files written"
                       + "".join(f", {detail}" for detail in details) + f", in {clock_text(self._t_end - self._t0)}.")
        complete = not stopped and written == len(self._fields)
        if complete:
            self._log_line(f"Batch analyse's image folder is now {self.folder}")
        self._writer.shutdown(wait=True)  # the log file complete before the compile is reported ended
        self._run_ended(complete)
