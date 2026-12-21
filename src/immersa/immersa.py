# immersa.py
# Immersa: finds nuclei and DNA damage foci in 3D confocal stacks in napari. Images are (z, y, x), or (channel, z, y, x)
# with any number of channels: typically up to 4 of 10 x 2160 x 2160; 2D images are analysed as one z slice, and time
# series one timepoint at a time (a .tif's axes are read from its metadata: see immersa_pipeline_tools.py's tif_layout).
# Started by the immersa command, python immersa.py or napari immersa.py (main, group 15; the immersa command itself is
# in __main__.py).
#   Find nuclei:     large blobs above a threshold in one channel                    -> 'Nuclei' labels layer
#   Find foci:       small blobs above a threshold inside the nuclei (or any labels) -> 'Foci' labels layer
#                    (Objects None: in the whole image; with Out of bounds ticked, a focus may carry on past its
#                    object's edge)
#   Pad objects:     nuclei or foci grown by n pixels in y and x, or just the ring;  -> 'Padded' labels layer
#                    touching objects merged (Merge objects ticked)
#   Batch analyse:   a pipeline of the panels above, run on every image in a folder  -> .csv tables of the results
#                    (made in a pipeline window and saved as a file, with data analysis steps that add tables: see
#                    immersa_pipeline_tools.py, imported below), or (Harmony archive ticked) on every field of a
#                    Harmony 5.x archive (or of every archive in a folder), read straight from its planes
#   Harmony compile: a Harmony 5.x archive's planes as one OME-TIFF per field        -> .tiff files in the output
#                    (both Harmony options name plates and wells and leave wells out    folder, then Batch analyse's
#                    with the same layout window: see immersa_harmony_tools.py,         image folder
#                    imported below)
#
# OVERALL FLOW
#   image layer                   --[Find nuclei panel]------> nucleate           --> 'Nuclei' labels layer
#   image (+ labels) layer        --[Find foci panel]--------> findfoci_combined  --> 'Foci' labels layer
#   result labels layer           --[Pad objects panel]------> pad_objects        --> 'Padded' labels layer
#   pipeline file + image folder  --[Batch analyse panel]----> pipeline.BatchRun  --> .csv tables in <image folder>/
#   (or Harmony archives)            (worker threads)                                <pipeline> (archives: in the
#                                                                                    folder harmony.archive_root gives)
#   Harmony archives              --[Harmony compile panel]--> harmony.CompileRun --> .tiff files in the output
#                                    (worker threads)                                folder, then Batch analyse's
#                                                                                    image folder
#
# CONTENTS
#    1. SHARED HELPERS           numba helpers used by more than one analysis: Find nuclei, Find foci, Pad objects
#    2. LAYER INFORMATION        analysis settings stored on layers; reading layers for the analysis
#    3. FIND NUCLEI              nucleate and its steps
#    4. FIND FOCI                findfoci_combined, which runs steps 1-3 below
#    5. FIND FOCI, STEP 1        candidate voxels: background normalisation and threshold
#    6. FIND FOCI, STEP 2        label the candidate voxels into foci
#    7. FIND FOCI, STEP 3        split foci that break into separate peaks at higher thresholds
#    8. PAD OBJECTS              grow each object by n pixels in y and x, or keep only the ring around it; merge
#                                touching objects
#    9. NUMBA WARM-UP            compiles the numba functions at start-up
#   10. FAST LABEL CONTOURS      faster drop-in for napari's contour drawing
#   11. WIDGETS                  the three analysis panels, their dropdowns and headers
#   12. BATCH ANALYSE            the analysis panels as pipeline steps, for immersa_pipeline_tools.py
#   13. SIDE SLIDERS             the z and timepoint sliders as vertical columns left of the image
#   14. CHANNEL LOOKS            each channel's contrast, colour map and gamma, kept as the channel slider moves; an
#                                image's start: channel 0, middle z plane, first timepoint
#   15. RUN                      main(): starts napari with the panels (Batch analyse and Harmony compile from
#                                their own files) and Immersa's icon, opening any images given
#
# Conventions:
#   - functions starting with _ are internal steps; @njit functions are compiled by numba
#   - label masks are uint16, or uint32 when there are 65535 or more objects
#   - the analysis works on 3D (z, y, x) arrays; nucleate, findfoci_combined and pad_objects also take 2D (y, x) ones,
#     analysed as one z slice, and give back a 2D mask
#   - "raster order" is flat index order (z, then y, then x); "runs" are stretches of voxels along x
#   - a "voxel" is a position in the 3D image; a "pixel" is a position within one z slice (y, x), or a distance there
#     (Pad objects' Pixels). The analysis is in voxels and pixels; the layers carry an image's pixel size, where its
#     file (or View image) gives one, as their scale in µm, for napari's scale bar and shape measures (fit_layer_units)
#   - widgets and the viewer are only touched in the main (Qt) thread. Each analysis runs on one thread; Batch analyse
#     runs several images at once, one per worker thread (group 12), so every @njit function is nogil (it lets the
#     other threads run while it works)
#   - this file imports immersa_pipeline_tools.py (as pipeline) and immersa_harmony_tools.py (as harmony); neither
#     imports it: run as a script (python or napari immersa.py), this file is __main__, and importing it would load a
#     second copy with separately compiled numba functions. They get what they use of it as arguments (STEP_TYPES,
#     view_harmony_image, viewer.open: main, group 15); __main__.py only calls main

import os
import sys
# One thread: limits numpy/scipy's BLAS libraries and numba to one thread each. Must run before numpy is first imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
import napari
from magicgui import magicgui
from magicgui.widgets import Label, LineEdit
from magicgui.widgets.bases import ValuedContainerWidget
from qtpy.QtCore import QRegularExpression
from qtpy.QtGui import QRegularExpressionValidator
import numpy as np
import time
import math
import warnings
import threading
from scipy import ndimage  # labelling and dilation for Split nuclei
from numba import njit  # compiles the speed-critical loops (no parallel functions: each call runs on one thread)

from dataclasses import dataclass
from functools import partial

if __package__:  # installed: part of the immersa package
    from . import immersa_pipeline_tools as pipeline  # Batch analyse panel, pipeline window, batch run, its tables
    from . import immersa_harmony_tools as harmony  # Harmony compile panel: Harmony archives -> OME-TIFF files
else:  # run as a script: the files next to it (napari doesn't put this file's folder on the import path)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import immersa_pipeline_tools as pipeline
    import immersa_harmony_tools as harmony


########################################################################################################################
###                                                                                                                  ###
###   1. SHARED HELPERS                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# numba functions used by more than one analysis: Find nuclei, Find foci and Pad objects.
#
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   _grow(full array)                         => copy twice as long
#                                                called by _seed_flood, _fill_holes, _threshold_in_nuclei,
#                                                _flood_out_of_bounds, _contacts
#   _find(parents, x)                         => root of x's set
#                                                called by _fill_holes, _union, _join_pieces, _label_sparse, _join_pairs
#   _union(parents, a, b)                     => a's and b's sets joined (in place)
#                                                called by _label_sparse (group 6) and _join_pairs (group 8)
#   _flood_foci(image, labels, voxels, group starts, unlabelled marker)
#                                             => labels flooded out over each group, in place (groups with fewer
#                                                than 2 labels are skipped)
#                                                called by _split_nuclei, splitfoci3d, _settle_small_pieces
#     1. _heap_push       each labelled voxel (marker) of the group, in raster order => queue
#          |- _smaller       keeps the queue in order (value, then age)
#     2. until the queue is empty: take the brightest voxel off the queue (re-sorted with _smaller), then
#        _heap_push       each unlabelled neighbour, given that voxel's label

@njit(cache=True, nogil=True)
def _grow(a):  # copy of a full array, twice as long
    new = np.empty((2 * a.shape[0],) + a.shape[1:], a.dtype)
    new[:a.shape[0]] = a
    return new

@njit(cache=True, nogil=True)
def _find(group, x):  # union-find: root of x's set, shortening the path on the way
    root = x
    while group[root] != root:
        root = group[root]
    while group[x] != root:
        nxt = group[x]
        group[x] = root
        x = nxt
    return root

@njit(cache=True, nogil=True)
def _flood_foci(image, labels, vox, start, unlabelled):  # seeded watershed: floods labels out, brightest voxels first
    """
    Floods the labelled voxels of each group out into the group's unlabelled voxels, brightest first; labels is changed
    in place. Group f is vox[start[f]:start[f + 1]] (flat indices, raster order); its unlabelled voxels hold
    `unlabelled`.
    Groups never touch, so every voxel flooded into is in the same group. A group with fewer than 2 labels is skipped.
    Gives exactly skimage.segmentation.watershed(-image, markers, mask=group, connectivity=1) (scikit-image 0.26):
    same queue order and tie-breaks.
    """
    z_len, y_len, x_len = labels.shape
    img, out = image.ravel(), labels.ravel()
    steps = np.array([-y_len * x_len, -x_len, -1, 1, x_len, y_len * x_len])  # neighbours: -z, -y, -x, +x, +y, +z
    for f in range(len(start) - 1):
        m = start[f + 1] - start[f]
        heap = np.arange(m)
        value = np.empty(m)
        age = np.empty(m, np.int64)
        index = np.empty(m, np.int64)
        items = lo = hi = 0
        for j in range(start[f], start[f + 1]):  # queue the labelled voxels (markers), in raster order
            i = vox[j]
            if out[i] != unlabelled:
                lo = out[i] if items == 0 else min(lo, out[i])
                hi = max(hi, out[i])
                items = _heap_push(heap, value, age, index, items, -np.float64(np.float32(img[i])), 0, i)
        if lo == hi:  # fewer than 2 different labels
            continue
        counter = 1
        while items > 0:
            top = heap[0]  # take the brightest voxel off the queue
            e_value, e_index = value[top], index[top]
            items -= 1
            heap[0], heap[items] = heap[items], heap[0]
            i = 0
            while True:  # sift the moved entry down
                l, r, smallest = 2 * i + 1, 2 * i + 2, i
                if l < items and _smaller(value, age, heap[l], heap[i]):
                    smallest = l
                if r < items and _smaller(value, age, heap[r], heap[smallest]):
                    smallest = r
                if smallest == i:
                    break
                heap[i], heap[smallest] = heap[smallest], heap[i]
                i = smallest
            ez, ey, ex = e_index // (y_len * x_len), (e_index // x_len) % y_len, e_index % x_len
            inside = (ez > 0, ey > 0, ex > 0, ex < x_len - 1, ey < y_len - 1, ez < z_len - 1)
            for s in range(6):  # label its unlabelled neighbours and queue them (no brighter than this voxel)
                nb = e_index + steps[s]
                if not inside[s] or out[nb] != unlabelled:
                    continue
                counter += 1
                out[nb] = out[e_index]
                items = _heap_push(heap, value, age, index, items, max(-np.float64(np.float32(img[nb])), e_value),
                                   counter, nb)

@njit(cache=True, nogil=True)
def _heap_push(heap, value, age, index, items, v, a, i):  # adds an entry to the flood's binary heap; returns its size
    slot = heap[items]  # heap holds slot numbers into value / age / index
    value[slot], age[slot], index[slot] = v, a, i
    child = items
    while child > 0:
        parent = (child + 1) // 2 - 1
        if not _smaller(value, age, heap[child], heap[parent]):
            break
        heap[child], heap[parent] = heap[parent], heap[child]
        child = parent
    return items + 1

@njit(cache=True, nogil=True)
def _smaller(value, age, a, b):  # heap order: value, then age
    if value[a] != value[b]:
        return value[a] < value[b]
    return age[a] < age[b]

@njit(cache=True, nogil=True)
def _union(parent, a, b):  # joins the sets of a and b; the root is the one with the earliest voxel
    a, b = _find(parent, a), _find(parent, b)
    if a < b:
        parent[b] = a
    elif b < a:
        parent[a] = b


########################################################################################################################
###                                                                                                                  ###
###   2. LAYER INFORMATION                                                                                           ###
###                                                                                                                  ###
########################################################################################################################
# The settings of each result are stored on its own layer, so the napari layer list is the only record: deleting a
# layer deletes its information, and nothing has to be kept in step with the viewer.
#   layer.metadata = {'type': 'nuclei', 'foci' or 'padded', 'parent': image name, 'channel': str,
#                     'analysis': NucleiInfo / FociInfo / PadInfo}
# (a padded layer takes 'parent' and 'channel' from the layer it padded)
# NucleiInfo / FociInfo / PadInfo also record the layers they used by layer_id(), which survives renaming and doesn't
# keep a deleted layer in memory.
# Labels layers not made by the analysis (drawn, or opened from a file) have no 'type': Pad objects doesn't list them,
# and get_objects checks and converts them before Find foci uses them.
# Batch analyse neither lists nor makes layers (group 12).
# Pixel sizes: napari's .tif reader ignores a file's pixel size, so every layer would be in pixels. fit_layer_units,
# run on each layer just before it joins the layer list (fit_units_on_insert), gives an image layer the pixel size of
# its file (OME or ImageJ metadata: pipeline.pixel_size) or of View image (its metadata['pixel_size']) as its scale,
# its z, y and x axes in µm. It must run before: napari's own handlers of a new layer, which run before any other,
# slice the first layer, fit the view to it and centre the sliders, so a scale set afterwards leaves it drawn at its
# pixel size and blank until a slider moves. napari 0.10 can't show layers in µm and in pixels together, so a layer is
# fitted to those already open: one with no pixel size joining µm layers takes µm units (shown at 1 µm per pixel, with
# a warning), and a pixel size isn't used among layers in pixels (a warning says to close them first). An empty Shapes
# layer in µm gets a scale of 1, so its coordinates, and napari's shape measures (P, A), are in µm. Result layers take
# their source's scale (_add_result).
# An image layer's axes (image_axes) are those of the .tif it was opened from, from the file's OME or ImageJ metadata,
# if the layer's data has the shape tifffile reads; else by its number of dimensions: 2D (y, x), 3D (z, y, x), 4D
# (channel, z, y, x), 5D (timepoint, channel, z, y, x). So a 2D image with channels, which napari shows as a stack with
# one slider, is still analysed by channel. The analysis panels work on one channel of one timepoint: the timepoint the
# viewer shows. Each channel's look (contrast, colour map, gamma) is kept on its layer too (group 14).
#
# FLOW (in call order; called by main)
#   fit_units_on_insert(viewer)                      the layer list's insert replaced on this viewer
#   layer about to be added (any way) -> insert(index, layer)
#     1. fit_layer_units(layer)                        (failing: a warning, the layer added in pixels)
#     2. napari's own insert                           => the layer in the list; napari's and Immersa's handlers run
#   fit_layer_units(layer: the layer about to be added)
#     1. _in_um(each layer already open)               whether the viewer is in µm, in pixels, or empty
#     2. a layer already in µm: done                   (an empty Shapes layer first: scale 1, coordinates in µm)
#     3. an image: _pixel_size(layer)                  => (z, y, x) in µm: its metadata's, else pipeline.pixel_size
#                                                         (its .tif)
#     4. a pixel size, layers in pixels open: warning; else: _spatial_units(layer, size) => its scale and units
#        no pixel size, layers in µm open: _spatial_units(layer, 1s) => µm units (an image: warning)
#          |- image_axes                                  which of the layer's axes are z, y and x
#   => the layer's scale and units (in place)
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   image_axes(image layer)                          => its axes, e.g. 'CZYX' (pipeline.axes_for, once per layer)
#                                                       called by _spatial_units, get_volume, get_objects, _mask_scale,
#                                                       image_changed, _channel_axes, _looks_added, _show_look
#   get_volume(image layer, channel)                 => (z, y, x) array of that channel at the timepoint shown ((y, x)
#                                                       for a 2D image)
#     |- image_axes, _shown_step, _take                 the axes; the viewer's timepoint; that channel and timepoint
#                                                       called by get_objects, find_nuclei_widget, find_foci_widget
#   get_objects(labels layer, image layer, channel)  => uint16 / uint32 labels matching the channel, warning or None
#     1. get_volume                                    the channel, to check the labels' size against
#     2. size and type checked, labels converted       (ValueError if they can't be used)
#     3. scale and position compared with the image    => warning
#                                                       called by find_foci_widget
#   layer_id(layer)                                  => id stored in NucleiInfo / FociInfo / PadInfo
#                                                       called by image_axes and the analysis panels (group 11)
#   NucleiInfo / FociInfo / PadInfo(settings, ids)   => layer.metadata['analysis'] (made by the analysis panels, set
#                                                       by _add_result)

@dataclass(frozen=True)
class NucleiInfo:  # Find nuclei settings, stored on the nuclei layer
    image_id: object        # layer_id() of the image layer
    channel: int
    threshold: int
    min_size: int           # Size range, in voxels: 0 is no limit
    max_size: int
    remove_edges: bool
    split: int = 0          # Split nuclei: 0 off, 1-100 (see _split_nuclei)

@dataclass(frozen=True)
class FociInfo:  # Find foci settings, stored on the foci layer
    image_id: object        # layer_id() of the image layer
    channel: int
    object_id: object       # layer_id() of the labels layer the foci were searched for in (None: Objects None)
    threshold: int
    min_size: int           # Size range, in voxels: 0 is no limit
    max_size: int
    bgnorm: bool            # Background normalise: each object's background subtracted first
    out_of_bounds: bool     # foci carried on outside the objects
    split: int = 100        # Split foci: 0 off, 1-100 (see splitfoci3d)

@dataclass(frozen=True)
class PadInfo:  # Pad objects settings, stored on the padded layer
    object_id: object       # layer_id() of the labels layer that was padded
    pixels: int
    included: bool          # True: objects + padding; False: padding only
    merge: bool = False     # touching objects merged
    contact: int = 1        # Contact (1-100): how much they must touch to merge (group 8)

_layer_axes = {}  # (layer_id, data shape) -> the axes image_axes found: each layer's file is read once

UM = "micrometer"  # µm, as napari (pint) names the unit

def layer_id(layer):  # id that survives renaming: layer.unique_id (napari 0.5+; pyproject.toml asks for 0.6+)
    return layer.unique_id

def fit_units_on_insert(viewer):  # each layer's scale and units fitted (fit_layer_units) before it joins the list
    """
    Every way of adding a layer (File > Open, drag and drop, add_image, append, napari's layer actions such as
    duplicate) goes through the layer list's insert, so this replaces it on this viewer's list only. An 'inserted'
    handler can't do the same: napari calls its own first whatever position the others are connected at (see the
    group's description). If fitting fails, the layer is still added, in pixels, with a warning.
    """
    napari_insert = viewer.layers.insert
    def insert(index, layer):  # fit_layer_units(layer), then napari's insert
        try:
            fit_layer_units(layer)
        except Exception as error:  # never stops a layer being added
            napari.utils.notifications.show_warning(f"{layer.name}: its pixel size couldn't be used ({error})")
        napari_insert(index, layer)
    viewer.layers.insert = insert  # (an instance attribute: napari's list calls insert on itself)

def fit_layer_units(layer):  # a layer about to be added: its scale and units fitted to the viewer's, µm or pixels
    """
    The cases are the group description's. A layer already in µm is only checked for being an empty Shapes layer (e.g.
    one made from a µm image, which copies its scale), so a layer napari inserts again is left as it is. An image's axis
    its file gives no size for is 1 µm. A layer in pixels joining µm layers keeps its scale, in µm units.
    """
    others = [other for other in viewer.layers if other is not layer]
    in_um, in_pixels = any(_in_um(other) for other in others), any(not _in_um(other) for other in others)
    if _in_um(layer):
        if isinstance(layer, napari.layers.Shapes) and layer.nshapes == 0:
            layer.scale = (1.0,) * layer.ndim
        return
    size = _pixel_size(layer) if isinstance(layer, napari.layers.Image) else (None, None, None)
    if any(size):
        if in_pixels:
            napari.utils.notifications.show_warning(
                f"{layer.name}: its pixel size isn't used, as the layers open are in pixels (napari can't show both). "
                f"Close them and open it again to see it in µm")
            return
        scale, units = _spatial_units(layer, size)
        layer.scale, layer.units = scale, units
    elif in_um:
        layer.units = _spatial_units(layer, (1.0, 1.0, 1.0))[1]
        if isinstance(layer, napari.layers.Image):
            napari.utils.notifications.show_warning(f"{layer.name} has no pixel size: it is shown at 1 µm per pixel")

def _in_um(layer):  # whether any of a layer's axes is in µm
    return any(str(unit) == UM for unit in layer.units)

def _pixel_size(layer):  # an image layer's voxel size in µm -> (z, y, x), each None where unknown
    if 'pixel_size' in layer.metadata:  # given with the data (View image)
        return tuple(layer.metadata['pixel_size'])
    path = getattr(layer.source, 'path', None)
    if path and str(path).lower().endswith(pipeline.IMAGE_EXTENSIONS):
        return pipeline.pixel_size(path)
    return (None, None, None)

def _spatial_units(layer, size):  # (scale, units) with size (z, y, x) on the layer's z, y and x axes, in µm
    """
    An image's axes are image_axes'; any other layer's last 3 (or fewer) are taken as z, y, x. Other axes (timepoint,
    channel) keep their scale, in pixels. A size of None is 1.
    """
    try:
        axes = image_axes(layer) if isinstance(layer, napari.layers.Image) else None
    except ValueError:  # not 2D to 5D
        axes = None
    axes = axes or ("ZYX"[-min(layer.ndim, 3):]).rjust(layer.ndim, "-")
    scale, units = list(layer.scale), ['pixel'] * layer.ndim
    for i, axis in enumerate(axes):
        if axis in "ZYX":
            scale[i], units[i] = size["ZYX".index(axis)] or 1.0, UM
    return scale, units

def image_axes(layer):  # an image layer's axes, letters of 'TCZYX' in its data's order (e.g. 'CYX')
    """
    Those of the .tif the layer was opened from, if its data has the shape tifffile reads, else by its number of
    dimensions (pipeline.axes_for). Raises ValueError for data that isn't 2D to 5D.
    """
    key = (layer_id(layer), tuple(layer.data.shape))
    if key not in _layer_axes:
        _layer_axes[key] = pipeline.axes_for(getattr(layer.source, 'path', None), layer.data.shape)
    return _layer_axes[key]

def get_volume(layer, channel):  # one channel of an image layer: (z, y, x), or (y, x) for a 2D image
    """
    channel: its place on the C axis (ignored if the image has none). A time series gives the timepoint the viewer
    shows. Raises ValueError for an image that isn't 2D to 5D.
    """
    axes = image_axes(layer)
    return _take(layer.data, axes, channel, _shown_step(layer, axes, 'T'))

def _shown_step(layer, axes, letter):  # the step the viewer shows on an image layer's axis 'T' or 'C' (0 if none)
    if letter not in axes:
        return 0
    i = axes.index(letter)
    position = layer.world_to_data(viewer.dims.point)  # the viewer's position, in the layer's data coordinates
    return int(np.clip(round(float(position[i])), 0, layer.data.shape[i] - 1))

def _take(data, axes, channel, timepoint):  # one channel of one timepoint: the Z, Y and X axes left
    return data[tuple(timepoint if a == 'T' else channel if a == 'C' else slice(None) for a in axes)]

def get_objects(objects_layer, image_layer, channel):  # labels layer -> checked uint16/uint32 labels for Find foci
    """
    Returns (labels the same shape as the channel, uint16 or uint32 for 65535+ objects; warning message or None).
    Converts: multiscale -> full resolution; labels the image's own shape (e.g. one set per channel) -> those of the
    selected channel (and the timepoint shown); other integer types -> uint16 / uint32 (so numba needn't compile new
    versions); if any label is above 1,000,000, all are renumbered 1, 2, 3, ... in the same order (some arrays are as
    long as the largest label).
    Raises ValueError, with a message for the user, if the size doesn't match or the labels aren't whole numbers >= 0.
    The warning is returned if the layer is scaled or placed differently from the image (objects may not line up).
    """
    volume_shape = tuple(get_volume(image_layer, channel).shape)
    data = objects_layer.data
    if getattr(objects_layer, 'multiscale', False):
        data = data[0]
    size = lambda shape: ' x '.join(map(str, shape))
    if data.ndim > len(volume_shape) and tuple(data.shape) == tuple(image_layer.data.shape):
        axes = image_axes(image_layer)  # only the selected channel's (and timepoint's) labels
        data = _take(data, axes, channel, _shown_step(image_layer, axes, 'T'))
    elif data.ndim > len(volume_shape) and data.ndim == image_layer.data.ndim:
        raise ValueError(f"'{objects_layer.name}' ({size(data.shape)}) is not the same size as '{image_layer.name}' "
                         f"({size(image_layer.data.shape)}). Choose objects made for this image.")
    elif tuple(data.shape) != volume_shape:
        raise ValueError(f"'{objects_layer.name}' ({size(data.shape)}) is not the same size as channel {channel} of "
                         f"'{image_layer.name}' ({size(volume_shape)}). Choose objects made for this image.")
    data = np.asarray(data)  # reads lazily loaded (dask, zarr) labels into memory
    if data.dtype.kind == 'b':
        data = data.astype(np.uint8)
    if data.dtype.kind not in 'iu':
        raise ValueError(
            f"'{objects_layer.name}' holds {data.dtype} values: objects must be numbered with whole numbers.")
    if data.dtype != np.uint16:  # uint16 needs no checks: never negative, never above 65535
        lowest, highest = int(data.min()), int(data.max())
        if lowest < 0:
            raise ValueError(f"'{objects_layer.name}' has negative object numbers (down to {lowest}). Objects must be "
                             f"numbered 1, 2, 3, ... with 0 for the background.")
        if highest > 1_000_000:
            # labels in use: only the starts of runs of equal values need sorting, not every voxel. 0 stays background
            flat = data.ravel()
            run_starts = np.flatnonzero(flat[1:] != flat[:-1]) + 1
            in_use = np.union1d(np.array([0, flat[0]], dtype=flat.dtype), flat[run_starts])
            highest = len(in_use) - 1
            data = np.searchsorted(in_use, flat).reshape(data.shape)  # renumbered 1, 2, 3, ... in the same order
        data = data.astype(np.uint16 if highest < 65535 else np.uint32, copy=False)

    # the objects only line up with the image if napari places both the same way
    warning = None
    o_scale, o_translate = np.asarray(objects_layer.scale)[-3:], np.asarray(objects_layer.translate)[-3:]
    i_scale, i_translate = np.asarray(image_layer.scale)[-3:], np.asarray(image_layer.translate)[-3:]
    if not (np.allclose(o_scale, i_scale) and np.allclose(o_translate, i_translate)):
        warning = (f"'{objects_layer.name}' is scaled or placed differently from '{image_layer.name}' in the viewer, "
                   f"so its objects may not line up with the image. Foci were found voxel by voxel, ignoring this.")
    return np.ascontiguousarray(data), warning


########################################################################################################################
###                                                                                                                  ###
###   3. FIND NUCLEI                                                                                                 ###
###                                                                                                                  ###
########################################################################################################################
# Nuclei are the 6-connected blobs of voxels above the threshold. Instead of labelling the whole image, seeds are taken
# on a sparse grid (every z slice, every n-th voxel in y and x) and each nucleus is flooded out from a seed, so the
# background is only looked at on the grid. The result equals labelling the whole thresholded image, for every nucleus
# with a seed in it (the grid step is chosen so that every roughly round nucleus of at least min_size has one). The Size
# range is min_size - max_size, where 0 means no limit; a small min_size makes the grid finer, down to every voxel.
#
# FLOW (in call order; "=>" is what each step passes on)
#   nucleate(image channel, settings)
#     1. _seed_flood(image)                          => runs, starts and first voxel of each blob >= min_size
#          |- _grow                                     enlarges the runs / stack arrays when full
#        the blobs numbered 1, 2, ... in raster order of their first voxel => label
#     2. _paint_runs(mask, runs, starts, label)      => mask with the nuclei painted in
#     3. _fill_holes(mask, runs, starts, label)      => mask with holes filled (in place), hole runs, hole starts
#          |- _find                                     joins the gaps of neighbouring rows
#          |- _grow
#     4. only if Split > 0:
#        _split_nuclei(image, mask, runs, starts, label) => mask with touching nuclei split, whether any were
#          |- ndimage.label                             pieces above the second threshold
#          |- ndimage.binary_dilation                   seed voxels next to unlabelled ones
#          |- _flood_foci                               seeds flooded back over the nucleus
#     5. max size / edge test, kept nuclei renumbered 1, 2, ...:
#          none split: _run_sizes(runs) + _run_sizes(hole runs) => sizes; edges from the runs
#                      _paint_runs(mask, runs) and _paint_runs(mask, hole runs) => repainted mask
#          some split: sizes and edges counted from the mask's voxels => relabelled mask
#   => nuclei label mask (uint16 / uint32)

def nucleate(image, threshold=200, min_size=3000, max_size=0, remove_edges=False, split=0):  # image -> nuclei mask
    """
    Finds the nuclei in a 3D image (a 2D image is taken as one z slice, and its mask given back 2D). Returns a label
    mask (uint16, or uint32 for 65535+ nuclei) with the nuclei numbered 1, 2, ... in raster order of their first voxel
    (as cc3d numbers them).
        threshold     voxels above it can be nucleus
        min_size      smallest nucleus in voxels (also the smallest piece that counts as a seed when splitting);
                      0: no limit
        max_size      largest nucleus in voxels, holes included; 0 (or inf): no limit
        remove_edges  drop nuclei touching the y/x edges of the image
        split         0 off, 1-100 splits touching nuclei (see _split_nuclei)
    The seed grid's step in y and x is the largest that can't miss a roughly round nucleus of min_size voxels (1, every
    voxel, when min_size < 2 * pi * z_len: 63 for 10 slices). Max size and edges are tested after splitting, so
    touching nuclei are tested one by one.
    """
    if np.ndim(image) == 2:  # 2D: a stack of one z slice
        return nucleate(np.asarray(image)[np.newaxis], threshold, min_size, max_size, remove_edges, split)[0]
    image = np.ascontiguousarray(image)
    z_len, y_len, x_len = image.shape
    min_size = max(1, int(min_size))  # 0 (no limit) is the same as 1: every blob has a voxel
    # a nucleus's biggest slice has at least min_size / z_len voxels; a disc of that area (radius r) always holds a
    # grid voxel if step <= r * sqrt(2). Long thin nuclei can still be missed (divide step by sqrt(aspect ratio))
    step = max(1, int(math.floor(math.sqrt(2 * min_size / (math.pi * z_len)))))
    max_size = int(max_size) if max_size and np.isfinite(max_size) else np.iinfo(np.int64).max  # 0: no limit
    visited = np.zeros(image.size, dtype=np.uint8)  # numpy's zeros: memory is only set up where it is used
    # 1-2. flood the blobs from the seeds and paint them (max size and edges are tested at the end)
    runs, starts, first = _seed_flood(image, threshold, int(step), int(min_size), visited)
    n_found = len(first)
    out = np.zeros(image.shape, dtype=np.uint16 if n_found < 65535 else np.uint32)
    if n_found == 0:
        return out
    label = np.empty(n_found, dtype=out.dtype)
    label[np.argsort(first)] = np.arange(1, n_found + 1)  # numbered in raster order of their first voxel
    _paint_runs(out, runs, starts, label)
    # 3. fill holes
    hole_runs, hole_starts = _fill_holes(out, runs, starts, label)

    # 4. split touching nuclei
    split_any = False
    if split:
        out, split_any = _split_nuclei(image, out, runs, starts, label, threshold, min_size, split)
    if not split_any:
        # 5a. size (holes included) and edge test from the runs (holes never touch the image edge)
        sizes = _run_sizes(runs, starts) + _run_sizes(hole_runs, hole_starts)
        rows = runs[:, 0] // x_len
        y = rows % y_len
        on_edge = (y == 0) | (y == y_len - 1) | (runs[:, 1] == 0) | (runs[:, 2] == x_len - 1)
        touches = np.bincount(np.repeat(np.arange(n_found), np.diff(starts)), weights=on_edge, minlength=n_found) > 0
        keep = (sizes <= max_size) & ~(remove_edges & touches)
        if keep.all():
            return out
        # repaint: kept nuclei renumbered 1, 2, ... (still in raster order), the others cleared
        order = np.argsort(first)
        new_label = np.zeros(n_found, dtype=np.int64)
        kept_in_order = order[keep[order]]
        new_label[kept_in_order] = np.arange(1, len(kept_in_order) + 1)
        new_label = new_label.astype(out.dtype)
        _paint_runs(out, runs, starts, new_label)
        _paint_runs(out, hole_runs, hole_starts, new_label)
        # (the type was chosen from the blobs found: back to uint16 if fewer than 65535 are kept, as the header says)
        return out.astype(np.uint16) if len(kept_in_order) < 65535 and out.dtype != np.uint16 else out

    # 5b. some nuclei were split: size and edge test from the mask's voxels
    voxels = np.flatnonzero(out)  # every nucleus voxel, holes included, in raster order
    flat = out.ravel()
    labels = flat[voxels].astype(np.int64)
    n_ids = int(labels.max()) if len(labels) else 0
    sizes = np.bincount(labels, minlength=n_ids + 1)
    vy, vx = (voxels // x_len) % y_len, voxels % x_len
    touches = np.zeros(n_ids + 1, dtype=bool)
    touches[labels[(vy == 0) | (vy == y_len - 1) | (vx == 0) | (vx == x_len - 1)]] = True
    keep = (sizes > 0) & (sizes <= max_size) & ~(remove_edges & touches)
    keep[0] = False
    # kept nuclei renumbered 1, 2, ... in raster order of their first voxel: only the starts of runs of equal labels
    # need sorting, not every voxel (a label's first voxel starts a run)
    ids, first_index = np.unique(labels[np.flatnonzero(np.diff(labels, prepend=-1))], return_index=True)
    ids_in_order = ids[np.argsort(first_index)]
    kept_in_order = ids_in_order[keep[ids_in_order]]
    new_label = np.zeros(n_ids + 1, dtype=out.dtype)
    new_label[kept_in_order] = np.arange(1, len(kept_in_order) + 1)
    flat[voxels] = new_label[labels]
    return out.astype(np.uint16) if len(kept_in_order) < 65535 and out.dtype != np.uint16 else out  # (as in 5a)

@njit(cache=True, nogil=True)
def _seed_flood(img, threshold, n, min_size, visited):  # grid seeds -> runs of each blob
    """
    Floods every 6-connected blob above the threshold that holds a seed (grid of step n in y and x, every z slice).
    Fills one run along x at a time, then queues the matching stretches of the 4 neighbouring rows (y +-1, z +-1), so
    memory is read in order. Blobs below min_size are dropped (their voxels stay marked in visited); max size and the
    edges are tested by nucleate, after splitting.
    Returns (runs: rows of (flat index of the row start, first x, last x); starts: blob c is
    runs[starts[c]:starts[c + 1]]; the first voxel of each blob).
    """
    z_len, y_len, x_len = img.shape
    yx = y_len * x_len
    flat = img.ravel()
    runs = np.empty(3 * 65536, np.int64)  # flat: 3 values per run
    n_runs = 0
    stack = np.empty(4096, np.int64)  # (row, x) pairs still to fill from
    comp_start = np.empty(1024, np.int64)
    comp_first = np.empty(1024, np.int64)
    n_comp = 0
    for z in range(z_len):
        for y in range(0, y_len, n):
            for x in range(0, x_len, n):
                s = z * yx + y * x_len + x
                if visited[s] != 0 or not flat[s] > threshold:
                    continue
                # a new blob: flood it from this seed
                start = n_runs
                size = 0
                first = s
                stack[0], stack[1], sp = z * y_len + y, x, 2
                while sp > 0:
                    sp -= 2
                    row, sx = stack[sp], stack[sp + 1]
                    base = row * x_len
                    if visited[base + sx] != 0:
                        continue
                    x0 = sx  # extend the run left and right
                    while x0 > 0 and visited[base + x0 - 1] == 0 and flat[base + x0 - 1] > threshold:
                        x0 -= 1
                    x1 = sx
                    while x1 < x_len - 1 and visited[base + x1 + 1] == 0 and flat[base + x1 + 1] > threshold:
                        x1 += 1
                    visited[base + x0:base + x1 + 1] = 1
                    if 3 * n_runs + 3 > runs.size:
                        runs = _grow(runs)
                    runs[3 * n_runs], runs[3 * n_runs + 1], runs[3 * n_runs + 2] = base, x0, x1
                    n_runs += 1
                    size += x1 - x0 + 1
                    if base + x0 < first:
                        first = base + x0
                    rz, ry = row // y_len, row % y_len
                    for k in range(4):  # the neighbouring rows: y - 1, y + 1, z - 1, z + 1
                        if k == 0:
                            if ry == 0:
                                continue
                            nrow = row - 1
                        elif k == 1:
                            if ry == y_len - 1:
                                continue
                            nrow = row + 1
                        elif k == 2:
                            if rz == 0:
                                continue
                            nrow = row - y_len
                        else:
                            if rz == z_len - 1:
                                continue
                            nrow = row + y_len
                        nbase = nrow * x_len
                        xx = x0
                        while xx <= x1:  # queue the start of each stretch of that row still to fill
                            while xx <= x1 and not (visited[nbase + xx] == 0 and flat[nbase + xx] > threshold):
                                xx += 1
                            if xx > x1:
                                break
                            if sp + 2 > stack.size:
                                stack = _grow(stack)
                            stack[sp], stack[sp + 1], sp = nrow, xx, sp + 2
                            while xx <= x1 and visited[nbase + xx] == 0 and flat[nbase + xx] > threshold:
                                xx += 1
                if size < min_size:
                    n_runs = start  # drop it
                    continue
                if n_comp == comp_start.size:
                    comp_start, comp_first = _grow(comp_start), _grow(comp_first)
                comp_start[n_comp] = start
                comp_first[n_comp] = first
                n_comp += 1
    starts = np.empty(n_comp + 1, np.int64)
    starts[:n_comp] = comp_start[:n_comp]
    starts[n_comp] = n_runs
    return runs[:3 * n_runs].reshape(n_runs, 3), starts, comp_first[:n_comp].copy()

@njit(cache=True, nogil=True)
def _paint_runs(out, runs, starts, label):  # writes label[c] into every run of object c
    flat = out.ravel()
    for c in range(len(starts) - 1):
        for r in range(starts[c], starts[c + 1]):
            flat[runs[r, 0] + runs[r, 1]:runs[r, 0] + runs[r, 2] + 1] = label[c]

@njit(cache=True, nogil=True)
def _fill_holes(out, runs, starts, label):  # fills holes in each object, slice by slice; returns the hole runs
    """
    Background pixels an object encloses in a z slice become part of it. Done in 2D because a dim nucleolus often
    reaches the top or bottom slice, so in 3D it would count as open to the outside.
    Works on runs: in each row of the object's box, the gaps between its runs are joined to the overlapping gaps in the
    rows above and below. Gaps joined to the box edge are outside; the rest are holes and are filled.
    Returns the hole runs and where each object's hole runs start (as _seed_flood's runs and starts).
    """
    z_len, y_len, x_len = out.shape
    flat = out.ravel()
    n_obj = len(starts) - 1
    hole_runs = np.empty((1024, 3), np.int64)
    n_holes = 0
    hole_starts = np.empty(n_obj + 1, np.int64)
    for c in range(n_obj):
        hole_starts[c] = n_holes
        lab = label[c]
        r0, m = starts[c], starts[c + 1] - starts[c]
        rows = runs[r0:r0 + m, 0] // x_len  # z * y_len + y of each run
        order = np.argsort(rows * x_len + runs[r0:r0 + m, 1])  # by slice, row, then x
        k = 0
        while k < m:  # one z slice at a time
            z = rows[order[k]] // y_len
            k2 = k  # this slice's runs are order[k:k2]
            bx0, bx1 = x_len, -1
            while k2 < m and rows[order[k2]] // y_len == z:
                bx0 = min(bx0, runs[r0 + order[k2], 1])
                bx1 = max(bx1, runs[r0 + order[k2], 2])
                k2 += 1
            by0, by1 = rows[order[k]] % y_len, rows[order[k2 - 1]] % y_len
            h = by1 - by0 + 1
            if h >= 3 and bx1 - bx0 >= 2:  # too small to hold a hole otherwise
                # the gaps of each row: (first x, last x, row); those on the edge of the box are outside
                cap = (k2 - k) + h
                gx0 = np.empty(cap, np.int64); gx1 = np.empty(cap, np.int64); grow = np.empty(cap, np.int64)
                gout = np.zeros(cap, np.bool_)
                row_start = np.empty(h + 1, np.int64)
                n_g = 0
                kk = k
                for i in range(h):
                    row_start[i] = n_g
                    y = by0 + i
                    cur = bx0  # first x not yet covered in this row
                    while kk < k2 and rows[order[kk]] % y_len == y:
                        rx0, rx1 = runs[r0 + order[kk], 1], runs[r0 + order[kk], 2]
                        if rx0 > cur:
                            gx0[n_g], gx1[n_g], grow[n_g] = cur, rx0 - 1, i
                            gout[n_g] = i == 0 or i == h - 1 or cur == bx0
                            n_g += 1
                        cur = max(cur, rx1 + 1)
                        kk += 1
                    if cur <= bx1:  # the rest of the row reaches the right edge of the box
                        gx0[n_g], gx1[n_g], grow[n_g] = cur, bx1, i
                        gout[n_g] = True
                        n_g += 1
                row_start[h] = n_g
                parent = np.arange(n_g)
                for i in range(h - 1):  # join the gaps that overlap in neighbouring rows
                    p, q = row_start[i], row_start[i + 1]
                    while p < row_start[i + 1] and q < row_start[i + 2]:
                        if gx0[p] <= gx1[q] and gx0[q] <= gx1[p]:
                            ra, rb = _find(parent, p), _find(parent, q)
                            if ra != rb:
                                parent[rb] = ra
                        if gx1[p] < gx1[q]:
                            p += 1
                        else:
                            q += 1
                root_out = np.zeros(n_g, np.bool_)
                for g in range(n_g):
                    if gout[g]:
                        root_out[_find(parent, g)] = True
                for g in range(n_g):  # holes: fill their background pixels (other objects are left alone)
                    if root_out[_find(parent, g)]:
                        continue
                    row_base = (z * y_len + by0 + grow[g]) * x_len
                    x = gx0[g]
                    while x <= gx1[g]:
                        if flat[row_base + x] != 0:
                            x += 1
                            continue
                        x_first = x
                        while x <= gx1[g] and flat[row_base + x] == 0:
                            flat[row_base + x] = lab
                            x += 1
                        if n_holes == hole_runs.shape[0]:
                            hole_runs = _grow(hole_runs)
                        hole_runs[n_holes, 0], hole_runs[n_holes, 1], hole_runs[n_holes, 2] = row_base, x_first, x - 1
                        n_holes += 1
            k = k2
    hole_starts[n_obj] = n_holes
    return hole_runs[:n_holes], hole_starts

def _split_nuclei(image, out, runs, starts, label, threshold, min_size, strength):  # splits touching nuclei, in place
    """
    Each nucleus gets a second threshold, (strength / 100)^2 of the way from the threshold to its brightest voxel
    (squared so low settings are finely spaced: 10 -> 1%, 30 -> 9%, 50 -> 25%, 70 -> 49%). Its pieces above that with at
    least min_size voxels are seeds; with 2 or more, the seeds are flooded back out over the whole nucleus
    (_flood_foci).
    The first piece keeps the nucleus's label, the others get new labels after the largest.
    Returns (out, a uint32 copy if the labels outgrow uint16; whether any nucleus was split).
    """
    z_len, y_len, x_len = out.shape
    fraction = (int(strength) / 100) ** 2
    n_obj = len(starts) - 1
    owner = np.repeat(np.arange(n_obj), np.diff(starts))
    rows = runs[:, 0] // x_len
    lo = np.full((n_obj, 3), np.iinfo(np.int64).max, dtype=np.int64)
    hi = np.full((n_obj, 3), -1, dtype=np.int64)
    for axis, first_end, last_end in ((0, rows // y_len, rows // y_len), (1, rows % y_len, rows % y_len),
                                      (2, runs[:, 1], runs[:, 2])):
        np.minimum.at(lo[:, axis], owner, first_end)  # the box of each nucleus (holes are inside it)
        np.maximum.at(hi[:, axis], owner, last_end)
    six = ndimage.generate_binary_structure(3, 1)
    next_label = int(label.max()) + 1
    any_split = False
    for c in range(n_obj):
        box = tuple(slice(lo[c, k], hi[c, k] + 1) for k in range(3))
        inside = out[box] == label[c]
        img = np.ascontiguousarray(image[box])
        top = float(img[inside].max())
        second = threshold + fraction * (top - threshold)
        pieces, n_pieces = ndimage.label(inside & (img > second), structure=six)
        if n_pieces < 2:
            continue
        sizes = np.bincount(pieces.ravel(), minlength=n_pieces + 1)
        sizes[0] = 0
        seeds = np.flatnonzero(sizes >= min_size)
        if len(seeds) < 2:
            continue
        # flood the seeds over the nucleus: seeds 1, 2, ..., the rest of the nucleus unlabelled, outside it 0
        unlabelled = 65535
        seed_id = np.zeros(n_pieces + 1, dtype=np.uint16)
        seed_id[seeds] = np.arange(1, len(seeds) + 1)
        local = np.where(inside, unlabelled, 0).astype(np.uint16)
        s = seed_id[pieces]
        local[s > 0] = s[s > 0]
        # only unlabelled voxels and the seed voxels next to them need flooding (same result, far less work)
        todo = local == unlabelled
        vox = np.flatnonzero(todo | ((local > 0) & ndimage.binary_dilation(todo, structure=six)))
        _flood_foci(img, local, vox, np.array([0, len(vox)], dtype=np.int64), unlabelled)
        vox = np.flatnonzero(inside)
        piece = local.ravel()[vox].astype(np.int64)
        piece[piece == unlabelled] = 1  # safeguard: any voxel not reached (normally none) goes to the first piece
        new = np.empty(len(seeds) + 1, dtype=np.int64)
        new[1] = label[c]
        new[2:] = np.arange(next_label, next_label + len(seeds) - 1)
        next_label += len(seeds) - 1
        if next_label - 1 >= np.iinfo(out.dtype).max and out.dtype == np.uint16:
            out = out.astype(np.uint32)
        out[box][inside] = new[piece]
        any_split = True
    return out, any_split

def _run_sizes(runs, starts):  # number of voxels in each object's runs
    owner = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    return np.bincount(owner, weights=runs[:, 2] - runs[:, 1] + 1, minlength=len(starts) - 1).astype(np.int64)


########################################################################################################################
###                                                                                                                  ###
###   4. FIND FOCI                                                                                                   ###
###                                                                                                                  ###
########################################################################################################################
# Foci are the 6-connected blobs above the foci threshold inside the objects (nuclei, or any labels layer), split where
# they break into separate peaks as the threshold is raised. With Objects None, the whole image is one object: its
# background (Background normalise) is the whole image's median without its foci. It is a mask of ones made for the
# search (2 bytes a voxel, let go after), as the steps read the objects voxel by voxel; nothing is added to the viewer.
# Works on the list of candidate voxels (the "candidates": flat indices, ascending, of the voxels above the threshold
# inside an object) rather than whole images: the only whole images made are the background normalised image (reused
# between clicks), the final mask, with Objects None the mask of ones, and with Out of bounds a byte a voxel marking the
# outside voxels taken (_add_out_of_bounds). The Size range is min_size - max_size, where 0 means no limit. min_size is
# tested before splitting (and on each piece); max_size only after, since touching foci can be over it until they are
# split. With Out of bounds, a focus found inside an object carries on into the voxels outside every object, and its
# size is that of the whole focus; splitting can leave a piece wholly outside the objects, which is kept (it belongs to
# a focus found inside one). Split (0-100) sets how deep a dip between two peaks must be to split a focus there
# (group 7); 0 skips splitting.
#
# FLOW (in call order; "=>" is what each step passes on)
#   findfoci_combined(image channel, objects labels from get_objects (None: the whole image), settings)
#     0. objects None: a mask of ones                    => the whole image as object 1
#     1. candidate voxels (group 5):
#          bgnorm on:  background_medians(image, objects)                 => background of each object (median
#                                                                            without its foci), object voxel count
#                      _normalise_and_threshold(image, objects, medians)  => normalised image (float32), candidate
#                                                                            voxels, their values, max
#          bgnorm off: _threshold_in_nuclei(image, objects)               => candidate voxels, their values, max
#          only if out_of_bounds:
#                      _add_out_of_bounds(image, objects, candidates)     => candidates and values with the outside
#                                                                            voxels added, the outside voxels, their
#                                                                            values (bgnorm on: written to the
#                                                                            normalised image)
#     2. labelling (group 6):
#          _label_foci(candidate voxels)                 => focus of each candidate (0: below min_size), sizes
#     3. splitting (group 7):
#          split > 0: splitfoci3d(image from 1, foci from 2, max) => foci label mask
#          split 0:   foci from 2 written to a mask as they are   => foci label mask
#                       |- _check_foci_count                         warns if there are more than 10,000 foci
#     4. only if max_size is set and a focus is over it:
#        _drop_large_foci(mask, focus voxels)            => mask without the foci over max_size, renumbered
#   => foci label mask (uint16 / uint32)

# the background normalised image, reused between clicks (writing new memory is slower). One per thread, as Batch
# analyse finds foci in several images at once: .image is the calling thread's, unset until its first use
_normalised = threading.local()

def findfoci_combined(image, objects, threshold=200, min_size=50, max_size=0,  # image + objects -> foci mask
                      bgnorm=True, out_of_bounds=False, split=100):
    """
    Finds the foci inside the objects in `objects` (any labels the same shape as image, see get_objects; None: the
    whole image as one object). With bgnorm, each object's background (its median without its foci, see
    background_medians) is subtracted from its voxels first. With out_of_bounds, foci carry on outside the objects (see
    _add_out_of_bounds), and the sizes are of whole foci. min_size and max_size are in voxels, 0 for no limit. split: 0
    no splitting (step 3 is skipped), 1-100 how deep a dip between two peaks must be for a focus to be split there (see
    splitfoci3d); 100 splits at every dip.
    Returns the foci label mask (uint16, or uint32 for 65535+ foci). A 2D image and objects are taken as one z slice,
    and the mask given back 2D. Raises ValueError if the objects and the image aren't the same shape.
    """
    if objects is None:  # Objects None: the whole image is object 1 (uint16, as get_objects gives: no new compiling)
        objects = np.ones(np.shape(image), np.uint16)
    if np.shape(objects) != np.shape(image):  # the numba functions read both images voxel by voxel
        raise ValueError(f"the objects ({' x '.join(map(str, np.shape(objects)))}) and the image channel "
                         f"({' x '.join(map(str, np.shape(image)))}) are not the same size")
    if np.ndim(image) == 2:  # 2D: a stack of one z slice
        return findfoci_combined(np.asarray(image)[np.newaxis], np.asarray(objects)[np.newaxis], threshold, min_size,
                                 max_size, bgnorm, out_of_bounds, split)[0]
    image, objects = np.ascontiguousarray(image), np.ascontiguousarray(objects)
    min_size = max(1, int(min_size))  # 0 (no limit) is the same as 1: every focus has a voxel

    # step 1: candidate voxels inside an object (with out_of_bounds, and the outside voxels their foci carry on into),
    # their values, and the max of the image the foci are found in
    if bgnorm:
        medians, n_nucleus_voxels = background_medians(image, objects, threshold, min_size, out_of_bounds)
        search_image = getattr(_normalised, 'image', None)
        if search_image is None or search_image.shape != image.shape:
            search_image = _normalised.image = None  # let go of the old one first
            search_image = _normalised.image = np.empty(image.shape, dtype=np.float32)
        voxels, values, top = _normalise_and_threshold(image, objects, medians, threshold, search_image,
                                                       n_nucleus_voxels)
    else:
        medians = np.zeros(1)  # not used: nothing is subtracted
        search_image = image
        voxels, values, top = _threshold_in_nuclei(image, objects, threshold)
    if out_of_bounds:
        voxels, values, outside, outside_values = _add_out_of_bounds(image, objects, medians, bgnorm, threshold, voxels,
                                                                     values)
        if bgnorm:
            search_image.ravel()[outside] = outside_values  # their normalised values (splitting reads them from it)

    # step 2: label into foci, drop those below min_size and renumber the rest 1, 2, ... in the same order
    labels, sizes = _label_foci(voxels, image.shape, min_size)
    if len(sizes) == 1:
        return np.zeros(image.shape, dtype=np.uint16)
    keep = labels > 0

    # step 3: split
    if split:
        foci = splitfoci3d(search_image, voxels[keep], labels[keep], values[keep], sizes, top, threshold=threshold,
                           min_size=min_size, split=split)
    else:  # no splitting: the foci as labelled
        _check_foci_count(len(sizes) - 1)
        foci = np.zeros(image.shape, dtype=np.uint16 if len(sizes) - 1 < 65535 else np.uint32)
        foci.ravel()[voxels[keep]] = labels[keep]

    # step 4: drop the foci over max_size (only possible if a focus was over it before splitting: pieces are smaller)
    if max_size and sizes.max() > max_size:
        foci = _drop_large_foci(foci, voxels[keep], max_size)
    return foci

def _check_foci_count(n_foci):  # warns if there are more than 10,000 foci (the settings likely don't suit the image)
    if n_foci > 10000:
        warnings.warn(f"Find foci: {n_foci:,} foci found, more than 10,000. Check the threshold and min size suit this "
                      f"image.", stacklevel=3)

def _drop_large_foci(mask, voxels, max_size):  # clears the foci over max_size, renumbering the rest (in place)
    """
    voxels: every focus voxel (flat indices). The foci left are renumbered 1, 2, ... in the same order.
    Returns the mask, as uint16 if fewer than 65535 foci are left.
    """
    flat = mask.ravel()
    ids = flat[voxels].astype(np.int64)
    sizes = np.bincount(ids)
    kept = np.flatnonzero((sizes > 0) & (sizes <= max_size))
    kept = kept[kept > 0]
    if len(kept) == np.count_nonzero(sizes[1:]):  # none over max_size
        return mask
    remap = np.zeros(len(sizes), dtype=np.int64)
    remap[kept] = np.arange(1, len(kept) + 1)
    flat[voxels] = remap[ids]
    return mask.astype(np.uint16) if len(kept) < 65535 and mask.dtype != np.uint16 else mask


########################################################################################################################
###                                                                                                                  ###
###   5. FIND FOCI, STEP 1: CANDIDATE VOXELS                                                                         ###
###                                                                                                                  ###
########################################################################################################################
# Lists the voxels above the threshold inside an object, with their values. With background normalisation, each
# object's background level is subtracted first, so the threshold is relative to each object's background, not absolute.
# The background level is found in two rounds. Round 1 takes each object's median and finds the foci above it as Find
# foci steps 1-2 do (6-connected, at least min_size voxels, not split; max_size isn't tested, as touching foci can be
# over it until they are split). Round 2 takes the median again without those foci voxels, so an object with many or
# large foci doesn't get a raised background. An object whose voxels are all foci keeps its round 1 median.
# With Out of bounds, the candidates also take in the voxels outside every object (label 0) that their foci carry on
# into: above the threshold (less the background of the object they came from), and joined to a candidate through
# such voxels. Voxels of another object are never added this way: they are candidates by their own object's threshold.
#
# FLOW (in call order; called by findfoci_combined)
#   bgnorm on:
#     1. background_medians(image, objects)                    => background of each object, object voxel count
#          1. round 1 medians:
#               uint8 / uint16 image: _object_histograms       => per-object histograms (one pass over the image)
#                                     _histogram_quantiles     => medians, object voxel counts
#               other images, or histograms over 128 MB:
#                                     _group_by_label(objects) => object voxels grouped by object, and their values
#                                     _sorted_medians          => medians (np.percentile per object), counts
#          2. _above_background(image, objects, medians)       => object voxels above their median + threshold
#             only if out_of_bounds:
#             _add_out_of_bounds(those voxels)                 => with the outside voxels their foci carry on into
#          3. _label_foci(those voxels)                        => round 1 foci (group 6), their voxels in objects;
#                                                                 none: round 1 medians kept
#          4. round 2 medians, without the foci voxels:
#               histograms: _remove_from_histograms(foci voxels), _histogram_quantiles
#               sorting:    foci voxels dropped from the grouped values, _sorted_medians
#     2. _normalise_and_threshold(image, objects, round 2 medians) => normalised image (float32), candidates, values,
#                                                                     max
#   bgnorm off:
#     1-2. _threshold_in_nuclei(image, objects)                => candidates, values, image max
#          |- _grow                                               enlarges the lists when full
#   then, only if out_of_bounds:
#     3. _add_out_of_bounds(image, objects, candidates)        => candidates and values with the outside voxels added,
#                                                                 the outside voxels, their values (bgnorm on:
#                                                                 written to the normalised image)
#          |- _flood_out_of_bounds                                floods out from the candidates (breadth first)
#               |- _grow                                          enlarges the queue and values when full
#   => candidates (as group 4 defines them) and their values; the max of the image the foci are found in (bgnorm on:
#      the normalised image, float32)

def background_medians(image, objects, threshold, min_size,  # each object's median without its foci (two rounds)
                       out_of_bounds=False):
    """
    Returns (background of each object, indexed by label, 0 for unused labels; number of object voxels). Medians are
    exactly np.percentile's (50). With out_of_bounds, round 1's foci carry on outside the objects as in Find foci, so
    min_size is tested on whole foci.
    """
    n_labels = int(objects.max())
    if n_labels == 0:
        return np.zeros(1), 0
    # 1. round 1: each object's median
    hist = None
    if np.issubdtype(image.dtype, np.unsignedinteger) and image.itemsize <= 2:
        n_bins = int(image.max()) + 1
        if (n_labels + 1) * n_bins <= 2 ** 25:  # at most 128 MB of histograms
            hist = _object_histograms(image, objects, n_labels, n_bins)
    if hist is not None:
        medians, counts = _histogram_quantiles(hist, 0.5)
    else:
        index, start = _group_by_label(objects)
        values = image.ravel()[index]
        medians, counts = _sorted_medians(values, start)
    n_object_voxels = int(counts.sum())

    # 2-3. the foci found above these medians (no splitting: it doesn't change which voxels are foci)
    voxels = _above_background(image, objects, medians, threshold, n_object_voxels)
    if out_of_bounds:  # sizes of whole foci, as in step 2
        voxels = _add_out_of_bounds(image, objects, medians, True, threshold, voxels)[0]
    labels, _ = _label_foci(voxels, image.shape, min_size)
    foci = voxels[labels > 0]
    if out_of_bounds:
        foci = foci[objects.ravel()[foci] != 0]  # only the voxels inside objects count towards their medians
    if len(foci) == 0:
        return medians, n_object_voxels

    # 4. round 2: the medians without the foci voxels
    if hist is not None:
        _remove_from_histograms(hist, image, objects, foci)
        new_medians, new_counts = _histogram_quantiles(hist, 0.5)
    else:
        # foci and index are both flat indices: an index entry is a focus voxel if it is found in (ascending) foci
        at = np.minimum(np.searchsorted(foci, index), len(foci) - 1)
        keep = foci[at] != index
        owner = np.repeat(np.arange(len(start) - 1), np.diff(start))[keep]
        new_medians, new_counts = _sorted_medians(values[keep], np.searchsorted(owner, np.arange(len(start))))
    return np.where(new_counts > 0, new_medians, medians), n_object_voxels

@njit(cache=True, nogil=True)
def _object_histograms(image, objects, n_labels, n_bins):  # histogram of each object's intensities, one pass
    img, lab = image.ravel(), objects.ravel()
    hist = np.zeros((n_labels + 1, n_bins), np.int32)
    for i in range(img.size):
        k = lab[i]
        if k != 0:
            hist[k, img[i]] += 1
    return hist

@njit(cache=True, nogil=True)
def _histogram_quantiles(hist, q):  # q-quantile of each label from its histogram (row), as np.percentile
    """
    Returns (each label's q-quantile, exactly as np.percentile's linear interpolation gives it, 0 for a label with no
    voxels; each label's voxel count).
    """
    n_labels, n_bins = hist.shape[0] - 1, hist.shape[1]
    out = np.zeros(n_labels + 1)
    counts = np.zeros(n_labels + 1, np.int64)
    for k in range(1, n_labels + 1):
        n = 0
        for b in range(n_bins):
            n += hist[k, b]
        counts[k] = n
        if n == 0:
            continue
        virtual = n * q + (1 - q) - 1  # position in the sorted values, as numpy works it out
        lo = int(np.floor(virtual))
        hi = min(lo + 1, n - 1)
        t = virtual - lo
        a = b_val = -1.0
        seen = 0
        for b in range(n_bins):  # walk up the histogram to the values at positions lo and hi
            seen += hist[k, b]
            if a < 0 and seen > lo:
                a = float(b)
            if seen > hi:
                b_val = float(b)
                break
        d = b_val - a
        out[k] = b_val - d * (1 - t) if t >= 0.5 else a + d * t  # numpy's interpolation between them
    return out, counts

@njit(cache=True, nogil=True)
def _group_by_label(labels):  # flat indices of labelled voxels by label: label k is index[start[k]:start[k + 1]]
    lab = labels.ravel()
    counts = np.zeros(int(lab.max()) + 2, np.int64)
    for i in range(lab.size):  # pass 1: count each label's voxels
        if lab[i] != 0:
            counts[lab[i] + 1] += 1
    start = np.cumsum(counts)
    pos = start.copy()
    index = np.empty(start[-1], np.int64)
    for i in range(lab.size):  # pass 2: list them, raster order within each label
        k = lab[i]
        if k != 0:
            index[pos[k]] = i
            pos[k] += 1
    return index, start

def _sorted_medians(values, start):  # median of each label's values[start[k]:start[k + 1]]; returns (medians, counts)
    medians = np.zeros(len(start) - 1)
    for label in range(1, len(start) - 1):
        if start[label + 1] > start[label]:
            medians[label] = np.percentile(values[start[label]:start[label + 1]], 50)
    return medians, np.diff(start)

@njit(cache=True, nogil=True)
def _above_background(image, objects, subtract, threshold, capacity):  # round 1: object voxels above median + threshold
    """
    capacity = number of object voxels (the most there can be). A list of that size is ~2.5x quicker than one grown with
    _grow, which stops numba keeping the list's address in a register.
    """
    img, lab = image.ravel(), objects.ravel()
    vox = np.empty(capacity, np.int64)
    n = 0
    for i in range(img.size):
        k = lab[i]
        if k != 0:
            if np.float32(np.float32(img[i]) - subtract[k]) > threshold:  # same sum as _normalise_and_threshold
                vox[n] = i
                n += 1
    return vox[:n].copy()

@njit(cache=True, nogil=True)
def _remove_from_histograms(hist, image, objects, voxels):  # takes the listed voxels out of their object's histogram
    img, lab = image.ravel(), objects.ravel()
    for i in voxels:
        hist[lab[i], img[i]] -= 1

@njit(cache=True, nogil=True)
def _normalise_and_threshold(image, objects, subtract, threshold, out, capacity):  # bgnorm on: normalise, candidates
    """
    Writes the image to out (float32) with subtract[label] taken off each object voxel, and lists the object voxels
    above the threshold, in one pass. capacity = number of object voxels (the most there can be).
    Returns (voxels, values, max of out).
    """
    img, lab, o = image.ravel(), objects.ravel(), out.ravel()
    vox = np.empty(capacity, np.int64)
    val = np.empty(capacity, np.float32)
    n = 0
    top = -np.inf
    for i in range(img.size):
        v = np.float32(img[i])
        k = lab[i]
        if k != 0:
            v = np.float32(v - subtract[k])
            if v > threshold:
                vox[n] = i
                val[n] = v
                n += 1
        o[i] = v
        if v > top:
            top = v
    return vox[:n].copy(), val[:n].copy(), top

@njit(cache=True, nogil=True)
def _threshold_in_nuclei(image, objects, threshold):  # bgnorm off: list candidates; returns (voxels, values, image max)
    img, lab = image.ravel(), objects.ravel()
    vox = np.empty(4096, np.int64)
    val = np.empty(4096, img.dtype)
    n = 0
    top = img[0]
    for i in range(img.size):
        v = img[i]
        if v > top:
            top = v
        if lab[i] != 0 and v > threshold:
            if n == vox.size:
                vox, val = _grow(vox), _grow(val)
            vox[n] = i
            val[n] = v
            n += 1
    return vox[:n].copy(), val[:n].copy(), top

def _add_out_of_bounds(image, objects, subtract, normalise, threshold, voxels,  # adds the outside voxels foci reach
                       values=None):
    """
    Adds the voxels outside every object (label 0) that the candidates' foci carry on into (_flood_out_of_bounds).
    Returns (voxels and values with the outside voxels added, still ascending; the outside voxels, ascending; their
    values). values may be None (round 1 of background_medians only needs the voxels): None is then returned for it.
    """
    visited = np.zeros(image.size, dtype=np.uint8)  # numpy's zeros: memory is only set up where it is used
    like = values if values is not None else np.zeros(0, dtype=np.float32)
    outside, outside_values = _flood_out_of_bounds(image, objects, subtract, normalise, threshold, voxels, visited,
                                                   like)
    if len(outside) == 0:
        return voxels, values, outside, outside_values
    order = np.argsort(outside)
    outside, outside_values = outside[order], outside_values[order]
    at = np.searchsorted(voxels, outside)  # merged in order: both lists are ascending
    return (np.insert(voxels, at, outside), None if values is None else np.insert(values, at, outside_values),
            outside, outside_values)

@njit(cache=True, nogil=True)
def _flood_out_of_bounds(image, objects, subtract, normalise, threshold, voxels,  # candidates -> outside voxels
                         visited, like):
    """
    Floods out from the candidate voxels, breadth first, through the 6-connected voxels outside every object (label 0)
    that are above the threshold. With normalise, an outside voxel's value has subtract[label] taken off, for the
    label of the object the flood reached it from (as _normalise_and_threshold does inside the objects); where floods
    from two objects meet, a voxel takes the object of the flood that reached it in fewer steps (ties: the earlier
    candidate). Voxels in an object are never flooded: they are candidates or not by their own object's threshold.
    visited: zeros, one per voxel (marks the outside voxels taken). like: an array of the values' type.
    Returns (outside voxels in the order reached, their values).
    """
    z_len, y_len, x_len = image.shape
    yx = y_len * x_len
    img, lab = image.ravel(), objects.ravel()
    m = len(voxels)
    queue = np.empty(m + 4096, np.int64)  # the candidates, then each outside voxel as it is reached
    origin = np.empty(m + 4096, np.int64)  # the label of the object each queued voxel's flood came from
    out_val = np.empty(4096, like.dtype)
    for j in range(m):
        queue[j] = voxels[j]
        origin[j] = lab[voxels[j]]
    head, tail = 0, m
    while head < tail:
        v, k = queue[head], origin[head]
        head += 1
        z = v // yx
        y = (v - z * yx) // x_len
        x = v - z * yx - y * x_len
        for s in range(6):  # neighbours: -x, +x, -y, +y, -z, +z
            if s == 0:
                if x == 0:
                    continue
                nb = v - 1
            elif s == 1:
                if x == x_len - 1:
                    continue
                nb = v + 1
            elif s == 2:
                if y == 0:
                    continue
                nb = v - x_len
            elif s == 3:
                if y == y_len - 1:
                    continue
                nb = v + x_len
            elif s == 4:
                if z == 0:
                    continue
                nb = v - yx
            else:
                if z == z_len - 1:
                    continue
                nb = v + yx
            if lab[nb] != 0 or visited[nb] != 0:
                continue
            if normalise:
                w = np.float32(np.float32(img[nb]) - subtract[k])
            else:
                w = img[nb]
            if not w > threshold:
                continue
            visited[nb] = 1
            if tail == queue.size:
                queue, origin = _grow(queue), _grow(origin)
            if tail - m == out_val.size:
                out_val = _grow(out_val)
            queue[tail] = nb
            origin[tail] = k
            out_val[tail - m] = w
            tail += 1
    return queue[m:tail].copy(), out_val[:tail - m].copy()


########################################################################################################################
###                                                                                                                  ###
###   6. FIND FOCI, STEP 2: LABEL FOCI                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# Labels the candidate voxels into foci (6-connected blobs) straight from the list, without labelling a whole image,
# and drops the foci below min_size.
#
# FLOW (in call order; called by findfoci_combined, and by background_medians for its round 1 foci)
#   _label_foci(candidate voxels)                       => focus of each candidate (0: below min_size), sizes
#     1. _label_sparse(candidate voxels)                => focus label of each candidate, number of foci
#          1. each voxel joined to its listed -x, -y and -z neighbours
#               |- _union (group 1)                        joins two voxels' sets
#                    |- _find
#          2. _find on every voxel                      => labels 1, 2, ... in raster order of each focus's first voxel
#     2. foci below min_size dropped, the rest renumbered 1, 2, ... in the same order

def _label_foci(voxels, shape, min_size):  # candidate voxels -> focus of each (0: below min_size), focus sizes
    """
    Returns (focus of each voxel: 1, 2, ... in raster order of each focus's first voxel, 0 if its focus has fewer than
    min_size voxels; voxels in each focus, index 0 = 0 for the background).
    """
    labels, n_foci = _label_sparse(voxels, shape[1], shape[2])
    sizes = np.bincount(labels, minlength=n_foci + 1)[1:]
    big = sizes >= min_size
    remap = np.zeros(n_foci + 1, dtype=np.int64)
    remap[1:][big] = np.arange(1, np.count_nonzero(big) + 1)
    return remap[labels], np.concatenate(([0], sizes[big]))

@njit(cache=True, nogil=True)
def _label_sparse(vox, y_len, x_len):  # 6-connected labels of the listed voxels, numbered as cc3d does
    """
    Each voxel is joined to its -x, -y and -z neighbours if they are listed too (found with pointers moving along the
    list). Foci are numbered 1, 2, ... in raster order of their first voxel.
    Returns (label of each listed voxel, number of foci).
    """
    m = len(vox)
    parent = np.arange(m)
    qy = qz = 0
    for p in range(m):
        v = vox[p]
        if v % x_len > 0 and p > 0 and vox[p - 1] == v - 1:
            _union(parent, p - 1, p)
        while vox[qy] < v - x_len:
            qy += 1
        if (v // x_len) % y_len > 0 and vox[qy] == v - x_len:
            _union(parent, qy, p)
        while vox[qz] < v - y_len * x_len:
            qz += 1
        if v >= y_len * x_len and vox[qz] == v - y_len * x_len:
            _union(parent, qz, p)
    labels = np.empty(m, np.int64)
    n = 0
    for p in range(m):
        r = _find(parent, p)
        if r == p:
            n += 1
            labels[p] = n
        else:
            labels[p] = labels[r]  # r < p, so it already has its label
    return labels, n


########################################################################################################################
###                                                                                                                  ###
###   7. FIND FOCI, STEP 3: SPLIT FOCI                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# Splits foci that break into separate peaks as the threshold is raised one step (1 intensity unit) at a time. Rather
# than relabelling at every threshold, a component tree is built once: each node is a piece of a focus at a threshold
# level, and its children are the pieces it breaks into higher up ('up' = higher thresholds; node_parent points down,
# to the piece 'containing' a node: the piece it is part of at a lower threshold).
# Walking up the tree finds where a focus splits into 2+ pieces of at least min_size; those pieces are flooded back
# out to fill the original focus. Small pieces (min_size / 2 to just under min_size voxels) that break off are
# flooded too, and kept if they reach min_size.
# Split (1-100) sets how deep the dip between two peaks must be: a piece only counts at a split if the saddle it breaks
# off at is no higher than Split% of its peak (both as heights above the threshold, in levels): 100 * saddle level <=
# Split * peak level, where a node's peak level is the highest level of its voxels. A piece failing this is flooded
# from the pieces that do count, like a piece too small to count. 100 counts every dip (the walk is unchanged); lower
# settings need deeper dips, so bumps on one peak aren't split off. (A setting that skips threshold levels instead
# would save little, as the tree is built once from every voxel, and would split by where the skipped levels fall
# rather than by the shape of the focus.) Split 0 doesn't call this group at all.
#
# FLOW (in call order; called by findfoci_combined)
#   splitfoci3d(image, focus voxels, labels, values, sizes, max)
#     1. foci with >= 2*min_size voxels      => splittable: the foci that might split (the others can't); their
#                                               voxels are the tree's voxels (nodes 0 to n-1), each with its level
#     2. neighbouring tree voxels in a focus => links, at the lower level, highest first
#     3. _join_pieces(links)                 => component tree: level, size, first voxel, peak level and parent of
#                                               each node
#          |- _find
#     4. _pointer_jump(merged nodes)         => the node each merged node ended up in => children of each node
#     5. root node of each focus             => tops (each a whole focus), where _walk_tree starts
#     6. _walk_tree(tree, children, tops)    => final pieces of each focus, small pieces that broke off, chains
#          for each focus:
#            _pieces(its root)               => its big pieces (that pass the Split dip rule); notes the small ones
#            _next_split                     => the pieces at its first split, or none
#              |- _pieces                       at each level on the way up
#          then for each piece of a split (fewer than 2*min_size voxels: final):
#            _pieces(its children)           (skipped if the piece carries on unchanged to the next level)
#            _next_split                     => the pieces at its next split, or none: final
#     7. only if small pieces were noted:
#        _settle_small_pieces(image, final pieces, small pieces, chains, tree) => pieces of those foci
#          for each such focus, until every small piece left reaches min_size:
#            _label_from_seeds(tree voxels)  => the seed containing each voxel (following node_parent), 0 if none
#            _flood_foci(seeds)              => pieces flooded over the focus
#            _touching_pairs(pieces)         => which failing pieces touch (only if 2+ fail): decides which are dropped
#     8. mask, ids given focus by focus in order:
#          unsplit foci              => one id each
#          split by the tree alone   => _pointer_jump: each tree voxel gets the id of the final piece containing it
#                                       _flood_foci: the pieces flooded over the rest of the focus
#          settled in 7              => their pieces
#   => foci label mask (uint16 / uint32)

def splitfoci3d(image, foci_voxels, foci_labels, foci_values, sizes, top, threshold=1000,  # foci -> split foci mask
                min_size=100, split=100):
    """
    foci_voxels: flat indices of every focus voxel (ascending), with foci_labels and foci_values for each; sizes: voxels
    per focus (index 0 = background). image: the image the foci were found in, top: its max. split: 1-100, how deep a
    dip must be to split at (see the group description); 100 splits at every dip.
    Returns the final foci label mask (uint16, or uint32 for 65535+ foci). Warns if there are more than 10,000 foci.
    """
    small_min = max(1, int(math.ceil(min_size / 2)))  # smallest piece flooded to see if it reaches min_size
    n_small_pieces = 0
    n_foci = len(sizes) - 1

    thresholds = np.arange(threshold, int(top), 1)  # a voxel at level L: above thresholds[L - 1], not above the next
    n_steps = len(thresholds)

    # 1. foci that might split: one with fewer than 2*min_size voxels can't split into two pieces of min_size
    can_split = sizes >= 2 * min_size
    can_split[0] = False
    if n_steps == 0:
        can_split[:] = False

    splittable = np.flatnonzero(can_split)  # foci that might split, in id order
    n_pieces = np.zeros(len(splittable), dtype=np.int64)  # final pieces of each, 0 if it doesn't split
    if len(splittable):
        z_len, y_len, x_len = image.shape
        sel = can_split[foci_labels]
        focus_voxels, focus_labels = foci_voxels[sel], foci_labels[sel]
        levels = np.searchsorted(thresholds, foci_values[sel], side="left")
        voxels = focus_voxels[levels >= 1]  # the tree's voxels (nodes 0 to n-1)
        voxel_focus = focus_labels[levels >= 1]
        levels = levels[levels >= 1]
        n = len(voxels)

        # 2. links: 6-connected neighbours in the same focus, at the lower of their two levels
        pairs_a, pairs_b = list(), list()
        for step, not_edge in ((1, voxels % x_len != x_len - 1),
                               (x_len, (voxels // x_len) % y_len != y_len - 1),
                               (x_len * y_len, voxels // (x_len * y_len) != z_len - 1)):
            a = np.flatnonzero(not_edge)
            neighbour = voxels[a] + step
            b = np.searchsorted(voxels, neighbour)
            b[b == n] = 0
            found = (voxels[b] == neighbour) & (voxel_focus[b] == voxel_focus[a])
            pairs_a.append(a[found])
            pairs_b.append(b[found])
        pairs_a = np.concatenate(pairs_a)
        pairs_b = np.concatenate(pairs_b)
        pair_levels = np.minimum(levels[pairs_a], levels[pairs_b])

        # highest level first (sorted as int16 when it fits: numpy's radix sort is much quicker)
        order = np.argsort(-pair_levels.astype(np.int16 if n_steps < 32767 else np.int64), kind="stable")
        link_a, link_b, link_level = pairs_a[order], pairs_b[order], pair_levels[order]

        # 3. build the tree: nodes 0 to n-1 are single voxels, new nodes go on the end
        cap = 2 * n
        node_level = np.zeros(cap, dtype=np.int64); node_level[:n] = levels
        node_size = np.zeros(cap, dtype=np.int64); node_size[:n] = 1
        node_first = np.zeros(cap, dtype=np.int64); node_first[:n] = voxels
        node_parent = np.full(cap, -1, dtype=np.int64)
        node_merged = np.zeros(cap, dtype=np.bool_)
        node_peak = np.zeros(cap, dtype=np.int64); node_peak[:n] = levels
        group = np.arange(n, dtype=np.int64)
        group_node = np.arange(n, dtype=np.int64)
        n_nodes = _join_pieces(np.ascontiguousarray(link_a, dtype=np.int64),
                               np.ascontiguousarray(link_b, dtype=np.int64),
                               np.ascontiguousarray(link_level, dtype=np.int64),
                               node_level, node_size, node_first, node_parent, node_merged, node_peak, group,
                               group_node, n)
        node_level, node_size, node_first = node_level[:n_nodes], node_size[:n_nodes], node_first[:n_nodes]
        node_parent, node_merged = node_parent[:n_nodes], node_merged[:n_nodes]

        # 4. children of each node (merged nodes hand theirs on to the node they were merged into)
        rep = np.arange(n_nodes)
        rep[node_merged] = node_parent[node_merged]
        rep = _pointer_jump(rep)
        is_child = ~node_merged & (node_parent >= 0)
        child_ids = np.flatnonzero(is_child)
        child_of = rep[node_parent[child_ids]]
        order = np.argsort(child_of, kind="stable")
        child_list = child_ids[order]
        child_start = np.searchsorted(child_of[order], np.arange(n_nodes + 1))

        # 5. the root node of each focus (the whole focus), in the order of splittable
        roots = np.flatnonzero(group == np.arange(n))
        root_focus = voxel_focus[roots]
        order = np.argsort(root_focus, kind="stable")
        tops_start = np.append(np.searchsorted(root_focus[order], splittable), len(roots))

        # 6. walk the tree: final pieces of every focus, and the small pieces that break off on the way
        final_nodes, n_pieces, small_pieces, chain_info = _walk_tree(sizes[splittable], group_node[roots][order],
                                                                     tops_start, node_level, node_size, node_first,
                                                                     node_peak[:n_nodes], child_list, child_start,
                                                                     min_size, n_steps, small_min, int(split))
        n_small_pieces = len(small_pieces)

    # 7. foci with small pieces: flood them with their small pieces too
    settled = {}
    if n_small_pieces:
        settled = _settle_small_pieces(image, min_size, splittable, n_pieces, final_nodes, small_pieces, chain_info,
                                       node_parent, node_first, voxels, focus_voxels, focus_labels)

    # 8. ids, going through the foci in order: one for a focus that doesn't split, one per final piece if it does
    pieces = np.zeros(n_foci + 1, dtype=np.int64)
    pieces[splittable] = n_pieces
    for f, (_, _, p) in settled.items():
        pieces[f] = p if p >= 2 else 0
    ids_per_focus = np.where(sizes == 0, 0, np.maximum(pieces, 1))
    ids_per_focus[0] = 0
    first_id = np.cumsum(ids_per_focus) - ids_per_focus + 1
    n_ids = int(ids_per_focus.sum())
    _check_foci_count(n_ids)
    # unsplit foci get their id; split foci are 0 for now and filled in below
    remap = np.where((ids_per_focus > 0) & (pieces == 0), first_id, 0).astype(np.uint16 if n_ids < 65535 else np.uint32)
    split_foci = np.flatnonzero(pieces)
    foci_mask = np.zeros(image.shape, dtype=remap.dtype)  # only the focus voxels need writing
    mask_flat = foci_mask.ravel()
    mask_flat[foci_voxels] = remap[foci_labels]

    # foci split by the tree alone (no small pieces)
    split_by_tree = np.setdiff1d(split_foci, np.array(sorted(settled), dtype=np.int64))
    if len(split_by_tree):
        # each tree voxel gets the id of the final piece containing it (following node_parent), 0 if none
        node_focus = np.repeat(splittable, n_pieces)
        keep = np.isin(node_focus, split_by_tree)
        node_id = np.zeros(n_nodes, dtype=np.int64)
        node_id[final_nodes[keep]] = (first_id[node_focus] + np.arange(len(final_nodes))
                                      - np.repeat(np.cumsum(n_pieces) - n_pieces, n_pieces))[keep]
        known = node_id > 0
        target = np.where(known | (node_parent < 0), np.arange(n_nodes), node_parent)
        target = _pointer_jump(target)
        voxel_ids = np.where(known[target[:n]], node_id[target[:n]], 0)
        in_split = np.zeros(n_foci + 1, dtype=bool)
        in_split[split_by_tree] = True
        sel = in_split[voxel_focus]
        mask_flat[voxels[sel]] = voxel_ids[sel]

        # flood the pieces out over the rest of their focus (unlabelled voxels hold the type's max: never an id)
        in_flood = in_split[focus_labels]
        flood_voxels, flood_labels = focus_voxels[in_flood], focus_labels[in_flood]
        order = np.argsort(flood_labels, kind="stable")  # grouped by focus, raster order within
        flood_voxels, flood_labels = flood_voxels[order], flood_labels[order]
        flood_start = np.append(np.searchsorted(flood_labels, split_by_tree), len(flood_voxels))
        unlabelled = int(np.iinfo(foci_mask.dtype).max)
        mask_flat[flood_voxels[mask_flat[flood_voxels] == 0]] = unlabelled
        _flood_foci(image, foci_mask, flood_voxels, flood_start, unlabelled)
        mask_flat[flood_voxels[mask_flat[flood_voxels] == unlabelled]] = 0  # any not reached stay 0

    # foci settled with their small pieces
    for f, (fv, piece, p) in settled.items():
        if p >= 2:
            mask_flat[fv] = np.where(piece > 0, first_id[f] + piece - 1, 0)

    return foci_mask

@njit(cache=True, nogil=True)
def _join_pieces(link_a, link_b, link_level, node_level, node_size, node_first, node_parent,  # links -> component tree
                 node_merged, node_peak, group, group_node, n):
    """
    Joins the pieces of each link (sorted highest level first), filling the node arrays in place. Two pieces that both
    exist at the link's level are merged (node_merged); a piece that only exists higher up becomes a child of the other;
    if neither exists at that level, a new parent node is made. node_peak (the highest level of each node's voxels, set
    to the voxel's level for nodes 0 to n-1) is carried down to each node a piece joins. Returns the number of nodes.
    """
    n_nodes = n
    for i in range(len(link_a)):
        root_a = _find(group, link_a[i])
        root_b = _find(group, link_b[i])
        if root_a == root_b:  # already in the same piece
            continue
        level = link_level[i]
        a = group_node[root_a]
        b = group_node[root_b]
        if node_level[a] != level and node_level[b] == level:
            a, b = b, a  # if only one piece exists at this level, it is a
        if node_level[a] == level:
            node_merged[b] = node_level[b] == level
            node_parent[b] = a
            node_size[a] += node_size[b]
            node_first[a] = min(node_first[a], node_first[b])
            node_peak[a] = max(node_peak[a], node_peak[b])
            new = a
        else:  # neither exists at this level: a new node that breaks into both
            new = n_nodes
            n_nodes += 1
            node_level[new] = level
            node_size[new] = node_size[a] + node_size[b]
            node_first[new] = min(node_first[a], node_first[b])
            node_peak[new] = max(node_peak[a], node_peak[b])
            node_parent[new] = -1
            node_parent[a] = new
            node_parent[b] = new
        group[root_b] = root_a
        group_node[root_a] = new
    return n_nodes

def _pointer_jump(target):  # follows target[] until every entry points at an entry that points at itself
    while True:
        nxt = target[target]
        if np.array_equal(nxt, target):
            return target
        target = nxt

@njit(cache=True, nogil=True)
def _walk_tree(foci_sizes, tops_nodes, tops_start, level, size, first, peak,  # tree -> final pieces of each focus
               child_list, child_start, min_size, n_steps, small_min, split):
    """
    Walks up the tree from each focus's root node (tops_nodes[tops_start[i]:tops_start[i + 1]]). A piece that splits
    into 2+ pieces of at least min_size (that pass the Split dip rule, see _pieces) is replaced by them, and each is
    walked on; a piece that doesn't split again, or has fewer than 2*min_size voxels, is final.
    Each stretch walked is a 'chain' (a whole focus, or a piece after a split), stored as a row:
    (focus index, starting piece or -1 for a whole focus, 1 if it ends in a split else 0).
    Returns (final nodes, focus by focus; final pieces per focus, 0 if it doesn't split; small pieces (see _pieces);
    chains).
    """
    # np.empty, not np.zeros: numba's np.zeros writes all its memory up front. Every entry is written before it is read
    n_nodes, n_foci = len(level), len(foci_sizes)
    buf, stack_node, stack_level, out_nodes = (np.empty(n_nodes + 1, np.int64), np.empty(n_nodes + 1, np.int64),
                                               np.empty(n_nodes + 1, np.int64), np.empty(n_nodes + 1, np.int64))
    out_count = np.zeros(n_foci, np.int64)
    small_pieces = np.empty((n_nodes + n_foci + 1, 4), np.int64)
    chains = np.empty((n_nodes + n_foci + 1, 3), np.int64)
    n_out = 0
    n_small_pieces = 0
    n_chain = 0
    for i in range(n_foci):
        # the whole focus: follow it up to its first split
        chain = n_chain
        n_chain += 1
        chains[chain, 0] = i
        chains[chain, 1] = -1
        k, n_small_pieces = _pieces(tops_nodes, tops_start[i], tops_start[i + 1], foci_sizes[i], 0, chain, size, first,
                                    peak, min_size, small_min, split, buf, small_pieces, n_small_pieces)
        k, L, n_small_pieces = _next_split(buf, k, 1, level, size, first, peak, child_list, child_start, min_size,
                                           n_steps, small_min, split, chain, small_pieces, n_small_pieces)
        chains[chain, 2] = 1 if k >= 2 else 0
        if k == 0:
            continue
        # it splits: follow each piece in turn (a stack, so pieces come out in raster order)
        before = n_out
        sp = 0
        for j in range(k - 1, -1, -1):  # pushed in reverse so they come off in raster order
            stack_node[sp] = buf[j]
            stack_level[sp] = L
            sp += 1
        while sp > 0:
            sp -= 1
            node = stack_node[sp]
            L = stack_level[sp]
            if size[node] < 2 * min_size:  # too small to split again: final
                out_nodes[n_out] = node
                n_out += 1
                continue
            chain = n_chain
            n_chain += 1
            chains[chain, 0] = i
            chains[chain, 1] = node
            if level[node] >= L + 1:
                buf[0] = node
                k = 1
            else:
                k, n_small_pieces = _pieces(child_list, child_start[node], child_start[node + 1], size[node],
                                            level[node], chain, size, first, peak, min_size, small_min, split, buf,
                                            small_pieces, n_small_pieces)
            k, L, n_small_pieces = _next_split(buf, k, L + 1, level, size, first, peak, child_list, child_start,
                                               min_size, n_steps, small_min, split, chain, small_pieces, n_small_pieces)
            chains[chain, 2] = 1 if k >= 2 else 0
            if k == 0:  # doesn't split again: final
                out_nodes[n_out] = node
                n_out += 1
                continue
            for j in range(k - 1, -1, -1):
                stack_node[sp] = buf[j]
                stack_level[sp] = L
                sp += 1
        out_count[i] = n_out - before
    return out_nodes[:n_out], out_count, small_pieces[:n_small_pieces], chains[:n_chain]

@njit(cache=True, nogil=True)
def _pieces(nodes, lo, hi, parent_size, break_level, chain,  # big pieces a node breaks into; notes the small ones
            size, first, peak, min_size, small_min, split, buf, small_pieces, n_small_pieces):
    """
    For the pieces nodes[lo:hi] that a node breaks into: writes the big ones (>= min_size) to buf in raster order of
    their first voxel, and notes the small ones (small_min to min_size - 1 voxels) as rows of small_pieces:
    (node, the big piece if there is only one else -1, chain, break_level). Small ones are only noted if the node has
    2*min_size+ voxels and breaks into 2+ pieces, at least one of them big.
    Only pieces that pass the Split dip rule count, big or small: 100 * break_level <= split * peak[piece] (break_level
    is the saddle: the level of the node they break off; 0 for a focus's root, which always passes).
    Returns (number of big pieces, number of small pieces noted).
    """
    k = 0
    for j in range(lo, hi):
        node = nodes[j]
        if size[node] >= min_size and 100 * break_level <= split * peak[node]:
            p = k  # insertion sort: there are only ever a few
            while p > 0 and first[buf[p - 1]] > first[node]:
                buf[p] = buf[p - 1]
                p -= 1
            buf[p] = node
            k += 1
    if hi - lo < 2 or k == 0 or parent_size < 2 * min_size:
        return k, n_small_pieces
    for j in range(lo, hi):
        nd = nodes[j]
        if size[nd] >= small_min and size[nd] < min_size and 100 * break_level <= split * peak[nd]:
            small_pieces[n_small_pieces, 0] = nd
            small_pieces[n_small_pieces, 1] = buf[0] if k == 1 else -1
            small_pieces[n_small_pieces, 2] = chain
            small_pieces[n_small_pieces, 3] = break_level
            n_small_pieces += 1
    return k, n_small_pieces

@njit(cache=True, nogil=True)
def _next_split(buf, k, L, level, size, first, peak, child_list, child_start,  # follows a piece up to its next split
                min_size, n_steps, small_min, split, chain, small_pieces, n_small_pieces):
    """
    Follows the pieces in buf up the tree until there are 2 or more (a split) or none, noting small pieces on the way.
    Returns (number of pieces in buf, 0 if no split; level; number of small pieces noted).
    """
    while True:
        if L > n_steps or k == 0:
            return 0, L, n_small_pieces
        if k >= 2:
            return k, L, n_small_pieces
        node = buf[0]
        L = level[node] + 1
        k, n_small_pieces = _pieces(child_list, child_start[node], child_start[node + 1], size[node], level[node],
                                    chain, size, first, peak, min_size, small_min, split, buf, small_pieces,
                                    n_small_pieces)

def _settle_small_pieces(image, min_size, splittable, n_pieces, final_nodes,  # floods foci with their small pieces
                         small_pieces, chain_info, node_parent, node_first, voxels, focus_voxels, focus_labels):
    """
    For each focus with small pieces: floods it from its final pieces and small pieces, drops the small pieces left
    below min_size, and floods again, until every piece reaches min_size (big pieces always do).
    Each round drops the smallest failing piece, and any other failing piece unless a smaller failing piece could
    change its surroundings: one touching it, one in an open chain whose big piece touches it, or one in its own open
    chain (dropping that one may let it grow enough).
    Where a kept small piece broke off a piece that didn't split again, that piece's seed is the big piece left at the
    deepest kept break (for a whole focus that didn't split, that big piece is added as a seed), so seeds never
    overlap. With none kept, the focus comes out as without this step.
    Each focus is flooded alone, in its bounding box. small_pieces and chain_info are as _walk_tree returns them.
    Returns {focus id: (its voxels; piece of each voxel (1, 2, ...; 0 if not reached) or None; number of pieces)}.
    """
    z_len, y_len, x_len = image.shape
    small_node, small_big, small_chain, small_level = small_pieces.T
    chain_focus, chain_final, chain_split = chain_info[:, 0], chain_info[:, 1], chain_info[:, 2].astype(bool)
    final_start = np.concatenate(([0], np.cumsum(n_pieces)))
    small_focus = chain_focus[small_chain]  # index into splittable
    by_focus = np.argsort(small_focus, kind="stable")
    small_focus_sorted = small_focus[by_focus]
    seed_label = np.zeros(len(node_parent), dtype=np.int64)
    # work arrays of _label_from_seeds
    memo, stamp, path = (np.zeros(len(node_parent), dtype=np.int64) for _ in range(3))
    round_id = 0
    order = np.argsort(focus_labels, kind="stable")  # grouped by focus, raster order within
    grouped = focus_labels[order]
    results = {}
    for i in np.unique(small_focus):
        # this focus: its voxels, its tree voxels, and its bounding box
        f = int(splittable[i])
        fv = focus_voxels[order[np.searchsorted(grouped, f):np.searchsorted(grouped, f, side="right")]]
        t = np.minimum(np.searchsorted(voxels, fv), len(voxels) - 1)
        tree_pos = np.flatnonzero(voxels[t] == fv)  # the focus's voxels that are tree nodes, and their node numbers
        vnodes = t[tree_pos]
        z, y, x = fv // (y_len * x_len), (fv // x_len) % y_len, fv % x_len
        z0, y0, x0 = z.min(), y.min(), x.min()
        img_box = np.ascontiguousarray(image[z0:z.max() + 1, y0:y.max() + 1, x0:x.max() + 1])
        local = (z - z0) * img_box.shape[1] * img_box.shape[2] + (y - y0) * img_box.shape[2] + (x - x0)
        start = np.array([0, len(fv)], dtype=np.int64)
        fixed = final_nodes[final_start[i]:final_start[i + 1]].astype(np.int64)
        fixed_pos = {int(nd): p for p, nd in enumerate(fixed)}

        # its small pieces, and the chains they broke off from
        mine = by_focus[np.searchsorted(small_focus_sorted, i):np.searchsorted(small_focus_sorted, i, side="right")]
        m_node, m_level, m_big = small_node[mine], small_level[mine], small_big[mine]
        m_first = node_first[m_node]
        m_open = ~chain_split[small_chain[mine]]  # broke off a piece that didn't split: it decides that piece's seed
        chains, m_chain = np.unique(small_chain[mine], return_inverse=True)
        raster = np.argsort(m_first, kind="stable")  # small pieces in raster order of their first voxel
        alive = np.ones(len(mine), dtype=bool)
        while True:
            # seeds: the walk's final pieces (a piece that a kept small piece broke off from is swapped for the big
            # piece left at that point), then that big piece for a whole focus that didn't split, then the kept small
            # pieces in raster order
            seeds = fixed.copy()
            appended = []
            chain_seed = np.full(len(chains), -1, dtype=np.int64)  # position in seeds of each open chain's big piece
            sel = np.flatnonzero(alive & m_open)
            if len(sel):
                o = sel[np.lexsort((m_level[sel], m_chain[sel]))]
                deepest = o[np.append(m_chain[o][1:] != m_chain[o][:-1], True)]  # deepest kept small piece per chain
                for j in deepest:
                    ch = m_chain[j]
                    final = int(chain_final[chains[ch]])
                    if final >= 0:
                        seeds[fixed_pos[final]] = m_big[j]
                        chain_seed[ch] = fixed_pos[final]
                    else:
                        chain_seed[ch] = len(fixed) + len(appended)
                        appended.append(m_big[j])
            n_big = len(fixed) + len(appended)
            small = raster[alive[raster]]
            seeds = np.concatenate((seeds, np.array(appended, dtype=np.int64), m_node[small]))
            if len(seeds) < 2:  # nothing left to split it
                results[f] = (fv, None, 1)
                break
            # flood the seeds over the focus
            seed_label[seeds] = np.arange(1, len(seeds) + 1)
            round_id += 1
            voxel_seed = _label_from_seeds(vnodes, node_parent, seed_label, memo, stamp, round_id, path)
            seed_label[seeds] = 0
            label_type = np.uint16 if len(seeds) < 65535 else np.uint32
            unlabelled = int(np.iinfo(label_type).max)
            lab_box = np.zeros(img_box.shape, dtype=label_type)
            lb = lab_box.ravel()
            lb[local] = unlabelled
            has_seed = voxel_seed > 0
            lb[local[tree_pos[has_seed]]] = voxel_seed[has_seed]
            _flood_foci(img_box, lab_box, local, start, unlabelled)
            piece = lb[local].astype(np.int64)
            piece[piece == unlabelled] = 0
            piece_sizes = np.bincount(piece, minlength=len(seeds) + 1)
            small_sizes = piece_sizes[n_big + 1:n_big + 1 + len(small)]
            failing = np.flatnonzero(small_sizes < min_size)  # positions in small
            if not len(failing):
                results[f] = (fv, piece, len(seeds))
                break
            # rank the failing pieces, smallest first (ties: raster order); drop each unless a smaller failing piece
            # touches it, or is in an open chain whose big piece touches it (dropping that one may move that seed)
            rank = np.full(len(seeds) + 1, np.iinfo(np.int64).max, dtype=np.int64)
            fail_order = failing[np.lexsort((m_first[small[failing]], small_sizes[failing]))]
            fail_labels = n_big + 1 + fail_order
            rank[fail_labels] = np.arange(len(fail_order))
            chain_rank = np.full(len(seeds) + 1, np.iinfo(np.int64).max, dtype=np.int64)  # by big piece label
            for r, k in enumerate(fail_order):
                j = small[k]
                if m_open[j]:
                    big_label = chain_seed[m_chain[j]] + 1
                    chain_rank[big_label] = min(chain_rank[big_label], r)
            pairs = _touching_pairs(lab_box, unlabelled) if len(fail_order) > 1 else np.zeros(0, dtype=np.int64)
            a, b = pairs // 2**32, pairs % 2**32
            # smallest rank of anything touching each failing piece that would change if it were dropped
            blocker = np.full(len(seeds) + 1, np.iinfo(np.int64).max, dtype=np.int64)
            np.minimum.at(blocker, a, np.minimum(rank[b], chain_rank[b]))
            np.minimum.at(blocker, b, np.minimum(rank[a], chain_rank[a]))
            # smaller failing pieces of its own chain
            own_chain = np.full(len(fail_order), np.iinfo(np.int64).max, dtype=np.int64)
            seen = {}
            for r, k in enumerate(fail_order):
                j = small[k]
                if m_open[j]:
                    own_chain[r] = seen.get(m_chain[j], own_chain[r])
                    seen.setdefault(m_chain[j], r)
            # (a piece's own rank can come back through its chain's big piece: only smaller ranks block it)
            drop = (blocker[fail_labels] >= np.arange(len(fail_order))) & (own_chain > np.arange(len(fail_order)))
            drop[0] = True
            alive[small[fail_order[drop]]] = False
    return results

@njit(cache=True, nogil=True)
def _label_from_seeds(vnodes, node_parent, seed_label, memo, stamp, round_id, path):  # seed containing each tree voxel
    """
    Follows node_parent from each voxel's node to the first seed (0 if none). Nodes passed are remembered (memo, marked
    in stamp with round_id, which must be new each call), so every node is walked once however deep the tree. path is a
    work array as long as node_parent.
    """
    out = np.zeros(len(vnodes), np.int64)
    for j in range(len(vnodes)):
        nd = vnodes[j]
        n_path = 0
        while nd >= 0 and seed_label[nd] == 0 and stamp[nd] != round_id:
            path[n_path] = nd
            n_path += 1
            nd = node_parent[nd]
        if nd < 0:
            lab = 0
        elif seed_label[nd] != 0:
            lab = seed_label[nd]
        else:
            lab = memo[nd]
        for q in range(n_path):
            memo[path[q]] = lab
            stamp[path[q]] = round_id
        out[j] = lab
    return out

def _touching_pairs(lab_box, unlabelled):  # pairs of labels (a < b) that touch, as codes a * 2**32 + b
    codes = []
    for ax in range(3):
        n = lab_box.shape[ax]
        a = np.take(lab_box, np.arange(n - 1), axis=ax).ravel().astype(np.int64)
        b = np.take(lab_box, np.arange(1, n), axis=ax).ravel().astype(np.int64)
        sel = (a != b) & (a > 0) & (b > 0) & (a != unlabelled) & (b != unlabelled)
        lo, hi = np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])
        codes.append(lo * 2**32 + hi)
    return np.unique(np.concatenate(codes))


########################################################################################################################
###                                                                                                                  ###
###   8. PAD OBJECTS                                                                                                 ###
###                                                                                                                  ###
########################################################################################################################
# Grows every object by n pixels in y and x, each z slice on its own (z is not padded). Each background pixel within n
# pixels (straight-line distance) of an object in its slice joins the nearest object, so padding never covers another
# object or its padding: objects closer than 2n meet halfway. n can be 0 (no padding: for merging alone). With Include
# object off, the objects' own voxels are left out, leaving the ring around each; except with n = 0, which has no ring
# (it would leave nothing), so the objects (merged, with Merge objects) are given whole, as if Include object were on.
# The distances are an exact Euclidean distance transform, x then y, carrying the label of each distance with it. Only
# voxels that can be padded are visited: the background further than n from any object is never touched.
# With Merge objects ticked, padded objects that touch are merged, so objects closer than 2n merge (with n = 0, only
# objects that already touch). Touching is in 3D: two voxels touch if they share a face (in x, y or z). Contact (1-100)
# sets how much two objects must touch: the faces they share as a share of the smaller one's surface (its faces
# that meet a voxel not its own; faces on the image's edge don't count) must be at least (Contact - 1) / 99, so 1
# merges any objects that touch and 100 only an object whose whole surface meets the other. Objects merged with the
# same object are merged together (A with B and B with C: all three), and a merged object takes the smallest label of
# its group, so objects not merged keep their label. Merging is worked out on the objects with their padding, before
# the objects' own voxels are left out for the ring.
#
# FLOW (in call order; called by pad_objects_widget and _batch_pad_objects)
#   pad_objects(labels, n, included, merge, contact)
#     0. n = 0: included taken as True              (no padding: a ring would be empty)
#     1. _pad_planes(labels, n, included or merge, output of zeros) (in place), for each z slice:
#          a. along x, row by row:
#               |- _next_object                        skips the background to the next object voxel
#             padding within n of each object       => output (the nearer object in the row), points for b
#             object voxels                         => output (Include object on, or merging), points for b (top /
#                                                      bottom edges)
#          b. along y: _pad_y(points)               => output: the nearest object in the slice, where it differs
#     2. only if merge:
#        merge_touching(output, contact)            => each label's new label (the smallest of its touching group)
#          |- _contacts(output)                        each object's surface faces; each touching pair's shared faces
#          |- _join_pairs(pairs touching enough)       joined into groups (_union, group 1: smallest label the root)
#        only if a label changes: _relabel          => output merged (in place)
#        only if Include object off                 => the objects' own voxels set to 0: the ring
#   => padded label mask (same type as labels)

def pad_objects(labels, n, included, merge=False, contact=1):  # labels -> padded (nearest object wins), merged
    """
    Returns a new label mask of the labels' type, padded (and with merge, merged) as the group's description says;
    included False: only the ring, except with n = 0 (included then taken as True). contact: 1-100. 2D labels are taken
    as one z slice, and the mask given back 2D.
    """
    if labels.ndim == 2:  # 2D: a stack of one z slice
        return pad_objects(labels[np.newaxis], n, included, merge, contact)[0]
    if int(n) == 0:  # no padding: the ring would be empty
        included = True
    out = np.zeros(labels.shape, labels.dtype)  # numpy's zeros: memory is only set up where padding is written
    _pad_planes(labels, int(n), included or merge, out)  # merging needs the objects themselves: they touch too
    if merge:
        new_label = merge_touching(out, contact)
        if (new_label != np.arange(len(new_label))).any():
            _relabel(out, new_label)
        if not included:  # the ring: the objects' own voxels left out after merging
            out[labels != 0] = 0
    return out

@njit(cache=True, nogil=True)
def _pad_planes(labels, n, included, out):  # pads each z slice: along x here, then along y (_pad_y)
    """
    Along x, each pixel within n of an object in its row gets the nearer one (the left on ties) and its squared
    distance. These, and the objects' top and bottom edge pixels, are listed row by row as the points _pad_y works from
    (pixels inside an object in y are only ever nearest to themselves, so they are left out).
    """
    z_len, y_len, x_len = labels.shape
    pt_x = np.empty(y_len * x_len, np.int32)  # points of the slice, row by row in x order: x and squared distance
    pt_d = np.empty(y_len * x_len, np.int32)
    row_start = np.empty(y_len + 1, np.int64)  # each row's first point
    reach = np.empty(n * n + 1, np.int64)  # reach[a * a]: furthest a point a pixels from its object reaches in y
    for a in range(n + 1):
        r = int(math.sqrt(n * n - a * a))
        while (r + 1) * (r + 1) <= n * n - a * a:  # exact whatever the float rounding
            r += 1
        while r * r > n * n - a * a:
            r -= 1
        reach[a * a] = r
    for z in range(z_len):
        src, dst = labels[z], out[z]
        m = 0
        for y in range(y_len):
            row_start[y] = m
            row, o = src[y], dst[y]
            above = src[y - 1] if y > 0 else row  # the slice's edge rows count as continuing an object
            below = src[y + 1] if y < y_len - 1 else row
            x = _next_object(row, 0)
            if x == x_len:  # no object in this row
                continue
            for xx in range(max(0, x - n), x):  # padding before the first object
                pt_x[m], pt_d[m] = xx, (x - xx) * (x - xx); m += 1
                o[xx] = row[x]
            while True:
                while x < x_len and row[x] != 0:  # an object run
                    if included:
                        o[x] = row[x]
                    if above[x] == 0 or below[x] == 0:  # top or bottom edge
                        pt_x[m], pt_d[m] = x, 0; m += 1
                    x += 1
                if x == x_len:
                    break
                last = x - 1
                nxt = _next_object(row, x)
                if nxt == x_len:  # padding after the last object
                    for xx in range(x, min(x_len, last + n + 1)):
                        pt_x[m], pt_d[m] = xx, (xx - last) * (xx - last); m += 1
                        o[xx] = row[last]
                    break
                # a gap between two objects: only its ends can be padded; the middle of a wide gap is skipped
                end1 = min(nxt, last + n + 1)
                start2 = max(end1, nxt - n)
                for part in range(2):
                    lo, hi = (x, end1) if part == 0 else (start2, nxt)
                    for xx in range(lo, hi):
                        a, b = xx - last, nxt - xx
                        if a <= b:
                            if a <= n:
                                pt_x[m], pt_d[m] = xx, a * a; m += 1
                                o[xx] = row[last]
                        elif b <= n:
                            pt_x[m], pt_d[m] = xx, b * b; m += 1
                            o[xx] = row[nxt]
                x = nxt
        row_start[y_len] = m
        _pad_y(pt_x, pt_d, row_start, src, dst, reach)

def merge_touching(labels, contact=1):  # -> new_label[label]: the smallest label of the touching group it is in
    """
    Touching and contact (limited to 1-100) are as the group's description gives them. Returns new_label, of the labels'
    type: new_label[0] is 0; labels not merged map to themselves.
    """
    n_labels = int(labels.max(initial=0))
    surface, a, b, shared = _contacts(labels, n_labels)
    need = (min(max(int(contact), 1), 100) - 1) / 99
    smaller = np.minimum(surface[a], surface[b])
    keep = shared >= need * smaller
    parent = np.arange(n_labels + 1, dtype=np.int64)
    _join_pairs(parent, a[keep], b[keep])
    return parent.astype(labels.dtype)

@njit(cache=True, nogil=True)
def _relabel(labels, new_label):  # each voxel's label replaced by new_label[label], in place (0 stays 0)
    flat = labels.ravel()
    for i in range(len(flat)):
        if flat[i]:
            flat[i] = new_label[flat[i]]

@njit(cache=True, nogil=True)
def _next_object(row, x):  # position of the next object voxel in a row from x (len(row) if none)
    x_len = len(row)
    while x + 8 <= x_len and (row[x] | row[x + 1] | row[x + 2] | row[x + 3] | row[x + 4] | row[x + 5] | row[x + 6]
                              | row[x + 7]) == 0:  # 8 at a time over the background
        x += 8
    while x < x_len and row[x] == 0:
        x += 1
    return x

@njit(cache=True, nogil=True)
def _pad_y(pt_x, pt_d, row_start, src, out, reach):  # adds y to the nearest-object search of one slice (out in place)
    """
    For each column, the nearest point counting y: min over points p of d[p] + (q - p)^2, from the lower envelope of
    the points' parabolas (Felzenszwalb & Huttenlocher). Each point's pixels (where its parabola is lowest, and within
    n) are then written with its label. Pixels inside an object, which aren't points, keep what _pad_planes wrote.
    Columns are done 32 at a time, so the points are read row by row.
    """
    rows, cols = src.shape
    B = 32
    site = np.empty((B, rows), np.int64)         # each column's envelope: each parabola's row,
    value = np.empty((B, rows), np.int64)        # its squared x distance,
    start = np.empty((B, rows + 1), np.float64)  # where it starts being the lowest,
    label = np.empty((B, rows), out.dtype)       # and its label
    top = np.empty(B, np.int64)                  # last parabola of each column's envelope (-1: none)
    cur = row_start[:rows].copy()                # each row's next point
    for c0 in range(0, cols, B):
        w = min(B, cols - c0)
        top[:w] = -1
        any_point = False
        for q in range(rows):
            e = row_start[q + 1]
            while cur[q] < e and pt_x[cur[q]] < c0 + w:
                c, f = pt_x[cur[q]], pt_d[cur[q]]
                cur[q] += 1
                any_point = True
                i = c - c0
                k = top[i]
                s = -1e300
                while k >= 0:  # drop the parabolas the new one is lower than from where they start
                    p = site[i, k]
                    s = ((f + q * q) - (value[i, k] + p * p)) / (2.0 * (q - p))
                    if s <= start[i, k]:
                        k -= 1
                    else:
                        break
                k += 1
                site[i, k], value[i, k], start[i, k] = q, f, s if k > 0 else -1e300
                label[i, k] = src[q, c] if f == 0 else out[q, c]
                top[i] = k
        if not any_point:
            continue
        for i in range(w):
            k = top[i]
            if k < 0:
                continue
            c = c0 + i
            start[i, k + 1] = 1e300
            for j in range(k + 1):
                p, f = site[i, j], value[i, j]
                r = reach[f]
                q0 = max(p - r, int(math.floor(start[i, j])) + 1, 0)  # its rows: start[j] < q <= start[j + 1]
                q1 = min(p + r, int(math.floor(min(start[i, j + 1], 1e18))), rows - 1)
                if f == 0:  # an object's edge: skip itself, and the object's own rows on the side it continues
                    if p > 0 and src[p - 1, c] != 0:
                        q0 = p + 1
                    if p < rows - 1 and src[p + 1, c] != 0:
                        q1 = p - 1
                    for q in range(q0, min(q1, p - 1) + 1):
                        out[q, c] = label[i, j]
                    for q in range(max(q0, p + 1), q1 + 1):
                        out[q, c] = label[i, j]
                else:
                    for q in range(q0, q1 + 1):
                        out[q, c] = label[i, j]

@njit(cache=True, nogil=True)
def _contacts(labels, n_labels):  # -> each label's surface faces; the touching pairs (a < b) and the faces they share
    """
    One pass over each voxel and its next neighbour in x, y and z: a face between two different labels adds to both
    labels' surfaces (not to the background's), and, if neither is background, to the pair's shared faces.
    """
    z_len, y_len, x_len = labels.shape
    surface = np.zeros(n_labels + 1, np.int64)
    codes = np.empty(1024, np.int64)  # each shared face, as a * (n_labels + 1) + b
    m = 0
    for z in range(z_len):
        for y in range(y_len):
            for x in range(x_len):
                a = np.int64(labels[z, y, x])
                for step in range(3):
                    if step == 0:
                        if x + 1 == x_len:
                            continue
                        b = np.int64(labels[z, y, x + 1])
                    elif step == 1:
                        if y + 1 == y_len:
                            continue
                        b = np.int64(labels[z, y + 1, x])
                    else:
                        if z + 1 == z_len:
                            continue
                        b = np.int64(labels[z + 1, y, x])
                    if a == b:
                        continue
                    if a:
                        surface[a] += 1
                    if b:
                        surface[b] += 1
                    if a and b:
                        if m == len(codes):
                            codes = _grow(codes)
                        codes[m] = min(a, b) * (n_labels + 1) + max(a, b)
                        m += 1
    codes = np.sort(codes[:m])  # each pair's faces one after another
    n_pairs = 0
    for i in range(m):
        if i == 0 or codes[i] != codes[i - 1]:
            n_pairs += 1
    pair_a = np.empty(n_pairs, np.int64)
    pair_b = np.empty(n_pairs, np.int64)
    shared = np.zeros(n_pairs, np.int64)
    p = -1
    for i in range(m):
        if i == 0 or codes[i] != codes[i - 1]:  # a new pair
            p += 1
            pair_a[p], pair_b[p] = codes[i] // (n_labels + 1), codes[i] % (n_labels + 1)
        shared[p] += 1
    return surface, pair_a, pair_b, shared

@njit(cache=True, nogil=True)
def _join_pairs(parent, a, b):  # joins each pair's sets, then points every label straight at its root (smallest label)
    for i in range(len(a)):
        _union(parent, a[i], b[i])
    for label in range(len(parent)):
        parent[label] = _find(parent, label)


########################################################################################################################
###                                                                                                                  ###
###   9. NUMBA WARM-UP                                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# numba compiles a function the first time it is called with a new combination of argument types (or loads it from
# its disk cache). Running the analysis on tiny images of the real types at start-up moves that wait off the first
# click.
#
# FLOW (separate calls in this order, on tiny images; nothing is passed between them)
#   warm_up_numba()
#     1. nucleate(tiny image)                       Find nuclei's numba functions
#     2. nucleate(two touching nuclei, Split 80)    + hole filling and splitting
#     3. _fill_holes, _paint_runs                   uint16 and uint32 labels (uint32: 65535+ nuclei)
#     4. findfoci_combined                          bgnorm on (both rounds) and off, Out of bounds on and off, uint16
#                                                   and uint32 objects, a focus that splits
#     5. _group_by_label                            uint16 and uint32 labels (medians by sorting)
#     6. pad_objects                                uint16 and uint32 labels, merging on and off
#     7. _contours_2d                               each labels layer type
#   => prints the time taken

def warm_up_numba():  # compiles every numba function the panels will use, on tiny images
    """
    Add your image type if it isn't uint16. Must be in this file, so that it compiles the functions the panels use, not
    a second copy (see the header's Conventions).
    """
    t0 = time.time()
    # background 100, and a 7 voxel focus that comes apart in two big pieces and a small one above 300
    image = np.full((2, 4, 8), 100, dtype=np.uint16)
    image[0, 1, 1:8] = (900, 900, 300, 900, 900, 300, 700)
    nucleate(image, threshold=50, min_size=1, max_size=1000, remove_edges=False)
    # two touching nuclei (a dimmer neck between them), one with a hole: hole filling and splitting
    two = np.full((3, 12, 20), 100, dtype=np.uint16)
    two[:, 2:10, 2:9] = 900
    two[:, 2:10, 10:17] = 900
    two[:, 4:8, 9] = 500
    two[1, 5, 5] = 100
    nucleate(two, threshold=200, min_size=40, max_size=1000, remove_edges=True, split=80)
    for label_dtype in (np.uint16, np.uint32):  # uint32: 65535+ nuclei
        _fill_holes(np.zeros((1, 3, 3), label_dtype), np.array([[0, 0, 2]], np.int64), np.array([0, 1], np.int64),
                    np.ones(1, label_dtype))
        _paint_runs(np.zeros((1, 1, 1), label_dtype), np.zeros((0, 3), np.int64), np.zeros(1, np.int64),
                    np.zeros(0, label_dtype))
    for label_dtype in (np.uint16, np.uint32):
        nuclei = np.ones(image.shape, dtype=label_dtype)
        nuclei[0, 1, 5:] = 0  # the focus carries on outside the object with Out of bounds
        for bgnorm in (True, False):
            for out_of_bounds in (False, True):
                findfoci_combined(image, nuclei, threshold=150, min_size=2, bgnorm=bgnorm, out_of_bounds=out_of_bounds)
    _normalised.image = None  # don't keep the tiny buffer
    for label_dtype in (np.uint16, np.uint32):  # medians by sorting: objects layers with many labels
        _group_by_label(np.ones((1, 2, 2), dtype=label_dtype))
    for label_dtype in (np.uint16, np.uint32):  # Pad objects on nuclei or foci layers, merging touching objects or not
        pad_objects(np.eye(4, dtype=label_dtype).reshape(1, 4, 4), 2, False)
        pad_objects(np.array([[[1, 2, 0, 3]]], dtype=label_dtype), 0, False, merge=True)  # 1 and 2 touch: merged
    for label_dtype in (np.uint8, np.uint16, np.uint32, np.int32, np.int64):  # contours of labels layers of these types
        _contours_2d(np.ones((8, 8), dtype=label_dtype), 2, label_dtype(0), label_dtype(np.iinfo(label_dtype).min))
    print(f"numba warm-up done in {time.time() - t0:.1f} s")


########################################################################################################################
###                                                                                                                  ###
###   10. FAST LABEL CONTOURS                                                                                        ###
###                                                                                                                  ###
########################################################################################################################
# napari redraws a labels layer's contours on every slice change with scipy (about 65-90 ms per 2160 x 2160 slice and
# layer). The numba version here gives exactly the same pixels in about 10-20 ms. It replaces napari's function in
# memory only (napari's files aren't changed), for 2D integer slices; anything else still goes to napari's function.
#
# FLOW
#   at start-up:      use_fast_contours()       => napari's get_contours replaced by fast_get_contours
#   on slice change:  napari calls fast_get_contours(labels slice, thickness, background)
#                       2D integer slice: _contours_2d(slice) => contour image (object edges, the rest background)
#                                           |- _reflect          mirrored indices near the slice edges
#                       anything else:    napari's original get_contours

_napari_get_contours = [None]  # napari's own function, kept once use_fast_contours has replaced it

def use_fast_contours():  # puts fast_get_contours in place of napari's get_contours; returns whether it did
    """
    Only if napari's function is where, and takes the arguments, it did in napari 0.5 to 0.10. Otherwise it is left
    alone and a message printed: a future napari still works, with the slower contours.
    """
    import inspect
    try:
        import napari.layers.labels.labels as labels_module
        original = labels_module.get_contours
        params = list(inspect.signature(original).parameters)
    except (ImportError, AttributeError, TypeError, ValueError):
        print("Fast contours not used: napari's contour function wasn't found in this napari version")
        return False
    if original is fast_get_contours:
        return True
    if params != ["labels", "thickness", "background_label"]:
        print("Fast contours not used: napari's contour function has changed in this napari version")
        return False
    _napari_get_contours[0] = original
    labels_module.get_contours = fast_get_contours
    return True

def fast_get_contours(labels, thickness, background_label):  # drop-in replacement for napari's get_contours
    labels = np.asarray(labels)
    if labels.ndim != 2 or labels.dtype.kind not in "iu" or labels.size == 0 or int(thickness) < 1:
        return _napari_get_contours[0](labels, thickness, background_label)
    return _contours_2d(np.ascontiguousarray(labels), int(thickness), labels.dtype.type(background_label),
                        labels.dtype.type(np.iinfo(labels.dtype).min))

@njit(cache=True, nogil=True)
def _contours_2d(labels, thickness, background, lowest):  # object edges of a 2D label slice, same pixels as napari's
    """
    A pixel is kept if the largest label in its 4-neighbourhood (grey dilation) differs from the smallest within
    `thickness` steps (grey erosion, iterated); the rest becomes background. Edges mirrored as scipy's 'reflect' mode.
    lowest is the smallest value of the labels' type (nothing can be smaller than it).
    """
    h, w = labels.shape
    out = np.empty_like(labels)
    for y in range(h):
        y_in = thickness <= y < h - thickness
        for x in range(w):
            v = labels[y, x]
            if y_in and thickness <= x < w - thickness:  # away from the edges: no mirroring needed (fast path)
                mx = max(max(labels[y - 1, x], labels[y + 1, x]), max(labels[y, x - 1], labels[y, x + 1]))
                if mx <= v:
                    mx = v
                if mx != v:
                    out[y, x] = v
                    continue
                boundary = False
                if v != lowest:
                    for dy in range(-thickness, thickness + 1):
                        r = thickness - abs(dy)
                        for dx in range(-r, r + 1):
                            if labels[y + dy, x + dx] < v:
                                boundary = True
                                break
                        if boundary:
                            break
                out[y, x] = v if boundary else background
                continue
            mx = v  # near an edge: as above, with mirrored indices
            a = labels[_reflect(y - 1, h), x]
            if a > mx: mx = a
            a = labels[_reflect(y + 1, h), x]
            if a > mx: mx = a
            a = labels[y, _reflect(x - 1, w)]
            if a > mx: mx = a
            a = labels[y, _reflect(x + 1, w)]
            if a > mx: mx = a
            if mx != v:
                out[y, x] = v
                continue
            boundary = False
            if v != lowest:
                for dy in range(-thickness, thickness + 1):
                    yy = _reflect(y + dy, h)
                    r = thickness - abs(dy)
                    for dx in range(-r, r + 1):
                        if labels[yy, _reflect(x + dx, w)] < v:
                            boundary = True
                            break
                    if boundary:
                        break
            out[y, x] = v if boundary else background
    return out

@njit(cache=True, nogil=True)
def _reflect(i, n):  # index i mirrored into 0..n-1, as scipy.ndimage's 'reflect' mode
    while i < 0 or i >= n:
        if i < 0:
            i = -i - 1
        if i >= n:
            i = 2 * n - i - 1
    return i


########################################################################################################################
###                                                                                                                  ###
###   11. WIDGETS                                                                                                    ###
###                                                                                                                  ###
########################################################################################################################
# The three analysis panels (magicgui). A click runs the analysis (on the chosen image channel, or for Pad objects on
# the chosen result layer) and adds the result as a labels layer, with its settings in the layer's metadata (see LAYER
# INFORMATION). The dropdowns are filled from viewer.layers; Find foci's Objects also has None (the whole image), last.
# It starts with nothing chosen, until a labels layer other than foci appears (chosen) or the user picks one (None too),
# so the whole image is never searched by accident. A panel's button is greyed out until each of its dropdowns has a
# choice (update_buttons), with the reason as its tooltip. The Size settings are SizeRange widgets ('min - max', 0 for
# no limit, large numbers as 1e6), defined first because the panels' decorators use it. Each panel's widget options (its
# @magicgui arguments other than the button) are kept in a dict, FIND_NUCLEI_OPTIONS and so on, so that the pipeline
# window can make the same widgets without the button (group 12); each setting's tooltip there is a few words. Each
# panel sits under a header button (made in RUN) that shows or hides it, its tooltip its step type's (group 12); the
# fourth and fifth panels, Batch analyse and Harmony compile, are made by immersa_pipeline_tools.py and
# immersa_harmony_tools.py. A result layer takes the z, y and x scale and units of the layer it was made from (its
# image, or for Pad objects the objects layer: _mask_scale), so it lines up with it, in µm where that is (see LAYER
# INFORMATION). PANEL_WIDTH and SIZE_BOX_WIDTH below set the widths.
#
# FLOW (in call order)
#   Find nuclei click -> find_nuclei_widget(settings)
#     1. get_volume(image layer, channel)                            => image channel
#     2. nucleate(image channel, settings)                           => nuclei mask
#     3. layer_id, NucleiInfo                                        => settings record
#     4. _add_result(mask, name, settings record, image layer)       => 'Nuclei' labels layer, at the image's scale
#          |- _mask_scale                                               the image's z, y and x scale and units
#   Find foci click -> find_foci_widget(settings)
#     1. get_objects(objects layer, image layer, channel)            => objects labels, warning
#                                                                       (unusable: error shown, stops here; Objects
#                                                                       None: no labels, the whole image)
#     2. get_volume(image layer, channel)                            => image channel
#     3. findfoci_combined(image channel, objects labels, settings)  => foci mask
#     4. layer_id, FociInfo                                          => settings record
#     5. _add_result(mask, name, settings record, image layer)       => 'Foci' labels layer, at the image's scale
#   Pad objects click -> pad_objects_widget(settings)
#     1. pad_objects(objects labels, settings)                       => padded mask (touching objects merged with
#                                                                       Merge objects ticked)
#     2. layer_id, PadInfo                                           => settings record
#     3. _add_result(mask, name, settings record, objects layer)     => 'Padded' labels layer, at the objects'
#                                                                       scale
#   Image dropdown changed        -> image_changed(panel, image name) => Channel choices, Threshold and size limits;
#                                                                        Find nuclei: its Size max the image's size,
#                                                                        until one is typed
#                                      |- image_axes                     the image's channels and voxels
#   layer added, removed, renamed -> update_dropdowns()               => Image and Objects choices of all panels (Find
#                                                                        foci's: every labels layer, then None)
#                                      |- update_buttons                 each panel's button greyed until it can run
#   Image or Objects chosen       -> update_buttons()                 => the same
#   panel header clicked          -> _show_panel(header, panel, title, shown) => panel shown or hidden, arrow to match

# Widths in pixels: change these to suit the screen (the dock can still be dragged wider or narrower). A digit is ~8 px
# wide, so a Size box of 60 shows 7 digits. A dock about 2 x SIZE_BOX_WIDTH + 205 wide shows an open panel with no
# sideways scrolling (measured with napari's default font on Linux; other fonts and screen scaling change it)
PANEL_WIDTH = 330  # the panels' dock width at start
SIZE_BOX_WIDTH = 60  # the Size min and max boxes' smallest width (they widen to fill a wider dock)

def _size_text(number):  # 1000000 -> '1e6', 150000 -> '1.5e5', 123456 -> '123456', 3000 -> '3000'
    # the short form only from 100,000 (where zeros get hard to count), and only if it is shorter and exact
    text = str(number)
    if number >= 100000:
        mantissa, exponent = f"{number:e}".split("e")
        short = f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"
        if len(short) < len(text) and float(short) == number:
            return short
    return text

def _size_number(text):  # '1e6', '1,000,000', '1000000' -> 1000000; None if not a number
    try:
        number = float(text.replace(",", "").strip())
    except ValueError:  # e.g. '', '.', '1e' (a half-typed number)
        return None
    return int(round(number)) if math.isfinite(number) else None  # '1e400' is inf

class SizeRange(ValuedContainerWidget):  # 'min - max' number boxes used as one setting; value (min, max)
    """
    Two number boxes with a hyphen between them, for widget_type=SizeRange in @magicgui. magicgui's own TupleEdit has
    no room for the hyphen (its value is read from every child widget).
    The boxes are text boxes, not spin boxes, so that a large number can be typed and shown as 1e6, 2.5e5, ... (see
    _size_text), and so they need no room for -/+ buttons. A number is rounded to a whole number and limited to .max.
    When its box is left or Enter is pressed, it is rewritten in the short form, and anything that isn't a number
    puts the box's last number back. max_typed: a max has been typed in its box (not only set by the program).
    """
    def __init__(self, value=(0, 0), **kwargs):  # kwargs: name, label, tooltip, ... as magicgui passes them
        self.low, self.high = LineEdit(), LineEdit()
        super().__init__(widgets=[self.low, Label(value="-"), self.high], layout="horizontal", labels=False, **kwargs)
        self.margins = (0, 0, 0, 0)
        self._numbers = [0, 0]  # the boxes' numbers, as last read
        self._max = 1000000000
        self.max_typed = False  # a max typed by hand: image_changed keeps it (Find nuclei)
        for i, box in enumerate((self.low, self.high)):
            # only digits, '.', ',' and one 'e' can be typed (a half-typed number such as '1e' is allowed until read)
            box.native.setValidator(QRegularExpressionValidator(QRegularExpression(r"[0-9.,]*([eE][0-9]*)?")))
            box.native.editingFinished.connect(partial(self._read_box, i))
            # napari's theme sets a min-width that a stylesheet is needed to replace (it overrides setMinimumWidth)
            box.native.setStyleSheet(f"min-width: {SIZE_BOX_WIDTH}px;")
        self.value = value

    def _number(self, i):  # box i's number as typed now, limited to .max; its last read number if it isn't a number
        number = _size_number((self.low, self.high)[i].value)
        return self._numbers[i] if number is None else min(number, self._max)

    def _read_box(self, i):  # box i left or Enter pressed: reads its number, rewrites it in the short form
        if i == 1 and self.high.native.isModified():  # (Qt marks a box modified only when it is typed in)
            self.max_typed = True
        self._numbers[i] = self._number(i)
        (self.low, self.high)[i].value = _size_text(self._numbers[i])
        self.changed.emit(self.value)

    def get_value(self):  # (min, max)
        # read from the boxes as they are now: a click on the panel's button doesn't always leave the box first
        return self._number(0), self._number(1)

    def set_value(self, value):  # value: (min, max)
        self._numbers = [min(max(int(number), 0), self._max) for number in value]
        self.low.value, self.high.value = (_size_text(number) for number in self._numbers)

    @property
    def max(self):  # the largest number the boxes take
        return self._max

    @max.setter
    def max(self, value):  # sets the largest number both boxes take, lowering either number above it
        self._max = value
        self.set_value(self._numbers)

FIND_NUCLEI_OPTIONS = dict(  # Find nuclei panel's widget options (tooltips: a few words each)
    Image={"widget_type": "ComboBox", "choices": [], "tooltip": "Image to analyse"},
    Channel={"widget_type": "ComboBox", "choices": [], "tooltip": "Image channel to analyse"},
    Threshold={"min": 0, "max": 1000000000, "step": 1, "value": 200, "tooltip": "Minimum intensity for nuclei"},
    Size={"widget_type": SizeRange, "value": (3000, 1000000),
          "tooltip": "Size range for nuclei, in voxels (0: no limit). In the panel, choosing an image sets the max to "
                     "its size, until you type a max"},
    name_user={"label": "Name", "widget_type": "LineEdit", "value": "Auto", "tooltip": "Name of the result layer"},
    remove_edges={"label": "Remove Edges", "widget_type": "CheckBox", "value": True,
                  "tooltip": "Remove nuclei touching the image's edges"},
    Split={"label": "Split (0-100)", "min": 0, "max": 100, "step": 1, "value": 0,
           "tooltip": "Split touching nuclei (0: off)"},
)

@magicgui(call_button="Find nuclei", **FIND_NUCLEI_OPTIONS)
def find_nuclei_widget(Image: str, Channel: str, Threshold: int = 200,  # Find nuclei panel
                       Size: tuple = (3000, 1000000), remove_edges: bool = True, Split: int = 0,
                       name_user: str = "Auto"):
    find_nuclei_widget.enabled = False  # no second click while running
    try:
        layer, c = viewer.layers[Image], int(Channel)
        min_size, max_size = Size
        nuclei = nucleate(get_volume(layer, c), threshold=Threshold, min_size=min_size, max_size=max_size, split=Split,
                          remove_edges=remove_edges)
        _add_result(nuclei, name_user, 'Nuclei', 'nuclei', layer.name, c,
                    NucleiInfo(image_id=layer_id(layer), channel=c, threshold=Threshold, min_size=min_size,
                               max_size=max_size, remove_edges=remove_edges, split=Split), like=layer)
    finally:
        find_nuclei_widget.enabled = True  # re-enabled even if the analysis fails

FIND_FOCI_OPTIONS = dict(  # Find foci panel's widget options (tooltips: a few words each)
    Image={"widget_type": "ComboBox", "choices": [], "tooltip": "Image to analyse"},
    Channel={"widget_type": "ComboBox", "choices": [], "tooltip": "Image channel to analyse"},
    Objects={"widget_type": "ComboBox", "choices": [], "tooltip": "Objects to find foci in (None: whole image)"},
    bgnorm={"label": "Background normalise", "widget_type": "CheckBox", "value": True,
            "tooltip": "Subtract each object's background"},
    out_of_bounds={"label": "Out of bounds", "widget_type": "CheckBox", "value": False,
                   "tooltip": "Let foci extend outside their object"},
    Split={"label": "Split (0-100)", "min": 0, "max": 100, "step": 1, "value": 100,
           "tooltip": "Split foci with several peaks (0: off)"},
    Threshold={"min": 0, "max": 1000000000, "step": 1, "value": 200, "tooltip": "Minimum intensity for foci"},
    Size={"widget_type": SizeRange, "value": (50, 0), "tooltip": "Size range for foci, in voxels (0: no limit)"},
    name_user={"label": "Name", "widget_type": "LineEdit", "value": "Auto", "tooltip": "Name of the result layer"},
)

@magicgui(call_button="Find foci", **FIND_FOCI_OPTIONS)
def find_foci_widget(Image: str, Channel: str, Objects: str, Threshold: int = 200,  # Find foci panel
                     Size: tuple = (50, 0), bgnorm: bool = True, out_of_bounds: bool = False, Split: int = 100,
                     name_user: str = "Auto"):
    find_foci_widget.enabled = False  # no second click while running
    try:
        layer, c = viewer.layers[Image], int(Channel)
        objects_layer = mask_data = None  # Objects None: the whole image (findfoci_combined)
        if Objects != pipeline.NO_RESULT:
            objects_layer = viewer.layers[Objects]  # any labels layer: foci are searched for inside its objects
            try:
                mask_data, warning = get_objects(objects_layer, layer, c)
            except ValueError as error:  # e.g. objects made for another image: say so rather than run
                napari.utils.notifications.show_error(f"Find foci: {error}")
                return
            if warning:
                napari.utils.notifications.show_warning(f"Find foci: {warning}")
        min_size, max_size = Size
        foci = findfoci_combined(get_volume(layer, c), mask_data, threshold=Threshold, min_size=min_size,
                                 max_size=max_size, bgnorm=bgnorm, out_of_bounds=out_of_bounds, split=Split)
        _add_result(foci, name_user, 'Foci', 'foci', layer.name, c,
                    FociInfo(image_id=layer_id(layer), channel=c, threshold=Threshold,
                             object_id=layer_id(objects_layer) if objects_layer is not None else None,
                             min_size=min_size, max_size=max_size, split=Split, bgnorm=bgnorm,
                             out_of_bounds=out_of_bounds),
                    like=layer)
    finally:
        find_foci_widget.enabled = True  # re-enabled even if the analysis fails

PAD_OBJECTS_OPTIONS = dict(  # Pad objects panel's widget options (tooltips: a few words each)
    Objects={"widget_type": "ComboBox", "choices": [], "tooltip": "Objects to pad"},
    Pixels={"min": 0, "max": 1000, "step": 1, "value": 5, "tooltip": "Pixels to grow each object by"},
    included={"label": "Include object", "widget_type": "CheckBox", "value": True,
              "tooltip": "Keep the objects, not just the ring around them"},
    merge={"label": "Merge objects", "widget_type": "CheckBox", "value": False, "tooltip": "Merge objects that touch"},
    Contact={"label": "Contact (1-100)", "min": 1, "max": 100, "step": 1, "value": 1,
             "tooltip": "How much objects must touch to merge"},
    name_user={"label": "Name", "widget_type": "LineEdit", "value": "Auto", "tooltip": "Name of the result layer"},
)

@magicgui(call_button="Pad objects", **PAD_OBJECTS_OPTIONS)
def pad_objects_widget(Objects: str, Pixels: int = 5, included: bool = True,  # Pad objects panel
                       merge: bool = False, Contact: int = 1, name_user: str = "Auto"):
    pad_objects_widget.enabled = False  # no second click while running
    try:
        objects_layer = viewer.layers[Objects]
        padded = pad_objects(np.ascontiguousarray(objects_layer.data), Pixels, included, merge, Contact)
        meta = objects_layer.metadata
        _add_result(padded, name_user, 'Padded', 'padded', meta['parent'], meta['channel'],
                    PadInfo(object_id=layer_id(objects_layer), pixels=Pixels, included=included, merge=merge,
                            contact=Contact), like=objects_layer)
    finally:
        pad_objects_widget.enabled = True  # re-enabled even if padding fails

def _add_result(mask, name_user, default_name, labeltype, parent, c, analysis,  # adds a result as a labels layer
                like):
    """
    like: the layer it was made from, whose z, y and x scale and units the result takes (_mask_scale). The layer is
    named name_user, or default_name if that is blank or 'Auto'; labeltype, parent, c and analysis are its metadata's
    'type', 'parent', 'channel' and 'analysis' (group 2).
    """
    name = name_user.strip()
    if name.lower() in ("", "auto"):
        name = default_name
    scale, units = _mask_scale(like, mask.ndim)
    # metadata given to add_labels, so it is there when the widgets hear the layer was inserted.
    # napari makes a taken name unique: Nuclei, Nuclei [1], Nuclei [2], ...
    label_layer = viewer.add_labels(mask, name=name, scale=scale, units=units,
                                    metadata={'type': labeltype, 'parent': parent, 'channel': str(c),
                                              'analysis': analysis})
    label_layer.contour = 2

def _mask_scale(layer, ndim):  # (scale, units) of a layer's z, y, x axes (y, x for a 2D mask): for a mask made from it
    if isinstance(layer, napari.layers.Image):
        try:
            axes = image_axes(layer)
        except ValueError:  # not 2D to 5D (the analysis has refused it already)
            axes = ""
        found = [axes.index(axis) for axis in "ZYX"[3 - ndim:] if axis in axes]
        if len(found) == ndim:
            return [layer.scale[i] for i in found], [layer.units[i] for i in found]
    return list(layer.scale[-ndim:]), list(layer.units[-ndim:])

def image_changed(widget, image_name, size_to_image=False):  # a panel's Channel choices and limits for the image
    """
    size_to_image: the Size range's max set to the image's size (its voxels) too, each time an image is chosen, until
    a max is typed in its box: from then on that max is kept for every image, even above an image's size (Find nuclei:
    no nucleus is left out by size until a max is set by hand). The min is kept (up to the image's size).
    """
    if not image_name:
        return
    layer = viewer.layers[image_name]
    data = layer.data
    try:
        axes = image_axes(layer)
    except ValueError:  # not 2D to 5D: the analysis says so when clicked
        axes = pipeline.POSITIONAL_AXES[3]
    sizes = dict(zip(axes, data.shape))
    widget.Channel.choices = list(range(sizes.get('C', 1)))  # one choice unless the image has channels
    widget.Channel.enabled = 'C' in axes
    widget.Threshold.max = np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else int(data.max())
    voxels = int(np.prod([sizes.get(a, 1) for a in 'ZYX']))
    if size_to_image and widget.Size.max_typed:  # the max typed by hand kept, even above this image's size
        widget.Size.max = max(voxels, widget.Size.value[1])
    else:
        widget.Size.max = voxels  # (the boxes take no more: a number above it is lowered to it)
        if size_to_image:
            widget.Size.value = (widget.Size.value[0], voxels)

def update_dropdowns(event=None):  # refreshes the Image and Objects dropdowns from viewer.layers
    images = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
    find_nuclei_widget.Image.choices = images
    find_foci_widget.Image.choices = images
    labels = [l for l in viewer.layers if isinstance(l, napari.layers.Labels)]
    objects = find_foci_widget.Objects
    pipeline.set_choices(objects, [l.name for l in labels] + [pipeline.NO_RESULT])  # every labels layer, then None
    found_in = [l.name for l in labels if l.metadata.get('type') != 'foci']  # (foci are not objects to search in)
    if objects.value is None and found_in:  # nothing chosen: the first labels layer that isn't foci is chosen
        objects.value = found_in[0]
    pad_objects_widget.Objects.choices = [l.name for l in labels if 'type' in l.metadata]  # only layers made here
    update_buttons()

# each analysis panel, the dropdowns its button needs a choice in, and why it is greyed out until they have one
# (update_buttons; main connects the dropdowns to it)
PANEL_CHOICES = ((find_nuclei_widget, ("Image",), "Choose an image first"),
                 (find_foci_widget, ("Image", "Objects"), "Choose an image and objects first"),
                 (pad_objects_widget, ("Objects",), "Choose objects first"))

def update_buttons(*_):  # each analysis panel's button greyed out until its dropdowns have a choice; why as its tooltip
    for panel, keys, why in PANEL_CHOICES:
        ready = all(panel[key].value is not None for key in keys)
        panel.call_button.enabled = ready
        panel.call_button.tooltip = None if ready else why

def _show_panel(header, panel, title, shown):  # shows or hides a panel under its header button, with an arrow to match
    # the arrow is text, so it takes the theme's text colour (an icon or Qt arrow can be drawn black on the dark theme)
    header.setText(f"{'▼' if shown else '▶'}  {title}")
    panel.native.setVisible(shown)


########################################################################################################################
###                                                                                                                  ###
###   12. BATCH ANALYSE                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# The analysis panels as pipeline steps for Batch analyse. The Batch analyse panel, the pipeline window, pipeline files,
# the run itself, the data analysis steps and the tables are in immersa_pipeline_tools.py, which never imports this
# file (see the header's Conventions). Instead, each StepType in STEP_TYPES hands it what it needs (its fields are
# described at StepType, in that file): chiefly the panel and its widget options, from which each step's settings
# widgets are made (the panel's widgets without its button), and run, which analyses one image.
# The run functions are called in worker threads, several images at once, so they must not touch the viewer or any
# widget. Each image is read from its file (Harmony archive ticked: a field, from its planes), not from a layer, and its
# results are kept only until they are measured for the tables.
#
# FLOW (separate helpers, not one chain; "=>" is what each returns)
#   _batch_find_nuclei(image, results, settings)  => nuclei mask
#     |- _batch_channel                              the chosen channel (ValueError if the image hasn't it:
#                                                    pipeline.image_channel)
#     |- nucleate
#   _batch_find_foci(image, results, settings)    => foci mask
#     |- _batch_channel
#     |- findfoci_combined                           in the objects of the chosen earlier result
#   _batch_pad_objects(image, results, settings)  => padded mask of the chosen earlier result
#     |- pad_objects
#                                                    all three called by immersa_pipeline_tools.py's _analyse_image,
#                                                    for each step of each image
#   STEP_TYPES                                    => given to pipeline.BatchPanel in RUN

def _batch_find_nuclei(image, results, settings):  # Find nuclei step on one image -> nuclei mask
    """
    image: the whole image array, (channel, z, y, x) or (z, y, x). results: the masks of the steps above, by name (not
    used). settings: the Find nuclei panel's settings by parameter name (see pipeline.Step).
    """
    min_size, max_size = settings['Size']
    return nucleate(_batch_channel(image, settings['Channel']), threshold=settings['Threshold'], min_size=min_size,
                    max_size=max_size, remove_edges=settings['remove_edges'], split=settings['Split'])

def _batch_find_foci(image, results, settings):  # Find foci step on one image -> foci mask
    """
    As _batch_find_nuclei; settings['Objects'] is the name of the result above whose objects the foci are found in
    (pipeline.NO_RESULT: the whole image). The objects come from the same image, so they always match its size and need
    none of get_objects' checks.
    """
    min_size, max_size = settings['Size']
    objects = None if settings['Objects'] == pipeline.NO_RESULT else results[settings['Objects']]
    return findfoci_combined(_batch_channel(image, settings['Channel']), objects,
                             threshold=settings['Threshold'], min_size=min_size, max_size=max_size,
                             bgnorm=settings['bgnorm'], out_of_bounds=settings['out_of_bounds'],
                             split=settings['Split'])

def _batch_pad_objects(image, results, settings):  # Pad objects step on one image -> padded mask
    return pad_objects(np.ascontiguousarray(results[settings['Objects']]), settings['Pixels'], settings['included'],
                       settings['merge'], settings['Contact'])

def _batch_channel(image, channel):  # one channel's 3D (z, y, x) stack of an image array; ValueError if it has none
    if image.ndim not in (3, 4):
        raise ValueError(f"the image is {image.ndim}D, not (z, y, x) or (channel, z, y, x)")
    return pipeline.image_channel(image, channel)  # (the measurements' check too)

STEP_TYPES = (  # the image steps a pipeline can have, in the order the pipeline window lists them
    pipeline.StepType(key='find_nuclei', title='FIND NUCLEI', panel=find_nuclei_widget, options=FIND_NUCLEI_OPTIONS,
                      result_name='Nuclei', run=_batch_find_nuclei, tooltip="Find nuclei in one channel"),
    pipeline.StepType(key='find_foci', title='FIND FOCI', panel=find_foci_widget, options=FIND_FOCI_OPTIONS,
                      result_name='Foci', run=_batch_find_foci, inputs=('Objects',), parent='Objects',
                      none_allowed=('Objects',), tooltip="Find foci in one channel, inside objects"),
    pipeline.StepType(key='pad_objects', title='PAD OBJECTS', panel=pad_objects_widget, options=PAD_OBJECTS_OPTIONS,
                      result_name='Padded', run=_batch_pad_objects, inputs=('Objects',), channel_from='Objects',
                      enabled_by={'Contact': 'merge'}, tooltip="Grow objects outwards, or keep the ring around them"),
)


########################################################################################################################
###                                                                                                                  ###
###   13. SIDE SLIDERS                                                                                               ###
###                                                                                                                  ###
########################################################################################################################
# napari shows a slider for each axis it doesn't display (timepoint, channel, z), as rows under the image. Here the
# sliders other than channels' become vertical columns on the image's left (between it and the layer list), slice 0 at
# the bottom; channel sliders stay under the image. napari has no setting for this, so its own slider rows (QtDims'
# QtDimSliderWidgets) are moved and turned upright, not rebuilt: playing (and its speed and loop menu), typing a slice
# or an axis name, click-to-jump and the keyboard shortcuts are napari's own and work as before.
# This uses napari's internals (the viewer's layout, QtDims and its rows), so it is tied to the napari version the
# installers pin (tests/test_gui.py checks it). If they aren't as expected, napari's sliders are left as they are,
# under the image, and a line printed says why: the side sliders are never needed.
# napari rebuilds every row when the number of axes changes (dims.events.ndim, before this group's handler, as QtDims
# connects first), so the rows are placed again then, and whenever a layer is added or removed (which axis is a
# channel may change: _channel_axes). napari still shows and hides each row (displayed axes, axes of one step), sizes
# its labels, and plays; only the height it keeps for its rows under the image counts the rows left there.
#
# FLOW (in call order; called by main)
#   use_side_sliders(viewer)
#     SideSliders(viewer)                              (napari not laid out as expected: None, the reason printed)
#     1. the canvas and an empty column side by side, where the canvas was (napari's QtViewer layout), in a holder
#        made inside the viewer
#     2. QtDims' minimum height: _bottom_height in place of napari's (the rows left under the image only)
#     3. dims ndim changed, layer added or removed -> _place()
#     4. _place()                                      => each row in the column (upright) or under the image
#          |- rows napari has dropped taken out of the column
#          |- _channel_axes                               the viewer axes that are an image's channels
#          |- _upright(row)                               its parts top to bottom, its slider vertical, 0 at the bottom
#               |- _napari_dims_slider                       napari's minimum slider length
#          |- _bottom_height                              QtDims kept as high as its rows under the image
#   => the SideSliders (main keeps it), or None with napari's sliders left as they are

def use_side_sliders(viewer):  # the sliders other than channels' as columns left of the image; None if napari differs
    """
    Returns the SideSliders (kept by main, so it isn't collected), or None with napari's sliders left under the
    image and the reason printed (a napari other than the one the installers pin may be laid out otherwise).
    """
    try:
        return SideSliders(viewer)
    except (ValueError, AttributeError, TypeError) as error:
        print(f"Immersa: the sliders stay under the image ({error})")
        return None

def _napari_dims_slider():  # napari's slider row module (its SLIDER_MINIMUM_WIDTH); None if it has moved
    try:
        from napari._qt.widgets import qt_dims_slider
        return qt_dims_slider
    except ImportError:
        return None

class SideSliders:  # napari's slider rows, other than channels', as vertical columns left of the image
    def __init__(self, viewer):  # moves the canvas into a row with the column; ValueError if napari isn't as expected
        """
        napari's layout is checked before anything is moved, so a ValueError leaves the viewer as it was.
        """
        from qtpy.QtWidgets import QHBoxLayout, QWidget
        qt_viewer = getattr(viewer.window, '_qt_viewer', None)
        dims, canvas = getattr(qt_viewer, 'dims', None), getattr(getattr(qt_viewer, 'canvas', None), 'native', None)
        layout = canvas.parentWidget().layout() if canvas is not None and canvas.parentWidget() else None
        if dims is None or layout is None or layout.indexOf(canvas) < 0 or not hasattr(dims, 'slider_widgets'):
            raise ValueError("napari's viewer isn't laid out as napari 0.10 lays it out")
        self.viewer, self.dims = viewer, dims
        # 1. the column and the canvas, side by side, in the canvas's place
        self.column = QWidget()
        column_layout = QHBoxLayout(self.column)
        column_layout.setContentsMargins(2, 0, 2, 0)
        column_layout.setSpacing(3)
        # made inside napari's viewer: a canvas moved into a window of its own (a widget with no parent) loses its
        # OpenGL context
        holder = QWidget(canvas.parentWidget())
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        index = layout.indexOf(canvas)
        layout.removeWidget(canvas)
        row.addWidget(self.column)
        row.addWidget(canvas, 1)
        layout.insertWidget(index, holder, 1)
        # 2-3. QtDims' height for its rows under the image only; rows placed again when they change
        dims._set_minimum_height = self._bottom_height  # (an instance attribute: napari calls it on itself)
        viewer.dims.events.ndim.connect(self._place)
        viewer.layers.events.inserted.connect(self._place)
        viewer.layers.events.removed.connect(self._place)
        self._place()

    def _place(self, event=None):  # each slider row in the column (upright) or under the image (channels)
        """
        A row napari has dropped (it removes it from QtDims' layout only, and deletes it later) is taken out of the
        column first, so it never shows there.
        """
        layout = self.column.layout()
        for i in reversed(range(layout.count())):
            row = layout.itemAt(i).widget()
            if row is not None and not any(row is current for current in self.dims.slider_widgets):
                layout.removeWidget(row)
                row.hide()
        channels = self._channel_axes()
        for axis, row in enumerate(self.dims.slider_widgets):
            if axis in channels:
                if row.parentWidget() is not self.dims:
                    self._upright(row, False)
                    self.dims.layout().addWidget(row)
            elif row.parentWidget() is not self.column:
                self._upright(row, True)
                self.column.layout().addWidget(row)
        self._bottom_height()

    def _channel_axes(self):  # the viewer axes that are a channel axis of an image layer (image_axes)
        axes = set()
        ndim = self.viewer.dims.ndim
        for layer in self.viewer.layers:
            if isinstance(layer, napari.layers.Image):
                try:
                    letters = image_axes(layer)
                except ValueError:  # not 2D to 5D: no channel axis known
                    continue
                if 'C' in letters:
                    axes.add(ndim - layer.ndim + letters.index('C'))  # layers line up on their last axes
        return axes

    @staticmethod
    def _upright(row, upright):  # a slider row's parts top to bottom, its slider vertical (0 at the bottom), or back
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QBoxLayout, QSizePolicy, QWidget
        row.layout().setDirection(QBoxLayout.Direction.TopToBottom if upright else QBoxLayout.Direction.LeftToRight)
        slider = row.slider
        slider.setOrientation(Qt.Orientation.Vertical if upright else Qt.Orientation.Horizontal)
        slider.setInvertedAppearance(upright)  # slice 0 at the bottom (napari's click-to-jump follows it)
        slider.setInvertedControls(upright)  # the wheel and arrow keys move it the way it looks
        # napari's minimum slider width is for a row: a column has it as its minimum height instead
        length = getattr(_napari_dims_slider(), 'SLIDER_MINIMUM_WIDTH', 150)
        slider.setMinimumWidth(0 if upright else length)
        slider.setMinimumHeight(length if upright else 0)
        separator = row.findChild(QWidget, 'slice_label_sep')
        if separator is not None:  # the line between the slice and the total: across the column, or upright in a row
            if upright:
                separator.setFixedSize(14, 1)
            else:
                separator.setFixedSize(1, 14)
        row.setSizePolicy(QSizePolicy.Policy.Fixed if upright else QSizePolicy.Policy.Preferred,
                          QSizePolicy.Policy.Expanding if upright else QSizePolicy.Policy.Fixed)

    def _bottom_height(self):  # QtDims' minimum height: napari's, counting only the rows shown under the image
        self.dims._update_slider_height()
        shown = sum(1 for row, displayed in zip(self.dims.slider_widgets, self.dims._displayed_sliders)
                    if displayed and row.parentWidget() is self.dims)
        self.dims.setMinimumHeight(int(shown * self.dims.SLIDERHEIGHT))


########################################################################################################################
###                                                                                                                  ###
###   14. CHANNEL LOOKS                                                                                              ###
###                                                                                                                  ###
########################################################################################################################
# napari gives an image layer one look: contrast limits, the contrast slider's range, colour map and gamma. A
# multichannel image is one layer (the panels read its channels from it: group 2), shown a channel at a time with the
# channel slider, so here each channel keeps a look of its own, put on the layer whenever the slider shows that channel:
#   layer.metadata['channel_looks'] = {'shown': the channel whose look the layer has (None until one is put on),
#                                      'looks': {channel: ChannelLook}}   (an image with no channels: channel 0 only)
# A new image (an image layer added without looks: opened, View image) starts on its channel 0, its middle z plane and
# its first timepoint; the sliders are the viewer's, so the images already open move with them. Each channel's first
# look is made from that plane: contrast limits from its lowest to its highest value there (auto-contrast once), the
# slider's range the channel's range (napari's estimate), napari's colour map and gamma (grey, 1). All are made when the
# image is added (about 6 ms a channel for 10 x 2160 x 2160), so no channel takes a look edited on another. A change to
# the look (napari's layer controls, or its contrast popup) is kept for the channel shown. With napari's continuous
# auto-contrast on, the limits follow the plane shown and aren't kept (napari slices the new channel before the slider's
# handler here runs, so they would be kept for the channel before); turning it off keeps the limits shown. A layer added
# with looks (napari's Duplicate copies the metadata dict, not the records in it) gets its own record of them, so its
# changes don't reach the original. A look put on sets only what differs (about 4 ms for the contrast, 9 ms with colour
# map and gamma, beside napari's own time to show the next channel: ~100 ms measured without a graphics card). RGB and
# non-image layers are left alone.
#
# FLOW (in call order; called by main)
#   use_channel_looks(viewer)
#   image layer added      -> _looks_added(event)
#     1. image_axes(layer)                             (RGB, or not 2D to 5D: left alone)
#     2. looks brought for as many channels: its own record of them; else, a new image:
#          _start_position(layer, axes)                => its data position at channel 0, middle z, first timepoint
#          _first_look(layer, axes, position, channel) => a ChannelLook for each channel, from its plane there
#          the viewer's sliders moved to the position
#     3. its look's events connected                   -> _remember_look
#     4. _show_look(layer)                             => the look of the channel shown put on the layer
#          |- _shown_step(layer, axes, 'C')               the channel the viewer shows (group 2)
#   channel (or any) slider moved -> _show_looks()     => _show_look for each layer with looks
#   look changed (contrast, slider range, colour map, gamma, auto-contrast) -> _remember_look(event)
#                                                      => kept for the channel shown (not while _show_look puts one on)

@dataclass(frozen=True)
class ChannelLook:  # one channel's look, as napari's layer controls set it
    contrast_limits: tuple
    contrast_limits_range: tuple  # the contrast slider's ends
    colormap: object              # napari Colormap
    gamma: float

_putting_look = False  # True while _show_look puts a look on a layer: the layer's events then aren't changes to keep

def use_channel_looks(viewer):  # each channel of an image keeps its own look; a new image starts at channel 0, middle z
    viewer.layers.events.inserted.connect(_looks_added)
    viewer.dims.events.current_step.connect(_show_looks)

def _looks_added(event):  # an image layer added: its channels' looks (a new image: its start and first looks)
    layer = event.value
    if not isinstance(layer, napari.layers.Image) or layer.rgb:
        return
    try:
        axes = image_axes(layer)
    except ValueError:  # not 2D to 5D
        return
    channels = layer.data.shape[axes.index('C')] if 'C' in axes else 1
    brought = layer.metadata.get('channel_looks')
    if brought is not None and len(brought['looks']) == channels:  # 2. a copy, or napari adding the layer again
        looks = dict(brought['looks'])
    else:  # 2. a new image (or one whose channels changed): its start
        position = _start_position(layer, axes)
        looks = {channel: _first_look(layer, axes, position, channel) for channel in range(channels)}
        # the viewer's sliders moved to it (layers line up on their last axes)
        world, offset = layer.data_to_world(position), viewer.dims.ndim - layer.ndim
        moved = [i for i, letter in enumerate(axes) if letter in "CZT"]
        if moved:
            viewer.dims.set_point([offset + i for i in moved], [world[i] for i in moved])
    layer.metadata['channel_looks'] = {'shown': None, 'looks': looks}
    for name in ('contrast_limits', 'contrast_limits_range', 'colormap', 'gamma', 'auto_contrast'):
        getattr(layer.events, name).connect(_remember_look)  # (connecting again, for a layer added again, does nothing)
    _show_look(layer)

def _start_position(layer, axes):  # a new image's data position: channel 0, middle z plane, first timepoint
    position = list(layer.world_to_data(viewer.dims.point))  # the y and x it has don't matter
    for i, letter in enumerate(axes):
        if letter in "CT":
            position[i] = 0
        elif letter == "Z":
            position[i] = (layer.data.shape[i] - 1) // 2
    return position

def _first_look(layer, axes, position, channel):  # a channel's first look, from its plane at the start position
    """
    Contrast limits: the plane's lowest and highest values (the channel's range if the plane is flat). Slider range:
    the channel's range as napari estimates it (calc_data_range: every value, or for a channel of over 10 million
    values its first, middle and last planes), widened to the limits. Colour map and gamma: the layer's, as napari made
    it. The plane and channel are views of the data, not copies.
    """
    from napari.layers.utils.layer_utils import calc_data_range
    data = layer.data
    plane = data[tuple(channel if letter == 'C' else int(position[i]) if letter in "TZ" else slice(None)
                       for i, letter in enumerate(axes))]
    whole = tuple(float(value) for value in calc_data_range(data[tuple(channel if letter == 'C' else slice(None)
                                                                       for letter in axes)]))
    low, high = float(np.min(plane)), float(np.max(plane))
    if high <= low:
        low, high = whole
    if high <= low:
        high = low + 1
    return ChannelLook((low, high), (min(low, whole[0]), max(high, whole[1])), layer.colormap, float(layer.gamma))

def _show_look(layer):  # the look of the channel the viewer shows put on a layer, unless it has it already
    """
    Only what differs from the layer's look is set, the slider's range before the limits (napari fits limits into the
    range). With continuous auto-contrast on, napari's limits for the plane shown are left; the colour map and gamma
    are still put on.
    """
    global _putting_look
    record = layer.metadata.get('channel_looks')
    if record is None:
        return
    try:
        channel = _shown_step(layer, image_axes(layer), 'C')
    except ValueError:  # its data no longer 2D to 5D
        return
    if channel == record['shown'] or channel not in record['looks']:
        return
    record['shown'], look = channel, record['looks'][channel]
    _putting_look = True
    try:
        if not layer.auto_contrast:
            if tuple(layer.contrast_limits_range) != look.contrast_limits_range:
                layer.contrast_limits_range = look.contrast_limits_range
            if tuple(layer.contrast_limits) != look.contrast_limits:
                layer.contrast_limits = look.contrast_limits
        if layer.colormap.name != look.colormap.name:
            layer.colormap = look.colormap
        if layer.gamma != look.gamma:
            layer.gamma = look.gamma
    finally:
        _putting_look = False

def _show_looks(event=None):  # the sliders moved: each layer with looks given the look of the channel it shows
    for layer in viewer.layers:
        _show_look(layer)

def _remember_look(event):  # a layer's look changed: kept for the channel it shows
    """
    With continuous auto-contrast on, the look keeps the limits and slider range it had (napari's are for the plane
    shown: see the group's description).
    """
    layer = event.source
    record = layer.metadata.get('channel_looks')
    if _putting_look or record is None or record['shown'] not in record.get('looks', {}):
        return
    old = record['looks'][record['shown']]
    limits, span = ((old.contrast_limits, old.contrast_limits_range) if layer.auto_contrast else
                    (tuple(layer.contrast_limits), tuple(layer.contrast_limits_range)))
    record['looks'][record['shown']] = ChannelLook(limits, span, layer.colormap, float(layer.gamma))


########################################################################################################################
###                                                                                                                  ###
###   15. RUN                                                                                                        ###
###                                                                                                                  ###
########################################################################################################################
# main() starts Immersa. It runs from the immersa command (installed with pip: see README.md; __main__.py reads the
# command line, so --help and --version answer without loading napari), from python immersa.py, or from napari
# immersa.py. Image files given after the command (immersa image1.tif image2.tif) are opened once the panels are docked.
# napari's window is built hidden and shown once it is finished (show_window). napari maximises a window it shows, if it
# was maximised when it last closed; on Windows the widgets only hear of the maximised size once Qt's events run, so
# anything that raised the window's minimum size before then (the warm-up layer's controls did) resized the window to
# its old size, still flagged maximised: small, in the screen's top-left corner.
#
# FLOW (in order)
#    1. warm_up_numba()                                compiles the numba functions
#    2. use_fast_contours()                            faster contour drawing
#    3. napari.Viewer(show=False)                      makes napari's window, hidden until step 12
#       keep_depth_test(viewer)                        napari's depth test set again on each OpenGL context its
#                                                      canvas gets (else foci are hidden under nuclei)
#    4. use_immersa_icon(viewer)                       Immersa's icon (immersa.ico) in place of napari's logo
#    5. use_side_sliders(viewer)                       the z and timepoint sliders as columns left of the image
#    6. tiny labels layer added, removed               loads napari's labels code now rather than on the first click
#    7. pipeline.BatchPanel(STEP_TYPES, PANEL_WIDTH,   the Batch analyse panel; its View images opens the files chosen
#                           view_harmony_image,        with viewer.open, as File > Open does
#                           viewer.open)
#    8. harmony.CompilePanel(on_compiled,              the Harmony compile panel. on_compiled is batch_panel.
#                            view_harmony_image)       set_image_folder: a compile that writes every file makes its
#                                                      output folder Batch analyse's image folder. Both panels' layout
#                                                      windows add an image with View image by view_harmony_image
#    9. panels laid out                                the three analysis panels, then Batch analyse and Harmony
#                                                      compile, in a scroll area, each under a header button that
#                                                      shows or hides it (_show_panel; hidden at start), with
#                                                      dividers between them
#   10. events connected                               layer about to be added -> fit_layer_units
#                                                      (fit_units_on_insert); tick boxes -> the settings they enable
#                                                      (pipeline.link_enabled); Image dropdowns -> image_changed;
#                                                      layers added / removed / renamed -> update_dropdowns; Image
#                                                      or Objects chosen -> update_buttons; image added, sliders
#                                                      moved -> channel looks (use_channel_looks)
#   11. scroll area docked on the right                PANEL_WIDTH wide to start
#   12. show_window(viewer, dock)                      the finished window shown, with napari's saved size, position
#                                                      and maximised state; the dock kept on the right; Qt's events run
#          |- _windows_class_icon(window)                 Windows: Immersa's icon as its window class's icon too
#   13. the images given opened                        each one's 'inserted' event fills the dropdowns
#   14. log_window and on_ready queued                 called once the event loop starts, i.e. the window is drawn:
#                                                      the window's state printed (for the log); on_ready (the immersa
#                                                      command's: closes the splash, splash.py)
#   15. napari.run()

ICON_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "immersa.ico")  # the app icon, 16 to 256 px

def main(images=(), on_ready=None):  # starts Immersa: napari with the panels docked, the image files given opened
    """
    viewer, batch_panel and harmony_panel are module globals: the panels' functions use viewer (e.g. viewer.layers);
    side_sliders keeps the SideSliders (or None) alive.
    on_ready(): called once everything is made and the event loop has started (the immersa command closes its splash).
    """
    global viewer, batch_panel, harmony_panel, side_sliders
    from qtpy.QtWidgets import QWidget, QVBoxLayout, QScrollArea, QPushButton
    from qtpy.QtCore import Qt, QTimer

    # 1-2. the numba functions compiled (in this thread) before the viewer opens; the faster contours put in place
    warm_up_numba()
    use_fast_contours()

    # 3-5. napari's window, with its depth test kept, Immersa's icon and the side sliders
    viewer = napari.Viewer(title="Immersa", show=False)  # shown once finished (show_window; the group's description)
    keep_depth_test(viewer)
    use_immersa_icon(viewer)
    side_sliders = use_side_sliders(viewer)  # the z and timepoint sliders left of the image (group 13)

    # 6. add and remove a tiny labels layer: napari's first labels layer loads ~0.3 s of modules, so this moves that
    # wait off the first click. Done before the events are connected, so the widgets don't see it
    _warm_layer = viewer.add_labels(np.zeros((1, 8, 8), dtype=np.uint16), name="warm-up")
    _warm_layer.contour = 2
    viewer.layers.remove(_warm_layer)
    del _warm_layer

    # 7. Batch analyse: .native is its Qt widget, as for the magicgui panels, so it is laid out the same way below
    batch_panel = pipeline.BatchPanel(STEP_TYPES, PANEL_WIDTH, view_harmony_image, viewer.open)
    # 8. Harmony compile: its output folder becomes Batch analyse's image folder once every file is written
    harmony_panel = harmony.CompilePanel(batch_panel.set_image_folder, view_harmony_image)

    # 9. the panels, one under the other with a divider between them, in a scroll area docked on the right. Each has
    # a header button with its name: clicking it shows or hides the panel (_show_panel). All start hidden
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setSpacing(10)
    panels = [(step_type.title, step_type.panel, step_type.tooltip) for step_type in STEP_TYPES]  # (the pipeline's too)
    panels += [("BATCH ANALYSE", batch_panel, "Run a pipeline on a folder of images"),
               ("HARMONY COMPILE", harmony_panel, "Save a Harmony archive as image files")]
    for title, widget, tip in panels:
        if layout.count():
            layout.addWidget(pipeline.divider())  # a 1 pixel mid-grey line, seen in light and dark themes
        header = QPushButton()
        header.setCheckable(True)
        header.setStyleSheet("text-align: left; font-weight: bold; padding: 5px;")
        header.setToolTip(tip)
        header.toggled.connect(partial(_show_panel, header, widget, title))
        _show_panel(header, widget, title, False)
        layout.addWidget(header)
        layout.addWidget(widget.native)
    layout.addStretch()  # keeps the panels at the top
    scroll_area = QScrollArea()
    scroll_area.setWidgetResizable(True)
    scroll_area.setWidget(container)
    scroll_area.setMinimumHeight(200)

    # 10. events connected. A layer about to be added -> its scale and units fitted to the other layers' (µm or
    # pixels), before it joins the layer list, where napari fits the view to it (fit_units_on_insert)
    fit_units_on_insert(viewer)

    # a tick box -> the settings that depend on it greyed out while it is off (Pad objects' Contact: Merge objects)
    for step_type in STEP_TYPES:
        pipeline.link_enabled(step_type.panel, step_type.enabled_by)

    # Image dropdown changed -> Channel choices and limits
    find_nuclei_widget.Image.changed.connect(partial(image_changed, find_nuclei_widget, size_to_image=True))
    find_foci_widget.Image.changed.connect(partial(image_changed, find_foci_widget))

    # layers added, removed or renamed -> dropdowns. Each layer's name event is connected as it is added (the layer
    # list's own 'renamed' event only exists from napari 0.7)
    viewer.layers.events.inserted.connect(update_dropdowns)
    viewer.layers.events.removed.connect(update_dropdowns)
    viewer.layers.events.inserted.connect(lambda event: event.value.events.name.connect(update_dropdowns))
    # an Image or Objects choice -> the panel's button greyed out until it has one (update_buttons)
    for panel, keys, _ in PANEL_CHOICES:
        for key in keys:
            panel[key].changed.connect(update_buttons)
    update_dropdowns()  # nothing open yet: the buttons greyed out
    # an image added -> its start (channel 0, middle z, first timepoint) and each channel's look; the channel slider
    # moved -> that channel's look (group 14)
    use_channel_looks(viewer)

    # 11. the scroll area docked on the right
    dock = viewer.window.add_dock_widget(scroll_area, area='right', name="Immersa")
    # the dock starts as wide as its contents, which is narrow with the panels hidden. resizeDocks sets a starting
    # width without fixing it (a minimum width would stop the user narrowing the dock)
    dock.parentWidget().resizeDocks([dock], [PANEL_WIDTH], Qt.Orientation.Horizontal)
    # 12. the finished window shown, before any image is opened (the group's description)
    show_window(viewer, dock)

    # 13. the images given opened, after the panels are docked: each image's 'inserted' event fills the dropdowns
    for path in images:
        viewer.open(path)

    # 14. a timer of 0 runs once the event loop has started: after the window is drawn
    QTimer.singleShot(0, partial(log_window, viewer))
    if on_ready:
        QTimer.singleShot(0, on_ready)
    napari.run()

def keep_depth_test(viewer):  # napari's depth test ('lequal') set again each time the canvas gets an OpenGL context
    """
    napari sets it once, when it makes the canvas. A context Qt makes after that starts with OpenGL's default, 'less',
    and Immersa's canvas gets one (the window is built hidden; in 0.2.6 the side sliders moved the canvas into a window
    of its own): a labels layer drawn over another (foci over nuclei) then isn't drawn wherever the one below covers
    the image, as its transparent pixels still set the depth. vispy sends its initialize event with each new context.
    Nothing changes, and a line printed says why, if napari's canvas isn't where napari 0.10 has it.
    """
    try:
        scene_canvas = viewer.window._qt_viewer.canvas._scene_canvas
        set_depth_func, initialize = scene_canvas.context.set_depth_func, scene_canvas.events.initialize
    except AttributeError as error:
        print(f"Immersa: napari's depth test isn't kept ({error})")
        return
    initialize.connect(lambda event: set_depth_func('lequal'))
    set_depth_func('lequal')

def use_immersa_icon(viewer):  # Immersa's icon in place of napari's logo: its windows, the taskbar or the dock
    """
    napari sets its logo as the Qt application's icon when it makes its window, so this runs after napari.Viewer(),
    before the window is first shown (so it never appears with napari's logo). The application's icon is used by
    every window without its own (the pipeline, layout and summary windows, the message boxes) and, on macOS, by the
    dock. The main window is given it too, so it keeps Immersa's icon if napari sets its logo again (as it does when
    napari's logo setting is changed); on Windows the taskbar shows that window's icon (see also _windows_class_icon).
    Nothing changes if the icon file is missing or Qt can't read it.
    """
    from qtpy.QtGui import QIcon
    from qtpy.QtWidgets import QApplication
    icon = QIcon(ICON_PATH)
    if not os.path.isfile(ICON_PATH) or not icon.availableSizes():
        return
    QApplication.instance().setWindowIcon(icon)
    viewer.window._qt_window.setWindowIcon(icon)

def view_harmony_image(name, data, notes, pixel_size):  # a Harmony field from a layout window's View image: a layer
    """
    data: (channel, z, y, x), or (timepoint, channel, z, y, x) for a time series, flatfield corrected: added as one
    layer named name, which the panels read by its number of dimensions (image_axes), as a .tif with no axes
    metadata. notes: the planes not found (read blank), shown as a warning. pixel_size: (z, y, x) in µm (None where
    unknown), kept in the layer's metadata for fit_layer_units, which makes it the layer's scale.
    """
    if notes:
        napari.utils.notifications.show_warning(f"{name}: {harmony.plural(len(notes), 'plane')} not found in the "
                                                f"archive, shown blank (e.g. {notes[0]})")
    viewer.add_image(data, name=name, metadata={'pixel_size': pixel_size})

def show_window(viewer, dock):  # shows the finished window as napari would, with the Immersa dock as main made it
    """
    What napari.Viewer(show=True) does: shows the window, applies the size, position and maximised state napari saved
    when it last closed (if its Save window geometry setting is on), and gives the layer controls their least height.
    napari's Save window state setting (off by default) also puts the docks back where they were, so the Immersa dock
    is then docked on the right, shown and PANEL_WIDTH wide again, as every start makes it. Last, Qt's events are run
    (user input left queued), so that on Windows the widgets hear of the maximised size before an image is opened (see
    the group's description).
    """
    from qtpy.QtCore import QEventLoop, Qt
    from qtpy.QtWidgets import QApplication
    window, qt_viewer = viewer.window._qt_window, viewer.window._qt_viewer
    _windows_class_icon(window)  # before the window is shown, so the taskbar never finds the generic icon
    viewer.window.show()
    window.resizeDocks([qt_viewer.dockLayerControls, qt_viewer.dockLayerList],  # (napari's own call after showing)
                       [qt_viewer.dockLayerControls.minimumHeight(), 10000], Qt.Orientation.Vertical)
    if dock.isFloating():
        dock.setFloating(False)
    if window.dockWidgetArea(dock) != Qt.DockWidgetArea.RightDockWidgetArea:
        window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    dock.show()
    window.resizeDocks([dock], [PANEL_WIDTH], Qt.Orientation.Horizontal)
    QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

def _windows_class_icon(window):  # Windows: Immersa's icon as the main window's class icon too; elsewhere nothing
    """
    The taskbar asks a window for its icon (Qt answers with Immersa's) and, with no answer in time (the program busy),
    takes its window class's icon. Qt makes that from the program file's icon named IDI_ICON1, which pythonw.exe hasn't,
    else Windows' generic window icon. Every Qt window of the same class (Immersa's other windows) gets it too. Makes
    the native window (winId) to reach its class. Nothing changes if the icon file is missing or Windows refuses.
    """
    if sys.platform != "win32" or not os.path.isfile(ICON_PATH):
        return
    try:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        user32.LoadImageW.restype = wintypes.HANDLE
        user32.LoadImageW.argtypes = (wintypes.HINSTANCE, wintypes.LPCWSTR, wintypes.UINT, ctypes.c_int, ctypes.c_int,
                                      wintypes.UINT)
        set_class = getattr(user32, "SetClassLongPtrW", None) or user32.SetClassLongW  # (64-bit / 32-bit Windows)
        set_class.restype = ctypes.c_size_t
        set_class.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
        hwnd = wintypes.HWND(int(window.winId()))
        # (GCLP_HICON, SM_CXICON, SM_CYICON) and (GCLP_HICONSM, SM_CXSMICON, SM_CYSMICON). The icons are never freed:
        # the class uses them until Immersa closes
        for index, width, height in ((-14, 11, 12), (-34, 49, 50)):
            icon = user32.LoadImageW(None, ICON_PATH, 1, user32.GetSystemMetrics(width),  # 1: IMAGE_ICON
                                     user32.GetSystemMetrics(height), 0x10)  # 0x10: LR_LOADFROMFILE
            if icon:
                set_class(hwnd, index, icon)
    except Exception as error:  # a backup only: never stops Immersa starting
        print(f"Immersa: the window class icon wasn't set ({error})")

def log_window(viewer):  # prints one line on the main window's state, for the log (immersa-app: __main__.log_path)
    """
    Called once the event loop has started. Whether the window is maximised, its geometry and frame, its screen's
    available geometry and scale, and what napari saved when it last closed (the size it maximises from): a window
    flagged maximised but smaller than its screen shows that a start-up resize has come back.
    """
    from napari.settings import get_settings
    window = viewer.window._qt_window
    box = lambda rect: f"{rect.x()},{rect.y()} {rect.width()}x{rect.height()}"
    screen, saved = window.screen(), get_settings().application
    available, scale = (box(screen.availableGeometry()), screen.devicePixelRatio()) if screen else ("?", "?")
    print(f"Immersa window: maximised {window.isMaximized()}, geometry {box(window.geometry())}, frame "
          f"{box(window.frameGeometry())}; screen available {available}, scale {scale}; napari's saved size "
          f"{tuple(saved.window_size or ())}, position {tuple(saved.window_position or ())}, maximised "
          f"{saved.window_maximized}")


if __name__ == "__main__":  # python immersa.py [images], or napari immersa.py (napari's own arguments aren't images)
    main(sys.argv[1:] if os.path.basename(sys.argv[0]) == os.path.basename(__file__) else ())
