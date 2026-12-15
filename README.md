# Immersa

Finds nuclei and DNA damage foci in 3D confocal images in [napari](https://napari.org), and batch analyses folders
of images into `.csv` tables.

Images: `.tif` stacks, `(z, y, x)` or `(channel, z, y, x)` with up to 4 channels, or the fields of a Harmony 5.x archive
(Opera Phenix, Operetta CLS), read straight from the archive. 2D images are analysed as one z slice, and time series
one timepoint at a time. Axes are read from OME-TIFF or ImageJ metadata, so a 2D image with channels works; a plain 3D
`.tif` with no axes metadata is taken as `(z, y, x)`.

## Install

With pip (Python 3.10 or newer):

```bash
pip install "immersa[pyqt6] @ git+https://github.com/aldob/immersa.git"
```

With conda, using `immersa_env.yaml` from this repository:

```bash
conda env create -f immersa_env.yaml
conda activate immersa
```

## Run

```bash
immersa
```

Add image files after the command to open them. The first run is slower while the analysis code compiles.

## Panels

| Panel | Does |
|---|---|
| **Find nuclei** | Finds nuclei in one channel |
| **Find foci** | Finds foci inside nuclei (or any other objects) |
| **Pad objects** | Grows objects outwards, or keeps only a ring around them |
| **Batch analyse** | Runs a pipeline on a folder of images, or on a Harmony archive |
| **Harmony compile** | Writes a Harmony archive as one `.tiff` per field, ready for Batch analyse |

Hover over a setting to see what it does.

## Batch analyse

1. **Create pipeline**: add steps, then **Save**. Image and data analysis steps are kept in two halves of the
   pipeline; the arrow on a step's header shows or hides its settings (steps loaded from a file start hidden).
2. **Load pipeline** and **Select images** (a folder of `.tif` files).
3. Set **Threads** (images analysed at once) and click **Run!**

Data analysis steps:

| Step | Measures |
|---|---|
| **Channel intensity** | Sum, median or mean intensity of each object |
| **Morphology** | Shape of each object (area, roundness, lengths) |
| **Foci counts** | % of objects with at least N foci, and a histogram of foci counts |
| **Colocalisation** | Foci that overlap foci of another result |

### Harmony archives

Tick **Harmony archive** to analyse a Harmony 5.x archive (the folder holding `hs`, from PerkinElmer / Revvity's
Harmony) without compiling it first: **Select images** then chooses the archive folder, its `hs` folder or one
measurement folder (one plate), or a folder above the archive whose only subfolders lead to it (e.g. `exp1` for
`exp1/rep1/run1/hs`, if `rep1` and `run1` are the only subfolders in their folders), and each field of each well is an
image, read from the archive's planes. Leave it unticked for a folder of `.tif` files, even one next to an archive (a
folder that looks like an archive says to tick it). The layout buttons are greyed out until it is ticked. Harmony 4.x
archives are not supported.

The archive is read in the background (the panel says `Reading ...`, and napari keeps responding), and only once:
ticking, layouts and Run! reuse what was read while its `index.xml` is unchanged. A folder that isn't a usable archive
is refused with the reasons, and the archive chosen before is kept.

- Images are named `<well name>_<plate name>_<n>.tiff`, as the Harmony compile panel names its files, so each well is
  a sample and each field an image of it, and the tables match those of a run on compiled files.
- Each timepoint of a time series is analysed as its own image, sample `<well name>_<plate name>_t<k>`.
- Every plane is flatfield corrected as Harmony does, with the archive's profiles (a plate without them is read as
  it is, with a warning).
- Without a layout, **Run!** asks before analysing every well with Harmony's names.
- The tables go in `<archive folder>/<pipeline name>/`, next to `hs`. The run log starts with the archive, layout and
  settings, and any mismatches with the archive's own counts.
- The image files aren't checked until the run: planes missing from the archive are read as blank, and listed on
  that image's line in the progress window and run log, so you can exclude those wells and run again.

#### Layout

**Create layout** opens the layout window. **Plates** (left) lists the archive's plates; the right shows the selected
plate's wells as a grid (rows A, B, ..., columns 1, 2, ...), with imaged wells filled in.

- Select wells by clicking (Ctrl/Shift-click adds or removes), dragging across them, or clicking a row or column box
  (the corner box selects every well).
- **Well name** has four parts: type a part and press Enter to set it for every selected well. Non-empty parts are
  joined with `_`, so you can set one part for a column, then another for a row. A well with no parts keeps its
  Harmony name (e.g. `r01c01`).
- **Exclude** leaves the selected wells out (red); **Include** puts them back. With no well selected they act on the
  whole plate (**Exclude all** / **Include all**), and a plate with every well excluded is named in red.
- **Plate name** (bottom left) renames the selected plate. Plates and wells can share names: wells with the same name
  on plates with the same name are one sample.
- The window counts the plates, wells and images used.
- **Save** writes the layout as a `.csv` file and **Load** reads one; either makes it the layout in use and shows a
  summary of each plate and sample name with its number of images. Changes that aren't saved aren't used.
  **Close** hides the window (it comes back as you left it).
  **Load layout** in the main window does the same with a saved file.

The `.csv` holds a grid per plate, to edit by hand if you like (in Excel, save as CSV UTF-8): a `Plate` row with the
plate's name and measurement GUID, the column numbers, then a row per plate row. Each imaged well's cell is its name;
an empty cell excludes the well. Channels always come from the archive, by name, in ChannelID order.

## Harmony compile

The other way to analyse a Harmony archive: compile it into `.tiff` files first, then analyse those as a folder of
images (Harmony archive unticked). Each field becomes one OME-TIFF, `(timepoint, channel, z, y, x)`, with channel names,
voxel size and plane times, written into the archive's `hs` folder and flatfield corrected as for Batch analyse.

1. **Select archive**: chosen as for Batch analyse (above), and read in the background.
2. Optionally a layout: **Create layout** and **Load layout** work exactly as in Batch analyse (see Layout above), with
   their own layout, so the two panels can use different archives. Without one, **Compile!** asks before compiling
   every well with Harmony's names.
3. Set **Threads** (fields written at once) and click **Compile!**

Files are named `<well name>_<plate name>_<n>.tiff`, as Batch analyse names an archive's images, so the tables of a
run on compiled files match those of a run on the archive. Planes missing from the archive are written blank and
listed in the progress window and the compile log (`harmony_compile_log_<date>_<time>.txt`, in `hs`). Once every file
is written, `hs` becomes Batch analyse's image folder (Harmony archive is unticked). A compiled time series is analysed
one timepoint at a time.

## Output

Each run saves into `<image folder>/<pipeline name>/`:

- one `.csv` per table, with the pipeline name and run time in the file name
- the pipeline as run (`.json`)
- the run log (`.txt`)

Every run also saves each result's properties, and foci per nucleus with a summary per sample. When a result has
two or more per-object tables (e.g. its properties, foci per object, morphology), they are saved as one
`<result>_combined.csv` instead of separately; their per-sample `Summary_` tables are still saved. The sample is the
file name without its last number (`ctrl_1.tif` and `ctrl_2.tif` are sample `ctrl`); each timepoint of a time
series is an image and a sample of its own (`ctrl_1.tif [t2]` is sample `ctrl_t2`). Tables end in `_incomplete`
until the run finishes.

## Tests

From a copy of this repository:

```bash
pip install -e ".[test,pyqt6]"
```

```bash
pytest
```

Use `pytest -m "not gui"` to skip the tests that open windows.

## Licence

MIT. Copyright (c) 2026 Aldo Saleh Bader.
