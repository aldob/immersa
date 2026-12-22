# Immersa

Finds nuclei and DNA damage foci in 3D confocal images in [napari](https://napari.org), and batch analyses folders
of images into `.csv` tables.

Images: `.tif` stacks, `(z, y, x)` or `(channel, z, y, x)` (any number of channels), or the fields of a Harmony 5.x
archive (Opera Phenix, Operetta CLS), read straight from the archive. 2D images are analysed as one z slice, and time
series one timepoint at a time. Axes are read from OME-TIFF or ImageJ metadata, so a 2D image with channels works; a
plain 3D `.tif` with no axes metadata is taken as `(z, y, x)`.

## Install

### Windows, without Python

1. Download [Install Immersa.bat](https://github.com/aldob/immersa/raw/main/installer/Install%20Immersa.bat).
2. Double-click it. If Windows says it protected your PC, click **More info**, then **Run anyway**.
3. Wait while it installs (the first time it downloads about 1 GB, which takes a few minutes), then press a key to
   close the window.
4. Start Immersa from the **Immersa** shortcut on the desktop or in the Start menu. Its first start takes a minute or
   two; later starts are quicker.

It installs the latest release, for your user only (no administrator rights needed), with its own copy of Python and
the dependency versions tested for that release. It needs internet. To update, use **Update Immersa** in the Start
menu (or run the file again); **Uninstall Immersa** removes it. If Immersa doesn't start, its log is
`%LOCALAPPDATA%\Immersa\immersa.log`.

### macOS and Linux, without Python

Open Terminal and paste this line:

```bash
curl -fsSL https://raw.githubusercontent.com/aldob/immersa/main/installer/install.sh | bash
```

When it has finished, start Immersa from **Immersa** in your Applications folder, Launchpad or Spotlight (macOS), or
in the applications menu or on the desktop (Linux). Its first start takes a minute or two; later starts are quicker.

Like the Windows installer, it installs the latest release for your user only (no `sudo`), with its own copy of Python
and the tested dependency versions. To update, run the same line again; to remove Immersa, run it with `uninstall`:

```bash
curl -fsSL https://raw.githubusercontent.com/aldob/immersa/main/installer/install.sh | bash -s uninstall
```

If Immersa doesn't start, its log is `~/.immersa/immersa.log`.

- **macOS**: needs a Mac with Apple Silicon (M1 or newer); Intel Macs aren't supported. The tested versions need macOS
  14 or newer; on macOS 12 or 13 it installs the newest versions that support it, which aren't tested. The first time
  Immersa opens a folder, macOS may ask whether Python may access it: click **Allow**. A second Python icon shows in
  the Dock for a moment while Immersa starts (its splash).
- **Linux**: the tested versions are for 64-bit Intel / AMD Linux with glibc 2.34 or newer (Ubuntu 22.04, Debian 12,
  Fedora 35, RHEL 9 or newer); others get the newest versions that support them, which aren't tested. Immersa's windows
  need the `libxcb-cursor` library: the installer says if it is missing (`sudo apt install libxcb-cursor0` on Ubuntu
  and Debian).

The installers use [uv](https://docs.astral.sh/uv/) to install Python and Immersa. On a network that blocks
downloads, they need to reach github.com, raw.githubusercontent.com, api.github.com, astral.sh, pypi.org and
files.pythonhosted.org.

### With pip or conda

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

Add image files after the command to open them. Images whose files give their pixel size (OME-TIFF, as Harmony compile
writes, or ImageJ) open in µm, so View > Scale Bar and napari's shape measurements (Layers > Measure) are in µm; the
analysis and its tables stay in voxels and pixels.

The z slider (and a time series' time slider) is upright on the left of the image, slice 0 at the bottom; the
channel slider stays under the image.

An image opens on its first channel, its middle z slice and its first timepoint, each channel's contrast set from its
own middle slice. Each channel keeps its own contrast, colour map and gamma: change them with the channel shown, and
they come back when you return to it (right-click the contrast slider to type exact limits).

Immersa's icon floats in the middle of the screen until the window is ready; the first run is slower while the
analysis code compiles.

## Panels

| Panel | Does |
|---|---|
| **Find nuclei** | Finds nuclei in one channel |
| **Find foci** | Finds foci inside nuclei (or any other objects), or anywhere in the image (Objects: None) |
| **Pad objects** | Grows objects outwards, or keeps only a ring around them; can merge objects that touch |
| **Batch analyse** | Runs a pipeline on a folder of images, or on a Harmony archive |
| **Harmony compile** | Writes a Harmony archive as one `.tiff` per field, ready for Batch analyse |

Hover over a setting to see what it does.

## Batch analyse

1. **Edit pipeline**: add steps, then **Save**. Image and data analysis steps are kept in two halves of the
   pipeline; the arrow on a step's header shows or hides its settings (steps loaded from a file start hidden).
2. **Load pipeline** and **Select images** (a folder of `.tif` files). **View images** lists the folder's images:
   choose some (Ctrl / Shift for several, or type part of a name to filter) and click **Add** to open them in napari.
3. Set **Threads** (images analysed at once) and click **Run!**

Data analysis steps:

| Step | Measures |
|---|---|
| **Calculate intensity** | Sum, median or mean intensity of each object |
| **Calculate morphology** | Shape of each object (area, roundness, lengths) |
| **Foci counts** | % of objects with at least N foci, and a histogram of foci counts |
| **Colocalisation** | Foci that overlap foci of another result |

### Harmony archives

Tick **Harmony archive** to analyse a Harmony 5.x archive (the folder holding `hs`, from PerkinElmer / Revvity's
Harmony) without compiling it first: **Select images** then chooses the archive folder, its `hs` folder or one
measurement folder (one plate), or a folder with archives below it: every archive up to 5 folders down is found (e.g.
`exp/rep1/run1/hs` and `exp/rep2/hs` from `exp`) and all of their plates are used together, so several experiments can
be analysed at once. Archive folders themselves aren't searched further, nor are hidden folders. Harmony 5.3 exports
have no `hs` folder: each plate is a folder of its own (`<plate name>__<start time>-Measurement 1`, holding `Images`,
`FFC_Profile` and `Assaylayout`), so choose one plate's folder for that plate, or the folder holding them for all of
them; both kinds of export are told apart by their files, and can be used together. Each field of each well is an image,
read from the archive's planes. Leave it unticked for a folder of `.tif` files, even one next to an archive (a folder
that looks like an archive says to tick it). Ticking it puts the layout buttons in place of **View images**. Harmony 4.x
archives are not supported.

The archive is read in the background (the panel says `Searching for archives...` while the folders below the one chosen
are searched, then `Reading archive...`, and napari keeps responding), then the panel shows the plates, wells and images
the layout uses (`3 archives: ...` when several were found; hover over it for the folder). It is read only once:
ticking, layouts and Run! reuse what was read while its `index.xml` is unchanged, and Run! doesn't search again, so a
plate or archive added since is used once the folder is chosen again. A folder that isn't a usable archive is refused
with the reasons, and the archive chosen before is kept.

A plate whose `index.xml` is whole but has leftover data after its end (the file was written over a longer one without
being cut to its new length, e.g. by a sync client or an interrupted copy) can't be read: `ParseError: not well-formed
(invalid token)`. A popup lists such plates: **Repair** cuts the leftover data off, checks the file can be read,
keeps the original beside it as `index.xml.damaged` and reads the archive again; **Cancel** goes on without those
plates. Other damage, such as a file cut short, isn't repaired: the plate is skipped with a warning. A measurement
found in two archives (a copy) is used once, with a warning.

- Images are named `<well name>_<plate name>_<n>.tiff`, as the Harmony compile panel names its files, so each well is
  a sample and each field an image of it, and the tables match those of a run on compiled files.
- Each timepoint of a time series is analysed as its own image, sample `<well name>_<plate name>_t<k>`.
- Every plane is flatfield corrected as Harmony does, with the archive's profiles (a plate without them is read as
  it is, with a warning).
- Without a layout, **Run!** asks before analysing every well with Harmony's names.
- The tables go in `<folder chosen>/<pipeline name>/` (for an `hs` or measurement folder, the archive folder above it).
  The run log starts with the archive, layout and settings, and any mismatches with the archive's own counts.
- The image files aren't checked until the run: planes missing from the archive are read as blank, and listed on
  that image's line in the progress window and run log, so you can exclude those wells and run again.

#### Layout

**Edit layout** opens the layout window. **Plates** (left) lists the archive's plates; the right shows the selected
plate's wells as a grid (rows A, B, ..., columns 1, 2, ...), with imaged wells filled in. Under the plate's name, one
line gives its experiment (Harmony's `EXPERIMENT`, else the archive folder's name: for Harmony 5.3, the folder holding
its plate folder), magnification, fields per well, `z=` planes, imaging date and the size of its image files (not known
for Harmony 5.3), and the line under it its channels (for several plates: the values they share, else ranges, and their
total size).

- Select wells by clicking (Ctrl/Shift-click adds or removes), dragging across them, or clicking a row or column box
  (the corner box selects every well).
- **Well name** has four parts: type a part and press Enter to set it for every selected well. Non-empty parts are
  joined with `_`, so you can set one part for a column, then another for a row. A well with no parts keeps its
  Harmony name (e.g. `r01c01`).
- **Exclude** leaves the selected wells out (red); **Include** puts them back. With no well selected they act on the
  whole plate (**Exclude all** / **Include all**), and a plate with every well excluded is named in red.
- **Ctrl-click** a plate to add it to the selection (or take it out), **Shift-click** to select a run of plates: the
  grid then shows all of them together, and well names, **Exclude** / **Include** and **Plate name** apply to every
  selected plate (to each well on the plates that imaged it). **View image** works on one plate at a time.
- **Plate name** (bottom left) renames the selected plates. Plates and wells can share names: wells with the same name
  on plates with the same name are one sample.
- The window counts the plates, wells and images used.
- **View image** (top right) lists the selected wells' images by well and number (`A1_1`, `A1_2`, ...; excluded wells'
  too, in red; hover over one for its name); **Add** loads the chosen one into the main window as an image layer,
  flatfield corrected as it is analysed (a time series with all its timepoints), ready for Find nuclei and the other
  panels.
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
voxel size and plane times, written into the output folder and flatfield corrected as for Batch analyse. The files are
compressed losslessly (zlib), so fields with little in them take less space.

1. **Select archive**: chosen as for Batch analyse (above), and read in the background.
2. Optionally a layout: **Edit layout** and **Load layout** work exactly as in Batch analyse (see Layout above), with
   their own layout, so the two panels can use different archives. Without one, **Compile!** asks before compiling
   every well with Harmony's names.
3. Optionally **Output folder**: where the files are written. Until you choose one, it is the folder chosen with
   **Select archive** (for an `hs` or measurement folder, the archive folder above it), and it follows the archive when
   another is chosen; a folder you choose is kept when another archive is chosen. The path beside the button is cut
   short on its left when it doesn't fit, so the folder's own name always shows (hover for the full path).
4. Set **Threads** (fields written at once) and click **Compile!** If files of the same names are already in the output
   folder, a popup says how many will be overwritten: **Overwrite** or **Cancel**.

Files are named `<well name>_<plate name>_<n>.tiff`, as Batch analyse names an archive's images, so the tables of a run
on compiled files match those of a run on the archive. Planes missing from the archive are written blank and listed in
the progress window and the compile log (`harmony_compile_log_<date>_<time>.txt`, in the output folder). Once every file
is written, the output folder becomes Batch analyse's image folder (Harmony archive is unticked). A compiled time series
is analysed one timepoint at a time.

## Output

Each run saves into `<image folder>/<pipeline name>/`:

- one `.csv` per table, with the pipeline name and run time in the file name
- the pipeline as run (`.json`)
- the run log (`.txt`)

Each result's per-object data is saved as one table, `per_<result>_analysis_<pipeline>_<date>_<time>.csv`, a row
per object: its properties (size, sum intensity, intensity per pixel), its foci counts, and the columns of any data
steps that measure it (e.g. intensity, morphology), with the object each one is in for a result of Find foci.
Per-sample means are saved as `Summary_` tables (foci per object, colocalisation). The sample is the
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

## Releasing

1. Update the dependency versions the installers pin (Windows, macOS with Apple Silicon and macOS 14+, Linux x86_64
   with glibc 2.34+), and run the tests with them (see Tests):

   ```bash
   uv pip compile pyproject.toml --extra pyqt6 --python-platform x86_64-pc-windows-msvc --python-version 3.12 --no-header -o installer/requirements-windows.txt
   ```

   ```bash
   MACOSX_DEPLOYMENT_TARGET=14.0 uv pip compile pyproject.toml --extra pyqt6 --python-platform aarch64-apple-darwin --python-version 3.12 --only-binary :all: --no-header -o installer/requirements-macos.txt
   ```

   ```bash
   uv pip compile pyproject.toml --extra pyqt6 --python-platform x86_64-manylinux_2_34 --python-version 3.12 --only-binary :all: --no-header -o installer/requirements-linux.txt
   ```

   Keep the comment lines at the top of each file. The three should pin the same versions (they differ only in
   packages one system needs, e.g. `pywin32`).
2. Raise the version in `pyproject.toml`, commit, and push to `main`.
3. Tag the commit (`git tag -a v0.x.y -m "..."`, then `git push origin v0.x.y`) and publish a GitHub release for the
   tag. The installers install the latest published release, with the versions pinned at its tag.

## Licence

MIT. Copyright (c) 2026 Aldo Saleh Bader.
