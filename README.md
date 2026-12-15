# Immersa

Finds nuclei and DNA damage foci in 3D confocal images in [napari](https://napari.org), and batch analyses folders
of images into `.csv` tables.

Images: `.tif` stacks, `(z, y, x)` or `(channel, z, y, x)` with up to 4 channels.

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
| **Batch analyse** | Runs a pipeline on a folder of images |

Hover over a setting to see what it does.

## Batch analyse

1. **Create pipeline**: add steps, then **Save**.
2. **Load pipeline** and **Select images** (a folder of `.tif` files).
3. Set **Threads** (images analysed at once) and click **Run!**

Data analysis steps:

| Step | Measures |
|---|---|
| **Channel intensity** | Sum, median or mean intensity of each object |
| **Morphology** | Shape of each object (area, roundness, lengths) |
| **Foci counts** | % of objects with at least N foci, and a histogram of foci counts |
| **Colocalisation** | Foci that overlap foci of another result |

## Output

Each run saves into `<image folder>/<pipeline name>/`:

- one `.csv` per table, with the pipeline name and run time in the file name
- the pipeline as run (`.json`)
- the run log (`.txt`)

Every run also saves each result's properties, and foci per nucleus with a summary per sample. The sample is the
file name without its last number (`ctrl_1.tif` and `ctrl_2.tif` are sample `ctrl`). Tables end in `_incomplete`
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
