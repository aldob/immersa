# Commenting ruleset for Immersa

Rules for the comments and layout of Immersa's code (`src/immersa`) and its tests (`tests`). Follow them for every
change, so that comments stay consistent, accurate and easy to follow. The rules a script can check are checked by
`tests/test_comment_rules.py` with every test run (section 11); the rest are checked by reading.

## 1. Principles

1. **Accurate.** A comment says exactly what the code does, including its conditions, limits and edge cases. Check it
   against the code, not memory: when code changes, the comments that describe it change in the same commit.
2. **Concise.** Say what someone changing the code needs to know, then stop. Don't narrate code line by line.
3. **Explain why** wherever the code can't: speed choices, safeguards, ordering constraints, thread rules, limitations,
   workarounds for napari, Qt or a system.
4. **One home per fact.** Don't repeat a fact elsewhere; refer to its home instead ("(group 6)", "as read_archive's"):

   | Fact | Where it goes |
   |---|---|
   | What a file does, its panels and windows | its header |
   | A term used throughout a file | its header's Conventions |
   | A term used in one group | that group's description |
   | A group's method, design choices and their reasons, limits | the group's description |
   | What a function does | its `def` comment |
   | Arguments, returns, errors, edge cases | its docstring |
   | How functions connect | the group's FLOW |
   | What a field, attribute or constant holds | its trailing comment |
   | Why a line is written that way | an inline comment |
   | What the user sees and does | README.md |

5. **Plain English and British spelling**: normalise, neighbour, behaviour, colour, analyse.
6. **Comment-only passes never change code** (section 11).

## 2. Files

| File | Holds |
|---|---|
| `__init__.py` | the package's one-paragraph description; imports nothing, so installing and reading the version don't load napari |
| `__main__.py` | the `immersa` and `immersa-app` commands: the command line, the splash, the log file |
| `immersa.py` | the app: Find nuclei, Find foci and Pad objects with their numba analysis, the viewer's additions, `main` |
| `immersa_pipeline_tools.py` | Batch analyse: pipelines and their files, the batch run, the measurements and tables |
| `immersa_harmony_tools.py` | Harmony archives: reading them, layouts, reading fields, Harmony compile; the windows' shared look |
| `splash.py` | the splash shown while Immersa starts |

**Imports between files.** `immersa.py` imports both tools files; `immersa_pipeline_tools.py` imports
`immersa_harmony_tools.py`, which imports neither. Neither tools file imports `immersa.py` (only `__main__.py` does, to
call `main`): run as a script it is `__main__`, and importing it would load a second copy with separately compiled numba
functions, so it hands the tools files what they need as arguments. Code two files share therefore lives in
`immersa_harmony_tools.py`, and each file's Conventions name what the others use of it.

**A file with groups** (`immersa.py`, both tools files, `splash.py`) is laid out:

1. header block;
2. imports;
3. constants used throughout the file;
4. numbered groups, each made of:
   - banner;
   - description;
   - FLOW diagram;
   - code.

Its groups, in order, are those in its header's CONTENTS. That list is the authority (`test_comment_rules.py` checks
it against the banners), so it isn't repeated here.

**A short file with one job** (`__init__.py`, `__main__.py`) has only a header paragraph, then its code, with `def`
comments and docstrings.

## 3. Header block

The header is a single comment block at the top of the file, before the imports:

```
# splash.py
# Immersa's icon floating in the middle of the screen while Immersa starts. It is shown by a small process of its own
# ...
#   Splash window:  the icon, frameless, with no background, always on top   -> centred on the screen under the mouse
#
# OVERALL FLOW
#   immersa command                         --> start() --[pipe]--> python splash.py --> _show_splash: the splash window
#   window ready (main), or the start fails --> close(process) --> pipe closed --> the splash quits
#
# CONTENTS
#    1. MAIN PROCESS             starting and closing the splash process
#    2. SPLASH PROCESS           the splash window, until the pipe closes
#
# Conventions:
#   - nothing here imports napari or the rest of Immersa; Qt is imported only in the splash process (in _show_splash)
#   - the splash is never needed: if it can't be started or shown, Immersa starts as it would without it
```

- **First line:** `# <file name>`. No version: the version is `pyproject.toml`'s.
- **Purpose:** a paragraph: what the file does, for which panels, and (`immersa.py`) the image shapes it takes.
- **Window list:** one line per panel or window the file makes: its name, what it shows, and `->` what it makes or
  where it is. Line up the `->` arrows in one column.
- **OVERALL FLOW:** one line per panel, user action or entry point, in one of two forms:
  - an analysis panel (`immersa.py`): input layer `--[panel]-->` main function `-->` output layer;
  - anything else: trigger `-->` main function `--[thread]-->` ... `-->` result.

  Name the functions actually called. Line up the first `-->` (and, in the panel form, each column) of each line.
- **CONTENTS:** every group, in file order, with:
  - its number, right-aligned;
  - its title in upper case, as in its banner (a step group may give the part before its colon);
  - a short phrase, wrapped lines aligned under it.
- **Conventions:** terms and facts used throughout the file, including:
  - which of its names the other files use (`immersa.py uses CompilePanel and plural; ...`);
  - its threads and what each may do (widgets are only touched in the main (Qt) thread);
  - its import rules.

## 4. Groups and banners

**Grouping**
- Put all functions for one process in one group.
- Split a large process into step groups, such as `5. FIND FOCI, STEP 1: CANDIDATE VOXELS`. The main group's FLOW refers
  to them by number, e.g. `(group 5)`.
- Code used by several groups of a file goes in its first group (`immersa.py`: SHARED HELPERS). Code used by two files
  goes in `immersa_harmony_tools.py` (section 2).
- Order within a group:
  1. its constants, dataclasses and module-level state;
  2. the main function;
  3. its helpers, in the order they're first used;
  4. their own helpers;
  5. separate helpers (called from elsewhere, not by the main function), in their FLOW's order.
- A group built around a class (a panel or window): the module-level helpers it uses come before it, and its methods
  follow `__init__` in the order of the group's FLOW.

**Banner.** Every group starts with this banner, preceded by two blank lines:

```
########################################################################################################################
###                                                                                                                  ###
###   8. PAD OBJECTS                                                                                                 ###
###                                                                                                                  ###
########################################################################################################################
```

- Every line is exactly 120 characters.
- The first and last lines are 120 `#` characters.
- The second and fourth lines are `###`, 114 spaces, then `###`.
- The title line is `###`, three spaces, the group number with a full stop, a space and the title in upper case. It is
  padded with spaces to 117 characters and ends in `###`.
- Groups are numbered 1, 2, 3, ... in file order. When you add, remove or move a group, renumber the later banners, the
  CONTENTS list and every `(group N)` that refers to them: in the file, in the other files (`immersa.py, group 3`), and
  in the tests' headers.

## 5. Group description and FLOW diagram

Put these directly under the banner, in this order:
1. the description;
2. a line holding only `#`;
3. the FLOW diagram (one or more FLOW blocks, e.g. the main chain, then separate helpers);
4. one blank line, then the code.

**Description.** A short paragraph (or several, separated by lines holding only `#`) covering:
- what the process does;
- its method, at the level needed to follow the code;
- key design choices and the reasons for them;
- its threads: which work runs where, and how results reach the main thread;
- its limits.

It also defines any term used only in that group, e.g. `('up' = higher thresholds; node_parent points down)`.

**FLOW heading.** Its bracket tells the reader how to read the diagram:

| Heading | Use for |
|---|---|
| `# FLOW (in call order; "=>" is what each step passes on)` | one chain run by the group's main function |
| `# FLOW (in call order; called by <function or panel>)` | a chain run from another group or file |
| `# FLOW (separate helpers, not one chain; "=>" is what each returns)` | independent helpers |
| `# FLOW (separate methods of <class>, each called by ...)` | a class's methods, called one by one |
| `# FLOW (separate calls in this order, ...; nothing is passed between them)` | calls in a fixed order that pass no data |
| `# FLOW (in call order)` / `# FLOW (in order)` | event-driven or top-level code |
| `# FLOW` | when a bracket would add nothing |

**FLOW notation.** For example, the start of Find nuclei's (`immersa.py`, group 3):

```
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
#     ...
#   => nuclei label mask (uint16 / uint32)
```

- **Entry line:** the main function with its real inputs, described in words.
- **Steps:** numbered `1.`, `2.`, … in the exact order the code runs them. List every step that matters, checks and
  popups included.
- **Step lines:** write each as `function(inputs) => outputs`.
  - Name the inputs using the earlier outputs they come from, so the data can be followed from step to step.
  - After `=>`, give what the step produces and hands on, and what happens on failure, e.g. `(LayoutError: message)`.
- **Code with no function of its own:** describe that step in words in place of a function name.
- **Calls inside a step:** write `|-` sub-calls indented under the step, each with a short note. Nest deeper calls
  further. A sub-call that has already been explained can be listed by name alone. List a function once: as a sub-call
  in the chain, or as a separate helper, not both.
- **Conditions:** state them before the step, e.g. `only if Split > 0:`, `ticked:` / `unticked:`.
- **Loops:** state them in words, e.g. `for each focus:`, and indent their steps under them.
- **Threads:** say where a step runs: `--[reading thread]-->`, `in a thread of its own:`, `(worker threads)`,
  `every 250 ms: _poll()`.
- **In place:** mark functions that change their input with `(in place)`.
- **References:** another group's function as `name (group N)`; another file's as `immersa.py's main`.
- **Last line:** end with `=> <final output> (<types>)`.
- **Separate helpers:** add a continuation line `called by <functions>`.
- **Events:** write `trigger -> handler(args)`, e.g. `Compile! click -> _compile()`. Here `->` means "causes" and `=>`
  means "produces".
- **Layout:**
  - line up the `=>` columns within a block;
  - start `|-` notes and wrapped lines where the text after `=> ` starts, so a wrapped line sits under the text it
    continues.

## 6. `def` and `class` line comments

Every `def` and `class` line ends with a comment, nested functions included. Write it as a short phrase starting in
lower case, either as input -> output or as a plain description. Add any key fact a caller needs, such as `(0 if
none)`, `(in place)`, `(reading thread)` or `returns whether it did`.

```python
def nucleate(dflist, threshold=200, min_size=3000, max_size=np.inf, remove_edges=False, split=0,  # image -> nuclei mask
             step=None):
def _archive_of(measurement):  # a measurement folder -> its archive: the folder holding its hs, else the one it is in
class ArchiveChoice(QObject):  # a panel's archive: read in the background, its layout, the layout and summary windows
    changed = Signal()  # the archive, its reading or its layout changed: the panel updates its widgets
```

- **Long signature:** wrap the arguments onto the next line, aligned under the first argument. Keep the comment on the
  `def` line, in one line.
- **Decorators:** the comment goes on the `def` line, not on the `@njit` or `@magicgui` line.
- **`__init__`:** its comment names the arguments whose meaning isn't clear; more goes in its docstring.
- **Fields, attributes, signals and constants:** give each a trailing comment unless its name makes its meaning clear.
  Line up a dataclass's field comments in one column.

## 7. Docstrings

Write a docstring only if there's more to say than the `def` comment. Cover:
- what the arguments mean, where their names don't make it clear;
- what is returned, with types and special values, e.g. `uint16, or uint32 for 65535+ foci`;
- errors raised, and warnings returned;
- non-obvious rules, behaviour and limits.

Don't repeat the `def` comment, the group's FLOW or its description.

Format:
- `"""` on its own line at the start and at the end (no one-line docstrings);
- the text indented four spaces more than the `def`;
- settings lists in two aligned columns:

```python
    """
    Finds the nuclei in a 3D image. Returns a label mask (uint16, or uint32 for 65535+ nuclei) with the nuclei numbered
    1, 2, ... in raster order of their first voxel (as cc3d numbers them).
        threshold     voxels above it can be nucleus
        min_size      smallest nucleus in voxels (also the smallest piece that counts as a seed when splitting)
    """
```

## 8. Comments inside functions

**Step comments.** In long functions, mark each stage with a comment numbered to match the group's FLOW:
- `# 1. ...`, `# 2. ...`;
- `# 1-2. ...` for combined steps;
- `# 5a. ...`, `# 5b. ...` for alternative branches;
- `# step 1:` where the steps are themselves step groups.

If the FLOW is renumbered, renumber these comments too.

**Key-part comments.** Add one wherever a change could otherwise go wrong:

| Kind | Example |
|---|---|
| Speed choice (keep these, so the choice isn't undone later) | `# np.empty, not np.zeros: numba's np.zeros writes all its memory up front. Every entry is written before it is read` |
| Ordering constraint | `# ... Must run before numpy is first imported.` |
| Why a shortcut is safe | `# only unlabelled voxels and the seed voxels next to them need flooding (same result, far less work)` |
| Safeguard | `# safeguard: any voxel not reached (normally none) goes to the first piece` |
| Thread rule | `# one assignment: the main thread reads it whole` |
| What an array holds, where it's allocated | `# points of the slice, row by row in x order: x and squared distance` |
| Meaning of a value | `# a voxel's level L: above thresholds[L - 1], not above thresholds[L]` |
| Edge case | `# the slice's edge rows count as continuing an object` |
| Why an import exists | `from scipy import ndimage  # labelling and dilation for Split nuclei` |
| Version or system compatibility | `# (the layer list's own 'renamed' event only exists from napari 0.7)` |

**Placement**
- A short note goes at the end of its line, after two spaces.
- A longer note goes on its own line or lines above the code, at the code's indent.
- One idea per comment.

## 9. Wording

**Fixed terms.** Each is defined in its file's Conventions (or group description), which stays the authority; this
list is a reminder.

| Term | Meaning | Defined in |
|---|---|---|
| raster order | flat index order: z, then y, then x | `immersa.py` |
| runs | stretches of voxels along x | `immersa.py` |
| label mask | uint16, or uint32 for 65535 or more objects | `immersa.py` |
| up (in the component tree) | towards higher thresholds | `immersa.py`, group 7 |
| containing | following `node_parent` towards lower thresholds | `immersa.py`, group 7 |
| voxel / pixel | a position in 3D / a position within a z slice (y, x), or a distance there | `immersa.py` |
| step type / step | an analysis panel or data function as a pipeline step / one use of it, with its settings | `immersa_pipeline_tools.py` |
| result / parent | the label mask a step makes / the result whose objects it was found in | `immersa_pipeline_tools.py` |
| sample | an image's file name without its extension and image number | `immersa_pipeline_tools.py` |
| archive | a Harmony 5.x export: the folder holding `hs` (from Harmony 5.3, each plate folder is one) | `immersa_harmony_tools.py`, group 1 |
| plate / measurement | one measurement of an archive: its `hs/<GUID>` folder, or its Harmony 5.3 plate folder | `immersa_harmony_tools.py` |
| well / field / plane | `r01c01` / one imaged position of a well / one z slice of one channel at one timepoint | `immersa_harmony_tools.py` |
| a well's name | its layout's parts joined with `_`, else its Harmony name | `immersa_harmony_tools.py` |
| main (Qt) / reading / worker threads | where widgets are touched / where an archive is searched and read / where images and fields are analysed or written | each file's Conventions |
| `_name` | an internal function | every file |

**Units.** Lengths in µm, times in seconds, sizes in voxels unless pixels are meant, file sizes in decimal units
(kB, MB, GB).

**Rules**
- Give each direction word only one meaning, and define it where it's used.
- Use the code's names for parameters and variables (`min_size`, `node_parent`).
- Use the user's names for what the user sees, as the panels show them (`Split`, `Select archive`, `Compile!`,
  `Harmony archive` ticked).
- Quote a message or label exactly as the code makes it.
- Use the precise verb:
  - "returns a warning", not "warns", when the message is handed back to the caller;
  - "in place" when the input is changed;
  - "in the same order" when renumbering keeps the order.
- Give both bounds of a range or level, e.g. "above X, not above Y".
- State conditions and limits, e.g. "roughly round", "groups with fewer than 2 labels are skipped", "(normally none)".
- Don't imply a subset when every item qualifies.
- Write numbers and types as `65535+`, `uint16 / uint32`, `2*min_size`.

## 10. Formatting

- Every line, code included, is at most 120 characters, the width of the banners.
- Comments start with `# ` (one space after the hash).
- A line holding only `#` separates paragraphs and blocks.
- Align columns in lists with spaces.
- Leave two blank lines before each banner, one between the FLOW and the code, and one between functions.

**When code changes**, update everything that refers to it, in the same commit:
- [ ] Its `def` comment, docstring and inline comments.
- [ ] Its group's description and FLOW, plus every other FLOW or comment that names it: in every file, in the tests'
      headers, and in README.md.
- [ ] The file's header: window list, OVERALL FLOW, CONTENTS, and the Conventions' list of names other files use.
- [ ] For a new analysis panel (`immersa.py`):
  - [ ] LAYER INFORMATION: the metadata `'type'` values, any new settings record, and which layers each panel lists.
  - [ ] NUMBA WARM-UP: its FLOW, and a warm-up call for each new numba function and label type.
  - [ ] WIDGETS: the description (number of panels), the FLOW entry for the new click, the dropdown update, tooltips.
  - [ ] BATCH ANALYSE: its step type.
  - [ ] RUN: the panel list, and its FLOW if the order changes.
- [ ] For a new pipeline step or measurement (`immersa_pipeline_tools.py`): DATA ANALYSIS or MEASUREMENTS, RESULT
      TABLES, and README.md's Output section.
- [ ] For anything the user sees: README.md.

## 11. Checks

| Check | How |
|---|---|
| Every `def` and `class` commented, line length, `# `, docstring format, banners, group layout, CONTENTS against the banners, FLOW headings | `pytest tests/test_comment_rules.py` (part of every test run), or `python tests/comment_rules.py check [files]` |
| No code changed (comment-only passes) | `python tests/comment_rules.py same-code <old file> <new file>`: the same code once docstrings are stripped (e.g. the old file from `git show HEAD:<path> > old.py`) |
| Still compiles | `python -m py_compile <file>` |
| FLOW order | List the calls inside each function in code order, and compare with its diagram. |
| Accuracy | Read each changed comment against the code it describes. |
| One home per fact | Search for the fact's key words across the files and README.md. |
| Behaviour (code changes) | The whole test suite: `pytest` (the GUI tests need a screen, or Xvfb on Linux). |

Commit a comment-only pass separately from code changes, so that each can be checked its own way.

## 12. Tests

- Each test file starts with a comment: what it tests, naming the file and group (`immersa.py, group 3`), and any
  set-up it needs (a screen, a child process).
- Every test, fixture and helper has a `def` comment: for a test, what it checks.
- Shared set-up goes in `conftest.py` (fixtures) or a helper module (`harmony_archive.py`), each listed in its header.
- The rules of sections 6, 7 and 10 apply, and are checked by `test_comment_rules.py`.
