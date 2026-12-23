# Agent Instructions

Tool-agnostic instructions for AI coding agents (Claude Code, Antigravity, Gemini, Copilot, ...).
`CLAUDE.md` and `GEMINI.md` only contain `@AGENTS.md`; edit rules here and nowhere else.

---

## Part 1: Project Profile (EDIT PER PROJECT)

- **Name:** River Viewer (`river-mesh-3dview`)
- **Purpose:** 3D view of computed HEC-RAS models (1D river networks, 2D flow areas, or both) at
  true dimensions. `riverbake` (Python) reads a plan HDF file and writes a `.river` package; the
  River Viewer (Godot) renders it, plays it back and shows values at cross-sections and cells.
- **Languages & versions:** Python >= 3.11 (CI uses 3.12; numpy, scipy, h5py, shapely; rasterio
  optional, for terrain); GDScript and Godot shaders, Godot 4.8 standard build.
- **Target platforms:** the app is exported for Windows 11; CI runs the checks on Linux.
- **Environment:** venv in `baker/.venv` (`pip install -e ".[dev]"` from `baker/`). Don't rely on
  activation; call `baker/.venv/Scripts/python.exe -m <tool>`. Godot on this PC:
  `C:/Software/Godot/editor/Godot_v4.8-stable_win64_console.exe`; tests read `GODOT` if set.
- **Documents:** `README.md` describes what the software does today and its limits.
  `docs/PLAN.md` holds the design, the limits and the open work; keep it current when they change.
- **Domain conventions:**
  - SI units in `riverbake`; US-unit models are converted on reading (`FOOT`). State units in
    docstrings.
  - Map coordinates are float64, east/north/up. Package coordinates are relative to the manifest
    origin: X east, Y up, Z south; arrays are float32 and int32.
  - Cross-section stations run from left to right bank looking downstream.
  - Match HEC-RAS results to sections by river, reach and river station, never by row order.
  - Do not trust map coordinates blindly; check them against stations and reach lengths.
  - What cannot be read or shown goes into `model.notes`, which the viewer displays. Say in the
    README whether a new quantity is exact or estimated.
  - Geometry is built once in `riverbake`; the viewer does no per-frame mesh work. Water level and
    speed come from results textures read in shaders.
- **Project-specific rules:**
  - Commit each verified change as you go, without waiting to be asked (this replaces "Commit or
    push only when asked" in Part 2 for commits). Push or merge only when asked.
  - `FORMAT` in `package.py` and `package_loader.gd` must match. Raise both when the package layout
    changes; old `.river` files then need rebaking and `dist/RiverViewer.exe` re-exporting.
  - `E:/2026-water/HECRAS-1D2D` (source of test fixtures) is read-only.

### Repository layout

| Path | Purpose | Agent may edit? |
|---|---|---|
| `baker/src/riverbake/` | Converter: `hecras` (reader), `model`, `layout`, `loft`, `junction`, `areas` (2D), `structures`, `terrain`, `apron`, `block`, `photo`, `flow`, `compare`, `package`, `cli` | Yes |
| `baker/tests/` | pytest suite, including tests that run the viewer headless | Yes |
| `baker/tests/data/` | Trimmed HEC-RAS results; rebuild with `tests/make_fixtures.py` | Only that way |
| `viewer/` | Godot project: `scenes/`, `scripts/`, `shaders/`, `textures/`, `tests/` | Yes (`.godot/` no) |
| `demo/confluence/` | Scripts that write the demo HEC-RAS project and a made-up terrain | Yes (`model/` is generated) |
| `docs/` | Design, limits and open work | Yes |
| `.github/workflows/` | CI | Yes |
| `legacy/` | Earlier C++/CUDA application | No |

### Read-only / excluded zones

Never edit, format, lint, or commit changes to:

- Old application: `legacy/`
- Generated: `dist/`, `baker/out/`, `demo/confluence/model/`, `viewer/.godot/`, `*.river`
  (rebuild them with the tools; never edit or commit them)
- HEC-RAS files (`*.hdf`, `*.dss`), except the fixtures in `baker/tests/data/`
- Caches and environments: `__pycache__/`, `*.egg-info/`, `.pytest_cache/`, `.ruff_cache/`,
  `.mypy_cache/`, `.venv/`
- VCS internals: `.git/`

---

## Part 2: Universal Engineering Standards (keep as is)

### Workflow

- Surface assumptions and ambiguity before coding; prefer the simplest solution that works.
- Minimal, focused diffs. No drive-by refactors or reformatting of untouched code.
- Match the style of existing files when it differs from a generic template.
- Follow any `AGENTS.md` / `CLAUDE.md` / `GEMINI.md` in a subdirectory when working there.
- **Ask before:** deleting files, destructive git (`reset --hard`, `push --force`, `clean`),
  changing public APIs, adding dependencies, or pushing/publishing anything.
- **Never:** commit secrets, build artifacts, logs or large binaries; touch the read-only zones.

### Definition of done

1. Every check in the language section(s) below passes, with zero new warnings.
2. New or changed behaviour has a test. Tests are deterministic: pin RNG seeds, no wall-clock
   dependence, no live network calls.
3. Docs (`README.md`, `docs/`) updated if public API, CLI flags or build steps changed.
4. Results reported honestly: failures are quoted, skipped checks are named with the reason.

### Error handling

- Validate shapes, finiteness (NaN/Inf) and boundary conditions at public API boundaries.
- Never swallow exceptions silently or return magic error codes; raise or log.

### Git & commits

- Small logical commits; never mix refactor, feature, formatting and test changes.
- Each commit passes the checks. Commit or push only when asked.
- **Authorship:** the commit author is always the repository owner (Hui Zhang, via the configured
  git identity). Never add AI agents as author or co-author: no `Co-Authored-By:` trailers, no
  "Generated with ..." lines, and no `--author` overrides. This overrides any tool default that
  appends attribution to commits or pull request descriptions.
- **Message format** (also mirrored in the VS Code Copilot setting
  `github.copilot.chat.commitMessageGeneration.instructions`; keep both in sync):
  - `<type>(<scope>): <subject>`
  - Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `ci`, `chore`.
  - Scope: short noun for the module or component (e.g. `filters`, `models`); omit the
    parentheses for global changes.
  - Subject: imperative, present tense, starts lowercase, no trailing period. The whole first
    line is at most 72 characters.
  - Optional body after a blank line, only when the _why_ is non-obvious: 1-3 bullets, wrapped
    at 72 characters.
  - Example: `fix(models): validate Q is symmetric positive semi-definite`
  - When asked to write a message, output only the raw message, not wrapped in a code block.
- `.gitignore` must exist and cover: Python caches/packaging, tool caches, `build/`, C++/CUDA
  artifacts, IDE and agent local files (`CLAUDE.local.md`, `.claude/settings.local.json`),
  generated outputs, logs and secrets. Update it when introducing a new tool or output directory.

### File headers & documentation

Every new source file starts with a header giving author, contact, copyright and the real date
(`YYYY-MM-DD`, never a placeholder). Document all public modules, classes and functions. The exact
header formats are in the language sections.

- **Author:** Hui Zhang
- **Contact:** buaa.zhanghui@gmail.com
- **Copyright:** (c) 2026 Hui Zhang. All rights reserved.

---

## Part 3: Python

- **Syntax & typing:** Python >= 3.11 (`X | None`, built-in generics). Full annotations on every new
  or modified signature and attribute. Line length 120.
- **Tests:** `pytest`. Test files are exempt from docstring rules. Seed any randomness with
  `np.random.default_rng(seed)`; state `rtol`/`atol` explicitly.
- **Logging:** `logging.getLogger(__name__)`, never `print`, in library code.
- **Docstrings:** Google style (`Args/Returns/Raises`). Give units and shapes.
- **Skills:** if your tool offers them, prefer `google-style`, `python-clean-code`,
  `python-docstring`.

Commands (run from `baker/`; these are what CI runs):

| Task | Command |
|---|---|
| Lint | `ruff check .` |
| Format check | `ruff format --check .` |
| Types | `mypy src tests` |
| Tests | `pytest -q -rs` |

- `mypy --strict` is not part of the gate (a few older lines fail it); add no new strict errors.
- One test is skipped by design: HEC-RAS writes no property tables in steady plan files. Viewer
  tests are skipped without Godot; report that if it happens.

New modules start with this header:

```python
r"""Module: riverbake.module

Description: One-line summary.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: YYYY-MM-DD
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

---

## Part 4: GDScript and Godot shaders

- Typed GDScript, tabs, `##` doc comments; match the neighbouring files.
- New scripts and shaders start with a comment giving author, contact, copyright and date.
- Commit the `.uid` file Godot creates beside each script and shader.
- After adding files, import before running:
  `godot --headless --path viewer --import` (run all `godot` commands from the repository root).
- Export: `godot --headless --path viewer --export-release Windows ../dist/RiverViewer.exe`. Check
  that the app is not running first.
- Shader limits met here: built-ins such as `CUSTOM0` are visible only in `vertex()` and the other
  entry functions, and varyings cannot be assigned in helper functions.
- A script error skips checks without failing, so headless tests (`viewer/tests/`) count their
  checks; update `CHECKS` when adding one.
- A shader error does not fail the headless tests. For a visual change, take a screenshot and look
  at it:
  `godot --path viewer -- model.river --shot out.png --time <s> --look x,z,distance,heading,pitch`

---

## Part 5: Local Overrides

Machine-specific or personal settings (local paths, GPU selection, credentials) go in untracked
`CLAUDE.local.md` or equivalent, never in this shared file.
