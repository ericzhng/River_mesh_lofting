# River Viewer

A 3D view of a HEC-RAS 1D river network at true dimensions, with water level, depth and speed driven by the computed results. Fly over it, move freely, or walk along the channel.

```
model.p01.hdf  ──►  riverbake (Python)  ──►  model.river  ──►  River Viewer (Godot)
HEC-RAS results     refine and check        meshes + results   view, play back, inspect
```

| Folder | Contents |
|---|---|
| `baker/` | `riverbake`: reads a plan HDF file, builds the fine mesh between cross-sections, writes a `.river` package |
| `viewer/` | Godot 4.8 project of the viewer |
| `demo/confluence/` | Script that writes and computes the demo river in HEC-RAS 7.0.2 |
| `docs/PLAN.md` | Design plan |
| `legacy/` | The earlier C++/CUDA particle application, no longer developed |

## Set up

Python 3.11 or newer:

```powershell
cd baker
python -m venv .venv
.venv\Scripts\pip install -e ".[dev]"
```

The viewer needs [Godot 4.8](https://godotengine.org/download) (standard build) to run from source or to export.

## Convert a model

Compute an unsteady or steady plan in HEC-RAS, then:

```powershell
.venv\Scripts\riverbake inspect model.p01.hdf          # what was read, and any problems
.venv\Scripts\riverbake bake model.p01.hdf -o out\model.river
```

| Option | Meaning |
|---|---|
| `--ds`, `--dn` | Mesh spacing along and across the river [m]; chosen from the channel width by default |
| `--interp pchip` | Smoother bed between sections; default is linear, like HEC-RAS |
| `--compare` | A second computed plan of the same river, for before-and-after studies: adds a "water level change" colour mode (its level minus this plan's) and its level in the section panel |
| `--terrain` | Terrain raster (`.tif` or `.vrt`, such as the one HEC-RAS uses) for the ground beside the channel, in the project's coordinates and units |
| `--apron` | Width of the ground drawn beyond the sections [m]; `0` for none |

## View it

Run `RiverViewer.exe` (see [Build the app](#build-the-app)) and open a `.river` file with the file dialog, by dropping it on the window, or by dropping it on the `.exe`. From source:

```powershell
godot --path viewer -- path\to\model.river
```

| Input | Action |
|---|---|
| `1` `2` `3` | Bird, fly, walk |
| Left drag | Rotate: orbit in bird view, look around in flight and walking |
| Right drag, middle drag or Shift + left drag | Pan |
| Wheel | Zoom toward the cursor. In flight or walking, while a button is held: speed |
| Left click on a cross-section | Profile, water level, flow, velocity, hydrographs |
| `W` `A` `S` `D`, `Q` `E`, Shift | Move, down and up, faster |
| Click the overview map | Jump there. The arrow marks the middle of a bird view, or where you stand |
| Space, `,` `.` | Play or pause, hydrograph speed |
| `[` `]` | Speed of ripples and tracers |
| `C` | Colour: realistic, depth, velocity, water surface, and water level change when baked with `--compare` |
| `X` `T` `G` | Cross-sections, tracers, ground |
| `-` `=` | Vertical exaggeration (1 = true scale) |
| `R`, `O`, `H` | Reset view, open, help |

The hydrograph plays fast (the HUD shows the factor) while ripples and tracers move at true speed.

For scripted pictures and timing, after `--`: `--shot out.png`, `--time <seconds>`, `--look x,z,distance,heading,pitch`, `--cam x,y,z,heading,pitch`, `--mode bird|fly|walk`, `--color 0..4`, `--probe <section>`, `--overlay`, `--exaggeration <n>`, `--ground 0`, `--tracers 0`, `--bench <frames>`.

## Demo

A meandering main river (about 3 km, channel 30–45 m) with floodplains, joined by a tributary (about 1 km, 12–18 m) whose flood peaks four hours earlier. Needs HEC-RAS 7.0.2 and a Python with `numpy` and `pywin32`; close HEC-RAS first.

```powershell
python demo\confluence\make_demo.py
baker\.venv\Scripts\riverbake bake demo\confluence\model\confluence.p01.hdf -o dist\confluence.river
```

To see a terrain, write a made-up valley around the demo and bake with it:

```powershell
baker\.venv\Scripts\python demo\confluence\make_terrain.py demo\confluence\model\confluence.p01.hdf -o demo\confluence\model\terrain.tif
baker\.venv\Scripts\riverbake bake demo\confluence\model\confluence.p01.hdf --terrain demo\confluence\model\terrain.tif -o dist\confluence_terrain.river
```

## Build the app

Install the Godot export templates (Editor → Manage Export Templates), then:

```powershell
mkdir dist
godot --headless --path viewer --import
godot --headless --path viewer --export-release Windows ../dist/RiverViewer.exe
```

## Tests

```powershell
cd baker
.venv\Scripts\python -m pytest
.venv\Scripts\ruff check src tests
.venv\Scripts\mypy src tests
```

The tests use trimmed HEC-RAS results in `baker/tests/data/`. Some run the viewer headless; set `GODOT` to the Godot console executable if it is not at `C:\Software\Godot\editor\`. `tests/make_fixtures.py` rebuilds the fixtures. GitHub runs the same checks on every push and pull request ([.github/workflows/tests.yml](.github/workflows/tests.yml)).

## What is exact and what is estimated

| Shown | Source |
|---|---|
| Cross-section shape, widths, elevations | Survey points from HEC-RAS, matched within 1 mm; sections marked `*` were interpolated by HEC-RAS and are labelled |
| Water level and flow at sections | HEC-RAS results |
| Bed and water between sections | Interpolated |
| Speed across a section | Estimated from depth and Manning's n, scaled to carry the HEC-RAS flow. On the compound test section it differs from the HEC-RAS flow distribution by 0.06 m/s on average and 0.15 m/s at most |
| Junction surface | Estimated: HEC-RAS 1D has no geometry there (tinted when cross-sections are shown) |
| Bridges, inline structures, culverts, gates | Sizes, levels and gate openings from HEC-RAS. Arch culverts are drawn as half ellipses on upright sides, radial gates as a curved leaf that lifts straight |
| Ground beyond the sections | The terrain raster if one is given, eased into the bank heights next to the channel; otherwise decoration only |

## Limits

- 1D networks only: 2D flow areas are not shown.
- A steady plan plays its profiles one at a time, without blending between them.
- Lateral structures and storage-area connections are not drawn.
- Tested with HEC-RAS 7.0.2 results.
- At most 16,384 cross-sections and 16,384 time steps (longer runs are thinned).
- If map coordinates do not agree with section widths or reach lengths, reaches are drawn straight from their lengths and the viewer says so.
