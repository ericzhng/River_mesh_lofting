# Plan: 3D river network viewer driven by HEC-RAS results

## Context

You want to load a HEC-RAS model and fly over or walk along the river network in 3D, at true dimensions, with the water moving according to the computed solution. The channel between two surveyed cross sections is interpolated on a finer visual mesh. The first example is a main river with one tributary.

Decisions made while planning:

| Topic | Decision |
|---|---|
| Data | 1D network: cross sections, reaches, junctions, unsteady results |
| Engine | Godot 4.8 (current stable, released 10 Dec 2026) |
| Delivery | Standalone Windows app that opens any converted model |
| Demo | Develop on existing `u06_junction` / `c06_realistic_network`, then build a natural confluence in HEC-RAS 7.0.2 |
| Land beyond the sections | Simple ground apron, visual only, can be switched off |

The former C++/CUDA app has been moved to `legacy/`. The new work is in `baker/` and `viewer/`. The old build no longer configures on this PC (Visual Studio 2022 is not installed); fixing it is outside this plan.

## Architecture

```
model.p01.hdf ──► riverbake (Python) ──► model.river (zip) ──► River Viewer (Godot .exe)
                  read, check, refine     meshes + results      render, play back, inspect
```

All geometry work happens once, offline, in testable Python. The viewer needs no HDF5 and does no per-frame mesh work: water level and speed come from a results texture read in the shaders.

```
baker/   pyproject.toml, src/riverbake/{hdf,hecras,model,layout,loft,junction,flow,apron,package,cli}.py, tests/
viewer/  project.godot, scenes/, scripts/{package_loader,playback,river_builder,camera_rig,probe,hud,capture}.gd,
         shaders/{bed,water,tracer_process,tracer_draw}.gdshader, tests/
demo/confluence/   script that writes and runs the HEC-RAS demo project
```

## What the HEC-RAS files showed (checked on your 7.0.2 results)

- **Everything needed is in the plan file (`.pNN.hdf`)**: section profiles, cut lines, bank stations, centerlines, junction links, and water surface and flow per section and time.
- **Map coordinates cannot be trusted blindly.** `ex1` has placeholder coordinates (0 to 1), `u06` cut lines are 14.6 m long for a 10 m section, and the `c06` junction point is stored as (0,0).
- **Velocity is written as 0 at the first time step**, although flow is not. Velocity is therefore computed from flow and geometry.
- **Sections marked `*`** were interpolated by HEC-RAS, not surveyed, and will be labelled as such.
- **Units can be US customary.** Everything is converted to metres; the display can show the original units.

## Design

### 1. Reader and layout (`hecras.py`, `layout.py`)
- Read into plain dataclasses: `Section`, `Reach`, `Junction`, `Results`. Match results to sections by river, reach and station, never by row order.
- Place each section on its cut line, centred on the centerline crossing, using **station distances** for width so dimensions are true.
- If cut-line lengths or section spacing disagree badly with the stations and reach lengths, lay the reach out from its reach lengths and say so. `riverbake inspect` prints these checks.
- Axes: east → X, up → Y, north → −Z. The map origin is stored in double precision; meshes use local metres.

### 2. Refinement between sections (`loft.py`)
- Split each section at left end, left bank, lowest point, right bank, right end, and match zone to zone. HEC-RAS interpolates sections the same way.
- Use a fixed number of columns per reach, placed so that every surveyed point is a mesh vertex. Vertical walls are kept.
- Express columns relative to the centerline and interpolate along it, so the channel follows bends and matches the data exactly at each section.
- Elevation is linear between sections by default; `--interp pchip` gives a smoother option. `--ds` and `--dn` set the resolution.
- On tight bends where the mesh would fold over itself, fall back to straight interpolation between cut lines and report it.

### 3. Confluence (`junction.py`)
- Extend each incoming reach along a smooth curve to the first section downstream. Inside the junction area the bed is the **lowest** of the overlapping channels, so both stay open and a natural point forms between them.
- Triangulate that area with its edges shared with the reach meshes, so there are no gaps. Water level is blended from the adjoining sections.
- HEC-RAS 1D has no geometry here, so this patch is an estimate. It is tinted when the section overlay is on.

### 4. Water and flow (`flow.py`, `water.gdshader`)
- One RGBA32F texture, sections × time steps: water surface, flow, mean velocity, and a factor φ. Each vertex stores up to four section indices and weights, so reaches and junctions use the same shader.
- The water mesh shares the bed's columns and carries bed elevation. Depth is evaluated per pixel and dry pixels are discarded, which gives a true shoreline. Wet limits from HEC-RAS are respected, so ground behind levees stays dry.
- Speed across the channel: `v = φ · depth^(2/3) / n`, with φ set so the section carries exactly the HEC-RAS flow.
- Look: colour absorption by real depth, refraction, Fresnel reflection, flow-aligned ripples, foam at high Froude number.
- **Two clocks.** The hydrograph plays fast (for example 600×), while ripples and tracers move at true speed (1×, adjustable). One clock would turn the surface into noise. The HUD shows both.
- At an inline structure the water level steps instead of being smoothed across it. The structure is drawn as a plain block.

### 5. Viewer
- **Cameras:** bird view (orbit/top), free flight, and walking at 1.7 m eye height on the bed or bank. Click the overview map to jump anywhere.
- **Playback:** play, pause, scrub, speed, date and time.
- **Cross-section information:** surveyed lines on the bed with river-station labels. Clicking one opens its profile with the current water level, width, depth, flow and velocity, plus stage and flow hydrographs.
- **Colour modes:** realistic, depth, velocity, water surface, each with a legend. Vertical exaggeration defaults to 1× and is shown whenever changed.
- **Tracers:** GPU particles that move along the mesh rows and pass from tributary to main river.
- **Capture:** `--shot`, `--cam`, `--time` options, as in the current app.

## Code to reuse

| From | Use |
|---|---|
| `E:\2026-water\HECRAS-1D2D\validation\common\hdf.py` | Typed HDF5 helpers (copy) |
| `...\common\hecras_export.py` | `export_river`, `export_river_htab`: result paths, station matching, property tables |
| `...\common\hecras_project_1d.py`, `hecras_controller.py` | Project text format and `compute()` for the demo |
| [particle_kernels.cu](../legacy/src/particle_kernels.cu) | Tracer sampling and respawn logic, ported to a Godot particle shader |
| [river_geometry.cpp](../legacy/src/river_geometry.cpp), [water.frag](../legacy/shaders/water.frag) | Centerline frames; Fresnel and foam starting point |

Nothing in HECRAS-1D2D is modified.

## Steps

1. **Setup and risk check.** Download Godot 4.8 and its export templates from godotengine.org to `C:\Software\Godot`. Create the Python package (conda env `env_api` already has h5py, numpy, scipy, pytest, ruff, mypy). Prove in a tiny scene that vertex and particle shaders can read a float results texture; I could not confirm this in the docs. *Fallback: pass per-section values as shader arrays.*
2. **Reader.** `riverbake inspect` works on `u06`, `c06` and `ex1`.
3. **One reach end to end.** Loft, package, viewer with playback, water and free flight, using the main reach of `u06`.
4. **Confluence.** Junction patch, apron and tracers on all of `u06`, then `c06` (overlapping sections, inline weir). `c06`'s 2D area is ignored and reported.
5. **Inspection tools.** Bird and walk cameras, section overlay, probe panel, colour modes, legend.
6. **Natural demo.** Meandering main river of about 3 km and 30–45 m width, tributary of about 1 km and 12–18 m, floodplains, flood peaks at different times. A script writes the project and runs it in HEC-RAS 7.0.2. Please keep HEC-RAS closed during that run.
7. **Release.** Export the `.exe`, update [README.md](../README.md) and [.gitignore](../.gitignore) (Python caches, `.godot/`, HDF results, baked files).

## Verification

**Automated** (`pytest`, `ruff`, `mypy`; independent groups run in parallel), using small trimmed HDF fixtures:

| Check | Pass condition |
|---|---|
| Reader against existing `u06` `stage.csv` / `flow.csv` | Equal to the CSV rounding |
| Mesh at each section against survey points | Within 1 mm |
| Area and top width from the mesh against HEC-RAS property tables | Within 1 % |
| Flow integrated from `v · depth` across each section | Within 1 % of HEC-RAS flow |
| Lateral velocity against the HEC-RAS flow distribution (`ex1`, compound section) | Difference measured and reported, then fixed as a margin |
| Mesh quality | No NaN, no folded triangles, no open edges between reach and junction |
| `ex1` placeholder coordinates | Detected; reach laid out at its true length |

**In the viewer:**
- Headless test: packages load, and probe values equal the HEC-RAS values at chosen sections and times.
- Fixed-camera screenshots of `u06`, `c06` and the demo at low flow, peak and recession, inspected by eye for gaps, shoreline and flow direction.
- Frame rate on the demo at 1080p: target 60 fps on the RTX 3080.
- The exported `.exe` runs from a folder outside the project and opens the demo.

## Not in the first version

2D flow areas, terrain rasters, detailed bridges, culverts and gates, steady-flow plans, and live solving. Results from HEC-RAS versions other than 7.0.2 may load but are untested. Models are limited to 16,384 sections and 16,384 time steps by texture size; the baker thins time steps beyond that and says so.
