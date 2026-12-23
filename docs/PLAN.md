# Plan: 3D viewer for rivers computed with HEC-RAS

Updated 2026-12-23. Usage and options are in the [README](../README.md); this file records the design,
what is built, its limits, and what could come next.

## Goal

Load a computed HEC-RAS model and fly over or walk along it in 3D at true dimensions, with the water
moving according to the solution. The first example was a main river with one tributary.

| Topic | Decision |
|---|---|
| Data | HEC-RAS plan results: 1D networks, 2D flow areas, or both; unsteady or steady |
| Engine | Godot 4.8 |
| Delivery | Standalone Windows app that opens any converted model |
| Demo | A meandering confluence written and computed in HEC-RAS 7.0.2 |
| Ground beside the channel | Terrain raster if given, otherwise a plain apron; visual only |

The earlier C++/CUDA application is in `legacy/` and is not developed.

## Architecture

```
model.pNN.hdf ──► riverbake (Python) ──► model.river (zip) ──► River Viewer (Godot .exe)
                  read, check, refine     meshes + results      render, play back, inspect
```

All geometry work happens once, offline, in testable Python. The viewer needs no HDF5 and does no
per-frame mesh work: water level and speed come from textures read in the shaders. A package is a
JSON manifest plus float32, int32 and uint16 arrays; its format number is 3.

## What the HEC-RAS files showed (7.0.2)

- Everything needed except terrain is in the plan file (`.pNN.hdf`).
- Map coordinates cannot be trusted blindly: some models hold placeholder coordinates or cut lines
  that disagree with their station widths.
- Velocity at sections is written as 0 at the first time step, so it is computed from flow and
  geometry.
- Sections marked `*` were interpolated by HEC-RAS and are labelled as such.
- 2D cells beyond the cell count are placeholders along the perimeter. Cell tables are padded with -1.
- Steady plans hold no property tables.
- US customary models are converted to metres.

## Design

### 1. Reader and layout (`hecras.py`, `layout.py`)
- Results are matched to sections by river, reach and station, never by row order.
- Each section is placed on its cut line with station distances for width. If cut lines or spacing
  disagree badly with stations and reach lengths, reaches are laid out from their lengths and a note
  says so.
- Viewer axes: east is X, up is Y, north is -Z, relative to a map origin kept in double precision.

### 2. Refinement between sections (`loft.py`)
- Sections are matched zone to zone (ends, banks, lowest point) with every surveyed point a mesh
  vertex. Elevation is linear between sections, or smoother with `--interp pchip`.
- On tight bends where the mesh would fold, straight lines between cut lines are used and reported.
- At an inline structure the water level steps.

### 3. Junctions (`junction.py`)
- Incoming reaches are extended to the first section downstream; where channels overlap the bed is
  the lowest of them. HEC-RAS 1D has no geometry here, so this patch is an estimate and is tinted.

### 4. 1D water and flow (`flow.py`, `water.gdshader`)
- Results textures are sections by output times. Each vertex blends up to four sections.
- Depth is evaluated per pixel, which gives a true shoreline within the HEC-RAS wet limits.
- Speed across a channel is `phi * depth^(2/3) / n`, with `phi` set so the section carries the
  HEC-RAS flow.
- The water's colour comes from the length of the light's path through it. Ripples and foam come
  from one texture made when the viewer starts. Reflections search the depth image along the
  mirrored view (`reflections.gdshaderinc`) and go into `RADIANCE`, so another way of finding them
  can replace this part alone.
- The package gives each inline structure the line where water leaves it, with the drop and the
  flow over time; the viewer sizes the foam below it from those.

### 5. 2D flow areas (`areas.py`)
- Each cell is a fan of triangles around its centre, sharing corner points with its neighbours. A
  vertex blends up to four cells, using only the wet ones; a triangle is drawn only if HEC-RAS has its
  cell wet, which the shader reads from the centre, the first corner of every triangle.
- One velocity vector per cell is the least squares fit to the face velocities.
- With a terrain that covers an area, its ground elevations go into a 16-bit height texture (at most
  4,096 a side) and the water shader takes the depth for every pixel; otherwise the area mesh is its
  own bed.
- Cell results are 16-bit, each quantity with its own range.
- A raster of cell numbers lets tracers and mouse clicks find the cell at a point.

### 6. Terrain, structures and comparison
- `terrain.py`, `apron.py`: ground from a GeoTIFF or VRT, eased into the bank heights. A point stays
  only where the ground bends by more than 2 cm (at most 300,000 points); under 2D areas the ground is
  sunk by the same amount, so it does not show through the water.
- `photo.py`: the part of an aerial photo that covers the model, compressed to DXT1 with its mipmaps
  while baking (the exported app cannot compress textures), and a mask that hides it where water stands
  at the lowest level of the run.
- `block.py`: the ground is cut straight at the ends of the river and gets sides down to a flat base;
  a face of water stands on the bed of each cut end.
- `structures.py`: inline structures, bridges, culverts and gates from HEC-RAS geometry; gates move
  by the computed openings.
- `compare.py`: the water level difference from a second plan, shown as a colour mode.

### 7. Viewer
- Bird, fly, walk and map cameras, mouse rotate, pan and zoom, overview map. The map view is
  orthographic with north up, so its scale bar is exact.
- Two clocks: the hydrograph plays fast, ripples and tracers move at true speed.
- Panels for a cross-section or a 2D cell with hydrographs; colour modes realistic, depth, velocity,
  water surface and level change.
- `--shot`, `--cam`, `--look`, `--time` and `--bench` for scripted pictures and timing.
- A package is read in a thread; textures and meshes are made on the main thread.
- While playback is paused and nothing moves, the render loop is off; input, window events and camera
  movement switch it on.
- `scenery.gd`: sky, sun, haze, corner shading and three quality levels picked from the graphics card.
  The colour modes switch the tone curve and haze off, so the water shows the legend's colours.
- `colormap.gd` chooses the bands of a data view; the shader and the legend both take them from it.
- The maximum flood is one more row of every results table, after the output times, stored in entries
  of its own (`max_a`, `cells_max_a`, ...) which older viewers ignore. The viewer appends them and shows
  that row on request, so no shader knows about it.
- `long_profile.gd` follows the river from a reach through junctions, preferring the same river, and
  draws from the values the viewer already holds.
- Flow arrows are the tracer particle shaders told to stand still, at fixed places along five lanes
  of each route or on a lattice over 2D cells; `arrow_draw.gdshader` leaves arrows out by distance.
- `toolbar.gd` fills its menus from the app's state when they open; `ui_theme.gd` holds the one look
  and how much the controls are enlarged.
- Pictures and video frames are drawn in a `SubViewport` of the asked size that shares the scene
  (`export.gd`), with `figure.gd` for title, legend, north arrow and scale bar. A video is drawn frame by
  frame in the running app: the tracers take their step from the app, so one drawn frame is one video
  frame however long it takes. Godot's movie maker was tried and records only the project's 1920×1080.
- `tour.gd` flies between saved views; `video_file.gd` pipes frames to ffmpeg, or writes motion JPEG AVI
  itself.

## Verification

`pytest` on trimmed HEC-RAS results, `ruff` and `mypy`: values against HEC-RAS, mesh against survey
points and cell areas, package contents, and the viewer run headless (probe values, mouse
controls, cell clicks). The same checks are set up in GitHub Actions. Visual changes are checked
with screenshots.

## Improving the picture and the speed

Agreed on 2026-12-23: pictures and videos fit for clients and reports, colours that can be read off the
legend, and models of up to about 100,000 2D cells that open and run smoothly, on this PC and on laptops.
Ray tracing only as a last, optional step after a trial. `baker/tests/shots.py` takes the same views
before and after each step.

- [x] 0. Fixed views, timings and a test that fails on shader errors.
- [x] 1. Sky, sun, haze, quality levels, exact map colours.
- [x] 2. Lighter packages (format 3): shared 2D vertices, terrain as a height texture, one ground mesh
  refined where it bends, 16-bit 2D results, loading in the background. On the made-up model with
  100,000 cells, 289 times and terrain (RTX 3080, 2560×1440, High): 228 frames per second, loaded in
  1.3 s. Laptop speed still to be measured.
- [x] 3. Ground textures, aerial photo (`--image`), no seam at the sections, the land as a block. A
  made-up 8,192 pixel photo takes about 15 s to bake.
- [x] 4. Water: rippled texture, path-length colour, screen-space reflections, foam, streaks. Low
  quality at 1080p takes about 1.5 ms per frame at most on the fixed views (target 1.5 ms; the terrain
  view reads 1.50 to 1.55 ms); High at 2560×1440 runs at 184 frames per second or more, the
  100,000-cell model included.
- [x] 5. Reading values: one colour table, maximum flood, long profile, arrows, date and time, toolbar.
- [x] 6. Saved views, map view, pictures up to 8K with title and scale bar, videos.
- [ ] 7. Ray tracing trial: ray-traced reflections, kept only if preferred and fast enough. Tried; the
  decision is open.

The trial of step 7 is on the local branch `rt-trial`, not merged, with a setting and `--rays 1`.
- A compositor effect traces, for a half-size image, one mirrored ray against bed, ground and structures
  and one ray from the hit towards the sun; the water mirrors that image. Ray queries do not work in Godot
  4.8, so it uses a ray tracing pipeline.
- On the RTX 3080 at 2560×1440, High: under 0.6 ms a frame, 196 to 276 frames per second on the views
  compared. Resizing, opening models one after another, switching it off and on and 4K and 8K pictures
  raised no errors; the exported app runs it.
- The pictures differ little. Far reflections under a bridge are smoother; elsewhere the two are hard to
  tell apart, and the waterline along a bank is a little more ragged.
- It needs Vulkan and a card with ray tracing, Godot marks these functions experimental, and the water
  has to write its depth while it is on.

## Limits

Geometry and physics:
- Junction surfaces and speed across a section are estimates.
- Lateral structures, storage-area connections and structures inside 2D areas are not drawn.
- Arch culverts are half ellipses on upright sides; radial gates lift straight.
- Water passes through gate leaves and embankments, and structures do not block walking.
- Without `--terrain`, a 2D channel only a cell or two wide looks coarse, and ground inside cells is
  estimated.

Results and comparison:
- Steady profiles are not blended.
- `--compare` needs matching cross-sections, or an identical 2D mesh.
- Time steps are thinned beyond the texture size; at most 16,384 cross-sections. 2D speed and memory
  have been checked up to 100,000 cells.

Testing:
- Only HEC-RAS 7.0.2 results have been tried.
- The GitHub workflow has not run yet, and nothing has been tried on Linux or macOS.
- Multi-profile steady plans and plan comparison were tested on altered copies of real results.
- Terrain and aerial photo have been tried on made-up ones and small validation rasters, not a
  surveyed terrain or a photo of a real river.
- Water reflections show only what is in the picture: a bank outside it, or hidden behind something,
  is mirrored as sky.
- In low views, ripples break the edge between a reflected bank or wall and the sky into specks.

Pictures and videos:
- Cross-section lines and cell outlines stay one pixel wide, thin in large pictures.
- A view cannot be edited: save it again under the same name. The flight takes the views in the order
  they were first saved.

## Next

Open gaps against the first plan:
- [x] Show date and time on the clock.
- [x] Label the section panel's "depth" as maximum depth.

Ideas from the code review, not started:
- [x] Long profile panel along a reach.
- [x] Colour mode for the maximum flood extent and depth.
- [x] Video export.
- [x] Saved views.

To check on real data:
- [ ] Push and see the GitHub workflow pass.
- [ ] A real steady plan with several profiles, and a real pair of plans to compare.
- [ ] A large 2D or coupled model with surveyed terrain, including frame rate.

Housekeeping:
- [ ] Fix the older lines that fail `mypy --strict`.
