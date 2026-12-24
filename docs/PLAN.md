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
  only where the ground bends by more than 2 cm (at most 300,000 points, with the base spacing wider on
  much land); under 2D areas the ground is sunk a little (at most 8 cm), so it does not show through the
  water. The rasters of a HEC-RAS terrain are read in the order of priority its `.hdf` gives.
- `photo.py`: the part of an aerial photo that covers the model, compressed to DXT1 with its mipmaps
  while baking (the exported app cannot compress textures), and a mask that hides it where water stands
  at the lowest level of the run.
- `block.py`: the ground is cut straight at the ends of the river and gets sides down to a flat base;
  a face of water stands on the bed of each cut end.
- `structures.py`: inline structures, bridges, culverts and gates from HEC-RAS geometry; gates move
  by the computed openings. A culvert crossing is drawn as an inline structure under its road. A
  structure ends where its cross-section does: profiles may run on to a placeholder station.
- Spacings that are not given are widened until the river fits: at most 400 columns across (more
  where the surveyed points alone need them) and 2 million vertices.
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
- `ray_reflections.gd` is a compositor effect: after the picture is drawn it traces, for every pixel, one
  mirrored ray against bed, ground and structures and one from the hit towards the sun (`rays.glsl`). The
  water mirrors that image in the next frame, its ripples bending it less in the shallows. The rays start
  on the water because a second, unseen pass of the water writes its depth after everything see-through.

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
- [x] 7. Ray tracing trial on a branch; kept on 2026-12-23 and merged, off until chosen.

What the trial found: ray queries do not work in Godot 4.8 (instances need a hit table, and the shader
compiler rejects them), so a ray tracing pipeline is used. The pictures differ little from the
screen-space reflections: far reflections under a bridge are smoother, elsewhere the two are hard to tell
apart. Three faults appeared on merging and are fixed: a ragged waterline, arrows cut in half by the
water's depth, and a stair-stepped far shore when traced at half resolution.

## What real data showed

Tried on 2026-12-23 with two of HEC-RAS 7.0.2's example projects, computed here, with their surveyed
terrain and USGS NAIP aerial photos: Muncie (White River, a 1D river with a 2D area of 5,391 cells) and
Bald Eagle Creek (a dam break, 87,039 cells, 865 output times, 27 × 17 km). Made-up data had shown none
of the faults, all now fixed:

- HEC-RAS's way of writing a projection was taken for a different projection.
- A HEC-RAS terrain `.vrt` of two rasters was read upside down in priority, so the coarse one covered
  the survey and much of the water did not show.
- The ground of much land had holes, so triangles ran over the water from hill to hill.
- A hook of land stood beyond the cut at the ends of the river.
- A large model seen whole was washed out by the haze.
- Baking the large run took 6.6 GB of memory (now 2.2 GB).

Speed on an RTX 3080 at 2560×1440, High: Muncie 167 frames per second (150 with ray tracing), Bald
Eagle 225 (198), opened in under 4 s. Low quality at 1080p takes 1.3 ms per frame on Bald Eagle and
2.0 ms on Muncie, above the 1.5 ms aimed at.

The 139 plans of the author's HEC-RAS validation set bake and match their reference values: levels
within 0.04 mm, flows exactly.

HEC's example projects for 1D flow (the 1D Steady, 1D Unsteady and Applications Guide folders) were
computed here too. All 111 computed plans bake, 35 of them steady plans with several profiles, and
match HEC-RAS: levels within 0.04 mm, flows within 1 part in 10 million. They showed these faults,
all now fixed:

- 29 plans did not bake: wide floodplains and detailed sections needed more columns or vertices
  than the limits.
- The NaN roughness HEC-RAS writes for a missing overbank made 11 packages unreadable or carried
  NaN into their meshes.
- Gates and culverts of every structure after the first were lost.
- A weir profile running on to a placeholder station was drawn as a wall across the model.
- Culvert crossings were not drawn.

Not fixed:

- Where the mesh is near 2 million vertices a package takes 15 s to open, about 7 s of it making
  the collision shapes for clicking and walking, and the window does not respond meanwhile.
- At junctions of three of the projects some edges of the junction patch do not meet the reach
  meshes (2 to 66 edges); the viewer says so.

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
- The checks pass on GitHub's Linux machines, which have no graphics card; the app itself has not been
  tried on Linux or macOS.
- Plan comparison was checked on real pairs of plans of small models (up to 6,000 cells): changes
  match HEC-RAS within 0.01 mm.
- Real terrain and aerial photos have been tried on the two example rivers above only.
- Without ray tracing, water reflections show only what is in the picture: a bank outside it, or hidden
  behind something, is mirrored as sky.
- In low views, ripples break the edge between a reflected bank or wall and the sky into specks.
- In the data views, water shallower than 3 cm fades into the ground.
- Ray tracing has run on one card only (RTX 3080).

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
- [x] Push and see the GitHub workflow pass.
- [x] A real pair of plans to compare.
- [x] A real steady plan with several profiles.
- [x] A large 2D or coupled model with surveyed terrain, including frame rate.

Still to do from the plan for the picture and the speed:
- [ ] Measure the speed on a laptop with integrated graphics.
- [ ] Bring Low quality to 1.5 ms per frame on every model (2.0 ms on Muncie).

Found on HEC's examples:
- [ ] Open a 1D river near 2 million vertices without the window freezing.
- [ ] Close the gaps at the edges of junction patches.

Housekeeping:
- [x] Fix the older lines that fail `mypy --strict`.
