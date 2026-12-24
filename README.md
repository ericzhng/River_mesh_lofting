# River Viewer

A 3D view of a HEC-RAS model (1D river network, 2D flow areas, or both) at true dimensions, with water level, depth and speed driven by the computed results. Fly over it, move freely, or walk along the channel.

```
model.p01.hdf  ──►  riverbake (Python)  ──►  model.river  ──►  River Viewer (Godot)
HEC-RAS results     refine and check        meshes + results   view, play back, inspect
```

| Folder | Contents |
|---|---|
| `baker/` | `riverbake`: reads a plan HDF file, builds the fine mesh between cross-sections and over 2D cells, writes a `.river` package |
| `viewer/` | Godot 4.8 project of the viewer |
| `demo/confluence/` | Script that writes and computes the demo river in HEC-RAS 7.0.2 |
| `docs/PLAN.md` | Design, limits and open work |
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
| `--ds`, `--dn` | Mesh spacing along and across a 1D river [m]; chosen from the channel width by default, and widened where a large river would not fit |
| `--interp pchip` | Smoother bed between sections; default is linear, like HEC-RAS |
| `--compare` | A second computed plan of the same river, for before-and-after studies: adds a "water level change" colour mode (its level minus this plan's) and its level in the section panel. A plan of the same project is labelled with its short ID |
| `--terrain` | Terrain raster (`.tif` or `.vrt`, such as the one HEC-RAS uses) for the ground beside the channel and inside 2D cells, in the project's coordinates and units. A HEC-RAS terrain `.vrt` of several rasters is read in HEC-RAS's order of priority, taken from the `.hdf` beside it. The viewer notes a terrain that differs from the ground the 2D mesh was made on |
| `--apron` | Width of the ground drawn beyond the sections [m]; `0` for none |
| `--image` | Aerial photo to lay over the land: a north-up GeoTIFF or VRT (or an image with a world file) with 8-bit colour, in the project's coordinates. Stored with up to 8,192 pixels a side |

## View it

Run `RiverViewer.exe` (see [Build the app](#build-the-app)) and open a `.river` file with the file dialog, by dropping it on the window, or by dropping it on the `.exe`. A package is read in the background, with a progress bar. While playback is paused and nothing moves, nothing is drawn, which spares a laptop's battery. From source:

```powershell
godot --path viewer -- path\to\model.river
```

Buttons along the top open a package and hold the view, colour, layer and setting menus; "Keys" (`H`) shows the keys below. What the converter could not read or show is listed when a package opens, and again with "Notes". The controls grow with the screen's scaling and size.

| Input | Action |
|---|---|
| `1` `2` `3` `4` | Bird, fly, walk, map (straight down, north up, without perspective, with an exact scale bar) |
| Left drag | Rotate: orbit in bird view, look around in flight and walking. In the map view: pan |
| Right drag, middle drag or Shift + left drag | Pan |
| Wheel | Zoom toward the cursor. In flight or walking, while a button is held: speed |
| Left click on a cross-section | Profile, water level, flow, velocity, hydrographs |
| Left click on a 2D cell | Water level, depth, velocity and direction, hydrographs |
| `W` `A` `S` `D`, `Q` `E`, Shift | Move, down and up, faster |
| `F` | Long profile of the river through the open cross-section's reach: bed, water, highest water and structures. Click it to go there |
| Click the overview map | Jump there. The arrow marks the middle of a bird view, or where you stand |
| Space, `,` `.` | Play or pause, hydrograph speed |
| `[` `]` | Speed of ripples and tracers |
| `M` | Water: clear, natural, silty, muddy |
| `P` | Maximum flood: the highest water of the run everywhere. Play or the time slider returns to the run |
| `C` | Colour: realistic, depth, velocity, water surface, and water level change when baked with `--compare` |
| `X` `T` `G` | Cross-sections and cell outlines; flow as streaks, arrows or not at all; ground |
| `-` `=` | Vertical exaggeration (1 = true scale) |
| `V` `I` | Save this view; save a picture |
| `L` | Quality: low, medium, high |
| `;` `'` | Turn the sun; with Shift, lower and higher |
| `R`, `O`, `H` | Reset view, open, key help |
| Esc | Close the cross-section or cell panel; otherwise ask to close the app |

The viewer picks a quality level from the graphics card: low for integrated graphics (lower 3D resolution, no corner shading, water that mirrors the sky alone), high for cards with ray tracing, medium otherwise. At medium and high the water also mirrors the banks and structures that are in the picture; in low views ripples break the edge between those reflections and the sky into specks. The level, the water, the sun and the choice of ray tracing are remembered. In the colour modes the light has no effect on the water: it shows exactly the colours of the legend.

"Ray-traced reflections" in the Settings menu (or `--rays 1`) traces the mirrored view against the bed, ground and structures themselves, so that the water also shows what is outside the picture or hidden in it. It needs a graphics card that can trace rays through Vulkan (NVIDIA RTX, AMD RX 6000 or newer, Intel Arc) and uses functions Godot still marks experimental; elsewhere the menu item is greyed out. It is off until chosen, costs under 0.5 ms a frame on an RTX 3080 at 2560 × 1440, and in most views the difference is small.

Depth, velocity and water level are shown in up to ten bands with round edges, light to dark, in the units of the HEC-RAS project; level change runs from blue (lower) to red (higher). Depth, velocity and level colours can be told apart in grey print and by colour-blind people; level change needs colour. `--limit` fixes the top of the scale, so that two models can be compared.

The maximum view (`P`) shows depth, water level and, with `--compare`, the change of the maxima. It uses the maximum HEC-RAS stores for every cross-section and cell, which includes peaks between output times. Packages baked before this have no maxima; bake them again.

The clock shows the date and time of the simulation and the hours since its start. The hydrograph plays fast (the HUD shows the factor) while ripples and tracers move at true speed. Tracers are drawn as short streaks along the flow, longer where the water is faster. For figures, `T` shows arrows instead: they stand at fixed places, point with the flow, grow with its speed and thin out as you zoom out.

### Saved views, pictures and videos

"Views" keeps the camera, time, colours, layers, water and sun under a name, in `<package>.views.json` beside the package, and goes back to them.

"Picture…" saves a PNG of the size you choose, up to 7680 × 4320 (3840 wide at low quality), whatever the size of the screen. It carries the title, date and time, the legend of a data view, a north arrow and, in the map view, a scale bar; all of these can be left off.

"Video…" records a flight through the saved views in their order: it rests at each, then turns and zooms to the next while the flood runs from the one's time to the other's. With fewer than two saved views the whole run plays from one viewpoint. Frames are drawn one at a time, so the video is smooth at any size and quality level; Esc stops and keeps what was recorded. MP4 needs [ffmpeg](https://ffmpeg.org) on the PATH; without it the video is AVI, at most 4 GB.

The same from the command line, after `--`: `--figure out.png` or `--tour out.mp4`, with `--size <width>x<height>` (default 1920x1080), `--title <text>`, `--seconds <from one view to the next>` and `--hud 0` for the bare picture; the app closes when it is done. In the map view it prints the metres per pixel.

```powershell
RiverViewer.exe -- model.river --mode map --color 1 --figure depth.png --size 3840x2160
RiverViewer.exe -- model.river --tour flight.mp4
```

### Options

For scripted pictures and timing, after `--`: `--shot out.png`, `--time <seconds>`, `--look x,z,distance,heading,pitch`, `--cam x,y,z,heading,pitch`, `--mode bird|fly|walk|map`, `--view <name of a saved view>`, `--color 0..4`, `--limit <top of the colour scale>`, `--maximum`, `--long-profile`, `--probe <section>`, `--cell <number>`, `--overlay`, `--exaggeration <n>`, `--ground 0`, `--tracers 0|arrows`, `--hud 0`, `--quality low|medium|high`, `--sun <heading>,<height>` [deg], `--water clear|natural|silty|muddy`, `--size <width>x<height>` (default 1920x1080), and `--bench <frames>`, which prints frames per second, graphics time per frame, load time and memory.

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

For an aerial photo, paint a made-up one over that terrain and add `--image`:

```powershell
baker\.venv\Scripts\python demo\confluence\make_photo.py demo\confluence\model\terrain.tif -o demo\confluence\model\photo.tif
baker\.venv\Scripts\riverbake bake demo\confluence\model\confluence.p01.hdf --terrain demo\confluence\model\terrain.tif --image demo\confluence\model\photo.tif -o dist\confluence_photo.river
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
.venv\Scripts\ruff check .
.venv\Scripts\ruff format --check .
.venv\Scripts\mypy src tests
```

The tests use trimmed HEC-RAS results in `baker/tests/data/`. Some run the viewer headless; set `GODOT` to the Godot console executable if it is not at `C:\Software\Godot\editor\`. `test_render.py` also opens a window for a few seconds to catch shader errors; it needs a graphics card and is skipped on CI.

`.venv\Scripts\python tests\shots.py -o out\shots` takes pictures of fixed views and measures speed, load time and memory, to compare before and after a change; `--large` adds a made-up 2D model with 100,000 cells. `tests/make_fixtures.py` rebuilds the fixtures. GitHub runs the same checks on every push and pull request ([.github/workflows/tests.yml](.github/workflows/tests.yml)).

## What is exact and what is estimated

| Shown | Source |
|---|---|
| Cross-section shape, widths, elevations | Survey points from HEC-RAS, matched within 1 mm; sections marked `*` were interpolated by HEC-RAS and are labelled |
| Water level and flow at sections | HEC-RAS results |
| Bed and water between sections | Interpolated |
| Maximum flood | HEC-RAS's stored maximum water surface of each section and cell; between them it is drawn like any other moment, although neighbours may peak at different times. Plans without stored maxima use their output times, and the viewer says so |
| Speed across a section | Estimated from depth and Manning's n, scaled to carry the HEC-RAS flow. On the compound test section it differs from the HEC-RAS flow distribution by 0.06 m/s on average and 0.15 m/s at most |
| Junction surface | Estimated: HEC-RAS 1D has no geometry there (tinted when cross-sections are shown) |
| Bridges, inline structures, culverts, gates | Sizes, levels and gate openings from HEC-RAS, drawn between the ends of the cross-section. A culvert crossing is a solid embankment up to its road, with the barrels through it. Arch culverts are drawn as half ellipses on upright sides, radial gates as a curved leaf that lifts straight |
| 2D water level and depth | HEC-RAS cell results: it decides which cells are wet. Between cells the level is interpolated from the wet neighbours. Stored as 16-bit numbers, within 1 mm over a range of 100 m |
| 2D velocity | One vector per cell, fitted to the HEC-RAS velocities normal to its faces |
| Ground inside 2D cells | The terrain raster if one is given (`--terrain`), so the shoreline is as detailed as the raster (read at up to 4,096 points a side); otherwise flat between the cell corners and a centre estimated from them and the cell's lowest point |
| Ground beyond the sections | The terrain raster if one is given, eased into the bank heights next to the channel and thinned where it is flat. It has at most 300,000 points: within a few centimetres on small models, within 0.7 m at 99 % of places on a 27 km valley. It is only the picture of the land; which places are wet comes from the finer ground above. Without a terrain it is decoration only |
| The cut ends of the land | The land ends straight along the first and last cross-section of the river, short of other channels. The face of water there shows the level and bed at that section; the sides and base below are decoration |
| Aerial photo (`--image`) | Placed by its own map coordinates. Hidden where water stands at the lowest level of the run, because a photo shows water there; not shown on steep faces or in the data colour modes |
| Water colour and reflections | Decoration: the darker colour of deeper water follows the computed depth, but how clear the water is (`M`) is your choice, not a sediment result |
| Foam | Estimated, for the look only: where the Froude number passes about 0.75, and below weirs and gates, longer the more the computed water level drops across them. Below an embankment with only culverts it starts at the barrel outlets |
| Grass, mud, gravel, rock and concrete | Decoration, chosen by slope and Manning's n: not a record of what covers the ground ([texture sources](viewer/textures/SOURCES.md)) |

## Limits

- `--compare` needs the same 2D mesh in both plans.
- Without `--terrain`, a channel only a cell or two wide looks coarser than HEC-RAS computes it.
- A steady plan plays its profiles one at a time, without blending between them.
- Lateral structures, storage-area connections, structures inside 2D areas and multiple openings are not drawn.
- A 1D river near the limit of 2 million mesh vertices takes about 15 s to open, and the window does not respond for much of that.
- At some junctions a few edges of the junction surface do not quite meet the reaches; the viewer says so.
- In the data views, water shallower than 3 cm fades into the ground, so a thin sheet on a floodplain shows between its band's colour and grey.
- Ray-traced reflections have been run on one graphics card, an RTX 3080.
- Tested with HEC-RAS 7.0.2 results.
- At most 16,384 cross-sections and 16,384 time steps (longer runs are thinned; large 2D meshes are thinned sooner). A 2D area is limited to 2 million mesh vertices, about a million cells; speed and memory have been checked up to 100,000 cells. Baking a real run of 87,000 cells and 865 output times takes about a minute and 2.2 GB of memory; only every second time is kept.
- If map coordinates do not agree with section widths or reach lengths, reaches are drawn straight from their lengths and the viewer says so.
