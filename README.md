# River Mesh 3D View

Real-time 3D visualization of 1D river flow, where **CUDA runs the hydraulics and OpenGL renders straight from the same GPU memory**. Results never round-trip through the CPU.

The project is built as a post-processor for 1D river-network results (HEC-RAS 1D is the first planned data source). A small built-in solver exists so the whole pipeline can be developed and tested without external data.

| Flood wave passing through a meandering reach | Dam-break bore |
|---|---|
| ![Flood wave](docs/images/flood-wave.png) | ![Dam break](docs/images/dam-break.png) |

## Features

- **GPU 1D shallow-water solver** (Saint-Venant): finite volume, Rusanov flux, bed slope, implicit Manning friction, CFL time step computed on the GPU.
- **Zero-copy pipeline**: the solver publishes per-station results into an OpenGL buffer through CUDA-GL interop; the water shader reads it with `texelFetch`.
- **Translucent water surface** that follows the solver's water surface elevation and wet width, on curved reaches and sloping beds, with depth-dependent transparency, Fresnel reflection, procedural waves and foam.
- **Lofted river geometry**: trapezoidal channel meshed from cross-sections, with proper bank normals and no kinks at bends.
- **Tracer particles** advected by the live flow field on the GPU.
- **Adjustable model time**: run the simulation at a chosen multiple of real time, pause, reset, switch scenarios.
- **Headless solver self-test** and a deterministic screenshot mode.

## Requirements

| | Tested with |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA, OpenGL 4.3+ (RTX 3080) |
| CUDA Toolkit | 13.0 |
| Compiler | Visual Studio 2022 (MSVC 19.44) |
| CMake | 3.24 or newer |
| Libraries | GLEW and GLFW from [vcpkg](https://github.com/microsoft/vcpkg); [GLM](https://github.com/g-truc/glm) in `vendor/glm` |

## Build

`vendor/` is not tracked by git, so fetch GLM first:

```bash
git clone --depth 1 https://github.com/g-truc/glm.git vendor/glm
```

Install the vcpkg dependencies, then configure and build with the provided preset (VS 2022 generator, vcpkg toolchain, CUDA toolkit; it reads `VCPKG_ROOT`):

```bash
vcpkg install glew glfw3 --triplet x64-windows
cmake --preset vcpkg
cmake --build build --config Release
```

Or without the preset:

```bash
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 ^
      -T "cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.0" ^
      -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```

If you installed a different CUDA version, edit the path in `-T cuda=...` (or in `CMakePresets.json`). If CMake complains that an existing `build/` was created for a different source directory or toolset, delete `build/` and configure again.

### Troubleshooting: "No CUDA toolset found"

The Visual Studio generator needs the CUDA *Visual Studio integration*, which the CUDA installer skips if Visual Studio was not installed at that time. The `-T cuda=<toolkit path>` option above points CMake at the integration files inside the toolkit (`extras/visual_studio_integration/MSBuildExtensions`), so no admin rights or reinstall are needed. Alternatively, build with Ninja from a developer prompt:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=%VCPKG_ROOT%/scripts/buildsystems/vcpkg.cmake
```

The executables are written to `build\Release\` (`river_mesh_lofting.exe` and `solver_selftest.exe`). The build copies `shaders/` next to them. Shaders are loaded relative to the working directory, so run from that folder:

```bat
cd build\Release
river_mesh_lofting.exe
```

## Run

```bash
river_mesh_lofting.exe
```

| Input | Action |
|---|---|
| `W` `A` `S` `D` / `Q` `E` | Move / down-up (hold `Shift` for 4x speed) |
| Right mouse button + drag | Look around |
| `Space` | Pause / resume |
| `,` / `.` | Halve / double the time scale |
| `1` / `2` / `3` | Scenario: flood wave / dam break / steady flow (restarts) |
| `R` | Restart the current scenario |
| `Esc` | Quit |

The window title shows the scenario, model time, time scale and frame rate.

### Scenarios

- **Flood wave**: steady base flow of 20 m³/s with a Gaussian discharge pulse (peak 150 m³/s at t = 60 s) entering at the upstream end.
- **Dam break**: a 3 m pool upstream of 0.8 m water, with a closed inlet.
- **Steady flow**: uniform flow at the base discharge, as a visual and numerical baseline.

### Deterministic screenshots

```bash
river_mesh_lofting.exe --shot out.ppm --frames 480 --scale 10 --scenario 1 --cam 0 22 -35 90 -15
```

Renders a fixed number of frames at a virtual 60 fps, writes a PPM image and exits. `--cam` is `x y z yawDeg pitchDeg`.

## How it works

```
RiverGeometry (stations, channel) ──► CUDA solver ──► Pack() ──► GL buffer: one float4 per station
                                                                  (water surface elevation, depth,
                                                                   velocity, top width)
                                         ┌────────────────────────────────┴───────────────┐
                                         ▼                                                ▼
                               particle kernel (CUDA)                      water vertex shader (texelFetch)
```

**Governing equations** (flow area `A`, discharge `Q`, trapezoid `A = h(b + m h)`):

```
A_t + Q_x = 0
Q_t + (Q²/A + g·I₁)_x = g·A·(S₀ − S_f),    S_f = n²·Q|Q| / (A²·R^(4/3))
```

One solver cell per cross-section. The inlet takes a prescribed discharge hydrograph; the outlet is transmissive. The time step is the CFL limit, clamped on the GPU to the time budget of the current frame, so no host synchronization happens between substeps.

**Data seam for real results.** The renderer and particles depend only on two things: `RiverGeometry` (station positions, channel shape) and the `StationRender` record (`x` = water surface elevation, `y` = depth, `z` = velocity, `w` = top width). Anything that can provide those, including a HEC-RAS 1D results reader, can replace the built-in solver without touching the rendering code.

**Layering rule.** `.cu` files never include OpenGL or GLM. CUDA-GL interop lives in plain C++ ([gl_interop.hpp](src/gl_interop.hpp)) and only raw device pointers cross into CUDA code.

## Project layout

```
src/
  river_geometry.*      Solver-agnostic geometry model + synthetic meandering river
  river_mesh.*          Bed/bank mesh and water-surface grid generation
  simulation.cu/.cuh    GPU 1D Saint-Venant solver
  particle_kernels.cu   Tracer particle kernels (CUDA)
  particle_system.*     Particle VBO + interop (C++)
  gl_interop.hpp        CUDA <-> OpenGL buffer wrapper
  gpu_types.hpp         Types shared by host and device code
  main.cpp              Window, camera, input, render loop
shaders/                GLSL: river bed, water, particles
tests/solver_selftest.cpp   Headless solver checks
docs/                   Images and design notes
```

## Tests

`solver_selftest` runs without a window and exits non-zero on failure:

```bash
cmake --build build --config Release --target solver_selftest
build\Release\solver_selftest.exe
```

It checks that steady uniform flow stays steady, that a flood wave propagates downstream with plausible celerity and stays within the banks, and that a dam break keeps depth positive and closes the mass balance (volume change equals integrated outlet discharge).

## Limitations

- 1D, single reach; no junctions or river networks yet.
- The built-in solver assumes one prismatic trapezoidal channel and is first-order accurate. It is a test source, not a replacement for HEC-RAS or MIKE.
- The water surface is flat across the river width (no superelevation or lateral variation).
- Distant water can look washed out at grazing angles.
- Windows and NVIDIA only (CUDA).

## Roadmap

1. HEC-RAS 1D importer: cross-section geometry and time-series results, played back through the same `StationRender` buffer.
2. Per-section channel shapes from real cross-section profiles, with wet/dry edge handling.
3. Playback UI: timeline scrubbing, variable selection, probes with hydrographs.
4. Water rendering: depth-based absorption and refraction using the scene depth, flow-map ripples aligned with the flow, shoreline foam. See [docs/advanced-shader-ideas.md](docs/advanced-shader-ideas.md).
5. River networks with junctions, then optionally 2D results.

## License

No license has been chosen yet.
