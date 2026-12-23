r"""Module: shots

Description: Pictures of fixed views with load time, graphics time and memory, to compare before and after a
change. It is a tool, not a test.

Needs Godot (set ``GODOT`` to its console executable) and a graphics card. Run from ``baker/``:

    python tests/shots.py -o out/shots [--truth E:/2026-water/HECRAS-1D2D] [--large] [--only weir bridge]

``--truth`` adds views of a 2D floodplain with a surveyed raster, which is not part of this repository.
``--large`` adds views of a made-up 2D model at the largest size the viewer is meant for: 100,000 cells,
289 output times and a terrain.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import zipfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from conftest import DATA
from test_package import GODOT, VIEWER

from riverbake import package
from riverbake.hecras import read_plan
from riverbake.model import Area, Model, Results

logger = logging.getLogger("shots")

ROOT = Path(__file__).resolve().parents[2]
FLOOD = "validation/hecras_truth/fv2d_semi_implicit/r10_meander_floodplain/model"
FIXTURES = {
    "demo": "demo_confluence",
    "weir": "u07_weir",
    "gate": "u08_sluice_gate",
    "bridge": "u12_bridge",
    "coupled": "c06_network",
    "island": "r11_island",
}
LARGE_CELLS = (400, 250)  # columns and rows of the made-up model's cells
LARGE_SIDE = 10.0  # [m]
LARGE_TIMES = 289  # a day every five minutes


class Baked:
    """What the views need to know about a written package."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with zipfile.ZipFile(path) as archive:
            self.manifest = json.loads(archive.read("manifest.json"))

    def array(self, name: str, columns: int, kind: str = "<f4") -> np.ndarray:
        """One array of the package as ``(rows, columns)``."""
        with zipfile.ZipFile(self.path) as archive:
            return np.frombuffer(archive.read(f"{name}.bin"), kind).reshape(-1, columns)

    def time_at(self, part: float) -> float:
        """Output time [s] a fraction of the way through the run."""
        times = self.manifest["time_s"]
        return float(times[int(part * (len(times) - 1))])

    def peak_time(self) -> float:
        """Output time [s] with the most water: highest levels at sections, else the most 2D depth."""
        times = self.manifest["time_s"]
        sections = self.manifest["n_sections"]
        # The 16-bit depths need no scaling to find their largest sum.
        wet = self.array("results_a", 4)[:, 0] if sections else self.array("cells_a", 4, "<u2")[:, 3]
        return float(times[int(np.argmax(wet.reshape(len(times), -1).sum(axis=1)))])

    def junction(self) -> np.ndarray:
        """Middle of the first junction patch (x, y, z)."""
        name = next(m["name"] for m in self.manifest["meshes"] if m["kind"] == "junction")
        return np.asarray(self.array(f"{name}/position", 3).mean(axis=0))

    def structure(self) -> tuple[np.ndarray, np.ndarray, float]:
        """Middle of the first structure, the downstream direction (x, z) there, and its top (y)."""
        found = self.manifest["structures"][0]
        points = self.array(f"{found['mesh']}/position", 3)
        centre = 0.5 * (points.min(axis=0) + points.max(axis=0))
        line = np.array(self.manifest["reaches"][found["reach_index"]]["centerline"])
        i = int(np.clip(np.argmin(np.linalg.norm(line - centre[[0, 2]], axis=1)), 1, len(line) - 2))
        along = line[i + 1] - line[i - 1]
        return centre, along / np.linalg.norm(along), float(points[:, 1].max())

    def bank(self, part: float) -> tuple[np.ndarray, np.ndarray]:
        """Point on the left bank a fraction of the way down the first reach, and the direction downstream."""
        members = self.manifest["reaches"][0]["sections"]
        i = int(part * (len(members) - 2))
        here, next_ = (self.manifest["sections"][members[k]] for k in (i, i + 1))
        at = int(np.argmin(np.abs(np.array(here["station"]) - here["left_bank"])))
        point = np.array(here["points"][at])
        along = np.array(next_["points"]).mean(axis=0) - np.array(here["points"]).mean(axis=0)
        return point, along[[0, 2]] / np.linalg.norm(along[[0, 2]])

    def area(self) -> tuple[np.ndarray, float]:
        """Middle (x, z) of the first 2D area and its longest side."""
        ring = np.array(self.manifest["areas"][0]["perimeter"])
        low, high = ring.min(axis=0), ring.max(axis=0)
        return 0.5 * (low + high), float((high - low).max())


def _heading(direction: np.ndarray) -> float:
    """Compass heading [deg] of a direction in viewer (x, z)."""
    return float(np.degrees(np.arctan2(direction[0], -direction[1])))


def _look(x: float, z: float, distance: float, heading: float, pitch: float) -> list[str]:
    return ["--look", f"{x:.1f},{z:.1f},{distance:.1f},{heading:.1f},{pitch:.1f}"]


def _cam(point: np.ndarray, heading: float, pitch: float) -> list[str]:
    return ["--cam", f"{point[0]:.1f},{point[1]:.1f},{point[2]:.1f},{heading:.1f},{pitch:.1f}"]


def _junction_view(distance: float, heading: float, pitch: float, *extra: str) -> Callable[[Baked], list[str]]:
    def view(baked: Baked) -> list[str]:
        at = baked.junction()
        return [*_look(at[0], at[2], distance, heading, pitch), *extra]

    return view


def _bank_view(baked: Baked) -> list[str]:
    point, along = baked.bank(0.6)
    return _cam(point + [0.0, 3.0, 0.0], _heading(along) + 8.0, -8.0)


def _structure_view(back: float, above: float, pitch: float) -> Callable[[Baked], list[str]]:
    """From inside the channel, upstream of the structure and above it."""

    def view(baked: Baked) -> list[str]:
        centre, along, top = baked.structure()
        side = np.array([-along[1], along[0]])
        place = centre[[0, 2]] - back * along + 2.0 * side
        return _cam(np.array([place[0], top + above, place[1]]), _heading(along) - 4.0, pitch)

    return view


def _area_view(scale: float, heading: float, pitch: float) -> Callable[[Baked], list[str]]:
    def view(baked: Baked) -> list[str]:
        middle, size = baked.area()
        return _look(middle[0], middle[1], scale * size, heading, pitch)

    return view


@dataclass
class View:
    """One picture: its name, the package it shows, the camera arguments and when in the run."""

    name: str
    package: str
    args: Callable[[Baked], list[str]]
    part: float | None = None  # fraction of the run; None picks the time with the most water


VIEWS = [
    View("demo_above", "demo", _junction_view(900.0, 0.0, -55.0)),
    View("demo_junction", "demo", _junction_view(170.0, 40.0, -30.0)),
    View("demo_bank", "demo", _bank_view),
    View("demo_depth", "demo", _junction_view(420.0, 0.0, -89.0, "--color", "1")),
    View("valley", "valley", _junction_view(1100.0, 25.0, -32.0)),
    View("weir", "weir", _structure_view(22.0, 4.0, -16.0), 0.1),
    View("gate", "gate", _structure_view(32.0, 2.0, -20.0), 0.1),
    View("bridge", "bridge", _structure_view(28.0, 2.5, -10.0), 0.1),
    View("coupled", "coupled", _area_view(0.9, 20.0, -35.0)),
    View("island", "island", _area_view(0.4, 0.0, -35.0)),
    View("flood", "flood", _area_view(0.35, 70.0, -20.0)),
    View("flood_depth", "flood", _area_view(0.9, 0.0, -89.0)),
    View("large", "large", _area_view(0.3, 70.0, -22.0)),
    View("large_above", "large", _area_view(0.75, 0.0, -89.0)),
]


def _valley(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ground of the made-up model [m]: a meandering channel 4 m deep in a plain that rises to the sides."""
    away = np.abs(y - 1250.0 - 300.0 * np.sin(x / 500.0))
    banks = 4.0 * np.clip((away - 40.0) / 60.0, 0.0, 1.0) + 0.004 * np.maximum(away - 100.0, 0.0)
    return np.asarray(30.0 - 0.002 * x + banks + 0.3 * np.sin(x / 37.0) * np.sin(y / 53.0))


def _large_model() -> Model:
    """A 2D area of square cells with a flood wave over its channel and plain."""
    columns, rows = LARGE_CELLS
    gx, gy = np.meshgrid(LARGE_SIDE * np.arange(columns + 1), LARGE_SIDE * np.arange(rows + 1))
    corners = np.column_stack([gx.ravel(), gy.ravel()])
    index = np.arange(len(corners)).reshape(rows + 1, columns + 1)
    cells = np.stack([index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]], axis=-1).reshape(-1, 4)
    centres = corners[cells].mean(axis=1)
    lowest = _valley(centres[:, 0], centres[:, 1]) - 0.2
    time = np.linspace(0.0, 86400.0, LARGE_TIMES)
    wave = 1.0 + 4.0 * np.exp(-(((time - 30000.0) / 15000.0) ** 2))
    stage = np.maximum(30.0 - 0.002 * centres[:, 0] + wave[:, None], lowest)
    velocity = np.zeros((*stage.shape, 2))
    velocity[..., 0] = 0.3 * (stage - lowest) ** (2.0 / 3.0)
    width, height = columns * LARGE_SIDE, rows * LARGE_SIDE
    area = Area(
        name="Large",
        perimeter=np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]]),
        facepoints=corners,
        facepoint_z=_valley(corners[:, 0], corners[:, 1]),
        cells=cells,
        centres=centres,
        min_z=lowest,
        manning_n=np.full(len(cells), 0.04),
        stage=stage,
        velocity=velocity,
    )
    none = np.zeros((LARGE_TIMES, 0))
    results = Results(time, "01JAN2000 00:00:00", none, none)
    return Model("large", "SI", "", [], [], [], [], results, areas=[area])


def _large_terrain(path: Path) -> Path:
    """The made-up ground as a 2 m raster with some room around the cells."""
    import rasterio

    x = -50.0 + 2.0 * (np.arange((LARGE_CELLS[0] * LARGE_SIDE + 100.0) // 2) + 0.5)
    top = LARGE_CELLS[1] * LARGE_SIDE + 50.0
    y = top - 2.0 * (np.arange((LARGE_CELLS[1] * LARGE_SIDE + 100.0) // 2) + 0.5)
    values = _valley(*np.meshgrid(x, y)).astype("float32")
    transform = rasterio.transform.from_origin(-50.0, top, 2.0, 2.0)
    with rasterio.open(path, "w", driver="GTiff", width=len(x), height=len(y), count=1, dtype="float32",
                       transform=transform) as data:  # fmt: skip
        data.write(values, 1)
    return path


def _bake(job: tuple[Path | None, Path | None, Path]) -> None:
    plan, terrain, out = job
    if plan is None:
        model = _large_model()
        terrain = _large_terrain(out.with_suffix(".tif"))
    else:
        model = read_plan(plan)
    package.write(model, package.build_scene(model, package.Options(terrain=terrain)), out)


def bake(out: Path, truth: Path | None, wanted: set[str]) -> dict[str, Path]:
    """Write the packages the wanted views need, side by side."""
    jobs: dict[str, tuple[Path | None, Path | None, Path]] = {}
    for name, fixture in FIXTURES.items():
        jobs[name] = (DATA / f"{fixture}.p01.hdf", None, out / f"{name}.river")
    demo = DATA / "demo_confluence.p01.hdf"
    jobs["valley"] = (demo, out / "terrain.tif", out / "valley.river")
    if truth is not None:
        model = truth / FLOOD
        jobs["flood"] = (model / "r10_meander_floodplain.p01.hdf", model / "Terrain/Terrain.dem.tif",
                         out / "flood.river")  # fmt: skip
    jobs["large"] = (None, None, out / "large.river")
    jobs = {name: job for name, job in jobs.items() if name in wanted}
    if "valley" in jobs:
        script = ROOT / "demo/confluence/make_terrain.py"
        subprocess.run([sys.executable, str(script), str(demo), "-o", str(out / "terrain.tif")], check=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(_bake, jobs.values()))
    return {name: job[2] for name, job in jobs.items()}


def take(view: View, baked: Baked, out: Path, viewer_args: list[str]) -> dict[str, object]:
    """Run the viewer once for one view.

    Returns:
        The measurements it printed, and any error lines.

    Raises:
        RuntimeError: If no picture or no measurement came out.
    """
    shot = out / f"{view.name}.png"
    shot.unlink(missing_ok=True)
    time = baked.peak_time() if view.part is None else baked.time_at(view.part)
    command = [str(GODOT), "--path", str(VIEWER), "--", str(baked.path), "--time", f"{time:.1f}",
               *view.args(baked), *viewer_args, "--shot", str(shot)]  # fmt: skip
    run = subprocess.run(command, capture_output=True, text=True, timeout=180, check=False)
    output = run.stdout + run.stderr
    bench = [line[6:] for line in run.stdout.splitlines() if line.startswith("BENCH ")]
    if not shot.is_file() or not bench:
        raise RuntimeError(f"{view.name}: no picture or measurement\n{output}")
    found: dict[str, object] = json.loads(bench[0])
    found["errors"] = [line for line in output.splitlines() if "ERROR" in line]
    return found


def main(argv: list[str] | None = None) -> int:
    """Bake, take every view and write ``report.json`` beside the pictures."""
    parser = argparse.ArgumentParser(description="Pictures and timings of fixed views.")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--truth", type=Path, help="HECRAS-1D2D checkout, read only, for the floodplain views")
    parser.add_argument("--large", action="store_true", help="add a made-up 2D model with 100,000 cells")
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--quality", default="high", choices=["low", "medium", "high"])
    parser.add_argument("--frames", type=int, default=240, help="frames timed per view")
    parser.add_argument("--only", nargs="+", help="names of the views to take")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if not GODOT.is_file():
        logger.error("error: Godot not found; set GODOT to its console executable")
        return 1
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    left_out = ({"flood"} if not args.truth else set()) | ({"large"} if not args.large else set())
    views = [v for v in VIEWS if (not args.only or v.name in args.only) and v.package not in left_out]
    paths = bake(out, args.truth, {v.package for v in views})
    report = {}
    logger.info("%-14s %7s %7s %7s %7s %9s %9s %6s %10s", "view", "fps", "gpu ms", "cpu ms", "load s", "video MB",
                "memory MB", "draws", "triangles")  # fmt: skip
    for view in views:
        options = ["--size", args.size, "--quality", args.quality, "--bench", str(args.frames)]
        m = take(view, Baked(paths[view.package]), out, options)
        report[view.name] = m
        keys = ("fps", "gpu_ms", "cpu_ms", "load_s", "video_mb", "memory_mb", "draw_calls", "primitives")
        logger.info("%-14s %7.0f %7.2f %7.2f %7.2f %9.0f %9.0f %6d %10d", view.name, *(m[key] for key in keys))
        for line in m["errors"]:  # type: ignore[attr-defined]
            logger.warning("  %s", line)
    (out / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    return 1 if any(m["errors"] for m in report.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
