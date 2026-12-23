"""Write the demo confluence as a HEC-RAS 7.0.2 project and compute it.

A meandering main river (about 3 km, channel 30-45 m) with floodplains, joined by a tributary
(about 1 km, 12-18 m). The tributary peaks four hours before the main river.

Run with a Python that has numpy and pywin32, with HEC-RAS closed:

    python make_demo.py            # write model/ and compute it
    python make_demo.py --no-run   # write the input files only
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROG_ID = "RAS702.HECRASController"
NAME = "confluence"
HERE = Path(__file__).resolve().parent
MODEL = HERE / "model"

VALLEY_LENGTH = 2800.0  # [m] west to east
JUNCTION_X = 1400.0
ORIGIN = np.array([1000.0, 2000.0])  # offset of the map coordinates [m]
MAIN_SLOPE = 0.0008
TRIB_SLOPE = 0.002
BED_AT_JUNCTION = 10.0
N_CHANNEL, N_PLAIN = 0.032, 0.060
OUTPUT_MINUTES = 10
HOURS = 24


@dataclass
class Line:
    """A centerline as a dense polyline, ordered downstream."""

    xy: np.ndarray

    def __post_init__(self) -> None:
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(self.xy, axis=0), axis=1))]

    def at(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])])

    def tangent(self, s: float, half: float = 10.0) -> np.ndarray:
        s = float(np.clip(s, half, self.s[-1] - half))
        d = self.at(s + half) - self.at(s - half)
        return d / np.linalg.norm(d)

    def curvature(self, s: float, half: float = 40.0) -> float:
        """Positive where the river turns left [1/m]."""
        a, b = self.tangent(s - half), self.tangent(s + half)
        return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b)) / (2.0 * half)


@dataclass
class Section:
    """One surveyed cross-section."""

    rs: float
    s: float
    cut: np.ndarray  # (2, 2) left end, right end
    station: np.ndarray
    elevation: np.ndarray
    banks: tuple[float, float]


@dataclass
class Reach:
    """A reach with its sections from upstream."""

    river: str
    name: str
    line: Line
    sections: list[Section]


def centerlines() -> tuple[Line, float, Line]:
    """Main river, the arc length of the junction on it, and the tributary."""
    x = np.linspace(0.0, VALLEY_LENGTH, 1401)
    y = -80.0 * np.sin(2.0 * np.pi * (x - JUNCTION_X) / 900.0)
    main = Line(np.column_stack([x, y]))
    s_junction = float(np.interp(JUNCTION_X, x, main.s))

    # The tributary leaves the junction backwards and to the right of the main river (looking downstream).
    heading = np.arctan2(*main.tangent(s_junction)[::-1])
    back = heading - np.radians(120.0)
    direction = np.array([np.cos(back), np.sin(back)])
    side = np.array([-direction[1], direction[0]])
    u = np.linspace(0.0, 1000.0, 501)
    ramp = np.clip(u / 250.0, 0.0, 1.0) ** 2
    wiggle = 40.0 * np.sin(2.0 * np.pi * u / 450.0) * ramp
    upstream = main.at(s_junction) + u[:, None] * direction + wiggle[:, None] * side
    return main, s_junction, Line(upstream[::-1])


def cross_section(
    line: Line, s: float, bed: float, width: float, depth: float, plain: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, tuple[float, float], float]:
    """Stations, elevations, bank stations and the station of the centerline."""
    top = bed + depth  # floodplain level follows the smooth valley slope
    pool = 0.3 * np.sin(2.0 * np.pi * s / (7.0 * width))
    deepest = depth + pool
    # The deepest point moves toward the outside of a bend.
    offset = float(np.clip(line.curvature(s) * 90.0, -0.22, 0.22))
    thalweg = 0.5 + offset

    edge = 12.0
    left_plain = plain * (1.0 + 0.25 * np.sin(s / 170.0 + 1.0))
    right_plain = plain * (1.0 + 0.25 * np.sin(s / 210.0 + 4.0))
    left_bank = edge + left_plain
    right_bank = left_bank + width

    tau = np.unique(np.r_[0.04, 0.1, 0.2, 0.32, 0.5 * thalweg, thalweg, 0.5 * (1 + thalweg), 0.68, 0.8, 0.9, 0.96])
    tau = tau[(tau > 0.02) & (tau < 0.98)]
    reach = np.where(tau < thalweg, thalweg, 1.0 - thalweg)
    shape = 1.0 - np.abs((tau - thalweg) / reach) ** 2.4
    channel = top - deepest * shape + rng.normal(0.0, 0.05, len(tau))

    def noise(n: int) -> np.ndarray:
        return rng.normal(0.0, 0.07, n)

    left_s = edge + left_plain * np.array([0.0, 0.33, 0.66])
    right_s = right_bank + right_plain * np.array([0.34, 0.67, 1.0])
    left_z = top + np.array([0.35, 0.2, 0.1]) + noise(3)
    right_z = top + np.array([0.1, 0.2, 0.35]) + noise(3)
    end = right_bank + right_plain + edge
    station = np.r_[0.0, left_s, left_bank, left_bank + tau * width, right_bank, right_s, end]
    elevation = np.r_[top + 3.0, left_z, top, channel, top, right_z, top + 3.0]
    station, keep = np.unique(np.round(station, 2), return_index=True)
    elevation = np.round(elevation[keep], 2)
    banks = (float(np.round(left_bank, 2)), float(np.round(right_bank, 2)))
    return station, elevation, banks, 0.5 * (left_bank + right_bank)


def make_reach(
    river: str,
    name: str,
    line: Line,
    positions: np.ndarray,
    bed,
    width,
    depth: float,
    plain: float,
    rng: np.random.Generator,
) -> Reach:
    """Sections at arc lengths ``positions``; ``bed`` and ``width`` are functions of arc length."""
    sections = []
    for s in positions:
        station, elevation, banks, centre = cross_section(line, s, bed(s), width(s), depth, plain, rng)
        t = line.tangent(s)
        right = np.array([t[1], -t[0]])
        origin = line.at(s)
        cut = np.array([origin + (station[0] - centre) * right, origin + (station[-1] - centre) * right])
        rs = round(float(positions[-1] - s)) + 10
        sections.append(Section(rs, float(s), cut, station, elevation, banks))
    return Reach(river, name, line, sections)


def build() -> tuple[list[Reach], float]:
    """Reaches (main upstream, tributary, main downstream) and the arc length of the junction on the main river."""
    rng = np.random.default_rng(7)
    main, s_j, trib = centerlines()

    def main_bed(s: float) -> float:
        return BED_AT_JUNCTION + MAIN_SLOPE * (s_j - s)

    def trib_bed(s: float) -> float:
        return BED_AT_JUNCTION + 0.1 + TRIB_SLOPE * (trib.s[-1] - s)

    def main_width(s: float) -> float:
        return 37.0 + 6.0 * np.sin(s / 260.0) + (2.0 if s > s_j else -1.0)

    def trib_width(s: float) -> float:
        return 15.0 + 2.8 * np.sin(s / 120.0)

    def spaced(a: float, b: float, step: float) -> np.ndarray:
        return np.linspace(a, b, int(round((b - a) / step)) + 1)

    upper = make_reach("Main", "Upper", main, spaced(0.0, s_j - 60.0, 75.0), main_bed, main_width, 2.5, 45.0, rng)
    tributary = make_reach(
        "Creek", "Tributary", trib, spaced(0.0, trib.s[-1] - 150.0, 50.0), trib_bed, trib_width, 1.8, 16.0, rng
    )
    lower = make_reach(
        "Main", "Lower", main, spaced(s_j + 60.0, main.s[-1], 75.0), main_bed, main_width, 2.5, 45.0, rng
    )
    return [upper, tributary, lower], s_j


def crosses(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two segments intersect."""

    def side(p: np.ndarray, q: np.ndarray, r: np.ndarray) -> float:
        return float(np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])))

    return side(a[0], a[1], b[0]) != side(a[0], a[1], b[1]) and side(b[0], b[1], a[0]) != side(b[0], b[1], a[1])


def check(reaches: list[Reach]) -> None:
    """Cut lines must not cross each other."""
    every = [(r.name, s.rs, s.cut) for r in reaches for s in r.sections]
    bad = [(a[:2], b[:2]) for a, b in itertools.combinations(every, 2) if crosses(a[2], b[2])]
    if bad:
        raise SystemExit(f"Cut lines cross: {bad[:5]}")


def key(reach: Reach, rs: float | None = None) -> str:
    text = f"{reach.river:<16},{reach.name:<16}"
    return text if rs is None else f"{text},{rs:<8g}"


def fixed(values: list[float] | np.ndarray, per_line: int = 10) -> str:
    """HEC-RAS 8-character columns."""
    cells = [f"{round(float(v), 2):>8g}" for v in values]
    if any(len(c) > 8 for c in cells):
        raise ValueError("A value does not fit an 8-character field.")
    return "\n".join("".join(cells[i : i + per_line]) for i in range(0, len(cells), per_line))


def coordinates(points: np.ndarray) -> str:
    """HEC-RAS 16-character coordinate columns, two points per line."""
    cells = [f"{v:16.2f}" for v in (points + ORIGIN).ravel()]
    return "\n".join("".join(cells[i : i + 4]) for i in range(0, len(cells), 4))


def geometry(reaches: list[Reach], s_junction: float) -> str:
    upper, trib, lower = reaches
    point = upper.line.at(s_junction) + ORIGIN
    xy = f"{point[0]:.2f},{point[1]:.2f}"
    below = lower.sections[0].s - s_junction  # junction to the first section downstream
    upper_to_lower = s_junction - upper.sections[-1].s + below
    trib_to_lower = trib.line.s[-1] - trib.sections[-1].s + below
    out = [
        f"Geom Title={NAME}",
        "Program Version=7.02",
        "",
        "Junct Name=J1",
        "Junct Desc=, 0 , 0 ,0 ,0",
        f"Junct X Y & Text X Y={xy},{xy}",
        f"Up River,Reach={key(upper)}",
        f"Up River,Reach={key(trib)}",
        f"Dn River,Reach={key(lower)}",
        f"Junc L&A={upper_to_lower:.1f},0",
        f"Junc L&A={trib_to_lower:.1f},0",
        "",
    ]
    for reach in reaches:
        # The drawn centerline runs on to the junction.
        start = s_junction if reach is lower else 0.0
        stop = s_junction if reach is upper else reach.line.s[-1]
        along = np.linspace(start, stop, int((stop - start) / 20.0) + 2)
        line = np.array([reach.line.at(v) for v in along])
        out += [
            f"River Reach={key(reach)}",
            f"Reach XY= {len(line)} ",
            coordinates(line),
            "Rch Text X Y=0,0",
            "Reverse River Text= 0 ",
            "",
        ]
        for i, xs in enumerate(reach.sections):
            dist = 0.0 if i == len(reach.sections) - 1 else reach.sections[i + 1].s - xs.s
            pairs = np.column_stack([xs.station, xs.elevation]).ravel()
            left, right = xs.banks
            mann = [0.0, N_PLAIN, 0, left, N_CHANNEL, 0, right, N_PLAIN, 0]
            out += [
                f"Type RM Length L Ch R = 1 ,{xs.rs:<8g},{dist:.1f},{dist:.1f},{dist:.1f}",
                "XS GIS Cut Line=2",
                coordinates(xs.cut),
                f"#Sta/Elev= {len(xs.station)} ",
                fixed(pairs),
                "#Mann= 3 , 0 , 0 ",
                fixed(mann, 9),
                f"Bank Sta={left:g},{right:g}",
                "XS Rating Curve= 0 ,0",
                f"XS HTab Starting El and Incr={xs.elevation.min():g},0.05, 200 ",
                "Exp/Cntr=0.3,0.1",
                "",
            ]
    return "\n".join(out) + "\n"


def hydrograph(base: float, peak: float, at_hour: float, spread: float) -> np.ndarray:
    hours = np.arange(HOURS * 60 // OUTPUT_MINUTES + 1) * OUTPUT_MINUTES / 60.0
    return base + (peak - base) * np.exp(-(((hours - at_hour) / spread) ** 2))


def unsteady(reaches: list[Reach]) -> str:
    upper, trib, lower = reaches
    main_flow = hydrograph(25.0, 200.0, 10.0, 2.8)
    trib_flow = hydrograph(5.0, 60.0, 6.0, 1.6)
    out = [f"Flow Title={NAME}", "Program Version=7.02", "Use Restart= 0 "]
    for reach, q in ((upper, main_flow[0]), (trib, trib_flow[0]), (lower, main_flow[0] + trib_flow[0])):
        out.append(f"Initial Flow Loc={key(reach, reach.sections[0].rs)},{q:.2f}")

    def location(reach: Reach, rs: float) -> str:
        pad = ",        ,                ,                ,                ," + " " * 32 + "," + " " * 64
        return f"Boundary Location={key(reach, rs)}{pad},,"

    for reach, series in ((upper, main_flow), (trib, trib_flow)):
        out += [
            location(reach, reach.sections[0].rs),
            f"Interval={OUTPUT_MINUTES}MIN",
            f"Flow Hydrograph= {len(series)} ",
            fixed(series),
            "DSS Path=",
            "Use DSS=False",
        ]
    out += [location(lower, lower.sections[-1].rs), f"Friction Slope={MAIN_SLOPE:g}"]
    return "\n".join(out) + "\n"


def plan() -> str:
    lines = [
        f"Plan Title={NAME}",
        "Program Version=7.02",
        f"Short Identifier={NAME}",
        "Geom File=g01",
        "Flow File=u01",
        "Subcritical Flow",
        "Friction Slope Method= 1 ",
        "Simulation Date=01JUN2026,0000,02JUN2026,0000",
        "Computation Interval=10SEC",
        f"Output Interval={OUTPUT_MINUTES}MIN",
        f"Instantaneous Interval={OUTPUT_MINUTES}MIN",
        f"Mapping Interval={OUTPUT_MINUTES}MIN",
        "UNET Theta= 1 ",
        "UNET Theta Warmup= 1 ",
        "UNET ZTol= 0.001 ",
        "UNET MxIter= 40 ",
        "UNET Froude Reduction=False",
        "UNET 1D Methodology=Finite Difference",
        "Run HTab=-1 ",
        "Run UNet=-1 ",
        "Run Sediment= 0 ",
        "Run PostProcess=-1 ",
        "Run WQNet= 0 ",
        "Run RASMapper= 0 ",
    ]
    return "\n".join(lines) + "\n"


def write(reaches: list[Reach], s_junction: float) -> Path:
    MODEL.mkdir(exist_ok=True)
    prj = [
        f"Proj Title={NAME}",
        "Current Plan=p01",
        "Default Exp/Contr=0.3,0.1",
        "SI Units",
        "Geom File=g01",
        "Unsteady File=u01",
        "Plan File=p01",
    ]
    files = {
        "prj": "\n".join(prj) + "\n",
        "g01": geometry(reaches, s_junction),
        "u01": unsteady(reaches),
        "p01": plan(),
    }
    for extension, text in files.items():
        (MODEL / f"{NAME}.{extension}").write_text(text, newline="\r\n")
    return MODEL / f"{NAME}.prj"


def ras_processes(only_automation: bool) -> set[int]:
    """Ids of running Ras.exe processes; automation instances carry ``-Embedding``."""
    where = "| Where-Object CommandLine -like '*-Embedding*' " if only_automation else ""
    query = f"Get-CimInstance Win32_Process -Filter \"Name='Ras.exe'\" {where}| ForEach-Object ProcessId"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", query], capture_output=True, text=True, check=True)
    return {int(pid) for pid in out.stdout.split()}


def compute_here(prj: str) -> None:
    """Drive one computation through the controller; QuitRas() can block forever, so just exit."""
    import pythoncom
    import win32com.client

    controller = win32com.client.Dispatch(PROG_ID)
    controller.Project_Open(prj)
    controller.Compute_HideComputationWindow()
    controller.Compute_CurrentPlan(None, None, False)
    while not controller.Compute_Complete():
        pythoncom.PumpWaitingMessages()
        time.sleep(0.2)
    sys.stdout.flush()
    os._exit(0)


def compute(prj: Path, timeout: float) -> None:
    """Compute in a child process and end only the HEC-RAS instance it started."""
    if ras_processes(only_automation=False):
        raise SystemExit("HEC-RAS is running. Close it and run again.")
    prj.with_suffix(".p01.hdf").unlink(missing_ok=True)
    try:
        subprocess.run([sys.executable, __file__, "--compute", str(prj)], timeout=timeout, check=True)
    finally:
        for pid in ras_processes(only_automation=True):
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, check=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-run", action="store_true", help="only write the input files")
    parser.add_argument("--timeout", type=float, default=300.0, help="computation time limit [s]")
    parser.add_argument("--compute", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.compute:
        compute_here(str(args.compute))
    reaches, s_junction = build()
    check(reaches)
    prj = write(reaches, s_junction)
    for reach in reaches:
        length = reach.sections[-1].s - reach.sections[0].s
        print(f"{reach.river} {reach.name}: {len(reach.sections)} sections over {length:.0f} m")
    if not args.no_run:
        compute(prj, args.timeout)
        print(f"results: {prj.with_suffix('.p01.hdf')}")


if __name__ == "__main__":
    main()
