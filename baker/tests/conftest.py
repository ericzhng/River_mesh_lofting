"""Shared fixtures: models and scenes built from the trimmed HEC-RAS results."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import pytest

from riverbake import package
from riverbake.hecras import read_plan
from riverbake.model import Model

DATA = Path(__file__).parent / "data"
CASES = [
    "u06_junction",
    "c06_network",
    "u07_weir",
    "ex1_us",
    "demo_confluence",
    "s06_steady",
    "u08_sluice_gate",
    "u11_culvert",
    "u12_bridge",
]


@cache
def load(name: str) -> tuple[Model, package.Scene]:
    """Model and scene of a fixture, built once per test process."""
    model = read_plan(DATA / f"{name}.p01.hdf")
    return model, package.build_scene(model, package.Options())


@pytest.fixture(params=CASES)
def case(request: pytest.FixtureRequest) -> tuple[Model, package.Scene]:
    """Every fixture in turn."""
    return load(request.param)
