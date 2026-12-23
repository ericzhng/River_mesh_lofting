"""Water level of a second plan at the sections and output times of the base plan."""

from __future__ import annotations

import numpy as np

from .model import Area, Model


def other_stage(base: Model, other: Model, chainage: np.ndarray) -> np.ndarray:
    """The second plan's water surface on the base plan's grid.

    Sections are matched by river, reach and river station. A base section without a match takes the change
    interpolated along its reach from matched ones. Outputs are matched by elapsed time, profiles by name.

    Args:
        base: Plan being shown; notes are appended to it.
        other: Plan it is compared with.
        chainage: (n_sections,) position of every base section along its reach [m].

    Returns:
        (n_times, n_sections) water surface [m], NaN where the second plan has nothing to compare.

    Raises:
        ValueError: If one plan is steady and the other unsteady, or no cross-section matches.
    """
    if bool(base.results.profiles) != bool(other.results.profiles):
        raise ValueError("Cannot compare a steady plan with an unsteady one.")
    return _on_sections(base, other, _rows(base, other), base.results.stage, chainage)


def other_peak(base: Model, other: Model, chainage: np.ndarray) -> np.ndarray:
    """The second plan's highest water surface at the base plan's sections.

    Args:
        base: Plan being shown; notes are appended to it.
        other: Plan it is compared with.
        chainage: (n_sections,) position of every base section along its reach [m].

    Returns:
        (n_sections,) water surface [m], NaN where the second plan has nothing to compare.

    Raises:
        ValueError: If no cross-section matches.
    """
    ours = base.results.peak_stage[None]
    return np.asarray(_on_sections(base, other, other.results.peak_stage[None], ours, chainage)[0])


def _on_sections(base: Model, other: Model, theirs: np.ndarray, ours: np.ndarray, chainage: np.ndarray) -> np.ndarray:
    """Rows of the second plan's stages, on the base plan's sections beside the base plan's rows ``ours``."""

    def note(text: str) -> None:
        if text not in base.notes:
            base.notes.append(text)

    column = {section.key: i for i, section in enumerate(other.sections)}
    matched = np.array([section.key in column for section in base.sections])
    if not matched.any():
        raise ValueError(f"{other.name} has no cross-section in common with {base.name}.")
    theirs_stage = np.full(ours.shape, np.nan)
    theirs_stage[:, matched] = theirs[:, [column[s.key] for s in base.sections if s.key in column]]

    change = theirs_stage - ours
    for reach in base.reaches:
        members = np.array(reach.sections)
        known, unknown = members[matched[members]], members[~matched[members]]
        if not len(unknown):
            continue
        if not len(known):
            note(f"Reach {reach.name} is not in {other.name}.")
            continue
        order = known[np.argsort(chainage[known])]
        for t in range(len(change)):
            change[t, unknown] = np.interp(chainage[unknown], chainage[order], change[t, order])
        note(
            f"Reach {reach.name}: {len(unknown)} cross-sections are not in {other.name}; their change is interpolated."
        )
    return np.asarray(ours + change)


def other_cells(base: Model, other: Model) -> np.ndarray:
    """The second plan's water surface in the base plan's 2D cells.

    Areas are matched by name and must have the same cells.

    Args:
        base: Plan being shown; notes are appended to it.
        other: Plan it is compared with.

    Returns:
        (n_times, n_cells) water surface [m] over all areas, NaN where there is nothing to compare.
    """
    columns = []
    for area, match in _matching_areas(base, other):
        stage = np.full(area.stage.shape, np.nan)
        if match is None:
            base.notes.append(f"2D flow area {area.name} has no identical mesh in {other.name}; not compared.")
        else:
            times = base.results.time_s
            inside = (times >= other.results.time_s[0] - 1.0) & (times <= other.results.time_s[-1] + 1.0)
            for i in range(stage.shape[1]):
                stage[inside, i] = np.interp(times[inside], other.results.time_s, match.stage[:, i])
        columns.append(stage)
    return np.concatenate(columns, axis=1)


def other_cell_peak(base: Model, other: Model) -> np.ndarray:
    """The second plan's highest water surface in the base plan's 2D cells, matched as by :func:`other_cells`.

    Args:
        base: Plan being shown.
        other: Plan it is compared with.

    Returns:
        (n_cells,) water surface [m] over all areas, NaN where there is nothing to compare.
    """
    return np.concatenate(
        [
            np.full(len(area.centres), np.nan) if match is None else match.peak_stage
            for area, match in _matching_areas(base, other)
        ]
    )


def _matching_areas(base: Model, other: Model) -> list[tuple[Area, Area | None]]:
    """Every area of the base plan with the second plan's area of the same name and cells, if there is one."""
    theirs = {area.name: area for area in other.areas}
    pairs: list[tuple[Area, Area | None]] = []
    for area in base.areas:
        match = theirs.get(area.name)
        same = match is not None and match.centres.shape == area.centres.shape
        pairs.append((area, match if same and match and np.allclose(match.centres, area.centres) else None))
    return pairs


def _rows(base: Model, other: Model) -> np.ndarray:
    """The second plan's stages, one row per base output."""
    ours, theirs = base.results, other.results
    rows = np.full((len(ours.time_s), theirs.stage.shape[1]), np.nan)
    if ours.profiles:
        by_name = [p in theirs.profiles for p in ours.profiles]
        if not all(by_name):
            base.notes.append("Profiles without a match by name are compared by their order.")
        for row, (name, found) in enumerate(zip(ours.profiles, by_name, strict=True)):
            source = theirs.profiles.index(name) if found else row
            if source < len(theirs.stage):
                rows[row] = theirs.stage[source]
        return rows
    if ours.start != theirs.start:
        base.notes.append(f"{other.name} starts at {theirs.start}; plans are compared by elapsed time.")
    inside = (ours.time_s >= theirs.time_s[0] - 1.0) & (ours.time_s <= theirs.time_s[-1] + 1.0)
    for i in range(rows.shape[1]):
        rows[inside, i] = np.interp(ours.time_s[inside], theirs.time_s, theirs.stage[:, i])
    if not inside.all():
        base.notes.append(f"{other.name} is shorter; there is no comparison after it ends.")
    return rows
