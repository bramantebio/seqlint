"""Module for DNA/RNA sequence GC content, skew, and base composition analysis."""

from __future__ import annotations

from typing import overload

import numpy as np

from seqlint.config import GCContentConfig
from seqlint.datamodel import GCContentResults
from seqlint.datatypes import Location, WindowedData, WindowedValue
from seqlint.utils import get_window_positions

_DNA_BASES: tuple[str, ...] = ("A", "C", "G", "T")
_RNA_BASES: tuple[str, ...] = ("A", "C", "G", "U")
_MIXED_BASES: tuple[str, ...] = ("A", "C", "G", "T", "U")


def _bases_for_sequence(sequence: str) -> tuple[str, ...]:
    """Select the appropriate base alphabet for a DNA, RNA, or mixed sequence."""
    has_u = "U" in sequence
    if not has_u:
        return _DNA_BASES
    if "T" not in sequence:
        return _RNA_BASES
    return _MIXED_BASES


def _calculate_skew(sequence: str, bases: tuple[str, str]) -> float:
    base1, base2 = bases
    count1 = sequence.count(base1)
    count2 = sequence.count(base2)
    total = count1 + count2
    return (count1 - count2) / total if total > 0 else 0.0


def _calculate_at_skew(sequence: str) -> float:
    """Calculate AT/AU skew ``(A - (T + U)) / (A + T + U)``."""
    count_a = sequence.count("A")
    count_tu = sequence.count("T") + sequence.count("U")
    total = count_a + count_tu
    return (count_a - count_tu) / total if total > 0 else 0.0


@overload
def gc_content(sequence: str, window: None = None, step: int | None = None) -> float: ...


@overload
def gc_content(sequence: str, window: int, step: int | None = None) -> WindowedData[float]: ...


def gc_content(
    sequence: str,
    window: int | None = None,
    step: int | None = None,
) -> float | WindowedData[float]:
    """Calculate overall or sliding-window GC content as a fraction in ``[0.0, 1.0]``."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    sequence = sequence.upper()

    if window is None:
        gc_count = sequence.count("G") + sequence.count("C")
        return gc_count / len(sequence)

    windows = get_window_positions(len(sequence), window=window, step=step)
    if not windows:
        return WindowedData[float](items=[])

    is_gc = np.fromiter((1 if base in "GC" else 0 for base in sequence), dtype=np.int64, count=len(sequence))
    prefix = np.concatenate(([0], np.cumsum(is_gc)))
    windowed_values = [
        WindowedValue(location=loc, value=float(prefix[loc.end] - prefix[loc.start]) / (loc.end - loc.start))
        for loc in windows
    ]
    return WindowedData[float](items=windowed_values)


@overload
def gc_skew(sequence: str, window: None = None, step: int | None = None) -> float: ...


@overload
def gc_skew(sequence: str, window: int, step: int | None = None) -> WindowedData[float]: ...


def gc_skew(
    sequence: str,
    window: int | None = None,
    step: int | None = None,
) -> float | WindowedData[float]:
    """Calculate overall or sliding-window GC skew ``(G - C) / (G + C)``."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    sequence = sequence.upper()

    if window is None:
        return _calculate_skew(sequence, ("G", "C"))

    windows = get_window_positions(len(sequence), window=window, step=step)
    if not windows:
        return WindowedData[float](items=[])

    windowed_values = [
        WindowedValue(location=loc, value=_calculate_skew(sequence[loc.start : loc.end], ("G", "C"))) for loc in windows
    ]
    return WindowedData[float](items=windowed_values)


@overload
def at_skew(sequence: str, window: None = None, step: int | None = None) -> float: ...


@overload
def at_skew(sequence: str, window: int, step: int | None = None) -> WindowedData[float]: ...


def at_skew(
    sequence: str,
    window: int | None = None,
    step: int | None = None,
) -> float | WindowedData[float]:
    """Calculate overall or sliding-window AT/AU skew ``(A - T/U) / (A + T/U)``."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    sequence = sequence.upper()

    if window is None:
        return _calculate_at_skew(sequence)

    windows = get_window_positions(len(sequence), window=window, step=step)
    if not windows:
        return WindowedData[float](items=[])

    windowed_values = [
        WindowedValue(location=loc, value=_calculate_at_skew(sequence[loc.start : loc.end])) for loc in windows
    ]
    return WindowedData[float](items=windowed_values)


@overload
def base_composition(sequence: str, window: None = None, step: int | None = None) -> dict[str, float]: ...


@overload
def base_composition(sequence: str, window: int, step: int | None = None) -> WindowedData[dict[str, float]]: ...


def base_composition(
    sequence: str,
    window: int | None = None,
    step: int | None = None,
) -> dict[str, float] | WindowedData[dict[str, float]]:
    """Calculate overall or sliding-window base fractions (A/C/G/T for DNA, A/C/G/U for RNA)."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    sequence = sequence.upper()
    bases = _bases_for_sequence(sequence)

    if window is None:
        length = len(sequence)
        return {base: sequence.count(base) / length for base in bases}

    windows = get_window_positions(len(sequence), window=window, step=step)
    if not windows:
        return WindowedData[dict[str, float]](items=[])

    windowed_values: list[WindowedValue[dict[str, float]]] = []
    for loc in windows:
        subseq = sequence[loc.start : loc.end]
        composition = {base: subseq.count(base) / window for base in bases}
        windowed_values.append(WindowedValue(location=loc, value=composition))

    return WindowedData[dict[str, float]](items=windowed_values)


def calculate_region_gc_contents(sequence: str, locations: list[Location]) -> list[tuple[Location, float]]:
    """Calculate GC fraction for each specified ``Location`` interval."""
    results: list[tuple[Location, float]] = []
    for location in locations:
        subseq = sequence[location.start : location.end].upper()
        if not subseq:
            results.append((location, 0.0))
            continue
        gc_count = subseq.count("G") + subseq.count("C")
        results.append((location, gc_count / len(subseq)))
    return results


def range_based_gc_swing(sequence: str, parent_window: int, subwindow: int) -> WindowedData[float]:
    """Calculate max-minus-min subwindow GC swing within non-overlapping parent windows."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    sequence = sequence.upper()
    parent_windows = get_window_positions(len(sequence), window=parent_window, step=parent_window)
    if not parent_windows:
        return WindowedData[float](items=[])

    windowed_values: list[WindowedValue[float]] = []
    for parent_loc in parent_windows:
        p_seq = sequence[parent_loc.start : parent_loc.end]
        sub_positions = get_window_positions(len(p_seq), window=subwindow, step=subwindow)
        if not sub_positions:
            windowed_values.append(WindowedValue(location=parent_loc, value=0.0))
            continue

        is_gc = np.fromiter((1 if base in "GC" else 0 for base in p_seq), dtype=np.int64, count=len(p_seq))
        sub_gc_values = [float(np.mean(is_gc[sub_loc.start : sub_loc.end])) for sub_loc in sub_positions]
        swing_value = max(sub_gc_values) - min(sub_gc_values)
        windowed_values.append(WindowedValue(location=parent_loc, value=swing_value))

    return WindowedData[float](items=windowed_values)


def analyze_gc_content(sequence: str, config: GCContentConfig | None = None) -> GCContentResults:
    """Analyze overall and sliding-window GC content, skews, base composition, and GC swing."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    if config is None:
        config = GCContentConfig()

    results = GCContentResults(
        overall_gc=gc_content(sequence),
        gc_skew=gc_skew(sequence),
        at_skew=at_skew(sequence),
        base_composition=base_composition(sequence),
    )

    if not config.window_size:
        return results.to_one_based() if config.use_one_based_indexing else results

    results.windowed_gc = gc_content(sequence, window=config.window_size, step=config.step_size)
    results.windowed_gc_skew = gc_skew(sequence, window=config.window_size, step=config.step_size)
    results.windowed_at_skew = at_skew(sequence, window=config.window_size, step=config.step_size)
    results.windowed_base_composition = base_composition(sequence, window=config.window_size, step=config.step_size)

    if config.subwindow_fraction:
        subwindow_size = max(1, int(config.window_size * config.subwindow_fraction))
        results.windowed_gc_swing = range_based_gc_swing(
            sequence, parent_window=config.window_size, subwindow=subwindow_size
        )

    return results.to_one_based() if config.use_one_based_indexing else results
