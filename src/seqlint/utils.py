"""Utility functions for sequence validation, windowing, and alphabet conversion."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import python_codon_tables as pct

from seqlint.datatypes import Location

_COMPLEMENT_TABLE = bytes.maketrans(b"ATCGNatcgn", b"TAGCNtagcn")


def get_window_positions(
    sequence_length: int,
    window: int,
    step: int | None = None,
) -> list[Location]:
    """Generate 0-based half-open ``Location`` windows across a sequence of length ``sequence_length``."""
    if sequence_length < 1:
        raise ValueError(f"Sequence length must be >= 1 (got {sequence_length})")
    if window < 1:
        raise ValueError(f"Window size must be >= 1 (got {window})")
    if window > sequence_length:
        raise ValueError(f"Window size {window} cannot be larger than sequence length {sequence_length}")

    if step is None:
        step = window
    if step < 1:
        raise ValueError(f"Step size must be >= 1 (got {step})")

    n_windows = (sequence_length - window) // step + 1
    if n_windows < 1:
        return []

    return [Location(start=i * step, end=i * step + window) for i in range(n_windows)]


def merge_overlapping_windows(windows: list[Location]) -> list[Location]:
    """Merge overlapping or directly adjacent 0-based half-open ``Location`` intervals."""
    if not windows:
        return []
    sorted_windows = sorted(windows, key=lambda x: (x.start, x.end))
    merged: list[Location] = []
    current_start, current_end = sorted_windows[0].start, sorted_windows[0].end
    for window in sorted_windows[1:]:
        if window.start <= current_end:
            current_end = max(current_end, window.end)
        else:
            merged.append(Location(start=current_start, end=current_end))
            current_start, current_end = window.start, window.end
    merged.append(Location(start=current_start, end=current_end))
    return merged


def validate_dna_sequence(seq: str) -> None:
    """Validate that ``seq`` contains only uppercase DNA bases ``A, T, C, G, N``."""
    if not seq:
        return
    invalid_chars = set(seq.upper()) - set("ATCGN")
    if invalid_chars:
        raise ValueError(f"Invalid characters found in sequence: {sorted(invalid_chars)}")
    if any(c.islower() for c in seq):
        raise ValueError("Lowercase characters are not allowed in sequence")


def reverse_complement(seq: str) -> str:
    """Return the reverse complement of a DNA sequence (supports uppercase and lowercase A/T/C/G/N)."""
    return seq.encode("ascii").translate(_COMPLEMENT_TABLE)[::-1].decode("ascii")


def _str_to_uint8_array(seq: str) -> npt.NDArray[np.uint8]:
    arr: npt.NDArray[np.uint8] = np.frombuffer(seq.encode("ascii"), dtype=np.uint8).copy()
    return arr


def is_rna_sequence(sequence: str) -> bool:
    """Return True if ``sequence`` appears to be RNA (contains ``U`` and no ``T``)."""
    upper_seq = sequence.upper()
    return "U" in upper_seq and "T" not in upper_seq


def convert_rna_to_dna(rna_sequence: str) -> str:
    """Convert an RNA sequence to uppercase DNA by replacing ``U`` with ``T``."""
    return rna_sequence.upper().replace("U", "T")


def convert_dna_to_rna(dna_sequence: str) -> str:
    """Convert a DNA sequence to uppercase RNA by replacing ``T`` with ``U``."""
    return dna_sequence.upper().replace("T", "U")


def list_available_codon_tables() -> list[str]:
    """Return all codon table identifiers bundled in ``python-codon-tables``."""
    return list(pct.available_codon_tables_names)
