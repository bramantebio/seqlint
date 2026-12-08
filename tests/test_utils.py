# test_utils.py

import numpy as np
import pytest

from seqlint.datatypes import Location
from seqlint.utils import (
    _str_to_uint8_array,
    convert_dna_to_rna,
    convert_rna_to_dna,
    get_window_positions,
    is_rna_sequence,
    list_available_codon_tables,
    merge_overlapping_windows,
    reverse_complement,
    validate_dna_sequence,
)


def test_get_window_positions_valid():
    positions = get_window_positions(sequence_length=10, window=5, step=2)
    assert len(positions) == 3
    assert positions[0].start == 0
    assert positions[0].end == 5
    assert positions[1].start == 2
    assert positions[1].end == 7
    assert positions[2].start == 4
    assert positions[2].end == 9


def test_get_window_positions_step_none():
    positions = get_window_positions(sequence_length=10, window=5)
    assert len(positions) == 2
    assert positions[0].start == 0
    assert positions[0].end == 5
    assert positions[1].start == 5
    assert positions[1].end == 10


def test_get_window_positions_invalid():
    with pytest.raises(ValueError):
        get_window_positions(10, window=0)


def test_merge_overlapping_windows():
    windows = [Location(start=0, end=5), Location(start=5, end=10), Location(start=10, end=15)]
    merged = merge_overlapping_windows(windows)
    assert len(merged) == 1
    assert merged[0].start == 0
    assert merged[0].end == 15

    windows_overlap = [Location(start=0, end=5), Location(start=3, end=8), Location(start=8, end=10)]
    merged_overlap = merge_overlapping_windows(windows_overlap)
    assert len(merged_overlap) == 1
    assert merged_overlap[0].start == 0
    assert merged_overlap[0].end == 10

    windows_no_overlap = [Location(start=0, end=5), Location(start=7, end=10), Location(start=12, end=15)]
    merged_no_overlap = merge_overlapping_windows(windows_no_overlap)
    assert len(merged_no_overlap) == 3
    assert merged_no_overlap[0].start == 0
    assert merged_no_overlap[0].end == 5
    assert merged_no_overlap[1].start == 7
    assert merged_no_overlap[1].end == 10
    assert merged_no_overlap[2].start == 12
    assert merged_no_overlap[2].end == 15


def test_validate_dna_sequence_valid():
    validate_dna_sequence("ATCGN")


def test_validate_dna_sequence_lowercase():
    with pytest.raises(ValueError):
        validate_dna_sequence("atcg")


def test_validate_dna_sequence_invalid_chars():
    with pytest.raises(ValueError):
        validate_dna_sequence("ABCXYZ")


def test_reverse_complement():
    seq = "ATCGN"
    rc = reverse_complement(seq)
    assert rc == "NCGAT"


def test__str_to_uint8_array():
    arr = _str_to_uint8_array("ATCG")
    assert isinstance(arr, np.ndarray)
    assert arr.tolist() == [65, 84, 67, 71]


def test_utils_edge_cases():
    with pytest.raises(ValueError, match="Sequence length must be >= 1"):
        get_window_positions(sequence_length=0, window=5)
    with pytest.raises(ValueError, match="Window size 10 cannot be larger than sequence length 5"):
        get_window_positions(sequence_length=5, window=10)
    with pytest.raises(ValueError, match="Step size must be >= 1"):
        get_window_positions(sequence_length=10, window=5, step=0)

    assert merge_overlapping_windows([]) == []
    validate_dna_sequence("")  # Empty sequence is accepted

    assert reverse_complement("atcgn") == "ncgat"
    assert is_rna_sequence("AUGC") is True
    assert is_rna_sequence("ATGC") is False
    assert is_rna_sequence("AUGT") is False  # Mixed U and T is not pure RNA
    assert convert_rna_to_dna("augc") == "ATGC"
    assert convert_dna_to_rna("atgc") == "AUGC"

    tables = list_available_codon_tables()
    assert isinstance(tables, list)
    assert "e_coli_316407" in tables
    assert "h_sapiens_9606" in tables
