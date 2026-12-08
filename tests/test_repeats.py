# test_repeats.py

import math

import pytest

from seqlint.config import RepeatConfig
from seqlint.datamodel import RepeatResults
from seqlint.datatypes import DirectRepeat, InvertedRepeat, Location, Palindrome
from seqlint.repeats import (
    _is_maximal_repeat,
    analyze_repeats,
    find_all_repeats,
    gather_unique_repeats_in_range,
)


def test_find_all_repeats_valid():
    seq = "ATCGATCGATCG"
    direct, inverted, palindromes = find_all_repeats(seq, min_length=2)

    assert all(isinstance(r, DirectRepeat) for r in direct)
    direct_by_seq = {r.repeat_sequence: r.locations for r in direct}
    assert direct_by_seq["ATCG"] == [Location(start=0, end=4), Location(start=4, end=8), Location(start=8, end=12)]
    assert direct_by_seq["GATCG"] == [Location(start=3, end=8), Location(start=7, end=12)]

    assert len(inverted) > 0
    assert all(isinstance(r, InvertedRepeat) for r in inverted)

    assert all(isinstance(p, Palindrome) for p in palindromes)
    assert {p.palindrome_sequence for p in palindromes} == {"ATCGATCGAT", "CGATCGATCG"}


def test_find_all_repeats_invalid():
    with pytest.raises(ValueError):
        find_all_repeats("ABCXYZ", min_length=2)


def test_analyze_repeats_valid():
    seq = "ATCGATCG"
    config = RepeatConfig(min_repeat_length=2, find_maximal=False)
    result = analyze_repeats(seq, config)
    assert isinstance(result, RepeatResults)
    assert result.direct_repeats is not None
    assert result.inverted_repeats is not None
    assert result.palindromes is not None
    assert result.tandem_repeats is not None
    assert result.terminal_repeats is not None


def test_analyze_repeats_maximal():
    seq = "ATATATATATAT"
    config = RepeatConfig(min_repeat_length=2, find_maximal=True)
    result = analyze_repeats(seq, config)
    assert isinstance(result, RepeatResults)
    assert result.direct_repeats is not None
    assert result.inverted_repeats is not None
    assert result.palindromes is not None
    assert result.tandem_repeats is not None
    assert result.terminal_repeats is not None
    # With maximal=True, we should find fewer repeats
    config_non_maximal = RepeatConfig(min_repeat_length=2, find_maximal=False)
    result_non_maximal = analyze_repeats(seq, config_non_maximal)
    assert len(result.direct_repeats) <= len(result_non_maximal.direct_repeats)


def test_repeats_edge_cases_and_default_config():
    assert _is_maximal_repeat("ATCGATCG", "ATCG", []) is False
    assert find_all_repeats("") == ([], [], [])
    assert find_all_repeats("ATCGATCG", min_length=0) == ([], [], [])

    # Default config=None
    seq = "ACGTACGTAAAACGTACGT"
    res = analyze_repeats(seq)
    assert isinstance(res, RepeatResults)
    assert res.direct_repeats is not None
    assert len(res.direct_repeats) >= 1

    # 1-based indexing shifts start by +1 and preserves end
    res_one = analyze_repeats(seq, RepeatConfig(min_repeat_length=6, use_one_based_indexing=True))
    assert res_one.direct_repeats is not None
    assert res_one.direct_repeats[0].locations[0].start == res.direct_repeats[0].locations[0].start + 1
    assert res_one.direct_repeats[0].locations[0].end == res.direct_repeats[0].locations[0].end


def test_gather_unique_repeats_in_range():
    direct = [
        DirectRepeat(length=4, repeat_sequence="ACGT", locations=[Location(start=0, end=4), Location(start=8, end=12)]),
        DirectRepeat(
            length=8, repeat_sequence="ACGTACGT", locations=[Location(start=0, end=8), Location(start=8, end=16)]
        ),
    ]
    inverted = [
        InvertedRepeat(
            length=4,
            repeat_sequence="AAGG",
            location_pairs=[(Location(start=4, end=8), Location(start=12, end=16))],
        )
    ]
    palindromes = [
        Palindrome(length=4, palindrome_sequence="ACGT", location=Location(start=0, end=4)),  # overlaps direct loc
        Palindrome(length=6, palindrome_sequence="GAATTC", location=Location(start=2, end=8)),
    ]

    ratio, raw_count, locs = gather_unique_repeats_in_range(
        direct_repeats=direct,
        inverted_repeats=inverted,
        palindromes=palindromes,
        min_len=4,
        max_len=6,
        seq_len=16,
    )
    # Unique locations with length in [4, 6]: (0,4), (2,8), (4,8), (8,12), (12,16)
    expected_locs = [
        Location(start=0, end=4),
        Location(start=2, end=8),
        Location(start=4, end=8),
        Location(start=8, end=12),
        Location(start=12, end=16),
    ]
    assert locs == expected_locs
    assert raw_count == 5
    possible = (16 - 4 + 1) + (16 - 5 + 1) + (16 - 6 + 1)
    assert math.isclose(ratio, 5 / possible, abs_tol=1e-12)

    # When min_len > seq_len, possible_count is 0 -> ratio is 0.0
    zero_ratio, zero_count, zero_locs = gather_unique_repeats_in_range(
        direct_repeats=direct,
        inverted_repeats=inverted,
        palindromes=palindromes,
        min_len=20,
        max_len=25,
        seq_len=16,
    )
    assert zero_ratio == 0.0
    assert zero_count == 0
    assert zero_locs == []
