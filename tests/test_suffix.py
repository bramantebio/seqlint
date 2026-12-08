"""Tests for pure-Python/NumPy suffix array, Kasai LCP array, and LZ76 factor count."""

import numpy as np

from seqlint._suffix import build_lcp_array, build_suffix_array, lempel_ziv_factor_count, lz77_factor_count


def test_suffix_and_lcp_empty_and_single_char():
    empty_sa = build_suffix_array("")
    assert empty_sa.dtype == np.int32
    assert empty_sa.tolist() == []

    empty_lcp = build_lcp_array("", empty_sa)
    assert empty_lcp.dtype == np.int32
    assert empty_lcp.tolist() == []

    single_sa = build_suffix_array("A")
    assert single_sa.tolist() == [0]
    assert build_lcp_array("A", single_sa).tolist() == [0]


def test_suffix_and_lcp_known_sequence():
    seq = "BANANA"
    sa = build_suffix_array(seq)
    # Sorted suffixes: A(5), ANA(3), ANANA(1), BANANA(0), NA(4), NANA(2)
    assert sa.tolist() == [5, 3, 1, 0, 4, 2]
    lcp = build_lcp_array(seq, sa)
    assert lcp.tolist() == [1, 3, 0, 0, 2, 0]


def test_lempel_ziv_factor_count_edge_cases():
    assert lempel_ziv_factor_count("") == 0
    assert lempel_ziv_factor_count("A") == 1
    # "AAAA": factors are "A", "AAA" -> 2
    assert lempel_ziv_factor_count("AAAA") == 2
    # "ACGT": all distinct -> 4
    assert lempel_ziv_factor_count("ACGT") == 4


def test_lz77_factor_count():
    assert lz77_factor_count("") == 0
    assert lz77_factor_count("A") == 1
    # "AAAAAAAAAA": "A" + overlapping copy "AAAAAAAAA" -> 2 factors
    assert lz77_factor_count("AAAAAAAAAA") == 2
    # "ATTTTTTTTT" and "TTTTTTTTTA": 3 factors regardless of rare-base position
    assert lz77_factor_count("ATTTTTTTTT") == 3
    assert lz77_factor_count("TTTTTTTTTA") == 3
    # "ACGT": all distinct -> 4 factors
    assert lz77_factor_count("ACGT") == 4
    # Distinct from LZ76 when a match is not extended by an extra trailing symbol:
    # "ATCGATCGTT": LZ77 -> A|T|C|G|ATCG|T|T (7), LZ76 -> A|T|C|G|ATCGT|T (6)
    assert lz77_factor_count("ATCGATCGTT") == 7
    assert lempel_ziv_factor_count("ATCGATCGTT") == 6
