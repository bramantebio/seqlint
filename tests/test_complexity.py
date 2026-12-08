# test_complexity.py

import math
import random

import pytest

from seqlint.complexity import (
    _analyze_windows,
    analyze_complexity,
    calculate_entropy,
    calculate_kmer_linguistic_complexity,
    calculate_lempel_ziv_complexity,
    calculate_linguistic_complexity,
    calculate_z_complexity,
)
from seqlint.config import ComplexityConfig
from seqlint.datamodel import ComplexityResults


def test_calculate_linguistic_complexity_valid():
    seq = "ATCGATCG"
    result = calculate_linguistic_complexity(seq)
    assert 0 <= result <= 1


def test_calculate_linguistic_complexity_empty():
    with pytest.raises(ValueError):
        calculate_linguistic_complexity("")


def test_calculate_kmer_linguistic_complexity_valid():
    seq = "ATCGATCG"
    result = calculate_kmer_linguistic_complexity(seq, k=2)
    assert 0 <= result <= 1


def test_calculate_kmer_linguistic_complexity_invalid_k():
    seq = "ATCG"
    with pytest.raises(ValueError):
        calculate_kmer_linguistic_complexity(seq, k=10)


def test_calculate_entropy_valid():
    seq = "ATCGATCG"
    result = calculate_entropy(seq)
    assert result >= 0


def test_calculate_entropy_invalid_chars():
    with pytest.raises(ValueError):
        calculate_entropy("XYZ")


def test_calculate_lempel_ziv_complexity_valid():
    seq = "ATCGATCGATCG"
    result = calculate_lempel_ziv_complexity(seq)
    assert result >= 0


def test_calculate_lempel_ziv_complexity_invalid_chars():
    with pytest.raises(ValueError):
        calculate_lempel_ziv_complexity("ABCDEF")


def test_calculate_z_complexity_valid():
    seq = "ATCGATCG"
    result = calculate_z_complexity(seq)
    assert result > 0


def test_calculate_z_complexity_homopolymers_vs_diverse():
    # Homopolymer ("AAAAAAAAAA", 2 LZ77 factors) and near-homopolymer ("ATTTTTTTTT", 3 factors)
    # should both score low and be invariant to the rare base's position.
    homo = "AAAAAAAAAA"
    near_homo_prefix = "ATTTTTTTTT"
    near_homo_suffix = "TTTTTTTTTA"
    norm_10 = 10 / math.log2(10)

    z_homo = calculate_z_complexity(homo)
    z_prefix = calculate_z_complexity(near_homo_prefix)
    z_suffix = calculate_z_complexity(near_homo_suffix)

    assert math.isclose(z_homo, 2 / norm_10, rel_tol=1e-12)
    assert math.isclose(z_prefix, 3 / norm_10, rel_tol=1e-12)
    assert math.isclose(z_suffix, 3 / norm_10, rel_tol=1e-12)
    assert z_homo < z_prefix == z_suffix

    # On longer sequences, random diverse DNA scores dramatically higher than homopolymers
    rng = random.Random(42)
    diverse = "".join(rng.choices("ACGT", k=100))
    z_long_homo = calculate_z_complexity("A" * 100)
    z_long_near = calculate_z_complexity("A" + "T" * 99)
    z_diverse = calculate_z_complexity(diverse)
    assert z_long_homo < 0.2
    assert z_long_near < 0.25
    assert z_diverse > 1.5
    assert z_diverse > 5 * z_long_near


def test_calculate_z_complexity_empty():
    with pytest.raises(ValueError):
        calculate_z_complexity("")


def test_analyze_complexity_valid():
    seq = "ATCGATCG" * 10
    config = ComplexityConfig(kmer_size=3)
    results = analyze_complexity(seq, config)
    assert isinstance(results, ComplexityResults)


def test_complexity_validation_and_edge_cases():
    # Non-string sequence raises TypeError
    with pytest.raises(TypeError, match="Sequence must be a string"):
        calculate_entropy(12345)  # type: ignore[arg-type]

    # Non-int / bool k raises TypeError; k < 1 raises ValueError
    with pytest.raises(TypeError, match="k must be an integer"):
        calculate_kmer_linguistic_complexity("ATCG", k=True)
    with pytest.raises(TypeError, match="k must be an integer"):
        calculate_kmer_linguistic_complexity("ATCG", k=2.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="k must be between 1"):
        calculate_kmer_linguistic_complexity("ATCG", k=0)

    # Single-base edge cases for LZ and Z complexity
    assert calculate_lempel_ziv_complexity("A") == 0.0
    assert calculate_z_complexity("A") == 0.0

    # Default config=None
    seq = "ATCG" * 10
    res_default = analyze_complexity(seq)
    assert res_default.windowed_shannon_entropy is not None
    assert res_default.windowed_shannon_entropy.items[0].location.start == 0

    # 1-based indexing
    res_one = analyze_complexity(seq, ComplexityConfig(window_size=10, use_one_based_indexing=True))
    assert res_one.windowed_shannon_entropy is not None
    assert res_one.windowed_shannon_entropy.items[0].location.start == 1
    assert res_one.windowed_shannon_entropy.items[0].location.end == 10

    # Window smaller than kmer_size yields 0.0 rolling k-mer complexity
    res_small_win = analyze_complexity("ATCGATCG", ComplexityConfig(window_size=3, kmer_size=5))
    assert res_small_win.windowed_kmer_complexity is not None
    assert res_small_win.windowed_kmer_complexity.values == [0.0] * 6

    # Sequence shorter than window_size raises ValueError
    with pytest.raises(ValueError, match="shorter than window size"):
        analyze_complexity("ATCG", ComplexityConfig(window_size=20))

    # _analyze_windows skips window sizes larger than sequence length and computes only used metrics
    win_map = _analyze_windows("ATCG", [2, 10], ComplexityConfig(kmer_size=2))
    assert set(win_map[2].keys()) == {"kmer_linguistic", "shannon", "z"}
    assert len(win_map[2]["shannon"]) == 3
    assert win_map[10]["shannon"] == []
