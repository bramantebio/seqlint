"""Module for calculating DNA sequence complexity metrics (pure Python + NumPy)."""

from __future__ import annotations

import math

import numpy as np

from seqlint._suffix import build_lcp_array, build_suffix_array, lempel_ziv_factor_count, lz77_factor_count
from seqlint.config import ComplexityConfig
from seqlint.datamodel import ComplexityResults
from seqlint.datatypes import Location, WindowedData, WindowedValue

_VALID_BASES = frozenset("ATCG")
_DNA_ALPHABET_SIZE = 4


def _validate_and_prepare_sequence(sequence: str) -> str:
    """Convert sequence to uppercase and ensure it contains only A, T, C, G."""
    if not isinstance(sequence, str):
        raise TypeError("Sequence must be a string")
    if not sequence:
        raise ValueError("Sequence cannot be empty")

    sequence = sequence.upper()
    if not set(sequence).issubset(_VALID_BASES):
        raise ValueError("Sequence must contain only DNA bases (A, T, C, G)")
    return sequence


def calculate_linguistic_complexity(sequence: str) -> float:
    """Calculate exact Trifonov linguistic complexity of a DNA sequence.

    Defined as the ratio of observed distinct substrings (across all lengths
    ``1..n``) to the maximum possible number of distinct substrings over the
    4-letter DNA alphabet:

    .. math::
        LC(s) = \\frac{\\sum_{k=1}^{n} V_{\\text{obs}}(k)}{\\sum_{k=1}^{n} \\min(4^k, n - k + 1)}

    Uses suffix + LCP arrays to compute the exact numerator in O(n log^2 n) and
    arbitrary-precision integer arithmetic in the denominator to avoid overflow.
    """
    sequence = _validate_and_prepare_sequence(sequence)
    seq_length = len(sequence)
    sa = build_suffix_array(sequence)
    lcp = build_lcp_array(sequence, sa)

    total_substrings = (seq_length * (seq_length + 1)) // 2
    duplicate_substrings = int(np.sum(lcp, dtype=np.int64))
    observed_substrings = total_substrings - duplicate_substrings

    total_possible = 0
    alphabet_power = 1
    for k in range(1, seq_length + 1):
        max_at_k = seq_length - k + 1
        if alphabet_power < max_at_k:
            alphabet_power *= _DNA_ALPHABET_SIZE
        total_possible += min(alphabet_power, max_at_k)

    return observed_substrings / total_possible


def calculate_kmer_linguistic_complexity(sequence: str, k: int = 4) -> float:
    """Calculate the k-mer linguistic complexity (fraction of possible unique k-mers observed)."""
    sequence = _validate_and_prepare_sequence(sequence)
    if not isinstance(k, int) or isinstance(k, bool):
        raise TypeError("k must be an integer")
    if k > len(sequence) or k < 1:
        raise ValueError("k must be between 1 and the sequence length")

    observed_kmers = {sequence[i : i + k] for i in range(len(sequence) - k + 1)}
    max_possible_kmers = min(1 << (2 * k), len(sequence) - k + 1)
    return len(observed_kmers) / max_possible_kmers


def calculate_entropy(sequence: str) -> float:
    """Calculate Shannon entropy (bits per base, in ``[0.0, 2.0]`` for DNA)."""
    sequence = _validate_and_prepare_sequence(sequence)
    seq_length = len(sequence)
    char_freq: dict[str, int] = {}
    for char in sequence:
        char_freq[char] = char_freq.get(char, 0) + 1

    entropy = 0.0
    for count in char_freq.values():
        probability = count / seq_length
        entropy -= probability * math.log2(probability)

    return entropy


def calculate_lempel_ziv_complexity(sequence: str) -> float:
    """Calculate normalized Lempel-Ziv 1976 (LZ76) complexity."""
    sequence = _validate_and_prepare_sequence(sequence)
    seq_length = len(sequence)
    if seq_length <= 1:
        return 0.0
    complexity = lempel_ziv_factor_count(sequence)
    normalization_factor = seq_length / math.log2(seq_length)
    return complexity / normalization_factor


def calculate_z_complexity(sequence: str) -> float:
    """Calculate normalized LZ77 greedy factorization complexity.

    Uses the Longest Previous Factor (LPF) array to decompose ``sequence`` into
    greedy LZ77 factors (each extending by the longest substring matching any
    earlier position, with overlapping copies permitted, or a single novel base
    when no earlier match exists) and normalizes the factor count by
    ``n / log2(n)``.
    """
    sequence = _validate_and_prepare_sequence(sequence)
    n = len(sequence)
    if n <= 1:
        return 0.0
    factors = lz77_factor_count(sequence)
    normalization_factor = n / math.log2(n)
    return factors / normalization_factor


def _roll_shannon(sequence: str, w: int) -> list[float]:
    """Rolling calculation of Shannon entropy (bits/base) for windows of size ``w``."""
    freq = {"A": 0, "C": 0, "G": 0, "T": 0}
    seq_len = len(sequence)
    limit = seq_len - w + 1
    entropy_values: list[float] = []

    for i in range(w):
        freq[sequence[i]] += 1

    def shannon_entropy_from_freq(f: dict[str, int], window_size: int) -> float:
        ent = 0.0
        for base_count in f.values():
            if base_count > 0:
                p = base_count / window_size
                ent -= p * math.log2(p)
        return ent

    entropy_values.append(shannon_entropy_from_freq(freq, w))

    for start in range(1, limit):
        freq[sequence[start - 1]] -= 1
        freq[sequence[start + w - 1]] += 1
        entropy_values.append(shannon_entropy_from_freq(freq, w))

    return entropy_values


def _roll_kmer_linguistic_complexity(sequence: str, w: int, k: int) -> list[float]:
    """Rolling calculation of k-mer linguistic complexity for windows of size ``w`` and k-mer size ``k``."""
    seq_len = len(sequence)
    limit = seq_len - w + 1
    if w < k:
        return [0.0] * limit

    max_possible_kmers = min(_DNA_ALPHABET_SIZE**k, w - k + 1)
    kmer_counts: dict[str, int] = {}
    unique_kmers = 0

    def incr_kmer(kmer: str) -> None:
        nonlocal unique_kmers
        kmer_counts[kmer] = kmer_counts.get(kmer, 0) + 1
        if kmer_counts[kmer] == 1:
            unique_kmers += 1

    def decr_kmer(kmer: str) -> None:
        nonlocal unique_kmers
        count = kmer_counts.get(kmer, 0)
        if count > 1:
            kmer_counts[kmer] = count - 1
        elif count == 1:
            kmer_counts.pop(kmer)
            unique_kmers -= 1

    for i in range(w - k + 1):
        incr_kmer(sequence[i : i + k])

    complexities: list[float] = [unique_kmers / max_possible_kmers]

    for start in range(1, limit):
        old_kmer = sequence[start - 1 : start - 1 + k]
        if len(old_kmer) == k:
            decr_kmer(old_kmer)

        new_kmer_start = start + w - k
        new_kmer = sequence[new_kmer_start : new_kmer_start + k]
        if len(new_kmer) == k:
            incr_kmer(new_kmer)

        complexities.append(unique_kmers / max_possible_kmers)

    return complexities


def _analyze_windows(
    sequence: str, window_sizes: list[int], complexity_config: ComplexityConfig
) -> dict[int, dict[str, list[float]]]:
    """Analyze sequence complexity metrics across sliding windows."""
    seq_len = len(sequence)
    metrics = ("kmer_linguistic", "shannon", "z")
    results: dict[int, dict[str, list[float]]] = {w: {m: [] for m in metrics} for w in window_sizes}

    for w in window_sizes:
        if w > seq_len:
            continue

        results[w]["kmer_linguistic"] = _roll_kmer_linguistic_complexity(sequence, w, complexity_config.kmer_size)
        results[w]["shannon"] = _roll_shannon(sequence, w)

        limit = seq_len - w + 1
        results[w]["z"] = [calculate_z_complexity(sequence[start : start + w]) for start in range(limit)]

    return results


def analyze_complexity(sequence: str, config: ComplexityConfig | None = None) -> ComplexityResults:
    """Calculate global and sliding-window complexity metrics for a DNA sequence."""
    if config is None:
        config = ComplexityConfig()

    validated_seq = _validate_and_prepare_sequence(sequence)
    results = ComplexityResults(
        linguistic=calculate_linguistic_complexity(validated_seq),
        kmer_linguistic=calculate_kmer_linguistic_complexity(validated_seq, k=config.kmer_size),
        shannon=calculate_entropy(validated_seq),
        lempel_ziv=calculate_lempel_ziv_complexity(validated_seq),
        z_complexity=calculate_z_complexity(validated_seq),
    )

    if len(validated_seq) < config.window_size:
        raise ValueError(f"Sequence length {len(validated_seq)} is shorter than window size {config.window_size}")

    w = config.window_size
    all_results = _analyze_windows(validated_seq, [w], config)
    if not all_results or w not in all_results:
        raise ValueError(f"No results found for window size {w}")

    results.windowed_kmer_complexity = WindowedData[float](
        items=[
            WindowedValue(location=Location(start=i, end=i + w), value=val)
            for i, val in enumerate(all_results[w]["kmer_linguistic"])
        ]
    )
    results.windowed_shannon_entropy = WindowedData[float](
        items=[
            WindowedValue(location=Location(start=i, end=i + w), value=val)
            for i, val in enumerate(all_results[w]["shannon"])
        ]
    )
    results.windowed_z_complexity = WindowedData[float](
        items=[
            WindowedValue(location=Location(start=i, end=i + w), value=val) for i, val in enumerate(all_results[w]["z"])
        ]
    )

    return results.to_one_based() if config.use_one_based_indexing else results
