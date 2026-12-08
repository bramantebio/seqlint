"""Module for detecting direct, inverted, palindromic, tandem, and terminal DNA repeats."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from seqlint._suffix import build_lcp_array as _build_lcp_array
from seqlint._suffix import build_suffix_array as _build_suffix_array
from seqlint.config import RepeatConfig
from seqlint.datamodel import RepeatResults
from seqlint.datatypes import DirectRepeat, InvertedRepeat, Location, Palindrome
from seqlint.utils import reverse_complement, validate_dna_sequence


def build_suffix_array(seq: str) -> npt.NDArray[np.int32]:
    """Build suffix array for a sequence using pure Python/NumPy prefix doubling."""
    return _build_suffix_array(seq)


def build_lcp_array(seq: str, sa: npt.NDArray[np.int32]) -> npt.NDArray[np.int32]:
    """Build longest common prefix (LCP) array for a sequence using Kasai's algorithm."""
    return _build_lcp_array(seq, sa)


def _is_maximal_repeat(seq: str, repeat: str, locations: list[Location]) -> bool:
    """Return True if a direct repeat cannot be simultaneously extended left or right."""
    _ = repeat
    if not locations:
        return False

    left_chars: list[str] = []
    can_extend_left = True
    for loc in locations:
        if loc.start == 0:
            can_extend_left = False
            break
        left_chars.append(seq[loc.start - 1])
    left_maximal = not (can_extend_left and len(set(left_chars)) == 1)

    right_chars: list[str] = []
    can_extend_right = True
    seq_len = len(seq)
    for loc in locations:
        if loc.end == seq_len:
            can_extend_right = False
            break
        right_chars.append(seq[loc.end])
    right_maximal = not (can_extend_right and len(set(right_chars)) == 1)

    return left_maximal and right_maximal


def _is_maximal_inverted_repeat(seq: str, ir_info: InvertedRepeat, rev_comp: str) -> bool:
    """Return True if an inverted repeat pair cannot be extended outward or inward."""
    seq_len = len(seq)
    for loc1, loc2 in ir_info.location_pairs:
        if loc1.start > 0 and loc2.end < seq_len:
            if seq[loc1.start - 1] == rev_comp[seq_len - (loc2.end + 1)]:
                return False

        if loc1.end < seq_len and loc2.start > 0:
            if seq[loc1.end] == rev_comp[seq_len - loc2.start]:
                return False
    return True


def _filter_maximal_repeats(seq: str, repeats: list[DirectRepeat]) -> list[DirectRepeat]:
    """Keep only maximal direct repeats."""
    return [r for r in repeats if _is_maximal_repeat(seq, r.repeat_sequence, r.locations)]


def _filter_maximal_inverted_repeats(seq: str, inverted: list[InvertedRepeat]) -> list[InvertedRepeat]:
    """Keep only maximal inverted repeats."""
    rev_comp = reverse_complement(seq)
    return [ir for ir in inverted if _is_maximal_inverted_repeat(seq, ir, rev_comp)]


def find_direct_repeats(
    seq: str,
    sa: npt.NDArray[np.int32],
    lcp: npt.NDArray[np.int32],
    min_length: int = 8,
) -> list[DirectRepeat]:
    """Find direct repeats in a sequence using its suffix array and LCP array."""
    direct_repeats: list[DirectRepeat] = []
    n_lcp = len(lcp)
    i = 0
    while i < n_lcp:
        if int(lcp[i]) >= min_length:
            length = int(lcp[i])
            start_positions = [int(sa[i]), int(sa[i + 1])]
            j = i + 1
            while j < n_lcp and int(lcp[j]) >= length:
                start_positions.append(int(sa[j + 1]))
                j += 1
            start_positions.sort()
            repeat_subsequence = seq[start_positions[0] : start_positions[0] + length]
            locations = [Location(start=s, end=s + length) for s in start_positions]
            direct_repeats.append(DirectRepeat(length=length, repeat_sequence=repeat_subsequence, locations=locations))
            i = j
        else:
            i += 1
    return direct_repeats


def find_all_repeats(
    seq: str, min_length: int = 8
) -> tuple[list[DirectRepeat], list[InvertedRepeat], list[Palindrome]]:
    """Find direct repeats, inverted repeats, and palindromes of length >= ``min_length``."""
    validate_dna_sequence(seq)
    if not seq or min_length < 1:
        return [], [], []

    sa = build_suffix_array(seq)
    lcp = build_lcp_array(seq, sa)
    direct_reps = find_direct_repeats(seq, sa, lcp, min_length)

    rev_comp = reverse_complement(seq)
    concatenated_seq = seq + "$" + rev_comp
    n = len(seq)
    concat_sa = build_suffix_array(concatenated_seq)
    concat_lcp = build_lcp_array(concatenated_seq, concat_sa)

    inverted_reps: list[InvertedRepeat] = []
    palindromes: list[Palindrome] = []
    seen_inverted: set[tuple[int, int, int]] = set()
    seen_palindromes: set[tuple[int, int]] = set()

    for i in range(len(concat_lcp) - 1):
        length = int(concat_lcp[i])
        if length < min_length:
            continue

        s1 = int(concat_sa[i])
        s2 = int(concat_sa[i + 1])

        if s1 < n and s2 > n:
            fwd_pos = s1
            rc_pos = s2 - n - 1
        elif s2 < n and s1 > n:
            fwd_pos = s2
            rc_pos = s1 - n - 1
        else:
            continue

        # Clamp length so it cannot cross the '$' sentinel boundary
        max_valid = min(n - fwd_pos, n - rc_pos)
        length = min(length, max_valid)
        if length < min_length:
            continue

        # Map reverse-complement offset back to forward-strand coordinates
        start1 = fwd_pos
        start2 = n - rc_pos - length

        if start1 == start2:
            pal_key = (start1, length)
            if pal_key not in seen_palindromes:
                seen_palindromes.add(pal_key)
                palindromes.append(
                    Palindrome(
                        length=length,
                        palindrome_sequence=seq[start1 : start1 + length],
                        location=Location(start=start1, end=start1 + length),
                    )
                )
        else:
            # Canonicalize pair order so loc1.start < loc2.start and avoid mirror duplicates
            left_start, right_start = (start1, start2) if start1 < start2 else (start2, start1)
            inv_key = (left_start, right_start, length)
            if inv_key not in seen_inverted:
                seen_inverted.add(inv_key)
                loc1 = Location(start=left_start, end=left_start + length)
                loc2 = Location(start=right_start, end=right_start + length)
                inverted_reps.append(
                    InvertedRepeat(
                        length=length,
                        repeat_sequence=seq[left_start : left_start + length],
                        location_pairs=[(loc1, loc2)],
                    )
                )

    return direct_reps, inverted_reps, palindromes


def find_tandem_repeats(direct_reps: list[DirectRepeat], min_length: int = 5, max_gap: int = 5) -> list[DirectRepeat]:
    """Find direct repeats that occur in tandem (separated by at most ``max_gap`` bases)."""
    tandem_repeats: list[DirectRepeat] = []
    for dr in direct_reps:
        if dr.length >= min_length:
            positions = sorted(loc.start for loc in dr.locations)
            for i in range(len(positions) - 1):
                gap = positions[i + 1] - (positions[i] + dr.length)
                if 0 <= gap <= max_gap:
                    if dr not in tandem_repeats:
                        tandem_repeats.append(dr)
                    break
    return tandem_repeats


def find_terminal_repeats(
    seq_len: int, direct_reps: list[DirectRepeat], terminal_len: int = 60, min_length: int = 10
) -> list[DirectRepeat]:
    """Find direct repeats of length >= ``min_length`` occurring within ``terminal_len`` of either end."""
    terminal_repeats: list[DirectRepeat] = []
    for dr in direct_reps:
        if dr.length >= min_length:
            for loc in dr.locations:
                if loc.start < terminal_len or loc.end > seq_len - terminal_len:
                    terminal_repeats.append(dr)
                    break
    return terminal_repeats


def gather_unique_repeats_in_range(
    direct_repeats: list[DirectRepeat],
    inverted_repeats: list[InvertedRepeat],
    palindromes: list[Palindrome],
    min_len: int,
    max_len: int,
    seq_len: int,
) -> tuple[float, int, list[Location]]:
    """Gather unique repeat ``Location`` intervals with lengths in ``[min_len, max_len]``."""
    direct_candidates = [dr for dr in direct_repeats if min_len <= dr.length <= max_len]
    inverted_candidates = [ir for ir in inverted_repeats if min_len <= ir.length <= max_len]
    palindrome_candidates = [p for p in palindromes if min_len <= p.length <= max_len]

    locations_set: set[Location] = set()
    for dr in direct_candidates:
        locations_set.update(dr.locations)
    for ir in inverted_candidates:
        for loc1, loc2 in ir.location_pairs:
            locations_set.add(loc1)
            locations_set.add(loc2)
    for pal in palindrome_candidates:
        locations_set.add(pal.location)

    locations_list = sorted(locations_set)
    raw_count = len(locations_list)

    possible_count = sum(seq_len - k + 1 for k in range(min_len, max_len + 1) if k <= seq_len)
    normalized_ratio = raw_count / possible_count if possible_count else 0.0

    return normalized_ratio, raw_count, locations_list


def analyze_repeats(sequence: str, config: RepeatConfig | None = None) -> RepeatResults:
    """Run complete direct, inverted, palindromic, tandem, and terminal repeat analysis."""
    if config is None:
        config = RepeatConfig()

    validate_dna_sequence(sequence)

    direct_reps, inverted_reps, palindromes = find_all_repeats(sequence, min_length=config.min_repeat_length)

    if config.find_maximal:
        direct_reps = _filter_maximal_repeats(sequence, direct_reps)
        inverted_reps = _filter_maximal_inverted_repeats(sequence, inverted_reps)

    tandem_repeats = find_tandem_repeats(
        direct_reps,
        min_length=config.min_repeat_length,
        max_gap=config.tandem_max_gap,
    )
    terminal_repeats = find_terminal_repeats(
        len(sequence),
        direct_reps,
        terminal_len=config.terminal_length,
        min_length=config.min_repeat_length,
    )

    results = RepeatResults(
        direct_repeats=direct_reps,
        inverted_repeats=inverted_reps,
        palindromes=palindromes,
        tandem_repeats=tandem_repeats,
        terminal_repeats=terminal_repeats,
    )

    return results.to_one_based() if config.use_one_based_indexing else results
