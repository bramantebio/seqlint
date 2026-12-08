# test_motifs.py

import re

import pytest

from seqlint.config import MotifConfig
from seqlint.datamodel import MotifResults
from seqlint.motifs import (
    analyze_motifs,
    count_repeats,
    expand_iupac_char_class,
    find_g_quadruplexes,
    find_homopolymer_runs,
    find_i_motifs,
    find_motif_runs,
    find_motifs,
    find_short_tandem_repeats,
    iupac_to_regex,
)


def test_find_motifs_string_pattern():
    seq = "ATCATCATC"
    matches = find_motifs(seq, "ATC")
    assert len(matches) == 3
    assert matches[0].motif == "ATC"


def test_find_motifs_empty_pattern():
    with pytest.raises(ValueError):
        find_motifs("ATCG", "")


def test_find_g_quadruplexes():
    seq = "GGGGTTGGGGTTGGGGTTGGGG"
    matches = find_g_quadruplexes(seq)
    assert len(matches) == 1
    assert matches[0].motif == "GGGGTTGGGGTTGGGGTTGGGG"
    assert matches[0].repeats == 1
    assert matches[0].location.start == 0
    assert matches[0].location.end == 22


def test_find_i_motifs():
    seq = "CCCCAACCCCAACCCCAACCCC"
    matches = find_i_motifs(seq)
    assert len(matches) == 1
    assert matches[0].motif == "CCCCAACCCCAACCCCAACCCC"
    assert matches[0].repeats == 1
    assert matches[0].location.start == 0
    assert matches[0].location.end == 22


def test_find_homopolymer_runs():
    seq = "AAAATTTTCCCCGGGG"
    # Default min_length is 5, so 4-base runs are not matched
    assert find_homopolymer_runs(seq, "A") == []

    # Explicit min_length=4 matches the 4-base A run
    matches = find_homopolymer_runs(seq, "A", min_length=4)
    assert len(matches) == 1
    assert matches[0].motif == "AAAA"

    # Lower min_length=3 still returns the full 4-base run
    matches = find_homopolymer_runs(seq, "A", min_length=3)
    assert len(matches) == 1
    assert matches[0].motif == "AAAA"

    # A 5-base run matches with default min_length (5)
    matches = find_homopolymer_runs("AAAAATTTT", "A")
    assert len(matches) == 1
    assert matches[0].motif == "AAAAA"


def test_find_motif_runs():
    seq = "ATATATAT"
    # Test with default parameters
    matches = find_motif_runs(seq)
    assert len(matches) == 1
    assert matches[0].motif == "AT"

    # Test with custom parameters
    matches = find_motif_runs(seq, motif_length=2, min_repeats=3)
    assert len(matches) == 1
    assert matches[0].motif == "AT"
    assert matches[0].repeats >= 3


def test_analyze_motifs():
    seq = "GGGGTTTTAAAACCCC"
    config = MotifConfig()
    results = analyze_motifs(seq, config)
    assert isinstance(results, MotifResults)
    assert results.g_quadruplexes is not None
    assert results.i_motifs is not None
    assert results.homopolymer_runs is not None
    assert results.matches is not None


def test_analyze_motifs_with_custom_config():
    seq = "GGGGTTTTAAAACCCC"
    config = MotifConfig(
        min_homopolymer_length=3,  # Lower threshold for homopolymers
        motif_length=3,  # Look for longer motifs
        min_repeats=2,  # Require fewer repeats
    )
    results = analyze_motifs(seq, config)

    # Should find more homopolymer runs with lower threshold
    default_results = analyze_motifs(seq, MotifConfig())
    total_homopolymers = sum(len(runs) for runs in results.homopolymer_runs.values())
    total_default_homopolymers = sum(len(runs) for runs in default_results.homopolymer_runs.values())
    assert total_homopolymers > total_default_homopolymers


def test_iupac_to_regex():
    # Test basic conversion
    assert iupac_to_regex("ACGT") == "ACGT"
    assert iupac_to_regex("ACNT") == "AC[ACGT]T"
    assert iupac_to_regex("RYN") == "[AG][CT][ACGT]"

    # Test mixed case - function preserves case
    assert iupac_to_regex("aCnT") == "aC[ACGT]T"

    # Test with non-IUPAC characters (should pass through)
    assert iupac_to_regex("A-C") == "A-C"


def test_find_motifs_with_iupac():
    # Test with a simple IUPAC pattern
    seq = "ACGTACGTACGT"

    # N matches any nucleotide, should match ACG, ACT, ACC, ACA
    matches = find_motifs(seq, "ACN")
    assert len(matches) == 3
    assert matches[0].motif == "ACG"
    assert matches[1].motif == "ACG"
    assert matches[2].motif == "ACG"

    # R matches A or G, should match ACA, ACG
    seq = "ACAACGACTACT"
    matches = find_motifs(seq, "ACR")
    assert len(matches) == 2
    assert "ACA" in [m.motif for m in matches]
    assert "ACG" in [m.motif for m in matches]

    # Y matches C or T, should match ACC, ACT
    seq = "ACAACGACCACT"  # Changed to include ACC
    matches = find_motifs(seq, "ACY")
    assert len(matches) == 2
    assert "ACC" in [m.motif for m in matches]
    assert "ACT" in [m.motif for m in matches]

    # More complex pattern
    seq = "AATGAATAGAATC"
    matches = find_motifs(seq, "AATN")
    assert len(matches) == 3
    assert "AATG" in [m.motif for m in matches]
    assert "AATA" in [m.motif for m in matches]
    assert "AATC" in [m.motif for m in matches]


def test_find_motifs_regex_vs_iupac():
    """Test that explicit regex patterns continue to work alongside IUPAC detection."""
    seq = "ACGTACGTACGT"

    # Explicit regex pattern
    matches_regex = find_motifs(seq, "AC[GT]")
    assert len(matches_regex) == 3

    # Equivalent IUPAC pattern (ACK where K = G or T)
    matches_iupac = find_motifs(seq, "ACK")
    assert len(matches_iupac) == 3

    # Results should be equivalent
    assert [m.location.start for m in matches_regex] == [m.location.start for m in matches_iupac]
    assert [m.location.end for m in matches_regex] == [m.location.end for m in matches_iupac]


def test_find_motifs_with_complex_patterns():
    """Test find_motifs with more complex patterns that test the boundary between regex and IUPAC."""
    seq = "ACGTACGTACGT"

    # Test with different regex patterns to ensure they're not interpreted as IUPAC
    # Character class with alternatives that happen to be IUPAC codes
    matches = find_motifs(seq, "A[CGT]")
    assert len(matches) == 3
    assert all(m.motif[0] == "A" for m in matches)
    assert all(m.motif[1] in "CGT" for m in matches)

    # Alternation with IUPAC-like codes
    matches = find_motifs(seq, "A(C|G|T)")
    assert len(matches) == 3
    assert all(m.motif[0] == "A" for m in matches)
    assert all(m.motif[1] in "CGT" for m in matches)

    # Quantifiers with IUPAC-like codes
    # Note: AC?G is actually matching all "ACG" patterns, which is expected
    # because it's treated as a regex pattern due to the ? character
    matches = find_motifs(seq, "AC?G")
    assert len(matches) == 3  # Matches all occurrences of ACG
    assert all(m.motif == "ACG" for m in matches)

    # Test with more complex IUPAC patterns
    seq = "ACGTACGTACGT"

    # Pattern with multiple IUPAC codes
    matches = find_motifs(seq, "ANK")  # A + any + (G or T)
    assert len(matches) == 3
    assert all(m.motif[0] == "A" for m in matches)
    assert all(m.motif[2] in "GT" for m in matches)

    # Pattern with IUPAC codes for specific positions
    seq = "AATAATGATCAT"
    matches = find_motifs(seq, "ARY")  # A + (A or G) + (C or T)
    assert len(matches) == 2
    assert all(m.motif == "AAT" for m in matches)


def test_find_motifs_with_edge_cases():
    """Test find_motifs with IUPAC ambiguity codes, non-IUPAC literals, and regex patterns."""
    # 'B' is the standard DNA IUPAC code for C, G, or T (not A), so "ABN" expands to "A[CGT][ACGT]"
    seq = "AAAACGATC"
    matches = find_motifs(seq, "ABN")
    assert [m.motif for m in matches] == ["ACG", "ATC"]

    # Non-IUPAC characters (e.g. 'X', '-') pass through literally without expansion
    assert iupac_to_regex("AX-T") == "AX-T"
    literal_matches = find_motifs("ACGT-AX-T-ACGT", "AX-T")
    assert [m.motif for m in literal_matches] == ["AX-T"]
    assert find_motifs("ACGTACGT", "AXT") == []

    # Exact match pattern
    seq = "ACGTACGT"
    matches = find_motifs(seq, "ACG")
    assert len(matches) == 2
    assert all(m.motif == "ACG" for m in matches)

    # Explicit regex character class
    seq = "ACGT"
    matches = find_motifs(seq, "AC[GT]")
    assert len(matches) == 1
    assert matches[0].motif == "ACG"

    # IUPAC mixed with standard bases
    seq = "ACGTACGTACGT"
    matches = find_motifs(seq, "ACN")
    assert len(matches) == 3
    assert all(m.motif.startswith("AC") for m in matches)


def test_iupac_vs_regex_interpretation():
    """Test patterns that behave differently under IUPAC expansion vs. literal matching."""
    seq = "ACGNACGTACGT"  # Literal 'N' at index 3

    # "ACN" expands N -> [ACGT], so it matches concrete bases (ACG) rather than literal "ACN"
    matches = find_motifs(seq, "ACN")
    assert len(matches) == 3
    assert all(m.motif == "ACG" for m in matches)
    assert "ACN" not in [m.motif for m in matches]

    # Regex metacharacters such as "." are preserved alongside IUPAC expansion
    matches = find_motifs(seq, "A.")
    assert len(matches) == 3
    assert all(len(m.motif) == 2 and m.motif.startswith("A") for m in matches)

    # "N+" expands to "[ACGT]+", matching the two concrete-DNA runs split by literal 'N'
    matches = find_motifs(seq, "N+")
    assert [m.motif for m in matches] == ["ACG", "ACGTACGT"]


def test_mixed_regex_and_iupac():
    """Test hybrid patterns combining regex syntax with IUPAC ambiguity codes."""
    seq = "ACNGTACGTACNGT"

    # 1. Quantifier applied to an IUPAC code: "AN+" expands to "A[ACGT]+",
    # matching 'A' followed by one or more concrete DNA bases (stopping at literal 'N')
    matches = find_motifs(seq, "AN+")
    assert [m.motif for m in matches] == ["AC", "ACGTAC"]

    # 2. Pattern with regex character class containing IUPAC codes
    # "[RY]" should match any R (A or G) or Y (C or T) using our hybrid approach
    seq = "ACGTACGTACGT"
    matches = find_motifs(seq, "[RY]")
    assert len(matches) >= 4  # Should match A, G, C, and T
    assert set([m.motif for m in matches]) == {"A", "G", "C", "T"}

    # 3. Pattern with regex alternation and IUPAC codes
    # "N|R" should match any nucleotide or specifically A or G
    seq = "ACGT"
    matches = find_motifs(seq, "N|R")
    assert len(matches) == 4  # Should match all four nucleotides
    assert set([m.motif for m in matches]) == {"A", "C", "G", "T"}

    # 4. Complex hybrid pattern
    # "AC[N]{2}" should match "AC" followed by exactly 2 of any nucleotide
    seq = "ACAACGACCTTA"
    matches = find_motifs(seq, "AC[N]{2}")
    assert len(matches) == 2  # Should match ACAA and ACTT
    assert all(m.motif.startswith("AC") for m in matches)
    assert all(len(m.motif) == 4 for m in matches)


def test_count_repeats_edge_cases():
    assert count_repeats("ATATAT", 0, 6, motif_length=2) == 3
    assert count_repeats("ATATAT", 0, 6, motif_length=0) == 0
    assert count_repeats("ATATAT", 0, 6, motif_length=-2) == 0


def test_iupac_to_regex_escapes_and_unclosed_class():
    # Backslash-escaped regex tokens outside and inside character classes are preserved
    assert iupac_to_regex(r"\bACG\b") == r"\bACG\b"
    assert iupac_to_regex(r"A\.C") == r"A\.C"
    assert iupac_to_regex(r"A[\w]T") == r"A[\w]T"
    assert iupac_to_regex(r"[R\d]") == r"[AG\d]"
    assert expand_iupac_char_class("^R") == "[^AG]"

    # Escaped regex tokens also work through find_motifs without case corruption
    matches = find_motifs("ACGT", r"\bACGT\b")
    assert len(matches) == 1
    assert matches[0].motif == "ACGT"

    class_matches = find_motifs("ACGT", r"A[\w]GT")
    assert len(class_matches) == 1
    assert class_matches[0].motif == "ACGT"

    # Unclosed character class is preserved verbatim
    assert iupac_to_regex("AC[GT") == "AC[GT"


def test_find_motifs_compiled_regex_callable_empty_match_and_indexing():
    seq = "ATGCCCATGTTT"

    # String pattern that can produce zero-length matches skips empty matches
    zero_len_matches = find_motifs("ACGT", "A*")
    assert [m.motif for m in zero_len_matches] == ["A"]

    # Compiled regex with capturing group
    compiled_group = re.compile(r"(ATG)")
    group_matches = find_motifs(seq, compiled_group)
    assert [(m.start, m.end, m.motif) for m in group_matches] == [(0, 3, "ATG"), (6, 9, "ATG")]

    # Compiled regex without capturing group and skipping zero-length matches
    compiled_nogroup = re.compile(r"ATG")
    nogroup_matches = find_motifs(seq, compiled_nogroup)
    assert [(m.start, m.end, m.motif) for m in nogroup_matches] == [(0, 3, "ATG"), (6, 9, "ATG")]

    compiled_empty = re.compile(r"A*")
    assert [m.motif for m in find_motifs("ACGT", compiled_empty)] == ["A"]

    # Custom callable matcher (including an empty span that should be skipped)
    def custom_matcher(s: str) -> list[tuple[int, int]]:
        return [(0, 3), (3, 3), (6, 9)] if len(s) >= 9 else []

    callable_matches = find_motifs(seq, custom_matcher)
    assert [(m.start, m.end, m.motif) for m in callable_matches] == [(0, 3, "ATG"), (6, 9, "ATG")]

    # 1-based indexing directly on find_motifs
    one_based = find_motifs(seq, "ATG", use_one_based_indexing=True)
    assert [(m.start, m.end) for m in one_based] == [(1, 3), (7, 9)]

    # Invalid motif_pattern type
    with pytest.raises(ValueError, match="Invalid motif_pattern type"):
        find_motifs(seq, 123)  # type: ignore[arg-type]


def test_motif_validation_errors_and_default_analyze():
    with pytest.raises(ValueError, match="base must be a single nucleotide"):
        find_homopolymer_runs("AAAA", "X")
    with pytest.raises(ValueError, match="min_length must be >= 1"):
        find_homopolymer_runs("AAAA", "A", min_length=0)

    with pytest.raises(ValueError, match="motif_length must be >= 1"):
        find_motif_runs("ATATAT", motif_length=0)
    with pytest.raises(ValueError, match="min_repeats must be >= 2"):
        find_motif_runs("ATATAT", motif_length=2, min_repeats=1)

    with pytest.raises(ValueError, match="Invalid STR unit length range"):
        find_short_tandem_repeats("ATATAT", min_unit_length=0, max_unit_length=4)
    with pytest.raises(ValueError, match="Invalid STR unit length range"):
        find_short_tandem_repeats("ATATAT", min_unit_length=5, max_unit_length=3)
    with pytest.raises(ValueError, match="min_repeats must be >= 2"):
        find_short_tandem_repeats("ATATAT", min_repeats=1)

    # Default config=None and 1-based indexing
    res_default = analyze_motifs("AAAAAATATATATC")
    assert res_default.homopolymer_runs is not None
    assert len(res_default.homopolymer_runs["A"]) == 1
    assert res_default.homopolymer_runs["A"][0].start == 0

    res_one = analyze_motifs("AAAAAATATATATC", MotifConfig(use_one_based_indexing=True))
    assert res_one.homopolymer_runs is not None
    assert res_one.homopolymer_runs["A"][0].start == 1
    assert res_one.homopolymer_runs["A"][0].end == 6
