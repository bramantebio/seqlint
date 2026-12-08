"""Tests for pure-Python thermodynamic DNA hairpin analysis."""

import pytest

from seqlint.config import HairpinConfig
from seqlint.datamodel import HairpinAnalysisResults
from seqlint.datatypes import HairpinMatch, Location
from seqlint.hairpin import _render_window_structure, analyze_local_hairpins, estimate_hairpin_delta_g


def test_estimate_hairpin_delta_g_strong_gc_stem():
    """A 6-bp GC-rich stem with a 4-nt loop has strongly negative ΔG at 37 °C."""
    dg = estimate_hairpin_delta_g("GCGCGC", loop_length=4, temp_c=37.0, na_conc=50.0)
    assert dg < -4.0


def test_estimate_hairpin_delta_g_salt_and_temp_trends():
    """Higher monovalent salt stabilizes (more negative ΔG); higher temperature destabilizes."""
    dg_low_salt = estimate_hairpin_delta_g("GCGCGC", loop_length=4, temp_c=37.0, na_conc=50.0)
    dg_high_salt = estimate_hairpin_delta_g("GCGCGC", loop_length=4, temp_c=37.0, na_conc=1000.0)
    assert dg_high_salt < dg_low_salt

    dg_37c = estimate_hairpin_delta_g("GCGCGC", loop_length=4, temp_c=37.0, na_conc=50.0)
    dg_60c = estimate_hairpin_delta_g("GCGCGC", loop_length=4, temp_c=60.0, na_conc=50.0)
    assert dg_60c > dg_37c


def test_analyze_local_hairpins_strong_stem_loop():
    """A canonical GC-rich stem-loop embedded in flanking poly-A is detected accurately."""
    flank = "AAAAAAAAAA"
    hairpin_seq = "GCGCGCTTTTGCGCGC"  # 6-bp stem + 4-nt TTTT loop
    seq = flank + hairpin_seq + flank

    result = analyze_local_hairpins(seq, HairpinConfig())
    assert isinstance(result, HairpinAnalysisResults)
    assert len(result.all_hairpins) >= 1

    best = result.most_stable_hairpin
    assert best is not None
    assert best.stem_length == 6
    assert best.loop_length == 4
    assert best.delta_g < -4.0
    assert best.sequence == hairpin_seq
    assert best.location.start == len(flank)
    assert best.location.end == len(flank) + len(hairpin_seq)
    assert best.structure == "((((((....))))))"
    assert 0.0 <= best.gc_content <= 1.0
    assert result.longest_hairpin_stem == 6
    assert result.gc_richest_hairpin is not None
    assert result.min_delta_g == best.delta_g


def test_analyze_local_hairpins_unstructured_poly_a():
    """Unstructured homopolymers have no complementary stems and yield zero hairpins."""
    result = analyze_local_hairpins("A" * 60, HairpinConfig())
    assert isinstance(result, HairpinAnalysisResults)
    assert result.all_hairpins == []
    assert result.longest_hairpin_stem == 0
    assert result.gc_richest_hairpin is None
    assert result.most_stable_hairpin is None
    assert result.min_delta_g == 0.0


def test_analyze_local_hairpins_empty():
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        analyze_local_hairpins("", HairpinConfig())


def test_analyze_local_hairpins_one_based_indexing():
    flank = "AAAA"
    hairpin_seq = "GGGCCCAAAAGGGCCC"
    seq = flank + hairpin_seq + flank

    res_0 = analyze_local_hairpins(seq, HairpinConfig(use_one_based_indexing=False))
    res_1 = analyze_local_hairpins(seq, HairpinConfig(use_one_based_indexing=True))

    assert res_0.most_stable_hairpin is not None
    assert res_1.most_stable_hairpin is not None
    assert res_1.most_stable_hairpin.location.start == res_0.most_stable_hairpin.location.start + 1
    assert res_1.most_stable_hairpin.location.end == res_0.most_stable_hairpin.location.end


def test_estimate_hairpin_delta_g_edge_cases_and_validation():
    # Validation errors
    with pytest.raises(ValueError, match="Stem length must be >= 2"):
        estimate_hairpin_delta_g("G", loop_length=4)
    with pytest.raises(ValueError, match="na_conc must be > 0"):
        estimate_hairpin_delta_g("GCGC", loop_length=4, na_conc=0.0)
    with pytest.raises(ValueError, match="Invalid stem dinucleotide"):
        estimate_hairpin_delta_g("GCNG", loop_length=4)
    with pytest.raises(ValueError, match="Hairpin loop length must be >= 3"):
        estimate_hairpin_delta_g("GCGC", loop_length=2)

    # Interpolated loop length (between tabulated 10 and 12) and Jacobson-Stockmayer (> 30)
    dg_10 = estimate_hairpin_delta_g("GCGCGC", loop_length=10)
    dg_11 = estimate_hairpin_delta_g("GCGCGC", loop_length=11)
    dg_12 = estimate_hairpin_delta_g("GCGCGC", loop_length=12)
    assert dg_10 < dg_11 < dg_12

    dg_30 = estimate_hairpin_delta_g("GCGCGC", loop_length=30)
    dg_40 = estimate_hairpin_delta_g("GCGCGC", loop_length=40)
    dg_60 = estimate_hairpin_delta_g("GCGCGC", loop_length=60)
    assert dg_30 < dg_40 < dg_60

    # Triloop A-T closing penalty (+0.5 kcal/mol vs tetraloop which has same base dg_37=3.5)
    dg_triloop_at = estimate_hairpin_delta_g("GCGA", loop_length=3)
    dg_tetraloop_at = estimate_hairpin_delta_g("GCGA", loop_length=4)
    assert abs((dg_triloop_at - dg_tetraloop_at) - 0.5) < 1e-9

    # RNA U normalization matches DNA T
    assert estimate_hairpin_delta_g("GCGU", loop_length=4) == estimate_hairpin_delta_g("GCGT", loop_length=4)


def test_analyze_local_hairpins_validation_and_bounds():
    seq = "GCGCGCTTTTGCGCGC"
    # Default config=None
    res_default = analyze_local_hairpins(seq)
    assert len(res_default.all_hairpins) >= 1

    # RNA sequence produces identical folding to DNA
    res_rna = analyze_local_hairpins(seq.replace("T", "U"))
    assert res_rna.most_stable_hairpin is not None
    assert res_default.most_stable_hairpin is not None
    assert res_rna.most_stable_hairpin.delta_g == res_default.most_stable_hairpin.delta_g

    # Sequence shorter than min_total returns empty hairpins
    res_short = analyze_local_hairpins("GCGC", HairpinConfig())
    assert res_short.all_hairpins == []

    # Candidate stem-loop filtered out by min_hairpin_length > 2*stem + loop
    short_hp = "AAAAAA" + "GCGCAAAGCGC" + "AAAAAA"  # 4-bp stem + 3-nt loop = 11 nt inside 23-nt seq
    res_filtered = analyze_local_hairpins(
        short_hp,
        HairpinConfig(min_stem_length=4, min_loop_length=3, min_hairpin_length=15),
    )
    assert res_filtered.all_hairpins == []

    # Multi-window scanning with tail window alignment (n not divisible by step)
    long_seq = "A" * 30 + "GCGCGCTTTTGCGCGC" + "A" * 40 + "GCGCGCTTTTGCGCGC" + "A" * 15
    res_multi = analyze_local_hairpins(long_seq, HairpinConfig(window_size=40))
    assert len(res_multi.local_folds) >= 3
    assert res_multi.local_folds[-1].end_position == len(long_seq)
    assert len(res_multi.all_hairpins) >= 2

    # Config validation errors
    with pytest.raises(ValueError, match="window_size must be >= 1"):
        analyze_local_hairpins(seq, HairpinConfig(window_size=0))
    with pytest.raises(ValueError, match="min_stem_length must be >= 2"):
        analyze_local_hairpins(seq, HairpinConfig(min_stem_length=1))
    with pytest.raises(ValueError, match="min_loop_length must be >= 3"):
        analyze_local_hairpins(seq, HairpinConfig(min_loop_length=2))
    with pytest.raises(ValueError, match="max_loop_length must be >= min_loop_length"):
        analyze_local_hairpins(seq, HairpinConfig(min_loop_length=6, max_loop_length=4))


def test_render_window_structure_skips_out_of_bounds_and_overlaps():
    in_bounds = HairpinMatch(
        location=Location(start=12, end=20),
        stem_length=2,
        loop_length=4,
        delta_g=-3.0,
        gc_content=0.5,
        sequence="GCAAAAGC",
        structure="((....))",
    )
    out_of_bounds = HairpinMatch(
        location=Location(start=5, end=15),
        stem_length=3,
        loop_length=4,
        delta_g=-5.0,
        gc_content=0.6,
        sequence="GCGAAAACGC",
        structure="(((....)))",
    )
    rendered = _render_window_structure(win_len=12, offset=10, hairpins=[out_of_bounds, in_bounds])
    assert rendered == "..((....)).."
