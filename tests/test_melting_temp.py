# test_melting_temp.py

import math

import pytest

from seqlint.config import TmConfig
from seqlint.datamodel import MeltingTemperatureResults
from seqlint.melting_temp import (
    analyze_tm,
    calculate_tm,
    range_based_tm_swing,
    sliding_tm,
)


def test_calculate_tm_valid():
    seq = "ATCGATCG"
    tm_value = calculate_tm(seq)
    assert tm_value > 0


def test_calculate_tm_with_params():
    seq = "ATCGATCG"
    tm_value = calculate_tm(
        seq,
        mv_conc=100.0,  # Higher salt concentration
        dna_conc=100.0,  # Higher DNA concentration
    )
    # Higher concentrations should lead to higher Tm
    assert tm_value > calculate_tm(seq)


def test_calculate_tm_empty():
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        calculate_tm("")


def test_sliding_tm_valid():
    seq = "ATCGATCGATCG"
    data = sliding_tm(seq, window=4, step=2)
    assert len(data.values) > 0
    assert len(data.locations) == len(data.values)


def test_sliding_tm_with_params():
    seq = "ATCGATCGATCG"
    data = sliding_tm(
        seq,
        window=4,
        step=2,
        mv_conc=100.0,
        dna_conc=100.0,
    )
    assert len(data.values) > 0
    # Higher concentrations should lead to higher Tm values
    default_data = sliding_tm(seq, window=4, step=2)
    assert all(v1 > v2 for v1, v2 in zip(data.values, default_data.values, strict=True))


def test_analyze_tm_valid():
    seq = "ATCGATCGATCG"
    config = TmConfig(window_size=len(seq), step_size=1)
    result = analyze_tm(seq, config)
    assert isinstance(result, MeltingTemperatureResults)
    assert result.overall_tm is not None
    assert result.sliding_window_tm is not None
    assert result.lowest_tm is not None
    assert result.highest_tm is not None
    assert result.tm_range is not None


def test_analyze_tm_with_custom_config():
    seq = "ATCGATCGATCG"
    config = TmConfig(
        window_size=4,
        step_size=2,
        dna_conc=100.0,
        na_conc=100.0,
    )
    result = analyze_tm(seq, config)
    # Compare with default config but with adjusted window size
    default_config = TmConfig()
    default_config.window_size = len(seq)  # Set window size to sequence length
    default_result = analyze_tm(seq, default_config)
    assert result.overall_tm > default_result.overall_tm  # Higher concentrations -> higher Tm


def test_calculate_tm_validation_errors():
    with pytest.raises(ValueError, match="dna_conc must be > 0"):
        calculate_tm("ATCGATCG", dna_conc=0.0)
    with pytest.raises(ValueError, match="dna_conc must be > 0"):
        calculate_tm("ATCGATCG", dna_conc=-5.0)
    with pytest.raises(ValueError, match="Invalid nucleotide characters"):
        calculate_tm("ATCGXATCG")
    with pytest.raises(ValueError, match="Unknown tm_method"):
        calculate_tm("ATCGATCG", tm_method="invalid")
    with pytest.raises(ValueError, match="Unknown salt_corrections_method"):
        calculate_tm("ATCGATCG", salt_corrections_method="invalid")
    with pytest.raises(ValueError, match="Total cation concentration must be > 0"):
        calculate_tm("ATCGATCG", mv_conc=0.0, dv_conc=0.0, salt_corrections_method="santalucia")
    with pytest.raises(ValueError, match="Total cation concentration must be > 0"):
        calculate_tm("ATCGATCG", mv_conc=0.0, dv_conc=0.0, salt_corrections_method="schildkraut")
    with pytest.raises(ValueError, match="Total cation concentration must be > 0"):
        calculate_tm("ATCGATCG", mv_conc=0.0, dv_conc=0.0, salt_corrections_method="owczarzy")
    with pytest.raises(ValueError, match="Total cation concentration must be > 0"):
        calculate_tm("ACGT" * 20, mv_conc=0.0, dv_conc=0.0)


def test_calculate_tm_single_base_and_rna():
    assert calculate_tm("G") == 4.0
    assert calculate_tm("C") == 4.0
    assert calculate_tm("A") == 2.0
    assert calculate_tm("T") == 2.0
    assert calculate_tm("u") == 2.0

    # RNA U is normalized to T
    assert math.isclose(calculate_tm("AUGCAUGCAUGC"), calculate_tm("ATGCATGCATGC"), abs_tol=1e-12)


def test_calculate_tm_degenerate_n_bases():
    # Interior and terminal 'N' bases use average NN stack and average initiation terms
    tm_interior_n = calculate_tm("ATCGNATCG")
    tm_terminal_n = calculate_tm("NATCGATCGN")
    tm_at_flank = calculate_tm("AATCGATCGA")
    tm_gc_flank = calculate_tm("GATCGATCGC")
    assert math.isfinite(tm_interior_n)
    assert math.isfinite(tm_terminal_n)
    # Terminal N initiation lies between AT and GC terminal initiation
    assert tm_at_flank < tm_terminal_n < tm_gc_flank


def test_calculate_tm_methods_salts_cosolvents_and_dntp():
    seq = "CAGTCCAGTTCGAGTCAGTC"
    # Breslauer vs SantaLucia across all three salt corrections
    for method in ("santalucia", "breslauer"):
        for salt in ("owczarzy", "santalucia", "schildkraut"):
            tm_val = calculate_tm(seq, tm_method=method, salt_corrections_method=salt)
            assert 40.0 < tm_val < 80.0

    # dNTP chelation reduces free Mg2+ and lowers Tm relative to 0 mM dNTP
    tm_no_dntp = calculate_tm(seq, mv_conc=50.0, dv_conc=1.5, dntp_conc=0.0)
    tm_with_dntp = calculate_tm(seq, mv_conc=50.0, dv_conc=1.5, dntp_conc=0.8)
    tm_excess_dntp = calculate_tm(seq, mv_conc=50.0, dv_conc=1.5, dntp_conc=3.0)
    assert tm_no_dntp > tm_with_dntp > tm_excess_dntp

    # Marmur-Doty long duplex with DMSO and formamide cosolvents
    long_seq = "ACGT" * 25  # 100 bp (> default max_nn_length=60)
    tm_long = calculate_tm(long_seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0)
    tm_long_dmso = calculate_tm(long_seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0, dmso_conc=5.0, dmso_fact=0.6)
    tm_long_form = calculate_tm(long_seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0, formamide_conc=1.0)
    assert math.isclose(tm_long - tm_long_dmso, 3.0, abs_tol=1e-9)
    assert math.isclose(tm_long_form - tm_long, 0.453 * 0.5 - 2.88, abs_tol=1e-9)


def test_sliding_tm_and_swing_and_analyze_edge_cases():
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        sliding_tm("")
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        range_based_tm_swing("", parent_window=10, subwindow=2)
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        analyze_tm("")

    # Homogeneous parent window has zero swing; AT/GC mixed parent window has large swing
    mixed = "AAAAAAAAAA" + "GGGGGGGGGG"
    swing = range_based_tm_swing(mixed, parent_window=20, subwindow=10)
    assert len(swing.items) == 1
    assert swing.items[0].value > 20.0

    homo = "A" * 20
    homo_swing = range_based_tm_swing(homo, parent_window=20, subwindow=10)
    assert homo_swing.items[0].value == 0.0

    # Default config=None and 1-based indexing
    seq = "ATCGATCGATCGATCGATCGATCG"
    res_default = analyze_tm(seq)
    assert res_default.overall_tm is not None
    assert res_default.sliding_window_tm is not None
    assert res_default.sliding_window_tm.items[0].location.start == 0

    res_one = analyze_tm(seq, TmConfig(window_size=10, step_size=5, use_one_based_indexing=True))
    assert res_one.sliding_window_tm is not None
    assert res_one.sliding_window_tm.items[0].location.start == 1
    assert res_one.sliding_window_tm.items[0].location.end == 10
