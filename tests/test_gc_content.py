# test_gc_content.py

import pytest

from seqlint.config import GCContentConfig
from seqlint.datamodel import GCContentResults
from seqlint.datatypes import Location
from seqlint.gc_content import (
    analyze_gc_content,
    at_skew,
    base_composition,
    calculate_region_gc_contents,
    gc_content,
    gc_skew,
    range_based_gc_swing,
)


def test_gc_content_whole_sequence():
    # Equal ATGC distribution
    seq = "ATGC"
    assert gc_content(seq) == 0.5  # 2/4 = 0.5

    # All GC
    seq = "GCGC"
    assert gc_content(seq) == 1.0  # 4/4 = 1.0

    # No GC
    seq = "ATAT"
    assert gc_content(seq) == 0.0  # 0/4 = 0.0


def test_gc_content_windowed():
    seq = "ATGCGCGC"  # Windows: ATGC|GCGC|GCGC
    result = gc_content(seq, window=4, step=2)
    assert len(result.values) == 3
    assert result.values[0] == 0.5  # First window: ATGC -> 2/4 = 0.5
    assert result.values[1] == 1.0  # Second window: GCGC -> 4/4 = 1.0
    assert result.values[2] == 1.0  # Third window: GCGC -> 4/4 = 1.0


def test_gc_content_empty():
    with pytest.raises(ValueError):
        gc_content("")


def test_gc_skew_whole_sequence():
    # Equal G and C -> skew = 0
    seq = "ATGC"
    assert gc_skew(seq) == 0.0

    # More G than C -> positive skew
    seq = "ATGG"
    assert gc_skew(seq) == 1.0  # (2-0)/(2+0) = 1.0

    # More C than G -> negative skew
    seq = "ATCC"
    assert gc_skew(seq) == -1.0  # (0-2)/(0+2) = -1.0


def test_gc_skew_windowed():
    seq = "ATGCGCGC"  # Windows: ATGC|GCGC|GCGC
    result = gc_skew(seq, window=4, step=2)
    assert len(result.values) == 3
    assert result.values[0] == 0.0  # First window: ATGC -> (1-1)/(1+1) = 0
    assert result.values[1] == 0.0  # Second window: GCGC -> (2-2)/(2+2) = 0
    assert result.values[2] == 0.0  # Third window: GCGC -> (2-2)/(2+2) = 0


def test_at_skew_whole_sequence():
    # Equal A and T -> skew = 0
    seq = "ATGC"
    assert at_skew(seq) == 0.0

    # More A than T -> positive skew
    seq = "AAGC"
    assert at_skew(seq) == 1.0  # (2-0)/(2+0) = 1.0

    # More T than A -> negative skew
    seq = "TTGC"
    assert at_skew(seq) == -1.0  # (0-2)/(0+2) = -1.0


def test_at_skew_windowed():
    seq = "AATTGGCC"  # Windows: AATT|TTGG|GGCC
    result = at_skew(seq, window=4, step=2)
    assert len(result.values) == 3
    assert result.values[0] == 0.0  # First window: AATT -> (2-2)/(2+2) = 0
    assert result.values[1] == -1.0  # Second window: TTGG -> (0-2)/(0+2) = -1
    assert result.values[2] == 0.0  # Third window: GGCC -> no A/T, returns 0


def test_base_composition_whole_sequence():
    # Equal distribution of bases
    seq = "ATGC"
    comp = base_composition(seq)
    assert comp["A"] == 0.25  # 1/4
    assert comp["T"] == 0.25  # 1/4
    assert comp["G"] == 0.25  # 1/4
    assert comp["C"] == 0.25  # 1/4

    # Uneven distribution
    seq = "AAGGC"
    comp = base_composition(seq)
    assert comp["A"] == 0.4  # 2/5
    assert comp["G"] == 0.4  # 2/5
    assert comp["C"] == 0.2  # 1/5
    assert comp["T"] == 0.0  # 0/5

    # No AT bases
    seq = "GGCC"
    comp = base_composition(seq)
    assert comp["G"] == 0.5  # 2/4
    assert comp["C"] == 0.5  # 2/4
    assert comp["A"] == 0.0  # 0/4
    assert comp["T"] == 0.0  # 0/4


def test_base_composition_windowed():
    seq = "ATGCGCGC"  # Windows: ATGC|GCGC|GCGC
    result = base_composition(seq, window=4, step=2)
    assert len(result.items) == 3

    # First window: ATGC
    first_window = result.items[0].value
    assert first_window["A"] == 0.25
    assert first_window["T"] == 0.25
    assert first_window["G"] == 0.25
    assert first_window["C"] == 0.25

    # Second window: GCGC
    second_window = result.items[1].value
    assert second_window["A"] == 0.0
    assert second_window["T"] == 0.0
    assert second_window["G"] == 0.5
    assert second_window["C"] == 0.5

    # Third window: GCGC
    third_window = result.items[2].value
    assert third_window["A"] == 0.0
    assert third_window["T"] == 0.0
    assert third_window["G"] == 0.5
    assert third_window["C"] == 0.5


def test_calculate_region_gc_contents_valid():
    seq = "ATGCGCGC"
    regions = [Location(start=0, end=4), Location(start=4, end=8)]
    gc_contents = calculate_region_gc_contents(seq, regions)
    assert len(gc_contents) == 2
    # GC contents are returned as tuples (location, gc_fraction) in [0.0, 1.0]
    assert 0 <= gc_contents[0][1] <= 1
    assert gc_contents[0][0].start == 0
    assert gc_contents[0][0].end == 4
    assert gc_contents[0][1] == 0.5

    assert 0 <= gc_contents[1][1] <= 1
    assert gc_contents[1][0].start == 4
    assert gc_contents[1][0].end == 8
    assert gc_contents[1][1] == 1.0


def test_analyze_gc_content_valid():
    seq = "ATGCGCGC"
    config = GCContentConfig(window_size=4)
    res = analyze_gc_content(seq, config)
    assert isinstance(res, GCContentResults)
    assert res.overall_gc is not None
    assert res.overall_gc == 0.75  # 6/8 = 0.75
    assert res.windowed_gc is not None
    assert res.windowed_gc_skew is not None
    assert res.windowed_at_skew is not None
    assert res.windowed_base_composition is not None


def test_analyze_gc_content_with_custom_config():
    seq = "ATGCGCGC"
    config = GCContentConfig(
        window_size=2,  # Smaller window
    )
    res = analyze_gc_content(seq, config)
    # Compare with a larger window size
    default_config = GCContentConfig(window_size=4)
    default_res = analyze_gc_content(seq, default_config)
    # With smaller window, we should have more data points
    assert len(res.windowed_gc.items) > len(default_res.windowed_gc.items)


def test_gc_module_empty_and_edge_cases():
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        gc_skew("")
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        at_skew("")
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        base_composition("")
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        range_based_gc_swing("", parent_window=10, subwindow=2)
    with pytest.raises(ValueError, match="sequence cannot be empty"):
        analyze_gc_content("")

    # Zero-length region returns 0.0 GC content
    empty_loc = Location(start=2, end=2)
    regions = calculate_region_gc_contents("ATGCGC", [empty_loc, Location(start=2, end=6)])
    assert regions == [(empty_loc, 0.0), (Location(start=2, end=6), 1.0)]

    # Default config=None
    seq = "ATGC" * 10
    res_default = analyze_gc_content(seq)
    assert res_default.overall_gc == 0.5
    assert res_default.windowed_gc is not None
    assert res_default.windowed_gc_swing is not None

    # window_size=0 skips windowed metrics and respects 1-based flag cleanly
    res_no_win = analyze_gc_content("ATGCGC", GCContentConfig(window_size=0))
    assert res_no_win.overall_gc == 4 / 6
    assert res_no_win.windowed_gc is None
    assert res_no_win.windowed_gc_swing is None

    res_no_win_one = analyze_gc_content("ATGCGC", GCContentConfig(window_size=0, use_one_based_indexing=True))
    assert res_no_win_one.overall_gc == 4 / 6
    assert res_no_win_one.windowed_gc is None

    # GC swing: pure AT + pure GC halves have swing == 1.0
    swing = range_based_gc_swing("AAAAGGGG", parent_window=8, subwindow=4)
    assert len(swing.items) == 1
    assert swing.items[0].value == 1.0


def test_rna_at_skew_and_base_composition():
    # Overall AU skew treats U equivalently to T
    assert at_skew("AUGC") == 0.0
    assert at_skew("AAGC") == 1.0
    assert at_skew("UUGC") == -1.0

    # Windowed AU skew
    windowed_skew = at_skew("AAUUGGCC", window=4, step=2)
    assert windowed_skew.values == [0.0, -1.0, 0.0]

    # Overall RNA base composition reports A/C/G/U keys
    comp = base_composition("AUGC")
    assert comp == {"A": 0.25, "C": 0.25, "G": 0.25, "U": 0.25}

    # Windowed RNA base composition keeps consistent A/C/G/U keys across all windows
    win_comp = base_composition("AUGCGCGC", window=4, step=2)
    assert win_comp.items[0].value == {"A": 0.25, "C": 0.25, "G": 0.25, "U": 0.25}
    assert win_comp.items[1].value == {"A": 0.0, "C": 0.5, "G": 0.5, "U": 0.0}

    # Mixed DNA/RNA input preserves both T and U without silently dropping either
    mixed_comp = base_composition("ATUGC")
    assert mixed_comp == {"A": 0.2, "C": 0.2, "G": 0.2, "T": 0.2, "U": 0.2}
    assert at_skew("ATUGC") == pytest.approx((1 - 2) / 3)

    # Full analyze_gc_content works cleanly on RNA
    rna_res = analyze_gc_content("AUGCGCGC", GCContentConfig(window_size=4, step_size=2))
    assert rna_res.overall_gc == 0.75
    assert rna_res.at_skew == 0.0
    assert rna_res.base_composition == {"A": 0.125, "C": 0.375, "G": 0.375, "U": 0.125}
