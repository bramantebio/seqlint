# test_datamodel.py

import pytest

from seqlint.datamodel import (
    ComplexityResults,
    GCContentResults,
    HairpinAnalysisResults,
    MeltingTemperatureResults,
    MotifResults,
    RepeatResults,
    SequenceAnalysis,
)
from seqlint.datatypes import Location


def test_complexity_results_defaults():
    cr = ComplexityResults()
    assert cr.linguistic is None
    assert cr.kmer_linguistic is None


def test_gc_content_results_defaults():
    gc_res = GCContentResults()
    assert gc_res.overall_gc is None
    assert gc_res.windowed_gc is None


def test_hairpin_analysis_results_defaults():
    hr = HairpinAnalysisResults()
    assert hr.longest_hairpin_stem == 0
    assert hr.gc_richest_hairpin is None


def test_melting_temperature_results_defaults():
    tm_res = MeltingTemperatureResults()
    assert tm_res.overall_tm is None
    assert tm_res.sliding_window_tm is None


def test_motif_results_defaults():
    mr = MotifResults()
    assert mr.matches is None
    assert mr.g_quadruplexes is None


def test_repeat_results_defaults():
    rr = RepeatResults()
    assert rr.direct_repeats is None
    assert rr.inverted_repeats is None


def test_sequence_analysis_basic():
    seq = "ATCG"
    sa = SequenceAnalysis(sequence=seq)
    assert sa.sequence == seq
    assert sa.gc_content is not None
    assert sa.complexity is not None


def test_location_comparison():
    loc1 = Location(start=0, end=5)
    loc2 = Location(start=0, end=10)
    assert loc1 < loc2
    assert loc2 > loc1

    # Zero-length/point locations should now be allowed for forward strand
    point_loc = Location(start=5, end=5)
    assert point_loc.start == 5
    assert point_loc.end == 5

    # But forward strand locations with start > end should still be rejected
    with pytest.raises(ValueError):
        Location(start=10, end=5, strand=1)
