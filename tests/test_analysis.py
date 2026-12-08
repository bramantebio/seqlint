# test_analysis.py

import pytest

from seqlint.analysis import analyze_sequence, analyze_sequence_properties, parse_analysis_strings
from seqlint.config import ORFConfig, SeqlintConfig
from seqlint.datamodel import SequenceAnalysis
from seqlint.enums import AnalysisOption
from seqlint.orfs import analyze_orfs


@pytest.fixture
def global_config():
    config = SeqlintConfig()
    config.gc_content_config.window_size = 4
    config.tm_config.window_size = 4
    return config


def test_analyze_sequence_valid(global_config):
    seq = "ATCGATCGATCG" * 10
    result = analyze_sequence(seq, global_config)
    assert isinstance(result, SequenceAnalysis)
    assert result.gc_content is not None
    assert result.melting_temperature is not None
    assert result.complexity is not None
    assert result.repeats is not None
    assert result.motifs is not None


def test_analyze_sequence_empty(global_config):
    with pytest.raises(ValueError):
        analyze_sequence("", global_config)


def test_analyze_sequence_properties():
    """Test that analyze_sequence_properties works as expected."""
    seq = "ATCGATCGATCG" * 10
    result = analyze_sequence_properties(seq)

    # Check that we have sequence property results
    assert isinstance(result, SequenceAnalysis)
    assert result.gc_content is not None
    assert result.melting_temperature is not None
    assert result.complexity is not None
    assert result.repeats is not None
    assert result.motifs is not None

    # Verify that ORFs are not included
    assert result.orfs == []


def test_analyze_orfs():
    """Test that analyze_orfs works as expected."""
    # This sequence has a clear ORF: ATG...TGA
    seq = "ATCGATCGATCGATGCAGTCGTGA"
    config = ORFConfig(min_nt_length=0)  # Use 0 for test sequences which are short
    result = analyze_orfs(seq, config)

    # Verify we got ORF results
    assert len(result) > 0
    assert result[0].start >= 0
    assert result[0].stop > result[0].start
    assert result[0].sequence.startswith("ATG")


def test_integration_analyze_sequence():
    """Test that analyze_sequence correctly integrates both types of analysis."""
    # This sequence has a clear ORF: ATG...TGA
    seq = "ATCGATCGATCGATGCAGTCGTGA"

    # Create a config with a minimum nucleotide length of 0 for short test sequences
    config = SeqlintConfig(orf_config=ORFConfig(min_nt_length=0))
    result = analyze_sequence(seq, config=config)

    # Check sequence properties
    assert result.gc_content is not None
    assert result.melting_temperature is not None
    assert result.complexity is not None

    # Check ORF analysis
    assert len(result.orfs) > 0


def test_selective_analysis():
    """Test that we can selectively run only certain analyses."""
    seq = "ATCGATCGATCGATGCAGTCGTGA"

    # Create a config with a minimum nucleotide length of 0 for short test sequences
    config = SeqlintConfig(orf_config=ORFConfig(min_nt_length=0))

    # Run only GC content analysis
    gc_only = analyze_sequence(seq, analyses=["gc"], config=config)
    assert gc_only.gc_content.overall_gc is not None  # GC content should be analyzed
    # When an analysis isn't selected, all its fields should be None
    assert gc_only.complexity.linguistic is None
    assert gc_only.complexity.shannon is None
    assert gc_only.orfs == []

    # Run only ORF analysis
    orfs_only = analyze_sequence(seq, analyses=["orfs"], config=config)
    assert orfs_only.gc_content.overall_gc is None  # GC content should not be analyzed
    assert orfs_only.complexity.linguistic is None
    assert len(orfs_only.orfs) > 0  # But ORFs should be found


def test_parse_analysis_strings_and_defaults():
    assert parse_analysis_strings([]) == AnalysisOption.ALL
    assert parse_analysis_strings(["gc", "ALL"]) == AnalysisOption.ALL
    assert parse_analysis_strings(["GC", "tm"]) == (AnalysisOption.GC_CONTENT | AnalysisOption.MELTING_TEMP)
    with pytest.raises(ValueError, match="Unknown analysis option"):
        parse_analysis_strings(["gc", "not_a_real_option"])

    with pytest.raises(ValueError, match="sequence cannot be empty"):
        analyze_sequence_properties("")

    # analyze_sequence with config=None and explicit analyses=["all"]
    seq = "ATCGATCGATCGATGCAGTCGTGA" * 2
    res = analyze_sequence(seq, analyses=["all"])
    assert res.gc_content.overall_gc is not None
    assert res.melting_temperature.overall_tm is not None
    assert res.complexity.linguistic is not None
    assert res.hairpin_analysis is not None
    assert len(res.orfs) > 0

    # analyze_sequence_properties masks out ORFs even if requested
    props = analyze_sequence_properties(seq, analyses=["gc", "orfs"])
    assert props.gc_content.overall_gc is not None
    assert props.orfs == []
