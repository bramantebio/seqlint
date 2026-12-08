"""Unified top-level sequence analysis entry points."""

from __future__ import annotations

from seqlint.complexity import analyze_complexity
from seqlint.config import SeqlintConfig
from seqlint.datamodel import SequenceAnalysis
from seqlint.enums import AnalysisOption
from seqlint.gc_content import analyze_gc_content
from seqlint.hairpin import analyze_local_hairpins
from seqlint.melting_temp import analyze_tm
from seqlint.motifs import analyze_motifs
from seqlint.orfs import analyze_orfs
from seqlint.repeats import analyze_repeats

_STRING_TO_FLAG = {
    "complexity": AnalysisOption.COMPLEXITY,
    "gc": AnalysisOption.GC_CONTENT,
    "tm": AnalysisOption.MELTING_TEMP,
    "motifs": AnalysisOption.MOTIFS,
    "repeats": AnalysisOption.REPEATS,
    "hairpins": AnalysisOption.HAIRPINS,
    "orfs": AnalysisOption.ORFS,
    "all": AnalysisOption.ALL,
}


def parse_analysis_strings(strings: list[str]) -> AnalysisOption:
    """Convert analysis names (e.g. ``["complexity", "gc"]``) into ``AnalysisOption`` flags."""
    if not strings:
        return AnalysisOption.ALL

    lowered = [s.lower() for s in strings]
    if "all" in lowered:
        return AnalysisOption.ALL

    selected = AnalysisOption(0)
    for s in lowered:
        if s not in _STRING_TO_FLAG:
            raise ValueError(f"Unknown analysis option '{s}'")
        selected |= _STRING_TO_FLAG[s]

    return selected


def _zero_based_config(config: SeqlintConfig) -> SeqlintConfig:
    """Return a deep copy of ``config`` with all subconfigs set to 0-based indexing."""
    copy = config.model_copy(deep=True)
    copy.use_one_based_indexing = False
    copy.complexity_config.use_one_based_indexing = False
    copy.gc_content_config.use_one_based_indexing = False
    copy.tm_config.use_one_based_indexing = False
    copy.repeat_config.use_one_based_indexing = False
    copy.hairpin_config.use_one_based_indexing = False
    copy.motif_config.use_one_based_indexing = False
    copy.orf_config.use_one_based_indexing = False
    return copy


def analyze_sequence_properties(
    sequence: str,
    config: SeqlintConfig | None = None,
    analyses: list[str] | None = None,
) -> SequenceAnalysis:
    """Analyze physicochemical sequence properties (excludes biological ORF detection)."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    if config is None:
        config = SeqlintConfig()

    want_one_based = config.use_one_based_indexing
    work_cfg = _zero_based_config(config)

    if analyses is None:
        property_flags = AnalysisOption.ALL & ~AnalysisOption.ORFS
    else:
        property_flags = parse_analysis_strings(analyses) & ~AnalysisOption.ORFS

    analysis = SequenceAnalysis(sequence=sequence)

    if AnalysisOption.COMPLEXITY in property_flags:
        analysis.complexity = analyze_complexity(sequence, work_cfg.complexity_config)

    if AnalysisOption.GC_CONTENT in property_flags:
        analysis.gc_content = analyze_gc_content(sequence, work_cfg.gc_content_config)

    if AnalysisOption.MELTING_TEMP in property_flags:
        analysis.melting_temperature = analyze_tm(sequence, work_cfg.tm_config)
        analysis.tm_config = work_cfg.tm_config

    if AnalysisOption.MOTIFS in property_flags:
        analysis.motifs = analyze_motifs(sequence, work_cfg.motif_config)

    if AnalysisOption.REPEATS in property_flags:
        analysis.repeats = analyze_repeats(sequence, work_cfg.repeat_config)

    if AnalysisOption.HAIRPINS in property_flags:
        analysis.hairpin_analysis = analyze_local_hairpins(sequence, work_cfg.hairpin_config)

    return analysis.to_one_based() if want_one_based else analysis


def analyze_sequence(
    sequence: str,
    config: SeqlintConfig | None = None,
    analyses: list[str] | None = None,
) -> SequenceAnalysis:
    """Run all requested sequence property and ORF analyses on ``sequence``."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    if config is None:
        config = SeqlintConfig()

    want_one_based = config.use_one_based_indexing
    work_cfg = _zero_based_config(config)
    analysis_flags = parse_analysis_strings(analyses or [])

    analysis = analyze_sequence_properties(sequence, work_cfg, analyses)

    if AnalysisOption.ORFS in analysis_flags:
        analysis.orfs = analyze_orfs(sequence, work_cfg.orf_config)
        analysis.orf_cai_values = {i: orf.cai for i, orf in enumerate(analysis.orfs) if orf.cai is not None}

    return analysis.to_one_based() if want_one_based else analysis
