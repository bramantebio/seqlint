"""Result models returned by seqlint analysis functions."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from seqlint.config import TmConfig
from seqlint.datatypes import (
    ORF,
    DirectRepeat,
    HairpinMatch,
    InvertedRepeat,
    LocalFoldWithHairpins,
    MotifMatch,
    Palindrome,
    WindowedData,
)
from seqlint.indexing import IndexConvertibleMixin


class ComplexityResults(BaseModel, IndexConvertibleMixin):
    """Results from global and sliding-window sequence complexity analysis."""

    linguistic: float | None = None
    kmer_linguistic: float | None = None
    shannon: float | None = None
    lempel_ziv: float | None = None
    z_complexity: float | None = None

    windowed_kmer_complexity: WindowedData[float] | None = Field(
        default=None, description="k-mer linguistic complexity in sliding windows"
    )
    windowed_shannon_entropy: WindowedData[float] | None = Field(
        default=None, description="Shannon entropy in sliding windows"
    )
    windowed_z_complexity: WindowedData[float] | None = Field(
        default=None, description="Z-complexity in sliding windows"
    )


class GCContentResults(BaseModel, IndexConvertibleMixin):
    """Results from GC content, skew, and base composition analysis."""

    overall_gc: float | None = None
    gc_skew: float | None = None
    at_skew: float | None = None
    base_composition: dict[str, float] | None = None

    windowed_gc: WindowedData[float] | None = None
    windowed_gc_skew: WindowedData[float] | None = None
    windowed_at_skew: WindowedData[float] | None = None
    windowed_gc_swing: WindowedData[float] | None = None
    windowed_base_composition: WindowedData[dict[str, float]] | None = None


class MotifResults(BaseModel, IndexConvertibleMixin):
    """Results from motif, G-quadruplex, i-motif, homopolymer, and STR detection."""

    matches: list[MotifMatch] | None = None
    g_quadruplexes: list[MotifMatch] | None = None
    i_motifs: list[MotifMatch] | None = None
    homopolymer_runs: dict[str, list[MotifMatch]] | None = None
    motif_runs: list[MotifMatch] | None = None
    short_tandem_repeats: list[MotifMatch] | None = None


class RepeatResults(BaseModel, IndexConvertibleMixin):
    """Results from direct, inverted, palindromic, tandem, and terminal repeat detection."""

    direct_repeats: list[DirectRepeat] | None = None
    inverted_repeats: list[InvertedRepeat] | None = None
    palindromes: list[Palindrome] | None = None
    tandem_repeats: list[DirectRepeat] | None = None
    terminal_repeats: list[DirectRepeat] | None = None


class MeltingTemperatureResults(BaseModel, IndexConvertibleMixin):
    """Results from overall and sliding-window melting temperature analysis."""

    overall_tm: float | None = None
    lowest_tm: float | None = None
    highest_tm: float | None = None
    tm_range: float | None = None

    sliding_window_tm: WindowedData[float] | None = None
    windowed_tm_swing: WindowedData[float] | None = None


class HairpinAnalysisResults(BaseModel, IndexConvertibleMixin):
    """Thermodynamic hairpin analysis results across local sequence windows."""

    local_folds: list[LocalFoldWithHairpins] = Field(default_factory=list)

    @property
    def all_hairpins(self) -> list[HairpinMatch]:
        """Deduplicated list of all hairpins across all local windows."""
        seen: set[HairpinMatch] = set()
        results: list[HairpinMatch] = []
        for fold in self.local_folds:
            for h in fold.hairpins:
                if h not in seen:
                    seen.add(h)
                    results.append(h)
        return results

    @property
    def longest_hairpin_stem(self) -> int:
        """Maximum stem length (in base pairs) among detected hairpins."""
        return max((h.stem_length for h in self.all_hairpins), default=0)

    @property
    def gc_richest_hairpin(self) -> HairpinMatch | None:
        """Hairpin with the highest GC content, or ``None`` if no hairpins were found."""
        hairpins = self.all_hairpins
        return max(hairpins, key=lambda h: h.gc_content) if hairpins else None

    @property
    def most_stable_hairpin(self) -> HairpinMatch | None:
        """Thermodynamically most stable hairpin (lowest ΔG), or ``None`` if none found."""
        hairpins = self.all_hairpins
        return min(hairpins, key=lambda h: h.delta_g) if hairpins else None

    @property
    def min_delta_g(self) -> float:
        """Minimum ΔG (kcal/mol) across all detected hairpins (0.0 if none found)."""
        hairpins = self.all_hairpins
        return min((h.delta_g for h in hairpins), default=0.0)


class SequenceAnalysis(BaseModel, IndexConvertibleMixin):
    """Unified result container returned by ``analyze_sequence`` and ``analyze_sequence_properties``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    sequence: str
    complexity: ComplexityResults = Field(default_factory=ComplexityResults)
    gc_content: GCContentResults = Field(default_factory=GCContentResults)
    motifs: MotifResults = Field(default_factory=MotifResults)
    repeats: RepeatResults = Field(default_factory=RepeatResults)
    melting_temperature: MeltingTemperatureResults = Field(default_factory=MeltingTemperatureResults)
    tm_config: TmConfig | None = None
    analysis_errors: list[str] | None = None
    hairpin_analysis: HairpinAnalysisResults | None = None
    orfs: list[ORF] = Field(default_factory=list)
    orf_cai_values: dict[int, float] = Field(default_factory=dict)
