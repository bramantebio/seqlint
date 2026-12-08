"""Configuration models for all seqlint sequence analyses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from seqlint.enums import ReferenceOrganism


class ComplexityConfig(BaseModel):
    """Configuration for sequence complexity analysis."""

    kmer_size: int = Field(default=4)
    window_size: int = Field(default=20)
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )


class GCContentConfig(BaseModel):
    """Configuration for GC content and skew analysis."""

    window_size: int = Field(default=20)
    step_size: int = Field(default=1)
    subwindow_fraction: float = Field(default=0.2)
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )


class TmConfig(BaseModel):
    """Configuration for nearest-neighbor melting temperature calculations.

    All ion and reagent concentrations are in mM except ``dna_conc`` (nM) and
    ``dmso_conc`` (% v/v) and ``formamide_conc`` (mol/L).
    """

    dna_conc: float = Field(default=50.0)  # Total DNA concentration in nM
    na_conc: float = Field(default=50.0)  # Na+ concentration in mM
    k_conc: float = Field(default=0.0)  # K+ concentration in mM
    tris_conc: float = Field(default=0.0)  # Tris buffer concentration in mM
    mg_conc: float = Field(default=1.5)  # Mg2+ concentration in mM
    dntp_conc: float = Field(default=0.6)  # dNTP concentration in mM
    dmso_conc: float = Field(default=0.0)  # DMSO % (v/v)
    dmso_fact: float = Field(default=0.6)  # °C per % DMSO
    formamide_conc: float = Field(default=0.0)  # Formamide concentration in mol/L
    max_nn_length: int = Field(default=60)
    salt_correction: Literal["owczarzy", "santalucia", "schildkraut"] = Field(default="owczarzy")
    tm_method: Literal["santalucia", "breslauer"] = Field(default="santalucia")
    step_size: int = Field(default=1)
    window_size: int = Field(default=20)
    subwindow_fraction: float = Field(default=0.2)
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )

    @property
    def total_monovalent(self) -> float:
        """Effective monovalent cation concentration (mM), counting Tris as half-protonated."""
        return self.na_conc + self.k_conc + (self.tris_conc / 2.0)


class RepeatConfig(BaseModel):
    """Configuration for direct, inverted, tandem, terminal, and palindromic repeat detection."""

    min_repeat_length: int = Field(default=6)
    tandem_max_gap: int = Field(default=5)
    terminal_length: int = Field(default=60)
    find_maximal: bool = Field(default=True)
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )


class HairpinConfig(BaseModel):
    """Configuration for pure-Python thermodynamic DNA hairpin analysis."""

    window_size: int = Field(default=100, description="Local window size (nt) for scanning hairpins")
    min_hairpin_length: int = Field(default=10, description="Minimum total hairpin span (2*stem + loop) in nt")
    min_stem_length: int = Field(default=4, description="Minimum complementary stem length in base pairs")
    min_loop_length: int = Field(default=3, description="Minimum unpaired loop length in nt")
    max_loop_length: int = Field(default=12, description="Maximum unpaired loop length in nt")
    max_delta_g: float = Field(default=0.0, description="Maximum ΔG (kcal/mol) to report a hairpin as stable")
    temp_c: float = Field(default=37.0, description="Temperature (°C) for ΔG evaluation")
    na_conc: float = Field(default=50.0, description="Monovalent salt [Na+] concentration (mM) for ΔG correction")
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )


class MotifConfig(BaseModel):
    """Configuration for motif, G-quadruplex, i-motif, homopolymer, and STR detection."""

    min_homopolymer_length: int = Field(default=5)
    motif_length: int = Field(default=2)
    min_repeats: int = Field(default=3)
    min_str_unit_length: int = Field(default=2)
    max_str_unit_length: int = Field(default=6)
    min_str_repeats: int = Field(default=3)
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )


class ORFConfig(BaseModel):
    """Configuration for Open Reading Frame (ORF) discovery, filtering, and CAI scoring."""

    remove_internal: bool = Field(default=False)
    min_nt_length: int = Field(default=0, description="Minimum nucleotide length of the ORF")
    only_longest_per_stop: bool = Field(
        default=True, description="Whether to keep only the longest ORF for each stop codon position"
    )
    strand: int | None = Field(default=None)  # None = both strands, 1 = forward, -1 = reverse
    codon_table: ReferenceOrganism | str = Field(default=ReferenceOrganism.E_COLI)
    calculate_cai: bool = Field(default=False)
    use_one_based_indexing: bool = Field(
        default=False,
        description="If True, all position values in results will be converted to 1-based indexing",
    )


class SeqlintConfig(BaseModel):
    """Top-level configuration bundle for ``analyze_sequence`` and ``analyze_sequence_properties``."""

    complexity_config: ComplexityConfig = Field(default_factory=ComplexityConfig)
    gc_content_config: GCContentConfig = Field(default_factory=GCContentConfig)
    tm_config: TmConfig = Field(default_factory=TmConfig)
    repeat_config: RepeatConfig = Field(default_factory=RepeatConfig)
    hairpin_config: HairpinConfig = Field(default_factory=HairpinConfig)
    motif_config: MotifConfig = Field(default_factory=MotifConfig)
    orf_config: ORFConfig = Field(default_factory=ORFConfig)
    use_one_based_indexing: bool = Field(
        default=False,
        description=(
            "If True, all position values in results will be converted from Python-style "
            "(0-based, half-open [start, end) intervals) to bioinformatics-style "
            "(1-based, closed [start, end] intervals)"
        ),
    )
