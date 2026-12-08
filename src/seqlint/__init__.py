"""seqlint: Fast, pure-Python DNA sequence analysis (with DNA/RNA support for GC, ORFs, and CAI).

By default, all coordinates use Python-style 0-based half-open intervals ``[start, end)``.
Set ``use_one_based_indexing=True`` on any config (or call ``.to_one_based()`` on any result)
for bioinformatics-style 1-based closed intervals ``[start, end]``.
"""

from seqlint.analysis import analyze_sequence, analyze_sequence_properties
from seqlint.complexity import analyze_complexity
from seqlint.config import (
    ComplexityConfig,
    GCContentConfig,
    HairpinConfig,
    MotifConfig,
    ORFConfig,
    RepeatConfig,
    SeqlintConfig,
    TmConfig,
)
from seqlint.datamodel import (
    ComplexityResults,
    GCContentResults,
    HairpinAnalysisResults,
    MeltingTemperatureResults,
    MotifResults,
    RepeatResults,
    SequenceAnalysis,
)
from seqlint.datatypes import (
    ORF,
    CodonEntry,
    DirectRepeat,
    HairpinMatch,
    InvertedRepeat,
    LocalFoldWithHairpins,
    Location,
    MotifMatch,
    Palindrome,
    WindowedData,
    WindowedValue,
)
from seqlint.enums import AnalysisOption, ReferenceOrganism
from seqlint.gc_content import analyze_gc_content
from seqlint.hairpin import analyze_local_hairpins, estimate_hairpin_delta_g
from seqlint.indexing import IndexConvertibleMixin
from seqlint.melting_temp import analyze_tm, calculate_tm
from seqlint.motifs import analyze_motifs, find_motifs
from seqlint.orfs import analyze_orfs, calculate_cai, calculate_orf_cai, filter_orfs, find_orfs
from seqlint.repeats import analyze_repeats

__version__ = "0.1.0"

default_config = SeqlintConfig(use_one_based_indexing=False)

__all__ = [
    "__version__",
    # Core data structures
    "Location",
    "WindowedValue",
    "WindowedData",
    "DirectRepeat",
    "InvertedRepeat",
    "Palindrome",
    "HairpinMatch",
    "LocalFoldWithHairpins",
    "MotifMatch",
    "CodonEntry",
    "ORF",
    "IndexConvertibleMixin",
    # Enums
    "AnalysisOption",
    "ReferenceOrganism",
    # Configuration
    "SeqlintConfig",
    "default_config",
    "ComplexityConfig",
    "GCContentConfig",
    "HairpinConfig",
    "MotifConfig",
    "RepeatConfig",
    "TmConfig",
    "ORFConfig",
    # Result types
    "ComplexityResults",
    "GCContentResults",
    "HairpinAnalysisResults",
    "MeltingTemperatureResults",
    "MotifResults",
    "RepeatResults",
    "SequenceAnalysis",
    # Analysis functions
    "analyze_complexity",
    "analyze_gc_content",
    "analyze_local_hairpins",
    "estimate_hairpin_delta_g",
    "analyze_tm",
    "calculate_tm",
    "analyze_motifs",
    "analyze_repeats",
    "analyze_sequence",
    "analyze_sequence_properties",
    "analyze_orfs",
    "find_motifs",
    # ORF & CAI functions
    "find_orfs",
    "filter_orfs",
    "calculate_cai",
    "calculate_orf_cai",
]
