"""Enumerations for sequence analysis options and reference organisms."""

from __future__ import annotations

from enum import Enum, Flag, auto


class AnalysisOption(Flag):
    """Bitwise flags indicating which analyses to run."""

    COMPLEXITY = auto()
    GC_CONTENT = auto()
    MELTING_TEMP = auto()
    MOTIFS = auto()
    REPEATS = auto()
    HAIRPINS = auto()
    ORFS = auto()

    # "ALL" is the union of all individual options
    ALL = COMPLEXITY | GC_CONTENT | MELTING_TEMP | MOTIFS | REPEATS | HAIRPINS | ORFS


class ReferenceOrganism(str, Enum):
    """Reference organisms with bundled codon usage tables in ``python-codon-tables``.

    Values match the canonical ``python-codon-tables`` table identifiers and align
    with ``seqopt`` so both packages interoperate seamlessly.
    """

    B_SUBTILIS = "b_subtilis_1423"
    C_ELEGANS = "c_elegans_6239"
    D_MELANOGASTER = "d_melanogaster_7227"
    E_COLI = "e_coli_316407"
    G_GALLUS = "g_gallus_9031"
    H_SAPIENS = "h_sapiens_9606"
    M_MUSCULUS = "m_musculus_10090"
    M_MUSCULUS_DOMESTICUS = "m_musculus_domesticus_10092"
    S_CEREVISIAE = "s_cerevisiae_4932"
