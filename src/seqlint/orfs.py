"""Open Reading Frame (ORF) discovery, translation, filtering, and CAI calculation."""

from __future__ import annotations

import bisect
import math
from functools import cache

import python_codon_tables as pct

from seqlint.config import ORFConfig
from seqlint.datatypes import ORF, CodonEntry
from seqlint.enums import ReferenceOrganism
from seqlint.utils import convert_dna_to_rna, convert_rna_to_dna, is_rna_sequence, reverse_complement

#: Default codon usage table identifier (E. coli K-12).
DEFAULT_TABLE: str = ReferenceOrganism.E_COLI.value
START_CODON: str = "ATG"
STOP_CODONS: frozenset[str] = frozenset({"TAA", "TAG", "TGA"})

# Convenience aliases mapping short/common names to canonical python-codon-tables IDs.
_TABLE_ALIASES: dict[str, str] = {
    "b_subtilis": ReferenceOrganism.B_SUBTILIS.value,
    "c_elegans": ReferenceOrganism.C_ELEGANS.value,
    "d_melanogaster": ReferenceOrganism.D_MELANOGASTER.value,
    "e_coli": ReferenceOrganism.E_COLI.value,
    "g_gallus": ReferenceOrganism.G_GALLUS.value,
    "h_sapiens": ReferenceOrganism.H_SAPIENS.value,
    "human": ReferenceOrganism.H_SAPIENS.value,
    "m_musculus": ReferenceOrganism.M_MUSCULUS.value,
    "m_musculus_domesticus": ReferenceOrganism.M_MUSCULUS_DOMESTICUS.value,
    "mouse": ReferenceOrganism.M_MUSCULUS.value,
    "s_cerevisiae": ReferenceOrganism.S_CEREVISIAE.value,
    "yeast": ReferenceOrganism.S_CEREVISIAE.value,
    "standard": ReferenceOrganism.E_COLI.value,
}


def resolve_codon_table_name(table_name: ReferenceOrganism | str) -> str:
    """Resolve a ``ReferenceOrganism`` enum, table name, or short alias to a canonical table ID.

    Note:
        The ``"standard"`` alias resolves to *E. coli* K-12 (``"e_coli_316407"``),
        which provides the standard genetic code for translation and *E. coli*
        codon usage frequencies for CAI. Specify an explicit ``ReferenceOrganism``
        when computing CAI for another host species.

    Raises:
        ValueError: If ``table_name`` does not correspond to a bundled ``python-codon-tables`` table.
    """
    if isinstance(table_name, ReferenceOrganism):
        return table_name.value

    available = set(pct.available_codon_tables_names)
    if table_name in available:
        return table_name

    lowered = table_name.lower()
    if lowered in _TABLE_ALIASES:
        return _TABLE_ALIASES[lowered]

    raise ValueError(
        f"Unknown codon table '{table_name}'. Available tables: {sorted(available)} (or ReferenceOrganism members)."
    )


@cache
def _cached_codon_table(resolved_name: str) -> dict[str, dict[str, float]]:
    raw: dict[str, dict[str, float]] = pct.get_codons_table(resolved_name)
    return {aa: dict(codons) for aa, codons in raw.items()}


def get_codon_table(table_name: ReferenceOrganism | str = DEFAULT_TABLE) -> dict[str, dict[str, float]]:
    """Return a fresh copy of the codon frequency table ``{amino_acid: {codon: fraction}}`` for ``table_name``.

    Mutating the returned dictionary does not affect internal caches. Note that the
    ``"standard"`` alias maps to *E. coli* K-12 (``"e_coli_316407"``), using the
    standard genetic code for translation and *E. coli* codon usage frequencies for CAI.
    """
    resolved = resolve_codon_table_name(table_name)
    cached = _cached_codon_table(resolved)
    return {aa: dict(codons) for aa, codons in cached.items()}


@cache
def _codon_to_aa_map(resolved_name: str) -> dict[str, str]:
    table = _cached_codon_table(resolved_name)
    return {codon: aa for aa, codons in table.items() for codon in codons}


@cache
def _relative_adaptiveness_table(resolved_name: str) -> dict[str, float]:
    """Compute relative adaptiveness ``w(codon) = f(codon) / max_synonymous f`` (excluding stops)."""
    table = _cached_codon_table(resolved_name)
    weights: dict[str, float] = {}
    for aa, codons in table.items():
        if aa == "*":
            continue
        peak = max(codons.values())
        for codon, freq in codons.items():
            weights[codon] = (freq / peak) if peak > 0.0 else 0.0
    return weights


def translate_dna_to_aa(sequence: str, table_name: ReferenceOrganism | str = DEFAULT_TABLE) -> str:
    """Translate a DNA or RNA sequence into an amino acid string.

    Incomplete trailing codons are ignored; codons containing ambiguous bases
    (e.g. ``N``) translate to ``X``; stop codons translate to ``*``.
    """
    dna_sequence = convert_rna_to_dna(sequence) if is_rna_sequence(sequence) else sequence.upper()
    codon_map = _codon_to_aa_map(resolve_codon_table_name(table_name))

    valid_len = len(dna_sequence) - (len(dna_sequence) % 3)
    return "".join(codon_map.get(dna_sequence[i : i + 3], "X") for i in range(0, valid_len, 3))


def create_codon_entries(orf_seq: str, aa_seq: str) -> list[CodonEntry]:
    """Create per-codon ``CodonEntry`` records relative to the start of an ORF."""
    codon_entries: list[CodonEntry] = []
    for aa_idx, nuc_idx in enumerate(range(0, len(orf_seq), 3)):
        if nuc_idx + 3 <= len(orf_seq):
            curr_codon = orf_seq[nuc_idx : nuc_idx + 3]
            aa = aa_seq[aa_idx] if aa_idx < len(aa_seq) else "X"
            codon_entries.append(
                CodonEntry(
                    aa_index=aa_idx,
                    nucleotide_index=nuc_idx,
                    codon=curr_codon,
                    amino_acid=aa,
                )
            )
    return codon_entries


def find_orfs_in_one_strand(
    sequence: str,
    strand: int = 1,
    table_name: ReferenceOrganism | str = DEFAULT_TABLE,
) -> list[ORF]:
    """Find all ATG-to-stop Open Reading Frames across all 3 reading frames on one strand."""
    if is_rna_sequence(sequence):
        dna_sequence = convert_rna_to_dna(sequence)
        is_rna = True
    else:
        dna_sequence = sequence.upper()
        is_rna = False

    resolved_table = resolve_codon_table_name(table_name)
    orfs: list[ORF] = []

    for frame in range(3):
        start_positions: list[int] = []
        stop_positions: list[int] = []

        for i in range(frame, len(dna_sequence) - 2, 3):
            codon = dna_sequence[i : i + 3]
            if codon == START_CODON:
                start_positions.append(i)
            elif codon in STOP_CODONS:
                stop_positions.append(i)

        for start_pos in start_positions:
            idx = bisect.bisect_right(stop_positions, start_pos)
            if idx < len(stop_positions):
                stop_pos = stop_positions[idx]
                orf_seq = dna_sequence[start_pos : stop_pos + 3]
                aa_seq = translate_dna_to_aa(orf_seq, resolved_table)
                final_seq = convert_dna_to_rna(orf_seq) if is_rna else orf_seq
                codon_entries = create_codon_entries(final_seq, aa_seq)

                if strand == -1:
                    orig_end = len(dna_sequence) - start_pos
                    orig_start = len(dna_sequence) - (stop_pos + 3)
                    orfs.append(
                        ORF.from_positions(
                            start=orig_start,
                            stop=orig_end,
                            length=len(orf_seq),
                            sequence=final_seq,
                            amino_acid_sequence=aa_seq,
                            strand=strand,
                            reading_frame=frame,
                            codon_entries=codon_entries,
                        )
                    )
                else:
                    orfs.append(
                        ORF.from_positions(
                            start=start_pos,
                            stop=stop_pos + 3,
                            length=len(orf_seq),
                            sequence=final_seq,
                            amino_acid_sequence=aa_seq,
                            strand=strand,
                            reading_frame=frame,
                            codon_entries=codon_entries,
                        )
                    )

    return orfs


def find_orfs(
    sequence: str,
    strand: int | None = None,
    table_name: ReferenceOrganism | str = DEFAULT_TABLE,
) -> list[ORF]:
    """Find all ORFs in a DNA or RNA sequence on forward (1), reverse (-1), or both (None) strands."""
    if not sequence:
        return []

    is_rna = is_rna_sequence(sequence)
    dna_seq = convert_rna_to_dna(sequence) if is_rna else sequence.upper()

    def _find_reverse() -> list[ORF]:
        rc_dna = reverse_complement(dna_seq)
        rc_input = convert_dna_to_rna(rc_dna) if is_rna else rc_dna
        return find_orfs_in_one_strand(rc_input, strand=-1, table_name=table_name)

    if strand == 1:
        return find_orfs_in_one_strand(sequence, strand=1, table_name=table_name)
    if strand == -1:
        return _find_reverse()

    forward_orfs = find_orfs_in_one_strand(sequence, strand=1, table_name=table_name)
    reverse_orfs = _find_reverse()
    return forward_orfs + reverse_orfs


def filter_orfs(
    orfs: list[ORF],
    remove_internal: bool = False,
    min_nt_length: int = 0,
    only_longest_per_stop: bool = True,
) -> list[ORF]:
    """Filter ORFs by minimum length, longest-per-stop-codon, and containment."""
    filtered = list(orfs)

    if min_nt_length > 0:
        filtered = [orf for orf in filtered if orf.length >= min_nt_length]

    if only_longest_per_stop:
        # On the forward strand, the stop codon is at `orf.stop`; on the reverse
        # strand (where coordinates still satisfy start <= end), the stop codon
        # lies at `orf.start`.
        stop_groups: dict[tuple[int, int, int], ORF] = {}
        for orf in filtered:
            stop_anchor = orf.stop if orf.strand == 1 else orf.start
            key = (stop_anchor, orf.strand, orf.reading_frame)
            if key not in stop_groups or orf.length > stop_groups[key].length:
                stop_groups[key] = orf
        filtered = list(stop_groups.values())

    if not remove_internal:
        return filtered

    forward_orfs = [orf for orf in filtered if orf.strand == 1]
    reverse_orfs = [orf for orf in filtered if orf.strand == -1]

    non_internal_orfs: list[ORF] = []
    for strand_orfs in (forward_orfs, reverse_orfs):
        sorted_orfs = sorted(strand_orfs, key=lambda x: x.length, reverse=True)
        for i, orf in enumerate(sorted_orfs):
            is_internal = any(orf.start >= other.start and orf.stop <= other.stop for other in sorted_orfs[:i])
            if not is_internal:
                non_internal_orfs.append(orf)

    return non_internal_orfs


def calculate_cai(
    sequence: str,
    organism: ReferenceOrganism | str = ReferenceOrganism.E_COLI,
    reference_weights: dict[str, float] | None = None,
) -> float:
    """Calculate the Codon Adaptation Index (CAI) of a coding sequence in log space.

    Computed as the geometric mean of each sense codon's relative adaptiveness
    ``w(codon) = f(codon) / max_synonymous f`` via ``exp(mean(log(w)))`` so long
    coding sequences cannot underflow. Stop codons, ambiguous codons, and any
    trailing incomplete codon are skipped. Returns ``0.0`` if no scorable codon
    is present or if any scorable codon has weight ``<= 0.0``.
    """
    dna_sequence = convert_rna_to_dna(sequence) if is_rna_sequence(sequence) else sequence.upper()

    valid_len = len(dna_sequence) - (len(dna_sequence) % 3)
    if valid_len < 3:
        return 0.0

    weights = (
        reference_weights
        if reference_weights is not None
        else _relative_adaptiveness_table(resolve_codon_table_name(organism))
    )

    log_sum = 0.0
    n_codons = 0
    for i in range(0, valid_len, 3):
        codon = dna_sequence[i : i + 3]
        if "N" in codon or codon in STOP_CODONS:
            continue
        w = weights.get(codon)
        if w is None:
            continue
        if w <= 0.0:
            return 0.0
        log_sum += math.log(w)
        n_codons += 1

    if n_codons == 0:
        return 0.0

    return math.exp(log_sum / n_codons)


def calculate_orf_cai(
    orf: ORF,
    reference_weights: dict[str, float] | None = None,
    table_name: ReferenceOrganism | str = DEFAULT_TABLE,
) -> float:
    """Calculate the Codon Adaptation Index (CAI) for an ``ORF`` object."""
    return calculate_cai(orf.sequence, organism=table_name, reference_weights=reference_weights)


def analyze_orfs(sequence: str, config: ORFConfig | None = None) -> list[ORF]:
    """Find, filter, and optionally CAI-score Open Reading Frames in a DNA or RNA sequence."""
    if config is None:
        config = ORFConfig()

    resolved_table = resolve_codon_table_name(config.codon_table)
    raw_orfs = find_orfs(sequence, strand=config.strand, table_name=resolved_table)

    filtered = filter_orfs(
        raw_orfs,
        remove_internal=config.remove_internal,
        min_nt_length=config.min_nt_length,
        only_longest_per_stop=config.only_longest_per_stop,
    )

    if config.calculate_cai:
        orfs_with_cai: list[ORF] = []
        for orf in filtered:
            cai_value = calculate_orf_cai(orf, table_name=resolved_table)
            orfs_with_cai.append(orf.model_copy(update={"cai": cai_value, "cai_codon_table": resolved_table}))
        filtered = orfs_with_cai

    if config.use_one_based_indexing:
        return [orf.to_one_based() for orf in filtered]

    return filtered
