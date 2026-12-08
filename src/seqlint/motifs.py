"""Module for DNA motif, IUPAC pattern, G-quadruplex, i-motif, homopolymer, and STR detection."""

from __future__ import annotations

import re
from collections.abc import Callable

from seqlint.config import MotifConfig
from seqlint.datamodel import MotifResults
from seqlint.datatypes import Location, MotifMatch


def count_repeats(seq: str, start: int, end: int, motif_length: int) -> int:
    """Count full motif copies spanning ``[start, end)``."""
    _ = seq
    if motif_length <= 0:
        return 0
    return (end - start) // motif_length


#: IUPAC nucleotide ambiguity codes mapped to their concrete DNA bases.
IUPAC_NUCLEOTIDES: dict[str, str] = {
    "R": "AG",
    "Y": "CT",
    "S": "GC",
    "W": "AT",
    "K": "GT",
    "M": "AC",
    "B": "CGT",
    "D": "AGT",
    "H": "ACT",
    "V": "ACG",
    "N": "ACGT",
}


def expand_iupac_char_class(char_class: str) -> str:
    """Expand IUPAC ambiguity codes inside a regex character class into a merged class."""
    negated = char_class.startswith("^")
    body = char_class[1:] if negated else char_class

    expanded_chars: set[str] = set()
    escaped_tokens: list[str] = []
    i = 0
    while i < len(body):
        if body[i] == "\\" and i + 1 < len(body):
            token = body[i : i + 2]
            if token not in escaped_tokens:
                escaped_tokens.append(token)
            i += 2
            continue
        char = body[i]
        char_upper = char.upper()
        if char_upper in IUPAC_NUCLEOTIDES:
            expanded_chars.update(IUPAC_NUCLEOTIDES[char_upper])
        else:
            expanded_chars.add(char)
        i += 1

    prefix = "^" if negated else ""
    return f"[{prefix}{''.join(sorted(expanded_chars))}{''.join(escaped_tokens)}]"


def iupac_to_regex(pattern: str) -> str:
    """Convert a hybrid IUPAC + regex nucleotide pattern into a standard regular expression."""
    result: list[str] = []
    i = 0
    in_class = False
    current_class = ""

    while i < len(pattern):
        char = pattern[i]

        # Preserve backslash-escaped regex tokens (e.g. \d, \s, \w, \b, \.)
        if char == "\\" and i + 1 < len(pattern):
            if in_class:
                current_class += pattern[i : i + 2]
            else:
                result.append(pattern[i : i + 2])
            i += 2
            continue

        if char == "[" and not in_class:
            in_class = True
            current_class = ""
        elif char == "]" and in_class:
            result.append(expand_iupac_char_class(current_class))
            in_class = False
        elif in_class:
            current_class += char
        else:
            char_upper = char.upper()
            if char_upper in IUPAC_NUCLEOTIDES:
                result.append(f"[{IUPAC_NUCLEOTIDES[char_upper]}]")
            else:
                result.append(char)

        i += 1

    if in_class:
        result.append("[" + current_class)

    return "".join(result)


def find_motifs(
    sequence: str,
    motif_pattern: str | re.Pattern[str] | Callable[[str], list[tuple[int, int]]],
    use_one_based_indexing: bool = False,
) -> list[MotifMatch]:
    """Find all occurrences of a string/IUPAC/regex pattern or custom matcher in ``sequence``."""
    sequence = sequence.upper()
    matches: list[MotifMatch] = []

    if isinstance(motif_pattern, str):
        if not motif_pattern:
            raise ValueError("motif_pattern cannot be an empty string")

        processed_pattern = iupac_to_regex(motif_pattern)
        pattern = re.compile(rf"({processed_pattern})", re.IGNORECASE)
        for match in pattern.finditer(sequence):
            motif = match.group(1)
            if not motif:
                continue
            repeat_count = count_repeats(sequence, match.start(1), match.end(1), len(motif))
            matches.append(
                MotifMatch(
                    location=Location(start=match.start(1), end=match.end(1)),
                    motif=motif,
                    repeats=repeat_count,
                )
            )

    elif isinstance(motif_pattern, re.Pattern):
        for match in motif_pattern.finditer(sequence):
            motif = match.group(1) if len(match.regs) > 1 else match.group(0)
            if not motif:
                continue
            repeat_count = count_repeats(sequence, match.start(), match.end(), len(motif))
            matches.append(
                MotifMatch(
                    location=Location(start=match.start(), end=match.end()),
                    motif=motif,
                    repeats=repeat_count,
                )
            )

    elif callable(motif_pattern):
        for start, end in motif_pattern(sequence):
            motif = sequence[start:end]
            if not motif:
                continue
            repeat_count = count_repeats(sequence, start, end, len(motif))
            matches.append(
                MotifMatch(
                    location=Location(start=start, end=end),
                    motif=motif,
                    repeats=repeat_count,
                )
            )

    else:
        raise ValueError("Invalid motif_pattern type.")

    if use_one_based_indexing and matches:
        return [match.to_one_based() for match in matches]

    return matches


def find_g_quadruplexes(sequence: str) -> list[MotifMatch]:
    """Find canonical G-quadruplex motifs ``G{3,}N{1,7}G{3,}N{1,7}G{3,}N{1,7}G{3,}``."""
    sequence = sequence.upper()
    pattern = re.compile(r"(G{3,}[ATGC]{1,7}G{3,}[ATGC]{1,7}G{3,}[ATGC]{1,7}G{3,})")
    return [
        MotifMatch(location=Location(start=match.start(1), end=match.end(1)), motif=match.group(1), repeats=1)
        for match in pattern.finditer(sequence)
    ]


def find_i_motifs(sequence: str) -> list[MotifMatch]:
    """Find canonical i-motif sequences ``C{3,}N{1,7}C{3,}N{1,7}C{3,}N{1,7}C{3,}``."""
    sequence = sequence.upper()
    pattern = re.compile(r"(C{3,}[ATGC]{1,7}C{3,}[ATGC]{1,7}C{3,}[ATGC]{1,7}C{3,})")
    return [
        MotifMatch(location=Location(start=match.start(1), end=match.end(1)), motif=match.group(1), repeats=1)
        for match in pattern.finditer(sequence)
    ]


def find_homopolymer_runs(
    sequence: str,
    base: str,
    min_length: int = 5,
) -> list[MotifMatch]:
    """Find contiguous homopolymer runs of a single DNA base (A, C, G, or T)."""
    sequence = sequence.upper()
    base_upper = base.upper()
    if len(base_upper) != 1 or base_upper not in {"A", "C", "G", "T"}:
        raise ValueError("base must be a single nucleotide: A, C, G, or T")
    if min_length < 1:
        raise ValueError(f"min_length must be >= 1 (got {min_length})")

    pattern = re.compile(rf"({base_upper}{{{min_length},}})")
    return [
        MotifMatch(location=Location(start=m.start(0), end=m.end(0)), motif=m.group(0), repeats=len(m.group(0)))
        for m in pattern.finditer(sequence)
    ]


def find_motif_runs(
    sequence: str,
    motif_length: int = 2,
    min_repeats: int = 3,
) -> list[MotifMatch]:
    """Find contiguous tandem runs of any ``motif_length``-mer repeated at least ``min_repeats`` times."""
    if motif_length < 1:
        raise ValueError(f"motif_length must be >= 1 (got {motif_length})")
    if min_repeats < 2:
        raise ValueError(f"min_repeats must be >= 2 (got {min_repeats})")

    sequence = sequence.upper()
    pattern = re.compile(rf"(([ACGT]{{{motif_length}}})\2{{{min_repeats - 1},}})")
    matches: list[MotifMatch] = []
    for match in pattern.finditer(sequence):
        run = match.group(1)
        motif = match.group(2)
        repeat_count = len(run) // motif_length
        matches.append(
            MotifMatch(
                location=Location(start=match.start(1), end=match.end(1)),
                motif=motif,
                repeats=repeat_count,
            )
        )
    return matches


def find_short_tandem_repeats(
    sequence: str,
    min_unit_length: int = 2,
    max_unit_length: int = 6,
    min_repeats: int = 3,
) -> list[MotifMatch]:
    """Find short tandem repeats (STRs) with repeat units from ``min_unit_length`` to ``max_unit_length``."""
    if min_unit_length < 1 or max_unit_length < min_unit_length:
        raise ValueError(f"Invalid STR unit length range [{min_unit_length}, {max_unit_length}]")
    if min_repeats < 2:
        raise ValueError(f"min_repeats must be >= 2 (got {min_repeats})")

    sequence = sequence.upper()
    matches: list[MotifMatch] = []
    for unit_len in range(min_unit_length, max_unit_length + 1):
        matches.extend(find_motif_runs(sequence, motif_length=unit_len, min_repeats=min_repeats))
    return matches


def analyze_motifs(sequence: str, config: MotifConfig | None = None) -> MotifResults:
    """Detect G-quadruplexes, i-motifs, homopolymer runs, motif runs, and STRs."""
    if config is None:
        config = MotifConfig()

    g_quads = find_g_quadruplexes(sequence)
    i_mots = find_i_motifs(sequence)
    homopolymers = {
        base: find_homopolymer_runs(sequence, base=base, min_length=config.min_homopolymer_length) for base in "ACGT"
    }
    motif_runs = find_motif_runs(
        sequence,
        motif_length=config.motif_length,
        min_repeats=config.min_repeats,
    )
    short_tandem_repeats = find_short_tandem_repeats(
        sequence,
        min_unit_length=config.min_str_unit_length,
        max_unit_length=config.max_str_unit_length,
        min_repeats=config.min_str_repeats,
    )

    results = MotifResults(
        g_quadruplexes=g_quads,
        i_motifs=i_mots,
        homopolymer_runs=homopolymers,
        matches=motif_runs,
        motif_runs=motif_runs,
        short_tandem_repeats=short_tandem_repeats,
    )

    return results.to_one_based() if config.use_one_based_indexing else results
