"""Pure-Python thermodynamic DNA stem-loop (hairpin) analyzer.

Uses SantaLucia (1998) DNA nearest-neighbor stem stacking energies and
SantaLucia & Hicks (2004) hairpin loop initiation penalties (Annu. Rev.
Biophys. Biomol. Struct. 33:415-440, Table 3) with SantaLucia (1998)
monovalent salt entropy correction. Completely deterministic with zero
external C-library dependencies.
"""

from __future__ import annotations

import math

from seqlint.config import HairpinConfig
from seqlint.datamodel import HairpinAnalysisResults
from seqlint.datatypes import HairpinMatch, LocalFoldWithHairpins, Location
from seqlint.melting_temp import GAS_CONSTANT_R, NN_SANTALUCIA

#: Watson-Crick complementary base pairs for DNA.
_WC_COMPLEMENT: dict[str, str] = {"A": "T", "T": "A", "G": "C", "C": "G"}

#: SantaLucia & Hicks (2004) Table 3 DNA hairpin loop initiation ΔG°_37 (kcal/mol, 1 M Na+).
_HAIRPIN_LOOP_DG37: dict[int, float] = {
    3: 3.5,
    4: 3.5,
    5: 3.3,
    6: 4.0,
    7: 4.2,
    8: 4.3,
    9: 4.5,
    10: 4.6,
    12: 5.0,
    14: 5.1,
    16: 5.3,
    18: 5.5,
    20: 5.7,
    25: 6.1,
    30: 6.5,
}

# Reference temperature (37 °C) in Kelvin.
_T_REF_K: float = 310.15


def _hairpin_loop_penalty(loop_length: int, temp_k: float) -> float:
    """Return hairpin loop initiation free energy ΔG°_loop (kcal/mol) at ``temp_k``."""
    if loop_length < 3:
        raise ValueError(f"Hairpin loop length must be >= 3 (got {loop_length})")

    if loop_length in _HAIRPIN_LOOP_DG37:
        dg_37 = _HAIRPIN_LOOP_DG37[loop_length]
    elif loop_length < 30:
        # Linear interpolation between adjacent tabulated loop sizes
        keys = sorted(_HAIRPIN_LOOP_DG37)
        lower = max(k for k in keys if k < loop_length)
        upper = min(k for k in keys if k > loop_length)
        frac = (loop_length - lower) / (upper - lower)
        dg_37 = _HAIRPIN_LOOP_DG37[lower] + frac * (_HAIRPIN_LOOP_DG37[upper] - _HAIRPIN_LOOP_DG37[lower])
    else:
        # Jacobson-Stockmayer polymer entropic extrapolation (SantaLucia & Hicks 2004 Eq. 11)
        dg_37 = _HAIRPIN_LOOP_DG37[9] + 2.44 * (GAS_CONSTANT_R / 1000.0) * _T_REF_K * math.log(loop_length / 9.0)

    # Loop initiation is primarily entropic (ΔH_loop ≈ 0), so ΔG(T) scales with T / T_ref.
    return dg_37 * (temp_k / _T_REF_K)


def estimate_hairpin_delta_g(
    stem_5prime: str,
    loop_length: int,
    temp_c: float = 37.0,
    na_conc: float = 50.0,
) -> float:
    """Estimate folding free energy ΔG (kcal/mol) of a DNA stem-loop hairpin.

    Args:
        stem_5prime: 5'->3' sequence of the 5' stem arm (outermost base to loop-closing base).
        loop_length: Number of unpaired bases in the hairpin loop (>= 3).
        temp_c: Temperature in °C (default 37.0).
        na_conc: Monovalent salt [Na+] concentration in mM (default 50.0).

    Returns:
        Estimated ΔG in kcal/mol (negative values indicate thermodynamically favorable folding).
    """
    stem = stem_5prime.upper().replace("U", "T")
    stem_len = len(stem)
    if stem_len < 2:
        raise ValueError(f"Stem length must be >= 2 (got {stem_len})")
    if na_conc <= 0.0:
        raise ValueError(f"na_conc must be > 0 (got {na_conc})")

    temp_k = temp_c + 273.15
    dh_stem = 0.0
    ds_stem = 0.0
    for i in range(stem_len - 1):
        dinuc = stem[i : i + 2]
        if dinuc not in NN_SANTALUCIA:
            raise ValueError(f"Invalid stem dinucleotide '{dinuc}'")
        step_h, step_s = NN_SANTALUCIA[dinuc]
        dh_stem += step_h
        ds_stem += step_s

    # Exterior terminal A-T penalty (SantaLucia & Hicks 2004 Table 1)
    if stem[0] in ("A", "T"):
        dh_stem += 2.2
        ds_stem += 6.9

    # Monovalent salt entropy adjustment per stacked base pair (SantaLucia 1998)
    mon_m = na_conc * 1e-3
    ds_stem += 0.368 * (stem_len - 1) * math.log(mon_m)

    dg_stem = dh_stem - temp_k * (ds_stem / 1000.0)
    dg_loop = _hairpin_loop_penalty(loop_length, temp_k)

    # Triloop A-T closing penalty (SantaLucia & Hicks 2004)
    if loop_length == 3 and stem[-1] in ("A", "T"):
        dg_loop += 0.5

    return dg_stem + dg_loop


def _find_hairpins_in_slice(
    seq: str,
    offset: int,
    config: HairpinConfig,
) -> list[HairpinMatch]:
    """Scan a sequence slice for maximal Watson-Crick stem-loop hairpins."""
    n = len(seq)
    min_total = max(config.min_hairpin_length, 2 * config.min_stem_length + config.min_loop_length)
    if n < min_total:
        return []

    found: dict[tuple[int, int, int, int], HairpinMatch] = {}

    for loop_len in range(config.min_loop_length, config.max_loop_length + 1):
        # loop occupies [loop_start, loop_start + loop_len)
        for loop_start in range(config.min_stem_length, n - loop_len - config.min_stem_length + 1):
            left = loop_start - 1
            right = loop_start + loop_len

            stem_len = 0
            while left >= 0 and right < n:
                base_l = seq[left]
                base_r = seq[right]
                if _WC_COMPLEMENT.get(base_l) != base_r:
                    break
                stem_len += 1
                left -= 1
                right += 1

            if stem_len < config.min_stem_length:
                continue

            hp_start = left + 1
            hp_end = right
            total_len = hp_end - hp_start
            if total_len < config.min_hairpin_length or total_len > config.window_size:
                continue

            stem_5p = seq[hp_start : hp_start + stem_len]
            delta_g = estimate_hairpin_delta_g(
                stem_5prime=stem_5p,
                loop_length=loop_len,
                temp_c=config.temp_c,
                na_conc=config.na_conc,
            )
            if delta_g > config.max_delta_g:
                continue

            hp_seq = seq[hp_start:hp_end]
            gc_frac = (hp_seq.count("G") + hp_seq.count("C")) / len(hp_seq)
            dot_bracket = "(" * stem_len + "." * loop_len + ")" * stem_len
            abs_start = offset + hp_start
            abs_end = offset + hp_end
            key = (abs_start, abs_end, stem_len, loop_len)
            if key not in found:
                found[key] = HairpinMatch(
                    location=Location(start=abs_start, end=abs_end),
                    stem_length=stem_len,
                    loop_length=loop_len,
                    delta_g=round(delta_g, 4),
                    gc_content=gc_frac,
                    sequence=hp_seq,
                    structure=dot_bracket,
                )

    return sorted(found.values(), key=lambda h: (h.delta_g, h.location.start, -h.stem_length))


def _render_window_structure(win_len: int, offset: int, hairpins: list[HairpinMatch]) -> str:
    """Build a non-overlapping dot-bracket structure annotation for a local window."""
    chars = ["."] * win_len
    occupied = [False] * win_len
    # Greedily place hairpins from most stable (lowest delta_g) to least stable
    for hp in sorted(hairpins, key=lambda h: (h.delta_g, -h.stem_length, h.location.start)):
        rel_start = hp.location.start - offset
        rel_end = hp.location.end - offset
        if rel_start < 0 or rel_end > win_len:
            continue
        if any(occupied[rel_start:rel_end]):
            continue
        for idx, sym in enumerate(hp.structure):
            chars[rel_start + idx] = sym
            occupied[rel_start + idx] = True
    return "".join(chars)


def analyze_local_hairpins(sequence: str, config: HairpinConfig | None = None) -> HairpinAnalysisResults:
    """Detect thermodynamically favorable local DNA stem-loop hairpins across a sequence.

    Args:
        sequence: DNA or RNA sequence to analyze (RNA ``U`` is normalized to ``T``).
        config: ``HairpinConfig`` controlling window size, stem/loop bounds, temperature,
            salt concentration, and ΔG cutoff.

    Returns:
        ``HairpinAnalysisResults`` containing local windows and deduplicated ``HairpinMatch`` objects.
    """
    if not sequence:
        raise ValueError("sequence cannot be empty")

    if config is None:
        config = HairpinConfig()

    if config.window_size < 1:
        raise ValueError(f"window_size must be >= 1 (got {config.window_size})")
    if config.min_stem_length < 2:
        raise ValueError(f"min_stem_length must be >= 2 (got {config.min_stem_length})")
    if config.min_loop_length < 3:
        raise ValueError(f"min_loop_length must be >= 3 (got {config.min_loop_length})")
    if config.max_loop_length < config.min_loop_length:
        raise ValueError("max_loop_length must be >= min_loop_length")

    seq = sequence.upper().replace("U", "T")
    n = len(seq)
    win_size = min(config.window_size, n)
    step = max(1, win_size // 2)

    starts: list[int] = list(range(0, max(1, n - win_size + 1), step))
    if starts[-1] + win_size < n:
        starts.append(n - win_size)

    local_folds: list[LocalFoldWithHairpins] = []
    for win_start in starts:
        win_end = min(n, win_start + win_size)
        win_seq = seq[win_start:win_end]
        hairpins = _find_hairpins_in_slice(win_seq, offset=win_start, config=config)
        structure = _render_window_structure(len(win_seq), win_start, hairpins)
        min_energy = min((h.delta_g for h in hairpins), default=0.0)
        local_folds.append(
            LocalFoldWithHairpins.from_positions(
                structure=structure,
                energy=min_energy,
                sequence=win_seq,
                start_position=win_start,
                end_position=win_end,
                hairpins=hairpins,
            )
        )

    results = HairpinAnalysisResults(local_folds=local_folds)
    return results.to_one_based() if config.use_one_based_indexing else results
