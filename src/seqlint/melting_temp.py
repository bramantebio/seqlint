"""Pure-Python DNA nearest-neighbor melting temperature (Tm) calculations.

Implements:
- SantaLucia (1998) unified DNA nearest-neighbor thermodynamic parameters
  (PNAS 95:1460-1465), plus Breslauer et al. (1986) (PNAS 83:3746-3750).
- Owczarzy et al. (2004, 2008) 3-regime monovalent/divalent salt correction
  (Biochemistry 43:3537-3554; Biochemistry 47:5336-5353), plus SantaLucia (1998)
  and Schildkraut & Lifson (1965) salt corrections.
- von Ahsen et al. (2001) equilibrium free Mg2+ adjustment for dNTP chelation.
- Marmur-Doty / Primer3 long-sequence formula for duplexes exceeding ``max_nn_length``.
"""

from __future__ import annotations

import math
from typing import Any

from seqlint.config import TmConfig
from seqlint.datamodel import MeltingTemperatureResults
from seqlint.datatypes import WindowedData, WindowedValue
from seqlint.utils import get_window_positions, reverse_complement

#: Universal gas constant R in cal / (mol * K).
GAS_CONSTANT_R: float = 1.9872

#: SantaLucia (1998) Table 1 unified DNA nearest-neighbor parameters:
#: mapping 5'->3' dinucleotide -> (delta_H kcal/mol, delta_S cal/(mol*K)).
NN_SANTALUCIA: dict[str, tuple[float, float]] = {
    "AA": (-7.9, -22.2),
    "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7),
    "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4),
    "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0),
    "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2),
    "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9),
    "CC": (-8.0, -19.9),
}

#: Breslauer et al. (1986) Table 2 DNA nearest-neighbor parameters:
#: mapping 5'->3' dinucleotide -> (delta_H kcal/mol, delta_S cal/(mol*K)).
NN_BRESLAUER: dict[str, tuple[float, float]] = {
    "AA": (-9.1, -24.0),
    "TT": (-9.1, -24.0),
    "AT": (-8.6, -23.9),
    "TA": (-6.0, -16.9),
    "CA": (-5.8, -12.9),
    "TG": (-5.8, -12.9),
    "GT": (-6.5, -17.3),
    "AC": (-6.5, -17.3),
    "CT": (-7.8, -20.8),
    "AG": (-7.8, -20.8),
    "GA": (-5.6, -13.5),
    "TC": (-5.6, -13.5),
    "CG": (-11.9, -27.8),
    "GC": (-11.1, -26.7),
    "GG": (-11.0, -26.6),
    "CC": (-11.0, -26.6),
}

# Association constant (M^-1) for Mg2+ binding to dNTPs (von Ahsen et al. 2001).
_KA_MG_DNTP: float = 3.0e4


def _free_mg_molar(dv_conc_mm: float, dntp_conc_mm: float) -> float:
    """Compute free [Mg2+] (mol/L) after dNTP chelation (von Ahsen et al. 2001)."""
    if dv_conc_mm <= 0.0:
        return 0.0
    dv_m = dv_conc_mm * 1e-3
    if dntp_conc_mm <= 0.0:
        return dv_m
    dntp_m = dntp_conc_mm * 1e-3
    b_term = _KA_MG_DNTP * (dntp_m - dv_m) + 1.0
    free_mg = (-b_term + math.sqrt(b_term * b_term + 4.0 * _KA_MG_DNTP * dv_m)) / (2.0 * _KA_MG_DNTP)
    return max(0.0, free_mg)


def _effective_monovalent_molar(mv_conc_mm: float, free_mg_m: float) -> float:
    """Convert monovalent + free Mg2+ to effective monovalent [M+] (mol/L) (von Ahsen 2001)."""
    mon_m = max(0.0, mv_conc_mm) * 1e-3
    if free_mg_m > 0.0:
        # 120 * sqrt([Mg2+]_mM) mM == 0.120 * sqrt([Mg2+]_mM) M
        mon_m += 0.120 * math.sqrt(free_mg_m * 1e3)
    return mon_m


def _apply_cosolvent_corrections(
    tm_c: float,
    gc_fraction: float,
    dmso_conc: float,
    dmso_fact: float,
    formamide_conc: float,
) -> float:
    """Apply DMSO (von Ahsen et al. 2001) and formamide (Blake & Delcourt 1996) adjustments."""
    if dmso_conc > 0.0:
        tm_c -= dmso_fact * dmso_conc
    if formamide_conc > 0.0:
        tm_c += (0.453 * gc_fraction - 2.88) * formamide_conc
    return tm_c


def calculate_tm(
    sequence: str,
    mv_conc: float = 50.0,
    dv_conc: float = 1.5,
    dntp_conc: float = 0.6,
    dna_conc: float = 50.0,
    dmso_conc: float = 0.0,
    dmso_fact: float = 0.6,
    formamide_conc: float = 0.0,
    max_nn_length: int = 60,
    tm_method: str = "santalucia",
    salt_corrections_method: str = "owczarzy",
) -> float:
    """Calculate melting temperature (°C) of a DNA sequence using nearest-neighbor thermodynamics.

    Args:
        sequence: DNA sequence (case-insensitive; ``U`` is treated as ``T`` under DNA parameters).
        mv_conc: Monovalent cation concentration [Na+ + K+ + Tris/2] in mM.
        dv_conc: Divalent cation concentration [Mg2+] in mM.
        dntp_conc: Total dNTP concentration in mM (chelates Mg2+).
        dna_conc: Total oligonucleotide concentration in nM.
        dmso_conc: DMSO concentration (% v/v).
        dmso_fact: Tm depression per % DMSO (°C/%).
        formamide_conc: Formamide concentration in mol/L.
        max_nn_length: Sequence length threshold above which the Marmur-Doty formula is used.
        tm_method: Nearest-neighbor parameter set (``"santalucia"`` or ``"breslauer"``).
        salt_corrections_method: Salt correction model (``"owczarzy"``, ``"santalucia"``, or ``"schildkraut"``).

    Returns:
        Estimated melting temperature in °C.

    Raises:
        ValueError: If ``sequence`` is empty, contains invalid bases, or parameters are invalid.
    """
    if not sequence:
        raise ValueError("sequence cannot be empty")

    seq = sequence.upper().replace("U", "T")
    n = len(seq)
    if dna_conc <= 0.0:
        raise ValueError(f"dna_conc must be > 0 (got {dna_conc})")

    valid_bases = set("ATCGN")
    invalid = set(seq) - valid_bases
    if invalid:
        raise ValueError(f"Invalid nucleotide characters for Tm calculation: {sorted(invalid)}")

    gc_count = seq.count("G") + seq.count("C")
    f_gc = gc_count / n

    if n == 1:
        return 4.0 if seq in ("G", "C") else 2.0

    free_mg_m = _free_mg_molar(dv_conc, dntp_conc)
    mon_m = max(0.0, mv_conc) * 1e-3

    # Long duplexes (> max_nn_length): Marmur-Doty / Howley / Primer3 formula
    if n > max_nn_length:
        eff_mon_m = _effective_monovalent_molar(mv_conc, free_mg_m)
        if eff_mon_m <= 0.0:
            raise ValueError("Total cation concentration must be > 0 for Tm calculation")
        tm_c = 81.5 + 16.6 * math.log10(eff_mon_m) + 41.0 * f_gc - (600.0 / n)
        return _apply_cosolvent_corrections(tm_c, f_gc, dmso_conc, dmso_fact, formamide_conc)

    method = tm_method.lower()
    if method == "santalucia":
        nn_table = NN_SANTALUCIA
    elif method == "breslauer":
        nn_table = NN_BRESLAUER
    else:
        raise ValueError(f"Unknown tm_method '{tm_method}'; expected 'santalucia' or 'breslauer'")

    dh = 0.0
    ds = 0.0
    n_steps = 0
    for i in range(n - 1):
        dinuc = seq[i : i + 2]
        if dinuc in nn_table:
            step_h, step_s = nn_table[dinuc]
            dh += step_h
            ds += step_s
            n_steps += 1
        else:
            # Ambiguous 'N' neighbor: use average nearest-neighbor stack
            dh += -8.35
            ds += -22.2
            n_steps += 1

    # Initiation terms
    if method == "santalucia":
        for end_base in (seq[0], seq[-1]):
            if end_base in ("G", "C"):
                dh += 0.1
                ds += -2.8
            elif end_base in ("A", "T"):
                dh += 2.3
                ds += 4.1
            else:
                dh += 1.2
                ds += 0.65
    else:
        # Breslauer (1986) initiation: delta_H = 0, delta_S = -10.8 cal/(mol*K)
        ds += -10.8

    # Self-complementarity symmetry correction (SantaLucia 1998)
    is_self_complementary = "N" not in seq and seq == reverse_complement(seq)
    if is_self_complementary:
        ds += -1.4
        c_eff = dna_conc * 1e-9
    else:
        c_eff = (dna_conc * 1e-9) / 4.0

    salt_method = salt_corrections_method.lower()

    if salt_method == "santalucia":
        eff_mon_m = _effective_monovalent_molar(mv_conc, free_mg_m)
        if eff_mon_m <= 0.0:
            raise ValueError("Total cation concentration must be > 0 for salt correction")
        ds_salt = ds + 0.368 * (n - 1) * math.log(eff_mon_m)
        tm_c = (dh * 1000.0) / (ds_salt + GAS_CONSTANT_R * math.log(c_eff)) - 273.15
        return _apply_cosolvent_corrections(tm_c, f_gc, dmso_conc, dmso_fact, formamide_conc)

    # 1 M Na+ reference Tm (Kelvin)
    tm_1m_k = (dh * 1000.0) / (ds + GAS_CONSTANT_R * math.log(c_eff))

    if salt_method == "schildkraut":
        eff_mon_m = _effective_monovalent_molar(mv_conc, free_mg_m)
        if eff_mon_m <= 0.0:
            raise ValueError("Total cation concentration must be > 0 for salt correction")
        tm_c = (tm_1m_k - 273.15) + 16.6 * math.log10(eff_mon_m)
        return _apply_cosolvent_corrections(tm_c, f_gc, dmso_conc, dmso_fact, formamide_conc)

    if salt_method == "owczarzy":
        if free_mg_m == 0.0 and mon_m <= 0.0:
            raise ValueError("Total cation concentration must be > 0 for Owczarzy salt correction")

        if free_mg_m == 0.0:
            ratio = 0.0
        elif mon_m == 0.0:
            ratio = float("inf")
        else:
            ratio = math.sqrt(free_mg_m) / mon_m

        if ratio < 0.22:
            # Regime 1: Monovalent-dominant (Owczarzy et al. 2004 Eq. 22)
            ln_m = math.log(mon_m)
            inv_tm = (1.0 / tm_1m_k) + (4.29 * f_gc - 3.95) * 1e-5 * ln_m + 9.40e-6 * (ln_m * ln_m)
        else:
            # Regimes 2 & 3: Mixed or divalent-dominant (Owczarzy et al. 2008 Eq. 16)
            a = 3.92e-5
            b = -9.11e-6
            c_const = 6.26e-5
            d = 1.42e-5
            e = -4.82e-4
            f_const = 5.25e-4
            g = 8.31e-5

            if ratio < 6.0:
                ln_m = math.log(mon_m)
                a *= 0.843 - 0.352 * math.sqrt(mon_m) * ln_m
                d *= 1.279 - 4.03e-3 * ln_m - 8.03e-3 * (ln_m * ln_m)
                g *= 0.486 - 0.258 * ln_m + 5.25e-3 * (ln_m**3)

            ln_d = math.log(free_mg_m)
            inv_tm = (
                (1.0 / tm_1m_k)
                + a
                + b * ln_d
                + f_gc * (c_const + d * ln_d)
                + (1.0 / (2.0 * (n - 1))) * (e + f_const * ln_d + g * (ln_d * ln_d))
            )

        tm_c = (1.0 / inv_tm) - 273.15
        return _apply_cosolvent_corrections(tm_c, f_gc, dmso_conc, dmso_fact, formamide_conc)

    raise ValueError(
        f"Unknown salt_corrections_method '{salt_corrections_method}'; "
        "expected 'owczarzy', 'santalucia', or 'schildkraut'"
    )


def sliding_tm(
    sequence: str,
    window: int = 20,
    step: int = 1,
    **tm_params: Any,
) -> WindowedData[float]:
    """Calculate melting temperatures across sliding windows of a DNA sequence."""
    if not sequence:
        raise ValueError("sequence cannot be empty")
    sequence = sequence.upper()

    windows = get_window_positions(len(sequence), window=window, step=step)
    if not windows:
        return WindowedData[float](items=[])

    windowed_values = [
        WindowedValue(location=loc, value=calculate_tm(sequence[loc.start : loc.end], **tm_params)) for loc in windows
    ]
    return WindowedData[float](items=windowed_values)


def range_based_tm_swing(
    sequence: str,
    parent_window: int,
    subwindow: int,
    **tm_params: Any,
) -> WindowedData[float]:
    """Calculate max-minus-min subwindow Tm swing within non-overlapping parent windows."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    sequence = sequence.upper()
    parent_windows = get_window_positions(len(sequence), window=parent_window, step=parent_window)
    if not parent_windows:
        return WindowedData[float](items=[])

    windowed_values: list[WindowedValue[float]] = []
    for parent_loc in parent_windows:
        parent_seq = sequence[parent_loc.start : parent_loc.end]
        sub_positions = get_window_positions(len(parent_seq), window=subwindow, step=subwindow)
        if not sub_positions:
            windowed_values.append(WindowedValue(location=parent_loc, value=0.0))
            continue

        tms = [calculate_tm(parent_seq[sub_loc.start : sub_loc.end], **tm_params) for sub_loc in sub_positions]
        swing_value = max(tms) - min(tms)
        windowed_values.append(WindowedValue(location=parent_loc, value=swing_value))

    return WindowedData[float](items=windowed_values)


def analyze_tm(sequence: str, config: TmConfig | None = None) -> MeltingTemperatureResults:
    """Calculate overall Tm, sliding-window Tm profile, and Tm swing for a DNA sequence."""
    if not sequence:
        raise ValueError("sequence cannot be empty")

    if config is None:
        config = TmConfig()

    sequence = sequence.upper()
    tm_res = MeltingTemperatureResults()

    tm_params: dict[str, Any] = {
        "mv_conc": config.total_monovalent,
        "dv_conc": config.mg_conc,
        "dntp_conc": config.dntp_conc,
        "dna_conc": config.dna_conc,
        "dmso_conc": config.dmso_conc,
        "dmso_fact": config.dmso_fact,
        "formamide_conc": config.formamide_conc,
        "max_nn_length": config.max_nn_length,
        "tm_method": config.tm_method,
        "salt_corrections_method": config.salt_correction,
    }

    tm_res.overall_tm = calculate_tm(sequence, **tm_params)

    tm_data = sliding_tm(
        sequence,
        window=config.window_size,
        step=config.step_size,
        **tm_params,
    )
    if tm_data.items:
        tm_res.sliding_window_tm = tm_data
        tm_res.lowest_tm = float(min(w.value for w in tm_data.items))
        tm_res.highest_tm = float(max(w.value for w in tm_data.items))
        tm_res.tm_range = tm_res.highest_tm - tm_res.lowest_tm
    else:
        tm_res.sliding_window_tm = WindowedData[float](items=[])
        tm_res.lowest_tm = 0.0
        tm_res.highest_tm = 0.0
        tm_res.tm_range = 0.0

    if config.window_size and config.window_size > 0 and config.subwindow_fraction:
        subwindow_size = max(1, int(config.window_size * config.subwindow_fraction))
        tm_swing_data = range_based_tm_swing(
            sequence,
            parent_window=config.window_size,
            subwindow=subwindow_size,
            **tm_params,
        )
        tm_res.windowed_tm_swing = tm_swing_data if tm_swing_data.items else WindowedData[float](items=[])

    return tm_res.to_one_based() if config.use_one_based_indexing else tm_res
