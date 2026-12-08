"""External-oracle golden tests for Tm, ORFs/CAI, motifs, repeats, complexity, hairpins, and indexing."""

from __future__ import annotations

import math
import random

import pytest

from seqlint import (
    ComplexityConfig,
    GCContentConfig,
    HairpinConfig,
    MotifConfig,
    ORFConfig,
    ReferenceOrganism,
    RepeatConfig,
    SeqlintConfig,
    TmConfig,
    analyze_motifs,
    analyze_orfs,
    analyze_repeats,
    analyze_sequence,
    calculate_cai,
    calculate_tm,
    find_orfs,
)
from seqlint.complexity import (
    calculate_entropy,
    calculate_kmer_linguistic_complexity,
    calculate_lempel_ziv_complexity,
    calculate_linguistic_complexity,
    calculate_z_complexity,
)
from seqlint.motifs import find_g_quadruplexes, find_homopolymer_runs, find_i_motifs
from seqlint.orfs import filter_orfs, translate_dna_to_aa
from seqlint.repeats import find_all_repeats, find_terminal_repeats
from seqlint.utils import reverse_complement

# ---------------------------------------------------------------------------
# 1. External-Oracle Tm Verification (SantaLucia 1998 + Owczarzy 2004/2008)
# Reference values verified against Primer3 / IDT OligoAnalyzer.
# ---------------------------------------------------------------------------

TM_ORACLE_CASES = [
    # (sequence, mv_mM, dv_mM, dntp_mM, dna_nM, expected_tm_c)
    # 50 mM Na+, 0 mM Mg2+ (Owczarzy Regime 1: monovalent dominant)
    ("CGCGAATTCGCG", 50.0, 0.0, 0.0, 50.0, 44.043),  # self-complementary Dickerson-Drew dodecamer
    ("ACGTACGTACGTACGTACGT", 50.0, 0.0, 0.0, 50.0, 53.085),
    ("GCTAGCTAGCTAGCTAGCTA", 50.0, 0.0, 0.0, 50.0, 49.543),
    ("ATGAAAGGAGAAGAACTTTTCACTGGAG", 50.0, 0.0, 0.0, 50.0, 54.081),
    ("TTTTTTTTTTTTTTTTTTTT", 50.0, 0.0, 0.0, 50.0, 30.447),
    ("GCGCGCGCGCGCGCGCGCGC", 50.0, 0.0, 0.0, 50.0, 82.299),
    ("CAGTCCAGTTCGAGTCAGTC", 50.0, 0.0, 0.0, 50.0, 52.089),
    ("TATAAAAGGCGCGTAGCGTA", 50.0, 0.0, 0.0, 50.0, 50.369),
    # 50 mM Na+, 1.5 mM Mg2+, 0.6 mM dNTP (PCR standard; Owczarzy Regime 2: mixed)
    ("CGCGAATTCGCG", 50.0, 1.5, 0.6, 50.0, 47.259),
    ("ACGTACGTACGTACGTACGT", 50.0, 1.5, 0.6, 50.0, 58.605),
    ("ATGAAAGGAGAAGAACTTTTCACTGGAG", 50.0, 1.5, 0.6, 50.0, 60.816),
    ("TTTTTTTTTTTTTTTTTTTT", 50.0, 1.5, 0.6, 50.0, 38.573),
    ("GCGCGCGCGCGCGCGCGCGC", 50.0, 1.5, 0.6, 50.0, 84.351),
    ("CAGTCCAGTTCGAGTCAGTC", 50.0, 1.5, 0.6, 50.0, 57.195),
    # 50 mM Na+, 1.5 mM Mg2+, 0 mM dNTP, 250 nM DNA (IDT OligoAnalyzer default oligo conc)
    ("CGCGAATTCGCG", 50.0, 1.5, 0.0, 250.0, 52.191),
    ("ATGAAAGGAGAAGAACTTTTCACTGGAG", 50.0, 1.5, 0.0, 250.0, 63.402),
    ("CAGTCCAGTTCGAGTCAGTC", 50.0, 1.5, 0.0, 250.0, 60.491),
    # 1 M Na+, 0 mM Mg2+ (SantaLucia 1998 standard state)
    ("CGCGAATTCGCG", 1000.0, 0.0, 0.0, 50.0, 56.269),
    ("ACGTACGTACGTACGTACGT", 1000.0, 0.0, 0.0, 50.0, 68.515),
    ("ATGAAAGGAGAAGAACTTTTCACTGGAG", 1000.0, 0.0, 0.0, 50.0, 71.233),
    ("TTTTTTTTTTTTTTTTTTTT", 1000.0, 0.0, 0.0, 50.0, 50.354),
    ("GCGCGCGCGCGCGCGCGCGC", 1000.0, 0.0, 0.0, 50.0, 91.924),
    ("CAGTCCAGTTCGAGTCAGTC", 1000.0, 0.0, 0.0, 50.0, 66.679),
    # 10 mM Na+, 3.0 mM Mg2+, 0 mM dNTP (Owczarzy Regime 3: divalent dominant, sqrt(D)/M = 5.48 -> near/at regime 3)
    ("CGCGAATTCGCG", 10.0, 3.0, 0.0, 50.0, 49.930),
    ("ATGAAAGGAGAAGAACTTTTCACTGGAG", 10.0, 3.0, 0.0, 50.0, 62.529),
    ("CAGTCCAGTTCGAGTCAGTC", 10.0, 3.0, 0.0, 50.0, 58.963),
]


@pytest.mark.parametrize(
    ("sequence", "mv_conc", "dv_conc", "dntp_conc", "dna_conc", "expected_tm"),
    TM_ORACLE_CASES,
)
def test_tm_matches_santalucia_owczarzy_oracle(
    sequence: str,
    mv_conc: float,
    dv_conc: float,
    dntp_conc: float,
    dna_conc: float,
    expected_tm: float,
) -> None:
    """Verify SantaLucia (1998) + Owczarzy (2008) Tm within ±0.15 °C of Primer3/IDT oracle."""
    tm = calculate_tm(
        sequence,
        mv_conc=mv_conc,
        dv_conc=dv_conc,
        dntp_conc=dntp_conc,
        dna_conc=dna_conc,
        tm_method="santalucia",
        salt_corrections_method="owczarzy",
    )
    assert abs(tm - expected_tm) < 0.15, f"{sequence}: got {tm:.3f}, expected {expected_tm:.3f}"


def test_tm_alternative_methods_and_cosolvents() -> None:
    """Verify Breslauer, SantaLucia salt, Schildkraut salt, DMSO/formamide, and long-duplex formulas."""
    seq = "CAGTCCAGTTCGAGTCAGTC"
    tm_sl = calculate_tm(seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0, salt_corrections_method="santalucia")
    tm_sc = calculate_tm(seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0, salt_corrections_method="schildkraut")
    tm_br = calculate_tm(seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0, tm_method="breslauer")
    assert 45.0 < tm_sl < 65.0
    assert 45.0 < tm_sc < 65.0
    assert 45.0 < tm_br < 75.0

    # DMSO depresses Tm by dmso_fact * dmso_conc
    tm_base = calculate_tm(seq)
    tm_dmso = calculate_tm(seq, dmso_conc=5.0, dmso_fact=0.6)
    assert math.isclose(tm_base - tm_dmso, 3.0, abs_tol=1e-9)

    # Formamide depresses Tm
    tm_form = calculate_tm(seq, formamide_conc=2.0)
    assert tm_form < tm_base

    # Long duplex (> 60 bp) uses Marmur-Doty formula cleanly
    long_seq = "ACGT" * 25  # 100 bp, 50% GC
    tm_long = calculate_tm(long_seq, mv_conc=50.0, dv_conc=0.0, dntp_conc=0.0)
    expected_long = 81.5 + 16.6 * math.log10(0.05) + 41.0 * 0.5 - (600.0 / 100.0)
    assert math.isclose(tm_long, expected_long, abs_tol=1e-6)

    # Pure divalent (0 mM Na+, 2 mM Mg2+) hits Owczarzy Regime 3 without division by zero
    tm_div_only = calculate_tm(seq, mv_conc=0.0, dv_conc=2.0, dntp_conc=0.0)
    assert 50.0 < tm_div_only < 65.0


# ---------------------------------------------------------------------------
# 2. GenBank CDS Golden Tests (eGFP, E. coli lacZ alpha, TEM-1 AmpR)
# ---------------------------------------------------------------------------

# GenBank U55762 / AAB02572 eGFP CDS (720 bp, 239 aa + *)
EGFP_CDS = (
    "ATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCCCATCCTGGTCGAGCTGGACGGCGACGTAAACGGCCACAAGTTCAGCGTG"
    "TCCGGCGAGGGCGAGGGCGATGCCACCTACGGCAAGCTGACCCTGAAGTTCATCTGCACCACCGGCAAGCTGCCCGTGCCCTGGCCCACC"
    "CTCGTGACCACCCTGACCTACGGCGTGCAGTGCTTCAGCCGCTACCCCGACCACATGAAGCAGCACGACTTCTTCAAGTCCGCCATGCCC"
    "GAAGGCTACGTCCAGGAGCGCACCATCTTCTTCAAGGACGACGGCAACTACAAGACCCGCGCCGAGGTGAAGTTCGAGGGCGACACCCTG"
    "GTGAACCGCATCGAGCTGAAGGGCATCGACTTCAAGGAGGACGGCAACATCCTGGGGCACAAGCTGGAGTACAACTACAACAGCCACAAC"
    "GTCTATATCATGGCCGACAAGCAGAAGAACGGCATCAAGGTGAACTTCAAGATCCGCCACAACATCGAGGACGGCAGCGTGCAGCTCGCC"
    "GACCACTACCAGCAGAACACCCCCATCGGCGACGGCCCCGTGCTGCTGCCCGACAACCACTACCTGAGCACCCAGTCCGCCCTGAGCAAA"
    "GACCCCAACGAGAAGCGCGATCACATGGTCCTGCTGGAGTTCGTGACCGCCGCCGGGATCACTCTCGGCATGGACGAGCTGTACAAGTAA"
)
EGFP_AA = (
    "MVSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTLTYGVQCFSRYPDHMKQHDFFKSAMPE"
    "GYVQERTIFFKDDGNYKTRAEVKFEGDTLVNRIELKGIDFKEDGNILGHKLEYNYNSHNVYIMADKQKNGIKVNFKIRHNIEDGSVQLADH"
    "YQQNTPIGDGPVLLPDNHYLSTQSALSKDPNEKRDHMVLLEFVTAAGITLGMDELYK*"
)

# E. coli K-12 lacZ alpha-donor N-terminal fragment (UniProt P00722 residues 1-60 + stop, 183 bp)
LACZ_ALPHA_CDS = (
    "ATGACCATGATTACGGATTCACTGGCCGTCGTTTTACAACGTCGTGACTGGGAAAACCCTGGCGTTACCCAACTTAATCGCCTTGCAGCA"
    "CATCCCCCTTTCGCCAGCTGGCGTAATAGCGAAGAGGCCCGCACCGATCGCCCTTCCCAACAGTTGCGCAGCCTGAATGGCGAATGGTAA"
)
LACZ_ALPHA_AA = "MTMITDSLAVVLQRRDWENPGVTQLNRLAAHPPFASWRNSEEARTDRPSQQLRSLNGEW*"

# TEM-1 beta-lactamase / AmpR CDS (pBR322 J01749 / UniProt P62593, 861 bp, 286 aa + *)
AMPR_CDS = (
    "ATGAGTATTCAACATTTCCGTGTCGCCCTTATTCCCTTTTTTGCGGCATTTTGCCTTCCTGTTTTTGCTCACCCAGAAACGCTGGTGAAA"
    "GTAAAAGATGCTGAAGATCAGTTGGGTGCACGAGTGGGTTACATCGAACTGGATCTCAACAGCGGTAAGATCCTTGAGAGTTTTCGCCCC"
    "GAAGAACGTTTTCCAATGATGAGCACTTTTAAAGTTCTGCTATGTGGCGCGGTATTATCCCGTATTGACGCCGGGCAAGAGCAACTCGGT"
    "CGCCGCATACACTATTCTCAGAATGACTTGGTTGAGTACTCACCAGTCACAGAAAAGCATCTTACGGATGGCATGACAGTAAGAGAATTA"
    "TGCAGTGCTGCCATAACCATGAGTGATAACACTGCGGCCAACTTACTTCTGACAACGATCGGAGGACCGAAGGAGCTAACCGCTTTTTTG"
    "CACAACATGGGGGATCATGTAACTCGCCTTGATCGTTGGGAACCGGAGCTGAATGAAGCCATACCAAACGACGAGCGTGACACCACGATG"
    "CCTGTAGCAATGGCAACAACGTTGCGCAAACTATTAACTGGCGAACTACTTACTCTAGCTTCCCGGCAACAATTAATAGACTGGATGGAG"
    "GCGGATAAAGTTGCAGGACCACTTCTGCGCTCGGCCCTTCCGGCTGGCTGGTTTATTGCTGATAAATCTGGAGCCGGTGAGCGTGGGTCT"
    "CGCGGTATCATTGCAGCACTGGGGCCAGATGGTAAGCCCTCCCGTATCGTAGTTATCTACACGACGGGGAGTCAGGCAACTATGGATGAA"
    "CGAAATAGACAGATCGCTGAGATAGGTGCCTCACTGATTAAGCATTGGTAA"
)
AMPR_AA = (
    "MSIQHFRVALIPFFAAFCLPVFAHPETLVKVKDAEDQLGARVGYIELDLNSGKILESFRPEERFPMMSTFKVLLCGAVLSRIDAGQEQLGR"
    "RIHYSQNDLVEYSPVTEKHLTDGMTVRELCSAAITMSDNTAANLLLTTIGGPKELTAFLHNMGDHVTRLDRWEPELNEAIPNDERDTTMPV"
    "AMATTLRKLLTGELLTLASRQQLIDWMEADKVAGPLLRSALPAGWFIADKSGAGERGSRGIIAALGPDGKPSRIVVIYTTGSQATMDERNR"
    "QIAEIGASLIKHW*"
)


@pytest.mark.parametrize(
    ("name", "cds", "expected_aa"),
    [
        ("eGFP", EGFP_CDS, EGFP_AA),
        ("lacZ_alpha", LACZ_ALPHA_CDS, LACZ_ALPHA_AA),
        ("AmpR", AMPR_CDS, AMPR_AA),
    ],
)
def test_genbank_cds_translation_and_six_frame_orfs(name: str, cds: str, expected_aa: str) -> None:
    """Verify exact coordinates, reading frames (+1/+2/+3/-1/-2/-3), and translation on real GenBank CDS."""
    assert translate_dna_to_aa(cds) == expected_aa

    # Test forward reading frames +1, +2, +3 (leading 0, 1, 2 bp offsets)
    for offset in (0, 1, 2):
        padded = ("C" * offset) + cds + "CCC"
        orfs = analyze_orfs(padded, ORFConfig(min_nt_length=len(cds), only_longest_per_stop=True, strand=1))
        assert len(orfs) == 1, f"{name} frame +{offset + 1}"
        orf = orfs[0]
        assert orf.start == offset
        assert orf.stop == offset + len(cds)
        assert orf.strand == 1
        assert orf.reading_frame == offset
        assert orf.signed_frame == offset + 1
        assert orf.amino_acid_sequence == expected_aa

    # Test reverse reading frames -1, -2, -3 (trailing 0, 1, 2 bp offsets on forward strand -> 0, 1, 2 on RC)
    rc_cds = reverse_complement(cds)
    for offset in (0, 1, 2):
        padded_rev = "GGG" + rc_cds + ("G" * offset)
        orfs = analyze_orfs(padded_rev, ORFConfig(min_nt_length=len(cds), only_longest_per_stop=True, strand=-1))
        assert len(orfs) == 1, f"{name} frame -{offset + 1}"
        orf = orfs[0]
        assert orf.start == 3
        assert orf.stop == 3 + len(cds)
        assert orf.strand == -1
        assert orf.reading_frame == offset
        assert orf.signed_frame == -(offset + 1)
        assert orf.sequence == cds
        assert orf.amino_acid_sequence == expected_aa


def test_reverse_strand_longest_per_stop_and_rna_orfs() -> None:
    """Regression test: only_longest_per_stop collapses nested internal-ATG ORFs on reverse strand."""
    # Forward CDS with an internal in-frame ATG sharing the same TAA stop codon:
    nested_cds = "ATGGCTATGGCTTAA"  # 15 bp: outer ATG@0..15, inner ATG@6..15
    rc_seq = reverse_complement(nested_cds)

    raw_rev = find_orfs(rc_seq, strand=-1)
    assert len(raw_rev) == 2  # Both outer (15 bp) and inner (9 bp) found before filtering

    filtered = filter_orfs(raw_rev, only_longest_per_stop=True)
    assert len(filtered) == 1
    assert filtered[0].length == 15
    assert filtered[0].amino_acid_sequence == "MAMA*"

    # RNA sequence on reverse strand works properly too (no broken T/U mixing)
    rna_rc = rc_seq.replace("T", "U")
    rna_orfs = analyze_orfs(rna_rc, ORFConfig(strand=-1, only_longest_per_stop=True))
    assert len(rna_orfs) == 1
    assert rna_orfs[0].amino_acid_sequence == "MAMA*"
    assert "T" not in rna_orfs[0].sequence


def test_cai_cross_organism() -> None:
    """Verify ReferenceOrganism enum values match python-codon-tables and CAI distinguishes organisms."""
    assert ReferenceOrganism.E_COLI.value == "e_coli_316407"
    assert ReferenceOrganism.H_SAPIENS.value == "h_sapiens_9606"
    assert ReferenceOrganism.S_CEREVISIAE.value == "s_cerevisiae_4932"

    # Mammalian-codon-optimized eGFP (U55762) has high human CAI and lower yeast/E. coli CAI
    cai_human = calculate_cai(EGFP_CDS, ReferenceOrganism.H_SAPIENS)
    cai_ecoli = calculate_cai(EGFP_CDS, ReferenceOrganism.E_COLI)
    cai_yeast = calculate_cai(EGFP_CDS, ReferenceOrganism.S_CEREVISIAE)
    assert 0.85 < cai_human <= 1.0
    assert cai_human > cai_ecoli
    assert cai_human > cai_yeast

    # Native E. coli AmpR/lacZ alpha should have valid log-space CAI without underflow
    cai_ampr = calculate_cai(AMPR_CDS, ReferenceOrganism.E_COLI)
    assert 0.5 < cai_ampr < 1.0

    # Zero-weight codon returns 0.0 cleanly instead of crashing with math.log(0)
    assert calculate_cai("ATGGCTTAA", reference_weights={"ATG": 1.0, "GCT": 0.0}) == 0.0

    # Unknown organism raises ValueError instead of silently falling back to E. coli
    with pytest.raises(ValueError, match="Unknown codon table"):
        calculate_cai(EGFP_CDS, organism="nonexistent_species_9999")


# ---------------------------------------------------------------------------
# 3. Motifs, Repeats, Complexity & Hairpin Edge Cases
# ---------------------------------------------------------------------------


def test_motifs_gquad_imotif_homopolymer_validation() -> None:
    """Verify canonical G-quadruplexes, i-motifs, and strict homopolymer base validation."""
    g4 = "TTAGGGTTAGGGTTAGGGTTAGGG"  # Human telomeric G-quadruplex repeat
    g4_matches = find_g_quadruplexes(g4)
    assert len(g4_matches) == 1
    assert g4_matches[0].motif == "GGGTTAGGGTTAGGGTTAGGG"

    im = "CCCTAACCCTAACCCTAACCC"  # Complementary human telomeric i-motif
    im_matches = find_i_motifs(im)
    assert len(im_matches) == 1
    assert im_matches[0].motif == im

    # Multi-character or empty base must raise ValueError (previously slipped past `base not in "ACGT"`)
    with pytest.raises(ValueError):
        find_homopolymer_runs("AAAAACCCCC", base="")
    with pytest.raises(ValueError):
        find_homopolymer_runs("AAAAACCCCC", base="AC")

    # analyze_motifs populates both motif_runs and matches
    m_res = analyze_motifs("ATATATATGGGGGG", MotifConfig(min_homopolymer_length=5))
    assert m_res.motif_runs == m_res.matches
    assert m_res.homopolymer_runs is not None
    assert len(m_res.homopolymer_runs["G"]) == 1


def test_repeats_inverted_coordinates_and_palindromes() -> None:
    """Regression test: inverted repeat coordinates match repeat_sequence on loc1 and revcomp on loc2."""
    arm = "ACGTTGGC"  # rev_comp = GCCAACGT (distinct!)
    rc_arm = reverse_complement(arm)
    # Non-complementary flanks ("AAAA" on both ends, "CCCCCC" spacer) so arm is strictly 8 bp maximal
    seq = "AAAA" + arm + "CCCCCC" + rc_arm + "AAAA"

    direct, inverted, palindromes = find_all_repeats(seq, min_length=8)
    assert direct == []
    assert palindromes == []
    assert len(inverted) == 1
    ir = inverted[0]
    assert ir.length == 8
    loc1, loc2 = ir.location_pairs[0]
    assert seq[loc1.start : loc1.end] == ir.repeat_sequence == arm
    assert reverse_complement(seq[loc2.start : loc2.end]) == ir.repeat_sequence
    assert seq[loc2.start : loc2.end] == rc_arm

    # With complementary outer flanks (TTTT...AAAA), maximal filtering yields the single 12-bp inverted repeat
    extended_seq = "TTTT" + arm + "CCCCCC" + rc_arm + "AAAA"
    rep_res = analyze_repeats(extended_seq, RepeatConfig(min_repeat_length=8, find_maximal=True))
    assert rep_res.inverted_repeats is not None
    assert len(rep_res.inverted_repeats) == 1
    assert rep_res.inverted_repeats[0].length == 12
    ext_l1, ext_l2 = rep_res.inverted_repeats[0].location_pairs[0]
    assert extended_seq[ext_l1.start : ext_l1.end] == "TTTT" + arm
    assert reverse_complement(extended_seq[ext_l2.start : ext_l2.end]) == "TTTT" + arm

    # Palindrome detection (EcoRI GAATTC with non-complementary flanks + 10-bp palindrome)
    pal_seq = "CCCCGAATTCCCCCGCGCGCGCGCAAAA"
    _, _, pals = find_all_repeats(pal_seq, min_length=6)
    pal_seqs = {p.palindrome_sequence for p in pals}
    assert "GAATTC" in pal_seqs
    assert "GCGCGCGCGC" in pal_seqs

    # Terminal repeats uses inclusive >= min_length
    dr_seq = "ACGTTGGC" + "CTAGTCAGTA" + "ACGTTGGC"
    direct_reps, _, _ = find_all_repeats(dr_seq, min_length=8)
    term_reps = find_terminal_repeats(len(dr_seq), direct_reps, terminal_len=10, min_length=8)
    assert len(term_reps) == 1
    assert term_reps[0].repeat_sequence == "ACGTTGGC"


def test_complexity_boundary_and_long_sequence_no_overflow() -> None:
    """Verify Shannon entropy bounds, poly-A low complexity, single-base safety, and no int64 overflow."""
    # Poly-A: 0 Shannon entropy, low linguistic complexity (NOT 1.0!)
    poly_a = "A" * 50
    assert calculate_entropy(poly_a) == 0.0
    lc_poly_a = calculate_linguistic_complexity(poly_a)
    assert 0.0 < lc_poly_a < 0.1
    assert calculate_kmer_linguistic_complexity(poly_a, k=4) == pytest.approx(1.0 / (50 - 4 + 1))

    # Balanced 4-base sequence: exact 2.0 bits Shannon entropy
    assert calculate_entropy("ACGT" * 25) == pytest.approx(2.0, abs=1e-12)

    # Long random DNA (500 bp > 31 bp where old np.power(4, k) overflowed int64!)
    rng = random.Random(2026)
    random_dna = "".join(rng.choices("ACGT", k=500))
    lc_rand = calculate_linguistic_complexity(random_dna)
    assert 0.85 < lc_rand <= 1.0
    assert 1.95 < calculate_entropy(random_dna) <= 2.0
    assert calculate_lempel_ziv_complexity(random_dna) > calculate_lempel_ziv_complexity(poly_a)
    assert calculate_z_complexity(random_dna) > calculate_z_complexity(poly_a)

    # Single-base sequence does not raise ZeroDivisionError
    assert calculate_entropy("A") == 0.0
    assert calculate_lempel_ziv_complexity("A") == 0.0
    assert calculate_z_complexity("A") == 0.0
    assert calculate_linguistic_complexity("A") == 1.0


# ---------------------------------------------------------------------------
# 4. Full 0-Based vs. 1-Based Indexing Parity Across ALL Analysis Types
# ---------------------------------------------------------------------------


def test_zero_vs_one_based_indexing_parity_all_analyses() -> None:
    """Verify exact 0-based [start, end) <-> 1-based [start, end] parity across every analysis."""
    # Rich composite sequence containing ORFs, G4, homopolymer, direct repeat, inverted repeat, palindrome, and hairpin
    arm = "ACGTTGGC"
    rc_arm = reverse_complement(arm)
    seq = (
        "ATGGCTAGATGACCC"  # ORF +1 at [0, 12)
        + arm  # inverted repeat arm 1
        + "GGGGTTGGGGTTGGGGTTGGGG"  # G-quadruplex
        + "AAAAA"  # A-homopolymer
        + "GCGCGCTTTTGCGCGC"  # strong GC hairpin (6 bp stem, 4 nt loop)
        + "TTTT"
        + rc_arm  # inverted repeat arm 2
        + "ATGGCTAGATGA"  # direct repeat of ORF
        + "GAATTC"  # palindrome
    )

    cfg0 = SeqlintConfig(
        complexity_config=ComplexityConfig(window_size=20, kmer_size=4),
        gc_content_config=GCContentConfig(window_size=20, step_size=10),
        tm_config=TmConfig(window_size=20, step_size=10),
        repeat_config=RepeatConfig(min_repeat_length=6),
        hairpin_config=HairpinConfig(window_size=60),
        motif_config=MotifConfig(min_homopolymer_length=5),
        orf_config=ORFConfig(min_nt_length=9, calculate_cai=True, codon_table=ReferenceOrganism.E_COLI),
        use_one_based_indexing=False,
    )
    cfg1 = cfg0.model_copy(deep=True)
    cfg1.use_one_based_indexing = True

    res0 = analyze_sequence(seq, cfg0)
    res1 = analyze_sequence(seq, cfg1)

    # Confirm caller's config was not mutated
    assert cfg1.gc_content_config.use_one_based_indexing is False

    # 1. GC windowed locations
    assert res0.gc_content.windowed_gc is not None and res1.gc_content.windowed_gc is not None
    for w0, w1 in zip(res0.gc_content.windowed_gc.items, res1.gc_content.windowed_gc.items, strict=True):
        assert w1.location.start == w0.location.start + 1
        assert w1.location.end == w0.location.end

    # 2. Complexity windowed locations
    assert res0.complexity.windowed_shannon_entropy is not None and res1.complexity.windowed_shannon_entropy is not None
    for w0, w1 in zip(
        res0.complexity.windowed_shannon_entropy.items,
        res1.complexity.windowed_shannon_entropy.items,
        strict=True,
    ):
        assert w1.location.start == w0.location.start + 1
        assert w1.location.end == w0.location.end

    # 3. Tm windowed locations
    assert res0.melting_temperature.sliding_window_tm is not None
    assert res1.melting_temperature.sliding_window_tm is not None
    for w0, w1 in zip(
        res0.melting_temperature.sliding_window_tm.items,
        res1.melting_temperature.sliding_window_tm.items,
        strict=True,
    ):
        assert w1.location.start == w0.location.start + 1
        assert w1.location.end == w0.location.end

    # 4. Motifs (G-quadruplex + homopolymer)
    assert res0.motifs.g_quadruplexes and res1.motifs.g_quadruplexes
    assert res1.motifs.g_quadruplexes[0].start == res0.motifs.g_quadruplexes[0].start + 1
    assert res1.motifs.g_quadruplexes[0].end == res0.motifs.g_quadruplexes[0].end

    # 5. Repeats (direct, inverted INCLUDING tuple location_pairs, palindromes)
    assert res0.repeats.direct_repeats and res1.repeats.direct_repeats
    for dr0, dr1 in zip(res0.repeats.direct_repeats, res1.repeats.direct_repeats, strict=True):
        for l0, l1 in zip(dr0.locations, dr1.locations, strict=True):
            assert l1.start == l0.start + 1
            assert l1.end == l0.end

    assert res0.repeats.inverted_repeats and res1.repeats.inverted_repeats
    for ir0, ir1 in zip(res0.repeats.inverted_repeats, res1.repeats.inverted_repeats, strict=True):
        for (a0, b0), (a1, b1) in zip(ir0.location_pairs, ir1.location_pairs, strict=True):
            assert a1.start == a0.start + 1 and a1.end == a0.end
            assert b1.start == b0.start + 1 and b1.end == b0.end

    assert res0.repeats.palindromes and res1.repeats.palindromes
    for p0, p1 in zip(res0.repeats.palindromes, res1.repeats.palindromes, strict=True):
        assert p1.location.start == p0.location.start + 1
        assert p1.location.end == p0.location.end

    # 6. Hairpins
    assert res0.hairpin_analysis is not None and res1.hairpin_analysis is not None
    assert res0.hairpin_analysis.all_hairpins and res1.hairpin_analysis.all_hairpins
    for h0, h1 in zip(res0.hairpin_analysis.all_hairpins, res1.hairpin_analysis.all_hairpins, strict=True):
        assert h1.start == h0.start + 1
        assert h1.end == h0.end

    # 7. ORFs + CodonEntries + CAI values
    assert res0.orfs and res1.orfs
    assert len(res0.orf_cai_values) == len(res0.orfs)
    for o0, o1 in zip(res0.orfs, res1.orfs, strict=True):
        assert o1.start == o0.start + 1
        assert o1.stop == o0.stop
        assert o1.codon_entries[0].aa_index == o0.codon_entries[0].aa_index + 1
        assert o1.codon_entries[0].nucleotide_index == o0.codon_entries[0].nucleotide_index + 1

    # 8. Lossless round-trip: res0 -> to_one_based() -> to_zero_based()
    roundtrip = res0.to_one_based().to_zero_based()
    assert roundtrip.model_dump() == res0.model_dump()
