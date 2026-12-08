# test_orfs.py


import math

import pytest

from seqlint.config import ORFConfig
from seqlint.datatypes import ORF, CodonEntry
from seqlint.enums import ReferenceOrganism
from seqlint.orfs import (
    analyze_orfs,
    calculate_cai,
    calculate_orf_cai,
    filter_orfs,
    find_orfs,
    find_orfs_in_one_strand,
    get_codon_table,
    reverse_complement,
    translate_dna_to_aa,
)


class TestTranslateDnaToAa:
    def test_translate_dna(self):
        dna = "ATGGCTAGAAGCTGA"
        aa = translate_dna_to_aa(dna)
        assert aa == "MARS*"

    def test_translate_rna(self):
        rna = "AUGGCUAGAAGCUGA"
        aa = translate_dna_to_aa(rna)
        assert aa == "MARS*"

    def test_translate_partial_codon(self):
        dna = "ATGGCTAGAAGCTG"  # Last codon is incomplete (missing one base)
        aa = translate_dna_to_aa(dna)
        assert aa == "MARS"  # Should translate only complete codons

    def test_translate_with_invalid_codon(self):
        dna = "ATGGCNNNAAGCTGA"  # Contains an invalid codon with N's
        aa = translate_dna_to_aa(dna)
        assert "X" in aa  # X represents unknown amino acid
        assert aa == "MXXS*"

    def test_translate_empty_sequence(self):
        assert translate_dna_to_aa("") == ""

    def test_translate_with_custom_table(self):
        dna = "ATGGCTAGAAGCTGA"
        aa = translate_dna_to_aa(dna, table_name="standard")
        assert aa == "MARS*"


class TestFindOrfsInOneStrand:
    def test_find_simple_orf(self):
        # Simple sequence with one ORF
        sequence = "ATGGCTAGATGA"  # ATG...TGA: start to stop
        orfs = find_orfs_in_one_strand(sequence)

        assert len(orfs) == 1
        assert orfs[0].start == 0
        # Using half-open interval convention where stop is one past the last nucleotide
        assert orfs[0].stop == 12
        assert orfs[0].length == 12
        assert orfs[0].amino_acid_sequence == "MAR*"
        assert orfs[0].strand == 1

    def test_find_multiple_orfs(self):
        # 20-nt sequence containing three ORFs across reading frames 0 and 2:
        # Frame 0: ATG GCT AGA TGA     at [0, 12)  -> "MAR*"
        # Frame 2: ATG ATG CCA TGA     at [8, 20)  -> "MMP*"
        # Frame 2: ATG CCA TGA         at [11, 20) -> "MP*" (nested inside [8, 20))
        sequence = "ATGGCTAGATGATGCCATGA"
        orfs = find_orfs_in_one_strand(sequence)

        assert len(orfs) == 3

        by_span = {(orf.start, orf.stop): orf for orf in orfs}
        assert set(by_span) == {(0, 12), (8, 20), (11, 20)}

        assert by_span[(0, 12)].reading_frame == 0
        assert by_span[(0, 12)].sequence == "ATGGCTAGATGA"
        assert by_span[(0, 12)].amino_acid_sequence == "MAR*"

        assert by_span[(8, 20)].reading_frame == 2
        assert by_span[(8, 20)].sequence == "ATGATGCCATGA"
        assert by_span[(8, 20)].amino_acid_sequence == "MMP*"

        assert by_span[(11, 20)].reading_frame == 2
        assert by_span[(11, 20)].sequence == "ATGCCATGA"
        assert by_span[(11, 20)].amino_acid_sequence == "MP*"

    def test_no_orfs(self):
        # Sequence with no start codon
        sequence = "GCTAGATAGA"
        orfs = find_orfs_in_one_strand(sequence)
        assert len(orfs) == 0

    def test_find_orfs_with_rna(self):
        # Test with RNA sequence
        rna_sequence = "AUGGCUAGAUGA"  # AUG...UGA: start to stop
        orfs = find_orfs_in_one_strand(rna_sequence)

        assert len(orfs) == 1
        assert orfs[0].start == 0
        # Using half-open interval convention where stop is one past the last nucleotide
        assert orfs[0].stop == 12
        assert orfs[0].amino_acid_sequence == "MAR*"
        assert orfs[0].sequence == "AUGGCUAGAUGA"  # Should preserve RNA

    def test_codon_entries(self):
        sequence = "ATGGCTAGATGA"  # ATG...TGA: start to stop
        orfs = find_orfs_in_one_strand(sequence)

        assert len(orfs) == 1
        orf = orfs[0]

        # Check codon entries
        assert len(orf.codon_entries) == 4  # 4 codons: ATG, GCT, AGA, TGA

        # First codon should be ATG at position 0, amino acid M
        assert orf.codon_entries[0].codon == "ATG"
        assert orf.codon_entries[0].nucleotide_index == 0
        assert orf.codon_entries[0].aa_index == 0
        assert orf.codon_entries[0].amino_acid == "M"

        # Check codon mappings
        # Use codon_mapping method with by_amino_acid=False for nucleotide mapping
        assert 0 in orf.codon_mapping(by_amino_acid=False)
        assert orf.codon_mapping(by_amino_acid=False)[0]["codon"] == "ATG"
        # Use codon_mapping method with by_amino_acid=True for amino acid mapping
        assert 0 in orf.codon_mapping(by_amino_acid=True)
        assert orf.codon_mapping(by_amino_acid=True)[0]["amino_acid"] == "M"


class TestFindOrfs:
    def test_both_strands(self):
        # 19-nt sequence containing one forward ORF and one reverse-strand ORF:
        # Forward [0, 12):  ATGGCTAGATGA -> "MAR*"
        # Reverse [4, 19):  rev_comp(sequence[4:19]) = ATGATTTTCATCTAG -> "MIFI*"
        sequence = "ATGGCTAGATGAAAATCAT"
        orfs = find_orfs(sequence)

        forward_orfs = [orf for orf in orfs if orf.strand == 1]
        reverse_orfs = [orf for orf in orfs if orf.strand == -1]

        assert len(forward_orfs) == 1
        assert len(reverse_orfs) == 1

        fwd = forward_orfs[0]
        assert fwd.start == 0
        assert fwd.stop == 12
        assert fwd.length == 12
        assert fwd.sequence == "ATGGCTAGATGA"
        assert fwd.amino_acid_sequence == "MAR*"

        # Reverse-strand coordinates use standard genomic convention (start <= stop on forward axis)
        rev = reverse_orfs[0]
        assert rev.start == 4
        assert rev.stop == 19
        assert rev.length == 15
        assert rev.sequence == "ATGATTTTCATCTAG"
        assert reverse_complement(sequence[rev.start : rev.stop]) == rev.sequence
        assert rev.amino_acid_sequence == "MIFI*"

    def test_forward_strand_only(self):
        sequence = "ATGGCTAGATGA"
        orfs = find_orfs(sequence, strand=1)

        assert all(orf.strand == 1 for orf in orfs)
        assert len(orfs) == 1

    def test_reverse_strand_only(self):
        sequence = "TCATCTAGCCAT"  # Reverse complement: ATGGCTAGATGA
        orfs = find_orfs(sequence, strand=-1)

        assert len(orfs) == 1
        assert orfs[0].strand == -1
        assert orfs[0].start == 0
        assert orfs[0].stop == 12
        assert orfs[0].sequence == "ATGGCTAGATGA"
        assert orfs[0].amino_acid_sequence == "MAR*"

    def test_reverse_strand_coordinates(self):
        # 21-nt sequence with a forward ORF at [0, 12) and a reverse-strand ORF at [12, 21):
        # Forward [0, 12):  ATGGCTAGATGA -> "MAR*"
        # Reverse [12, 21): sequence[12:21] = TCAGGGCAT, rev_comp = ATGCCCTGA -> "MP*"
        sequence = "ATGGCTAGATGATCAGGGCAT"

        forward_orfs = find_orfs(sequence, strand=1)
        assert len(forward_orfs) == 1
        forward_orf = forward_orfs[0]
        assert forward_orf.start == 0
        assert forward_orf.stop == 12
        assert forward_orf.strand == 1
        assert forward_orf.amino_acid_sequence == "MAR*"

        reverse_orfs = find_orfs(sequence, strand=-1)
        assert len(reverse_orfs) == 1
        rev_orf = reverse_orfs[0]
        assert rev_orf.strand == -1
        assert rev_orf.start == 12
        assert rev_orf.stop == 21
        assert rev_orf.length == rev_orf.stop - rev_orf.start == 9
        assert rev_orf.sequence == "ATGCCCTGA"
        assert reverse_complement(sequence[rev_orf.start : rev_orf.stop]) == rev_orf.sequence
        assert rev_orf.amino_acid_sequence == "MP*"

    def test_reverse_strand_coordinates_detailed(self):
        """Verify reverse-strand coordinate projection, frame, and translation on a flanked ORF."""
        # 23-nt sequence whose reverse complement is ACCGATGACTAATTAATGCCTGA:
        # On the reverse complement, ATG ACT AAT TAA occupies [4, 16) (frame 1 -> signed_frame -2).
        # Projected onto the forward coordinate axis: [23 - 16, 23 - 4) = [7, 19).
        sequence = "TCAGGCATTAATTAGTCATCGGT"
        rc_sequence = reverse_complement(sequence)
        assert rc_sequence == "ACCGATGACTAATTAATGCCTGA"

        orfs = find_orfs(sequence, strand=-1)
        assert len(orfs) == 1

        orf = orfs[0]
        assert orf.strand == -1
        assert orf.start == 7
        assert orf.stop == 19
        assert orf.length == orf.stop - orf.start == 12
        assert orf.reading_frame == 1
        assert orf.signed_frame == -2
        assert orf.sequence == "ATGACTAATTAA"
        assert reverse_complement(sequence[orf.start : orf.stop]) == orf.sequence
        assert orf.amino_acid_sequence == "MTN*"


class TestFilterOrfs:
    def test_filter_by_nt_length(self):
        # Create ORFs with different nucleotide lengths
        orf1 = ORF.from_positions(
            start=0, stop=12, length=12, sequence="ATGGCTAGATGA", amino_acid_sequence="MAR*", strand=1, reading_frame=0
        )  # 12 nucleotides

        orf2 = ORF.from_positions(
            start=20,
            stop=44,
            length=24,
            sequence="ATGGCTAGACTAGATCGATCTTGA",
            amino_acid_sequence="MARLDRSL*",
            strand=1,
            reading_frame=0,
        )  # 24 nucleotides

        orf3 = ORF.from_positions(
            start=50,
            stop=101,
            length=51,
            sequence="ATGCTAGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGTGA",
            amino_acid_sequence="MLDRSSIDRSIDRSIDRSIDRS*",
            strand=1,
            reading_frame=0,
        )  # 51 nucleotides

        orfs = [orf1, orf2, orf3]

        # Filter with min_nt_length=6 (all should pass)
        filtered = filter_orfs(orfs, min_nt_length=6)
        assert len(filtered) == 3

        # Filter with min_nt_length=15 (orf2 and orf3 should pass)
        filtered = filter_orfs(orfs, min_nt_length=15)
        assert len(filtered) == 2
        assert orf2 in filtered
        assert orf3 in filtered

        # Filter with min_nt_length=30 (only orf3 should pass)
        filtered = filter_orfs(orfs, min_nt_length=30)
        assert len(filtered) == 1
        assert orf3 in filtered

    def test_remove_internal(self):
        # Create ORFs where one is contained within another
        outer_orf = ORF.from_positions(
            start=0,
            stop=30,
            length=30,
            sequence="ATGGCTAGATAGATGCCCTAGATAGATGA",
            amino_acid_sequence="MARRCPR*",
            strand=1,
            reading_frame=0,
        )
        internal_orf = ORF.from_positions(
            start=12, stop=24, length=12, sequence="ATGCCCTAGATA", amino_acid_sequence="MP*", strand=1, reading_frame=0
        )
        separate_orf = ORF.from_positions(
            start=40, stop=52, length=12, sequence="ATGGCTAGATGA", amino_acid_sequence="MAR*", strand=1, reading_frame=0
        )

        orfs = [internal_orf, outer_orf, separate_orf]

        # Filter with remove_internal=True and disable nucleotide length filter
        filtered = filter_orfs(orfs, remove_internal=True, min_nt_length=0)

        # Should keep outer_orf and separate_orf but remove internal_orf
        assert len(filtered) == 2
        assert outer_orf in filtered
        assert separate_orf in filtered
        assert internal_orf not in filtered

    def test_remove_internal_reverse_strand(self):
        # Reverse-strand ORFs where one is contained within another (start <= stop)
        outer_orf = ORF.from_positions(
            start=0,
            stop=30,
            length=30,
            sequence="ATGGCTAGATAGATGCCCTAGATAGATGA",
            amino_acid_sequence="MARRCPR*",
            strand=-1,  # Indicate reverse strand with strand=-1
            reading_frame=0,
        )
        internal_orf = ORF.from_positions(
            start=12,
            stop=24,
            length=12,
            sequence="ATGCCCTAGATA",
            amino_acid_sequence="MP*",
            strand=-1,  # Indicate reverse strand with strand=-1
            reading_frame=0,
        )
        separate_orf = ORF.from_positions(
            start=40,
            stop=52,
            length=12,
            sequence="ATGGCTAGATGA",
            amino_acid_sequence="MAR*",
            strand=-1,  # Indicate reverse strand with strand=-1
            reading_frame=0,
        )

        orfs = [internal_orf, outer_orf, separate_orf]

        # Filter with remove_internal=True and disable nucleotide length filter
        filtered = filter_orfs(orfs, remove_internal=True, min_nt_length=0)

        # Should keep outer_orf and separate_orf but remove internal_orf
        assert len(filtered) == 2
        assert outer_orf in filtered
        assert separate_orf in filtered
        assert internal_orf not in filtered

    def test_filter_longest_per_stop(self):
        # Create ORFs with same stop position but different lengths
        orf1 = ORF.from_positions(
            start=0, stop=12, length=12, sequence="ATGGCTAGATGA", amino_acid_sequence="MAR*", strand=1, reading_frame=0
        )

        # Same stop codon as orf1 but starting earlier (longer)
        orf2 = ORF.from_positions(
            start=-6,
            stop=12,
            length=18,
            sequence="GAACGAATGGCTAGATGA",
            amino_acid_sequence="ERMAR*",
            strand=1,
            reading_frame=0,
        )

        # Different stop codon
        orf3 = ORF.from_positions(
            start=20,
            stop=35,
            length=15,
            sequence="ATGGCTCGATCTTAA",
            amino_acid_sequence="MARS*",
            strand=1,
            reading_frame=0,
        )

        # Same stop as orf3 but different reading frame
        orf4 = ORF.from_positions(
            start=13,
            stop=35,
            length=22,
            sequence="ATGCCAGCTGCTCGATCTTAA",
            amino_acid_sequence="MPAARS*",
            strand=1,
            reading_frame=1,
        )

        # ORF on reverse strand
        orf5 = ORF.from_positions(
            start=50,
            stop=65,
            length=15,
            sequence="ATGGCTCGATCTTAA",
            amino_acid_sequence="MARS*",
            strand=-1,
            reading_frame=0,
        )

        orfs = [orf1, orf2, orf3, orf4, orf5]

        # Filter with only_longest_per_stop=True and disable nucleotide length filter
        filtered = filter_orfs(orfs, only_longest_per_stop=True, min_nt_length=0)

        # We should have 4 unique combinations of (stop position, strand, reading frame):
        # 1. orf2 (longest of orf1/orf2 group) - stop=12, strand=1, reading_frame=0
        # 2. orf3 - stop=35, strand=1, reading_frame=0
        # 3. orf4 - stop=35, strand=1, reading_frame=1 (different reading frame from orf3)
        # 4. orf5 - stop=65, strand=-1, reading_frame=0
        assert len(filtered) == 4

        # Check that we kept the longest for each stop position + reading frame combination
        assert orf2 in filtered  # Longer version of orf1/orf2 group
        assert orf3 in filtered  # Unique stop+frame combination
        assert orf4 in filtered  # Different reading frame from orf3
        assert orf5 in filtered  # Only one with its stop position on reverse strand


class TestCalculateOrfCai:
    def test_calculate_cai(self):
        # Create a test ORF
        orf = ORF.from_positions(
            start=0,
            stop=12,
            length=12,
            sequence="ATGGCTAGATGA",
            amino_acid_sequence="MAR*",
            strand=1,
            reading_frame=0,
            codon_entries=[
                CodonEntry(aa_index=0, nucleotide_index=0, codon="ATG", amino_acid="M"),
                CodonEntry(aa_index=1, nucleotide_index=3, codon="GCT", amino_acid="A"),
                CodonEntry(aa_index=2, nucleotide_index=6, codon="AGA", amino_acid="R"),
                CodonEntry(aa_index=3, nucleotide_index=9, codon="TGA", amino_acid="*"),
            ],
        )

        # Calculate CAI
        cai = calculate_orf_cai(orf)

        # CAI should be between 0 and 1
        assert 0 <= cai <= 1

    def test_calculate_cai_with_rna(self):
        # Create a test ORF with RNA
        orf = ORF.from_positions(
            start=0,
            stop=12,
            length=12,
            sequence="AUGGCUAGAUGA",
            amino_acid_sequence="MAR*",
            strand=1,
            reading_frame=0,
            codon_entries=[
                CodonEntry(aa_index=0, nucleotide_index=0, codon="AUG", amino_acid="M"),
                CodonEntry(aa_index=1, nucleotide_index=3, codon="GCU", amino_acid="A"),
                CodonEntry(aa_index=2, nucleotide_index=6, codon="AGA", amino_acid="R"),
                CodonEntry(aa_index=3, nucleotide_index=9, codon="UGA", amino_acid="*"),
            ],
        )

        # Calculate CAI
        cai = calculate_orf_cai(orf)

        # CAI should be between 0 and 1
        assert 0 <= cai <= 1

    def test_calculate_cai_with_custom_weights(self):
        # Create a test ORF
        orf = ORF.from_positions(
            start=0, stop=12, length=12, sequence="ATGGCTAGATGA", amino_acid_sequence="MAR*", strand=1, reading_frame=0
        )

        # Create custom weights where all codons have weight 1.0
        custom_weights = {"ATG": 1.0, "GCT": 1.0, "AGA": 1.0, "TGA": 1.0}

        # Calculate CAI with custom weights
        cai = calculate_orf_cai(orf, reference_weights=custom_weights)

        # With all weights = 1.0, CAI should be 1.0
        assert cai == 1.0

    def test_calculate_cai_edge_cases(self):
        # Empty sequence
        orf = ORF.from_positions(
            start=0, stop=0, length=0, sequence="", amino_acid_sequence="", strand=1, reading_frame=0
        )
        assert calculate_orf_cai(orf) == 0.0

        # Sequence with only N's
        orf = ORF.from_positions(
            start=0, stop=12, length=12, sequence="NNNNNNNNNNNN", amino_acid_sequence="XXXX", strand=1, reading_frame=0
        )
        assert calculate_orf_cai(orf) == 0.0

        # Unknown codons in custom weights are skipped; zero-weight codon yields 0.0
        assert math.isclose(calculate_cai("ATGGCTTAA", reference_weights={"ATG": 1.0}), 1.0)
        assert calculate_cai("ATGGCTTAA", reference_weights={"ATG": 1.0, "GCT": 0.0}) == 0.0


def test_orfs_tables_empty_default_and_one_based():
    # Empty sequence returns no ORFs
    assert find_orfs("") == []

    # get_codon_table supports default, alias, and ReferenceOrganism enum
    ecoli_tbl = get_codon_table()
    human_tbl = get_codon_table("human")
    human_enum_tbl = get_codon_table(ReferenceOrganism.H_SAPIENS)
    assert "M" in ecoli_tbl and "ATG" in ecoli_tbl["M"]
    assert human_tbl == human_enum_tbl

    # Mutating a returned codon table must not corrupt internal caches
    orig_atg_freq = ecoli_tbl["M"]["ATG"]
    ecoli_tbl["M"]["ATG"] = 0.0
    ecoli_tbl["FAKE"] = {"AAA": 1.0}
    fresh_tbl = get_codon_table()
    assert fresh_tbl["M"]["ATG"] == orig_atg_freq
    assert "FAKE" not in fresh_tbl

    with pytest.raises(ValueError, match="Unknown codon table"):
        get_codon_table("nonexistent_species")

    # analyze_orfs with config=None and with use_one_based_indexing=True
    seq = "CCCATGGCTAGATGACCC"
    orfs_default = analyze_orfs(seq)
    assert len(orfs_default) == 1
    assert orfs_default[0].start == 3
    assert orfs_default[0].stop == 15

    orfs_one = analyze_orfs(seq, ORFConfig(use_one_based_indexing=True))
    assert len(orfs_one) == 1
    assert orfs_one[0].start == 4
    assert orfs_one[0].stop == 15
    assert orfs_one[0].codon_entries[0].aa_index == 1
    assert orfs_one[0].codon_entries[0].nucleotide_index == 1
