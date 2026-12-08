import pytest
from pydantic import BaseModel, Field

from seqlint.datamodel import GCContentResults, HairpinAnalysisResults, MotifResults, SequenceAnalysis
from seqlint.datatypes import (
    ORF,
    CodonEntry,
    HairpinMatch,
    LocalFoldWithHairpins,
    Location,
    MotifMatch,
    WindowedData,
    WindowedValue,
)
from seqlint.indexing import IndexConvertibleMixin


class TestIndexConversion:
    """Tests for the basic conversion functionality of IndexConvertibleMixin."""

    def test_location_direct_conversion(self):
        """Test direct conversion of Location objects."""
        # Forward strand location
        loc = Location(start=10, end=20)

        # Location has its own to_one_based method
        one_based = loc.to_one_based()
        assert one_based.start == 11
        assert one_based.end == 20
        assert one_based.strand == 1  # Default is forward strand

        # Convert back to zero-based
        zero_based = one_based.to_zero_based()
        assert zero_based.start == 10
        assert zero_based.end == 20
        assert zero_based.strand == 1

        # Test with reverse strand - following standard genomic convention: start <= end
        reverse_loc = Location(start=10, end=20, strand=-1)
        assert reverse_loc.strand == -1

        # Convert reverse strand to one-based
        reverse_one_based = reverse_loc.to_one_based()
        assert reverse_one_based.start == 11
        assert reverse_one_based.end == 20
        assert reverse_one_based.strand == -1

        # Convert back to zero-based
        reverse_zero_based = reverse_one_based.to_zero_based()
        assert reverse_zero_based.start == 10
        assert reverse_zero_based.end == 20
        assert reverse_zero_based.strand == -1

    def test_simple_convertible_model(self):
        """Test a simple model with a Location object."""

        class SimpleLocationModel(BaseModel, IndexConvertibleMixin):
            loc: Location

        model = SimpleLocationModel(loc=Location(start=5, end=10))

        # Convert to one-based
        one_based = model.to_one_based()
        assert one_based.loc.start == 6
        assert one_based.loc.end == 10
        assert hasattr(one_based, "_indexing")
        assert one_based._indexing == "one_based"

        # Convert back to zero-based
        zero_based = one_based.to_zero_based()
        assert zero_based.loc.start == 5
        assert zero_based.loc.end == 10
        assert hasattr(zero_based, "_indexing")
        assert zero_based._indexing == "zero_based"

        # Converting again should return the same object
        assert model.to_zero_based() is model
        assert one_based.to_one_based() is one_based

    def test_model_with_location_list(self):
        """Test a model with a list of Location objects."""

        class LocationListModel(BaseModel, IndexConvertibleMixin):
            locations: list[Location]

        model = LocationListModel(locations=[Location(start=0, end=5), Location(start=10, end=15)])

        one_based = model.to_one_based()
        assert one_based.locations[0].start == 1
        assert one_based.locations[0].end == 5
        assert one_based.locations[1].start == 11
        assert one_based.locations[1].end == 15

        zero_based = one_based.to_zero_based()
        assert zero_based.locations[0].start == 0
        assert zero_based.locations[0].end == 5
        assert zero_based.locations[1].start == 10
        assert zero_based.locations[1].end == 15

    def test_model_with_location_dict(self):
        """Test a model with a dictionary containing Location objects."""

        class LocationDictModel(BaseModel, IndexConvertibleMixin):
            location_map: dict[str, Location]

        model = LocationDictModel(
            location_map={"first": Location(start=0, end=10), "second": Location(start=20, end=30)}
        )

        one_based = model.to_one_based()
        assert one_based.location_map["first"].start == 1
        assert one_based.location_map["first"].end == 10
        assert one_based.location_map["second"].start == 21
        assert one_based.location_map["second"].end == 30

        zero_based = one_based.to_zero_based()
        assert zero_based.location_map["first"].start == 0
        assert zero_based.location_map["first"].end == 10
        assert zero_based.location_map["second"].start == 20
        assert zero_based.location_map["second"].end == 30

    def test_nested_convertible_models(self):
        """Test nested models that are both convertible."""

        class NestedModel(BaseModel, IndexConvertibleMixin):
            loc: Location

        class ParentModel(BaseModel, IndexConvertibleMixin):
            nested: NestedModel

        model = ParentModel(nested=NestedModel(loc=Location(start=5, end=15)))

        # Convert to one-based
        one_based = model.to_one_based()
        assert one_based.nested.loc.start == 6
        assert one_based.nested.loc.end == 15

        # Indexing state should be set on both the parent and nested model
        assert hasattr(one_based, "_indexing")
        assert one_based._indexing == "one_based"
        assert hasattr(one_based.nested, "_indexing")
        assert one_based.nested._indexing == "one_based"

        # Convert back to zero-based
        zero_based = one_based.to_zero_based()
        assert zero_based.nested.loc.start == 5
        assert zero_based.nested.loc.end == 15
        assert hasattr(zero_based, "_indexing")
        assert zero_based._indexing == "zero_based"
        assert hasattr(zero_based.nested, "_indexing")
        assert zero_based.nested._indexing == "zero_based"


class TestRealWorldModels:
    """Tests for the conversion functionality on actual models from the codebase."""

    def test_motif_match_conversion(self):
        """Test conversion of MotifMatch objects."""
        motif = MotifMatch(location=Location(start=10, end=20), motif="ACGT", repeats=3)

        one_based = motif.to_one_based()
        assert one_based.location.start == 11
        assert one_based.location.end == 20

        zero_based = one_based.to_zero_based()
        assert zero_based.location.start == 10
        assert zero_based.location.end == 20

    def test_codon_entry_conversion(self):
        """Test conversion of CodonEntry objects with position indices."""
        codon_entry = CodonEntry(aa_index=0, nucleotide_index=0, codon="ATG", amino_acid="M")

        # Convert to one-based
        one_based = codon_entry.to_one_based()
        assert one_based.aa_index == 1  # 0+1
        assert one_based.nucleotide_index == 1  # 0+1
        assert one_based.codon == "ATG"  # These don't change
        assert one_based.amino_acid == "M"  # These don't change

        # Convert back to zero-based
        zero_based = one_based.to_zero_based()
        assert zero_based.aa_index == 0
        assert zero_based.nucleotide_index == 0
        assert zero_based.codon == "ATG"
        assert zero_based.amino_acid == "M"

    def test_orf_with_codon_entries_conversion(self):
        """Test conversion of ORF objects with embedded CodonEntry objects."""
        codon_entries = [
            CodonEntry(aa_index=0, nucleotide_index=0, codon="ATG", amino_acid="M"),
            CodonEntry(aa_index=1, nucleotide_index=3, codon="GCT", amino_acid="A"),
        ]

        orf = ORF(
            location=Location(start=10, end=16),
            length=6,
            sequence="ATGGCT",
            amino_acid_sequence="MA",
            codon_entries=codon_entries,
        )

        # Convert to one-based
        one_based = orf.to_one_based()
        assert one_based.location.start == 11  # 10+1
        assert one_based.location.end == 16
        assert one_based.codon_entries[0].aa_index == 1  # 0+1
        assert one_based.codon_entries[0].nucleotide_index == 1  # 0+1
        assert one_based.codon_entries[1].aa_index == 2  # 1+1
        assert one_based.codon_entries[1].nucleotide_index == 4  # 3+1

        # Convert back to zero-based
        zero_based = one_based.to_zero_based()
        assert zero_based.location.start == 10
        assert zero_based.location.end == 16
        assert zero_based.codon_entries[0].aa_index == 0
        assert zero_based.codon_entries[0].nucleotide_index == 0
        assert zero_based.codon_entries[1].aa_index == 1
        assert zero_based.codon_entries[1].nucleotide_index == 3

    def test_end_to_end_orf_analysis_conversion(self):
        """Test end-to-end indexing conversion of ORF analysis with a real sequence."""
        from seqlint.config import ORFConfig
        from seqlint.datamodel import SequenceAnalysis
        from seqlint.orfs import analyze_orfs

        # Simple sequence with a single ORF
        sequence = "ATGGCTAGATGA"  # ATG (start) + GCT + AGA + TGA (stop)

        # Run ORF analysis with min_nt_length=0 for short test sequences
        orfs = analyze_orfs(sequence, config=ORFConfig(min_nt_length=0))

        # Create a SequenceAnalysis object with these ORFs
        analysis = SequenceAnalysis(sequence=sequence, orfs=orfs)

        # Verify we found the expected ORF
        assert len(analysis.orfs) == 1
        assert analysis.orfs[0].start == 0
        assert analysis.orfs[0].stop == 12
        assert analysis.orfs[0].amino_acid_sequence == "MAR*"

        # Convert to 1-based indexing
        one_based = analysis.to_one_based()

        # Verify coordinates were updated correctly
        assert one_based.orfs[0].start == 1
        assert one_based.orfs[0].stop == 12  # This is already 1-based since it's inclusive

    def test_windowed_value_conversion(self):
        """Test conversion of WindowedValue objects."""
        windowed = WindowedValue(location=Location(start=0, end=10), value=0.75)

        one_based = windowed.to_one_based()
        assert one_based.location.start == 1
        assert one_based.location.end == 10
        assert one_based.value == 0.75  # Value should not change

        zero_based = one_based.to_zero_based()
        assert zero_based.location.start == 0
        assert zero_based.location.end == 10
        assert zero_based.value == 0.75

    def test_windowed_data_conversion(self):
        """Test conversion of WindowedData objects containing multiple WindowedValue items."""
        windowed_data = WindowedData(
            items=[
                WindowedValue(location=Location(start=0, end=10), value=0.5),
                WindowedValue(location=Location(start=10, end=20), value=0.6),
                WindowedValue(location=Location(start=20, end=30), value=0.7),
            ]
        )

        one_based = windowed_data.to_one_based()
        assert one_based.items[0].location.start == 1
        assert one_based.items[0].location.end == 10
        assert one_based.items[1].location.start == 11
        assert one_based.items[1].location.end == 20
        assert one_based.items[2].location.start == 21
        assert one_based.items[2].location.end == 30

        zero_based = one_based.to_zero_based()
        assert zero_based.items[0].location.start == 0
        assert zero_based.items[0].location.end == 10
        assert zero_based.items[1].location.start == 10
        assert zero_based.items[1].location.end == 20
        assert zero_based.items[2].location.start == 20
        assert zero_based.items[2].location.end == 30

    def test_hairpin_analysis_conversion(self):
        """Test conversion of HairpinAnalysisResults with LocalFoldWithHairpins and HairpinMatch."""
        hairpin = HairpinMatch(
            location=Location(start=5, end=15), stem_length=5, gc_content=0.6, sequence="GCGCGAATTCGCGC"
        )

        local_fold = LocalFoldWithHairpins(
            structure="(((((....))))))",
            energy=-3.5,
            sequence="GCGCGAATTCGCGC",
            location=Location(start=0, end=20),
            hairpins=[hairpin],
        )

        hairpin_analysis = HairpinAnalysisResults(local_folds=[local_fold])

        one_based = hairpin_analysis.to_one_based()
        assert one_based.local_folds[0].location.start == 1
        assert one_based.local_folds[0].location.end == 20
        assert one_based.local_folds[0].hairpins[0].location.start == 6
        assert one_based.local_folds[0].hairpins[0].location.end == 15

        zero_based = one_based.to_zero_based()
        assert zero_based.local_folds[0].location.start == 0
        assert zero_based.local_folds[0].location.end == 20
        assert zero_based.local_folds[0].hairpins[0].location.start == 5
        assert zero_based.local_folds[0].hairpins[0].location.end == 15


class TestComplexNestedStructures:
    """Tests for complex nested structures with the IndexConvertibleMixin."""

    def test_motif_results_with_complex_structure(self):
        """Test conversion of MotifResults with complex nested structures."""
        motif_results = MotifResults(
            matches=[
                MotifMatch(location=Location(start=0, end=5), motif="ACGT", repeats=1),
                MotifMatch(location=Location(start=10, end=15), motif="GCTA", repeats=1),
            ],
            homopolymer_runs={
                "A": [MotifMatch(location=Location(start=20, end=25), motif="AAAAA", repeats=1)],
                "T": [MotifMatch(location=Location(start=30, end=35), motif="TTTTT", repeats=1)],
            },
        )

        one_based = motif_results.to_one_based()

        # Check regular list
        assert one_based.matches[0].location.start == 1
        assert one_based.matches[0].location.end == 5
        assert one_based.matches[1].location.start == 11
        assert one_based.matches[1].location.end == 15

        # Check dict of lists
        assert one_based.homopolymer_runs["A"][0].location.start == 21
        assert one_based.homopolymer_runs["A"][0].location.end == 25
        assert one_based.homopolymer_runs["T"][0].location.start == 31
        assert one_based.homopolymer_runs["T"][0].location.end == 35

        zero_based = one_based.to_zero_based()

        # Check regular list
        assert zero_based.matches[0].location.start == 0
        assert zero_based.matches[0].location.end == 5
        assert zero_based.matches[1].location.start == 10
        assert zero_based.matches[1].location.end == 15

        # Check dict of lists
        assert zero_based.homopolymer_runs["A"][0].location.start == 20
        assert zero_based.homopolymer_runs["A"][0].location.end == 25
        assert zero_based.homopolymer_runs["T"][0].location.start == 30
        assert zero_based.homopolymer_runs["T"][0].location.end == 35

    def test_sequence_analysis_conversion(self):
        """Test conversion of a full SequenceAnalysis object with nested structure."""
        # Create a minimal SequenceAnalysis with some nested elements
        analysis = SequenceAnalysis(
            sequence="ACGTACGTACGT",
            motifs=MotifResults(matches=[MotifMatch(location=Location(start=0, end=4), motif="ACGT", repeats=1)]),
            gc_content=GCContentResults(
                windowed_gc=WindowedData(
                    items=[
                        WindowedValue(location=Location(start=0, end=6), value=0.5),
                        WindowedValue(location=Location(start=6, end=12), value=0.5),
                    ]
                )
            ),
        )

        one_based = analysis.to_one_based()

        # Check motif locations
        assert one_based.motifs.matches[0].location.start == 1
        assert one_based.motifs.matches[0].location.end == 4

        # Check windowed data
        assert one_based.gc_content.windowed_gc.items[0].location.start == 1
        assert one_based.gc_content.windowed_gc.items[0].location.end == 6
        assert one_based.gc_content.windowed_gc.items[1].location.start == 7
        assert one_based.gc_content.windowed_gc.items[1].location.end == 12

        zero_based = one_based.to_zero_based()

        # Check motif locations
        assert zero_based.motifs.matches[0].location.start == 0
        assert zero_based.motifs.matches[0].location.end == 4

        # Check windowed data
        assert zero_based.gc_content.windowed_gc.items[0].location.start == 0
        assert zero_based.gc_content.windowed_gc.items[0].location.end == 6
        assert zero_based.gc_content.windowed_gc.items[1].location.start == 6
        assert zero_based.gc_content.windowed_gc.items[1].location.end == 12


class TestEdgeCases:
    """Tests for edge cases and error handling with IndexConvertibleMixin."""

    def test_empty_collections(self):
        """Test conversion with empty collections (lists, dicts)."""

        class EmptyCollectionsModel(BaseModel, IndexConvertibleMixin):
            empty_list: list[Location] = Field(default_factory=list)
            empty_dict: dict[str, Location] = Field(default_factory=dict)

        model = EmptyCollectionsModel()

        one_based = model.to_one_based()
        assert one_based.empty_list == []
        assert one_based.empty_dict == {}

        zero_based = one_based.to_zero_based()
        assert zero_based.empty_list == []
        assert zero_based.empty_dict == {}

    def test_none_values(self):
        """Test conversion with None values."""

        class NoneValuesModel(BaseModel, IndexConvertibleMixin):
            loc: Location | None = None
            locations: list[Location] | None = None

        model = NoneValuesModel()

        one_based = model.to_one_based()
        assert one_based.loc is None
        assert one_based.locations is None

        zero_based = one_based.to_zero_based()
        assert zero_based.loc is None
        assert zero_based.locations is None

    def test_mixed_models(self):
        """Test models with both convertible and non-convertible nested objects."""

        class NonConvertibleModel(BaseModel):
            value: int

        class MixedModel(BaseModel, IndexConvertibleMixin):
            loc: Location
            non_convertible: NonConvertibleModel

        model = MixedModel(loc=Location(start=5, end=10), non_convertible=NonConvertibleModel(value=42))

        one_based = model.to_one_based()
        assert one_based.loc.start == 6
        assert one_based.loc.end == 10
        assert one_based.non_convertible.value == 42  # Should remain unchanged

        zero_based = one_based.to_zero_based()
        assert zero_based.loc.start == 5
        assert zero_based.loc.end == 10
        assert zero_based.non_convertible.value == 42  # Should remain unchanged

    def test_double_conversion(self):
        """Test that double conversion doesn't change the results."""

        # For models with the mixin
        class SimpleModel(BaseModel, IndexConvertibleMixin):
            loc: Location

        model = SimpleModel(loc=Location(start=10, end=20))

        # Convert to one-based
        one_based = model.to_one_based()
        assert one_based.loc.start == 11
        assert one_based.loc.end == 20

        # Convert to one-based again (should be idempotent for models with the mixin)
        double_one_based = one_based.to_one_based()
        assert double_one_based.loc.start == 11
        assert double_one_based.loc.end == 20
        assert double_one_based is one_based  # Should return the same object

        # Convert to zero-based twice
        zero_based = one_based.to_zero_based()
        double_zero_based = zero_based.to_zero_based()
        assert double_zero_based.loc.start == 10
        assert double_zero_based.loc.end == 20
        assert double_zero_based is zero_based  # Should return the same object

        # Location objects also track their indexing state directly
        loc = Location(start=10, end=20)

        # Convert to one-based
        loc_one_based = loc.to_one_based()
        assert loc_one_based.start == 11
        assert loc_one_based.end == 20
        assert loc_one_based.indexing == "one_based"

        # Repeated conversion should be idempotent
        loc_double_one_based = loc_one_based.to_one_based()
        assert loc_double_one_based.start == 11  # Should remain 11, not increment again
        assert loc_double_one_based.end == 20
        assert loc_double_one_based is loc_one_based  # Should return the same object

        # Convert back to zero-based
        loc_back_to_zero = loc_one_based.to_zero_based()
        assert loc_back_to_zero.start == 10
        assert loc_back_to_zero.end == 20
        assert loc_back_to_zero.indexing == "zero_based"


class TestReverseFeaturesHandling:
    """Tests for handling features on different strands."""

    def test_strand_awareness(self):
        """Test that Location properly handles strand information."""
        # Create locations on different strands with correct coordinates (start <= end)
        forward_loc = Location(start=5, end=15, strand=1)
        assert forward_loc.start == 5
        assert forward_loc.end == 15
        assert forward_loc.strand == 1

        reverse_loc = Location(start=5, end=15, strand=-1)
        assert reverse_loc.start == 5
        assert reverse_loc.end == 15
        assert reverse_loc.strand == -1

        # Zero-length locations (start == end) are valid
        point_loc = Location(start=10, end=10, strand=1)
        assert point_loc.start == 10
        assert point_loc.end == 10

        # Invalid coordinates (start > end) should raise error regardless of strand
        with pytest.raises(ValueError):
            Location(start=15, end=10, strand=1)

        with pytest.raises(ValueError):
            Location(start=15, end=10, strand=-1)

    def test_from_one_based_with_strand(self):
        """Test creating a Location from one-based coordinates with strand information."""
        # Create a forward strand location from 1-based coordinates
        forward_loc = Location.from_one_based(start=11, end=20, strand=1)
        assert forward_loc.start == 10  # Converted to 0-based
        assert forward_loc.end == 20
        assert forward_loc.strand == 1

        # Create a reverse strand location from 1-based coordinates
        reverse_loc = Location.from_one_based(start=11, end=20, strand=-1)
        assert reverse_loc.start == 10  # Converted to 0-based
        assert reverse_loc.end == 20
        assert reverse_loc.strand == -1

    def test_orf_with_reverse_strand(self):
        """Test that ORF objects correctly handle reverse strand locations."""
        # Create an ORF on reverse strand
        reverse_orf = ORF.from_positions(
            start=10,
            stop=20,
            length=11,
            sequence="ATGACTAATTAA",
            amino_acid_sequence="MTN*",
            strand=-1,
            reading_frame=0,
        )

        assert reverse_orf.location.start == 10
        assert reverse_orf.location.end == 20
        assert reverse_orf.location.strand == -1
        assert reverse_orf.strand == -1

        # Convert to one-based
        one_based = reverse_orf.to_one_based()
        assert one_based.location.start == 11  # 10 + 1
        assert one_based.location.end == 20  # End remains same in 1-based
        assert one_based.location.strand == -1
        assert one_based.strand == -1

        # Convert back to zero-based
        zero_based = one_based.to_zero_based()
        assert zero_based.location.start == 10
        assert zero_based.location.end == 20
        assert zero_based.location.strand == -1
        assert zero_based.strand == -1

    def test_mixin_without_pydantic_base_model_raises(self):
        class PlainObject(IndexConvertibleMixin):
            pass

        obj = PlainObject()
        with pytest.raises(TypeError, match="pydantic.BaseModel"):
            obj.to_one_based()

        obj._indexing = "one_based"  # type: ignore[attr-defined]
        with pytest.raises(TypeError, match="pydantic.BaseModel"):
            obj.to_zero_based()


if __name__ == "__main__":
    pytest.main(["-xvs", __file__])
