from pydantic import BaseModel

from seqlint.datamodel import GCContentResults, HairpinAnalysisResults, MotifResults, SequenceAnalysis
from seqlint.datatypes import HairpinMatch, LocalFoldWithHairpins, Location, MotifMatch, WindowedData, WindowedValue
from seqlint.indexing import IndexConvertibleMixin


class TestComplexNestedIndexing:
    """Tests for complex nested structures with the IndexConvertibleMixin."""

    def test_sequence_analysis_conversion(self):
        """Test conversion of a complete SequenceAnalysis object with nested structures."""
        # Create locations to use in test
        loc1 = Location(start=10, end=20)
        loc2 = Location(start=30, end=40)

        # Create GC content with windowed data
        gc_content = GCContentResults(
            overall_gc=0.5,
            windowed_gc=WindowedData(
                items=[WindowedValue(location=loc1, value=0.6), WindowedValue(location=loc2, value=0.4)]
            ),
        )

        # Create motif results with complex dictionary structure
        motifs = MotifResults(
            matches=[MotifMatch(location=loc1, motif="ACGT", repeats=2)],
            homopolymer_runs={
                "A": [MotifMatch(location=Location(start=5, end=10), motif="AAAAA", repeats=1)],
                "T": [MotifMatch(location=Location(start=25, end=30), motif="TTTTT", repeats=1)],
            },
        )

        # Create hairpin analysis with nested structures
        hairpin = HairpinMatch(
            location=Location(start=15, end=25), stem_length=4, gc_content=0.5, sequence="GCGCTTAAGCGC"
        )

        fold = LocalFoldWithHairpins(
            structure="((((.....))))",
            energy=-2.5,
            sequence="GCGCTTAAGCGC",
            location=Location(start=10, end=30),
            hairpins=[hairpin],
        )

        hairpin_analysis = HairpinAnalysisResults(local_folds=[fold])

        # Create the full sequence analysis
        seq_analysis = SequenceAnalysis(
            sequence="ACGTACGTACGTACGT", gc_content=gc_content, motifs=motifs, hairpin_analysis=hairpin_analysis
        )

        # Convert to one-based indexing
        one_based = seq_analysis.to_one_based()

        # Verify all locations got converted
        # Check GC content windowed data
        assert one_based.gc_content.windowed_gc.items[0].location.start == 11
        assert one_based.gc_content.windowed_gc.items[0].location.end == 20
        assert one_based.gc_content.windowed_gc.items[1].location.start == 31
        assert one_based.gc_content.windowed_gc.items[1].location.end == 40

        # Check motifs
        assert one_based.motifs.matches[0].location.start == 11
        assert one_based.motifs.matches[0].location.end == 20

        # Check complex dictionary structure
        assert one_based.motifs.homopolymer_runs["A"][0].location.start == 6
        assert one_based.motifs.homopolymer_runs["A"][0].location.end == 10
        assert one_based.motifs.homopolymer_runs["T"][0].location.start == 26
        assert one_based.motifs.homopolymer_runs["T"][0].location.end == 30

        # Check hairpin analysis
        assert one_based.hairpin_analysis.local_folds[0].location.start == 11
        assert one_based.hairpin_analysis.local_folds[0].location.end == 30
        assert one_based.hairpin_analysis.local_folds[0].hairpins[0].location.start == 16
        assert one_based.hairpin_analysis.local_folds[0].hairpins[0].location.end == 25

        # Check that _indexing is set correctly at all levels
        assert hasattr(one_based, "_indexing")
        assert one_based._indexing == "one_based"
        assert one_based.gc_content._indexing == "one_based"
        assert one_based.motifs._indexing == "one_based"
        assert one_based.hairpin_analysis._indexing == "one_based"
        assert one_based.hairpin_analysis.local_folds[0]._indexing == "one_based"

        # Convert back to zero-based and verify
        zero_based = one_based.to_zero_based()
        assert zero_based.gc_content.windowed_gc.items[0].location.start == 10
        assert zero_based.motifs.matches[0].location.start == 10
        assert zero_based.hairpin_analysis.local_folds[0].location.start == 10

    def test_conversion_with_none_values(self):
        """Test that conversion handles None values correctly."""
        # Create a model with some None values
        gc_content = GCContentResults(
            overall_gc=0.5,
            windowed_gc=None,  # This is None
            windowed_gc_skew=WindowedData(items=[WindowedValue(location=Location(start=10, end=20), value=0.1)]),
        )

        # Convert
        one_based = gc_content.to_one_based()

        # Verify None is still None
        assert one_based.windowed_gc is None

        # But other fields are converted
        assert one_based.windowed_gc_skew.items[0].location.start == 11
        assert one_based._indexing == "one_based"

    def test_conversion_with_empty_collections(self):
        """Test that conversion handles empty collections correctly."""
        # Create a model with empty collections
        motifs = MotifResults(
            matches=[],  # Empty list
            homopolymer_runs={},  # Empty dict
        )

        # Convert
        one_based = motifs.to_one_based()

        # Verify empty collections are preserved
        assert one_based.matches == []
        assert one_based.homopolymer_runs == {}
        assert one_based._indexing == "one_based"

    def test_derived_properties_after_conversion(self):
        """Test that derived properties work correctly after conversion."""
        hairpin1 = HairpinMatch(
            location=Location(start=10, end=20), stem_length=5, gc_content=0.6, sequence="GCGCGAATTCGCGC"
        )

        hairpin2 = HairpinMatch(
            location=Location(start=30, end=40),
            stem_length=7,  # Longest stem
            gc_content=0.8,  # Highest GC
            sequence="GGGGCCCCGGGG",
        )

        fold = LocalFoldWithHairpins(
            structure="(((((....)))))",
            energy=-3.5,
            sequence="GCGCGAATTCGCGC",
            location=Location(start=5, end=25),
            hairpins=[hairpin1, hairpin2],
        )

        hairpin_analysis = HairpinAnalysisResults(local_folds=[fold])

        # Check properties before conversion
        assert hairpin_analysis.longest_hairpin_stem == 7
        assert hairpin_analysis.gc_richest_hairpin.gc_content == 0.8

        # Convert
        one_based = hairpin_analysis.to_one_based()

        # Check properties after conversion
        assert one_based.longest_hairpin_stem == 7  # Should be unchanged
        assert one_based.gc_richest_hairpin.gc_content == 0.8  # Should be unchanged

        # But locations should be converted
        assert one_based.all_hairpins[0].location.start == 11
        assert one_based.all_hairpins[1].location.start == 31
        assert one_based.gc_richest_hairpin.location.start == 31

    def test_generic_types_with_different_content(self):
        """Test conversion of generic types with different content types."""
        # WindowedData with float values
        windowed_float = WindowedData(items=[WindowedValue(location=Location(start=10, end=20), value=0.5)])

        # WindowedData with dict values
        windowed_dict = WindowedData(
            items=[WindowedValue(location=Location(start=10, end=20), value={"A": 0.3, "G": 0.2})]
        )

        # Create a model with both
        class TestModel(BaseModel, IndexConvertibleMixin):
            float_data: WindowedData[float]
            dict_data: WindowedData[dict]

        model = TestModel(float_data=windowed_float, dict_data=windowed_dict)

        # Convert
        one_based = model.to_one_based()

        # Verify both types are converted correctly
        assert one_based.float_data.items[0].location.start == 11
        assert one_based.dict_data.items[0].location.start == 11

        # And values are unchanged
        assert one_based.float_data.items[0].value == 0.5
        assert one_based.dict_data.items[0].value == {"A": 0.3, "G": 0.2}
