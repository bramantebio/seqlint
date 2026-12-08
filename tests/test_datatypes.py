# test_datatypes.py

import numpy as np
import pytest

from seqlint.datatypes import (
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


def test_location_init():
    loc = Location(start=0, end=10)
    assert loc.start == 0
    assert loc.end == 10


def test_location_invalid():
    with pytest.raises(ValueError):
        Location(start=10, end=5)


def test_windowed_data_length_mismatch():
    with pytest.raises(ValueError):
        WindowedData(values=np.array([1, 2]), locations=[Location(start=0, end=1)])


def test_direct_repeat_properties():
    dr = DirectRepeat(
        length=5,
        repeat_sequence="ATCGA",
        locations=[Location(start=0, end=5), Location(start=10, end=15)],
    )
    assert dr.length == 5
    assert dr.start_positions == [0, 10]


def test_inverted_repeat_init():
    ir = InvertedRepeat(
        length=6,
        repeat_sequence="ATCGAT",
        location_pairs=[(Location(start=0, end=6), Location(start=10, end=16))],
    )
    assert ir.length == 6


def test_palindrome_init():
    pal = Palindrome(length=4, palindrome_sequence="ATCG", location=Location(start=0, end=4))
    assert pal.length == 4


def test_motif_match_properties():
    mm = MotifMatch(location=Location(start=0, end=3), motif="ATC", repeats=1)
    assert mm.start == 0
    assert mm.end == 3


def test_hairpin_match_properties():
    hm = HairpinMatch(location=Location(start=0, end=10), stem_length=4, gc_content=50.0, sequence="ATCGATCGAT")
    assert hm.stem_length == 4
    assert hm.gc_content == 50.0


def test_datatypes_comparisons_conversions_and_validators():
    # Location comparisons with distinct start and with non-Location objects
    loc_a = Location(start=0, end=10)
    loc_b = Location(start=5, end=8)
    assert loc_a < loc_b
    assert loc_b > loc_a
    assert not (loc_a > loc_b)
    assert loc_a.__lt__("not_a_location") is NotImplemented
    assert loc_a.__gt__("not_a_location") is NotImplemented

    # Location.as_one_based_tuple for both 0-based and already-1-based instances
    assert loc_a.as_one_based_tuple() == (1, 10)
    assert loc_a.to_one_based().as_one_based_tuple() == (1, 10)

    # WindowedData empty and unsorted validation
    empty_wd = WindowedData[float](items=[])
    assert empty_wd.values == []
    assert empty_wd.locations == []
    with pytest.raises(ValueError, match="Windows must be sorted by location"):
        WindowedData[float](
            items=[
                WindowedValue(location=Location(start=5, end=10), value=1.0),
                WindowedValue(location=Location(start=0, end=5), value=2.0),
            ]
        )

    # HairpinMatch equality against non-HairpinMatch and LocalFoldWithHairpins position properties
    hm = HairpinMatch(location=Location(start=0, end=10), stem_length=4, gc_content=0.5, sequence="GCGCAAAAGC")
    assert (hm == "not_a_hairpin") is False
    assert hm.__eq__("not_a_hairpin") is NotImplemented

    fold = LocalFoldWithHairpins.from_positions(
        structure="((((..))))",
        energy=-2.5,
        sequence="GCGCAAAAGC",
        start_position=10,
        end_position=20,
        hairpins=[hm],
    )
    assert fold.start_position == 10
    assert fold.end_position == 20

    # CodonEntry idempotent conversions
    entry = CodonEntry(aa_index=0, nucleotide_index=0, codon="ATG", amino_acid="M")
    assert entry.to_zero_based() is entry
    entry_one = entry.to_one_based()
    assert entry_one.to_one_based() is entry_one
    assert entry_one.to_zero_based() == entry
