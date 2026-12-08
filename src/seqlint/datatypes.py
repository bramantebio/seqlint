"""Core immutable Pydantic data structures for sequence features and windows."""

from __future__ import annotations

from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from seqlint.indexing import IndexConvertibleMixin

T = TypeVar("T")


class Location(BaseModel):
    """Genomic interval on a sequence.

    By default uses 0-based half-open coordinates ``[start, end)``.
    Standard genomic convention: ``start <= end`` regardless of ``strand``.
    """

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    start: int
    end: int
    strand: int = Field(default=1, description="Strand: 1 for forward, -1 for reverse")
    indexing: str = Field(default="zero_based", exclude=True)

    @model_validator(mode="after")
    def _check_positions(self) -> Location:
        if self.start > self.end:
            raise ValueError("Start position must be less than or equal to end position, regardless of strand.")
        return self

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Location):
            return NotImplemented
        if self.start != other.start:
            return self.start < other.start
        return self.end < other.end

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Location):
            return NotImplemented
        if self.start != other.start:
            return self.start > other.start
        return self.end > other.end

    @classmethod
    def from_one_based(cls, start: int, end: int, strand: int = 1) -> Location:
        """Create a 0-based half-open ``Location`` from 1-based closed ``[start, end]`` coordinates."""
        return cls(start=start - 1, end=end, strand=strand)

    def as_one_based_tuple(self) -> tuple[int, int]:
        """Return 1-based closed ``(start, end)`` coordinates."""
        if self.indexing == "one_based":
            return (self.start, self.end)
        return (self.start + 1, self.end)

    def to_one_based(self) -> Location:
        """Convert to a new ``Location`` with 1-based closed ``[start, end]`` coordinates."""
        if self.indexing == "one_based":
            return self
        return Location(start=self.start + 1, end=self.end, strand=self.strand, indexing="one_based")

    def to_zero_based(self) -> Location:
        """Convert from 1-based closed back to 0-based half-open ``[start, end)`` coordinates."""
        if self.indexing == "zero_based":
            return self
        return Location(start=self.start - 1, end=self.end, strand=self.strand, indexing="zero_based")


class WindowedValue(BaseModel, Generic[T], IndexConvertibleMixin):
    """Represents a single windowed analysis measurement at one ``Location``."""

    model_config = ConfigDict(validate_assignment=True, frozen=True, arbitrary_types_allowed=True)

    location: Location
    value: T


class WindowedData(BaseModel, Generic[T], IndexConvertibleMixin):
    """Ordered container for sliding-window analysis results."""

    model_config = ConfigDict(validate_assignment=True, frozen=True, arbitrary_types_allowed=True)

    items: list[WindowedValue[T]]

    @property
    def values(self) -> list[T]:
        """Get list of values across all windows."""
        return [w.value for w in self.items]

    @property
    def locations(self) -> list[Location]:
        """Get list of locations across all windows."""
        return [w.location for w in self.items]

    @model_validator(mode="after")
    def _check_windows(self) -> WindowedData[T]:
        if not self.items:
            return self
        if not all(w1.location < w2.location for w1, w2 in zip(self.items, self.items[1:], strict=False)):
            raise ValueError("Windows must be sorted by location")
        return self


class DirectRepeat(BaseModel, IndexConvertibleMixin):
    """Exact direct repeat occurring at two or more positions on a sequence."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    length: int
    repeat_sequence: str
    locations: list[Location]

    @property
    def start_positions(self) -> list[int]:
        return [loc.start for loc in self.locations]


class InvertedRepeat(BaseModel, IndexConvertibleMixin):
    """Exact inverted repeat (reverse-complement pair) occurring at distinct loci."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    length: int
    repeat_sequence: str
    location_pairs: list[tuple[Location, Location]]


class Palindrome(BaseModel, IndexConvertibleMixin):
    """Self-complementary palindromic sequence (``seq == reverse_complement(seq)``)."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    length: int
    palindrome_sequence: str
    location: Location


class MotifMatch(BaseModel, IndexConvertibleMixin):
    """A single motif occurrence in a sequence."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    location: Location
    motif: str
    repeats: int

    @property
    def start(self) -> int:
        return self.location.start

    @property
    def end(self) -> int:
        return self.location.end


class HairpinMatch(BaseModel, IndexConvertibleMixin):
    """A single thermodynamically evaluated DNA stem-loop (hairpin) structure.

    Attributes:
        location: Span of the hairpin ``[start, end)`` in the sequence.
        stem_length: Number of paired bases in each arm of the stem.
        loop_length: Number of unpaired bases in the hairpin loop.
        delta_g: Estimated folding free energy (kcal/mol; negative is favorable).
        gc_content: Fraction of G/C bases in the hairpin sequence (0.0 to 1.0).
        sequence: Nucleotide sequence of the hairpin span.
        structure: Dot-bracket secondary structure notation for the hairpin.
    """

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    location: Location
    stem_length: int
    gc_content: float
    sequence: str
    loop_length: int = 0
    delta_g: float = 0.0
    structure: str = ""

    @property
    def start(self) -> int:
        return self.location.start

    @property
    def end(self) -> int:
        return self.location.end

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HairpinMatch):
            return NotImplemented
        return (
            self.location == other.location
            and self.stem_length == other.stem_length
            and self.loop_length == other.loop_length
            and self.sequence == other.sequence
        )

    def __hash__(self) -> int:
        return hash((self.location, self.stem_length, self.loop_length, self.sequence))


class LocalFoldWithHairpins(BaseModel, IndexConvertibleMixin):
    """Represents a local sequence window and its detected hairpin structures."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    structure: str
    energy: float
    sequence: str
    location: Location
    hairpins: list[HairpinMatch]

    @property
    def start_position(self) -> int:
        """Start position of the local window."""
        return self.location.start

    @property
    def end_position(self) -> int:
        """End position of the local window."""
        return self.location.end

    @classmethod
    def from_positions(
        cls,
        structure: str,
        energy: float,
        sequence: str,
        start_position: int,
        end_position: int,
        hairpins: list[HairpinMatch],
    ) -> LocalFoldWithHairpins:
        """Create a ``LocalFoldWithHairpins`` from raw start/end coordinates."""
        return cls(
            structure=structure,
            energy=energy,
            sequence=sequence,
            location=Location(start=start_position, end=end_position),
            hairpins=hairpins,
        )


class CodonEntry(BaseModel, IndexConvertibleMixin):
    """A single codon inside an ORF with its amino acid and relative nucleotide index."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    aa_index: int
    nucleotide_index: int
    codon: str
    amino_acid: str
    indexing: str = Field(default="zero_based", exclude=True)

    def to_one_based(self) -> CodonEntry:
        """Convert codon and amino acid indices to 1-based indexing."""
        if self.indexing == "one_based":
            return self
        return CodonEntry(
            aa_index=self.aa_index + 1,
            nucleotide_index=self.nucleotide_index + 1,
            codon=self.codon,
            amino_acid=self.amino_acid,
            indexing="one_based",
        )

    def to_zero_based(self) -> CodonEntry:
        """Convert codon and amino acid indices back to 0-based indexing."""
        if self.indexing == "zero_based":
            return self
        return CodonEntry(
            aa_index=self.aa_index - 1,
            nucleotide_index=self.nucleotide_index - 1,
            codon=self.codon,
            amino_acid=self.amino_acid,
            indexing="zero_based",
        )


class ORF(BaseModel, IndexConvertibleMixin):
    """Represents an Open Reading Frame (ORF) in a DNA or RNA sequence."""

    model_config = ConfigDict(validate_assignment=True, frozen=True)

    location: Location
    length: int
    sequence: str
    amino_acid_sequence: str
    reading_frame: int = Field(default=0)  # 0, 1, or 2
    codon_entries: list[CodonEntry] = Field(default_factory=list)
    cai: float | None = None
    cai_codon_table: str | None = None

    @property
    def strand(self) -> int:
        """Strand of the ORF (1 for forward, -1 for reverse)."""
        return self.location.strand

    @property
    def signed_frame(self) -> int:
        """Bioinformatics 1-indexed signed reading frame (+1/+2/+3 or -1/-2/-3)."""
        return self.strand * (self.reading_frame + 1)

    @property
    def start(self) -> int:
        """Start coordinate of the ORF (always ``<= stop`` regardless of strand)."""
        return self.location.start

    @property
    def stop(self) -> int:
        """End coordinate of the ORF (always ``>= start`` regardless of strand)."""
        return self.location.end

    @classmethod
    def from_positions(
        cls,
        start: int,
        stop: int,
        length: int,
        sequence: str,
        amino_acid_sequence: str,
        strand: int = 1,
        reading_frame: int = 0,
        codon_entries: list[CodonEntry] | None = None,
        cai: float | None = None,
        cai_codon_table: str | None = None,
    ) -> ORF:
        """Create an ``ORF`` from raw start and stop positions."""
        return cls(
            location=Location(start=start, end=stop, strand=strand),
            length=length,
            sequence=sequence,
            amino_acid_sequence=amino_acid_sequence,
            reading_frame=reading_frame,
            codon_entries=codon_entries or [],
            cai=cai,
            cai_codon_table=cai_codon_table,
        )

    def codon_mapping(self, by_amino_acid: bool = False) -> dict[int, dict[str, Any]]:
        """Return a mapping of nucleotide or amino-acid indices to codon details."""
        if by_amino_acid:
            return {
                entry.aa_index: {
                    "codon": entry.codon,
                    "amino_acid": entry.amino_acid,
                    "nucleotide_index": entry.nucleotide_index,
                }
                for entry in self.codon_entries
            }
        return {
            entry.nucleotide_index: {
                "codon": entry.codon,
                "amino_acid": entry.amino_acid,
                "aa_index": entry.aa_index,
            }
            for entry in self.codon_entries
        }
