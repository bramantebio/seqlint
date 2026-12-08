# seqlint

Fast, pure-Python DNA sequence analysis: GC content, sequence complexity, nearest-neighbor melting temperature ($T_m$), thermodynamic DNA hairpins, motifs, repeats, open reading frames (ORFs), and Codon Adaptation Index (CAI) — with DNA/RNA support for GC/composition, ORFs, translation, and CAI.

Part of the Bramante `seq` suite (alongside `seqopt` and `seqsynth`) — built by [Bramante Biologics](https://bramantebio.com). Try our interactive codon optimizer and sequence tools at [bramantebio.com/tools/codon-optimizer](https://bramantebio.com/tools/codon-optimizer).

## Why `seqlint`

- **One cohesive biophysical linter:** Computes GC/AT content and sliding-window swings, SantaLucia/Owczarzy nearest-neighbor $T_m$ (matching Primer3 / IDT OligoAnalyzer reference values within $\pm 0.1\ ^\circ\text{C}$ across monovalent/$\text{Mg}^{2+}$/dNTP regimes), thermodynamic DNA hairpins, suffix-array repeats, G-quadruplexes, i-motifs, homopolymers, STRs, Trifonov/Shannon/LZ76/LZ77 complexity, 6-frame ORFs, and log-space CAI in a single pass.
- **Pure Python + NumPy, MIT-licensed:** Zero C-extension compilation, zero external binaries, and zero commercial-licensing restrictions.
- **Lossless 0-based ↔ 1-based coordinates:** Every result model defaults to Python 0-based half-open `[start, end)` intervals and converts recursively to 1-based closed `[start, end]` GenBank/GFF coordinates via `.to_one_based()` / `.to_zero_based()`.
- **Pipeline-ready typed models:** JSON-serializable Pydantic result and config models, frozen low-level feature types, `py.typed` marker, and `mypy --strict` coverage across the entire library.

## Capabilities

- **Pure Python + NumPy**: Zero C-extension build headaches and zero commercial-license traps (no ViennaRNA, no Primer3 binary bindings).
- **GC Content & Skew**: Overall and sliding-window GC fraction, GC skew, AT/AU skew, base composition (DNA and RNA), and subwindow GC swing.
- **Sequence Complexity**: Overflow-safe Trifonov linguistic complexity, k-mer linguistic complexity, Shannon entropy (bits/base), Lempel-Ziv 1976 (LZ76) complexity, and LZ77 greedy factorization complexity (`z_complexity`, global and windowed).
- **Melting Temperature ($T_m$)**: SantaLucia (1998) and Breslauer (1986) nearest-neighbor parameters with Owczarzy (2004, 2008) 3-regime monovalent/$\text{Mg}^{2+}$ salt correction, von Ahsen (2001) dNTP chelation equilibrium, DMSO/formamide adjustments, and Marmur-Doty long-duplex fallback.
- **Thermodynamic Hairpins**: Deterministic DNA stem-loop scanner using SantaLucia (1998) nearest-neighbor stem stacking + SantaLucia & Hicks (2004) loop initiation penalties + monovalent salt correction.
- **Motifs & Structural Elements**: Exact/regex/IUPAC motif search, canonical G-quadruplexes, i-motifs, homopolymer runs, tandem motif runs, and short tandem repeats (STRs).
- **Repeats**: Suffix-array and Kasai LCP detection of direct repeats, inverted repeats, palindromes, tandem repeats, and terminal repeats with maximal-repeat filtering.
- **ORFs & CAI**: Six-frame DNA/RNA ORF discovery, filtering (length, longest-per-stop-codon on both strands, containment), translation, and log-space geometric-mean CAI via `python-codon-tables`.
- **Typed Pydantic Models**: JSON-serializable Pydantic result and config models with frozen feature datatypes, `py.typed` marker, and `mypy --strict` coverage.

## Installation

```bash
pip install seqlint
```

Or with `uv`:

```bash
uv add seqlint
```

Requires Python 3.10+. Runtime dependencies: `numpy`, `pydantic`, `python-codon-tables`.

## Quick Start

```python
from seqlint import (
    ORFConfig,
    ReferenceOrganism,
    SeqlintConfig,
    analyze_sequence,
    calculate_cai,
    calculate_tm,
)

sequence = "ATGGCGAGCAAAGGAGAAGAACTTTTCACTGGAGTTGTCCCAATTCTTGTTGAATTAGATTAA"

# Run all analyses (GC, complexity, Tm, motifs, repeats, hairpins, ORFs)
config = SeqlintConfig(
    orf_config=ORFConfig(
        calculate_cai=True,
        codon_table=ReferenceOrganism.E_COLI,
    )
)
result = analyze_sequence(sequence, config=config)

print(f"GC content: {result.gc_content.overall_gc:.1%}")
print(f"Overall Tm: {result.melting_temperature.overall_tm:.1f} °C")
print(f"Shannon entropy: {result.complexity.shannon:.3f} bits")
print(f"ORFs found: {len(result.orfs)}")

# Run a targeted subset of analyses
gc_and_tm = analyze_sequence(sequence, analyses=["gc", "tm"])

# Direct helpers
tm = calculate_tm("CAGTCCAGTTCGAGTCAGTC", mv_conc=50.0, dv_conc=1.5, dntp_conc=0.6, dna_conc=50.0)
cai = calculate_cai(sequence, organism=ReferenceOrganism.E_COLI)
```

## Indexing Convention (0-Based vs. 1-Based)

By default, `seqlint` uses **Python-style 0-based half-open intervals** `[start, end)` where `sequence[start:end]` slices the exact feature, and `start <= end` on both forward (`strand=1`) and reverse (`strand=-1`) strands.

For bioinformatics compatibility (GenBank, GFF, primer coordinates), opt into **1-based closed intervals** `[start, end]` either via configuration or on any result object:

```python
from seqlint import SeqlintConfig, analyze_sequence

sequence = "ATGGCGAGCAAAGGAGAAGAACTTTTCACTGGAGTTGTCCCAATTCTTGTTGAATTAGATTAA"

# Option 1: Configure upfront
res_1based = analyze_sequence(sequence, config=SeqlintConfig(use_one_based_indexing=True))

# Option 2: Convert any result model losslessly back and forth
res_0based = analyze_sequence(sequence)
res_1based = res_0based.to_one_based()
res_roundtrip = res_1based.to_zero_based()
```

Conversion propagates recursively through every nested `Location`, `CodonEntry`, list, tuple (including `InvertedRepeat.location_pairs`), dictionary, and sub-model.

## API Summary

| Entry Point | Returns | Description |
| --- | --- | --- |
| `analyze_sequence(seq, config, analyses)` | `SequenceAnalysis` | Run all or selected analyses (`"gc"`, `"complexity"`, `"tm"`, `"motifs"`, `"repeats"`, `"hairpins"`, `"orfs"`, `"all"`). |
| `analyze_sequence_properties(seq, config, analyses)` | `SequenceAnalysis` | Run physicochemical sequence property analyses only (excludes ORFs). |
| `analyze_gc_content(seq, config)` | `GCContentResults` | Overall and windowed GC fraction, GC/AT skew, base composition, GC swing. |
| `analyze_complexity(seq, config)` | `ComplexityResults` | Linguistic, k-mer linguistic, Shannon entropy, LZ76, and LZ77 (`z_complexity`) complexity. |
| `analyze_tm(seq, config)` / `calculate_tm(...)` | `MeltingTemperatureResults` / `float` | Nearest-neighbor $T_m$, sliding-window $T_m$, and $T_m$ swing. |
| `analyze_local_hairpins(seq, config)` / `estimate_hairpin_delta_g(...)` | `HairpinAnalysisResults` / `float` | Thermodynamic DNA stem-loop scanning and $\Delta G$ estimation (kcal/mol). |
| `analyze_motifs(seq, config)` / `find_motifs(...)` | `MotifResults` / `list[MotifMatch]` | G-quadruplexes, i-motifs, homopolymers, motif runs, STRs, hybrid IUPAC/regex search. |
| `analyze_repeats(seq, config)` | `RepeatResults` | Direct, inverted, palindromic, tandem, and terminal repeats. |
| `analyze_orfs(seq, config)` / `find_orfs(...)` / `filter_orfs(...)` | `list[ORF]` | Six-frame DNA/RNA ORF discovery, filtering, translation, and codon mappings. |
| `calculate_cai(seq, organism)` / `calculate_orf_cai(orf, ...)` | `float` | Log-space geometric-mean Codon Adaptation Index using `ReferenceOrganism` tables. |

### Reference Organisms (`ReferenceOrganism`)

Enum values align with `python-codon-tables` and `seqopt`:

- `ReferenceOrganism.E_COLI` (`"e_coli_316407"`)
- `ReferenceOrganism.H_SAPIENS` (`"h_sapiens_9606"`)
- `ReferenceOrganism.S_CEREVISIAE` (`"s_cerevisiae_4932"`)
- `ReferenceOrganism.B_SUBTILIS` (`"b_subtilis_1423"`)
- `ReferenceOrganism.D_MELANOGASTER` (`"d_melanogaster_7227"`)
- `ReferenceOrganism.C_ELEGANS` (`"c_elegans_6239"`)
- `ReferenceOrganism.M_MUSCULUS` (`"m_musculus_10090"`)
- `ReferenceOrganism.M_MUSCULUS_DOMESTICUS` (`"m_musculus_domesticus_10092"`)
- `ReferenceOrganism.G_GALLUS` (`"g_gallus_9031"`)

## Verification

The test suite includes external-oracle golden tests verifying:

- **$T_m$ accuracy**: Verified across 40 oligo × salt/$\text{Mg}^{2+}$/dNTP regimes (50 mM $\text{Na}^+$, 1 M $\text{Na}^+$, 50 mM $\text{Na}^+$ + 1.5 mM $\text{Mg}^{2+}$ + 0.6 mM dNTP, low-salt divalent-dominant 10 mM $\text{Na}^+$ + 3 mM $\text{Mg}^{2+}$) including self-complementary (Dickerson-Drew dodecamer) and non-self-complementary duplexes — matching Primer3 / IDT OligoAnalyzer SantaLucia (1998) + Owczarzy (2008) values within $\pm 0.1\text{ }^\circ\text{C}$.
- **ORF & Translation**: Verified on canonical GenBank coding sequences (`eGFP`, `lacZ` $\alpha$-peptide, `AmpR`/$\beta$-lactamase) across all six reading frames (`+1/+2/+3/-1/-2/-3`), exact amino acid translation, and log-space CAI across reference organisms.
- **Thermodynamic Hairpins**: Verified that strong GC-rich stem-loops yield negative $\Delta G$ (kcal/mol) with exact stem/loop coordinates and dot-bracket structure, while unstructured homopolymers (poly-A) yield zero hairpins.
- **Indexing Parity**: Verified exact 0-based `[start, end)` ↔ 1-based `[start, end]` round-trip parity across every analysis result type.

## License

MIT License — Copyright (c) 2026 Bramante Biologics Corporation. See [LICENSE](LICENSE).
