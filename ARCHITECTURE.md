# Architecture

The Rust workspace implements pure-Rust PTM site localization for `onsite` with zero
C++/PyOpenMS runtime dependencies while preserving numerical and metadata parity with
the Python reference package.

## Crate map

| Crate | Path | Responsibility |
|---|---|---|
| `onsite-core` | `crates/onsite-core` | Pure algorithms and domain types: monoisotopic residue/Unimod chemistry (`chemistry.rs`), theoretical fragment ion generation (`spectrum.rs`), statistical primitives (`stats.rs`), PSM records (`psm.rs`), AScore (`ascore.rs`), PhosphoRS (`phosphors.rs`), LucXor / LuciPHOr2 CID & HCD models + FLR (`lucxor.rs`, `lucxor/`), decoy-amino-acid global FLR (`decoy_flr.rs`), and 3-in-1 result merging (`merge.rs`). |
| `onsite-io` | `crates/onsite-io` | Format-agnostic mass-spectrometry and identification I/O: streaming mzML reader with parallel zlib+base64 decoding (`mzml.rs`), schema-adaptive `idParquet` reader/writer (`idparquet.rs`), OpenMS `idXML` 1.5 reader/writer (`idxml.rs`, `idxml/`), PSI `mzIdentML` 1.1/1.2 reader/writer (`mzid.rs`, `mzid/`), and automatic format dispatch (`id_io.rs`). |
| `onsite-cli` | `crates/onsite-cli` | Single-binary CLI (`onsite`) exposing `ascore`, `phosphors`, `lucxor`, `all`, and `decoy-flr` subcommands (`main.rs`, `commands.rs`), unified structured stderr logging (`logging.rs`), and workspace-wide structure checks (`tests/structure.rs`). |
| `onsite-py` | `crates/onsite-py` | Optional PyO3 (`abi3-py39`) native Python extension (`onsite_rs`) exposing batch runners (`run_ascore`, `run_phosphors`, `run_lucxor`, `run_all`, `compute_decoy_flr`) and in-memory single-PSM scorers (`score_ascore`, `score_phosphors`, `theoretical_spectrum`) with GIL release. |

## Data flow

```text
  mzML ──► onsite-io::SpectrumStore (parallel zlib+base64 decode, indexed by scan & nativeID)
                                                                               │
  idParquet / idXML / mzIdentML ──► onsite-io::read_identifications ───────────┤
                                                                               ▼
                                                 onsite-core (rayon parallel batch scoring)
                                                 ├─ ascore::run_ascore_batch
                                                 ├─ phosphors::run_phosphors_batch
                                                 ├─ lucxor::run_lucxor_batch (CID/HCD + FLR)
                                                 └─ merge::merge_algorithm_results (`all`)
                                                                               │
                                                                               ▼
  idParquet / idXML / mzIdentML ◄── onsite-io::write_identifications ◄─────────┘
```

## Design invariants

- **Zero PyOpenMS dependency:** All monoisotopic masses, OpenMS/Unimod mappings, neutral-loss
  ion ladders, XML readers/writers, and Arrow/Parquet serialization live in pure Rust.
- **Deterministic outputs:** All floating-point sorts use `f64::total_cmp`, RNG seeds are
  explicit, and parallel rayon stages collect results in input order so outputs do not vary
  with thread count.
- **Single-pass logging:** Library crates log only through the `log` facade; `onsite-cli`
  installs one locked stderr logger formatted as `[   12.3s] LEVEL stage: message`.
