# Architecture

The Rust workspace implements pure-Rust PTM site localization for `onsite` with zero
C++/PyOpenMS runtime dependencies while preserving numerical and metadata parity with
the Python reference package.

## Crate map

| Crate | Path | Responsibility |
|---|---|---|
| `onsite-core` | `crates/onsite-core` | Pure algorithms and domain types: PSI ProForma 2.0-native peptidoform IR, direct parser, and formatters (`proforma.rs`, `proforma/`), monoisotopic residue/element/formula/UniMod/PSI-MOD chemistry (`chemistry.rs`), theoretical fragment ion generation (`spectrum.rs`), statistical primitives (`stats.rs`), PSM records (`psm.rs`), AScore (`ascore.rs`), PhosphoRS (`phosphors.rs`), LucXor / LuciPHOr2 CID & HCD models + FLR (`lucxor.rs`, `lucxor/`; the localized modification is a `LucXorTarget` in `lucxor/target.rs`: phospho, or any row of the PTM table), decoy-amino-acid global FLR (`decoy_flr.rs`), 3-in-1 result merging (`merge.rs`), the data-driven table of localizable modifications keyed by Unimod accession (`ptm.rs`, `data/ptms.tsv`), and site localization of any table modification with the PhosphoRS isoform model reported as QPX modification candidates (`localize.rs`), optionally with LucXor scores per class (`lucxor/ptmbatch.rs`, `localize --score lucxor`). |
| `onsite-io` | `crates/onsite-io` | Format-agnostic mass-spectrometry and identification I/O: streaming mzML reader with parallel zlib+base64 decoding (`mzml.rs`), schema-adaptive `idParquet` reader/writer (`idparquet.rs`), OpenMS `idXML` 1.5 reader/writer (`idxml.rs`, `idxml/`), PSI `mzIdentML` 1.1/1.2 reader/writer (`mzid.rs`, `mzid/`), automatic format dispatch (`id_io.rs`), and the QPX PSM table reader and `modification_candidates` writer (`qpx.rs`). |
| `onsite-cli` | `crates/onsite-cli` | Single-binary CLI (`onsite`) exposing `ascore`, `phosphors`, `lucxor`, `all`, `decoy-flr`, and `localize` subcommands (`main.rs`, `commands.rs`, `localize.rs`), unified structured stderr logging (`logging.rs`), and workspace-wide structure checks (`tests/structure.rs`). |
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
- **PTM table decoys:** the `decoy` column of `data/ptms.tsv` lists one or more decoy
  residues (`A`, `AG`), each neither a target residue nor a Unimod site of the modification, or
  `*` for every non-target residue (the LucXor phospho convention). A decoy site carries the
  mass and neutral losses of the first target residue.
- **LucXor targets:** the localized modification is a `LucXorTarget` (`lucxor/target.rs`):
  phospho (the `onsite lucxor` path) or one row of the PTM table (`localize --score lucxor`,
  `lucxor/ptmbatch.rs`). A rule target takes its decoy residues from the `decoy` column, leaves
  unambiguous PSMs out of the FLR fit, scales the decoy-to-real ratio of the FLR by the wrong real
  placements per decoy placement, and makes the global FLR monotone; phospho is unchanged.
  `PtmRuns` (`lucxor/ptmbatch.rs`) scores several runs, each with its own model, and fits the
  FLR per run and class; a run with too few decoy PSMs for its own FLR takes the FLR fitted on
  the class over all the runs.
  Rule targets carry no neutral losses in `localize`, which refuses classes labile under the
  activation (and ETD/EThcD, since only b/y ions are scored).
- **Label swap:** in isobaric-labelled data (TMTpro, TMT6plex, iTRAQ4plex, iTRAQ8plex;
  `ptm::LABEL_UNIMODS`) the label sits on every free lysine, so a lysine-targeted modification
  replaces the label of its residue. When a target residue of a rule carries a label, `localize`
  and the LucXor rule targets score the PSM in label-swap mode (`ptm::label_swap`): the
  candidates are the target residues that carry the modification or the label, the base peptide
  has the label on each of them, and placing the modification adds its mass minus the label mass.
  The localized peptidoform puts the label on every candidate that does not carry the
  modification. A bare target residue is not a candidate. PSMs without a label on a target
  residue, and the phospho target, are scored as before.
- **QPX runs:** `localize` localizes only the QPX rows whose `run_file_name` is the run of the
  mzML (`qpx::run_stem`: last path component, spectrum-file extension removed, lower case) and
  writes every other row back unchanged; a null `posterior_error_probability` gives a NaN PSM
  score, so such rows never train the LucXor model.
- **Single-pass logging:** Library crates log only through the `log` facade; `onsite-cli`
  installs one locked stderr logger formatted as `[   12.3s] LEVEL stage: message`.

## Documented differences from archived Python `onsite` (`v0.0.6`)

On the bundled `data/` benchmarks (`rep1` and `rep2`), Rust `onsite` achieves 0 peptidoform
localization differences against the archived Python `v0.0.6` reference (`legacy-python` branch
with pyOpenMS 3.6.0) on AScore, PhosphoRS, and LucXor CID, guarded in CI by
`crates/onsite-cli/tests/parity.rs`. The following intentional behavioral improvements and
edge-case differences are documented explicitly:

- **`onsite all` algorithm score columns:** Rust writes each algorithm's real localization score
  into `AScore_best_score`, `PhosphoRS_score`, and `Luciphor_delta_score`, and retains
  `PhosphoRS_site_delta` and `percolator_q_value` metadata. Python `onsite all` previously copied
  the search-engine PEP into all three fields.
- **AScore on >40 aa phosphopeptides:** Both implementations leave >40 aa phosphopeptides
  unscored (`AScore_pep_score = -1.0`), matching the original 40-residue peptide-length bound.
  Rust omits padded `AScore_N = 1000` site columns rather than claiming certainty on an unscored
  peptide.
- **PhosphoRS exact binomial tail:** Rust sums the full exact binomial tail in
  `phosphors_binomial_tail` rather than truncating terms with `log_term < -50`. At 0.05 Da the
  difference is ~1e-9; at 0.5 Da site probabilities can differ by up to ~0.025% (site delta up
  to ~0.19) with zero localization changes.
- **Per-PSM error handling and exit status:** Missing spectra, unparseable peptidoforms, and
  unresolved modifications emit `log::warn!` diagnostics, increment `stats.errors`, retain
  partial scored output on disk, and exit non-zero (exit 1). Python crashes while writing
  `idParquet` without producing output.
- **Permutation limits:** Both `PhosphoRSConfig::max_permutations` and
  `LucXorConfig::max_num_perm` (`--max-num-perm`) default to `0` (unlimited, matching Python).
  Passing a positive cap enables bounded enumeration with explicit warnings when exceeded.
- **Binary and extension naming:** The standalone Rust CLI binary is named `onsite` and preserves
  the subcommands and legacy `-in`/`-id`/`-out` flags of the archived Python CLI, with two
  deliberate compatibility differences: `--log-file` and `--rt-tolerance` on `lucxor` are accepted
  with deprecation warnings and ignored (all logs are written to stderr and spectra are matched by
  spectrum reference/scan rather than retention time). Python users can install the
  zero-dependency native extension as `onsite_rs` from `crates/onsite-py`.
