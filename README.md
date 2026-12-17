# onsite

[![Rust CI](https://github.com/bigbio/onsite/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/bigbio/onsite/actions/workflows/rust.yml)
[![JPR Paper](https://img.shields.io/badge/J.%20Proteome%20Res.-10.1021%2Facs.jproteome.6c00570-blue)](https://doi.org/10.1021/acs.jproteome.6c00570)
[![Docs](https://img.shields.io/badge/docs-onsite.quantms.org-teal)](https://onsite.quantms.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![GitHub Repo stars](https://img.shields.io/github/stars/bigbio/onsite)

**onsite** is a fast, pure-Rust framework for mass spectrometry post-translational modification (PTM) site localization and false localization rate (FLR) estimation. It implements **AScore**, **PhosphoRS**, **LucXor (LuciPHOr2)**, an in-memory **3-in-1 merged runner (`all`)**, and unified **pAla decoy-amino-acid global FLR (`decoy-flr`)** with native `mzML`, `idParquet`, `idXML`, and `mzIdentML` I/O, PSI **ProForma 2.0** internal representation, and zero PyOpenMS/C++ runtime dependencies.

> **Migration notice — Legacy Python (`v0.0.6`) vs. Pure Rust (`main`)**
>
> - The **last Python/PyOpenMS-based PR** merged to `main` was **[PR #59](https://github.com/bigbio/onsite/pull/59)** (`0fac7da`), followed by the final legacy Python release **[`v0.0.6`](https://github.com/bigbio/onsite/tree/v0.0.6)** (`85e1643`).
> - The pure-Rust workspace (with verified `0`-diff localization parity against Python `v0.0.6`) was introduced in **[PR #61](https://github.com/bigbio/onsite/pull/61)** (`fa44ff9`).
> - The archived Python/PyOpenMS codebase is preserved intact on the **[`legacy-python`](https://github.com/bigbio/onsite/tree/legacy-python)** branch and remains installable via `pip install pyonsite==0.0.6`.
> - For Python users who want zero-dependency native Rust acceleration, optional PyO3 bindings (`onsite_rs`) are provided in [`crates/onsite-py`](crates/onsite-py).

## Key Features

- **Three Localization Algorithms + Unified Merger:** AScore (`[cite:beausoleil2006_ascore]`), PhosphoRS (`[cite:taus2011_phosphors]`), LucXor/LuciPHOr2 CID & HCD (`[cite:fermin2013_luciphor]`, `[cite:fermin2015_luciphor2]`), and single-load `onsite all` merging.
- **Native LucXor FLR (recommended) and a decoy-AA supplement:** the FLR to report is the native LucXor FLR (`onsite lucxor` for phospho, `onsite localize --score lucxor` for PTM-table classes; see [Which FLR to use](#which-flr-to-use)). Cross-tool phospho-alanine (pAla) global FLR (`onsite decoy-flr`, `[cite:ramsbottom2022_ptm_flr]`) is kept as a supplement for putting the three algorithms on one decoy scale.
- **Pure-Rust Multi-Format I/O:** Streaming parallel `mzML` decoding plus native read/write support for `idParquet`, OpenMS `idXML` 1.5, and PSI `mzIdentML` 1.1/1.2.
- **PSI ProForma 2.0-Native IR:** Direct parsing and formatting of ProForma 2.0 peptidoforms (`[cite:leduc2022_proforma]`), UniMod/PSI-MOD ontologies, mass deltas, formulas, and OpenMS notation.
- **Fast & Low Memory:** **14×–39× faster** single-threaded (up to **~50×** at 4 threads) and **9.6×–21.1× lower peak memory** than legacy Python/PyOpenMS `v0.0.6`, with deterministic multi-threaded execution via Rayon.
- **spectrumAI Variant Validation:** `onsite variant` validates a fixed single-amino-acid variant position from b/y support and flanking-ion evidence, using spectrumAI-compatible PSM tables and output columns.
- **Optional Python Bindings:** Zero-dependency PyO3 extension (`abi3-py39`) in [`crates/onsite-py`](crates/onsite-py) with GIL-released batch and single-PSM scoring.

## Benchmarks & Statistics

### 1. Rust vs. Legacy Python (`v0.0.6` / PyOpenMS 3.6.0) — Speed, Memory & Parity

Measured on the bundled synthetic phosphopeptide library datasets in [`data/`](data/) (`rep1`: 55 MB mzML, 2,592 MS2 spectra, 152 PSMs; `rep2`: 55 MB mzML, 2,465 MS2 spectra, 168 PSMs; warm-cache median wall-clock time and peak RSS on Apple Silicon macOS):

| Dataset | Command | Python `v0.0.6` (1t) | Rust (1t) | Speedup (1t) | Rust (4t) | Python RSS | Rust RSS | Memory Reduction |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rep1` | `ascore` (`--add-decoys`) | 2.13 s | 0.127 s | **16.8×** | 0.108 s | 239.2 MB | 24.8 MB | **9.7×** |
| `rep1` | `phosphors` (`--add-decoys`) | 2.02 s | 0.130 s | **15.6×** | 0.108 s | 239.5 MB | 25.0 MB | **9.6×** |
| `rep1` | `lucxor` (CID, 0.5 Da) | 2.34 s | 0.132 s | **17.7×** | 0.110 s | 259.2 MB | 25.5 MB | **10.2×** |
| `rep1` | `lucxor` (HCD, 0.05 Da) | 2.61 s | 0.149 s | **17.6×** | 0.114 s | 424.7 MB | 25.9 MB | **16.4×** |
| `rep1` | `all` (3-in-1 merged) | 4.41 s | 0.142 s | **31.0×** | 0.116 s | 284.9 MB | 29.0 MB | **9.8×** |
| `rep2` | `ascore` (`--add-decoys`) | 2.58 s | 0.180 s | **14.4×** | 0.106 s | 240.1 MB | 25.0 MB | **9.6×** |
| `rep2` | `phosphors` (`--add-decoys`) | 2.36 s | 0.133 s | **17.8×** | 0.108 s | 242.7 MB | 25.1 MB | **9.7×** |
| `rep2` | `lucxor` (CID, 0.5 Da) | 3.33 s | 0.134 s | **24.8×** | 0.114 s | 266.2 MB | 25.9 MB | **10.3×** |
| `rep2` | `lucxor` (HCD, 0.05 Da) | 3.61 s | 0.167 s | **21.7×** | 0.122 s | 549.3 MB | 26.0 MB | **21.1×** |
| `rep2` | `all` (3-in-1 merged) | 5.76 s | 0.148 s | **39.0×** | 0.116 s | 297.4 MB | 29.6 MB | **10.0×** |

- **CI parity against Python `v0.0.6` (`pyopenms 3.6.0`):** [`crates/onsite-cli/tests/parity.rs`](crates/onsite-cli/tests/parity.rs) verifies **0** peptidoform localization differences on all 152 (`rep1`) and 168 (`rep2`) PSMs for AScore (score/site tol `<= 1e-11`) and LucXor CID (site tol `<= 0.025`, peptide tol `<= 0.04`), and **0** peptidoform differences across compared PhosphoRS rows (site probability tol `<= 0.05` percentage points; rows where the Python baseline was unscored at `-1` while Rust scored `>= 0` are skipped before comparison).

### 2. Large-Scale Phosphoproteomics Benchmark (`PXD000138`, Repository Evaluation)

Repository `PXD000138` comparative benchmark using unified `mzML`/`idParquet` inputs at 1% PSM-FDR (see [`docs/benchmark.md`](docs/benchmark.md) for full details: well-resolved/uncertain/global FLR columns use tool-specific quality thresholds, while the 1% and 5% pAla FLR columns use the unfiltered cumulative pAla FLR curve without tool-specific thresholds; for the separate published benchmark study, see Yue et al., *J. Proteome Res.* 2026 `[cite:yue2026_onsite]`):

| Tool | Total PSMs | Total Phospho Sites | Well-Resolved Sites | Uncertain Sites | Global FLR (Filtered) | Sites at 1% pAla FLR | Sites at 5% pAla FLR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AScore** | 111,747 | 101,382 | 52,906 | 23,628 | 2.83% | **85,626** | **86,167** |
| **LucXor** | 111,588 | 117,341 | 51,468 | 38,970 | 3.04% | 82,349 | 84,397 |
| **PhosphoRS** | 111,747 | 107,552 | 50,000 | 26,354 | **1.42%** | 80,618 | 81,473 |
| **LuciPHOr (Java)** | 111,588 | 118,625 | 48,186 | 37,337 | 2.37% | 75,626 | 77,101 |

![FLR Cumulative Curve](docs/images/flr_cumulative_curve.png)

## Installation

### Rust CLI (Recommended)

Prebuilt binaries for Linux, macOS, and Windows are published on [GitHub Releases](https://github.com/bigbio/onsite/releases), and container images are published to GHCR:

```bash
docker pull ghcr.io/bigbio/onsite:0.1.0
docker run --rm -v "$PWD:/data" ghcr.io/bigbio/onsite:0.1.0 onsite --version
```

Or build from source with Rust **1.88+** (MSRV):

```bash
git clone https://github.com/bigbio/onsite.git
cd onsite

# Build release binary (target/release/onsite)
cargo build --release --workspace --locked

# Or install directly into ~/.cargo/bin
cargo install --path crates/onsite-cli --locked
```

### Optional Native Python Bindings (`onsite_rs`)

Zero Python runtime dependencies (Python >= 3.9, `abi3`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release --manifest-path crates/onsite-py/Cargo.toml --locked
```

### Legacy Python / PyOpenMS (`v0.0.6`, Archived)

If you need the legacy pure-Python/PyOpenMS implementation:

```bash
pip install pyonsite==0.0.6
# or from git:
git clone -b legacy-python https://github.com/bigbio/onsite.git
```

## Usage

### Unified Rust CLI

Input (`-id`) and output (`-out`) formats are auto-detected from extension: **`.idparquet`**, **`.idXML`**, or **`.mzid`** (legacy single-dash `-in`/`-id`/`-out` flags remain accepted alongside `-i`/`-d`/`-o` and `--in-file`/`--id-file`/`--out-file`).

```bash
# AScore phosphorylation site localization
onsite ascore -in spectra.mzML -id identifications.idparquet -out ascore_out.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 4 --add-decoys

# PhosphoRS phosphorylation site localization
onsite phosphors -in spectra.mzML -id identifications.idparquet -out phosphors_out.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 4 --add-decoys

# LucXor / LuciPHOr2 localization with native local & global FLR
onsite lucxor -in spectra.mzML -id identifications.idparquet -out lucxor_out.idparquet \
    --fragment-method HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 4

# Run all three algorithms in memory (single mzML load) and merge results
onsite all -in spectra.mzML -id identifications.idparquet -out merged.idparquet \
    --fragment-method CID --fragment-mass-tolerance 0.05 --threads 4 --add-decoys

# Supplement: cross-tool decoy-amino-acid (pAla) global FLR comparison (not the recommended FLR)
onsite decoy-flr \
    --ascore ascore_out.idparquet \
    --phosphors phosphors_out.idparquet \
    --lucxor lucxor_out.idparquet \
    --q-value-threshold 0.01 --flr-threshold 0.05 --out-prefix flr_curves

# Any modification of the PTM table (crates/onsite-core/data/ptms.tsv, keyed by Unimod):
# QPX PSM input -> modification_candidates with site probabilities
onsite localize -in spectra.mzML -id entry.psm.parquet -out localized.psm.parquet \
    --ptm UNIMOD:1 --ptm UNIMOD:121 --activation HCD --threads 4

# spectrumAI-style validation of a fixed SAAV position:
# PSM table columns: sequence, reference_file_name, scan_number, peptidoform, position
onsite variant -in run.mzML -id psms.csv -out variant.tsv \
    --fragment-mass-tolerance 0.02 --fragment-mass-unit Da

# Same, plus LucXor delta score, local and global FLR per PTM-table class
onsite localize -in spectra.mzML -id entry.psm.parquet -out localized.psm.parquet \
    --ptm UNIMOD:1 --activation HCD --score lucxor
```

In the PTM table, the `decoy` column names the decoy residues used for decoy-amino-acid FLR: one residue (`A`), several (`AG`), or `*` for every residue that is not a target residue.

Global logging flags: `--quiet` / `-q` (warnings & errors only; `decoy-flr` still writes its summary table to stdout) and `--verbose` / `-v` (debug diagnostics to stderr).

### Command-Line Options

#### `onsite ascore` & `onsite phosphors`

| Option | Default | Description |
|---|---|---|
| `-i`, `--in-file` (`-in`) | required | Input `mzML` spectrum file |
| `-d`, `--id-file` (`-id`) | required | Input identifications (`.idparquet`, `.idXML`, `.mzid`) |
| `-o`, `--out-file` (`-out`) | required | Output identifications (`.idparquet`, `.idXML`, `.mzid`) |
| `--fragment-mass-tolerance` | `0.05` | Fragment mass tolerance |
| `--fragment-mass-unit` | `Da` | Tolerance unit (`Da` or `ppm`) |
| `--threads` | `1` | Parallel worker threads (`0` = all logical cores) |
| `--add-decoys` | `false` | Add Alanine (`PhosphoDecoy`) candidate sites for the pAla decoy-residue estimate (supplement; not the recommended FLR) |
| `--compute-all-scores` | `false` | Run AScore, PhosphoRS, and LucXor and merge results |

#### `onsite lucxor`

| Option | Default | Description |
|---|---|---|
| `-i`, `--input-spectrum` (`-in`) | required | Input `mzML` spectrum file |
| `-d`, `--input-id` (`-id`) | required | Input identifications (`.idparquet`, `.idXML`, `.mzid`) |
| `-o`, `--output` (`-out`) | required | Output identifications (`.idparquet`, `.idXML`, `.mzid`) |
| `--fragment-method` | `CID` | Fragmentation model (`CID` Gaussian or `HCD` KDE) |
| `--fragment-mass-tolerance` | `0.5` | Fragment mass tolerance |
| `--fragment-mass-unit` | `Da` | Tolerance unit (`Da` or `ppm`) |
| `--min-mz` | `150.0` | Minimum fragment m/z |
| `--target-modifications` | `Phospho (S/T/Y)` | Target modification list |
| `--neutral-losses` | `sty -H3PO4 -97.97690` | Neutral loss patterns |
| `--decoy-mass` | `79.966331` | Decoy modification mass shift |
| `--max-charge-state` | `5` | Maximum precursor charge state |
| `--max-peptide-length` | `40` | Maximum peptide length |
| `--max-num-perm` | `0` | Max permutations per peptide (`0` = unlimited) |
| `--modeling-score-threshold` | auto | High-confidence PSM cutoff for model training |
| `--min-num-psms-model` | `50` | Minimum training PSMs |
| `--threads` | `1` | Parallel worker threads (`0` = all logical cores) |
| `--seed` | `42` | Deterministic RNG seed |
| `--disable-split-by-charge` | `false` | Train a single pooled model across charges |
| `--add-decoys` | `false` | Include `PhosphoDecoy (A)` as target modification |

#### `onsite localize`

| Option | Default | Description |
|---|---|---|
| `-i`, `--in-file` (`-in`) | required | Input `mzML` spectrum file; several files (space or comma separated), one per run, need a QPX PSM table with the rows of all of them |
| `-d`, `--id-file` (`-id`) | required | QPX PSM table (`*.psm.parquet`) or identifications (`.idparquet`, `.idXML`, `.mzid`) |
| `-o`, `--out-file` (`-out`) | required | Output; a QPX PSM table when the input is one |
| `--ptm` | required | Modifications to localize, as Unimod accessions of the PTM table (comma-separated or repeated) |
| `--ptm-table` | embedded table | PTM table replacing the embedded one (same columns) |
| `--activation` | `HCD` | `HCD` or `CID`; `ETD` and `EThcD` are refused (only b/y ions are scored). Classes the table marks labile under the activation are refused |
| `--fragment-mass-tolerance` | `0.05` | Fragment mass tolerance |
| `--fragment-mass-unit` | `Da` | Tolerance unit (`Da` or `ppm`) |
| `--threads` | `1` | Parallel worker threads (`0` = all logical cores) |
| `--add-decoys` | `false` | Add each class's decoy residues as candidate sites (see below; supplement, not the recommended FLR) |
| `--add-neutral-losses` | `false` | Score neutral-loss fragment ions |
| `--max-num-perm` | `0` | Skip peptides with more isoforms than this; `0` applies a cap of 1,000,000. Skipped localizations are counted in the summary |
| `--score` | `phosphors` | `phosphors` or `lucxor` (see below) |

PSMs with `is_decoy` true (any input format) are not localized, do not train the LucXor model and do not enter its FLR; they are written back unchanged. When a PSM has no spectrum in the mzML or its peptidoform cannot be parsed, the output is still written and `localize` exits 1.

With a QPX PSM table, only the rows whose `run_file_name` is the run of the mzML (file name without folder and extension, case-insensitive) are localized; rows of other runs are written back unchanged, and a table with no row of that run is refused. Only one known spectrum-file extension is removed from each name (after a trailing `.gz`), so `sample.raw.mzML` is the run `sample.raw` and matches neither `sample` nor `sample.raw` in the table; rename such a file to `sample.mzML`. Because the folder is dropped, rows whose `run_file_name` values match the run but come from different folders (`batch1/s1.raw` and `batch2/s1.raw`) are refused; split such a table by run. `modification_candidates` must be a list of structs (a `LargeList` column is refused); null elements in it are skipped with a warning and are not written back. Training PSMs for `--score lucxor` are chosen by the `posterior_error_probability` column; rows where it is null never train the model, and a class with no usable PEP is skipped with a warning.

With several `mzML` files, every run is localized with its own spectra and (with `--score lucxor`) its own LucXor model, and the table is written once. The FLR of a class is fitted on the PSMs of the run itself; a run whose class has fewer than 2 real or 2 decoy PSMs above the minimum delta score for that takes the FLR fitted on the PSMs of the class over all the runs given (the log says how many runs and PSMs). Give the runs of one class and one kind of data together (for example the fractions of one experiment); the pooled fit assumes the delta scores of the runs are comparable. A single file behaves as before.

`--add-decoys` adds the decoy residues of each class (the `decoy` column) as candidate sites of the PhosphoRS-style scoring. Their candidates are written with the name `<Name>Decoy` (for example `AcetylDecoy`) and no accession, in the same `alternative_group` as the target sites, so the target probabilities of a PSM then sum to less than 1. It has no effect on the LucXor scores: LucXor always scores the decoy placements of the class's decoy residues.

#### `onsite variant`

| Option | Default | Description |
|---|---|---|
| `-i`, `--in-file` (`-in`) | required | Input `mzML` spectrum file |
| `-d`, `--id-file` (`-id`) | required | spectrumAI PSM table (`CSV`/`TSV`, optionally `.gz`) |
| `-o`, `--out-file` (`-out`) | required | Output table (`CSV`/`TSV` by extension) |
| `--fragment-mass-tolerance` | `0.02` | Fragment-ion tolerance |
| `--fragment-mass-unit` | `Da` | Tolerance unit (`Da` or `ppm`) |

The input table must have `sequence`, `scan_number`, `peptidoform` and
`position` columns. It must contain rows from **one source only**:
`reference_file_name` is optional for a single mzML, and a table with more than
one distinct value is refused with a clear error. Split a multi-run table by
`reference_file_name` and run the command once per mzML, so two runs sharing a
scan number cannot silently cross-reference each other.
`position` is a 1-based residue position, or `canonical` / `non-canonical` to
compute match statistics without a variant-status call. The output keeps the
input columns and appends the spectrumAI evidence columns (`status`,
`ions_support`, `support_ions`, `sum.supportions.intensity`,
`flanking_ions_support`, `flanking_ions`, `sum.flanking.ions.intensity`,
`matched_ions` and the fragment-intensity summaries).

#### `onsite decoy-flr`

| Option | Default | Description |
|---|---|---|
| `--ascore`, `--phosphors`, `--lucxor` | optional | One or more localization result files (`.idparquet`/`.idXML`/`.mzid`) |
| `--q-value-threshold` | `0.01` | Shared PSM q-value cutoff (`< 0` disables filtering) |
| `--flr-threshold` | `0.05` | Global FLR cutoff for site yield summary |
| `--no-collapse` | `false` | Do not collapse redundant `(peptide, position)` observations |
| `--out-prefix` | none | Write `<prefix>_<tool>_flr.csv` FLR curves |

### Python API (`onsite_rs`, Optional)

```python
import onsite_rs

# Batch localization on disk (GIL-released, zero PyOpenMS dependency)
stats = onsite_rs.run_ascore(
    "spectra.mzML", "identifications.idparquet", "ascore_out.idparquet",
    fragment_mass_tolerance=0.05, fragment_mass_unit="Da", threads=4, add_decoys=True,
)

# In-memory single-PSM scoring
res = onsite_rs.score_ascore(
    "AS[UNIMOD:21]PEPTIDESK", charge=2, mz=[200.1, 350.2], intensity=[100.0, 500.0]
)
```

## Interpreting Output: PSM-FDR vs. Localization FLR

Localization tools assume identifications are already filtered at the PSM level (e.g. 1% PSM-FDR). Localization controls an orthogonal error axis — the **false localization rate (FLR)** (*"is the PTM placed on the right residue?"*):

| Algorithm | Primary Score | Per-Site Confidence Metadata | Typical Cutoff | Native FLR? |
|---|---|---|---|---|
| **AScore** | Best site AScore (higher = better) | `AScore_site_scores`, `AScore_pep_score`, `AScore_1..N`, `ProForma` | AScore >= 13 (~99%) | No (supplement: `decoy-flr`) |
| **PhosphoRS** | Peptide binomial *P* (lower = better) | `PhosphoRS_site_probs` (0–100%), `PhosphoRS_site_delta` | prob >= 75% (or >= 99%) | No (supplement: `decoy-flr`) |
| **LucXor** | `Luciphor_delta_score` (higher = better) | `Luciphor_site_scores`, `Luciphor_local_flr`, `Luciphor_global_flr` | `Luciphor_local_flr` <= 0.05 | **Yes** |

### Which FLR to use

Report the native LucXor FLR: `onsite lucxor` for phospho, `onsite localize --score lucxor` for the classes of the PTM table. Its decoy placements are scored inside the localization step on the usual search (S, T, Y and oxidized M for phospho), and the FLR is fitted on the real and decoy delta scores (`[cite:fermin2013_luciphor]`, `[cite:fermin2015_luciphor2]`); no alanine phosphorylation is added to the search. On the synthetic phospho-Y peptides of PXD009449 (about 99 independent peptides, one dataset) the native FLR estimate was above the observed error (estimated 1.59 %, observed 0.87 % at the end of its curve; on another PSM selection of the same raw files it was below at a global FLR of 0.05, 1.38 % against 2.12 %, with a wide interval), whereas a search-level pAla FLR (`[cite:ramsbottom2022_ptm_flr]`, T/A estimate `[cite:camacho2023_ptm_evidence]`) had point estimates below the observed error (3.85 % estimated, 6.85 % observed at a nominal 5 % for the LucXor top site) and cost identifications (11.9 % fewer peptide sequences). With one dataset and wide intervals this is a recommendation for the data we measured, not a verdict on pAla elsewhere. `--add-decoys` and `onsite decoy-flr` stay available as a supplement for comparing tools on one decoy scale; they are not the recommended FLR. The two uses of "pAla" and the numbers are in [`docs/benchmarks/README.md`](docs/benchmarks/README.md#native-lucxor-flr-against-pala-phospho-y).

`onsite lucxor` currently writes the delta score only inside `Luciphor_site_scores`: the score of the top site is the delta, so the delta is the largest value of that list. The score column of its idParquet output keeps the input score, because the idParquet writer does not update it.

### Reading `localize` probabilities (uncalibrated; use the score gap)

`onsite localize` uses the PhosphoRS isoform weighting (`[cite:taus2011_phosphors]`): an isoform's weight is proportional to 1/*P*, where *P* is the binomial tail of its matched fragment ions. A gap of 14 nats (*P* ratio 10^6) already prints as 0.999999, and the matched ions are treated as independent although neighbouring b/y ions are not, so the printed probability is **not calibrated** and saturates near 1.0 for most PSMs. The probability itself is left as it is.

The unclipped evidence is already written for every candidate as the score `onsite_site_delta`: the best `-10 log10 P` of an isoform that carries the site minus the best one that does not (dB; 0 = tie between isoforms). Use it rather than the probability to rank or filter: the larger the gap, the more reliable the top site. No calibrated probability is provided.

Accuracy per class, by score gap and by LucXor FLR, with the protocol and its limits: [`docs/benchmarks/README.md`](docs/benchmarks/README.md).

### `onsite localize --score lucxor`

`--score lucxor` scores a PTM-table class with onsite's own LucXor implementation (target and decoy score distributions, local and global FLR; `[cite:fermin2013_luciphor]`, `[cite:fermin2015_luciphor2]`), using decoy residues for the FLR as in `[cite:ramsbottom2022_ptm_flr]`. It adds the PhosphoRS-style scores above, so `onsite_site_delta` is still written.

| Option | Default | Description |
|---|---|---|
| `--score` | `phosphors` | `phosphors` or `lucxor` |
| `--min-psms-model` (`--min-num-psms-model`) | `50` | PSMs of a class needed per charge state to fit its model; a class whose PSMs together are fewer is skipped with a warning |
| `--disable-split-by-charge` | `false` | Fit one model on the PSMs of all charge states of a class instead of one per charge state |
| `--min-mz` | `100.0` | Fragment ions at or below this m/z are not scored or used for training; `onsite lucxor` uses 150 |
| `--modeling-score-threshold` | from the score type | Score a PSM must pass to train the model (`1 - PEP` for QPX tables; 0.95 by default) |

`--min-psms-model` counts PSMs per charge state within each class: a charge state with fewer training PSMs gets no model of its own (its PSMs use the nearest charge's model). When no charge state of a class reaches the minimum, one model is fitted on all the class's training PSMs together, as with `--disable-split-by-charge`; the class is skipped only when these are fewer than the minimum too. Small inputs therefore get a pooled model rather than no scores. `onsite lucxor` is unchanged: without `--disable-split-by-charge`, a run where no charge state reaches the minimum still fails, as in LuciPHOr2.

| Candidate score | Meaning |
|---|---|
| `onsite_lucxor_delta` | LucXor delta score of the PSM (higher = better) |
| `onsite_lucxor_local_flr` | Local FLR at that delta score |
| `onsite_lucxor_global_flr` | Global FLR at that delta score |
| `onsite_lucxor_site_score` | LucXor score of the site |

These FLRs are not identical to those of `onsite lucxor` for phospho. The global FLR is made monotone (running minimum over increasing delta score); the local FLR is left as the calculator produces it and is not monotone. PSMs without ambiguity get no LucXor scores, and the FLR is reported as 1.0 where it cannot be fitted. Model training and scoring of PTM-table classes both carry the N- and C-terminal modifications of the peptidoform (labels such as TMT, iTRAQ or dimethyl, or mass shifts); `onsite lucxor` for phospho ignores terminal modifications in training. Neutral losses are not applied to PTM-table classes under `--score lucxor` (classes labile under the activation are refused, and the table's losses are used only for labile classes), so `localize --ptm UNIMOD:21 --score lucxor` does not score the H3PO4 loss that `onsite lucxor` uses. Validate the decoy residue (`decoy` column of the PTM table) for each class before trusting its FLR: the `A` shipped for a class can misestimate its FLR.

Known limits of `--score lucxor`:

- **FLR with decoy residue `A`.** The decoy-to-real ratio of the FLR is the number of PSMs whose best placement is a decoy over the number whose best placement is real, multiplied by the number of wrong real placements per decoy placement scored over the PSMs of the fit (a PSM with n candidate sites has n - 1 wrong placements, the correct one removed; this is the T/A scaling of the pAla estimate, `[cite:camacho2023_ptm_evidence]`). `onsite lucxor` for phospho keeps the plain ratio. A PSM whose peptide has no `A` has no decoy placement and counts as real; its wrong placements still enter the scaling, and the FLR is looked up from its delta score like any other PSM. A run and class with fewer than 2 decoy PSMs cannot fit its own FLR: when it is the only run given, every PSM of it is reported with FLR 1.0; when several runs are given in one call (`-in a.mzML b.mzML ...`), it takes the FLR fitted on the class over all the runs given, and gets FLR 1.0 only if the pooled fit has too few decoy PSMs as well.
- **Low-mass ions.** PTM-table classes score y1 and use a minimum fragment m/z of 100 (`--min-mz`); `onsite lucxor` for phospho omits y1 and uses 150, as LuciPHOr2 does. The unmodified y1 of K (147.11) is below 150, so with the phospho default the two placements of a modification on the last two residues of a K peptide could not be told apart.
- **SILAC.** A heavy-labelled K counts as already modified, so with heavy K labels the K classes are left unscored.

For both scorings, the citrullination class (UNIMOD:7) lists R only: a deamidation on N or Q is never moved to R, but a +0.984 Da shift placed on R that really sits on N or Q is not recognised either. Use the `onsite_site_delta` gap to filter `localize` output; use the LucXor FLR as an estimate only for classes where the benchmark shows it at or above the observed error (phospho, methyl); for acetyl-K and GG-K it is below the observed error (observed below 0.5 %), and it is not usable for citrullination.

## Bundled Test Data

Two synthetic phosphopeptide library replicates are included in [`data/`](data/) and verified by CI parity tests:

- `data/SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1.mzML` + `..._rep1_comet_perc.idparquet` (2,592 MS2 spectra, 152 PSMs)
- `data/SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep2.mzML` + `..._rep2_comet_perc.idparquet` (2,465 MS2 spectra, 168 PSMs)

## Documentation

- **Website:** [https://onsite.quantms.org](https://onsite.quantms.org)
- **LLM Documentation:** [`llms.txt`](llms.txt) · [`docs/llms-full.txt`](docs/llms-full.txt) ([`onsite.quantms.org/llms.txt`](https://onsite.quantms.org/llms.txt))
- **Benchmarks:** [`docs/benchmark.md`](docs/benchmark.md)
- **Localization benchmark for PTM-table classes:** [`docs/benchmarks/README.md`](docs/benchmarks/README.md)
- **Algorithms:** [`AScore`](docs/algorithms/ascore.md) · [`PhosphoRS`](docs/algorithms/phosphors.md) · [`LucXor`](docs/algorithms/lucxor.md)
- **Architecture & Developer Docs:** [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`AGENTS.md`](AGENTS.md)
- **Citations:** [`docs/citations.md`](docs/citations.md) · [`docs/citations.yaml`](docs/citations.yaml)

## Citation

If you use **onsite** in your research, please cite our *Journal of Proteome Research* paper:

> Yue, Q.-X., Wei, Z., Dai, C., Bai, M., Perez-Riverol, Y., & Sachsenberg, T. (2026). **onsite: An Integrated Framework for Phosphosite Localization and False Localization Rate Estimation.** *Journal of Proteome Research*, 25(11), 6507–6513. DOI: [10.1021/acs.jproteome.6c00570](https://doi.org/10.1021/acs.jproteome.6c00570)

```bibtex
@article{yue2026onsite,
  title={onsite: An Integrated Framework for Phosphosite Localization and False Localization Rate Estimation},
  author={Yue, Qi-Xuan and Wei, Zhongchun and Dai, Chengxin and Bai, Mingze and Perez-Riverol, Yasset and Sachsenberg, Timo},
  journal={Journal of Proteome Research},
  volume={25},
  number={11},
  pages={6507--6513},
  year={2026},
  doi={10.1021/acs.jproteome.6c00570}
}
```

## License

MIT License — see [LICENSE](LICENSE).
