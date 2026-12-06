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
- **Unified Decoy-AA Global FLR:** Cross-tool phospho-alanine (pAla) global FLR (`onsite decoy-flr`, `[cite:ramsbottom2022_ptm_flr]`) for unbiased comparison across algorithms.
- **Pure-Rust Multi-Format I/O:** Streaming parallel `mzML` decoding plus native read/write support for `idParquet`, OpenMS `idXML` 1.5, and PSI `mzIdentML` 1.1/1.2.
- **PSI ProForma 2.0-Native IR:** Direct parsing and formatting of ProForma 2.0 peptidoforms (`[cite:leduc2022_proforma]`), UniMod/PSI-MOD ontologies, mass deltas, formulas, and OpenMS notation.
- **Fast & Low Memory:** **14×–39× faster** single-threaded (up to **~50×** at 4 threads) and **9.6×–21.1× lower peak memory** than legacy Python/PyOpenMS `v0.0.6`, with deterministic multi-threaded execution via Rayon.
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

# Cross-tool decoy-amino-acid (pAla) global FLR comparison
onsite decoy-flr \
    --ascore ascore_out.idparquet \
    --phosphors phosphors_out.idparquet \
    --lucxor lucxor_out.idparquet \
    --q-value-threshold 0.01 --flr-threshold 0.05 --out-prefix flr_curves
```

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
| `--add-decoys` | `false` | Add Alanine (`PhosphoDecoy`) candidate sites for pAla FLR |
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
| **AScore** | Best site AScore (higher = better) | `AScore_site_scores`, `AScore_pep_score`, `AScore_1..N`, `ProForma` | AScore >= 13 (~99%) | No (use `decoy-flr`) |
| **PhosphoRS** | Peptide binomial *P* (lower = better) | `PhosphoRS_site_probs` (0–100%), `PhosphoRS_site_delta` | prob >= 75% (or >= 99%) | No (use `decoy-flr`) |
| **LucXor** | `Luciphor_delta_score` (higher = better) | `Luciphor_site_scores`, `Luciphor_local_flr`, `Luciphor_global_flr` | `Luciphor_local_flr` <= 0.05 | **Yes** |

## Bundled Test Data

Two synthetic phosphopeptide library replicates are included in [`data/`](data/) and verified by CI parity tests:

- `data/SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep1.mzML` + `..._rep1_comet_perc.idparquet` (2,592 MS2 spectra, 152 PSMs)
- `data/SF_200217_pPeptideLibrary_pool1_HCDnlETcaD_OT_rep2.mzML` + `..._rep2_comet_perc.idparquet` (2,465 MS2 spectra, 168 PSMs)

## Documentation

- **Website:** [https://onsite.quantms.org](https://onsite.quantms.org)
- **LLM Documentation:** [`llms.txt`](llms.txt) · [`docs/llms-full.txt`](docs/llms-full.txt) ([`onsite.quantms.org/llms.txt`](https://onsite.quantms.org/llms.txt))
- **Benchmarks:** [`docs/benchmark.md`](docs/benchmark.md)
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
