# onsite 🔬🎯

[![Rust CI](https://github.com/bigbio/onsite/actions/workflows/rust.yml/badge.svg?branch=main)](https://github.com/bigbio/onsite/actions/workflows/rust.yml)
[![JPR Paper](https://img.shields.io/badge/J.%20Proteome%20Res.-10.1021%2Facs.jproteome.6c00570-blue)](https://doi.org/10.1021/acs.jproteome.6c00570)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://github.com/bigbio/onsite/blob/main/LICENSE)
![GitHub Repo stars](https://img.shields.io/github/stars/bigbio/onsite)

## What is onsite?

**onsite** is a fast, pure-Rust framework for mass spectrometry post-translational modification (PTM) site localization and false localization rate (FLR) estimation. It implements **AScore**, **PhosphoRS**, **LucXor (LuciPHOr2)**, an in-memory **3-in-1 merged runner (`all`)**, and unified **pAla decoy-amino-acid global FLR (`decoy-flr`)** with native `mzML`, `idParquet`, `idXML`, and `mzIdentML` I/O, PSI **ProForma 2.0** internal representation, and zero PyOpenMS/C++ runtime dependencies.

> **Legacy Python (`v0.0.6`) Notice:** The last Python/PyOpenMS-based PR merged to `main` was [PR #59](https://github.com/bigbio/onsite/pull/59) / release [`v0.0.6`](https://github.com/bigbio/onsite/tree/v0.0.6) (`85e1643`). The pure-Rust implementation arrived in [PR #61](https://github.com/bigbio/onsite/pull/61) with `0`-diff localization parity, and the archived Python/PyOpenMS code is preserved on the [`legacy-python`](https://github.com/bigbio/onsite/tree/legacy-python) branch (`pip install pyonsite==0.0.6`). For zero-dependency Python bindings backed by Rust, see [`crates/onsite-py`](https://github.com/bigbio/onsite/tree/main/crates/onsite-py).

### Key Features

- **Three Localization Algorithms + Unified Merger:** AScore, PhosphoRS, LucXor/LuciPHOr2 (CID & HCD), and single-load `onsite all`.
- **Cross-Tool Global FLR:** Unified phospho-alanine (`pAla`) decoy-amino-acid FLR estimation (`onsite decoy-flr`) for fair cross-algorithm comparison.
- **Pure-Rust Multi-Format I/O:** Streaming parallel `mzML` decoding plus native `idParquet`, OpenMS `idXML` 1.5, and PSI `mzIdentML` 1.1/1.2 readers and writers.
- **ProForma 2.0-Native IR:** Direct parsing and serialization of PSI ProForma 2.0 peptidoforms, UniMod/PSI-MOD ontologies, and OpenMS notation.
- **High Speed & Low Memory:** **14×–39× faster** single-threaded (**~50×** at 4 threads) and **9.6×–21.1× lower peak memory** than legacy Python/PyOpenMS `v0.0.6`.
- **Optional Python Extension:** Zero-dependency PyO3 extension (`onsite_rs`, `abi3-py39`) with GIL-released batch and single-PSM scoring.

## Benchmarks & Statistics

### Rust vs. Legacy Python (`v0.0.6` / PyOpenMS 3.6.0) Performance & Parity

Measured on the bundled synthetic phosphopeptide datasets (`rep1`: 55 MB mzML, 2,592 MS2 spectra, 152 PSMs; `rep2`: 55 MB mzML, 2,465 MS2 spectra, 168 PSMs; warm-cache median runtime and peak RSS on Apple Silicon macOS):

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

CI (`crates/onsite-cli/tests/parity.rs`) verifies **0** peptidoform localization differences against Python `v0.0.6` on all 152 (`rep1`) and 168 (`rep2`) PSMs for AScore (score/site tol `<= 1e-11`) and LucXor CID (site tol `<= 0.025`, peptide tol `<= 0.04`), and **0** diffs across compared PhosphoRS rows (site probability tol `<= 0.05` percentage points; skips rows unscored in Python at `-1` that Rust scores `>= 0`).

### Large-Scale Phosphoproteomics Benchmark (`PXD000138`, Repository Evaluation)

Repository `PXD000138` comparative benchmark on unified `mzML`/`idParquet` inputs at 1% PSM-FDR (well-resolved/uncertain/global FLR columns apply tool-specific quality thresholds; 1% and 5% pAla FLR columns use the unfiltered cumulative pAla FLR curve — see [benchmark.md](benchmark.md) for details, and `[cite:yue2026_onsite]` for the published *J. Proteome Res.* study):

| Tool | Total PSMs | Total Phospho Sites | Well-Resolved Sites | Uncertain Sites | Global FLR (Filtered) | Sites at 1% pAla FLR | Sites at 5% pAla FLR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AScore** | 111,747 | 101,382 | 52,906 | 23,628 | 2.83% | **85,626** | **86,167** |
| **LucXor** | 111,588 | 117,341 | 51,468 | 38,970 | 3.04% | 82,349 | 84,397 |
| **PhosphoRS** | 111,747 | 107,552 | 50,000 | 26,354 | **1.42%** | 80,618 | 81,473 |
| **LuciPHOr (Java)** | 111,588 | 118,625 | 48,186 | 37,337 | 2.37% | 75,626 | 77,101 |

![FLR Cumulative Curve](images/flr_cumulative_curve.png)

At the 1% pAla FLR threshold, AScore recovers the most phosphorylation sites (85,626), followed by LucXor (82,349), PhosphoRS (80,618), and LuciPHOr (75,626). See [benchmark.md](benchmark.md) for methodology, full tables, and analysis details.

## Supported Algorithms

1. **[AScore](algorithms/ascore.md)** — Binomial probability scoring on site-determining ions across 10 peak depths (*Beausoleil et al., Nature Biotechnology 2006* `[cite:beausoleil2006_ascore]`).
2. **[PhosphoRS](algorithms/phosphors.md)** — Compomics-style isoform scoring with peak-depth optimization, site probabilities (0–100%), and score deltas (*Taus et al., J. Proteome Res. 2011* `[cite:taus2011_phosphors]`).
3. **[LucXor (LuciPHOr2)](algorithms/lucxor.md)** — Two-stage parametric (CID Gaussian) / non-parametric (HCD KDE) scoring with native local & global FLR estimation (*Fermin et al., MCP 2013* `[cite:fermin2013_luciphor]` & *Bioinformatics 2015* `[cite:fermin2015_luciphor2]`).
4. **Decoy-AA Global FLR (`decoy-flr`)** — Unified phospho-alanine (`pAla`) global FLR comparison across localization tools (*Ramsbottom et al., J. Proteome Res. 2022* `[cite:ramsbottom2022_ptm_flr]`).

## Installation

### Rust CLI (Recommended, Rust 1.88+)

Prebuilt binaries are published on [GitHub Releases](https://github.com/bigbio/onsite/releases), and container images are published to GHCR (`ghcr.io/bigbio/onsite:0.1.0`):

```bash
docker pull ghcr.io/bigbio/onsite:0.1.0
```

Or install from source:

```bash
git clone https://github.com/bigbio/onsite.git
cd onsite
cargo install --path crates/onsite-cli --locked
```

### Optional Python Bindings (`onsite_rs`, Python >= 3.9, zero dependencies)

```bash
python -m venv .venv
source .venv/bin/activate
pip install maturin
maturin develop --release --manifest-path crates/onsite-py/Cargo.toml --locked
```

### Archived Python / PyOpenMS Release (`v0.0.6`)

```bash
pip install pyonsite==0.0.6
```

## Usage

All subcommands auto-detect `.idparquet`, `.idXML`, and `.mzid` inputs and outputs:

```bash
# AScore
onsite ascore -in spectra.mzML -id identifications.idparquet -out ascore.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 4 --add-decoys

# PhosphoRS
onsite phosphors -in spectra.mzML -id identifications.idparquet -out phosphors.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 4 --add-decoys

# LucXor / LuciPHOr2
onsite lucxor -in spectra.mzML -id identifications.idparquet -out lucxor.idparquet \
    --fragment-method HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 4

# Run all three algorithms in memory (single mzML load) and merge results
onsite all -in spectra.mzML -id identifications.idparquet -out merged.idparquet \
    --fragment-method CID --fragment-mass-tolerance 0.05 --threads 4 --add-decoys

# Cross-tool pAla global FLR comparison
onsite decoy-flr --ascore ascore.idparquet --phosphors phosphors.idparquet --lucxor lucxor.idparquet \
    --q-value-threshold 0.01 --flr-threshold 0.05 --out-prefix flr_curves
```

## Documentation

- [Benchmarks & Statistics](benchmark.md)
- [Localization benchmark for PTM-table classes](benchmarks/README.md)
- [LLM Documentation Index](llms.txt) · [Full LLM Reference](llms-full.txt)
- [AScore Algorithm Documentation](algorithms/ascore.md)
- [PhosphoRS Algorithm Documentation](algorithms/phosphors.md)
- [LucXor Algorithm Documentation](algorithms/lucxor.md)
- [Citations and References](citations.md)
- [Architecture Overview](https://github.com/bigbio/onsite/blob/main/ARCHITECTURE.md)
- [Contributing Guidelines](https://github.com/bigbio/onsite/blob/main/CONTRIBUTING.md)

## Citation

If you use **onsite** in your research, please cite:

> Yue, Q.-X., Wei, Z., Dai, C., Bai, M., Perez-Riverol, Y., & Sachsenberg, T. (2026). **onsite: An Integrated Framework for Phosphosite Localization and False Localization Rate Estimation.** *Journal of Proteome Research*, 25(11), 6507–6513. DOI: [10.1021/acs.jproteome.6c00570](https://doi.org/10.1021/acs.jproteome.6c00570) (`[cite:yue2026_onsite]`)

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

## Related Tools

- [nf-core/quantms](https://nf-co.re/quantms) — Quantitative mass spectrometry workflow
- [OpenMS](https://www.openms.de/) — Open-source tools for mass spectrometry
- [GitHub Repository](https://github.com/bigbio/onsite) · [Issues](https://github.com/bigbio/onsite/issues)

## License

MIT License — see [LICENSE](https://github.com/bigbio/onsite/blob/main/LICENSE).
