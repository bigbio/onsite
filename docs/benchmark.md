# Benchmarks & Statistics

## Part 1: Rust vs. Legacy Python (`v0.0.6` / PyOpenMS 3.6.0) — Speed, Memory & Parity

Starting in [PR #61](https://github.com/bigbio/onsite/pull/61), `onsite` is implemented in pure Rust with zero PyOpenMS/C++ runtime dependencies. The archived Python/PyOpenMS implementation (`v0.0.6`, last Python PR [#59](https://github.com/bigbio/onsite/pull/59)) is preserved on the `legacy-python` branch.

### Reproducible Benchmark on Bundled Synthetic Phosphopeptide Library Datasets

Measured on the two bundled replicates in `data/` (`rep1`: 55 MB mzML, 2,592 MS2 spectra, 152 PSMs, 100 phospho; `rep2`: 55 MB mzML, 2,465 MS2 spectra, 168 PSMs, 118 phospho). Wall-clock times are warm-cache medians across 3–5 runs on Apple Silicon macOS; peak memory is maximum resident set size (RSS):

| Dataset | Command | Python `v0.0.6` (1t) | Rust (1t) | Speedup (1t) | Rust (4t) | Python Peak RSS | Rust Peak RSS | Memory Reduction |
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

### Parity Verification (CI)

| Algorithm | Compared PSMs (`rep1` / `rep2`) | Peptidoform Diffs | Score & Site Tolerance Enforced | Notes |
|---|---:|---:|---|---|
| **AScore** | 152 / 168 | **0** | `AScore_pep_score` & `AScore_site_scores` `<= 1e-11` | All rows compared |
| **PhosphoRS** | 150 / 168 (compared) | **0** | `PhosphoRS_site_probs` `<= 0.05` percentage points (`pep_score` unchecked) | Skips rows where Python baseline was unscored (`-1`) while Rust scored (`>= 0`) |
| **LucXor (CID)** | 152 / 168 | **0** | `Luciphor_site_scores` `<= 0.025`, `Luciphor_pep_score` `<= 0.04` | All rows compared |

Parity against the frozen Python `v0.0.6` (`pyopenms 3.6.0`) reference baselines is checked continuously in CI by `crates/onsite-cli/tests/parity.rs` under the tolerances and row-comparison rules listed above.

---

## Part 2: Large-Scale Phosphoproteomics Accuracy Benchmark (`PXD000138`)

### Overview

This section presents the repository's internal `PXD000138` comparative benchmark of four phosphorylation site localization tools (LuciPHOr, AScore, pyLucXor, and PhosphoRS) evaluated on identical `mzML` and `idParquet` inputs. Two evaluation views are reported below: (1) Tables 1–3 apply baseline PSM-FDR `< 0.01` plus algorithm-specific localization quality thresholds, and (2) Figure 1 / Table 4 and Figure 2 apply no algorithm-specific cutoffs, ranking sites solely by the unfiltered pAla cumulative FLR curve (decoy-to-target ratio across all reported sites). Note that these repository benchmark counts differ from the separate manuscript evaluation in Yue et al. (*Journal of Proteome Research*, 2026) (`[cite:yue2026_onsite]`), which uses a distinct global FLR filtering protocol.

## Methodology

### Data Processing Pipeline

1. **Initial Processing**: LuciPHOr results were obtained using quantms workflow on PXD000138 dataset
2. **Comparative Testing**: Ascore, pyLucXor, and PhosphoRS were tested using the same mzML and idparquet files as LuciPHOr
3. **Quality Filtering** (applied first to all PSMs):
   - **LuciPHOr & pyLucXor**: local_flr < 0.01
   - **Ascore**: Ascore_site > 20
   - **PhosphoRS**: site_prob > 99%
   - **All tools**: FDR < 0.01
4. **Post-filtering**: Removed peptides with ambiguous sites and decoy peptides
5. **Site Counting**: After filtering, phosphorylation sites (Phospho and PhosphoDecoy) were counted from the remaining high-quality PSMs
6. **Validation**: Matched filtered results from each tool against the ground truth/reference dataset to calculate True Positives (TP) and False Positives (FP)

### Quality Filtering Thresholds

The following thresholds were applied to ensure high-quality phosphorylation site localization:

| Tool | Metric | Recommended Threshold | Description |
|------|--------|----------------------|-------------|
| **LuciPHOr** | local_flr | < 0.01 | Local False Localization Rate per charge state |
| **AScore** | AScore_site | > 20 | Site-specific AScore |
| **pyLucXor** | local_flr | < 0.01 | Local FLR per charge state |
| **PhosphoRS** | site_prob | > 99% | Site probability percentage |

**Note**: All tools also require **FDR < 0.01** as a baseline quality filter.

### pAla Strategy

**pAla** refers to phosphorylated Alanine (pAla), which serves as a decoy modification for FLR (False Localization Rate) estimation. Since Alanine cannot be phosphorylated in biological systems, any assignment of phosphorylation to Alanine residues represents a false localization event. This target-decoy approach enables statistical estimation of localization errors:

- **Phospho**: True phosphorylation sites on S/T/Y residues (target)
- **PhosphoDecoy**: Phosphorylation incorrectly assigned to Alanine (decoy/pAla)

### Uncertainty Classification

Uncertain phosphorylation sites were identified using criteria from the respective original papers:

- **Ascore**: Ascore_site < 3
- **LuciPHOr & pyLucXor**: Luciphor_delta_score < 3
- **PhosphoRS**: site_prob < 75%

## Results

**Note**: All site counts below are obtained from PSMs that passed the quality filtering criteria described in the Methodology section.

### Table 1: Well-Resolved Phosphorylation Sites

| Tool | Phospho_Count | PhosphoDecoy_Count | Total_Sites |
|------|---------------|-------------------|-------------|
| **LuciPHOr** | 48186 | 1168 | 49354 |
| **Ascore** | 52906 | 1541 | 54447 |
| **pyLucXor** | 51468 | 1616 | 53084 |
| **PhosphoRS** | 50000 | 722 | 50722 |

*Counts represent phosphorylation sites from filtered, high-quality PSMs only.*

### Table 2: Uncertain Phosphorylation Sites

| Tool | Phospho_Count | PhosphoDecoy_Count | Total_Sites | Percentage_of_Total_PSMs |
|------|---------------|--------------------|-------------|--------------------------|
| **LuciPHOr** | 37337 | 5670 | 43007 | 9.977655 |
| **Ascore** | 23628 | 16921 | 40549 | 10.52425 |
| **pyLucXor** | 38970 | 6511 | 45481 | 10.74325 |
| **PhosphoRS** | 26354 | 4168 | 30522 | 6.614142 |

*Counts represent phosphorylation sites from filtered PSMs that meet quality thresholds but have uncertain localization.*

### Table 3: Site Localization Quality

| Tool | Total_PSMs | Total_Phospho_Sites | Well_Resolved_Phospho_Sites | Uncertain_Phospho_Sites |
|------|------------|---------------------|----------------------------|------------------------|
| **LuciPHOr** | 111588 | 118625 | 48186 | 37337 |
| **Ascore** | 111747 | 101382 | 52906 | 23628 |
| **pyLucXor** | 111588 | 117341 | 51468 | 38970 |
| **PhosphoRS** | 111747 | 107552 | 50000 | 26354 |

*Total_PSMs: Number of PSMs after quality filtering. Total_Phospho_Sites: Sum of all phosphorylation sites from filtered PSMs.*

### Figure 1: FLR-Controlled Cumulative Phosphorylation Sites

![FLR Cumulative Curve](images/flr_cumulative_curve.png)

The cumulative FLR (False Localization Rate) curve shows the number of identified phosphorylation sites as a function of the FLR threshold. **This analysis does not apply algorithm-specific filtering thresholds** (such as local_flr, Ascore, or site_prob), instead using only the unified pAla-based FLR control to enable fair cross-tool comparison. The analysis includes both well-resolved and ambiguous sites, providing a comprehensive view of tool performance across different FLR thresholds.

#### Table 4: Phosphorylation Sites at Standard FLR Thresholds

| Tool | Phospho Sites at 1% FLR | Phospho Sites at 5% FLR |
|------|------------------------|------------------------|
| **LuciPHOr** | 75,626 | 77,101 |
| **AScore** | 85,626 | 86,167 |
| **pyLucXor** | 82,349 | 84,397 |
| **PhosphoRS** | 80,618 | 81,473 |

*At the recommended 1% FLR threshold, AScore identifies the most phosphorylation sites (85,626), followed by pyLucXor (82,349), PhosphoRS (80,618), and LuciPHOr (75,626).*

### Figure 2: FLR Curve for Non-Ambiguous Sites

![FLR Cumulative Curve Non-Ambiguous](images/flr_cumulative_curve_non_ambiguous.png)

This curve shows the FLR (False Localization Rate) performance when considering only non-ambiguous phosphorylation sites (where the number of potential sites equals the number of phosphorylation modifications). **Like Figure 1, this analysis does not apply algorithm-specific filtering**, relying solely on the pAla-based FLR threshold for unbiased comparison. This provides insight into tool performance on the most confident site assignments.

## Analysis

### Global False Localization Rate (FLR)

PhosphoRS achieved the lowest Global FLR (0.0142), followed by LuciPHOr (0.0237), Ascore (0.0283), and pyLucXor (0.0304). This indicates PhosphoRS has the highest precision in phosphorylation site localization under the applied filtering criteria.

### Well-Resolved Sites

- **Ascore** identified the highest number of well-resolved phosphorylation sites (52,906)
- **pyLucXor** identified 51,468 well-resolved sites
- **PhosphoRS** identified 50,000 well-resolved sites
- **LuciPHOr** identified 48,186 well-resolved sites

### Uncertain Sites

- **pyLucXor** had the highest number of uncertain sites (38,970)
- **LuciPHOr** had 37,337 uncertain sites
- **PhosphoRS** had 26,354 uncertain sites
- **Ascore** had the lowest number of uncertain sites (23,628)

### Trade-offs

The results demonstrate a trade-off between sensitivity and specificity:

- **PhosphoRS**: Best precision (lowest FLR) but moderate sensitivity
- **Ascore**: Highest number of well-resolved sites with moderate FLR and lowest uncertainty
- **pyLucXor**: High sensitivity but highest FLR and uncertainty
- **LuciPHOr**: Balanced performance with good precision and moderate sensitivity

## Conclusions

Each tool demonstrates distinct strengths:

1. **PhosphoRS** is recommended when precision is critical (lowest FLR: 1.42%)
2. **Ascore** provides the best balance with highest well-resolved sites and lowest uncertainty
3. **pyLucXor** offers high sensitivity but requires careful FLR consideration
4. **LuciPHOr** provides reliable balanced performance suitable for general applications

The choice of tool should be guided by the specific requirements of the analysis, weighing the importance of precision versus sensitivity in phosphorylation site localization.

## Dataset Information

- **Dataset**: PXD000138
- **Input Files**: mzML and idparquet files
- **Validation**: Ground truth results

## References

- Yue, Q.-X., Wei, Z., Dai, C., Bai, M., Perez-Riverol, Y., & Sachsenberg, T. (2026). onsite: An Integrated Framework for Phosphosite Localization and False Localization Rate Estimation. *Journal of Proteome Research*, 25(11), 6507–6513. DOI: [10.1021/acs.jproteome.6c00570](https://doi.org/10.1021/acs.jproteome.6c00570) (`[cite:yue2026_onsite]`)
- Filtering criteria and uncertainty thresholds follow the original publications of each respective tool (`[cite:beausoleil2006_ascore]`, `[cite:taus2011_phosphors]`, `[cite:fermin2013_luciphor]`, `[cite:fermin2015_luciphor2]`, `[cite:ramsbottom2022_ptm_flr]`)
- All tools were evaluated under identical input conditions to ensure fair comparison

