# Site localization benchmark

How well `onsite localize` puts a modification on the right residue, for phospho-Y, acetyl-K,
methyl-K, GG-K and citrullination, and how it compares with the phospho commands (`ascore`,
`phosphors`, `lucxor`) on the same PSMs. All numbers come from the tables in [`data/`](data/).
The benchmark is descriptive: no method had to pass a threshold. The `localize --score lucxor`
settings (scoring y1, a minimum fragment m/z of 100, the FLR scaling and the pooled FLR) were
tuned on these same sets, so its numbers are not from independent data.

## Summary

| Class | `localize` accuracy | `localize --score lucxor` accuracy | Can you trust the `--score lucxor` FLR? |
|---|---:|---:|---|
| Phospho-Y | 94.4 % | 98.3 % | yes: estimate above the observed error |
| Acetyl-K | 98.1 % | 99.4 % | roughly: estimate too low, but observed error < 0.5 % |
| Methyl-K | 94.2 % | 96.3 % | yes |
| GG-K | 98.1 % | 99.3 % | roughly: estimate too low, but observed error < 0.5 % |
| Citrullination | 95.3 % | 92.4 % | no: estimate too low |
| GG-K, biological* | 96.8 % | 99.2 % | yes* |
| Methyl-K/R, biological* | 93.2 % | 99.1 % | yes* |
| Citrullination, biological* | 88.0 % | 83.9 % | no FLR without pooling (too few decoys) |

\* No ground truth: agreement with the search engines, not accuracy.

- For phospho-Y, acetyl-K, methyl-K and GG-K, use `localize --score lucxor` and filter on its
  local FLR (< 0.01 gives 99.7-100 % correct).
- For citrullination, use `localize` and filter on its score gap `onsite_site_delta` (>= 80 dB gives
  99.4-99.9 % correct).
- To report an FLR, use the native LucXor FLR (`onsite lucxor` for phospho,
  `onsite localize --score lucxor` for the other classes) `[cite:fermin2013_luciphor]`,
  `[cite:fermin2015_luciphor2]`. Phospho-alanine (pAla) decoys in the search
  `[cite:ramsbottom2022_ptm_flr]` lowered identifications and gave an optimistic estimate on the one
  dataset we tested ([below](#native-lucxor-flr-against-pala-phospho-y)).

## Data

Public HCD data with Orbitrap readout only; ETD runs were left out.

| Class | Dataset | Reference site | Runs | PSMs | Hard PSMs with a reference |
|---|---|---|---:|---:|---:|
| Phospho-Y (UNIMOD:21) | PXD009449, synthetic peptides (ProteomeTools) | consensus per synthetic pool | 2 | 40,833 | 32,461 |
| Acetyl-K (UNIMOD:1) | PXD009449 | same | 3 | 35,377 | 21,606 |
| Methyl-K (UNIMOD:34) | PXD009449 | same | 3 | 26,903 | 26,667 |
| GG-K (UNIMOD:121) | PXD009449 | same | 3 | 32,738 | 19,263 |
| Citrullination (UNIMOD:7 on R) | PXD056559, synthetic peptides (ProteomeTools) | same | 68 | 40,778 | 22,348 |
| GG-K, biological | PXD065497, diGly enrichment, U2OS | search engines' site | 17 | 44,665 | 24,107 |
| Methyl-K/R, biological | PXD003700, arginine methylome, HEK293 | search engines' site | 30 | 38,524 | 31,903 |
| Citrullination, biological | PXD038702, PADI4 citrullinome | search engines' site | 22 | 6,404 | 577 |

- **Input PSMs.** Target PSMs that carry the class's modification and that at least two search
  engines other than onsite report with the same peptidoform. The search results are not part of
  this repository.
- **Hard PSM.** One modification of the class and at least two candidate residues. Only hard PSMs
  are evaluated.
- **Reference site.** For a synthetic pool, the site found in at least 80 % of the PSMs of a
  sequence (at least 3 PSMs). It is a consensus of identifications, not the synthesis list. The
  biological sets have no truth; their reference is the site the search engines agree on.
- **Accuracy.** Correct top sites / hard PSMs with a reference. A tie (several sites with the top
  score) or an unscored PSM counts as not correct.
- **Intervals.** 95 % bootstrap over runs (200 resamples). The synthetic K and phospho-Y pools
  have only 2-3 runs, so their intervals are rough.

## How it was run

onsite 0.1.0, release build, fragment tolerance 0.05 Da, each command with 1 and 4 threads.

```sh
# every class (UNIMOD:21, 1, 34, 121 or 7)
onsite localize -in run.mzML -id run.psm.parquet -out localize.psm.parquet \
    --ptm UNIMOD:1 --activation HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da
onsite localize -in run.mzML -id run.psm.parquet -out lucxor.psm.parquet \
    --ptm UNIMOD:1 --activation HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --score lucxor

# phospho commands (phospho-Y only), same PSMs as idParquet
onsite ascore    -in run.mzML -id ids.idparquet -out ascore.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da
onsite phosphors -in run.mzML -id ids.idparquet -out phosphors.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da
onsite lucxor    -in run.mzML -id ids.idparquet -out lucxor.idparquet \
    --fragment-method HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --seed 42
```

`--score lucxor` fits one LucXor model per run and class (`--min-psms-model 50` per charge state;
one model over all charges when no charge state has 50). `onsite lucxor` keeps the input score in
its score column; the delta score used here is the largest value of `Luciphor_site_scores`.

## Results

### Top-site accuracy

![Top-site outcome per class and algorithm](img/outcomes.png)

| Class | Algorithm | Accuracy % (95 %) | Correct | Wrong | Tie | Not scored |
|---|---|---|---:|---:|---:|---:|
| Phospho-Y | `ascore` | 97.1 (96.7-97.9) | 31,508 | 151 | 802 | 0 |
| Phospho-Y | `phosphors` | 94.4 (93.4-97.0) | 30,638 | 79 | 1,744 | 0 |
| Phospho-Y | `lucxor` | 95.9 (95.4-97.5) | 31,144 | 726 | 591 | 0 |
| Phospho-Y | `localize` | 94.4 (93.4-97.0) | 30,638 | 79 | 1,744 | 0 |
| Phospho-Y | `localize --score lucxor` | 98.3 (98.2-98.5) | 31,900 | 15 | 546 | 0 |
| Acetyl-K | `localize` | 98.1 (97.5-99.1) | 21,197 | 107 | 302 | 0 |
| Acetyl-K | `localize --score lucxor` | 99.4 (99.0-99.4) | 21,481 | 35 | 90 | 0 |
| Methyl-K | `localize` | 94.2 (89.1-96.4) | 25,120 | 179 | 1,368 | 0 |
| Methyl-K | `localize --score lucxor` | 96.3 (91.5-99.1) | 25,667 | 109 | 891 | 0 |
| GG-K | `localize` | 98.1 (98.0-98.3) | 18,894 | 67 | 302 | 0 |
| GG-K | `localize --score lucxor` | 99.3 (99.2-99.5) | 19,130 | 103 | 30 | 0 |
| Citrullination | `localize` | 95.3 (94.5-96.2) | 21,301 | 397 | 650 | 0 |
| Citrullination | `localize --score lucxor` | 92.4 (90.7-94.0) | 20,641 | 1,258 | 388 | 61 |
| GG-K, biological* | `localize` | 96.8 (96.5-97.1) | 23,326 | 115 | 666 | 0 |
| GG-K, biological* | `localize --score lucxor` | 99.2 (99.1-99.4) | 23,924 | 57 | 121 | 5 |
| Methyl-K/R, biological* | `localize` | 93.2 (92.7-93.5) | 29,721 | 571 | 1,611 | 0 |
| Methyl-K/R, biological* | `localize --score lucxor` | 99.1 (99.0-99.2) | 31,624 | 87 | 192 | 0 |
| Citrullination, biological* | `localize` | 88.0 (85.1-90.5) | 508 | 14 | 55 | 0 |
| Citrullination, biological* | `localize --score lucxor` | 83.9 (68.8-94.7) | 484 | 2 | 3 | 88 |

- `localize` and `phosphors` give identical results (same isoform model).
- `localize --score lucxor` beats `localize` everywhere except citrullination, mostly by resolving
  ties. On GG-K it makes more wrong calls (103 vs 67).
- `--score lucxor` leaves a run unscored when its model cannot be fitted (fewer than 50 training
  PSMs): 11 of 68 synthetic citrullination runs, 6 of 22 biological citrullination runs and 1 of 17
  biological GG-K runs. `localize` without `--score` scores these PSMs.
- Excluding ties and unscored PSMs, and the subset with two internal candidate residues, are in
  [`data/coverage_top1.tsv`](data/coverage_top1.tsv).

### Which score to filter on

![localize: accuracy by score gap](img/tiers_localize.png)

![localize --score lucxor: accuracy by local FLR](img/tiers_lucxor.png)

| Class | `localize` (score gap) | `localize --score lucxor` (local FLR) |
|---|---|---|
| Phospho-Y | >= 20 dB: 98.9-100 % correct | < 0.01: 99.99 % |
| Acetyl-K, GG-K | >= 40 dB: 99.95-100 %; 20-40 dB: 95.6-97.1 % | < 0.01: 99.7-99.9 % |
| Methyl-K, methyl-K/R | >= 40 dB: 99.3-100 % | < 0.01: 100 % |
| Citrullination | >= 80 dB: 99.4-99.9 % (biological 99.0-100 %) | do not use (see the FLR section) |

- Below 10 dB the `localize` top site is right in only 4-26 % of PSMs (mostly ties).
- Do not filter on the `localize` probability: almost every PSM sits in [0.99, 1].
- The phospho `lucxor` local FLR also separates well: < 0.01 is 99.97 % correct (22,420 PSMs),
  >= 0.25 is 4.7 % correct (676 PSMs).

All bins are in [`data/tiers.tsv`](data/tiers.tsv).

### Is the `--score lucxor` FLR honest?

![FLR estimate against observed error](img/flr.png)

At a global FLR threshold, the estimate is the mean local FLR of the passing PSMs and the observed
error is the share of them whose top site is not the reference (ties count as errors). The FLR
comes from LucXor's decoy placements on non-target residues, and the decoy-to-real ratio is scaled
by the number of wrong real placements per decoy placement.

| Class | Global FLR <= | Passing PSMs | Estimated % | Observed % (95 %) |
|---|---:|---:|---:|---|
| Phospho-Y | 0.01 / 0.05 | 31,901 | 0.14 | 0.04 (0.00-0.06) |
| Phospho-Y, `onsite lucxor` | 0.01 | 29,886 | 0.78 | 0.41 (0.39-0.46) |
| Phospho-Y, `onsite lucxor` | 0.05 | 31,785 | 1.38 | 2.12 (0.87-2.59) |
| Acetyl-K | 0.01 / 0.05 | 7,650 | 0.00 | 0.14 |
| Methyl-K | 0.01 / 0.05 | 25,751 | 0.40 | 0.38 (0.35-0.41) |
| GG-K | 0.01 / 0.05 | 18,517 | 0.02 | 0.46 (0.34-0.53) |
| Citrullination | 0.01 | 13,982 | 0.75 | 2.35 (2.01-2.76) |
| Citrullination | 0.05 | 15,765 | 4.27 | 5.10 (4.35-5.88) |
| GG-K, biological* | 0.05 | 23,955 | 0.29 | 0.19 (0.12-0.25) |
| Methyl-K/R, biological* | 0.05 | 31,698 | 1.57 | 0.26 (0.21-0.31) |
| Citrullination, biological* | any | 0 | - | - |

- Phospho-Y, methyl-K and the biological K/R sets: the estimate is at or above the observed error.
- Acetyl-K and GG-K: the estimate is too low, but the observed error stays below 0.5 %. These pools
  have very few decoy PSMs, so the estimate cannot resolve such small errors.
- Citrullination: the estimate is too low, especially at 0.01 (0.75 % vs 2.35 %).
- A run with fewer than 2 decoy PSMs gets FLR 1.0 for every PSM when it is scored on its own. This
  hits 2 of 3 acetyl-K runs, 11 of 68 synthetic citrullination runs and 16 of 22 biological
  citrullination runs; no PSM of those runs passes any threshold above.

All thresholds, the unscaled estimate and the decoy-residue estimates are in
[`data/flr_calibration.tsv`](data/flr_calibration.tsv).

### Pooling the FLR over runs

When one `localize --score lucxor` call is given several runs (several `-i` files and one PSM
table), a run with too few decoy PSMs takes the FLR fitted on all runs of the class together.
Runs that have enough decoys keep their own FLR. Top sites, ties and delta scores do not change.

| Class | Global FLR <= | Passing, per run | Est. / obs. %, per run | Passing, pooled | Est. / obs. %, pooled |
|---|---:|---:|---|---:|---|
| Acetyl-K | 0.05 | 7,650 | 0.00 / 0.14 | 21,513 | 0.00 / 0.16 |
| GG-K | 0.05 | 18,517 | 0.02 / 0.46 | 19,218 | 0.02 / 0.49 |
| Citrullination | 0.01 | 13,982 | 0.75 / 2.35 | 19,093 | 0.62 / 1.78 |
| Citrullination | 0.05 | 15,765 | 4.27 / 5.10 | 20,953 | 3.39 / 3.94 |
| Citrullination, biological* | 0.05 | 0 | - | 486 | 0.51 / 0.41 |

Phospho-Y, methyl-K and the biological K/R sets have no starved runs and do not change. On synthetic
citrullination, pooling passes 31-37 % more PSMs, and the estimate moves closer to the observed error.
The pooled fits of acetyl-K and biological citrullination rest on only 3 and 4 decoy PSMs. A
held-out check (pool fitted on other runs, three split seeds) gives the same picture: the mean gap
between estimate and observed error over the synthetic classes is 0.32 percentage points per run,
0.26 when starved runs are pooled, and 0.50-0.52 when every run is pooled
([`data/pooling.tsv`](data/pooling.tsv), [`data/heldout.tsv`](data/heldout.tsv)).

### Native LucXor FLR against pAla (phospho-Y)

Data: the synthetic phospho-Y pool of PXD009449 (2 runs, about 99 independent peptides), searched
once with S, T, Y phosphorylation and oxidized M (S1) and once also allowing phosphorylation of
alanine (S2). The pAla FLR is the share of PSMs placed on alanine, with the T/A estimator
`[cite:camacho2023_ptm_evidence]`. Intervals: bootstrap over peptide sequences (1,000 resamples).

| FLR | Nominal FLR | Passing | Estimated % | Observed % (95 %) |
|---|---:|---:|---:|---|
| Native LucXor (`onsite lucxor`, S1) | 0.01 | 28,585 | 0.30 | 0.09 (0.04-0.17) |
| Native LucXor (`onsite lucxor`, S1) | 0.05 | 34,966 | 1.59 | 0.87 (0.45-1.38) |
| pAla, top site of `onsite lucxor` (S2) | 0.01 | 34,926 | 0.51 | 1.92 (0.77-7.72) |
| pAla, top site of `onsite lucxor` (S2) | 0.05 | 38,955 | 3.85 | 6.85 (1.61-9.87) |
| pAla, site assigned by the search (S2) | 0.01 | 34,349 | 0.14 | 0.61 (0.26-4.52) |
| pAla, site assigned by the search (S2) | 0.05 | 38,988 | 3.61 | 4.80 (3.17-6.80) |

- On this set the native LucXor FLR is conservative (estimate above the observed error). On the
  benchmark selection of the same raw files it is not at 0.05 (1.38 % vs 2.12 %, table above), so
  it is not conservative in general.
- Every pAla point estimate is optimistic, although the intervals are wide.
- The alanine candidates cost identifications: 2.8 % fewer PSMs with phosphorylated S, T or Y and
  11.9 % fewer peptide sequences ([`data/palacost.tsv`](data/palacost.tsv)).
- At equal true FLR, pAla does not find more correct sites; the paired differences are negative or
  include 0 ([`data/palapaired.tsv`](data/palapaired.tsv)).
- This is one dataset with wide intervals, not a verdict on pAla in general
  ([`data/pala.tsv`](data/pala.tsv) has all rows, including yields).

Recalibrating the `onsite lucxor` FLR with a fitted scale factor was tried and not adopted: the
factor that fits this set (0.54) does not fit the benchmark selection of the same raw files (0.52
at a global FLR of 0.01, 1.53 at 0.05), and a monotone recalibration does not change how many
correct sites pass ([`data/recalibration.tsv`](data/recalibration.tsv),
[`data/recalyield.tsv`](data/recalyield.tsv)).

### Agreement between algorithms

![Pairwise agreement on phospho-Y](img/agreement.png)

On phospho-Y PSMs without ties, `ascore`, `phosphors`, `localize` and `localize --score lucxor`
agree on 99.5-100 % of PSMs; `lucxor` agrees with them on 96.9-97.3 %. `localize` and
`localize --score lucxor` agree on 99.2-99.7 % for the synthetic K classes, 98.1-99.4 % for the
biological K/R sets and 94.8 % for synthetic citrullination
([`data/agreement.tsv`](data/agreement.tsv)).

### Run time and memory

![Wall time per 1,000 PSMs](img/cost.png)

| Class | `localize`, 1 / 4 threads (s per 1,000 PSMs) | `--score lucxor`, 1 / 4 threads | `--score lucxor` peak memory, 1 thread (MB) |
|---|---|---|---:|
| Phospho-Y | 0.13 / 0.07 | 1.98 / 0.55 | 672 |
| Acetyl-K | 0.16 / 0.10 | 1.94 / 0.56 | 602 |
| Methyl-K | 0.22 / 0.13 | 2.38 / 0.68 | 546 |
| GG-K | 0.19 / 0.11 | 2.39 / 0.68 | 622 |
| Citrullination | 2.63 / 1.55 | 7.27 / 2.83 | 559 |
| GG-K, biological | 0.15 / 0.11 | 2.42 / 0.70 | 159 |
| Methyl-K/R, biological | 0.56 / 0.36 | 5.10 / 1.57 | 187 |
| Citrullination, biological | 2.45 / 1.41 | 4.54 / 1.96 | 208 |

Wall time includes reading the mzML, which dominates for the small citrullination runs.
On the larger runs (every set but citrullination), `--score lucxor` is 9-16 times slower than
`localize` on one thread; four threads make it 2.3-3.6 times faster. On phospho-Y, `ascore`, `phosphors` and `lucxor` take 0.11 / 0.06, 0.13 / 0.06 and
1.86 / 0.51 s per 1,000 PSMs.

### Determinism

One and four threads give the same top site and scores for every PSM of every class and algorithm
([`data/determinism.tsv`](data/determinism.tsv)).

## Limits

- Only HCD with Orbitrap readout. `localize` refuses ETD and EThcD, and classes that are labile
  under the activation (for example HexNAc under HCD).
- Only singly modified PSMs, and only label-free data (no TMT, iTRAQ or SILAC).
- In the synthetic K pools almost every peptide ends in K, so the choice is usually between an
  internal K and the C-terminal K; accuracy may be lower when all candidates are internal.
- The synthetic reference is a consensus of identifications; an error every engine shares counts as
  correct. The biological sets have no truth.
- The citrullination class lists R only; a +0.984 Da shift that really sits on N or Q is not
  recognised.
- The thresholds come from these datasets (0.05 Da fragment tolerance). Check them on your own
  instrument and class.

## Files

- [`data/`](data/): every table behind this page. `counts.tsv` (PSMs per class),
  `coverage_top1.tsv` (top-site outcomes), `tiers.tsv` (accuracy by score bin), `flr_calibration.tsv`
  and `flr_honesty.tsv` (FLR estimate vs observed error), `pooling.tsv` and `heldout.tsv` (FLR pooled
  over runs), `pala.tsv`, `palapaired.tsv` and `palacost.tsv` (native FLR vs pAla),
  `recalibration.tsv` and `recalyield.tsv` (recalibration of the phospho FLR), `agreement.tsv`,
  `cost.tsv`, `bootstrap.tsv` (accuracy and agreement intervals), `determinism.tsv`.
- [`plots.py`](plots.py): `python3 plots.py` redraws every figure in [`img/`](img/) from `data/`
  (needs matplotlib and numpy).
- The input PSM tables and the evaluation script are not in this repository.
