# Site localization of PTM-table modifications: benchmark

This page measures how well `onsite localize` places a modification on the right residue for
classes other than serine/threonine/tyrosine phosphorylation, and compares it with the phospho
commands (`ascore`, `phosphors`, `lucxor`) where they can run on the same PSMs. It is
descriptive: no algorithm had to pass a threshold, and nothing was tuned after the numbers were
seen. The evaluation plan (datasets, PSM selection, truth, metrics, bins) was fixed before the
first run; the deviations from it are listed under [Deviations](#deviations-from-the-plan).

## Algorithms

| Name in this page | Command | Model |
|---|---|---|
| `ascore` | `onsite ascore` | AScore `[cite:beausoleil2006_ascore]`; phospho only |
| `phosphors` | `onsite phosphors` | PhosphoRS `[cite:taus2011_phosphors]`; phospho only |
| `lucxor` | `onsite lucxor` | LucXor / LuciPHOr2 `[cite:fermin2015_luciphor2]`; phospho only, with the H3PO4 neutral loss |
| `localize` | `onsite localize --ptm <Unimod>` | PhosphoRS isoform model on the PTM-table class; score gap `onsite_site_delta` in dB |
| `localize --score lucxor` | `onsite localize --ptm <Unimod> --score lucxor` | LucXor model fitted per run and class, local and global FLR from decoy-residue placements |

## Data

All runs are public. Only HCD spectra with Orbitrap readout were used; ETD runs were left out.

| Class | Dataset | Spectra used | Reference site ("truth") | Runs | PSMs | Hard PSMs | Hard PSMs with a reference site |
|---|---|---|---|---:|---:|---:|---:|
| Phospho-Y (UNIMOD:21) | PXD009449, synthetic PTM peptides (ProteomeTools), phospho-Y pool | 3xHCD and 2xIT_2xHCD runs | synthetic peptides, consensus site (below) | 2 | 40,833 | 32,947 | 32,461 |
| Acetyl-K (UNIMOD:1) | PXD009449, acetyl-K pool | 3xHCD, 2xIT_2xHCD, survey | same | 3 | 35,377 | 21,618 | 21,606 |
| Methyl-K (UNIMOD:34) | PXD009449, methyl-K pool | same | same | 3 | 26,903 | 26,816 | 26,667 |
| GG-K (UNIMOD:121) | PXD009449, GG-K pool | same | same | 3 | 32,738 | 19,741 | 19,263 |
| Citrullination (UNIMOD:7 on R) | PXD056559, synthetic citrullinated peptides (ProteomeTools) | DDA, 3xHCD and 2xIT_2xHCD runs | synthetic peptides, consensus site per pool | 68 | 40,778 | 24,206 | 22,348 |
| GG-K, biological | PXD065497, diGly enrichment, U2OS cells | all | none: agreement with the search engines | 17 | 44,665 | 24,107 | 24,107 |
| Methyl-K/R, biological | PXD003700, arginine methylome, HEK293 cells | all | none: agreement with the search engines | 30 | 38,524 | 31,903 | 31,903 |
| Citrullination, biological | PXD038702, PADI4-induced citrullinome | all | none: agreement with the search engines | 22 | 6,404 | 577 | 577 |

**Input PSMs.** One QPX PSM table per run from a reanalysis of the raw files with several search
engines. A PSM is used when it is a target PSM, its spectrum is an HCD spectrum with Orbitrap
readout, its peptidoform carries the class's Unimod accession, and at least two search engines
other than onsite report the same peptidoform. The identification step is not part of onsite and
the input tables are not distributed with this repository.

**Hard PSM.** Exactly one modification of the class on the peptidoform, and at least two residues
of the class's target residues in the sequence that carry no other modification (the C-terminal
residue included). Only hard PSMs are evaluated: with one candidate residue there is nothing to
localize. "Internal-hard" PSMs have at least two such residues without counting the C-terminal one;
the synthetic K pools have almost none (acetyl-K 10, methyl-K 1, GG-K 2), because their peptides
end in K.

**Reference site.** For the synthetic sets, per pool and stripped sequence, the most frequent site
over all one-event PSMs of that pool, accepted when the sequence has at least 3 PSMs and that site
has at least 80 % of them; otherwise the sequence has no reference (426 of 3,221 sequence groups).
This is a consensus of the identifications of a synthetic pool, not the synthesis list itself.
For the three biological sets there is no truth: the reference is the site the search engines
agreed on. Numbers on those sets are agreement with the engines, an upper bound that says nothing
about errors every engine shares; they are marked with * below.

**Outcome of a PSM.** The top site of each algorithm is compared with the reference: correct,
wrong, or tie (several sites share the top score, or the LucXor delta score is 0). A tie is not a
wrong call, but it is not a localization either. A PSM the algorithm did not score is "not
scored". Accuracy is always correct / all hard PSMs with a reference site, so ties and unscored
PSMs count as not correct; a second column gives correct / (correct + wrong), leaving ties and
unscored PSMs out.

## Protocol

Release build of onsite 0.1.0 from this branch (Rust 1.99.1, `cargo build --release -p onsite-cli`).
Every command ran twice per run, with `--threads 1` (timings, primary outputs) and `--threads 4`
(timings, and a per-PSM comparison with the one-thread output). Fragment tolerance 0.05 Da for
every algorithm.

```sh
# phospho commands, phospho-Y pool only; ids.idparquet holds the same PSMs as the QPX table
onsite ascore    -in run.mzML -id ids.idparquet -out ascore.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 1
onsite phosphors -in run.mzML -id ids.idparquet -out phosphors.idparquet \
    --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 1
onsite lucxor    -in run.mzML -id ids.idparquet -out lucxor.idparquet \
    --fragment-method HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --seed 42 --threads 1

# every class (UNIMOD:21, 1, 34, 121 or 7)
onsite localize -in run.mzML -id run.psm.parquet -out localize.psm.parquet \
    --ptm UNIMOD:1 --activation HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da --threads 1
onsite localize -in run.mzML -id run.psm.parquet -out lucxor.psm.parquet \
    --ptm UNIMOD:1 --activation HCD --fragment-mass-tolerance 0.05 --fragment-mass-unit Da \
    --score lucxor --threads 1

# decoy-residue FLR estimate of the PhosphoRS-style probability (supplement)
onsite localize ... --add-decoys --threads 4
```

Defaults that matter: `localize` without neutral losses and with the isoform cap of 1,000,000;
`--score lucxor` with `--min-psms-model 50` (per charge state, per run and class) and a modelling
threshold of 1 - PEP >= 0.95. The idparquet input of the phospho commands is converted row by
row from the QPX table, with score 1 - PEP.

`onsite lucxor` writes the LucXor delta score only inside `Luciphor_site_scores`: the score of the
top site is the delta, so the delta is the largest value of that list. The score column of its
idParquet output keeps the input score (1 - PEP here), because the idParquet writer does not update
it. The `lucxor` delta, ties and delta tertiles on this page are taken from `Luciphor_site_scores`.
Writing the delta to the score column is a separate fix.

**Uncertainty.** 95 % intervals from a bootstrap over runs (200 resamples of runs with
replacement within each class, percentile intervals, seed fixed). The synthetic K and phospho-Y
pools have only 2 or 3 runs, so their intervals describe run-to-run spread, not sampling error of a
large experiment. In addition, top-1 accuracy was recomputed on three random 80 % subsets of the
stripped sequences.

## Results

### Top-site outcome

![Top-site outcome per class and algorithm](img/outcomes.png)

Accuracy is correct / all hard PSMs with a reference site ("With reference"); unscored PSMs are
counted in their own column and as not correct. Bootstrap intervals and 80 % subsets use the
same denominator.

| Class | Algorithm | With reference | Correct | Wrong | Tie | Not scored | Accuracy % (bootstrap 95 %) | 80 % subsets | Excl. ties and not scored % | Internal-hard % (n) |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|
| Phospho-Y | `ascore` | 32,461 | 31,508 | 151 | 802 | 0 | 97.1 (96.7-97.9) | 96.8-97.9 | 99.5 | 97.1 (32,461) |
| Phospho-Y | `phosphors` | 32,461 | 30,638 | 79 | 1,744 | 0 | 94.4 (93.4-97.0) | 94.4-94.7 | 99.7 | 94.4 (32,461) |
| Phospho-Y | `lucxor` | 32,461 | 31,144 | 726 | 591 | 0 | 95.9 (95.4-97.5) | 95.7-97.6 | 97.7 | 95.9 (32,461) |
| Phospho-Y | `localize` | 32,461 | 30,638 | 79 | 1,744 | 0 | 94.4 (93.4-97.0) | 94.4-94.7 | 99.7 | 94.4 (32,461) |
| Phospho-Y | `localize --score lucxor` | 32,461 | 31,903 | 15 | 543 | 0 | 98.3 (98.2-98.5) | 98.2-98.6 | 99.95 | 98.3 (32,461) |
| Acetyl-K | `localize` | 21,606 | 21,197 | 107 | 302 | 0 | 98.1 (97.5-99.1) | 97.8-98.3 | 99.5 | (2) |
| Acetyl-K | `localize --score lucxor` | 21,606 | 20,084 | 11 | 1,511 | 0 | 93.0 (90.7-95.2) | 92.2-92.8 | 99.95 | (2) |
| Methyl-K | `localize` | 26,667 | 25,120 | 179 | 1,368 | 0 | 94.2 (89.1-96.4) | 93.5-94.6 | 99.3 | (0) |
| Methyl-K | `localize --score lucxor` | 26,667 | 22,842 | 156 | 3,669 | 0 | 85.7 (82.4-87.0) | 83.4-87.9 | 99.3 | (0) |
| GG-K | `localize` | 19,263 | 18,894 | 67 | 302 | 0 | 98.1 (98.0-98.3) | 98.1-98.3 | 99.6 | (0) |
| GG-K | `localize --score lucxor` | 19,263 | 18,318 | 78 | 867 | 0 | 95.1 (94.7-95.6) | 94.4-95.1 | 99.6 | (0) |
| Citrullination | `localize` | 22,348 | 21,301 | 397 | 650 | 0 | 95.3 (94.5-96.2) | 95.3-95.5 | 98.2 | 89.5 (7,240) |
| Citrullination | `localize --score lucxor` | 22,348 | 20,164 | 1,277 | 776 | 131 | 90.2 (88.6-92.1) | 90.1-90.6 | 94.0 | 83.8 (7,240) |
| GG-K, biological* | `localize` | 24,107 | 23,326 | 115 | 666 | 0 | 96.8 (96.5-97.1) | 96.6-96.9 | 99.5 | 93.6 (2,608) |
| GG-K, biological* | `localize --score lucxor` | 24,107 | 23,506 | 60 | 536 | 5 | 97.5 (97.2-97.7) | 97.4-97.6 | 99.7 | 97.2 (2,608) |
| Methyl-K/R, biological* | `localize` | 31,903 | 29,721 | 571 | 1,611 | 0 | 93.2 (92.7-93.5) | 92.9-93.5 | 98.1 | 88.2 (7,295) |
| Methyl-K/R, biological* | `localize --score lucxor` | 31,903 | 29,609 | 315 | 1,979 | 0 | 92.8 (92.4-93.2) | 92.7-92.9 | 98.9 | 91.8 (7,295) |
| Citrullination, biological* | `localize` | 577 | 508 | 14 | 55 | 0 | 88.0 (85.1-90.5) | 88.0-89.8 | 97.3 | 87.7 (563) |
| Citrullination, biological* | `localize --score lucxor` | 577 | 340 | 0 | 3 | 234 | 58.9 (34.9-77.1) | 60.1-62.3 | 100 | 59.0 (563) |

\* agreement with the search engines, not accuracy.

- Phospho-Y is the only class where all five algorithms ran on the same PSMs. `localize` and
  `phosphors` give identical outcomes (same isoform model). `localize --score lucxor` has the
  fewest wrong calls (15) and the highest accuracy; `lucxor` has 726 wrong calls and 591 ties
  (LucXor delta 0).
- On the synthetic K classes `localize --score lucxor` reports many more ties than `localize`
  (acetyl-K 1,511 vs 302, methyl-K 3,669 vs 1,368) and about as many or fewer wrong calls; without
  ties both are at 99.3-99.9 %. These ties are PSMs whose top site scores are equal or whose
  LucXor delta score is 0. They sit mostly on PSMs whose last two residues are both candidates
  (acetyl-K 81 %, GG-K 76 %, methyl-K 69 %, synthetic citrullination 60 % of the ties): there only
  b(n-1) and y1 separate the two placements. The table above was measured when the LucXor scoring
  of PTM-table classes omitted y1 (as `onsite lucxor` does) and ignored fragment ions below m/z
  150, and the unmodified y1 of K (147.11) lies below that limit. `localize --score lucxor` now
  scores y1 and uses a minimum m/z of 100. Rerun on the same inputs and seed, 1 and 4 threads
  identical (correct / wrong / tie / not scored, accuracy):

  | Class | Before | After |
  |---|---|---|
  | Phospho-Y | 31,903 / 15 / 543 / 0, 98.28 % | 31,900 / 15 / 546 / 0, 98.27 % |
  | Acetyl-K | 20,084 / 11 / 1,511 / 0, 92.96 % | 21,481 / 35 / 90 / 0, 99.42 % |
  | Methyl-K | 22,842 / 156 / 3,669 / 0, 85.66 % | 25,667 / 109 / 891 / 0, 96.25 % |
  | GG-K | 18,318 / 78 / 867 / 0, 95.09 % | 19,130 / 103 / 30 / 0, 99.31 % |
  | Citrullination | 20,226 / 1,282 / 779 / 61, 90.50 % | 20,641 / 1,258 / 388 / 61, 92.36 % |
  | GG-K, biological* | 23,506 / 60 / 536 / 5, 97.51 % | 23,924 / 57 / 121 / 5, 99.24 % |
  | Methyl-K/R, biological* | 29,609 / 315 / 1,979 / 0, 92.81 % | 31,624 / 87 / 192 / 0, 99.13 % |
  | Citrullination, biological* | 485 / 0 / 4 / 88, 84.06 % | 484 / 2 / 3 / 88, 83.88 % |

  Adding y1 with the old limit of 150 instead helps methyl and citrullination but adds wrong calls
  on acetyl-K, GG-K and biological GG-K (for example acetyl-K 107 wrong), because only the
  placement that carries the modification on the last residue has a y1 above 150. The intervals,
  tiers and FLR tables on this page were not recomputed for this rerun.
- Citrullination is the class where `localize --score lucxor` is worse than `localize` in wrong
  calls, not only in ties: 1,277 vs 397 on the synthetic peptides, and 83.8 % vs 89.5 % on the
  internal-hard subset.
- `localize --score lucxor` leaves PSMs unscored when the LucXor model of a class cannot be fitted
  in a run: fewer than 50 training PSMs in every charge state. This happened in 12 of the 68
  synthetic citrullination runs (151 hard PSMs), 12 of the 22 biological citrullination runs
  (234 hard PSMs, 41 % of the set) and 1 of the 17 GG-K runs (5 hard PSMs). The log names the
  class and the reason; `localize` without `--score` scores these PSMs. The minimum applies per
  charge state, and the table above was measured when a class with no charge state at the minimum
  was skipped: in 6 of the 12 skipped biological citrullination runs the charge states together
  had 50 or more training PSMs. `localize --score lucxor` now fits one model on all PSMs of the
  class in that case (and with `--disable-split-by-charge` always). Rerun on the same inputs, 11
  of the 68 synthetic and 6 of the 22 biological citrullination runs are still skipped (fewer than
  50 training PSMs in total). Biological citrullination goes from 340 correct, 0 wrong, 3 ties,
  234 not scored (58.9 %) to 485 correct, 0 wrong, 4 ties, 88 not scored (84.1 %); synthetic
  citrullination from 20,164 / 1,277 / 776 / 131 (90.2 %) to 20,226 / 1,282 / 779 / 61 (90.5 %).
  The other classes are unchanged. The intervals, tiers and FLR tables on this page were not
  recomputed for this rerun.

### Accuracy by the algorithm's own score

![localize: accuracy by score gap](img/tiers_localize.png)

![localize --score lucxor: accuracy by local FLR](img/tiers_lucxor.png)

Each bin holds the PSMs that have that score, so unscored PSMs are in no bin; accuracy in a bin
is correct / PSMs in the bin, ties counted as not correct. Full bins, including the probability bins of `localize`, the global-FLR bins and the LucXor delta
tertiles, are in [`data/tiers.tsv`](data/tiers.tsv).

- The score gap of `localize` separates well in every class. Below 10 dB the top site is right in
  4-26 % of PSMs (mostly ties). From 40 dB it is right in 99.3-100 % of PSMs in every class except
  citrullination (synthetic: 97.7 % at 40-80 dB, 99.4 % at 80-200 dB, 99.9 % above; biological:
  99.0 % at 80-200 dB). The 20-40 dB bin
  differs by class: 98.9 % phospho-Y, 95.6-97.5 % for the synthetic K classes, 89.6 % for
  synthetic citrullination.
- The `localize` probability does not separate above 0.5: most PSMs sit in [0.99, 1]
  (for example 30,645 of 32,461 phospho-Y PSMs). Rank and filter on the gap, not on the probability.
- The local FLR of `localize --score lucxor` separates well where its FLR is honest (below): a
  local FLR below 0.01 means 99.8-100 % correct on phospho-Y, the synthetic K classes and both
  biological K/R sets. On synthetic citrullination it does not: 98.9 % below 0.01, but 82.8 % of
  the 8,217 PSMs at a local FLR of 0.25 or more are also correct.
- The phospho command `lucxor` separates as well: its local FLR below 0.01 is 99.97 % correct
  (22,420 PSMs) and at 0.25 or more 4.7 % (676 PSMs); by LucXor delta, the lowest
  third (delta below 7.6) is 87.9 % correct, the middle third (7.6-25.1) 99.95 % and the top third
  100 %.
- On biological citrullination every scored PSM has a global FLR of 1.0 (489 PSMs), so no FLR
  threshold passes any of them. The cause is decoy starvation, not the number of training
  PSMs: a run and class with fewer than 2 decoy PSMs gets no FLR fit, and all 22 runs of this set
  are in that case (4 decoy PSMs in the whole set). The same holds for 22 of the 68 synthetic
  citrullination runs.

### Is the LucXor-model FLR honest?

![FLR estimate against observed error](img/flr.png)

At a global FLR threshold, the estimate is the mean local FLR of the passing PSMs; the observed
error is the share of passing PSMs whose top site is not the reference (ties count as errors),
with a bootstrap over runs (200 resamples, 95 % interval). The share of hard PSMs is passing PSMs /
all hard PSMs with a reference site. For `onsite lucxor` on phospho-Y: 29,886 PSMs (92.1 % of hard)
pass 0.01, estimated 0.78 %, observed 0.41 %; 31,785 (97.9 %) pass 0.05, estimated 1.38 %, observed
2.12 % (0.87-2.59 %), inside the interval.

How the decoy residue `A` shapes the FLR of `localize --score lucxor`: the decoy-to-real ratio is
the number of PSMs whose best placement is a decoy over the number whose best placement is real,
multiplied by the number of wrong real placements per decoy placement scored over the PSMs of the
fit (a PSM with n candidate sites has n - 1 wrong placements; this is the T/A scaling of the pAla
estimate with the correct site removed from T). A PSM whose peptide has no `A` has no decoy
placement and counts as real, but its wrong placements enter the scaling and its FLR is looked up
from its delta score like any other PSM. Runs with fewer than 2 decoy PSMs of a class get FLR 1.0
for every PSM, so on synthetic citrullination 22 of 68 runs, on acetyl-K 2 of 3 runs and on
biological citrullination all 22 runs pass no PSM at any threshold.

"Before" below is the plain decoy-to-real ratio, "after" the scaled ratio; localization is
identical in both, and both columns come from one build of the same hard sets (1 and 4 threads give
identical output). The data file adds the decoy-residue (pAla) estimate of the same classes,
ranked by the all-placement delta: [`data/flr_calibration.tsv`](data/flr_calibration.tsv).

| Class | Global FLR <= | Passing, before | Estimated %, before | Observed %, before | Passing, after | Estimated %, after | Observed %, after |
|---|---:|---:|---|---|---:|---|---|
| Phospho-Y | 0.01 | 31,901 | 0.08 (0.08-0.08) | 0.04 (0.00-0.06) | 31,901 | 0.14 (0.12-0.14) | 0.04 (0.00-0.06) |
| Phospho-Y | 0.05 | 31,901 | 0.08 (0.08-0.08) | 0.04 (0.00-0.06) | 31,901 | 0.14 (0.12-0.14) | 0.04 (0.00-0.06) |
| Phospho-Y | 0.1 | 31,901 | 0.08 (0.08-0.08) | 0.04 (0.00-0.06) | 31,901 | 0.14 (0.12-0.14) | 0.04 (0.00-0.06) |
| Acetyl-K | 0.01 | 7,650 | 0.01 (0.01-0.01) | 0.14 (0.14-0.14) | 7,650 | 0.00 (0.00-0.00) | 0.14 (0.14-0.14) |
| Acetyl-K | 0.05 | 7,650 | 0.01 (0.01-0.01) | 0.14 (0.14-0.14) | 7,650 | 0.00 (0.00-0.00) | 0.14 (0.14-0.14) |
| Acetyl-K | 0.1 | 7,650 | 0.01 (0.01-0.01) | 0.14 (0.14-0.14) | 7,650 | 0.00 (0.00-0.00) | 0.14 (0.14-0.14) |
| Methyl-K | 0.01 | 25,751 | 0.44 (0.29-0.80) | 0.38 (0.35-0.41) | 25,751 | 0.40 (0.25-0.79) | 0.38 (0.35-0.41) |
| Methyl-K | 0.05 | 25,751 | 0.44 (0.29-0.80) | 0.38 (0.35-0.41) | 25,751 | 0.40 (0.25-0.79) | 0.38 (0.35-0.41) |
| Methyl-K | 0.1 | 25,751 | 0.44 (0.29-0.80) | 0.38 (0.35-0.41) | 25,751 | 0.40 (0.25-0.79) | 0.38 (0.35-0.41) |
| GG-K | 0.01 | 18,517 | 0.03 (0.01-0.04) | 0.46 (0.34-0.53) | 18,517 | 0.02 (0.01-0.03) | 0.46 (0.34-0.53) |
| GG-K | 0.05 | 18,517 | 0.03 (0.01-0.04) | 0.46 (0.34-0.53) | 18,517 | 0.02 (0.01-0.03) | 0.46 (0.34-0.53) |
| GG-K | 0.1 | 18,517 | 0.03 (0.01-0.04) | 0.46 (0.34-0.53) | 18,517 | 0.02 (0.01-0.03) | 0.46 (0.34-0.53) |
| Citrullination | 0.01 | 14,288 | 0.77 (0.63-0.91) | 2.83 (2.27-3.39) | 13,982 | 0.75 (0.62-0.89) | 2.35 (2.01-2.76) |
| Citrullination | 0.05 | 16,051 | 3.81 (3.21-4.53) | 5.88 (4.88-7.23) | 15,765 | 4.27 (3.51-4.99) | 5.10 (4.35-5.88) |
| Citrullination | 0.1 | 16,514 | 5.22 (4.16-6.43) | 6.91 (5.80-8.34) | 16,517 | 6.69 (5.51-8.14) | 6.87 (5.79-8.13) |
| GG-K, biological* | 0.01 | 23,923 | 0.28 (0.25-0.30) | 0.16 (0.09-0.23) | 23,920 | 0.27 (0.24-0.29) | 0.15 (0.08-0.23) |
| GG-K, biological* | 0.05 | 23,955 | 0.30 (0.27-0.33) | 0.19 (0.12-0.25) | 23,955 | 0.29 (0.26-0.33) | 0.19 (0.12-0.25) |
| GG-K, biological* | 0.1 | 23,955 | 0.30 (0.27-0.33) | 0.19 (0.12-0.25) | 23,955 | 0.29 (0.26-0.33) | 0.19 (0.12-0.25) |
| Methyl-K/R, biological* | 0.01 | 31,144 | 0.67 (0.59-0.77) | 0.06 (0.04-0.09) | 30,887 | 0.72 (0.64-0.82) | 0.03 (0.02-0.05) |
| Methyl-K/R, biological* | 0.05 | 31,700 | 1.17 (1.03-1.37) | 0.26 (0.21-0.31) | 31,698 | 1.57 (1.36-1.86) | 0.26 (0.21-0.31) |
| Methyl-K/R, biological* | 0.1 | 31,700 | 1.17 (1.03-1.37) | 0.26 (0.21-0.31) | 31,700 | 1.57 (1.36-1.88) | 0.26 (0.21-0.31) |
| Citrullination, biological* | 0.01-0.10 | 0 | - | - | 0 | - | - |

- Phospho-Y, methyl-K and both biological K/R sets: the observed error is at or below the
  estimate, or within its interval, before and after.
- Acetyl-K and GG-K: the observed error (0.14 % and 0.46 %) is above the estimate (below 0.05 %),
  but both are below 0.5 %; with 25 decoy PSMs among 18,517 GG-K PSMs a decoy estimate cannot
  resolve 0.05 % from 0.4 %. On acetyl-K only the one run with at least 2 decoy PSMs passes any PSM.
- Citrullination: before scaling the estimate was too low (2.83 % observed at 0.01 against 0.77 %,
  5.88 % at 0.05 against 3.81 %). After scaling the estimate is inside the observed interval at
  0.10 and just below it at 0.05 (4.27 against 4.35-5.88 %), and still low at 0.01 (0.75 against
  2.35 %).
- On the synthetic classes, 4 of the 15 class-threshold pairs have the estimate inside the observed
  interval after scaling and none before; the mean absolute difference between estimated and
  observed is 0.32 percentage points after and 0.52 before. On the biological sets the observed
  error is agreement with the reference, not accuracy.
- PSMs without `A` (31-43 % of the hard PSMs per class) are not worse than the rest: among PSMs at
  global FLR 0.05 or below the observed error (after scaling) is 4.93 % without `A` and 5.22 % with `A` for synthetic citrullination, 0.35 and 0.53 % for
  GG-K, 0.35 and 0.40 % for methyl-K, 0.07 and 0.19 % for acetyl-K, 0.03 and 0.05 % for phospho-Y.

Supplement: decoy-residue FLR of the `localize` probability (`--add-decoys`, decoy residue A,
estimate = decoy-to-target ratio of top sites scaled by the candidate-residue ratio) at
probability >= 0.75:

| Class | PSMs | Estimated % | Observed % |
|---|---:|---:|---:|
| Phospho-Y | 29,341 | 0.14 | 0.27 |
| Acetyl-K | 20,749 | 0.17 | 0.52 |
| Methyl-K | 22,332 | 2.70 | 0.70 |
| GG-K | 17,802 | 0.16 | 0.46 |
| Citrullination | 19,883 | 2.53 | 1.28 |
| GG-K, biological* | 20,781 | 2.93 | 0.41 |
| Methyl-K/R, biological* | 24,141 | 7.03 | 1.39 |
| Citrullination, biological* | 460 | 3.19 | 1.52 |

This estimate is too low for synthetic phospho-Y, acetyl-K and GG-K and too high for methyl,
citrullination and biological GG-K: with alanine as decoy residue it is not calibrated for these
classes.

### Pooling the FLR statistics over runs

`localize --score lucxor` fits the FLR of a class per run. A run with fewer than 2 decoy PSMs gets
no fit and every PSM of the run gets FLR 1.0 (the starved runs listed above). With several
`-i` spectra files and one QPX table, the call fits each run as before and gives a starved run the
FLR fitted on the decoy and real delta scores of all runs of the class together
(`FLR pooled over N runs` in the log). Runs that have their own FLR keep it, and localization is
identical to separate single-run calls: the scores, ties and top sites do not depend on the FLR.

Rerun on the benchmark inputs with one call per class (every run of the class in one `-i` list),
1 and 4 threads give identical records for all 181,915 scored PSMs. Against the per-run outputs
of the same build, top site, tie flag and delta score are identical for every PSM; the local and global FLR
changes in 30 runs, exactly the runs whose own FLR was 1.0 for every PSM, and in no other run
([`data/pooling.tsv`](data/pooling.tsv)). The estimate is the mean local FLR of the passing PSMs,
the observed error the share whose top site is not the reference (ties count as errors), with a
bootstrap over runs (200 resamples, 95 % interval). The pool uses all runs of the class, including
the run being scored, so this is the in-sample effect; the held-out evaluation follows.

| Class | Runs | Global FLR <= | Passing, own run | Estimated / observed %, own run | Passing, pooled | Estimated / observed %, pooled |
|---|---:|---:|---:|---|---:|---|
| Phospho-Y | 2 | 0.05 | 31,901 | 0.14 / 0.04 | 31,901 | 0.14 / 0.04 |
| Acetyl-K | 3 | 0.05 | 7,650 | 0.00 / 0.14 | 21,513 | 0.00 / 0.16 (0.00-0.18) |
| Methyl-K | 3 | 0.05 | 25,751 | 0.40 / 0.38 | 25,751 | 0.40 / 0.38 |
| GG-K | 3 | 0.05 | 18,517 | 0.02 / 0.46 | 19,218 | 0.02 / 0.49 (0.34-0.61) |
| Citrullination | 55 | 0.01 | 13,982 | 0.75 / 2.35 | 19,093 | 0.62 / 1.78 (1.32-2.25) |
| Citrullination | 55 | 0.05 | 15,765 | 4.27 / 5.10 | 20,953 | 3.39 / 3.94 (3.06-4.85) |
| Citrullination | 55 | 0.10 | 16,517 | 6.69 / 6.87 | 21,705 | 5.26 / 5.32 (4.21-6.75) |
| GG-K, biological* | 16 | 0.05 | 23,955 | 0.29 / 0.19 | 23,955 | 0.29 / 0.19 |
| Methyl-K/R, biological* | 30 | 0.05 | 31,698 | 1.57 / 0.26 | 31,698 | 1.57 / 0.26 |
| Citrullination, biological* | 16 | 0.05 | 0 | - | 486 | 0.51 / 0.41 (0.00-0.94) |

The runs counted are those with hard PSMs that have a reference site. Phospho-Y and methyl-K have no starved run, so pooling
does not touch them. Acetyl-K and GG-K have one or two starved runs, and pooling adds their PSMs to
the passing set at an observed error that stays below 0.5 %. On synthetic citrullination the
passing set grows by 22-36 % and the estimate moves from below the observed interval towards the
observed error (0.05: 4.27 against 5.10 before, 3.39 against 3.94 after). The biological
citrullination set, where no run had an FLR, now has one for 486 of its 489 scored PSMs; its
observed error is agreement with the search engines, not accuracy.

Held-out check ([`data/heldout.tsv`](data/heldout.tsv)): the runs of each class were split into
training and test runs (leave-one-run-out for classes with fewer than 6 runs, random halves
otherwise), the pooled statistics were fitted on the training runs only and applied to the test
runs, with three split seeds (7, 11, 13). Over the 15 class-threshold pairs of the synthetic
classes, the mean absolute difference between estimated and observed error is 0.329 percentage
points with the own-run fit, 0.276 / 0.277 / 0.274 with the own fit and a pooled fit for starved runs (the
variant implemented), and 0.52-0.54 when every run takes the pooled fit. The number of pairs whose estimate lies inside
the observed interval depends on the split seed (own run 5 / 4 / 4, starved runs pooled 8 / 8 / 5,
always pooled 6 / 6 / 6) and is not used as evidence; the mean absolute difference is stable
across seeds, and the starved-run fit improves on the own-run fit in every seed. Always pooling
was rejected: it replaces the fit of runs that have enough PSMs for their own, and its mean absolute difference
(0.52-0.54) is larger than that of the own-run fit.

### Recalibrating the phospho `lucxor` FLR (not adopted)

The FLR of `onsite lucxor` is conservative on synthetic phospho-Y: the estimated error is above the
observed error and the curve stops at a global FLR of 1.59 %. The question was whether a change of
the FLR columns alone (no change of the localization, no change of the search) makes the estimate
agree with the observed error, and whether that recovers correct sites at a fixed true FLR.
It does not do so in a form that can be shipped; no code was changed.

Data: the synthetic phospho-Y pool of PXD009449 searched for S/T/Y phosphorylation and methionine
oxidation (39,875 PSMs with at least two candidate sites, 2 runs); the reference site is the site
most frequently reported by the search engines other than onsite for the sequence (87 peptide
sequences have one). The independent units are these peptides, about a hundred from one dataset, so every interval below is
wide. Runs are the unit of the held-out split and of the bootstrap (200 resamples, 95 % intervals);
three split seeds (7, 11, 13) are reported, and a conclusion is drawn only where the seeds agree.
Estimate and observed error are as in the table of the previous sections (mean local FLR of the
PSMs passing a global FLR threshold against the share of those PSMs whose top site is not the
reference); the gap is estimated minus observed, in percentage points, with its bootstrap interval
([`data/recalibration.tsv`](data/recalibration.tsv)).

| FLR | Global FLR <= | Passing | Estimated % | Observed % (95 %) | Estimated - observed, pp (95 %) |
|---|---:|---:|---:|---|---|
| `onsite lucxor`, as shipped | 0.01 | 28,585 | 0.30 | 0.09 (0.04-0.17) | +0.21 (+0.11 to +0.30) |
| `onsite lucxor`, as shipped | 0.05 and 0.10 | 34,966 | 1.59 | 0.87 (0.45-1.38) | +0.72 (+0.32 to +1.16) |
| Ratio scaled by wrong over decoy placements (as in `localize --score lucxor`) | 0.01 | 34,861 | 0.34 | 0.76 (0.36-1.24) | -0.42 (-0.84 to -0.07) |
| Ratio scaled by wrong over decoy placements (as in `localize --score lucxor`) | 0.05 and 0.10 | 34,966 | 0.36 | 0.87 (0.43-1.38) | -0.50 (-0.96 to -0.13) |
| One fitted scale factor, held-out by run | 0.01 | 33,047 | 0.37 | 0.32 (0.13-0.59) | +0.04 (-0.21 to +0.23) |
| One fitted scale factor, held-out by run | 0.05 and 0.10 | 34,966 | 0.88 | 0.87 (0.47-1.42) | +0.01 (-0.41 to +0.33) |
| Isotonic map of the estimate, held-out by run | 0.01 / 0.05 / 0.10 | 24,976 / 29,239 / 31,402 | 0.07 / 0.24 / 0.32 | 0.12 / 0.23 / 0.27 | -0.04 / +0.01 / +0.04 (all intervals include 0) |

Values are those of seed 7; the other seeds have the same point values and interval ends within
0.1 percentage points ([`data/recalibration.tsv`](data/recalibration.tsv) has all three).

- As shipped, the estimate is above the observed error and the intervals of the gap exclude 0. A block of
  4,909 PSMs has global FLR exactly 1.0 (55 % of them have a wrong top site), so global FLR
  thresholds of 0.05 and 0.10 select the same 34,966 PSMs and the curve cannot reach the nominal
  levels.
- The scaling of `localize --score lucxor` (wrong over decoy placements) over-corrects on this
  set: the estimate falls to 0.34-0.36 % while 0.76-0.87 % of the passing PSMs are wrong, and the
  gap intervals exclude 0 on the other side. It is not a principled fix for the phospho command.
- A single scale factor on the decoy-to-real ratio, fitted on the training runs (0.54, from 0.544
  and 0.554 on the two held-out folds; 0.50-0.53 when the split is by peptide sequence), brings
  the estimate onto the observed error with gap intervals that include 0 in all three seeds. An
  isotonic map fitted the same way also does, and passes fewer PSMs at each threshold.
  Both are fitted to the labelled set they are evaluated on (by held-out runs), which is a
  property of one synthetic dataset.
- The scale factor is not stable across PSM selections of the same data. On the phospho-Y hard set
  of the benchmark (the same raw files, a different PSM selection; bootstrap over sequence
  clusters, three seeds), the factor that would match the observed error is 0.52 at a global FLR of
  0.01 (95 % 0.13-1.18) and 1.53 at 0.05 (0.42-2.82), with the estimate 0.78 % against 0.41 %
  observed at 0.01 and 1.38 % against 2.12 % (0.44-4.97) at 0.05
  ([`data/recalibration.tsv`](data/recalibration.tsv), set "benchmark"). At 0.05 the shipped
  estimate is below the observed error, the opposite direction to the kit pool.

Correct sites at a fixed true FLR ([`data/recalyield.tsv`](data/recalyield.tsv)): ranking the PSMs
by the shipped global FLR (ties broken by local FLR and then by the search score) gives 34,677,
35,556 and 36,851 correct sites at true FLR 1, 5 and 10 % (bootstrap 95 % intervals about
29,700-40,700 at 1 %). Any recalibration that is a monotone function of the global FLR keeps this
order, so the counts are identical by construction (the scaled estimate is listed as "same order");
breaking the ties by the LucXor score changes the counts by +15, +17 and 0. A recalibrated FLR
therefore reports the error honestly but does not recover correct sites.

Verdict: the phospho `lucxor` FLR was left as it is. The only variants that agree with the observed
error use a constant fitted on this one dataset, the constant has no derivation, it moves with the
PSM selection, and the yield at equal true FLR does not change. A larger and independent set of
synthetic phospho peptides would be needed to fit such a constant.

### Agreement between algorithms (phospho-Y)

![Pairwise agreement on phospho-Y](img/agreement.png)

Hard PSMs scored by both algorithms with no tie in either. `ascore`, `phosphors`, `localize` and
`localize --score lucxor` agree with each other on 99.5-100 % of these PSMs; `lucxor` agrees with
the others on 97.0-97.3 %. For the other classes, `localize` and `localize --score lucxor` agree on
99.1-99.9 % of PSMs for the synthetic K classes, 97.8-99.4 % for the biological K/R sets and
94.7 % (93.6-95.8 %) for synthetic citrullination ([`data/agreement.tsv`](data/agreement.tsv)).

### Run time and memory

![Wall time per 1,000 PSMs](img/cost.png)

| Class | Runs | PSMs | `localize` s/1,000 PSMs, 1 thread | 4 threads | `--score lucxor` 1 thread | 4 threads | Peak memory (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phospho-Y | 2 | 40,833 | 0.13 | 0.07 | 1.90 | 0.53 | 697 |
| Acetyl-K | 3 | 35,377 | 0.16 | 0.09 | 1.91 | 0.54 | 634 |
| Methyl-K | 3 | 26,903 | 0.22 | 0.13 | 2.29 | 0.66 | 567 |
| GG-K | 3 | 32,738 | 0.18 | 0.10 | 2.33 | 0.67 | 643 |
| Citrullination | 68 | 40,778 | 2.65 | 1.49 | 7.22 | 2.70 | 562 |
| GG-K, biological | 17 | 44,665 | 0.15 | 0.10 | 2.33 | 0.67 | 163 |
| Methyl-K/R, biological | 30 | 38,524 | 0.56 | 0.32 | 5.00 | 1.47 | 193 |
| Citrullination, biological | 22 | 6,404 | 2.43 | 1.34 | 3.91 | 1.73 | 209 |

Wall time includes reading the mzML; peak memory is the largest resident set size of one run.
For comparison on phospho-Y: `ascore` 0.11 / 0.06, `phosphors` 0.13 / 0.06 and `lucxor`
1.87 / 0.50 s per 1,000 PSMs (1 / 4 threads).

- `--score lucxor` takes 9-16 times the wall time of `localize` with one thread when runs are
  large (phospho-Y, the K classes, methyl). Four threads cut its time by a factor of 2.3-3.6.
- The citrullination sets have few PSMs per run (about 300-600), so reading the mzML dominates
  `localize` there: its scoring time is 0.01-0.03 s per 1,000 PSMs, in the range of the other
  sets (0.02-0.05 s).

### Determinism

For every class and algorithm, the one-thread and four-thread outputs give the same top site and
the same scores (compared to 9 decimals) for every PSM. For `lucxor` the comparison includes the
per-site scores (`Luciphor_site_scores`, and with them the delta) and the local and global FLR:
identical for all 40,833 phospho-Y PSMs. For the other algorithms the per-site score lists were not
compared. Phospho LucXor output with four threads is also pinned byte for byte by the test
`lucxor_hcd_four_threads_output_is_stable`.

## Which score to filter on, per class

| Class | `localize` | `localize --score lucxor` |
|---|---|---|
| Phospho (measured on Y) | gap >= 20 dB (98.9-100 % correct on phospho-Y) | local FLR < 0.01 (99.96 %); global FLR estimate honest |
| Acetyl-K, GG-K | gap >= 40 dB (99.8-100 %); 20-40 dB is 95.6-97.1 % | local FLR < 0.01 (99.8-100 %); global FLR estimate low by a factor 3-5, observed error below 0.3 % |
| Methyl-K, methyl-K/R | gap >= 40 dB (99.3-100 %) | local FLR < 0.01 (100 %); global FLR estimate honest |
| Citrullination | gap >= 80 dB (99.4-99.9 % on synthetic peptides, 99.0-100 % agreement on the biological set) | do not use its FLR: 2.9 % observed error at a global FLR of 0.01 and 6.4 % at 0.05; runs with fewer than 2 decoy PSMs get FLR 1.0 and runs with few training PSMs no score |

In short: filter `localize` output on the `onsite_site_delta` gap. Use the local FLR of
`localize --score lucxor` only for the classes where the table above shows it calibrated
(phospho-Y, acetyl-K, methyl, GG-K), not for citrullination.

Other notes:

- `ascore`, `phosphors` and `lucxor` localize phosphorylation only. On acetyl-K input `ascore`
  and `phosphors` exit successfully but score nothing (the peptidoforms are unchanged), and
  `lucxor` stops with "Insufficient high-scoring PSMs for model training". Use `localize` for
  every other class.
- `localize --score lucxor` reports more ties than `localize`; on the synthetic K classes
  `localize` places more PSMs correctly (for example methyl-K 25,120 vs 22,842 of 26,667). If a
  site per PSM matters more than an FLR, use `localize` and filter on the gap.
- The thresholds above come from these datasets: HCD spectra with Orbitrap readout, 0.05 Da
  fragment tolerance. Check them on data of your own instrument and class before relying on them.

## Limits

- ETD and EThcD are not covered: `localize` refuses them (only b/y ions are scored).
- Classes that the PTM table marks labile under the activation (for example HexNAc under HCD) are
  refused and were not benchmarked.
- The synthetic K pools have almost no internal-vs-internal choices (acetyl-K 10, methyl-K 1,
  GG-K 2 internal-hard PSMs): for these classes the choice is usually between an internal K and the
  C-terminal K, so their accuracy is optimistic for proteins where the alternatives are internal.
- The synthetic-set reference is a consensus of identifications, not the synthesis list; a site
  every engine gets wrong in the same way is counted as correct.
- The biological sets have no truth; their numbers are agreement with the search engines.
- The synthetic phospho-Y and K pools have 2-3 runs each, so their bootstrap intervals are rough.
- Only singly modified PSMs (one event of the class) are evaluated.
- All sets are label-free. `--score lucxor` applies N- and C-terminal modifications in model
  training and scoring alike, but no data with terminal labels (TMT, iTRAQ, N-terminal dimethyl)
  were tested.
- With heavy SILAC labels on K, every K counts as already modified and `--score lucxor` leaves the
  K classes unscored; no SILAC data were tested.
- The citrullination class (UNIMOD:7) lists R only. A deamidation on N or Q is never moved to R,
  but a +0.984 Da shift placed on R that really sits on N or Q is not recognised either.
- The input PSM tables and the evaluation script are not in this repository; the tables in
  [`data/`](data/) are its output, and [`plots.py`](plots.py) draws every figure from them.

## Deviations from the plan

- The planned comparison of the merged `onsite all` output with `onsite lucxor` on phospho-Y did
  not produce any comparison rows and is not reported. The phospho output of both commands is
  pinned by the golden tests instead.
- One synthetic citrullination run with spectra but no PSMs was skipped; the bootstrap of that set
  resamples the 63 runs that have hard PSMs.
- The plan defined a `lucxor` tie as a delta score of 0 in the score column. That column holds the
  input score (see [Protocol](#protocol)), so the delta is taken from `Luciphor_site_scores`.
- The determinism comparison covered the top site and the PSM-level scores; the per-site score
  lists were compared for `lucxor` only.

## Files

- [`data/`](data/): `counts.tsv` (PSMs per class), `coverage_top1.tsv` (outcomes),
  `tiers.tsv` (accuracy by score bin), `flr_honesty.tsv` (FLR estimate vs observed error; for the
  supplement rows `threshold` is the probability and `estimated_flr` the decoy-residue estimate),
  `agreement.tsv`, `cost.tsv`, `pooling.tsv` and `heldout.tsv` (FLR pooled over runs, in-sample and held-out), `recalibration.tsv` and `recalyield.tsv` (phospho `lucxor` FLR recalibration), `bootstrap.tsv` (95 % intervals; `<algo>_accuracy` uses the
  accuracy definition above), `determinism.tsv` (PSMs with the same result with 1 and 4 threads).
- [`plots.py`](plots.py): `python3 plots.py` writes the figures in [`img/`](img/) (PNG at 200 dpi
  and SVG; needs matplotlib and numpy).
