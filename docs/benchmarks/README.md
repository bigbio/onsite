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
- On biological citrullination every scored PSM has a local and global FLR of 1.0 (343 PSMs), so
  no FLR threshold passes any of them. The cause is decoy starvation, not the number of training
  PSMs: a run and class with fewer than 2 decoy PSMs gets no FLR fit, and all 22 runs of this set
  are in that case (2 decoy PSMs in the whole set). The same holds for 24 of the 56 scored
  synthetic citrullination runs.

### Is the LucXor-model FLR honest?

![FLR estimate against observed error](img/flr.png)

At a global FLR threshold, the estimate is the mean local FLR of the passing PSMs; the observed
error is the share of passing PSMs whose top site is not the reference (ties count as errors).
The share of hard PSMs is passing PSMs / all hard PSMs with a reference site.

| Class | Algorithm | Global FLR <= | Passing PSMs | Share of hard % | Estimated % | Observed % (bootstrap 95 %) |
|---|---|---:|---:|---:|---:|---|
| Phospho-Y | `lucxor` | 0.01 | 29,886 | 92.1 | 0.78 | 0.41 |
| Phospho-Y | `lucxor` | 0.05 | 31,785 | 97.9 | 1.38 | 2.12 (0.87-2.59) |
| Phospho-Y | `localize --score lucxor` | 0.05 | 31,905 | 98.3 | 0.08 | 0.04 (0.00-0.06) |
| Acetyl-K | `localize --score lucxor` | 0.05 | 19,337 | 89.5 | 0.01 | 0.06 (0.04-0.08) |
| Methyl-K | `localize --score lucxor` | 0.05 | 22,970 | 86.1 | 0.59 | 0.64 (0.25-0.83) |
| GG-K | `localize --score lucxor` | 0.05 | 17,682 | 91.8 | 0.10 | 0.29 (0.22-0.42) |
| Citrullination | `localize --score lucxor` | 0.01 | 12,934 | 57.9 | 0.85 | 2.91 |
| Citrullination | `localize --score lucxor` | 0.05 | 14,765 | 66.1 | 4.09 | 6.41 (5.29-7.52) |
| Citrullination | `localize --score lucxor` | 0.10 | 15,208 | 68.1 | 5.50 | 7.38 |
| GG-K, biological* | `localize --score lucxor` | 0.05 | 23,548 | 97.7 | 0.40 | 0.23 (0.17-0.31) |
| Methyl-K/R, biological* | `localize --score lucxor` | 0.05 | 29,902 | 93.7 | 1.58 | 1.03 (0.92-1.15) |
| Citrullination, biological* | `localize --score lucxor` | 0.01-0.10 | 0 | 0 | - | - |

On the synthetic K classes and phospho-Y every PSM passing 0.05 already passes 0.01; all three
thresholds are in [`data/flr_honesty.tsv`](data/flr_honesty.tsv).

- Phospho-Y, methyl-K and both biological K/R sets: the observed error is at or below the
  estimate, or within its interval.
- Acetyl-K and GG-K: the observed error is 3-5 times the estimate, but both are below 0.3 %
  (0.06 % vs 0.01 %, 0.29 % vs 0.10 %).
- Citrullination: the estimate is too low. At a global FLR of 0.01 the passing PSMs have 2.9 %
  wrong sites, at 0.05 they have 6.4 % (interval 5.3-7.5 %). Do not report a FLR for
  citrullination from this score.

How the decoy residue `A` shapes this FLR: the decoy-to-real ratio is the number of PSMs whose
best placement is a decoy over the number whose best placement is real, with no scaling by the
number of candidate sites. A PSM whose peptide has no `A` has no decoy placement and always counts
as real; that is 31-44 % of the hard PSMs per class (phospho-Y 33 %, acetyl-K 39 %, methyl-K 32 %,
GG-K 36 %, synthetic citrullination 42 %). The ratios are small (phospho-Y 37 decoy PSMs to
31,559 real, acetyl-K 5 to 19,881, methyl-K 150 to 22,076, GG-K 40 to 18,127), and the global FLR
never exceeds about the ratio except where it is 1.0 (delta near 0, or no FLR fit). On the
synthetic K and phospho-Y sets the largest global FLR below 1 is 0.0092, so `localize --score
lucxor` has no PSM with a global FLR in [0.01, 0.25) there, and every PSM passing 0.05 also passes
0.01. Runs with fewer than 2 decoy PSMs of a class get FLR 1.0 for every PSM (above).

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
  `agreement.tsv`, `cost.tsv`, `bootstrap.tsv` (95 % intervals; `<algo>_accuracy` uses the
  accuracy definition above), `determinism.tsv` (PSMs with the same result with 1 and 4 threads).
- [`plots.py`](plots.py): `python3 plots.py` writes the figures in [`img/`](img/) (PNG at 200 dpi
  and SVG; needs matplotlib and numpy).
