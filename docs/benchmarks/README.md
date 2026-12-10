# Site localization benchmark

How well `onsite localize` puts a modification on the right residue, for phospho, acetyl-K,
methyl-K, GG-K, succinyl-K, lactyl-K, acetyl-K and citrullination, compared with the phospho commands
(`ascore`, `phosphors`, `lucxor`) on the same PSMs. Every figure is drawn from the tables in
[`data/`](data/) by [`plots.py`](plots.py). The `localize --score lucxor` settings were tuned on
these same sets, so its numbers are not from independent data.

## Sites per method

![Sites per peptide: correct, false and not localized](img/sites.png)

Each peptide gets the site of its best-scoring PSM. If that PSM passes the method's usual cutoff,
the site counts as correct or false against the reference; otherwise the peptide is not localized
(ambiguous).

- **Search engines vs localization.** The search engines report more sites than there are peptides
  (phospho-Y: 139 sites on 103 peptides), because different PSMs of one peptide carry the
  modification on different residues. Localization keeps one site per peptide.
- **Synthetic K pools.** `localize` and `localize --score lucxor` localize every peptide, with at
  most one false site per pool.
- **Phospho-Y.** `ascore`, `phosphors`, `localize` and `localize --score lucxor` localize 101-102 of
  103 peptides with no false site; `lucxor` localizes 91, with 1 false. No method finds a correct
  site that all the others miss ([`data/overlap.tsv`](data/overlap.tsv)).
- **Synthetic citrullination.** `localize` finds 1,120 correct sites with 15 false (1.3 %);
  `--score lucxor` finds 1,064 with 12 false (1.1 %) and leaves 66 peptides not localized.
- **Biological sets.** `--score lucxor` makes almost no call that disagrees with the search engines
  (0-1 per set) but leaves more peptides unlocalized (methyl-K/R: 1,132 of 6,144, against 503 for
  `localize`).
- **What "false" means on biological sets.** There is no ground truth, so a false site is a site
  that disagrees with the search engines, not a proven error.

![Sites per peptide on the further biological sets](img/sitesbio.png)

- **Succinyl-K and lactyl-K (timsTOF, antibody enrichment).** `localize` agrees with the search
  engines on 4,788 of 5,102 succinyl-K peptides (49 disagree, 1.0 %) and 2,935 of 3,152 lactyl-K
  peptides (31 disagree, 1.0 %). `--score lucxor` disagrees on 0 and 1 and leaves 450 and 320
  peptides not localized.
- **Phospho-S/T/Y (human, TiO2-enriched, SILAC).** Of 2,641 peptides, `localize --score lucxor`
  localizes 1,904 with no disagreement; `localize` 2,213 (35 disagree), `phosphors` 2,154 (33),
  `ascore` 1,820 (12) and `lucxor` 1,646 (67, 3.9 %). `lucxor` disagrees with the search engines
  more often than the other methods. Sites that only one method localizes in agreement with the
  search engines are in [`data/overlap.tsv`](data/overlap.tsv) (`lucxor` 82, `localize --score
  lucxor` 48, `ascore` 30, `localize` 26, `phosphors` 2).
- **Acetyl-K (Vibrio cholerae, IP).** Of 2,841 peptides, `localize` agrees on 2,618 (35 disagree,
  1.3 %) and `--score lucxor` on 2,801 (6 disagree, 0.21 %), leaving 34 not localized.
- **GG-K (Arabidopsis, ion-trap readout, fragment tolerance 0.5 Da).** Of 569 peptides, `localize`
  agrees on 510 (0 disagree) and `--score lucxor` on 467 (3 disagree).
- **Citrullination (human).** Of 122 peptides, `localize` agrees on 115 (2 disagree); `--score
  lucxor` agrees on 95 (0 disagree) and leaves 27 not localized, because its model needs at least
  50 high-scoring PSMs and several groups have fewer.

### More sites at the same error

![Correct against false sites over all cutoffs](img/sitecurve.png)

Each line loosens the cutoff from the origin outwards; both counts only grow. A higher line finds
more correct sites for the same number of false ones. On synthetic citrullination `localize`
reaches 500 correct sites before its first false one; `--score lucxor` makes its first false call
at about 170. The plot shows only this set: on phospho-Y and the synthetic K pools every method
has at most one false site at any cutoff, so the lines would overlap at zero
([`data/sitecurve.tsv`](data/sitecurve.tsv) has every set).

## What to use

| Class | Method and cutoff |
|---|---|
| Phospho | `localize --score lucxor`, local FLR < 0.01 (or `localize`, gap >= 20 dB) |
| Acetyl-K, methyl-K/R, GG-K | `localize --score lucxor`, local FLR < 0.01 |
| Citrullination | `localize`, gap >= 20 dB (80 dB for fewer false sites) |

To report an FLR, use the native LucXor FLR (`onsite lucxor` for phospho,
`onsite localize --score lucxor` for the other classes) `[cite:fermin2013_luciphor]`,
`[cite:fermin2015_luciphor2]`. Check it against the next section for your class.

## Can you trust the reported FLR?

![FLR estimate against observed error](img/flr.png)

At a global FLR of 0.05, the estimate (mean local FLR of the passing PSMs) is plotted against the
share of those PSMs whose site is wrong. Points on the dashed line are honest.

- Phospho-Y, methyl-K and the biological K/R sets: the estimate is at or above the observed error.
- Acetyl-K and GG-K: the estimate is too low, but the observed error stays below 0.5 %.
- Citrullination: the estimate is too low (0.75 % estimated against 2.35 % observed at a global
  FLR of 0.01).
- Runs with fewer than 2 decoy PSMs get no FLR of their own. Give all runs of a class to one call
  (several `-i` files): those runs then take the FLR fitted on all runs together
  ([`data/pooling.tsv`](data/pooling.tsv)).

Full numbers: [`data/flr_calibration.tsv`](data/flr_calibration.tsv).

### Native LucXor FLR against pAla (phospho-Y)

Phospho-alanine (pAla) decoys in the search `[cite:ramsbottom2022_ptm_flr]`, with the T/A estimator
`[cite:camacho2023_ptm_evidence]`, were compared with the native LucXor FLR on the synthetic
phospho-Y pool of PXD009449 (about 99 independent peptides):

- the pAla estimate was optimistic (3.85 % estimated, 6.85 % observed at a nominal 5 %); the native
  LucXor FLR was conservative on this set (1.59 % estimated, 0.87 % observed);
- allowing phospho-alanine in the search cost 11.9 % of the peptide sequences and 2.8 % of the
  phospho-S/T/Y PSMs;
- at equal true FLR, pAla did not find more correct sites.

This is one dataset with wide intervals ([`data/pala.tsv`](data/pala.tsv),
[`data/palapaired.tsv`](data/palapaired.tsv), [`data/palacost.tsv`](data/palacost.tsv)).

## Run time

![Wall time per 1,000 PSMs](img/cost.png)

`--score lucxor` is 9-16 times slower than `localize` on one thread on the larger runs; four threads
make it 2.3-3.6 times faster. One and four threads give identical results
([`data/determinism.tsv`](data/determinism.tsv)).

## Data

Public HCD data. Orbitrap readout, except the succinyl-K and lactyl-K sets (timsTOF) and the plant
GG-K set (ion trap).

| Class | Dataset | Runs | Input PSMs | Peptides evaluated |
|---|---|---:|---:|---:|
| Phospho-Y | PXD009449 (synthetic, ProteomeTools) | 2 | 40,833 | 103 |
| Acetyl-K | PXD009449 | 3 | 35,377 | 134 |
| Methyl-K | PXD009449 | 3 | 26,903 | 186 |
| GG-K | PXD009449 | 3 | 32,738 | 121 |
| Citrullination | PXD056559 (synthetic, ProteomeTools) | 68 | 40,778 | 1,142 |
| GG-K, biological* | PXD065497 (diGly, U2OS) | 17 | 44,665 | 4,015 |
| Methyl-K/R, biological* | PXD003700 (methylome, HEK293) | 30 | 38,524 | 6,144 |
| Citrullination, biological* | PXD038702 (PADI4 citrullinome) | 22 | 6,404 | 434 |
| Succinyl-K, biological* | PXD033341 (S. aureus, succinyl-K IP) | 6 | 61,967 | 5,102 |
| Lactyl-K, biological* | PXD062718 (rabbit, lactyl-K IP) | 27 | 44,351 | 3,152 |
| Phospho-S/T/Y, biological* | PXD008316 (human RPE1, TiO2, SILAC) | 3 | 11,675 | 2,641 |
| Acetyl-K, biological* | PXD008055 (Vibrio cholerae, acetyl-K IP) | 3 | 13,713 | 2,841 |
| GG-K, plant, biological* | PXD021992 (Arabidopsis, diGly) | 32 | 7,096 | 569 |
| Citrullination, biological* | PXD023131 (human) | 14 | 10,412 | 122 |

\* No ground truth: the reference is the site the search engines agree on, so "false" means
"disagrees with the search engines".

- **PSMs used.** Target PSMs that at least two search engines other than onsite report with the
  same peptidoform, with one modification of the class and at least two candidate residues.
- **Reference site (synthetic sets).** The site found in at least 80 % of the PSMs of a sequence in
  a synthetic pool. It is a consensus of identifications, not the synthesis list.
- **Peptide.** One stripped sequence in one synthetic pool or dataset.

## How it was run

onsite 0.1.0, release build, fragment tolerance 0.05 Da (also on the timsTOF sets; 0.5 Da on the ion-trap GG-K set).

```sh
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

For the site figures, `localize --score lucxor` ran once per class with all runs of the class, so
runs without enough decoys take the pooled FLR.

## Limits

- Only HCD and singly modified PSMs. Orbitrap readout, except two timsTOF sets; label-free, except
  the SILAC phospho set. Only HCD PSMs of each dataset were used.
- HexNAc-S/T (O-GlcNAc, PXD044701, HCD and EThcD) is not benchmarked: `localize` refuses HexNAc
  under HCD because the group is lost before backbone cleavage, and does not score EThcD. Of the
  1,458 PSMs the engines agree on, 889 are HCD and 569 EThcD; none was scored.
- The synthetic sets have 100-1,100 peptides, so one false site moves the false share by up to 1 %.
- In the synthetic K pools almost every peptide ends in K, so the choice is usually between an
  internal K and the C-terminal K.
- The synthetic reference is a consensus of identifications; an error every engine shares counts as
  correct. The biological sets have no truth.
- The citrullination class lists R only; a +0.984 Da shift that really sits on N or Q is not
  recognised.

## Files

- [`data/`](data/): `sites.tsv`, `sitecurve.tsv` and `overlap.tsv` (site counts),
  `flr_calibration.tsv`, `flr_honesty.tsv`, `pooling.tsv`, `heldout.tsv` (FLR),
  `pala.tsv`, `palapaired.tsv`, `palacost.tsv` (pAla), `recalibration.tsv`, `recalyield.tsv`
  (phospho FLR recalibration, not adopted), `coverage_top1.tsv`, `tiers.tsv`, `agreement.tsv`,
  `bootstrap.tsv`, `counts.tsv` (PSM-level results), `cost.tsv`, `determinism.tsv`.
- [`plots.py`](plots.py): `python3 plots.py` redraws every figure in [`img/`](img/).
- The input PSM tables and the evaluation scripts are not in this repository.
