# Mass spectrometry correctness

## Constants and masses

- Define physical and monoisotopic mass constants once in `crates/onsite-core/src/chemistry.rs`
  with their source (CODATA, OpenMS `ResidueDB` / `ModificationsDB`, Unimod) in `///` docs.
- Never retype proton, water, ammonia, or phospho mass literals across algorithms.
- Compute `m/z = (M + z * PROTON_MASS) / z` only after verifying `z >= 1`.

## Tolerances

- ppm is relative to the theoretical or precursor m/z (`da = mz * ppm * 1e-6`). Never mix Da
  and ppm tolerances in a single comparison.
- Reject non-positive or non-finite tolerances before loading spectra.

## Modifications and decoys

- Resolve modifications through `ModDb` (`crates/onsite-core/src/chemistry.rs`) and preserve
  Unimod accessions (`UNIMOD:21`, etc.) across `idParquet`, `idXML`, and `mzIdentML`.
- PSI-mzIdentML target/decoy rule: a PSM is a decoy only if all resolved `PeptideEvidence`
  entries are decoy (shared target + decoy is a target).
- Handle empty spectra, unsorted peaks, non-finite peaks, missing precursor charge, and
  unknown residues gracefully without panicking.
