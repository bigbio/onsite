//! PyO3 Python bindings (`_onsite_rs`) for pure-Rust PTM site localization.
//!
//! Runs AScore, PhosphoRS, LucXor/LuciPHOr2, 3-tool merging, decoy-AA global FLR,
//! and format conversion across `idParquet`, `idXML`, and `mzIdentML` with zero
//! PyOpenMS runtime dependency.
//!
//! Hardened against adversarial Python inputs:
//! - Validates all numeric parameters (`NaN`/`Inf`, negative tolerances, extreme charges/m/z)
//! - Validates output format extensions before loading mzML files
//! - Releases the Python GIL (`py.detach`) on all compute/I/O paths including single-PSM scoring
//! - Maps errors to idiomatic Python exceptions (`FileNotFoundError`, `OSError`, `ValueError`, `RuntimeError`)

use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::time::Instant;

use onsite_core::ascore::{run_ascore_batch, AScore, AScoreConfig};
use onsite_core::chemistry::{
    openms_to_unimod_notation, unimod_to_openms_notation, PeptideSequence,
};
use onsite_core::decoy_flr::{
    compute_decoy_flr as core_compute_decoy_flr, format_curve_csv, sites_at_flr, LocalizationTool,
};
use onsite_core::lucxor::config::{FragmentMethod, LucXorConfig};
use onsite_core::lucxor::run_lucxor_batch;
use onsite_core::merge::merge_algorithm_results;
use onsite_core::phosphors::{compute_phosphors, run_phosphors_batch, PhosphoRSConfig};
use onsite_core::psm::PsmRecord;
use onsite_core::spectrum::{generate_theoretical_spectrum, Peak, Spectrum, TheoSpecConfig};
use onsite_io::{
    detect_format as io_detect_format, detect_output_format, read_identifications,
    write_identifications, IdIoError, IdXmlError, MzidError, SpectrumStore,
};
use pyo3::exceptions::{PyFileNotFoundError, PyOSError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

const MAX_VALID_MZ: f64 = 1e7;
const MAX_CHARGE: i32 = 50;
const MAX_THREADS: usize = 256;

#[derive(Debug)]
enum BindErr {
    NotFound(String),
    Io(String),
    Value(String),
    Runtime(String),
}

impl From<BindErr> for PyErr {
    fn from(err: BindErr) -> Self {
        match err {
            BindErr::NotFound(m) => PyFileNotFoundError::new_err(m),
            BindErr::Io(m) => PyOSError::new_err(m),
            BindErr::Value(m) => PyValueError::new_err(m),
            BindErr::Runtime(m) => PyRuntimeError::new_err(m),
        }
    }
}

fn map_io_err(ctx: &str, e: std::io::Error) -> BindErr {
    let msg = format!("{ctx}: {e}");
    if e.kind() == ErrorKind::NotFound {
        BindErr::NotFound(msg)
    } else {
        BindErr::Io(msg)
    }
}

fn map_mzml_err(e: onsite_io::mzml::MzmlError) -> BindErr {
    match e {
        onsite_io::mzml::MzmlError::Io(ioe) => map_io_err("failed to read mzML", ioe),
        other => BindErr::Runtime(format!("failed to load mzML: {other}")),
    }
}

fn map_idio_err(ctx: &str, e: IdIoError) -> BindErr {
    match e {
        IdIoError::UnknownFormat(m) => BindErr::Value(format!("{ctx}: unknown format {m}")),
        IdIoError::IdParquet(onsite_io::idparquet::IdParquetError::Io(ioe)) => map_io_err(ctx, ioe),
        IdIoError::IdParquet(onsite_io::idparquet::IdParquetError::MissingPsms(m)) => {
            BindErr::NotFound(format!("{ctx}: psms.parquet not found in {m}"))
        }
        IdIoError::IdXml(IdXmlError::Io(ioe)) => map_io_err(ctx, ioe),
        IdIoError::Mzid(MzidError::Io(ioe)) => map_io_err(ctx, ioe),
        other => BindErr::Runtime(format!("{ctx}: {other}")),
    }
}

fn parse_tol_unit(unit: &str) -> PyResult<bool> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "da" => Ok(false),
        "ppm" => Ok(true),
        other => Err(PyValueError::new_err(format!(
            "invalid fragment_mass_unit '{other}'; expected 'Da' or 'ppm'"
        ))),
    }
}

fn parse_frag_method(method: &str) -> PyResult<FragmentMethod> {
    match method.trim().to_ascii_uppercase().as_str() {
        "CID" => Ok(FragmentMethod::Cid),
        "HCD" => Ok(FragmentMethod::Hcd),
        other => Err(PyValueError::new_err(format!(
            "invalid fragment_method '{other}'; expected 'CID' or 'HCD'"
        ))),
    }
}

fn validate_positive_tol(name: &str, tol: f64) -> PyResult<()> {
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{name} must be finite and > 0 (got {tol})"
        )));
    }
    Ok(())
}

fn validate_peaks(mz: &[f64], intensity: &[f64]) -> Result<Vec<Peak>, BindErr> {
    if mz.len() != intensity.len() {
        return Err(BindErr::Value(
            "mz and intensity arrays must have the same length".to_string(),
        ));
    }
    let mut peaks = Vec::with_capacity(mz.len());
    for (&m, &i) in mz.iter().zip(intensity.iter()) {
        if !m.is_finite() || m < 0.0 || m > MAX_VALID_MZ {
            return Err(BindErr::Value(format!(
                "invalid m/z peak value {m}; expected finite value in [0, {MAX_VALID_MZ}]"
            )));
        }
        if !i.is_finite() || i < 0.0 {
            return Err(BindErr::Value(format!(
                "invalid intensity peak value {i}; expected finite value >= 0"
            )));
        }
        peaks.push(Peak {
            mz: m,
            intensity: i,
        });
    }
    peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));
    Ok(peaks)
}

fn resolve_threads(threads: usize) -> PyResult<usize> {
    if threads > MAX_THREADS {
        return Err(PyValueError::new_err(format!(
            "threads ({threads}) exceeds maximum allowed ({MAX_THREADS})"
        )));
    }
    if threads == 0 {
        Ok(std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
            .min(MAX_THREADS))
    } else {
        Ok(threads)
    }
}

/// Run a closure on a scoped Rayon pool sized to `threads` (including a 1-worker pool for `threads == 1`).
fn with_thread_pool<R: Send>(
    threads: usize,
    f: impl FnOnce() -> Result<R, BindErr> + Send,
) -> Result<R, BindErr> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| BindErr::Runtime(format!("failed to create thread pool: {e}")))?;
    pool.install(f)
}

/// Run AScore localization on an mzML + identification file (`idParquet`, `idXML`, or `mzIdentML`).
#[pyfunction]
#[pyo3(signature = (
    mzml_path,
    id_path,
    out_path,
    *,
    fragment_mass_tolerance = 0.05,
    fragment_mass_unit = "Da",
    threads = 1,
    add_decoys = false,
))]
#[allow(clippy::too_many_arguments)]
fn run_ascore(
    py: Python<'_>,
    mzml_path: String,
    id_path: String,
    out_path: String,
    fragment_mass_tolerance: f64,
    fragment_mass_unit: &str,
    threads: usize,
    add_decoys: bool,
) -> PyResult<Py<PyDict>> {
    validate_positive_tol("fragment_mass_tolerance", fragment_mass_tolerance)?;
    let is_ppm = parse_tol_unit(fragment_mass_unit)?;
    let n_threads = resolve_threads(threads)?;
    detect_output_format(&out_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t0 = Instant::now();

    let (stats, written) = py
        .detach(|| -> Result<_, BindErr> {
            with_thread_pool(n_threads, || {
                let store = SpectrumStore::from_mzml(&mzml_path, Some(2)).map_err(map_mzml_err)?;
                let dataset = read_identifications(&id_path)
                    .map_err(|e| map_idio_err("failed to load identifications", e))?;
                let cfg = AScoreConfig {
                    fragment_mass_tolerance,
                    fragment_tolerance_ppm: is_ppm,
                    add_decoys,
                    ..Default::default()
                };
                let (updated, stats) = run_ascore_batch(
                    &dataset.psms,
                    |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
                    &cfg,
                );
                let written = write_identifications(&out_path, &dataset, &updated)
                    .map_err(|e| map_idio_err("failed to write identifications", e))?;
                Ok((stats, written))
            })
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("total", stats.total)?;
    dict.set_item("processed", stats.processed)?;
    dict.set_item("phospho", stats.phospho)?;
    dict.set_item("relocated", stats.relocated)?;
    dict.set_item("errors", stats.errors)?;
    dict.set_item("out_path", written.to_string_lossy().into_owned())?;
    dict.set_item("elapsed_secs", t0.elapsed().as_secs_f64())?;
    Ok(dict.unbind())
}

/// Run PhosphoRS localization on an mzML + identification file (`idParquet`, `idXML`, or `mzIdentML`).
#[pyfunction]
#[pyo3(signature = (
    mzml_path,
    id_path,
    out_path,
    *,
    fragment_mass_tolerance = 0.05,
    fragment_mass_unit = "Da",
    threads = 1,
    add_decoys = false,
))]
#[allow(clippy::too_many_arguments)]
fn run_phosphors(
    py: Python<'_>,
    mzml_path: String,
    id_path: String,
    out_path: String,
    fragment_mass_tolerance: f64,
    fragment_mass_unit: &str,
    threads: usize,
    add_decoys: bool,
) -> PyResult<Py<PyDict>> {
    validate_positive_tol("fragment_mass_tolerance", fragment_mass_tolerance)?;
    let is_ppm = parse_tol_unit(fragment_mass_unit)?;
    let n_threads = resolve_threads(threads)?;
    detect_output_format(&out_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t0 = Instant::now();

    let (stats, written) = py
        .detach(|| -> Result<_, BindErr> {
            with_thread_pool(n_threads, || {
                let store = SpectrumStore::from_mzml(&mzml_path, Some(2)).map_err(map_mzml_err)?;
                let dataset = read_identifications(&id_path)
                    .map_err(|e| map_idio_err("failed to load identifications", e))?;
                let cfg = PhosphoRSConfig {
                    fragment_tolerance: fragment_mass_tolerance,
                    fragment_method_ppm: is_ppm,
                    add_decoys,
                    ..Default::default()
                };
                let (updated, stats) = run_phosphors_batch(
                    &dataset.psms,
                    |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
                    &cfg,
                );
                let written = write_identifications(&out_path, &dataset, &updated)
                    .map_err(|e| map_idio_err("failed to write identifications", e))?;
                Ok((stats, written))
            })
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("total", stats.total)?;
    dict.set_item("processed", stats.processed)?;
    dict.set_item("phospho", stats.phospho)?;
    dict.set_item("relocated", stats.relocated)?;
    dict.set_item("errors", stats.errors)?;
    dict.set_item("out_path", written.to_string_lossy().into_owned())?;
    dict.set_item("elapsed_secs", t0.elapsed().as_secs_f64())?;
    Ok(dict.unbind())
}

/// Run LucXor / LuciPHOr2 localization + FLR on an mzML + identification file.
#[pyfunction]
#[pyo3(signature = (
    mzml_path,
    id_path,
    out_path,
    *,
    fragment_method = "CID",
    fragment_mass_tolerance = 0.5,
    fragment_mass_unit = "Da",
    min_mz = 150.0,
    target_modifications = None,
    neutral_losses = None,
    decoy_mass = 79.966331,
    max_charge_state = 5,
    max_peptide_length = 40,
    max_num_perm = 16384,
    modeling_score_threshold = None,
    scoring_threshold = 0.0,
    min_num_psms_model = 50,
    threads = 1,
    seed = 42,
    disable_split_by_charge = false,
    add_decoys = false,
))]
#[allow(clippy::too_many_arguments)]
fn run_lucxor(
    py: Python<'_>,
    mzml_path: String,
    id_path: String,
    out_path: String,
    fragment_method: &str,
    fragment_mass_tolerance: f64,
    fragment_mass_unit: &str,
    min_mz: f64,
    target_modifications: Option<Vec<String>>,
    neutral_losses: Option<Vec<String>>,
    decoy_mass: f64,
    max_charge_state: i32,
    max_peptide_length: usize,
    max_num_perm: usize,
    modeling_score_threshold: Option<f64>,
    scoring_threshold: f64,
    min_num_psms_model: usize,
    threads: usize,
    seed: u64,
    disable_split_by_charge: bool,
    add_decoys: bool,
) -> PyResult<Py<PyDict>> {
    validate_positive_tol("fragment_mass_tolerance", fragment_mass_tolerance)?;
    if !min_mz.is_finite() || min_mz < 0.0 {
        return Err(PyValueError::new_err(format!(
            "min_mz must be finite and >= 0 (got {min_mz})"
        )));
    }
    if !decoy_mass.is_finite() {
        return Err(PyValueError::new_err(format!(
            "decoy_mass must be finite (got {decoy_mass})"
        )));
    }
    if !(1..=MAX_CHARGE).contains(&max_charge_state) {
        return Err(PyValueError::new_err(format!(
            "max_charge_state must be in 1..={MAX_CHARGE} (got {max_charge_state})"
        )));
    }
    if max_num_perm == 0 {
        return Err(PyValueError::new_err("max_num_perm must be >= 1"));
    }
    if min_num_psms_model < 2 {
        return Err(PyValueError::new_err(format!(
            "min_num_psms_model must be >= 2 (got {min_num_psms_model})"
        )));
    }
    if let Some(t) = modeling_score_threshold {
        if !t.is_finite() {
            return Err(PyValueError::new_err(
                "modeling_score_threshold must be finite",
            ));
        }
    }
    let is_ppm = parse_tol_unit(fragment_mass_unit)?;
    let method = parse_frag_method(fragment_method)?;
    let n_threads = resolve_threads(threads)?;
    detect_output_format(&out_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t0 = Instant::now();

    let parsed_targets: Vec<String> = target_modifications
        .unwrap_or_default()
        .into_iter()
        .flat_map(|s| {
            s.split(',')
                .map(|x| x.trim().to_string())
                .collect::<Vec<_>>()
        })
        .filter(|s| !s.is_empty())
        .collect();
    let mut targets = if parsed_targets.is_empty() {
        vec![
            "Phospho (S)".to_string(),
            "Phospho (T)".to_string(),
            "Phospho (Y)".to_string(),
        ]
    } else {
        parsed_targets
    };
    if add_decoys && !targets.iter().any(|m| m.contains("PhosphoDecoy")) {
        targets.push("PhosphoDecoy (A)".to_string());
    }
    let losses = neutral_losses.unwrap_or_else(|| vec!["sty -H3PO4 -97.97690".to_string()]);

    let cfg = LucXorConfig {
        fragment_method: method,
        fragment_mass_tolerance,
        fragment_mass_unit_ppm: is_ppm,
        min_mz,
        target_modifications: targets,
        neutral_losses: losses,
        decoy_mass,
        max_charge_state,
        max_peptide_length,
        max_num_perm,
        modeling_score_threshold,
        scoring_threshold,
        min_num_psms_model,
        seed,
        disable_split_by_charge,
        ..Default::default()
    };

    let (stats, written) = py
        .detach(|| -> Result<_, BindErr> {
            with_thread_pool(n_threads, || {
                let store = SpectrumStore::from_mzml(&mzml_path, Some(2)).map_err(map_mzml_err)?;
                let dataset = read_identifications(&id_path)
                    .map_err(|e| map_idio_err("failed to load identifications", e))?;
                let (updated, stats) = run_lucxor_batch(
                    &dataset.psms,
                    |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
                    &cfg,
                )
                .map_err(|e| BindErr::Runtime(format!("LucXor failed: {e}")))?;
                let written = write_identifications(&out_path, &dataset, &updated)
                    .map_err(|e| map_idio_err("failed to write identifications", e))?;
                Ok((stats, written))
            })
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("total", stats.total)?;
    dict.set_item("phospho", stats.phospho)?;
    dict.set_item("training_psms", stats.training_psms)?;
    dict.set_item("flr_real_count", stats.flr_real_count)?;
    dict.set_item("flr_decoy_count", stats.flr_decoy_count)?;
    dict.set_item("relocated", stats.relocated)?;
    dict.set_item("errors", stats.errors)?;
    dict.set_item("out_path", written.to_string_lossy().into_owned())?;
    dict.set_item("elapsed_secs", t0.elapsed().as_secs_f64())?;
    Ok(dict.unbind())
}

/// Run AScore, PhosphoRS, and LucXor in memory (single mzML load) and merge into one output file.
#[pyfunction]
#[pyo3(signature = (
    mzml_path,
    id_path,
    out_path,
    *,
    fragment_mass_tolerance = 0.05,
    fragment_mass_unit = "Da",
    fragment_method = "CID",
    threads = 1,
    add_decoys = false,
    modeling_score_threshold = None,
    min_num_psms_model = 50,
    seed = 42,
))]
#[allow(clippy::too_many_arguments)]
fn run_all(
    py: Python<'_>,
    mzml_path: String,
    id_path: String,
    out_path: String,
    fragment_mass_tolerance: f64,
    fragment_mass_unit: &str,
    fragment_method: &str,
    threads: usize,
    add_decoys: bool,
    modeling_score_threshold: Option<f64>,
    min_num_psms_model: usize,
    seed: u64,
) -> PyResult<Py<PyDict>> {
    validate_positive_tol("fragment_mass_tolerance", fragment_mass_tolerance)?;
    if min_num_psms_model < 2 {
        return Err(PyValueError::new_err(format!(
            "min_num_psms_model must be >= 2 (got {min_num_psms_model})"
        )));
    }
    if let Some(t) = modeling_score_threshold {
        if !t.is_finite() {
            return Err(PyValueError::new_err(
                "modeling_score_threshold must be finite",
            ));
        }
    }
    let is_ppm = parse_tol_unit(fragment_mass_unit)?;
    let method = parse_frag_method(fragment_method)?;
    let n_threads = resolve_threads(threads)?;
    detect_output_format(&out_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t0 = Instant::now();

    let (a_stats, p_stats, l_stats, m_stats, written) = py
        .detach(|| -> Result<_, BindErr> {
            with_thread_pool(n_threads, || {
                let store = SpectrumStore::from_mzml(&mzml_path, Some(2)).map_err(map_mzml_err)?;
                let dataset = read_identifications(&id_path)
                    .map_err(|e| map_idio_err("failed to load identifications", e))?;

                let ascore_cfg = AScoreConfig {
                    fragment_mass_tolerance,
                    fragment_tolerance_ppm: is_ppm,
                    add_decoys,
                    ..Default::default()
                };
                let (ascore_psms, a_stats) = run_ascore_batch(
                    &dataset.psms,
                    |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
                    &ascore_cfg,
                );

                let phosphors_cfg = PhosphoRSConfig {
                    fragment_tolerance: fragment_mass_tolerance,
                    fragment_method_ppm: is_ppm,
                    add_decoys,
                    ..Default::default()
                };
                let (phosphors_psms, p_stats) = run_phosphors_batch(
                    &dataset.psms,
                    |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
                    &phosphors_cfg,
                );

                let mut target_mods = vec![
                    "Phospho (S)".to_string(),
                    "Phospho (T)".to_string(),
                    "Phospho (Y)".to_string(),
                ];
                if add_decoys {
                    target_mods.push("PhosphoDecoy (A)".to_string());
                }
                let lucxor_cfg = LucXorConfig {
                    fragment_method: method,
                    fragment_mass_tolerance,
                    fragment_mass_unit_ppm: is_ppm,
                    target_modifications: target_mods,
                    modeling_score_threshold,
                    min_num_psms_model,
                    seed,
                    ..Default::default()
                };
                let (lucxor_psms, l_stats) = run_lucxor_batch(
                    &dataset.psms,
                    |psm| store.find_spectrum(&psm.spectrum_reference, psm.scan),
                    &lucxor_cfg,
                )
                .map_err(|e| BindErr::Runtime(format!("LucXor failed: {e}")))?;

                let (merged, m_stats) = merge_algorithm_results(
                    &dataset.psms,
                    &ascore_psms,
                    &phosphors_psms,
                    &lucxor_psms,
                );
                let written = write_identifications(&out_path, &dataset, &merged)
                    .map_err(|e| map_idio_err("failed to write identifications", e))?;
                Ok((a_stats, p_stats, l_stats, m_stats, written))
            })
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("merged", m_stats.merged)?;
    dict.set_item("relocated", m_stats.relocated)?;
    dict.set_item("seq_mismatch", m_stats.seq_mismatch)?;
    dict.set_item("ascore_relocated", a_stats.relocated)?;
    dict.set_item("phosphors_relocated", p_stats.relocated)?;
    dict.set_item("lucxor_relocated", l_stats.relocated)?;
    dict.set_item("out_path", written.to_string_lossy().into_owned())?;
    dict.set_item("elapsed_secs", t0.elapsed().as_secs_f64())?;
    Ok(dict.unbind())
}

/// Compute unified pAla decoy-AA global FLR across AScore / PhosphoRS / LucXor outputs.
#[pyfunction]
#[pyo3(signature = (
    *,
    ascore = None,
    phosphors = None,
    lucxor = None,
    q_value_threshold = Some(0.01),
    flr_threshold = 0.05,
    collapse = true,
    out_prefix = None,
))]
#[allow(clippy::too_many_arguments)]
fn compute_decoy_flr(
    py: Python<'_>,
    ascore: Option<String>,
    phosphors: Option<String>,
    lucxor: Option<String>,
    q_value_threshold: Option<f64>,
    flr_threshold: f64,
    collapse: bool,
    out_prefix: Option<String>,
) -> PyResult<Py<PyDict>> {
    if ascore.is_none() && phosphors.is_none() && lucxor.is_none() {
        return Err(PyValueError::new_err(
            "provide at least one of ascore, phosphors, or lucxor",
        ));
    }
    if !flr_threshold.is_finite() || flr_threshold <= 0.0 || flr_threshold > 1.0 {
        return Err(PyValueError::new_err(format!(
            "flr_threshold must be in (0.0, 1.0] (got {flr_threshold})"
        )));
    }
    if let Some(q) = q_value_threshold {
        if q.is_nan() {
            return Err(PyValueError::new_err("q_value_threshold must not be NaN"));
        }
    }
    let q_thr = q_value_threshold.filter(|&v| v >= 0.0);

    let results = py
        .detach(|| -> Result<_, BindErr> {
            let mut loaded: Vec<(LocalizationTool, Vec<PsmRecord>)> = Vec::new();
            if let Some(p) = ascore {
                loaded.push((
                    LocalizationTool::Ascore,
                    read_identifications(&p)
                        .map_err(|e| map_idio_err("failed to load ascore", e))?
                        .psms,
                ));
            }
            if let Some(p) = phosphors {
                loaded.push((
                    LocalizationTool::Phosphors,
                    read_identifications(&p)
                        .map_err(|e| map_idio_err("failed to load phosphors", e))?
                        .psms,
                ));
            }
            if let Some(p) = lucxor {
                loaded.push((
                    LocalizationTool::Lucxor,
                    read_identifications(&p)
                        .map_err(|e| map_idio_err("failed to load lucxor", e))?
                        .psms,
                ));
            }
            let refs: Vec<(LocalizationTool, &[PsmRecord])> =
                loaded.iter().map(|(t, v)| (*t, v.as_slice())).collect();
            let res = core_compute_decoy_flr(&refs, q_thr, collapse);
            if let Some(ref prefix) = out_prefix {
                for (tool, tr) in &res {
                    let path = PathBuf::from(format!("{prefix}_{}_flr.csv", tool.as_str()));
                    if let Some(parent) = path.parent() {
                        if !parent.as_os_str().is_empty() {
                            fs::create_dir_all(parent)
                                .map_err(|e| map_io_err("failed to create FLR output dir", e))?;
                        }
                    }
                    fs::write(&path, format_curve_csv(tr)).map_err(|e| {
                        map_io_err(&format!("failed to write {}", path.display()), e)
                    })?;
                }
            }
            Ok(res)
        })
        .map_err(PyErr::from)?;

    let out = PyDict::new(py);
    for (tool, tr) in results {
        let (total, targets, decoys) = sites_at_flr(&tr.curve, flr_threshold);
        let td = PyDict::new(py);
        td.set_item("n_psms_in", tr.n_psms_in)?;
        td.set_item("n_after_ident_filter", tr.n_after_ident_filter)?;
        td.set_item("n_in_intersection", tr.n_in_intersection)?;
        td.set_item("n_analyzed_psms", tr.n_analyzed_psms)?;
        td.set_item("t_c", tr.t_c)?;
        td.set_item("x_c", tr.x_c)?;
        td.set_item("sites_at_flr", total)?;
        td.set_item("targets_at_flr", targets)?;
        td.set_item("decoys_at_flr", decoys)?;
        td.set_item("ranks", tr.curve.ranks)?;
        td.set_item("cum_target", tr.curve.cum_target)?;
        td.set_item("cum_decoy", tr.curve.cum_decoy)?;
        td.set_item("flr_raw", tr.curve.flr_raw)?;
        td.set_item("qval", tr.curve.qval)?;
        out.set_item(tool.as_str(), td)?;
    }
    Ok(out.unbind())
}

/// Score a single PSM in memory with AScore (GIL-released, no disk I/O required).
#[pyfunction]
#[pyo3(signature = (
    peptidoform,
    charge,
    mz,
    intensity,
    *,
    fragment_mass_tolerance = 0.05,
    fragment_tolerance_ppm = false,
    add_decoys = false,
))]
#[allow(clippy::too_many_arguments)]
fn score_ascore(
    py: Python<'_>,
    peptidoform: &str,
    charge: i32,
    mz: Vec<f64>,
    intensity: Vec<f64>,
    fragment_mass_tolerance: f64,
    fragment_tolerance_ppm: bool,
    add_decoys: bool,
) -> PyResult<Py<PyDict>> {
    validate_positive_tol("fragment_mass_tolerance", fragment_mass_tolerance)?;
    if !(1..=MAX_CHARGE).contains(&charge) {
        return Err(PyValueError::new_err(format!(
            "charge must be in 1..={MAX_CHARGE} (got {charge})"
        )));
    }
    let seq =
        PeptideSequence::parse(peptidoform).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let res = py
        .detach(|| -> Result<_, BindErr> {
            let peaks = validate_peaks(&mz, &intensity)?;
            let spec = Spectrum {
                native_id: String::new(),
                scan: None,
                ms_level: 2,
                rt: 0.0,
                precursor_mz: seq.precursor_mz(charge).ok(),
                precursor_charge: Some(charge),
                peaks,
            };
            let scorer = AScore::new(AScoreConfig {
                fragment_mass_tolerance,
                fragment_tolerance_ppm,
                add_decoys,
                ..Default::default()
            });
            Ok(scorer.compute(&seq, &spec))
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item(
        "localized_peptidoform",
        res.localized_sequence.to_proforma_unimod(),
    )?;
    dict.set_item(
        "localized_openms",
        res.localized_sequence.to_openms_string(),
    )?;
    dict.set_item("best_ascore", res.best_ascore)?;
    dict.set_item("pep_score", res.pep_score)?;
    dict.set_item("ascores", res.ordered_site_ascores)?;
    let site_dict = PyDict::new(py);
    for (pos0, sc) in res.site_scores_0based {
        site_dict.set_item(pos0 + 1, sc)?;
    }
    dict.set_item("site_scores", site_dict)?;
    dict.set_item("proforma", res.proforma)?;
    dict.set_item("regular_phospho_count", res.regular_phospho_count)?;
    dict.set_item("phospho_decoy_count", res.phospho_decoy_count)?;
    dict.set_item("scored", res.scored)?;
    Ok(dict.unbind())
}

/// Score a single PSM in memory with PhosphoRS (GIL-released, no disk I/O required).
#[pyfunction]
#[pyo3(signature = (
    peptidoform,
    charge,
    mz,
    intensity,
    *,
    fragment_tolerance = 0.05,
    fragment_method_ppm = false,
    add_decoys = false,
))]
#[allow(clippy::too_many_arguments)]
fn score_phosphors(
    py: Python<'_>,
    peptidoform: &str,
    charge: i32,
    mz: Vec<f64>,
    intensity: Vec<f64>,
    fragment_tolerance: f64,
    fragment_method_ppm: bool,
    add_decoys: bool,
) -> PyResult<Py<PyDict>> {
    validate_positive_tol("fragment_tolerance", fragment_tolerance)?;
    if !(1..=MAX_CHARGE).contains(&charge) {
        return Err(PyValueError::new_err(format!(
            "charge must be in 1..={MAX_CHARGE} (got {charge})"
        )));
    }
    let seq =
        PeptideSequence::parse(peptidoform).map_err(|e| PyValueError::new_err(e.to_string()))?;

    let opt = py
        .detach(|| -> Result<_, BindErr> {
            let peaks = validate_peaks(&mz, &intensity)?;
            let spec = Spectrum {
                native_id: String::new(),
                scan: None,
                ms_level: 2,
                rt: 0.0,
                precursor_mz: seq.precursor_mz(charge).ok(),
                precursor_charge: Some(charge),
                peaks,
            };
            let cfg = PhosphoRSConfig {
                fragment_tolerance,
                fragment_method_ppm,
                add_decoys,
                ..Default::default()
            };
            Ok(compute_phosphors(&seq, &spec, &cfg))
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    match opt {
        Some(res) => {
            dict.set_item("scored", true)?;
            dict.set_item(
                "localized_peptidoform",
                res.best_sequence.to_proforma_unimod(),
            )?;
            dict.set_item("localized_openms", res.best_sequence.to_openms_string())?;
            dict.set_item("best_big_p", res.best_big_p)?;
            let probs = PyDict::new(py);
            for (pos0, p) in res.site_probs_0based {
                probs.set_item(pos0 + 1, p)?;
            }
            dict.set_item("site_probabilities", probs)?;
            let deltas = PyDict::new(py);
            for (pos1, d) in res.site_deltas_1based {
                deltas.set_item(pos1, d)?;
            }
            dict.set_item("site_deltas", deltas)?;
        }
        None => {
            dict.set_item("scored", false)?;
            dict.set_item("localized_peptidoform", seq.to_proforma_unimod())?;
            dict.set_item("localized_openms", seq.to_openms_string())?;
            dict.set_item("best_big_p", -1.0_f64)?;
            dict.set_item("site_probabilities", PyDict::new(py))?;
            dict.set_item("site_deltas", PyDict::new(py))?;
        }
    }
    Ok(dict.unbind())
}

/// Convert ProForma UNIMOD notation (`ESKS[UNIMOD:21]SPRPTAEK`) to OpenMS notation (`ESKS(Phospho)SPRPTAEK`).
#[pyfunction]
fn unimod_to_openms(peptidoform: &str) -> String {
    unimod_to_openms_notation(peptidoform)
}

/// Convert OpenMS notation (`ESKS(Phospho)SPRPTAEK`) to ProForma UNIMOD notation (`ESKS[UNIMOD:21]SPRPTAEK`).
#[pyfunction]
fn openms_to_unimod(sequence: &str) -> String {
    openms_to_unimod_notation(sequence)
}

/// Generate an OpenMS-compatible theoretical b/y fragment spectrum for a peptidoform.
#[pyfunction]
#[pyo3(signature = (peptidoform, *, min_charge = 1, max_charge = 1, add_losses = true))]
fn theoretical_spectrum(
    py: Python<'_>,
    peptidoform: &str,
    min_charge: i32,
    max_charge: i32,
    add_losses: bool,
) -> PyResult<Py<PyList>> {
    if min_charge < 1 || max_charge < min_charge || max_charge > MAX_CHARGE {
        return Err(PyValueError::new_err(format!(
            "invalid charge range [{min_charge}, {max_charge}]; expected 1 <= min_charge <= max_charge <= {MAX_CHARGE}"
        )));
    }
    let seq =
        PeptideSequence::parse(peptidoform).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ions = py
        .detach(|| {
            generate_theoretical_spectrum(
                &seq,
                &TheoSpecConfig {
                    add_b_ions: true,
                    add_y_ions: true,
                    add_first_prefix_ion: true,
                    add_losses,
                    min_charge,
                    max_charge,
                },
            )
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let items: Vec<(f64, String, i32)> = ions
        .into_iter()
        .map(|ion| (ion.mz, ion.name, ion.charge))
        .collect();
    Ok(PyList::new(py, items)?.unbind())
}

/// Detect identification file format (`'idparquet'`, `'idxml'`, or `'mzid'`).
#[pyfunction]
fn detect_format(path: &str) -> PyResult<&'static str> {
    io_detect_format(path)
        .map(|f| f.as_str())
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Convert identifications between `idParquet`, `idXML`, and `mzIdentML` purely in Rust.
#[pyfunction]
fn convert_identifications(
    py: Python<'_>,
    in_path: String,
    out_path: String,
) -> PyResult<Py<PyDict>> {
    let out_fmt =
        detect_output_format(&out_path).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (in_fmt, n_psms, n_prots, written) = py
        .detach(|| -> Result<(String, usize, usize, PathBuf), BindErr> {
            let ds = read_identifications(&in_path)
                .map_err(|e| map_idio_err("failed to load identifications", e))?;
            let written = write_identifications(&out_path, &ds, &ds.psms)
                .map_err(|e| map_idio_err("failed to write identifications", e))?;
            Ok((
                ds.format.as_str().to_string(),
                ds.psms.len(),
                ds.proteins.len(),
                written,
            ))
        })
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("in_format", in_fmt)?;
    dict.set_item("out_format", out_fmt.as_str())?;
    dict.set_item("num_psms", n_psms)?;
    dict.set_item("num_proteins", n_prots)?;
    dict.set_item("out_path", written.to_string_lossy().into_owned())?;
    Ok(dict.unbind())
}

#[pymodule]
fn _onsite_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(run_ascore, m)?)?;
    m.add_function(wrap_pyfunction!(run_phosphors, m)?)?;
    m.add_function(wrap_pyfunction!(run_lucxor, m)?)?;
    m.add_function(wrap_pyfunction!(run_all, m)?)?;
    m.add_function(wrap_pyfunction!(compute_decoy_flr, m)?)?;
    m.add_function(wrap_pyfunction!(score_ascore, m)?)?;
    m.add_function(wrap_pyfunction!(score_phosphors, m)?)?;
    m.add_function(wrap_pyfunction!(unimod_to_openms, m)?)?;
    m.add_function(wrap_pyfunction!(openms_to_unimod, m)?)?;
    m.add_function(wrap_pyfunction!(theoretical_spectrum, m)?)?;
    m.add_function(wrap_pyfunction!(detect_format, m)?)?;
    m.add_function(wrap_pyfunction!(convert_identifications, m)?)?;
    Ok(())
}
