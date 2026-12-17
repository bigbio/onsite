//! `onsite variant`: spectrumAI-style fixed-position variant evidence.
//!
//! Input is a spectrumAI PSM table (CSV/TSV, optionally gzip-compressed) and one
//! mzML file. The output keeps the input columns and appends the spectrumAI
//! evidence columns.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use clap::Args;
use flate2::read::MultiGzDecoder;
use mzdata::prelude::*;
use mzdata::MzMLReader;
use onsite_core::variant::{
    float_column, float_column_f64, score_variant, VariantConfig, VariantMetrics,
};

use crate::TolUnit;

type SpectrumPeaks = HashMap<i64, Vec<(f64, f32)>>;

const ADDED_COLUMNS: [&str; 14] = [
    "peptide_length",
    "status",
    "ions_support",
    "support_ions",
    "sum.supportions.intensity",
    "flanking_ions_support",
    "flanking_ions",
    "sum.flanking.ions.intensity",
    "matched_ions",
    "sum.matchedions.intensity",
    "sum.fragmentions.intensity",
    "maxintensity",
    "average_intensity",
    "median_intensity",
];

#[derive(Args, Debug)]
pub(crate) struct VariantArgs {
    /// Input mzML spectrum file.
    #[arg(short = 'i', long = "in-file", alias = "in")]
    pub in_file: PathBuf,
    /// spectrumAI PSM table for one source (CSV/TSV, optionally .gz).
    #[arg(short = 'd', long = "id-file", alias = "id")]
    pub id_file: PathBuf,
    /// Output table (CSV or TSV by extension).
    #[arg(short = 'o', long = "out-file", alias = "out")]
    pub out_file: PathBuf,
    /// Fragment-ion tolerance.
    #[arg(long = "fragment-mass-tolerance", default_value_t = 0.02)]
    pub fragment_mass_tolerance: f64,
    /// Fragment-ion tolerance unit.
    #[arg(
        long = "fragment-mass-unit",
        default_value_t = TolUnit::Da,
        value_enum
    )]
    pub fragment_mass_unit: TolUnit,
}

struct Table {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
}

fn table_delimiter(path: &Path) -> u8 {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let lower = name.trim_end_matches(".gz").to_ascii_lowercase();
    if lower.ends_with(".csv") {
        return b',';
    }
    if lower.ends_with(".tsv") || lower.ends_with(".txt") {
        return b'\t';
    }
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return b'\t',
    };
    let mut buf = [0u8; 8192];
    let n = file.read(&mut buf).unwrap_or(0);
    let line = String::from_utf8_lossy(&buf[..n]);
    let first = line.lines().next().unwrap_or("");
    if first.matches('\t').count() > first.matches(',').count() {
        b'\t'
    } else {
        b','
    }
}

fn open_text(path: &Path) -> std::io::Result<Box<dyn Read>> {
    let file = File::open(path)?;
    if path.extension().and_then(|e| e.to_str()) == Some("gz") {
        Ok(Box::new(MultiGzDecoder::new(file)))
    } else {
        Ok(Box::new(file))
    }
}

fn read_table(path: &Path) -> Result<Table, Box<dyn std::error::Error>> {
    let delimiter = table_delimiter(path);
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .flexible(true)
        .from_reader(open_text(path)?);
    let header = reader.headers()?.iter().map(str::to_string).collect();
    let mut rows = Vec::new();
    for record in reader.records() {
        rows.push(record?.iter().map(str::to_string).collect());
    }
    Ok(Table { header, rows })
}

fn parse_int_text(text: &str) -> Option<i64> {
    text.trim()
        .parse::<i64>()
        .ok()
        .or_else(|| text.trim().parse::<f64>().ok().map(|v| v as i64))
}

fn trailing_scan_number(native_id: &str) -> Option<i64> {
    let digits: String = native_id
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    digits.parse().ok()
}

fn load_spectra(
    path: &Path,
    required: &HashSet<i64>,
) -> Result<SpectrumPeaks, Box<dyn std::error::Error>> {
    let reader = MzMLReader::open_path(path)?;
    let mut spectra = HashMap::new();
    for spectrum in reader {
        let Some(scan) = trailing_scan_number(spectrum.id()) else {
            continue;
        };
        if !required.contains(&scan) {
            continue;
        }
        let peaks = spectrum
            .peaks()
            .iter()
            .map(|peak| (peak.mz, peak.intensity))
            .collect();
        spectra.insert(scan, peaks);
    }
    Ok(spectra)
}

fn column(header: &[String], name: &str) -> Result<usize, String> {
    header
        .iter()
        .position(|h| h == name)
        .ok_or_else(|| format!("input table has no '{name}' column"))
}

fn fill_metrics(row: &mut Vec<String>, metrics: &VariantMetrics) {
    row.push(metrics.peptide_length.to_string());
    row.push(metrics.status.to_string());
    row.push(metrics.ions_support.to_string());
    row.push(metrics.support_ions.clone());
    row.push(float_column_f64(metrics.sum_support));
    row.push(metrics.flanking_support.to_string());
    row.push(metrics.flanking_ions.clone());
    row.push(float_column(metrics.sum_flanking));
    row.push(metrics.matched_ions.clone());
    row.push(float_column(metrics.sum_matched));
    row.push(float_column(metrics.sum_fragment));
    row.push(float_column(metrics.max_intensity));
    row.push(float_column(metrics.average_intensity));
    row.push(float_column(metrics.median_intensity));
}

pub(crate) fn run_variant(args: VariantArgs) -> Result<(), Box<dyn std::error::Error>> {
    let table = read_table(&args.id_file)?;
    let sequence_col = column(&table.header, "sequence")?;
    let scan_col = column(&table.header, "scan_number")?;
    let position_col = column(&table.header, "position")?;
    let peptidoform_col = column(&table.header, "peptidoform")
        .map_err(|e| format!("{e} (variant requires the spectrumAI 'peptidoform' column)"))?;

    /* The legacy spectrumAI table can mix runs. One mzML lookup by scan number */
    /* cannot disambiguate two runs that share a scan, so require one source per */
    /* invocation and let callers split by reference_file_name. */
    if let Some(ref_col) = table.header.iter().position(|h| h == "reference_file_name") {
        let sources: std::collections::BTreeSet<&str> = table
            .rows
            .iter()
            .filter_map(|row| row.get(ref_col))
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .collect();
        if sources.len() > 1 {
            let shown: Vec<&str> = sources.iter().copied().take(5).collect();
            let more = if sources.len() > shown.len() {
                format!(" (+{} more)", sources.len() - shown.len())
            } else {
                String::new()
            };
            return Err(format!(
                "input PSM table contains multiple reference_file_name values: {}{}; \
                 split the table by source and run `onsite variant` once per mzML",
                shown.join(", "),
                more
            )
            .into());
        }
    }

    let mut required = HashSet::new();
    for row in &table.rows {
        if let Some(text) = row.get(scan_col) {
            if let Some(scan) = parse_int_text(text) {
                required.insert(scan);
            }
        }
    }
    let spectra = load_spectra(&args.in_file, &required)?;

    let config = VariantConfig {
        fragment_tolerance: args.fragment_mass_tolerance,
        relative: args.fragment_mass_unit == TolUnit::Ppm,
    };

    let mut out = csv::WriterBuilder::new()
        .delimiter(
            if args.out_file.extension().and_then(|e| e.to_str()) == Some("csv") {
                b','
            } else {
                b'\t'
            },
        )
        .flexible(true)
        .from_path(&args.out_file)?;
    let mut header = table.header.clone();
    header.extend(ADDED_COLUMNS.iter().map(|s| s.to_string()));
    out.write_record(&header)?;

    let mut errors = 0usize;
    for (line, row) in table.rows.iter().enumerate() {
        let get = |index: usize| row.get(index).map(String::as_str).unwrap_or("");
        let sequence = get(sequence_col);
        let length = sequence.chars().count();
        let scan = parse_int_text(get(scan_col))
            .ok_or_else(|| format!("row {}: invalid scan number {:?}", line + 2, get(scan_col)))?;
        let position = get(position_col);
        let raw_peptide = get(peptidoform_col);
        let peptide = raw_peptide
            .replace('[', "(")
            .replace(']', ")")
            .replace('-', "");

        let metrics = if let Some(experimental) = spectra.get(&scan) {
            score_variant(sequence, &peptide, length, position, experimental, &config)
        } else {
            Ok(VariantMetrics {
                peptide_length: length,
                ..VariantMetrics::default()
            })
        };
        let metrics = match metrics {
            Ok(m) => m,
            Err(err) => {
                errors += 1;
                log::warn!(
                    target: "onsite",
                    "variant: row {} peptide {peptide:?} (scan {scan}): {err}",
                    line + 2
                );
                VariantMetrics {
                    peptide_length: length,
                    ..VariantMetrics::default()
                }
            }
        };
        let mut out_row = row.clone();
        fill_metrics(&mut out_row, &metrics);
        out.write_record(&out_row)?;
    }
    out.flush()?;
    if errors > 0 {
        log::warn!(target: "onsite", "variant: {errors} row(s) could not be scored");
    }
    Ok(())
}
