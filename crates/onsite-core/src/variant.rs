//! spectrumAI variant-site validation: fixed-position b/y ion evidence.
//!
//! This is the spectrumAI algorithm ported from `pgatk` into onsite. It is not a PTM
//! localization model: the peptide sequence already carries the substitution, and the
//! caller supplies the 1-based variant position. The score asks whether b/y ions spanning
//! the position and ions flanking it support that call.

use std::collections::HashSet;

use thiserror::Error;

pub type Result<T> = std::result::Result<T, VariantError>;

#[derive(Debug, Error)]
pub enum VariantError {
    #[error("invalid peptide modification: {0}")]
    InvalidModification(String),
    #[error("unknown modification {0}")]
    UnknownModification(String),
    #[error("unknown amino acid {0}")]
    UnknownAminoAcid(char),
    #[error("empty peptide")]
    EmptyPeptide,
    #[error("invalid variant position {0:?}")]
    InvalidPosition(String),
    #[error("theoretical spectrum has {actual} peaks, expected {expected}")]
    SpectrumSize { actual: usize, expected: usize },
    #[error("cannot match a theoretical spectrum against an empty MS2 spectrum")]
    EmptySpectrum,
}

const RESIDUES: [(char, f64); 23] = [
    ('A', 71.0371141595),
    ('C', 103.0091848895),
    ('D', 115.0269441595),
    ('E', 129.0425942233),
    ('F', 147.0684142871),
    ('G', 57.0214640957),
    ('H', 137.0589122233),
    ('I', 113.0840643509),
    ('J', 113.0840643509),
    ('K', 128.0949633828),
    ('L', 113.0840643509),
    ('M', 131.0404850171),
    ('N', 114.0429281914),
    ('O', 237.1477276061),
    ('P', 97.0527642233),
    ('Q', 128.0585782552),
    ('R', 156.1011113828),
    ('S', 87.0320291595),
    ('T', 101.0476792233),
    ('U', 150.9536354595),
    ('V', 99.0684142871),
    ('W', 186.0793133190),
    ('Y', 163.0633292871),
];

const PROTON: f64 = 1.007276466621;
const H2O: f64 = 18.0105650638;
const NH3: f64 = 17.0265490957;

#[derive(Clone, Debug)]
struct Peak {
    mz: f64,
    intensity: f32,
}

#[derive(Clone, Debug)]
struct PredictedPeak {
    mz: f64,
    ion: String,
    kind: u8,
    pos: i64,
}

#[derive(Clone, Debug)]
struct MatchedIon {
    ion: String,
    intensity: f32,
    kind: u8,
    pos: i64,
}

#[derive(Clone, Debug)]
pub struct VariantConfig {
    pub fragment_tolerance: f64,
    pub relative: bool,
}

impl Default for VariantConfig {
    fn default() -> Self {
        Self {
            fragment_tolerance: 0.02,
            relative: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VariantMetrics {
    pub peptide_length: usize,
    pub status: &'static str,
    pub ions_support: &'static str,
    pub support_ions: String,
    pub sum_support: Option<f64>,
    pub flanking_support: &'static str,
    pub flanking_ions: String,
    pub sum_flanking: Option<f32>,
    pub matched_ions: String,
    pub sum_matched: Option<f32>,
    pub sum_fragment: Option<f32>,
    pub max_intensity: Option<f32>,
    pub average_intensity: Option<f32>,
    pub median_intensity: Option<f32>,
}

impl Default for VariantMetrics {
    fn default() -> Self {
        Self {
            peptide_length: 0,
            status: "skiped",
            ions_support: "NO",
            support_ions: String::new(),
            sum_support: None,
            flanking_support: "NO",
            flanking_ions: String::new(),
            sum_flanking: None,
            matched_ions: String::new(),
            sum_matched: None,
            sum_fragment: None,
            max_intensity: None,
            average_intensity: None,
            median_intensity: None,
        }
    }
}
fn npy_pairwise_sum_f32(values: &[f32]) -> f32 {
    /* NumPy's pairwise summation, including its 128-element block and */
    /* eight-accumulator unrolling. The output float text depends on the exact */
    /* float32 rounding, so this mirrors `numpy.add.reduce`. */
    fn pairwise(values: &[f32]) -> f32 {
        let n = values.len();
        if n == 0 {
            return 0.0;
        }
        if n < 8 {
            let mut result = -0.0f32;
            for value in values {
                result += *value;
            }
            return result;
        }
        if n <= 128 {
            let mut r = [
                values[0], values[1], values[2], values[3], values[4], values[5], values[6],
                values[7],
            ];
            let mut i = 8usize;
            while i < n - (n % 8) {
                for j in 0..8 {
                    r[j] += values[i + j];
                }
                i += 8;
            }
            let mut result = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                result += values[i];
                i += 1;
            }
            return result;
        }
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&values[..n2]) + pairwise(&values[n2..])
    }
    pairwise(values)
}

fn npy_median_f32(values: &mut [f32]) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = values.len();
    if n % 2 == 1 {
        values[n / 2]
    } else {
        (values[n / 2 - 1] + values[n / 2]) / 2.0
    }
}

fn python_round2(value: f64) -> f64 {
    /* Python's round() is correctly rounded; Rust's formatter uses the same */
    /* tie-to-even rule for `{:.2}`. */
    format!("{value:.2}").parse::<f64>().unwrap_or(value)
}

fn residue_mass(letter: char) -> Option<f64> {
    RESIDUES
        .iter()
        .find_map(|(aa, mass)| (*aa == letter).then_some(*mass))
}

fn named_modification_mass(name: &str) -> Option<f64> {
    Some(match name {
        "Oxidation" => 15.994915,
        "Phospho" => 79.966331,
        "Carbamidomethyl" => 57.021464,
        "Acetyl" => 42.010565,
        "Amidated" => -0.984016,
        "Deamidated" => 0.984016,
        "Methyl" => 14.015650,
        "Dimethyl" => 28.031300,
        "Trimethyl" => 42.046950,
        "Formyl" => 27.994915,
        "Gln->pyro-Glu" => -17.026549,
        "Glu->pyro-Glu" => -18.010565,
        "Carbamyl" => 43.005814,
        "Propionyl" => 56.026215,
        "Butyryl" => 70.041865,
        "Crotonyl" => 68.026215,
        "Malonyl" => 86.000394,
        "Succinyl" => 100.016044,
        "Glutaryl" => 114.031694,
        /* Isobaric labelling reagents are common in quantms output. */
        "TMT6plex" | "TMT10plex" | "TMT11plex" | "TMTpro" => 229.162932,
        "TMT2plex" => 225.155833,
        "iTRAQ4plex" => 144.102063,
        "iTRAQ8plex" => 304.205360,
        /* Common SILAC labels. */
        "Label:13C(6)" => 6.020129,
        "Label:13C(6)15N(1)" => 7.017164,
        "Label:13C(6)15N(2)" => 8.014199,
        "Label:13C(6)15N(4)" => 10.008269,
        "Label:2H(4)" => 4.025107,
        _ => return None,
    })
}

/// Resolve a modification name, numeric shift or `UniMod:<id>` reference.
fn modification_mass(name: &str) -> Option<f64> {
    if let Some(rest) = name
        .strip_prefix("UniMod:")
        .or_else(|| name.strip_prefix("UNIMOD:"))
    {
        let id = rest.trim();
        return match id {
            "1" => Some(42.010565),    // Acetyl
            "2" => Some(-0.984016),    // Amidated
            "4" => Some(57.021464),    // Carbamidomethyl
            "7" => Some(0.984016),     // Deamidated
            "21" => Some(79.966331),   // Phospho
            "26" => Some(14.015650),   // Methyl
            "35" => Some(15.994915),   // Oxidation
            "36" => Some(28.031300),   // Dimethyl
            "37" => Some(42.046950),   // Trimethyl
            "214" => Some(144.102063), // iTRAQ4plex
            "259" => Some(8.014199),   // Label:13C(6)15N(2)
            "267" => Some(10.008269),  // Label:13C(6)15N(4)
            "730" => Some(304.205360), // iTRAQ8plex
            "737" => Some(229.162932), // TMT6plex
            _ => None,
        };
    }
    named_modification_mass(name)
}

struct ParsedPeptide {
    residues: Vec<f64>,
    n_term: f64,
    c_term: f64,
}

/// Parse the pyopenms AASequence syntax produced by the Python command.
///
/// Supports residue modifications (`M(Oxidation)`), N-terminal modifications
/// (`(Acetyl)PEPTIDEK` / `.(Acetyl)PEPTIDEK`) and C-terminal modifications
/// (`PEPTIDEK.(Amidated)`), plus nested modification names.
fn parse_peptide(sequence: &str) -> Result<ParsedPeptide> {
    let chars: Vec<char> = sequence.chars().collect();
    let mut parsed = ParsedPeptide {
        residues: Vec::new(),
        n_term: 0.0,
        c_term: 0.0,
    };
    let mut terminal_marker = false;
    let mut i = 0usize;
    while i < chars.len() {
        let ch = chars[i];
        if ch == '.' {
            if terminal_marker {
                return Err(VariantError::InvalidModification(sequence.to_string()));
            }
            terminal_marker = true;
            i += 1;
            continue;
        }
        if ch == '(' {
            let mut depth = 1usize;
            let start = i + 1;
            let mut end = start;
            while end < chars.len() {
                match chars[end] {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => {}
                }
                end += 1;
            }
            if end >= chars.len() {
                return Err(VariantError::InvalidModification(sequence.to_string()));
            }
            let modification: String = chars[start..end].iter().collect();
            let shift = if let Some(rest) = modification.strip_prefix('+') {
                rest.parse::<f64>()
                    .map_err(|_| VariantError::InvalidModification(modification.clone()))?
            } else if modification.starts_with('-') {
                modification
                    .parse::<f64>()
                    .map_err(|_| VariantError::InvalidModification(modification.clone()))?
            } else {
                modification_mass(&modification)
                    .ok_or_else(|| VariantError::UnknownModification(modification.clone()))?
            };
            if parsed.residues.is_empty() {
                parsed.n_term += shift;
            } else if terminal_marker {
                parsed.c_term += shift;
            } else if let Some(last) = parsed.residues.last_mut() {
                *last += shift;
            }
            terminal_marker = false;
            i = end + 1;
            continue;
        }
        if terminal_marker {
            return Err(VariantError::InvalidModification(sequence.to_string()));
        }
        let mass = residue_mass(ch).ok_or(VariantError::UnknownAminoAcid(ch))?;
        parsed.residues.push(mass);
        i += 1;
    }
    if parsed.residues.is_empty() {
        return Err(VariantError::EmptyPeptide);
    }
    if terminal_marker {
        return Err(VariantError::InvalidModification(sequence.to_string()));
    }
    Ok(parsed)
}

/// Predict the same peak list as `_predict_ms2_spectrum` in Python.
fn predict_ms2(peptide: &str, size: usize) -> Result<Vec<PredictedPeak>> {
    let ParsedPeptide {
        residues,
        n_term,
        c_term,
    } = parse_peptide(peptide)?;
    let n = residues.len();
    let mut peaks: Vec<PredictedPeak> = Vec::with_capacity(2 * n + 1);
    let mut prefix = n_term;
    for (index, mass) in residues.iter().enumerate().take(n.saturating_sub(1)) {
        prefix += mass;
        peaks.push(PredictedPeak {
            mz: prefix + PROTON,
            ion: format!("b{}+", index + 1),
            kind: b'b',
            pos: (index + 1) as i64,
        });
    }
    let mut suffix = c_term;
    for (offset, mass) in residues.iter().rev().enumerate().take(n.saturating_sub(1)) {
        suffix += mass;
        peaks.push(PredictedPeak {
            mz: suffix + H2O + PROTON,
            ion: format!("y{}+", offset + 1),
            kind: b'y',
            pos: (offset + 1) as i64,
        });
    }
    let total: f64 = residues.iter().sum::<f64>() + n_term + c_term;
    let precursor = total + H2O + PROTON;
    peaks.push(PredictedPeak {
        mz: precursor - H2O,
        ion: "[M+H]-H2O+".to_string(),
        kind: 0,
        pos: 0,
    });
    peaks.push(PredictedPeak {
        mz: precursor - NH3,
        ion: "[M+H]-NH3+".to_string(),
        kind: 0,
        pos: 0,
    });
    peaks.push(PredictedPeak {
        mz: precursor,
        ion: "[M+H]+".to_string(),
        kind: 0,
        pos: 0,
    });
    peaks.sort_by(|a, b| a.mz.partial_cmp(&b.mz).unwrap_or(std::cmp::Ordering::Equal));

    /* Python relabels the last three (precursor) peaks as b<size>, drops the */
    /* middle one, and labels the last as y<size>. */
    if peaks.len() != 2 * size + 1 {
        return Err(VariantError::SpectrumSize {
            actual: peaks.len(),
            expected: 2 * size + 1,
        });
    }
    peaks[2 * size - 2].ion = format!("b{size}");
    peaks[2 * size].ion = format!("y{size}");
    peaks.remove(2 * size - 1);
    for peak in &mut peaks {
        peak.ion = peak.ion.replace('+', "");
        /* The terminal labels already have the right kind/position; the */
        /* remaining precursor labels have no b/y type. */
        if peak.ion.starts_with('b') {
            peak.kind = b'b';
            peak.pos = peak.ion[1..].parse().unwrap_or(0);
        } else if peak.ion.starts_with('y') {
            peak.kind = b'y';
            peak.pos = peak.ion[1..].parse().unwrap_or(0);
        } else {
            peak.kind = 0;
            peak.pos = 0;
        }
    }
    Ok(peaks)
}

fn match_peaks(
    experimental: &[Peak],
    predicted: &[PredictedPeak],
    tolerance: f64,
    relative: bool,
) -> Result<Vec<MatchedIon>> {
    if experimental.is_empty() && !predicted.is_empty() {
        return Err(VariantError::EmptySpectrum);
    }
    let mut matched = Vec::new();
    for peak in predicted {
        let mut best_error = f64::INFINITY;
        let mut best_intensity = 0f32;
        for exp in experimental {
            let error = (peak.mz - exp.mz).abs();
            if error < best_error {
                best_error = error;
                best_intensity = exp.intensity;
            }
        }
        let ppm = if peak.mz != 0.0 {
            python_round2(best_error / peak.mz * 1_000_000.0)
        } else {
            0.0
        };
        let keep = if relative {
            ppm < tolerance
        } else {
            best_error < tolerance
        };
        if keep {
            matched.push(MatchedIon {
                ion: peak.ion.clone(),
                intensity: best_intensity,
                kind: peak.kind,
                pos: peak.pos,
            });
        }
    }
    Ok(matched)
}

pub fn float_text(value: f64) -> String {
    if value.is_nan() {
        return String::new();
    }
    if value == 0.0 {
        return if value.is_sign_negative() {
            "-0.0".to_string()
        } else {
            "0.0".to_string()
        };
    }
    if !value.is_finite() {
        return value.to_string();
    }
    let exponent: i32 = format!("{:e}", value.abs())
        .split_once('e')
        .and_then(|(_, exp)| exp.parse().ok())
        .unwrap_or(0);
    if !(-4..=15).contains(&exponent) {
        for significant in 1..=17i32 {
            let candidate = format!("{:.*e}", significant as usize - 1, value);
            if candidate
                .parse::<f64>()
                .map(|parsed| parsed.to_bits() == value.to_bits())
                .unwrap_or(false)
            {
                let (mantissa, exp) = candidate.split_once('e').unwrap_or((&candidate, "0"));
                let exp: i32 = exp.parse().unwrap_or(0);
                let sign = if exp < 0 { '-' } else { '+' };
                return format!("{mantissa}e{sign}{:02}", exp.abs());
            }
        }
    }
    for significant in 1..=17i32 {
        let decimals = (significant - 1 - exponent).max(0) as usize;
        let candidate = format!("{value:.decimals$}");
        if candidate
            .parse::<f64>()
            .map(|parsed| parsed.to_bits() == value.to_bits())
            .unwrap_or(false)
        {
            return if candidate.contains('.') {
                candidate
            } else {
                format!("{candidate}.0")
            };
        }
    }
    let mut fallback = value.to_string();
    if !fallback.contains('.') {
        fallback.push_str(".0");
    }
    fallback
}

pub fn float_column(value: Option<f32>) -> String {
    value
        .map(|value| float_text(value as f64))
        .unwrap_or_else(|| "0.0".to_string())
}

pub fn float_column_f64(value: Option<f64>) -> String {
    value.map(float_text).unwrap_or_else(|| "0.0".to_string())
}

/// Score the fixed variant position of `peptide` against one experimental spectrum.
///
/// `peptide` uses the pyopenms/spectrumAI syntax (e.g. `PEPTIDEK`,
/// `(Acetyl)PEPTIDEK`, `M(Oxidation)K`). `position_text` is the PSM table's
/// `position` value: a 1-based residue position, or `canonical` /
/// `non-canonical` (the latter only compute match statistics and leave the
/// status at `skiped`).
pub fn score_variant(
    sequence: &str,
    peptide: &str,
    length: usize,
    position_text: &str,
    experimental: &[(f64, f32)],
    config: &VariantConfig,
) -> Result<VariantMetrics> {
    let mut metrics = VariantMetrics {
        peptide_length: length,
        ..VariantMetrics::default()
    };
    if experimental.is_empty() {
        return Ok(metrics);
    }
    let peaks: Vec<Peak> = experimental
        .iter()
        .map(|&(mz, intensity)| Peak { mz, intensity })
        .collect();

    let mut intensities: Vec<f32> = peaks.iter().map(|peak| peak.intensity).collect();
    let sum_fragment = npy_pairwise_sum_f32(&intensities);
    let mut max_intensity = f32::NEG_INFINITY;
    for value in &intensities {
        if *value > max_intensity {
            max_intensity = *value;
        }
    }
    if intensities.is_empty() {
        max_intensity = f32::NAN;
    }
    let average_intensity = if intensities.is_empty() {
        f32::NAN
    } else {
        sum_fragment / intensities.len() as f32
    };
    let median_intensity = npy_median_f32(&mut intensities);
    metrics.sum_fragment = Some(sum_fragment);
    metrics.max_intensity = Some(max_intensity);
    metrics.average_intensity = Some(average_intensity);
    metrics.median_intensity = Some(median_intensity);

    let predicted = predict_ms2(peptide, length)?;
    let matched = match_peaks(
        &peaks,
        &predicted,
        config.fragment_tolerance,
        config.relative,
    )?;
    if matched.is_empty() {
        return Ok(metrics);
    }
    metrics.matched_ions = matched
        .iter()
        .map(|ion| ion.ion.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let matched_intensities: Vec<f32> = matched.iter().map(|ion| ion.intensity).collect();
    metrics.sum_matched = Some(npy_pairwise_sum_f32(&matched_intensities));

    if position_text == "canonical" || position_text == "non-canonical" {
        return Ok(metrics);
    }
    let position = position_text
        .trim()
        .parse::<i64>()
        .or_else(|_| position_text.trim().parse::<f64>().map(|v| v as i64))
        .map_err(|_| VariantError::InvalidPosition(position_text.to_string()))?;
    if position == 0 || position > length as i64 {
        return Ok(metrics);
    }
    metrics.status = "checked";

    /* Python starts from int 0 and adds np.float32 values; with pgatk's pinned */
    /* numpy<2 that promotes to float64, so widen each float32 exactly. */
    let mut support_intensity = 0f64;
    let mut support_ions = String::new();
    let mut ions_support = "NO";
    for ion in &matched {
        let supports = (ion.kind == b'b' && ion.pos >= position)
            || (ion.kind == b'y' && ion.pos > length as i64 - position);
        if supports {
            ions_support = "YES";
            support_intensity += f64::from(ion.intensity);
            support_ions.push(',');
            support_ions.push_str(&ion.ion);
        }
    }
    metrics.ions_support = ions_support;
    metrics.support_ions = support_ions;
    metrics.sum_support = Some(support_intensity);
    if support_intensity < f64::from(median_intensity) {
        metrics.ions_support = "NO";
    }

    let n1 = length as i64;
    let n2 = position;
    let matched_names: HashSet<&str> = matched.iter().map(|ion| ion.ion.as_str()).collect();
    let mut flanking_names: Vec<String> = if n2 == 1 {
        ["b1", &format!("y{}", n1 - 1)]
            .into_iter()
            .filter(|name| matched_names.contains(*name))
            .map(str::to_string)
            .collect()
    } else if n2 == n1 {
        ["y1", &format!("b{}", n1 - 1)]
            .into_iter()
            .filter(|name| matched_names.contains(*name))
            .map(str::to_string)
            .collect()
    } else {
        let left = [format!("b{}", n2 - 1), format!("y{}", n1 - n2 + 1)];
        let right = [format!("b{}", n2), format!("y{}", n1 - n2)];
        let left_matched: Vec<String> = left
            .into_iter()
            .filter(|name| matched_names.contains(name.as_str()))
            .collect();
        let right_matched: Vec<String> = right
            .into_iter()
            .filter(|name| matched_names.contains(name.as_str()))
            .collect();
        let mut flanking = left_matched.clone();
        flanking.extend(right_matched.iter().cloned());
        if left_matched.is_empty() || right_matched.is_empty() {
            metrics.flanking_support = "NO";
        } else {
            metrics.flanking_support = "YES";
        }
        flanking
    };
    if (n2 == 1 || n2 == n1) && !flanking_names.is_empty() {
        metrics.flanking_support = "YES";
    }
    flanking_names.sort();
    metrics.flanking_ions = flanking_names.join(",");

    if !flanking_names.is_empty() {
        let mut flanking_intensities = Vec::new();
        for ion in &matched {
            if flanking_names
                .iter()
                .any(|name| ion.ion.contains(name.as_str()))
            {
                flanking_intensities.push(ion.intensity);
            }
        }
        let sum = npy_pairwise_sum_f32(&flanking_intensities);
        metrics.sum_flanking = Some(sum);
        if sum < median_intensity {
            metrics.flanking_support = "NO";
        }
    }

    /* Poor fragmentation C-terminal to proline: fall back to mutation-ion support. */
    if sequence.chars().nth(position as usize - 1) == Some('P') {
        metrics.flanking_support = metrics.ions_support;
    }
    Ok(metrics)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn peak_mz(peaks: &[PredictedPeak], ion: &str) -> f64 {
        peaks
            .iter()
            .find(|peak| peak.ion == ion)
            .unwrap_or_else(|| panic!("missing {ion}"))
            .mz
    }

    #[test]
    fn predicted_spectrum_matches_pyopenms() {
        let peaks = predict_ms2("PEPTIDEK", 8).unwrap();
        let expected = [
            (98.06004069007099, "b1"),
            (147.112804913371, "y1"),
            (227.102634913371, "b2"),
            (276.15539913667106, "y2"),
        ];
        for (mz, ion) in expected {
            assert!((peak_mz(&peaks, ion) - mz).abs() < 1e-8, "{ion}");
        }
    }

    #[test]
    fn terminal_and_unimod_modifications_parse() {
        let plain = predict_ms2("PEPTIDEK", 8).unwrap();
        let n_term = predict_ms2("(Acetyl)PEPTIDEK", 8).unwrap();
        let c_term = predict_ms2("PEPTIDEK.(Amidated)", 8).unwrap();
        let tmt = predict_ms2("PEPTIDEK(TMT6plex)", 8).unwrap();
        assert!((peak_mz(&n_term, "b1") - peak_mz(&plain, "b1") - 42.010565).abs() < 1e-9);
        assert!((peak_mz(&n_term, "y1") - peak_mz(&plain, "y1")).abs() < 1e-9);
        assert!((peak_mz(&c_term, "y1") - peak_mz(&plain, "y1") + 0.984016).abs() < 1e-9);
        assert!((peak_mz(&tmt, "y1") - peak_mz(&plain, "y1") - 229.162932).abs() < 1e-9);
    }
}
