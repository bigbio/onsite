//! PhosphoRS phosphorylation site localization algorithm [cite:taus2011_phosphors].
//!
//! Matches `onsite/phosphors/phosphors.py` and `onsite/phosphors/cli.py` (compomics-style
//! peak filtering, per-window dynamic peak-depth optimization, charge-validated theoretical
//! spectrum generation, decimal-floored random-match probability `p`, and per-site deltas).

use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::chemistry::{PeptideSequence, PHOSPHO_MASS};
use crate::psm::{format_py_site_dict, MetaValue, PsmRecord};
use crate::spectrum::{generate_theoretical_spectrum, Peak, Spectrum, TheoSpecConfig};
use crate::stats::{binomial_p_ge, combinations_bounded};

const WINDOW_SIZE_MZ: f64 = 100.0;
const MAX_DEPTH: usize = 8;
const MOD_LOSS_MATCH_TOL_DA: f64 = 0.01;

#[derive(Debug, Clone)]
pub struct PhosphoRSConfig {
    pub fragment_tolerance: f64,
    pub fragment_method_ppm: bool,
    pub add_precursor_peak: bool,
    pub add_neutral_losses: bool,
    pub add_decoys: bool,
    pub enable_peak_depth_optimization: bool,
    pub max_permutations: usize,
}

impl Default for PhosphoRSConfig {
    fn default() -> Self {
        Self {
            fragment_tolerance: 0.05,
            fragment_method_ppm: false,
            add_precursor_peak: false,
            add_neutral_losses: false,
            add_decoys: false,
            enable_peak_depth_optimization: true,
            max_permutations: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IsomerScore {
    pub sequence: PeptideSequence,
    pub openms_string: String,
    pub sites_0based: Vec<usize>,
    pub big_p: f64,
    pub probability: f64,
}

#[derive(Debug, Clone)]
pub struct PhosphoRSResult {
    /// 0-based site index -> probability in percentage `[0.0, 100.0]`.
    pub site_probs_0based: BTreeMap<usize, f64>,
    /// 1-based site index -> peptide-score delta (`best_with - best_without`).
    pub site_deltas_1based: BTreeMap<usize, f64>,
    pub isomers: Vec<IsomerScore>,
    pub best_sequence: PeptideSequence,
    pub best_big_p: f64,
}

/// Decimal-string floor matching compomics `Util.floorDouble` / Python
/// `Decimal(repr(value)).quantize(10**-n_decimals, ROUND_FLOOR)`.
pub fn floor_double_decimal(value: f64, n_decimals: i32) -> f64 {
    if n_decimals <= 0 {
        return value.floor();
    }
    if !value.is_finite() {
        return value;
    }
    if value == 0.0 {
        return 0.0;
    }

    let raw = format!("{value}");
    let neg = raw.starts_with('-');
    let body = if neg { &raw[1..] } else { raw.as_str() };

    let (mant, exp): (&str, i32) = if let Some((m, e)) = body.split_once(['e', 'E']) {
        (m, e.parse().unwrap_or(0))
    } else {
        (body, 0)
    };

    let mut digits = Vec::with_capacity(mant.len());
    let mut frac_len = 0i32;
    let mut seen_dot = false;
    for b in mant.bytes() {
        if b == b'.' {
            seen_dot = true;
        } else if b.is_ascii_digit() {
            digits.push(b);
            if seen_dot {
                frac_len += 1;
            }
        }
    }
    let scale = exp - frac_len; // position of last digit relative to 10^0
    let target_scale = -n_decimals; // we want multiples of 10^(-n_decimals)

    if scale >= target_scale {
        return value;
    }

    let drop = (target_scale - scale) as usize;
    let had_nonzero_dropped = if drop >= digits.len() {
        digits.iter().any(|&d| d != b'0')
    } else {
        digits[digits.len() - drop..].iter().any(|&d| d != b'0')
    };

    let mut kept: Vec<u8> = if drop >= digits.len() {
        vec![b'0']
    } else {
        digits[..digits.len() - drop].to_vec()
    };

    if neg && had_nonzero_dropped {
        let mut carry = 1u8;
        for d in kept.iter_mut().rev() {
            let sum = (*d - b'0') + carry;
            if sum >= 10 {
                *d = b'0' + (sum - 10);
                carry = 1;
            } else {
                *d = b'0' + sum;
                carry = 0;
                break;
            }
        }
        if carry > 0 {
            kept.insert(0, b'1');
        }
    }

    let kept_str = String::from_utf8(kept).unwrap_or_default();
    let reconstructed = if neg {
        format!("-{kept_str}e{target_scale}")
    } else {
        format!("{kept_str}e{target_scale}")
    };
    reconstructed.parse::<f64>().unwrap_or(value)
}

/// PhosphoRS `getp_style` random single-ion match probability `p`.
pub fn getp_style(n_peaks: usize, w_mz: f64, tol_da: f64) -> f64 {
    if w_mz == 0.0 || n_peaks <= 1 {
        return 1.0;
    }
    let d_over_w = if w_mz > 0.0 { tol_da / w_mz } else { 1.0 };
    if d_over_w <= 0.0 {
        return 1.0;
    }
    let d_over_w_log = -d_over_w.log10();
    let n_decimals = (d_over_w_log as i32) + 1;
    let mut p = tol_da * (n_peaks as f64) / w_mz;
    if p > 1.0 {
        p = 1.0;
    }
    p = floor_double_decimal(p, n_decimals);
    p.clamp(0.0, 1.0)
}

/// Exact descending cumulative probability `P(X >= k)` for `X ~ Binomial(n, p)`.
///
/// Sums the full exact binomial tail rather than truncating terms with `log_term < -50`
/// (as `onsite/phosphors/phosphors.py::binomial_tail_probability` does); differences are
/// ~1e-9 at 0.05 Da and up to ~0.025% in site probability at 0.5 Da without changing
/// localization calls.
pub fn phosphors_binomial_tail(k: usize, n: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    if p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    binomial_p_ge(n, k, p)
}

/// Count unique theoretical ions (merging indistinguishable ions within `tol`)
/// and consume-once matches against ascending `exp_mz_sorted`.
pub fn count_matched_ions(
    theo_mz_sorted: &[f64],
    exp_mz_sorted: &[f64],
    fragment_tolerance: f64,
    fragment_method_ppm: bool,
) -> (usize, usize) {
    let mut theo_unique: Vec<f64> = Vec::with_capacity(theo_mz_sorted.len());
    if fragment_method_ppm {
        for &mz in theo_mz_sorted {
            let t = mz * fragment_tolerance / 1_000_000.0;
            if theo_unique.last().is_none_or(|&prev| (mz - prev) > t) {
                theo_unique.push(mz);
            }
        }
    } else {
        for &mz in theo_mz_sorted {
            if theo_unique
                .last()
                .is_none_or(|&prev| (mz - prev) > fragment_tolerance)
            {
                theo_unique.push(mz);
            }
        }
    }

    let mut k = 0usize;
    let mut ri = 0usize;
    let m = exp_mz_sorted.len();
    for &mz in &theo_unique {
        let t = if fragment_method_ppm {
            mz * fragment_tolerance / 1_000_000.0
        } else {
            fragment_tolerance
        };
        while ri < m && exp_mz_sorted[ri] < mz - t {
            ri += 1;
        }
        if ri < m && exp_mz_sorted[ri] <= mz + t {
            k += 1;
            ri += 1;
        }
    }
    (theo_unique.len(), k)
}

/// Pre-filter spectrum (matching `phosphors.py::filter_spectrum_for_phosphors`).
fn filter_spectrum_for_phosphors(
    peaks: &[Peak],
    fragment_tolerance: f64,
    fragment_method_ppm: bool,
) -> Vec<Peak> {
    if peaks.is_empty() {
        return Vec::new();
    }
    let Some(last_peak) = peaks.last() else {
        return Vec::new();
    };
    let max_mz = last_peak.mz;
    let ms2_tol_da = if fragment_method_ppm {
        max_mz * fragment_tolerance / 1_000_000.0
    } else {
        fragment_tolerance
    };
    if ms2_tol_da <= 0.0 {
        return peaks.to_vec();
    }

    let (window, max_peaks) = if ms2_tol_da <= 10.0 {
        (10.0 * ms2_tol_da, 10usize)
    } else {
        (WINDOW_SIZE_MZ, (WINDOW_SIZE_MZ / ms2_tol_da) as usize)
    };
    if max_peaks < 1 {
        return Vec::new();
    }

    let mut to_remove: Vec<bool> = vec![false; peaks.len()];
    let mut ref_index = 0usize;
    let mut ref_mz = peaks[0].mz;

    let mark_window = |start: usize, end: usize, to_remove: &mut [bool]| {
        if end - start <= max_peaks {
            return;
        }
        let mut imap: HashMap<u64, usize> = HashMap::with_capacity(end - start);
        for (j, peak) in peaks.iter().enumerate().take(end).skip(start) {
            let inten = if peak.intensity == 0.0 {
                0.0
            } else {
                peak.intensity
            };
            imap.insert(inten.to_bits(), j);
        }
        let mut entries: Vec<(f64, usize)> = imap
            .into_iter()
            .map(|(bits, idx)| (f64::from_bits(bits), idx))
            .collect();
        entries.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, idx) in entries.iter().skip(max_peaks) {
            to_remove[idx] = true;
        }
    };

    for (i, peak) in peaks.iter().enumerate() {
        if peak.mz > ref_mz + window {
            mark_window(ref_index, i, &mut to_remove);
            ref_index = i;
            ref_mz += window;
        }
    }
    mark_window(ref_index, peaks.len(), &mut to_remove);

    peaks
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| if !to_remove[i] { Some(p) } else { None })
        .collect()
}

/// Generate charge-validated, loss-filtered theoretical b/y m/z matching
/// `phosphors.py::_theo_mz_charge_valid` (compomics chargeValidated gate + OpenMS defaults).
fn theo_mz_charge_valid(
    seq: &PeptideSequence,
    precursor_charge: i32,
    add_neutral_losses: bool,
) -> Vec<f64> {
    let max_z = precursor_charge.saturating_sub(1).clamp(1, 20);
    let cfg = TheoSpecConfig {
        add_b_ions: true,
        add_y_ions: true,
        add_first_prefix_ion: false,
        add_losses: add_neutral_losses,
        min_charge: 1,
        max_charge: max_z,
    };
    let Ok(ions) = generate_theoretical_spectrum(seq, &cfg) else {
        return Vec::new();
    };
    let mut mzs: Vec<f64> = Vec::with_capacity(ions.len());
    for ion in ions {
        if ion.loss_mass > 0.0 && (ion.loss_mass - PHOSPHO_MASS).abs() <= MOD_LOSS_MATCH_TOL_DA {
            continue;
        }
        if (ion.charge as usize) > ion.ordinal {
            continue;
        }
        mzs.push(ion.mz);
    }
    mzs.sort_by(|a, b| a.total_cmp(b));
    mzs
}

fn window_has_site_determining_ions(isoform_theo_in_window: &[Vec<f64>], tol_da: f64) -> bool {
    if isoform_theo_in_window.len() < 2 || tol_da <= 0.0 {
        return false;
    }
    let bin_set = |theo: &[f64]| -> HashSet<i64> {
        theo.iter()
            .map(|&mz| (mz / tol_da).round() as i64)
            .collect()
    };
    let first = bin_set(&isoform_theo_in_window[0]);
    isoform_theo_in_window[1..]
        .iter()
        .any(|t| bin_set(t) != first)
}

fn isoform_peptide_scores(
    selected_mz_sorted: &[f64],
    isoform_theo_in_window: &[Vec<f64>],
    tol_da: f64,
    window_width: f64,
) -> Vec<f64> {
    let p = getp_style(selected_mz_sorted.len(), window_width, tol_da);
    isoform_theo_in_window
        .iter()
        .map(|theo| {
            if theo.is_empty() {
                return 0.0;
            }
            let (n, k) = count_matched_ions(theo, selected_mz_sorted, tol_da, false);
            let big_p = phosphors_binomial_tail(k, n.max(1), p);
            -10.0 * big_p.max(1e-300).log10()
        })
        .collect()
}

fn choose_window_depth(
    window_peaks: &[Peak],
    isoform_theo_in_window: &[Vec<f64>],
    has_sdi: bool,
    tol_da: f64,
) -> usize {
    if window_peaks.is_empty() {
        return 0;
    }
    let mut by_int: Vec<Peak> = window_peaks.to_vec();
    by_int.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
    let max_d = MAX_DEPTH.min(by_int.len());

    let mut best_depth = 0usize;
    let mut best_crit: Option<(f64, f64, f64, f64)> = None;

    for depth in 1..=max_d {
        let mut selected: Vec<f64> = by_int[..depth].iter().map(|p| p.mz).collect();
        selected.sort_by(|a, b| a.total_cmp(b));
        let mut scores =
            isoform_peptide_scores(&selected, isoform_theo_in_window, tol_da, WINDOW_SIZE_MZ);
        scores.sort_by(|a, b| b.total_cmp(a));
        let r1 = *scores.first().unwrap_or(&0.0);
        let r2 = *scores.get(1).unwrap_or(&0.0);
        let r3 = *scores.get(2).unwrap_or(&0.0);
        let r4 = *scores.get(3).unwrap_or(&0.0);
        let crit = if has_sdi {
            (r1 - r2, r1 - r3, r1 - r4, r1)
        } else {
            (r1, r1 - r2, r1 - r3, r1 - r4)
        };
        let better = match best_crit {
            None => true,
            Some(bc) => tuple_gt(crit, bc),
        };
        if better {
            best_crit = Some(crit);
            best_depth = depth;
        }
    }
    best_depth
}

#[inline]
fn tuple_gt(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> bool {
    if a.0 != b.0 {
        return a.0 > b.0;
    }
    if a.1 != b.1 {
        return a.1 > b.1;
    }
    if a.2 != b.2 {
        return a.2 > b.2;
    }
    a.3 > b.3
}

fn reduce_by_peak_depth_optimization(
    filtered_peaks: &[Peak],
    isoform_theo: &[Vec<f64>],
    fragment_tolerance: f64,
    fragment_method_ppm: bool,
) -> Vec<Peak> {
    if filtered_peaks.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<Peak> = filtered_peaks.to_vec();
    sorted.sort_by(|a, b| a.mz.total_cmp(&b.mz));

    let min_mz = sorted[0].mz;
    let max_mz = sorted[sorted.len() - 1].mz;
    if !min_mz.is_finite() || !max_mz.is_finite() || max_mz <= min_mz {
        return sorted;
    }

    let mut keep_mask = vec![false; sorted.len()];
    let mut any_kept = false;
    let mut cur = min_mz;

    while cur < max_mz {
        let hi = cur + WINDOW_SIZE_MZ;
        let stalling = !hi.is_finite() || hi <= cur;
        let final_hi = max_mz + 1.0;
        let sel_hi = if !stalling && hi < max_mz {
            hi
        } else if final_hi.is_finite() && final_hi > max_mz {
            final_hi
        } else {
            f64::INFINITY
        };

        let w_start = sorted.partition_point(|p| p.mz < cur);
        let w_end = if sel_hi.is_infinite() {
            sorted.len()
        } else {
            sorted.partition_point(|p| p.mz < sel_hi)
        };

        if w_end > w_start {
            let tol_da = if fragment_method_ppm {
                (cur + WINDOW_SIZE_MZ / 2.0) * fragment_tolerance / 1_000_000.0
            } else {
                fragment_tolerance
            };
            let win_peaks = &sorted[w_start..w_end];
            let theo_in_win: Vec<Vec<f64>> = isoform_theo
                .iter()
                .map(|theo| {
                    let lo = theo.partition_point(|&m| m < cur);
                    let up = if sel_hi.is_infinite() {
                        theo.len()
                    } else {
                        theo.partition_point(|&m| m < sel_hi)
                    };
                    theo[lo..up].to_vec()
                })
                .collect();
            let has_sdi = window_has_site_determining_ions(&theo_in_win, tol_da);
            let depth = choose_window_depth(win_peaks, &theo_in_win, has_sdi, tol_da);
            if depth > 0 {
                let mut indices: Vec<usize> = (w_start..w_end).collect();
                indices.sort_by(|&a, &b| sorted[b].intensity.total_cmp(&sorted[a].intensity));
                for &idx in indices.iter().take(depth) {
                    keep_mask[idx] = true;
                    any_kept = true;
                }
            }
        }
        if stalling || w_end >= sorted.len() {
            break;
        }
        if w_end == w_start {
            let next_mz = sorted[w_start].mz;
            let k = ((next_mz - min_mz) / WINDOW_SIZE_MZ).floor();
            let jumped = min_mz + k * WINDOW_SIZE_MZ;
            cur = if jumped > cur { jumped } else { hi };
            if cur <= min_mz && next_mz > cur {
                cur = next_mz;
            }
        } else {
            cur = hi;
        }
    }

    if !any_kept {
        return filtered_peaks.to_vec();
    }

    sorted
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| if keep_mask[i] { Some(p) } else { None })
        .collect()
}

/// Compute 1-based per-site peptide-score deltas matching `phosphors.py::site_deltas_from_isomers`.
pub fn site_deltas_from_isomers(isomers: &[IsomerScore]) -> BTreeMap<usize, f64> {
    let mut out = BTreeMap::new();
    if isomers.is_empty() {
        return out;
    }
    let mut all_sites: HashSet<usize> = HashSet::new();
    let mut parsed: Vec<(&[usize], f64)> = Vec::with_capacity(isomers.len());
    for iso in isomers {
        let safe_p = if iso.big_p.is_finite() {
            iso.big_p.max(1e-300)
        } else {
            1.0
        };
        let pep = -10.0 * safe_p.log10();
        for &s in &iso.sites_0based {
            all_sites.insert(s);
        }
        parsed.push((iso.sites_0based.as_slice(), pep));
    }

    for s in all_sites {
        let mut best_with: Option<f64> = None;
        let mut best_without: Option<f64> = None;
        for &(sites, pep) in &parsed {
            if sites.contains(&s) {
                best_with = Some(best_with.map_or(pep, |cur| cur.max(pep)));
            } else {
                best_without = Some(best_without.map_or(pep, |cur| cur.max(pep)));
            }
        }
        if let Some(bw) = best_with {
            let delta = match best_without {
                None => bw,
                Some(bwo) => bw - bwo,
            };
            out.insert(s + 1, delta);
        }
    }
    out
}

/// Check if sequence carries an explicit Phospho/PhosphoDecoy on S/T/Y/A
/// (matches `phosphors/cli.py::_has_localizable_phospho`).
pub fn has_localizable_phospho(seq: &PeptideSequence) -> bool {
    for (i, &aa) in seq.residues.iter().enumerate() {
        if matches!(aa.to_ascii_uppercase(), b'S' | b'T' | b'Y' | b'A') {
            if let Some(ref m) = seq.residue_mods[i] {
                if m == "Phospho" || m == "PhosphoDecoy" {
                    return true;
                }
            }
        }
    }
    false
}

/// Run PhosphoRS localization for a single peptide sequence and MS2 spectrum.
pub fn compute_phosphors(
    seq: &PeptideSequence,
    spectrum: &Spectrum,
    config: &PhosphoRSConfig,
) -> Option<PhosphoRSResult> {
    if !config.fragment_tolerance.is_finite()
        || config.fragment_tolerance <= 0.0
        || spectrum.is_empty()
    {
        return None;
    }

    let num_mods = if config.add_decoys {
        seq.count_mod("Phospho") + seq.count_mod("PhosphoDecoy")
    } else {
        seq.count_mod("Phospho")
    };
    if num_mods == 0 {
        return None;
    }

    let potential_sites: Vec<usize> = seq
        .residues
        .iter()
        .enumerate()
        .filter_map(|(i, &aa)| {
            let u = aa.to_ascii_uppercase();
            let ok = matches!(u, b'S' | b'T' | b'Y') || (config.add_decoys && u == b'A');
            if ok {
                Some(i)
            } else {
                None
            }
        })
        .collect();

    if potential_sites.len() < num_mods {
        return None;
    }

    let mut base_no_phospho = PeptideSequence {
        residues: seq.residues.clone(),
        nterm_mod: None,
        cterm_mod: None,
        residue_mods: vec![None; seq.len()],
    };
    for (i, m_opt) in seq.residue_mods.iter().enumerate() {
        if let Some(ref m) = m_opt {
            let is_target_phospho = m == "Phospho" || (config.add_decoys && m == "PhosphoDecoy");
            if !is_target_phospho {
                base_no_phospho.residue_mods[i] = Some(m.clone());
            }
        }
    }

    if potential_sites.len() == num_mods {
        return Some(build_unambiguous_phosphors_result(
            seq,
            base_no_phospho,
            potential_sites,
            config.add_decoys,
        ));
    }

    let perm_limit = if config.max_permutations == 0 {
        usize::MAX
    } else {
        config.max_permutations
    };
    let Some(combos) = combinations_bounded(&potential_sites, num_mods, perm_limit) else {
        log::warn!(
            target: "phosphors",
            "skipping peptide '{}' ({} candidate sites, {} mods): exceeds max_permutations={}",
            seq.unmodified_string(),
            potential_sites.len(),
            num_mods,
            config.max_permutations
        );
        return None;
    };
    if combos.is_empty() {
        return None;
    }

    let mut raw_peaks: Vec<Peak> = spectrum
        .peaks
        .iter()
        .copied()
        .filter(|p| {
            p.mz.is_finite() && p.intensity.is_finite() && p.mz >= 0.0 && p.intensity >= 0.0
        })
        .collect();
    if raw_peaks.is_empty() {
        return None;
    }
    raw_peaks.sort_by(|a, b| a.mz.total_cmp(&b.mz));

    let tol_da_for_p = if config.fragment_method_ppm {
        let prec_mz = spectrum
            .precursor_mz
            .filter(|&m| m.is_finite() && m > 0.0)
            .unwrap_or_else(|| {
                raw_peaks.iter().map(|p| p.mz).sum::<f64>() / (raw_peaks.len() as f64)
            });
        prec_mz * config.fragment_tolerance / 1_000_000.0
    } else {
        config.fragment_tolerance
    };

    let filtered = filter_spectrum_for_phosphors(
        &raw_peaks,
        config.fragment_tolerance,
        config.fragment_method_ppm,
    );

    let prec_z_depth = match spectrum.precursor_charge {
        Some(z) if z > 0 => z.min(20),
        _ => 2,
    };
    let prec_z_final = match spectrum.precursor_charge {
        Some(z) if z > 0 => z.min(20),
        _ => 2,
    };

    let mut profile_seqs: Vec<(PeptideSequence, Vec<usize>)> = Vec::with_capacity(combos.len());
    for sites in combos {
        let mut cand = base_no_phospho.clone();
        for &idx in &sites {
            let aa = cand.residues[idx].to_ascii_uppercase();
            cand.residue_mods[idx] = Some(if aa == b'A' && config.add_decoys {
                "PhosphoDecoy".to_string()
            } else {
                "Phospho".to_string()
            });
        }
        profile_seqs.push((cand, sites));
    }

    let theo_depth: Vec<Vec<f64>> = profile_seqs
        .iter()
        .map(|(s, _)| theo_mz_charge_valid(s, prec_z_depth, config.add_neutral_losses))
        .collect();

    let reduced_peaks = if config.enable_peak_depth_optimization {
        reduce_by_peak_depth_optimization(
            &filtered,
            &theo_depth,
            config.fragment_tolerance,
            config.fragment_method_ppm,
        )
    } else {
        filtered
    };

    if reduced_peaks.is_empty() {
        return None;
    }

    let mut red_mz: Vec<f64> = reduced_peaks.iter().map(|p| p.mz).collect();
    red_mz.sort_by(|a, b| a.total_cmp(b));

    let w = match (raw_peaks.first(), raw_peaks.last()) {
        (Some(first), Some(last)) if raw_peaks.len() > 1 => last.mz - first.mz,
        _ => match (red_mz.first(), red_mz.last()) {
            (Some(&first), Some(&last)) if red_mz.len() > 1 => last - first,
            _ => 0.0,
        },
    };
    let p_calc = getp_style(red_mz.len(), w, tol_da_for_p);

    let mut scored_tmp: Vec<(PeptideSequence, Vec<usize>, f64, f64)> =
        Vec::with_capacity(profile_seqs.len());
    for (i, (iso_seq, sites)) in profile_seqs.into_iter().enumerate() {
        let theo = if prec_z_final == prec_z_depth {
            &theo_depth[i]
        } else {
            &theo_mz_charge_valid(&iso_seq, prec_z_final, config.add_neutral_losses)
        };
        if theo.is_empty() {
            continue;
        }
        let (n_exp, k_match) = count_matched_ions(
            theo,
            &red_mz,
            config.fragment_tolerance,
            config.fragment_method_ppm,
        );
        let big_p = phosphors_binomial_tail(k_match, n_exp.max(1), p_calc);
        let safe_big_p = if big_p.is_finite() { big_p } else { 1.0 };
        let log_p_inv = -(safe_big_p.max(1e-323)).ln();
        scored_tmp.push((iso_seq, sites, safe_big_p, log_p_inv));
    }

    finalize_phosphors_result(seq, scored_tmp)
}

fn restore_terminal_mods(orig: &PeptideSequence, target: &mut PeptideSequence) {
    if let Some(ref nt) = orig.nterm_mod {
        if nt != "Phospho" && nt != "PhosphoDecoy" {
            target.nterm_mod = Some(nt.clone());
        }
    }
    if let Some(ref ct) = orig.cterm_mod {
        if ct != "Phospho" && ct != "PhosphoDecoy" {
            target.cterm_mod = Some(ct.clone());
        }
    }
}

fn build_unambiguous_phosphors_result(
    orig: &PeptideSequence,
    mut iso: PeptideSequence,
    potential_sites: Vec<usize>,
    add_decoys: bool,
) -> PhosphoRSResult {
    let mut probs = BTreeMap::new();
    for &idx in &potential_sites {
        probs.insert(idx, 100.0);
        let aa = iso.residues[idx].to_ascii_uppercase();
        iso.residue_mods[idx] = Some(if aa == b'A' && add_decoys {
            "PhosphoDecoy".to_string()
        } else {
            "Phospho".to_string()
        });
    }
    let openms_str = iso.to_openms_string();
    let isomer = IsomerScore {
        sequence: iso.clone(),
        openms_string: openms_str,
        sites_0based: potential_sites,
        big_p: 0.0,
        probability: 1.0,
    };
    let isomers = vec![isomer];
    let deltas = site_deltas_from_isomers(&isomers);
    let mut best_seq = iso;
    restore_terminal_mods(orig, &mut best_seq);
    PhosphoRSResult {
        site_probs_0based: probs,
        site_deltas_1based: deltas,
        isomers,
        best_sequence: best_seq,
        best_big_p: 0.0,
    }
}

fn finalize_phosphors_result(
    orig: &PeptideSequence,
    scored_tmp: Vec<(PeptideSequence, Vec<usize>, f64, f64)>,
) -> Option<PhosphoRSResult> {
    if scored_tmp.is_empty() {
        return None;
    }

    let max_log_p = scored_tmp
        .iter()
        .map(|x| x.3)
        .fold(f64::NEG_INFINITY, f64::max);
    let sum_exp: f64 = scored_tmp.iter().map(|x| (x.3 - max_log_p).exp()).sum();
    let log_total = max_log_p + sum_exp.ln();

    let mut site_probs = BTreeMap::new();
    let mut isomers = Vec::with_capacity(scored_tmp.len());
    for (iso_seq, sites, big_p, log_p_inv) in scored_tmp {
        let prob = (log_p_inv - log_total).exp();
        for &s in &sites {
            *site_probs.entry(s).or_insert(0.0) += prob * 100.0;
        }
        let openms_string = iso_seq.to_openms_string();
        isomers.push(IsomerScore {
            sequence: iso_seq,
            openms_string,
            sites_0based: sites,
            big_p,
            probability: prob,
        });
    }

    let deltas = site_deltas_from_isomers(&isomers);

    let mut best_idx = 0usize;
    for i in 1..isomers.len() {
        if isomers[i].big_p < isomers[best_idx].big_p {
            best_idx = i;
        }
    }
    let best_big_p = isomers[best_idx].big_p;
    let mut best_seq = isomers[best_idx].sequence.clone();
    restore_terminal_mods(orig, &mut best_seq);

    Some(PhosphoRSResult {
        site_probs_0based: site_probs,
        site_deltas_1based: deltas,
        isomers,
        best_sequence: best_seq,
        best_big_p,
    })
}

const PHOSPHORS_MANAGED_METAS: &[&str] = &[
    "search_engine_sequence",
    "regular_phospho_count",
    "phospho_decoy_count",
    "PhosphoRS_pep_score",
    "PhosphoRS_site_probs",
    "PhosphoRS_site_delta",
    "SpecEValue_score",
];

#[derive(Debug, Clone, Default)]
pub struct PhosphoRSRunStats {
    pub total: usize,
    pub processed: usize,
    pub phospho: usize,
    pub relocated: usize,
    pub errors: usize,
}

/// Run PhosphoRS in parallel over a slice of PSMs.
pub fn run_phosphors_batch<'a, F>(
    psms: &[PsmRecord],
    lookup_spectrum: F,
    config: &PhosphoRSConfig,
) -> (Vec<PsmRecord>, PhosphoRSRunStats)
where
    F: Fn(&PsmRecord) -> Option<&'a Spectrum> + Sync,
{
    let empty_metas = |seq_str: String| -> Vec<MetaValue> {
        vec![
            MetaValue::string("search_engine_sequence", seq_str),
            MetaValue {
                name: "regular_phospho_count".to_string(),
                value: "0".to_string(),
                value_type: "int".to_string(),
            },
            MetaValue {
                name: "phospho_decoy_count".to_string(),
                value: "0".to_string(),
                value_type: "int".to_string(),
            },
            MetaValue::double("PhosphoRS_pep_score", -1.0),
            MetaValue::string("PhosphoRS_site_probs", "{}"),
            MetaValue::string("PhosphoRS_site_delta", "{}"),
        ]
    };

    let results: Vec<(PsmRecord, bool, bool, bool)> = psms
        .par_iter()
        .map(|psm| {
            let mut out = psm.clone();
            let orig_pf = psm.peptidoform.clone();
            let seq = match PeptideSequence::parse(&orig_pf) {
                Ok(s) => s,
                Err(err) => {
                    log::warn!(target: "phosphors", "failed to parse peptidoform '{orig_pf}': {err}");
                    return (out, false, false, true);
                }
            };
            if let Err(err) = seq.validate_modifications() {
                log::warn!(target: "phosphors", "skipping PSM '{orig_pf}' with unresolved modification: {err}");
                return (out, false, false, true);
            }
            let orig_openms = seq.to_openms_string();

            if !has_localizable_phospho(&seq) {
                out.score = -1.0;
                out.score_type = "PhosphoRSScore".to_string();
                out.higher_score_better = false;
                out.replace_managed_metas(PHOSPHORS_MANAGED_METAS, empty_metas(orig_openms));
                return (out, false, false, false);
            }

            let Some(spec) = lookup_spectrum(psm) else {
                return (out, false, false, true);
            };

            let Some(res) = compute_phosphors(&seq, spec, config) else {
                out.score = -1.0;
                out.score_type = "PhosphoRSScore".to_string();
                out.higher_score_better = false;
                out.replace_managed_metas(PHOSPHORS_MANAGED_METAS, empty_metas(orig_openms));
                return (out, false, false, false);
            };

            let orig_canonical = seq.to_proforma_unimod();
            let new_pf = res.best_sequence.to_proforma_unimod();
            let relocated = orig_canonical != new_pf;

            let regular_count = seq.count_mod("Phospho");
            let decoy_count = seq.count_mod("PhosphoDecoy");
            let probs_1based: BTreeMap<usize, f64> = res
                .site_probs_0based
                .iter()
                .map(|(&k, &v)| (k + 1, v))
                .collect();

            let metas = vec![
                MetaValue::string("search_engine_sequence", orig_openms),
                MetaValue::int("regular_phospho_count", regular_count as i64),
                MetaValue::int("phospho_decoy_count", decoy_count as i64),
                MetaValue::double("PhosphoRS_pep_score", res.best_big_p),
                MetaValue::string("PhosphoRS_site_probs", format_py_site_dict(&probs_1based)),
                MetaValue::string(
                    "PhosphoRS_site_delta",
                    format_py_site_dict(&res.site_deltas_1based),
                ),
            ];

            out.peptidoform = new_pf;
            out.score = res.best_big_p;
            out.score_type = "PhosphoRSScore".to_string();
            out.higher_score_better = false;
            out.replace_managed_metas(PHOSPHORS_MANAGED_METAS, metas);

            (out, true, relocated, false)
        })
        .collect();

    let mut stats = PhosphoRSRunStats {
        total: psms.len(),
        ..Default::default()
    };
    let mut updated = Vec::with_capacity(results.len());
    for (rec, is_phospho, relocated, is_err) in results {
        if is_err {
            stats.errors += 1;
        } else {
            stats.processed += 1;
            if is_phospho {
                stats.phospho += 1;
            }
            if relocated {
                stats.relocated += 1;
            }
        }
        updated.push(rec);
    }

    (updated, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_floor_double_decimal_exact() {
        // The classic IEEE binary-floor bug cases from phosphors.py docstring:
        assert_eq!(floor_double_decimal(0.29, 2), 0.29);
        assert_eq!(floor_double_decimal(0.0006, 4), 0.0006);
        assert_eq!(floor_double_decimal(0.12349, 4), 0.1234);
        assert_eq!(floor_double_decimal(0.99999, 3), 0.999);
    }

    #[test]
    fn test_getp_style() {
        assert_eq!(getp_style(1, 100.0, 0.05), 1.0);
        let p = getp_style(5, 100.0, 0.05);
        assert!((p - 0.0025).abs() < 1e-12, "got {p}");
    }
}
