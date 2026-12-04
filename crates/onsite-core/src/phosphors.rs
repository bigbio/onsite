//! PhosphoRS phosphorylation site localization algorithm [cite:taus2011_phosphors].
//!
//! Matches `onsite/phosphors/phosphors.py` and `onsite/phosphors/cli.py` (compomics-style
//! peak filtering, per-window dynamic peak-depth optimization, charge-validated theoretical
//! spectrum generation, decimal-floored random-match probability `p`, and per-site deltas).

use std::collections::{BTreeMap, HashMap, HashSet};

use rayon::prelude::*;

use crate::chemistry::{Modification, PeptideSequence};
use crate::psm::{format_py_site_dict, MetaValue, PsmRecord};
use crate::spectrum::{Peak, PreparedBackbone, Spectrum};
use crate::stats::{binomial_coeff_u64, binomial_p_ge, for_each_combination};

const WINDOW_SIZE_MZ: f64 = 100.0;
const MAX_DEPTH: usize = 8;
const MOD_LOSS_MATCH_TOL_DA: f64 = 0.01;
const SMALL_COMBO_CACHE_LIMIT: u64 = 64;
const MAX_MATERIALIZED_ISOMERS: u64 = 256;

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

#[inline]
fn insert_top4(top: &mut [f64; 4], val: f64) {
    if val.total_cmp(&top[3]) != std::cmp::Ordering::Greater {
        return;
    }
    let mut pos = 3;
    while pos > 0 && val.total_cmp(&top[pos - 1]) == std::cmp::Ordering::Greater {
        top[pos] = top[pos - 1];
        pos -= 1;
    }
    top[pos] = val;
}

#[inline]
fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

struct DepthWindowState {
    cur: f64,
    sel_hi: f64,
    w_start: usize,
    w_end: usize,
    tol_da: f64,
    depth_mz: Vec<Vec<f64>>,
    depth_p: [f64; MAX_DEPTH],
    first_bins: Vec<i64>,
    first_set: bool,
    has_sdi: bool,
    top4: [[f64; 4]; MAX_DEPTH],
    count_scored: usize,
}

fn build_depth_windows(
    sorted: &[Peak],
    fragment_tolerance: f64,
    fragment_method_ppm: bool,
) -> Vec<DepthWindowState> {
    let mut windows = Vec::new();
    if sorted.is_empty() {
        return windows;
    }
    let min_mz = sorted[0].mz;
    let max_mz = sorted[sorted.len() - 1].mz;
    if !min_mz.is_finite() || !max_mz.is_finite() || max_mz <= min_mz {
        return windows;
    }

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
            let mut by_int: Vec<Peak> = sorted[w_start..w_end].to_vec();
            by_int.sort_by(|a, b| b.intensity.total_cmp(&a.intensity));
            let max_d = MAX_DEPTH.min(by_int.len());
            let mut depth_mz = Vec::with_capacity(max_d);
            let mut depth_p = [0.0f64; MAX_DEPTH];
            for d in 1..=max_d {
                let mut sel: Vec<f64> = by_int[..d].iter().map(|p| p.mz).collect();
                sel.sort_by(|a, b| a.total_cmp(b));
                depth_p[d - 1] = getp_style(sel.len(), WINDOW_SIZE_MZ, tol_da);
                depth_mz.push(sel);
            }
            windows.push(DepthWindowState {
                cur,
                sel_hi,
                w_start,
                w_end,
                tol_da,
                depth_mz,
                depth_p,
                first_bins: Vec::new(),
                first_set: false,
                has_sdi: false,
                top4: [[f64::NEG_INFINITY; 4]; MAX_DEPTH],
                count_scored: 0,
            });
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
    windows
}

fn feed_depth_windows(windows: &mut [DepthWindowState], theo_mz: &[f64], bins_buf: &mut Vec<i64>) {
    for w in windows.iter_mut() {
        let lo = theo_mz.partition_point(|&m| m < w.cur);
        let up = if w.sel_hi.is_infinite() {
            theo_mz.len()
        } else {
            theo_mz.partition_point(|&m| m < w.sel_hi)
        };
        let slice = &theo_mz[lo..up];

        if !w.has_sdi && w.tol_da > 0.0 {
            bins_buf.clear();
            for &mz in slice {
                bins_buf.push((mz / w.tol_da).round() as i64);
            }
            bins_buf.sort_unstable();
            bins_buf.dedup();
            if !w.first_set {
                w.first_bins.clear();
                w.first_bins.extend_from_slice(bins_buf);
                w.first_set = true;
            } else if *bins_buf != w.first_bins {
                w.has_sdi = true;
            }
        }

        w.count_scored += 1;
        for (d_idx, selected) in w.depth_mz.iter().enumerate() {
            let score = if slice.is_empty() {
                0.0
            } else {
                let (n, k) = count_matched_ions(slice, selected, w.tol_da, false);
                let big_p = phosphors_binomial_tail(k, n.max(1), w.depth_p[d_idx]);
                -10.0 * big_p.max(1e-300).log10()
            };
            insert_top4(&mut w.top4[d_idx], score);
        }
    }
}

fn finalize_depth_windows(sorted: Vec<Peak>, windows: &[DepthWindowState]) -> Vec<Peak> {
    if windows.is_empty() {
        return sorted;
    }
    let mut keep_mask = vec![false; sorted.len()];
    let mut any_kept = false;

    for w in windows {
        let mut best_depth = 0usize;
        let mut best_crit: Option<(f64, f64, f64, f64)> = None;
        for d_idx in 0..w.depth_mz.len() {
            let top = w.top4[d_idx];
            let r1 = if w.count_scored >= 1 { top[0] } else { 0.0 };
            let r2 = if w.count_scored >= 2 { top[1] } else { 0.0 };
            let r3 = if w.count_scored >= 3 { top[2] } else { 0.0 };
            let r4 = if w.count_scored >= 4 { top[3] } else { 0.0 };
            let crit = if w.has_sdi {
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
                best_depth = d_idx + 1;
            }
        }
        if best_depth > 0 {
            let mut indices: Vec<usize> = (w.w_start..w.w_end).collect();
            indices.sort_by(|&a, &b| sorted[b].intensity.total_cmp(&sorted[a].intensity));
            for &idx in indices.iter().take(best_depth) {
                keep_mask[idx] = true;
                any_kept = true;
            }
        }
    }

    if !any_kept {
        return sorted;
    }

    sorted
        .into_iter()
        .enumerate()
        .filter_map(|(i, p)| if keep_mask[i] { Some(p) } else { None })
        .collect()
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
        if matches!(aa.to_ascii_uppercase(), b'S' | b'T' | b'Y' | b'A')
            && seq
                .residue_mods
                .get(i)
                .is_some_and(|v| v.iter().any(|m| m.is_target_phospho(true)))
        {
            return true;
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
    compute_phosphors_inner(seq, spectrum, config, true)
}

fn build_isomer_sequence(
    base_no_phospho: &PeptideSequence,
    sites: &[usize],
    add_decoys: bool,
) -> PeptideSequence {
    let mut iso = base_no_phospho.clone();
    for &idx in sites {
        let aa = iso.residues[idx].to_ascii_uppercase();
        iso.add_residue_mod(
            idx,
            if aa == b'A' && add_decoys {
                Modification::phospho_decoy()
            } else {
                Modification::phospho()
            },
        );
    }
    iso
}

struct StreamingScoreAccum {
    potential_sites: Vec<usize>,
    log_total: f64,
    site_log_sum: Vec<f64>,
    best_pep_with: Vec<Option<f64>>,
    best_pep_without: Vec<Option<f64>>,
    best_big_p: f64,
    best_sites: Vec<usize>,
    scored_count: usize,
    raw_isomers: Vec<(Vec<usize>, f64, f64)>,
    keep_raw: bool,
}

impl StreamingScoreAccum {
    fn new(potential_sites: Vec<usize>, keep_raw: bool, cap_hint: usize) -> Self {
        let m = potential_sites.len();
        Self {
            potential_sites,
            log_total: f64::NEG_INFINITY,
            site_log_sum: vec![f64::NEG_INFINITY; m],
            best_pep_with: vec![None; m],
            best_pep_without: vec![None; m],
            best_big_p: f64::INFINITY,
            best_sites: Vec::new(),
            scored_count: 0,
            raw_isomers: if keep_raw {
                Vec::with_capacity(cap_hint)
            } else {
                Vec::new()
            },
            keep_raw,
        }
    }

    fn push(&mut self, sites: &[usize], safe_big_p: f64, log_p_inv: f64) {
        self.scored_count += 1;
        self.log_total = log_add_exp(self.log_total, log_p_inv);
        let pep = -10.0 * safe_big_p.max(1e-300).log10();
        for (slot, &cand_site) in self.potential_sites.iter().enumerate() {
            if sites.contains(&cand_site) {
                self.site_log_sum[slot] = log_add_exp(self.site_log_sum[slot], log_p_inv);
                self.best_pep_with[slot] =
                    Some(self.best_pep_with[slot].map_or(pep, |cur| cur.max(pep)));
            } else {
                self.best_pep_without[slot] =
                    Some(self.best_pep_without[slot].map_or(pep, |cur| cur.max(pep)));
            }
        }
        if self.scored_count == 1 || safe_big_p < self.best_big_p {
            self.best_big_p = safe_big_p;
            self.best_sites.clear();
            self.best_sites.extend_from_slice(sites);
        }
        if self.keep_raw {
            self.raw_isomers
                .push((sites.to_vec(), safe_big_p, log_p_inv));
        }
    }

    fn finalize(
        self,
        orig: &PeptideSequence,
        base_no_phospho: &PeptideSequence,
        add_decoys: bool,
    ) -> Option<PhosphoRSResult> {
        if self.scored_count == 0 {
            return None;
        }
        let mut site_probs = BTreeMap::new();
        let mut site_deltas = BTreeMap::new();
        for (slot, &site) in self.potential_sites.iter().enumerate() {
            if self.site_log_sum[slot] > f64::NEG_INFINITY {
                let prob_pct = (self.site_log_sum[slot] - self.log_total).exp() * 100.0;
                site_probs.insert(site, prob_pct);
            }
            if let Some(bw) = self.best_pep_with[slot] {
                let delta = match self.best_pep_without[slot] {
                    None => bw,
                    Some(bwo) => bw - bwo,
                };
                site_deltas.insert(site + 1, delta);
            }
        }
        let isomers: Vec<IsomerScore> = if self.keep_raw {
            self.raw_isomers
                .into_iter()
                .map(|(sites, big_p, log_p_inv)| {
                    let prob = (log_p_inv - self.log_total).exp();
                    let iso_seq = build_isomer_sequence(base_no_phospho, &sites, add_decoys);
                    let openms_string = iso_seq.to_openms_string();
                    IsomerScore {
                        sequence: iso_seq,
                        openms_string,
                        sites_0based: sites,
                        big_p,
                        probability: prob,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut best_seq = build_isomer_sequence(base_no_phospho, &self.best_sites, add_decoys);
        restore_terminal_mods(orig, &mut best_seq);

        Some(PhosphoRSResult {
            site_probs_0based: site_probs,
            site_deltas_1based: site_deltas,
            isomers,
            best_sequence: best_seq,
            best_big_p: self.best_big_p,
        })
    }
}

fn compute_phosphors_inner(
    seq: &PeptideSequence,
    spectrum: &Spectrum,
    config: &PhosphoRSConfig,
    collect_isomers: bool,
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

    let base_no_phospho = seq
        .without_terminal_mods()
        .without_target_phospho(config.add_decoys);

    let potential_sites: Vec<usize> = seq
        .residues
        .iter()
        .enumerate()
        .filter_map(|(i, &aa)| {
            if base_no_phospho.has_non_info_mod_at(i) {
                return None;
            }
            let u = aa.to_ascii_uppercase();
            let ok = matches!(u, b'S' | b'T' | b'Y') || (config.add_decoys && u == b'A');
            ok.then_some(i)
        })
        .collect();

    if potential_sites.len() < num_mods {
        return None;
    }

    if potential_sites.len() == num_mods {
        return Some(build_unambiguous_phosphors_result(
            seq,
            base_no_phospho,
            potential_sites,
            config.add_decoys,
        ));
    }

    let n_combos = binomial_coeff_u64(potential_sites.len(), num_mods);
    if n_combos == 0 {
        return None;
    }
    if config.max_permutations > 0 && n_combos > config.max_permutations as u64 {
        log::warn!(
            target: "phosphors",
            "skipping peptide '{}' ({} candidate sites, {} mods): exceeds max_permutations={}",
            seq.unmodified_string(),
            potential_sites.len(),
            num_mods,
            config.max_permutations
        );
        return None;
    }

    let backbone = PreparedBackbone::from_peptidoform(&base_no_phospho, config.add_decoys).ok()?;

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

    let mut filtered = filter_spectrum_for_phosphors(
        &raw_peaks,
        config.fragment_tolerance,
        config.fragment_method_ppm,
    );
    if filtered.is_empty() {
        return None;
    }
    filtered.sort_by(|a, b| a.mz.total_cmp(&b.mz));

    let prec_z_depth = match spectrum.precursor_charge {
        Some(z) if z > 0 => z.min(20),
        _ => 2,
    };
    let prec_z_final = prec_z_depth;

    let use_cache = n_combos <= SMALL_COMBO_CACHE_LIMIT;
    let mut cached_combos: Vec<Vec<usize>> = if use_cache {
        Vec::with_capacity(n_combos as usize)
    } else {
        Vec::new()
    };
    let mut cached_mzs: Vec<Vec<f64>> = if use_cache {
        Vec::with_capacity(n_combos as usize)
    } else {
        Vec::new()
    };

    let mut mz_buf: Vec<f64> = Vec::with_capacity(seq.len().saturating_mul(6));
    let mut bins_buf: Vec<i64> = Vec::with_capacity(32);

    let reduced_peaks = if config.enable_peak_depth_optimization {
        let mut windows = build_depth_windows(
            &filtered,
            config.fragment_tolerance,
            config.fragment_method_ppm,
        );
        for_each_combination(&potential_sites, num_mods, |sites| {
            backbone.fill_phosphors_mz(
                sites,
                prec_z_depth,
                config.add_neutral_losses,
                MOD_LOSS_MATCH_TOL_DA,
                &mut mz_buf,
            );
            feed_depth_windows(&mut windows, &mz_buf, &mut bins_buf);
            if use_cache {
                cached_combos.push(sites.to_vec());
                cached_mzs.push(mz_buf.clone());
            }
        });
        finalize_depth_windows(filtered, &windows)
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

    let keep_raw = collect_isomers && n_combos <= MAX_MATERIALIZED_ISOMERS;
    let mut accum = StreamingScoreAccum::new(potential_sites.clone(), keep_raw, n_combos as usize);

    if use_cache && !cached_mzs.is_empty() && prec_z_final == prec_z_depth {
        for (sites, theo) in cached_combos.iter().zip(cached_mzs.iter()) {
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
            accum.push(sites, safe_big_p, log_p_inv);
        }
    } else {
        for_each_combination(&potential_sites, num_mods, |sites| {
            backbone.fill_phosphors_mz(
                sites,
                prec_z_final,
                config.add_neutral_losses,
                MOD_LOSS_MATCH_TOL_DA,
                &mut mz_buf,
            );
            if mz_buf.is_empty() {
                return;
            }
            let (n_exp, k_match) = count_matched_ions(
                &mz_buf,
                &red_mz,
                config.fragment_tolerance,
                config.fragment_method_ppm,
            );
            let big_p = phosphors_binomial_tail(k_match, n_exp.max(1), p_calc);
            let safe_big_p = if big_p.is_finite() { big_p } else { 1.0 };
            let log_p_inv = -(safe_big_p.max(1e-323)).ln();
            accum.push(sites, safe_big_p, log_p_inv);
        });
    }

    accum.finalize(seq, &base_no_phospho, config.add_decoys)
}

fn restore_terminal_mods(orig: &PeptideSequence, target: &mut PeptideSequence) {
    target.nterm_mods = orig
        .nterm_mods
        .iter()
        .filter(|m| !m.is_target_phospho(true))
        .cloned()
        .collect();
    target.cterm_mods = orig
        .cterm_mods
        .iter()
        .filter(|m| !m.is_target_phospho(true))
        .cloned()
        .collect();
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
        iso.add_residue_mod(
            idx,
            if aa == b'A' && add_decoys {
                Modification::phospho_decoy()
            } else {
                Modification::phospho()
            },
        );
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

/// Run PhosphoRS in parallel, mutating `psms` in place to avoid cloning large `PsmRecord` batches.
pub fn run_phosphors_batch_in_place<'a, F>(
    psms: &mut [PsmRecord],
    lookup_spectrum: F,
    config: &PhosphoRSConfig,
) -> PhosphoRSRunStats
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

    let flags: Vec<(bool, bool, bool)> = psms
        .par_iter_mut()
        .map(|psm| {
            let seq = match PeptideSequence::parse(&psm.peptidoform) {
                Ok(s) => s,
                Err(err) => {
                    log::warn!(
                        target: "phosphors",
                        "failed to parse peptidoform '{}': {err}",
                        psm.peptidoform
                    );
                    return (false, false, true);
                }
            };
            if let Err(err) = seq.validate_modifications() {
                log::warn!(
                    target: "phosphors",
                    "skipping PSM '{}' with unresolved modification: {err}",
                    psm.peptidoform
                );
                return (false, false, true);
            }
            let orig_openms = seq.to_openms_string();

            if !has_localizable_phospho(&seq) {
                psm.score = -1.0;
                psm.score_type = "PhosphoRSScore".to_string();
                psm.higher_score_better = false;
                psm.replace_managed_metas(PHOSPHORS_MANAGED_METAS, empty_metas(orig_openms));
                return (false, false, false);
            }

            let Some(spec) = lookup_spectrum(psm) else {
                return (false, false, true);
            };

            let Some(res) = compute_phosphors_inner(&seq, spec, config, false) else {
                psm.score = -1.0;
                psm.score_type = "PhosphoRSScore".to_string();
                psm.higher_score_better = false;
                psm.replace_managed_metas(PHOSPHORS_MANAGED_METAS, empty_metas(orig_openms));
                return (false, false, false);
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

            psm.peptidoform = new_pf;
            psm.score = res.best_big_p;
            psm.score_type = "PhosphoRSScore".to_string();
            psm.higher_score_better = false;
            psm.replace_managed_metas(PHOSPHORS_MANAGED_METAS, metas);

            (true, relocated, false)
        })
        .collect();

    let mut stats = PhosphoRSRunStats {
        total: psms.len(),
        ..Default::default()
    };
    for (is_phospho, relocated, is_err) in flags {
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
    }
    stats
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
    let mut updated = psms.to_vec();
    let stats = run_phosphors_batch_in_place(&mut updated, lookup_spectrum, config);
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
