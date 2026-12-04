//! Unified decoy-amino-acid (pAla) global FLR estimator across AScore, PhosphoRS, and LucXor
//! [cite:ramsbottom2022_ptm_flr].
//!
//! Computes exact decoy-amino-acid global FLR matching `onsite/decoy_flr.py`:
//!
//! ```text
//! pX_FLR_n = min(1.0, (T_c / X_c) * cum_decoy / (n - cum_decoy))
//! qval_n   = min_{m >= n} pX_FLR_m
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::chemistry::PeptideSequence;
use crate::psm::{parse_py_site_dict, PsmRecord};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LocalizationTool {
    Ascore,
    Phosphors,
    Lucxor,
}

impl LocalizationTool {
    pub fn as_str(&self) -> &'static str {
        match self {
            LocalizationTool::Ascore => "ascore",
            LocalizationTool::Phosphors => "phosphors",
            LocalizationTool::Lucxor => "lucxor",
        }
    }

    pub fn score_meta_key(&self) -> &'static str {
        match self {
            LocalizationTool::Ascore => "AScore_site_scores",
            LocalizationTool::Phosphors => "PhosphoRS_site_delta",
            LocalizationTool::Lucxor => "Luciphor_site_scores",
        }
    }
}

#[derive(Debug, Clone)]
pub struct FlrCurve {
    pub ranks: Vec<usize>,
    pub cum_target: Vec<usize>,
    pub cum_decoy: Vec<usize>,
    pub flr_raw: Vec<f64>,
    pub qval: Vec<f64>,
}

/// Pure decoy-AA FLR curve calculation from sites sorted best-first.
pub fn flr_curve(is_decoy_by_rank: &[bool], t_c: usize, x_c: usize) -> FlrCurve {
    let n = is_decoy_by_rank.len();
    if n == 0 {
        return FlrCurve {
            ranks: Vec::new(),
            cum_target: Vec::new(),
            cum_decoy: Vec::new(),
            flr_raw: Vec::new(),
            qval: Vec::new(),
        };
    }

    let ratio = if x_c > 0 {
        (t_c as f64) / (x_c as f64)
    } else {
        0.0
    };

    let mut ranks = Vec::with_capacity(n);
    let mut cum_target = Vec::with_capacity(n);
    let mut cum_decoy = Vec::with_capacity(n);
    let mut flr_raw = Vec::with_capacity(n);

    let mut dec = 0usize;
    for (idx, &is_d) in is_decoy_by_rank.iter().enumerate() {
        let rank = idx + 1;
        if is_d {
            dec += 1;
        }
        let tgt = rank - dec;
        let raw = if dec == 0 {
            0.0
        } else if tgt == 0 || x_c == 0 {
            1.0
        } else {
            (ratio * (dec as f64) / (tgt as f64)).min(1.0)
        };
        ranks.push(rank);
        cum_target.push(tgt);
        cum_decoy.push(dec);
        flr_raw.push(raw);
    }

    let mut qval = vec![0.0; n];
    let mut running_min = f64::INFINITY;
    for i in (0..n).rev() {
        if flr_raw[i] < running_min {
            running_min = flr_raw[i];
        }
        qval[i] = running_min;
    }

    FlrCurve {
        ranks,
        cum_target,
        cum_decoy,
        flr_raw,
        qval,
    }
}

/// Deepest rank whose monotonized FLR <= `threshold`.
/// Returns `(total_sites, target_sites, decoy_sites)`.
pub fn sites_at_flr(curve: &FlrCurve, threshold: f64) -> (usize, usize, usize) {
    let mut last_ok: Option<usize> = None;
    for (i, &q) in curve.qval.iter().enumerate() {
        if q <= threshold {
            last_ok = Some(i);
        }
    }
    match last_ok {
        Some(i) => (curve.ranks[i], curve.cum_target[i], curve.cum_decoy[i]),
        None => (0, 0, 0),
    }
}

#[derive(Debug, Clone)]
pub struct SiteObs {
    pub score: f64,
    pub is_decoy: bool,
    pub psm_count: usize,
}

#[derive(Debug, Clone)]
pub struct ToolFlrResult {
    pub tool: LocalizationTool,
    pub n_psms_in: usize,
    pub n_after_ident_filter: usize,
    pub n_in_intersection: usize,
    pub n_analyzed_psms: usize,
    pub site_records: Vec<SiteObs>,
    pub curve: FlrCurve,
    pub t_c: usize,
    pub x_c: usize,
}

#[derive(Debug, Clone)]
struct ExtractedPsm {
    run_id: String,
    ref_file: String,
    pid_idx: i32,
    spectrum_ref: String,
    unmod_seq: String,
    /// `(1-based pos, residue_byte, mod_name)`
    sites: Vec<(usize, u8, String)>,
    site_scores: HashMap<usize, f64>,
    is_ident_decoy: bool,
    q_value: Option<f64>,
}

type BasePsmKey = (i32, String, String);
type AcqIdentity = (String, String);

fn normalize_run_id(run_id: &str) -> String {
    let trimmed = run_id.trim();
    if trimmed.is_empty() || trimmed == "run1" || trimmed == "SP_0" {
        String::new()
    } else {
        trimmed.to_string()
    }
}

fn normalize_ref_file(ref_file: &str) -> String {
    let trimmed = ref_file.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lc = trimmed.to_ascii_lowercase();
    if lc.ends_with(".idxml")
        || lc.ends_with(".mzid")
        || lc.ends_with(".mzidentml")
        || lc.ends_with(".idparquet")
    {
        return String::new();
    }
    trimmed.to_string()
}

impl ExtractedPsm {
    fn base_key(&self) -> BasePsmKey {
        (
            self.pid_idx,
            self.spectrum_ref.clone(),
            self.unmod_seq.clone(),
        )
    }

    fn acq_identity(&self) -> AcqIdentity {
        (
            normalize_run_id(&self.run_id),
            normalize_ref_file(&self.ref_file),
        )
    }
}

fn refine_acq(acc: &AcqIdentity, cand: &AcqIdentity) -> Option<AcqIdentity> {
    let run = if acc.0.is_empty() {
        cand.0.clone()
    } else if cand.0.is_empty() || acc.0 == cand.0 {
        acc.0.clone()
    } else {
        return None;
    };
    let file = if acc.1.is_empty() {
        cand.1.clone()
    } else if cand.1.is_empty() || acc.1 == cand.1 {
        acc.1.clone()
    } else {
        return None;
    };
    Some((run, file))
}

fn resolve_bucket_matches(ids_per_tool: &[Vec<AcqIdentity>]) -> Vec<HashSet<AcqIdentity>> {
    let n_tools = ids_per_tool.len();
    let mut allowed: Vec<HashSet<AcqIdentity>> = vec![HashSet::new(); n_tools];
    if n_tools == 0 || ids_per_tool.iter().any(|v| v.is_empty()) {
        return allowed;
    }
    if n_tools == 1 {
        allowed[0].extend(ids_per_tool[0].iter().cloned());
        return allowed;
    }

    let mut tuples: Vec<(Vec<usize>, AcqIdentity)> = ids_per_tool[0]
        .iter()
        .enumerate()
        .map(|(idx, id)| (vec![idx], id.clone()))
        .collect();
    for tool_ids in &ids_per_tool[1..] {
        let mut next = Vec::new();
        for (chosen, merged) in &tuples {
            for (idx, cand) in tool_ids.iter().enumerate() {
                if let Some(refined) = refine_acq(merged, cand) {
                    let mut path = chosen.clone();
                    path.push(idx);
                    next.push((path, refined));
                }
            }
        }
        tuples = next;
        if tuples.is_empty() {
            return allowed;
        }
    }

    let mut counts: Vec<Vec<usize>> = ids_per_tool.iter().map(|v| vec![0usize; v.len()]).collect();
    for (path, _) in &tuples {
        for (t, &idx) in path.iter().enumerate() {
            counts[t][idx] += 1;
        }
    }

    for (path, _) in &tuples {
        if path.iter().enumerate().all(|(t, &idx)| counts[t][idx] == 1) {
            for (t, &idx) in path.iter().enumerate() {
                allowed[t].insert(ids_per_tool[t][idx].clone());
            }
        }
    }
    allowed
}

fn candidate_counts(unmod: &str) -> (usize, usize) {
    let mut t = 0usize;
    let mut x = 0usize;
    for b in unmod.bytes() {
        match b.to_ascii_uppercase() {
            b'S' | b'T' | b'Y' => t += 1,
            b'A' => x += 1,
            _ => {}
        }
    }
    (t, x)
}

fn extract_tool_psms(psms: &[PsmRecord], tool: LocalizationTool) -> Vec<ExtractedPsm> {
    let score_key = tool.score_meta_key();
    let mut out = Vec::new();
    for p in psms {
        if p.hit_index != 0 {
            continue;
        }
        let Ok(seq) = PeptideSequence::parse(&p.peptidoform) else {
            continue;
        };
        let unmod = seq.unmodified_string();
        let mut sites = Vec::new();
        for (idx, mods) in seq.residue_mods.iter().enumerate() {
            for m in mods {
                if m.is_phospho_decoy() {
                    sites.push((idx + 1, seq.residues[idx], "PhosphoDecoy".to_string()));
                } else if m.is_phospho() {
                    sites.push((idx + 1, seq.residues[idx], "Phospho".to_string()));
                }
            }
        }
        let site_scores = p
            .get_meta(score_key)
            .and_then(parse_py_site_dict)
            .unwrap_or_default();
        let q_value = p
            .get_meta("percolator_q_value")
            .and_then(|v| v.parse::<f64>().ok());

        out.push(ExtractedPsm {
            run_id: p.run_identifier.clone(),
            ref_file: p.reference_file_name.clone(),
            pid_idx: p.peptide_identification_index,
            spectrum_ref: p.spectrum_reference.clone(),
            unmod_seq: unmod,
            sites,
            site_scores,
            is_ident_decoy: p.is_decoy,
            q_value,
        });
    }
    out
}

/// Compute unified decoy-AA global FLR across any non-empty subset of tools on their shared PSM set.
pub fn compute_decoy_flr(
    tool_psms: &[(LocalizationTool, &[PsmRecord])],
    q_threshold: Option<f64>,
    collapse: bool,
) -> BTreeMap<LocalizationTool, ToolFlrResult> {
    let extracted: Vec<(LocalizationTool, Vec<ExtractedPsm>)> = tool_psms
        .iter()
        .map(|&(tool, recs)| (tool, extract_tool_psms(recs, tool)))
        .collect();

    let passes_ident = |r: &ExtractedPsm| -> bool {
        !r.is_ident_decoy
            && match (q_threshold, r.q_value) {
                (Some(qt), Some(q)) => q < qt,
                _ => true,
            }
    };

    let n_tools = extracted.len();
    let mut bucket_sets: Vec<HashMap<BasePsmKey, Vec<AcqIdentity>>> = Vec::with_capacity(n_tools);
    for (_, recs) in &extracted {
        let mut by_base: HashMap<BasePsmKey, Vec<AcqIdentity>> = HashMap::new();
        for r in recs.iter().filter(|r| passes_ident(r)) {
            let acq = r.acq_identity();
            let entry = by_base.entry(r.base_key()).or_default();
            if !entry.contains(&acq) {
                entry.push(acq);
            }
        }
        bucket_sets.push(by_base);
    }

    let mut allowed_per_tool: Vec<HashMap<BasePsmKey, HashSet<AcqIdentity>>> =
        vec![HashMap::new(); n_tools];
    if let Some(first_map) = bucket_sets.first() {
        for base in first_map.keys() {
            if !bucket_sets[1..].iter().all(|m| m.contains_key(base)) {
                continue;
            }
            let ids_per_tool: Vec<Vec<AcqIdentity>> = bucket_sets
                .iter()
                .map(|m| m.get(base).cloned().unwrap_or_default())
                .collect();
            let resolved = resolve_bucket_matches(&ids_per_tool);
            for (t, allowed) in resolved.into_iter().enumerate() {
                if !allowed.is_empty() {
                    allowed_per_tool[t].insert(base.clone(), allowed);
                }
            }
        }
    }

    let mut results = BTreeMap::new();
    for (tool_idx, (tool, recs)) in extracted.into_iter().enumerate() {
        let n_psms_in = recs.len();
        let after_ident: Vec<&ExtractedPsm> = recs.iter().filter(|r| passes_ident(r)).collect();
        let n_after_ident = after_ident.len();

        let allowed = &allowed_per_tool[tool_idx];
        let in_isect: Vec<&ExtractedPsm> = after_ident
            .into_iter()
            .filter(|r| {
                allowed
                    .get(&r.base_key())
                    .is_some_and(|ids| ids.contains(&r.acq_identity()))
            })
            .collect();
        let n_in_intersection = in_isect.len();

        let mut raw_sites: Vec<(&str, usize, f64, bool)> = Vec::new();
        let mut t_c = 0usize;
        let mut x_c = 0usize;
        let mut n_analyzed = 0usize;

        for r in in_isect {
            let n_rep = r.sites.len();
            let (t_cand, x_cand) = candidate_counts(&r.unmod_seq);
            if n_rep == 0 || (t_cand + x_cand) <= n_rep {
                continue;
            }
            let mut contributed = false;
            for &(pos, residue, ref mod_name) in &r.sites {
                if let Some(&score) = r.site_scores.get(&pos) {
                    if !score.is_finite() {
                        continue;
                    }
                    let is_dec = mod_name == "PhosphoDecoy" || residue.eq_ignore_ascii_case(&b'A');
                    raw_sites.push((&r.unmod_seq, pos, score, is_dec));
                    contributed = true;
                }
            }
            if contributed {
                t_c += t_cand;
                x_c += x_cand;
                n_analyzed += 1;
            }
        }

        let mut site_records: Vec<SiteObs> = if collapse {
            let mut order: Vec<(&str, usize)> = Vec::new();
            let mut agg: HashMap<(&str, usize), (f64, bool, usize)> = HashMap::new();
            for (seq, pos, score, is_dec) in raw_sites {
                let key = (seq, pos);
                if let Some(e) = agg.get_mut(&key) {
                    if score > e.0 {
                        e.0 = score;
                    }
                    e.2 += 1;
                } else {
                    order.push(key);
                    agg.insert(key, (score, is_dec, 1));
                }
            }
            order
                .into_iter()
                .map(|k| {
                    let (score, is_decoy, psm_count) = agg[&k];
                    SiteObs {
                        score,
                        is_decoy,
                        psm_count,
                    }
                })
                .collect()
        } else {
            raw_sites
                .into_iter()
                .map(|(_, _, score, is_decoy)| SiteObs {
                    score,
                    is_decoy,
                    psm_count: 1,
                })
                .collect()
        };

        site_records.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.psm_count.cmp(&a.psm_count))
        });

        let flags: Vec<bool> = site_records.iter().map(|s| s.is_decoy).collect();
        let curve = flr_curve(&flags, t_c, x_c);

        results.insert(
            tool,
            ToolFlrResult {
                tool,
                n_psms_in,
                n_after_ident_filter: n_after_ident,
                n_in_intersection,
                n_analyzed_psms: n_analyzed,
                site_records,
                curve,
                t_c,
                x_c,
            },
        );
    }

    results
}

/// Format an FLR curve as CSV matching `onsite/decoy_flr.py::_write_curve_csv`.
pub fn format_curve_csv(res: &ToolFlrResult) -> String {
    let mut out = String::from("rank,score,cum_target,cum_decoy,flr_raw,qval\n");
    let n = res.curve.ranks.len().min(res.site_records.len());
    for i in 0..n {
        out.push_str(&format!(
            "{},{:.6},{},{},{:.6},{:.6}\n",
            res.curve.ranks[i],
            res.site_records[i].score,
            res.curve.cum_target[i],
            res.curve.cum_decoy[i],
            res.curve.flr_raw[i],
            res.curve.qval[i],
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flr_curve_monotone_and_scaling() {
        // 4 targets, 1 decoy, 5 targets -> ratio T_c/X_c = 2.0
        let flags = [
            false, false, false, false, true, false, false, false, false, false,
        ];
        let c = flr_curve(&flags, 20, 10);
        // At rank 5: cum_decoy=1, cum_target=4 -> flr_raw = 2.0 * 1 / 4 = 0.5
        assert!((c.flr_raw[4] - 0.5).abs() < 1e-12);
        // At rank 10: cum_decoy=1, cum_target=9 -> flr_raw = 2.0 * 1 / 9 = 0.2222...
        assert!((c.flr_raw[9] - 2.0 / 9.0).abs() < 1e-12);
        // Monotonized qval at rank 5 should drop to 2/9
        assert!((c.qval[4] - 2.0 / 9.0).abs() < 1e-12);
        // Monotonic non-decreasing check
        for w in c.qval.windows(2) {
            assert!(w[0] <= w[1] + 1e-15);
        }
        assert_eq!(sites_at_flr(&c, 0.05), (4, 4, 0));
        assert_eq!(sites_at_flr(&c, 0.25), (10, 9, 1));
    }
}
