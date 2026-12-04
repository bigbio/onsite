//! Merge results from AScore, PhosphoRS, and LucXor into a combined `onsite all` output.
//!
//! Matches `onsite/onsitec.py::merge_algorithm_results` without writing intermediate files,
//! while avoiding cross-run / chimeric spectrum collisions and preserving exact `MetaValue` types.

use std::collections::{HashMap, HashSet};

use crate::psm::{MetaValue, PsmRecord};

#[derive(Debug, Clone, Default)]
pub struct MergeStats {
    pub merged: usize,
    pub ascore_dropped: usize,
    pub phosphors_dropped: usize,
    pub lucxor_dropped: usize,
    pub seq_mismatch: usize,
    pub relocated: usize,
}

#[derive(Debug, Clone, Hash, PartialEq, Eq)]
enum PsmJoinKey {
    /// Full composite key when `spectrum_reference` is present, preventing cross-run and
    /// chimeric collisions across multi-run datasets.
    Composite {
        run_id: String,
        ref_file: String,
        spec_ref: String,
        pid_idx: i32,
        hit_idx: i32,
    },
    /// Fallback when `spectrum_reference` is empty (e.g., synthetic or minimal XML files).
    ByPosition {
        run_id: String,
        pid_idx: i32,
        hit_idx: i32,
        row_idx: usize,
    },
}

fn make_join_key(p: &PsmRecord, pos: usize) -> PsmJoinKey {
    let spec_ref = p.spectrum_reference.trim();
    if !spec_ref.is_empty() {
        PsmJoinKey::Composite {
            run_id: p.run_identifier.clone(),
            ref_file: p.reference_file_name.clone(),
            spec_ref: spec_ref.to_string(),
            pid_idx: p.peptide_identification_index,
            hit_idx: p.hit_index,
        }
    } else {
        PsmJoinKey::ByPosition {
            run_id: p.run_identifier.clone(),
            pid_idx: p.peptide_identification_index,
            hit_idx: p.hit_index,
            row_idx: if p.row_index > 0 { p.row_index } else { pos },
        }
    }
}

/// Merge AScore, PhosphoRS, and LucXor PSM slices using LucXor as the primary localization
/// while attaching all three tools' scores and localized sequences.
pub fn merge_algorithm_results(
    original_psms: &[PsmRecord],
    ascore_psms: &[PsmRecord],
    phosphors_psms: &[PsmRecord],
    lucxor_psms: &[PsmRecord],
) -> (Vec<PsmRecord>, MergeStats) {
    let build_index = |slice: &[PsmRecord]| -> HashMap<PsmJoinKey, usize> {
        let mut m = HashMap::with_capacity(slice.len());
        for (i, p) in slice.iter().enumerate() {
            m.entry(make_join_key(p, i)).or_insert(i);
        }
        m
    };

    let build_loose_index = |slice: &[PsmRecord]| -> HashMap<(String, i32), Option<usize>> {
        let mut m: HashMap<(String, i32), Option<usize>> = HashMap::with_capacity(slice.len());
        for (i, p) in slice.iter().enumerate() {
            let sr = p.spectrum_reference.trim();
            if sr.is_empty() {
                continue;
            }
            let k = (sr.to_string(), p.hit_index);
            m.entry(k)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(i));
        }
        m
    };

    let a_map = build_index(ascore_psms);
    let p_map = build_index(phosphors_psms);
    let a_loose = build_loose_index(ascore_psms);
    let p_loose = build_loose_index(phosphors_psms);
    let orig_map = build_index(original_psms);

    let mut stats = MergeStats::default();
    let mut common_hit0 = 0usize;
    let a_hit0 = ascore_psms.iter().filter(|p| p.hit_index == 0).count();
    let p_hit0 = phosphors_psms.iter().filter(|p| p.hit_index == 0).count();
    let l_hit0 = lucxor_psms.iter().filter(|p| p.hit_index == 0).count();

    let mut out = Vec::with_capacity(lucxor_psms.len());

    for (pos, l_rec) in lucxor_psms.iter().enumerate() {
        let key = make_join_key(l_rec, pos);
        let loose_key = (l_rec.spectrum_reference.trim().to_string(), l_rec.hit_index);

        let loose_compatible = |cand: &PsmRecord| -> bool {
            let run_ok = l_rec.run_identifier.is_empty()
                || cand.run_identifier.is_empty()
                || l_rec.run_identifier == cand.run_identifier;
            let file_ok = l_rec.reference_file_name.is_empty()
                || cand.reference_file_name.is_empty()
                || l_rec.reference_file_name == cand.reference_file_name;
            let pid_ok = l_rec.peptide_identification_index == cand.peptide_identification_index;
            run_ok && file_ok && pid_ok
        };

        let a_opt = a_map
            .get(&key)
            .copied()
            .map(|i| &ascore_psms[i])
            .or_else(|| {
                a_loose
                    .get(&loose_key)
                    .copied()
                    .flatten()
                    .map(|i| &ascore_psms[i])
                    .filter(|c| loose_compatible(c))
            });
        let p_opt = p_map
            .get(&key)
            .copied()
            .map(|i| &phosphors_psms[i])
            .or_else(|| {
                p_loose
                    .get(&loose_key)
                    .copied()
                    .flatten()
                    .map(|i| &phosphors_psms[i])
                    .filter(|c| loose_compatible(c))
            });

        let mut merged = l_rec.clone();
        merged.score_type = "onsite_combined_score".to_string();
        merged.higher_score_better = true;

        match (a_opt, p_opt) {
            (Some(a_rec), Some(p_rec)) => {
                if l_rec.hit_index == 0 {
                    common_hit0 += 1;
                }
                if l_rec.sequence.is_empty()
                    || a_rec.sequence != l_rec.sequence
                    || p_rec.sequence != l_rec.sequence
                {
                    stats.seq_mismatch += 1;
                    merged.score = -1.0;
                    out.push(merged);
                    continue;
                }

                let mut metas: Vec<MetaValue> = Vec::with_capacity(24);
                let mut seen: HashSet<String> = HashSet::with_capacity(24);
                let mut push_unique = |mv: MetaValue| {
                    if seen.insert(mv.name.clone()) {
                        metas.push(mv);
                    }
                };

                for k in [
                    "target_decoy",
                    "q-value",
                    "percolator_q_value",
                    "Posterior Error Probability_score",
                ] {
                    if let Some(mv) = l_rec.psm_metavalues.iter().rev().find(|m| m.name == k) {
                        push_unique(mv.clone());
                    }
                }

                push_unique(MetaValue::string("AScore_sequence", &a_rec.peptidoform));
                let ascore_best = if a_rec.score_type == "PhosphoScore" {
                    a_rec.score
                } else {
                    -1.0
                };
                push_unique(MetaValue::double("AScore_best_score", ascore_best));
                for mv in &a_rec.psm_metavalues {
                    if mv.name.starts_with("AScore_")
                        && mv.name != "AScore_sequence"
                        && mv.name != "AScore_best_score"
                    {
                        push_unique(mv.clone());
                    }
                }

                push_unique(MetaValue::string("PhosphoRS_sequence", &p_rec.peptidoform));
                let phosphors_score = if p_rec.score_type == "PhosphoRSScore" {
                    p_rec.score
                } else {
                    -1.0
                };
                push_unique(MetaValue::double("PhosphoRS_score", phosphors_score));
                for k in [
                    "PhosphoRS_pep_score",
                    "PhosphoRS_site_probs",
                    "PhosphoRS_site_delta",
                ] {
                    if let Some(mv) = p_rec.psm_metavalues.iter().rev().find(|m| m.name == k) {
                        push_unique(mv.clone());
                    }
                }

                push_unique(MetaValue::string("Luciphor_sequence", &l_rec.peptidoform));
                let luciphor_delta = if l_rec.score_type == "Luciphor_delta_score" {
                    l_rec.score
                } else {
                    0.0
                };
                push_unique(MetaValue::double("Luciphor_delta_score", luciphor_delta));
                for k in [
                    "Luciphor_pep_score",
                    "Luciphor_global_flr",
                    "Luciphor_local_flr",
                    "Luciphor_site_scores",
                    "search_engine_sequence",
                ] {
                    if let Some(mv) = l_rec.psm_metavalues.iter().rev().find(|m| m.name == k) {
                        push_unique(mv.clone());
                    }
                }

                merged.psm_metavalues = metas;
                if !merged.score.is_finite() {
                    merged.score = -1.0;
                }
                stats.merged += 1;

                let orig_pf = orig_map
                    .get(&key)
                    .map(|&i| original_psms[i].peptidoform.as_str())
                    .or_else(|| original_psms.get(pos).map(|p| p.peptidoform.as_str()));
                if let Some(orig) = orig_pf {
                    if !orig.is_empty() && orig != merged.peptidoform {
                        stats.relocated += 1;
                    }
                }
            }
            _ => {
                merged.score = -1.0;
            }
        }

        out.push(merged);
    }

    stats.ascore_dropped = a_hit0.saturating_sub(common_hit0);
    stats.phosphors_dropped = p_hit0.saturating_sub(common_hit0);
    stats.lucxor_dropped = l_hit0.saturating_sub(common_hit0);

    (out, stats)
}
