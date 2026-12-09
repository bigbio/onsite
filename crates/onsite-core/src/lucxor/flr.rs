//! KDE + minorization Global & Local FLR calculator for LucXor (matches `onsite/lucxor/flr.py`).

use std::collections::HashMap;

use rayon::prelude::*;

use crate::lucxor::config::TINY_NUM;
use crate::lucxor::models::{linspace, mean};

const NMARKS: usize = 10_001;
const NORMAL_CONSTANT: f64 = 0.3989422804014327;

#[derive(Debug, Clone)]
pub struct FlrCalculator {
    pub min_delta_score: f64,
    pub real_scores: Vec<f64>,
    pub decoy_scores: Vec<f64>,
    pub max_delta_score: f64,
    pub mapping: Vec<(f64, f64, f64)>,
    wrong_placements: u64,
    decoy_placements: u64,
}

impl FlrCalculator {
    pub fn new(min_delta_score: f64) -> Self {
        Self {
            min_delta_score,
            real_scores: Vec::new(),
            decoy_scores: Vec::new(),
            max_delta_score: 0.0,
            mapping: Vec::new(),
            wrong_placements: 0,
            decoy_placements: 0,
        }
    }

    /// Adds the placements of one PSM to the counts that scale the decoy-to-real ratio: the
    /// real placements other than the correct one, and the decoy placements scored against
    /// them.
    pub fn add_placements(&mut self, wrong: u64, decoy: u64) {
        self.wrong_placements += wrong;
        self.decoy_placements += decoy;
    }

    /// Wrong real placements per decoy placement over the PSMs given to `add_placements`; 1
    /// when there are none of either.
    fn placement_ratio(&self) -> f64 {
        if self.decoy_placements == 0 || self.wrong_placements == 0 {
            1.0
        } else {
            self.wrong_placements as f64 / self.decoy_placements as f64
        }
    }

    /// Adds the PSMs and placement counts of `other` to this calculator, to fit one FLR over
    /// several runs.
    pub fn absorb(&mut self, other: &FlrCalculator) {
        self.real_scores.extend_from_slice(&other.real_scores);
        self.decoy_scores.extend_from_slice(&other.decoy_scores);
        self.max_delta_score = self.max_delta_score.max(other.max_delta_score);
        self.wrong_placements += other.wrong_placements;
        self.decoy_placements += other.decoy_placements;
    }

    pub fn add_psm(&mut self, delta_score: f64, is_decoy: bool) {
        if !delta_score.is_finite() {
            return;
        }
        if delta_score > self.max_delta_score {
            self.max_delta_score = delta_score;
        }
        if is_decoy {
            self.decoy_scores.push(delta_score);
        } else {
            self.real_scores.push(delta_score);
        }
    }

    pub fn fit(&mut self) {
        self.mapping.clear();
        let n_real = self.real_scores.len();
        let n_decoy = self.decoy_scores.len();
        if n_real < 2
            || n_decoy < 2
            || !self.max_delta_score.is_finite()
            || self.max_delta_score <= 0.0
        {
            return;
        }

        let mut pos = self.real_scores.clone();
        let mut neg = self.decoy_scores.clone();
        pos.sort_by(|a, b| a.total_cmp(b));
        neg.sort_by(|a, b| a.total_cmp(b));

        let max_ds = self.max_delta_score * 1.001;
        let tick_marks = linspace(0.0, max_ds, NMARKS);

        let mu_pos = mean(&pos);
        let mu_neg = mean(&neg);
        let var_pos = sample_var_zero(&pos, mu_pos);
        let var_neg = sample_var_zero(&neg, mu_neg);

        let bw_real = 1.06 * (var_pos.sqrt() / (n_real as f64).powf(0.2));
        let bw_decoy = 1.06 * (var_neg.sqrt() / (n_decoy as f64).powf(0.2));

        let f0 = eval_kde(&tick_marks, &neg, bw_decoy);
        let f1 = eval_kde(&tick_marks, &pos, bw_real);

        let cum_auc_f0 = compute_cumulative_auc_from_end(&tick_marks, &f0);
        let cum_auc_f1 = compute_cumulative_auc_from_end(&tick_marks, &f1);

        let ratio = (n_decoy as f64) / (n_real as f64) * self.placement_ratio();
        let mut global_fdr = Vec::with_capacity(n_real);
        let mut local_fdr = Vec::with_capacity(n_real);

        for &ds in &pos {
            let x = ds.max(0.1);
            let g0 = global_auc(&tick_marks, &f0, &cum_auc_f0, x);
            let g1 = global_auc(&tick_marks, &f1, &cum_auc_f1, x);
            let l0 = interp_density(&tick_marks, &f0, x);
            let l1 = interp_density(&tick_marks, &f1, x);

            let gf = ratio * (g0 / g1);
            let lf = ratio * (l0 / l1);
            global_fdr.push(if gf.is_finite() { gf } else { 1e10 });
            local_fdr.push(if lf.is_finite() { lf } else { 1e10 });
        }

        perform_minorization(&pos, &mut global_fdr, max_ds);
        perform_minorization(&pos, &mut local_fdr, max_ds);

        let mut map: HashMap<u64, (f64, f64, f64)> = HashMap::with_capacity(n_real);
        for i in 0..n_real {
            map.insert(
                pos[i].to_bits(),
                (pos[i], global_fdr[i].min(1.0), local_fdr[i].min(1.0)),
            );
        }
        let mut entries: Vec<(f64, f64, f64)> = map.into_values().collect();
        entries.sort_by(|a, b| a.0.total_cmp(&b.0));
        self.mapping = entries;
    }

    pub fn find_closest_flr(&self, delta_score: f64) -> (f64, f64) {
        if self.mapping.is_empty()
            || !delta_score.is_finite()
            || delta_score <= self.min_delta_score
        {
            return (1.0, 1.0);
        }
        let idx = self.mapping.partition_point(|&(ds, _, _)| ds < delta_score);
        let chosen = if idx == 0 {
            0
        } else if idx >= self.mapping.len() {
            self.mapping.len() - 1
        } else {
            let dl = (delta_score - self.mapping[idx - 1].0).abs();
            let dr = (delta_score - self.mapping[idx].0).abs();
            if dl <= dr {
                idx - 1
            } else {
                idx
            }
        };
        (self.mapping[chosen].1, self.mapping[chosen].2)
    }
}

fn sample_var_zero(xs: &[f64], mu: f64) -> f64 {
    if xs.len() <= 1 {
        0.0
    } else {
        let ss: f64 = xs.iter().map(|&x| (x - mu) * (x - mu)).sum();
        ss / ((xs.len() - 1) as f64)
    }
}

fn eval_kde(tick_marks: &[f64], data: &[f64], bw: f64) -> Vec<f64> {
    if data.is_empty() || bw <= 0.0 || !bw.is_finite() {
        return vec![TINY_NUM; tick_marks.len()];
    }
    let inv_bw = 1.0 / bw;
    let inv_norm = 1.0 / ((data.len() as f64) * bw);

    tick_marks
        .par_iter()
        .map(|&t| {
            let mut sum = 0.0f64;
            for &d in data {
                let diff = (t - d) * inv_bw;
                sum += NORMAL_CONSTANT * (-0.5 * diff * diff).exp();
            }
            (sum * inv_norm).max(TINY_NUM)
        })
        .collect()
}

fn compute_cumulative_auc_from_end(ticks: &[f64], f: &[f64]) -> Vec<f64> {
    let n = ticks.len();
    let mut cum = vec![0.0; n];
    if n < 2 {
        return cum;
    }
    let mut acc = 0.0;
    for i in (0..n - 1).rev() {
        let dx = ticks[i + 1] - ticks[i];
        acc += dx * 0.5 * (f[i] + f[i + 1]);
        cum[i] = acc;
    }
    cum
}

fn interp_density(ticks: &[f64], f: &[f64], x: f64) -> f64 {
    if x <= ticks[0] {
        return f[0];
    }
    if x >= ticks[ticks.len() - 1] {
        return f[f.len() - 1];
    }
    let idx = ticks
        .partition_point(|&t| t <= x)
        .saturating_sub(1)
        .min(ticks.len() - 2);
    let a = ticks[idx];
    let b = ticks[idx + 1];
    if b <= a {
        return f[idx];
    }
    let t = (x - a) / (b - a);
    f[idx] * (1.0 - t) + f[idx + 1] * t
}

fn global_auc(ticks: &[f64], f: &[f64], cum_auc: &[f64], x: f64) -> f64 {
    if x <= ticks[0] {
        return cum_auc[0];
    }
    if x >= ticks[ticks.len() - 1] {
        return 0.0;
    }
    let idx = ticks
        .partition_point(|&t| t <= x)
        .saturating_sub(1)
        .min(ticks.len() - 2);
    let a = ticks[idx];
    let b = ticks[idx + 1];
    if b <= a {
        return cum_auc[idx];
    }
    let t = (x - a) / (b - a);
    let fx = f[idx] * (1.0 - t) + f[idx + 1] * t;
    let partial = (b - x) * 0.5 * (fx + f[idx + 1]);
    partial + cum_auc[idx + 1]
}

fn perform_minorization(x: &[f64], fdr: &mut [f64], max_delta_score: f64) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut f = fdr.to_vec();
    let mut is_minor_point = vec![false; n];

    let mut min_idx = 0usize;
    let mut min_val = f[0];
    for (i, &val) in f.iter().enumerate().skip(1) {
        if val < min_val {
            min_val = val;
            min_idx = i;
        }
    }

    let denom_min = max_delta_score * 1.1 - x[min_idx];
    if denom_min.abs() > 1e-15 {
        let slope = (0.0 - min_val) / denom_min;
        for i in min_idx..n {
            f[i] = min_val + slope * (x[i] - x[min_idx]);
        }
    }

    let mut max_idx = 0usize;
    let mut max_val = f[0];
    let half_max = x[n - 1] / 2.0;
    let mut i = 1usize;
    while i < n && x[i] < half_max {
        if f[i] >= max_val {
            max_val = f[i];
            max_idx = i;
        }
        i += 1;
    }

    let denom_max = x[max_idx] - x[n - 1];
    if denom_max.abs() > 1e-15 {
        let slope = max_val / denom_max;
        for j in (0..max_idx).rev() {
            f[j] = max_val - slope * (x[max_idx] - x[j]);
        }
    }

    is_minor_point[..max_idx].fill(true);

    let mut cur_start = max_idx;
    let mut cur_end = max_idx + 1;
    while cur_start < n - 1 && cur_end < n {
        let denom = x[cur_end] - x[cur_start];
        if denom != 0.0 {
            let slope = (f[cur_end] - f[cur_start]) / denom;
            for k in (cur_start + 1)..cur_end {
                let f_expect = f[cur_start] + slope * (x[k] - x[cur_start]);
                if f[k] > f_expect {
                    f[k] = f_expect;
                }
            }
        }
        cur_start = cur_end;
        cur_end = cur_start + 1;
        if cur_end >= n {
            cur_end = n - 1;
        }
        while cur_end < n && !is_minor_point[cur_end] {
            cur_end += 1;
        }
    }

    let mut x_to_idx: HashMap<u64, usize> = HashMap::with_capacity(n);
    for j in (0..n).rev() {
        x_to_idx.insert(x[j].to_bits(), j);
    }
    for i in 0..n {
        if let Some(&j) = x_to_idx.get(&x[i].to_bits()) {
            fdr[i] = f[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::FlrCalculator;

    fn calculator() -> FlrCalculator {
        let mut c = FlrCalculator::new(0.1);
        for i in 0..400 {
            let x = i as f64;
            c.add_psm(0.5 + (x * 0.37) % 20.0, false);
            if i % 5 == 0 {
                c.add_psm(0.3 + (x * 0.53) % 8.0, true);
            }
        }
        c
    }

    #[test]
    fn equal_wrong_and_decoy_placements_leave_the_fit_unchanged() {
        let mut plain = calculator();
        plain.fit();
        let mut counted = calculator();
        counted.add_placements(30, 30);
        counted.fit();
        assert!(!plain.mapping.is_empty());
        assert_eq!(plain.mapping, counted.mapping);
    }

    #[test]
    fn more_wrong_than_decoy_placements_raise_the_fdr() {
        let mut plain = calculator();
        plain.fit();
        let mut scaled = calculator();
        scaled.add_placements(60, 30);
        scaled.fit();
        assert_eq!(plain.mapping.len(), scaled.mapping.len());
        let mut raised = 0;
        for (p, s) in plain.mapping.iter().zip(scaled.mapping.iter()) {
            assert_eq!(p.0, s.0);
            assert!(s.1 >= p.1 && s.2 >= p.2, "delta {}", p.0);
            assert!(s.1 <= 1.0 && s.2 <= 1.0);
            if s.1 > p.1 || s.2 > p.2 {
                raised += 1;
            }
        }
        assert!(raised > 0);
    }

    #[test]
    fn absorbing_runs_fits_the_union_of_their_psms() {
        let mut whole = calculator();
        whole.add_placements(40, 20);
        let mut a = FlrCalculator::new(0.1);
        let mut b = FlrCalculator::new(0.1);
        for (i, &s) in whole.real_scores.iter().enumerate() {
            let half = if i % 2 == 0 { &mut a } else { &mut b };
            half.add_psm(s, false);
        }
        for (i, &s) in whole.decoy_scores.iter().enumerate() {
            let half = if i % 2 == 0 { &mut a } else { &mut b };
            half.add_psm(s, true);
        }
        a.add_placements(25, 12);
        b.add_placements(15, 8);
        let mut pooled = FlrCalculator::new(0.1);
        pooled.absorb(&a);
        pooled.absorb(&b);
        assert_eq!(pooled.real_scores.len(), whole.real_scores.len());
        assert_eq!(pooled.decoy_scores.len(), whole.decoy_scores.len());
        assert_eq!(pooled.max_delta_score, whole.max_delta_score);
        let mut sorted_whole = whole.clone();
        sorted_whole.real_scores.sort_by(|x, y| x.total_cmp(y));
        sorted_whole.decoy_scores.sort_by(|x, y| x.total_cmp(y));
        pooled.real_scores.sort_by(|x, y| x.total_cmp(y));
        pooled.decoy_scores.sort_by(|x, y| x.total_cmp(y));
        pooled.fit();
        sorted_whole.fit();
        assert!(!pooled.mapping.is_empty());
        assert_eq!(pooled.mapping, sorted_whole.mapping);
    }

    #[test]
    fn without_decoy_placements_the_ratio_is_not_scaled() {
        let mut plain = calculator();
        plain.fit();
        let mut zero = calculator();
        zero.add_placements(50, 0);
        zero.fit();
        assert_eq!(plain.mapping, zero.mapping);
    }
}
