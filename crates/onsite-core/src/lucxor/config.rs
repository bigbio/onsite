//! Configuration and constants for LucXor (LuciPHOr2) [cite:fermin2015_luciphor2].

use std::collections::HashSet;

use crate::chemistry::PHOSPHO_MASS;

pub use crate::chemistry::OXIDATION_MASS;

pub const TINY_NUM: f64 = 1e-10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentMethod {
    Cid,
    Hcd,
}

#[derive(Debug, Clone)]
pub struct LucXorConfig {
    pub fragment_method: FragmentMethod,
    pub fragment_mass_tolerance: f64,
    pub fragment_mass_unit_ppm: bool,
    pub min_mz: f64,
    pub target_modifications: Vec<String>,
    pub neutral_losses: Vec<String>,
    pub decoy_mass: f64,
    pub decoy_neutral_losses: Vec<String>,
    pub max_charge_state: i32,
    pub max_peptide_length: usize,
    pub max_num_perm: usize,
    pub modeling_score_threshold: Option<f64>,
    pub scoring_threshold: f64,
    pub min_num_psms_model: usize,
    pub min_delta_score: f64,
    pub seed: u64,
    pub disable_split_by_charge: bool,
    /// With the split by charge, fit one model on all training PSMs when no charge state has
    /// `min_num_psms_model` of them, instead of failing. Off for the phospho commands, whose
    /// models follow LuciPHOr2; on for `localize` classes.
    pub pool_when_no_charge_model: bool,
}

impl Default for LucXorConfig {
    fn default() -> Self {
        Self {
            fragment_method: FragmentMethod::Cid,
            fragment_mass_tolerance: 0.5,
            fragment_mass_unit_ppm: false,
            min_mz: 150.0,
            target_modifications: vec![
                "Phospho (S)".to_string(),
                "Phospho (T)".to_string(),
                "Phospho (Y)".to_string(),
            ],
            neutral_losses: vec!["sty -H3PO4 -97.97690".to_string()],
            decoy_mass: PHOSPHO_MASS,
            decoy_neutral_losses: vec!["X -H3PO4 -97.97690".to_string()],
            max_charge_state: 5,
            max_peptide_length: 40,
            max_num_perm: 0,
            modeling_score_threshold: None,
            scoring_threshold: 0.0,
            min_num_psms_model: 50,
            min_delta_score: 0.1,
            seed: 42,
            disable_split_by_charge: false,
            pool_when_no_charge_model: false,
        }
    }
}

impl LucXorConfig {
    pub fn target_amino_acids(&self) -> HashSet<u8> {
        let mut set = HashSet::new();
        for item in &self.target_modifications {
            for m in item.split(',').map(str::trim) {
                if let Some(open) = m.rfind('(') {
                    if let Some(close) = m[open + 1..].find(')') {
                        let inner = m[open + 1..open + 1 + close].trim();
                        if inner.len() == 1 && inner.as_bytes()[0].is_ascii_alphabetic() {
                            set.insert(inner.as_bytes()[0].to_ascii_uppercase());
                        }
                    }
                }
            }
        }
        set
    }

    pub fn parsed_neutral_loss_masses(&self) -> Vec<f64> {
        self.neutral_losses
            .iter()
            .filter_map(|item| item.split_whitespace().nth(2)?.parse::<f64>().ok())
            .collect()
    }
}

#[derive(Debug, Clone)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    pub fn sample_indices(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut pool: Vec<usize> = (0..n).collect();
        let take = k.min(n);
        for i in 0..take {
            let j = i + ((self.next_u64() as usize) % (n - i));
            pool.swap(i, j);
        }
        pool.truncate(take);
        pool
    }
}
