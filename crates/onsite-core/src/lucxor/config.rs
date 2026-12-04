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
    /// Explicit modeling score threshold (`None` = auto-adjust based on score type).
    pub modeling_score_threshold: Option<f64>,
    pub scoring_threshold: f64,
    pub min_num_psms_model: usize,
    pub min_delta_score: f64,
    pub seed: u64,
    pub disable_split_by_charge: bool,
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
            max_num_perm: 16384,
            modeling_score_threshold: None,
            scoring_threshold: 0.0,
            min_num_psms_model: 50,
            min_delta_score: 0.1,
            seed: 42,
            disable_split_by_charge: false,
        }
    }
}

impl LucXorConfig {
    /// Extract single-letter target amino acids from strings like `"Phospho (S)"`, `"PhosphoDecoy (A)"`.
    pub fn target_amino_acids(&self) -> HashSet<u8> {
        let mut set = HashSet::new();
        for item in &self.target_modifications {
            for m in item.split(',') {
                let m = m.trim();
                if let Some(open) = m.rfind('(') {
                    if let Some(close) = m[open + 1..].find(')') {
                        let inner = m[open + 1..open + 1 + close].trim();
                        if inner.len() == 1 {
                            let b = inner.as_bytes()[0].to_ascii_uppercase();
                            if b.is_ascii_uppercase() {
                                set.insert(b);
                            }
                        }
                    }
                }
            }
        }
        set
    }

    /// Parse signed neutral loss masses (e.g. `-97.97690`) from `neutral_losses`.
    pub fn parsed_neutral_loss_masses(&self) -> Vec<f64> {
        let mut out = Vec::new();
        for item in &self.neutral_losses {
            let parts: Vec<&str> = item.split_whitespace().collect();
            if parts.len() >= 3 {
                if let Ok(m) = parts[2].parse::<f64>() {
                    out.push(m);
                }
            }
        }
        out
    }
}

/// Decoy amino acid symbol mapping (matches LuciPHOr2 / `onsite/lucxor/constants.py`).
pub fn decoy_symbol_for_aa(aa: u8) -> Option<char> {
    match aa.to_ascii_uppercase() {
        b'A' => Some('2'),
        b'R' => Some('3'),
        b'N' => Some('4'),
        b'D' => Some('5'),
        b'C' => Some('6'),
        b'E' => Some('7'),
        b'Q' => Some('8'),
        b'G' => Some('9'),
        b'H' => Some('0'),
        b'I' => Some('@'),
        b'L' => Some('#'),
        b'K' => Some('$'),
        b'M' => Some('%'),
        b'F' => Some('&'),
        b'P' => Some(';'),
        b'W' => Some('?'),
        b'V' => Some('~'),
        b'S' => Some('^'),
        b'T' => Some('*'),
        b'Y' => Some('='),
        _ => None,
    }
}

/// Deterministic XorShift64* PRNG for reproducible shuffling/subsampling without extra crates.
#[derive(Debug, Clone)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9e3779b97f4a7c15 } else { seed };
        Self { state: s }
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

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }

    /// Sample `k` distinct indices from `0..n` (partial Fisher-Yates).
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
