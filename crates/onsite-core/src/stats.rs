//! Statistical primitives: binomial tail probabilities, log-gamma, and regularized incomplete beta.

/// Log-gamma function (Lanczos approximation, accurate to ~1e-15).
pub fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if z < 0.5 {
        let s = (std::f64::consts::PI * z).sin().abs();
        if s == 0.0 {
            return f64::INFINITY;
        }
        std::f64::consts::PI.ln() - s.ln() - ln_gamma(1.0 - z)
    } else {
        let z = z - 1.0;
        let mut x = COEFFS[0];
        for (i, &c) in COEFFS.iter().enumerate().skip(1) {
            x += c / (z + i as f64);
        }
        let t = z + 7.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
    }
}

/// Regularized incomplete beta function I_x(a, b) via Lentz's continued fraction.
pub fn reg_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() || x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = if ln_bt < -740.0 { 0.0 } else { ln_bt.exp() };

    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(x, a, b) / a
    } else {
        1.0 - bt * betacf(1.0 - x, b, a) / b
    }
}

fn betacf(x: f64, a: f64, b: f64) -> f64 {
    const MAX_IT: usize = 200;
    const EPS: f64 = 3.0e-15;
    const FPMIN: f64 = 1.0e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_IT {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;

        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Cumulative binomial upper tail `P(X >= k)` for `X ~ Binomial(n, p)`.
/// Equivalent to `scipy.stats.binom.sf(k - 1, n, p)` and `AScore.computeCumulativeScore_(n, k, p)`.
pub fn binomial_p_ge(n: usize, k: usize, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    if !p.is_finite() || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return 1.0;
    }
    reg_incomplete_beta(p, k as f64, (n - k + 1) as f64).clamp(0.0, 1.0)
}

/// Survival function `P(X > k) = P(X >= k + 1)` matching `scipy.stats.binom.sf(k, n, p)`.
pub fn binomial_sf(k: i64, n: usize, p: f64) -> f64 {
    if k < 0 {
        return 1.0;
    }
    let ku = k as usize;
    if ku >= n {
        return 0.0;
    }
    binomial_p_ge(n, ku + 1, p)
}

/// Exact integer binomial coefficient `C(n, k)` saturated at `u64::MAX`.
pub fn binomial_coeff_u64(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut acc: u128 = 1;
    for i in 1..=k {
        acc = acc.saturating_mul((n - k + i) as u128) / (i as u128);
        if acc > u64::MAX as u128 {
            return u64::MAX;
        }
    }
    acc as u64
}

/// Stream every `k`-combination of `items` in lexicographic order (matching `itertools.combinations`)
/// using O(k) memory and zero heap allocations per combination.
pub fn for_each_combination<F>(items: &[usize], k: usize, mut visit: F)
where
    F: FnMut(&[usize]),
{
    let n = items.len();
    if k == 0 {
        visit(&[]);
        return;
    }
    if k > n {
        return;
    }
    let mut indices: Vec<usize> = (0..k).collect();
    let mut combo: Vec<usize> = indices.iter().map(|&i| items[i]).collect();
    loop {
        visit(&combo);
        let mut pos = k;
        while pos > 0 {
            pos -= 1;
            if indices[pos] != pos + n - k {
                break;
            }
            if pos == 0 {
                return;
            }
        }
        indices[pos] += 1;
        combo[pos] = items[indices[pos]];
        for j in (pos + 1)..k {
            indices[j] = indices[j - 1] + 1;
            combo[j] = items[indices[j]];
        }
    }
}

/// Generate all `k`-combinations of `items` in lexicographic order (matching `itertools.combinations`),
/// returning `None` if the number of combinations exceeds `max_permutations` (when `max_permutations > 0`).
pub fn combinations_bounded(
    items: &[usize],
    k: usize,
    max_permutations: usize,
) -> Option<Vec<Vec<usize>>> {
    if k == 0 {
        return Some(vec![Vec::new()]);
    }
    let n = items.len();
    if k > n {
        return Some(Vec::new());
    }
    const UNBOUNDED_SAFETY_CAP: usize = 1_000_000;
    let effective_limit = if max_permutations > 0 {
        max_permutations
    } else {
        UNBOUNDED_SAFETY_CAP
    };
    let est = binomial_coeff_u64(n, k);
    if est > effective_limit as u64 {
        return None;
    }
    let cap = (est as usize).min(65_536);
    let mut out = Vec::with_capacity(cap);
    let mut indices: Vec<usize> = (0..k).collect();

    loop {
        out.push(indices.iter().map(|&i| items[i]).collect());
        if out.len() > effective_limit {
            return None;
        }
        let mut pos = k;
        while pos > 0 {
            pos -= 1;
            if indices[pos] != pos + n - k {
                indices[pos] += 1;
                for j in (pos + 1)..k {
                    indices[j] = indices[j - 1] + 1;
                }
                break;
            }
            if pos == 0 {
                return Some(out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_binomial_tail_accuracy() {
        // Exact known values: n=10, p=0.1
        // P(X >= 0) = 1.0
        assert!((binomial_p_ge(10, 0, 0.1) - 1.0).abs() < 1e-14);
        // P(X >= 1) = 1 - 0.9^10 = 0.6513215599
        assert!((binomial_p_ge(10, 1, 0.1) - (1.0 - 0.9f64.powi(10))).abs() < 1e-13);
        // P(X >= 10) = 0.1^10 = 1e-10
        assert!((binomial_p_ge(10, 10, 0.1) - 1e-10).abs() < 1e-22);
        // scipy.stats.binom.sf(4, 20, 0.05) = P(X >= 5) = 0.002573940334652296
        let p = binomial_sf(4, 20, 0.05);
        assert!((p - 0.002573940334652296).abs() < 1e-14, "got {p}");
    }

    #[test]
    fn test_combinations() {
        let c = combinations_bounded(&[1, 3, 5, 7], 2, 100).unwrap();
        assert_eq!(
            c,
            vec![
                vec![1, 3],
                vec![1, 5],
                vec![1, 7],
                vec![3, 5],
                vec![3, 7],
                vec![5, 7]
            ]
        );
        assert!(combinations_bounded(&[1, 2, 3, 4, 5], 2, 5).is_none());
    }
}
