/// 3-term Allan deviation curve fit from `f_allan.m`:
/// `sigma(tau) = m05 * tau^(-0.5) + p0 + p05 * tau^(0.5)`
#[derive(Debug, Clone, PartialEq)]
pub struct AllanFit {
    /// Coefficient of `tau^(-0.5)` (Angle / Velocity Random Walk)
    pub m05: f64,
    /// Coefficient of `1` (Bias Instability)
    pub p0: f64,
    /// Coefficient of `tau^(+0.5)` (Rate Random Walk)
    pub p05: f64,
    /// Root mean square residual of the fit against `sigma`
    pub rmse: f64,
}

impl AllanFit {
    pub fn eval(&self, tau: f64) -> f64 {
        self.m05 * tau.powf(-0.5) + self.p0 + self.p05 * tau.powf(0.5)
    }
}

/// Output of [`compute_allan`], mirroring `[tau, sigma, fitObject] = f_allan(...)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AllanResult {
    pub tau: Vec<f64>,
    pub sigma: Vec<f64>,
    pub fit: Option<AllanFit>,
}

/// Computes the non-overlapping Allan standard deviation and 3-term least-squares fit,
/// translating `f_allan.m`.
///
/// # Arguments
/// * `y` - Uniformly sampled signal array
/// * `fs` - Sampling frequency in Hz (`> 0`)
/// * `tau_min` - Minimum averaging time tau in seconds (`> 0`)
/// * `tau_max` - Maximum averaging time tau in seconds (`>= tau_min`)
/// * `n_tau` - Number of logarithmically spaced tau points
pub fn compute_allan(y: &[f64], fs: f64, tau_min: f64, tau_max: f64, n_tau: usize) -> AllanResult {
    if y.len() < 2
        || !fs.is_finite()
        || fs <= 0.0
        || !tau_min.is_finite()
        || tau_min <= 0.0
        || !tau_max.is_finite()
        || tau_max < tau_min
        || n_tau == 0
        || y.iter().any(|v| !v.is_finite())
    {
        return AllanResult::default();
    }

    let dt = 1.0 / fs;
    let dtot = dt * (y.len() - 1) as f64;

    // Allan deviation is strictly invariant to adding/subtracting a constant offset.
    // Subtracting the mean before building a prefix sum eliminates DC-offset cancellation
    // while reducing each cluster-average evaluation from O(N) to O(M).
    let mean = y.iter().sum::<f64>() / (y.len() as f64);
    let mut prefix = Vec::with_capacity(y.len() + 1);
    prefix.push(0.0);
    let mut acc = 0.0;
    for &val in y {
        acc += val - mean;
        prefix.push(acc);
    }

    let log_min = tau_min.log10();
    let log_max = tau_max.log10();

    let mut tau_out = Vec::with_capacity(n_tau);
    let mut sigma_out = Vec::with_capacity(n_tau);

    // Since tau is monotonically non-decreasing, consecutive tau points frequently map to
    // the exact same (n_m_curr, m_curr) pair; memoize the last computed value in O(1).
    let mut last_key: Option<(usize, usize)> = None;
    let mut last_sigma: f64 = 0.0;

    for i in 0..n_tau {
        let tau_curr = if n_tau == 1 {
            // Matches MATLAB `logspace(a, b, 1) == 10^b`
            tau_max
        } else {
            let frac = i as f64 / (n_tau - 1) as f64;
            10f64.powf(log_min + frac * (log_max - log_min))
        };

        let m_float = (dtot / tau_curr).floor();
        let nm_float = (tau_curr / dt).floor();
        if !m_float.is_finite() || !nm_float.is_finite() || m_float < 2.0 || nm_float < 1.0 {
            continue;
        }

        let n_m_curr = nm_float as usize;
        // Clamp against floating-point edge rounding so m_curr * n_m_curr <= y.len()
        let m_curr = (m_float as usize).min(y.len() / n_m_curr);
        if m_curr < 2 {
            continue;
        }

        let s = if last_key == Some((n_m_curr, m_curr)) {
            last_sigma
        } else {
            let inv_n = 1.0 / (n_m_curr as f64);
            let mut prev_avg = (prefix[n_m_curr] - prefix[0]) * inv_n;
            let mut avg_sum = 0.0;

            for j in 1..m_curr {
                let start = j * n_m_curr;
                let curr_avg = (prefix[start + n_m_curr] - prefix[start]) * inv_n;
                let diff = curr_avg - prev_avg;
                avg_sum += diff * diff;
                prev_avg = curr_avg;
            }

            let val = (avg_sum / (2.0 * (m_curr - 1) as f64)).sqrt();
            last_key = Some((n_m_curr, m_curr));
            last_sigma = val;
            val
        };

        if s.is_finite() {
            tau_out.push(tau_curr);
            sigma_out.push(s);
        }
    }

    let fit = fit_allan_curve(&tau_out, &sigma_out);

    AllanResult {
        tau: tau_out,
        sigma: sigma_out,
        fit,
    }
}

/// Solves linear least squares `min || A * c - sigma ||_2` using Householder QR,
/// where `A[i] = [tau[i]^(-0.5), 1.0, tau[i]^(0.5)]` (matching `f_allan.m` line 66-67).
fn fit_allan_curve(tau: &[f64], sigma: &[f64]) -> Option<AllanFit> {
    let m = tau.len();
    if m < 3 || m != sigma.len() {
        return None;
    }

    let mut cols: [Vec<f64>; 3] = [
        tau.iter().map(|&t| t.powf(-0.5)).collect(),
        vec![1.0; m],
        tau.iter().map(|&t| t.powf(0.5)).collect(),
    ];
    let mut rhs = sigma.to_vec();

    // Householder QR decomposition for m x 3 matrix
    for k in 0..3 {
        let norm_sq: f64 = cols[k][k..m].iter().map(|&v| v * v).sum();
        let norm = norm_sq.sqrt();
        if !norm.is_finite() || norm == 0.0 {
            return None;
        }

        let alpha = if cols[k][k] >= 0.0 { -norm } else { norm };
        let v0 = cols[k][k] - alpha;

        // Build Householder vector v of length (m - k) in place using a small Vec
        let mut v = Vec::with_capacity(m - k);
        v.push(v0);
        let mut v_norm_sq = v0 * v0;
        for &val in &cols[k][(k + 1)..m] {
            v.push(val);
            v_norm_sq += val * val;
        }
        if v_norm_sq <= 1e-300 {
            continue;
        }

        let beta = 2.0 / v_norm_sq;

        // Reflect remaining columns j = k..3
        for col in cols.iter_mut().skip(k) {
            let mut dot = 0.0;
            for (offset, &vi) in v.iter().enumerate() {
                dot += vi * col[k + offset];
            }
            let scale = beta * dot;
            for (offset, &vi) in v.iter().enumerate() {
                col[k + offset] -= scale * vi;
            }
        }

        // Reflect rhs
        let mut dot_rhs = 0.0;
        for (offset, &vi) in v.iter().enumerate() {
            dot_rhs += vi * rhs[k + offset];
        }
        let scale_rhs = beta * dot_rhs;
        for (offset, &vi) in v.iter().enumerate() {
            rhs[k + offset] -= scale_rhs * vi;
        }
    }

    // Upper triangular 3x3 matrix R is stored in cols[j][i] for i <= j
    let r00 = cols[0][0];
    let r01 = cols[1][0];
    let r02 = cols[2][0];
    let r11 = cols[1][1];
    let r12 = cols[2][1];
    let r22 = cols[2][2];

    let max_diag = r00.abs().max(r11.abs()).max(r22.abs());
    if !max_diag.is_finite()
        || max_diag == 0.0
        || r00.abs() < 1e-12 * max_diag
        || r11.abs() < 1e-12 * max_diag
        || r22.abs() < 1e-12 * max_diag
    {
        return None;
    }

    // Back-substitution
    let p05 = rhs[2] / r22;
    let p0 = (rhs[1] - r12 * p05) / r11;
    let m05 = (rhs[0] - r01 * p0 - r02 * p05) / r00;

    if !m05.is_finite() || !p0.is_finite() || !p05.is_finite() {
        return None;
    }

    let fit = AllanFit {
        m05,
        p0,
        p05,
        rmse: 0.0,
    };

    let mse = tau
        .iter()
        .zip(sigma.iter())
        .map(|(&t, &s)| {
            let err = fit.eval(t) - s;
            err * err
        })
        .sum::<f64>()
        / (m as f64);

    Some(AllanFit {
        rmse: mse.sqrt(),
        ..fit
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_signal_gives_zero_allan_deviation() {
        let y = vec![1.2345; 200];
        let res = compute_allan(&y, 1.0 / 0.101, 0.1, 200.0 * 0.101 / 10.0, 200);
        assert!(!res.tau.is_empty());
        assert_eq!(res.tau.len(), res.sigma.len());
        assert!(res.sigma.iter().all(|&s| s.abs() < 1e-12));
        let fit = res.fit.expect("fit should succeed for constant signal");
        assert!(fit.m05.abs() < 1e-12);
        assert!(fit.p0.abs() < 1e-12);
        assert!(fit.p05.abs() < 1e-12);
    }

    #[test]
    fn linear_ramp_matches_analytical_allan_deviation() {
        // For y(t) = r * t, each cluster average of n_m samples shifts by r * n_m * dt
        // between consecutive clusters, so sigma(tau) = |r| * n_m * dt / sqrt(2).
        let fs = 10.0;
        let dt = 1.0 / fs;
        let r = 2.5;
        let y: Vec<f64> = (0..500).map(|i| r * (i as f64) * dt).collect();

        let res = compute_allan(&y, fs, 0.1, 5.0, 100);
        assert!(!res.tau.is_empty());

        for (&t, &s) in res.tau.iter().zip(res.sigma.iter()) {
            let n_m = (t / dt).floor();
            let expected = r * n_m * dt / 2.0_f64.sqrt();
            assert!(
                (s - expected).abs() < 1e-10,
                "tau={t}: got {s}, expected {expected}"
            );
        }
    }

    #[test]
    fn white_noise_follows_inv_sqrt_tau_scaling() {
        // Deterministic pseudo-random normal-ish white noise via Box-Muller on LCG
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u01 = || -> f64 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            // Map to (0, 1)
            let bits = (seed >> 11) as f64;
            (bits + 0.5) / ((1u64 << 53) as f64)
        };

        let sigma0 = 0.05;
        let n = 20_000;
        let mut y = Vec::with_capacity(n);
        while y.len() < n {
            let u1 = next_u01();
            let u2 = next_u01();
            let mag = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            y.push(sigma0 * mag * theta.cos());
            if y.len() < n {
                y.push(sigma0 * mag * theta.sin());
            }
        }

        let fs = 10.0; // dt = 0.1 s
        let dt = 1.0 / fs;

        // 1. Verify exact discrete cluster-size scaling sigma(tau) ~ sigma0 / sqrt(floor(tau/dt))
        let res_full = compute_allan(&y, fs, 0.1, 20.0, 200);
        assert!(!res_full.tau.is_empty());
        for (&t, &s) in res_full.tau.iter().zip(res_full.sigma.iter()) {
            let n_m = (t / dt).floor();
            let m_clusters = ((n - 1) as f64 * dt / t).floor();
            if m_clusters >= 500.0 {
                let expected = sigma0 / n_m.sqrt();
                let rel_err = (s - expected).abs() / expected;
                // 3.5-sigma relative standard error for M non-overlapping clusters
                let tol = (3.5 / (2.0 * (m_clusters - 1.0)).sqrt()).max(0.03);
                assert!(
                    rel_err < tol,
                    "tau={t}, n_m={n_m}, M={m_clusters}: got {s}, expected {expected} (rel_err={rel_err}, tol={tol})"
                );
            }
        }

        // 2. For tau >= 10*dt (where floor(tau/dt) ~ tau/dt), the 3-term fit m05 matches sigma0*sqrt(dt)
        let res_asymp = compute_allan(&y, fs, 1.0, 20.0, 100);
        let expected_m05 = sigma0 * dt.sqrt();
        let fit = res_asymp.fit.expect("fit should exist");
        let rel_err = (fit.m05 - expected_m05).abs() / expected_m05;
        assert!(
            rel_err < 0.08,
            "expected m05 ~ {expected_m05}, got {} (rel_err={rel_err})",
            fit.m05
        );
    }

    #[test]
    fn handles_edge_and_invalid_inputs_gracefully() {
        assert!(compute_allan(&[], 10.0, 0.1, 1.0, 100).tau.is_empty());
        assert!(compute_allan(&[1.0], 10.0, 0.1, 1.0, 100).tau.is_empty());
        assert!(
            compute_allan(&[1.0, 2.0, 3.0], 0.0, 0.1, 1.0, 100)
                .tau
                .is_empty()
        );
        assert!(
            compute_allan(&[1.0, 2.0, 3.0], -10.0, 0.1, 1.0, 100)
                .tau
                .is_empty()
        );
        assert!(
            compute_allan(&[1.0, 2.0, 3.0], 10.0, 2.0, 1.0, 100)
                .tau
                .is_empty()
        );
        assert!(
            compute_allan(&[1.0, f64::NAN, 3.0], 10.0, 0.1, 1.0, 100)
                .tau
                .is_empty()
        );
        assert!(
            compute_allan(&[1.0, 2.0, 3.0], 10.0, 0.1, 1.0, 0)
                .tau
                .is_empty()
        );

        // tau_min < dt should skip invalid small taus without panicking (like MATLAB tau_min=0.1, dt=0.101)
        let y: Vec<f64> = (0..200).map(|i| (i as f64 * 0.1).sin()).collect();
        let res = compute_allan(&y, 1.0 / 0.101, 0.1, 200.0 * 0.101 / 10.0, 1000);
        assert!(!res.tau.is_empty());
        assert!(res.tau[0] >= 0.101);
        assert!(res.sigma.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fit_recovers_exact_coefficients() {
        let tau: Vec<f64> = (0..50)
            .map(|i| 10f64.powf(-1.0 + 3.0 * (i as f64) / 49.0))
            .collect();
        let sigma: Vec<f64> = tau
            .iter()
            .map(|&t| 0.3 * t.powf(-0.5) + 0.02 + 0.005 * t.powf(0.5))
            .collect();
        let fit = fit_allan_curve(&tau, &sigma).expect("fit must succeed");
        assert!((fit.m05 - 0.3).abs() < 1e-12);
        assert!((fit.p0 - 0.02).abs() < 1e-12);
        assert!((fit.p05 - 0.005).abs() < 1e-12);
        assert!(fit.rmse < 1e-12);
    }

    #[test]
    fn large_dc_offset_invariance_and_large_n_performance() {
        let base: Vec<f64> = (0..500).map(|i| (i as f64 * 0.2).sin() * 1e-3).collect();
        let shifted: Vec<f64> = base.iter().map(|v| v + 1e6).collect();
        let r1 = compute_allan(&base, 10.0, 0.1, 5.0, 200);
        let r2 = compute_allan(&shifted, 10.0, 0.1, 5.0, 200);
        assert_eq!(r1.tau.len(), r2.tau.len());
        for (a, b) in r1.sigma.iter().zip(r2.sigma.iter()) {
            assert!(
                (a - b).abs() < 1e-10,
                "DC offset shifted Allan deviation: {a} vs {b}"
            );
        }

        // Single tau matches MATLAB logspace(a, b, 1) == tau_max
        let single = compute_allan(&base, 10.0, 0.1, 2.0, 1);
        assert_eq!(single.tau, vec![2.0]);

        // Large N = 50,000 with n_tau = 1000 must finish rapidly thanks to O(N + sum(M)) prefix sum
        let big: Vec<f64> = (0..50_000).map(|i| ((i as f64) * 0.01).sin()).collect();
        let start = std::time::Instant::now();
        let big_res = compute_allan(&big, 10.0, 0.1, 500.0, 1000);
        let elapsed = start.elapsed();
        assert!(!big_res.tau.is_empty());
        assert!(
            elapsed.as_secs_f64() < 1.0,
            "50k Allan took too long: {elapsed:?}"
        );
    }
}
