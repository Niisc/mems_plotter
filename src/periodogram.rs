use rustfft::{FftPlanner, num_complex::Complex};
use std::f64::consts::PI;

/// Periodogram scaling mode, matching `f_periodogram_revAB.m` (`'psd'` or `'power'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeriodogramMode {
    /// Amplitude Spectral Density `sqrt(PSD)` in `[unit / sqrt(Hz)]`.
    Psd,
    /// Power spectrum divided by ENBW in `[unit^2]`.
    Power,
}

impl PeriodogramMode {
    pub const fn label(self) -> &'static str {
        match self {
            PeriodogramMode::Psd => "PSD [unit / √Hz]",
            PeriodogramMode::Power => "Power [unit²]",
        }
    }

    pub fn y_label(self, unit: &str) -> String {
        match self {
            PeriodogramMode::Psd => format!("PSD [{unit}/√Hz]"),
            PeriodogramMode::Power => format!("PSD [{unit}²]"),
        }
    }
}

/// Output of [`compute_periodogram`], mirroring `[P1, f] = f_periodogram_revAB(...)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PeriodogramResult {
    pub freqs: Vec<f64>,
    pub values: Vec<f64>,
    pub noise_bw: f64,
    pub rms: f64,
}

/// Computes `fs = 1 / mean(diff(t))` as in `f_periodogram_revAB.m` lines 7-9.
pub fn fs_from_time_vector(t: &[f64]) -> Option<f64> {
    if t.len() < 2 {
        return None;
    }
    let sum_dt: f64 = t.windows(2).map(|w| w[1] - w[0]).sum();
    let mean_dt = sum_dt / (t.len() - 1) as f64;
    if !mean_dt.is_finite() || mean_dt <= 0.0 {
        return None;
    }
    Some(1.0 / mean_dt)
}

/// Generates MATLAB's `hanning(n, 'symmetric')` window (non-zero endpoints).
pub fn hanning_symmetric(n: usize) -> Vec<f64> {
    let denom = (n + 1) as f64;
    (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * ((i + 1) as f64) / denom).cos()))
        .collect()
}

/// Computes dimensionless equivalent noise bandwidth `enbw(win)` (in FFT bins).
pub fn enbw(win: &[f64]) -> f64 {
    if win.is_empty() {
        return 0.0;
    }
    let s1: f64 = win.iter().sum();
    let s2: f64 = win.iter().map(|&w| w * w).sum();
    if s1 == 0.0 {
        return 0.0;
    }
    (win.len() as f64) * s2 / (s1 * s1)
}

/// Trapezoidal integral `trapz(x, y)`.
fn trapz_xy(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 || x.len() != y.len() {
        return 0.0;
    }
    x.windows(2)
        .zip(y.windows(2))
        .map(|(xw, yw)| 0.5 * (yw[0] + yw[1]) * (xw[1] - xw[0]))
        .sum()
}

/// Trapezoidal integral `trapz(y)` with unit spacing (`dx = 1`).
fn trapz_unit(y: &[f64]) -> f64 {
    if y.len() < 2 {
        return 0.0;
    }
    y.windows(2).map(|yw| 0.5 * (yw[0] + yw[1])).sum()
}

/// Computes the one-sided Hanning-windowed periodogram, faithfully translating `f_periodogram_revAB.m`.
///
/// If `remove_mean` is `true`, each axis's own mean is subtracted prior to windowing
/// (fixing the copy-paste bug in `LAB_mems_plotter_allan.m` lines 336-374 where Y and Z
/// accidentally subtracted X's mean).
pub fn compute_periodogram(
    x: &[f64],
    fs: f64,
    mode: PeriodogramMode,
    remove_mean: bool,
) -> PeriodogramResult {
    let n = x.len();
    if n < 2 || !fs.is_finite() || fs <= 0.0 || x.iter().any(|v| !v.is_finite()) {
        return PeriodogramResult::default();
    }

    let mean = if remove_mean {
        x.iter().sum::<f64>() / (n as f64)
    } else {
        0.0
    };

    let win = hanning_symmetric(n);
    let s1: f64 = win.iter().sum();
    let s2: f64 = win.iter().map(|&w| w * w).sum();
    if s1 <= 0.0 || s2 <= 0.0 {
        return PeriodogramResult::default();
    }
    let noise_bw = (n as f64) * s2 / (s1 * s1);

    let mut buffer: Vec<Complex<f64>> = x
        .iter()
        .zip(win.iter())
        .map(|(&xi, &wi)| Complex::new((xi - mean) * wi, 0.0))
        .collect();

    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    fft.process(&mut buffer);

    let n_bins = n / 2 + 1;
    let is_even = n.is_multiple_of(2);
    let df = fs / (n as f64);

    let mut freqs = Vec::with_capacity(n_bins);
    let mut values = Vec::with_capacity(n_bins);

    for (k, bin) in buffer.iter().take(n_bins).enumerate() {
        freqs.push((k as f64) * df);
        let mag_sq = bin.norm_sqr();
        let side_factor = if k == 0 || (is_even && k == n / 2) {
            1.0
        } else {
            2.0
        };

        let val = match mode {
            PeriodogramMode::Psd => {
                // One-sided PSD = side_factor * |X[k]|^2 / (fs * sum(w^2)), then P1 = sqrt(P1)
                (side_factor * mag_sq / (fs * s2)).sqrt()
            }
            PeriodogramMode::Power => {
                // One-sided power = side_factor * |X[k]|^2 / (sum(w))^2, then P1 = P1 / noise_bw
                (side_factor * mag_sq / (s1 * s1)) / noise_bw
            }
        };
        values.push(val);
    }

    // RMS formulas from `f_periodogram_revAB.m` comments (lines 24-25 & 31)
    let rms = match mode {
        PeriodogramMode::Psd => {
            let p_sq: Vec<f64> = values.iter().map(|&v| v * v).collect();
            trapz_xy(&freqs, &p_sq).max(0.0).sqrt()
        }
        PeriodogramMode::Power => trapz_unit(&values).max(0.0).sqrt(),
    };

    PeriodogramResult {
        freqs,
        values,
        noise_bw,
        rms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hanning_and_enbw_match_matlab_properties() {
        let w = hanning_symmetric(200);
        assert_eq!(w.len(), 200);
        // Symmetric
        for i in 0..100 {
            assert!((w[i] - w[199 - i]).abs() < 1e-14);
        }
        // ENBW of Hanning window approaches 1.5
        let bw = enbw(&w);
        assert!((bw - 1.5).abs() < 0.02, "enbw={bw}");
    }

    #[test]
    fn sine_wave_recovers_peak_frequency_and_rms_in_both_modes() {
        let fs = 100.0;
        let n = 1000;
        let f0 = 12.0; // Exact FFT bin: 12 / (100 / 1000) = bin 120
        let amp = 2.0;
        let expected_rms = amp / 2.0_f64.sqrt();
        // Add a DC offset to verify remove_mean eliminates it
        let x: Vec<f64> = (0..n)
            .map(|i| 5.0 + amp * (2.0 * PI * f0 * (i as f64) / fs).sin())
            .collect();

        for mode in [PeriodogramMode::Psd, PeriodogramMode::Power] {
            let res = compute_periodogram(&x, fs, mode, true);
            assert_eq!(res.freqs.len(), n / 2 + 1);
            assert_eq!(res.values.len(), n / 2 + 1);

            // Peak should be at f0 = 12 Hz
            let (peak_idx, _) = res
                .values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            assert!(
                (res.freqs[peak_idx] - f0).abs() < 1e-9,
                "mode={mode:?}, peak_f={}",
                res.freqs[peak_idx]
            );

            // RMS formula from f_periodogram_revAB.m should match amp / sqrt(2)
            assert!(
                (res.rms - expected_rms).abs() / expected_rms < 0.01,
                "mode={mode:?}, rms={}, expected={expected_rms}",
                res.rms
            );
        }
    }

    #[test]
    fn handles_odd_length_and_invalid_inputs() {
        // Odd length (e.g. 201) should work cleanly with rustfft (Bluestein/mixed radix)
        let fs = 10.0;
        let x: Vec<f64> = (0..201)
            .map(|i| (2.0 * PI * 2.0 * (i as f64) / fs).cos())
            .collect();
        let res = compute_periodogram(&x, fs, PeriodogramMode::Psd, true);
        assert_eq!(res.freqs.len(), 101);
        assert!(res.values.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((res.rms - (1.0 / 2.0_f64.sqrt())).abs() < 0.03);

        // Invalid inputs
        assert!(
            compute_periodogram(&[], 10.0, PeriodogramMode::Psd, true)
                .freqs
                .is_empty()
        );
        assert!(
            compute_periodogram(&[1.0], 10.0, PeriodogramMode::Psd, true)
                .freqs
                .is_empty()
        );
        assert!(
            compute_periodogram(&[1.0, 2.0, 3.0], 0.0, PeriodogramMode::Psd, true)
                .freqs
                .is_empty()
        );
        assert!(
            compute_periodogram(&[1.0, f64::NAN, 3.0], 10.0, PeriodogramMode::Psd, true)
                .freqs
                .is_empty()
        );
    }

    #[test]
    fn fs_from_time_vector_matches_matlab() {
        let t_dati = 0.101;
        let t: Vec<f64> = (1..=200).map(|i| (i as f64) * t_dati).collect();
        let fs = fs_from_time_vector(&t).unwrap();
        assert!((fs - 1.0 / t_dati).abs() < 1e-12);
        assert_eq!(fs_from_time_vector(&[1.0]), None);
        assert_eq!(fs_from_time_vector(&[1.0, 1.0]), None);
    }
}
