use crate::protocol::{ImuId, SensorKind, StreamEvent, Vec3};
use std::collections::VecDeque;
use std::time::Instant;

/// Default number of live samples shown in the scrolling window (`max_samples = 100` in MATLAB).
pub const DEFAULT_MAX_SAMPLES: usize = 100;

/// Default acquisition length for Allan & PSD (`N_sample_acquisition = 0.2e3` in MATLAB).
pub const DEFAULT_ACQUISITION_SAMPLES: usize = 200;

/// Default sampling period in seconds (`T_dati = 0.101` in MATLAB).
pub const DEFAULT_T_DATI: f64 = 0.101;

/// Maximum live history kept in memory per channel so long sessions stay bounded.
const LIVE_HISTORY_FLOOR: usize = 5_000;
const MAX_STATUS_LOG: usize = 50;

/// Stores live scrolling samples and fixed-length acquisition samples for one 3-axis sensor.
#[derive(Debug, Clone, Default)]
pub struct ChannelBuffer {
    /// `(sample_index, Vec3)` for real-time scrolling plots.
    pub live: VecDeque<(f64, Vec3)>,
    /// Fixed-cap capture buffer used for Captured Time-Series, Allan Deviation, and PSD.
    pub acquired: Vec<Vec3>,
}

impl ChannelBuffer {
    pub fn push_live(&mut self, sample_index: u64, values: Vec3, max_history: usize) {
        self.live.push_back((sample_index as f64, values));
        while self.live.len() > max_history {
            self.live.pop_front();
        }
    }

    pub fn push_acquired(&mut self, values: Vec3, target_count: usize) {
        if self.acquired.len() < target_count {
            self.acquired.push(values);
        }
    }

    /// Extracts one axis (`0 = X`, `1 = Y`, `2 = Z`) from the acquired buffer.
    pub fn acquired_axis(&self, axis: usize) -> Vec<f64> {
        self.acquired.iter().map(|v| v.axis(axis)).collect()
    }

    /// Extracts up to `limit` samples for one axis (`0 = X`, `1 = Y`, `2 = Z`).
    pub fn acquired_axis_limited(&self, axis: usize, limit: usize) -> Vec<f64> {
        self.acquired
            .iter()
            .take(limit)
            .map(|v| v.axis(axis))
            .collect()
    }

    /// Slice of acquired samples up to `limit`.
    pub fn acquired_slice(&self, limit: usize) -> &[Vec3] {
        let len = self.acquired.len().min(limit);
        &self.acquired[..len]
    }

    pub fn clear(&mut self) {
        self.live.clear();
        self.acquired.clear();
    }
}

/// Complete state of acquired and real-time data for all 3 IMUs × 2 sensor kinds.
#[derive(Debug)]
pub struct SensorStore {
    /// Indexed as `[imu.index()][kind.index()]`.
    channels: [[ChannelBuffer; 2]; 3],
    pub max_samples: usize,
    pub n_sample_acquisition: usize,
    pub allan_enable: bool,
    pub latest_sample_index: u64,
    pub completed_cycles: u64,
    session_first_cycle_time: Option<Instant>,
    session_completed_cycles: u64,
    pub last_cycle_time: Option<Instant>,
    /// `(window_cycles, elapsed_seconds)` for the first `max_samples` cycles
    /// (matches MATLAB `tic`/`toc`).
    pub first_window_elapsed: Option<(usize, f64)>,
    /// Running mean period between completed cycles in the active session (seconds).
    pub measured_dt: Option<f64>,
    pub status_messages: VecDeque<String>,
    /// Monotonic rebasing state so reconnects and `clear_data()` while streaming never
    /// create backwards X-axis jumps.
    session_index_offset: i64,
    last_raw_sample_index: u64,
    rebase_next: bool,
}

impl Default for SensorStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SensorStore {
    pub fn new() -> Self {
        Self {
            channels: std::array::from_fn(|_| std::array::from_fn(|_| ChannelBuffer::default())),
            max_samples: DEFAULT_MAX_SAMPLES,
            n_sample_acquisition: DEFAULT_ACQUISITION_SAMPLES,
            allan_enable: true,
            latest_sample_index: 0,
            completed_cycles: 0,
            session_first_cycle_time: None,
            session_completed_cycles: 0,
            last_cycle_time: None,
            first_window_elapsed: None,
            measured_dt: None,
            status_messages: VecDeque::new(),
            session_index_offset: 0,
            last_raw_sample_index: 0,
            rebase_next: false,
        }
    }

    pub fn channel(&self, imu: ImuId, kind: SensorKind) -> &ChannelBuffer {
        &self.channels[imu.index()][kind.index()]
    }

    pub fn channel_mut(&mut self, imu: ImuId, kind: SensorKind) -> &mut ChannelBuffer {
        &mut self.channels[imu.index()][kind.index()]
    }

    /// Marks the start of a new serial/simulator session so incoming 1-based sample indices
    /// continue monotonically after existing live points and `measured_dt` excludes offline gaps.
    pub fn begin_session(&mut self) {
        self.rebase_next = true;
        self.last_raw_sample_index = 0;
        self.session_first_cycle_time = None;
        self.session_completed_cycles = 0;
    }

    /// Minimum acquired sample count across all 6 channels, clamped to `n_sample_acquisition`.
    pub fn min_acquired_samples(&self) -> usize {
        self.channels
            .iter()
            .flatten()
            .map(|c| c.acquired.len().min(self.n_sample_acquisition))
            .min()
            .unwrap_or(0)
    }

    /// Maximum acquired sample count across all 6 channels, clamped to `n_sample_acquisition`.
    pub fn max_acquired_samples(&self) -> usize {
        self.channels
            .iter()
            .flatten()
            .map(|c| c.acquired.len().min(self.n_sample_acquisition))
            .max()
            .unwrap_or(0)
    }

    /// Returns `true` when all 6 channels have reached `n_sample_acquisition` (and target > 0).
    pub fn is_acquisition_complete(&self) -> bool {
        self.n_sample_acquisition > 0 && self.min_acquired_samples() >= self.n_sample_acquisition
    }

    /// Clears all live buffers, acquired buffers, and timing stats.
    pub fn clear_data(&mut self) {
        for row in &mut self.channels {
            for ch in row {
                ch.clear();
            }
        }
        self.latest_sample_index = 0;
        self.completed_cycles = 0;
        self.session_first_cycle_time = None;
        self.session_completed_cycles = 0;
        self.last_cycle_time = None;
        self.first_window_elapsed = None;
        self.measured_dt = None;
        self.session_index_offset = 0;
        self.last_raw_sample_index = 0;
        self.rebase_next = true;
    }

    /// Clears only the acquisition buffers so a new Allan/PSD capture can start while streaming.
    pub fn reset_acquisition(&mut self) {
        for row in &mut self.channels {
            for ch in row {
                ch.acquired.clear();
            }
        }
    }

    /// Applies an incoming [`StreamEvent`] at timestamp `now`.
    /// Returns `true` if this event just completed the acquisition target across all 6 channels.
    pub fn ingest(&mut self, event: StreamEvent, now: Instant) -> bool {
        let was_complete = self.is_acquisition_complete();
        match event {
            StreamEvent::Reading {
                imu,
                kind,
                sample_index,
                values,
                cycle_complete,
            } => {
                // Detect reconnect / fresh StreamParser even if caller did not call begin_session().
                if !self.rebase_next && sample_index < self.last_raw_sample_index {
                    self.begin_session();
                }
                if self.rebase_next {
                    // Map this first raw sample_index to `latest_sample_index + 1` (1 after clear_data).
                    self.session_index_offset =
                        (self.latest_sample_index as i64) + 1 - (sample_index as i64);
                    self.rebase_next = false;
                }
                self.last_raw_sample_index = sample_index;

                let display_index =
                    ((sample_index as i64) + self.session_index_offset).max(1) as u64;

                let max_history = (self.max_samples.saturating_mul(10)).max(LIVE_HISTORY_FLOOR);
                let target = self.n_sample_acquisition;
                let record = self.allan_enable;

                let ch = self.channel_mut(imu, kind);
                ch.push_live(display_index, values, max_history);
                if record {
                    ch.push_acquired(values, target);
                }

                self.latest_sample_index = self.latest_sample_index.max(display_index);

                if cycle_complete {
                    self.completed_cycles += 1;
                    self.session_completed_cycles += 1;
                    if let Some(first) = self.session_first_cycle_time {
                        let elapsed = now.duration_since(first).as_secs_f64();
                        if self.session_completed_cycles > 1 && elapsed > 0.0 {
                            self.measured_dt =
                                Some(elapsed / (self.session_completed_cycles - 1) as f64);
                        }
                        if self.first_window_elapsed.is_none()
                            && self.session_completed_cycles as usize > self.max_samples
                        {
                            self.first_window_elapsed = Some((self.max_samples, elapsed));
                        }
                    } else {
                        self.session_first_cycle_time = Some(now);
                    }
                    self.last_cycle_time = Some(now);
                }
            }
            StreamEvent::StatusMessage(msg) => {
                self.status_messages.push_back(msg);
                while self.status_messages.len() > MAX_STATUS_LOG {
                    self.status_messages.pop_front();
                }
            }
        }
        !was_complete && self.is_acquisition_complete()
    }

    /// Exports the acquired buffers as CSV (one row per synchronized sample index).
    pub fn export_acquisition_csv(&self, dt: f64) -> String {
        let n = self.min_acquired_samples();
        let mut out = String::from(
            "sample,time_s,\
             iam_ax_g,iam_ay_g,iam_az_g,iam_gx_dps,iam_gy_dps,iam_gz_dps,\
             bmi_ax_g,bmi_ay_g,bmi_az_g,bmi_gx_dps,bmi_gy_dps,bmi_gz_dps,\
             lsm_ax_g,lsm_ay_g,lsm_az_g,lsm_gx_dps,lsm_gy_dps,lsm_gz_dps\n",
        );
        for i in 0..n {
            let t = ((i + 1) as f64) * dt;
            let iam_a = self.channel(ImuId::Iam, SensorKind::Accel).acquired[i];
            let iam_g = self.channel(ImuId::Iam, SensorKind::Gyro).acquired[i];
            let bmi_a = self.channel(ImuId::Bmi, SensorKind::Accel).acquired[i];
            let bmi_g = self.channel(ImuId::Bmi, SensorKind::Gyro).acquired[i];
            let lsm_a = self.channel(ImuId::Lsm, SensorKind::Accel).acquired[i];
            let lsm_g = self.channel(ImuId::Lsm, SensorKind::Gyro).acquired[i];
            out.push_str(&format!(
                "{},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6}\n",
                i + 1,
                t,
                iam_a.x, iam_a.y, iam_a.z, iam_g.x, iam_g.y, iam_g.z,
                bmi_a.x, bmi_a.y, bmi_a.z, bmi_g.x, bmi_g.y, bmi_g.z,
                lsm_a.x, lsm_a.y, lsm_a.z, lsm_g.x, lsm_g.y, lsm_g.z,
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::StreamParser;
    use std::time::Duration;

    #[test]
    fn ingests_cycles_and_completes_acquisition() {
        let mut store = SensorStore::new();
        store.n_sample_acquisition = 3;

        let mut parser = StreamParser::new();
        let t0 = Instant::now();
        let mut just_completed_count = 0;

        for c in 0..5 {
            let t = t0 + Duration::from_millis(c * 100);
            let lines = [
                format!("IAM: X: {}.0 g Y: 0.0 g Z: 1.0 g\r\n", c),
                "Xgyro: 0.1 dps Ygyro: 0.2 dps Zgyro: 0.3 dps\r\n".to_string(),
                format!("BMI: X: {}.0 g Y: 0.0 g Z: 1.0 g\r\n", c),
                "Xgyro: 0.4 dps Ygyro: 0.5 dps Zgyro: 0.6 dps\r\n".to_string(),
                format!("LSM: X: {}.0 g Y: 0.0 g Z: 1.0 g\r\n", c),
                "Xgyro: 0.7 dps Ygyro: 0.8 dps Zgyro: 0.9 dps\r\n".to_string(),
            ];
            for line in lines {
                if let Some(ev) = parser.feed_line(&line)
                    && store.ingest(ev, t)
                {
                    just_completed_count += 1;
                }
            }
        }

        assert_eq!(just_completed_count, 1);
        assert!(store.is_acquisition_complete());
        assert_eq!(store.min_acquired_samples(), 3);
        assert_eq!(store.completed_cycles, 5);
        assert_eq!(store.channel(ImuId::Iam, SensorKind::Accel).live.len(), 5);
        assert_eq!(
            store.channel(ImuId::Iam, SensorKind::Accel).acquired.len(),
            3
        );
        let dt = store.measured_dt.expect("measured_dt must be computed");
        assert!((dt - 0.1).abs() < 1e-6);

        let csv = store.export_acquisition_csv(0.101);
        // Header + 3 data rows
        assert_eq!(csv.lines().count(), 4);
    }

    #[test]
    fn lowering_n_acq_clamps_without_losing_data_and_clear_while_streaming_rebases() {
        let mut store = SensorStore::new();
        store.n_sample_acquisition = 5;
        store.max_samples = 2;

        let mut parser = StreamParser::new();
        let t0 = Instant::now();
        for c in 0..5u64 {
            let t = t0 + Duration::from_millis(c * 100);
            for line in [
                format!("IAM: X: {}.0 g Y: 0.0 g Z: 1.0 g\r\n", c),
                "Xgyro: 0.1 dps Ygyro: 0.2 dps Zgyro: 0.3 dps\r\n".to_string(),
                format!("BMI: X: {}.0 g Y: 0.0 g Z: 1.0 g\r\n", c),
                "Xgyro: 0.4 dps Ygyro: 0.5 dps Zgyro: 0.6 dps\r\n".to_string(),
                format!("LSM: X: {}.0 g Y: 0.0 g Z: 1.0 g\r\n", c),
                "Xgyro: 0.7 dps Ygyro: 0.8 dps Zgyro: 0.9 dps\r\n".to_string(),
            ] {
                if let Some(ev) = parser.feed_line(&line) {
                    store.ingest(ev, t);
                }
            }
        }

        // first_window_elapsed captured with max_samples = 2; changing max_samples must not alter it
        assert_eq!(store.first_window_elapsed.map(|(n, _)| n), Some(2));
        store.max_samples = 500;
        assert_eq!(store.first_window_elapsed.map(|(n, _)| n), Some(2));

        // Lowering N_acq from 5 to 3 clamps views & CSV without destroying samples 4..5
        store.n_sample_acquisition = 3;
        assert_eq!(store.min_acquired_samples(), 3);
        assert_eq!(store.max_acquired_samples(), 3);
        assert_eq!(store.export_acquisition_csv(0.101).lines().count(), 4);

        // Raising N_acq back to 5 recovers all 5 samples
        store.n_sample_acquisition = 5;
        assert_eq!(store.min_acquired_samples(), 5);

        // Clearing while the same parser continues streaming rebases display X back to 1
        store.clear_data();
        let t_after = t0 + Duration::from_millis(600);
        for line in [
            "IAM: X: 9.0 g Y: 0.0 g Z: 1.0 g\r\n",
            "Xgyro: 0.1 dps Ygyro: 0.2 dps Zgyro: 0.3 dps\r\n",
            "BMI: X: 9.0 g Y: 0.0 g Z: 1.0 g\r\n",
            "Xgyro: 0.4 dps Ygyro: 0.5 dps Zgyro: 0.6 dps\r\n",
            "LSM: X: 9.0 g Y: 0.0 g Z: 1.0 g\r\n",
            "Xgyro: 0.7 dps Ygyro: 0.8 dps Zgyro: 0.9 dps\r\n",
        ] {
            if let Some(ev) = parser.feed_line(line) {
                store.ingest(ev, t_after);
            }
        }
        assert_eq!(store.latest_sample_index, 1);
        assert_eq!(store.channel(ImuId::Iam, SensorKind::Accel).live[0].0, 1.0);
    }
}
