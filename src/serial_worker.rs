use crate::protocol::{StreamEvent, StreamParser};
use std::io::{ErrorKind, Read};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_RAW_LINE_BYTES: usize = 4096;
const SERIAL_READ_CHUNK_BYTES: usize = 512;

/// Result emitted by [`LineFramer::push_bytes`] on each `\n` terminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FramedLine<'a> {
    /// Complete `\n`-terminated line within `MAX_RAW_LINE_BYTES`.
    Line(&'a str),
    /// A line exceeded `MAX_RAW_LINE_BYTES` and was discarded up to its `\n`.
    Overflowed,
}

/// Incremental newline framer that preserves partial lines across `TimedOut` reads
/// and caps memory usage on noisy/runaway lines without `\n`.
struct LineFramer {
    buf: Vec<u8>,
    overflowed: bool,
}

impl LineFramer {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(256),
            overflowed: false,
        }
    }

    /// Feeds raw bytes and invokes `on_frame` for each complete `\n`-terminated line,
    /// emitting [`FramedLine::Overflowed`] when a runaway line exceeds `MAX_RAW_LINE_BYTES`.
    fn push_bytes<F>(&mut self, bytes: &[u8], mut on_frame: F)
    where
        F: FnMut(FramedLine<'_>),
    {
        for &b in bytes {
            if b == b'\n' {
                if self.overflowed {
                    on_frame(FramedLine::Overflowed);
                } else {
                    let line = String::from_utf8_lossy(&self.buf);
                    on_frame(FramedLine::Line(&line));
                }
                self.buf.clear();
                self.overflowed = false;
            } else if !self.overflowed {
                if self.buf.len() < MAX_RAW_LINE_BYTES {
                    self.buf.push(b);
                } else {
                    self.overflowed = true;
                    self.buf.clear();
                }
            }
        }
    }
}

/// Combines [`LineFramer`] and [`StreamParser`] so framing overflows always
/// invalidate pending accelerometer -> gyroscope pairing before subsequent lines.
struct SerialStreamDecoder {
    framer: LineFramer,
    parser: StreamParser,
}

impl SerialStreamDecoder {
    fn new() -> Self {
        Self {
            framer: LineFramer::new(),
            parser: StreamParser::new(),
        }
    }

    fn push_bytes<F>(&mut self, bytes: &[u8], mut on_event: F)
    where
        F: FnMut(StreamEvent),
    {
        let parser = &mut self.parser;
        self.framer.push_bytes(bytes, |framed| match framed {
            FramedLine::Line(line) => {
                if let Some(ev) = parser.feed_line(line) {
                    on_event(ev);
                }
            }
            FramedLine::Overflowed => {
                parser.invalidate_pending_gyro();
            }
        });
    }
}

/// Messages sent from the background serial/simulator worker to the egui UI thread.
#[derive(Debug)]
pub enum WorkerMessage {
    Connected(String),
    Event(StreamEvent, Instant),
    Error(String),
    Disconnected,
}

/// Handle to a running background serial or simulator thread.
/// Automatically signals stop and joins on drop.
pub struct WorkerHandle {
    stop: Arc<AtomicBool>,
    join: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }

    /// Spawns a background thread reading newline-delimited STM32 packets from a real serial port.
    pub fn start_serial<F>(
        port_name: String,
        baud_rate: u32,
        tx: mpsc::Sender<WorkerMessage>,
        request_repaint: F,
    ) -> Self
    where
        F: Fn() + Send + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        let join = thread::spawn(move || {
            let open_res = serialport::new(&port_name, baud_rate)
                .data_bits(serialport::DataBits::Eight)
                .parity(serialport::Parity::None)
                .stop_bits(serialport::StopBits::One)
                .flow_control(serialport::FlowControl::None)
                .timeout(Duration::from_millis(100))
                .open();

            let mut port = match open_res {
                Ok(p) => p,
                Err(e) => {
                    let _ = tx.send(WorkerMessage::Error(format!(
                        "Failed to open {port_name} @ {baud_rate} baud: {e}"
                    )));
                    request_repaint();
                    return;
                }
            };

            // Match MATLAB's `flush(s)` to discard stale buffered bytes
            let _ = port.clear(serialport::ClearBuffer::Input);

            let _ = tx.send(WorkerMessage::Connected(format!(
                "{port_name} @ {baud_rate} baud"
            )));
            request_repaint();

            let mut decoder = SerialStreamDecoder::new();
            let mut chunk = [0u8; SERIAL_READ_CHUNK_BYTES];

            while !stop_clone.load(Ordering::Relaxed) {
                match port.read(&mut chunk) {
                    Ok(0) => {
                        // EOF on serial device
                        break;
                    }
                    Ok(n) => {
                        let mut channel_closed = false;
                        let mut emitted_any = false;
                        decoder.push_bytes(&chunk[..n], |ev| {
                            if channel_closed {
                                return;
                            }
                            if tx.send(WorkerMessage::Event(ev, Instant::now())).is_err() {
                                channel_closed = true;
                            } else {
                                emitted_any = true;
                            }
                        });
                        if channel_closed {
                            break;
                        }
                        if emitted_any {
                            request_repaint();
                        }
                    }
                    Err(ref e)
                        if e.kind() == ErrorKind::TimedOut
                            || e.kind() == ErrorKind::Interrupted =>
                    {
                        // Normal read timeout or signal interrupt; preserve partial line in
                        // `framer` and loop to re-check stop flag.
                        continue;
                    }
                    Err(e) => {
                        let _ = tx.send(WorkerMessage::Error(format!(
                            "Serial read error on {port_name}: {e}"
                        )));
                        request_repaint();
                        break;
                    }
                }
            }

            let _ = tx.send(WorkerMessage::Disconnected);
            request_repaint();
        });

        Self {
            stop,
            join: Some(join),
        }
    }

    /// Spawns a synthetic STM32 IMU stream generator using the exact `main.c` UART format
    /// and passing every line through [`StreamParser`].
    pub fn start_simulator<F>(
        period_ms: u64,
        tx: mpsc::Sender<WorkerMessage>,
        request_repaint: F,
    ) -> Self
    where
        F: Fn() + Send + 'static,
    {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop);

        let join = thread::spawn(move || {
            let _ = tx.send(WorkerMessage::Connected(format!(
                "Simulator ({period_ms} ms/cycle)"
            )));
            request_repaint();

            let mut parser = StreamParser::new();
            let startup_lines = [
                "ACC IAM found\r\n",
                "BMI ACC found and configured\r\n",
                "LSM6DSV found and resetting\r\n",
            ];
            for line in startup_lines {
                if let Some(ev) = parser.feed_line(line) {
                    let _ = tx.send(WorkerMessage::Event(ev, Instant::now()));
                }
            }
            request_repaint();

            // Deterministic LCG + Box-Muller Gaussian generator for reproducible noise
            let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
            let mut next_gauss = || -> f64 {
                let mut u01 = || -> f64 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let bits = (seed >> 11) as f64;
                    (bits + 0.5) / ((1u64 << 53) as f64)
                };
                let u1 = u01();
                let u2 = u01();
                (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
            };

            let mut bias_walk = [[0.0_f64; 3]; 6];
            let mut step: u64 = 0;
            let dt = (period_ms.max(1) as f64) / 1000.0;
            let sleep_dur = Duration::from_millis(period_ms.max(1));

            while !stop_clone.load(Ordering::Relaxed) {
                let t = (step as f64) * dt;
                step += 1;

                // Subtle vibration tone + white noise + slow random walk drift per IMU
                let vib = (2.0 * std::f64::consts::PI * 1.2 * t).sin();

                // Update slow bias random walk
                for (ch_idx, walk) in bias_walk.iter_mut().enumerate() {
                    let walk_step = if ch_idx % 2 == 0 { 0.00015 } else { 0.004 };
                    for axis in walk.iter_mut() {
                        *axis += walk_step * next_gauss();
                    }
                }

                // IAM-20680 (±2 g, ±250 dps) — lowest noise floor
                let iam_ax = 0.008 * vib + 0.0015 * next_gauss() + bias_walk[0][0];
                let iam_ay = -0.005 * vib + 0.0015 * next_gauss() + bias_walk[0][1];
                let iam_az = 1.000 + 0.0020 * next_gauss() + bias_walk[0][2];
                let iam_gx = 0.15 * vib + 0.04 * next_gauss() + bias_walk[1][0];
                let iam_gy = -0.10 * vib + 0.04 * next_gauss() + bias_walk[1][1];
                let iam_gz = 0.05 * next_gauss() + bias_walk[1][2];

                // BMI330 (±8 g, ±1000 dps) — medium noise floor
                let bmi_ax = 0.008 * vib + 0.0030 * next_gauss() + bias_walk[2][0];
                let bmi_ay = -0.005 * vib + 0.0030 * next_gauss() + bias_walk[2][1];
                let bmi_az = 0.996 + 0.0035 * next_gauss() + bias_walk[2][2];
                let bmi_gx = 0.15 * vib + 0.08 * next_gauss() + bias_walk[3][0];
                let bmi_gy = -0.10 * vib + 0.08 * next_gauss() + bias_walk[3][1];
                let bmi_gz = 0.09 * next_gauss() + bias_walk[3][2];

                // LSM6DSV80X (±80 g high-g, ±4000 dps) — higher quantization/noise floor
                let lsm_ax = 0.008 * vib + 0.0080 * next_gauss() + bias_walk[4][0];
                let lsm_ay = -0.005 * vib + 0.0080 * next_gauss() + bias_walk[4][1];
                let lsm_az = 1.004 + 0.0090 * next_gauss() + bias_walk[4][2];
                let lsm_gx = 0.15 * vib + 0.18 * next_gauss() + bias_walk[5][0];
                let lsm_gy = -0.10 * vib + 0.18 * next_gauss() + bias_walk[5][1];
                let lsm_gz = 0.20 * next_gauss() + bias_walk[5][2];

                // Exact format from main.c lines 443-455
                let packet = format!(
                    "IAM: X: {iam_ax:.6} g Y: {iam_ay:.6} g Z: {iam_az:.6} g\r\n\
                     Xgyro: {iam_gx:.6} dps Ygyro: {iam_gy:.6} dps Zgyro: {iam_gz:.6} dps\r\n\
                     BMI: X: {bmi_ax:.6} g Y: {bmi_ay:.6} g Z: {bmi_az:.6} g\r\n\
                     Xgyro: {bmi_gx:.6} dps Ygyro: {bmi_gy:.6} dps Zgyro: {bmi_gz:.6} dps\r\n\
                     LSM: X: {lsm_ax:.6} g Y: {lsm_ay:.6} g Z: {lsm_az:.6} g\r\n\
                     Xgyro: {lsm_gx:.6} dps Ygyro: {lsm_gy:.6} dps Zgyro: {lsm_gz:.6} dps\r\n"
                );

                let now = Instant::now();
                for line in packet.lines() {
                    if let Some(ev) = parser.feed_line(line)
                        && tx.send(WorkerMessage::Event(ev, now)).is_err()
                    {
                        return;
                    }
                }
                request_repaint();

                // Sleep in short slices so stop is immediate
                let wake_at = Instant::now() + sleep_dur;
                while Instant::now() < wake_at && !stop_clone.load(Ordering::Relaxed) {
                    let rem = wake_at.saturating_duration_since(Instant::now());
                    thread::sleep(rem.min(Duration::from_millis(20)));
                }
            }

            let _ = tx.send(WorkerMessage::Disconnected);
            request_repaint();
        });

        Self {
            stop,
            join: Some(join),
        }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Returns a sorted list of available system serial port names.
pub fn list_serial_ports() -> Vec<String> {
    match serialport::available_ports() {
        Ok(ports) => {
            let mut names: Vec<String> = ports.into_iter().map(|p| p.port_name).collect();
            names.sort();
            names
        }
        Err(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{ImuId, SensorKind, Vec3};

    #[test]
    fn overflowed_line_invalidates_pending_gyro_pairing() {
        let mut decoder = SerialStreamDecoder::new();
        let mut events = Vec::new();

        // 1. Valid IAM accel line sets pending gyro target to IAM
        decoder.push_bytes(b"IAM: X: 0.1 g Y: 0.2 g Z: 1.0 g\r\n", |ev| {
            events.push(ev);
        });
        assert_eq!(events.len(), 1);
        assert_eq!(
            events[0],
            StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 1,
                values: Vec3::new(0.1, 0.2, 1.0),
                cycle_complete: false,
            }
        );

        // 2. Runaway line exceeding MAX_RAW_LINE_BYTES (swallowing IAM gyro and BMI accel),
        //    delivered in small chunks as a serial port would.
        let mut runaway = Vec::with_capacity(MAX_RAW_LINE_BYTES + 128);
        runaway.extend_from_slice(b"Xgyro: 0.1 dps ");
        runaway.resize(MAX_RAW_LINE_BYTES + 64, b'A');
        runaway.push(b'\n');
        for chunk in runaway.chunks(256) {
            decoder.push_bytes(chunk, |ev| events.push(ev));
        }

        // 3. Subsequent Xgyro line (belonging to BMI) must NOT be misrouted to IAM
        decoder.push_bytes(b"Xgyro: 9.0 dps Ygyro: 8.0 dps Zgyro: 7.0 dps\r\n", |ev| {
            events.push(ev)
        });
        assert_eq!(
            events.len(),
            1,
            "Xgyro after an overflowed line must not be misrouted to IAM: {events:?}"
        );

        // 4. Subsequent valid LSM accel + gyro pair resumes normally
        decoder.push_bytes(
            b"LSM: X: 0.01 g Y: 0.02 g Z: 0.99 g\r\n\
              Xgyro: 1.0 dps Ygyro: 2.0 dps Zgyro: 3.0 dps\r\n",
            |ev| events.push(ev),
        );
        assert_eq!(events.len(), 3);
        assert_eq!(
            events[1],
            StreamEvent::Reading {
                imu: ImuId::Lsm,
                kind: SensorKind::Accel,
                sample_index: 1,
                values: Vec3::new(0.01, 0.02, 0.99),
                cycle_complete: false,
            }
        );
        assert_eq!(
            events[2],
            StreamEvent::Reading {
                imu: ImuId::Lsm,
                kind: SensorKind::Gyro,
                sample_index: 1,
                values: Vec3::new(1.0, 2.0, 3.0),
                cycle_complete: true,
            }
        );
    }

    #[test]
    fn whitespace_only_overflowed_line_still_invalidates_pending_gyro() {
        let mut decoder = SerialStreamDecoder::new();
        let mut events = Vec::new();

        decoder.push_bytes(b"BMI: X: 0.0 g Y: 0.0 g Z: 1.0 g\r\n", |ev| {
            events.push(ev);
        });
        assert_eq!(events.len(), 1);

        // Even an overflowed line of spaces must invalidate pending gyro pairing.
        let mut spaces = vec![b' '; MAX_RAW_LINE_BYTES + 1];
        spaces.push(b'\n');
        decoder.push_bytes(&spaces, |ev| events.push(ev));

        decoder.push_bytes(b"Xgyro: 5.0 dps Ygyro: 6.0 dps Zgyro: 7.0 dps\r\n", |ev| {
            events.push(ev)
        });
        assert_eq!(events.len(), 1);
    }

    #[test]
    fn line_framer_boundary_at_max_raw_line_bytes() {
        let mut framer = LineFramer::new();
        let mut outcomes = Vec::new();

        // Exactly MAX_RAW_LINE_BYTES bytes before '\n' is NOT overflowed
        let mut exact = vec![b'x'; MAX_RAW_LINE_BYTES];
        exact.push(b'\n');
        framer.push_bytes(&exact, |framed| match framed {
            FramedLine::Line(s) => outcomes.push((false, s.len())),
            FramedLine::Overflowed => outcomes.push((true, 0)),
        });

        // MAX_RAW_LINE_BYTES + 1 bytes before '\n' IS overflowed
        let mut over = vec![b'y'; MAX_RAW_LINE_BYTES + 1];
        over.push(b'\n');
        framer.push_bytes(&over, |framed| match framed {
            FramedLine::Line(s) => outcomes.push((false, s.len())),
            FramedLine::Overflowed => outcomes.push((true, 0)),
        });

        assert_eq!(outcomes, vec![(false, MAX_RAW_LINE_BYTES), (true, 0)]);
    }

    #[test]
    fn multi_cycle_overflow_recovery_preserves_monotonic_indices_and_prevents_false_cycle_complete()
    {
        // Case A: Overflow after IAM accel in cycle 1 swallows rest of cycle 1 + IAM accel of cycle 2,
        // terminating before cycle 2's IAM Xgyro.
        let mut decoder = SerialStreamDecoder::new();
        let mut events = Vec::new();

        decoder.push_bytes(b"IAM: X: 0.1 g Y: 0.2 g Z: 1.0 g\r\n", |ev| {
            events.push(ev);
        });

        let mut overflow = vec![b'Z'; MAX_RAW_LINE_BYTES + 100];
        overflow.push(b'\n');
        // Split right before '\n' and deliver '\n' + cycle 2 IAM Xgyro in the same chunk
        let split_at = overflow.len() - 1;
        decoder.push_bytes(&overflow[..split_at], |ev| events.push(ev));
        decoder.push_bytes(
            b"\nXgyro: 9.0 dps Ygyro: 8.0 dps Zgyro: 7.0 dps\r\n\
              BMI: X: 0.3 g Y: 0.4 g Z: 1.0 g\r\n\
              Xgyro: 1.0 dps Ygyro: 2.0 dps Zgyro: 3.0 dps\r\n\
              LSM: X: 0.5 g Y: 0.6 g Z: 1.0 g\r\n\
              Xgyro: 4.0 dps Ygyro: 5.0 dps Zgyro: 6.0 dps\r\n\
              IAM: X: 0.7 g Y: 0.8 g Z: 1.0 g\r\n",
            |ev| events.push(ev),
        );

        // Expect: C1 IAM accel (idx 1), C2 BMI accel+gyro (idx 1), C2 LSM accel+gyro (idx 1, complete),
        // C3 IAM accel (idx 2). Cycle 2 IAM gyro must be dropped.
        assert_eq!(events.len(), 6, "unexpected events: {events:#?}");
        assert_eq!(
            events[0],
            StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 1,
                values: Vec3::new(0.1, 0.2, 1.0),
                cycle_complete: false,
            }
        );
        assert_eq!(
            events[1],
            StreamEvent::Reading {
                imu: ImuId::Bmi,
                kind: SensorKind::Accel,
                sample_index: 1,
                values: Vec3::new(0.3, 0.4, 1.0),
                cycle_complete: false,
            }
        );
        assert_eq!(
            events[4],
            StreamEvent::Reading {
                imu: ImuId::Lsm,
                kind: SensorKind::Gyro,
                sample_index: 1,
                values: Vec3::new(4.0, 5.0, 6.0),
                cycle_complete: true,
            }
        );
        assert_eq!(
            events[5],
            StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 2,
                values: Vec3::new(0.7, 0.8, 1.0),
                cycle_complete: false,
            }
        );

        // Case B: Overflow after LSM accel in cycle 1 swallows LSM gyro of cycle 1 + IAM accel of cycle 2.
        // Cycle 2 IAM Xgyro must NOT be misrouted as LSM gyro (no false cycle_complete),
        // and Cycle 2 BMI accel must still advance sample_index to 2.
        let mut decoder_b = SerialStreamDecoder::new();
        let mut events_b = Vec::new();
        decoder_b.push_bytes(
            b"IAM: X: 0.0 g Y: 0.0 g Z: 1.0 g\r\n\
              Xgyro: 0.0 dps Ygyro: 0.0 dps Zgyro: 0.0 dps\r\n\
              BMI: X: 0.0 g Y: 0.0 g Z: 1.0 g\r\n\
              Xgyro: 0.0 dps Ygyro: 0.0 dps Zgyro: 0.0 dps\r\n\
              LSM: X: 0.0 g Y: 0.0 g Z: 1.0 g\r\n",
            |ev| events_b.push(ev),
        );
        assert_eq!(events_b.len(), 5);

        decoder_b.push_bytes(&overflow, |ev| events_b.push(ev));
        decoder_b.push_bytes(
            b"Xgyro: 99.0 dps Ygyro: 99.0 dps Zgyro: 99.0 dps\r\n\
              BMI: X: 0.2 g Y: 0.2 g Z: 1.0 g\r\n",
            |ev| events_b.push(ev),
        );

        assert_eq!(events_b.len(), 6, "unexpected events_b: {events_b:#?}");
        assert_eq!(
            events_b[5],
            StreamEvent::Reading {
                imu: ImuId::Bmi,
                kind: SensorKind::Accel,
                sample_index: 2,
                values: Vec3::new(0.2, 0.2, 1.0),
                cycle_complete: false,
            }
        );
    }

    #[test]
    fn max_raw_line_bytes_invalid_utf8_boundary_and_consecutive_overflows() {
        let mut decoder = SerialStreamDecoder::new();
        let mut events = Vec::new();

        // 1. Valid IAM accel followed by exactly MAX_RAW_LINE_BYTES ending with truncated UTF-8 [0xE2, 0x82]
        decoder.push_bytes(b"IAM: X: 0.1 g Y: 0.2 g Z: 1.0 g\r\n", |ev| {
            events.push(ev);
        });
        let mut exact_bad_utf8 = vec![b' '; MAX_RAW_LINE_BYTES - 2];
        exact_bad_utf8.extend_from_slice(&[0xE2, 0x82, b'\n']);
        decoder.push_bytes(&exact_bad_utf8, |ev| events.push(ev));
        // Invalid UTF-8 produces U+FFFD (non-empty malformed line), invalidating pending gyro
        decoder.push_bytes(b"Xgyro: 1.0 dps Ygyro: 2.0 dps Zgyro: 3.0 dps\r\n", |ev| {
            events.push(ev)
        });
        assert_eq!(events.len(), 1);

        // 2. Valid BMI accel followed by two consecutive >MAX_RAW_LINE_BYTES invalid UTF-8 lines
        decoder.push_bytes(b"BMI: X: 0.1 g Y: 0.2 g Z: 1.0 g\r\n", |ev| {
            events.push(ev);
        });
        assert_eq!(events.len(), 2);

        let mut two_overflows = vec![0xFF; MAX_RAW_LINE_BYTES + 1];
        two_overflows.push(b'\n');
        two_overflows.extend(std::iter::repeat_n(0xFE, MAX_RAW_LINE_BYTES + 17));
        two_overflows.push(b'\n');
        decoder.push_bytes(&two_overflows, |ev| events.push(ev));

        // Subsequent gyro must be dropped, and valid LSM accel+gyro must recover cleanly
        decoder.push_bytes(
            b"Xgyro: 4.0 dps Ygyro: 5.0 dps Zgyro: 6.0 dps\r\n\
              LSM: X: 0.3 g Y: 0.4 g Z: 1.0 g\r\n\
              Xgyro: 7.0 dps Ygyro: 8.0 dps Zgyro: 9.0 dps\r\n",
            |ev| events.push(ev),
        );
        assert_eq!(events.len(), 4);
        assert_eq!(
            events[3],
            StreamEvent::Reading {
                imu: ImuId::Lsm,
                kind: SensorKind::Gyro,
                sample_index: 1,
                values: Vec3::new(7.0, 8.0, 9.0),
                cycle_complete: true,
            }
        );
    }
}
