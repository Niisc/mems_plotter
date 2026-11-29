use std::fmt;

/// Identifies one of the three IMUs on the PCB (see `main.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImuId {
    /// IAM-20680 (TDK): ±2 g accel, ±250 dps gyro
    Iam = 0,
    /// BMI330 (Bosch): ±8 g accel, ±1000 dps gyro
    Bmi = 1,
    /// LSM6DSV80X (STM): ±80 g high-g accel, ±4000 dps gyro
    Lsm = 2,
}

impl ImuId {
    pub const ALL: [ImuId; 3] = [ImuId::Iam, ImuId::Bmi, ImuId::Lsm];

    pub const fn short_name(self) -> &'static str {
        match self {
            ImuId::Iam => "IAM",
            ImuId::Bmi => "BMI",
            ImuId::Lsm => "LSM",
        }
    }

    pub const fn full_name(self) -> &'static str {
        match self {
            ImuId::Iam => "IAM-20680 (TDK)",
            ImuId::Bmi => "BMI330 (Bosch)",
            ImuId::Lsm => "LSM6DSV (STM)",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for ImuId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_name())
    }
}

/// Identifies accelerometer vs gyroscope channel on an IMU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SensorKind {
    Accel = 0,
    Gyro = 1,
}

impl SensorKind {
    pub const ALL: [SensorKind; 2] = [SensorKind::Accel, SensorKind::Gyro];

    pub const fn name(self) -> &'static str {
        match self {
            SensorKind::Accel => "Accelerometer",
            SensorKind::Gyro => "Gyroscope",
        }
    }

    pub const fn unit(self) -> &'static str {
        match self {
            SensorKind::Accel => "g",
            SensorKind::Gyro => "dps",
        }
    }

    pub const fn y_label_realtime(self) -> &'static str {
        match self {
            SensorKind::Accel => "Acc (g)",
            SensorKind::Gyro => "Gyro (dps)",
        }
    }

    pub const fn y_label_captured(self) -> &'static str {
        match self {
            SensorKind::Accel => "Acceleration [g]",
            SensorKind::Gyro => "Angular rotation [dps]",
        }
    }

    pub const fn index(self) -> usize {
        self as usize
    }
}

/// 3-axis sample reading (X, Y, Z).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub const fn axis(self, axis: usize) -> f64 {
        match axis {
            0 => self.x,
            1 => self.y,
            _ => self.z,
        }
    }

    pub const fn as_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }
}

/// Raw result of parsing a single UART line from the STM32.
#[derive(Debug, Clone, PartialEq)]
pub enum ParsedLine {
    Accel { imu: ImuId, values: Vec3 },
    Gyro { values: Vec3 },
    StatusMessage(String),
    Ignored,
}

/// Stateful event emitted by [`StreamParser`].
#[derive(Debug, Clone, PartialEq)]
pub enum StreamEvent {
    Reading {
        imu: ImuId,
        kind: SensorKind,
        /// 1-based sample cycle counter (matches MATLAB `sample_count`).
        sample_index: u64,
        values: Vec3,
        /// True when the LSM gyroscope finishes a complete 6-line IMU cycle.
        cycle_complete: bool,
    },
    StatusMessage(String),
}

/// Consumes an expected literal prefix after skipping leading ASCII whitespace.
fn consume_literal<'a>(input: &'a str, literal: &str) -> Option<&'a str> {
    let trimmed = input.trim_start();
    trimmed.strip_prefix(literal)
}

/// Parses the next whitespace-delimited `f64` token (must be finite) and returns the remaining slice.
fn consume_f64(input: &str) -> Option<(f64, &str)> {
    let trimmed = input.trim_start();
    let end = trimmed
        .find(|c: char| c.is_ascii_whitespace())
        .unwrap_or(trimmed.len());
    if end == 0 {
        return None;
    }
    let val: f64 = trimmed[..end].parse().ok()?;
    if !val.is_finite() {
        return None;
    }
    Some((val, &trimmed[end..]))
}

/// Parses `"X: <f> g Y: <f> g Z: <f> g"` after the `"IAM:"` / `"BMI:"` / `"LSM:"` prefix.
fn parse_accel_payload(rest: &str) -> Option<Vec3> {
    let rest = consume_literal(rest, "X:")?;
    let (x, rest) = consume_f64(rest)?;
    let rest = consume_literal(rest, "g")?;
    let rest = consume_literal(rest, "Y:")?;
    let (y, rest) = consume_f64(rest)?;
    let rest = consume_literal(rest, "g")?;
    let rest = consume_literal(rest, "Z:")?;
    let (z, rest) = consume_f64(rest)?;
    let rest = consume_literal(rest, "g")?;
    if !rest.trim().is_empty() {
        return None;
    }
    Some(Vec3::new(x, y, z))
}

/// Parses `"Xgyro: <f> dps Ygyro: <f> dps Zgyro: <f> dps"`.
fn parse_gyro_line(line: &str) -> Option<Vec3> {
    let rest = consume_literal(line, "Xgyro:")?;
    let (x, rest) = consume_f64(rest)?;
    let rest = consume_literal(rest, "dps")?;
    let rest = consume_literal(rest, "Ygyro:")?;
    let (y, rest) = consume_f64(rest)?;
    let rest = consume_literal(rest, "dps")?;
    let rest = consume_literal(rest, "Zgyro:")?;
    let (z, rest) = consume_f64(rest)?;
    let rest = consume_literal(rest, "dps")?;
    if !rest.trim().is_empty() {
        return None;
    }
    Some(Vec3::new(x, y, z))
}

fn is_known_startup_message(line: &str) -> bool {
    matches!(
        line,
        "ACC IAM found"
            | "Accel error"
            | "BMI ACC found and configured"
            | "BMI Accel error"
            | "LSM6DSV found and resetting"
            | "LSM6DSV error"
    )
}

/// Parses one newline-terminated line emitted by the STM32 firmware (`main.c`).
pub fn parse_line(raw: &str) -> ParsedLine {
    let line = raw.trim();
    if line.is_empty() {
        return ParsedLine::Ignored;
    }

    if let Some(rest) = line.strip_prefix("IAM:") {
        return match parse_accel_payload(rest) {
            Some(values) => ParsedLine::Accel {
                imu: ImuId::Iam,
                values,
            },
            None => ParsedLine::Ignored,
        };
    }

    if let Some(rest) = line.strip_prefix("BMI:") {
        return match parse_accel_payload(rest) {
            Some(values) => ParsedLine::Accel {
                imu: ImuId::Bmi,
                values,
            },
            None => ParsedLine::Ignored,
        };
    }

    if let Some(rest) = line.strip_prefix("LSM:") {
        return match parse_accel_payload(rest) {
            Some(values) => ParsedLine::Accel {
                imu: ImuId::Lsm,
                values,
            },
            None => ParsedLine::Ignored,
        };
    }

    if line.starts_with("Xgyro:") {
        return match parse_gyro_line(line) {
            Some(values) => ParsedLine::Gyro { values },
            None => ParsedLine::Ignored,
        };
    }

    if is_known_startup_message(line) {
        return ParsedLine::StatusMessage(line.to_string());
    }

    ParsedLine::Ignored
}

/// Stateful parser that routes `Xgyro:` lines to the preceding accelerometer's IMU
/// and tracks the 1-based sample cycle counter, matching `LAB_mems_plotter_allan.m`.
#[derive(Debug, Clone)]
pub struct StreamParser {
    sample_count: u64,
    last_sensor: Option<ImuId>,
    /// Tracks which IMUs have already reported an accel sample in the current cycle so a
    /// dropped/offline LSM gyro cannot stall `sample_count` indefinitely.
    seen_in_cycle: [bool; 3],
}

impl Default for StreamParser {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamParser {
    pub fn new() -> Self {
        Self {
            sample_count: 1,
            last_sensor: None,
            seen_in_cycle: [false; 3],
        }
    }

    pub fn reset(&mut self) {
        self.sample_count = 1;
        self.last_sensor = None;
        self.seen_in_cycle = [false; 3];
    }

    /// Invalidates any pending accelerometer -> gyroscope pairing (for example,
    /// after a serial framing overflow dropped an indeterminate number of bytes).
    pub fn invalidate_pending_gyro(&mut self) {
        self.last_sensor = None;
    }

    pub fn sample_count(&self) -> u64 {
        self.sample_count
    }

    pub fn feed_line(&mut self, raw: &str) -> Option<StreamEvent> {
        match parse_line(raw) {
            ParsedLine::Accel { imu, values } => {
                if self.seen_in_cycle[imu.index()] {
                    // A new cycle started before LSM gyro closed the previous one
                    // (e.g. dropped LSM line or LSM6DSV offline on PCB).
                    self.sample_count += 1;
                    self.seen_in_cycle = [false; 3];
                }
                self.seen_in_cycle[imu.index()] = true;
                self.last_sensor = Some(imu);
                Some(StreamEvent::Reading {
                    imu,
                    kind: SensorKind::Accel,
                    sample_index: self.sample_count,
                    values,
                    cycle_complete: false,
                })
            }
            ParsedLine::Gyro { values } => {
                // Consume `last_sensor` so a duplicate/stray gyro line after a dropped
                // accel line cannot be misrouted to the previous IMU.
                let imu = self.last_sensor.take()?;
                let sample_index = self.sample_count;
                let cycle_complete = imu == ImuId::Lsm;
                if cycle_complete {
                    self.sample_count += 1;
                    self.seen_in_cycle = [false; 3];
                }
                Some(StreamEvent::Reading {
                    imu,
                    kind: SensorKind::Gyro,
                    sample_index,
                    values,
                    cycle_complete,
                })
            }
            ParsedLine::StatusMessage(msg) => {
                // Startup/error banner indicates MCU init/reset; invalidate pending gyro pairing.
                self.last_sensor = None;
                Some(StreamEvent::StatusMessage(msg))
            }
            ParsedLine::Ignored => {
                // Any non-empty malformed line breaks the accel -> gyro pairing so a later
                // gyro line cannot be misrouted to an earlier IMU.
                if !raw.trim().is_empty() {
                    self.last_sensor = None;
                }
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_exact_stm32_packet_format() {
        let mut parser = StreamParser::new();
        let lines = [
            "IAM: X: -0.012345 g Y: 0.002345 g Z: 1.000123 g\r\n",
            "Xgyro: 0.123456 dps Ygyro: -0.654321 dps Zgyro: 0.000000 dps\r\n",
            "BMI: X: 0.050000 g Y: -0.040000 g Z: 0.998000 g\r\n",
            "Xgyro: -1.250000 dps Ygyro: 2.500000 dps Zgyro: -0.100000 dps\r\n",
            "LSM: X: 0.003904 g Y: -0.007808 g Z: 1.003328 g\r\n",
            "Xgyro: 0.140000 dps Ygyro: -0.280000 dps Zgyro: 0.420000 dps\r\n",
        ];

        let events: Vec<StreamEvent> = lines
            .iter()
            .filter_map(|line| parser.feed_line(line))
            .collect();

        assert_eq!(events.len(), 6);
        assert_eq!(parser.sample_count(), 2);

        assert_eq!(
            events[0],
            StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 1,
                values: Vec3::new(-0.012345, 0.002345, 1.000123),
                cycle_complete: false,
            }
        );
        assert_eq!(
            events[1],
            StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Gyro,
                sample_index: 1,
                values: Vec3::new(0.123456, -0.654321, 0.0),
                cycle_complete: false,
            }
        );
        assert_eq!(
            events[5],
            StreamEvent::Reading {
                imu: ImuId::Lsm,
                kind: SensorKind::Gyro,
                sample_index: 1,
                values: Vec3::new(0.14, -0.28, 0.42),
                cycle_complete: true,
            }
        );

        // Next cycle gets sample_index = 2
        let next = parser.feed_line("IAM: X: 0.0 g Y: 0.0 g Z: 1.0 g\n");
        assert_eq!(
            next,
            Some(StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 2,
                values: Vec3::new(0.0, 0.0, 1.0),
                cycle_complete: false,
            })
        );
    }

    #[test]
    fn ignores_stray_gyro_and_corrupt_lines() {
        let mut parser = StreamParser::new();

        // Stray gyro before any accel
        assert_eq!(
            parser.feed_line("Xgyro: 1.0 dps Ygyro: 2.0 dps Zgyro: 3.0 dps\r\n"),
            None
        );

        // NaN / Inf values rejected
        assert_eq!(
            parser.feed_line("IAM: X: NaN g Y: 0.0 g Z: 1.0 g\r\n"),
            None
        );
        assert_eq!(
            parser.feed_line("IAM: X: inf g Y: 0.0 g Z: 1.0 g\r\n"),
            None
        );

        // Partial/garbled UART line
        assert_eq!(parser.feed_line("IAM: X: 0.12 g Y: 0.34"), None);
        assert_eq!(parser.feed_line("garbage bytes \0\x01"), None);
        assert_eq!(parser.feed_line("   \r\n"), None);

        // Valid accel followed by two gyros -> second gyro must be ignored
        assert!(
            parser
                .feed_line("IAM: X: 1.0 g Y: 2.0 g Z: 3.0 g\n")
                .is_some()
        );
        assert!(
            parser
                .feed_line("Xgyro: 1.0 dps Ygyro: 2.0 dps Zgyro: 3.0 dps\n")
                .is_some()
        );
        assert_eq!(
            parser.feed_line("Xgyro: 4.0 dps Ygyro: 5.0 dps Zgyro: 6.0 dps\n"),
            None
        );
    }

    #[test]
    fn recognizes_stm32_startup_messages() {
        let mut parser = StreamParser::new();
        for msg in [
            "ACC IAM found\r\n",
            "BMI ACC found and configured\r\n",
            "LSM6DSV found and resetting\r\n",
            "Accel error\r\n",
            "BMI Accel error\r\n",
            "LSM6DSV error\r\n",
        ] {
            let ev = parser.feed_line(msg);
            assert_eq!(ev, Some(StreamEvent::StatusMessage(msg.trim().to_string())));
        }
    }

    #[test]
    fn invalidate_pending_gyro_clears_pairing_without_resetting_cycle_tracking() {
        let mut parser = StreamParser::new();

        // Cycle 1: IAM accel sets pending gyro and marks IAM seen in cycle 1
        assert_eq!(
            parser.feed_line("IAM: X: 0.1 g Y: 0.2 g Z: 1.0 g\r\n"),
            Some(StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 1,
                values: Vec3::new(0.1, 0.2, 1.0),
                cycle_complete: false,
            })
        );

        parser.invalidate_pending_gyro();

        // Orphaned gyro must be dropped instead of misrouted to IAM
        assert_eq!(
            parser.feed_line("Xgyro: 9.0 dps Ygyro: 8.0 dps Zgyro: 7.0 dps\r\n"),
            None
        );

        // Next IAM accel must still advance sample_count to 2 because seen_in_cycle was preserved
        assert_eq!(
            parser.feed_line("IAM: X: 0.3 g Y: 0.4 g Z: 1.0 g\r\n"),
            Some(StreamEvent::Reading {
                imu: ImuId::Iam,
                kind: SensorKind::Accel,
                sample_index: 2,
                values: Vec3::new(0.3, 0.4, 1.0),
                cycle_complete: false,
            })
        );
        assert_eq!(parser.sample_count(), 2);
    }
}
