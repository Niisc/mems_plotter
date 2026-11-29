use crate::allan::{AllanFit, AllanResult, compute_allan};
use crate::data::{DEFAULT_T_DATI, SensorStore};
use crate::periodogram::{PeriodogramMode, PeriodogramResult, compute_periodogram};
use crate::protocol::{ImuId, SensorKind};
use crate::serial_worker::{WorkerHandle, WorkerMessage, list_serial_ports};
use eframe::egui::{self, Color32, RichText, Stroke};
use egui_plot::{
    Corner, GridMark, HoverPosition, Legend, Line, LineStyle, Plot, PlotBounds, PlotPoints,
};
use std::sync::mpsc;
use std::time::{Duration, Instant};

const AXIS_NAMES: [&str; 3] = ["X", "Y", "Z"];
const AXIS_COLORS: [Color32; 3] = [
    Color32::from_rgb(220, 45, 45),  // Red   ('r')
    Color32::from_rgb(35, 175, 55),  // Green ('g')
    Color32::from_rgb(45, 110, 235), // Blue  ('b')
];

const COMMON_BAUD_RATES: [u32; 6] = [9600, 57600, 115200, 230400, 460800, 921600];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveTab {
    RealTime,
    Captured,
    Allan,
    Psd,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ConnectionState {
    Disconnected,
    Connected(String),
    Simulating(String),
    Error(String),
}

pub struct MemsPlotterApp {
    // Serial / simulator state
    available_ports: Vec<String>,
    port_name: String,
    baud_rate: u32,
    sim_period_ms: u64,
    conn_state: ConnectionState,
    worker: Option<WorkerHandle>,
    rx: Option<mpsc::Receiver<WorkerMessage>>,

    // Sensor data storage
    store: SensorStore,
    auto_scroll: bool,

    // Sampling period config (`T_dati = 0.101` in MATLAB)
    manual_t_dati: f64,
    use_measured_dt: bool,

    // Active view
    active_tab: ActiveTab,
    show_status_log: bool,
    export_feedback: Option<String>,
    /// Generation counters bumped on clear/reset so `egui_plot` resets stale zoomed bounds.
    rt_plot_gen: u64,
    acq_plot_gen: u64,

    // Allan parameters (matching `LAB_mems_plotter_allan.m` lines 290-330)
    allan_tau_min: f64,
    allan_auto_tau_max: bool,
    allan_manual_tau_max: f64,
    allan_n_tau: usize,
    allan_show_fit: bool,
    allan_show_table: bool,
    allan_cache: [[[AllanResult; 3]; 2]; 3],
    allan_computed_samples: usize,
    allan_last_compute: Option<Instant>,
    allan_dirty: bool,

    // PSD / Periodogram parameters (matching `f_periodogram_revAB.m`)
    psd_mode: PeriodogramMode,
    psd_remove_mean: bool,
    psd_cache: [[[PeriodogramResult; 3]; 2]; 3],
    psd_computed_samples: usize,
    psd_last_compute: Option<Instant>,
    psd_dirty: bool,
}

impl Default for MemsPlotterApp {
    fn default() -> Self {
        Self::new()
    }
}

impl MemsPlotterApp {
    pub fn new() -> Self {
        let available_ports = list_serial_ports();
        let default_port = available_ports.first().cloned().unwrap_or_else(|| {
            if cfg!(windows) {
                "COM5".to_string()
            } else {
                "/dev/ttyACM0".to_string()
            }
        });

        Self {
            available_ports,
            port_name: default_port,
            baud_rate: 115200,
            sim_period_ms: 101,
            conn_state: ConnectionState::Disconnected,
            worker: None,
            rx: None,

            store: SensorStore::new(),
            auto_scroll: true,

            manual_t_dati: DEFAULT_T_DATI,
            use_measured_dt: false,

            active_tab: ActiveTab::RealTime,
            show_status_log: false,
            export_feedback: None,
            rt_plot_gen: 0,
            acq_plot_gen: 0,

            allan_tau_min: 0.1,
            allan_auto_tau_max: true,
            allan_manual_tau_max: 2.0,
            allan_n_tau: 1000,
            allan_show_fit: true,
            allan_show_table: false,
            allan_cache: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| AllanResult::default()))
            }),
            allan_computed_samples: 0,
            allan_last_compute: None,
            allan_dirty: true,

            psd_mode: PeriodogramMode::Psd,
            psd_remove_mean: true,
            psd_cache: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| PeriodogramResult::default()))
            }),
            psd_computed_samples: 0,
            psd_last_compute: None,
            psd_dirty: true,
        }
    }

    fn effective_dt(&self) -> f64 {
        if self.use_measured_dt {
            self.store
                .measured_dt
                .filter(|dt| dt.is_finite() && *dt > 0.0)
                .unwrap_or(self.manual_t_dati)
        } else {
            self.manual_t_dati
        }
        .max(1e-6)
    }

    fn effective_fs(&self) -> f64 {
        1.0 / self.effective_dt()
    }

    fn effective_allan_tau_max(&self, n_samples: usize) -> f64 {
        if self.allan_auto_tau_max {
            // Matches MATLAB `time_s(end)/10` where `time_s = (1:N) * T_dati`
            let dt = self.effective_dt();
            ((n_samples as f64) * dt / 10.0).max(self.allan_tau_min)
        } else {
            self.allan_manual_tau_max.max(self.allan_tau_min)
        }
    }

    fn disconnect(&mut self) {
        if let Some(mut handle) = self.worker.take() {
            handle.stop();
        }
        self.rx = None;
        self.conn_state = ConnectionState::Disconnected;
    }

    fn connect_serial(&mut self, ctx: &egui::Context) {
        self.disconnect();
        let port = self.port_name.trim().to_string();
        if port.is_empty() {
            self.conn_state = ConnectionState::Error("Please specify a serial port.".to_string());
            return;
        }
        let (tx, rx) = mpsc::channel();
        let ctx_clone = ctx.clone();
        let handle = WorkerHandle::start_serial(port, self.baud_rate, tx, move || {
            ctx_clone.request_repaint();
        });
        self.worker = Some(handle);
        self.rx = Some(rx);
    }

    fn start_simulator(&mut self, ctx: &egui::Context) {
        self.disconnect();
        let (tx, rx) = mpsc::channel();
        let ctx_clone = ctx.clone();
        let handle = WorkerHandle::start_simulator(self.sim_period_ms, tx, move || {
            ctx_clone.request_repaint();
        });
        self.worker = Some(handle);
        self.rx = Some(rx);
    }

    fn drain_worker_messages(&mut self) {
        let mut disconnected = false;
        let mut just_completed = false;

        if let Some(rx) = &self.rx {
            while let Ok(msg) = rx.try_recv() {
                match msg {
                    WorkerMessage::Connected(info) => {
                        self.store.begin_session();
                        if info.starts_with("Simulator") {
                            self.conn_state = ConnectionState::Simulating(info);
                        } else {
                            self.conn_state = ConnectionState::Connected(info);
                        }
                    }
                    WorkerMessage::Event(ev, ts) => {
                        if self.store.ingest(ev, ts) {
                            just_completed = true;
                        }
                    }
                    WorkerMessage::Error(err) => {
                        self.conn_state = ConnectionState::Error(err);
                        disconnected = true;
                    }
                    WorkerMessage::Disconnected => {
                        if !matches!(self.conn_state, ConnectionState::Error(_)) {
                            self.conn_state = ConnectionState::Disconnected;
                        }
                        disconnected = true;
                    }
                }
            }
        }

        if disconnected {
            self.worker = None;
            self.rx = None;
        }

        if just_completed {
            self.allan_dirty = true;
            self.psd_dirty = true;
        }
    }

    fn recompute_allan(&mut self) {
        let fs = self.effective_fs();
        let tau_min = self.allan_tau_min;
        let n_tau = self.allan_n_tau;
        let target = self.store.n_sample_acquisition;

        for imu in ImuId::ALL {
            for kind in SensorKind::ALL {
                let ch = self.store.channel(imu, kind);
                let n = ch.acquired.len().min(target);
                let tau_max = self.effective_allan_tau_max(n);
                for axis in 0..3 {
                    let y = ch.acquired_axis_limited(axis, target);
                    self.allan_cache[imu.index()][kind.index()][axis] =
                        compute_allan(&y, fs, tau_min, tau_max, n_tau);
                }
            }
        }

        self.allan_computed_samples = self.store.max_acquired_samples();
        self.allan_last_compute = Some(Instant::now());
        self.allan_dirty = false;
    }

    fn recompute_psd(&mut self) {
        let fs = self.effective_fs();
        let mode = self.psd_mode;
        let remove_mean = self.psd_remove_mean;
        let target = self.store.n_sample_acquisition;

        for imu in ImuId::ALL {
            for kind in SensorKind::ALL {
                let ch = self.store.channel(imu, kind);
                for axis in 0..3 {
                    let y = ch.acquired_axis_limited(axis, target);
                    self.psd_cache[imu.index()][kind.index()][axis] =
                        compute_periodogram(&y, fs, mode, remove_mean);
                }
            }
        }

        self.psd_computed_samples = self.store.max_acquired_samples();
        self.psd_last_compute = Some(Instant::now());
        self.psd_dirty = false;
    }

    fn render_top_bar(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Serial Port:");

            egui::ComboBox::from_id_salt("serial_port_combo")
                .selected_text(&self.port_name)
                .width(140.0)
                .show_ui(ui, |ui| {
                    if self.available_ports.is_empty() {
                        ui.weak("No ports detected");
                    } else {
                        for port in &self.available_ports {
                            ui.selectable_value(&mut self.port_name, port.clone(), port);
                        }
                    }
                });

            ui.add(
                egui::TextEdit::singleline(&mut self.port_name)
                    .desired_width(110.0)
                    .hint_text("COM5 / /dev/ttyACM0"),
            );

            if ui
                .button("Refresh")
                .on_hover_text("Scan serial ports")
                .clicked()
            {
                self.available_ports = list_serial_ports();
                if self.port_name.trim().is_empty()
                    && let Some(first) = self.available_ports.first()
                {
                    self.port_name = first.clone();
                }
            }

            ui.label("Baud:");
            egui::ComboBox::from_id_salt("baud_rate_combo")
                .selected_text(format!("{}", self.baud_rate))
                .width(85.0)
                .show_ui(ui, |ui| {
                    for baud in COMMON_BAUD_RATES {
                        ui.selectable_value(&mut self.baud_rate, baud, format!("{baud}"));
                    }
                });

            let is_running = self.worker.is_some();
            if is_running {
                if ui.button("Disconnect / Stop").clicked() {
                    self.disconnect();
                }
            } else {
                if ui.button("Connect").clicked() {
                    self.connect_serial(ctx);
                }
                if ui
                    .button("Simulate STM32")
                    .on_hover_text("Generate synthetic 3-IMU UART packets matching main.c")
                    .clicked()
                {
                    self.start_simulator(ctx);
                }
                ui.add(
                    egui::DragValue::new(&mut self.sim_period_ms)
                        .range(5..=1000)
                        .suffix(" ms")
                        .prefix("Sim Δt: "),
                );
            }

            ui.separator();

            match &self.conn_state {
                ConnectionState::Disconnected => {
                    ui.label(RichText::new("● Disconnected").color(Color32::GRAY));
                }
                ConnectionState::Connected(info) => {
                    ui.label(
                        RichText::new(format!("● Connected ({info})"))
                            .color(Color32::from_rgb(40, 190, 70)),
                    );
                }
                ConnectionState::Simulating(info) => {
                    ui.label(
                        RichText::new(format!("● {info}")).color(Color32::from_rgb(70, 160, 240)),
                    );
                }
                ConnectionState::Error(err) => {
                    ui.label(
                        RichText::new(format!("● Error: {err}"))
                            .color(Color32::from_rgb(230, 70, 70)),
                    );
                }
            }
        });

        ui.separator();

        // Second row: tabs + acquisition parameters
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut self.active_tab, ActiveTab::RealTime, "1. Real-Time");
            ui.selectable_value(
                &mut self.active_tab,
                ActiveTab::Captured,
                "2. Captured Data",
            );
            if ui
                .selectable_value(&mut self.active_tab, ActiveTab::Allan, "3. Allan Deviation")
                .changed()
            {
                self.allan_dirty = true;
            }
            if ui
                .selectable_value(&mut self.active_tab, ActiveTab::Psd, "4. PSD / Periodogram")
                .changed()
            {
                self.psd_dirty = true;
            }

            ui.separator();

            ui.checkbox(&mut self.store.allan_enable, "Record")
                .on_hover_text("Capture samples into Allan/PSD buffers (allan_enable)");

            let mut target = self.store.n_sample_acquisition;
            if ui
                .add(
                    egui::DragValue::new(&mut target)
                        .range(10..=100_000)
                        .prefix("N_acq: "),
                )
                .changed()
            {
                self.store.n_sample_acquisition = target;
                self.allan_dirty = true;
                self.psd_dirty = true;
            }

            let min_acq = self.store.min_acquired_samples();
            let progress_color = if self.store.is_acquisition_complete() {
                Color32::from_rgb(40, 190, 70)
            } else {
                Color32::from_rgb(220, 170, 40)
            };
            ui.label(
                RichText::new(format!("{min_acq}/{}", self.store.n_sample_acquisition))
                    .color(progress_color)
                    .strong(),
            );

            if ui
                .button("Reset Capture")
                .on_hover_text("Clear acquisition buffers and start a new capture")
                .clicked()
            {
                self.store.reset_acquisition();
                self.acq_plot_gen = self.acq_plot_gen.wrapping_add(1);
                self.allan_dirty = true;
                self.psd_dirty = true;
            }

            if ui
                .button("Clear All")
                .on_hover_text("Clear both live and acquired data")
                .clicked()
            {
                self.store.clear_data();
                self.rt_plot_gen = self.rt_plot_gen.wrapping_add(1);
                self.acq_plot_gen = self.acq_plot_gen.wrapping_add(1);
                self.allan_dirty = true;
                self.psd_dirty = true;
            }

            ui.separator();

            let mut dt_changed = false;
            if ui
                .add(
                    egui::DragValue::new(&mut self.manual_t_dati)
                        .speed(0.001)
                        .range(0.0001..=10.0)
                        .fixed_decimals(4)
                        .prefix("T_dati: ")
                        .suffix(" s"),
                )
                .changed()
            {
                dt_changed = true;
            }

            if ui
                .checkbox(&mut self.use_measured_dt, "Use measured Δt")
                .on_hover_text("Use actual measured cycle period instead of manual T_dati")
                .changed()
            {
                dt_changed = true;
            }

            if dt_changed {
                self.allan_dirty = true;
                self.psd_dirty = true;
            }

            ui.separator();

            if ui
                .add_enabled(min_acq > 0, egui::Button::new("Export CSV"))
                .on_hover_text(
                    "Save synchronized acquisition buffers to a non-overwriting CSV file",
                )
                .clicked()
            {
                let csv = self.store.export_acquisition_csv(self.effective_dt());
                let filename = next_csv_filename("mems_acquisition", "csv");
                match std::fs::write(&filename, csv) {
                    Ok(()) => {
                        self.export_feedback =
                            Some(format!("Saved {min_acq} samples to {filename}"));
                    }
                    Err(e) => {
                        self.export_feedback = Some(format!("CSV export failed: {e}"));
                    }
                }
            }
        });
    }

    fn render_realtime_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut self.store.max_samples)
                    .range(10..=5000)
                    .prefix("Window (max_samples): "),
            );
            ui.checkbox(&mut self.auto_scroll, "Auto-scroll X axis");
            ui.weak("Scroll/drag plots when auto-scroll is unchecked. Red=X, Green=Y, Blue=Z.");
        });
        ui.add_space(4.0);

        let avail = ui.available_size();
        let col_w = ((avail.x - 24.0) / 2.0).max(200.0);
        let row_h = ((avail.y - 24.0) / 3.0).max(140.0);

        let latest_x = self.store.latest_sample_index as f64;
        let max_samples = self.store.max_samples as f64;
        let rt_gen = self.rt_plot_gen;

        egui::ScrollArea::vertical()
            .id_salt("rt_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("realtime_3x2_grid")
                    .num_columns(2)
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        for imu in ImuId::ALL {
                            for kind in SensorKind::ALL {
                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    ui.strong(format!("{} {}", imu.short_name(), kind.name()));

                                    let ch = self.store.channel(imu, kind);
                                    let plot_id =
                                        format!("rt_{}_{}_{rt_gen}", imu.short_name(), kind.name());
                                    let mut plot = Plot::new(plot_id)
                                        .width(col_w)
                                        .height((row_h - 22.0).max(110.0))
                                        .legend(Legend::default().position(Corner::RightTop))
                                        .x_axis_label("Samples")
                                        .y_axis_label(kind.y_label_realtime());

                                    if self.auto_scroll {
                                        plot = plot
                                            .allow_drag(false)
                                            .allow_scroll(false)
                                            .allow_zoom(false);
                                    }

                                    plot.show(ui, |plot_ui| {
                                        let mut y_min = f64::INFINITY;
                                        let mut y_max = f64::NEG_INFINITY;

                                        let x_lo = if latest_x > max_samples {
                                            latest_x - max_samples
                                        } else {
                                            1.0
                                        };
                                        let x_hi = latest_x.max(max_samples);

                                        for axis in 0..3 {
                                            let points: PlotPoints<'_> = ch
                                                .live
                                                .iter()
                                                .filter(|(x, _)| {
                                                    !self.auto_scroll || *x >= x_lo - 1.0
                                                })
                                                .map(|(x, v)| {
                                                    let y = v.axis(axis);
                                                    if *x >= x_lo && y.is_finite() {
                                                        y_min = y_min.min(y);
                                                        y_max = y_max.max(y);
                                                    }
                                                    [*x, y]
                                                })
                                                .collect();

                                            plot_ui.line(
                                                Line::new(AXIS_NAMES[axis], points)
                                                    .color(AXIS_COLORS[axis]),
                                            );
                                        }

                                        if self.auto_scroll && latest_x > 0.0 {
                                            let (lo, hi) = if y_min.is_finite() && y_max.is_finite()
                                            {
                                                let span = y_max - y_min;
                                                let pad = if span > 0.0 {
                                                    (span * 0.12).max(1e-5)
                                                } else {
                                                    1e-3
                                                };
                                                (y_min - pad, y_max + pad)
                                            } else {
                                                (-1.0, 1.0)
                                            };
                                            plot_ui.set_plot_bounds(PlotBounds::from_min_max(
                                                [x_lo, lo],
                                                [x_hi, hi],
                                            ));
                                        }
                                    });
                                });
                            }
                            ui.end_row();
                        }
                    });
            });
    }

    fn render_captured_tab(&self, ui: &mut egui::Ui) {
        let min_acq = self.store.min_acquired_samples();
        let target = self.store.n_sample_acquisition;
        let acq_gen = self.acq_plot_gen;
        ui.horizontal(|ui| {
            ui.label(format!(
                "Captured acquisition buffers (Figures 10-15 in MATLAB) — {min_acq} / {target} samples recorded."
            ));
        });
        ui.add_space(4.0);

        let avail = ui.available_size();
        let col_w = ((avail.x - 24.0) / 2.0).max(200.0);
        let row_h = ((avail.y - 24.0) / 3.0).max(140.0);

        egui::ScrollArea::vertical()
            .id_salt("cap_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("captured_3x2_grid")
                    .num_columns(2)
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        for imu in ImuId::ALL {
                            for kind in SensorKind::ALL {
                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    let ch = self.store.channel(imu, kind);
                                    let slice = ch.acquired_slice(target);
                                    ui.strong(format!(
                                        "{} {} ({} samples)",
                                        imu.full_name(),
                                        kind.name(),
                                        slice.len()
                                    ));

                                    let plot_id = format!(
                                        "cap_{}_{}_{acq_gen}",
                                        imu.short_name(),
                                        kind.name()
                                    );
                                    Plot::new(plot_id)
                                        .width(col_w)
                                        .height((row_h - 22.0).max(110.0))
                                        .legend(Legend::default().position(Corner::RightTop))
                                        .x_axis_label("Sample [-]")
                                        .y_axis_label(kind.y_label_captured())
                                        .show(ui, |plot_ui| {
                                            for axis in 0..3 {
                                                let points: PlotPoints<'_> = slice
                                                    .iter()
                                                    .enumerate()
                                                    .map(|(i, v)| [(i + 1) as f64, v.axis(axis)])
                                                    .collect();
                                                plot_ui.line(
                                                    Line::new(AXIS_NAMES[axis], points)
                                                        .color(AXIS_COLORS[axis]),
                                                );
                                            }
                                        });
                                });
                            }
                            ui.end_row();
                        }
                    });
            });
    }

    fn render_allan_tab(&mut self, ui: &mut egui::Ui) {
        let current_max = self.store.max_acquired_samples();
        let throttle_elapsed = self
            .allan_last_compute
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(500));
        let became_populated = self.allan_computed_samples == 0 && current_max >= 4;
        if self.allan_dirty
            || became_populated
            || (current_max != self.allan_computed_samples && current_max >= 4 && throttle_elapsed)
        {
            self.recompute_allan();
        }

        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            if ui
                .add(
                    egui::DragValue::new(&mut self.allan_tau_min)
                        .speed(0.01)
                        .range(1e-4..=100.0)
                        .prefix("τ_min: ")
                        .suffix(" s"),
                )
                .changed()
            {
                changed = true;
            }

            if ui
                .checkbox(&mut self.allan_auto_tau_max, "Auto τ_max (T_total/10)")
                .changed()
            {
                changed = true;
            }

            if !self.allan_auto_tau_max
                && ui
                    .add(
                        egui::DragValue::new(&mut self.allan_manual_tau_max)
                            .speed(0.1)
                            .range(1e-3..=10_000.0)
                            .prefix("τ_max: ")
                            .suffix(" s"),
                    )
                    .changed()
            {
                changed = true;
            }

            if ui
                .add(
                    egui::DragValue::new(&mut self.allan_n_tau)
                        .range(10..=5000)
                        .prefix("n_τ: "),
                )
                .changed()
            {
                changed = true;
            }

            ui.checkbox(&mut self.allan_show_fit, "Overlay Fit");
            ui.checkbox(&mut self.allan_show_table, "Show Fit Table");

            if ui.button("Recompute").clicked() {
                changed = true;
            }

            ui.weak(format!("fs = {:.3} Hz", self.effective_fs()));
        });

        if changed {
            self.recompute_allan();
        }

        let any_allan_points = self
            .allan_cache
            .iter()
            .flatten()
            .flatten()
            .any(|r| r.tau.len() >= 2);
        if current_max >= 4 && !any_allan_points {
            ui.label(
                RichText::new(
                    "No valid τ range for current parameters — lower τ_min or acquire more samples.",
                )
                .color(Color32::from_rgb(220, 170, 40)),
            );
        }

        ui.add_space(4.0);

        if self.allan_show_table {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.strong("Allan Fit Coefficients: σ(τ) = m05·τ^(-0.5) + p0 + p05·τ^(+0.5)");
                egui::ScrollArea::vertical()
                    .id_salt("allan_fit_table_scroll")
                    .max_height(190.0)
                    .show(ui, |ui| {
                        egui::Grid::new("allan_fit_table")
                            .striped(true)
                            .spacing([14.0, 4.0])
                            .show(ui, |ui| {
                                ui.strong("Channel");
                                ui.strong("Axis");
                                ui.strong("m05 (RW)");
                                ui.strong("p0 (Bias)");
                                ui.strong("p05 (RRW)");
                                ui.strong("RMSE");
                                ui.end_row();

                                for imu in ImuId::ALL {
                                    for kind in SensorKind::ALL {
                                        for axis in 0..3 {
                                            let res =
                                                &self.allan_cache[imu.index()][kind.index()][axis];
                                            ui.label(format!(
                                                "{} {} [{}]",
                                                imu.short_name(),
                                                kind.name(),
                                                kind.unit()
                                            ));
                                            ui.label(
                                                RichText::new(AXIS_NAMES[axis])
                                                    .color(AXIS_COLORS[axis]),
                                            );
                                            if let Some(fit) = &res.fit {
                                                ui.monospace(format!("{:.4e}", fit.m05));
                                                ui.monospace(format!("{:.4e}", fit.p0));
                                                ui.monospace(format!("{:.4e}", fit.p05));
                                                ui.monospace(format!("{:.4e}", fit.rmse));
                                            } else {
                                                ui.weak("—");
                                                ui.weak("—");
                                                ui.weak("—");
                                                ui.weak("—");
                                            }
                                            ui.end_row();
                                        }
                                    }
                                }
                            });
                    });
            });
            ui.add_space(4.0);
        }

        let avail = ui.available_size();
        let col_w = ((avail.x - 24.0) / 2.0).max(200.0);
        let row_h = ((avail.y - 24.0) / 3.0).max(140.0);
        let acq_gen = self.acq_plot_gen;

        egui::ScrollArea::vertical()
            .id_salt("allan_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("allan_3x2_grid")
                    .num_columns(2)
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        for imu in ImuId::ALL {
                            for kind in SensorKind::ALL {
                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    ui.strong(format!(
                                        "{} {} — Allan Deviation",
                                        imu.short_name(),
                                        kind.name()
                                    ));

                                    let unit = kind.unit();
                                    let plot_id = format!(
                                        "allan_{}_{}_{acq_gen}",
                                        imu.short_name(),
                                        kind.name()
                                    );
                                    Plot::new(plot_id)
                                        .width(col_w)
                                        .height((row_h - 22.0).max(110.0))
                                        .legend(Legend::default().position(Corner::RightTop))
                                        .x_axis_label("Tau [s] (log10)")
                                        .y_axis_label(format!("Allan Deviation σ [{unit}] (log10)"))
                                        .x_axis_formatter(log10_axis_formatter)
                                        .y_axis_formatter(log10_axis_formatter)
                                        .label_formatter(move |pos| {
                                            let (name, pt) = match pos {
                                                HoverPosition::NearDataPoint {
                                                    plot_name,
                                                    position,
                                                    ..
                                                } => (*plot_name, *position),
                                                HoverPosition::Elsewhere { position } => {
                                                    ("", *position)
                                                }
                                            };
                                            let tau = 10f64.powf(pt.x);
                                            let sig = 10f64.powf(pt.y);
                                            if name.is_empty() {
                                                Some(format!(
                                                    "τ = {} s\nσ = {sig:.4e} {unit}",
                                                    format_compact(tau)
                                                ))
                                            } else {
                                                Some(format!(
                                                    "{name}\nτ = {} s\nσ = {sig:.4e} {unit}",
                                                    format_compact(tau)
                                                ))
                                            }
                                        })
                                        .show(ui, |plot_ui| {
                                            for axis in 0..3 {
                                                let res = &self.allan_cache[imu.index()]
                                                    [kind.index()][axis];
                                                let points: PlotPoints<'_> = res
                                                    .tau
                                                    .iter()
                                                    .zip(res.sigma.iter())
                                                    .filter(|&(&t, &s)| t > 0.0 && s > 0.0)
                                                    .map(|(&t, &s)| [t.log10(), s.log10()])
                                                    .collect();

                                                plot_ui.line(
                                                    Line::new(AXIS_NAMES[axis], points)
                                                        .color(AXIS_COLORS[axis]),
                                                );

                                                if self.allan_show_fit
                                                    && let Some(fit) = &res.fit
                                                {
                                                    let fit_pts: PlotPoints<'_> =
                                                        filter_allan_fit_points(res, fit)
                                                            .into_iter()
                                                            .collect();
                                                    plot_ui.line(
                                                        Line::new(
                                                            format!("{} fit", AXIS_NAMES[axis]),
                                                            fit_pts,
                                                        )
                                                        .color(
                                                            AXIS_COLORS[axis].gamma_multiply(0.65),
                                                        )
                                                        .style(LineStyle::dashed_dense()),
                                                    );
                                                }
                                            }
                                        });
                                });
                            }
                            ui.end_row();
                        }
                    });
            });
    }

    fn render_psd_tab(&mut self, ui: &mut egui::Ui) {
        let current_max = self.store.max_acquired_samples();
        let throttle_elapsed = self
            .psd_last_compute
            .is_none_or(|t| t.elapsed() >= Duration::from_millis(500));
        let became_populated = self.psd_computed_samples == 0 && current_max >= 2;
        if self.psd_dirty
            || became_populated
            || (current_max != self.psd_computed_samples && current_max >= 2 && throttle_elapsed)
        {
            self.recompute_psd();
        }

        let mut changed = false;
        ui.horizontal_wrapped(|ui| {
            ui.label("Mode:");
            if ui
                .selectable_value(
                    &mut self.psd_mode,
                    PeriodogramMode::Psd,
                    PeriodogramMode::Psd.label(),
                )
                .changed()
            {
                changed = true;
            }
            if ui
                .selectable_value(
                    &mut self.psd_mode,
                    PeriodogramMode::Power,
                    PeriodogramMode::Power.label(),
                )
                .changed()
            {
                changed = true;
            }

            if ui
                .checkbox(&mut self.psd_remove_mean, "Subtract axis mean")
                .on_hover_text("Subtracts each axis's own mean (fixes MATLAB copy-paste bug)")
                .changed()
            {
                changed = true;
            }

            if ui.button("Recompute").clicked() {
                changed = true;
            }

            ui.weak(format!(
                "fs = {:.3} Hz | Symmetric Hanning window (f_periodogram_revAB)",
                self.effective_fs()
            ));
        });

        if changed {
            self.recompute_psd();
        }

        ui.add_space(4.0);

        let avail = ui.available_size();
        let col_w = ((avail.x - 24.0) / 2.0).max(200.0);
        let row_h = ((avail.y - 24.0) / 3.0).max(140.0);
        let mode = self.psd_mode;
        let acq_gen = self.acq_plot_gen;

        egui::ScrollArea::vertical()
            .id_salt("psd_scroll")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("psd_3x2_grid")
                    .num_columns(2)
                    .spacing([8.0, 8.0])
                    .show(ui, |ui| {
                        for imu in ImuId::ALL {
                            for kind in SensorKind::ALL {
                                ui.vertical(|ui| {
                                    ui.set_width(col_w);
                                    let unit = kind.unit();
                                    let rms_x = self.psd_cache[imu.index()][kind.index()][0].rms;
                                    let rms_y = self.psd_cache[imu.index()][kind.index()][1].rms;
                                    let rms_z = self.psd_cache[imu.index()][kind.index()][2].rms;
                                    ui.horizontal_wrapped(|ui| {
                                        ui.strong(format!("{} {}", imu.short_name(), kind.name()));
                                        ui.weak(format!(
                                            "RMS: X={rms_x:.2e} Y={rms_y:.2e} Z={rms_z:.2e} {unit}"
                                        ));
                                    });

                                    let plot_id = format!(
                                        "psd_{}_{}_{acq_gen}",
                                        imu.short_name(),
                                        kind.name()
                                    );
                                    let y_label = format!("{} (log10)", mode.y_label(unit));
                                    let val_unit = match mode {
                                        PeriodogramMode::Psd => format!("{unit}/√Hz"),
                                        PeriodogramMode::Power => format!("{unit}²"),
                                    };

                                    Plot::new(plot_id)
                                        .width(col_w)
                                        .height((row_h - 22.0).max(110.0))
                                        .legend(Legend::default().position(Corner::RightTop))
                                        .x_axis_label("f [Hz] (log10)")
                                        .y_axis_label(y_label)
                                        .x_axis_formatter(log10_axis_formatter)
                                        .y_axis_formatter(log10_axis_formatter)
                                        .label_formatter(move |pos| {
                                            let (name, pt) = match pos {
                                                HoverPosition::NearDataPoint {
                                                    plot_name,
                                                    position,
                                                    ..
                                                } => (*plot_name, *position),
                                                HoverPosition::Elsewhere { position } => {
                                                    ("", *position)
                                                }
                                            };
                                            let f = 10f64.powf(pt.x);
                                            let p = 10f64.powf(pt.y);
                                            if name.is_empty() {
                                                Some(format!(
                                                    "f = {} Hz\nPSD = {p:.4e} {val_unit}",
                                                    format_compact(f)
                                                ))
                                            } else {
                                                Some(format!(
                                                    "{name}\nf = {} Hz\nPSD = {p:.4e} {val_unit}",
                                                    format_compact(f)
                                                ))
                                            }
                                        })
                                        .show(ui, |plot_ui| {
                                            for axis in 0..3 {
                                                let res = &self.psd_cache[imu.index()]
                                                    [kind.index()][axis];
                                                let points: PlotPoints<'_> = res
                                                    .freqs
                                                    .iter()
                                                    .zip(res.values.iter())
                                                    .filter(|&(&f, &p)| f > 0.0 && p > 0.0)
                                                    .map(|(&f, &p)| [f.log10(), p.log10()])
                                                    .collect();

                                                plot_ui.line(
                                                    Line::new(AXIS_NAMES[axis], points)
                                                        .color(AXIS_COLORS[axis]),
                                                );
                                            }
                                        });
                                });
                            }
                            ui.end_row();
                        }
                    });
            });
    }

    fn render_bottom_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            ui.label(format!("Cycles: {}", self.store.completed_cycles));
            ui.separator();

            if let Some(dt) = self.store.measured_dt {
                ui.label(format!("Measured Δt: {dt:.4} s ({:.2} Hz)", 1.0 / dt));
            } else {
                ui.weak("Measured Δt: —");
            }

            if let Some((cycles, toc)) = self.store.first_window_elapsed {
                ui.separator();
                ui.label(format!("First {cycles} cycles: {toc:.2} s"));
            }

            if let Some(last_msg) = self.store.status_messages.back() {
                ui.separator();
                ui.label(format!("STM32: {last_msg}"));
            }

            if let Some(fb) = &self.export_feedback {
                ui.separator();
                ui.label(RichText::new(fb).color(Color32::from_rgb(70, 180, 230)));
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(
                    &mut self.show_status_log,
                    format!("STM32 Log ({})", self.store.status_messages.len()),
                );
            });
        });
    }
}

/// Filters log-log Allan fit overlay points to stay within a sensible band around the
/// observed positive `sigma` range (`[0.1 * min_sig, 10 * max_sig]`), preventing an
/// unconstrained 3-term fit that dips near zero from blowing up the log10 Y-axis auto-bounds.
fn filter_allan_fit_points(res: &AllanResult, fit: &AllanFit) -> Vec<[f64; 2]> {
    let mut min_sig = f64::INFINITY;
    let mut max_sig = 0.0_f64;
    for &s in &res.sigma {
        if s.is_finite() && s > 0.0 {
            min_sig = min_sig.min(s);
            max_sig = max_sig.max(s);
        }
    }
    if !min_sig.is_finite() || max_sig <= 0.0 {
        return Vec::new();
    }
    let y_lo = min_sig * 0.1;
    let y_hi = max_sig * 10.0;

    res.tau
        .iter()
        .filter_map(|&t| {
            let y = fit.eval(t);
            if t > 0.0 && y.is_finite() && y >= y_lo && y <= y_hi {
                Some([t.log10(), y.log10()])
            } else {
                None
            }
        })
        .collect()
}

/// Picks a non-clobbering filename (`stem.ext`, `stem_1.ext`, `stem_2.ext`, ...) in CWD.
fn next_csv_filename(stem: &str, ext: &str) -> String {
    let first = format!("{stem}.{ext}");
    if !std::path::Path::new(&first).exists() {
        return first;
    }
    for idx in 1..10_000u32 {
        let candidate = format!("{stem}_{idx}.{ext}");
        if !std::path::Path::new(&candidate).exists() {
            return candidate;
        }
    }
    first
}

/// Formats a positive number compactly (similar to printf `%.4g`).
fn format_compact(val: f64) -> String {
    if !val.is_finite() {
        return format!("{val}");
    }
    let abs = val.abs();
    if abs == 0.0 {
        "0".to_string()
    } else if (1e-3..1e4).contains(&abs) {
        if abs >= 100.0 {
            format!("{val:.1}")
        } else if abs >= 10.0 {
            format!("{val:.2}")
        } else if abs >= 1.0 {
            format!("{val:.3}")
        } else {
            format!("{val:.4}")
        }
    } else {
        format!("{val:.3e}")
    }
}

/// Formats log10 tick marks as human-readable `10^v` values for log-log plots.
fn log10_axis_formatter(mark: GridMark, _range: &std::ops::RangeInclusive<f64>) -> String {
    let val = 10f64.powf(mark.value);
    if !val.is_finite() {
        return String::new();
    }
    if (0.01..10_000.0).contains(&val) {
        if (val - val.round()).abs() < 1e-6 * val.max(1.0) && val >= 1.0 {
            format!("{:.0}", val.round())
        } else if val >= 1.0 {
            format!("{val:.2}")
        } else {
            format!("{val:.3}")
        }
    } else {
        format!("{val:.1e}")
    }
}

impl MemsPlotterApp {
    fn render_ui(&mut self, ui: &mut egui::Ui) {
        self.drain_worker_messages();
        let ctx = ui.ctx().clone();

        egui::Panel::top("top_controls").show(ui, |ui| {
            ui.add_space(2.0);
            self.render_top_bar(&ctx, ui);
            ui.add_space(2.0);
        });

        egui::Panel::bottom("bottom_status").show(ui, |ui| {
            self.render_bottom_bar(ui);
        });

        if self.show_status_log {
            egui::Window::new("STM32 Startup & Status Messages")
                .open(&mut self.show_status_log)
                .default_width(360.0)
                .show(&ctx, |ui| {
                    if self.store.status_messages.is_empty() {
                        ui.weak("No STM32 status messages received yet.");
                    } else {
                        egui::ScrollArea::vertical()
                            .max_height(240.0)
                            .show(ui, |ui| {
                                for msg in &self.store.status_messages {
                                    ui.monospace(msg);
                                }
                            });
                    }
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.label("Legend:");
                        for axis in 0..3 {
                            let (rect, _) = ui
                                .allocate_exact_size(egui::vec2(14.0, 10.0), egui::Sense::hover());
                            ui.painter().line_segment(
                                [rect.left_center(), rect.right_center()],
                                Stroke::new(2.0, AXIS_COLORS[axis]),
                            );
                            ui.label(AXIS_NAMES[axis]);
                        }
                    });
                });
        }

        egui::CentralPanel::default().show(ui, |ui| match self.active_tab {
            ActiveTab::RealTime => self.render_realtime_tab(ui),
            ActiveTab::Captured => self.render_captured_tab(ui),
            ActiveTab::Allan => self.render_allan_tab(ui),
            ActiveTab::Psd => self.render_psd_tab(ui),
        });
    }
}

impl eframe::App for MemsPlotterApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_ui(ui);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::StreamParser;

    fn run_frame(ctx: &egui::Context, app: &mut MemsPlotterApp) {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1200.0, 800.0),
            )),
            ..Default::default()
        };
        let mut output = ctx.run_ui(input, |ui| {
            app.render_ui(ui);
        });
        output.textures_delta.clear();
    }

    #[test]
    fn headless_ui_renders_all_tabs_empty_and_populated() {
        let ctx = egui::Context::default();
        let mut app = MemsPlotterApp::new();

        // 1. Render all tabs when empty (must not panic)
        for tab in [
            ActiveTab::RealTime,
            ActiveTab::Captured,
            ActiveTab::Allan,
            ActiveTab::Psd,
        ] {
            app.active_tab = tab;
            run_frame(&ctx, &mut app);
        }

        // 2. Feed 200 full STM32 cycles matching `main.c` format
        let mut parser = StreamParser::new();
        let t0 = Instant::now();
        for msg in [
            "ACC IAM found\r\n",
            "BMI ACC found and configured\r\n",
            "LSM6DSV found and resetting\r\n",
        ] {
            if let Some(ev) = parser.feed_line(msg) {
                app.store.ingest(ev, t0);
            }
        }

        for i in 0..200u64 {
            let t = t0 + Duration::from_millis(i * 101);
            let s = (i as f64 * 0.25).sin();
            let c = (i as f64 * 0.13).cos();
            let lines = [
                format!(
                    "IAM: X: {:.6} g Y: {:.6} g Z: {:.6} g\r\n",
                    0.01 * s,
                    0.02 * c,
                    1.0 + 0.005 * s
                ),
                format!(
                    "Xgyro: {:.6} dps Ygyro: {:.6} dps Zgyro: {:.6} dps\r\n",
                    0.5 * s,
                    -0.4 * c,
                    0.1 * s
                ),
                format!(
                    "BMI: X: {:.6} g Y: {:.6} g Z: {:.6} g\r\n",
                    0.02 * s,
                    -0.01 * c,
                    0.998 + 0.01 * c
                ),
                format!(
                    "Xgyro: {:.6} dps Ygyro: {:.6} dps Zgyro: {:.6} dps\r\n",
                    1.0 * s,
                    0.8 * c,
                    -0.2 * s
                ),
                format!(
                    "LSM: X: {:.6} g Y: {:.6} g Z: {:.6} g\r\n",
                    0.03 * s,
                    0.03 * c,
                    1.004 + 0.02 * s
                ),
                format!(
                    "Xgyro: {:.6} dps Ygyro: {:.6} dps Zgyro: {:.6} dps\r\n",
                    2.0 * s,
                    -1.5 * c,
                    0.3 * s
                ),
            ];
            for line in lines {
                if let Some(ev) = parser.feed_line(&line) {
                    app.store.ingest(ev, t);
                }
            }
        }
        assert!(app.store.is_acquisition_complete());

        // 3. Render all tabs + log window + fit table + narrow viewport + both PSD modes + auto_scroll off
        app.show_status_log = true;
        app.allan_show_table = true;
        for tab in [
            ActiveTab::RealTime,
            ActiveTab::Captured,
            ActiveTab::Allan,
            ActiveTab::Psd,
        ] {
            app.active_tab = tab;
            run_frame(&ctx, &mut app);
        }

        // Narrow minimum viewport (860x620) must render cleanly without panics
        let narrow_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(860.0, 620.0),
            )),
            ..Default::default()
        };
        app.active_tab = ActiveTab::Psd;
        let mut narrow_out = ctx.run_ui(narrow_input, |ui| app.render_ui(ui));
        narrow_out.textures_delta.clear();

        app.active_tab = ActiveTab::RealTime;
        app.auto_scroll = false;
        run_frame(&ctx, &mut app);

        app.active_tab = ActiveTab::Psd;
        app.psd_mode = PeriodogramMode::Power;
        app.psd_dirty = true;
        run_frame(&ctx, &mut app);

        // Verify caches actually populated with valid data across all 18 axes
        for imu in ImuId::ALL {
            for kind in SensorKind::ALL {
                for axis in 0..3 {
                    let allan = &app.allan_cache[imu.index()][kind.index()][axis];
                    assert!(
                        !allan.tau.is_empty(),
                        "empty allan for {imu} {kind:?} axis {axis}"
                    );
                    assert!(
                        allan.fit.is_some(),
                        "missing allan fit for {imu} {kind:?} axis {axis}"
                    );

                    let psd = &app.psd_cache[imu.index()][kind.index()][axis];
                    assert_eq!(psd.freqs.len(), 101);
                    assert!(psd.rms.is_finite() && psd.rms > 0.0);
                }
            }
        }
    }

    #[test]
    fn allan_fit_filter_clamps_near_zero_crossings() {
        // Observed sigma around 1e-2, while unconstrained fit crosses zero near tau = 1.0
        let res = AllanResult {
            tau: vec![0.1, 0.5, 0.99999999, 1.0, 2.0],
            sigma: vec![0.02, 0.015, 0.01, 0.01, 0.012],
            fit: None,
        };
        let fit = AllanFit {
            m05: 0.0,
            p0: 0.02,
            p05: -0.02, // equals 0 at tau = 1.0, tiny positive at 0.99999999, negative at 2.0
            rmse: 0.01,
        };
        let pts = filter_allan_fit_points(&res, &fit);
        // Must exclude the near-zero point at tau=0.99999999 (which would be ~1e-10 -> log10 = -10)
        // and the zero/negative points at tau=1.0 and 2.0!
        assert!(!pts.is_empty());
        for pt in &pts {
            assert!(
                pt[1] >= (0.01 * 0.1_f64).log10() - 1e-12,
                "near-zero fit point escaped clamp: log10(y) = {}",
                pt[1]
            );
        }
    }
}
