use eframe::egui;
use mems_plotter::app::MemsPlotterApp;

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Real-Time Sensor Data — MEMS 3-IMU Plotter")
            .with_inner_size([1200.0, 800.0])
            .with_min_inner_size([860.0, 620.0]),
        ..Default::default()
    };

    eframe::run_native(
        "MEMS Plotter",
        native_options,
        Box::new(|_cc| Ok(Box::new(MemsPlotterApp::new()))),
    )
}
