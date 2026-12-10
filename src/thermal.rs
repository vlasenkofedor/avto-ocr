use std::{fs, path::Path};

use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    Normal,
    Warm,
    Hot,
    Critical,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThermalStatus {
    pub soc_temp_c: Option<f32>,
    pub state: ThermalState,
}

/// Reads the highest `/sys/class/thermal/thermal_zone*/temp` value in Celsius.
pub fn read_thermal_status() -> ThermalStatus {
    let mut max_temp: Option<f32> = None;
    let base = Path::new("/sys/class/thermal");
    if let Ok(entries) = fs::read_dir(base) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if !name.to_string_lossy().starts_with("thermal_zone") {
                continue;
            }
            if let Ok(raw) = fs::read_to_string(entry.path().join("temp")) {
                if let Ok(mut val) = raw.trim().parse::<f32>() {
                    if val > 200.0 {
                        val /= 1000.0;
                    }
                    if (0.0..130.0).contains(&val) {
                        max_temp = Some(max_temp.map_or(val, |m| m.max(val)));
                    }
                }
            }
        }
    }
    let state = match max_temp {
        Some(t) if t >= 85.0 => ThermalState::Critical,
        Some(t) if t >= 75.0 => ThermalState::Hot,
        Some(t) if t >= 65.0 => ThermalState::Warm,
        _ => ThermalState::Normal,
    };
    ThermalStatus {
        soc_temp_c: max_temp.map(|t| (t * 10.0).round() / 10.0),
        state,
    }
}
