//! Bookkeeping for the `trainer` binary: the shared CSV log of experiment
//! results and the per-run JSON summary.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use serde::Serialize;

use crate::constants::{
    BATCH_SIZE, EPOCH_NUMBER, EXPERIMENTS_CSV_PATH, LEARNING_RATE, SEED, WORKERS,
};
use crate::experiment::{EvalMetrics, write_json_pretty};

const EXPERIMENTS_CSV_HEADER: &str =
    "timestamp,stage,model,method,config,accuracy,loss,eval_ms,size_kb";

// --- CSV log ------------------------------------------------------------------

/// One row of `experiments_log.csv`.
#[derive(Clone, Copy, Debug)]
pub struct ExperimentRecord<'a> {
    /// Pipeline stage, e.g. `baseline_f32`.
    pub stage: &'a str,
    /// Model name, e.g. `TeacherCNN`.
    pub model: &'a str,
    /// Compression method, `none` for a baseline.
    pub method: &'a str,
    /// Precision or method configuration, e.g. `f32`.
    pub config: &'a str,
    pub accuracy: f64,
    pub loss: f64,
    pub eval_ms: f64,
    pub size_kb: f64,
}

impl ExperimentRecord<'_> {
    fn csv_line(&self, timestamp: &str) -> String {
        format!(
            "{},{},{},{},{},{:.6},{:.6},{:.3},{:.2}",
            timestamp,
            csv_field(self.stage),
            csv_field(self.model),
            csv_field(self.method),
            csv_field(self.config),
            self.accuracy,
            self.loss,
            self.eval_ms,
            self.size_kb,
        )
    }
}

/// Appends `record` to [`EXPERIMENTS_CSV_PATH`], writing the header first when
/// the file is new or empty.
pub fn log_experiment_csv(record: &ExperimentRecord<'_>) -> Result<()> {
    append_experiment_csv(Path::new(EXPERIMENTS_CSV_PATH), record)
}

fn append_experiment_csv(path: &Path, record: &ExperimentRecord<'_>) -> Result<()> {
    let describe = || format!("cannot append to {}", path.display());

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(describe)?;
    }

    let needs_header = fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .with_context(describe)?;

    if needs_header {
        writeln!(file, "{EXPERIMENTS_CSV_HEADER}").with_context(describe)?;
    }
    writeln!(file, "{}", record.csv_line(&utc_timestamp())).with_context(describe)
}

/// Quotes a field only when it contains a separator, a quote or a line break.
fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

fn utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_utc(secs)
}

/// Formats seconds since the Unix epoch as `YYYY-MM-DDTHH:MM:SSZ`.
///
/// Implemented with Howard Hinnant's `civil_from_days` to avoid a date-time
/// dependency for a single timestamp column.
fn format_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hour, minute, second) = (rem / 3600, (rem % 3600) / 60, rem % 60);

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + if month <= 2 { 1 } else { 0 };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Size of a file in kibibytes (1024 B).
pub fn file_size_kb(path: impl AsRef<Path>) -> Result<f64> {
    let path = path.as_ref();
    let metadata = fs::metadata(path)
        .with_context(|| format!("cannot read the size of {}", path.display()))?;
    Ok(metadata.len() as f64 / 1024.0)
}

// --- JSON summary -------------------------------------------------------------

/// Hyperparameters of a supervised run, stored verbatim in the summary JSON.
#[derive(Clone, Debug, Serialize)]
pub struct Hyperparameters {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub optimizer: String,
    pub workers: usize,
    pub seed: u64,
}

impl Default for Hyperparameters {
    /// Adam with the values from [`crate::constants`], which the data loaders use too.
    fn default() -> Self {
        Self {
            epochs: EPOCH_NUMBER,
            batch_size: BATCH_SIZE,
            learning_rate: LEARNING_RATE,
            optimizer: "Adam".to_string(),
            workers: WORKERS,
            seed: SEED,
        }
    }
}

#[derive(Serialize)]
pub struct Results {
    pub training_time_seconds: f64,
    pub final_valid_accuracy: f64,
    pub final_valid_loss: f64,
}

#[derive(Serialize)]
pub struct ExperimentSummary {
    pub experiment_name: String,
    pub device: String,
    pub hyperparameters: Hyperparameters,
    pub results: Results,
    pub model_path: String,
}

/// Times a training run and writes `<artifact_dir>/<name>_<epochs>.json`.
pub struct ExperimentLogger {
    experiment_name: String,
    artifact_dir: PathBuf,
    hyperparameters: Hyperparameters,
    device_info: String,
    start_time: Option<Instant>,
}

impl ExperimentLogger {
    pub fn new(
        experiment_name: impl Into<String>,
        artifact_dir: impl Into<PathBuf>,
        hyperparameters: Hyperparameters,
        device_info: impl Into<String>,
    ) -> Self {
        Self {
            experiment_name: experiment_name.into(),
            artifact_dir: artifact_dir.into(),
            hyperparameters,
            device_info: device_info.into(),
            start_time: None,
        }
    }

    /// Starts the clock behind `training_time_seconds`.
    pub fn start(&mut self) {
        self.start_time = Some(Instant::now());
    }

    /// Writes the summary; the elapsed time covers everything since [`start`](Self::start).
    pub fn complete_and_save(&self, model_relative_path: &str, valid: EvalMetrics) -> Result<()> {
        if !valid.accuracy.is_finite() || !valid.loss.is_finite() {
            bail!(
                "Validation metrics must be finite: accuracy={}, loss={}",
                valid.accuracy,
                valid.loss
            );
        }

        let elapsed = self
            .start_time
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);

        let summary = ExperimentSummary {
            experiment_name: self.experiment_name.clone(),
            device: self.device_info.clone(),
            hyperparameters: self.hyperparameters.clone(),
            results: Results {
                training_time_seconds: elapsed,
                final_valid_accuracy: valid.accuracy,
                final_valid_loss: valid.loss,
            },
            model_path: model_relative_path.to_string(),
        };

        fs::create_dir_all(&self.artifact_dir)
            .with_context(|| format!("cannot create {}", self.artifact_dir.display()))?;
        let json_path = self.artifact_dir.join(format!(
            "{}_{}.json",
            self.experiment_name, self.hyperparameters.epochs
        ));
        write_json_pretty(&json_path, &summary)?;

        println!("Valid Accuracy : {:.2}%", valid.accuracy * 100.0);
        println!("Valid Loss     : {:.4}", valid.loss);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_timestamps_are_iso_8601() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(946_684_800), "2000-01-01T00:00:00Z");
        // Leap day.
        assert_eq!(format_utc(1_709_210_096), "2024-02-29T12:34:56Z");
    }

    #[test]
    fn csv_fields_are_quoted_only_when_needed() {
        assert_eq!(csv_field("baseline_f32"), "baseline_f32");
        assert_eq!(csv_field("a,b"), "\"a,b\"");
        assert_eq!(csv_field("say \"hi\""), "\"say \"\"hi\"\"\"");
    }

    #[test]
    fn csv_line_matches_the_existing_log_format() {
        let record = ExperimentRecord {
            stage: "baseline_f32",
            model: "StudentCNN",
            method: "none",
            config: "f32",
            accuracy: 0.9051,
            loss: 0.2664449,
            eval_ms: 849.0184,
            size_kb: 809.539,
        };
        assert_eq!(
            record.csv_line("2026-11-17T14:54:09Z"),
            "2026-11-17T14:54:09Z,baseline_f32,StudentCNN,none,f32,0.905100,0.266445,849.018,809.54"
        );
    }

    #[test]
    fn csv_header_is_written_once() {
        let path = std::env::temp_dir().join(format!("trainer_log_{}.csv", std::process::id()));
        let _ = fs::remove_file(&path);
        let record = ExperimentRecord {
            stage: "baseline_f32",
            model: "TeacherCNN",
            method: "none",
            config: "f32",
            accuracy: 0.8644,
            loss: 0.3668,
            eval_ms: 800.0,
            size_kb: 9368.54,
        };

        append_experiment_csv(&path, &record).unwrap();
        append_experiment_csv(&path, &record).unwrap();
        let contents = fs::read_to_string(&path).unwrap();
        fs::remove_file(&path).unwrap();

        let lines: Vec<&str> = contents.lines().collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], EXPERIMENTS_CSV_HEADER);
        assert!(
            lines[1]
                .ends_with(",baseline_f32,TeacherCNN,none,f32,0.864400,0.366800,800.000,9368.54")
        );
    }

    #[test]
    fn summary_json_keeps_its_keys_and_order() {
        let summary = ExperimentSummary {
            experiment_name: "teacher_cnn_adam".to_string(),
            device: "Device".to_string(),
            // Spelled out so the test does not depend on the tunable constants.
            hyperparameters: Hyperparameters {
                epochs: 15,
                batch_size: 64,
                learning_rate: 3e-4,
                optimizer: "Adam".to_string(),
                workers: 4,
                seed: 4021,
            },
            results: Results {
                training_time_seconds: 1.5,
                final_valid_accuracy: 0.8644,
                final_valid_loss: 0.25,
            },
            model_path: "./artifacts/fashion_mnist_guide/teacher_model".to_string(),
        };
        let expected = r#"{
  "experiment_name": "teacher_cnn_adam",
  "device": "Device",
  "hyperparameters": {
    "epochs": 15,
    "batch_size": 64,
    "learning_rate": 0.0003,
    "optimizer": "Adam",
    "workers": 4,
    "seed": 4021
  },
  "results": {
    "training_time_seconds": 1.5,
    "final_valid_accuracy": 0.8644,
    "final_valid_loss": 0.25
  },
  "model_path": "./artifacts/fashion_mnist_guide/teacher_model"
}"#;
        assert_eq!(serde_json::to_string_pretty(&summary).unwrap(), expected);
    }
}
