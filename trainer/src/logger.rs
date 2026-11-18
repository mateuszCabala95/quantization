use std::fs;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use serde::Serialize;

pub const EXPERIMENTS_CSV_PATH: &str = "./artifacts/fashion_mnist_guide/experiments_log.csv";
const EXPERIMENTS_CSV_HEADER: &str = "timestamp,stage,model,method,config,accuracy,loss,eval_ms,size_kb";

fn utc_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (hour, minute, second) = (rem / 3600, (rem % 3600) / 60, rem % 60);

    // Howard Hinnant's civil_from_days.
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

fn csv_field(value: &str) -> String {
    if value.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", value.replace('"', "\"\""))
    } else {
        value.to_string()
    }
}

pub fn file_size_kb(path: impl AsRef<Path>) -> f64 {
    fs::metadata(path)
        .map(|m| m.len() as f64 / 1024.0)
        .unwrap_or(0.0)
}

pub fn log_experiment_csv(
    stage: &str,
    model_name: &str,
    method: &str,
    precision_or_cfg: &str,
    accuracy: f64,
    loss: f64,
    eval_ms: f64,
    size_kb: f64,
) -> std::io::Result<()> {
    let path = Path::new(EXPERIMENTS_CSV_PATH);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let needs_header = fs::metadata(path).map(|m| m.len() == 0).unwrap_or(true);
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;

    if needs_header {
        writeln!(file, "{EXPERIMENTS_CSV_HEADER}")?;
    }

    writeln!(
        file,
        "{},{},{},{},{},{:.6},{:.6},{:.3},{:.2}",
        utc_timestamp(),
        csv_field(stage),
        csv_field(model_name),
        csv_field(method),
        csv_field(precision_or_cfg),
        accuracy,
        loss,
        eval_ms,
        size_kb,
    )
}

#[derive(Serialize)]
pub struct Hyperparameters {
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub optimizer: String,
    pub workers: usize,
    pub seed: u64,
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

pub struct ExperimentLogger {
    experiment_name: String,
    artifact_dir: String,
    hyperparameters: Hyperparameters,
    device_info: String,
    start_time: Option<Instant>,
}

impl ExperimentLogger {
    pub fn new(
        experiment_name: impl Into<String>,
        artifact_dir: impl Into<String>,
        epochs: usize,
        batch_size: usize,
        learning_rate: f64,
        optimizer: impl Into<String>,
        workers: usize,
        seed: u64,
        device_info: impl Into<String>,
    ) -> Self {
        Self {
            experiment_name: experiment_name.into(),
            artifact_dir: artifact_dir.into(),
            hyperparameters: Hyperparameters {
                epochs,
                batch_size,
                learning_rate,
                optimizer: optimizer.into(),
                workers,
                seed,
            },
            device_info: device_info.into(),
            start_time: None,
        }
    }

    pub fn start(&mut self) {
        self.start_time = Some(Instant::now());
    }

    pub fn complete_and_save(
        &self,
        model_relative_path: &str,
        valid_accuracy: f64,
        valid_loss: f64,
    ) -> Result<(), Box<dyn std::error::Error>> {
        if !valid_accuracy.is_finite() || !valid_loss.is_finite() {
            return Err(format!(
                "Validation metrics must be finite: accuracy={valid_accuracy}, loss={valid_loss}"
            )
            .into());
        }

        let elapsed = self
            .start_time
            .map(|t| t.elapsed().as_secs_f64())
            .unwrap_or(0.0);

        let summary = ExperimentSummary {
            experiment_name: self.experiment_name.clone(),
            device: self.device_info.clone(),
            hyperparameters: Hyperparameters {
                epochs: self.hyperparameters.epochs,
                batch_size: self.hyperparameters.batch_size,
                learning_rate: self.hyperparameters.learning_rate,
                optimizer: self.hyperparameters.optimizer.clone(),
                workers: self.hyperparameters.workers,
                seed: self.hyperparameters.seed,
            },
            results: Results {
                training_time_seconds: elapsed,
                final_valid_accuracy: valid_accuracy,
                final_valid_loss: valid_loss,
            },
            model_path: model_relative_path.to_string(),
        };

        let json_data = serde_json::to_string_pretty(&summary)?;
        let artifact_dir = std::path::Path::new(&self.artifact_dir);
        fs::create_dir_all(artifact_dir)?;
        let json_path = artifact_dir.join(format!(
            "{}_{}.json",
            self.experiment_name, self.hyperparameters.epochs
        ));
        let mut file = File::create(&json_path)?;
        file.write_all(json_data.as_bytes())?;

        println!("Valid Accuracy : {:.2}%", valid_accuracy * 100.0);
        println!("Valid Loss     : {:.4}", valid_loss);

        Ok(())
    }
}