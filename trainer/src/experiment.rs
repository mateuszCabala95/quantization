//! Infrastructure shared by the `trainer`, `prune_experiment` and
//! `quantize_experiment` binaries: data loaders, evaluation, latency and size
//! measurements, checkpoint and JSON output, and console tables.

use std::fmt;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use burn::data::dataloader::{DataLoader, DataLoaderBuilder};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::prelude::{Device, Tensor};
use model_core::FashionMnistBatch;
use model_core::model::TeacherCNN;
use serde::Serialize;

use crate::batcher::FashionMnistBatcher;
use crate::constants::{
    BATCH_SIZE, LATENCY_MEASURED_RUNS, LATENCY_WARMUP_RUNS, SEED, TEST_IMAGES_FILE,
    TEST_LABELS_FILE, TRAIN_IMAGES_FILE, TRAIN_LABELS_FILE, WORKERS, ZSTD_LEVEL,
};
use crate::dataset::FashionMnistDataset;

/// Data loader over Fashion-MNIST batches, as consumed by Burn's training API.
pub type BatchLoader = Arc<dyn DataLoader<FashionMnistBatch>>;

// --- Data ---------------------------------------------------------------------

fn load_split(data_dir: &Path, images: &str, labels: &str) -> Result<FashionMnistDataset> {
    FashionMnistDataset::new(data_dir.join(images), data_dir.join(labels)).with_context(|| {
        format!(
            "cannot load Fashion-MNIST split {images} from {}",
            data_dir.display()
        )
    })
}

/// Training split (60 000 images), reshuffled every epoch from the fixed [`SEED`].
pub fn train_loader(data_dir: &Path) -> Result<BatchLoader> {
    let dataset = load_split(data_dir, TRAIN_IMAGES_FILE, TRAIN_LABELS_FILE)?;
    Ok(DataLoaderBuilder::new(FashionMnistBatcher::new())
        .batch_size(BATCH_SIZE)
        .shuffle(SEED)
        .num_workers(WORKERS)
        .build(dataset))
}

/// Test split (10 000 images) in file order; it is also the validation split.
pub fn test_loader(data_dir: &Path) -> Result<BatchLoader> {
    let dataset = load_split(data_dir, TEST_IMAGES_FILE, TEST_LABELS_FILE)?;
    Ok(DataLoaderBuilder::new(FashionMnistBatcher::new())
        .batch_size(BATCH_SIZE)
        .num_workers(WORKERS)
        .build(dataset))
}

// --- Evaluation ---------------------------------------------------------------

/// Accuracy and mean cross-entropy loss over a data split.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvalMetrics {
    pub accuracy: f64,
    pub loss: f64,
}

impl EvalMetrics {
    /// Rejects NaN and infinite metrics, which would otherwise be stored silently.
    pub fn ensure_finite(self) -> Result<Self> {
        if !self.accuracy.is_finite() || !self.loss.is_finite() {
            bail!(
                "Validation metrics are not finite: accuracy={}, loss={}",
                self.accuracy,
                self.loss
            );
        }
        Ok(self)
    }
}

/// Evaluates an arbitrary forward function (`images -> logits`) on a data split.
///
/// The loss is the sample-weighted mean of the per-batch cross-entropy, so a
/// smaller final batch does not skew it.
pub fn evaluate_with<F>(forward: F, dataloader: BatchLoader, device: &Device) -> Result<EvalMetrics>
where
    F: Fn(Tensor<4>) -> Tensor<2>,
{
    let mut total_loss = 0.0;
    let mut correct = 0usize;
    let mut total = 0usize;
    let loss_fn = CrossEntropyLossConfig::new().init(device);

    for batch in dataloader.iter() {
        let batch = batch?;
        let images = batch.images.to_device(device);
        let targets = batch.targets.to_device(device);

        let logits = forward(images);
        let loss = loss_fn.forward(logits.clone(), targets.clone());
        let predictions = logits.argmax(1).squeeze::<1>();
        correct += predictions
            .equal(targets.clone())
            .int()
            .sum()
            .into_scalar::<i64>() as usize;

        let batch_size = targets.dims()[0];
        total_loss += loss.into_scalar::<f32>() as f64 * batch_size as f64;
        total += batch_size;
    }

    if total == 0 {
        bail!("Data loader produced no samples");
    }
    Ok(EvalMetrics {
        accuracy: correct as f64 / total as f64,
        loss: total_loss / total as f64,
    })
}

/// Evaluates the teacher in validation mode.
///
/// `valid()` is taken per batch: besides stripping autodiff it clears the
/// module-owned training flags in Burn 0.22.1, so dropout is inactive even
/// when the caller passes a model that is still in training mode.
pub fn evaluate(
    model: &TeacherCNN,
    dataloader: BatchLoader,
    device: &Device,
) -> Result<EvalMetrics> {
    evaluate_with(|images| model.valid().forward(images), dataloader, device)
}

/// Mean wall-clock time, in milliseconds, of one full [`evaluate`] pass.
///
/// This is end-to-end latency: data loading, loss and the GPU->CPU readbacks
/// of `evaluate` are all included, not only the forward pass.
pub fn measure_latency(
    model: &TeacherCNN,
    dataloader: BatchLoader,
    device: &Device,
) -> Result<f64> {
    for _ in 0..LATENCY_WARMUP_RUNS {
        evaluate(model, dataloader.clone(), device)?;
    }

    let mut elapsed = Duration::ZERO;
    for _ in 0..LATENCY_MEASURED_RUNS {
        let start = Instant::now();
        evaluate(model, dataloader.clone(), device)?;
        elapsed += start.elapsed();
    }
    Ok(elapsed.as_secs_f64() * 1000.0 / LATENCY_MEASURED_RUNS as f64)
}

// --- Checkpoints and files ----------------------------------------------------

/// Loads a checkpoint into a freshly initialized module.
///
/// Burn appends `.bpk` when `path` has no extension.
pub fn load_model<M: Module>(model: M, path: &Path) -> Result<M> {
    model
        .try_load_file(path)
        .map_err(|error| anyhow::anyhow!("cannot load checkpoint {}: {error}", path.display()))
}

/// Loads a `TeacherCNN` checkpoint onto `device`.
pub fn load_teacher(path: &Path, device: &Device) -> Result<TeacherCNN> {
    load_model(TeacherCNN::init(device), path)
}

/// Saves a module as a Burn record; `path` keeps its own extension if it has one.
pub fn save_model<M: Module>(model: &M, path: &Path) -> Result<()> {
    model
        .clone()
        .save_file(path)
        .map_err(|error| anyhow::anyhow!("cannot save checkpoint {}: {error}", path.display()))
}

/// Size of a file on disk and after `zstd` compression.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileSizes {
    pub dense_bytes: u64,
    pub zstd_bytes: u64,
}

/// Measures a checkpoint as stored and after `zstd` at [`ZSTD_LEVEL`].
pub fn measure_file_sizes(path: &Path) -> Result<FileSizes> {
    let data = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
    let compressed = zstd::encode_all(data.as_slice(), ZSTD_LEVEL)
        .with_context(|| format!("cannot zstd-compress {}", path.display()))?;
    Ok(FileSizes {
        dense_bytes: data.len() as u64,
        zstd_bytes: compressed.len() as u64,
    })
}

/// Creates a directory together with its parents.
pub fn ensure_dir(path: &Path) -> Result<()> {
    fs::create_dir_all(path).with_context(|| format!("cannot create directory {}", path.display()))
}

/// Writes `value` as pretty-printed JSON.
pub fn write_json_pretty<T: Serialize + ?Sized>(path: &Path, value: &T) -> Result<()> {
    let json = serde_json::to_vec_pretty(value)
        .with_context(|| format!("cannot serialize {}", path.display()))?;
    fs::write(path, json).with_context(|| format!("cannot write {}", path.display()))
}

// --- Console tables -----------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Align {
    Left,
    Right,
}

/// Column of a [`ConsoleTable`]: header text, minimum width and alignment.
#[derive(Clone, Copy, Debug)]
pub struct Column {
    header: &'static str,
    width: usize,
    align: Align,
}

impl Column {
    pub const fn left(header: &'static str, width: usize) -> Self {
        Self {
            header,
            width,
            align: Align::Left,
        }
    }

    pub const fn right(header: &'static str, width: usize) -> Self {
        Self {
            header,
            width,
            align: Align::Right,
        }
    }

    fn write_cell(&self, f: &mut fmt::Formatter<'_>, cell: &str) -> fmt::Result {
        match self.align {
            Align::Left => write!(f, "{cell:<width$}", width = self.width),
            Align::Right => write!(f, "{cell:>width$}", width = self.width),
        }
    }
}

/// Fixed-width summary table printed at the end of an experiment.
///
/// Cells are padded to the column width and separated by a single space, which
/// reproduces `println!("{:<18} {:>10} ...")`-style layouts from one definition.
#[derive(Clone, Debug)]
pub struct ConsoleTable {
    columns: Vec<Column>,
    rows: Vec<Vec<String>>,
}

impl ConsoleTable {
    pub fn new(columns: impl Into<Vec<Column>>) -> Self {
        Self {
            columns: columns.into(),
            rows: Vec::new(),
        }
    }

    /// Appends a row; it must have exactly one cell per column.
    pub fn push_row(&mut self, cells: impl Into<Vec<String>>) {
        let cells = cells.into();
        assert_eq!(
            cells.len(),
            self.columns.len(),
            "table row has a different number of cells than the header"
        );
        self.rows.push(cells);
    }

    fn write_line<'a>(
        &self,
        f: &mut fmt::Formatter<'_>,
        cells: impl Iterator<Item = &'a str>,
    ) -> fmt::Result {
        for (index, (column, cell)) in self.columns.iter().zip(cells).enumerate() {
            if index > 0 {
                f.write_str(" ")?;
            }
            column.write_cell(f, cell)?;
        }
        Ok(())
    }
}

impl fmt::Display for ConsoleTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.write_line(f, self.columns.iter().map(|column| column.header))?;
        for row in &self.rows {
            f.write_str("\n")?;
            self.write_line(f, row.iter().map(String::as_str))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn console_table_matches_the_original_format_strings() {
        let mut table = ConsoleTable::new([
            Column::left("model", 18),
            Column::right("target%", 10),
            Column::right("latency_ms", 14),
        ]);
        table.push_row([
            "pruned_85".to_string(),
            format!("{:.1}%", 85.0),
            format!("{:.3}", 792.89887),
        ]);

        let expected = [
            format!("{:<18} {:>10} {:>14}", "model", "target%", "latency_ms"),
            format!("{:<18} {:>9.1}% {:>14.3}", "pruned_85", 85.0, 792.89887),
        ]
        .join("\n");
        assert_eq!(table.to_string(), expected);
    }

    #[test]
    fn console_table_keeps_cells_wider_than_the_column() {
        let mut table = ConsoleTable::new([Column::left("m", 3), Column::right("v", 2)]);
        table.push_row(["quant_int8".to_string(), "12345".to_string()]);
        assert_eq!(table.to_string(), "m    v\nquant_int8 12345");
    }

    #[test]
    #[should_panic(expected = "different number of cells")]
    fn console_table_rejects_rows_of_the_wrong_width() {
        let mut table = ConsoleTable::new([Column::left("a", 1), Column::left("b", 1)]);
        table.push_row(["only one".to_string()]);
    }

    #[test]
    fn non_finite_metrics_are_rejected() {
        let finite = EvalMetrics {
            accuracy: 0.5,
            loss: 1.0,
        };
        assert_eq!(finite.ensure_finite().unwrap(), finite);

        let nan_loss = EvalMetrics {
            accuracy: 0.5,
            loss: f64::NAN,
        };
        assert!(nan_loss.ensure_finite().is_err());
    }

    #[test]
    fn file_sizes_report_dense_and_zstd_bytes() {
        let path = std::env::temp_dir().join(format!("trainer_sizes_{}.bin", std::process::id()));
        fs::write(&path, vec![0u8; 4096]).unwrap();
        let sizes = measure_file_sizes(&path).unwrap();
        fs::remove_file(&path).unwrap();

        assert_eq!(sizes.dense_bytes, 4096);
        assert!(sizes.zstd_bytes > 0 && sizes.zstd_bytes < 4096);
    }

    #[test]
    fn missing_files_are_reported_with_their_path() {
        let path = Path::new("definitely/missing/checkpoint.mpk");
        let error = measure_file_sizes(path).unwrap_err();
        assert!(format!("{error:#}").contains("checkpoint.mpk"));
    }
}
