//! Shared configuration: dataset layout, hyperparameters, measurement settings
//! and the locations of every artifact the binaries read or write.

use std::path::{Path, PathBuf};

// --- Fashion-MNIST (IDX files) ------------------------------------------------

pub const IMAGE_WIDTH: usize = 28;
pub const IMAGE_HEIGHT: usize = 28;
pub const IMAGE_SIZE: usize = IMAGE_WIDTH * IMAGE_HEIGHT; // 784
pub const PIXEL_MAX: f32 = 255.0;
pub const IDX_IMAGES_HEADER_SIZE: usize = 16;
pub const IDX_LABELS_HEADER_SIZE: usize = 8;
pub const NUM_CLASSES: usize = 10;

pub const TRAIN_IMAGES_FILE: &str = "train-images-idx3-ubyte";
pub const TRAIN_LABELS_FILE: &str = "train-labels-idx1-ubyte";
pub const TEST_IMAGES_FILE: &str = "t10k-images-idx3-ubyte";
pub const TEST_LABELS_FILE: &str = "t10k-labels-idx1-ubyte";

// --- Supervised training ------------------------------------------------------

pub const EPOCH_NUMBER: usize = 15;
pub const BATCH_SIZE: usize = 64;
pub const LEARNING_RATE: f64 = 3e-4;
pub const SEED: u64 = 4021;
pub const WORKERS: usize = 4;
/// L2 penalty of the Adam optimizer, used for training and for fine-tuning.
pub const WEIGHT_DECAY: f32 = 1e-4;

// --- Fine-tuning after pruning ------------------------------------------------

pub const FINE_TUNE_EPOCHS: usize = 4;
pub const FINE_TUNE_LEARNING_RATE: f64 = 1e-4;

// --- Measurements -------------------------------------------------------------

/// Full passes over the test set that are discarded before timing starts.
pub const LATENCY_WARMUP_RUNS: usize = 10;
/// Full passes over the test set that are averaged into the reported latency.
pub const LATENCY_MEASURED_RUNS: usize = 10;
/// `zstd` level used for the "compressed checkpoint" size.
pub const ZSTD_LEVEL: i32 = 3;

/// Layers whose raw weights are exported for the notebook's histograms.
pub const DISTRIBUTION_LAYERS: [&str; 2] = ["conv1", "linear1"];

// --- Artifacts of the `trainer` binary ------------------------------------------
//
// These are relative to the working directory on purpose: the `trainer` binary is
// run from the repository root and `GUIDE_ARTIFACT_DIR` is written verbatim into
// the `model_path` field of the experiment summaries.

pub const GUIDE_ARTIFACT_DIR: &str = "./artifacts/fashion_mnist_guide";
pub const EXPERIMENTS_CSV_PATH: &str = "./artifacts/fashion_mnist_guide/experiments_log.csv";
pub const TEACHER_MODEL_NAME: &str = "teacher_model";
pub const STUDENT_MODEL_NAME: &str = "student_model";
/// Extension Burn appends to a checkpoint path that has none.
pub const BURN_CHECKPOINT_EXTENSION: &str = "bpk";

// --- Artifacts of the experiment binaries ---------------------------------------
//
// These are anchored at the crate directory, so `prune_experiment` and
// `quantize_experiment` work from any working directory.

/// Directory holding the Fashion-MNIST IDX files (`trainer/data`).
pub fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("data")
}

/// Repository-level `artifacts` directory.
pub fn artifacts_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("artifacts")
}

/// `artifacts/checkpoints`: model files produced by the experiments.
pub fn checkpoints_dir() -> PathBuf {
    artifacts_dir().join("checkpoints")
}

/// `artifacts/metrics`: JSON results consumed by the notebook.
pub fn metrics_dir() -> PathBuf {
    artifacts_dir().join("metrics")
}

/// Trained FP32 teacher (extension resolved by Burn) that both experiments compress.
pub fn teacher_checkpoint_path() -> PathBuf {
    artifacts_dir()
        .join("fashion_mnist_guide")
        .join(TEACHER_MODEL_NAME)
}
