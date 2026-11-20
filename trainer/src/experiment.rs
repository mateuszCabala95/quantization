//! Shared evaluation helpers so every compression experiment (pruning,
//! quantization, ...) uses an identical measurement methodology.

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use burn::data::dataloader::{DataLoader, DataLoaderBuilder};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::prelude::Device;
use model_core::FashionMnistBatch;
use model_core::model::TeacherCNN;

use crate::batcher::FashionMnistBatcher;
use crate::constants::{BATCH_SIZE, WORKERS};
use crate::dataset::FashionMnistDataset;

pub fn test_loader(data_dir: &Path) -> Arc<dyn DataLoader<FashionMnistBatch>> {
    let dataset = FashionMnistDataset::new(
        data_dir.join("t10k-images-idx3-ubyte"),
        data_dir.join("t10k-labels-idx1-ubyte"),
    )
    .expect("Cannot find Fashion-MNIST test set");
    DataLoaderBuilder::new(FashionMnistBatcher::new())
        .batch_size(BATCH_SIZE)
        .num_workers(WORKERS)
        .build(dataset)
}

/// Returns `(accuracy, mean cross-entropy loss)` over the whole loader.
pub fn evaluate(
    model: &TeacherCNN,
    dataloader: Arc<dyn DataLoader<FashionMnistBatch>>,
    device: &Device,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let mut total_loss = 0.0;
    let mut correct = 0usize;
    let mut total = 0usize;
    let loss_fn = CrossEntropyLossConfig::new().init(device);

    for batch in dataloader.iter() {
        let batch = batch?;
        let images = batch.images.to_device(device);
        let targets = batch.targets.to_device(device);
        let logits = model.valid().forward(images);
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
        return Err("Test data loader produced no samples".into());
    }
    Ok((correct as f64 / total as f64, total_loss / total as f64))
}

/// Mean wall-clock time (ms) of a full pass over the loader: 10 warm-up
/// passes followed by 10 timed passes.
pub fn measure_latency(
    model: &TeacherCNN,
    dataloader: Arc<dyn DataLoader<FashionMnistBatch>>,
    device: &Device,
) -> f64 {
    for _ in 0..10 {
        let _ = evaluate(model, dataloader.clone(), device);
    }

    let mut elapsed = Duration::ZERO;
    for _ in 0..10 {
        let start = Instant::now();
        let _ = evaluate(model, dataloader.clone(), device);
        elapsed += start.elapsed();
    }
    elapsed.as_secs_f64() * 1000.0 / 10.0
}

/// Saves a Burn checkpoint and returns its size in bytes.
pub fn save_model(model: &TeacherCNN, path: &Path) -> u64 {
    model
        .clone()
        .save_file(path)
        .expect("Cannot save Burn checkpoint");
    fs::metadata(path).map(|metadata| metadata.len()).unwrap_or(0)
}
