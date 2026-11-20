use std::collections::HashMap;
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

use burn::data::dataloader::{DataLoader, DataLoaderBuilder};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamConfig, decay::WeightDecayConfig};
use burn::prelude::Device;
use burn::train::TrainStep;
use model_core::model::TeacherCNN;
use model_core::FashionMnistBatch;
use serde::Serialize;

use trainer::batcher::FashionMnistBatcher;
use trainer::constants::{BATCH_SIZE, SEED, WORKERS};
use trainer::dataset::FashionMnistDataset;
use trainer::pruning::{
    MaskEnforcer, MagnitudePruner, compute_global_threshold, compute_sparsity_report,
    weight_vector,
};

#[derive(Clone, Serialize)]
struct PruningResult {
    model_name: String,
    target_sparsity: f64,
    actual_global_sparsity: f64,
    layer_sparsity: HashMap<String, f64>,
    oneshot_accuracy: f64,
    oneshot_loss: f64,
    finetuned_accuracy: f64,
    finetuned_loss: f64,
    inference_latency_ms: f64,
    dense_mpk_bytes: u64,
    zstd_compressed_bytes: u64,
    theoretical_csr_bytes: u64,
}

#[derive(Serialize)]
struct WeightDistributionRecord {
    baseline_fp32: HashMap<String, Vec<f32>>,
    pruned_85_oneshot: HashMap<String, Vec<f32>>,
    pruned_85_finetuned: HashMap<String, Vec<f32>>,
}

fn train_loader(data_dir: &std::path::Path) -> Arc<dyn DataLoader<FashionMnistBatch>> {
    let dataset = FashionMnistDataset::new(
        data_dir.join("train-images-idx3-ubyte"),
        data_dir.join("train-labels-idx1-ubyte"),
    )
    .expect("Cannot find Fashion-MNIST training set");
    DataLoaderBuilder::new(FashionMnistBatcher::new())
        .batch_size(BATCH_SIZE)
        .shuffle(SEED)
        .num_workers(WORKERS)
        .build(dataset)
}

fn test_loader(data_dir: &std::path::Path) -> Arc<dyn DataLoader<FashionMnistBatch>> {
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

fn requested_targets() -> Vec<f32> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        if arg == "--target-sparsity" {
            let value = args
                .next()
                .expect("--target-sparsity requires a value such as 0.85");
            let target = value
                .parse::<f32>()
                .expect("--target-sparsity must be a number between 0 and 1");
            if !(0.0..=1.0).contains(&target) {
                panic!("--target-sparsity must be between 0 and 1");
            }
            return vec![target];
        }
    }
    vec![0.50, 0.75, 0.85, 0.90, 0.95]
}

fn evaluate(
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

fn measure_latency(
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

fn fine_tune(
    mut model: TeacherCNN,
    dataloader: Arc<dyn DataLoader<FashionMnistBatch>>,
    validation_loader: Arc<dyn DataLoader<FashionMnistBatch>>,
    train_device: &Device,
    eval_device: &Device,
    mask_enforcer: &mut MaskEnforcer,
) -> Result<TeacherCNN, Box<dyn std::error::Error>> {
    model = model.to_device(train_device).train();
    model = model.map(mask_enforcer);
    let mut optimizer = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(1e-4)))
        .init();

    for epoch in 1..=4 {
        let mut loss_sum = 0.0_f64;
        let mut batches = 0_usize;
        for batch in dataloader.iter() {
            let batch = batch?;
            let train_output = model.step(batch);
            loss_sum += train_output.item.loss.clone().into_scalar::<f32>() as f64;
            batches += 1;
            model = model.optimize(&mut optimizer, 1e-4_f64.into(), train_output.grads);
            model = model.map(mask_enforcer);
        }

        let validation_model = model.valid().to_device(eval_device);
        let (val_accuracy, _) = evaluate(&validation_model, validation_loader.clone(), eval_device)?;
        let sparsity = compute_sparsity_report(&validation_model);
        println!(
            "fine_tune epoch={} train_loss={:.6} val_accuracy={:.4} actual_sparsity={:.2}%",
            epoch,
            loss_sum / batches.max(1) as f64,
            val_accuracy,
            sparsity.global * 100.0,
        );
    }

    Ok(model)
}

fn save_model(model: &TeacherCNN, path: &std::path::Path) -> u64 {
    model
        .clone()
        .save_file(path)
        .expect("Cannot save pruned Burn checkpoint");
    fs::metadata(path)
        .map(|metadata| metadata.len())
        .unwrap_or(0)
}

fn theoretical_csr_bytes(sparsity: &trainer::pruning::SparsityReport) -> u64 {
    let conv1 = (64 * 1 * 2 * 2) as f64;
    let conv2 = (128 * 64 * 2 * 2) as f64;
    let linear1 = (512 * (6 * 6 * 128)) as f64;
    let linear2 = (10 * 512) as f64;

    let csr = |elements: f64, sparsity: f64, rows: f64| {
        let nnz = elements * (1.0 - sparsity);
        nnz * 8.0 + (rows + 1.0) * 4.0
    };

    (csr(conv1, sparsity.conv1, 64.0)
        + csr(conv2, sparsity.conv2, 128.0)
        + csr(linear1, sparsity.linear1, 512.0)
        + csr(linear2, sparsity.linear2, 10.0))
    .ceil() as u64
}

fn print_table(results: &[PruningResult]) {
    println!(
        "{:<18} {:>10} {:>10} {:>12} {:>12} {:>14} {:>12}",
        "model", "target%", "actual%", "oneshot_acc", "ft_acc", "latency_ms", "dense_bytes"
    );
    for result in results {
        println!(
            "{:<18} {:>9.1}% {:>9.2}% {:>12.4} {:>12.4} {:>14.3} {:>12}",
            result.model_name,
            result.target_sparsity * 100.0,
            result.actual_global_sparsity * 100.0,
            result.oneshot_accuracy,
            result.finetuned_accuracy,
            result.inference_latency_ms,
            result.dense_mpk_bytes,
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let artifact_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("artifacts");
    let checkpoint_dir = artifact_dir.join("checkpoints");
    let metrics_dir = artifact_dir.join("metrics");
    fs::create_dir_all(&checkpoint_dir)?;
    fs::create_dir_all(&metrics_dir)?;

    let eval_device = Device::default();
    let train_device = Device::default().autodiff();
    let baseline_path = artifact_dir
        .join("fashion_mnist_guide")
        .join("teacher_model");

    let baseline = TeacherCNN::init(&eval_device).load_file(&baseline_path);
    let test = test_loader(&data_dir);

    let (baseline_accuracy, baseline_loss) = evaluate(&baseline, test.clone(), &eval_device)?;
    let baseline_latency = measure_latency(&baseline, test.clone(), &eval_device);
    let baseline_dense_path = checkpoint_dir.join("baseline_fp32.mpk");
    let baseline_dense_bytes = save_model(&baseline, &baseline_dense_path);
    let baseline_dense_data = fs::read(&baseline_dense_path)?;
    let baseline_zstd_bytes =
        zstd::encode_all(baseline_dense_data.as_slice(), 3)?.len() as u64;
    let baseline_sparsity = compute_sparsity_report(&baseline);

    let mut results = Vec::new();
    results.push(PruningResult {
        model_name: "baseline_fp32".to_string(),
        target_sparsity: 0.0,
        actual_global_sparsity: baseline_sparsity.global,
        layer_sparsity: HashMap::from([
            ("conv1".to_string(), baseline_sparsity.conv1),
            ("conv2".to_string(), baseline_sparsity.conv2),
            ("linear1".to_string(), baseline_sparsity.linear1),
            ("linear2".to_string(), baseline_sparsity.linear2),
        ]),
        oneshot_accuracy: baseline_accuracy,
        oneshot_loss: baseline_loss,
        finetuned_accuracy: baseline_accuracy,
        finetuned_loss: baseline_loss,
        inference_latency_ms: baseline_latency,
        dense_mpk_bytes: baseline_dense_bytes,
        zstd_compressed_bytes: baseline_zstd_bytes,
        theoretical_csr_bytes: theoretical_csr_bytes(&baseline_sparsity),
    });

    let mut distribution_85_oneshot = None;
    let mut distribution_85_finetuned = None;

    for target in requested_targets() {
        let threshold = compute_global_threshold(&baseline, target);
        let mut pruner = MagnitudePruner::new(threshold);
        let oneshot = baseline.clone().map(&mut pruner);
        let (oneshot_accuracy, oneshot_loss) =
            evaluate(&oneshot, test.clone(), &eval_device)?;
        let report_oneshot = compute_sparsity_report(&oneshot);

        let mut mask_enforcer =
            MaskEnforcer::new(pruner.masks().clone());
        let finetuned = fine_tune(
            oneshot.clone(),
            train_loader(&data_dir),
            test.clone(),
            &train_device,
            &eval_device,
            &mut mask_enforcer,
        )?;
        let finetuned_plain = finetuned.valid().to_device(&eval_device);
        let (finetuned_accuracy, finetuned_loss) =
            evaluate(&finetuned_plain, test.clone(), &eval_device)?;
        let latency = measure_latency(&finetuned_plain, test.clone(), &eval_device);
        let report = compute_sparsity_report(&finetuned_plain);

        let percentage = (target * 100.0).round() as usize;
        let checkpoint_path =
            checkpoint_dir.join(format!("pruned_{percentage}_ft.mpk"));
        let dense_bytes = save_model(&finetuned_plain, &checkpoint_path);
        let dense_data = fs::read(&checkpoint_path)?;
        let zstd_bytes = zstd::encode_all(dense_data.as_slice(), 3)?.len() as u64;

        if target == 0.85 {
            distribution_85_oneshot = Some(HashMap::from([
                ("conv1".to_string(), weight_vector(&oneshot, "conv1")),
                ("linear1".to_string(), weight_vector(&oneshot, "linear1")),
            ]));
            distribution_85_finetuned = Some(HashMap::from([
                (
                    "conv1".to_string(),
                    weight_vector(&finetuned_plain, "conv1"),
                ),
                (
                    "linear1".to_string(),
                    weight_vector(&finetuned_plain, "linear1"),
                ),
            ]));
        }

        let _ = report_oneshot;
        results.push(PruningResult {
            model_name: format!("pruned_{percentage}"),
            target_sparsity: target as f64,
            actual_global_sparsity: report.global,
            layer_sparsity: HashMap::from([
                ("conv1".to_string(), report.conv1),
                ("conv2".to_string(), report.conv2),
                ("linear1".to_string(), report.linear1),
                ("linear2".to_string(), report.linear2),
            ]),
            oneshot_accuracy,
            oneshot_loss,
            finetuned_accuracy,
            finetuned_loss,
            inference_latency_ms: latency,
            dense_mpk_bytes: dense_bytes,
            zstd_compressed_bytes: zstd_bytes,
            theoretical_csr_bytes: theoretical_csr_bytes(&report),
        });
    }

    let distributions = WeightDistributionRecord {
        baseline_fp32: HashMap::from([
            ("conv1".to_string(), weight_vector(&baseline, "conv1")),
            ("linear1".to_string(), weight_vector(&baseline, "linear1")),
        ]),
        pruned_85_oneshot: distribution_85_oneshot.unwrap_or_default(),
        pruned_85_finetuned: distribution_85_finetuned.unwrap_or_default(),
    };

    fs::write(
        metrics_dir.join("pruning_results.json"),
        serde_json::to_vec_pretty(&results)?,
    )?;
    fs::write(
        metrics_dir.join("pruning_weight_distributions.json"),
        serde_json::to_vec_pretty(&distributions)?,
    )?;

    print_table(&results);
    Ok(())
}
