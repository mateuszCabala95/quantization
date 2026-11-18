pub mod constants;
pub mod dataset;
pub mod batcher;
pub mod logger;
pub mod weight_exporter;

use burn::data::dataloader::{DataLoader, DataLoaderBuilder};
use burn::module::Module;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{
    AdamConfig,
    decay::WeightDecayConfig,
    lr_scheduler::module_lr_scheduler::ModuleLrSchedulerConfig,
};
use burn::prelude::{Device, Tensor};
use burn::train::metric::{AccuracyMetric, IterationSpeedMetric, LossMetric};
use burn::train::{Learner, SupervisedTraining};
use std::sync::Arc;
use std::time::Instant;
use std::{fs, io::Write};
use model_core::model::{StudentCNN, TeacherCNN};
use crate::dataset::FashionMnistDataset;
use crate::batcher::FashionMnistBatcher;
use model_core::FashionMnistBatch;
use crate::constants::{BATCH_SIZE, EPOCH_NUMBER, LEARNING_RATE, SEED, WORKERS};
use crate::logger::{ExperimentLogger, file_size_kb, log_experiment_csv};

fn export_options() -> Option<(String, String)> {
    let mut args = std::env::args().skip(1);
    let mut layer = None;
    let mut output = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--export-layer" => layer = args.next(),
            "--output" => output = args.next(),
            _ => {}
        }
    }

    layer.map(|layer| {
        (
            layer,
            output.unwrap_or_else(|| "./artifacts/layer_weights.json".to_string()),
        )
    })
}

fn compare_options() -> Option<(String, String)> {
    let mut args = std::env::args().skip(1);
    let mut model = None;
    let mut weights = None;
    let mut compare = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--compare" => compare = true,
            "--model" => model = args.next(),
            "--weights" => weights = args.next(),
            _ => {}
        }
    }

    if compare {
        Some((
            model.unwrap_or_else(|| "./artifacts/fashion_mnist_guide/teacher_model.bpk".to_string()),
            weights.unwrap_or_else(|| "./artifacts/conv1.json".to_string()),
        ))
    } else {
        None
    }
}

fn eval_only_requested() -> bool {
    std::env::args().skip(1).any(|arg| arg == "--eval-only")
}

fn train_student_requested() -> bool {
    std::env::args().skip(1).any(|arg| arg == "--train-student")
}

fn train_loader(
    data_dir: &std::path::Path,
) -> Arc<dyn DataLoader<FashionMnistBatch>> {
    let train_dataset = FashionMnistDataset::new(
        data_dir.join("train-images-idx3-ubyte"),
        data_dir.join("train-labels-idx1-ubyte"),
    )
    .expect("Cannot find training set.");

    DataLoaderBuilder::new(FashionMnistBatcher::new())
        .batch_size(BATCH_SIZE)
        .shuffle(SEED)
        .num_workers(WORKERS)
        .build(train_dataset)
}

fn validation_loader(
    data_dir: &std::path::Path,
) -> Arc<dyn DataLoader<FashionMnistBatch>> {
    let valid_dataset = FashionMnistDataset::new(
        data_dir.join("t10k-images-idx3-ubyte"),
        data_dir.join("t10k-labels-idx1-ubyte"),
    )
    .expect("Cannot find validation set.");

    DataLoaderBuilder::new(FashionMnistBatcher::new())
        .batch_size(BATCH_SIZE)
        .num_workers(WORKERS)
        .build(valid_dataset)
}

trait Classifier {
    fn logits(&self, images: Tensor<4>) -> Tensor<2>;
}

impl Classifier for TeacherCNN {
    fn logits(&self, images: Tensor<4>) -> Tensor<2> {
        self.forward(images)
    }
}

impl Classifier for StudentCNN {
    fn logits(&self, images: Tensor<4>) -> Tensor<2> {
        self.forward(images)
    }
}

/// Returns `(accuracy, loss, eval_ms)`.
fn evaluate_timed<M: Classifier>(
    model: &M,
    dataloader: Arc<dyn DataLoader<FashionMnistBatch>>,
    device: &Device,
) -> Result<(f64, f64, f64), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let (accuracy, loss) = evaluate(model, dataloader, device)?;
    Ok((accuracy, loss, start.elapsed().as_secs_f64() * 1000.0))
}

fn evaluate<M: Classifier>(
    model: &M,
    dataloader: Arc<dyn DataLoader<FashionMnistBatch>>,
    device: &Device,
) -> Result<(f64, f64), Box<dyn std::error::Error>> {
    let mut total_loss = 0.0;
    let mut correct_predictions = 0;
    let mut total_samples = 0;
    let loss_fn = CrossEntropyLossConfig::new().init(device);

    for batch in dataloader.iter() {
        let batch = batch?;
        let images = batch.images.to_device(device);
        let targets = batch.targets.to_device(device);

        let logits = model.logits(images);
        let loss = loss_fn.forward(logits.clone(), targets.clone());

        let preds = logits.argmax(1).squeeze();
        let correct = preds
            .equal(targets.clone())
            .int()
            .sum()
            .into_scalar::<i64>() as usize;

        let batch_size = targets.dims()[0];
        total_loss += (loss.into_scalar::<f32>() as f64) * (batch_size as f64);
        correct_predictions += correct;
        total_samples += batch_size;
    }

    if total_samples == 0 {
        return Err("Validation data loader produced no samples".into());
    }

    let avg_loss = total_loss / (total_samples as f64);
    let accuracy = (correct_predictions as f64) / (total_samples as f64);

    if !accuracy.is_finite() || !avg_loss.is_finite() {
        return Err(format!(
            "Validation metrics are not finite: accuracy={accuracy}, loss={avg_loss}"
        )
        .into());
    }

    Ok((accuracy, avg_loss))
}

fn confusion_matrix<M: Classifier>(
    model: &M,
    dataloader: Arc<dyn DataLoader<FashionMnistBatch>>,
    device: &Device,
) -> Result<[[usize; 10]; 10], Box<dyn std::error::Error>> {
    let mut matrix = [[0usize; 10]; 10];

    for batch in dataloader.iter() {
        let batch = batch?;
        let logits = model.logits(batch.images.to_device(device));
        let predictions = logits.argmax(1).squeeze::<1>().try_to_vec_as::<i64>()?;
        let targets = batch.targets.to_device(device).try_to_vec_as::<i64>()?;

        for (target, prediction) in targets.into_iter().zip(predictions) {
            if !(0..10).contains(&target) || !(0..10).contains(&prediction) {
                return Err("Model produced a class outside the range 0..9".into());
            }
            matrix[target as usize][prediction as usize] += 1;
        }
    }

    Ok(matrix)
}

fn save_confusion_matrix(
    path: &std::path::Path,
    matrix: &[[usize; 10]; 10],
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = fs::File::create(path)?;
    writeln!(file, "actual\\predicted,0,1,2,3,4,5,6,7,8,9")?;
    for (actual, row) in matrix.iter().enumerate() {
        writeln!(
            file,
            "{actual},{}",
            row.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",")
        )?;
    }
    Ok(())
}

fn train_student(data_dir: &std::path::Path, artifact_dir: &str) {
    let device = Device::default().autodiff();
    let training_dir = format!("{artifact_dir}/student_training_work");

    let mut logger = ExperimentLogger::new(
        "student_cnn_adam",
        artifact_dir,
        EPOCH_NUMBER,
        BATCH_SIZE,
        LEARNING_RATE,
        "Adam",
        WORKERS,
        SEED,
        format!("{:?}", device),
    );

    let model = StudentCNN::init(&device);
    let optimizer = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(1e-4)))
        .init();
    let scheduler = ModuleLrSchedulerConfig::new(LEARNING_RATE.into())
        .init()
        .expect("Cannot create scheduler");

    let training = SupervisedTraining::new(
        &training_dir,
        train_loader(data_dir),
        validation_loader(data_dir),
    )
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_valid_numeric(IterationSpeedMetric::new())
        .num_epochs(EPOCH_NUMBER);

    logger.start();
    let model_trained = training.launch(Learner::new(model, optimizer, scheduler));

    let model_path = format!("{artifact_dir}/student_model");
    model_trained
        .model
        .save_file(&model_path)
        .expect("Cannot save student model");

    // Evaluate the saved artifact on a non-autodiff device so eval_ms reflects pure inference.
    let eval_device = Device::default();
    let student = StudentCNN::init(&eval_device).load_file(&model_path);
    let (accuracy, loss, eval_ms) =
        evaluate_timed(&student, validation_loader(data_dir), &eval_device)
            .expect("Cannot evaluate student on validation dataset");
    let size_kb = file_size_kb(format!("{model_path}.bpk"));
    let matrix = confusion_matrix(&student, validation_loader(data_dir), &eval_device)
        .expect("Cannot calculate student confusion matrix");
    let student_artifacts = std::path::Path::new(artifact_dir).join("student_training");
    if student_artifacts.exists() {
        fs::remove_dir_all(&student_artifacts)
            .expect("Cannot clean old student training artifacts");
    }
    save_confusion_matrix(
        &student_artifacts.join("confusion_matrix.csv"),
        &matrix,
    )
    .expect("Cannot save student confusion matrix");

    println!("StudentCNN (baseline F32):");
    println!("  accuracy = {accuracy:.6}");
    println!("  loss     = {loss:.6}");
    println!("  eval     = {eval_ms:.1} ms");
    println!("  size     = {size_kb:.2} KB ({model_path}.bpk)");

    log_experiment_csv(
        "baseline_f32",
        "StudentCNN",
        "none",
        "f32",
        accuracy,
        loss,
        eval_ms,
        size_kb,
    )
    .expect("Nie udało się zapisać wyniku do experiments_log.csv");

    logger
        .complete_and_save(&model_path, accuracy, loss)
        .expect("Cannot save experiment JSON");
}

fn main() {
    let data_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
    let artifact_dir = "./artifacts/fashion_mnist_guide";

    if train_student_requested() {
        train_student(&data_dir, artifact_dir);
        return;
    }

    if eval_only_requested()
        && std::path::Path::new("./artifacts/fashion_mnist_guide/teacher_model.bpk").exists()
    {
        let device = Device::default();
        let model_path = format!("{artifact_dir}/teacher_model");
        let optimized_path = format!("{artifact_dir}/fc2_llm_optimized.json");
        let model = TeacherCNN::init(&device).load_file(&model_path);
        let size_kb = file_size_kb(format!("{model_path}.bpk"));

        let (baseline_accuracy, baseline_loss, baseline_ms) =
            evaluate_timed(&model, validation_loader(&data_dir), &device)
                .expect("Nie udało się ocenić zapisanego modelu");
        log_experiment_csv(
            "baseline_f32",
            "TeacherCNN",
            "none",
            "f32",
            baseline_accuracy,
            baseline_loss,
            baseline_ms,
            size_kb,
        )
        .expect("Nie udało się zapisać wyniku do experiments_log.csv");

        let optimized_model = weight_exporter::apply_llm_weights_fc2(
            model,
            &optimized_path,
            &device,
        )
        .expect("Nie udało się wczytać zoptymalizowanych wag fc2");
        let (optimized_accuracy, optimized_loss, optimized_ms) =
            evaluate_timed(&optimized_model, validation_loader(&data_dir), &device)
                .expect("Nie udało się ocenić modelu po modyfikacji fc2");
        log_experiment_csv(
            "fc2_modified",
            "TeacherCNN",
            "llm_fc2",
            "fc2_llm_optimized.json",
            optimized_accuracy,
            optimized_loss,
            optimized_ms,
            size_kb,
        )
        .expect("Nie udało się zapisać wyniku do experiments_log.csv");

        println!("FC2 przed modyfikacją: accuracy = {baseline_accuracy:.6}, loss = {baseline_loss:.6}, eval = {baseline_ms:.1} ms");
        println!("FC2 po modyfikacji:    accuracy = {optimized_accuracy:.6}, loss = {optimized_loss:.6}, eval = {optimized_ms:.1} ms");
        return;
    }

    if let Some((model_path, weights_path)) = compare_options() {
        let device = Device::default();
        let valid_loader = validation_loader(&data_dir);
        let model = TeacherCNN::init(&device).load_file(&model_path);

        let (baseline_accuracy, baseline_loss) =
            evaluate(&model, valid_loader.clone(), &device)
                .expect("Nie udało się ocenić modelu bazowego");

        let modified_model = weight_exporter::apply_llm_weights(
            model,
            &weights_path,
            &device,
        )
        .expect("Nie udało się wczytać zmodyfikowanych wag");

        let (modified_accuracy, modified_loss) =
            evaluate(&modified_model, valid_loader, &device)
                .expect("Nie udało się ocenić modelu po modyfikacji");

        println!("Model bazowy:      accuracy = {baseline_accuracy:.4}, loss = {baseline_loss:.6}");
        println!("Model zmodyfikowany: accuracy = {modified_accuracy:.4}, loss = {modified_loss:.6}");
        println!(
            "Zmiana accuracy: {:+.4} ({:+.2} pp)",
            modified_accuracy - baseline_accuracy,
            (modified_accuracy - baseline_accuracy) * 100.0
        );
        println!(
            "Zmiana loss:     {:+.6}",
            modified_loss - baseline_loss
        );
        return;
    }

    let device = Device::default().autodiff();
    let exp_name = "teacher_cnn_adam";

    let mut logger = ExperimentLogger::new(
        exp_name,
        artifact_dir,
        EPOCH_NUMBER,
        BATCH_SIZE,
        LEARNING_RATE,
        "Adam",
        WORKERS,
        SEED,
        format!("{:?}", device),
    );

    let train_dataset = FashionMnistDataset::new(
        data_dir.join("train-images-idx3-ubyte"),
        data_dir.join("train-labels-idx1-ubyte"),
    )
        .expect("Cannot find training set.");

    let valid_dataset = FashionMnistDataset::new(
        data_dir.join("t10k-images-idx3-ubyte"),
        data_dir.join("t10k-labels-idx1-ubyte"),
    )
        .expect("Cannot find validation set.");

    let batcher_train = FashionMnistBatcher::new();
    let batcher_valid = FashionMnistBatcher::new();

    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(BATCH_SIZE)
        .shuffle(SEED)
        .num_workers(WORKERS)
        .build(train_dataset);

    let dataloader_valid = DataLoaderBuilder::new(batcher_valid)
        .batch_size(BATCH_SIZE)
        .num_workers(WORKERS)
        .build(valid_dataset);

    let model = TeacherCNN::init(&device);
    let optimizer = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(1e-4)))
        .init();
    let scheduler = ModuleLrSchedulerConfig::new(LEARNING_RATE.into())
        .init()
        .expect("Cannot create scheduler");

    let training = SupervisedTraining::new(
        artifact_dir,
        dataloader_train,
        dataloader_valid.clone(),
    )
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_valid_numeric(IterationSpeedMetric::new())
        .num_epochs(EPOCH_NUMBER);

    logger.start();

    let model_trained = training.launch(Learner::new(model, optimizer, scheduler));

    let model_path = format!("{}/teacher_model", artifact_dir);
    model_trained
        .model
        .clone()
        .save_file(&model_path)
        .expect("Cannot save model");

    let fc2_input_path = format!("{}/fc2_input.json", artifact_dir);
    weight_exporter::export_fc2_to_json(&model_trained.model, &fc2_input_path)
        .expect("Nie udało się wyeksportować wag fc2");

    if let Some((layer, output)) = export_options() {
        weight_exporter::export_layer_to_json(&model_trained.model, &layer, &output)
            .expect("Nie udało się wyeksportować wag warstwy");
        println!("Wagi warstwy {layer} zapisano w: {output}");
    }

    let (valid_accuracy, valid_loss) =
        evaluate(&model_trained.model, dataloader_valid, &device)
            .expect("Cannot evaluate validation dataset");

    let fc2_optimized_path = format!("{}/fc2_llm_optimized.json", artifact_dir);
    if std::path::Path::new(&fc2_optimized_path).exists() {
        let optimized_model = weight_exporter::apply_llm_weights_fc2(
            model_trained.model.clone(),
            &fc2_optimized_path,
            &device,
        )
        .expect("Nie udało się wczytać zoptymalizowanych wag fc2");
        let (optimized_accuracy, optimized_loss) =
            evaluate(&optimized_model, validation_loader(&data_dir), &device)
                .expect("Nie udało się ocenić modelu po modyfikacji fc2");

        println!(
            "FC2 przed modyfikacją: accuracy = {valid_accuracy:.4}, loss = {valid_loss:.6}"
        );
        println!(
            "FC2 po modyfikacji:    accuracy = {optimized_accuracy:.4}, loss = {optimized_loss:.6}"
        );
    }

    logger
        .complete_and_save(&model_path, valid_accuracy, valid_loss)
        .expect("Cannot save experiment JSON");
}