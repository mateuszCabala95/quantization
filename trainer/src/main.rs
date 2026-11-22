//! `trainer`: trains and evaluates the Fashion-MNIST classifiers.
//!
//! Modes, in order of precedence (see `COMMANDS.md`):
//!
//! 1. `--train-student`: train `StudentCNN` and record its FP32 baseline,
//! 2. `--eval-only`: evaluate the saved teacher before and after the `fc2`
//!    replacement (only when the teacher checkpoint exists),
//! 3. `--compare [--model M] [--weights W]`: compare a saved teacher with the
//!    same model after loading one layer from JSON,
//! 4. otherwise: train `TeacherCNN`, optionally exporting a layer with
//!    `--export-layer L [--output O]`.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use burn::prelude::Device;
use model_core::model::{StudentCNN, TeacherCNN};
use trainer::constants::{
    BURN_CHECKPOINT_EXTENSION, GUIDE_ARTIFACT_DIR, STUDENT_MODEL_NAME, TEACHER_MODEL_NAME, data_dir,
};
use trainer::experiment::{load_model, load_teacher, save_model, test_loader, train_loader};
use trainer::logger::{
    ExperimentLogger, ExperimentRecord, Hyperparameters, file_size_kb, log_experiment_csv,
};
use trainer::training::{
    confusion_matrix, evaluate_classifier, evaluate_timed, save_confusion_matrix, train_supervised,
};
use trainer::weight_exporter;

const DEFAULT_EXPORT_OUTPUT: &str = "./artifacts/layer_weights.json";
const DEFAULT_COMPARE_WEIGHTS: &str = "./artifacts/conv1.json";
const FC2_INPUT_FILE: &str = "fc2_input.json";
const FC2_OPTIMIZED_FILE: &str = "fc2_llm_optimized.json";
const CSV_ERROR: &str = "Nie udało się zapisać wyniku do experiments_log.csv";

/// Path of a file inside the guide artifact directory.
fn artifact(name: &str) -> String {
    format!("{GUIDE_ARTIFACT_DIR}/{name}")
}

/// File Burn writes for a checkpoint path given without an extension.
fn checkpoint_file(model_path: &str) -> String {
    format!("{model_path}.{BURN_CHECKPOINT_EXTENSION}")
}

// --- Command line -------------------------------------------------------------

#[derive(Debug, PartialEq)]
struct ExportOptions {
    layer: String,
    output: String,
}

#[derive(Debug, PartialEq)]
struct CompareOptions {
    model: String,
    weights: String,
}

#[derive(Debug, PartialEq)]
struct Cli {
    train_student: bool,
    eval_only: bool,
    compare: Option<CompareOptions>,
    export: Option<ExportOptions>,
}

impl Cli {
    /// Parses the arguments that follow the program name.
    ///
    /// Each option group scans the arguments on its own and ignores what it
    /// does not know, so the groups can be mixed freely on one command line.
    fn parse(args: &[String]) -> Self {
        let has_flag = |flag: &str| args.iter().any(|arg| arg == flag);
        Self {
            train_student: has_flag("--train-student"),
            eval_only: has_flag("--eval-only"),
            compare: Self::compare_options(args),
            export: Self::export_options(args),
        }
    }

    fn export_options(args: &[String]) -> Option<ExportOptions> {
        let mut args = args.iter();
        let mut layer = None;
        let mut output = None;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--export-layer" => layer = args.next().cloned(),
                "--output" => output = args.next().cloned(),
                _ => {}
            }
        }

        layer.map(|layer| ExportOptions {
            layer,
            output: output.unwrap_or_else(|| DEFAULT_EXPORT_OUTPUT.to_string()),
        })
    }

    fn compare_options(args: &[String]) -> Option<CompareOptions> {
        let mut args = args.iter();
        let mut model = None;
        let mut weights = None;
        let mut compare = false;

        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--compare" => compare = true,
                "--model" => model = args.next().cloned(),
                "--weights" => weights = args.next().cloned(),
                _ => {}
            }
        }

        compare.then(|| CompareOptions {
            model: model.unwrap_or_else(|| checkpoint_file(&artifact(TEACHER_MODEL_NAME))),
            weights: weights.unwrap_or_else(|| DEFAULT_COMPARE_WEIGHTS.to_string()),
        })
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cli = Cli::parse(&args);
    let data_dir = data_dir();

    if cli.train_student {
        return train_student(&data_dir);
    }
    // Without a saved teacher there is nothing to evaluate, so the request
    // falls through to the modes below.
    if cli.eval_only && Path::new(&checkpoint_file(&artifact(TEACHER_MODEL_NAME))).exists() {
        return evaluate_saved_teacher(&data_dir);
    }
    if let Some(options) = &cli.compare {
        return compare_layer_weights(&data_dir, options);
    }
    train_teacher(&data_dir, cli.export.as_ref())
}

// --- Modes --------------------------------------------------------------------

/// Trains `StudentCNN`, saves it and records its FP32 baseline.
fn train_student(data_dir: &Path) -> Result<()> {
    let device = Device::default().autodiff();
    let hyperparameters = Hyperparameters::default();
    let training_dir = artifact("student_training_work");
    let model_path = artifact(STUDENT_MODEL_NAME);

    let mut logger = ExperimentLogger::new(
        "student_cnn_adam",
        GUIDE_ARTIFACT_DIR,
        hyperparameters.clone(),
        format!("{device:?}"),
    );
    let train = train_loader(data_dir).context("Cannot find training set.")?;
    let validation = test_loader(data_dir).context("Cannot find validation set.")?;

    logger.start();
    let trained = train_supervised(
        StudentCNN::init(&device),
        &hyperparameters,
        &training_dir,
        train,
        validation.clone(),
    )?;
    save_model(&trained, Path::new(&model_path)).context("Cannot save student model")?;

    // The saved artifact is evaluated on a non-autodiff device, so that
    // `eval_ms` reflects pure inference.
    let eval_device = Device::default();
    let student = load_model(StudentCNN::init(&eval_device), Path::new(&model_path))?;
    let eval = evaluate_timed(&student, validation.clone(), &eval_device)
        .context("Cannot evaluate student on validation dataset")?;
    let size_kb = file_size_kb(checkpoint_file(&model_path))?;

    let matrix = confusion_matrix(&student, validation, &eval_device)
        .context("Cannot calculate student confusion matrix")?;
    let student_artifacts = Path::new(GUIDE_ARTIFACT_DIR).join("student_training");
    if student_artifacts.exists() {
        fs::remove_dir_all(&student_artifacts)
            .context("Cannot clean old student training artifacts")?;
    }
    save_confusion_matrix(&student_artifacts.join("confusion_matrix.csv"), &matrix)
        .context("Cannot save student confusion matrix")?;

    let (accuracy, loss, eval_ms) = (eval.metrics.accuracy, eval.metrics.loss, eval.elapsed_ms);
    println!("StudentCNN (baseline F32):");
    println!("  accuracy = {accuracy:.6}");
    println!("  loss     = {loss:.6}");
    println!("  eval     = {eval_ms:.1} ms");
    println!("  size     = {size_kb:.2} KB ({model_path}.bpk)");

    log_experiment_csv(&ExperimentRecord {
        stage: "baseline_f32",
        model: "StudentCNN",
        method: "none",
        config: "f32",
        accuracy,
        loss,
        eval_ms,
        size_kb,
    })
    .context(CSV_ERROR)?;

    logger
        .complete_and_save(&model_path, eval.metrics)
        .context("Cannot save experiment JSON")
}

/// Evaluates the saved teacher and the same model with the optimized `fc2`.
fn evaluate_saved_teacher(data_dir: &Path) -> Result<()> {
    let device = Device::default();
    let model_path = artifact(TEACHER_MODEL_NAME);
    let validation = test_loader(data_dir).context("Cannot find validation set.")?;

    let model = load_teacher(Path::new(&model_path), &device)?;
    let size_kb = file_size_kb(checkpoint_file(&model_path))?;

    let baseline = evaluate_timed(&model, validation.clone(), &device)
        .context("Nie udało się ocenić zapisanego modelu")?;
    log_experiment_csv(&ExperimentRecord {
        stage: "baseline_f32",
        model: "TeacherCNN",
        method: "none",
        config: "f32",
        accuracy: baseline.metrics.accuracy,
        loss: baseline.metrics.loss,
        eval_ms: baseline.elapsed_ms,
        size_kb,
    })
    .context(CSV_ERROR)?;

    let optimized_model =
        weight_exporter::apply_llm_weights_fc2(model, artifact(FC2_OPTIMIZED_FILE), &device)
            .context("Nie udało się wczytać zoptymalizowanych wag fc2")?;
    let optimized = evaluate_timed(&optimized_model, validation, &device)
        .context("Nie udało się ocenić modelu po modyfikacji fc2")?;
    log_experiment_csv(&ExperimentRecord {
        stage: "fc2_modified",
        model: "TeacherCNN",
        method: "llm_fc2",
        config: FC2_OPTIMIZED_FILE,
        accuracy: optimized.metrics.accuracy,
        loss: optimized.metrics.loss,
        eval_ms: optimized.elapsed_ms,
        size_kb,
    })
    .context(CSV_ERROR)?;

    println!(
        "FC2 przed modyfikacją: accuracy = {:.6}, loss = {:.6}, eval = {:.1} ms",
        baseline.metrics.accuracy, baseline.metrics.loss, baseline.elapsed_ms
    );
    println!(
        "FC2 po modyfikacji:    accuracy = {:.6}, loss = {:.6}, eval = {:.1} ms",
        optimized.metrics.accuracy, optimized.metrics.loss, optimized.elapsed_ms
    );
    Ok(())
}

/// Compares a saved teacher with the same model after loading a layer from JSON.
fn compare_layer_weights(data_dir: &Path, options: &CompareOptions) -> Result<()> {
    let device = Device::default();
    let validation = test_loader(data_dir).context("Cannot find validation set.")?;
    let model = load_teacher(Path::new(&options.model), &device)?;

    let baseline = evaluate_classifier(&model, validation.clone(), &device)
        .context("Nie udało się ocenić modelu bazowego")?;
    let modified_model = weight_exporter::apply_llm_weights(model, &options.weights, &device)
        .context("Nie udało się wczytać zmodyfikowanych wag")?;
    let modified = evaluate_classifier(&modified_model, validation, &device)
        .context("Nie udało się ocenić modelu po modyfikacji")?;

    println!(
        "Model bazowy:      accuracy = {:.4}, loss = {:.6}",
        baseline.accuracy, baseline.loss
    );
    println!(
        "Model zmodyfikowany: accuracy = {:.4}, loss = {:.6}",
        modified.accuracy, modified.loss
    );
    println!(
        "Zmiana accuracy: {:+.4} ({:+.2} pp)",
        modified.accuracy - baseline.accuracy,
        (modified.accuracy - baseline.accuracy) * 100.0
    );
    println!("Zmiana loss:     {:+.6}", modified.loss - baseline.loss);
    Ok(())
}

/// Trains `TeacherCNN`, saves it together with the `fc2` export and the run summary.
fn train_teacher(data_dir: &Path, export: Option<&ExportOptions>) -> Result<()> {
    let device = Device::default().autodiff();
    let hyperparameters = Hyperparameters::default();
    let model_path = artifact(TEACHER_MODEL_NAME);

    let mut logger = ExperimentLogger::new(
        "teacher_cnn_adam",
        GUIDE_ARTIFACT_DIR,
        hyperparameters.clone(),
        format!("{device:?}"),
    );
    let train = train_loader(data_dir).context("Cannot find training set.")?;
    let validation = test_loader(data_dir).context("Cannot find validation set.")?;

    logger.start();
    let trained = train_supervised(
        TeacherCNN::init(&device),
        &hyperparameters,
        GUIDE_ARTIFACT_DIR,
        train,
        validation.clone(),
    )?;
    save_model(&trained, Path::new(&model_path)).context("Cannot save model")?;

    weight_exporter::export_fc2_to_json(&trained, artifact(FC2_INPUT_FILE))
        .context("Nie udało się wyeksportować wag fc2")?;
    if let Some(ExportOptions { layer, output }) = export {
        weight_exporter::export_layer_to_json(&trained, layer, output)
            .context("Nie udało się wyeksportować wag warstwy")?;
        println!("Wagi warstwy {layer} zapisano w: {output}");
    }

    let valid = evaluate_classifier(&trained, validation.clone(), &device)
        .context("Cannot evaluate validation dataset")?;

    let fc2_optimized_path = artifact(FC2_OPTIMIZED_FILE);
    if Path::new(&fc2_optimized_path).exists() {
        let optimized_model =
            weight_exporter::apply_llm_weights_fc2(trained.clone(), &fc2_optimized_path, &device)
                .context("Nie udało się wczytać zoptymalizowanych wag fc2")?;
        let optimized = evaluate_classifier(&optimized_model, validation, &device)
            .context("Nie udało się ocenić modelu po modyfikacji fc2")?;

        println!(
            "FC2 przed modyfikacją: accuracy = {:.4}, loss = {:.6}",
            valid.accuracy, valid.loss
        );
        println!(
            "FC2 po modyfikacji:    accuracy = {:.4}, loss = {:.6}",
            optimized.accuracy, optimized.loss
        );
    }

    logger
        .complete_and_save(&model_path, valid)
        .context("Cannot save experiment JSON")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Cli {
        let args: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
        Cli::parse(&args)
    }

    #[test]
    fn no_arguments_select_plain_teacher_training() {
        assert_eq!(
            parse(&[]),
            Cli {
                train_student: false,
                eval_only: false,
                compare: None,
                export: None,
            }
        );
    }

    #[test]
    fn mode_flags_are_detected_anywhere() {
        assert!(parse(&["--train-student"]).train_student);
        assert!(parse(&["--compare", "--eval-only"]).eval_only);
        assert!(!parse(&["--eval-only"]).train_student);
    }

    #[test]
    fn export_defaults_to_the_layer_weights_file() {
        assert_eq!(
            parse(&["--export-layer", "conv1"]).export,
            Some(ExportOptions {
                layer: "conv1".into(),
                output: "./artifacts/layer_weights.json".into(),
            })
        );
        assert_eq!(
            parse(&["--output", "out.json", "--export-layer", "linear1"]).export,
            Some(ExportOptions {
                layer: "linear1".into(),
                output: "out.json".into(),
            })
        );
        // `--output` alone does not request an export.
        assert_eq!(parse(&["--output", "out.json"]).export, None);
    }

    #[test]
    fn compare_defaults_to_the_saved_teacher_and_conv1() {
        assert_eq!(
            parse(&["--compare"]).compare,
            Some(CompareOptions {
                model: "./artifacts/fashion_mnist_guide/teacher_model.bpk".into(),
                weights: "./artifacts/conv1.json".into(),
            })
        );
        assert_eq!(
            parse(&["--compare", "--model", "m.bpk", "--weights", "w.json"]).compare,
            Some(CompareOptions {
                model: "m.bpk".into(),
                weights: "w.json".into(),
            })
        );
        // `--model` and `--weights` are ignored without `--compare`.
        assert_eq!(parse(&["--model", "m.bpk"]).compare, None);
    }

    #[test]
    fn artifact_paths_match_the_documented_locations() {
        assert_eq!(
            artifact(TEACHER_MODEL_NAME),
            "./artifacts/fashion_mnist_guide/teacher_model"
        );
        assert_eq!(
            checkpoint_file(&artifact(STUDENT_MODEL_NAME)),
            "./artifacts/fashion_mnist_guide/student_model.bpk"
        );
    }
}
