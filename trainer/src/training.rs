//! Supervised training and validation used by the `trainer` binary.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use burn::optim::{
    AdamConfig, decay::WeightDecayConfig,
    lr_scheduler::module_lr_scheduler::ModuleLrSchedulerConfig,
};
use burn::prelude::{Device, Tensor};
use burn::train::metric::{AccuracyMetric, IterationSpeedMetric, LossMetric};
use burn::train::{
    ClassificationOutput, InferenceStep, Learner, LearnerModel, SupervisedTraining, TrainStep,
};
use model_core::FashionMnistBatch;
use model_core::model::{StudentCNN, TeacherCNN};

use crate::constants::{NUM_CLASSES, WEIGHT_DECAY};
use crate::experiment::{BatchLoader, EvalMetrics, evaluate_with};
use crate::logger::Hyperparameters;

/// Counts indexed as `matrix[actual][predicted]`.
pub type ConfusionMatrix = [[usize; NUM_CLASSES]; NUM_CLASSES];

/// Image classifier that maps `[batch, 1, 28, 28]` images to `[batch, 10]` logits.
pub trait Classifier {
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

// --- Training -----------------------------------------------------------------

/// Trains `model` with Adam and returns it in validation mode.
///
/// The number of epochs and the learning rate come from `hyperparameters`;
/// batch size, shuffling seed and worker count are properties of the data
/// loaders. Burn writes its logs and checkpoints of the run to `log_dir`.
pub fn train_supervised<M>(
    model: M,
    hyperparameters: &Hyperparameters,
    log_dir: impl AsRef<Path>,
    train: BatchLoader,
    validation: BatchLoader,
) -> Result<M>
where
    M: LearnerModel
        + TrainStep<Input = FashionMnistBatch, Output = ClassificationOutput>
        + InferenceStep<Input = FashionMnistBatch, Output = ClassificationOutput>,
{
    let optimizer = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(WEIGHT_DECAY)))
        .init();
    // A constant learning rate for every parameter group.
    let scheduler = ModuleLrSchedulerConfig::new(hyperparameters.learning_rate.into())
        .init()
        .map_err(|error| anyhow!("Cannot create scheduler: {error}"))?;

    let training = SupervisedTraining::new(log_dir, train, validation)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .metric_valid_numeric(IterationSpeedMetric::new())
        .num_epochs(hyperparameters.epochs);

    Ok(training
        .launch(Learner::new(model, optimizer, scheduler))
        .model)
}

// --- Validation ---------------------------------------------------------------

/// Validation metrics together with the wall-clock time of the pass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimedEval {
    pub metrics: EvalMetrics,
    pub elapsed_ms: f64,
}

/// Evaluates a classifier as it is, on the device it lives on.
///
/// Unlike [`crate::experiment::evaluate`] this does not call `valid()`, so it
/// also works for a model that still sits on an autodiff device (the model
/// returned by [`train_supervised`] is already in validation mode). Non-finite
/// metrics are an error.
pub fn evaluate_classifier<M: Classifier>(
    model: &M,
    dataloader: BatchLoader,
    device: &Device,
) -> Result<EvalMetrics> {
    evaluate_with(|images| model.logits(images), dataloader, device)?.ensure_finite()
}

/// [`evaluate_classifier`] with the duration of the whole pass in milliseconds.
pub fn evaluate_timed<M: Classifier>(
    model: &M,
    dataloader: BatchLoader,
    device: &Device,
) -> Result<TimedEval> {
    let start = Instant::now();
    let metrics = evaluate_classifier(model, dataloader, device)?;
    Ok(TimedEval {
        metrics,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    })
}

/// Counts the predictions of `model` per actual class.
pub fn confusion_matrix<M: Classifier>(
    model: &M,
    dataloader: BatchLoader,
    device: &Device,
) -> Result<ConfusionMatrix> {
    let mut matrix = [[0usize; NUM_CLASSES]; NUM_CLASSES];
    let classes = 0..NUM_CLASSES as i64;

    for batch in dataloader.iter() {
        let batch = batch?;
        let logits = model.logits(batch.images.to_device(device));
        let predictions = logits
            .argmax(1)
            .squeeze::<1>()
            .try_to_vec_as::<i64>()
            .map_err(|error| anyhow!("cannot read predictions: {error:?}"))?;
        let targets = batch
            .targets
            .to_device(device)
            .try_to_vec_as::<i64>()
            .map_err(|error| anyhow!("cannot read targets: {error:?}"))?;

        for (target, prediction) in targets.into_iter().zip(predictions) {
            if !classes.contains(&target) || !classes.contains(&prediction) {
                bail!("Model produced a class outside the range 0..9");
            }
            matrix[target as usize][prediction as usize] += 1;
        }
    }

    Ok(matrix)
}

/// Renders the matrix as CSV: a header row, then one row per actual class.
fn confusion_matrix_csv(matrix: &ConfusionMatrix) -> String {
    let join = |cells: &mut dyn Iterator<Item = String>| cells.collect::<Vec<_>>().join(",");

    let mut csv = format!(
        "actual\\predicted,{}\n",
        join(&mut (0..NUM_CLASSES).map(|class| class.to_string()))
    );
    for (actual, row) in matrix.iter().enumerate() {
        csv.push_str(&format!(
            "{actual},{}\n",
            join(&mut row.iter().map(usize::to_string))
        ));
    }
    csv
}

/// Writes the matrix as CSV, creating the parent directory when needed.
pub fn save_confusion_matrix(path: &Path, matrix: &ConfusionMatrix) -> Result<()> {
    let describe = || format!("cannot write {}", path.display());

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).with_context(describe)?;
    }
    let mut file = fs::File::create(path).with_context(describe)?;
    file.write_all(confusion_matrix_csv(matrix).as_bytes())
        .with_context(describe)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusion_matrix_csv_has_a_header_and_one_row_per_class() {
        let mut matrix = [[0usize; NUM_CLASSES]; NUM_CLASSES];
        matrix[0][0] = 857;
        matrix[0][6] = 98;
        matrix[9][9] = 1000;

        let csv = confusion_matrix_csv(&matrix);
        let lines: Vec<&str> = csv.lines().collect();

        assert_eq!(lines.len(), 11);
        assert_eq!(lines[0], "actual\\predicted,0,1,2,3,4,5,6,7,8,9");
        assert_eq!(lines[1], "0,857,0,0,0,0,0,98,0,0,0");
        assert_eq!(lines[5], "4,0,0,0,0,0,0,0,0,0,0");
        assert_eq!(lines[10], "9,0,0,0,0,0,0,0,0,0,1000");
        assert!(csv.ends_with('\n'));
    }

    #[test]
    fn confusion_matrix_is_saved_into_a_new_directory() {
        let dir = std::env::temp_dir().join(format!("trainer_confusion_{}", std::process::id()));
        let path = dir.join("nested").join("confusion_matrix.csv");
        let matrix = [[1usize; NUM_CLASSES]; NUM_CLASSES];

        save_confusion_matrix(&path, &matrix).unwrap();
        let written = fs::read_to_string(&path).unwrap();
        fs::remove_dir_all(&dir).unwrap();

        assert_eq!(written, confusion_matrix_csv(&matrix));
    }

    /// End-to-end check of the validation path on the CPU backend: an
    /// untrained classifier must still yield finite metrics and a matrix that
    /// accounts for every sample.
    #[test]
    fn untrained_student_is_evaluated_on_a_small_batch() {
        use crate::batcher::FashionMnistBatcher;
        use crate::constants::IMAGE_SIZE;
        use crate::dataset::FashionMnistItem;
        use burn::data::dataloader::DataLoaderBuilder;
        use burn::data::dataset::InMemDataset;

        #[allow(deprecated)]
        let device = Device::ndarray();
        let items: Vec<FashionMnistItem> = (0..20)
            .map(|i| FashionMnistItem {
                image: [(i * 12) as u8; IMAGE_SIZE],
                label: (i % NUM_CLASSES) as u8,
            })
            .collect();
        let loader: BatchLoader = DataLoaderBuilder::new(FashionMnistBatcher::new())
            .batch_size(8)
            .set_device(device.clone())
            .build(InMemDataset::new(items));
        let model = StudentCNN::init(&device);

        let timed = evaluate_timed(&model, loader.clone(), &device).unwrap();
        assert!((0.0..=1.0).contains(&timed.metrics.accuracy));
        assert!(timed.metrics.loss.is_finite() && timed.metrics.loss > 0.0);
        assert!(timed.elapsed_ms >= 0.0);

        let matrix = confusion_matrix(&model, loader, &device).unwrap();
        let total: usize = matrix.iter().flatten().sum();
        assert_eq!(total, 20);
        // Two samples of every class were fed in.
        assert!(matrix.iter().all(|row| row.iter().sum::<usize>() == 2));
        let correct: usize = (0..NUM_CLASSES).map(|class| matrix[class][class]).sum();
        assert_eq!(correct as f64 / 20.0, timed.metrics.accuracy);
    }
}
