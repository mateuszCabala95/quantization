//! `quantize_experiment`: weight-only post-training quantization of the teacher.
//!
//! Evaluates INT8, INT4 and INT2 variants (MinMax and AbsMean scales, per
//! tensor and per output channel), saves their checkpoints and writes
//! `artifacts/metrics/quantization_results.json` together with the raw values
//! for the histograms (`quantization_weight_distributions.json`).
//!
//! The quantization itself lives in [`trainer::quantization`]; this binary
//! only sequences the measurements.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use burn::prelude::Device;
use model_core::model::TeacherCNN;

use trainer::constants::{checkpoints_dir, data_dir, metrics_dir, teacher_checkpoint_path};
use trainer::experiment::{
    BatchLoader, EvalMetrics, ensure_dir, evaluate, load_teacher, measure_file_sizes,
    measure_latency, save_model, test_loader, write_json_pretty,
};
use trainer::quantization::report::{fp32_bytes, mse_table, summary_table, theoretical_bytes};
use trainer::quantization::{
    LayerSnapshot, QuantVariant, QuantizationResult, fake_quantize, quantize_int8_hybrid,
    snapshot_layers,
};

/// Everything the measurements of one variant have in common.
struct Experiment {
    device: Device,
    test: BatchLoader,
    checkpoint_dir: PathBuf,
    baseline_layers: Vec<LayerSnapshot>,
    baseline_metrics: EvalMetrics,
}

/// Measured model: accuracy and latency, before its checkpoint is written.
struct Measured {
    metrics: EvalMetrics,
    latency_ms: f64,
}

/// Per-layer weight errors of a variant.
struct WeightErrors {
    mse: BTreeMap<String, f64>,
    sse: BTreeMap<String, f64>,
}

impl Experiment {
    fn measure(&self, model: &TeacherCNN) -> Result<Measured> {
        let metrics = evaluate(model, self.test.clone(), &self.device)?;
        self.measure_latency(model, metrics)
    }

    fn measure_latency(&self, model: &TeacherCNN, metrics: EvalMetrics) -> Result<Measured> {
        Ok(Measured {
            metrics,
            latency_ms: measure_latency(model, self.test.clone(), &self.device)?,
        })
    }

    /// Builds the result row of `variant` from its saved checkpoint.
    fn result(
        &self,
        variant: QuantVariant,
        quant_scheme: String,
        measured: Measured,
        checkpoint: &Path,
        errors: WeightErrors,
    ) -> Result<QuantizationResult> {
        let sizes = measure_file_sizes(checkpoint)?;
        Ok(QuantizationResult {
            model_name: variant.name(),
            quant_scheme,
            accuracy: measured.metrics.accuracy,
            loss: measured.metrics.loss,
            accuracy_delta_vs_baseline: measured.metrics.accuracy - self.baseline_metrics.accuracy,
            inference_latency_ms: measured.latency_ms,
            dense_mpk_bytes: sizes.dense_bytes,
            zstd_compressed_bytes: sizes.zstd_bytes,
            theoretical_bytes: theoretical_bytes(&self.baseline_layers, variant),
            per_layer_quantization_mse: errors.mse,
            per_layer_quantization_sse: errors.sse,
        })
    }
}

fn main() -> Result<()> {
    let checkpoint_dir = checkpoints_dir();
    let metrics_dir = metrics_dir();
    ensure_dir(&checkpoint_dir)?;
    ensure_dir(&metrics_dir)?;

    let device = Device::default();
    let baseline = load_teacher(&teacher_checkpoint_path(), &device)?;
    let test = test_loader(&data_dir())?;

    let baseline_metrics = evaluate(&baseline, test.clone(), &device)?;
    let baseline_checkpoint = checkpoint_dir.join("baseline_fp32.mpk");
    save_model(&baseline, &baseline_checkpoint)?;
    let baseline_sizes = measure_file_sizes(&baseline_checkpoint)?;

    let experiment = Experiment {
        device,
        test,
        checkpoint_dir,
        baseline_layers: snapshot_layers(&baseline)?,
        baseline_metrics,
    };
    let mut baseline_result = QuantizationResult {
        model_name: "baseline_fp32".into(),
        quant_scheme: "none (FP32)".into(),
        accuracy: baseline_metrics.accuracy,
        loss: baseline_metrics.loss,
        accuracy_delta_vs_baseline: 0.0,
        inference_latency_ms: 0.0,
        dense_mpk_bytes: baseline_sizes.dense_bytes,
        zstd_compressed_bytes: baseline_sizes.zstd_bytes,
        theoretical_bytes: fp32_bytes(&experiment.baseline_layers),
        per_layer_quantization_mse: BTreeMap::new(),
        per_layer_quantization_sse: BTreeMap::new(),
    };

    let mut results = Vec::new();
    let mut distributions = BTreeMap::new();

    // INT8 per-tensor: native Burn Q8S where supported, saved as a Burn record.
    {
        let variant = QuantVariant::INT8_PER_TENSOR;
        let quantized = quantize_int8_hybrid(&baseline, &experiment.baseline_layers)?;
        for ties in &quantized.tie_mismatches {
            println!(
                "{}: {}/{} int8 values differ (by rounding ties) from round(W/scale)",
                ties.layer, ties.differing, ties.total
            );
        }

        let measured = experiment.measure(&quantized.model)?;
        let checkpoint = experiment
            .checkpoint_dir
            .join(variant.checkpoint_file_name());
        save_model(&quantized.model, &checkpoint)?;

        let scheme = quantized.scheme_description();
        let errors = WeightErrors {
            mse: quantized.mse,
            sse: quantized.sse,
        };
        distributions.insert(variant.name(), quantized.distributions);
        results.push(experiment.result(variant, scheme, measured, &checkpoint, errors)?);
    }

    // Remaining variants: fake-quantized model, bit-packed MessagePack checkpoint.
    for variant in QuantVariant::FAKE_QUANTIZED {
        let name = variant.name();
        let quantized = fake_quantize(&baseline, variant)?;

        let metrics = evaluate(
            &quantized.model,
            experiment.test.clone(),
            &experiment.device,
        )?;
        println!(
            "{name}: accuracy={:.4} loss={:.4}",
            metrics.accuracy, metrics.loss
        );
        let measured = experiment.measure_latency(&quantized.model, metrics)?;
        let checkpoint = experiment
            .checkpoint_dir
            .join(variant.checkpoint_file_name());
        quantized.checkpoint.save(&checkpoint)?;

        if let Some(variant_distributions) = quantized.distributions {
            distributions.insert(name, variant_distributions);
        }
        let errors = WeightErrors {
            mse: quantized.mse,
            sse: quantized.sse,
        };
        results.push(experiment.result(
            variant,
            quantized.checkpoint.scheme,
            measured,
            &checkpoint,
            errors,
        )?);
    }

    write_json_pretty(&metrics_dir.join("quantization_results.json"), &results)?;
    write_json_pretty(
        &metrics_dir.join("quantization_weight_distributions.json"),
        &distributions,
    )?;

    // The baseline is timed last, after every quantized variant.
    baseline_result.inference_latency_ms =
        measure_latency(&baseline, experiment.test.clone(), &experiment.device)?;
    println!("\n{}", summary_table(&baseline_result, &results));
    println!("\nper-layer weight MSE:\n{}", mse_table(&results));
    Ok(())
}
