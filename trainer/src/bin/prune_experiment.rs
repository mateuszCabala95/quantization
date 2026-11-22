//! `prune_experiment`: global magnitude pruning of the trained teacher.
//!
//! For every target sparsity the baseline is pruned in one shot, fine-tuned
//! with the mask kept fixed, evaluated and saved. Results go to
//! `artifacts/metrics/pruning_results.json`, raw weights for the histograms
//! to `pruning_weight_distributions.json`.
//!
//! `--target-sparsity X` runs a single target instead of the default sweep.

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use burn::module::Module;
use burn::prelude::Device;
use model_core::model::TeacherCNN;
use serde::Serialize;

use trainer::constants::{
    DISTRIBUTION_LAYERS, checkpoints_dir, data_dir, metrics_dir, teacher_checkpoint_path,
};
use trainer::experiment::{
    Column, ConsoleTable, EvalMetrics, FileSizes, ensure_dir, evaluate, load_teacher,
    measure_file_sizes, measure_latency, save_model, test_loader, train_loader, write_json_pretty,
};
use trainer::pruning::{
    MagnitudePruner, MaskEnforcer, SparsityReport, compute_global_threshold,
    compute_sparsity_report, fine_tune, theoretical_csr_bytes, weight_vector,
};

/// Sparsity levels of the default sweep.
const DEFAULT_TARGETS: [f32; 5] = [0.50, 0.75, 0.85, 0.90, 0.95];
/// Target whose weights are exported for the notebook's histograms.
const DISTRIBUTION_TARGET: f32 = 0.85;

/// One row of `pruning_results.json`.
#[derive(Clone, Debug, Serialize)]
struct PruningResult {
    model_name: String,
    target_sparsity: f64,
    actual_global_sparsity: f64,
    layer_sparsity: BTreeMap<String, f64>,
    oneshot_accuracy: f64,
    oneshot_loss: f64,
    finetuned_accuracy: f64,
    finetuned_loss: f64,
    inference_latency_ms: f64,
    dense_mpk_bytes: u64,
    zstd_compressed_bytes: u64,
    theoretical_csr_bytes: u64,
}

impl PruningResult {
    fn new(
        model_name: String,
        target_sparsity: f64,
        sparsity: &SparsityReport,
        oneshot: EvalMetrics,
        finetuned: EvalMetrics,
        inference_latency_ms: f64,
        sizes: FileSizes,
    ) -> Self {
        Self {
            model_name,
            target_sparsity,
            actual_global_sparsity: sparsity.global,
            layer_sparsity: sparsity.layer_map(),
            oneshot_accuracy: oneshot.accuracy,
            oneshot_loss: oneshot.loss,
            finetuned_accuracy: finetuned.accuracy,
            finetuned_loss: finetuned.loss,
            inference_latency_ms,
            dense_mpk_bytes: sizes.dense_bytes,
            zstd_compressed_bytes: sizes.zstd_bytes,
            theoretical_csr_bytes: theoretical_csr_bytes(sparsity),
        }
    }
}

/// Layer name -> flat weights.
type LayerValues = BTreeMap<String, Vec<f32>>;

/// Content of `pruning_weight_distributions.json`.
#[derive(Serialize)]
struct WeightDistributionRecord {
    baseline_fp32: LayerValues,
    pruned_85_oneshot: LayerValues,
    pruned_85_finetuned: LayerValues,
}

/// Weights of the layers the notebook draws histograms for.
fn distribution_weights(model: &TeacherCNN) -> LayerValues {
    DISTRIBUTION_LAYERS
        .iter()
        .map(|layer| (layer.to_string(), weight_vector(model, layer)))
        .collect()
}

/// Targets requested with `--target-sparsity X`, or the default sweep.
fn requested_targets(args: &[String]) -> Result<Vec<f32>> {
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--target-sparsity" {
            let value = args
                .next()
                .context("--target-sparsity requires a value such as 0.85")?;
            let target: f32 = value
                .parse()
                .ok()
                .context("--target-sparsity must be a number between 0 and 1")?;
            ensure!(
                (0.0..=1.0).contains(&target),
                "--target-sparsity must be between 0 and 1"
            );
            return Ok(vec![target]);
        }
    }
    Ok(DEFAULT_TARGETS.to_vec())
}

fn summary_table(results: &[PruningResult]) -> ConsoleTable {
    let mut table = ConsoleTable::new([
        Column::left("model", 18),
        Column::right("target%", 10),
        Column::right("actual%", 10),
        Column::right("oneshot_acc", 12),
        Column::right("ft_acc", 12),
        Column::right("latency_ms", 14),
        Column::right("dense_bytes", 12),
    ]);
    for result in results {
        table.push_row([
            result.model_name.clone(),
            format!("{:.1}%", result.target_sparsity * 100.0),
            format!("{:.2}%", result.actual_global_sparsity * 100.0),
            format!("{:.4}", result.oneshot_accuracy),
            format!("{:.4}", result.finetuned_accuracy),
            format!("{:.3}", result.inference_latency_ms),
            result.dense_mpk_bytes.to_string(),
        ]);
    }
    table
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let targets = requested_targets(&args)?;

    let data_dir = data_dir();
    let checkpoint_dir = checkpoints_dir();
    let metrics_dir = metrics_dir();
    ensure_dir(&checkpoint_dir)?;
    ensure_dir(&metrics_dir)?;

    let eval_device = Device::default();
    let train_device = Device::default().autodiff();
    let baseline = load_teacher(&teacher_checkpoint_path(), &eval_device)?;
    let test = test_loader(&data_dir)?;

    let baseline_metrics = evaluate(&baseline, test.clone(), &eval_device)?;
    let baseline_latency = measure_latency(&baseline, test.clone(), &eval_device)?;
    let baseline_checkpoint = checkpoint_dir.join("baseline_fp32.mpk");
    save_model(&baseline, &baseline_checkpoint)?;

    let mut results = vec![PruningResult::new(
        "baseline_fp32".to_string(),
        0.0,
        &compute_sparsity_report(&baseline),
        baseline_metrics,
        baseline_metrics,
        baseline_latency,
        measure_file_sizes(&baseline_checkpoint)?,
    )];
    let mut distribution_oneshot = None;
    let mut distribution_finetuned = None;

    for target in targets {
        let threshold = compute_global_threshold(&baseline, target);
        let mut pruner = MagnitudePruner::new(threshold);
        let oneshot = baseline.clone().map(&mut pruner);
        let oneshot_metrics = evaluate(&oneshot, test.clone(), &eval_device)?;

        let mut mask_enforcer = MaskEnforcer::new(pruner.masks().clone());
        // A fresh loader per target, so that no shuffling state is carried
        // over from the fine-tuning runs of the previous targets.
        let finetuned = fine_tune(
            oneshot.clone(),
            train_loader(&data_dir)?,
            test.clone(),
            &train_device,
            &eval_device,
            &mut mask_enforcer,
        )?
        .valid()
        .to_device(&eval_device);
        let finetuned_metrics = evaluate(&finetuned, test.clone(), &eval_device)?;
        let latency = measure_latency(&finetuned, test.clone(), &eval_device)?;

        let percentage = (target * 100.0).round() as usize;
        let checkpoint = checkpoint_dir.join(format!("pruned_{percentage}_ft.mpk"));
        save_model(&finetuned, &checkpoint)?;

        if target == DISTRIBUTION_TARGET {
            distribution_oneshot = Some(distribution_weights(&oneshot));
            distribution_finetuned = Some(distribution_weights(&finetuned));
        }
        results.push(PruningResult::new(
            format!("pruned_{percentage}"),
            target as f64,
            &compute_sparsity_report(&finetuned),
            oneshot_metrics,
            finetuned_metrics,
            latency,
            measure_file_sizes(&checkpoint)?,
        ));
    }

    let distributions = WeightDistributionRecord {
        baseline_fp32: distribution_weights(&baseline),
        pruned_85_oneshot: distribution_oneshot.unwrap_or_default(),
        pruned_85_finetuned: distribution_finetuned.unwrap_or_default(),
    };
    write_json_pretty(&metrics_dir.join("pruning_results.json"), &results)?;
    write_json_pretty(
        &metrics_dir.join("pruning_weight_distributions.json"),
        &distributions,
    )?;

    println!("{}", summary_table(&results));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    fn sample_result() -> PruningResult {
        let sparsity = SparsityReport {
            global: 0.8500004171115857,
            conv1: 0.03515625,
            conv2: 0.3829345703125,
            linear1: 0.8571133083767362,
            linear2: 0.503125,
        };
        PruningResult::new(
            "pruned_85".to_string(),
            0.85_f32 as f64,
            &sparsity,
            EvalMetrics {
                accuracy: 0.7377,
                loss: 0.7421,
            },
            EvalMetrics {
                accuracy: 0.9086,
                loss: 0.2553,
            },
            792.89887,
            FileSizes {
                dense_bytes: 9_593_384,
                zstd_bytes: 2_018_774,
            },
        )
    }

    #[test]
    fn default_sweep_is_used_without_arguments() {
        assert_eq!(requested_targets(&[]).unwrap(), DEFAULT_TARGETS);
        assert_eq!(
            requested_targets(&args(&["--other"])).unwrap(),
            DEFAULT_TARGETS
        );
    }

    #[test]
    fn single_target_is_parsed_and_validated() {
        let parse = |values: &[&str]| requested_targets(&args(values));

        assert_eq!(parse(&["--target-sparsity", "0.85"]).unwrap(), [0.85]);
        assert_eq!(parse(&["--target-sparsity", "1"]).unwrap(), [1.0]);
        assert!(parse(&["--target-sparsity"]).is_err());
        assert!(parse(&["--target-sparsity", "many"]).is_err());
        assert!(parse(&["--target-sparsity", "1.5"]).is_err());
        assert!(parse(&["--target-sparsity", "-0.1"]).is_err());
    }

    #[test]
    fn the_exported_target_is_part_of_the_default_sweep() {
        assert!(DEFAULT_TARGETS.contains(&DISTRIBUTION_TARGET));
    }

    #[test]
    fn result_serializes_with_the_notebook_keys() {
        let json = serde_json::to_string(&sample_result()).unwrap();
        let expected = [
            "model_name",
            "target_sparsity",
            "actual_global_sparsity",
            "layer_sparsity",
            "conv1",
            "conv2",
            "linear1",
            "linear2",
            "oneshot_accuracy",
            "oneshot_loss",
            "finetuned_accuracy",
            "finetuned_loss",
            "inference_latency_ms",
            "dense_mpk_bytes",
            "zstd_compressed_bytes",
            "theoretical_csr_bytes",
        ];

        let mut rest = json.as_str();
        for key in expected {
            let needle = format!("\"{key}\":");
            let position = rest
                .find(&needle)
                .unwrap_or_else(|| panic!("key {key} is missing or out of order in {json}"));
            rest = &rest[position + needle.len()..];
        }
        assert_eq!(json.matches("\":").count(), expected.len());
    }

    #[test]
    fn table_matches_the_original_format_strings() {
        let result = sample_result();
        let expected = [
            format!(
                "{:<18} {:>10} {:>10} {:>12} {:>12} {:>14} {:>12}",
                "model", "target%", "actual%", "oneshot_acc", "ft_acc", "latency_ms", "dense_bytes"
            ),
            format!(
                "{:<18} {:>9.1}% {:>9.2}% {:>12.4} {:>12.4} {:>14.3} {:>12}",
                result.model_name,
                result.target_sparsity * 100.0,
                result.actual_global_sparsity * 100.0,
                result.oneshot_accuracy,
                result.finetuned_accuracy,
                result.inference_latency_ms,
                result.dense_mpk_bytes,
            ),
        ]
        .join("\n");

        assert_eq!(summary_table(&[result]).to_string(), expected);
    }
}
