//! Result records of the quantization experiment and their console summary.
//!
//! The serialized field names and their order define the layout of
//! `artifacts/metrics/quantization_results.json` and
//! `quantization_weight_distributions.json`, which the notebook reads.

use std::collections::BTreeMap;

use serde::Serialize;

use super::bitpack::packed_len;
use super::layers::{LAYERS, LayerSnapshot};
use super::{IntFormat, QuantVariant};
use crate::experiment::{Column, ConsoleTable};

/// One row of `quantization_results.json`.
#[derive(Clone, Debug, Serialize)]
pub struct QuantizationResult {
    pub model_name: String,
    pub quant_scheme: String,
    pub accuracy: f64,
    pub loss: f64,
    pub accuracy_delta_vs_baseline: f64,
    pub inference_latency_ms: f64,
    pub dense_mpk_bytes: u64,
    pub zstd_compressed_bytes: u64,
    pub theoretical_bytes: u64,
    pub per_layer_quantization_mse: BTreeMap<String, f64>,
    pub per_layer_quantization_sse: BTreeMap<String, f64>,
}

/// Raw per-tensor quantization data of selected layers, for the histograms.
#[derive(Clone, Debug, Serialize)]
pub struct PerTensorDistributions {
    pub bits: u32,
    pub q_max: i32,
    pub dequantized_fp32: BTreeMap<String, Vec<f32>>,
    pub int_values: BTreeMap<String, Vec<i32>>,
    pub scale: BTreeMap<String, f32>,
}

impl PerTensorDistributions {
    pub fn new(format: IntFormat) -> Self {
        Self {
            bits: format.bits(),
            q_max: format.q_max() as i32,
            dequantized_fp32: BTreeMap::new(),
            int_values: BTreeMap::new(),
            scale: BTreeMap::new(),
        }
    }

    pub fn insert(&mut self, layer: &str, ints: Vec<i32>, scale: f32, dequantized: Vec<f32>) {
        self.int_values.insert(layer.to_string(), ints);
        self.scale.insert(layer.to_string(), scale);
        self.dequantized_fp32.insert(layer.to_string(), dequantized);
    }
}

/// Size of the FP32 model in bytes: 4 bytes per weight and per bias.
pub fn fp32_bytes(layers: &[LayerSnapshot]) -> u64 {
    layers
        .iter()
        .map(|layer| layer.num_params() as u64 * 4)
        .sum()
}

/// Smallest possible size of a quantized model, without container overhead.
///
/// Per layer: `ceil(weights * bits / 8)` bytes of packed values, 4 bytes per
/// F32 scale and 4 bytes per FP32 bias.
pub fn theoretical_bytes(layers: &[LayerSnapshot], variant: QuantVariant) -> u64 {
    layers
        .iter()
        .map(|layer| {
            let scales = variant.granularity.scale_count(&layer.weights.shape);
            let weight_bytes = packed_len(layer.weights.values.len(), variant.format);
            (weight_bytes + 4 * scales + 4 * layer.bias.len()) as u64
        })
        .sum()
}

/// Accuracy, latency and size of the baseline followed by every variant.
pub fn summary_table(
    baseline: &QuantizationResult,
    results: &[QuantizationResult],
) -> ConsoleTable {
    let mut table = ConsoleTable::new([
        Column::left("model", 32),
        Column::right("accuracy", 9),
        Column::right("loss", 9),
        Column::right("delta_acc", 10),
        Column::right("latency_ms", 12),
        Column::right("dense_B", 12),
        Column::right("zstd_B", 12),
        Column::right("theor_B", 12),
    ]);
    for result in std::iter::once(baseline).chain(results) {
        table.push_row([
            result.model_name.clone(),
            format!("{:.4}", result.accuracy),
            format!("{:.4}", result.loss),
            format!("{:+.4}", result.accuracy_delta_vs_baseline),
            format!("{:.3}", result.inference_latency_ms),
            result.dense_mpk_bytes.to_string(),
            result.zstd_compressed_bytes.to_string(),
            result.theoretical_bytes.to_string(),
        ]);
    }
    table
}

/// Per-layer weight MSE of every variant.
pub fn mse_table(results: &[QuantizationResult]) -> ConsoleTable {
    let mut columns = vec![Column::left("model", 32)];
    columns.extend(LAYERS.map(|layer| Column::right(layer, 14)));

    let mut table = ConsoleTable::new(columns);
    for result in results {
        let mut row = vec![result.model_name.clone()];
        row.extend(LAYERS.map(|layer| {
            let mse = result.per_layer_quantization_mse.get(layer);
            format!("{:.3e}", mse.copied().unwrap_or(f64::NAN))
        }));
        table.push_row(row);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantization::math::LayerWeights;
    use crate::quantization::{CalibrationMethod, Granularity};

    /// Layers with the shapes of `TeacherCNN` (values are irrelevant here).
    fn teacher_layers() -> Vec<LayerSnapshot> {
        let shapes: [(&'static str, &[usize], usize); 4] = [
            ("conv1", &[64, 1, 2, 2], 64),
            ("conv2", &[128, 64, 2, 2], 128),
            ("linear1", &[4608, 512], 512),
            ("linear2", &[512, 10], 10),
        ];
        shapes
            .into_iter()
            .map(|(name, shape, bias)| LayerSnapshot {
                name,
                weights: LayerWeights {
                    values: vec![0.0; shape.iter().product()],
                    shape: shape.to_vec(),
                },
                bias: vec![0.0; bias],
            })
            .collect()
    }

    fn result(name: &str, delta: f64) -> QuantizationResult {
        let mse = LAYERS
            .iter()
            .zip([4.221e-6, 1.476e-6, 5.161e-7, 2.53e-7])
            .map(|(layer, mse)| (layer.to_string(), mse))
            .collect();
        QuantizationResult {
            model_name: name.into(),
            quant_scheme: "scheme".into(),
            accuracy: 0.8638,
            loss: 0.36806796,
            accuracy_delta_vs_baseline: delta,
            inference_latency_ms: 757.40814,
            dense_mpk_bytes: 2_515_752,
            zstd_compressed_bytes: 2_222_222,
            theoretical_bytes: 2_400_312,
            per_layer_quantization_mse: mse,
            per_layer_quantization_sse: BTreeMap::new(),
        }
    }

    /// Values taken from `artifacts/metrics/quantization_results.json`.
    #[test]
    fn theoretical_sizes_reproduce_the_stored_results() {
        use CalibrationMethod::MinMax;
        use Granularity::{PerChannel, PerTensor};
        let layers = teacher_layers();
        let bytes = |format, granularity| {
            theoretical_bytes(&layers, QuantVariant::new(format, MinMax, granularity))
        };

        assert_eq!(fp32_bytes(&layers), (2_397_440 + 714) * 4);
        assert_eq!(bytes(IntFormat::INT8, PerTensor), 2_400_312);
        assert_eq!(bytes(IntFormat::INT8, PerChannel), 2_403_152);
        assert_eq!(bytes(IntFormat::INT4, PerTensor), 1_201_592);
        assert_eq!(bytes(IntFormat::INT4, PerChannel), 1_204_432);
        assert_eq!(bytes(IntFormat::INT2, PerTensor), 602_232);
        assert_eq!(bytes(IntFormat::INT2, PerChannel), 605_072);
    }

    #[test]
    fn summary_table_matches_the_original_format_strings() {
        let baseline = result("baseline_fp32", 0.0);
        let variant = result("quant_int8_per_tensor", -0.0006);
        let table = summary_table(&baseline, std::slice::from_ref(&variant)).to_string();

        let mut expected = vec![format!(
            "{:<32} {:>9} {:>9} {:>10} {:>12} {:>12} {:>12} {:>12}",
            "model", "accuracy", "loss", "delta_acc", "latency_ms", "dense_B", "zstd_B", "theor_B"
        )];
        for r in [&baseline, &variant] {
            expected.push(format!(
                "{:<32} {:>9.4} {:>9.4} {:>+10.4} {:>12.3} {:>12} {:>12} {:>12}",
                r.model_name,
                r.accuracy,
                r.loss,
                r.accuracy_delta_vs_baseline,
                r.inference_latency_ms,
                r.dense_mpk_bytes,
                r.zstd_compressed_bytes,
                r.theoretical_bytes,
            ));
        }
        assert_eq!(table, expected.join("\n"));
    }

    #[test]
    fn mse_table_matches_the_original_format_strings() {
        let variant = result("quant_int8_per_tensor", -0.0006);
        let table = mse_table(std::slice::from_ref(&variant)).to_string();

        let m = &variant.per_layer_quantization_mse;
        let expected = [
            format!(
                "{:<32} {:>14} {:>14} {:>14} {:>14}",
                "model", "conv1", "conv2", "linear1", "linear2"
            ),
            format!(
                "{:<32} {:>14.3e} {:>14.3e} {:>14.3e} {:>14.3e}",
                variant.model_name, m["conv1"], m["conv2"], m["linear1"], m["linear2"]
            ),
        ]
        .join("\n");
        assert_eq!(table, expected);
    }

    #[test]
    fn distributions_serialize_with_the_notebook_keys() {
        let mut distributions = PerTensorDistributions::new(IntFormat::INT4);
        distributions.insert("conv1", vec![-7, 0, 7], 0.5, vec![-3.5, 0.0, 3.5]);

        assert_eq!(
            serde_json::to_string(&distributions).unwrap(),
            r#"{"bits":4,"q_max":7,"dequantized_fp32":{"conv1":[-3.5,0.0,3.5]},"int_values":{"conv1":[-7,0,7]},"scale":{"conv1":0.5}}"#
        );
    }

    #[test]
    fn results_serialize_with_the_notebook_keys() {
        let json = serde_json::to_string(&result("quant_int8_per_tensor", -0.0006)).unwrap();
        let expected = [
            "model_name",
            "quant_scheme",
            "accuracy",
            "loss",
            "accuracy_delta_vs_baseline",
            "inference_latency_ms",
            "dense_mpk_bytes",
            "zstd_compressed_bytes",
            "theoretical_bytes",
            "per_layer_quantization_mse",
            "per_layer_quantization_sse",
        ];

        // Every key must be present, in this order.
        let mut rest = json.as_str();
        for key in expected {
            let needle = format!("\"{key}\":");
            let position = rest
                .find(&needle)
                .unwrap_or_else(|| panic!("key {key} is missing or out of order in {json}"));
            rest = &rest[position + needle.len()..];
        }
        assert_eq!(json.matches("\":").count(), expected.len() + LAYERS.len());
    }
}
