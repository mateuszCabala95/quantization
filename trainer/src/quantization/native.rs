//! INT8 per-tensor quantization that uses Burn's native Q8S storage where possible.
//!
//! Burn 0.22.1 packs Q8S values four to a `u32` (`QuantStore::PackedU32`). On
//! the `wgpu` backend the result is only correct when the packing runs along
//! the last axis, which requires the last dimension to be divisible by 4. In
//! `TeacherCNN` this holds for `linear1` (`[4608, 512]`) only; `conv1`, `conv2`
//! (`[.., 2, 2]`) and `linear2` (`[512, 10]`) would be packed along an outer
//! axis and compute wrong outputs.
//!
//! Hence the hybrid: `linear1` is natively quantized and the other layers are
//! fake-quantized with the same symmetric MinMax math (`scale = max|W| / 127`).

use std::collections::BTreeMap;

use anyhow::Result;
use burn::module::{Module, ParamGroup, Quantizer};
use burn::tensor::quantization::{Calibration, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use model_core::model::TeacherCNN;

use super::QuantVariant;
use super::fake_quant::FakeQuantizer;
use super::layers::{LayerSnapshot, layer_weights};
use super::math::{error_stats, quantize_symmetric};
use super::report::PerTensorDistributions;
use crate::constants::DISTRIBUTION_LAYERS;

/// How many int8 values recovered from a layer differ from `round(W / scale)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TieMismatch {
    pub layer: &'static str,
    pub differing: usize,
    pub total: usize,
}

/// Result of [`quantize_int8_hybrid`].
pub struct HybridInt8 {
    pub model: TeacherCNN,
    /// Layers stored in Burn's native Q8S representation.
    pub native_layers: Vec<&'static str>,
    pub mse: BTreeMap<String, f64>,
    pub sse: BTreeMap<String, f64>,
    pub distributions: PerTensorDistributions,
    /// One entry per exported layer (see [`DISTRIBUTION_LAYERS`]).
    pub tie_mismatches: Vec<TieMismatch>,
}

impl HybridInt8 {
    /// Description stored in the `quant_scheme` field of the results.
    pub fn scheme_description(&self) -> String {
        format!(
            "Q8S symmetric int8, per-tensor F32 scale = max|W|/127 (MinMax over the weights), weight-only PTQ; \
             biases and activations FP32. Native Burn QuantScheme (PackedU32(0)) for {:?}; \
             remaining layers fake-quantized with identical Q8S math because Burn 0.22.1/wgpu miscomputes \
             outer-axis-packed Q8S tensors (last dim not divisible by 4)",
            self.native_layers
        )
    }
}

/// Whether Burn 0.22.1 can pack a tensor of this shape along its last axis.
fn supports_native_q8s(shape: &[usize]) -> bool {
    shape.last().is_some_and(|last| last.is_multiple_of(4))
}

/// Quantizes `baseline` to int8 with one MinMax scale per weight tensor.
///
/// `layers` must be the snapshot of `baseline`; it provides the shapes and
/// the FP32 reference the errors are measured against.
///
/// # Panics
///
/// Panics if `int8 * scale` does not reproduce the weights read back from
/// the quantized model, which would mean that the model and the reference
/// quantizer disagree on the scale.
pub fn quantize_int8_hybrid(baseline: &TeacherCNN, layers: &[LayerSnapshot]) -> Result<HybridInt8> {
    let variant = QuantVariant::INT8_PER_TENSOR;
    let format = variant.format;
    let (native, fake): (Vec<&LayerSnapshot>, Vec<&LayerSnapshot>) = layers
        .iter()
        .partition(|layer| supports_native_q8s(&layer.weights.shape));
    let native_layers: Vec<&'static str> = native.iter().map(|layer| layer.name).collect();
    let fake_layers: Vec<&'static str> = fake.iter().map(|layer| layer.name).collect();

    let mut fake_quantizer = FakeQuantizer::new(variant, &fake_layers);
    let mut model = baseline.clone().map(&mut fake_quantizer);
    fake_quantizer.finish()?;

    for layer in &native_layers {
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q8S)
            .with_store(QuantStore::PackedU32(0))
            .per_tensor(ScaleDtype::F32);
        let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
        model = model.quantize_weights_group(
            &mut quantizer,
            ParamGroup::from_path(format!("{layer}.weight")),
        );
    }

    // Everything below is measured on the weights read back from the model,
    // so it covers Burn's own quantizer as well as ours.
    let mut mse = BTreeMap::new();
    let mut sse = BTreeMap::new();
    let mut distributions = PerTensorDistributions::new(format);
    let mut tie_mismatches = Vec::new();
    for layer in layers {
        let name = layer.name;
        let reference = &layer.weights;
        let dequantized = layer_weights(&model, name, native_layers.contains(&name))?;
        let error = error_stats(reference, &dequantized);
        mse.insert(name.to_string(), error.mse);
        sse.insert(name.to_string(), error.sse);

        if !DISTRIBUTION_LAYERS.contains(&name) {
            continue;
        }
        let q_max = format.q_max();
        let (reference_ints, scales) =
            quantize_symmetric(reference, None, q_max, variant.calibration);
        let scale = scales[0];
        let ints: Vec<i32> = dequantized
            .values
            .iter()
            .map(|v| (v / scale).round().clamp(-q_max, q_max) as i32)
            .collect();
        let worst = ints
            .iter()
            .zip(&dequantized.values)
            .fold(0.0_f32, |worst, (&q, v)| {
                worst.max((q as f32 * scale - v).abs())
            });
        assert!(
            worst <= 1e-3 * scale,
            "{name}: int8 * scale does not reproduce the dequantized weights (max error {worst})"
        );

        tie_mismatches.push(TieMismatch {
            layer: name,
            differing: ints
                .iter()
                .zip(&reference_ints)
                .filter(|(a, b)| **a != **b as i32)
                .count(),
            total: ints.len(),
        });
        distributions.insert(name, ints, scale, dequantized.values);
    }

    Ok(HybridInt8 {
        model,
        native_layers,
        mse,
        sse,
        distributions,
        tie_mismatches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_tensors_with_a_last_dim_divisible_by_4_are_native() {
        assert!(!supports_native_q8s(&[64, 1, 2, 2])); // conv1
        assert!(!supports_native_q8s(&[128, 64, 2, 2])); // conv2
        assert!(supports_native_q8s(&[4608, 512])); // linear1
        assert!(!supports_native_q8s(&[512, 10])); // linear2
        assert!(!supports_native_q8s(&[]));
    }
}
