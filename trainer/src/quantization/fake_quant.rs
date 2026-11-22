//! Fake quantization: weights are quantized and immediately dequantized, so
//! the model keeps FP32 tensors that hold only representable values.
//!
//! Inference therefore runs the ordinary FP32 path (same latency as the
//! baseline) while accuracy reflects the quantization error. The integers
//! themselves go to the bit-packed [`QuantCheckpoint`].

use std::collections::BTreeMap;

use anyhow::{Error, Result, ensure};
use burn::module::{Module, ModuleMapper, Param};
use burn::prelude::Tensor;
use burn::tensor::TensorData;
use model_core::model::TeacherCNN;

use super::checkpoint::{QuantCheckpoint, QuantLayer};
use super::layers::{LAYERS, bias_values, tensor_weights};
use super::math::{ErrorStats, dequantize_symmetric, error_stats, quantize_symmetric};
use super::report::PerTensorDistributions;
use super::{Granularity, QuantVariant};
use crate::constants::DISTRIBUTION_LAYERS;

/// Quantization of one weight tensor, as recorded by [`FakeQuantizer`].
#[derive(Clone, Debug)]
pub struct QuantizedLayer {
    pub name: &'static str,
    pub shape: Vec<usize>,
    pub channel_axis: Option<usize>,
    /// Quantized integers in `[-q_max, q_max]`, row-major.
    pub values: Vec<i8>,
    pub scales: Vec<f32>,
    /// `values * scale`: the weights the fake-quantized model actually uses.
    pub dequantized: Vec<f32>,
    /// Error of `dequantized` against the original weights.
    pub error: ErrorStats,
}

/// [`ModuleMapper`] that replaces weight tensors with their fake-quantized version.
///
/// Only parameters of rank 2 or higher that belong to one of the target
/// layers are touched; rank-1 parameters (biases) always pass through.
///
/// `ModuleMapper::map_float` cannot return an error, so the first failure is
/// kept and reported by [`finish`](Self::finish), which must be called after
/// the mapping.
pub struct FakeQuantizer {
    variant: QuantVariant,
    targets: Vec<&'static str>,
    /// Field names of the modules currently being visited, outermost first.
    path: Vec<String>,
    layers: Vec<QuantizedLayer>,
    error: Option<Error>,
}

impl FakeQuantizer {
    /// Quantizes the weights of `targets` according to `variant`.
    pub fn new(variant: QuantVariant, targets: &[&'static str]) -> Self {
        Self {
            variant,
            targets: targets.to_vec(),
            path: Vec::new(),
            layers: Vec::new(),
            error: None,
        }
    }

    /// Returns the per-layer records in visiting order.
    ///
    /// Fails if a tensor could not be processed or if the mapper did not
    /// visit exactly the target layers (e.g. after a change of the model).
    pub fn finish(self) -> Result<Vec<QuantizedLayer>> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let visited: Vec<&str> = self.layers.iter().map(|layer| layer.name).collect();
        ensure!(
            visited == self.targets,
            "fake quantization visited layers {visited:?}, expected {:?}",
            self.targets
        );
        Ok(self.layers)
    }

    /// Target layer the mapper is currently inside of, if any.
    fn current_target(&self) -> Option<&'static str> {
        self.path.iter().find_map(|segment| {
            self.targets
                .iter()
                .copied()
                .find(|target| target == segment)
        })
    }

    fn quantize<const D: usize>(
        &mut self,
        name: &'static str,
        tensor: Tensor<D>,
    ) -> Result<Tensor<D>> {
        let QuantVariant {
            format,
            calibration,
            granularity,
        } = self.variant;
        let device = tensor.device();
        let reference = tensor_weights(tensor)?;

        let channel_axis = granularity.channel_axis(reference.shape.len());
        let (values, scales) =
            quantize_symmetric(&reference, channel_axis, format.q_max(), calibration);
        let dequantized = dequantize_symmetric(&values, &scales, &reference.shape, channel_axis);
        let error = error_stats(&reference, &dequantized);

        let data = TensorData::new(dequantized.values.clone(), dequantized.shape.clone());
        self.layers.push(QuantizedLayer {
            name,
            shape: reference.shape,
            channel_axis,
            values,
            scales,
            dequantized: dequantized.values,
            error,
        });
        Ok(Tensor::<D>::from_data(data, &device))
    }
}

impl ModuleMapper for FakeQuantizer {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        // Rank-1 parameters are biases; weight-only quantization keeps them FP32.
        if D <= 1 {
            return param;
        }
        let Some(name) = self.current_target() else {
            return param;
        };

        match self.quantize(name, param.val()) {
            Ok(tensor) => Param::from_tensor(tensor),
            Err(error) => {
                self.error.get_or_insert(error);
                param
            }
        }
    }
}

/// Result of [`fake_quantize`].
pub struct FakeQuantized {
    /// Model whose weights hold the dequantized values.
    pub model: TeacherCNN,
    /// Per-layer mean squared error of the weights.
    pub mse: BTreeMap<String, f64>,
    /// Per-layer sum of squared errors of the weights.
    pub sse: BTreeMap<String, f64>,
    /// Bit-packed integers, scales and FP32 biases.
    pub checkpoint: QuantCheckpoint,
    /// Raw values for the notebook's histograms; per-tensor variants only.
    pub distributions: Option<PerTensorDistributions>,
}

/// Fake-quantizes all four weight layers of `baseline` according to `variant`.
pub fn fake_quantize(baseline: &TeacherCNN, variant: QuantVariant) -> Result<FakeQuantized> {
    let mut quantizer = FakeQuantizer::new(variant, &LAYERS);
    let model = baseline.clone().map(&mut quantizer);
    let quantized = quantizer.finish()?;

    let mut mse = BTreeMap::new();
    let mut sse = BTreeMap::new();
    let mut layers = Vec::with_capacity(quantized.len());
    let mut distributions = (variant.granularity == Granularity::PerTensor)
        .then(|| PerTensorDistributions::new(variant.format));

    for layer in quantized {
        mse.insert(layer.name.to_string(), layer.error.mse);
        sse.insert(layer.name.to_string(), layer.error.sse);

        if let Some(distributions) = distributions
            .as_mut()
            .filter(|_| DISTRIBUTION_LAYERS.contains(&layer.name))
        {
            distributions.insert(
                layer.name,
                layer.values.iter().map(|&q| q as i32).collect(),
                layer.scales[0],
                layer.dequantized,
            );
        }
        layers.push(QuantLayer::pack(
            layer.name,
            &layer.shape,
            layer.channel_axis,
            layer.scales,
            &layer.values,
            bias_values(baseline, layer.name)?,
            variant.format,
        ));
    }

    Ok(FakeQuantized {
        model,
        mse,
        sse,
        checkpoint: QuantCheckpoint::new(variant, layers),
        distributions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quantization::layers::layer_weights;
    use crate::quantization::{CalibrationMethod, IntFormat};
    use burn::prelude::Device;

    /// CPU backend, so the tests need no GPU adapter.
    #[allow(deprecated)]
    fn cpu() -> Device {
        Device::ndarray()
    }

    fn variant(format: IntFormat, granularity: Granularity) -> QuantVariant {
        QuantVariant::new(format, CalibrationMethod::MinMax, granularity)
    }

    #[test]
    fn weights_are_replaced_by_their_dequantized_values() {
        let baseline = TeacherCNN::init(&cpu());
        let variant = variant(IntFormat::INT4, Granularity::PerTensor);
        let quantized = fake_quantize(&baseline, variant).unwrap();
        let format = quantized.checkpoint.format().unwrap();

        assert_eq!(quantized.checkpoint.layers.len(), LAYERS.len());
        for (layer, name) in quantized.checkpoint.layers.iter().zip(LAYERS) {
            assert_eq!(layer.name, name);
            let reference = layer_weights(&baseline, name, false).unwrap();
            let in_model = layer_weights(&quantized.model, name, false).unwrap();

            // The model holds exactly what the checkpoint decodes to.
            assert_eq!(in_model, layer.dequantize(format).unwrap(), "{name}");
            // The checkpoint holds exactly the reference quantization.
            let (values, scales) =
                quantize_symmetric(&reference, None, format.q_max(), variant.calibration);
            assert_eq!(layer.unpack(format).unwrap(), values, "{name}");
            assert_eq!(layer.scales, scales, "{name}");
            assert_eq!(layer.channel_axis, None, "{name}");

            let error = error_stats(&reference, &in_model);
            assert_eq!(quantized.mse[name], error.mse, "{name}");
            assert_eq!(quantized.sse[name], error.sse, "{name}");
        }
    }

    #[test]
    fn biases_stay_fp32_and_are_copied_to_the_checkpoint() {
        let baseline = TeacherCNN::init(&cpu());
        let quantized =
            fake_quantize(&baseline, variant(IntFormat::INT2, Granularity::PerTensor)).unwrap();

        for (layer, name) in quantized.checkpoint.layers.iter().zip(LAYERS) {
            let original = bias_values(&baseline, name).unwrap();
            assert!(!original.is_empty(), "{name}");
            assert_eq!(
                bias_values(&quantized.model, name).unwrap(),
                original,
                "{name}"
            );
            assert_eq!(layer.bias, original, "{name}");
        }
    }

    #[test]
    fn per_channel_scales_follow_the_output_axis() {
        let baseline = TeacherCNN::init(&cpu());
        let quantized =
            fake_quantize(&baseline, variant(IntFormat::INT8, Granularity::PerChannel)).unwrap();

        let layout: Vec<(Option<usize>, usize)> = quantized
            .checkpoint
            .layers
            .iter()
            .map(|layer| (layer.channel_axis, layer.scales.len()))
            .collect();
        // Conv2d [out, in, kh, kw]: axis 0; Linear [d_in, d_out]: axis 1.
        assert_eq!(
            layout,
            [(Some(0), 64), (Some(0), 128), (Some(1), 512), (Some(1), 10)]
        );
        assert!(quantized.distributions.is_none());
    }

    #[test]
    fn distributions_are_exported_for_per_tensor_variants() {
        let baseline = TeacherCNN::init(&cpu());
        let quantized =
            fake_quantize(&baseline, variant(IntFormat::INT4, Granularity::PerTensor)).unwrap();
        let distributions = quantized.distributions.unwrap();

        let layers: Vec<&str> = distributions
            .int_values
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(layers, DISTRIBUTION_LAYERS);
        assert_eq!(distributions.bits, 4);
        assert_eq!(distributions.q_max, 7);
        assert_eq!(distributions.int_values["conv1"].len(), 64 * 2 * 2);
        assert!(
            distributions.int_values["conv1"]
                .iter()
                .all(|q| q.abs() <= 7)
        );
        assert_eq!(
            distributions.scale["conv1"],
            quantized.checkpoint.layers[0].scales[0]
        );
    }

    #[test]
    fn only_the_target_layers_are_quantized() {
        let baseline = TeacherCNN::init(&cpu());
        let mut quantizer = FakeQuantizer::new(
            variant(IntFormat::INT2, Granularity::PerTensor),
            &["conv1", "linear2"],
        );
        let model = baseline.clone().map(&mut quantizer);
        let quantized = quantizer.finish().unwrap();

        let names: Vec<&str> = quantized.iter().map(|layer| layer.name).collect();
        assert_eq!(names, ["conv1", "linear2"]);
        for untouched in ["conv2", "linear1"] {
            assert_eq!(
                layer_weights(&model, untouched, false).unwrap(),
                layer_weights(&baseline, untouched, false).unwrap(),
                "{untouched}"
            );
        }
        assert_ne!(
            layer_weights(&model, "conv1", false).unwrap(),
            layer_weights(&baseline, "conv1", false).unwrap()
        );
    }

    #[test]
    fn missing_target_layers_are_reported() {
        let baseline = TeacherCNN::init(&cpu());
        let mut quantizer = FakeQuantizer::new(
            variant(IntFormat::INT8, Granularity::PerTensor),
            &["conv1", "no_such_layer"],
        );
        let _ = baseline.map(&mut quantizer);

        let error = quantizer.finish().unwrap_err();
        assert!(error.to_string().contains("no_such_layer"), "{error}");
    }
}
