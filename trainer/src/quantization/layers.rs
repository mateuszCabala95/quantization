//! Name-based access to the weight and bias tensors of `TeacherCNN`.

use anyhow::{Result, anyhow, bail};
use burn::module::Param;
use burn::prelude::Tensor;
use model_core::model::TeacherCNN;

use super::math::LayerWeights;

/// Weight layers of `TeacherCNN` in forward order.
pub const LAYERS: [&str; 4] = TeacherCNN::WEIGHT_LAYERS;

/// FP32 weights and bias of one layer, read back from a model.
#[derive(Clone, Debug)]
pub struct LayerSnapshot {
    pub name: &'static str,
    pub weights: LayerWeights,
    pub bias: Vec<f32>,
}

impl LayerSnapshot {
    /// Number of parameters (weights and biases) in the layer.
    pub fn num_params(&self) -> usize {
        self.weights.values.len() + self.bias.len()
    }
}

/// Reads the weights and biases of every weight layer of an FP32 model.
pub fn snapshot_layers(model: &TeacherCNN) -> Result<Vec<LayerSnapshot>> {
    LAYERS
        .iter()
        .map(|&name| {
            Ok(LayerSnapshot {
                name,
                weights: layer_weights(model, name, false)?,
                bias: bias_values(model, name)?,
            })
        })
        .collect()
}

/// Copies a tensor to host memory as row-major `f32` values.
pub(super) fn tensor_weights<const D: usize>(tensor: Tensor<D>) -> Result<LayerWeights> {
    let shape = tensor.dims().to_vec();
    let values = tensor
        .into_data()
        .try_to_vec::<f32>()
        .map_err(|error| anyhow!("weights are not readable as f32: {error:?}"))?;
    Ok(LayerWeights { values, shape })
}

/// Reads the weight tensor of `layer`.
///
/// `dequantize` must be set for a tensor stored in Burn's native quantized
/// representation; it converts the tensor back to FP32 before the readback.
pub fn layer_weights(model: &TeacherCNN, layer: &str, dequantize: bool) -> Result<LayerWeights> {
    fn read<const D: usize>(param: &Param<Tensor<D>>, dequantize: bool) -> Result<LayerWeights> {
        let tensor = param.val();
        tensor_weights(if dequantize {
            tensor.dequantize()
        } else {
            tensor
        })
    }

    match layer {
        "conv1" => read(&model.conv1().weight, dequantize),
        "conv2" => read(&model.conv2().weight, dequantize),
        "linear1" => read(&model.linear1().weight, dequantize),
        "linear2" => read(&model.linear2().weight, dequantize),
        other => bail!("unknown layer {other}"),
    }
}

/// Reads the bias of `layer`; empty when the layer has none.
pub fn bias_values(model: &TeacherCNN, layer: &str) -> Result<Vec<f32>> {
    let bias = match layer {
        "conv1" => model.conv1().bias.as_ref(),
        "conv2" => model.conv2().bias.as_ref(),
        "linear1" => model.linear1().bias.as_ref(),
        "linear2" => model.linear2().bias.as_ref(),
        other => bail!("unknown layer {other}"),
    };
    match bias {
        Some(bias) => Ok(tensor_weights(bias.val())?.values),
        None => Ok(Vec::new()),
    }
}
