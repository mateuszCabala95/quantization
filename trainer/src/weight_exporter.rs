//! JSON export and import of single `TeacherCNN` layers.
//!
//! The payload is the exchange format of the "externally optimized `fc2`"
//! experiment: a layer is exported, modified outside of Rust and loaded back.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use anyhow::{Context, Result, bail};
use burn::module::Param;
use burn::prelude::Device;
use burn::tensor::{Tensor, TensorData};
use model_core::model::TeacherCNN;
use serde::{Deserialize, Serialize};

use crate::experiment::write_json_pretty;

/// Alias of `linear2` used by the `fc2` experiment files.
const FC2: &str = "fc2";

#[derive(Serialize, Deserialize)]
pub struct LayerWeightsPayload {
    pub layer_name: String,
    pub shape: Vec<usize>,
    pub weights: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

fn tensor_values<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .convert::<f32>()
        .try_to_vec()
        .map_err(|error| anyhow::anyhow!("cannot read tensor values as f32: {error:?}"))
}

fn payload<const D: usize>(
    layer_name: &str,
    weight: &Param<Tensor<D>>,
    bias: Option<&Param<Tensor<1>>>,
) -> Result<LayerWeightsPayload> {
    let bias = bias.map(|bias| tensor_values(bias.val())).transpose()?;
    let weight = weight.val();
    let shape = weight.shape().dims::<D>().to_vec();

    Ok(LayerWeightsPayload {
        layer_name: layer_name.to_string(),
        shape,
        weights: tensor_values(weight)?,
        bias,
    })
}

/// Builds the payload of a layer selected by name (`fc2` is `linear2`).
fn layer_payload(model: &TeacherCNN, layer_name: &str) -> Result<LayerWeightsPayload> {
    match layer_name {
        "conv1" => {
            let layer = model.conv1();
            payload(layer_name, &layer.weight, layer.bias.as_ref())
        }
        "conv2" => {
            let layer = model.conv2();
            payload(layer_name, &layer.weight, layer.bias.as_ref())
        }
        "linear1" => {
            let layer = model.linear1();
            payload(layer_name, &layer.weight, layer.bias.as_ref())
        }
        "linear2" | FC2 => {
            let layer = model.linear2();
            payload(layer_name, &layer.weight, layer.bias.as_ref())
        }
        _ => bail!("Nieznana warstwa: {layer_name}"),
    }
}

/// Exports `conv1`, `conv2`, `linear1`, `linear2` or `fc2` to a JSON payload.
pub fn export_layer_to_json(
    model: &TeacherCNN,
    layer_name: &str,
    output_path: impl AsRef<Path>,
) -> Result<()> {
    write_json_pretty(output_path.as_ref(), &layer_payload(model, layer_name)?)
}

/// Exports the output layer under the name `fc2`.
pub fn export_fc2_to_json(model: &TeacherCNN, output_path: impl AsRef<Path>) -> Result<()> {
    export_layer_to_json(model, FC2, output_path)
}

fn read_payload(json_path: &Path) -> Result<LayerWeightsPayload> {
    let file = File::open(json_path)
        .with_context(|| format!("cannot open weight payload {}", json_path.display()))?;
    serde_json::from_reader(BufReader::new(file))
        .with_context(|| format!("cannot parse weight payload {}", json_path.display()))
}

/// Replaces the layer named in the payload, after validating shapes.
pub fn apply_llm_weights(
    mut model: TeacherCNN,
    json_path: impl AsRef<Path>,
    device: &Device,
) -> Result<TeacherCNN> {
    let payload = read_payload(json_path.as_ref())?;

    match payload.layer_name.as_str() {
        "conv1" => {
            let layer = model.conv1_mut();
            replace_layer(&mut layer.weight, &mut layer.bias, payload, device)?;
        }
        "conv2" => {
            let layer = model.conv2_mut();
            replace_layer(&mut layer.weight, &mut layer.bias, payload, device)?;
        }
        "linear1" => {
            let layer = model.linear1_mut();
            replace_layer(&mut layer.weight, &mut layer.bias, payload, device)?;
        }
        "linear2" | FC2 => {
            let layer = model.linear2_mut();
            replace_layer(&mut layer.weight, &mut layer.bias, payload, device)?;
        }
        other => bail!("Nieznana warstwa: {other}"),
    }

    Ok(model)
}

/// Like [`apply_llm_weights`], but accepts only an `fc2` payload.
pub fn apply_llm_weights_fc2(
    mut model: TeacherCNN,
    json_path: impl AsRef<Path>,
    device: &Device,
) -> Result<TeacherCNN> {
    let payload = read_payload(json_path.as_ref())?;

    if payload.layer_name != FC2 {
        bail!(
            "Nieprawidłowa warstwa w payloadzie fc2: {}",
            payload.layer_name
        );
    }

    let layer = model.linear2_mut();
    replace_layer(&mut layer.weight, &mut layer.bias, payload, device)?;

    Ok(model)
}

/// Swaps a layer's weight (and bias, when the payload has one) for the payload values.
///
/// The parameters are rebuilt with `Param::from_tensor`, i.e. as fresh FP32
/// parameters on `device`.
fn replace_layer<const D: usize>(
    weight: &mut Param<Tensor<D>>,
    bias: &mut Option<Param<Tensor<1>>>,
    payload: LayerWeightsPayload,
    device: &Device,
) -> Result<()> {
    let expected = weight.val().shape().dims::<D>();
    if payload.shape != expected || payload.weights.len() != expected.iter().product::<usize>() {
        bail!("Nieprawidłowy kształt wag {}", payload.layer_name);
    }

    *weight = Param::from_tensor(Tensor::from_data(
        TensorData::new(payload.weights, payload.shape),
        device,
    ));
    set_bias(bias, payload.bias, device)
}

fn set_bias(
    target: &mut Option<Param<Tensor<1>>>,
    bias: Option<Vec<f32>>,
    device: &Device,
) -> Result<()> {
    let Some(values) = bias else {
        return Ok(());
    };
    let Some(current) = target.as_ref() else {
        bail!("Plik zawiera bias, ale warstwa go nie posiada");
    };

    let [expected] = current.val().shape().dims::<1>();
    if values.len() != expected {
        bail!("Nieprawidłowy rozmiar biasu");
    }

    *target = Some(Param::from_tensor(Tensor::from_data(
        TensorData::new(values, vec![expected]),
        device,
    )));
    Ok(())
}
