
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::Write;
use model_core::model::TeacherCNN;
use burn::module::Param;
use burn::tensor::{Tensor, TensorData};

#[derive(Serialize, Deserialize)]
pub struct LayerWeightsPayload {
    pub layer_name: String,
    pub shape: Vec<usize>,
    pub weights: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

fn payload<const D: usize>(
    layer_name: &str,
    weight: Tensor< D>,
    bias: Option<Vec<f32>>,
) -> Result<LayerWeightsPayload, Box<dyn std::error::Error>> {
    let shape = weight.shape().dims::<D>().to_vec();
    let weights = weight.into_data().convert::<f32>().try_to_vec()?;
    Ok(LayerWeightsPayload {
        layer_name: layer_name.to_string(),
        shape,
        weights,
        bias,
    })
}

fn bias_data<const D: usize>(
    bias: Option<&burn::module::Param<Tensor<D>>>,
) -> Result<Option<Vec<f32>>, Box<dyn std::error::Error>> {
    bias.map(|bias| {
        bias.val()
            .into_data()
            .convert::<f32>()
            .try_to_vec()
            .map_err(Into::into)
    })
    .transpose()
}

fn write_payload(
    payload: &LayerWeightsPayload,
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let json = serde_json::to_string_pretty(payload)?;
    let mut file = File::create(output_path)?;
    file.write_all(json.as_bytes())?;
    Ok(())
}

pub fn export_layer_to_json(
    model: &TeacherCNN,
    layer_name: &str,
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let payload = match layer_name {
        "conv1" => {
            let layer = model.conv1();
            payload("conv1", layer.weight.val(), bias_data(layer.bias.as_ref())?)?
        }
        "conv2" => {
            let layer = model.conv2();
            payload("conv2", layer.weight.val(), bias_data(layer.bias.as_ref())?)?
        }
        "linear1" => {
            let layer = model.linear1();
            payload("linear1", layer.weight.val(), bias_data(layer.bias.as_ref())?)?
        }
        "linear2" => {
            let layer = model.linear2();
            payload("linear2", layer.weight.val(), bias_data(layer.bias.as_ref())?)?
        }
        "fc2" => {
            let layer = model.linear2();
            payload("fc2", layer.weight.val(), bias_data(layer.bias.as_ref())?)?
        }
        _ => return Err(format!("Nieznana warstwa: {layer_name}").into()),
    };

    write_payload(&payload, output_path)
}

pub fn export_fc2_to_json(
    model: &TeacherCNN,
    output_path: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let layer = model.linear2();
    let payload = payload("fc2", layer.weight.val(), bias_data(layer.bias.as_ref())?)?;
    write_payload(&payload, output_path)
}

pub fn apply_llm_weights(
    mut model: TeacherCNN,
    json_path: &str,
    device: &burn::prelude::Device,
) -> Result<TeacherCNN, Box<dyn std::error::Error>> {
    let file = std::fs::File::open(json_path)?;
    let payload: LayerWeightsPayload = serde_json::from_reader(file)?;

    match payload.layer_name.as_str() {
        "conv1" => {
            let layer = model.conv1_mut();
            let expected = layer.weight.val().shape().dims::<4>();
            if payload.shape != expected || payload.weights.len() != expected.iter().product::<usize>() {
                return Err("Nieprawidłowy kształt wag conv1".into());
            }
            layer.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(payload.weights, payload.shape),
                device,
            ));
            set_bias(&mut layer.bias, payload.bias, device)?;
        }
        "conv2" => {
            let layer = model.conv2_mut();
            let expected = layer.weight.val().shape().dims::<4>();
            if payload.shape != expected || payload.weights.len() != expected.iter().product::<usize>() {
                return Err("Nieprawidłowy kształt wag conv2".into());
            }
            layer.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(payload.weights, payload.shape),
                device,
            ));
            set_bias(&mut layer.bias, payload.bias, device)?;
        }
        "linear1" => {
            let layer = model.linear1_mut();
            let expected = layer.weight.val().shape().dims::<2>();
            if payload.shape != expected || payload.weights.len() != expected.iter().product::<usize>() {
                return Err("Nieprawidłowy kształt wag linear1".into());
            }
            layer.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(payload.weights, payload.shape),
                device,
            ));
            set_bias(&mut layer.bias, payload.bias, device)?;
        }
        "linear2" => {
            let layer = model.linear2_mut();
            let expected = layer.weight.val().shape().dims::<2>();
            if payload.shape != expected || payload.weights.len() != expected.iter().product::<usize>() {
                return Err("Nieprawidłowy kształt wag linear2".into());
            }
            layer.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(payload.weights, payload.shape),
                device,
            ));
            set_bias(&mut layer.bias, payload.bias, device)?;
        }
        "fc2" => {
            let layer = model.linear2_mut();
            let expected = layer.weight.val().shape().dims::<2>();
            if payload.shape != expected || payload.weights.len() != expected.iter().product::<usize>() {
                return Err("Nieprawidłowy kształt wag fc2".into());
            }
            layer.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(payload.weights, payload.shape),
                device,
            ));
            set_bias(&mut layer.bias, payload.bias, device)?;
        }
        _ => return Err(format!("Nieznana warstwa: {}", payload.layer_name).into()),
    }

    Ok(model)
}

pub fn apply_llm_weights_fc2(
    mut model: TeacherCNN,
    json_path: &str,
    device: &burn::prelude::Device,
) -> Result<TeacherCNN, Box<dyn std::error::Error>> {
    let file = std::fs::File::open(json_path)?;
    let payload: LayerWeightsPayload = serde_json::from_reader(file)?;

    if payload.layer_name != "fc2" {
        return Err(format!(
            "Nieprawidłowa warstwa w payloadzie fc2: {}",
            payload.layer_name
        )
        .into());
    }

    let layer = model.linear2_mut();
    let expected = layer.weight.val().shape().dims::<2>();
    if payload.shape != expected
        || payload.weights.len() != expected.iter().product::<usize>()
    {
        return Err("Nieprawidłowy kształt wag fc2".into());
    }

    layer.weight = Param::from_tensor(Tensor::from_data(
        TensorData::new(payload.weights, payload.shape),
        device,
    ));
    set_bias(&mut layer.bias, payload.bias, device)?;

    Ok(model)
}

fn set_bias(
    target: &mut Option<Param<Tensor<1>>>,
    bias: Option<Vec<f32>>,
    device: &burn::prelude::Device,
) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(values) = bias {
        if target.is_none() {
            return Err("Plik zawiera bias, ale warstwa go nie posiada".into());
        }
        let expected = target.as_ref().unwrap().val().shape().dims::<1>();
        if values.len() != expected[0] {
            return Err("Nieprawidłowy rozmiar biasu".into());
        }
        *target = Some(Param::from_tensor(Tensor::from_data(
            TensorData::new(values, vec![expected[0]]),
            device,
        )));
    }
    Ok(())
}