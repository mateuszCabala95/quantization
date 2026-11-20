//! Stage 2: int8 post-training quantization (weights only) of the FP32 baseline.
//!
//! Burn 0.22.1 / wgpu findings that shape this runner:
//! * `Calibration` offers only `MinMax` and `AbsMean` (no moving average).
//! * Native `Q8S` per-tensor quantization (`Module::quantize_weights_group`) is
//!   correct only when the innermost axis is divisible by 4 (`PackedU32(0)`).
//!   Outer-axis packing (`PackedU32(k > 0)`) is accepted but `forward()` and
//!   `dequantize()` return permuted values, so those layers (conv1, conv2,
//!   linear2) use identical Q8S fake-quantization. Biases stay FP32.
//! * Native per-block/per-channel `Q8S` is rejected by the kernels ("block size
//!   must be divisible by 4"; conv kernels are 2x2 and a `Linear` output channel
//!   would need a `[4608, 1]` block). Per-channel is therefore done manually:
//!   exact symmetric int8 values + F32 scales, evaluated as fake-quantization
//!   (`FP32 -> INT8 -> FP32`) and stored in a compact int8 MessagePack checkpoint.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use burn::module::{Module, Param, ParamGroup, Quantizer};
use burn::prelude::Device;
use burn::tensor::quantization::{Calibration, QuantScheme, QuantStore, QuantValue, ScaleDtype};
use burn::tensor::{Tensor, TensorData};
use model_core::model::TeacherCNN;
use serde::Serialize;

use trainer::experiment::{evaluate, measure_latency, save_model, test_loader};

const LAYERS: [&str; 4] = ["conv1", "conv2", "linear1", "linear2"];
const Q_MAX: f32 = 127.0;

#[derive(Serialize)]
struct QuantizationResult {
    model_name: String,
    quant_scheme: String,
    accuracy: f64,
    loss: f64,
    accuracy_delta_vs_baseline: f64,
    inference_latency_ms: f64,
    dense_mpk_bytes: u64,
    zstd_compressed_bytes: u64,
    theoretical_int8_bytes: u64,
    /// Mean squared reconstruction error `mean((W_fp32 - W_dequant)^2)` per layer.
    per_layer_quantization_mse: BTreeMap<String, f64>,
    /// Sum of squared reconstruction error `||W_fp32 - W_dequant||^2` per layer.
    per_layer_quantization_sse: BTreeMap<String, f64>,
}

#[derive(Serialize, Default)]
struct PerTensorDistributions {
    dequantized_fp32: BTreeMap<String, Vec<f32>>,
    int8_values: BTreeMap<String, Vec<i32>>,
    scale: BTreeMap<String, f32>,
}

#[derive(Serialize)]
struct WeightDistributionRecord {
    quant_int8_per_tensor: PerTensorDistributions,
}

/// One layer's weight as flat row-major values plus its shape.
struct Weights {
    values: Vec<f32>,
    shape: Vec<usize>,
}

/// Quantization axis for per-channel: output channels. `Conv2d` weights are
/// `[out, in, kh, kw]`, `Linear` weights are `[d_in, d_out]` in Burn.
fn channel_axis(layer: &str) -> usize {
    if layer.starts_with("conv") { 0 } else { 1 }
}

fn tensor_weights<const D: usize>(tensor: Tensor<D>) -> Weights {
    let shape = tensor.dims().to_vec();
    let values = tensor
        .into_data()
        .try_to_vec::<f32>()
        .expect("weights must be readable as f32");
    Weights { values, shape }
}

/// FP32 weights of `layer`; dequantizes first when the parameter is `QFloat`.
fn layer_weights(model: &TeacherCNN, layer: &str, dequantize: bool) -> Weights {
    macro_rules! get {
        ($p:expr) => {{
            let t = $p.val();
            tensor_weights(if dequantize { t.dequantize() } else { t })
        }};
    }
    match layer {
        "conv1" => get!(model.conv1().weight),
        "conv2" => get!(model.conv2().weight),
        "linear1" => get!(model.linear1().weight),
        "linear2" => get!(model.linear2().weight),
        other => panic!("unknown layer {other}"),
    }
}

fn set_layer_weights(model: &mut TeacherCNN, layer: &str, weights: &Weights, device: &Device) {
    fn tensor<const D: usize>(w: &Weights, device: &Device) -> Param<Tensor<D>> {
        let data = TensorData::new(w.values.clone(), w.shape.clone());
        Param::from_tensor(Tensor::<D>::from_data(data, device))
    }
    match layer {
        "conv1" => model.conv1_mut().weight = tensor::<4>(weights, device),
        "conv2" => model.conv2_mut().weight = tensor::<4>(weights, device),
        "linear1" => model.linear1_mut().weight = tensor::<2>(weights, device),
        "linear2" => model.linear2_mut().weight = tensor::<2>(weights, device),
        other => panic!("unknown layer {other}"),
    }
}

fn error_stats(reference: &Weights, reconstructed: &Weights) -> (f64, f64) {
    let sse: f64 = reference
        .values
        .iter()
        .zip(&reconstructed.values)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    (sse / reference.values.len() as f64, sse)
}

/// Smallest packing level `k` such that tensor dim `rank-1-k` is divisible by 4
/// (`QuantStore::PackedU32(k)`); the innermost axis (`k = 0`) is preferred.
fn pack_level(shape: &[usize]) -> usize {
    (0..shape.len())
        .find(|k| shape[shape.len() - 1 - k] % 4 == 0)
        .expect("no tensor axis divisible by 4 for u32 packing")
}

/// Per-tensor symmetric `Q8S` quantization of weights with MinMax calibration.
///
/// Burn 0.22.1 on wgpu computes wrong results (both `forward()` and
/// `dequantize()`) when a `PackedU32` tensor is packed along an outer axis:
/// values come out permuted (logit error ~4-5 vs ~0.04 true quantization
/// error). Only layers whose innermost axis is divisible by 4 are therefore
/// quantized natively (`linear1`, ~98% of the parameters); the others get the
/// bit-identical `Q8S` math as fake-quantization (verified equal to Burn's
/// native output on `linear1`). Returns the model and the natively quantized layers.
fn quantize_per_tensor(baseline: &TeacherCNN, device: &Device) -> (TeacherCNN, Vec<&'static str>) {
    let mut model = baseline.clone();
    let mut native = Vec::new();
    for layer in LAYERS {
        let weights = layer_weights(baseline, layer, false);
        if pack_level(&weights.shape) == 0 {
            let scheme = QuantScheme::default()
                .with_value(QuantValue::Q8S)
                .with_store(QuantStore::PackedU32(0))
                .per_tensor(ScaleDtype::F32);
            let mut quantizer = Quantizer::new(Calibration::MinMax, scheme);
            model = model.quantize_weights_group(
                &mut quantizer,
                ParamGroup::from_path(format!("{layer}.weight")),
            );
            native.push(layer);
        } else {
            let (ints, scales) = quantize_int8(&weights, None);
            let dequant = dequantize_int8(&ints, &scales, &weights.shape, None);
            set_layer_weights(&mut model, layer, &dequant, device);
        }
    }
    (model, native)
}

/// Symmetric int8 values (`[-127, 127]`) with one scale per slice along `axis`
/// (`None` = a single per-tensor scale). Returns `(values, scales)`.
fn quantize_int8(weights: &Weights, axis: Option<usize>) -> (Vec<i8>, Vec<f32>) {
    let (groups, group_of): (usize, Box<dyn Fn(usize) -> usize>) = match axis {
        None => (1, Box::new(|_| 0)),
        Some(axis) => {
            let inner: usize = weights.shape[axis + 1..].iter().product();
            let channels = weights.shape[axis];
            (channels, Box::new(move |i| (i / inner) % channels))
        }
    };
    let mut max_abs = vec![0.0_f32; groups];
    for (i, v) in weights.values.iter().enumerate() {
        let g = group_of(i);
        max_abs[g] = max_abs[g].max(v.abs());
    }
    let scales: Vec<f32> = max_abs.iter().map(|m| m / Q_MAX).collect();
    let values = weights
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let scale = scales[group_of(i)];
            if scale == 0.0 {
                0
            } else {
                (v / scale).round().clamp(-Q_MAX, Q_MAX) as i8
            }
        })
        .collect();
    (values, scales)
}

fn dequantize_int8(values: &[i8], scales: &[f32], shape: &[usize], axis: Option<usize>) -> Weights {
    let (inner, channels) = match axis {
        None => (values.len().max(1), 1),
        Some(axis) => (shape[axis + 1..].iter().product::<usize>(), shape[axis]),
    };
    let values = values
        .iter()
        .enumerate()
        .map(|(i, &q)| q as f32 * scales[(i / inner) % channels])
        .collect();
    Weights { values, shape: shape.to_vec() }
}

#[derive(Serialize)]
struct Int8Layer {
    name: String,
    shape: Vec<usize>,
    channel_axis: usize,
    scales: Vec<f32>,
    #[serde(with = "serde_bytes")]
    int8_values: Vec<u8>,
    bias: Vec<f32>,
}

#[derive(Serialize)]
struct Int8Checkpoint {
    scheme: String,
    layers: Vec<Int8Layer>,
}

fn bias_values(model: &TeacherCNN, layer: &str) -> Vec<f32> {
    let bias = match layer {
        "conv1" => model.conv1().bias.as_ref(),
        "conv2" => model.conv2().bias.as_ref(),
        "linear1" => model.linear1().bias.as_ref(),
        "linear2" => model.linear2().bias.as_ref(),
        other => panic!("unknown layer {other}"),
    };
    bias.map(|b| tensor_weights(b.val()).values).unwrap_or_default()
}

/// Exact theoretical int8 footprint: 1 byte per weight + F32 scales + F32 biases.
fn theoretical_int8_bytes(model: &TeacherCNN, per_channel: bool) -> u64 {
    LAYERS
        .iter()
        .map(|layer| {
            let w = layer_weights(model, layer, false);
            let scales = if per_channel { w.shape[channel_axis(layer)] } else { 1 };
            (w.values.len() + 4 * scales + 4 * bias_values(model, layer).len()) as u64
        })
        .sum()
}

fn file_sizes(path: &Path) -> Result<(u64, u64), Box<dyn std::error::Error>> {
    let dense = fs::metadata(path)?.len();
    let zstd = zstd::encode_all(fs::read(path)?.as_slice(), 3)?.len() as u64;
    Ok((dense, zstd))
}

fn print_table(baseline: &QuantizationResult, results: &[QuantizationResult]) {
    println!(
        "{:<24} {:>9} {:>9} {:>10} {:>12} {:>12} {:>12} {:>12}",
        "model", "accuracy", "loss", "delta_acc", "latency_ms", "dense_B", "zstd_B", "int8_theor_B"
    );
    for r in std::iter::once(baseline).chain(results) {
        println!(
            "{:<24} {:>9.4} {:>9.4} {:>+10.4} {:>12.3} {:>12} {:>12} {:>12}",
            r.model_name,
            r.accuracy,
            r.loss,
            r.accuracy_delta_vs_baseline,
            r.inference_latency_ms,
            r.dense_mpk_bytes,
            r.zstd_compressed_bytes,
            r.theoretical_int8_bytes,
        );
    }
    println!("\nper-layer weight MSE:");
    println!("{:<24} {:>14} {:>14} {:>14} {:>14}", "model", "conv1", "conv2", "linear1", "linear2");
    for r in results {
        let m = &r.per_layer_quantization_mse;
        println!(
            "{:<24} {:>14.3e} {:>14.3e} {:>14.3e} {:>14.3e}",
            r.model_name, m["conv1"], m["conv2"], m["linear1"], m["linear2"]
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data_dir = manifest.join("data");
    let artifact_dir = manifest.join("..").join("artifacts");
    let checkpoint_dir = artifact_dir.join("checkpoints");
    let metrics_dir = artifact_dir.join("metrics");
    fs::create_dir_all(&checkpoint_dir)?;
    fs::create_dir_all(&metrics_dir)?;

    let device = Device::default();
    let baseline_path = artifact_dir.join("fashion_mnist_guide").join("teacher_model");
    let baseline = TeacherCNN::init(&device).load_file(&baseline_path);
    let test = test_loader(&data_dir);

    // ---- baseline_fp32 (same measurements as the pruning experiment) ----
    let (baseline_accuracy, baseline_loss) = evaluate(&baseline, test.clone(), &device)?;
    let baseline_ckpt = checkpoint_dir.join("baseline_fp32.mpk");
    save_model(&baseline, &baseline_ckpt);
    let (baseline_dense, baseline_zstd) = file_sizes(&baseline_ckpt)?;
    let baseline_params: u64 = LAYERS
        .iter()
        .map(|l| {
            (layer_weights(&baseline, l, false).values.len() + bias_values(&baseline, l).len()) as u64
        })
        .sum();
    let mut baseline_result = QuantizationResult {
        model_name: "baseline_fp32".into(),
        quant_scheme: "none (FP32)".into(),
        accuracy: baseline_accuracy,
        loss: baseline_loss,
        accuracy_delta_vs_baseline: 0.0,
        inference_latency_ms: 0.0, // measured last, so cheap consistency checks fail fast
        dense_mpk_bytes: baseline_dense,
        zstd_compressed_bytes: baseline_zstd,
        theoretical_int8_bytes: baseline_params * 4,
        per_layer_quantization_mse: BTreeMap::new(),
        per_layer_quantization_sse: BTreeMap::new(),
    };

    let mut results = Vec::new();
    let mut distributions = PerTensorDistributions::default();

    // ---- quant_int8_per_tensor: native Burn Q8S, MinMax ----
    {
        let (quantized, native_layers) = quantize_per_tensor(&baseline, &device);
        let mut mse = BTreeMap::new();
        let mut sse = BTreeMap::new();
        for layer in LAYERS {
            let reference = layer_weights(&baseline, layer, false);
            let is_native = native_layers.contains(&layer);
            let dequant = layer_weights(&quantized, layer, is_native);
            let (m, s) = error_stats(&reference, &dequant);
            mse.insert(layer.to_string(), m);
            sse.insert(layer.to_string(), s);

            if layer == "conv1" || layer == "linear1" {
                // Integers are read back from the actual dequantized weights with the
                // MinMax scale max|W| / 127, so they describe exactly what is executed.
                let (reference_ints, scales) = quantize_int8(&reference, None);
                let scale = scales[0];
                let ints: Vec<i32> = dequant
                    .values
                    .iter()
                    .map(|v| (v / scale).round().clamp(-Q_MAX, Q_MAX) as i32)
                    .collect();
                let worst = ints
                    .iter()
                    .zip(&dequant.values)
                    .fold(0.0_f32, |a, (&q, v)| a.max((q as f32 * scale - v).abs()));
                assert!(
                    worst <= 1e-3 * scale,
                    "{layer}: int8 * scale does not reproduce the dequantized weights (max error {worst})"
                );
                let off_by_one = ints
                    .iter()
                    .zip(&reference_ints)
                    .filter(|(a, b)| **a != **b as i32)
                    .count();
                println!(
                    "{layer}: {off_by_one}/{} int8 values differ (by rounding ties) from round(W/scale)",
                    ints.len()
                );
                distributions.int8_values.insert(layer.to_string(), ints);
                distributions.scale.insert(layer.to_string(), scale);
                distributions.dequantized_fp32.insert(layer.to_string(), dequant.values);
            }
        }

        let (accuracy, loss) = evaluate(&quantized, test.clone(), &device)?;
        let latency = measure_latency(&quantized, test.clone(), &device);
        let path = checkpoint_dir.join("quantized_int8_per_tensor.mpk");
        save_model(&quantized, &path);
        let (dense, zstd) = file_sizes(&path)?;
        results.push(QuantizationResult {
            model_name: "quant_int8_per_tensor".into(),
            quant_scheme: format!(
                "Q8S symmetric int8, per-tensor F32 scale = max|W|/127 (MinMax over the weights), weight-only PTQ; \
                 biases and activations FP32. Native Burn QuantScheme (PackedU32(0)) for {native_layers:?}; \
                 remaining layers fake-quantized with identical Q8S math because Burn 0.22.1/wgpu miscomputes \
                 outer-axis-packed Q8S tensors (last dim not divisible by 4)"
            ),
            accuracy,
            loss,
            accuracy_delta_vs_baseline: accuracy - baseline_accuracy,
            inference_latency_ms: latency,
            dense_mpk_bytes: dense,
            zstd_compressed_bytes: zstd,
            theoretical_int8_bytes: theoretical_int8_bytes(&baseline, false),
            per_layer_quantization_mse: mse,
            per_layer_quantization_sse: sse,
        });
    }

    // ---- quant_int8_per_channel: manual symmetric int8, fake-quantized evaluation ----
    {
        let mut fake_quant = baseline.clone();
        let mut mse = BTreeMap::new();
        let mut sse = BTreeMap::new();
        let mut layers = Vec::new();
        for layer in LAYERS {
            let reference = layer_weights(&baseline, layer, false);
            let axis = channel_axis(layer);
            let (ints, scales) = quantize_int8(&reference, Some(axis));
            let dequant = dequantize_int8(&ints, &scales, &reference.shape, Some(axis));
            let (m, s) = error_stats(&reference, &dequant);
            mse.insert(layer.to_string(), m);
            sse.insert(layer.to_string(), s);
            set_layer_weights(&mut fake_quant, layer, &dequant, &device);
            layers.push(Int8Layer {
                name: layer.to_string(),
                shape: reference.shape.clone(),
                channel_axis: axis,
                scales,
                int8_values: ints.iter().map(|&q| q as u8).collect(),
                bias: bias_values(&baseline, layer),
            });
        }

        let (accuracy, loss) = evaluate(&fake_quant, test.clone(), &device)?;
        let latency = measure_latency(&fake_quant, test.clone(), &device);
        let path = checkpoint_dir.join("quantized_int8_per_channel.mpk");
        let checkpoint = Int8Checkpoint {
            scheme: "int8 symmetric per-output-channel, F32 scales, F32 biases".into(),
            layers,
        };
        fs::write(&path, rmp_serde::to_vec_named(&checkpoint)?)?;
        let (dense, zstd) = file_sizes(&path)?;
        results.push(QuantizationResult {
            model_name: "quant_int8_per_channel".into(),
            quant_scheme: "Manual symmetric int8 (values in [-127, 127]), per-output-channel F32 scale = max|W_c|/127 \
                           (MinMax over the weights; Conv2d axis 0, Linear axis 1), weight-only PTQ; biases FP32. \
                           Burn 0.22.1 kernels reject per-block Q8S for these shapes, so inference is \
                           fake-quantized (FP32 -> INT8 -> FP32) and latency is FP32 latency; the checkpoint stores real int8"
                .into(),
            accuracy,
            loss,
            accuracy_delta_vs_baseline: accuracy - baseline_accuracy,
            inference_latency_ms: latency,
            dense_mpk_bytes: dense,
            zstd_compressed_bytes: zstd,
            theoretical_int8_bytes: theoretical_int8_bytes(&baseline, true),
            per_layer_quantization_mse: mse,
            per_layer_quantization_sse: sse,
        });
    }

    fs::write(
        metrics_dir.join("quantization_results.json"),
        serde_json::to_vec_pretty(&results)?,
    )?;
    fs::write(
        metrics_dir.join("quantization_weight_distributions.json"),
        serde_json::to_vec_pretty(&WeightDistributionRecord { quant_int8_per_tensor: distributions })?,
    )?;

    baseline_result.inference_latency_ms = measure_latency(&baseline, test.clone(), &device);
    print_table(&baseline_result, &results);
    Ok(())
}
