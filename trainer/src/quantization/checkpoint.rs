//! Bit-packed quantized checkpoint stored as MessagePack (`.mpk`).
//!
//! The file is a MessagePack map with string keys (`rmp_serde::to_vec_named`).
//! Keys are written in struct field order and `notebooks/benchmark_data.py`
//! reads them by name, so fields must not be renamed, reordered or retyped
//! without regenerating every artifact.

use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use serde::{Deserialize, Serialize};

use super::bitpack::{pack_values, packed_len, unpack_values};
use super::math::{LayerWeights, dequantize_symmetric};
use super::{IntFormat, QuantVariant};

/// One quantized weight tensor together with the FP32 bias of its layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantLayer {
    pub name: String,
    /// Shape of the weight tensor in Burn's layout.
    pub shape: Vec<usize>,
    /// Axis of the per-channel scales, `None` (MessagePack `nil`) for per-tensor.
    pub channel_axis: Option<usize>,
    /// One scale per channel along `channel_axis`, or a single scale.
    pub scales: Vec<f32>,
    /// Number of packed values; needed to drop the padding of the last byte.
    pub num_values: usize,
    /// Values packed by [`pack_values`], stored as MessagePack `bin`.
    #[serde(with = "serde_bytes")]
    pub packed_values: Vec<u8>,
    /// Bias kept in FP32 (weight-only quantization).
    pub bias: Vec<f32>,
}

impl QuantLayer {
    /// Packs the quantized integers of one layer.
    ///
    /// # Panics
    ///
    /// Panics if the packed buffer has an unexpected size or does not unpack to
    /// the input. Either would mean a bug in the bit-packing itself, and a
    /// checkpoint written past that point would be silently corrupt.
    pub fn pack(
        name: &str,
        weights_shape: &[usize],
        channel_axis: Option<usize>,
        scales: Vec<f32>,
        values: &[i8],
        bias: Vec<f32>,
        format: IntFormat,
    ) -> Self {
        let packed_values = pack_values(values, format);
        assert_eq!(
            packed_values.len(),
            packed_len(values.len(), format),
            "{name}: packed size does not match {} bits per value",
            format.bits()
        );
        assert!(
            unpack_values(&packed_values, format, values.len()) == values,
            "{name}: {} bit-packing round trip failed",
            format.name()
        );

        Self {
            name: name.to_string(),
            shape: weights_shape.to_vec(),
            channel_axis,
            scales,
            num_values: values.len(),
            packed_values,
            bias,
        }
    }

    /// Unpacks the quantized integers, validating the stored sizes first.
    pub fn unpack(&self, format: IntFormat) -> Result<Vec<i8>> {
        let elements: usize = self.shape.iter().product();
        ensure!(
            self.num_values == elements,
            "{}: num_values {} does not match shape {:?}",
            self.name,
            self.num_values,
            self.shape
        );
        ensure!(
            self.packed_values.len() == packed_len(self.num_values, format),
            "{}: {} packed bytes cannot hold {} {}-bit values",
            self.name,
            self.packed_values.len(),
            self.num_values,
            format.bits()
        );
        Ok(unpack_values(&self.packed_values, format, self.num_values))
    }

    /// Reconstructs the FP32 weights (`q * scale`).
    pub fn dequantize(&self, format: IntFormat) -> Result<LayerWeights> {
        let expected_scales = self
            .channel_axis
            .map_or(Some(1), |axis| self.shape.get(axis).copied());
        ensure!(
            expected_scales == Some(self.scales.len()),
            "{}: {} scales do not match channel axis {:?} of shape {:?}",
            self.name,
            self.scales.len(),
            self.channel_axis,
            self.shape
        );
        let values = self.unpack(format)?;
        Ok(dequantize_symmetric(
            &values,
            &self.scales,
            &self.shape,
            self.channel_axis,
        ))
    }
}

/// Self-describing quantized model: a header followed by the weight layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantCheckpoint {
    /// Human-readable description of the quantization scheme.
    pub scheme: String,
    pub bits: u32,
    pub q_max: i32,
    /// `minmax` or `absmean`.
    pub calibration: String,
    /// Human-readable description of the bit-packing layout.
    pub storage: String,
    pub layers: Vec<QuantLayer>,
}

impl QuantCheckpoint {
    /// Builds the header for `variant` around already packed layers.
    pub fn new(variant: QuantVariant, layers: Vec<QuantLayer>) -> Self {
        Self {
            scheme: variant.scheme_description(),
            bits: variant.format.bits(),
            q_max: variant.format.q_max() as i32,
            calibration: variant.calibration.name().into(),
            storage: variant.format.storage_description(),
            layers,
        }
    }

    /// Integer format declared by the header.
    pub fn format(&self) -> Result<IntFormat> {
        let format = IntFormat::from_bits(self.bits)
            .ok_or_else(|| anyhow!("unsupported bit width {} in checkpoint", self.bits))?;
        ensure!(
            format.q_max() as i32 == self.q_max,
            "checkpoint declares q_max {} for {} bits, expected {}",
            self.q_max,
            self.bits,
            format.q_max()
        );
        Ok(format)
    }

    /// Encodes the checkpoint as MessagePack with named fields.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        rmp_serde::to_vec_named(self).context("cannot encode quantized checkpoint as MessagePack")
    }

    /// Decodes a checkpoint written by [`to_bytes`](Self::to_bytes).
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        rmp_serde::from_slice(bytes).context("cannot decode quantized checkpoint from MessagePack")
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let bytes = self.to_bytes()?;
        fs::write(path, bytes).with_context(|| format!("cannot write {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        Self::from_bytes(&bytes).with_context(|| format!("invalid checkpoint {}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::checkpoints_dir;
    use crate::quantization::{CalibrationMethod, Granularity};

    /// `msgpack.packb(checkpoint, use_bin_type=True, use_single_float=True)` of
    /// [`sample`] with the header replaced by `scheme = "s"`, `storage = "p"`,
    /// produced with the Python `msgpack` package the notebook reads the files with.
    const GOLDEN_HEX: &str = "\
        86a6736368656d65a173a46269747304a5715f6d617807ab63616c6962726174\
        696f6ea66d696e6d6178a773746f72616765a170a66c61796572739287a46e61\
        6d65a5636f6e7631a573686170659402010102ac6368616e6e656c5f61786973\
        00a67363616c657392ca3f000000ca3e800000aa6e756d5f76616c75657304ad\
        7061636b65645f76616c756573c40287e0a46269617392ca3f800000cac00000\
        0087a46e616d65a76c696e65617232a57368617065920301ac6368616e6e656c\
        5f61786973c0a67363616c657391ca3fc00000aa6e756d5f76616c75657303ad\
        7061636b65645f76616c756573c402870ea46269617390";

    fn decode_hex(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    }

    fn sample() -> QuantCheckpoint {
        let format = IntFormat::INT4;
        QuantCheckpoint {
            scheme: "s".into(),
            bits: 4,
            q_max: 7,
            calibration: "minmax".into(),
            storage: "p".into(),
            layers: vec![
                QuantLayer::pack(
                    "conv1",
                    &[2, 1, 1, 2],
                    Some(0),
                    vec![0.5, 0.25],
                    &[0, 1, -7, 7],
                    vec![1.0, -2.0],
                    format,
                ),
                QuantLayer::pack(
                    "linear2",
                    &[3, 1],
                    None,
                    vec![1.5],
                    &[0, 1, 7],
                    vec![],
                    format,
                ),
            ],
        }
    }

    #[test]
    fn encoding_matches_the_python_msgpack_reference() {
        assert_eq!(sample().to_bytes().unwrap(), decode_hex(GOLDEN_HEX));
    }

    #[test]
    fn decoding_restores_the_checkpoint() {
        let checkpoint = sample();
        let decoded = QuantCheckpoint::from_bytes(&decode_hex(GOLDEN_HEX)).unwrap();

        assert_eq!(decoded, checkpoint);
        assert_eq!(decoded.format().unwrap(), IntFormat::INT4);
        assert_eq!(
            decoded.layers[0].unpack(IntFormat::INT4).unwrap(),
            [0, 1, -7, 7]
        );
        assert_eq!(
            decoded.layers[1].unpack(IntFormat::INT4).unwrap(),
            [0, 1, 7]
        );
    }

    #[test]
    fn layers_dequantize_with_their_channel_scales() {
        let checkpoint = sample();
        let format = checkpoint.format().unwrap();

        // conv1: filters (axis 0) use scales 0.5 and 0.25.
        let conv1 = checkpoint.layers[0].dequantize(format).unwrap();
        assert_eq!(conv1.values, [0.0, 0.5, -1.75, 1.75]);
        assert_eq!(conv1.shape, [2, 1, 1, 2]);

        let linear2 = checkpoint.layers[1].dequantize(format).unwrap();
        assert_eq!(linear2.values, [0.0, 1.5, 10.5]);
    }

    #[test]
    fn header_is_derived_from_the_variant() {
        let variant = QuantVariant::new(
            IntFormat::INT2,
            CalibrationMethod::AbsMean,
            Granularity::PerTensor,
        );
        let checkpoint = QuantCheckpoint::new(variant, Vec::new());

        assert_eq!(checkpoint.bits, 2);
        assert_eq!(checkpoint.q_max, 1);
        assert_eq!(checkpoint.calibration, "absmean");
        assert_eq!(checkpoint.storage, IntFormat::INT2.storage_description());
        assert_eq!(checkpoint.scheme, variant.scheme_description());
    }

    #[test]
    fn inconsistent_checkpoints_are_rejected() {
        let mut checkpoint = sample();
        checkpoint.bits = 3;
        assert!(checkpoint.format().is_err());

        let mut checkpoint = sample();
        checkpoint.q_max = 8;
        assert!(checkpoint.format().is_err());

        let mut layer = sample().layers.remove(0);
        layer.packed_values.pop();
        assert!(layer.unpack(IntFormat::INT4).is_err());

        let mut layer = sample().layers.remove(0);
        layer.num_values = 3;
        assert!(layer.unpack(IntFormat::INT4).is_err());

        let mut layer = sample().layers.remove(0);
        layer.scales.pop();
        assert!(layer.dequantize(IntFormat::INT4).is_err());

        assert!(QuantCheckpoint::from_bytes(&[0xc1]).is_err());
    }

    #[test]
    fn save_and_load_round_trip() {
        let path = std::env::temp_dir().join(format!("trainer_ckpt_{}.mpk", std::process::id()));
        let checkpoint = sample();
        checkpoint.save(&path).unwrap();
        let loaded = QuantCheckpoint::load(&path);
        fs::remove_file(&path).unwrap();

        assert_eq!(loaded.unwrap(), checkpoint);
    }

    /// Backward compatibility with the checkpoints already in `artifacts/`:
    /// each one must decode, describe the variant it is named after, and
    /// re-encode to exactly the same bytes. Skipped for missing files, because
    /// `artifacts/` is not version-controlled.
    #[test]
    fn existing_artifacts_decode_and_reencode_identically() {
        for variant in QuantVariant::FAKE_QUANTIZED {
            let path = checkpoints_dir().join(variant.checkpoint_file_name());
            if !path.exists() {
                eprintln!("skipped: {} does not exist", path.display());
                continue;
            }
            let name = variant.name();
            let bytes = fs::read(&path).unwrap();
            let checkpoint = QuantCheckpoint::from_bytes(&bytes).unwrap();

            assert_eq!(checkpoint.to_bytes().unwrap(), bytes, "{name}: re-encoding");
            assert_eq!(checkpoint.format().unwrap(), variant.format, "{name}");
            assert_eq!(checkpoint.scheme, variant.scheme_description(), "{name}");
            assert_eq!(checkpoint.calibration, variant.calibration.name(), "{name}");
            assert_eq!(
                checkpoint.storage,
                variant.format.storage_description(),
                "{name}"
            );

            for layer in &checkpoint.layers {
                let label = format!("{name}/{}", layer.name);
                assert_eq!(
                    layer.channel_axis,
                    variant.granularity.channel_axis(layer.shape.len()),
                    "{label}"
                );
                assert_eq!(
                    layer.scales.len(),
                    variant.granularity.scale_count(&layer.shape),
                    "{label}"
                );
                let values = layer.unpack(variant.format).unwrap();
                assert_eq!(
                    pack_values(&values, variant.format),
                    layer.packed_values,
                    "{label}: re-packing"
                );
            }
        }
    }
}
