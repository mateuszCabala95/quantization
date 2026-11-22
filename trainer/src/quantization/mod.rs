//! Weight-only post-training quantization (PTQ) of `TeacherCNN`.
//!
//! Only the four weight tensors are quantized; biases and activations stay
//! FP32. All variants share one symmetric quantizer ([`math`]) so that their
//! results differ because of the method, not because of the code path:
//!
//! * [`fake_quant`]: FP32 -> integers -> FP32 on every weight layer, plus the
//!   bit-packed checkpoint ([`bitpack`], [`checkpoint`]),
//! * [`native`]: the int8 per-tensor variant, which uses Burn's own Q8S
//!   storage where Burn 0.22.1 supports it,
//! * [`report`]: the result records written to `artifacts/metrics`.

pub mod bitpack;
pub mod checkpoint;
pub mod fake_quant;
pub mod layers;
pub mod math;
pub mod native;
pub mod report;

pub use checkpoint::{QuantCheckpoint, QuantLayer};
pub use fake_quant::{FakeQuantized, FakeQuantizer, fake_quantize};
pub use layers::{LAYERS, LayerSnapshot, snapshot_layers};
pub use math::{ErrorStats, LayerWeights};
pub use native::{HybridInt8, quantize_int8_hybrid};
pub use report::{PerTensorDistributions, QuantizationResult};

/// Signed integer format with a symmetric (restricted) range `[-q_max, q_max]`.
///
/// The most negative two's-complement code is unused, so zero is exactly
/// representable and the number of levels is odd (`2 * q_max + 1`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntFormat {
    bits: u32,
    q_max: f32,
}

impl IntFormat {
    pub const INT8: Self = Self {
        bits: 8,
        q_max: 127.0,
    };
    pub const INT4: Self = Self {
        bits: 4,
        q_max: 7.0,
    };
    pub const INT2: Self = Self {
        bits: 2,
        q_max: 1.0,
    };

    /// Format with the given bit width, if it is one of the supported ones.
    pub fn from_bits(bits: u32) -> Option<Self> {
        [Self::INT8, Self::INT4, Self::INT2]
            .into_iter()
            .find(|format| format.bits == bits)
    }

    pub fn bits(self) -> u32 {
        self.bits
    }

    /// Largest magnitude, as the `f32` used directly in the quantization math.
    pub fn q_max(self) -> f32 {
        self.q_max
    }

    /// `int8`, `int4` or `int2`.
    pub fn name(self) -> String {
        format!("int{}", self.bits)
    }

    /// Number of representable values (255, 15 or 3).
    pub fn levels(self) -> u32 {
        2 * self.q_max as u32 + 1
    }

    /// Human-readable layout of the packed values; stored in the checkpoint header.
    pub fn storage_description(self) -> String {
        if self.bits == 8 {
            "1 value per byte (two's-complement i8)".into()
        } else {
            format!(
                "{} values per byte, {}-bit codes q + {} in [0, {}], first value in the lowest bits",
                8 / self.bits,
                self.bits,
                self.q_max,
                2 * self.q_max as u32
            )
        }
    }
}

/// How the scale of a group of weights is derived from the weights themselves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CalibrationMethod {
    /// `scale = max|W| / q_max`: the full range is covered, nothing is clipped.
    MinMax,
    /// `scale = mean(|W|)` (BitNet b1.58): weights above the scale are clipped.
    AbsMean,
}

impl CalibrationMethod {
    /// Name stored in the checkpoint header.
    pub fn name(self) -> &'static str {
        match self {
            Self::MinMax => "minmax",
            Self::AbsMean => "absmean",
        }
    }

    /// Infix of the variant name; MinMax is the unnamed default.
    fn tag(self) -> &'static str {
        match self {
            Self::MinMax => "",
            Self::AbsMean => "_absmean",
        }
    }
}

/// Whether a tensor shares one scale or has one scale per output channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Granularity {
    PerTensor,
    PerChannel,
}

impl Granularity {
    fn name(self) -> &'static str {
        match self {
            Self::PerTensor => "per_tensor",
            Self::PerChannel => "per_channel",
        }
    }

    /// Axis the scales run along for a weight tensor of the given rank.
    pub fn channel_axis(self, rank: usize) -> Option<usize> {
        match self {
            Self::PerTensor => None,
            Self::PerChannel => Some(output_channel_axis(rank)),
        }
    }

    /// Number of scales stored for a weight tensor of the given shape.
    pub fn scale_count(self, shape: &[usize]) -> usize {
        self.channel_axis(shape.len()).map_or(1, |axis| shape[axis])
    }
}

/// Output-channel axis of a Burn weight tensor.
///
/// Burn 0.22.1 stores `Conv2d` weights as `[out, in, kh, kw]` (rank 4, output
/// channels on axis 0) but `Linear` weights as `[d_in, d_out]` (rank 2, output
/// units on axis 1, i.e. the columns).
pub fn output_channel_axis(rank: usize) -> usize {
    if rank == 4 { 0 } else { 1 }
}

/// One quantization configuration; its [`name`](Self::name) keys every artifact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantVariant {
    pub format: IntFormat,
    pub calibration: CalibrationMethod,
    pub granularity: Granularity,
}

impl QuantVariant {
    /// The int8 per-tensor variant, executed by [`native::quantize_int8_hybrid`].
    pub const INT8_PER_TENSOR: Self = Self::new(
        IntFormat::INT8,
        CalibrationMethod::MinMax,
        Granularity::PerTensor,
    );

    /// Variants executed by [`fake_quant::fake_quantize`], in report order.
    pub const FAKE_QUANTIZED: [Self; 7] = {
        use CalibrationMethod::{AbsMean, MinMax};
        use Granularity::{PerChannel, PerTensor};
        [
            Self::new(IntFormat::INT8, MinMax, PerChannel),
            Self::new(IntFormat::INT4, MinMax, PerTensor),
            Self::new(IntFormat::INT4, MinMax, PerChannel),
            Self::new(IntFormat::INT2, MinMax, PerTensor),
            Self::new(IntFormat::INT2, MinMax, PerChannel),
            Self::new(IntFormat::INT2, AbsMean, PerTensor),
            Self::new(IntFormat::INT2, AbsMean, PerChannel),
        ]
    };

    pub const fn new(
        format: IntFormat,
        calibration: CalibrationMethod,
        granularity: Granularity,
    ) -> Self {
        Self {
            format,
            calibration,
            granularity,
        }
    }

    /// Model name, e.g. `quant_int4_per_channel` or `quant_int2_absmean_per_tensor`.
    pub fn name(self) -> String {
        format!(
            "quant_{}{}_{}",
            self.format.name(),
            self.calibration.tag(),
            self.granularity.name()
        )
    }

    /// Checkpoint file name, e.g. `quantized_int4_per_channel.mpk`.
    pub fn checkpoint_file_name(self) -> String {
        self.name().replacen("quant_", "quantized_", 1) + ".mpk"
    }

    /// Description of a fake-quantized variant, stored in the results and in
    /// the checkpoint header.
    pub fn scheme_description(self) -> String {
        let format = self.format;
        let per_channel = self.granularity == Granularity::PerChannel;
        let (group, w) = if per_channel {
            ("per-output-channel", "W_c")
        } else {
            ("per-tensor", "W")
        };
        let scale = match self.calibration {
            CalibrationMethod::MinMax => {
                format!("max|{w}|/{} (MinMax, no clipping)", format.q_max)
            }
            CalibrationMethod::AbsMean => format!(
                "mean(|{w}|) (AbsMean, BitNet b1.58; |W| > scale clips to ±{})",
                format.q_max
            ),
        };
        let axes = if per_channel {
            " (Conv2d axis 0, Linear axis 1)"
        } else {
            ""
        };
        format!(
            "Manual symmetric {} (values in [-{q}, {q}], {} levels), {group} F32 scale = {scale}{axes}, \
             weight-only PTQ; biases and activations FP32. Fake-quantized inference on all 4 weight layers \
             (FP32 -> {} -> FP32), so latency is FP32 latency; checkpoint is bit-packed MessagePack: {}",
            format.name(),
            format.levels(),
            format.name().to_uppercase(),
            format.storage_description(),
            q = format.q_max,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variant_names_match_the_existing_artifacts() {
        let names: Vec<String> = std::iter::once(QuantVariant::INT8_PER_TENSOR)
            .chain(QuantVariant::FAKE_QUANTIZED)
            .map(QuantVariant::name)
            .collect();
        assert_eq!(
            names,
            [
                "quant_int8_per_tensor",
                "quant_int8_per_channel",
                "quant_int4_per_tensor",
                "quant_int4_per_channel",
                "quant_int2_per_tensor",
                "quant_int2_per_channel",
                "quant_int2_absmean_per_tensor",
                "quant_int2_absmean_per_channel",
            ]
        );
    }

    #[test]
    fn checkpoint_file_names_match_the_existing_artifacts() {
        let int4 = QuantVariant::new(
            IntFormat::INT4,
            CalibrationMethod::MinMax,
            Granularity::PerChannel,
        );
        assert_eq!(
            int4.checkpoint_file_name(),
            "quantized_int4_per_channel.mpk"
        );

        let absmean = QuantVariant::new(
            IntFormat::INT2,
            CalibrationMethod::AbsMean,
            Granularity::PerTensor,
        );
        assert_eq!(
            absmean.checkpoint_file_name(),
            "quantized_int2_absmean_per_tensor.mpk"
        );
    }

    #[test]
    fn formats_describe_their_range_and_storage() {
        assert_eq!(IntFormat::INT8.levels(), 255);
        assert_eq!(IntFormat::INT4.levels(), 15);
        assert_eq!(IntFormat::INT2.levels(), 3);
        assert_eq!(IntFormat::from_bits(4), Some(IntFormat::INT4));
        assert_eq!(IntFormat::from_bits(16), None);

        assert_eq!(
            IntFormat::INT8.storage_description(),
            "1 value per byte (two's-complement i8)"
        );
        assert_eq!(
            IntFormat::INT4.storage_description(),
            "2 values per byte, 4-bit codes q + 7 in [0, 14], first value in the lowest bits"
        );
        assert_eq!(
            IntFormat::INT2.storage_description(),
            "4 values per byte, 2-bit codes q + 1 in [0, 2], first value in the lowest bits"
        );
    }

    #[test]
    fn per_channel_scales_follow_the_output_axis() {
        // Conv2d [out, in, kh, kw] -> axis 0; Linear [d_in, d_out] -> axis 1.
        assert_eq!(Granularity::PerChannel.channel_axis(4), Some(0));
        assert_eq!(Granularity::PerChannel.channel_axis(2), Some(1));
        assert_eq!(Granularity::PerTensor.channel_axis(4), None);

        assert_eq!(Granularity::PerChannel.scale_count(&[128, 64, 2, 2]), 128);
        assert_eq!(Granularity::PerChannel.scale_count(&[4608, 512]), 512);
        assert_eq!(Granularity::PerTensor.scale_count(&[4608, 512]), 1);
    }

    /// Strings copied from `artifacts/metrics/quantization_results.json`; they
    /// are also embedded in the `.mpk` headers, so they must not drift.
    #[test]
    fn scheme_descriptions_match_the_existing_artifacts() {
        use CalibrationMethod::{AbsMean, MinMax};
        use Granularity::{PerChannel, PerTensor};

        assert_eq!(
            QuantVariant::new(IntFormat::INT4, MinMax, PerTensor).scheme_description(),
            "Manual symmetric int4 (values in [-7, 7], 15 levels), per-tensor F32 scale = max|W|/7 \
             (MinMax, no clipping), weight-only PTQ; biases and activations FP32. Fake-quantized \
             inference on all 4 weight layers (FP32 -> INT4 -> FP32), so latency is FP32 latency; \
             checkpoint is bit-packed MessagePack: 2 values per byte, 4-bit codes q + 7 in [0, 14], \
             first value in the lowest bits"
        );
        assert_eq!(
            QuantVariant::new(IntFormat::INT8, MinMax, PerChannel).scheme_description(),
            "Manual symmetric int8 (values in [-127, 127], 255 levels), per-output-channel F32 scale \
             = max|W_c|/127 (MinMax, no clipping) (Conv2d axis 0, Linear axis 1), weight-only PTQ; \
             biases and activations FP32. Fake-quantized inference on all 4 weight layers (FP32 -> \
             INT8 -> FP32), so latency is FP32 latency; checkpoint is bit-packed MessagePack: 1 value \
             per byte (two's-complement i8)"
        );
        assert_eq!(
            QuantVariant::new(IntFormat::INT2, AbsMean, PerChannel).scheme_description(),
            "Manual symmetric int2 (values in [-1, 1], 3 levels), per-output-channel F32 scale = \
             mean(|W_c|) (AbsMean, BitNet b1.58; |W| > scale clips to ±1) (Conv2d axis 0, Linear axis \
             1), weight-only PTQ; biases and activations FP32. Fake-quantized inference on all 4 \
             weight layers (FP32 -> INT2 -> FP32), so latency is FP32 latency; checkpoint is \
             bit-packed MessagePack: 4 values per byte, 2-bit codes q + 1 in [0, 2], first value in \
             the lowest bits"
        );
    }
}
