//! Symmetric quantization math on plain `f32` buffers (no Burn types).
//!
//! `notebooks/verify_metrics.py` recomputes these results independently, so
//! the exact arithmetic is a contract: scales are accumulated per channel in
//! index order (`f32` maximum, `f64` sum of magnitudes) and rounding is
//! half-away-from-zero (`f32::round`), not banker's rounding.

use super::CalibrationMethod;

/// Row-major values of one weight tensor together with its shape.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerWeights {
    pub values: Vec<f32>,
    pub shape: Vec<usize>,
}

/// Mean and sum of squared differences between two weight buffers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ErrorStats {
    pub mse: f64,
    pub sse: f64,
}

/// Returns `(inner, channels)` such that element `i` of the row-major buffer
/// belongs to channel `(i / inner) % channels`.
///
/// `inner` is the number of elements spanned by one step along `axis`, which
/// makes the same formula work for a leading axis (`Conv2d`, contiguous
/// blocks) and for a trailing axis (`Linear`, strided columns).
fn channel_layout(shape: &[usize], axis: Option<usize>, len: usize) -> (usize, usize) {
    match axis {
        None => (len.max(1), 1),
        Some(axis) => (shape[axis + 1..].iter().product(), shape[axis]),
    }
}

/// One scale per channel along `axis`, or a single scale when `axis` is `None`.
///
/// * MinMax: `max|W| / q_max`, computed in `f32`,
/// * AbsMean: `mean(|W|)`, accumulated in `f64` and narrowed to `f32`.
pub fn compute_scales(
    weights: &LayerWeights,
    axis: Option<usize>,
    q_max: f32,
    calibration: CalibrationMethod,
) -> Vec<f32> {
    let (inner, channels) = channel_layout(&weights.shape, axis, weights.values.len());
    let mut max_abs = vec![0.0_f32; channels];
    let mut sum_abs = vec![0.0_f64; channels];
    let mut count = vec![0_usize; channels];
    for (i, v) in weights.values.iter().enumerate() {
        let c = (i / inner) % channels;
        max_abs[c] = max_abs[c].max(v.abs());
        sum_abs[c] += v.abs() as f64;
        count[c] += 1;
    }

    (0..channels)
        .map(|c| match calibration {
            CalibrationMethod::MinMax => max_abs[c] / q_max,
            CalibrationMethod::AbsMean => (sum_abs[c] / count[c].max(1) as f64) as f32,
        })
        .collect()
}

/// Quantizes to integers in `[-q_max, q_max]`: `q = clamp(round(w / scale))`.
///
/// Returns the integers (row-major, like the input) and the scales. A channel
/// whose scale is zero (all-zero weights) quantizes to zeros.
pub fn quantize_symmetric(
    weights: &LayerWeights,
    axis: Option<usize>,
    q_max: f32,
    calibration: CalibrationMethod,
) -> (Vec<i8>, Vec<f32>) {
    let (inner, channels) = channel_layout(&weights.shape, axis, weights.values.len());
    let scales = compute_scales(weights, axis, q_max, calibration);
    let values = weights
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let scale = scales[(i / inner) % channels];
            if scale == 0.0 {
                0
            } else {
                // `f32::round` rounds half away from zero.
                (v / scale).round().clamp(-q_max, q_max) as i8
            }
        })
        .collect();
    (values, scales)
}

/// Reconstructs FP32 weights: `w = q * scale` with the scale of the value's channel.
pub fn dequantize_symmetric(
    values: &[i8],
    scales: &[f32],
    shape: &[usize],
    axis: Option<usize>,
) -> LayerWeights {
    let (inner, channels) = channel_layout(shape, axis, values.len());
    let values = values
        .iter()
        .enumerate()
        .map(|(i, &q)| q as f32 * scales[(i / inner) % channels])
        .collect();
    LayerWeights {
        values,
        shape: shape.to_vec(),
    }
}

/// Reconstruction error; differences are taken in `f32` and squared in `f64`.
pub fn error_stats(reference: &LayerWeights, reconstructed: &LayerWeights) -> ErrorStats {
    let sse: f64 = reference
        .values
        .iter()
        .zip(&reconstructed.values)
        .map(|(a, b)| ((a - b) as f64).powi(2))
        .sum();
    ErrorStats {
        mse: sse / reference.values.len() as f64,
        sse,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use CalibrationMethod::{AbsMean, MinMax};

    fn weights(values: &[f32], shape: &[usize]) -> LayerWeights {
        LayerWeights {
            values: values.to_vec(),
            shape: shape.to_vec(),
        }
    }

    #[test]
    fn rounding_is_half_away_from_zero() {
        // max|W| = 127 gives scale 1, so w / scale is exact.
        let w = weights(&[127.0, 0.5, -0.5, 1.5, 2.5, -2.5, 0.49, -1.49], &[2, 4]);
        let (ints, scales) = quantize_symmetric(&w, None, 127.0, MinMax);

        assert_eq!(scales, [1.0]);
        // Banker's rounding (numpy's `rint`) would give 0, 0, 2, 2, -2 for the ties.
        assert_eq!(ints, [127, 1, -1, 2, 3, -3, 0, -1]);
    }

    #[test]
    fn minmax_scale_maps_the_largest_weight_to_q_max() {
        let w = weights(&[-3.5, 1.0, 0.25, 2.0], &[4]);
        let (ints, scales) = quantize_symmetric(&w, None, 7.0, MinMax);

        assert_eq!(scales, [0.5]);
        assert_eq!(ints, [-7, 2, 1, 4]);
    }

    #[test]
    fn absmean_scale_is_the_mean_magnitude_and_clips() {
        let w = weights(&[1.0, -1.0, 3.0, -3.0], &[4]);
        let (ints, scales) = quantize_symmetric(&w, None, 1.0, AbsMean);

        assert_eq!(scales, [2.0]);
        // 0.5 rounds away from zero; 1.5 rounds to 2 and is clipped to q_max = 1.
        assert_eq!(ints, [1, -1, 1, -1]);
    }

    #[test]
    fn conv_channels_are_contiguous_blocks_along_axis_0() {
        // [out = 2, in = 1, kh = 1, kw = 2]: filters are [1, -2] and [0.5, 0.25].
        let w = weights(&[1.0, -2.0, 0.5, 0.25], &[2, 1, 1, 2]);

        let (ints, scales) = quantize_symmetric(&w, Some(0), 1.0, MinMax);
        assert_eq!(scales, [2.0, 0.5]);
        assert_eq!(ints, [1, -1, 1, 1]);

        assert_eq!(compute_scales(&w, Some(0), 7.0, AbsMean), [1.5, 0.375]);
    }

    #[test]
    fn linear_channels_are_columns_along_axis_1() {
        // [d_in = 2, d_out = 3]: columns are [1, -2], [10, 20] and [100, -50].
        let w = weights(&[1.0, 10.0, 100.0, -2.0, 20.0, -50.0], &[2, 3]);
        let (ints, scales) = quantize_symmetric(&w, Some(1), 1.0, MinMax);

        assert_eq!(scales, [2.0, 20.0, 100.0]);
        assert_eq!(ints, [1, 1, 1, -1, 1, -1]);
    }

    #[test]
    fn all_zero_channel_quantizes_to_zeros() {
        let w = weights(&[0.0, 4.0, 0.0, -2.0], &[2, 2]);
        let (ints, scales) = quantize_symmetric(&w, Some(1), 1.0, MinMax);

        assert_eq!(scales, [0.0, 4.0]);
        assert_eq!(ints, [0, 1, 0, -1]);
    }

    #[test]
    fn dequantization_multiplies_by_the_channel_scale() {
        let per_tensor = dequantize_symmetric(&[-7, 0, 3], &[0.5], &[3], None);
        assert_eq!(per_tensor.values, [-3.5, 0.0, 1.5]);
        assert_eq!(per_tensor.shape, [3]);

        let per_column = dequantize_symmetric(&[1, 1, -1, 1], &[2.0, 20.0], &[2, 2], Some(1));
        assert_eq!(per_column.values, [2.0, 20.0, -2.0, 20.0]);

        let per_filter = dequantize_symmetric(&[1, 1, -1, 1], &[2.0, 20.0], &[2, 1, 1, 2], Some(0));
        assert_eq!(per_filter.values, [2.0, 2.0, -20.0, 20.0]);
    }

    #[test]
    fn quantize_then_dequantize_stays_within_half_a_step() {
        let values: Vec<f32> = (0..97)
            .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let w = weights(&values, &[97]);
        for q_max in [127.0, 7.0, 1.0] {
            let (ints, scales) = quantize_symmetric(&w, None, q_max, MinMax);
            let restored = dequantize_symmetric(&ints, &scales, &w.shape, None);
            let worst = values
                .iter()
                .zip(&restored.values)
                .fold(0.0_f32, |worst, (a, b)| worst.max((a - b).abs()));
            assert!(worst <= scales[0] * 0.5 + 1e-6, "q_max {q_max}: {worst}");
        }
    }

    #[test]
    fn error_stats_are_sum_and_mean_of_squares() {
        let reference = weights(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let reconstructed = weights(&[1.0, 2.0, 3.0, 2.0], &[4]);

        let stats = error_stats(&reference, &reconstructed);
        assert_eq!(stats.sse, 4.0);
        assert_eq!(stats.mse, 1.0);
    }
}
