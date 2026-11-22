//! Global unstructured magnitude pruning with mask-preserving fine-tuning.
//!
//! One threshold is chosen for the whole model so that a target fraction of
//! all weights (biases excluded) falls below it; those weights are zeroed and
//! kept at zero while the survivors are fine-tuned.

use std::collections::{BTreeMap, HashMap};

use anyhow::Result;
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::optim::{AdamConfig, decay::WeightDecayConfig};
use burn::prelude::{Device, Tensor};
use burn::tensor::Bool;
use burn::train::TrainStep;
use model_core::model::TeacherCNN;

use crate::constants::{FINE_TUNE_EPOCHS, FINE_TUNE_LEARNING_RATE, WEIGHT_DECAY};
use crate::experiment::{BatchLoader, evaluate};

/// Weight layers reported by [`SparsityReport`], in forward order.
const LAYERS: [&str; 4] = TeacherCNN::WEIGHT_LAYERS;

/// Shapes of the weight tensors, used by the CSR size estimate.
///
/// Burn layouts: `Conv2d` is `[out, in, kh, kw]`, `Linear` is `[d_in, d_out]`.
const WEIGHT_SHAPES: [&[usize]; 4] = [&[64, 1, 2, 2], &[128, 64, 2, 2], &[4608, 512], &[512, 10]];
/// Row count per layer in the CSR estimate (the number of output units).
const CSR_ROWS: [usize; 4] = [64, 128, 512, 10];

// --- Masks --------------------------------------------------------------------

/// Boolean mask of the pruned (zeroed) positions of one weight tensor.
///
/// `ModuleMapper::map_float` is generic over the tensor rank, so the mask is
/// stored per supported rank: 2 for `Linear` and 4 for `Conv2d` weights.
#[derive(Clone)]
pub enum MaskTensor {
    Rank2(Tensor<2, Bool>),
    Rank4(Tensor<4, Bool>),
}

/// One-shot pruner: zeroes every weight with `|w| < threshold` and records the masks.
#[derive(Default)]
pub struct MagnitudePruner {
    threshold: f32,
    pub masks: HashMap<ParamId, MaskTensor>,
}

impl MagnitudePruner {
    pub fn new(threshold: f32) -> Self {
        Self {
            threshold,
            masks: HashMap::new(),
        }
    }

    /// Masks of the pruned positions, keyed by parameter.
    pub fn masks(&self) -> &HashMap<ParamId, MaskTensor> {
        &self.masks
    }
}

impl ModuleMapper for MagnitudePruner {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        // Rank-1 parameters are biases; they are never pruned.
        if D <= 1 {
            return param;
        }

        let id = param.id;
        param.map(|tensor| {
            // A weight is kept when |w| >= threshold, so ties with the threshold survive.
            let keep_mask = tensor.clone().abs().greater_equal_elem(self.threshold);
            let prune_mask = keep_mask.bool_not();

            // Rebuilt from data to turn the generic rank `D` into a concrete one.
            let mask_data = prune_mask.clone().into_data();
            let device = tensor.device();
            match D {
                2 => {
                    let mask = Tensor::<2, Bool>::from_data(mask_data, &device);
                    self.masks.insert(id, MaskTensor::Rank2(mask));
                }
                4 => {
                    let mask = Tensor::<4, Bool>::from_data(mask_data, &device);
                    self.masks.insert(id, MaskTensor::Rank4(mask));
                }
                _ => {}
            }

            tensor.mask_fill(prune_mask, 0.0)
        })
    }
}

/// Re-zeroes the pruned positions; applied after every optimizer step.
///
/// Adam (with weight decay) moves every weight, including the pruned ones, so
/// the mask has to be projected back onto the parameters after each update.
#[derive(Clone)]
pub struct MaskEnforcer {
    masks: HashMap<ParamId, MaskTensor>,
}

impl MaskEnforcer {
    pub fn new(masks: HashMap<ParamId, MaskTensor>) -> Self {
        Self { masks }
    }
}

impl ModuleMapper for MaskEnforcer {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let id = param.id;
        param.map(|tensor| match self.masks.get(&id) {
            Some(MaskTensor::Rank2(mask)) if D == 2 => enforce_mask(tensor, mask),
            Some(MaskTensor::Rank4(mask)) if D == 4 => enforce_mask(tensor, mask),
            _ => tensor,
        })
    }
}

/// Zeroes the masked positions of a (possibly autodiff) parameter tensor.
///
/// Burn 0.22.1 specifics, kept deliberately:
/// * The fill runs on the inner, non-autodiff tensor (`inner()` -> `mask_fill`
///   -> `Tensor::from_inner`), so masking is a plain value update that is not
///   recorded on the autodiff graph.
/// * The re-wrapped tensor gets `require_grad()` back explicitly when the input
///   tracked gradients, which keeps the parameter trainable.
/// * The mask is rebuilt from its data as a `Tensor<D, Bool>` on the inner
///   tensor's device: `map_float` is generic over `D`, so the stored rank-2 or
///   rank-4 mask cannot be used directly even though the ranks match at runtime.
fn enforce_mask<const D: usize, const M: usize>(
    tensor: Tensor<D>,
    mask: &Tensor<M, Bool>,
) -> Tensor<D> {
    let mask_inner = mask.clone().to_device(&tensor.device()).inner();
    let requires_grad = tensor.is_require_grad();

    let inner = tensor.inner();
    let mask_inner = Tensor::<D, Bool>::from_data(mask_inner.into_data(), &inner.device());
    let output = Tensor::from_inner(inner.mask_fill(mask_inner, 0.0));

    if requires_grad {
        output.require_grad()
    } else {
        output
    }
}

// --- Threshold ----------------------------------------------------------------

/// Magnitude below which `target_sparsity` of all weights fall.
///
/// Biases (rank-1 parameters) do not take part in the ranking.
pub fn compute_global_threshold<M: Module>(model: &M, target_sparsity: f32) -> f32 {
    #[derive(Default)]
    struct MagnitudeCollector {
        magnitudes: Vec<f32>,
    }

    impl ModuleVisitor for MagnitudeCollector {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if D <= 1 {
                return;
            }
            if let Ok(values) = param.val().try_to_vec_as::<f32>() {
                self.magnitudes
                    .extend(values.into_iter().map(|value| value.abs()));
            }
        }
    }

    let mut collector = MagnitudeCollector::default();
    model.visit(&mut collector);
    quantile_threshold(collector.magnitudes, target_sparsity)
}

/// Quantile of the sorted magnitudes used as the pruning threshold.
///
/// The index is `round((n - 1) * target)` computed in `f32` (nearest-rank on a
/// zero-based scale, no interpolation). Both the `f32` arithmetic and the
/// half-away-from-zero rounding are part of the contract: they decide exactly
/// which weight becomes the threshold and therefore the reported sparsity.
pub fn quantile_threshold(mut magnitudes: Vec<f32>, target_sparsity: f32) -> f32 {
    let target = target_sparsity.clamp(0.0, 1.0);
    if magnitudes.is_empty() {
        return 0.0;
    }

    magnitudes.sort_unstable_by(f32::total_cmp);
    let last = magnitudes.len() - 1;
    let index = (last as f32 * target).round() as usize;
    magnitudes[index.min(last)]
}

// --- Sparsity -----------------------------------------------------------------

/// Share of exactly-zero weights, globally and per weight layer.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct SparsityReport {
    pub global: f64,
    pub conv1: f64,
    pub conv2: f64,
    pub linear1: f64,
    pub linear2: f64,
}

impl SparsityReport {
    /// Per-layer sparsity in forward order (`conv1`, `conv2`, `linear1`, `linear2`).
    pub fn per_layer(&self) -> [f64; 4] {
        [self.conv1, self.conv2, self.linear1, self.linear2]
    }

    /// Per-layer sparsity keyed by layer name, as stored in `pruning_results.json`.
    pub fn layer_map(&self) -> BTreeMap<String, f64> {
        LAYERS
            .iter()
            .zip(self.per_layer())
            .map(|(layer, sparsity)| (layer.to_string(), sparsity))
            .collect()
    }
}

pub fn compute_sparsity_report<M: Module>(model: &M) -> SparsityReport {
    /// `(elements, zeros)` counters.
    #[derive(Default)]
    struct SparsityVisitor {
        path: Vec<String>,
        global: (usize, usize),
        layers: [(usize, usize); 4],
    }

    impl ModuleVisitor for SparsityVisitor {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_string());
        }

        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }

        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if D <= 1 {
                return;
            }
            let Ok(values) = param.val().try_to_vec_as::<f32>() else {
                return;
            };
            let elements = values.len();
            let zeros = values.iter().filter(|value| **value == 0.0).count();
            self.global.0 += elements;
            self.global.1 += zeros;

            let layer = self
                .path
                .iter()
                .find_map(|part| LAYERS.iter().position(|layer| layer == part));
            if let Some(index) = layer {
                self.layers[index].0 += elements;
                self.layers[index].1 += zeros;
            }
        }
    }

    let mut visitor = SparsityVisitor::default();
    model.visit(&mut visitor);

    let ratio = |(elements, zeros): (usize, usize)| -> f64 {
        if elements == 0 {
            0.0
        } else {
            zeros as f64 / elements as f64
        }
    };
    let [conv1, conv2, linear1, linear2] = visitor.layers.map(ratio);

    SparsityReport {
        global: ratio(visitor.global),
        conv1,
        conv2,
        linear1,
        linear2,
    }
}

/// Size of the weights in a CSR-like sparse format, in bytes.
///
/// Per layer: `nnz * 8` (4 B `f32` value + 4 B `u32` column index) plus
/// `(rows + 1) * 4` for the row pointers. Biases are not included.
pub fn theoretical_csr_bytes(sparsity: &SparsityReport) -> u64 {
    let total: f64 = WEIGHT_SHAPES
        .iter()
        .zip(CSR_ROWS)
        .zip(sparsity.per_layer())
        .map(|((shape, rows), layer_sparsity)| {
            let elements = shape.iter().product::<usize>() as f64;
            let nnz = elements * (1.0 - layer_sparsity);
            nnz * 8.0 + (rows as f64 + 1.0) * 4.0
        })
        .sum();
    total.ceil() as u64
}

/// Flat weight values of the layer whose module path contains `layer`.
pub fn weight_vector<M: Module>(model: &M, layer: &str) -> Vec<f32> {
    struct WeightCollector {
        wanted: String,
        path: Vec<String>,
        values: Vec<f32>,
    }

    impl ModuleVisitor for WeightCollector {
        fn enter_module(&mut self, name: &str, _container_type: &str) {
            self.path.push(name.to_string());
        }

        fn exit_module(&mut self, _name: &str, _container_type: &str) {
            self.path.pop();
        }

        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
            if D > 1
                && self.path.iter().any(|name| name == &self.wanted)
                && let Ok(values) = param.val().try_to_vec_as::<f32>()
            {
                self.values.extend(values);
            }
        }
    }

    let mut collector = WeightCollector {
        wanted: layer.to_string(),
        path: Vec::new(),
        values: Vec::new(),
    };
    model.visit(&mut collector);
    collector.values
}

// --- Fine-tuning --------------------------------------------------------------

/// Fine-tunes a pruned model for [`FINE_TUNE_EPOCHS`] epochs while keeping the mask.
///
/// The mask is enforced once before training and again after every optimizer
/// step. A per-epoch progress line (train loss, validation accuracy, actual
/// sparsity) is printed to stdout.
pub fn fine_tune(
    mut model: TeacherCNN,
    train: BatchLoader,
    validation: BatchLoader,
    train_device: &Device,
    eval_device: &Device,
    mask_enforcer: &mut MaskEnforcer,
) -> Result<TeacherCNN> {
    model = model.to_device(train_device).train();
    model = model.map(mask_enforcer);
    let mut optimizer = AdamConfig::new()
        .with_weight_decay(Some(WeightDecayConfig::new(WEIGHT_DECAY)))
        .init();

    for epoch in 1..=FINE_TUNE_EPOCHS {
        let mut loss_sum = 0.0_f64;
        let mut batches = 0_usize;
        for batch in train.iter() {
            let batch = batch?;
            let train_output = model.step(batch);
            loss_sum += train_output.item.loss.clone().into_scalar::<f32>() as f64;
            batches += 1;
            model = model.optimize(
                &mut optimizer,
                FINE_TUNE_LEARNING_RATE.into(),
                train_output.grads,
            );
            model = model.map(mask_enforcer);
        }

        let validation_model = model.valid().to_device(eval_device);
        let metrics = evaluate(&validation_model, validation.clone(), eval_device)?;
        let sparsity = compute_sparsity_report(&validation_model);
        println!(
            "fine_tune epoch={} train_loss={:.6} val_accuracy={:.4} actual_sparsity={:.2}%",
            epoch,
            loss_sum / batches.max(1) as f64,
            metrics.accuracy,
            sparsity.global * 100.0,
        );
    }

    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(conv1: f64, conv2: f64, linear1: f64, linear2: f64) -> SparsityReport {
        SparsityReport {
            global: 0.0,
            conv1,
            conv2,
            linear1,
            linear2,
        }
    }

    #[test]
    fn threshold_is_the_nearest_rank_quantile() {
        let magnitudes = vec![0.5, 0.1, 0.4, 0.2, 0.3];
        assert_eq!(quantile_threshold(magnitudes.clone(), 0.0), 0.1);
        assert_eq!(quantile_threshold(magnitudes.clone(), 0.5), 0.3);
        assert_eq!(quantile_threshold(magnitudes.clone(), 1.0), 0.5);
        // (5 - 1) * 0.3 = 1.2 rounds down to index 1.
        assert_eq!(quantile_threshold(magnitudes, 0.3), 0.2);
    }

    #[test]
    fn threshold_index_rounds_half_away_from_zero() {
        // (4 - 1) * 0.5 = 1.5 rounds up to index 2 (banker's rounding would also
        // give 2); (6 - 1) * 0.5 = 2.5 must round up to index 3, not down to 2.
        assert_eq!(quantile_threshold(vec![1.0, 2.0, 3.0, 4.0], 0.5), 3.0);
        assert_eq!(
            quantile_threshold(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.5),
            4.0
        );
    }

    #[test]
    fn threshold_handles_degenerate_inputs() {
        assert_eq!(quantile_threshold(Vec::new(), 0.5), 0.0);
        assert_eq!(quantile_threshold(vec![0.25], 0.9), 0.25);
        // Targets outside [0, 1] are clamped.
        assert_eq!(quantile_threshold(vec![1.0, 2.0, 3.0], -1.0), 1.0);
        assert_eq!(quantile_threshold(vec![1.0, 2.0, 3.0], 7.0), 3.0);
    }

    /// Values taken from `artifacts/metrics/pruning_results.json`.
    #[test]
    fn csr_estimate_reproduces_the_stored_results() {
        let baseline = report(0.0, 0.0, 4.238552517361111e-07, 0.0);
        assert_eq!(theoretical_csr_bytes(&baseline), 19_182_384);

        let pruned_50 = report(0.0, 0.1337890625, 0.5054414537217882, 0.361328125);
        assert_eq!(theoretical_csr_bytes(&pruned_50), 9_592_632);

        let pruned_95 = report(
            0.16796875,
            0.60333251953125,
            0.9556020100911459,
            0.626171875,
        );
        assert_eq!(theoretical_csr_bytes(&pruned_95), 961_856);
    }

    #[test]
    fn layer_map_uses_the_layer_names_as_keys() {
        let map = report(0.1, 0.2, 0.3, 0.4).layer_map();
        let entries: Vec<(&str, f64)> = map.iter().map(|(k, v)| (k.as_str(), *v)).collect();
        assert_eq!(
            entries,
            [
                ("conv1", 0.1),
                ("conv2", 0.2),
                ("linear1", 0.3),
                ("linear2", 0.4)
            ]
        );
    }
}
