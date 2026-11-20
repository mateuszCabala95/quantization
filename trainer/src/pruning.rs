use std::collections::HashMap;

use burn::module::{
    Module, ModuleMapper, ModuleVisitor, Param, ParamId,
};
use burn::prelude::Tensor;
use burn::tensor::Bool;

#[derive(Clone)]
pub enum MaskTensor {
    Rank2(Tensor<2, Bool>),
    Rank4(Tensor<4, Bool>),
}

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

    pub fn masks(&self) -> &HashMap<ParamId, MaskTensor> {
        &self.masks
    }
}

impl ModuleMapper for MagnitudePruner {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        if D <= 1 {
            return param;
        }

        let id = param.id.clone();
        param.map(|tensor| {
            let keep_mask = tensor
                .clone()
                .abs()
                .greater_equal_elem(self.threshold);
            let prune_mask = keep_mask.clone().bool_not();

            match D {
                2 => {
                    let rank2 = Tensor::<2, Bool>::from_data(
                        prune_mask.clone().into_data(),
                        &tensor.device(),
                    );
                    self.masks
                        .insert(id, MaskTensor::Rank2(rank2));
                }
                4 => {
                    let rank4 = Tensor::<4, Bool>::from_data(
                        prune_mask.clone().into_data(),
                        &tensor.device(),
                    );
                    self.masks
                        .insert(id, MaskTensor::Rank4(rank4));
                }
                _ => {}
            }

            tensor.mask_fill(prune_mask, 0.0)
        })
    }
}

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
        let id = param.id.clone();

        param.map(|tensor| match D {
            2 => {
                if let Some(MaskTensor::Rank2(mask)) = self.masks.get(&id) {
                    let prune_mask_inner = mask
                        .clone()
                        .to_device(&tensor.device())
                        .inner();
                    let is_req_grad = tensor.is_require_grad();
                    let inner = tensor.inner();
                    let prune_mask_inner =
                        Tensor::<D, Bool>::from_data(prune_mask_inner.into_data(), &inner.device());
                    let inner = inner.mask_fill(prune_mask_inner, 0.0);
                    let output = Tensor::from_inner(inner);
                    return if is_req_grad {
                        output.require_grad()
                    } else {
                        output
                    };
                }
                tensor
            }
            4 => {
                if let Some(MaskTensor::Rank4(mask)) = self.masks.get(&id) {
                    let prune_mask_inner = mask
                        .clone()
                        .to_device(&tensor.device())
                        .inner();
                    let is_req_grad = tensor.is_require_grad();
                    let inner = tensor.inner();
                    let prune_mask_inner =
                        Tensor::<D, Bool>::from_data(prune_mask_inner.into_data(), &inner.device());
                    let inner = inner.mask_fill(prune_mask_inner, 0.0);
                    let output = Tensor::from_inner(inner);
                    return if is_req_grad {
                        output.require_grad()
                    } else {
                        output
                    };
                }
                tensor
            }
            _ => tensor,
        })
    }
}

pub fn compute_global_threshold<M: Module>(
    model: &M,
    target_sparsity: f32,
) -> f32 {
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

    let target = target_sparsity.clamp(0.0, 1.0);
    let mut collector = MagnitudeCollector::default();
    model.visit(&mut collector);
    if collector.magnitudes.is_empty() {
        return 0.0;
    }

    collector
        .magnitudes
        .sort_unstable_by(f32::total_cmp);
    let index = ((collector.magnitudes.len() - 1) as f32 * target).round() as usize;
    collector.magnitudes[index.min(collector.magnitudes.len() - 1)]
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct SparsityReport {
    pub global: f64,
    pub conv1: f64,
    pub conv2: f64,
    pub linear1: f64,
    pub linear2: f64,
}

pub fn compute_sparsity_report<M: Module>(model: &M) -> SparsityReport {
    struct SparsityVisitor {
        path: Vec<String>,
        global_elements: usize,
        global_zeros: usize,
        conv1: (usize, usize),
        conv2: (usize, usize),
        linear1: (usize, usize),
        linear2: (usize, usize),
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
            let Ok(values) = param.val().try_to_vec_as::<f32>()
            else {
                return;
            };
            let elements = values.len();
            let zeros = values.iter().filter(|value| **value == 0.0).count();
            self.global_elements += elements;
            self.global_zeros += zeros;

            let layer = self
                .path
                .iter()
                .find(|part| {
                    ["conv1", "conv2", "linear1", "linear2"].contains(&part.as_str())
                })
                .map(String::as_str)
                .unwrap_or_default();
            let target = match layer {
                "conv1" => &mut self.conv1,
                "conv2" => &mut self.conv2,
                "linear1" => &mut self.linear1,
                "linear2" => &mut self.linear2,
                _ => return,
            };
            target.0 += elements;
            target.1 += zeros;
        }
    }

    let mut visitor = SparsityVisitor {
        path: Vec::new(),
        global_elements: 0,
        global_zeros: 0,
        conv1: (0, 0),
        conv2: (0, 0),
        linear1: (0, 0),
        linear2: (0, 0),
    };
    model.visit(&mut visitor);

    let ratio = |(elements, zeros): (usize, usize)| -> f64 {
        if elements == 0 {
            0.0
        } else {
            zeros as f64 / elements as f64
        }
    };

    SparsityReport {
        global: if visitor.global_elements == 0 {
            0.0
        } else {
            visitor.global_zeros as f64 / visitor.global_elements as f64
        },
        conv1: ratio(visitor.conv1),
        conv2: ratio(visitor.conv2),
        linear1: ratio(visitor.linear1),
        linear2: ratio(visitor.linear2),
    }
}

pub fn weight_vector<M: Module>(
    model: &M,
    wanted_first_path: &str,
) -> Vec<f32> {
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
            if D > 1 && self.path.iter().any(|name| name == &self.wanted) {
                if let Ok(values) = param.val().try_to_vec_as::<f32>() {
                    self.values.extend(values);
                }
            }
        }
    }

    let mut collector = WeightCollector {
        wanted: wanted_first_path.to_string(),
        path: Vec::new(),
        values: Vec::new(),
    };
    model.visit(&mut collector);
    collector.values
}
