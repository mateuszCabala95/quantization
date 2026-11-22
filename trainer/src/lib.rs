//! Training and compression experiments for the Fashion-MNIST CNNs.
//!
//! * [`training`], [`logger`], [`weight_exporter`]: the `trainer` binary,
//! * [`pruning`]: the `prune_experiment` binary,
//! * [`quantization`]: the `quantize_experiment` binary,
//! * [`experiment`], [`constants`], [`dataset`], [`batcher`]: shared by all three.

pub mod batcher;
pub mod constants;
pub mod dataset;
pub mod experiment;
pub mod logger;
pub mod pruning;
pub mod quantization;
pub mod training;
pub mod weight_exporter;
