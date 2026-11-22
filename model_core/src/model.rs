//! CNN classifiers for Fashion-MNIST (`[batch, 1, 28, 28]` images, 10 classes).
//!
//! Burn 0.22.1 modules carry no backend type parameter: the backend is selected
//! at runtime through the [`Device`] the module is created on.

use burn::nn::loss::CrossEntropyLossConfig;
use burn::nn::{
    Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d, Relu,
    conv::{Conv2d, Conv2dConfig},
    pool::{MaxPool2d, MaxPool2dConfig},
};
use burn::prelude::*;
use burn::train::{ClassificationOutput, InferenceStep, TrainOutput, TrainStep};

use crate::FashionMnistBatch;

/// Nominal hyperparameters of [`TeacherCNN`].
///
/// [`TeacherCNN::init`] builds the architecture with these same fixed values.
#[derive(Config, Debug)]
pub struct TeacherCNNConfig {
    #[config(default = 10)]
    pub num_classes: usize,
    #[config(default = 0.5)]
    pub dropout_rate: f64,
}

/// Cross-entropy loss and classification output shared by both models.
fn classification_output(logits: Tensor<2>, targets: Tensor<1, Int>) -> ClassificationOutput {
    let loss = CrossEntropyLossConfig::new()
        .init(&logits.device())
        .forward(logits.clone(), targets.clone());

    ClassificationOutput::new(loss, logits, targets)
}

/// Implements the Burn training and validation steps for a classifier that
/// exposes `forward(Tensor<4>) -> Tensor<2>`.
///
/// Burn 0.22.1 names the validation-side trait `InferenceStep`.
macro_rules! impl_classification_steps {
    ($model:ty) => {
        impl TrainStep for $model {
            type Input = FashionMnistBatch;
            type Output = ClassificationOutput;

            fn step(&self, item: Self::Input) -> TrainOutput<Self::Output> {
                let output = classification_output(self.forward(item.images), item.targets);
                let grads = output.loss.backward();

                TrainOutput::new(self, grads, output)
            }
        }

        impl InferenceStep for $model {
            type Input = FashionMnistBatch;
            type Output = ClassificationOutput;

            fn step(&self, item: Self::Input) -> Self::Output {
                classification_output(self.forward(item.images), item.targets)
            }
        }
    };
}

/// Teacher network: two 2x2 convolutions without padding and a 512-unit hidden layer.
///
/// ```text
/// conv1   Conv2d(1 -> 64,   2x2) + ReLU + MaxPool2d(2x2)   28 -> 27 -> 13
/// conv2   Conv2d(64 -> 128, 2x2) + ReLU + MaxPool2d(2x2)   13 -> 12 -> 6
/// linear1 Linear(128 * 6 * 6 = 4608 -> 512) + ReLU + Dropout(0.5)
/// linear2 Linear(512 -> 10)
/// ```
#[derive(Module, Debug)]
pub struct TeacherCNN {
    conv1: Conv2d,
    pool1: MaxPool2d,

    conv2: Conv2d,
    pool2: MaxPool2d,

    linear1: Linear,
    dropout: Dropout,
    linear2: Linear,

    activation: Relu,
}

impl TeacherCNN {
    /// Names of the layers that own a weight tensor, in forward order.
    ///
    /// They double as the module path segments reported by Burn's visitors and
    /// mappers, and as the keys of every per-layer metric.
    pub const WEIGHT_LAYERS: [&'static str; 4] = ["conv1", "conv2", "linear1", "linear2"];

    pub fn conv1(&self) -> &Conv2d {
        &self.conv1
    }

    pub fn conv1_mut(&mut self) -> &mut Conv2d {
        &mut self.conv1
    }

    pub fn conv2(&self) -> &Conv2d {
        &self.conv2
    }

    pub fn conv2_mut(&mut self) -> &mut Conv2d {
        &mut self.conv2
    }

    pub fn linear1(&self) -> &Linear {
        &self.linear1
    }

    pub fn linear1_mut(&mut self) -> &mut Linear {
        &mut self.linear1
    }

    pub fn linear2(&self) -> &Linear {
        &self.linear2
    }

    pub fn linear2_mut(&mut self) -> &mut Linear {
        &mut self.linear2
    }

    pub fn init(device: &Device) -> Self {
        TeacherCNN {
            conv1: Conv2dConfig::new([1, 64], [2, 2]).init(device),
            pool1: MaxPool2dConfig::new([2, 2]).init(),

            conv2: Conv2dConfig::new([64, 128], [2, 2]).init(device),
            pool2: MaxPool2dConfig::new([2, 2]).init(),

            linear1: LinearConfig::new(6 * 6 * 128, 512).init(device),
            dropout: DropoutConfig::new(0.5).init(),
            linear2: LinearConfig::new(512, 10).init(device),

            activation: Relu::new(),
        }
    }

    /// Maps `[batch, 1, 28, 28]` images to `[batch, 10]` logits.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let x = self.conv1.forward(images);
        let x = self.activation.forward(x);
        let x = self.pool1.forward(x);

        let x = self.conv2.forward(x);
        let x = self.activation.forward(x);
        let x = self.pool2.forward(x);

        let x = x.flatten::<2>(1, 3);

        let x = self.linear1.forward(x);
        let x = self.activation.forward(x);
        let x = self.dropout.forward(x);

        self.linear2.forward(x)
    }
}

impl_classification_steps!(TeacherCNN);

/// Student network: a markedly smaller counterpart of [`TeacherCNN`].
///
/// ```text
/// conv1   Conv2d(1 -> 16,  3x3, padding 1) + ReLU + MaxPool2d(2x2)   28 -> 14
/// conv2   Conv2d(16 -> 32, 3x3, padding 1) + ReLU + MaxPool2d(2x2)   14 -> 7
/// linear1 Linear(32 * 7 * 7 = 1568 -> 128) + ReLU
/// linear2 Linear(128 -> 10)
/// ```
#[derive(Module, Debug)]
pub struct StudentCNN {
    conv1: Conv2d,
    pool1: MaxPool2d,

    conv2: Conv2d,
    pool2: MaxPool2d,

    linear1: Linear,
    linear2: Linear,

    activation: Relu,
}

impl StudentCNN {
    pub fn conv1(&self) -> &Conv2d {
        &self.conv1
    }

    pub fn conv1_mut(&mut self) -> &mut Conv2d {
        &mut self.conv1
    }

    pub fn pool1(&self) -> &MaxPool2d {
        &self.pool1
    }

    pub fn conv2(&self) -> &Conv2d {
        &self.conv2
    }

    pub fn conv2_mut(&mut self) -> &mut Conv2d {
        &mut self.conv2
    }

    pub fn pool2(&self) -> &MaxPool2d {
        &self.pool2
    }

    pub fn linear1(&self) -> &Linear {
        &self.linear1
    }

    pub fn linear1_mut(&mut self) -> &mut Linear {
        &mut self.linear1
    }

    pub fn linear2(&self) -> &Linear {
        &self.linear2
    }

    pub fn linear2_mut(&mut self) -> &mut Linear {
        &mut self.linear2
    }

    pub fn init(device: &Device) -> Self {
        // Burn 0.22.1 takes explicit padding as (top, left, bottom, right).
        let same_padding = PaddingConfig2d::Explicit(1, 1, 1, 1);

        StudentCNN {
            conv1: Conv2dConfig::new([1, 16], [3, 3])
                .with_padding(same_padding.clone())
                .init(device),
            pool1: MaxPool2dConfig::new([2, 2]).init(),

            conv2: Conv2dConfig::new([16, 32], [3, 3])
                .with_padding(same_padding)
                .init(device),
            pool2: MaxPool2dConfig::new([2, 2]).init(),

            linear1: LinearConfig::new(32 * 7 * 7, 128).init(device),
            linear2: LinearConfig::new(128, 10).init(device),

            activation: Relu::new(),
        }
    }

    /// Maps `[batch, 1, 28, 28]` images to `[batch, 10]` logits.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<2> {
        let x = self.conv1.forward(images);
        let x = self.activation.forward(x);
        let x = self.pool1.forward(x);

        let x = self.conv2.forward(x);
        let x = self.activation.forward(x);
        let x = self.pool2.forward(x);

        let x = x.flatten::<2>(1, 3);

        let x = self.linear1.forward(x);
        let x = self.activation.forward(x);

        self.linear2.forward(x)
    }
}

impl_classification_steps!(StudentCNN);
