//! Collates Fashion-MNIST items into normalized image/target tensors.

use burn::data::dataloader::batcher::Batcher;
use burn::prelude::*;
use model_core::FashionMnistBatch;

use crate::constants::{IMAGE_HEIGHT, IMAGE_SIZE, IMAGE_WIDTH, PIXEL_MAX};
use crate::dataset::FashionMnistItem;

#[derive(Clone, Default)]
pub struct FashionMnistBatcher;

impl FashionMnistBatcher {
    pub fn new() -> Self {
        Self
    }
}

impl Batcher<FashionMnistItem, FashionMnistBatch> for FashionMnistBatcher {
    /// Builds `[batch, 1, 28, 28]` images scaled to `[0, 1]` and `[batch]` class indices.
    fn batch(&self, items: Vec<FashionMnistItem>, device: &Device) -> FashionMnistBatch {
        let batch_size = items.len();

        let mut pixels = Vec::with_capacity(batch_size * IMAGE_SIZE);
        let mut labels = Vec::with_capacity(batch_size);
        for item in &items {
            pixels.extend(item.image.iter().map(|&pixel| pixel as f32));
            labels.push(item.label as i64);
        }

        let images = TensorData::new(pixels, [batch_size * IMAGE_SIZE]);
        let targets = TensorData::new(labels, [batch_size]);

        let images = Tensor::<1>::from_data(images, device).reshape([
            batch_size,
            1,
            IMAGE_HEIGHT,
            IMAGE_WIDTH,
        ]) / PIXEL_MAX;
        let targets = Tensor::<1, Int>::from_data(targets, device);

        FashionMnistBatch { images, targets }
    }
}
