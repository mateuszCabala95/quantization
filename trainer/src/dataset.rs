//! Fashion-MNIST loaded from the raw IDX files.

use std::io;
use std::path::Path;

use burn::data::dataset::{Dataset, DatasetError};

use crate::constants::{IDX_IMAGES_HEADER_SIZE, IDX_LABELS_HEADER_SIZE, IMAGE_SIZE};

#[derive(Clone, Debug)]
pub struct FashionMnistItem {
    pub image: [u8; IMAGE_SIZE],
    pub label: u8,
}

/// The whole split kept in memory as raw bytes (headers stripped).
pub struct FashionMnistDataset {
    pub images: Vec<u8>,
    pub labels: Vec<u8>,
    pub length: usize,
}

impl FashionMnistDataset {
    pub fn new(images_path: impl AsRef<Path>, labels_path: impl AsRef<Path>) -> io::Result<Self> {
        let images = read_payload(images_path.as_ref(), IDX_IMAGES_HEADER_SIZE)?;
        let labels = read_payload(labels_path.as_ref(), IDX_LABELS_HEADER_SIZE)?;
        let length = labels.len();

        if images.len() != length * IMAGE_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Invalid file size",
            ));
        }

        Ok(Self {
            images,
            labels,
            length,
        })
    }
}

/// Reads an IDX file and drops its fixed-size header.
fn read_payload(path: &Path, header_size: usize) -> io::Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    raw.get(header_size..).map(<[u8]>::to_vec).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "IDX file is shorter than its header",
        )
    })
}

impl Dataset<FashionMnistItem> for FashionMnistDataset {
    fn get(&self, index: usize) -> Result<FashionMnistItem, DatasetError> {
        if index >= self.length {
            return Err(DatasetError::new(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Index is out of range",
            )));
        }

        let start = index * IMAGE_SIZE;
        let mut image = [0u8; IMAGE_SIZE];
        image.copy_from_slice(&self.images[start..start + IMAGE_SIZE]);

        Ok(FashionMnistItem {
            image,
            label: self.labels[index],
        })
    }

    fn len(&self) -> usize {
        self.length
    }
}
