//! Tunes the YOLOX book detector: reads it from an ONNX file, trains it on the
//! pictures made by crops, and writes the weights back into a copy of the file.

pub mod data;
pub mod learn;
pub mod loss;
pub mod network;
pub mod onnx;
pub mod shuffle;

use burn::tensor::Device;

pub const SIZE: usize = 448; // pixels, must match crops

/// The processor to train on: the Mac's graphics chip, unless built without it.
pub fn device() -> Device {
    #[cfg(feature = "gpu")]
    return Device::wgpu(burn::tensor::DeviceKind::DefaultDevice);
    #[cfg(all(not(feature = "gpu"), feature = "cpu"))]
    return Device::flex();
    #[cfg(not(any(feature = "gpu", feature = "cpu")))]
    compile_error!("Choose the gpu or the cpu feature.");
}
