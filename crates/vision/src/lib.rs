//! Finding books in images and reading them.

pub mod abreast;
pub mod align;
pub mod colour;
pub mod detector;
pub mod face;
pub mod files;
pub mod images;
mod lanes;
mod numbers;
pub mod outlines;
mod pixels;
pub mod reader;
mod slant;
mod spines;
pub mod stitch;

pub use reader::{Closer, Reader};
