//! The program round the parts: options, sources, output files and live video.

pub mod annotate;
pub mod app;
pub mod live;
pub mod output;
pub mod review;
pub mod score;
pub mod shelf;

use std::path::{Path, PathBuf};

/// The tuned detector: beside the program if it is there, else in the project folder.
pub fn trained_model() -> PathBuf {
    const NAME: &str = "book_detector.onnx";
    let beside = std::env::current_exe()
        .ok()
        .and_then(|p| Some(p.parent()?.join(NAME)));
    beside
        .filter(|p| p.exists())
        .unwrap_or_else(|| project_dir().join(NAME))
}

/// The folder this program was built in, which holds the marked photos.
pub fn project_dir() -> &'static Path {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    here.ancestors().nth(2).unwrap_or(here)
}
