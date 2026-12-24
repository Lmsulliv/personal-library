//! Loading pictures.

use std::fs;
use std::time::Duration;

use anyhow::{Context, Result};
use libheif_rs::{ColorSpace, DecodingOptions, HeifContext, LibHeif, RgbChroma};
use opencv::core::{AlgorithmHint, Mat, Vec3b};
use opencv::{imgcodecs, imgproc, prelude::*};

use crate::files::download;

/// The image at a path or a web address, as BGR and the right way up.
pub fn load_image(source: &str) -> Result<Mat> {
    let data = if source.contains("://") {
        download(source, Duration::from_secs(30))?
    } else {
        fs::read(source).with_context(|| format!("could not read {source}"))?
    };
    // HEIC/HEIF is the iPhone default; OpenCV can't read it.
    let image = if data.get(4..8) == Some(b"ftyp") {
        decode_heic(&data).ok()
    } else {
        decode(&data)
    };
    image.with_context(|| format!("not a readable image: {source}"))
}

/// Decode JPEG, PNG and so on; None if it isn't a readable picture.
pub fn decode(data: &[u8]) -> Option<Mat> {
    if data.is_empty() {
        return None;
    }
    let image = imgcodecs::imdecode(&Mat::from_slice(data).ok()?, imgcodecs::IMREAD_COLOR).ok()?;
    (!image.empty()).then_some(image)
}

fn decode_heic(data: &[u8]) -> Result<Mat> {
    let context = HeifContext::read_from_bytes(data)?;
    let handle = context.primary_image_handle()?;
    let mut options = DecodingOptions::new().context("no memory")?;
    options.set_convert_hdr_to_8bit(true);
    // libheif turns the picture the right way up itself, so its EXIF orientation is left alone.
    let image = LibHeif::new().decode(&handle, ColorSpace::Rgb(RgbChroma::Rgb), Some(options))?;
    let plane = image.planes().interleaved.context("no pixels")?;
    let (width, height) = (plane.width as usize, plane.height as usize);
    let rows = plane.data.chunks(plane.stride).take(height);
    let packed: Vec<u8> = rows.flat_map(|row| &row[..width * 3]).copied().collect();
    let rgb = Mat::new_rows_cols_with_bytes::<Vec3b>(height as i32, width as i32, &packed)?;
    let mut bgr = Mat::default();
    imgproc::cvt_color(
        &rgb,
        &mut bgr,
        imgproc::COLOR_RGB2BGR,
        0,
        AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    Ok(bgr)
}
