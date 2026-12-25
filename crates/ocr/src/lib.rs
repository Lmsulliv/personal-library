//! Reading text in images: a port of the parts of RapidOCR 3.9 (PP-OCRv6) that bookspotter uses.
//!
//! RapidOCR (<https://github.com/RapidAI/RapidOCR>) is by SWHL and RapidAI, Apache License 2.0, and
//! builds on PaddleOCR by the PaddlePaddle authors, under the same licence.
//!
//! An image goes through three networks: one finds lines of text, one tells which are upside down,
//! and one reads them.

mod clipper;
mod detect;
mod recognise;
mod sort;

use std::borrow::Cow;
use std::cmp::Ordering;
use std::path::Path;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use opencv::core::{BORDER_CONSTANT, Mat, Scalar, Size, Vec3b, copy_make_border};
use opencv::imgproc::{COLOR_GRAY2BGR, cvt_color_def, resize_def};
use opencv::prelude::*;
use ort::environment::Environment;
use ort::ep::CPU;
use ort::logging::LogLevel;
use ort::session::{Session, builder::GraphOptimizationLevel};

use detect::Detector;
use recognise::{Recogniser, Turner, crop};

/// A line of text, how surely it was read, and its corners clockwise from where the text starts.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub text: String,
    pub score: f64,
    pub quad: [[f64; 2]; 4],
}

/// Which networks find and read lines of text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Networks {
    /// Quick enough for live video.
    Small,
    /// Reads more, but takes three to four times as long.
    Medium,
}

impl Networks {
    /// The file with the network that finds lines.
    pub fn detect(self) -> &'static str {
        match self {
            Networks::Small => "PP-OCRv6_det_small.onnx",
            Networks::Medium => "PP-OCRv6_det_medium.onnx",
        }
    }

    /// The file with the network that reads them.
    pub fn recognise(self) -> &'static str {
        match self {
            Networks::Small => "PP-OCRv6_rec_small.onnx",
            Networks::Medium => "PP-OCRv6_rec_medium.onnx",
        }
    }
}

/// The file with the network that tells which way up a line is, the same for both.
pub const TURN: &str = "ch_ppocr_mobile_v2.0_cls_mobile.onnx";

const MIN_SCORE: f64 = 0.5;
const MIN_SIDE: i32 = 30;
const MAX_SIDE: i32 = 3000;
/// Images wider than this many times their height get black bands above and below.
const MAX_ASPECT: f64 = 8.0;

/// Four corners, clockwise from the top left.
type Quad = [[f32; 2]; 4];

/// ONNX Runtime's environment. A process can have only one, so all of its users share this.
pub fn runtime() -> Result<&'static Environment> {
    static SHARED: Mutex<Option<&'static Environment>> = Mutex::new(None);
    let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(environment) = *shared {
        return Ok(environment);
    }
    let environment = ort::init()
        .with_name("bookspotter")
        .with_telemetry(false)
        .build()?;
    Ok(shared.insert(Box::leak(Box::new(environment))))
}

/// Load a network, with the options that RapidOCR uses.
pub fn session(model: &Path) -> Result<Session> {
    let environment = runtime()?;
    let load = || -> ort::Result<Session> {
        Session::builder(environment)?
            .with_log_level(LogLevel::Fatal)?
            .with_optimization_level(GraphOptimizationLevel::All)?
            .with_execution_providers([CPU::default().with_arena_allocator(false).build()])?
            .commit_from_file(model)
    };
    load().with_context(|| format!("can't load {}", model.display()))
}

pub struct Ocr {
    detector: Detector,
    turner: Turner,
    recogniser: Recogniser,
}

impl Ocr {
    /// `models` is the folder that holds the three model files.
    pub fn new(models: &Path, networks: Networks) -> Result<Ocr> {
        Ok(Ocr {
            detector: Detector::new(session(&models.join(networks.detect()))?),
            turner: Turner::new(session(&models.join(TURN))?),
            recogniser: Recogniser::new(session(&models.join(networks.recognise()))?)?,
        })
    }

    /// Read a BGR image. No text gives an empty list.
    pub fn read(&mut self, image: &Mat) -> Result<Vec<Reading>> {
        if image.empty() {
            return Ok(vec![]);
        }
        let image = three_channels(image)?;
        let Size { width, height } = image.size()?;
        let (image, zoom) = within_bounds(image)?;
        let (image, band) = pad(image)?;

        let boxes = self.detector.find(&image)?;
        let mut crops = boxes
            .iter()
            .map(|b| crop(&image, b))
            .collect::<Result<Vec<_>>>()?;
        self.turner.turn(&mut crops)?;
        let texts = self.recogniser.read(&crops)?;

        let place = |[x, y]: [f32; 2]| {
            let x = (x * zoom.0 as f32).max(0.0).min(width as f32);
            let y = ((y - band as f32) * zoom.1 as f32)
                .max(0.0)
                .min(height as f32);
            [x as f64, y as f64]
        };
        Ok(texts
            .into_iter()
            .zip(boxes)
            .filter(|((text, score), _)| !text.trim().is_empty() && *score >= MIN_SCORE)
            .map(|((text, score), quad)| Reading {
                text,
                score,
                quad: quad.map(place),
            })
            .collect())
    }
}

fn three_channels(image: &Mat) -> Result<Cow<'_, Mat>> {
    ensure!(
        image.depth() == opencv::core::CV_8U,
        "expected an image with 8 bits per channel"
    );
    match image.channels() {
        3 => Ok(Cow::Borrowed(image)),
        1 => {
            let mut colour = Mat::default();
            cvt_color_def(image, &mut colour, COLOR_GRAY2BGR)?;
            Ok(Cow::Owned(colour))
        }
        n => anyhow::bail!("expected a colour image, not one with {n} channels"),
    }
}

/// Python's `round(n / 32) * 32`: halves go to the even multiple.
fn to_32(n: i32) -> i32 {
    (n as f64 / 32.0).round_ties_even() as i32 * 32
}

/// Shrink a huge image and enlarge a tiny one. Also gives what to multiply x and y by to undo it.
fn within_bounds(mut image: Cow<'_, Mat>) -> Result<(Cow<'_, Mat>, (f64, f64))> {
    let mut undo = (1.0, 1.0);
    let Size {
        width: w,
        height: h,
    } = image.size()?;
    if w.max(h) > MAX_SIDE {
        (image, undo) = scale(&image, MAX_SIDE as f64 / w.max(h) as f64)?;
    }
    let Size {
        width: w,
        height: h,
    } = image.size()?;
    if w.min(h) < MIN_SIDE {
        // As in RapidOCR, this forgets an earlier shrinking (only of images over 100 times as long as wide).
        (image, undo) = scale(&image, MIN_SIDE as f64 / w.min(h) as f64)?;
    }
    Ok((image, undo))
}

fn scale<'a>(image: &Mat, ratio: f64) -> Result<(Cow<'a, Mat>, (f64, f64))> {
    let Size {
        width: w,
        height: h,
    } = image.size()?;
    let size = Size::new(
        to_32((w as f64 * ratio) as i32),
        to_32((h as f64 * ratio) as i32),
    );
    ensure!(
        size.width > 0 && size.height > 0,
        "an image of {w} x {h} is too thin to read"
    );
    let mut out = Mat::default();
    resize_def(image, &mut out, size)?;
    Ok((
        Cow::Owned(out),
        (w as f64 / size.width as f64, h as f64 / size.height as f64),
    ))
}

/// Put black bands above and below a long, low image, as the detector wants some height. Also gives
/// the height of a band.
fn pad(image: Cow<'_, Mat>) -> Result<(Cow<'_, Mat>, i32)> {
    let Size {
        width: w,
        height: h,
    } = image.size()?;
    if h > MIN_SIDE && w as f64 / h as f64 <= MAX_ASPECT {
        return Ok((image, 0));
    }
    let wanted = ((w as f64 / MAX_ASPECT) as i32).max(MIN_SIDE) * 2;
    let band = (wanted - h).abs() / 2;
    let mut out = Mat::default();
    copy_make_border(
        &*image,
        &mut out,
        band,
        band,
        0,
        0,
        BORDER_CONSTANT,
        Scalar::default(),
    )?;
    Ok((Cow::Owned(out), band))
}

/// Compare like Python does: -0 equals 0, so a stable sort leaves them be.
fn order(a: f32, b: f32) -> Ordering {
    a.partial_cmp(&b).unwrap_or(Ordering::Equal)
}

/// Write an image as the networks take it: a plane per channel, its values looked up in `table`,
/// in rows of `stride` numbers. What lies right of the image is left alone.
fn planes(image: &Mat, table: &[f32; 256], stride: usize, out: &mut [f32]) -> Result<()> {
    let height = image.rows() as usize;
    let (blue, rest) = out.split_at_mut(stride * height);
    let (green, red) = rest.split_at_mut(stride * height);
    for y in 0..height {
        let row = image.at_row::<Vec3b>(y as i32)?;
        let at = y * stride..y * stride + row.len();
        let targets = blue[at.clone()]
            .iter_mut()
            .zip(&mut green[at.clone()])
            .zip(&mut red[at]);
        for (pixel, ((b, g), r)) in row.iter().zip(targets) {
            [*b, *g, *r] = pixel.0.map(|v| table[v as usize]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(width: i32, height: i32) -> Mat {
        Mat::zeros(height, width, opencv::core::CV_8UC3)
            .unwrap()
            .to_mat()
            .unwrap()
    }

    #[test]
    fn sizes_go_to_the_nearest_32_and_halves_to_the_even_one() {
        assert_eq!(
            [15, 16, 17, 48, 80, 112].map(to_32),
            [0, 0, 32, 64, 64, 128]
        );
    }

    #[test]
    fn images_are_kept_within_bounds() {
        for (from, to) in [
            ((3000, 2000), (3000, 2000)),
            ((4032, 3024), (3008, 2240)),
            ((3024, 4032), (2240, 3008)),
            ((20, 100), (32, 160)),
            ((30, 30), (30, 30)),
        ] {
            let (out, undo) = within_bounds(Cow::Owned(image(from.0, from.1))).unwrap();
            assert_eq!((out.cols(), out.rows()), to);
            assert_eq!(
                undo,
                (from.0 as f64 / to.0 as f64, from.1 as f64 / to.1 as f64)
            );
        }
    }

    #[test]
    fn long_and_low_images_get_bands() {
        for (width, height, band) in [
            (800, 100, 0),
            (801, 100, 50),
            (1000, 60, 95),
            (100, 30, 15),
            (100, 31, 0),
        ] {
            let (out, found) = pad(Cow::Owned(image(width, height))).unwrap();
            assert_eq!(
                (found, out.rows()),
                (band, height + 2 * band),
                "{width} x {height}"
            );
        }
    }
}
