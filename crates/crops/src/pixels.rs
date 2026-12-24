//! Small helpers over OpenCV pictures of three bytes a pixel.

use anyhow::Result;
use opencv::core::{self, Mat, Rect, Scalar, Size, Vec3b};
use opencv::imgproc;
use opencv::prelude::*;

pub fn plain(height: i32, width: i32, colour: [f64; 3]) -> Result<Mat> {
    let colour = Scalar::new(colour[0], colour[1], colour[2], 0.0);
    Ok(Mat::new_rows_cols_with_default(
        height,
        width,
        core::CV_8UC3,
        colour,
    )?)
}

pub fn resize(image: &impl core::ToInputArray, width: i32, height: i32, how: i32) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::resize(image, &mut out, Size::new(width, height), 0.0, 0.0, how)?;
    Ok(out)
}

/// A copy of part of a picture: left, top, right, bottom, cut off at its edges.
pub fn part(image: &Mat, x1: i32, y1: i32, x2: i32, y2: i32) -> Result<Mat> {
    let (x1, y1) = (x1.max(0), y1.max(0));
    let (x2, y2) = (x2.min(image.cols()), y2.min(image.rows()));
    Ok(Mat::roi(image, Rect::new(x1, y1, (x2 - x1).max(0), (y2 - y1).max(0)))?.try_clone()?)
}

/// Put one picture into another, where it must fit.
pub fn paste(into: &mut Mat, piece: &Mat, x: i32, y: i32) -> Result<()> {
    let mut place = Mat::roi_mut(into, Rect::new(x, y, piece.cols(), piece.rows()))?;
    Ok(piece.copy_to(&mut place)?)
}

/// Change every value, given its row and channel. Results are cut to 0-255 and their fractions dropped.
pub fn change(image: &mut Mat, mut f: impl FnMut(i32, usize, f64) -> f64) -> Result<()> {
    for y in 0..image.rows() {
        for pixel in image.at_row_mut::<Vec3b>(y)? {
            for (channel, value) in pixel.0.iter_mut().enumerate() {
                *value = f(y, channel, f64::from(*value)).clamp(0.0, 255.0) as u8;
            }
        }
    }
    Ok(())
}

/// Darken a band of columns by a whole-number division.
pub fn darken(
    image: &mut Mat,
    columns: std::ops::Range<i32>,
    rows: std::ops::Range<i32>,
    by: u8,
) -> Result<()> {
    for y in rows {
        for pixel in
            &mut image.at_row_mut::<Vec3b>(y)?[columns.start as usize..columns.end as usize]
        {
            pixel.0 = pixel.0.map(|v| v / by);
        }
    }
    Ok(())
}

pub fn blur(image: &Mat, sigma: f64) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::gaussian_blur_def(image, &mut out, Size::new(0, 0), sigma)?;
    Ok(out)
}
