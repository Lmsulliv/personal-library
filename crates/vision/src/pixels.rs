//! Short forms of the OpenCV calls used in several places.

use anyhow::Result;
use bookspotter_core::{Rect, around, turned};
use opencv::boxed_ref::BoxedRef;
use opencv::core::{
    AlgorithmHint, BORDER_DEFAULT, BORDER_REPLICATE, CV_32F, Mat, Point, Rect as Pixels, Scalar,
    Size, ToInputArray, Vec3f,
};
use opencv::{imgproc, prelude::*};

/// A whole image, or a part of one that shares its pixels.
pub trait Image: MatTraitConst + ToInputArray {}
impl<T: MatTraitConst + ToInputArray> Image for T {}

/// The part of an image from x1, y1 up to x2, y2, as far as it is inside; None if nothing is.
/// Filters look at the pixels around a part, unless it is copied first.
pub fn part(image: &impl Image, [x1, y1, x2, y2]: [i64; 4]) -> Result<Option<BoxedRef<'_, Mat>>> {
    let within = |v: i64, most: i32| v.clamp(0, i64::from(most)) as i32;
    let (x1, x2) = (within(x1, image.cols()), within(x2, image.cols()));
    let (y1, y2) = (within(y1, image.rows()), within(y2, image.rows()));
    if x2 <= x1 || y2 <= y1 {
        return Ok(None);
    }
    Ok(Some(Mat::roi(
        image,
        Pixels::new(x1, y1, x2 - x1, y2 - y1),
    )?))
}

/// The pixels in a box that is turned clockwise about its middle, as if it were straight; None if
/// nothing of it is inside the image.
pub fn straight(image: &Mat, bbox: Rect, lean: f64) -> Result<Option<Mat>> {
    if lean == 0.0 {
        let part = part(image, bbox.map(|v| v as i64))?;
        return Ok(part.map(|p| p.try_clone()).transpose()?);
    }
    let [x1, y1, x2, y2] = bbox;
    let size = Size::new((x2 - x1).round() as i32, (y2 - y1).round() as i32);
    let corners = turned(bbox, lean);
    let [left, top, right, foot] = around(&corners);
    let (w, h) = (f64::from(image.cols()), f64::from(image.rows()));
    if size.width < 1 || size.height < 1 || right <= 0.0 || foot <= 0.0 || left >= w || top >= h {
        return Ok(None);
    }
    let (sin, cos) = lean.sin_cos();
    let [x, y] = corners[0];
    // From places in the box to places in the image.
    let place = Mat::from_slice_2d(&[[cos, -sin, x], [sin, cos, y]])?;
    let mut out = Mat::default();
    imgproc::warp_affine(
        image,
        &mut out,
        &place,
        size,
        imgproc::INTER_LINEAR | imgproc::WARP_INVERSE_MAP,
        BORDER_REPLICATE,
        Scalar::default(),
    )?;
    Ok(Some(out))
}

/// The pixels in a box, or the whole image without one; None if that is empty.
pub fn inside(image: &Mat, bbox: Option<Rect>) -> Result<Option<BoxedRef<'_, Mat>>> {
    let whole = [0.0, 0.0, f64::from(image.cols()), f64::from(image.rows())];
    part(image, bbox.unwrap_or(whole).map(|v| v as i64))
}

pub fn resize(image: &impl Image, size: Size, method: i32) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::resize(image, &mut out, size, 0.0, 0.0, method)?;
    Ok(out)
}

/// The same enlargement both ways.
pub fn scale(image: &impl Image, by: f64, method: i32) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::resize(image, &mut out, Size::default(), by, by, method)?;
    Ok(out)
}

/// To lightness and two hues, in which distances are more like those we see.
pub fn lab(image: &impl Image) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::cvt_color(
        image,
        &mut out,
        imgproc::COLOR_BGR2Lab,
        0,
        AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    Ok(out)
}

pub fn blur(image: &impl Image, size: i32, sigma: (f64, f64)) -> Result<Mat> {
    let mut out = Mat::default();
    let hint = AlgorithmHint::ALGO_HINT_DEFAULT;
    imgproc::gaussian_blur(
        image,
        &mut out,
        Size::new(size, size),
        sigma.0,
        sigma.1,
        BORDER_DEFAULT,
        hint,
    )?;
    Ok(out)
}

/// `blur`, with the average over a plain box
pub fn box_blur(image: &impl Image, size: Size) -> Result<Mat> {
    let mut out = Mat::default();
    imgproc::blur(image, &mut out, size, Point::new(-1, -1), BORDER_DEFAULT)?;
    Ok(out)
}

pub fn floats(image: &impl Image) -> Result<Mat> {
    let mut out = Mat::default();
    image.convert_to(&mut out, CV_32F, 1.0, 0.0)?;
    Ok(out)
}

/// How sharply a three-channel image changes across (or down) at each pixel, in the channel
/// where it changes most.
pub fn change(image: &Mat, across: bool) -> Result<Vec<f32>> {
    let mut slopes = Mat::default();
    let (dx, dy) = if across { (1, 0) } else { (0, 1) };
    imgproc::sobel(
        image,
        &mut slopes,
        CV_32F,
        dx,
        dy,
        3,
        1.0,
        0.0,
        BORDER_DEFAULT,
    )?;
    let most = |v: &Vec3f| v[0].abs().max(v[1].abs()).max(v[2].abs());
    Ok(slopes.data_typed::<Vec3f>()?.iter().map(most).collect())
}
