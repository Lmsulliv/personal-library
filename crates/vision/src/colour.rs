//! The colours of a book, for telling lookalikes and strangers apart.

use anyhow::Result;
use bookspotter_core::{Look, Rect, Region, Tint};
use opencv::core::{Mat, Size, Vec3b};
use opencv::{imgproc, prelude::*};

use crate::pixels::{blur, inside, lab, resize, straight};

const SHADES: usize = 5;
const HUES: usize = 18; // of each of the two kinds

/// Colour histogram that depends more on hue than on brightness. None for an empty box.
pub fn colours(image: &Mat, bbox: Option<Rect>) -> Result<Option<Look>> {
    let Some(book) = inside(image, bbox)? else {
        return Ok(None);
    };
    let small = lab(&resize(&book, Size::new(64, 64), imgproc::INTER_AREA)?)?;
    let mut counts = [0.0_f32; SHADES * HUES * HUES];
    for pixel in small.data_typed::<Vec3b>()? {
        let [light, a, b] = pixel.0.map(usize::from);
        if (32..224).contains(&a) && (32..224).contains(&b) {
            counts[(light * SHADES / 256 * HUES + (a - 32) * HUES / 192) * HUES
                + (b - 32) * HUES / 192] += 1.0;
        }
    }
    // Blur between neighbouring bins, so a slight shade difference still matches.
    let mut soft = Vec::with_capacity(counts.len());
    for shade in counts.as_chunks::<{ HUES * HUES }>().0 {
        let shade = Mat::new_rows_cols_with_data(HUES as i32, HUES as i32, shade)?;
        soft.extend_from_slice(blur(&shade, 5, (0.0, 0.0))?.data_typed::<f32>()?);
    }
    let step = HUES * HUES;
    let mut look: Vec<f32> = (0..soft.len())
        .map(|i| {
            let darker = if i >= step { soft[i - step] } else { 0.0 };
            let lighter = soft.get(i + step).copied().unwrap_or(0.0);
            soft[i] + 0.5 * (darker + lighter)
        })
        .collect();
    let total = look.iter().sum::<f32>().max(1e-6);
    look.iter_mut().for_each(|v| *v /= total);
    Ok(Some(look.into()))
}

/// The colours of a book, without its neighbours' if it leans.
pub fn of_book(image: &Mat, region: &Region) -> Result<Option<Look>> {
    if region.lean == 0.0 {
        return colours(image, Some(region.bbox));
    }
    let book = straight(image, region.straight(), region.lean)?;
    book.map_or(Ok(None), |book| colours(&book, None))
}

/// `tint` of a box that is turned clockwise about its middle.
pub fn tint_of(image: &Mat, bbox: Rect, lean: f64) -> Result<Option<Tint>> {
    if lean == 0.0 {
        return tint(image, Some(bbox));
    }
    let book = straight(image, bbox, lean)?;
    book.map_or(Ok(None), |book| tint(&book, None))
}

/// Typical lightness and hue, for ranking books against each other: the medians of the
/// three channels, then the 15th and 85th percentiles of the two hues. None for an empty box.
pub fn tint(image: &Mat, bbox: Option<Rect>) -> Result<Option<Tint>> {
    let Some(book) = inside(image, bbox)? else {
        return Ok(None);
    };
    let book = lab(&book)?;
    let pixels = book.data_typed::<Vec3b>()?;
    let mut counts = [[0_usize; 256]; 3];
    for pixel in pixels {
        for (count, &v) in counts.iter_mut().zip(&pixel.0) {
            count[usize::from(v)] += 1;
        }
    }
    // The value at a place in the sorted list; between two, a mix of both.
    let at = |channel: usize, place: usize| {
        let mut before = 0;
        let reached = |&count: &usize| {
            before += count;
            before > place
        };
        counts[channel].iter().position(reached).unwrap_or(255) as f64
    };
    let percentile = |channel: usize, share: f64| {
        let place = (pixels.len() - 1) as f64 * share;
        let part = place.fract();
        let a = at(channel, place as usize);
        let b = at(channel, (place as usize + 1).min(pixels.len() - 1));
        if part >= 0.5 {
            b - (b - a) * (1.0 - part)
        } else {
            a + (b - a) * part
        }
    };
    Ok(Some([
        percentile(0, 0.5),
        percentile(1, 0.5),
        percentile(2, 0.5),
        percentile(1, 0.15),
        percentile(2, 0.15),
        percentile(1, 0.85),
        percentile(2, 0.85),
    ]))
}
