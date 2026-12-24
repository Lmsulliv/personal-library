//! Finding lines of text: the DB detector, and turning its map of text into boxes.

use anyhow::Result;
use opencv::core::{CV_8U, Mat, Point, Point2f, Rect, Scalar, Size, Vector, mean};
use opencv::imgproc::{
    CHAIN_APPROX_SIMPLE, RETR_LIST, dilate_def, fill_poly_def, find_contours_def, min_area_rect,
    resize_def,
};
use opencv::prelude::*;
use ort::{session::Session, value::TensorRef};

use crate::{Quad, clipper, order, planes, to_32};

/// The image is enlarged until its short side is this long.
const SHORT_SIDE: f64 = 736.0;
const TEXT: f32 = 0.3;
const BOX: f64 = 0.5;
const MOST: usize = 1000;
const GROW: f64 = 1.6;
const SMALLEST: f32 = 3.0;
/// Boxes whose tops are closer than this to the last one's are on the same line.
const SAME_LINE: f32 = 10.0;

pub struct Detector {
    session: Session,
}

impl Detector {
    pub fn new(session: Session) -> Detector {
        Detector { session }
    }

    /// Boxes round lines of text, from top to bottom and left to right.
    pub fn find(&mut self, image: &Mat) -> Result<Vec<Quad>> {
        let Size { width, height } = image.size()?;
        let ratio = (SHORT_SIDE / width.min(height) as f64).max(1.0);
        let size = Size::new(
            to_32((width as f64 * ratio) as i32),
            to_32((height as f64 * ratio) as i32),
        );
        let mut resized = Mat::default();
        resize_def(image, &mut resized, size)?;

        let (w, h) = (size.width as usize, size.height as usize);
        let mut input = vec![0f32; 3 * w * h];
        // Not quite v / 255, which rounds differently.
        let table = std::array::from_fn(|v| (v as f32 * (1.0 / 255.0) - 0.5) / 0.5);
        planes(&resized, &table, w, &mut input)?;
        let output = self.session.run(ort::inputs![TensorRef::from_array_view((
            [1, 3, h, w],
            &*input
        ))?])?;
        let (_, map) = output[0].try_extract_tensor::<f32>()?;
        let map = Mat::new_rows_cols_with_data(size.height, size.width, &map[..w * h])?;
        Ok(reading_order(boxes(&map, width, height)?))
    }
}

/// Boxes round the parts of a map of text, in the coordinates of an image of the given size.
fn boxes(map: &impl MatTraitConst, width: i32, height: i32) -> Result<Vec<Quad>> {
    let (rows, cols) = (map.rows(), map.cols());
    let text: Vec<u8> = map
        .data_typed::<f32>()?
        .iter()
        .map(|&v| if v > TEXT { 255 } else { 0 })
        .collect();
    let mut mask = Mat::default();
    let kernel = Mat::ones(2, 2, CV_8U)?.to_mat()?;
    dilate_def(
        &Mat::new_rows_cols_with_data(rows, cols, &text)?,
        &mut mask,
        &kernel,
    )?;
    let mut contours = Vector::<Vector<Point>>::new();
    find_contours_def(&mask, &mut contours, RETR_LIST, CHAIN_APPROX_SIMPLE)?;

    let mut found = vec![];
    for contour in contours.iter().take(MOST) {
        let (corners, short) = smallest_box(&contour)?;
        if short < SMALLEST || score(map, &corners)? < BOX {
            continue;
        }
        let grown: Vector<Point> = clipper::grow(&corners, reach(&corners))
            .into_iter()
            .map(|[x, y]| Point::new(x, y))
            .collect();
        if grown.is_empty() {
            continue; // Python would stop with an error; a box this wide always has an area
        }
        let (corners, short) = smallest_box(&grown)?;
        if short < SMALLEST + 2.0 {
            continue;
        }
        let fit = |v: f32, from: i32, to: i32| {
            (v / from as f32 * to as f32)
                .round_ties_even()
                .clamp(0.0, to as f32)
                .trunc()
        };
        let corners = corners.map(|[x, y]| [fit(x, cols, width), fit(y, rows, height)]);
        let corners = clockwise(corners).map(|[x, y]| {
            [
                x.clamp(0.0, (width - 1) as f32),
                y.clamp(0.0, (height - 1) as f32),
            ]
        });
        if length(corners[0], corners[1]) as i32 > 3 && length(corners[0], corners[3]) as i32 > 3 {
            found.push(corners);
        }
    }
    Ok(found)
}

/// How far to grow a box: the network was taught to mark only the core of a line.
fn reach(corners: &Quad) -> f64 {
    let p = corners.map(|c| c.map(f64::from));
    let next = |i: usize| p[(i + 1) % 4];
    // As in GEOS, relative to the first corner's x.
    let area = (1..4)
        .map(|i| (p[i][0] - p[0][0]) * (p[i - 1][1] - next(i)[1]))
        .sum::<f64>()
        .abs()
        / 2.0;
    let around: f64 = (0..4)
        .map(|i| ((next(i)[0] - p[i][0]).powi(2) + (next(i)[1] - p[i][1]).powi(2)).sqrt())
        .sum();
    area * GROW / around
}

/// The smallest rectangle round some points, clockwise from the top left, and its shorter side.
fn smallest_box(points: &Vector<Point>) -> Result<(Quad, f32)> {
    let rect = min_area_rect(points)?;
    let mut p = [Point2f::default(); 4];
    rect.points(&mut p)?;
    p.sort_by(|a, b| order(a.x, b.x));
    let [a, b, c, d] = p.map(|p| [p.x, p.y]);
    let (top_left, bottom_left) = if b[1] > a[1] { (a, b) } else { (b, a) };
    let (top_right, bottom_right) = if d[1] > c[1] { (c, d) } else { (d, c) };
    Ok((
        [top_left, top_right, bottom_right, bottom_left],
        rect.size.width.min(rect.size.height),
    ))
}

/// The mean of the map within a box.
fn score(map: &impl MatTraitConst, corners: &Quad) -> Result<f64> {
    let span = |axis: usize, size: i32| {
        let values = corners.map(|c| c[axis]);
        let low = values.into_iter().fold(f32::INFINITY, f32::min).floor() as i32;
        let high = values.into_iter().fold(f32::NEG_INFINITY, f32::max).ceil() as i32;
        (low.clamp(0, size - 1), high.clamp(0, size - 1))
    };
    let ((x1, x2), (y1, y2)) = (span(0, map.cols()), span(1, map.rows()));
    let mut mask = Mat::zeros(y2 - y1 + 1, x2 - x1 + 1, CV_8U)?.to_mat()?;
    let shape: Vector<Point> = corners
        .iter()
        .map(|c| Point::new((c[0] - x1 as f32) as i32, (c[1] - y1 as f32) as i32))
        .collect();
    fill_poly_def(&mut mask, &shape, Scalar::all(1.0))?;
    Ok(mean(
        &map.roi(Rect::new(x1, y1, mask.cols(), mask.rows()))?,
        &mask,
    )?[0])
}

/// Order corners again after rounding: the upper of the two leftmost first.
fn clockwise(mut p: Quad) -> Quad {
    p.sort_by(|a, b| order(a[0], b[0]));
    p[..2].sort_by(|a, b| order(a[1], b[1]));
    p[2..].sort_by(|a, b| order(a[1], b[1]));
    let [top_left, bottom_left, top_right, bottom_right] = p;
    [top_left, top_right, bottom_right, bottom_left]
}

pub fn length(a: [f32; 2], b: [f32; 2]) -> f32 {
    let (dx, dy) = (a[0] - b[0], a[1] - b[1]);
    (dx * dx + dy * dy).sqrt()
}

/// Sort boxes into lines from top to bottom, and each line from left to right.
fn reading_order(mut boxes: Vec<Quad>) -> Vec<Quad> {
    boxes.sort_by(|a, b| order(a[0][1], b[0][1]));
    for line in boxes.chunk_by_mut(|a, b| b[0][1] - a[0][1] < SAME_LINE) {
        line.sort_by(|a, b| order(a[0][0], b[0][0]));
    }
    boxes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: f32, y: f32) -> Quad {
        [[x, y], [x + 50.0, y], [x + 50.0, y + 20.0], [x, y + 20.0]]
    }

    #[test]
    fn boxes_are_read_line_by_line() {
        let sorted = reading_order(vec![
            at(300.0, 104.0),
            at(10.0, 200.0),
            at(200.0, 109.0),
            at(20.0, 100.0),
        ]);
        assert_eq!(
            sorted,
            [
                at(20.0, 100.0),
                at(200.0, 109.0),
                at(300.0, 104.0),
                at(10.0, 200.0)
            ]
        );
        // A line goes on as long as each box starts near the one before it, and equals keep their order.
        let sorted = reading_order(vec![
            at(90.0, 0.0),
            at(50.0, 9.0),
            at(10.0, 18.0),
            at(0.0, 28.0),
        ]);
        assert_eq!(
            sorted,
            [at(10.0, 18.0), at(50.0, 9.0), at(90.0, 0.0), at(0.0, 28.0)]
        );
        assert!(reading_order(vec![]).is_empty());
    }

    #[test]
    fn corners_go_clockwise_from_the_top_left() {
        let [a, b, c, d] = at(10.0, 10.0);
        assert_eq!(clockwise([c, a, d, b]), [a, b, c, d]);
    }

    #[test]
    fn a_patch_of_text_becomes_a_larger_box() {
        let mut map = vec![0f32; 128 * 96];
        for y in 40..50 {
            map[y * 128 + 30..y * 128 + 90].fill(0.9);
        }
        let map = Mat::new_rows_cols_with_data(96, 128, &map).unwrap();
        let found = boxes(&map, 256, 192).unwrap(); // the image is twice the size of the map
        assert_eq!(
            found,
            [[[46.0, 66.0], [194.0, 66.0], [194.0, 114.0], [46.0, 114.0]]]
        );
        let faint = Mat::new_rows_cols_with_data(96, 128, &[0.4f32; 128 * 96]).unwrap();
        assert!(boxes(&faint, 128, 96).unwrap().is_empty());
    }
}
