//! Drawing the books found onto a copy of the picture.

use std::f64::consts::FRAC_PI_2;

use anyhow::Result;
use bookspotter_core::{Book, Found, turned};
use opencv::core::{self, Mat, Point, Rect, Scalar, Size, Vector};
use opencv::imgproc;
use opencv::prelude::*;
use unicode_normalization::UnicodeNormalization;

const FONT: i32 = imgproc::FONT_HERSHEY_SIMPLEX;
const WHITE: Scalar = Scalar::new(255.0, 255.0, 255.0, 0.0);

pub fn annotate(image: &Mat, found: &[Found]) -> Result<Mat> {
    let mut out = image.try_clone()?;
    let (height, width) = (out.rows(), out.cols());
    let scale = (f64::from(height.max(width)) / 1800.0).max(0.5);
    let thick = ((2.0 * scale).round_ties_even() as i32).max(1);
    // Books go on top of the regions that weren't recognised.
    let (known, unknown): (Vec<_>, Vec<_>) = found.iter().partition(|(_, book)| book.is_some());
    for (region, book) in unknown.into_iter().chain(known) {
        let [x1, y1, x2, y2] = region.bbox.map(|v| v as i32);
        let colour = match book {
            None => Scalar::new(150.0, 150.0, 150.0, 0.0),
            Some(b) if b.is_guess() => Scalar::new(0.0, 130.0, 240.0, 0.0),
            Some(_) => Scalar::new(60.0, 180.0, 60.0, 0.0),
        };
        match region.corners {
            None => imgproc::rectangle_points(
                &mut out,
                Point::new(x1, y1),
                Point::new(x2, y2),
                colour,
                thick,
                imgproc::LINE_8,
                0,
            )?,
            Some(corners) => {
                let points: Vector<Point> = corners
                    .iter()
                    .map(|[x, y]| {
                        Point::new(x.round_ties_even() as i32, y.round_ties_even() as i32)
                    })
                    .collect();
                let outline: Vector<Vector<Point>> = [points].into_iter().collect();
                imgproc::polylines(&mut out, &outline, true, colour, thick, imgproc::LINE_AA, 0)?;
            }
        }
        let Some(book) = book else { continue };
        let label = label(book);
        let mut base = 0;
        let size = imgproc::get_text_size(&label, FONT, 0.6 * scale, thick, &mut base)?;
        let [a, b, c, d] = region.straight();
        let (wide, tall) = (c - a, d - b);
        if region.lean != 0.0 && wide.max(tall) > 1.3 * wide.min(tall) {
            // Along a diagonal book, for the same reason.
            let along = if tall > wide { FRAC_PI_2 } else { 0.0 };
            let fit = (wide.max(tall) / f64::from(size.width + 4))
                .min(wide.min(tall) / f64::from(size.height + base + 4))
                .min(1.0);
            let line = ((f64::from(thick) * fit).round_ties_even() as i32).max(1);
            let start = turned([a, b, c, d], region.lean)[usize::from(tall > wide)];
            let angle = region.lean + along;
            write_turned(
                &mut out,
                &label,
                0.6 * scale * fit,
                line,
                colour,
                start,
                angle,
            )?;
            continue;
        }
        if tall > 1.3 * wide && f64::from(size.width) > 1.5 * wide {
            // Upright spine: write along it, so neighbours' labels don't collide.
            let fit = (tall / f64::from(size.width + 4))
                .min(wide / f64::from(size.height + base + 4))
                .min(1.0);
            let line = ((f64::from(thick) * fit).round_ties_even() as i32).max(1);
            write_along(
                &mut out,
                &label,
                0.6 * scale * fit,
                line,
                colour,
                x1.max(0),
                y1.max(0),
            )?;
            continue;
        }
        let x = x1.min(width - size.width).max(0);
        let y = y1.max(size.height + base);
        let (from, to) = (
            Point::new(x, y - size.height - base),
            Point::new(x + size.width, y),
        );
        imgproc::rectangle_points(
            &mut out,
            from,
            to,
            colour,
            imgproc::FILLED,
            imgproc::LINE_8,
            0,
        )?;
        let at = Point::new(x, y - base / 2);
        imgproc::put_text(
            &mut out,
            &label,
            at,
            FONT,
            0.6 * scale,
            WHITE,
            thick,
            imgproc::LINE_AA,
            false,
        )?;
    }
    Ok(out)
}

/// OpenCV's built-in font is ASCII only.
fn label(book: &Book) -> String {
    let mut label: String = book.title.nfkd().filter(char::is_ascii).take(45).collect();
    if label.is_empty() {
        label.push_str("book");
    }
    if book.is_guess() {
        label.push('?');
    }
    label
}

/// A label turned to read downwards, cut off at the edges of the picture.
fn write_along(
    out: &mut Mat,
    label: &str,
    font: f64,
    line: i32,
    colour: Scalar,
    left: i32,
    top: i32,
) -> Result<()> {
    let mut base = 0;
    let size = imgproc::get_text_size(label, FONT, font, line, &mut base)?;
    let mut tag = Mat::new_rows_cols_with_default(
        size.height + base + 2,
        size.width + 4,
        core::CV_8UC3,
        colour,
    )?;
    let at = Point::new(2, size.height + 1);
    imgproc::put_text(
        &mut tag,
        label,
        at,
        FONT,
        font,
        WHITE,
        line,
        imgproc::LINE_AA,
        false,
    )?;
    let mut turned = Mat::default();
    core::rotate(&tag, &mut turned, core::ROTATE_90_CLOCKWISE)?;
    let (w, h) = (
        turned.cols().min(out.cols() - left),
        turned.rows().min(out.rows() - top),
    );
    if w > 0 && h > 0 {
        let part = Mat::roi(&turned, Rect::new(0, 0, w, h))?;
        part.copy_to(&mut Mat::roi_mut(out, Rect::new(left, top, w, h))?)?;
    }
    Ok(())
}

/// A label at any angle. `start` is where its top left goes.
fn write_turned(
    out: &mut Mat,
    label: &str,
    font: f64,
    line: i32,
    colour: Scalar,
    start: [f64; 2],
    angle: f64,
) -> Result<()> {
    let mut base = 0;
    let size = imgproc::get_text_size(label, FONT, font, line, &mut base)?;
    let size = Size::new(size.width + 4, size.height + base + 2);
    let mut tag = Mat::new_size_with_default(size, core::CV_8UC3, colour)?;
    let at = Point::new(2, size.height - base - 1);
    let smooth = imgproc::LINE_AA;
    imgproc::put_text(&mut tag, label, at, FONT, font, WHITE, line, smooth, false)?;
    let (sin, cos) = angle.sin_cos();
    let place = Mat::from_slice_2d(&[[cos, -sin, start[0]], [sin, cos, start[1]]])?;
    // Leaves what is around the label as it is.
    imgproc::warp_affine(
        &tag,
        out,
        &place,
        out.size()?,
        imgproc::INTER_LINEAR,
        core::BORDER_TRANSPARENT,
        Scalar::default(),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use bookspotter_core::Region;

    fn found(bbox: [f64; 4], title: &str) -> Found {
        (
            Region::new(bbox, vec![]),
            Some(Book {
                title: title.into(),
                ..Book::default()
            }),
        )
    }

    #[test]
    fn labels_are_plain_ascii() {
        let title = |t: &str| {
            label(&Book {
                title: t.into(),
                ..Book::default()
            })
        };
        assert_eq!(title("Ernst Jünger"), "Ernst Junger");
        assert_eq!(title("図書"), "book");
    }

    #[test]
    fn books_at_the_edges_are_drawn_without_failing() {
        let image =
            Mat::new_rows_cols_with_default(200, 300, core::CV_8UC3, Scalar::all(0.0)).unwrap();
        let mut leaning = found([-5.0, -5.0, 40.0, 199.0], "A Long Title On A Thin Spine");
        leaning.0.corners = Some([[0.0, 0.0], [40.0, 2.0], [38.0, 199.0], [0.0, 198.0]]);
        let all = [
            leaning,
            found([280.0, 20.0, 300.0, 200.0], "At The Right Hand Edge"),
            found([100.0, 0.0, 250.0, 100.0], "Cover"),
            (Region::new([5.0; 4], vec![]), None),
        ];
        let out = annotate(&image, &all).unwrap();
        assert_eq!((out.rows(), out.cols()), (200, 300));
        assert!(core::sum_elems(&out).unwrap()[1] > 0.0);
    }

    #[test]
    fn label_of_a_diagonal_book_leans_with_it() {
        let image =
            Mat::new_rows_cols_with_default(600, 600, core::CV_8UC3, Scalar::all(0.0)).unwrap();
        let mut leaning = found([0.0; 4], "A Long Title On A Leaning Spine");
        let corners = turned([270.0, 50.0, 330.0, 550.0], 0.35);
        leaning.0.corners = Some(corners);
        leaning.0.bbox = bookspotter_core::around(&corners);
        leaning.0.lean = 0.35;
        let out = annotate(&image, &[leaning]).unwrap();
        // Nothing is drawn beside the book, where its upright box would have had the label.
        let [x1, y1, x2, y2] = bookspotter_core::around(&corners);
        for (x, y) in [(x1 + 20.0, y1 + 20.0), (x2 - 20.0, y2 - 20.0)] {
            let pixel = out.at_2d::<core::Vec3b>(y as i32, x as i32).unwrap();
            assert_eq!(pixel.0, [0, 0, 0], "at {x}, {y}");
        }
        assert!(core::sum_elems(&out).unwrap()[1] > 0.0);
    }
}
