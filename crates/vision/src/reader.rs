//! Image -> regions with text and ISBNs.

use std::path::Path;

use anyhow::Result;
use bookspotter_core::grouping::{
    Find, combine_boxes, group_lines, join_letters, merge_lines, tiles, whole,
};
use bookspotter_core::matching::{is_alnum, is_space, valid_isbn};
use bookspotter_core::{Line, Rect, Region};
use bookspotter_ocr::Ocr;
use opencv::core::{
    BORDER_REPLICATE, Mat, NORM_MINMAX, Point2f, Scalar, Vector, copy_make_border, no_array,
    normalize,
};
use opencv::objdetect::BarcodeDetector;
use opencv::{imgproc, prelude::*};

use crate::colour::colours;
use crate::detector::BookDetector;
use crate::files::ocr_models;
use crate::outlines::{fit_outlines, split_sets};
use crate::pixels::{blur, part, scale};

pub struct Reader {
    detector: BookDetector,
    ocr: Ocr,
    barcode: BarcodeDetector,
}

impl Reader {
    /// `detector` is the tuned book detector; the general one is used if it is missing.
    pub fn new(detector: &Path) -> Result<Reader> {
        let detector = BookDetector::new(detector)?;
        Reader::with(detector, &ocr_models()?)
    }

    /// `models` is the folder with the models that read text.
    pub fn with(detector: BookDetector, models: &Path) -> Result<Reader> {
        Ok(Reader {
            detector,
            ocr: Ocr::new(models)?,
            barcode: BarcodeDetector::default()?,
        })
    }

    /// `detail` also reads enlarged tiles: slower, but finds small spines.
    pub fn read(&mut self, image: &Mat, detail: bool) -> Result<Vec<Region>> {
        let (h, w) = (image.rows() as usize, image.cols() as usize);
        let mut lines = self.lines(image, (0, 0), 1.0)?;
        let longest = w.max(h);
        let detail = detail && longest >= 1000;
        if detail {
            let size = (longest / 3).max(600);
            let zoom = (1300.0 / size as f64).clamp(1.0, 2.0);
            for tile in tiles(h, w, size) {
                let Some(view) = part(image, tile.map(|v| v as i64))? else {
                    continue;
                };
                // A copy, so that filters don't look beyond the tile.
                let view = if zoom > 1.0 {
                    scale(&view, zoom, imgproc::INTER_CUBIC)?
                } else {
                    view.try_clone()?
                };
                lines.extend(self.lines(&view, (tile[0], tile[1]), zoom)?);
            }
        }
        let lines = merge_lines(lines);
        let boxes = self.boxes(image, detail, &lines)?;
        let (lines, boxes) = split_sets(image, lines, boxes)?;
        let mut regions = group_lines(lines, boxes);
        fit_outlines(image, &mut regions)?;
        for (code, bbox) in isbns(&self.barcode, image)? {
            let (cx, cy) = ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0);
            let holds = |r: &&mut Region| {
                let [x1, y1, x2, y2] = r.bbox;
                r.isbn.is_none() && x1 <= cx && cx <= x2 && y1 <= cy && cy <= y2
            };
            match regions.iter_mut().find(holds) {
                Some(holder) => holder.isbn = Some(code),
                None => regions.push(Region {
                    isbn: Some(code),
                    ..Region::new(bbox, Vec::new())
                }),
            }
        }
        for region in &mut regions {
            region.look = colours(image, Some(region.bbox))?;
        }
        Ok(regions)
    }

    /// Lines with their OCR scores, in full-image coordinates.
    fn lines(
        &mut self,
        image: &Mat,
        (x0, y0): (usize, usize),
        zoom: f64,
    ) -> Result<Vec<(Line, f64)>> {
        let (mut lines, mut letters) = (Vec::new(), Vec::new());
        for reading in self.ocr.read(image)? {
            let text = reading.text.trim_matches(is_space);
            let quad = reading
                .quad
                .map(|[x, y]| [x / zoom + x0 as f64, y / zoom + y0 as f64]);
            if reading.score >= 0.5 && (1..=3).contains(&text.chars().count()) {
                letters.push((text.to_string(), quad));
            }
            if reading.score >= 0.6
                && text.chars().filter(|&c| c == '_' || is_alnum(c)).count() >= 2
            {
                lines.push((Line::from_quad(text, quad), reading.score));
            }
        }
        // fuller than a clipped reading
        lines.extend(join_letters(&letters).into_iter().map(|line| (line, 0.98)));
        Ok(lines)
    }

    /// Boxes round books. `detail` looks at several scales, as a spine that is
    /// lost in the whole photo can be plain in a tile, and a cover the reverse.
    fn boxes(&mut self, image: &Mat, detail: bool, lines: &[Line]) -> Result<Vec<Rect>> {
        let (h, w) = (image.rows() as usize, image.cols() as usize);
        let mut views = Vec::new();
        for tile in looks(h, w, detail) {
            let Some(view) = part(image, tile.map(|v| v as i64))? else {
                continue;
            };
            let [x, y] = [tile[0] as f64, tile[1] as f64];
            let mut found = self.detector.find(&view)?;
            for Find {
                bbox: [x1, y1, x2, y2],
                ..
            } in &mut found
            {
                (*x1, *y1, *x2, *y2) = (*x1 + x, *y1 + y, *x2 + x, *y2 + y);
            }
            views.push((tile.map(|v| v as f64), whole(found, tile, h, w)));
        }
        Ok(combine_boxes(&views, lines, self.detector.cuts))
    }

    /// Read one spine again, much enlarged, a slice at a time.
    pub fn zoom(&mut self, image: &Mat, bbox: Rect) -> Result<Vec<String>> {
        let [x1, y1, x2, y2] = bbox;
        let slack = 0.06 * (x2 - x1).min(y2 - y1); // outlines are tight; don't clip letters
        let grown = [x1 - slack, y1 - slack, x2 + slack, y2 + slack].map(|v| v as i64);
        let Some(spine) = part(image, grown)? else {
            return Ok(Vec::new());
        };
        let (h, w) = (spine.rows(), spine.cols());
        if h < 20 || w < 8 {
            return Ok(Vec::new());
        }
        let enlarge = (220.0 / f64::from(w)).clamp(2.0, 8.0);
        let slices: Vec<(f64, f64)> = if h > w {
            (0..18)
                .step_by(2)
                .map(|a| f64::from(a) / 20.0)
                .map(|a| (a, a + 0.16))
                .collect()
        } else {
            vec![(0.0, 1.0)]
        };
        let mut found = Vec::new();
        for (a, b) in slices {
            let start = (a * f64::from(h)) as i64;
            let end = ((b * f64::from(h)) as i64).max(start + 4);
            let Some(slice) = part(&spine, [0, start, i64::from(w), end])? else {
                continue;
            };
            let slice = scale(&slice, enlarge, imgproc::INTER_CUBIC)?;
            let (mut framed, mut clear) = (Mat::default(), Mat::default());
            copy_make_border(
                &slice,
                &mut framed,
                40,
                40,
                40,
                40,
                BORDER_REPLICATE,
                Scalar::default(),
            )?;
            normalize(
                &framed,
                &mut clear,
                0.0,
                255.0,
                NORM_MINMAX,
                -1,
                &no_array(),
            )?;
            let texts = self
                .ocr
                .read(&clear)?
                .into_iter()
                .map(|reading| reading.text);
            found.extend(texts.filter(|t| t.trim_matches(is_space).chars().count() >= 3));
        }
        Ok(found)
    }
}

/// Valid ISBNs on barcodes, and where they are.
fn isbns(decoder: &BarcodeDetector, image: &Mat) -> Result<Vec<(String, Rect)>> {
    let mut found: Vec<(String, Rect)> = Vec::new();
    // The decoder misses some very crisp barcodes, so try a softened copy too.
    for image in [image, &blur(image, 5, (0.0, 0.0))?] {
        let (mut codes, mut kinds, mut corners) = (Vector::new(), Vector::new(), Mat::default());
        if !decoder.detect_and_decode_with_type(image, &mut codes, &mut kinds, &mut corners)? {
            continue;
        }
        for (code, quad) in codes
            .iter()
            .zip(corners.data_typed::<Point2f>()?.as_chunks::<4>().0)
        {
            if valid_isbn(&code) && !found.iter().any(|(c, _)| *c == code) {
                let sides = quad.iter().map(|p| [p.x, p.y, p.x, p.y].map(f64::from));
                let round = |a: Rect, b: Rect| {
                    [
                        a[0].min(b[0]),
                        a[1].min(b[1]),
                        a[2].max(b[2]),
                        a[3].max(b[3]),
                    ]
                };
                found.extend(sides.reduce(round).map(|bbox| (code, bbox)));
            }
        }
    }
    Ok(found)
}

/// The parts of an image to look for books in.
fn looks(height: usize, width: usize, detail: bool) -> Vec<[usize; 4]> {
    let longest = width.max(height);
    let parts: &[usize] = match detail {
        false => &[1],
        // Tiles smaller than the detector's own size would only be blown up.
        true if longest >= 6 * BookDetector::SIZE => &[1, 2, 3, 4, 6],
        true => &[1, 2, 3, 4],
    };
    parts
        .iter()
        .flat_map(|&n| tiles(height, width, longest.div_ceil(n)))
        .collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use opencv::core::CV_8UC3;

    use super::*;

    fn sizes(height: usize, width: usize, detail: bool) -> Vec<usize> {
        let longest = |[x1, y1, x2, y2]: [usize; 4]| (x2 - x1).max(y2 - y1);
        looks(height, width, detail)
            .into_iter()
            .map(longest)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// An EAN-13 barcode with bars 3 pixels wide at the least, on white.
    fn barcode(code: &str) -> Mat {
        const LEFT: [&str; 10] = [
            "0001101", "0011001", "0010011", "0111101", "0100011", "0110001", "0101111", "0111011",
            "0110111", "0001011",
        ];
        // Which of the digits on the left are of the second kind says what the first digit is: 9.
        const SECOND: [bool; 6] = [false, true, true, false, true, false];
        let flip = |bars: &str| {
            bars.chars()
                .map(|c| if c == '0' { '1' } else { '0' })
                .collect::<String>()
        };
        let digits: Vec<usize> = code.bytes().map(|b| usize::from(b - b'0')).collect();
        let mut bars = "101".to_string();
        for (&digit, second) in digits[1..7].iter().zip(SECOND) {
            let (first, right) = (LEFT[digit].to_string(), flip(LEFT[digit]));
            bars += &if second {
                right.chars().rev().collect()
            } else {
                first
            };
        }
        bars += "01010";
        digits[7..]
            .iter()
            .for_each(|&digit| bars += &flip(LEFT[digit]));
        bars += "101";
        let white = Scalar::all(255.0);
        let mut image = Mat::new_rows_cols_with_default(260, 385, CV_8UC3, white).unwrap();
        for (i, _) in bars.match_indices('1') {
            let bar = opencv::core::Rect::new(50 + 3 * i as i32, 50, 3, 160);
            imgproc::rectangle(
                &mut image,
                bar,
                Scalar::all(0.0),
                imgproc::FILLED,
                imgproc::LINE_8,
                0,
            )
            .unwrap();
        }
        image
    }

    #[test]
    fn isbn_is_read_from_a_barcode() {
        let decoder = BarcodeDetector::default().unwrap();
        let found = isbns(&decoder, &barcode("9780261103344")).unwrap();
        assert_eq!(found.len(), 1);
        let (code, bbox) = &found[0];
        assert_eq!(code, "9780261103344");
        assert!(
            bbox.iter()
                .zip([50.0, 50.0, 335.0, 210.0])
                .all(|(a, b)| (a - b).abs() < 25.0),
            "{bbox:?}"
        );
        assert!(
            isbns(&decoder, &barcode("9950261103341"))
                .unwrap()
                .is_empty()
        ); // not a book
    }

    /// A drawn cover, read with the real models if they are here.
    #[test]
    fn drawn_cover_is_found_and_read() {
        let trained = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../book_detector.onnx");
        let home = std::env::var_os("HOME").unwrap_or_default();
        let models = Path::new(&home).join(".cache/bookspotter-build/ocr-models");
        if !trained.exists() || !models.exists() {
            eprintln!(
                "skipped: no models at {} and {}",
                trained.display(),
                models.display()
            );
            return;
        }
        let mut image =
            Mat::new_rows_cols_with_default(600, 500, CV_8UC3, Scalar::all(200.0)).unwrap();
        let cover = opencv::core::Rect::new(100, 80, 300, 440);
        let (navy, white) = (Scalar::new(90.0, 40.0, 20.0, 0.0), Scalar::all(255.0));
        imgproc::rectangle(&mut image, cover, navy, imgproc::FILLED, imgproc::LINE_8, 0).unwrap();
        for (text, y) in [("MIDDLEMARCH", 200), ("GEORGE ELIOT", 460)] {
            let (at, font) = (
                opencv::core::Point::new(125, y),
                imgproc::FONT_HERSHEY_DUPLEX,
            );
            imgproc::put_text(
                &mut image,
                text,
                at,
                font,
                1.1,
                white,
                2,
                imgproc::LINE_AA,
                false,
            )
            .unwrap();
        }
        let mut reader = Reader::with(BookDetector::new(&trained).unwrap(), &models).unwrap();
        let regions = reader.read(&image, true).unwrap();
        assert_eq!(regions.len(), 1, "{regions:?}");
        assert_eq!(
            regions[0].text().replace(' ', ""),
            "MIDDLEMARCH/GEORGEELIOT"
        );
        assert!(regions[0].look.is_some());
        let larger = reader.zoom(&image, regions[0].bbox).unwrap();
        assert!(larger.iter().any(|t| t.contains("ELIOT")), "{larger:?}");
    }

    #[test]
    fn finest_tiles_are_only_for_photos_with_the_detail() {
        assert_eq!(sizes(4032, 3024, true), [672, 1008, 1344, 2016, 4032]);
        assert_eq!(sizes(1200, 900, true), [300, 400, 600, 1200]);
        assert_eq!(sizes(4032, 3024, false), [4032]);
    }
}
