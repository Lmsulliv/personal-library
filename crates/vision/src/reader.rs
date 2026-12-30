//! Image -> regions with text and ISBNs.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use bookspotter_core::grouping::{
    Find, combine_boxes, group_lines, join_letters, merge_lines, part_lines, reread, tiles, whole,
};
use bookspotter_core::matching::{is_alnum, is_space, valid_isbn};
use bookspotter_core::{Line, Rect, Region, STRAIGHT};
use bookspotter_ocr::{Networks, Ocr, Reading};
use opencv::core::{
    BORDER_REPLICATE, Mat, NORM_MINMAX, Point2f, Scalar, Vector, copy_make_border, no_array,
    normalize,
};
use opencv::objdetect::BarcodeDetector;
use opencv::{imgproc, prelude::*};

use crate::abreast::part_abreast;
use crate::colour::of_book;
use crate::detector::BookDetector;
use crate::files::ocr_models;
use crate::lanes::each;
use crate::outlines::{fit_outlines, split_sets};
use crate::pixels::{blur, part, scale, straight};
use crate::slant::{View, best_views, distinct, in_place, leans};
use crate::spines::{self, Pose, on_end};

/// Reads text with the medium networks where detail is wanted, else with the small ones, which
/// keep up with video. Each is loaded when first needed: many scans need only one.
#[derive(Default)]
struct TextReader {
    /// The folder with the models; None for the usual one, to which missing ones are downloaded.
    models: Option<PathBuf>,
    small: Option<Arc<Ocr>>,
    medium: Option<Arc<Ocr>>,
}

impl TextReader {
    fn get(&mut self, detail: bool) -> Result<&Arc<Ocr>> {
        let (slot, networks) = if detail {
            (&mut self.medium, Networks::Medium)
        } else {
            (&mut self.small, Networks::Small)
        };
        if let Some(ocr) = slot {
            return Ok(ocr);
        }
        let ocr = match &self.models {
            Some(folder) => Ocr::new(folder, networks)?,
            None => Ocr::new(&ocr_models(networks)?, networks)?,
        };
        Ok(slot.insert(Arc::new(ocr)))
    }
}

/// Reads spines again that are hard to read. Apart from `Reader`, so that this can be done for one
/// photo while that reads the next.
#[derive(Clone)]
pub struct Closer(Arc<Ocr>);

impl Closer {
    /// Other readings of spines, for each of `spines::OTHER_LOOKS`: made larger, or with more
    /// contrast. Where one can't make out a title, another often can.
    pub fn read(&self, image: &Mat, regions: &[Region]) -> Result<Vec<Vec<Region>>> {
        let ocr = &self.0;
        let mut sheets = Vec::new();
        for (n, look) in spines::OTHER_LOOKS.into_iter().enumerate() {
            let made = spines::other_sheets(image, regions, look)?;
            sheets.extend(made.into_iter().map(|sheet| (n, sheet)));
        }
        let read = each(sheets.len(), |i| ocr.read(&sheets[i].1.image))?;
        let mut found = vec![vec![Vec::new(); spines::OTHER_LOOKS.len()]; regions.len()];
        for ((look, sheet), readings) in sheets.iter().zip(read) {
            let mut places: BTreeMap<usize, Vec<Reading>> = BTreeMap::new();
            for reading in readings {
                if let Some((place, quad)) = sheet.locate(reading.quad)?
                    && !on_end(reading.quad)
                {
                    let there = places.entry(sheet.region(place)).or_default();
                    there.push(Reading { quad, ..reading });
                }
            }
            for (region, readings) in places {
                found[region][*look] = sound(readings);
            }
        }
        let regions = regions.iter().zip(found).map(|(region, looks)| {
            let [x1, y1, x2, y2] = region.straight();
            let stands = y2 - y1 > x2 - x1;
            // Words across a standing spine can't be read when it is laid level.
            let across = region.lines.iter().filter(|l| stands && !l.vertical());
            let across: Vec<Line> = across.cloned().collect();
            let looks = looks.into_iter().filter(|lines| !lines.is_empty());
            let looks = looks.map(|lines| {
                let lines = lines.into_iter().map(|(line, _)| line);
                Region {
                    lines: lines.chain(across.iter().cloned()).collect(),
                    ..region.clone()
                }
            });
            looks.collect()
        });
        Ok(regions.collect())
    }
}

pub struct Reader {
    detector: BookDetector,
    text: TextReader,
    barcode: BarcodeDetector,
}

impl Reader {
    /// `detector` is the tuned book detector; the general one is used if it is missing.
    pub fn new(detector: &Path) -> Result<Reader> {
        Reader::with(BookDetector::new(detector)?, None)
    }

    /// `models` is the folder with the models that read text, if not the usual one.
    pub fn with(detector: BookDetector, models: Option<PathBuf>) -> Result<Reader> {
        Ok(Reader {
            detector,
            text: TextReader {
                models,
                ..TextReader::default()
            },
            barcode: BarcodeDetector::default()?,
        })
    }

    /// `detail` reads more closely, in enlarged tiles too: slower, but finds small spines.
    pub fn read(&mut self, image: &Mat, detail: bool) -> Result<Vec<Region>> {
        let (h, w) = (image.rows() as usize, image.cols() as usize);
        let careful = detail; // a small photo has no use for tiles, but does for the better networks
        let longest = w.max(h);
        let detail = detail && longest >= 1000;
        let size = (longest / 3).max(600);
        let zoom = (1300.0 / size as f64).clamp(1.0, 2.0);
        let tiles = if detail { tiles(h, w, size) } else { vec![] };
        let ocr = self.text.get(careful)?;
        // First the whole image, then each tile.
        let read = each(1 + tiles.len(), |i| {
            let Some(tile) = i.checked_sub(1).map(|i| tiles[i]) else {
                return lines(ocr, image, (0, 0), 1.0);
            };
            let Some(view) = part(image, tile.map(|v| v as i64))? else {
                return Ok(vec![]);
            };
            // A copy, so that filters don't look beyond the tile.
            let view = if zoom > 1.0 {
                scale(&view, zoom, imgproc::INTER_CUBIC)?
            } else {
                view.try_clone()?
            };
            lines(ocr, &view, (tile[0], tile[1]), zoom)
        })?;
        let lines = read.concat();
        let scored = lines.clone();
        let lines = merge_lines(lines);
        let boxes = self.boxes(image, detail, &lines)?;
        let (lines, boxes) = split_sets(image, part_lines(lines, &boxes), boxes)?;
        let mut regions = self.books(image, careful, lines, boxes)?;
        if detail {
            self.read_spines(image, &mut regions, &scored)?;
            // Books that shared an outline are read again, now each by itself.
            let (whole, mut parted) = part_abreast(image, regions)?;
            self.read_spines(image, &mut parted, &scored)?;
            regions = whole;
            regions.extend(parted);
        }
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
            region.look = of_book(image, region)?;
        }
        Ok(regions)
    }

    /// Put lines and boxes together to books. `careful` also straightens what leans.
    fn books(
        &mut self,
        image: &Mat,
        careful: bool,
        lines: Vec<Line>,
        boxes: Vec<Rect>,
    ) -> Result<Vec<Region>> {
        let leans = if careful { leans(&lines) } else { vec![] };
        if leans.is_empty() {
            let mut regions = group_lines(lines, boxes);
            fit_outlines(image, &mut regions)?;
            return Ok(regions);
        }
        let mut views = vec![View::plain(image.clone(), boxes)];
        for lean in leans {
            if let Some(mut view) = View::straighten(image, &lines, lean)? {
                view.boxes = self.leaning_boxes(image, &view, &lines)?;
                views.push(view);
            }
        }
        let best = best_views(&lines, &views);
        let mut found = Vec::new();
        for (v, view) in views.iter_mut().enumerate() {
            let own = lines.iter().zip(&best).filter(|(_, best)| **best == v);
            let own: Vec<(Line, Line)> = own.map(|(l, _)| (l.clone(), view.enter(l))).collect();
            let here = own.iter().map(|(_, here)| here.clone()).collect();
            let mut regions = group_lines(here, std::mem::take(&mut view.boxes));
            in_place(view, &mut regions);
            fit_outlines(&view.image, &mut regions)?;
            regions.iter_mut().for_each(|r| view.leave(r, &own, image));
            found.push(regions);
        }
        distinct(found)
    }

    /// Boxes round books on a straightened picture. Only parts with lettering that leans that way
    /// are looked at, at the same scales as the photo.
    fn leaning_boxes(&mut self, photo: &Mat, view: &View, lines: &[Line]) -> Result<Vec<Rect>> {
        let (h, w) = (view.image.rows() as usize, view.image.cols() as usize);
        let own: Vec<Line> = lines
            .iter()
            .map(|l| view.enter(l))
            .filter(|l| l.tilt().abs() < STRAIGHT)
            .collect();
        let mut parts = vec![[0, 0, w, h]];
        for size in sizes(photo.rows() as usize, photo.cols() as usize, true) {
            if size < w.max(h) {
                parts.extend(tiles(h, w, size));
            }
        }
        parts.retain(|tile| {
            let [x1, y1, x2, y2] = tile.map(|v| v as f64);
            own.iter().any(|l| {
                let (x, y) = l.centre();
                x1 < x && x < x2 && y1 < y && y < y2
            })
        });
        self.look(&view.image, &parts, &own)
    }

    /// Read each spine by itself too, for lines that were missed or cut short. `scored` has the
    /// lines read so far, with their scores.
    fn read_spines(
        &mut self,
        image: &Mat,
        regions: &mut [Region],
        scored: &[(Line, f64)],
    ) -> Result<()> {
        let mut found: Vec<Vec<(Line, f64)>> = vec![Vec::new(); regions.len()];
        let mut spare = found.clone();
        let mut marks: Vec<Vec<String>> = vec![Vec::new(); regions.len()];
        let ocr = self.text.get(true)?;
        let sheets = spines::sheets(image, regions)?;
        let read = each(sheets.len(), |i| ocr.read(&sheets[i].image))?;
        for (sheet, readings) in sheets.iter().zip(read) {
            // By place, so that letters of different books aren't joined to words.
            // Text that stands on end on an enlarged spine is read better from the one laid level,
            // and only helps out where that has nothing.
            let mut places: BTreeMap<(usize, bool), Vec<Reading>> = BTreeMap::new();
            for reading in readings {
                if let Some((place, quad)) = sheet.locate(reading.quad)? {
                    let pose = sheet.pose(place);
                    let across = on_end(reading.quad);
                    if across && pose == Pose::Laid {
                        continue; // as likely as not upside down
                    }
                    let astray = across && pose == Pose::Enlarged;
                    let there = places.entry((place, astray)).or_default();
                    there.push(Reading { quad, ..reading });
                }
            }
            for ((place, astray), readings) in places {
                let region = sheet.region(place);
                marks[region].extend(readings.iter().filter_map(mark));
                let lines = if astray { &mut spare } else { &mut found };
                lines[region].extend(sound(readings));
            }
        }
        for (region, marks) in regions.iter_mut().zip(marks) {
            region.marks = marks;
        }
        for ((region, again), spare) in regions.iter_mut().zip(found).zip(spare) {
            if again.is_empty() && spare.is_empty() {
                continue;
            }
            let score = |line: &Line| scored.iter().find(|(l, _)| l == line).map_or(1.0, |s| s.1);
            let before = std::mem::take(&mut region.lines);
            let before = before.into_iter().map(|l| {
                let score = score(&l);
                (l, score)
            });
            region.lines = reread(before.collect(), again, spare);
        }
        Ok(())
    }

    /// What reads spines that are hard to read.
    pub fn closer(&mut self) -> Result<Closer> {
        Ok(Closer(self.text.get(true)?.clone()))
    }

    /// Boxes round books. `detail` looks at several scales, as a spine that is
    /// lost in the whole photo can be plain in a tile, and a cover the reverse.
    fn boxes(&mut self, image: &Mat, detail: bool, lines: &[Line]) -> Result<Vec<Rect>> {
        let (h, w) = (image.rows() as usize, image.cols() as usize);
        self.look(image, &looks(h, w, detail), lines)
    }

    /// Boxes round the books in some parts of an image.
    fn look(&mut self, image: &Mat, tiles: &[[usize; 4]], lines: &[Line]) -> Result<Vec<Rect>> {
        let (h, w) = (image.rows() as usize, image.cols() as usize);
        let detector = &self.detector;
        let views = each(tiles.len(), |i| {
            let tile = tiles[i];
            let Some(view) = part(image, tile.map(|v| v as i64))? else {
                return Ok(None);
            };
            let [x, y] = [tile[0] as f64, tile[1] as f64];
            let mut found = detector.find(&view)?;
            for Find {
                bbox: [x1, y1, x2, y2],
                ..
            } in &mut found
            {
                (*x1, *y1, *x2, *y2) = (*x1 + x, *y1 + y, *x2 + x, *y2 + y);
            }
            Ok(Some((tile.map(|v| v as f64), whole(found, tile, h, w))))
        })?;
        let views: Vec<_> = views.into_iter().flatten().collect();
        Ok(combine_boxes(&views, lines, self.detector.cuts))
    }

    /// Read one spine again, much enlarged, in slices that overlap. The box is as it would be if
    /// the book were turned straight, by `lean`. `detail` is as for `read`.
    pub fn zoom(
        &mut self,
        image: &Mat,
        bbox: Rect,
        lean: f64,
        detail: bool,
    ) -> Result<Vec<String>> {
        let [x1, y1, x2, y2] = bbox;
        let slack = 0.06 * (x2 - x1).min(y2 - y1); // outlines are tight; don't clip letters
        let grown = [x1 - slack, y1 - slack, x2 + slack, y2 + slack];
        let Some(spine) = straight(image, grown, lean)? else {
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
        let mut pictures = Vec::with_capacity(slices.len());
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
            pictures.push(clear);
        }
        if pictures.is_empty() {
            return Ok(Vec::new());
        }
        let readings = self.text.get(detail)?.read(&spines::grid(&pictures)?)?;
        let texts = readings.into_iter().map(|reading| reading.text);
        Ok(texts
            .filter(|t| t.trim_matches(is_space).chars().count() >= 3)
            .collect())
    }
}

/// The lines in a part of an image that begins at `x0`, `y0` and is enlarged by `zoom`, with their
/// OCR scores, in full-image coordinates.
fn lines(ocr: &Ocr, image: &Mat, (x0, y0): (usize, usize), zoom: f64) -> Result<Vec<(Line, f64)>> {
    let readings = ocr.read(image)?.into_iter().map(|reading| {
        let place = |[x, y]: [f64; 2]| [x / zoom + x0 as f64, y / zoom + y0 as f64];
        Reading {
            quad: reading.quad.map(place),
            ..reading
        }
    });
    Ok(sound(readings))
}

/// A digit or Roman numeral by itself, which `sound` leaves out. Not 1 or I, as any upright stroke
/// or the edge of a picture is read as that.
fn mark(reading: &Reading) -> Option<String> {
    let text = reading.text.trim_matches(|c: char| !is_alnum(c));
    let numeral = matches!(
        text,
        "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "V" | "X"
    );
    (numeral && reading.score >= 0.9).then(|| text.into())
}

/// The readings that are sure enough, as lines with their scores.
fn sound(readings: impl IntoIterator<Item = Reading>) -> Vec<(Line, f64)> {
    let (mut lines, mut letters) = (Vec::new(), Vec::new());
    for Reading { text, score, quad } in readings {
        let text = text.trim_matches(is_space);
        if score >= 0.5 && (1..=3).contains(&text.chars().count()) {
            letters.push((text.to_string(), quad));
        }
        if score >= 0.6 && text.chars().filter(|&c| c == '_' || is_alnum(c)).count() >= 2 {
            lines.push((Line::from_quad(text, quad), score));
        }
    }
    // fuller than a clipped reading
    lines.extend(join_letters(&letters).into_iter().map(|line| (line, 0.98)));
    lines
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
    let parts = sizes(height, width, detail).into_iter();
    parts.flat_map(|size| tiles(height, width, size)).collect()
}

/// How large the parts of an image are in which to look for books.
fn sizes(height: usize, width: usize, detail: bool) -> Vec<usize> {
    let longest = width.max(height);
    let parts: &[usize] = match detail {
        false => &[1],
        // Tiles smaller than the detector's own size would only be blown up.
        true if longest >= 6 * BookDetector::SIZE => &[1, 2, 3, 4, 6],
        true => &[1, 2, 3, 4],
    };
    parts.iter().map(|&n| longest.div_ceil(n)).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    use bookspotter_ocr::TURN;
    use opencv::core::CV_8UC3;

    use super::*;

    fn seen_sizes(height: usize, width: usize, detail: bool) -> Vec<usize> {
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
        let Some((trained, models)) = models() else {
            return;
        };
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
        let mut reader = Reader::with(BookDetector::new(&trained).unwrap(), Some(models)).unwrap();
        let regions = reader.read(&image, true).unwrap();
        assert_eq!(regions.len(), 1, "{regions:?}");
        assert_eq!(
            regions[0].text().replace(' ', ""),
            "MIDDLEMARCH/GEORGEELIOT"
        );
        assert!(regions[0].look.is_some());
        let larger = reader.zoom(&image, regions[0].bbox, 0.0, true).unwrap();
        assert!(larger.iter().any(|t| t.contains("ELIOT")), "{larger:?}");
        // Video without detail never needs the slower networks, nor a photo the quick ones.
        assert!(reader.text.medium.is_some() && reader.text.small.is_none());
        let mut reader =
            Reader::with(BookDetector::new(&trained).unwrap(), reader.text.models).unwrap();
        assert!(!reader.read(&image, false).unwrap().is_empty());
        reader.zoom(&image, regions[0].bbox, 0.0, false).unwrap();
        assert!(reader.text.medium.is_none() && reader.text.small.is_some());
    }

    fn models() -> Option<(PathBuf, PathBuf)> {
        let trained = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../book_detector.onnx");
        let models = crate::files::ocr_folder();
        let there = |networks: Networks| {
            [networks.detect(), TURN, networks.recognise()]
                .iter()
                .all(|file| models.join(file).exists())
        };
        if trained.exists() && there(Networks::Small) && there(Networks::Medium) {
            return Some((trained, models));
        }
        eprintln!(
            "skipped: no models at {} and {}",
            trained.display(),
            models.display()
        );
        None
    }

    /// A title down a drawn spine that nothing has read yet, with the real models if they are here.
    #[test]
    fn spine_is_read_by_itself() {
        let Some((trained, models)) = models() else {
            return;
        };
        let mut level =
            Mat::new_rows_cols_with_default(40, 400, CV_8UC3, Scalar::new(90.0, 40.0, 20.0, 0.0))
                .unwrap();
        imgproc::put_text(
            &mut level,
            "MIDDLEMARCH",
            opencv::core::Point::new(60, 30),
            imgproc::FONT_HERSHEY_DUPLEX,
            1.0,
            Scalar::all(255.0),
            2,
            imgproc::LINE_AA,
            false,
        )
        .unwrap();
        let mut spine = Mat::default();
        opencv::core::rotate(&level, &mut spine, opencv::core::ROTATE_90_CLOCKWISE).unwrap();
        let mut image =
            Mat::new_rows_cols_with_default(600, 500, CV_8UC3, Scalar::all(200.0)).unwrap();
        let at = opencv::core::Rect::new(200, 100, 40, 400);
        spine
            .copy_to(&mut Mat::roi_mut(&mut image, at).unwrap())
            .unwrap();
        let mut reader = Reader::with(BookDetector::new(&trained).unwrap(), Some(models)).unwrap();
        let bbox = [200.0, 100.0, 240.0, 500.0];
        // A clipped reading gives way to the full one, and a book elsewhere is left alone.
        let clipped = Line::from_box("MIDDL", 202.0, 160.0, 36.0, 100.0);
        let clipped = Line {
            direction: (0.0, 1.0),
            size: 36.0,
            ..clipped
        };
        let other = Line::from_box("OTHER", 20.0, 20.0, 60.0, 20.0);
        let mut regions = [
            Region::new(bbox, vec![clipped.clone()]),
            Region::new([10.0, 10.0, 100.0, 90.0], vec![other.clone()]),
        ];
        reader
            .read_spines(&image, &mut regions, &[(clipped, 0.9)])
            .unwrap();
        assert_eq!(regions[0].text(), "MIDDLEMARCH");
        let line = &regions[0].lines[0];
        assert!(line.vertical() && line.direction.1 > 0.9, "{line:?}");
        let [x1, y1, x2, y2] = line.bbox;
        assert!(
            x1 > 190.0 && x2 < 250.0 && y1 > 140.0 && y2 < 420.0,
            "{line:?}"
        );
        assert_eq!(regions[1].lines, [other]);
        // The other looks find the title too, and keep what stands across the spine.
        let across = Line::from_box("ELIOT", 205.0, 480.0, 30.0, 10.0);
        regions[0].lines = vec![across.clone()];
        let looks = reader.closer().unwrap();
        let looks = looks.read(&image, &regions[..1]).unwrap();
        assert_eq!(looks[0].len(), spines::OTHER_LOOKS.len());
        for look in &looks[0] {
            assert_eq!(look.text(), "MIDDLEMARCH / ELIOT");
            assert_eq!((look.id, &look.lines[1]), (regions[0].id, &across));
        }
    }

    /// A title down a drawn spine and its author across, with the real models if they are here.
    #[test]
    fn spine_is_read_both_ways() {
        let Some((trained, models)) = models() else {
            return;
        };
        let navy = Scalar::new(90.0, 40.0, 20.0, 0.0);
        let write = |on: &mut Mat, text: &str, x: i32, y: i32, size: f64, thick: i32| {
            let (at, font) = (opencv::core::Point::new(x, y), imgproc::FONT_HERSHEY_DUPLEX);
            let (white, smooth) = (Scalar::all(255.0), imgproc::LINE_AA);
            imgproc::put_text(on, text, at, font, size, white, thick, smooth, false).unwrap();
        };
        let mut level = Mat::new_rows_cols_with_default(64, 440, CV_8UC3, navy).unwrap();
        write(&mut level, "MIDDLEMARCH", 120, 43, 1.1, 2);
        let mut spine = Mat::default();
        opencv::core::rotate(&level, &mut spine, opencv::core::ROTATE_90_CLOCKWISE).unwrap();
        write(&mut spine, "ELIOT", 7, 50, 0.5, 1);
        let mut image =
            Mat::new_rows_cols_with_default(600, 500, CV_8UC3, Scalar::all(200.0)).unwrap();
        let at = opencv::core::Rect::new(200, 80, 64, 440);
        spine
            .copy_to(&mut Mat::roi_mut(&mut image, at).unwrap())
            .unwrap();
        let mut reader = Reader::with(BookDetector::new(&trained).unwrap(), Some(models)).unwrap();
        let mut regions = [Region::new([200.0, 80.0, 264.0, 520.0], vec![])];
        reader.read_spines(&image, &mut regions, &[]).unwrap();
        let lines = &regions[0].lines;
        assert_eq!(regions[0].text(), "ELIOT / MIDDLEMARCH", "{lines:?}");
        assert!(!lines[0].vertical() && lines[0].direction.0 > 0.9);
        assert!(lines[1].vertical() && lines[1].direction.1 > 0.9);
    }

    /// A drawn row of spines, with the real models if they are here.
    #[test]
    fn leaning_books_are_read_one_by_one() {
        let Some((trained, models)) = models() else {
            return;
        };
        const TITLES: [&str; 5] = [
            "MIDDLEMARCH",
            "PERSUASION",
            "KIDNAPPED",
            "GERMINAL",
            "ULYSSES",
        ];
        let mut level =
            Mat::new_rows_cols_with_default(1000, 1000, CV_8UC3, Scalar::all(60.0)).unwrap();
        for (i, title) in TITLES.iter().enumerate() {
            let y = 350 + 60 * i as i32;
            let shade = 40.0 * i as f64;
            let colour = Scalar::new(150.0 - 0.6 * shade, 60.0, 30.0 + 0.8 * shade, 0.0);
            let spine = opencv::core::Rect::new(250, y, 500, 56);
            imgproc::rectangle(
                &mut level,
                spine,
                colour,
                imgproc::FILLED,
                imgproc::LINE_8,
                0,
            )
            .unwrap();
            let at = opencv::core::Point::new(330, y + 40);
            let (font, white) = (imgproc::FONT_HERSHEY_DUPLEX, Scalar::all(255.0));
            let smooth = imgproc::LINE_AA;
            imgproc::put_text(&mut level, title, at, font, 1.2, white, 2, smooth, false).unwrap();
        }
        // Upright, but for 17 degrees.
        let centre = opencv::core::Point2f::new(500.0, 500.0);
        let turn = imgproc::get_rotation_matrix_2d(centre, -73.0, 1.0).unwrap();
        let mut image = Mat::default();
        imgproc::warp_affine(
            &level,
            &mut image,
            &turn,
            level.size().unwrap(),
            imgproc::INTER_CUBIC,
            opencv::core::BORDER_CONSTANT,
            Scalar::all(60.0),
        )
        .unwrap();
        let mut reader = Reader::with(BookDetector::new(&trained).unwrap(), Some(models)).unwrap();
        let regions = reader.read(&image, true).unwrap();
        let read: Vec<&Region> = regions.iter().filter(|r| !r.lines.is_empty()).collect();
        for title in TITLES {
            let own: Vec<_> = read.iter().filter(|r| r.text().contains(title)).collect();
            assert_eq!(own.len(), 1, "{title}: {regions:#?}");
            assert_eq!(own[0].text(), title);
            assert!((own[0].lean.abs() - 0.297).abs() < 0.05, "{:?}", own[0]);
            let [x1, _, x2, _] = own[0].straight();
            assert!((40.0..80.0).contains(&(x2 - x1)), "{:?}", own[0]);
        }
    }

    #[test]
    fn finest_tiles_are_only_for_photos_with_the_detail() {
        assert_eq!(seen_sizes(4032, 3024, true), [672, 1008, 1344, 2016, 4032]);
        assert_eq!(seen_sizes(1200, 900, true), [300, 400, 600, 1200]);
        assert_eq!(seen_sizes(4032, 3024, false), [4032]);
    }
}
