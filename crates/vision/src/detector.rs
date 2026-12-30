//! `BookDetector`: YOLOX finds the books.

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use bookspotter_core::Rect;
use bookspotter_core::grouping::{Cuts, Find, GENERAL_CUTS, TRAINED_CUTS};
use bookspotter_ocr::Network;
use opencv::core::{Size, Vec3b};
use opencv::{imgproc, prelude::*};

use crate::files::general_detector;
use crate::pixels::{Image, resize};

const BOOK_CLASS: usize = 73; // "book" in COCO
/// Weak finds are kept: combine_boxes() decides, once every view is in.
const MIN_SCORE: f32 = 0.05;
/// Two finds that share more than this are one book.
const SAME: f32 = 0.6;

/// YOLOX-s tuned on marked shelves or, without that file, its general COCO
/// weights. Only the "book" class is used.
pub struct BookDetector {
    pub cuts: Cuts,
    network: Network,
}

impl BookDetector {
    pub const SIZE: usize = 640;

    /// The tuned detector if `trained` exists, else the general one (downloaded once).
    pub fn new(trained: &Path) -> Result<BookDetector> {
        let (path, cuts) = choose(trained, general_detector)?;
        let network = Network::new(&path)?;
        Ok(BookDetector { cuts, network })
    }

    pub fn find(&mut self, image: &impl Image) -> Result<Vec<Find>> {
        let size = Self::SIZE;
        let (w, h) = (f64::from(image.cols()), f64::from(image.rows()));
        let r = size as f64 / w.max(h);
        let [nw, nh] = [w, h].map(|side| (side * r).round_ties_even().max(1.0) as usize);
        let method = if r < 1.0 {
            imgproc::INTER_AREA
        } else {
            imgproc::INTER_LINEAR
        };
        let small = resize(image, Size::new(nw as i32, nh as i32), method)?;
        // The image goes at the top left, on grey; one plane per colour.
        let mut input = vec![114.0_f32; 3 * size * size];
        for (y, row) in small.data_typed::<Vec3b>()?.chunks_exact(nw).enumerate() {
            for (plane, values) in input.chunks_exact_mut(size * size).enumerate() {
                for (value, pixel) in values[y * size..].iter_mut().zip(row) {
                    *value = f32::from(pixel[plane]);
                }
            }
        }
        self.network
            .run([1, 3, size, size], &input, |shape, values| {
                let columns = usize::try_from(shape[shape.len() - 1])?;
                ensure!(
                    columns > 5 + BOOK_CLASS,
                    "the book detector has no class for books"
                );
                let (mut boxes, mut scores) = (Vec::new(), Vec::new());
                for (row, (x, y, stride)) in values.chunks_exact(columns).zip(grid()) {
                    let score = row[4] * row[5 + BOOK_CLASS];
                    if score < MIN_SCORE {
                        continue;
                    }
                    let centre = [(row[0], x), (row[1], y)]
                        .map(|(v, at)| (f64::from(v) + at as f64) * stride as f64 / r);
                    let [wide, tall] =
                        [row[2], row[3]].map(|v| f64::from(v.exp()) * stride as f64 / r);
                    boxes.push([centre[0] - wide / 2.0, centre[1] - tall / 2.0, wide, tall]);
                    scores.push(score);
                }
                let kept = suppress(&boxes, &scores).into_iter();
                Ok(kept
                    .map(|i| {
                        let [x, y, wide, tall] = boxes[i];
                        let bbox = [
                            x.clamp(0.0, w),
                            y.clamp(0.0, h),
                            (x + wide).clamp(0.0, w),
                            (y + tall).clamp(0.0, h),
                        ];
                        Find {
                            bbox,
                            score: f64::from(scores[i]),
                        }
                    })
                    .collect())
            })
    }
}

/// The model to load, and the least scores that suit it.
fn choose(trained: &Path, general: impl FnOnce() -> Result<PathBuf>) -> Result<(PathBuf, Cuts)> {
    if trained.exists() {
        Ok((trained.into(), TRAINED_CUTS))
    } else {
        Ok((general()?, GENERAL_CUTS))
    }
}

/// Where each row of the model's answer looks: column, row and size of a square of the image.
fn grid() -> impl Iterator<Item = (usize, usize, usize)> {
    [8, 16, 32].into_iter().flat_map(|stride| {
        let n = BookDetector::SIZE / stride;
        (0..n * n).map(move |i| (i % n, i / n, stride))
    })
}

/// `cv2.dnn.NMSBoxes`: the surest find of each book. Boxes are left, top, width, height.
fn suppress(boxes: &[Rect], scores: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..boxes.len())
        .filter(|&i| scores[i] > MIN_SCORE)
        .collect();
    order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
    let mut kept: Vec<usize> = Vec::new();
    for i in order {
        if kept.iter().all(|&k| overlap(boxes[i], boxes[k]) <= SAME) {
            kept.push(i);
        }
    }
    kept
}

/// Common area as a share of the area of both together.
fn overlap(a: Rect, b: Rect) -> f32 {
    let areas = a[2] * a[3] + b[2] * b[3];
    if areas <= f64::EPSILON {
        return 1.0;
    }
    let [w, h] = [0, 1].map(|i| {
        let (first, last) = if a[i] < b[i] { (a, b) } else { (b, a) };
        (first[i + 2] - (last[i] - first[i]))
            .min(last[i + 2])
            .max(0.0)
    });
    let common = w * h;
    1.0 - (1.0 - common / (areas - common)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trained_detector_is_used_if_it_is_there() {
        let trained = Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"); // any file
        let chosen = choose(&trained, || panic!("the general one isn't needed")).unwrap();
        assert_eq!(chosen, (trained, TRAINED_CUTS));
    }

    #[test]
    fn general_detector_is_the_fallback() {
        let chosen = choose(Path::new("missing.onnx"), || Ok("general.onnx".into())).unwrap();
        assert_eq!(chosen, ("general.onnx".into(), GENERAL_CUTS));
    }

    #[test]
    fn repeat_finds_are_dropped() {
        let boxes = [
            [0.0, 0.0, 10.0, 40.0],
            [1.0, 0.0, 10.0, 40.0],
            [8.0, 0.0, 10.0, 40.0],
            [50.0, 0.0, 9.0, 9.0],
        ];
        assert_eq!(suppress(&boxes, &[0.5, 0.9, 0.5, 0.05]), [1, 2]); // the least score isn't enough
        assert_eq!(suppress(&boxes, &[0.5, 0.5, 0.5, 0.6]), [3, 0, 2]); // the first of equals wins
    }
}
