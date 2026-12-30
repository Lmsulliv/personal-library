//! Cutting out lines of text, turning them the right way up, and reading them.

use anyhow::{Context, Result};
use opencv::core::{
    BORDER_REPLICATE, Mat, Point2f, ROTATE_90_COUNTERCLOCKWISE, ROTATE_180, Scalar, Size, Vector,
    rotate,
};
use opencv::imgproc::{INTER_CUBIC, get_perspective_transform_def, resize_def, warp_perspective};
use opencv::prelude::*;

use crate::detect::length;
use crate::{Network, Quad, planes, sort::argsort};

const BATCH: usize = 6;
const HEIGHT: usize = 48;

/// Cut a box out of an image and straighten it. Upright strips are turned on their side.
pub fn crop(image: &Mat, corners: &Quad) -> Result<Mat> {
    let [a, b, c, d] = *corners;
    let width = length(a, b).max(length(c, d)) as i32;
    let height = length(a, d).max(length(b, c)) as i32;
    let (w, h) = (width as f32, height as f32);
    let points = |p: Quad| {
        p.into_iter()
            .map(|[x, y]| Point2f::new(x, y))
            .collect::<Vector<Point2f>>()
    };
    let change = get_perspective_transform_def(
        &points(*corners),
        &points([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]),
    )?;
    let mut out = Mat::default();
    warp_perspective(
        image,
        &mut out,
        &change,
        Size::new(width, height),
        INTER_CUBIC,
        BORDER_REPLICATE,
        Scalar::default(),
    )?;
    if height as f64 / width as f64 >= 1.5 {
        return turned(&out, ROTATE_90_COUNTERCLOCKWISE);
    }
    Ok(out)
}

fn turned(image: &Mat, how: i32) -> Result<Mat> {
    let mut out = Mat::default();
    rotate(image, &mut out, how)?;
    Ok(out)
}

/// Width over height.
fn aspect(image: &Mat) -> f64 {
    image.cols() as f64 / image.rows() as f64
}

/// The images in batches of similar width.
fn batches(images: &[Mat]) -> Vec<Vec<usize>> {
    argsort(&images.iter().map(aspect).collect::<Vec<_>>())
        .chunks(BATCH)
        .map(<[usize]>::to_vec)
        .collect()
}

/// Some images as one input: made as high as the network wants, and padded on the right to `width`.
fn stack<'a>(images: impl ExactSizeIterator<Item = &'a Mat>, width: usize) -> Result<Vec<f32>> {
    let table = std::array::from_fn(|v| (v as f32 / 255.0 - 0.5) / 0.5);
    let each = 3 * HEIGHT * width;
    let mut out = vec![0f32; images.len() * each];
    for (image, out) in images.zip(out.chunks_mut(each)) {
        let wide = (HEIGHT as f64 * aspect(image)).ceil().min(width as f64) as i32;
        let mut resized = Mat::default();
        resize_def(image, &mut resized, Size::new(wide, HEIGHT as i32))?;
        planes(&resized, &table, width, out)?;
    }
    Ok(out)
}

/// Finds lines that are upside down.
pub struct Turner {
    network: Network,
}

impl Turner {
    const WIDTH: usize = 192;
    const SURE: f32 = 0.9;

    pub fn new(network: Network) -> Turner {
        Turner { network }
    }

    pub fn turn(&self, images: &mut [Mat]) -> Result<()> {
        for batch in batches(images) {
            let input = stack(batch.iter().map(|&i| &images[i]), Self::WIDTH)?;
            let shape = [batch.len(), 3, HEIGHT, Self::WIDTH];
            let over = self.network.run(shape, &input, |_, scores| {
                let scores = scores.as_chunks::<2>().0.iter();
                Ok(scores
                    .map(|s| s[1] > s[0] && s[1] > Self::SURE)
                    .collect::<Vec<_>>())
            })?;
            for (&i, over) in batch.iter().zip(over) {
                if over {
                    images[i] = turned(&images[i], ROTATE_180)?;
                }
            }
        }
        Ok(())
    }
}

pub struct Recogniser {
    network: Network,
    /// What each output of the network stands for. The first is a gap between letters.
    letters: Vec<String>,
}

impl Recogniser {
    /// Narrower batches are padded to this width.
    const WIDTH: usize = 320;
    /// On a graphics card, wider ones are padded to a multiple of this, as it takes long over each
    /// shape that is new to it. Larger steps change more of what is read.
    const STEP: usize = 64;
    /// The card gets ready for the widths up to this, which nine in ten batches have.
    const OFTEN: usize = 448;

    pub fn new(network: Network) -> Result<Recogniser> {
        let list = network
            .note("character")?
            .context("the reading model lists no letters")?;
        let letters = ["blank"]
            .into_iter()
            .chain(list.lines())
            .chain([" "])
            .map(String::from)
            .collect();
        Ok(Recogniser { network, letters })
    }

    /// The text in each image, and how sure it is.
    pub fn read(&self, images: &[Mat]) -> Result<Vec<(String, f64)>> {
        let mut texts = vec![(String::new(), 0.0); images.len()];
        for batch in batches(images) {
            let widest = batch
                .iter()
                .map(|&i| aspect(&images[i]))
                .fold(Self::WIDTH as f64 / HEIGHT as f64, f64::max);
            let width = (HEIGHT as f64 * widest) as usize;
            let on_card = self.network.on_card();
            let width = if on_card {
                width.next_multiple_of(Self::STEP)
            } else {
                width
            };
            let mut input = stack(batch.iter().map(|&i| &images[i]), width)?;
            let letters = &self.letters;
            let take = |shape: &[i64], scores: &[f32]| {
                let (steps, kinds) = (shape[1] as usize, shape[2] as usize);
                scores
                    .chunks_exact(steps * kinds)
                    .take(batch.len())
                    .map(|scores| decode(scores.chunks_exact(kinds), letters))
                    .collect::<Result<Vec<_>>>()
            };
            let read = if on_card && width <= Self::OFTEN {
                input.resize(BATCH * 3 * HEIGHT * width, 0.0); // blank lines make up the number
                let shape = [BATCH, 3, HEIGHT, width];
                self.network.run_often(shape, &input, take)?
            } else {
                let shape = [batch.len(), 3, HEIGHT, width];
                self.network.run(shape, &input, take)?
            };
            for (&i, text) in batch.iter().zip(read) {
                texts[i] = text;
            }
        }
        Ok(texts)
    }
}

/// CTC decoding: the best letter of each step, less repeats and gaps.
fn decode<'a>(steps: impl Iterator<Item = &'a [f32]>, letters: &[String]) -> Result<(String, f64)> {
    let (mut text, mut scores, mut last) = (String::new(), vec![], usize::MAX);
    for step in steps {
        let (best, score) = largest(step);
        if best != last && best != 0 {
            text += letters
                .get(best)
                .context("the reading model lists too few letters")?;
            scores.push(format!("{score:.5}").parse::<f64>()?);
        }
        last = best;
    }
    let mean = sum(&scores) / scores.len().max(1) as f64;
    Ok((text, (mean * 1e5).round_ties_even() / 1e5))
}

/// Add up in numpy's order, as the last bit can decide how a mean is rounded.
fn sum(values: &[f64]) -> f64 {
    if values.len() > 128 {
        let half = values.len() / 2;
        let (a, b) = values.split_at(half - half % 8);
        return sum(a) + sum(b);
    }
    let (eights, rest) = values.as_chunks::<8>();
    let first = eights
        .iter()
        .copied()
        .reduce(|a, b| std::array::from_fn(|i| a[i] + b[i]));
    let start = first.map_or(0.0, |r| {
        ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
    });
    rest.iter().fold(start, |a, b| a + b)
}

/// The largest value and where it first is.
fn largest(values: &[f32]) -> (usize, f32) {
    let top = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    (values.iter().position(|&v| v == top).unwrap_or(0), top)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeats_and_gaps_are_dropped() {
        let letters = ["blank", "a", "b", " "].map(String::from);
        let read = |steps: &[[f32; 4]]| decode(steps.iter().map(|s| &s[..]), &letters).unwrap();
        let a = [0.1, 0.9, 0.0, 0.0];
        let b = [0.2, 0.0, 0.8, 0.0];
        let gap = [1.0, 0.0, 0.0, 0.0];
        let space = [0.0, 0.0, 0.3, 0.7];
        assert_eq!(
            read(&[gap, a, a, gap, a, b, space, b, gap]),
            ("aab b".into(), 0.82)
        );
        assert_eq!(read(&[gap, gap]), (String::new(), 0.0));
        assert_eq!(read(&[[0.5, 0.5, 0.0, 0.0]]).0, ""); // the first of equals wins
    }

    #[test]
    fn upright_strips_are_cut_out_on_their_side() {
        let mut image = Mat::zeros(100, 100, opencv::core::CV_8UC3)
            .unwrap()
            .to_mat()
            .unwrap();
        image.at_2d_mut::<opencv::core::Vec3b>(10, 20).unwrap().0 = [255; 3];
        let strip = crop(
            &image,
            &[[20.0, 10.0], [40.0, 10.0], [40.0, 90.0], [20.0, 90.0]],
        )
        .unwrap();
        assert_eq!((strip.cols(), strip.rows()), (80, 20));
        assert_eq!(
            strip.at_2d::<opencv::core::Vec3b>(19, 0).unwrap().0,
            [255; 3]
        ); // turned anticlockwise
        let level = crop(
            &image,
            &[[20.0, 10.0], [50.0, 10.0], [50.0, 40.0], [20.0, 40.0]],
        )
        .unwrap();
        assert_eq!((level.cols(), level.rows()), (30, 30));
    }
}
