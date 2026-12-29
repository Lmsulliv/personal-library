//! Turning books to face the viewer.
//!
//! Outlines are rectangles, perhaps turned. In a photo taken from the side, above or below, a spine is
//! none: its sides draw together, and its ends slope as the shelf does. Here the four sides are found
//! one by one, and the spine is then stretched until it is a rectangle again.
//!
//! This is for people. The text reader straightens each line by itself, and reads no better this way.

use std::array::from_fn;
use std::f64::consts::FRAC_PI_2;
use std::thread::{self, available_parallelism};

use anyhow::Result;
use bookspotter_core::Quad;
use opencv::core::{BORDER_REPLICATE, Mat, Point2f, Scalar, Size, Vector};
use opencv::imgproc;

use crate::numbers::{median, percentile};
use crate::pixels::{blur, change, floats, lab, resize};

/// The patch that is searched has the book standing in it, this large.
const THICK: usize = 64;
const LONG: usize = 256;
/// What is around the book in the patch.
const BESIDE: usize = 40;
const BEYOND: usize = 32;
const WIDTH: usize = THICK + 2 * BESIDE;
const HEIGHT: usize = LONG + 2 * BEYOND;
/// How far a side may be from the outline's at either end, as a part of the thickness.
const REACH: f64 = 0.5;
/// The same for covers and other shapes less long than `SPINE`. All their sides are fitted by now.
const COVER_REACH: f64 = 0.12;
const SPINE: f64 = 1.7;
/// How far an end of the book may be from the outline's, as a part of the thickness.
const END_REACH: f64 = 0.3;
/// The most that an end slopes, as a part of the thickness.
const SLOPE: f64 = 0.4;
/// The most that a book is thicker at one end than at the other, as a part of the thickness.
const TAPER: f64 = 0.3;
/// Pairs of sides are made from this many of the likeliest for each.
const LIKELY: usize = 150;
/// Outlines thinner than this many pixels say too little.
const THINNEST: f64 = 6.0;
/// The most neighbours that are asked how the shelf slopes.
const ASKED: usize = 9;

fn side(p: [f64; 2], q: [f64; 2]) -> f64 {
    (p[0] - q[0]).hypot(p[1] - q[1])
}

fn between(p: [f64; 2], q: [f64; 2], part: f64) -> [f64; 2] {
    from_fn(|i| p[i] + (q[i] - p[i]) * part)
}

/// Width and height of what is within four corners, each the mean of two sides.
pub fn extent([a, b, c, d]: Quad) -> [f64; 2] {
    [
        (side(a, b) + side(d, c)) / 2.0,
        (side(a, d) + side(b, c)) / 2.0,
    ]
}

/// An outline to find the sides of.
#[derive(Clone, Copy, Debug)]
pub struct Outline {
    pub corners: Quad,
    /// Which way its longest line of text runs, clockwise in radians from level.
    pub reading: Option<f64>,
}

/// How a book's sides lie relative to its outline, all as parts of the outline's thickness.
#[derive(Clone, Copy, Debug, Default)]
struct Shape {
    /// How far the left and right side are to the right of the outline's, at the top and the foot.
    sides: [[f64; 2]; 2],
    /// How far the top and the foot are below the outline's, on the left and the right.
    ends: [[f64; 2]; 2],
    /// Whether the ends were clear enough to say how the shelf slopes.
    sure: [bool; 2],
}

impl Shape {
    /// How much thicker the book is at the foot.
    fn taper(&self) -> f64 {
        let [[a, d], [b, c]] = self.sides;
        (c - d) - (b - a)
    }
}

/// What the books nearby say.
#[derive(Clone, Copy, Debug)]
struct Shelf {
    taper: f64,
    slopes: [f64; 2],
    /// How much to believe it, from 0 to 1.
    trust: f64,
}

#[derive(Clone)]
/// A book standing in a patch, with the edges near it.
struct Patch {
    /// The outline, with the first corner where the top left of the patch is.
    outline: Quad,
    /// How far the corners were moved round for that.
    turns: usize,
    /// Thickness and length in the photo.
    thick: f64,
    long: f64,
    /// Edges that run across the book, by column.
    across: Vec<f32>,
    /// How far the text leans to the right on its way down, from top to foot.
    lean: Option<f64>,
    /// The likeliest places of the left and right side.
    likely: [Vec<Likely>; 2],
}

/// How much of a side is there, and where it is at the top and foot.
type Likely = (f64, [f64; 2]);

impl Patch {
    fn new(image: &Mat, outline: Outline) -> Result<Option<Patch>> {
        let [wide, high] = extent(outline.corners);
        let (thick, long) = (wide.min(high), wide.max(high));
        if thick < THINNEST {
            return Ok(None);
        }
        let turns = usize::from(wide > high);
        let mut corners = outline.corners;
        corners.rotate_left(turns);
        // The outline's own directions, one thickness across and one length down.
        let [a, b, c, d] = corners;
        let right: [f64; 2] = from_fn(|i| (b[i] - a[i] + c[i] - d[i]) / 2.0);
        let down: [f64; 2] = from_fn(|i| (d[i] - a[i] + c[i] - b[i]) / 2.0);
        let middle: [f64; 2] = from_fn(|i| (a[i] + b[i] + c[i] + d[i]) / 4.0);
        let square = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
        let place = |[u, v]: [f64; 2]| from_fn(|i| middle[i] + u * right[i] + v * down[i]);
        let (more, longer) = (WIDTH as f64 / THICK as f64, HEIGHT as f64 / LONG as f64);
        let around = square.map(|[u, v]| place([u * more, v * longer]));
        let size = [thick * more, long * longer];
        let picture = flat(image, around, size, [WIDTH, HEIGHT].map(|v| v as i32))?;
        let colours = blur(&floats(&lab(&picture)?)?, 3, (0.0, 0.0))?;
        let strength = |across: bool| -> Result<Vec<f32>> {
            let mut strength = change(&colours, across)?;
            let clear = percentile(&mut strength.clone(), 90.0).max(14.0);
            strength.iter_mut().for_each(|s| *s = (*s / clear).min(1.0));
            Ok(strength)
        };
        let (upright, level) = (strength(true)?, strength(false)?);
        // Edges aren't quite straight, so what is a pixel off still counts for most of it.
        let wider = |lines: Vec<f32>, width: usize| -> Vec<f32> {
            let rows = lines.chunks_exact(width);
            rows.flat_map(|row| {
                (0..width).map(|x| {
                    let near = &row[x.saturating_sub(1)..(x + 2).min(width)];
                    0.6 * near.iter().copied().fold(0.0, f32::max) + 0.4 * row[x]
                })
            })
            .collect()
        };
        let turned = (0..WIDTH * HEIGHT)
            .map(|i| level[i % HEIGHT * WIDTH + i / HEIGHT])
            .collect();
        let lean = outline.reading.and_then(|angle| {
            let (y, x) = angle.sin_cos();
            // The direction in the outline's own terms.
            let area = right[0] * down[1] - right[1] * down[0];
            let u = (x * down[1] - y * down[0]) / area;
            let v = (right[0] * y - right[1] * x) / area;
            // Not text across the spine.
            ((u * thick).abs() < 0.3 * (v * long).abs()).then_some(u / v)
        });
        let upright = wider(upright, WIDTH);
        let reach = if long < SPINE * thick {
            COVER_REACH
        } else {
            REACH
        };
        Ok(Some(Patch {
            outline: square.map(place),
            turns,
            thick,
            long,
            across: wider(turned, HEIGHT),
            lean,
            likely: [false, true].map(|right| likely(&upright, right, reach)),
        }))
    }

    fn sides(&self, shelf: Shelf) -> [[f64; 2]; 2] {
        let [left, right] = &self.likely;
        let mut best = (f64::NEG_INFINITY, [[0.0; 2]; 2]);
        for (seen, a) in left {
            for (also, b) in right {
                let lean = (a[1] - a[0] + b[1] - b[0]) / 2.0;
                let taper = (b[1] - a[1]) - (b[0] - a[0]);
                if taper.abs() > TAPER {
                    continue;
                }
                let wider = ((b[0] - a[0]) + (b[1] - a[1])) / 2.0;
                let moved = (a[0] + a[1] + b[0] + b[1]) / 4.0;
                let astray = match self.lean {
                    Some(text) => 2.0 * (lean - text).abs(),
                    None => 0.25 * lean.abs(),
                };
                let value = seen + also
                    - astray
                    - (0.6 + 1.2 * shelf.trust) * (taper - shelf.taper).abs()
                    // Rather a neighbour's edge than the book cut in two along its lettering.
                    - if wider < 0.0 { 1.6 } else { 0.8 } * wider.abs()
                    - 0.5 * moved.abs();
                if value > best.0 {
                    best = (value, [*a, *b]);
                }
            }
        }
        best.1
    }

    /// One end of the book, between its sides: where it is on the left and right, and whether that is clear.
    fn end(&self, foot: bool, sides: [[f64; 2]; 2], shelf: Shelf) -> ([f64; 2], bool) {
        let which = usize::from(foot);
        let at = (BEYOND + if foot { LONG } else { 0 }) as f64;
        let [a, b] = [0, 1].map(|i| (BESIDE + i * THICK) as f64 + sides[i][which] * THICK as f64);
        let trim = 0.1 * (b - a);
        let rows = [a + trim, b - trim];
        // Pixels of the patch in a thickness, going down the book.
        let scale = self.thick / self.long * LONG as f64;
        let slope = shelf.slopes[which];
        let mut best = (f64::NEG_INFINITY, [0.0; 2], 0.0);
        let steps = |most: f64| {
            let count = (most * scale).ceil().clamp(1.0, 24.0) as i32;
            (-count..=count).map(move |i| most * f64::from(i) / f64::from(count))
        };
        for moved in steps(END_REACH) {
            for slant in steps(SLOPE) {
                let ends = [moved - slant / 2.0, moved + slant / 2.0];
                let [from, to] = [moved - 0.4 * slant, moved + 0.4 * slant].map(|v| at + v * scale);
                let there = seen(&self.across, HEIGHT, rows, from, to);
                let value =
                    there - (0.4 + 1.6 * shelf.trust) * (slant - slope).abs() - 0.6 * moved.abs();
                if value > best.0 {
                    best = (value, ends, there);
                }
            }
        }
        if best.2 < 0.5 {
            // Nothing there: as the shelf goes.
            let slope = slope * shelf.trust;
            return ([-slope / 2.0, slope / 2.0], false);
        }
        (best.1, best.2 > 0.75)
    }

    fn shape(&self, shelf: Shelf) -> Shape {
        let sides = self.sides(shelf);
        let [(top, first), (foot, second)] = [false, true].map(|foot| self.end(foot, sides, shelf));
        Shape {
            sides,
            ends: [top, foot],
            sure: [first, second],
        }
    }

    /// The corners in the photo, in the order the outline had them.
    fn corners(&self, shape: &Shape) -> Quad {
        let [a, b, c, d] = self.outline;
        let right: [f64; 2] = from_fn(|i| b[i] - a[i]);
        let down: [f64; 2] = from_fn(|i| (d[i] - a[i]) / self.long * self.thick);
        let along = |p: [f64; 2], q: [f64; 2], [from, to]: [f64; 2], [v, w]: [f64; 2]| {
            // Slide along a slanting side as far as the end is up or down.
            let lean = (to - from) * self.thick / self.long;
            [(p, from, v), (q, to, w)]
                .map(|(p, u, v)| from_fn(|i| p[i] + (u + lean * v) * right[i] + v * down[i]))
        };
        let [left_side, right_side] = shape.sides;
        let [top, foot] = shape.ends;
        let [a, d] = along(a, d, left_side, [top[0], foot[0]]);
        let [b, c] = along(b, c, right_side, [top[1], foot[1]]);
        let mut corners = [a, b, c, d];
        corners.rotate_right(self.turns);
        corners
    }
}

/// How much of a line there is an edge, from 0 to 1. It goes from one place to another in
/// `along`, and `rows` are those that it crosses.
fn seen(along: &[f32], width: usize, rows: [f64; 2], from: f64, to: f64) -> f64 {
    let (first, last) = (rows[0].round() as usize, rows[1].round() as usize);
    let steps = (last - first).max(1) as f64;
    let mut sum = 0.0;
    for y in first..=last {
        let x = from + (to - from) * (y - first) as f64 / steps;
        let x = x.round();
        if x >= 0.0 && x < width as f64 {
            sum += along[y * width + x as usize];
        }
    }
    f64::from(sum) / (steps + 1.0)
}

/// The likeliest places of one side, given the edges that run down the book, by row.
fn likely(down: &[f32], right: bool, reach: f64) -> Vec<Likely> {
    let at = (BESIDE + if right { THICK } else { 0 }) as f64;
    let trim = 0.06 * LONG as f64;
    let rows = [BEYOND as f64 + trim, (BEYOND + LONG) as f64 - trim];
    let reach = (reach * THICK as f64) as i32;
    let mut found = Vec::new();
    for top in -reach..=reach {
        for foot in -reach..=reach {
            let (top, foot) = (f64::from(top), f64::from(foot));
            // The rows searched end a little before the book does.
            let inward = (foot - top) * trim / LONG as f64;
            let part = seen(down, WIDTH, rows, at + top + inward, at + foot - inward);
            let off = [top, foot].map(|v| v / THICK as f64);
            found.push((part, off));
        }
    }
    let as_it_was = found[found.len() / 2];
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found.truncate(LIKELY);
    found.push(as_it_was);
    found
}

/// The faces of some books in a photo: the corners of each as it is there, in the order of its outline's.
pub fn faces(image: &Mat, outlines: &[Outline]) -> Result<Vec<Quad>> {
    let threads = available_parallelism().map_or(1, usize::from);
    let share = outlines.len().div_ceil(threads).max(1);
    let patches = thread::scope(|scope| {
        let work = |some: &[Outline]| -> Result<Vec<Option<Patch>>> {
            some.iter().map(|&o| Patch::new(image, o)).collect()
        };
        let parts: Vec<_> = (outlines.chunks(share))
            .map(|some| scope.spawn(move || work(some)))
            .collect();
        let parts = parts.into_iter().map(|part| part.join().unwrap());
        parts.collect::<Result<Vec<_>>>()
    })?
    .concat();
    let alone = Shelf {
        taper: 0.0,
        slopes: [0.0; 2],
        trust: 0.0,
    };
    let first: Vec<Option<Shape>> = (patches.iter())
        .map(|p| p.as_ref().map(|p| p.shape(alone)))
        .collect();
    let fitted = (patches.iter().zip(outlines).enumerate()).map(|(i, (patch, outline))| {
        let Some(patch) = patch else {
            return outline.corners;
        };
        let shelf = nearby(i, &patches, &first).unwrap_or(alone);
        patch.corners(&patch.shape(shelf))
    });
    Ok(fitted.collect())
}

/// What the closest books that stand or lie the same way say of the shelf.
fn nearby(own: usize, patches: &[Option<Patch>], shapes: &[Option<Shape>]) -> Option<Shelf> {
    let here = patches[own].as_ref()?;
    let middle = |p: &Patch| between(p.outline[0], p.outline[2], 0.5);
    let mut near: Vec<(f64, &Shape)> = (patches.iter().zip(shapes))
        .filter_map(|(p, s)| Some((p.as_ref()?, s.as_ref()?)))
        .filter(|(p, _)| p.turns == here.turns)
        .map(|(p, s)| (side(middle(p), middle(here)), s))
        .filter(|(far, _)| *far < 1.5 * here.long)
        .collect();
    near.sort_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(ASKED);
    if near.len() < 3 {
        return None;
    }
    let taper = median(near.iter().map(|(_, s)| s.taper()).collect());
    let slopes = [0, 1].map(|end| {
        let clear = near.iter().filter(|(_, s)| s.sure[end]);
        let slopes: Vec<f64> = clear
            .map(|(_, s)| s.ends[end][1] - s.ends[end][0])
            .collect();
        if slopes.is_empty() {
            0.0
        } else {
            median(slopes)
        }
    });
    Some(Shelf {
        taper,
        slopes,
        trust: near.len() as f64 / ASKED as f64,
    })
}

/// The corners in the order that makes the text level and the right way up, starting where the top left
/// is then. A spine is laid level, even if its text runs across it. `reading` is as in `Outline`.
pub fn level(face: Quad, reading: Option<f64>) -> Quad {
    let [wide, high] = extent(face);
    let spine = wide.max(high) > SPINE * wide.min(high);
    let turned = |quarters: usize| {
        let mut face = face;
        face.rotate_left(quarters);
        face
    };
    // How far the text is from running from the first corner to the second.
    let off = |face: &Quad| {
        let [a, b, c, d] = *face;
        let along = ((b[1] - a[1]) + (c[1] - d[1])).atan2((b[0] - a[0]) + (c[0] - d[0]));
        reading.map_or(0.0, |r| (r - along).sin().atan2((r - along).cos()).abs())
    };
    let ways: &[usize] = match (spine, high > wide) {
        (true, true) => &[1, 3], // a title mostly runs down a spine
        (true, false) => &[0, 2],
        (false, _) => &[0, 1, 3, 2],
    };
    let mut best = turned(ways[0]);
    for way in ways[1..].iter().map(|&way| turned(way)) {
        // Only if it is clearly better: text across a spine says nothing.
        if off(&way) < off(&best) - FRAC_PI_2 / 10.0 {
            best = way;
        }
    }
    best
}

/// What is within four corners, stretched to a picture of the given size. `from` is about how large it is
/// in the photo.
pub fn flat(image: &Mat, corners: Quad, from: [f64; 2], to: [i32; 2]) -> Result<Mat> {
    // Shrinking is done after, as taking single pixels would break up thin letters.
    let first: [i32; 2] = from_fn(|i| to[i].max(from[i].round() as i32).max(1));
    let size = Size::new(first[0], first[1]);
    let (w, h) = (first[0] as f32, first[1] as f32);
    let places: Vector<Point2f> = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
        .into_iter()
        .map(|(x, y)| Point2f::new(x, y))
        .collect();
    let corners: Vector<Point2f> = (corners.into_iter())
        .map(|[x, y]| Point2f::new(x as f32, y as f32))
        .collect();
    let change = imgproc::get_perspective_transform_def(&corners, &places)?;
    let mut out = Mat::default();
    imgproc::warp_perspective(
        image,
        &mut out,
        &change,
        size,
        imgproc::INTER_CUBIC,
        BORDER_REPLICATE,
        Scalar::default(),
    )?;
    if first != to {
        out = resize(&out, Size::new(to[0], to[1]), imgproc::INTER_AREA)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use opencv::core::{CV_8UC3, Point, Vec3b};
    use opencv::prelude::*;

    use super::*;

    /// A shelf of ten books seen from the front, each 60 by 400 with a stripe near its head, as it is
    /// in a photo taken from below and from the left; and where the books' corners are there.
    fn shelf() -> (Mat, Vec<Quad>) {
        let grey = |v: f64| Scalar::new(v, v, v, 0.0);
        let mut front = Mat::new_rows_cols_with_default(700, 900, CV_8UC3, grey(30.0)).unwrap();
        let books: Vec<Quad> = (0..10)
            .map(|i| {
                let (x, y) = (150.0 + 60.0 * f64::from(i), 150.0);
                [[x, y], [x + 60.0, y], [x + 60.0, y + 400.0], [x, y + 400.0]]
            })
            .collect();
        for (i, [a, _, c, _]) in books.iter().enumerate() {
            let mut fill = |x: f64, y: f64, x2: f64, y2: f64, shade: f64| {
                let (from, to) = (
                    Point::new(x as i32, y as i32),
                    Point::new(x2 as i32 - 1, y2 as i32 - 1),
                );
                imgproc::rectangle(
                    &mut front,
                    opencv::core::Rect::from_points(from, to),
                    grey(shade),
                    imgproc::FILLED,
                    8,
                    0,
                )
                .unwrap();
            };
            fill(
                a[0],
                a[1],
                c[0],
                c[1],
                if i % 2 == 0 { 110.0 } else { 200.0 },
            );
            fill(a[0] + 20.0, a[1] + 40.0, a[0] + 40.0, a[1] + 120.0, 250.0);
        }
        let to: [[f64; 2]; 4] = [[60.0, 90.0], [840.0, 10.0], [900.0, 700.0], [0.0, 610.0]];
        let from: [[f64; 2]; 4] = [[0.0, 0.0], [900.0, 0.0], [900.0, 700.0], [0.0, 700.0]];
        let points = |quad: Quad| -> Vector<Point2f> {
            quad.iter()
                .map(|p| Point2f::new(p[0] as f32, p[1] as f32))
                .collect()
        };
        let change = imgproc::get_perspective_transform_def(&points(from), &points(to)).unwrap();
        let mut photo = Mat::default();
        imgproc::warp_perspective(
            &front,
            &mut photo,
            &change,
            Size::new(900, 700),
            imgproc::INTER_LINEAR,
            BORDER_REPLICATE,
            Scalar::default(),
        )
        .unwrap();
        let there = books.into_iter().map(|quad| {
            let mut out = Vector::<Point2f>::new();
            opencv::core::perspective_transform(&points(quad), &mut out, &change).unwrap();
            from_fn(|i| {
                let p = out.get(i).unwrap();
                [f64::from(p.x), f64::from(p.y)]
            })
        });
        (photo, there.collect())
    }

    /// The upright rectangle that has the middles of a book's sides on its own.
    fn upright([a, b, c, d]: Quad) -> Quad {
        let mean = |p: [f64; 2], q: [f64; 2], i: usize| (p[i] + q[i]) / 2.0;
        let (x1, x2, y1, y2) = (mean(a, d, 0), mean(b, c, 0), mean(a, b, 1), mean(c, d, 1));
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    }

    fn furthest(a: &Quad, b: &Quad) -> f64 {
        a.iter()
            .zip(b)
            .map(|(p, q)| side(*p, *q))
            .fold(0.0, f64::max)
    }

    #[test]
    fn the_corners_of_books_are_found_in_a_photo_from_the_side() {
        let (photo, books) = shelf();
        let outlines: Vec<Outline> = books
            .iter()
            .map(|&b| Outline {
                corners: upright(b),
                reading: None,
            })
            .collect();
        let found = faces(&photo, &outlines).unwrap();
        let off = |quads: Vec<Quad>| -> Vec<f64> {
            let pairs = quads.iter().zip(&books);
            pairs.map(|(quad, book)| furthest(quad, book)).collect()
        };
        let before = off(outlines.iter().map(|o| o.corners).collect());
        let after = off(found);
        // Both the ones in the middle, which were nearly right, and the outer ones.
        assert!(
            after.iter().all(|&far| far < 5.0),
            "{before:?} -> {after:?}"
        );
        assert!(
            before[0] > 12.0 && after[0] < 4.0,
            "{before:?} -> {after:?}"
        );
    }

    #[test]
    fn what_shows_no_edges_keeps_its_outline() {
        let plain = Mat::new_rows_cols_with_default(500, 500, CV_8UC3, Scalar::all(90.0)).unwrap();
        for corners in [
            [[200.0, 50.0], [250.0, 50.0], [250.0, 450.0], [200.0, 450.0]],
            [[50.0, 200.0], [450.0, 200.0], [450.0, 250.0], [50.0, 250.0]], // lying flat
            [[480.0, 50.0], [530.0, 50.0], [530.0, 450.0], [480.0, 450.0]], // partly outside
            [
                [100.0, 100.0],
                [103.0, 100.0],
                [103.0, 400.0],
                [100.0, 400.0],
            ], // too thin
        ] {
            let found = faces(
                &plain,
                &[Outline {
                    corners,
                    reading: None,
                }],
            )
            .unwrap();
            assert!(furthest(&found[0], &corners) < 1e-6, "{found:?}");
        }
        assert!(faces(&plain, &[]).unwrap().is_empty());
    }

    #[test]
    fn text_ends_up_level() {
        let standing = [[0.0, 0.0], [50.0, 0.0], [50.0, 400.0], [0.0, 400.0]];
        let cover = [[0.0, 0.0], [200.0, 0.0], [200.0, 300.0], [0.0, 300.0]];
        for (face, degrees, first) in [
            (standing, None, 1),
            (standing, Some(90.0), 1),  // down the spine
            (standing, Some(-88.0), 3), // up the spine
            (standing, Some(1.0), 1),   // across it, which says nothing
            (standing, Some(-1.0), 1),
            (cover, None, 0),
            (cover, Some(3.0), 0),
            (cover, Some(92.0), 1),
            (cover, Some(179.0), 2),
            (cover, Some(-90.0), 3),
        ] {
            let turned = level(face, degrees.map(f64::to_radians));
            assert_eq!(turned[0], face[first], "{degrees:?}");
        }
    }

    #[test]
    fn a_book_is_stretched_to_the_whole_picture() {
        let (photo, books) = shelf();
        let picture = flat(&photo, books[3], extent(books[3]), [60, 400]).unwrap();
        assert_eq!((picture.cols(), picture.rows()), (60, 400));
        let shade = |x: i32, y: i32| i32::from(picture.at_2d::<Vec3b>(y, x).unwrap()[0]);
        for (x, y, want) in [
            (30, 80, 250),
            (10, 80, 200),
            (50, 80, 200),
            (4, 5, 200),
            (55, 395, 200),
            (30, 300, 200),
        ] {
            assert!(
                (shade(x, y) - want).abs() < 12,
                "{} at {x}, {y}",
                shade(x, y)
            );
        }
    }
}
