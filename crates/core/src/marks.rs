//! Books marked by hand on photos, to tune and to score the detector with.

use serde::Deserialize;

use crate::types::{Quad, Rect, around, turned};

/// What is marked on one photo in outlines/truth.json.
#[derive(Clone, Debug, Deserialize)]
pub struct Marks {
    pub books: Vec<Mark>,
    /// Too cluttered to mark: what is found here counts neither way.
    pub unsure: Vec<Rect>,
}

/// One book. In the file it is a box, with the degrees that the book leans clockwise as a fifth
/// number unless it is about straight. The box is as if the book were turned straight about its
/// middle.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(try_from = "Vec<f64>")]
pub struct Mark {
    pub bbox: Rect,
    /// In radians.
    pub lean: f64,
}

impl Mark {
    pub fn corners(&self) -> Quad {
        turned(self.bbox, self.lean)
    }

    /// The upright box round the book.
    pub fn round(&self) -> Rect {
        around(&self.corners())
    }
}

impl From<Rect> for Mark {
    fn from(bbox: Rect) -> Mark {
        Mark { bbox, lean: 0.0 }
    }
}

impl TryFrom<Vec<f64>> for Mark {
    type Error = &'static str;

    fn try_from(numbers: Vec<f64>) -> Result<Mark, Self::Error> {
        let (bbox, lean) = match numbers[..] {
            [a, b, c, d] => ([a, b, c, d], 0.0),
            [a, b, c, d, degrees] => ([a, b, c, d], degrees.to_radians()),
            _ => return Err("a marked book is 4 numbers, or 5 if it leans"),
        };
        Ok(Mark { bbox, lean })
    }
}

/// Area of a shape without dents, given by its corners in order.
fn size(shape: &[[f64; 2]]) -> f64 {
    let next = shape.iter().cycle().skip(1);
    let twice: f64 = shape
        .iter()
        .zip(next)
        .map(|(a, b)| a[0] * b[1] - b[0] * a[1])
        .sum();
    twice.abs() / 2.0
}

/// The part of a shape that lies within another. Both have their corners clockwise.
fn cut(shape: &Quad, by: &Quad) -> Vec<[f64; 2]> {
    let mut left = shape.to_vec();
    for i in 0..4 {
        let (from, to) = (by[i], by[(i + 1) % 4]);
        let side = |p: [f64; 2]| {
            (to[0] - from[0]) * (p[1] - from[1]) - (to[1] - from[1]) * (p[0] - from[0])
        };
        let mut rest = Vec::new();
        for (j, &b) in left.iter().enumerate() {
            let a = left[(j + left.len() - 1) % left.len()];
            let (before, here) = (side(a), side(b));
            if (before >= 0.0) != (here >= 0.0) {
                let t = before / (before - here);
                rest.push([0, 1].map(|k| a[k] + t * (b[k] - a[k])));
            }
            if here >= 0.0 {
                rest.push(b);
            }
        }
        left = rest;
    }
    left
}

/// How well two outlines agree: the area they share over the area they cover together.
pub fn agreement(a: &Quad, b: &Quad) -> f64 {
    let shared = size(&cut(a, b));
    shared / (size(a) + size(b) - shared).max(1e-6)
}

/// The part of an outline, 0 to 1, that lies in a box.
pub fn part_in(outline: &Quad, area: Rect) -> f64 {
    part_within(outline, &turned(area, 0.0))
}

/// The part of an outline, 0 to 1, that lies in another.
pub fn part_within(outline: &Quad, other: &Quad) -> f64 {
    size(&cut(outline, other)) / size(outline).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mark_is_a_box_that_may_lean() {
        let read = |numbers: &[f64]| Mark::try_from(numbers.to_vec());
        let straight = read(&[0.0, 0.0, 10.0, 100.0]).unwrap();
        assert_eq!(straight.round(), [0.0, 0.0, 10.0, 100.0]);
        let lying = read(&[0.0, 0.0, 10.0, 100.0, 90.0]).unwrap().round();
        let expected = [-45.0, 45.0, 55.0, 55.0];
        assert!(
            lying
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-9),
            "{lying:?}"
        );
        assert!(read(&[1.0, 2.0]).is_err());
    }

    #[test]
    fn outlines_agree_by_their_real_shapes() {
        let mark = |x: f64, degrees: f64| Mark {
            bbox: [x, 0.0, x + 20.0, 200.0],
            lean: degrees.to_radians(),
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} {b}");
        near(
            agreement(&mark(0.0, 0.0).corners(), &mark(0.0, 0.0).corners()),
            1.0,
        );
        near(
            agreement(&mark(0.0, 0.0).corners(), &mark(10.0, 0.0).corners()),
            1.0 / 3.0,
        );
        // Neighbours that lean alike share nothing, though the boxes round them do.
        let (a, b) = (mark(0.0, 20.0), mark(22.0, 20.0));
        near(agreement(&a.corners(), &b.corners()), 0.0);
        assert!(a.round()[2] > b.round()[0] + 20.0);
        assert!(agreement(&a.corners(), &mark(0.0, 0.0).corners()) < 0.4);
        near(
            part_in(&mark(0.0, 0.0).corners(), [10.0, 0.0, 50.0, 100.0]),
            0.25,
        );
    }
}
