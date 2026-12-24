//! The data that passes between the parts of the program.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// An upright box: left, top, right, bottom, in pixels of the whole image.
pub type Rect = [f64; 4];

/// Colour signature of a book: a histogram that sums to 1.
pub type Look = Arc<[f32]>;

/// Typical lightness and hue, for ranking books against each other.
pub type Tint = [f64; 7];

fn next_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// One line of recognised text.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    pub bbox: Rect,
    /// Letter height.
    pub size: f64,
    /// Unit vector along the text.
    pub direction: (f64, f64),
}

impl Line {
    /// Build from the four corners (in order) of a possibly tilted box.
    pub fn from_quad(text: impl Into<String>, q: [[f64; 2]; 4]) -> Line {
        let text = text.into();
        let mean = |a: usize, b: usize, c: usize, d: usize| {
            [0, 1].map(|i| (q[a][i] - q[b][i] + q[c][i] - q[d][i]) / 2.0)
        };
        let (across, down) = (mean(1, 0, 2, 3), mean(3, 0, 2, 1));
        let (w, h) = (across[0].hypot(across[1]), down[0].hypot(down[1]));
        // Taller than wide means sideways text, unless it is just a letter or two.
        let sideways = h > 1.5 * w && text.chars().count() > 2;
        let (axis, length, size) = if sideways {
            (down, h, w)
        } else {
            (across, w, h)
        };
        let length = length.max(1e-6);
        let least = |i: usize| q.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min);
        let most = |i: usize| q.iter().map(|p| p[i]).fold(f64::NEG_INFINITY, f64::max);
        Line {
            text,
            bbox: [least(0), least(1), most(0), most(1)],
            size,
            direction: (axis[0] / length, axis[1] / length),
        }
    }

    /// Upright text in an upright box: left, top, width, height.
    pub fn from_box(text: impl Into<String>, x: f64, y: f64, w: f64, h: f64) -> Line {
        Line::from_quad(text, [[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    }

    pub fn vertical(&self) -> bool {
        self.direction.1.abs() > self.direction.0.abs()
    }

    pub fn centre(&self) -> (f64, f64) {
        let [x1, y1, x2, y2] = self.bbox;
        ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    }
}

/// One physical book, as far as we can tell: a box plus the text on it.
#[derive(Clone, Debug)]
pub struct Region {
    /// Tells regions apart; a clone keeps it.
    pub id: u64,
    /// The regions this one was split out of or joined from, nearest first.
    pub ancestors: Vec<u64>,
    pub bbox: Rect,
    pub lines: Vec<Line>,
    pub isbn: Option<String>,
    pub look: Option<Look>,
    /// Outline as four points clockwise from the top left, when more exact than the box.
    pub corners: Option<[[f64; 2]; 4]>,
}

impl Region {
    pub fn new(bbox: Rect, lines: Vec<Line>) -> Region {
        Region {
            id: next_id(),
            ancestors: Vec::new(),
            bbox,
            lines,
            isbn: None,
            look: None,
            corners: None,
        }
    }

    /// A region made from (part of) this one, with its colours.
    pub fn child(&self, bbox: Rect, lines: Vec<Line>) -> Region {
        let mut child = Region::new(bbox, lines);
        child.ancestors.push(self.id);
        child.ancestors.extend(&self.ancestors);
        child.look = self.look.clone();
        child
    }

    pub fn text(&self) -> String {
        self.lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join(" / ")
    }
}

/// A series that a book is in. The position is text, as catalogues have "1.5" and "".
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Series {
    pub key: String,
    pub name: String,
    pub position: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Book {
    pub key: String,
    pub title: String,
    pub authors: Vec<String>,
    pub year: Option<i64>,
    pub isbn: Option<String>,
    pub confidence: f64,
    pub series: Vec<Series>,
    pub subjects: BTreeSet<String>,
    /// Why this was guessed; empty for a confirmed match.
    pub reason: String,
    /// Open Library cover image id.
    pub cover: Option<i64>,
    /// For a confirmed match that needs explaining.
    pub basis: String,
}

impl Book {
    pub fn is_guess(&self) -> bool {
        !self.reason.is_empty()
    }
}

impl fmt::Display for Book {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.title)?;
        if !self.authors.is_empty() {
            write!(
                f,
                " by {}",
                self.authors[..self.authors.len().min(2)].join(", ")
            )?;
        }
        match self.year {
            Some(year) if year != 0 => write!(f, " ({year})"),
            _ => Ok(()),
        }
    }
}

/// A region and the book it turned out to be, if known.
pub type Found = (Region, Option<Book>);

/// 0..1 similarity of two colour signatures.
pub fn alike(a: Option<&Look>, b: Option<&Look>) -> f64 {
    match (a, b) {
        (Some(a), Some(b)) => a
            .iter()
            .zip(b.iter())
            .map(|(a, b)| f64::from((a * b).sqrt()))
            .sum(),
        _ => 0.0,
    }
}

/// Python's `round(value, digits)`: correct rounding of the exact decimal value, ties to even.
pub fn round_to(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// Python's `sum` of floats, which makes up for rounding as it goes (Neumaier).
pub fn sum_floats(values: &[f64]) -> f64 {
    let (mut sum, mut lost) = (0.0_f64, 0.0);
    for &v in values {
        let next = sum + v;
        lost += if sum.abs() >= v.abs() {
            (sum - next) + v
        } else {
            (v - next) + sum
        };
        sum = next;
    }
    sum + lost
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_come_out_as_in_python() {
        assert_eq!(
            [round_to(0.125, 2), round_to(2.675, 2), round_to(2.5, 0)],
            [0.12, 2.67, 2.0]
        );
        assert_eq!(sum_floats(&[0.1; 10]), 1.0); // adding one by one gives 0.9999999999999999
    }
}
