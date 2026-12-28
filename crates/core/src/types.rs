//! The data that passes between the parts of the program.

use std::collections::BTreeSet;
use std::f64::consts::FRAC_PI_2;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// An upright box: left, top, right, bottom, in pixels of the whole image.
pub type Rect = [f64; 4];

/// Four corners, clockwise from the top left of what they are round.
pub type Quad = [[f64; 2]; 4];

/// Text or books that are turned less than this (in radians, 4.6 degrees) count as straight.
pub const STRAIGHT: f64 = 0.08;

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

    /// How far the text is turned, clockwise in radians, from the nearest of level and upright:
    /// at most an eighth of a full turn either way.
    pub fn tilt(&self) -> f64 {
        let (x, y) = self.direction;
        let angle = y.atan2(x);
        angle - (angle / FRAC_PI_2).round() * FRAC_PI_2
    }

    /// The length along the text, worked out from the box round it.
    pub fn length(&self) -> f64 {
        let (x, y) = (self.direction.0.abs(), self.direction.1.abs());
        let [x1, y1, x2, y2] = self.bbox;
        let length = if x > y {
            (x2 - x1 - self.size * y) / x
        } else {
            (y2 - y1 - self.size * x) / y.max(1e-6)
        };
        length.max(0.0)
    }

    /// The line as it is in another picture, given where each point of this one is there.
    pub fn moved(&self, to: impl Fn([f64; 2]) -> [f64; 2]) -> Line {
        let (cx, cy) = self.centre();
        let (x, y) = self.direction;
        let (along, high) = (self.length() / 2.0, self.size / 2.0);
        let at = |a: f64, b: f64| to([cx + a * x - b * y, cy + a * y + b * x]);
        let corners = if self.tilt().abs() < STRAIGHT {
            turned(self.bbox, 0.0).map(&to)
        } else {
            [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
                .map(|(a, b)| at(a * along, b * high))
        };
        let apart = |p: [f64; 2], q: [f64; 2]| [q[0] - p[0], q[1] - p[1]];
        let ahead = apart(at(-along.max(1.0), 0.0), at(along.max(1.0), 0.0));
        let across = apart(at(0.0, -high), at(0.0, high));
        let far = ahead[0].hypot(ahead[1]).max(1e-6);
        Line {
            text: self.text.clone(),
            bbox: around(&corners),
            size: across[0].hypot(across[1]),
            direction: (ahead[0] / far, ahead[1] / far),
        }
    }

    /// Whether the text is surely turned, and with it its book. The angle of a short word is not
    /// exact, so that has to be turned further.
    pub fn slanted(&self) -> bool {
        let (tilt, long) = (self.tilt().abs(), self.length() / self.size.max(1e-6));
        let letters = self.text.chars().count();
        tilt > STRAIGHT && letters >= 5 && long > 4.0 || tilt > 0.2 && letters >= 4 && long > 2.0
    }
}

/// The upright box round some points.
pub fn around(points: &[[f64; 2]]) -> Rect {
    let least = |i: usize| points.iter().map(|p| p[i]).fold(f64::INFINITY, f64::min);
    let most = |i: usize| {
        points
            .iter()
            .map(|p| p[i])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    [least(0), least(1), most(0), most(1)]
}

/// The corners of a box turned clockwise about its middle.
pub fn turned([x1, y1, x2, y2]: Rect, by: f64) -> Quad {
    let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
    let (sin, cos) = by.sin_cos();
    [[x1, y1], [x2, y1], [x2, y2], [x1, y2]].map(|[x, y]| {
        let (dx, dy) = (x - cx, y - cy);
        [cx + dx * cos - dy * sin, cy + dx * sin + dy * cos]
    })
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
    /// Digits and Roman numerals that stand by themselves on it. Too little to be a line, but often
    /// the number of the volume.
    pub marks: Vec<String>,
    pub isbn: Option<String>,
    pub look: Option<Look>,
    /// Outline as four points clockwise from the top left, when more exact than the box.
    pub corners: Option<Quad>,
    /// How far a diagonal book is turned, clockwise in radians; 0 for one that stands or lies
    /// about straight.
    pub lean: f64,
}

impl Region {
    pub fn new(bbox: Rect, lines: Vec<Line>) -> Region {
        Region {
            id: next_id(),
            ancestors: Vec::new(),
            bbox,
            lines,
            marks: Vec::new(),
            isbn: None,
            look: None,
            corners: None,
            lean: 0.0,
        }
    }

    /// A region made from (part of) this one, with its colours.
    pub fn child(&self, bbox: Rect, lines: Vec<Line>) -> Region {
        let mut child = Region::new(bbox, lines);
        child.ancestors.push(self.id);
        child.ancestors.extend(&self.ancestors);
        child.look = self.look.clone();
        child.lean = self.lean;
        child
    }

    /// The box the book would have if it were turned straight about its middle. The boxes round
    /// diagonal neighbours overlap, but these lie side by side.
    pub fn straight(&self) -> Rect {
        if self.lean == 0.0 {
            return self.bbox;
        }
        let [x1, y1, x2, y2] = self.bbox;
        let (cx, cy, wide, high) = if let Some([a, b, c, d]) = self.corners {
            let side = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
            let middle = |i: usize| (a[i] + b[i] + c[i] + d[i]) / 4.0;
            let (wide, high) = (side(a, b) + side(d, c), side(a, d) + side(b, c));
            (middle(0), middle(1), wide / 2.0, high / 2.0)
        } else {
            // The box round a turned one says how large that is, except near an eighth of a turn.
            let (w, h) = (x2 - x1, y2 - y1);
            let (sin, cos) = (self.lean.sin().abs(), self.lean.cos());
            let apart = cos * cos - sin * sin;
            let (wide, high) = ((w * cos - h * sin) / apart, (h * cos - w * sin) / apart);
            if apart < 0.2 || wide <= 0.0 || high <= 0.0 {
                return self.bbox;
            }
            ((x1 + x2) / 2.0, (y1 + y2) / 2.0, wide, high)
        };
        let (wide, high) = (wide / 2.0, high / 2.0);
        [cx - wide, cy - high, cx + wide, cy + high]
    }

    /// The corners of the book, as exactly as they are known.
    pub fn outline(&self) -> Quad {
        self.corners
            .unwrap_or_else(|| turned(self.straight(), self.lean))
    }

    /// The book as it is in another picture, given where each point of this one is there. That
    /// picture may have been taken with the camera on its side. This one is its first ancestor.
    pub fn moved(&self, to: impl Fn([f64; 2]) -> [f64; 2]) -> Region {
        let mut corners = self.outline().map(&to);
        let middle = |p: [f64; 2], q: [f64; 2]| [(p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0];
        let [a, b, c, d] = corners;
        let (head, foot) = (middle(a, b), middle(d, c));
        // How far the way down the book is turned from straight down, clockwise.
        let turn = (head[0] - foot[0]).atan2(foot[1] - head[1]);
        let quarters = (turn / FRAC_PI_2).round();
        // After a quarter turn clockwise, what was the bottom left is the top left.
        corners.rotate_right(quarters.rem_euclid(4.0) as usize);
        let lean = turn - quarters * FRAC_PI_2;
        let lines = self.lines.iter().map(|l| l.moved(&to)).collect();
        let mut moved = self.child(around(&corners), lines);
        moved.marks = self.marks.clone();
        moved.isbn = self.isbn.clone();
        moved.corners = Some(corners);
        moved.lean = if lean.abs() < STRAIGHT { 0.0 } else { lean };
        moved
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
    fn tilt_is_from_the_nearest_axis() {
        let line = |degrees: f64| Line {
            direction: (degrees.to_radians().cos(), degrees.to_radians().sin()),
            ..Line::from_box("TITLE", 0.0, 0.0, 50.0, 10.0)
        };
        for (degrees, tilt) in [(0.0, 0.0), (10.0, 10.0), (80.0, -10.0), (100.0, 10.0)] {
            assert!((line(degrees).tilt().to_degrees() - tilt).abs() < 1e-9);
            assert!((line(degrees + 180.0).tilt().to_degrees() - tilt).abs() < 1e-9);
        }
    }

    #[test]
    fn diagonal_book_is_turned_straight() {
        let book = [100.0, 100.0, 140.0, 400.0];
        for degrees in [-30.0_f64, 12.0, 45.0] {
            let corners = turned(book, degrees.to_radians());
            let mut region = Region::new(around(&corners), vec![]);
            assert_eq!(region.straight(), region.bbox);
            region.lean = degrees.to_radians();
            let near = |got: Rect| got.iter().zip(book).all(|(a, b)| (a - b).abs() < 1e-6);
            assert_eq!(near(region.straight()), degrees != 45.0); // the box alone can't say
            region.corners = Some(corners);
            assert!(near(region.straight()));
        }
    }

    fn near(a: [f64; 2], b: [f64; 2]) -> bool {
        (a[0] - b[0]).hypot(a[1] - b[1]) < 1e-6
    }

    #[test]
    fn a_book_moves_to_a_larger_picture_with_its_text() {
        let mut book = Region::new([10.0, 20.0, 30.0, 220.0], vec![]);
        let title = [[25.0, 40.0], [25.0, 200.0], [15.0, 200.0], [15.0, 40.0]]; // read downwards
        book.lines = vec![Line::from_quad("A LONG TITLE", title)];
        let there = book.moved(|[x, y]| [2.0 * x + 5.0, 2.0 * y]);
        assert_eq!(there.bbox, [25.0, 40.0, 65.0, 440.0]);
        assert_eq!(there.lean, 0.0);
        let line = &there.lines[0];
        assert_eq!(line.bbox, [35.0, 80.0, 55.0, 400.0]);
        assert!((line.size - 20.0).abs() < 1e-6 && line.direction.1 > 0.999);
    }

    #[test]
    fn a_book_from_a_camera_on_its_side_stands_again() {
        // The picture was turned a quarter: its x runs down, its y to the left.
        let book = Region::new([20.0, 10.0, 220.0, 30.0], vec![]);
        let there = book.moved(|[x, y]| [100.0 - y, x]);
        assert_eq!(there.bbox, [70.0, 20.0, 90.0, 220.0]);
        assert!(there.lean.abs() < 1e-9);
        let want = [[70.0, 20.0], [90.0, 20.0], [90.0, 220.0], [70.0, 220.0]];
        let got = there.corners.unwrap();
        assert!(got.iter().zip(want).all(|(a, b)| near(*a, b)), "{got:?}");
    }

    #[test]
    fn a_book_leans_in_a_picture_that_is_turned() {
        let (sin, cos) = 0.3_f64.sin_cos();
        let book = Region::new([10.0, 20.0, 30.0, 220.0], vec![]);
        let there = book.moved(|[x, y]| [x * cos - y * sin, x * sin + y * cos]);
        assert!((there.lean - 0.3).abs() < 1e-9);
        let [x1, y1, x2, y2] = there.straight();
        assert!((x2 - x1 - 20.0).abs() < 1e-6 && (y2 - y1 - 200.0).abs() < 1e-6);
    }

    #[test]
    fn numbers_come_out_as_in_python() {
        assert_eq!(
            [round_to(0.125, 2), round_to(2.675, 2), round_to(2.5, 0)],
            [0.12, 2.67, 2.0]
        );
        assert_eq!(sum_floats(&[0.1; 10]), 1.0); // adding one by one gives 0.9999999999999999
    }
}
