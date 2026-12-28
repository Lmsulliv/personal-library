//! Parting outlines that are round several spines.
//!
//! The detector often draws one box round two or three thin books. Their titles then run side by
//! side in it. So can the title and author on one book, and lettering makes edges of its own. So an
//! outline is parted only if much the same words are on both sides, as with books of one series,
//! or if a dark groove runs between them along the spine, beyond the lettering too, as where two
//! books meet.

use anyhow::Result;
use bookspotter_core::fuzz::ratio;
use bookspotter_core::grouping::overlap;
use bookspotter_core::matching::is_alnum;
use bookspotter_core::{Line, Quad, Region, around};
use opencv::core::{BORDER_REPLICATE, Mat, Point2f, Scalar, Size, Vec3f, Vector};
use opencv::{imgproc, prelude::*};

use crate::pixels::{blur, floats, lab, resize};

/// Outlines less long than this for their thickness are of one book, or of a cover.
const LONG: f64 = 2.0;
/// The same for those that are parted only because of a groove. Thicker books more often have
/// lettering in two rows, with a pattern or a fold between them.
const SLENDER: f64 = 6.5;
/// Outlines thinner than this many pixels show no groove.
const THINNEST: f64 = 8.0;
/// The size in which grooves are looked for, along and across the spine.
const ALONG: usize = 256;
const ACROSS: usize = 48;
/// How far from a groove the books beside it are compared with it, and how much lighter they are.
const BESIDE: usize = 5;
const DARKER: f32 = 4.0;
/// How far a groove may move across from one end to the other, beyond what the lettering does.
const MOST_LEAN: i32 = 6;
/// The most that lettering leans in an outline, in radians; more is handled by turning the photo.
const MOST_SLOPE: f64 = 0.12;
/// The part of the length on which a groove must show to part books, and to say where they are
/// parted if that is already known.
const CLEAR: f64 = 0.65;
const VISIBLE: f64 = 0.4;
/// How alike words must be to count as the same, from 0 to 100; some letters are misread.
const ALIKE: f64 = 80.0;
/// The least letters that are the same on both books, and the least part of all on one of them: on
/// the other more may have been read. A title may repeat a word: "Guards! Guards!"
const SAME_LETTERS: usize = 8;
const SAME_PART: f64 = 0.5;
/// The least part of the length without lettering that can show a groove.
const BARE: f64 = 0.08;

/// An outline, with places on it given along and across the spine from its top left corner.
struct Spine {
    corner: [f64; 2],
    along: [f64; 2],
    across: [f64; 2],
    length: f64,
    thick: f64,
    upright: bool,
}

/// A line of text on a spine.
struct Row<'a> {
    line: &'a Line,
    /// Where its middle is, or would be halfway along the spine if the line went on to there.
    across: f64,
    start: f64,
    end: f64,
}

/// Where one book ends and the next begins: how far across at either end of the spine.
type Boundary = [f64; 2];

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

impl Spine {
    fn new(region: &Region) -> Spine {
        let [x1, y1, x2, y2] = region.bbox;
        let [a, b, c, d] = region
            .corners
            .unwrap_or([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]);
        // The way that two opposite sides run, and their length.
        let sides = |(p, q): ([f64; 2], [f64; 2]), (r, s): ([f64; 2], [f64; 2])| {
            let [x, y] = [0, 1].map(|i| (q[i] - p[i] + s[i] - r[i]) / 2.0);
            let length = x.hypot(y).max(1e-6);
            ([x / length, y / length], length)
        };
        let (right, wide) = sides((a, b), (d, c));
        let (down, high) = sides((a, d), (b, c));
        let upright = high > wide;
        let ((along, length), (across, thick)) = if upright {
            ((down, high), (right, wide))
        } else {
            ((right, wide), (down, high))
        };
        Spine {
            corner: a,
            along,
            across,
            length,
            thick,
            upright,
        }
    }

    /// The point of the photo at a place on the spine.
    fn point(&self, along: f64, across: f64) -> [f64; 2] {
        [0, 1].map(|i| self.corner[i] + along * self.along[i] + across * self.across[i])
    }

    /// Where a point of the photo is, along and across.
    fn place(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let from = [x - self.corner[0], y - self.corner[1]];
        (dot(from, self.along), dot(from, self.across))
    }

    /// The lines that say which book is where, words that run along the spine, and how much they
    /// move across for each step along. An upright box round thin books that lean a little has
    /// the title of one level with the author of the next.
    fn rows<'a>(&self, lines: &'a [Line]) -> (Vec<Row<'a>>, f64) {
        let way = |line: &Line| {
            let way = [line.direction.0, line.direction.1];
            (dot(way, self.along), dot(way, self.across))
        };
        let words = |line: &&Line| {
            let letters = line.text.chars().filter(|&c| is_alnum(c)).count();
            letters >= 3 && way(line).0.abs() > 0.9
        };
        let (mut slope, mut all) = (0.0, 0.0);
        // The lean of a short word is not exact.
        for line in lines
            .iter()
            .filter(words)
            .filter(|l| l.length() > 4.0 * l.size)
        {
            let (along, across) = way(line);
            slope += line.length() * across / along;
            all += line.length();
        }
        let slope = (slope / all.max(1e-6)).clamp(-MOST_SLOPE, MOST_SLOPE);
        let row = |line: &'a Line| {
            let (at, across) = self.place(line.centre());
            let half = line.length() / 2.0;
            (0.0 < across && across < self.thick).then_some(Row {
                line,
                across: across - slope * (at - self.length / 2.0),
                start: at - half,
                end: at + half,
            })
        };
        (lines.iter().filter(words).filter_map(row).collect(), slope)
    }

    /// How light the spine is, laid level and made `ALONG` by `ACROSS` pixels.
    fn light(&self, image: &Mat) -> Result<Vec<f32>> {
        // Shrinking is done after, as taking single pixels would lose thin grooves.
        let size = Size::new(
            self.length.max(ALONG as f64).round() as i32,
            self.thick.max(ACROSS as f64).round() as i32,
        );
        let point = |[x, y]: [f64; 2]| Point2f::new(x as f32, y as f32);
        let (l, t) = (self.length, self.thick);
        let from = [(0.0, 0.0), (l, 0.0), (l, t), (0.0, t)].map(|(a, b)| point(self.point(a, b)));
        let (w, h) = (f64::from(size.width), f64::from(size.height));
        let to = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(point);
        let change = imgproc::get_perspective_transform_def(
            &Vector::<Point2f>::from_slice(&from),
            &Vector::<Point2f>::from_slice(&to),
        )?;
        let mut level = Mat::default();
        imgproc::warp_perspective(
            image,
            &mut level,
            &change,
            size,
            imgproc::INTER_LINEAR,
            BORDER_REPLICATE,
            Scalar::default(),
        )?;
        let small = Size::new(ALONG as i32, ACROSS as i32);
        let level = resize(&level, small, imgproc::INTER_AREA)?;
        let smooth = blur(&floats(&lab(&level)?)?, 3, (0.0, 0.0))?;
        Ok(smooth.data_typed::<Vec3f>()?.iter().map(|v| v[0]).collect())
    }

    /// The part of the outline between two boundaries, clockwise from the top left.
    fn part(&self, from: Boundary, to: Boundary) -> Quad {
        let end = self.length;
        let [a, b, c, d] = [(0.0, from[0]), (0.0, to[0]), (end, to[1]), (end, from[1])]
            .map(|(along, across)| self.point(along, across));
        if self.upright {
            [a, b, c, d]
        } else {
            [a, d, c, b]
        }
    }
}

/// Lines in one row are at about the same place across the spine. The rows come in order.
fn columns(mut rows: Vec<Row>) -> Vec<Vec<Row>> {
    rows.sort_by(|a, b| a.across.total_cmp(&b.across));
    let mut out: Vec<Vec<Row>> = Vec::new();
    for row in rows {
        let size = |column: &[Row]| column.iter().map(|r| r.line.size).fold(0.0, f64::max);
        match out.last_mut() {
            Some(last) if row.across - middle(last) < 0.6 * row.line.size.max(size(last)) => {
                last.push(row)
            }
            _ => out.push(vec![row]),
        }
    }
    out
}

/// Where the middle of a column is across the spine; long lines tell best.
fn middle(column: &[Row]) -> f64 {
    let length = |r: &Row| (r.end - r.start).max(1e-6);
    let all: f64 = column.iter().map(length).sum();
    column.iter().map(|r| r.across * length(r)).sum::<f64>() / all
}

/// Whether much the same words stand side by side in both columns.
fn repeated(a: &[Row], b: &[Row]) -> bool {
    let plain = |r: &Row| -> String {
        let letters = r.line.text.chars().filter(|&c| is_alnum(c));
        letters.flat_map(char::to_lowercase).collect()
    };
    // How many letters of one column are in the other too, and which part of it that is.
    let echoed = |column: &[Row], other: &[Row]| {
        let (mut same, mut all) = (0, 0);
        for row in column {
            let words = plain(row);
            let twin = |r: &Row| {
                overlap(row.start, row.end, r.start, r.end) > 0.5
                    && ratio(&words, &plain(r)) >= ALIKE
            };
            let count = words.chars().count();
            all += count;
            if other.iter().any(twin) {
                same += count;
            }
        }
        (same, same as f64 / all.max(1) as f64)
    };
    let ((one, part), (two, other)) = (echoed(a, b), echoed(b, a));
    one.min(two) >= SAME_LETTERS && part.max(other) >= SAME_PART
}

/// Whether two columns are side by side, not one after the other.
fn level(a: &[Row], b: &[Row]) -> bool {
    let ends = |column: &[Row]| {
        let start = column.iter().map(|r| r.start).fold(f64::INFINITY, f64::min);
        let end = column.iter().map(|r| r.end).fold(0.0, f64::max);
        (start, end)
    };
    let ((a1, a2), (b1, b2)) = (ends(a), ends(b));
    overlap(a1, a2, b1, b2) > 0.5
}

/// The clearest groove between two places across a spine, all in pixels of `light`: the part of
/// the length on which it shows, and where it is at either end. It must show as much where the
/// spine is bare as elsewhere, since the gap between two rows of lettering looks like a groove.
///
/// `lean` is how far the lettering moves across from one end to the other.
fn groove(light: &[f32], bare: &[bool; ALONG], [from, to]: [f64; 2], lean: f64) -> (f64, Boundary) {
    let halfway = (from + to) / 2.0;
    let along = [halfway - lean / 2.0, halfway + lean / 2.0];
    let length = bare.iter().filter(|b| **b).count() as f64;
    if length < BARE * ALONG as f64 {
        return (0.0, along);
    }
    let first = (from.ceil() as i32).max(BESIDE as i32 + 1);
    let last = (to.floor() as i32).min((ACROSS - BESIDE) as i32 - 2);
    let mut best = (0.0, along);
    let mut most = 0.0;
    for more in -MOST_LEAN..=MOST_LEAN {
        let shift = |x: usize| (lean + f64::from(more)) * (x as f64 / ALONG as f64 - 0.5);
        for middle in first..=last {
            let (mut all, mut outside, mut exact) = (0, 0, 0);
            for (x, &bare) in bare.iter().enumerate() {
                let y = (f64::from(middle) + shift(x)).round() as i32;
                let at = |by: i32| light[(y + by).clamp(0, ACROSS as i32 - 1) as usize * ALONG + x];
                let beside = at(-(BESIDE as i32)).min(at(BESIDE as i32)) - DARKER;
                // It may wind a little.
                if at(-1).min(at(0)).min(at(1)) < beside {
                    all += 1;
                    outside += i32::from(bare);
                    exact += i32::from(at(0) < at(-1).min(at(1)) + 1.0);
                }
            }
            let part = |count: i32| f64::from(count) / ALONG as f64;
            let share = part(all).min(f64::from(outside) / length);
            let share = share - 0.004 * f64::from(more.abs()); // only if it's clearly better
            // Of those that show as well, the one along the darkest part.
            let value = share + 0.1 * part(exact);
            if value > most {
                most = value;
                let middle = f64::from(middle) + 0.5;
                best = (share, [middle + shift(0), middle + shift(ALONG)]);
            }
        }
    }
    best
}

/// The books in an outline, if it is round several.
fn parts(image: &Mat, region: &Region) -> Result<Option<Vec<Region>>> {
    let spine = Spine::new(region);
    if spine.thick < THINNEST || spine.length < LONG * spine.thick {
        return Ok(None);
    }
    let (rows, slope) = spine.rows(&region.lines);
    let columns = columns(rows);
    if columns.len() < 2 {
        return Ok(None);
    }
    let slender = spine.length >= SLENDER * spine.thick;
    let mut light = None;
    let mut boundaries: Vec<Boundary> = vec![[0.0; 2]];
    for pair in columns.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let same = repeated(a, b);
        if !same && !(slender && level(a, b)) {
            continue;
        }
        let light = match &light {
            Some(light) => light,
            None => light.insert(spine.light(image)?),
        };
        let zoom = ACROSS as f64 / spine.thick;
        let (from, to) = (middle(a), middle(b));
        let (gap, lean) = (to - from, slope * spine.length);
        let mut bare = [true; ALONG];
        if !same {
            let place = |at: f64| (at / spine.length * ALONG as f64).clamp(0.0, ALONG as f64);
            for row in a.iter().chain(b) {
                bare[place(row.start) as usize..place(row.end).ceil() as usize].fill(false);
            }
        }
        let between = [from + 0.2 * gap, to - 0.2 * gap].map(|v| v * zoom);
        let (clear, at) = groove(light, &bare, between, lean * zoom);
        let at = if clear >= CLEAR || same && clear >= VISIBLE {
            at.map(|v| v / zoom)
        } else if same {
            let halfway = (from + to) / 2.0;
            [halfway - lean / 2.0, halfway + lean / 2.0]
        } else {
            continue;
        };
        // A leaning one may leave the outline before its end. None may cross another.
        let last = boundaries[boundaries.len() - 1];
        boundaries.push([0, 1].map(|end| at[end].min(spine.thick).max(last[end])));
    }
    if boundaries.len() < 2 {
        return Ok(None);
    }
    boundaries.push([spine.thick; 2]);
    let books = boundaries.windows(2).enumerate().map(|(i, ends)| {
        let within = |line: &&Line| {
            let (along, across) = spine.place(line.centre());
            let share = (along / spine.length).clamp(0.0, 1.0);
            let edge = |[a, b]: Boundary| a + (b - a) * share;
            // Lines just outside the outline go with the outer books.
            (i == 0 || edge(ends[0]) <= across)
                && (i + 2 == boundaries.len() || across < edge(ends[1]))
        };
        let lines = region.lines.iter().filter(within).cloned().collect();
        let corners = spine.part(ends[0], ends[1]);
        let mut book = region.child(around(&corners), lines);
        book.corners = Some(corners);
        book
    });
    Ok(Some(books.collect()))
}

/// Part outlines that are round several books. Returns the outlines that stay as they are, and
/// the books that the others were parted into.
pub fn part_abreast(image: &Mat, regions: Vec<Region>) -> Result<(Vec<Region>, Vec<Region>)> {
    let (mut whole, mut parted) = (Vec::new(), Vec::new());
    for region in regions {
        match parts(image, &region)? {
            Some(books) => parted.extend(books),
            None => whole.push(region),
        }
    }
    Ok((whole, parted))
}

#[cfg(test)]
mod tests {
    use bookspotter_core::{Rect, turned};
    use opencv::core::{CV_8UC3, Point};

    use super::*;

    /// Two spines side by side, each 30 by 400, and the box round both.
    const PAIR: Rect = [100.0, 50.0, 160.0, 450.0];

    fn picture() -> Mat {
        Mat::new_rows_cols_with_default(500, 500, CV_8UC3, Scalar::all(150.0)).unwrap()
    }

    /// Draw a dark line three pixels wide.
    fn draw(image: &mut Mat, from: [i32; 2], to: [i32; 2]) {
        let [from, to] = [from, to].map(|[x, y]| Point::new(x, y));
        imgproc::line(image, from, to, Scalar::all(20.0), 3, imgproc::LINE_8, 0).unwrap();
    }

    /// Text down a spine, round x, from one height to another.
    fn down(text: &str, x: f64, from: f64, to: f64) -> Line {
        let (a, b) = (x - 8.0, x + 8.0);
        Line::from_quad(text, [[b, from], [b, to], [a, to], [a, from]])
    }

    /// The texts of the books that an outline is parted into; none if it stays whole.
    fn parted(image: &Mat, region: Region) -> Vec<String> {
        let (whole, parted) = part_abreast(image, vec![region]).unwrap();
        assert_eq!(whole.is_empty(), !parted.is_empty());
        parted.iter().map(Region::text).collect()
    }

    fn different() -> Vec<Line> {
        vec![
            down("PERSUASION", 115.0, 100.0, 250.0),
            down("MIDDLEMARCH", 145.0, 100.0, 270.0),
        ]
    }

    #[test]
    fn books_are_parted_at_the_groove_between_them() {
        let mut image = picture();
        draw(&mut image, [128, 50], [134, 450]); // leans a little
        let (_, books) = part_abreast(&image, vec![Region::new(PAIR, different())]).unwrap();
        let texts: Vec<String> = books.iter().map(Region::text).collect();
        assert_eq!(texts, ["PERSUASION", "MIDDLEMARCH"]);
        let [a, b, c, d] = books[0].corners.unwrap();
        assert_eq!((a, d), ([100.0, 50.0], [100.0, 450.0]));
        assert!(
            (b[0] - 128.0).abs() < 2.5 && (c[0] - 134.0).abs() < 2.5,
            "{b:?} {c:?}"
        );
        let [e, f, g, h] = books[1].corners.unwrap();
        assert_eq!((e, h, f, g), (b, c, [160.0, 50.0], [160.0, 450.0]));
    }

    #[test]
    fn title_and_author_side_by_side_are_one_book() {
        assert!(parted(&picture(), Region::new(PAIR, different())).is_empty());
        // The gap between two rows of lettering is dark, but ends where they do.
        let mut image = picture();
        draw(&mut image, [130, 95], [130, 275]);
        assert!(parted(&image, Region::new(PAIR, different())).is_empty());
    }

    #[test]
    fn a_thick_book_is_not_parted_at_a_groove() {
        let mut image = picture();
        draw(&mut image, [130, 50], [130, 300]);
        let region = Region::new([100.0, 50.0, 160.0, 300.0], different());
        assert!(parted(&image, region).is_empty());
    }

    #[test]
    fn volumes_of_a_series_are_parted_without_a_groove() {
        let lines = vec![
            down("MAXIMUM RIDE", 110.0, 100.0, 250.0),
            down("JAMES PATTERSON", 110.0, 280.0, 430.0),
            down("MAXIMUN RIDE", 130.0, 102.0, 250.0), // misread
            down("JAMES PATTERSON", 130.0, 280.0, 430.0),
            down("MAXIMUM RIDE", 150.0, 100.0, 252.0),
        ];
        let books = parted(&picture(), Region::new(PAIR, lines));
        let want = [
            "MAXIMUM RIDE / JAMES PATTERSON",
            "MAXIMUN RIDE / JAMES PATTERSON",
            "MAXIMUM RIDE",
        ];
        assert_eq!(books, want);
    }

    #[test]
    fn thin_books_that_lean_in_a_straight_box_keep_their_own_authors() {
        // Three spines 20 thick, whose feet are 20 to the left of their heads.
        let leaning = |text: &str, x: f64, from: f64, to: f64| {
            let at = |y: f64| x - 20.0 * (y - 250.0) / 400.0;
            let (a, b) = (at(from), at(to));
            let quad = [
                [a + 6.0, from],
                [b + 6.0, to],
                [b - 6.0, to],
                [a - 6.0, from],
            ];
            Line::from_quad(text, quad)
        };
        let lines = (0..3).flat_map(|i| {
            let x = 110.0 + 20.0 * f64::from(i);
            [
                leaning("MAXIMUM RIDE", x, 70.0, 230.0),
                leaning(&format!("JAMES PATTERSON {i}"), x, 270.0, 430.0),
            ]
        });
        let region = Region::new(PAIR, lines.collect());
        let (_, books) = part_abreast(&picture(), vec![region]).unwrap();
        let texts: Vec<String> = books.iter().map(Region::text).collect();
        let want = [0, 1, 2].map(|i| format!("MAXIMUM RIDE / JAMES PATTERSON {i}"));
        assert_eq!(texts, want);
        // Each is within the outline.
        for corner in books.iter().flat_map(|b| b.corners.unwrap()) {
            assert!((PAIR[0]..=PAIR[2]).contains(&corner[0]), "{corner:?}");
        }
        let [a, b, c, d] = books[1].corners.unwrap();
        for (corner, x) in [(a, 130.0), (b, 150.0), (c, 130.0), (d, 110.0)] {
            assert!((corner[0] - x).abs() < 1.0, "{corner:?} is not at {x}");
        }
    }

    #[test]
    fn a_title_that_repeats_a_word_is_one_book() {
        let lines = vec![
            down("NEW YORK TIMES BESTSELLING AUTHOR", 115.0, 70.0, 250.0),
            down("Guards!", 115.0, 330.0, 430.0),
            down("Terry Pratchett", 145.0, 80.0, 220.0),
            down("Guards!", 145.0, 330.0, 430.0),
        ];
        assert!(parted(&picture(), Region::new(PAIR, lines)).is_empty());
    }

    #[test]
    fn books_in_a_pile_are_parted_too() {
        let lines = vec![
            Line::from_box("STORIES from the BOOK of MORMON", 100.0, 107.0, 250.0, 16.0),
            Line::from_box("STORIES from the BOOK of MORMON", 100.0, 137.0, 250.0, 16.0),
        ];
        let region = Region::new([50.0, 100.0, 450.0, 160.0], lines);
        let (_, books) = part_abreast(&picture(), vec![region]).unwrap();
        let boxes: Vec<Rect> = books.iter().map(|b| b.bbox).collect();
        assert_eq!(
            boxes,
            [[50.0, 100.0, 450.0, 130.0], [50.0, 130.0, 450.0, 160.0]]
        );
        // clockwise from the top left
        let [a, b, c, d] = books[1].corners.unwrap();
        assert_eq!([a, b], [[50.0, 130.0], [450.0, 130.0]]);
        assert_eq!([c, d], [[450.0, 160.0], [50.0, 160.0]]);
    }

    #[test]
    fn a_leaning_outline_gives_leaning_books() {
        let lean = 0.3_f64;
        let corners = turned(PAIR, lean);
        let title = |x: f64| {
            let quad = turned([x - 8.0, 100.0, x + 8.0, 300.0], 0.0);
            // Turned about the middle of the outline, not that of the line.
            let quad = quad.map(|[x, y]| {
                let (dx, dy) = (x - 130.0, y - 250.0);
                let (sin, cos) = lean.sin_cos();
                [130.0 + dx * cos - dy * sin, 250.0 + dx * sin + dy * cos]
            });
            Line::from_quad("MAXIMUM RIDE", quad)
        };
        let mut region = Region::new(around(&corners), vec![title(115.0), title(145.0)]);
        (region.corners, region.lean) = (Some(corners), lean);
        let (_, books) = part_abreast(&picture(), vec![region]).unwrap();
        assert_eq!(books.len(), 2);
        for book in &books {
            let [x1, y1, x2, y2] = book.straight();
            assert_eq!(book.lean, lean);
            assert!((x2 - x1 - 30.0).abs() < 1.0 && (y2 - y1 - 400.0).abs() < 1.0);
        }
    }

    #[test]
    fn outlines_partly_outside_the_photo_do_no_harm() {
        let outside = [-30.0, 300.0, 30.0, 900.0];
        let lines = vec![
            down("PERSUASION", -15.0, 350.0, 500.0),
            down("PERSUASION", 15.0, 350.0, 500.0),
        ];
        assert_eq!(parted(&picture(), Region::new(outside, lines)).len(), 2);
    }
}
