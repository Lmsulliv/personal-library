//! Books that stand or lie at an angle.
//!
//! The detector draws upright boxes. Round diagonal books these overlap so much that they can't be
//! told apart. So for each way that lettering leans, the part of the photo with that lettering is
//! turned until it is straight, and books are looked for there as anywhere else.

use std::cmp::Ordering;

use anyhow::Result;
use bookspotter_core::grouping::{area, in_line, shared};
use bookspotter_core::{Line, Quad, Rect, Region, STRAIGHT, around, turned};
use opencv::core::{BORDER_CONSTANT, Mat, Point2f, Scalar, Size, Vector};
use opencv::{imgproc, prelude::*};

/// The most that lines on one straightened picture differ in lean, in radians.
const SPREAD: f64 = 0.1;
/// Books share more than this part of the smaller one only if they are the same book.
const SAME: f64 = 0.4;
/// The same for two books that both have text, which may be a thin book before a larger one.
const SAME_TEXT: f64 = 0.65;

/// Whether a line is long enough to tell how its book leans, if at all.
fn telling(line: &Line) -> bool {
    line.slanted() || line.text.chars().count() >= 5 && line.length() > 4.0 * line.size
}

/// The ways that lettering leans, other than about straight.
pub fn leans(lines: &[Line]) -> Vec<f64> {
    let mut tilts: Vec<f64> = lines
        .iter()
        .filter(|l| l.slanted())
        .map(Line::tilt)
        .collect();
    tilts.sort_by(f64::total_cmp);
    let mut out = Vec::new();
    while let Some(&first) = tilts.first() {
        // Not across zero: those on either side lean different ways.
        let alike = |&&t: &&f64| t - first <= SPREAD && (t > 0.0) == (first > 0.0);
        let group: Vec<f64> = tilts.iter().take_while(alike).copied().collect();
        out.push(group.iter().sum::<f64>() / group.len() as f64);
        tilts.drain(..group.len());
    }
    out
}

/// Part of a photo, turned so that what leans one way is straight, and what was found on it.
pub struct View {
    pub lean: f64,
    pub image: Mat,
    /// Where the photo's origin is on this picture.
    origin: [f64; 2],
    /// Where books are, on this picture.
    pub boxes: Vec<Rect>,
}

impl View {
    /// The photo itself, or as much of it as is given.
    pub fn plain(image: Mat, boxes: Vec<Rect>) -> View {
        View {
            lean: 0.0,
            image,
            origin: [0.0, 0.0],
            boxes,
        }
    }

    /// Straighten the part of a photo with the lines that lean about this much.
    pub fn straighten(photo: &Mat, lines: &[Line], lean: f64) -> Result<Option<View>> {
        let mut view = View {
            lean,
            image: Mat::default(),
            origin: [0.0, 0.0],
            boxes: Vec::new(),
        };
        let own: Vec<Line> = lines
            .iter()
            .filter(|l| l.slanted() && view.suits(l))
            .map(|l| view.enter(l))
            .collect();
        let Some(longest) = own.iter().map(Line::length).max_by(f64::total_cmp) else {
            return Ok(None);
        };
        // A book is longer than its title, and its neighbours help to find it.
        let (w, h) = (f64::from(photo.cols()), f64::from(photo.rows()));
        let margin = (1.5 * longest).max(0.12 * w.max(h));
        let photo_ends =
            around(&[[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|corner| view.place(corner)));
        let from = [0, 1].map(|i| {
            let start = own.iter().map(|l| l.bbox[i]).fold(f64::MAX, f64::min);
            (start - margin).max(photo_ends[i]).floor()
        });
        let to = [0, 1].map(|i| {
            let end = own.iter().map(|l| l.bbox[i + 2]).fold(f64::MIN, f64::max);
            (end + margin).min(photo_ends[i + 2]).ceil()
        });
        let size = Size::new((to[0] - from[0]) as i32, (to[1] - from[1]) as i32);
        if size.width < 1 || size.height < 1 {
            return Ok(None);
        }
        view.origin = [-from[0], -from[1]];
        let (sin, cos) = lean.sin_cos();
        let turn = [[cos, sin, view.origin[0]], [-sin, cos, view.origin[1]]];
        imgproc::warp_affine(
            photo,
            &mut view.image,
            &Mat::from_slice_2d(&turn)?,
            size,
            imgproc::INTER_LINEAR,
            BORDER_CONSTANT,
            Scalar::all(114.0),
        )?;
        Ok(Some(view))
    }

    fn suits(&self, line: &Line) -> bool {
        (line.tilt() - self.lean).abs() < STRAIGHT
    }

    /// Whether this picture shows a line, given as it is on this picture. Straightened ones show
    /// only a part of the photo.
    fn shows(&self, line: &Line) -> bool {
        let ((x, y), size) = (line.centre(), &self.image);
        let (w, h) = (f64::from(size.cols()), f64::from(size.rows()));
        (0.0..w).contains(&x) && (0.0..h).contains(&y)
    }

    /// Where a point of the photo is on this picture.
    fn place(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = self.lean.sin_cos();
        [
            x * cos + y * sin + self.origin[0],
            y * cos - x * sin + self.origin[1],
        ]
    }

    /// Where a point on this picture is in the photo.
    fn back(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let (sin, cos) = self.lean.sin_cos();
        let (x, y) = (x - self.origin[0], y - self.origin[1]);
        [x * cos - y * sin, y * cos + x * sin]
    }

    /// A line of the photo as it is on this picture.
    pub fn enter(&self, line: &Line) -> Line {
        if self.lean == 0.0 {
            return line.clone();
        }
        let (cx, cy) = line.centre();
        let [cx, cy] = self.place([cx, cy]);
        let (sin, cos) = self.lean.sin_cos();
        let (x, y) = line.direction;
        let (x, y) = (x * cos + y * sin, y * cos - x * sin);
        let length = line.length();
        let (w, h) = (
            length * x.abs() + line.size * y.abs(),
            length * y.abs() + line.size * x.abs(),
        );
        Line {
            text: line.text.clone(),
            bbox: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
            size: line.size,
            direction: (x, y),
        }
    }

    /// The outline in the photo of a box on this picture.
    fn outline(&self, bbox: Rect) -> Quad {
        let [x1, y1, x2, y2] = bbox;
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]].map(|corner| self.back(corner))
    }

    /// Put a book found on this picture where it is in the photo. `lines` are the lines as they
    /// are in the photo and on this picture.
    pub fn leave(&self, region: &mut Region, lines: &[(Line, Line)], photo: &Mat) {
        if self.lean == 0.0 {
            return;
        }
        let corners = match region.corners {
            Some(corners) => corners.map(|corner| self.back(corner)),
            None => self.outline(region.bbox),
        };
        let (w, h) = (f64::from(photo.cols()), f64::from(photo.rows()));
        region.bbox = around(&corners.map(|[x, y]| [x.clamp(0.0, w), y.clamp(0.0, h)]));
        region.corners = Some(corners);
        region.lean = self.lean;
        for line in &mut region.lines {
            if let Some((original, _)) = lines.iter().find(|(_, here)| here == line) {
                *line = original.clone();
            }
        }
    }
}

/// Decide for each line on which view its book is seen best: the one with the smallest box round
/// it, or else the one with the closest lean that shows it. The first view is the photo itself.
pub fn best_views(lines: &[Line], views: &[View]) -> Vec<usize> {
    let on: Vec<Vec<Line>> = views
        .iter()
        .map(|view| lines.iter().map(|l| view.enter(l)).collect())
        .collect();
    let holds = |b: &Rect, line: &Line| {
        let (x, y) = line.centre();
        b[0] <= x && x <= b[2] && b[1] <= y && y <= b[3]
    };
    // Straightening makes the boxes round straight books too large, and it is no use to find those.
    let trusted: Vec<Vec<&Rect>> = views
        .iter()
        .zip(&on)
        .map(|(view, on)| {
            let own: Vec<&Line> = lines
                .iter()
                .zip(on)
                .filter(|(l, _)| view.lean == 0.0 || l.slanted() && view.suits(l))
                .map(|(_, here)| here)
                .collect();
            // A short word says nothing about the lean, but the books beside it do.
            let proven = |b: &Rect| view.lean == 0.0 || own.iter().any(|l| holds(b, l));
            let proven: Vec<bool> = view.boxes.iter().map(proven).collect();
            let vouched = vouch(&view.boxes, proven);
            let boxes = view.boxes.iter().zip(vouched);
            boxes.filter(|(_, sound)| *sound).map(|(b, _)| b).collect()
        })
        .collect();
    let choose = |(i, line): (usize, &Line)| {
        let tells = telling(line);
        let smallest = (0..views.len())
            .filter(|&v| !tells || views[v].suits(line))
            .flat_map(|v| trusted[v].iter().map(move |b| (v, *b)))
            .filter(|(v, b)| holds(b, &on[*v][i]))
            .min_by(|(_, a), (_, b)| area(**a).total_cmp(&area(**b)));
        match smallest {
            Some((v, _)) => v,
            None if tells => {
                let off = |v: &usize| (views[*v].lean - line.tilt()).abs();
                (0..views.len())
                    .filter(|&v| views[v].shows(&on[v][i]))
                    .min_by(|a, b| off(a).total_cmp(&off(b)))
                    .unwrap_or(0)
            }
            None => 0,
        }
    };
    lines.iter().enumerate().map(choose).collect()
}

/// Leave out what was found on a straightened view only because everything is looked at twice:
/// books without text that aren't in line with leaning ones.
pub fn in_place(view: &View, regions: &mut Vec<Region>) {
    if view.lean == 0.0 {
        return;
    }
    let boxes: Vec<Rect> = regions.iter().map(|r| r.bbox).collect();
    let mut sound = vouch(
        &boxes,
        regions.iter().map(|r| !r.lines.is_empty()).collect(),
    )
    .into_iter();
    regions.retain(|_| sound.next().unwrap_or(false));
}

/// Which boxes are sound: those that are in line with a sound one are too.
fn vouch(boxes: &[Rect], mut sound: Vec<bool>) -> Vec<bool> {
    loop {
        let known: Vec<Rect> = (boxes.iter().zip(&sound))
            .filter(|(_, sound)| **sound)
            .map(|(b, _)| *b)
            .collect();
        let more: Vec<usize> = (0..boxes.len())
            .filter(|&i| !sound[i] && in_line(boxes[i], known.iter().copied()))
            .collect();
        if more.is_empty() {
            return sound;
        }
        more.into_iter().for_each(|i| sound[i] = true);
    }
}

/// The books found on all views, each once.
///
/// Those with text come first. If two views read the same book, its text goes on the outline that
/// leans as the text does. Of the books without text the smallest come first, as a box is
/// tightest if the book is straight in it.
pub fn distinct(views: Vec<Vec<Region>>) -> Result<Vec<Region>> {
    let mut all: Vec<(usize, Region)> = views
        .into_iter()
        .enumerate()
        .flat_map(|(v, regions)| regions.into_iter().map(move |r| (v, r)))
        .collect();
    let size = |r: &Region| {
        if r.lines.is_empty() {
            area(r.straight())
        } else {
            0.0
        }
    };
    all.sort_by(|(_, a), (_, b)| size(a).total_cmp(&size(b)));
    let mut kept: Vec<(usize, Region)> = Vec::new();
    for (v, mut region) in all {
        let least = if region.lines.is_empty() {
            SAME
        } else {
            SAME_TEXT
        };
        let mut twin = None;
        for (i, (other, seen)) in kept.iter().enumerate() {
            if *other != v && twin.is_none() && overlap(&region, seen)? > least {
                twin = Some(i);
            }
        }
        let Some(twin) = twin else {
            kept.push((v, region));
            continue;
        };
        if region.lines.is_empty() {
            continue;
        }
        let seen = &mut kept[twin];
        if astray(&region, &seen.1) < astray(&seen.1, &region) {
            std::mem::swap(&mut seen.1, &mut region);
            seen.0 = v;
        }
        // Each view may have read a part.
        for line in region.lines {
            let known = |l: &Line| shared(l.bbox, line.bbox) > 0.5;
            if !seen.1.lines.iter().any(known) {
                seen.1.lines.push(line);
            }
        }
        let place = |l: &Line| [l.bbox[1], l.bbox[0]];
        seen.1
            .lines
            .sort_by(|a, b| place(a).partial_cmp(&place(b)).unwrap_or(Ordering::Equal));
    }
    kept.sort_by_key(|(v, _)| *v);
    Ok(kept.into_iter().map(|(_, r)| r).collect())
}

/// How far an outline's lean is from that of the text on it and on another outline of the same
/// book, by letter.
fn astray(region: &Region, other: &Region) -> f64 {
    let lines = region.lines.iter().chain(&other.lines);
    let (mut off, mut letters) = (0.0, 0.0);
    for line in lines.filter(|l| telling(l)) {
        let count = line.text.chars().count() as f64;
        off += count * (line.tilt() - region.lean).abs();
        letters += count;
    }
    // Without a clear sign of either, books stand straight.
    if letters == 0.0 {
        region.lean.abs()
    } else {
        off / letters + 0.1 * region.lean.abs()
    }
}

/// Area that two outlines have in common, as a part of the smaller one.
fn overlap(a: &Region, b: &Region) -> Result<f64> {
    let apart = (0..2).any(|i| a.bbox[i] >= b.bbox[i + 2] || b.bbox[i] >= a.bbox[i + 2]);
    if apart {
        return Ok(0.0);
    }
    let outline = |r: &Region| -> Vector<Point2f> {
        let corners = r.corners.unwrap_or_else(|| turned(r.bbox, 0.0));
        let point = |[x, y]: [f64; 2]| Point2f::new(x as f32, y as f32);
        corners.into_iter().map(point).collect()
    };
    let (a, b) = (outline(a), outline(b));
    let mut both = Vector::<Point2f>::new();
    let common = imgproc::intersect_convex_convex(&a, &b, &mut both, true)?;
    let least = imgproc::contour_area_def(&a)?.min(imgproc::contour_area_def(&b)?);
    Ok(f64::from(common) / least.max(1e-6))
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::CV_8UC3;

    /// A line of text round a point, leaning by an angle.
    fn title(text: &str, [x, y]: [f64; 2], lean: f64) -> Line {
        let (length, size) = (300.0, 30.0);
        let (sin, cos) = lean.sin_cos();
        let (w, h) = (
            length * sin.abs() + size * cos,
            length * cos + size * sin.abs(),
        );
        Line {
            text: text.into(),
            bbox: [x - w / 2.0, y - h / 2.0, x + w / 2.0, y + h / 2.0],
            size,
            direction: (-sin, cos), // down the spine
        }
    }

    fn photo() -> Mat {
        Mat::new_rows_cols_with_default(1000, 1400, CV_8UC3, Scalar::all(90.0)).unwrap()
    }

    #[test]
    fn each_way_of_leaning_is_told_apart() {
        let at = [500.0, 500.0];
        let lines = [0.3, 0.02, 0.35, -0.2, -0.03].map(|lean| title("MIDDLEMARCH", at, lean));
        let found = leans(&lines);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!((found[0] + 0.2).abs() < 0.01 && (found[1] - 0.325).abs() < 0.01);
        assert!(leans(&lines[1..2]).is_empty());
    }

    #[test]
    fn a_leaning_book_is_straight_on_its_view_and_put_back_where_it_was() {
        let line = title("MIDDLEMARCH", [600.0, 480.0], 0.3);
        let view = View::straighten(&photo(), std::slice::from_ref(&line), 0.3)
            .unwrap()
            .unwrap();
        let here = view.enter(&line);
        assert!(here.tilt().abs() < 1e-6 && here.vertical());
        let [x1, y1, x2, y2] = here.bbox;
        assert!((x2 - x1 - 30.0).abs() < 1.0 && (y2 - y1 - 300.0).abs() < 1.0);
        assert!(x1 > 0.0 && y1 > 0.0);
        assert!(x2 < f64::from(view.image.cols()) && y2 < f64::from(view.image.rows()));

        let mut book = Region::new(
            [x1 - 5.0, y1 - 20.0, x2 + 5.0, y2 + 20.0],
            vec![here.clone()],
        );
        view.leave(&mut book, &[(line.clone(), here)], &photo());
        assert_eq!((book.lean, &book.lines[..]), (0.3, &[line][..]));
        let [cx, cy] = [0, 1].map(|i| (book.bbox[i] + book.bbox[i + 2]) / 2.0);
        assert!(
            (cx - 600.0).abs() < 1.0 && (cy - 480.0).abs() < 1.0,
            "{book:?}"
        );
        let straight = book.straight();
        assert!(
            (straight[2] - straight[0] - 40.0).abs() < 1.0,
            "{straight:?}"
        );
    }

    #[test]
    fn a_line_goes_only_to_a_view_that_shows_it() {
        // Straight enough for the photo, but closer to the lean of the other view.
        let lines = [
            title("MIDDLEMARCH", [200.0, 800.0], 0.085),
            title("THE NEW TESTAMENT", [1300.0, 200.0], 0.053),
            title("THE OLD TESTAMENT", [260.0, 800.0], 0.053),
        ];
        let photo = photo();
        let leaning = View::straighten(&photo, &lines, 0.085).unwrap().unwrap();
        let far = leaning.enter(&lines[1]).centre();
        assert!(far.0 > f64::from(leaning.image.cols()), "{far:?}");
        let views = [View::plain(photo, vec![]), leaning];
        assert_eq!(best_views(&lines, &views), [1, 0, 1]);
    }

    #[test]
    fn a_book_seen_on_two_views_counts_once() {
        let book = |x: f64, lines: Vec<Line>| Region::new([x, 0.0, x + 40.0, 300.0], lines);
        let text = vec![title("MIDDLEMARCH", [20.0, 150.0], 0.0)];
        let views = vec![
            vec![book(5.0, vec![]), book(200.0, vec![])],
            vec![book(0.0, text)],
        ];
        let found = distinct(views).unwrap();
        let starts: Vec<f64> = found.iter().map(|r| r.bbox[0]).collect();
        assert_eq!(starts, [200.0, 0.0]);
    }

    #[test]
    fn text_read_on_two_views_goes_to_the_outline_that_leans_with_it() {
        let mark = |lean: f64, lines: Vec<Line>| {
            let bbox = [0.0, 0.0, 60.0, 400.0];
            let corners = turned(bbox, lean);
            let mut region = Region::new(around(&corners), lines);
            (region.corners, region.lean) = (Some(corners), lean);
            region
        };
        let straight = mark(0.0, vec![title("PERSUASION", [30.0, 300.0], 0.1)]);
        let leaning = mark(0.1, vec![title("MIDDLEMARCH", [40.0, 20.0], 0.1)]);
        for views in [
            [vec![straight.clone()], vec![leaning.clone()]],
            [vec![leaning], vec![straight]],
        ] {
            let found = distinct(views.to_vec()).unwrap();
            assert_eq!(found.len(), 1);
            assert_eq!((found[0].lean, found[0].lines.len()), (0.1, 2));
        }
    }
}
