//! Laying photos of one bookshelf over each other.
//!
//! The spines on a shelf are about in one plane, and two photos of a plane differ by a homography.
//! Books that stand out or were moved are off by a little, which a nudge that varies slowly across
//! the photo makes up for.

use std::cmp::Reverse;

use anyhow::{Context, Result};
use opencv::calib3d::{USAC_MAGSAC, find_homography_ext};
use opencv::core::{
    AlgorithmHint, CV_64F, DMatch, KeyPoint, Mat, NORM_L2, Point2f, Ptr, Size, Vector, no_array,
};
use opencv::features2d::{BFMatcher, SIFT};
use opencv::{imgproc, prelude::*};

use crate::pixels::resize;

type Point = [f64; 2];
type Matrix = [[f64; 3]; 3];

/// Photos are looked at in this size at most (long side).
const LONGEST: i32 = 3200;
/// How many spots to look for in a photo.
const SPOTS: i32 = 15000;
/// How far off a spot may be, as a share of the long side of the photo.
const EXACT: f64 = 0.004;
/// Photos have this many spots in common at least, and this share of those that look alike.
/// Photos of one shelf had 135 or more in tests, and others 8 at most.
const ENOUGH: usize = 25;
const SHARE: f64 = 0.06;
/// Points across and down of the grid of nudges, and how far each spot has a say.
const GRID: usize = 32;
const REACH: f64 = 0.03;
/// Another photo is only preferred to the frame if it is this much sharper.
const FAVOUR: f64 = 1.3;
/// The outer part of a photo, as a share of its short side, that gives way to other photos.
const RIM: f64 = 0.12;

/// Where each spot of one photo is in another.
type Spots = Vec<(Point, Point)>;

/// Where a photo is in the frame: the plane of the photo that the others are laid over.
#[derive(Clone, Debug)]
pub struct Place {
    to: Matrix,
    back: Matrix,
    /// Width and height of the photo.
    pub size: Point,
    nudge: Option<Nudge>,
    pub(crate) is_frame: bool,
}

/// Small moves within the frame, on a grid over the part that a photo covers.
#[derive(Clone, Debug)]
struct Nudge {
    corner: Point,
    step: Point,
    moves: Vec<Point>,
}

impl Nudge {
    fn at(&self, p: Point) -> Point {
        let last = (GRID - 1) as f64;
        let place = [0, 1].map(|i| ((p[i] - self.corner[i]) / self.step[i]).clamp(0.0, last));
        let [i, j] = place.map(|v| (v as usize).min(GRID - 2));
        let (s, t) = (place[0] - i as f64, place[1] - j as f64);
        let (above, below) = (j * GRID + i, (j + 1) * GRID + i);
        [0, 1].map(|k| {
            let across = |row: usize| self.moves[row][k] * (1.0 - s) + self.moves[row + 1][k] * s;
            across(above) * (1.0 - t) + across(below) * t
        })
    }
}

fn apply(m: &Matrix, [x, y]: Point) -> Point {
    let [a, b, w] = m.map(|r| r[0] * x + r[1] * y + r[2]);
    [a / w, b / w]
}

fn inverse(m: &Matrix) -> Matrix {
    let minor = |r: usize, c: usize| {
        let (r1, r2, c1, c2) = ((r + 1) % 3, (r + 2) % 3, (c + 1) % 3, (c + 2) % 3);
        m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]
    };
    let det: f64 = (0..3).map(|c| m[0][c] * minor(0, c)).sum();
    [0, 1, 2].map(|r| [0, 1, 2].map(|c| minor(c, r) / det))
}

impl Place {
    fn new(to: Matrix, size: Point) -> Place {
        Place {
            to,
            back: inverse(&to),
            size,
            nudge: None,
            is_frame: false,
        }
    }

    /// The photo that is the frame itself.
    pub fn frame(size: Point) -> Place {
        Place {
            is_frame: true,
            ..Place::new([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], size)
        }
    }

    /// Where a point of the photo is in the frame.
    pub fn enter(&self, p: Point) -> Point {
        let [x, y] = apply(&self.to, p);
        let [dx, dy] = self.nudge.as_ref().map_or([0.0; 2], |n| n.at([x, y]));
        [x + dx, y + dy]
    }

    /// Where a point of the frame is in the photo, which may be outside of it.
    pub fn leave(&self, p: Point) -> Point {
        // Nudges change so slowly that the one here is as good as the one where it came from.
        let [dx, dy] = self.nudge.as_ref().map_or([0.0; 2], |n| n.at(p));
        apply(&self.back, [p[0] - dx, p[1] - dy])
    }

    pub fn corners(&self) -> [Point; 4] {
        let [w, h] = self.size;
        [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]].map(|p| self.enter(p))
    }

    /// How far a point of the photo is from its nearest edge, as a share of its short side;
    /// negative outside.
    pub fn depth(&self, [x, y]: Point) -> f64 {
        let [w, h] = self.size;
        x.min(y).min(w - x).min(h - y) / w.min(h)
    }

    /// How many pixels of the photo there are to one of the frame, about a point of the frame.
    pub fn detail(&self, [x, y]: Point) -> f64 {
        let apart = |a: Point, b: Point| [b[0] - a[0], b[1] - a[1]];
        let across = apart(self.leave([x - 1.0, y]), self.leave([x + 1.0, y]));
        let down = apart(self.leave([x, y - 1.0]), self.leave([x, y + 1.0]));
        (across[0] * down[1] - across[1] * down[0]).abs().sqrt() / 2.0
    }

    /// How good the photo is to show the shelf with: its detail in its middle. The frame counts for
    /// more, as a picture is most coherent if much of it is from one photo.
    pub fn worth(&self) -> f64 {
        let detail = self.detail(self.enter(self.size.map(|v| v / 2.0)));
        if self.is_frame {
            FAVOUR * detail
        } else {
            detail
        }
    }

    /// How well the photo shows one of its points: less towards its edges, where things are seen from
    /// the side, and hide behind each other or are cut off. 0 or less outside.
    pub fn worth_at(&self, p: Point) -> f64 {
        self.worth() * (self.depth(p) / RIM).min(1.0)
    }

    /// Whether this is how a photo can look: not folded, mirrored or stretched without end.
    fn sane(&self) -> bool {
        let [w, h] = self.size;
        let depth = |[x, y]: Point| self.to[2][0] * x + self.to[2][1] * y + self.to[2][2];
        let middle = depth([w / 2.0, h / 2.0]);
        let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
        let straight = corners.map(|p| apply(&self.to, p));
        let turns = |i: usize| {
            let [a, b, c] = [0, 1, 2].map(|k| straight[(i + k) % 4]);
            (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        };
        corners
            .iter()
            .all(|&p| (0.25..4.0).contains(&(depth(p) / middle)))
            && (0..4).all(|i| turns(i) > 0.0)
    }
}

/// The spots of a photo, and what each looks like.
struct Look {
    spots: Vec<Point>,
    looks: Mat,
    size: Point,
}

fn look(image: &Mat) -> Result<Look> {
    let (w, h) = (image.cols(), image.rows());
    let shrink = (f64::from(LONGEST) / f64::from(w.max(h))).min(1.0);
    let small = |v: i32| ((f64::from(v) * shrink).round() as i32).max(1);
    let size = Size::new(small(w), small(h));
    let mut grey = Mat::default();
    imgproc::cvt_color(
        &resize(image, size, imgproc::INTER_AREA)?,
        &mut grey,
        imgproc::COLOR_BGR2GRAY,
        0,
        AlgorithmHint::ALGO_HINT_DEFAULT,
    )?;
    // A lower contrast than usual, as many spines are dark.
    let mut finder: Ptr<SIFT> = SIFT::create(SPOTS, 3, 0.02, 10.0, 1.6, false)?;
    let (mut spots, mut looks) = (Vector::<KeyPoint>::new(), Mat::default());
    finder.detect_and_compute_def(&grey, &no_array(), &mut spots, &mut looks)?;
    // The square root of each share compares better than the plain numbers (RootSIFT).
    let columns = looks.cols().max(1) as usize;
    if !looks.empty() {
        for row in looks.data_typed_mut::<f32>()?.chunks_mut(columns) {
            let total = row.iter().sum::<f32>().max(1e-6);
            row.iter_mut().for_each(|v| *v = (*v / total).sqrt());
        }
    }
    let (across, down) = (
        f64::from(w) / f64::from(size.width),
        f64::from(h) / f64::from(size.height),
    );
    let place = |k: KeyPoint| [f64::from(k.pt().x) * across, f64::from(k.pt().y) * down];
    Ok(Look {
        spots: spots.iter().map(place).collect(),
        looks,
        size: [f64::from(w), f64::from(h)],
    })
}

/// Spots that look alike in two photos, and like nothing else in the second. Many are wrong.
fn alike(a: &Look, b: &Look) -> Result<Spots> {
    if a.spots.len() < 2 || b.spots.len() < 2 {
        return Ok(Vec::new());
    }
    let mut pairs = Vector::<Vector<DMatch>>::new();
    let matcher = BFMatcher::new(NORM_L2, false)?;
    matcher.knn_train_match_def(&a.looks, &b.looks, &mut pairs, 2)?;
    let mut spots = Vec::new();
    for pair in &pairs {
        if pair.len() == 2 {
            let (best, next) = (pair.get(0)?, pair.get(1)?);
            if best.distance < 0.8 * next.distance {
                spots.push((
                    a.spots[best.query_idx as usize],
                    b.spots[best.train_idx as usize],
                ));
            }
        }
    }
    Ok(spots)
}

/// Lay a photo over a frame by spots that are in both; None if they don't fit together. Also says
/// how many spots fit. `exact` is how far off they may be, in pixels of the frame.
fn lay(spots: &Spots, size: Point, exact: f64) -> Result<Option<(Place, usize)>> {
    if spots.len() < ENOUGH {
        return Ok(None);
    }
    let points = |list: Vec<Point>| -> Vector<Point2f> {
        let point = |[x, y]: Point| Point2f::new(x as f32, y as f32);
        list.into_iter().map(point).collect()
    };
    let from = points(spots.iter().map(|s| s.0).collect());
    let to = points(spots.iter().map(|s| s.1).collect());
    let mut fits = Mat::default();
    let found = find_homography_ext(&from, &to, USAC_MAGSAC, exact, &mut fits, 20000, 0.999)?;
    if found.empty() {
        return Ok(None);
    }
    let mut exactly = Mat::default();
    found.convert_to(&mut exactly, CV_64F, 1.0, 0.0)?;
    let m = exactly.data_typed::<f64>()?;
    let place = Place::new([0, 3, 6].map(|r| [m[r], m[r + 1], m[r + 2]]), size);
    let count = fits.data_bytes()?.iter().filter(|&&v| v != 0).count();
    let enough = count >= ENOUGH && count as f64 >= SHARE * spots.len() as f64;
    Ok((enough && place.sane()).then_some((place, count)))
}

/// Work out the nudges of a photo from how far off its spots are.
fn nudge(place: &mut Place, spots: &Spots, exact: f64, longest: f64) {
    let off: Vec<(Point, Point, f64)> = spots
        .iter()
        .filter_map(|&(from, to)| {
            let here = place.enter(from);
            let off = [to[0] - here[0], to[1] - here[1]];
            let far = off[0].hypot(off[1]) / exact;
            // Those far off are mistakes, or things that were moved.
            (far < 3.0).then_some((here, off, 1.0 / (1.0 + far * far)))
        })
        .collect();
    let [x1, y1, x2, y2] = bookspotter_core::around(&place.corners());
    let step = [
        ((x2 - x1) / (GRID - 1) as f64).max(1e-6),
        ((y2 - y1) / (GRID - 1) as f64).max(1e-6),
    ];
    let reach = 2.0 * (REACH * longest).powi(2);
    let at = |i: usize| {
        let (x, y) = (
            x1 + (i % GRID) as f64 * step[0],
            y1 + (i / GRID) as f64 * step[1],
        );
        let (mut sum, mut weight) = ([0.0; 2], 1.0); // no nudge where little is known
        for (here, off, trust) in &off {
            let far = (here[0] - x).powi(2) + (here[1] - y).powi(2);
            let say = trust * (-far / reach).exp();
            sum = [sum[0] + say * off[0], sum[1] + say * off[1]];
            weight += say;
        }
        [sum[0] / weight, sum[1] / weight]
    };
    place.nudge = Some(Nudge {
        corner: [x1, y1],
        step,
        moves: (0..GRID * GRID).map(at).collect(),
    });
}

/// The share of a photo that lies in another.
fn within(place: &Place, [w, h]: Point) -> f64 {
    let points = (0..100).map(|i| {
        let share = |n: usize| (n as f64 + 0.5) / 10.0;
        place.enter([share(i % 10) * place.size[0], share(i / 10) * place.size[1]])
    });
    let inside = points.filter(|&[x, y]| 0.0 < x && x < w && 0.0 < y && y < h);
    inside.count() as f64 / 100.0
}

/// Lay photos of one bookshelf over each other. The one that shows most of what the others do is
/// the frame. None for photos that don't fit with it, even by way of others.
pub fn align(images: &[&Mat]) -> Result<Vec<Option<Place>>> {
    let n = images.len();
    let looks: Vec<Look> = images.iter().map(|i| look(i)).collect::<Result<_>>()?;
    let longest = |i: usize| looks[i].size[0].max(looks[i].size[1]);

    // Spots of i that are in j, and how many of them fit.
    let mut spots: Vec<Vec<Spots>> = vec![vec![Vec::new(); n]; n];
    let mut fits = vec![vec![0_usize; n]; n];
    let mut inside = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            let pairs = alike(&looks[i], &looks[j])?;
            let exact = EXACT * longest(j);
            let Some((place, count)) = lay(&pairs, looks[i].size, exact)? else {
                continue;
            };
            let back = Place::new(place.back, looks[j].size);
            inside[i][j] = within(&place, looks[j].size);
            inside[j][i] = within(&back, looks[i].size);
            (fits[i][j], fits[j][i]) = (count, count);
            // Without those that are far off, which could fit another photo by accident.
            let near = |&(from, to): &(Point, Point)| {
                let here = place.enter(from);
                (here[0] - to[0]).hypot(here[1] - to[1]) < 4.0 * exact
            };
            let near: Spots = pairs.into_iter().filter(near).collect();
            spots[j][i] = near.iter().map(|&(a, b)| (b, a)).collect();
            spots[i][j] = near;
        }
    }

    // How many photos can be reached from one, directly or by way of others.
    let reached = |from: usize| {
        let mut seen = vec![false; n];
        let mut left = vec![from];
        while let Some(i) = left.pop() {
            if !std::mem::replace(&mut seen[i], true) {
                left.extend((0..n).filter(|&j| fits[i][j] > 0));
            }
        }
        seen.iter().filter(|s| **s).count()
    };
    let shows = |j: usize| (0..n).map(|i| inside[i][j]).sum::<f64>();
    let frame = (0..n)
        .max_by(|&a, &b| {
            let order = reached(a).cmp(&reached(b));
            order
                .then(shows(a).total_cmp(&shows(b)))
                .then(Reverse(a).cmp(&Reverse(b)))
        })
        .context("no photos")?;

    let mut places: Vec<Option<Place>> = vec![None; n];
    places[frame] = Some(Place::frame(looks[frame].size));
    let mut tried = vec![false; n];
    tried[frame] = true;
    // Next is always the photo with most in common with those that are in place.
    while let Some((shared, next)) = (0..n)
        .filter(|&i| !tried[i])
        .map(|i| {
            let placed = (0..n).filter(|&j| places[j].is_some());
            (placed.map(|j| fits[i][j]).sum::<usize>(), i)
        })
        .max_by_key(|&(shared, i)| (shared, Reverse(i)))
    {
        if shared == 0 {
            break;
        }
        tried[next] = true;
        let mut known = Spots::new();
        for (j, place) in places.iter().enumerate() {
            if let Some(place) = place {
                known.extend(spots[next][j].iter().map(|&(a, b)| (a, place.enter(b))));
            }
        }
        let exact = EXACT * longest(frame);
        if let Some((mut place, _)) = lay(&known, looks[next].size, exact)? {
            nudge(&mut place, &known, exact, longest(frame));
            places[next] = Some(place);
        }
    }
    Ok(places)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: Point, b: Point, within: f64) -> bool {
        (a[0] - b[0]).hypot(a[1] - b[1]) < within
    }

    #[test]
    fn a_point_comes_back_to_where_it_was() {
        let to = [[1.2, 0.1, 30.0], [-0.05, 1.1, 10.0], [1e-5, 2e-5, 1.0]];
        let mut place = Place::new(to, [400.0, 300.0]);
        assert!(place.sane());
        let straight = place.enter([100.0, 200.0]);
        assert!(near(place.leave(straight), [100.0, 200.0], 1e-6));
        // Spots that are all 2 pixels further to the right
        let spots = (0..400).map(|i| [f64::from(i % 20) * 20.0, f64::from(i / 20) * 15.0]);
        let spots: Spots = spots
            .map(|p| (p, place.enter(p)))
            .map(|(p, [x, y])| (p, [x + 2.0, y]))
            .collect();
        nudge(&mut place, &spots, 4.0, 1000.0);
        let nudged = place.enter([100.0, 200.0]);
        assert!(near(nudged, [straight[0] + 2.0, straight[1]], 0.2));
        assert!(near(place.leave(nudged), [100.0, 200.0], 0.1));
    }

    #[test]
    fn mirrored_and_folded_photos_are_refused() {
        let size = [400.0, 300.0];
        let mirrored = [[-1.0, 0.0, 400.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let folded = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.004, 0.0, 1.0]];
        assert!(!Place::new(mirrored, size).sane());
        assert!(!Place::new(folded, size).sane());
        assert!(Place::frame(size).sane());
    }

    #[test]
    fn detail_is_the_enlargement() {
        let half = [[0.5, 0.0, 7.0], [0.0, 0.5, 9.0], [0.0, 0.0, 1.0]];
        let place = Place::new(half, [400.0, 300.0]);
        assert!((place.detail([50.0, 50.0]) - 2.0).abs() < 1e-9);
        assert_eq!(place.depth([200.0, 30.0]), 0.1);
    }
}
