//! Parting sets with shared artwork, and fitting outlines to the books.

use std::ops::Range;

use anyhow::{Context, Result};
use bookspotter_core::grouping::{area, common, title_rows};
use bookspotter_core::{Line, Quad, Rect, Region};
use opencv::core::{BORDER_REPLICATE, Mat, Size, Vec3f};
use opencv::{core, imgproc, prelude::*};

use crate::numbers::{greatest, mean, median, percentile};
use crate::pixels::{blur, box_blur, change, floats, lab, part, scale};

// ------------------------------------------------- artwork shared by a set

const THICK: f64 = 80.0; // work with books about this many pixels thick

/// Marks on an image: 1 or 0 for each pixel.
struct Marks {
    width: usize,
    height: usize,
    on: Vec<u8>,
}

impl Marks {
    /// From a list that says for each pixel whether it is marked. Each mark also covers the
    /// pixels to its left and right.
    fn spread(width: usize, marked: impl Iterator<Item = bool>) -> Marks {
        let mut on: Vec<u8> = marked.map(u8::from).collect();
        for row in on.chunks_exact_mut(width) {
            let mut before = 0;
            for x in 0..width {
                let here = row[x];
                row[x] = before | here | row.get(x + 1).copied().unwrap_or(0);
                before = here;
            }
        }
        Marks {
            width,
            height: on.len() / width,
            on,
        }
    }

    fn column(&self, at: f64) -> usize {
        at.round_ties_even().clamp(0.0, (self.width - 1) as f64) as usize
    }

    /// For each column (at the titles' level), the most of it marked between two
    /// heights at any slight lean, and that lean.
    fn upright(&self, start: i64, end: i64, level: f64) -> (Vec<f64>, Vec<f64>) {
        let rows = start.max(0) as usize..(end.max(0) as usize).min(self.height);
        let (mut most, mut lean) = (vec![0.0; self.width], vec![0.0; self.width]);
        let mut slopes: Vec<f64> = (-5..6).map(|s| f64::from(s) / 100.0).collect();
        slopes.sort_by(|a, b| a.abs().total_cmp(&b.abs())); // lean only if it's clearly better
        let mut counts = vec![0_u32; self.width];
        for slope in slopes {
            counts.fill(0);
            for y in rows.clone() {
                let row = &self.on[y * self.width..][..self.width];
                let shift = slope * (y as f64 - level);
                for (x, count) in counts.iter_mut().enumerate() {
                    *count += u32::from(row[self.column(x as f64 + shift)]);
                }
            }
            for x in 0..self.width {
                let share = f64::from((f64::from(counts[x]) / rows.len() as f64) as f32);
                if share > most[x] + 0.02 {
                    (lean[x], most[x]) = (slope, share);
                }
            }
        }
        (most, lean)
    }
}

/// Whether the detector already told the books in a row of titles apart, so that they are no set
/// with shared artwork: most titles have a box to themselves, and no lettering runs over two.
fn apart(titles: &[Rect], lines: &[Line], boxes: &[Rect]) -> bool {
    let middles: Vec<(f64, f64)> = titles
        .iter()
        .map(|t| ((t[0] + t[2]) / 2.0, (t[1] + t[3]) / 2.0))
        .collect();
    let within = |b: &Rect| {
        let holds = |&&(x, y): &&(f64, f64)| b[0] < x && x < b[2] && b[1] < y && y < b[3];
        middles.iter().filter(holds).count()
    };
    let own = boxes.iter().filter(|b| within(b) == 1).count();
    // Lettering shared by a set can be anywhere between the ends of its books.
    let reach = boxes.iter().filter(|b| within(b) > 0);
    let (top, foot) = reach.fold((f64::INFINITY, f64::NEG_INFINITY), |(top, foot), b| {
        (top.min(b[1]), foot.max(b[3]))
    });
    let shared = lines.iter().any(|line| {
        let ([a, _, c, _], (_, y)) = (line.bbox, line.centre());
        let over = middles.iter().filter(|(x, _)| a < *x && *x < c).count();
        !line.vertical() && top < y && y < foot && over >= 2
    });
    own as f64 > 0.7 * titles.len() as f64 && !shared
}

/// Boxes of the books in a row of titles, parted at the dark grooves that run
/// the height of the books between them. Empty if the grooves aren't clear.
fn split_row(image: &Mat, titles: &[Rect]) -> Result<Vec<Rect>> {
    let middles = |titles: &[Rect]| {
        titles
            .iter()
            .map(|t| (t[0] + t[2]) / 2.0)
            .collect::<Vec<_>>()
    };
    let step = median(middles(titles).windows(2).map(|m| m[1] - m[0]).collect());
    if step < 12.0 {
        return Ok(vec![]);
    }
    let highest = |titles: &[Rect]| titles.iter().map(|t| t[1]).fold(f64::INFINITY, f64::min);
    let lowest = |titles: &[Rect]| {
        titles
            .iter()
            .map(|t| t[3])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let zoom = THICK / step;
    let left = ((titles[0][0] - 1.5 * step) as i64).max(0);
    let top = ((highest(titles) - 9.0 * step) as i64).max(0);
    let right = (titles[titles.len() - 1][2] + 1.5 * step) as i64;
    let view = part(
        image,
        [left, top, right, (lowest(titles) + 9.0 * step) as i64],
    )?;
    let view = view.context("titles outside the image")?;
    let method = if zoom < 1.0 {
        imgproc::INTER_AREA
    } else {
        imgproc::INTER_LINEAR
    };
    let colours = blur(&floats(&lab(&scale(&view, zoom, method)?)?)?, 0, (1.0, 1.0))?;
    let width = colours.cols() as usize;
    let light: Vec<f32> = colours
        .data_typed::<Vec3f>()?
        .iter()
        .map(|v| v[0])
        .collect();
    let dark = light.chunks_exact(width).flat_map(|row| {
        (0..width)
            .map(move |x| x >= 5 && x + 5 < width && row[x - 5].min(row[x + 5]) - row[x] > 4.0)
    });
    let dark = Marks::spread(width, dark);
    let side = Marks::spread(width, change(&colours, true)?.into_iter().map(|c| c > 16.0));
    let height = dark.height;

    let (left, top) = (left as f64, top as f64);
    let titles: Vec<Rect> = titles
        .iter()
        .map(|t| {
            [
                (t[0] - left) * zoom,
                (t[1] - top) * zoom,
                (t[2] - left) * zoom,
                (t[3] - top) * zoom,
            ]
        })
        .collect();
    let middles = middles(&titles);
    let (head, foot) = (highest(&titles) as i64, lowest(&titles) as i64);
    let level = (head + foot) as f64 / 2.0;

    // The best column between each title and the next.
    let between = |share: &[f64]| -> Vec<usize> {
        titles
            .windows(2)
            .map(|pair| {
                let a = ((pair[0][2] as i64 - 3).max(0) as usize).min(width - 1);
                let b = (pair[1][0] as i64 + 4).clamp(a as i64 + 1, width as i64) as usize;
                a + greatest(share[a..b].iter().copied())
            })
            .collect()
    };
    let shares = |share: &[f64]| {
        between(share)
            .into_iter()
            .map(|x| share[x])
            .collect::<Vec<_>>()
    };

    // Titles may be at the foot of the books or at their head.
    let above = dark.upright(head - 160, foot, level);
    let below = dark.upright(head, foot + 160, level);
    let (mut share, mut lean) = if median(shares(&below.0)) > median(shares(&above.0)) {
        below
    } else {
        above
    };
    let (mut y1, mut y2) = (head, foot);
    for _ in 0..3 {
        // follow the grooves to their ends, then place them better
        let columns = between(&share);
        let marked: Vec<f32> = (0..height)
            .map(|y| {
                let along = |&x: &usize| dark.column(x as f64 + lean[x] * (y as f64 - level));
                let on: u32 = columns
                    .iter()
                    .map(|x| u32::from(dark.on[y * width + along(x)]))
                    .sum();
                (f64::from(on) / columns.len() as f64) as f32
            })
            .collect();
        let smooth = box_blur(
            &Mat::new_rows_cols_with_data(height as i32, 1, &marked)?,
            Size::new(1, 5),
        )?;
        let lit: Vec<bool> = smooth
            .data_typed::<f32>()?
            .iter()
            .map(|&v| v > 0.5)
            .collect();
        let slice = |a: i64, b: i64| {
            let b = b.clamp(0, height as i64) as usize;
            &lit[(a.max(0) as usize).min(b)..b]
        };
        (y1, y2) = (head, foot);
        while y1 > 0 && slice(y1 - 12, y1).contains(&true) {
            y1 -= 1;
        }
        while y2 < height as i64 && slice(y2, y2 + 12).contains(&true) {
            y2 += 1;
        }
        let first = slice(y1, height as i64)
            .iter()
            .position(|&l| l)
            .unwrap_or(0);
        let last = slice(0, y2).iter().rev().position(|&l| l).unwrap_or(0);
        (y1, y2) = (y1 + first as i64, y2 - last as i64);
        (share, lean) = dark.upright(y1, y2, level);
    }
    let parted = shares(&share);
    let clear = parted.iter().filter(|&&s| s > 0.6).count() as f64 / parted.len() as f64;
    if ((y2 - y1) as f64) < 2.0 * THICK || clear < 0.9 {
        return Ok(vec![]);
    }

    let mut grooves: Vec<usize> = Vec::new(); // a title that wasn't read still leaves two of these
    let mut order: Vec<usize> = (0..width).filter(|&x| share[x] > 0.6).collect();
    order.sort_by(|&a, &b| share[b].total_cmp(&share[a]));
    let (first, last) = (middles[0], middles[middles.len() - 1]);
    for x in order {
        let at = x as f64;
        let on_title = |t: &Rect| {
            let slack = 0.15 * (t[2] - t[0]);
            t[0] + slack < at && at < t[2] - slack
        };
        if first < at
            && at < last
            && grooves.iter().all(|g| x.abs_diff(*g) > 20)
            && !titles.iter().any(on_title)
        {
            grooves.push(x);
        }
    }
    grooves.sort();
    let before = |middle: f64| grooves.iter().filter(|&&g| (g as f64) < middle).count();
    let together = middles
        .windows(2)
        .filter(|m| before(m[1]) <= before(m[0]))
        .count();
    if together as f64 / (middles.len() - 1) as f64 > 0.1 {
        return Ok(vec![]);
    }
    // Titles are centred, which says roughly where the two outer books end.
    let (edge, mut tilt) = side.upright(y1, y2, level);
    let mut outer = |middle: f64, groove: usize| -> Option<usize> {
        let guess = 2.0 * middle - groove as f64;
        let (a, b) = (
            (guess - 25.0).max(0.0) as usize,
            (guess + 26.0).min(width as f64) as i64,
        );
        if b <= a as i64 {
            return None;
        }
        let near = (a..b as usize).map(|x| edge[x] - 0.01 * (x as f64 - guess).abs());
        let mut x = a + greatest(near);
        if edge[x] < 0.6 {
            x = guess.clamp(0.0, (width - 1) as f64) as usize;
            tilt[x] = 0.0;
        }
        lean[x] = tilt[x];
        Some(x)
    };
    let Some(start) = outer(first, grooves[0]) else {
        return Ok(vec![]);
    };
    let Some(end) = outer(last, grooves[grooves.len() - 1]) else {
        return Ok(vec![]);
    };
    grooves.insert(0, start);
    grooves.push(end);
    let halfway = (y1 + y2) as f64 / 2.0 - level;
    let xs: Vec<f64> = grooves
        .iter()
        .map(|&x| left + (x as f64 + lean[x] * halfway) / zoom)
        .collect();
    let (y1, y2) = (top + y1 as f64 / zoom, top + y2 as f64 / zoom);
    Ok(xs.windows(2).map(|x| [x[0], y1, x[1], y2]).collect())
}

/// Part sets whose artwork or lettering runs across their spines, which hides
/// where one book ends. Returns the lines that belong to single books, and the boxes.
pub fn split_sets(
    image: &Mat,
    mut lines: Vec<Line>,
    mut boxes: Vec<Rect>,
) -> Result<(Vec<Line>, Vec<Rect>)> {
    for titles in title_rows(&lines) {
        if apart(&titles, &lines, &boxes) {
            continue;
        }
        let books = split_row(image, &titles)?;
        let (Some(first), Some(last)) = (books.first(), books.last()) else {
            continue;
        };
        let ([x1, y1, _, y2], x2) = (*first, last[2]);
        // For each line, how many books' edges it runs over.
        let across: Vec<usize> = lines
            .iter()
            .map(|line| {
                let [a, b, c, d] = line.bbox;
                let trim = 0.1 * (c - a);
                let level = !line.vertical() && y1 < (b + d) / 2.0 && (b + d) / 2.0 < y2;
                let over = |book: &&Rect| level && a + trim < book[0] && book[0] < c - trim;
                books[1..].iter().filter(over).count()
            })
            .collect();
        let found = |book: &&Rect| {
            boxes.iter().any(|&old| {
                let both = common(**book, old);
                both > 0.5 * (area(**book) + area(old) - both)
            })
        };
        let found = books.iter().filter(found).count() as f64 / books.len() as f64;
        if across.iter().all(|&n| n < 2) && found > 0.7 {
            continue; // nothing shared, and the detector managed
        }
        lines = lines
            .into_iter()
            .zip(across)
            .filter(|&(_, n)| n == 0)
            .map(|(line, _)| line)
            .collect();
        boxes.retain(|q| {
            let (x, y) = ((q[0] + q[2]) / 2.0, (q[1] + q[3]) / 2.0);
            !(x1 < x && x < x2 && y1 < y && y < y2)
        });
        boxes.extend(books);
    }
    Ok((lines, boxes))
}

// ---------------------------------------------------------- fitting outlines

/// Give books side by side, or piled up, one boundary halfway between their
/// boxes, which tend to spill over. Edits `boxes`; says which sides of each it moved.
fn neighbours_meet(boxes: &mut [Rect]) -> Vec<[bool; 4]> {
    let old = boxes.to_vec();
    let mut met = vec![[false; 4]; old.len()];
    for (across, along) in [(0, 1), (1, 0)] {
        let thick = |i: usize| old[i][across + 2] - old[i][across];
        let length = |i: usize| old[i][along + 2] - old[i][along];
        let middle = |i: usize| old[i][across] + thick(i) / 2.0;
        let spines: Vec<usize> = (0..old.len())
            .filter(|&i| length(i) > 1.5 * thick(i))
            .collect();
        let mut before: Vec<Option<usize>> = vec![None; old.len()]; // the book just before each
        for &i in &spines {
            let after = spines.iter().copied().filter(|&j| {
                let level =
                    old[i][along + 2].min(old[j][along + 2]) - old[i][along].max(old[j][along]);
                let (gap, least) = (old[j][across] - old[i][across + 2], thick(i).min(thick(j)));
                middle(j) > middle(i)
                    && level > 0.6 * length(i).min(length(j))
                    && (gap + 0.15 * least).abs() < 0.45 * least
            });
            if let Some(j) = after.min_by(|&a, &b| middle(a).total_cmp(&middle(b)))
                && before[j].is_none_or(|k| middle(k) < middle(i))
            {
                before[j] = Some(i);
            }
        }
        for (j, i) in before
            .iter()
            .enumerate()
            .filter_map(|(j, i)| Some((j, (*i)?)))
        {
            let boundary = (old[i][across + 2] + old[j][across]) / 2.0;
            (boxes[i][across + 2], boxes[j][across]) = (boundary, boundary);
            (met[i][across + 2], met[j][across]) = (true, true);
        }
    }
    met
}

const BOOK: usize = 192; // pixels that a book takes up in the patch that is searched
const MARGIN: usize = 35;
const PATCH: usize = BOOK + 2 * MARGIN;
/// The rows of the patch where an edge must show: not those near the corners.
const ROWS: Range<usize> = PATCH / 5..PATCH * 4 / 5;

/// How far to look for an edge: columns to move by, and columns to lean by.
#[derive(Clone, Copy)]
struct Search {
    reach: i32,
    tilt: i32,
}

/// The straightest long edge near column `at` of a square patch, preferring close
/// ones: how much of it is there (0..1), and its column at the top and bottom.
fn edge(
    strength: &[f32],
    at: usize,
    outward: i32,
    Search { reach, tilt }: Search,
) -> (f64, f64, f64) {
    let near: Vec<[f32; PATCH]> = strength.as_chunks::<PATCH>().0[ROWS]
        .iter()
        .map(|row| {
            std::array::from_fn(|x| {
                row[x]
                    .max(row[(x + PATCH - 1) % PATCH])
                    .max(row[(x + 1) % PATCH])
            })
        })
        .collect();
    let (at, steps) = (at as f64, (ROWS.len() - 1) as f64);
    let mut along = [0.0_f32; ROWS.end - ROWS.start];
    let mut best = (f64::NEG_INFINITY, (0.0, at, at));
    for shift in -reach * 2 / 3..=reach {
        // may move further out than in
        let column = at + f64::from(outward * shift);
        for lean in (-tilt..=tilt).step_by(2).map(f64::from) {
            for (i, (value, row)) in along.iter_mut().zip(&near).enumerate() {
                let x = (column + lean * (i as f64 / steps - 0.5)).round_ties_even();
                *value = row[x.clamp(0.0, (PATCH - 1) as f64) as usize];
            }
            let found = mean(&along);
            let value = found
                - 0.25 * f64::from(shift.abs()) / f64::from(reach)
                - 0.02 * lean.abs() / f64::from(tilt.max(1));
            if value > best.0 {
                let slope = lean / steps;
                let top = column - lean / 2.0 - slope * ROWS.start as f64;
                best = (value, (found, top, top + slope * (PATCH - 1) as f64));
            }
        }
    }
    best.1
}

/// Four corners for a book: a cover's sides, or a spine's ends, moved to the
/// nearest long straight edge. Sides without a clear edge stay put. None if the book is
/// outside the image.
fn snap(image: &Mat, [x1, y1, x2, y2]: Rect, cover: bool) -> Result<Option<Quad>> {
    let margin = MARGIN as f64;
    let (sx, sy) = ((x2 - x1) / BOOK as f64, (y2 - y1) / BOOK as f64);
    let (left, top) = (x1 - margin * sx, y1 - margin * sy);
    let (x0, y0) = ((left as i64 - 8).max(0), (top as i64 - 8).max(0));
    let ends = [(x2 + margin * sx) as i64 + 9, (y2 + margin * sy) as i64 + 9];
    let Some(view) = part(image, [x0, y0, ends[0], ends[1]])? else {
        return Ok(None);
    };
    // A copy, so that the blur doesn't look beyond the part.
    let mut view = view.try_clone()?;
    if sx.max(sy) > 2.0 {
        // smooth before shrinking
        view = blur(&view, 0, ((sx / 2.5).max(0.1), (sy / 2.5).max(0.1)))?;
    }
    let place = Mat::from_slice_2d(&[[sx, 0.0, left - x0 as f64], [0.0, sy, top - y0 as f64]])?;
    let mut patch = Mat::default();
    imgproc::warp_affine(
        &view,
        &mut patch,
        &place,
        Size::new(PATCH as i32, PATCH as i32),
        imgproc::INTER_LINEAR | imgproc::WARP_INVERSE_MAP,
        BORDER_REPLICATE,
        core::Scalar::default(),
    )?;
    let colours = blur(&floats(&lab(&patch)?)?, 3, (0.0, 0.0))?;
    // A spine's end is searched for less far, or the shelf's own edge is found.
    let search = if cover {
        Search {
            reach: 24,
            tilt: 10,
        }
    } else {
        Search { reach: 12, tilt: 2 }
    };
    let places = [(MARGIN, -1), (MARGIN + BOOK, 1)];
    let mut sides = [[MARGIN as f64; 2], [(MARGIN + BOOK) as f64; 2]].repeat(2);
    for (across, sides) in [true, false].into_iter().zip(sides.as_chunks_mut::<2>().0) {
        // left and right, then top and bottom
        if !cover && (sy < sx) != across {
            continue;
        }
        let mut strength = change(&colours, across)?;
        // Mostly how much of an edge is there, with a little for how strong it is.
        let clear = percentile(&mut strength.clone(), 90.0).max(12.0);
        let most = strength.iter().copied().fold(12.0, f32::max);
        strength
            .iter_mut()
            .for_each(|c| *c = 0.8 * (*c / clear).min(1.0) + 0.2 * *c / most);
        if !across {
            strength = (0..PATCH * PATCH)
                .map(|i| strength[i % PATCH * PATCH + i / PATCH])
                .collect();
        }
        for (side, (at, outward)) in sides.iter_mut().zip(places) {
            let (found, start, end) = edge(&strength, at, outward, search);
            if found > 0.5 {
                *side = [start, end];
            }
        }
    }
    let size = (PATCH - 1) as f64;
    // clockwise from the top left
    let corners = [(0, 2), (1, 2), (1, 3), (0, 3)].map(|(side, end)| {
        let ([a, a2], [b, b2]) = (sides[side], sides[end]);
        let (m, n) = ((a2 - a) / size, (b2 - b) / size);
        let x = (a + m * b) / (1.0 - m * n);
        [left + sx * x, top + sy * (b + n * x)]
    });
    Ok(Some(corners))
}

/// Tighten each region's box to its book, and set its corners. A box outside the image stays as
/// it is, so that it can't fail the whole photo.
pub fn fit_outlines(image: &Mat, regions: &mut [Region]) -> Result<()> {
    let mut boxes: Vec<Rect> = regions.iter().map(|r| r.bbox).collect();
    let met = neighbours_meet(&mut boxes);
    let (w, h) = (f64::from(image.cols()), f64::from(image.rows()));
    for ((region, bbox), met) in regions.iter_mut().zip(boxes).zip(met) {
        let (wide, tall) = (bbox[2] - bbox[0], bbox[3] - bbox[1]);
        if wide.min(tall) < 4.0 {
            continue;
        }
        let cover = wide.max(tall) < 1.7 * wide.min(tall) && !met.contains(&true);
        let Some(mut corners) = snap(image, bbox, cover)? else {
            continue;
        };
        if !cover {
            // Ends are close to level; spines lean as their lettering does.
            let [a, b, c, d] = corners;
            let (x1, x2) = ((a[0] + d[0]) / 2.0, (b[0] + c[0]) / 2.0);
            let (y1, y2) = ((a[1] + b[1]) / 2.0, (c[1] + d[1]) / 2.0);
            corners = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
        }
        let least = |i: usize| corners.iter().map(|c| c[i]).fold(f64::INFINITY, f64::min);
        let most = |i: usize| {
            corners
                .iter()
                .map(|c| c[i])
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let new = [
            least(0).clamp(0.0, w),
            least(1).clamp(0.0, h),
            most(0).clamp(0.0, w),
            most(1).clamp(0.0, h),
        ];
        if new[2] - new[0] < 0.7 * wide || new[3] - new[1] < 0.7 * tall {
            continue;
        }
        if !cover {
            lean(&mut corners, &region.lines, tall > wide);
        }
        region.bbox = new;
        region.corners = Some(corners.map(|[x, y]| [x.clamp(0.0, w), y.clamp(0.0, h)]));
    }
    Ok(())
}

/// Tilt a spine's long sides to match its longest line of text.
fn lean(corners: &mut [[f64; 2]; 4], lines: &[Line], upright: bool) {
    let (along, across) = if upright { (1, 0) } else { (0, 1) };
    let mut longest: Option<(f64, &Line)> = None;
    for line in lines
        .iter()
        .filter(|l| l.vertical() == upright && l.text.chars().count() >= 5)
    {
        let length = line.bbox[along + 2] - line.bbox[along];
        if longest.is_none_or(|(most, _)| length > most) {
            longest = Some((length, line));
        }
    }
    let Some((_, line)) = longest else { return };
    let direction = [line.direction.0, line.direction.1];
    let slope = direction[across] / direction[along];
    // smaller slopes are often misreadings
    if 0.07 < slope.abs() && slope.abs() < 0.4 {
        let middle = corners.iter().map(|c| c[along]).sum::<f64>() / 4.0;
        corners
            .iter_mut()
            .for_each(|c| c[across] += slope * (c[along] - middle));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use opencv::core::{CV_8UC3, Point, Scalar};

    #[test]
    fn a_box_outside_the_image_is_kept_as_it_is() {
        let mut image =
            Mat::new_rows_cols_with_default(600, 800, CV_8UC3, Scalar::all(40.0)).unwrap();
        let book = core::Rect::from_points(Point::new(300, 100), Point::new(360, 500));
        imgproc::rectangle(&mut image, book, Scalar::all(220.0), imgproc::FILLED, 8, 0).unwrap();
        let outside = [
            [1151.0, 100.0, 1284.0, 123.0], // to the right
            [100.0, -838.0, 188.0, -820.0], // above
            [-400.0, 100.0, -340.0, 500.0], // to the left
            [300.0, 1000.0, 500.0, 1200.0], // below, and shaped like a cover
        ];
        let mut regions: Vec<Region> = outside
            .into_iter()
            .chain([[296.0, 104.0, 364.0, 496.0]])
            .map(|bbox| Region::new(bbox, vec![]))
            .collect();
        fit_outlines(&image, &mut regions).unwrap();
        for (region, bbox) in regions.iter().zip(outside) {
            assert_eq!((region.bbox, region.corners), (bbox, None));
        }
        // The others are still fitted.
        assert!(regions[4].corners.is_some());
    }
}
