//! Which text and which boxes belong to one book.

use std::cmp::Ordering;
use std::collections::BTreeSet;

use crate::matching::{is_alnum, is_alpha};
use crate::types::{Line, Rect, Region, STRAIGHT, sum_floats};

/// Least scores for a book: one kept without support, one several views found, a
/// faint one in line with others, and one from a single look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cuts {
    pub sure: f64,
    pub likely: f64,
    pub faint: f64,
    pub alone: f64,
}
pub const TRAINED_CUTS: Cuts = Cuts {
    sure: 0.45,
    likely: 0.35,
    faint: 0.2,
    alone: 0.4,
};
pub const GENERAL_CUTS: Cuts = Cuts {
    sure: 0.25,
    likely: 0.12,
    faint: 0.05,
    alone: 0.25,
};

/// One find of the detector: a box and its score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Find {
    pub bbox: Rect,
    pub score: f64,
}

/// Order of two numbers, with no difference between 0 and -0.
fn order(a: f64, b: f64) -> Ordering {
    (a + 0.0).total_cmp(&(b + 0.0))
}

/// Overlap of two intervals as a fraction of the shorter one.
pub fn overlap(a1: f64, a2: f64, b1: f64, b2: f64) -> f64 {
    (a2.min(b2) - a1.max(b1)).max(0.0) / (a2 - a1).min(b2 - b1).max(1e-6)
}

/// Whether b lies on the line of text a continues along (books may lean).
fn same_spine(a: &Line, b: &Line) -> bool {
    let (along, other) = if a.vertical() { (a, b) } else { (b, a) };
    let (dx, dy) = (
        other.centre().0 - along.centre().0,
        other.centre().1 - along.centre().1,
    );
    let offset = (dx * along.direction.1 - dy * along.direction.0).abs();
    offset < 0.3 * (a.size + b.size)
}

/// Whether two lines outside any detected book plausibly share one.
fn near(a: &Line, b: &Line) -> bool {
    if a.vertical() != b.vertical() {
        return false;
    }
    let gap = a.bbox[1].max(b.bbox[1]) - a.bbox[3].min(b.bbox[3]);
    let size = a.size.max(b.size);
    if a.vertical() {
        return same_spine(a, b) && gap < 8.0 * size;
    }
    // Covers often have the title at the top and a centred author far below.
    let widest = (a.bbox[2] - a.bbox[0]).max(b.bbox[2] - b.bbox[0]);
    let centred = (a.centre().0 - b.centre().0).abs() < 0.08 * widest;
    let reach = if centred { 5.0 } else { 2.5 };
    gap < reach * size && overlap(a.bbox[0], a.bbox[2], b.bbox[0], b.bbox[2]) >= 0.3
}

fn cluster(lines: Vec<Line>, joined: fn(&Line, &Line) -> bool) -> Vec<Vec<Line>> {
    let mut groups: Vec<Vec<Line>> = Vec::new();
    for line in lines {
        let (hits, mut rest): (Vec<_>, Vec<_>) = groups
            .into_iter()
            .partition(|g| g.iter().any(|other| joined(&line, other)));
        let mut group = hits.concat();
        group.push(line);
        rest.push(group);
        groups = rest;
    }
    groups
}

/// The smallest box round both.
fn around(a: Rect, b: Rect) -> Rect {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// The smallest box round all lines.
pub fn bounds(lines: &[Line]) -> Rect {
    lines
        .iter()
        .map(|l| l.bbox)
        .reduce(around)
        .unwrap_or_default()
}

/// Intersection of two boxes as a fraction of the smaller one.
pub fn shared(a: Rect, b: Rect) -> f64 {
    common(a, b) / area(a).min(area(b)).max(1e-6)
}

pub fn area(b: Rect) -> f64 {
    (b[2] - b[0]) * (b[3] - b[1])
}

/// Area that two boxes have in common.
pub fn common(a: Rect, b: Rect) -> f64 {
    (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0)
}

/// Rebuild words whose upright letters are stacked down a spine.
///
/// Close-set stacks are read whole; widely spaced ones arrive in pieces.
pub fn join_letters(pieces: &[(String, [[f64; 2]; 4])]) -> Vec<Line> {
    struct Item {
        text: String,
        bbox: Rect,
        tall: f64, // height per letter
    }
    let mut items: Vec<Item> = Vec::new();
    for (text, quad) in pieces {
        let text = text.replace('0', "O");
        let bbox = quad
            .iter()
            .map(|&[x, y]| [x, y, x, y])
            .reduce(around)
            .unwrap_or_default();
        let tall = (bbox[3] - bbox[1]) / text.chars().count() as f64;
        if is_alpha(&text) && tall > 0.6 * (bbox[2] - bbox[0]) {
            items.push(Item { text, bbox, tall });
        }
    }
    items.sort_by(|a, b| order(a.bbox[1], b.bbox[1]));
    let mut stacks: Vec<Vec<Item>> = Vec::new();
    for item in items {
        let continues = |stack: &&mut Vec<Item>| {
            let ([x1, y1, x2, _], tall) = (item.bbox, item.tall);
            let Some(Item {
                bbox: [a1, _, a2, b2],
                tall: above,
                ..
            }) = stack.last()
            else {
                return false;
            };
            ((x1 + x2) - (a1 + a2)).abs() / 2.0 < 0.35 * (x2 - x1).max(a2 - a1)
                && -0.5 * tall < y1 - b2
                && y1 - b2 < 0.8 * tall
                && 0.6 < tall / above
                && tall / above < 1.6
        };
        match stacks.iter_mut().find(continues) {
            Some(stack) => stack.push(item),
            None => stacks.push(vec![item]),
        }
    }
    let mut out = Vec::new();
    for stack in stacks {
        let text: String = stack.iter().map(|i| i.text.as_str()).collect();
        if stack.len() < 2 || text.chars().count() < 4 {
            continue;
        }
        let sides = stack
            .iter()
            .map(|i| i.bbox)
            .reduce(around)
            .unwrap_or_default();
        let bbox = [
            sides[0],
            stack[0].bbox[1],
            sides[2],
            stack[stack.len() - 1].bbox[3],
        ];
        let mut widths: Vec<f64> = stack.iter().map(|i| i.bbox[2] - i.bbox[0]).collect();
        widths.sort_by(|a, b| order(*a, *b));
        let half = widths.len() / 2;
        let size = if widths.len() % 2 == 1 {
            widths[half]
        } else {
            (widths[half - 1] + widths[half]) / 2.0
        };
        out.push(Line {
            text,
            bbox,
            size,
            direction: (0.0, 1.0),
        });
    }
    out
}

/// Drop repeat readings of the same text, keeping the fullest one.
pub fn merge_lines(mut scored: Vec<(Line, f64)>) -> Vec<Line> {
    let fullness = |(line, score): &(Line, f64)| line.text.chars().count() as f64 * score.powf(3.0);
    scored.sort_by(|a, b| order(fullness(b), fullness(a)));
    let mut kept: Vec<Line> = Vec::new();
    for (line, _) in scored {
        let short = line.text.chars().count() <= 3 && is_alpha(&line.text);
        let lower = line.text.to_lowercase();
        let repeats = |k: &Line| {
            let same = shared(line.bbox, k.bbox);
            line.vertical() == k.vertical()
                && same > 0.5
                && line.size.min(k.size) > 0.5 * line.size.max(k.size)
                && (!(line.vertical() || line.tilt().abs() > STRAIGHT) || same_spine(&line, k))
                // a few letters of a longer word, cut off by a tile's edge
                || short && same > 0.7 && k.text.to_lowercase().contains(&lower)
        };
        if !kept.iter().any(repeats) {
            kept.push(line);
        }
    }
    kept
}

/// Add what a second look at one book read, with scores, to what was read before.
///
/// A line that covers earlier ones takes their place only if it is clearly fuller than all of
/// them together. Otherwise it is dropped, even if it differs: two versions of one title look
/// like more text than the book has. Lines in `spare` never replace any: they are only added where
/// there is no other text.
pub fn reread(
    before: Vec<(Line, f64)>,
    mut again: Vec<(Line, f64)>,
    mut spare: Vec<(Line, f64)>,
) -> Vec<Line> {
    let fullness = |(line, score): &(Line, f64)| line.text.chars().count() as f64 * score.powi(3);
    again.sort_by(|a, b| order(fullness(b), fullness(a)));
    let least = if before.is_empty() { 0.0 } else { 0.75 };
    let covers = |new: &Line, old: &Line| {
        shared(new.bbox, old.bbox) > 0.5
            && (!(new.vertical() && old.vertical() || new.tilt().abs() > STRAIGHT)
                || same_spine(new, old))
    };
    let mut kept = before;
    for mut new in again {
        let (old, rest): (Vec<_>, Vec<_>) =
            (kept.iter().cloned()).partition(|(old, _)| covers(&new.0, old));
        // A few letters that seem to run the other way are a piece of the word, cut out nearly
        // square: "KE" and "EPER" don't outweigh "KEEPER".
        let piece = |(l, _): &&(Line, f64)| {
            l.vertical() != new.0.vertical()
                && is_alpha(&l.text)
                && l.text.chars().count() <= 3
                && new.0.text.chars().count() > 3
        };
        let had: f64 = old.iter().filter(|l| !piece(l)).map(fullness).sum();
        if old.is_empty() {
            if new.1 >= least {
                kept.push(new);
            }
        } else if fullness(&new) > 1.1 * had {
            // Boxes in a small picture come out too thick.
            let size = old.iter().map(|(l, _)| l.size).fold(0.0, f64::max);
            new.0.size = new.0.size.min(size);
            kept = rest;
            kept.push(new);
        }
    }
    spare.sort_by(|a, b| order(fullness(b), fullness(a)));
    for new in spare {
        if new.1 >= least && !kept.iter().any(|(old, _)| covers(&new.0, old)) {
            kept.push(new);
        }
    }
    let mut lines: Vec<Line> = kept.into_iter().map(|(line, _)| line).collect();
    lines.sort_by(|a, b| order(a.bbox[1], b.bbox[1]).then(order(a.bbox[0], b.bbox[0])));
    lines
}

/// Overlapping squares of the given size that cover an image: x1, y1, x2, y2 in whole pixels.
pub fn tiles(height: usize, width: usize, size: usize) -> Vec<[usize; 4]> {
    let starts = |n: usize| -> BTreeSet<usize> {
        let step = (size as f64 * 0.7) as usize;
        (0..n)
            .step_by(step.max(1))
            .map(|i| i.min(n.saturating_sub(size)))
            .collect()
    };
    let columns = starts(width);
    let row = |y: usize| {
        columns
            .iter()
            .map(move |&x| [x, y, width.min(x + size), height.min(y + size)])
    };
    starts(height).into_iter().flat_map(row).collect()
}

/// Leave out books cut by a tile's edge; the next tile sees them whole.
pub fn whole(mut found: Vec<Find>, tile: [usize; 4], height: usize, width: usize) -> Vec<Find> {
    let [x1, y1, x2, y2] = tile;
    found.retain(|f| {
        (f.bbox[0] > x1 as f64 + 3.0 || x1 == 0)
            && (f.bbox[1] > y1 as f64 + 3.0 || y1 == 0)
            && (f.bbox[2] < x2 as f64 - 3.0 || x2 == width)
            && (f.bbox[3] < y2 as f64 - 3.0 || y2 == height)
    });
    found
}

/// Average the finds of each book over the views, and score it by how many
/// of the views that had it whole found it, and how surely.
fn merge_views(views: &[(Rect, Vec<Find>)]) -> Vec<Find> {
    let holds = |view: usize, b: Rect| {
        let seen = views[view].0;
        seen[0] <= b[0] + 2.0
            && seen[1] <= b[1] + 2.0
            && seen[2] >= b[2] - 2.0
            && seen[3] >= b[3] - 2.0
    };
    let mut finds: Vec<(Find, usize)> = views
        .iter()
        .enumerate()
        .flat_map(|(i, (_, found))| found.iter().map(move |&f| (f, i)))
        .collect();
    finds.sort_by(|(a, _), (b, _)| order(b.score, a.score));
    let mut merged = Vec::new();
    while let Some(&(first, _)) = finds.first() {
        let mut at_first = true;
        let (group, rest): (Vec<_>, Vec<_>) = finds.into_iter().partition(|(f, _)| {
            let both = common(first.bbox, f.bbox);
            std::mem::take(&mut at_first)
                || both / (area(first.bbox) + area(f.bbox) - both).max(1e-6) > 0.5
        });
        finds = rest;
        // A tile that held only part of the book would pull the average inwards.
        let reach = group
            .iter()
            .map(|(f, _)| f.bbox)
            .reduce(around)
            .unwrap_or_default();
        let mut good: Vec<Find> = group
            .iter()
            .filter(|&&(_, v)| holds(v, reach))
            .map(|g| g.0)
            .collect();
        if good.is_empty() {
            good = group.iter().map(|g| g.0).collect();
        }
        let weight: f64 = good.iter().map(|f| f.score).sum();
        let bbox =
            [0, 1, 2, 3].map(|i| good.iter().map(|f| f.bbox[i] * f.score).sum::<f64>() / weight);
        let mut found_by = BTreeSet::new();
        let best: Vec<f64> = group
            .iter()
            .filter(|g| found_by.insert(g.1))
            .map(|g| g.0.score)
            .collect(); // strongest first
        let able = (0..views.len()).filter(|&v| holds(v, bbox)).count();
        merged.push(Find {
            bbox,
            score: sum_floats(&best) / able.max(best.len()) as f64,
        });
    }
    merged
}

/// Whether the box holds a line of text running the way it would on a book.
fn lettered(b: Rect, lines: &[Line]) -> bool {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let cover = w.max(h) < 1.5 * w.min(h);
    lines.iter().any(|line| {
        line.text.chars().filter(|&c| is_alnum(c)).count() >= 3
            && common(line.bbox, b) > 0.75 * area(line.bbox)
            && (cover || (h > w) == line.vertical())
            && line.size > 0.15 * w.min(h)
    })
}

/// Whether a spine stands beside one of the others on the same shelf, or lies
/// above or below one in the same pile: close by, similar in length, ends level.
pub fn in_line(b: Rect, mut others: impl Iterator<Item = Rect>) -> bool {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let (thick, length) = (w.min(h), w.max(h));
    if length < 1.5 * thick {
        return false;
    }
    let (across, along) = if w > h { (1, 0) } else { (0, 1) };
    others.any(|o| {
        let (o_thick, o_length) = (o[across + 2] - o[across], o[along + 2] - o[along]);
        let mut uneven = (o[along + 2] - b[along + 2]).abs();
        if w > h {
            // piles may be level at either end, but shelves only at the foot
            uneven = uneven.min((o[along] - b[along]).abs());
        }
        let gap = (b[across] - o[across + 2]).max(o[across] - b[across + 2]);
        o_length > 1.5 * o_thick
            && o_length > 0.7 * length
            && length > 0.7 * o_length
            && uneven < 0.08 * length
            && gap > -0.5 * thick.min(o_thick)
            && gap < thick.max(o_thick)
    })
}

/// Settle on one box per book from several looks at the same image.
///
/// Each view is the part of the image it covered, and its finds. Books that enough
/// views agree on come first. They then vouch for faint finds in line with them,
/// which fill the gaps in a shelf or pile. Text counts in a box's favour; a weak
/// box with no text and nothing in line is dropped. `cuts` are the least scores,
/// which depend on the detector.
pub fn combine_boxes(views: &[(Rect, Vec<Find>)], lines: &[Line], cuts: Cuts) -> Vec<Rect> {
    let Cuts {
        sure,
        mut likely,
        mut faint,
        alone,
    } = cuts;
    if views.len() == 1 {
        // one look has nothing to back it up
        (likely, faint) = (alone, alone);
    }
    struct Candidate {
        bbox: Rect,
        raw: f64,
        text: bool,
        score: f64,
    }
    let mut boxes: Vec<Candidate> = merge_views(views)
        .into_iter()
        .map(|Find { bbox, score: raw }| {
            let text = lettered(bbox, lines);
            Candidate {
                bbox,
                raw,
                text,
                score: raw + if text { 0.05 } else { 0.0 },
            }
        })
        .collect();
    boxes.sort_by(|a, b| order(b.raw, a.raw));
    // A box round two or more much smaller, likelier ones is a shelf or a pile. If
    // it is the likelier, it is a cover, and they are parts of its picture.
    let single: Vec<bool> = boxes
        .iter()
        .map(|b| {
            let inside = |f: &&Candidate| {
                f.score >= likely
                    && common(b.bbox, f.bbox) > 0.8 * area(f.bbox)
                    && area(f.bbox) < 0.6 * area(b.bbox)
                    && f.raw > b.raw
            };
            boxes.iter().filter(inside).count() < 2
        })
        .collect();
    let mut kept: Vec<usize> = Vec::new();
    let free = |kept: &[usize], i: usize, most: f64| {
        let b = boxes[i].bbox;
        kept.iter()
            .map(|&k| boxes[k].bbox)
            .all(|o| common(b, o) <= most * area(b).min(area(o)))
    };
    for i in 0..boxes.len() {
        if boxes[i].score >= likely && single[i] && free(&kept, i, 0.5) {
            kept.push(i);
        }
    }
    loop {
        // each book added can vouch for the next one along
        let before = kept.len();
        for i in 0..boxes.len() {
            if !kept.contains(&i)
                && single[i]
                && boxes[i].score >= faint
                && free(&kept, i, 0.4)
                && in_line(boxes[i].bbox, kept.iter().map(|&k| boxes[k].bbox))
            {
                kept.push(i);
            }
        }
        if kept.len() == before {
            break;
        }
    }
    let supported = |i: usize| {
        let others = kept.iter().filter(|&&k| k != i).map(|&k| boxes[k].bbox);
        boxes[i].text || boxes[i].raw >= sure || in_line(boxes[i].bbox, others)
    };
    kept.iter()
        .filter(|&&i| supported(i))
        .map(|&i| boxes[i].bbox)
        .collect()
}

/// Part level lines that run on from one standing book to the next, as when the same author is at
/// the same height on both. There must be a gap between words at every boundary: lettering shared
/// by a whole set takes no notice of them.
pub fn part_lines(lines: Vec<Line>, boxes: &[Rect]) -> Vec<Line> {
    let part = |line: &Line| -> Option<Vec<Line>> {
        let ([x1, y1, x2, y2], (_, y)) = (line.bbox, line.centre());
        let middle = |b: &Rect| (b[0] + b[2]) / 2.0;
        let mut over: Vec<&Rect> = boxes
            .iter()
            .filter(|b| b[3] - b[1] > 1.5 * (b[2] - b[0]) && b[1] < y && y < b[3])
            .filter(|b| x1 < middle(b) && middle(b) < x2)
            .collect();
        if line.vertical() || over.len() < 2 {
            return None;
        }
        over.sort_by(|a, b| order(a[0], b[0]));
        let text: Vec<char> = line.text.chars().collect();
        let letter = (x2 - x1) / text.len() as f64;
        let mut cuts = Vec::new();
        for pair in over.windows(2) {
            let boundary = (pair[0][2] + pair[1][0]) / 2.0;
            let off = |&i: &usize| (x1 + (i as f64 + 0.5) * letter - boundary).abs();
            let gap = (0..text.len())
                .filter(|&i| text[i] == ' ')
                .min_by(|a, b| order(off(a), off(b)))?;
            if off(&gap) > letter {
                return None;
            }
            cuts.push(gap);
        }
        let starts = std::iter::once(0).chain(cuts.iter().map(|&i| i + 1));
        let ends = cuts.iter().copied().chain([text.len()]);
        starts
            .zip(ends)
            .map(|(start, end)| {
                let words = text.get(start..end).filter(|w| !w.is_empty())?;
                let (left, right) = (x1 + start as f64 * letter, x1 + end as f64 * letter);
                Some(Line {
                    text: words.iter().collect(),
                    bbox: [left, y1, right, y2],
                    ..line.clone()
                })
            })
            .collect()
    };
    lines
        .into_iter()
        .flat_map(|line| part(&line).unwrap_or_else(|| vec![line]))
        .collect()
}

/// Give text cut through by the top or bottom of a front cover's box back
/// to that cover, growing the box. Returns the lines that remain loose.
fn adopt(loose: Vec<Line>, regions: &mut [Region]) -> Vec<Line> {
    let mut rest = Vec::new();
    for line in loose {
        let [x1, y1, x2, y2] = line.bbox;
        let home = regions
            .iter_mut()
            .filter(|region| {
                let [a1, b1, a2, b2] = region.bbox;
                let cover = region.lines.len() >= 2
                    && !region.lines.iter().any(Line::vertical)
                    && b2 - b1 > 0.9 * (a2 - a1);
                let inside = (x2.min(a2) - x1.max(a1)) / (x2 - x1).max(1e-6);
                cover
                    && !line.vertical()
                    && inside > 0.9
                    && ((y1 < b2 && b2 < y2) || (y1 < b1 && b1 < y2))
            })
            .min_by(|r, s| {
                let off = |b: Rect| ((x1 + x2) - (b[0] + b[2])).abs();
                order(off(r.bbox), off(s.bbox))
            });
        match home {
            Some(home) => {
                home.bbox = around(home.bbox, line.bbox);
                home.lines.push(line);
            }
            None => rest.push(line),
        }
    }
    rest
}

/// Whether an upright box is too thin to be round a run of spines.
fn slim(b: Rect) -> bool {
    b[2] - b[0] <= 0.3 * (b[3] - b[1])
}

/// Whether text without a box is where a book could be: touching one, beside a spine and level
/// with it, or written across a cover that stands on the same shelf. In a photo of a bookcase,
/// other text is on a poster or a label; in one of covers alone it may be on one more cover.
fn among(text: Rect, books: &[Rect]) -> bool {
    let spine = |b: &Rect| {
        let (w, h) = (b[2] - b[0], b[3] - b[1]);
        w.max(h) > 1.5 * w.min(h)
    };
    // Next to a spine, level with it, no further away than `reach` of its thickness and length.
    let near = |b: &Rect, across: usize, reach: [f64; 2]| {
        let along = 1 - across;
        let (thick, length) = (b[across + 2] - b[across], b[along + 2] - b[along]);
        let level = text[along + 2].min(b[along + 2]) - text[along].max(b[along]);
        let gap = (text[across] - b[across + 2]).max(b[across] - text[across + 2]);
        length > 1.5 * thick
            && level > 0.7 * (text[along + 2] - text[along])
            && gap < reach[0] * thick + reach[1] * length
    };
    let flat = text[2] - text[0] > text[3] - text[1];
    !books.iter().any(spine)
        || books.iter().any(|b| {
            common(text, *b) > 0.0
                || near(b, usize::from(flat), [1.5, 0.0])
                || (flat && near(b, 0, [0.0, 0.8]))
        })
}

/// Assign text to detected books; cluster whatever falls outside them.
pub fn group_lines(lines: Vec<Line>, boxes: Vec<Rect>) -> Vec<Region> {
    let mut inside: Vec<(usize, Vec<Line>)> = Vec::new(); // in order of their first line
    let mut loose: Vec<Line> = Vec::new();
    let mut used = vec![false; boxes.len()];
    for line in lines {
        // Upright boxes round leaning spines overlap the neighbouring books, so
        // leaning text is grouped by its own direction instead.
        let (cx, cy) = line.centre();
        let hits: Vec<usize> = (0..boxes.len())
            .filter(|&i| {
                let [x1, y1, x2, y2] = boxes[i];
                x1 <= cx && cx <= x2 && y1 <= cy && cy <= y2
            })
            .collect();
        hits.iter().for_each(|&i| used[i] = true);
        let leaning = line.vertical() && line.slanted();
        let smallest = hits
            .into_iter()
            .min_by(|&i, &j| order(area(boxes[i]), area(boxes[j])));
        match smallest {
            Some(home) if !leaning => match inside.iter_mut().find(|(i, _)| *i == home) {
                Some((_, members)) => members.push(line),
                None => inside.push((home, vec![line])),
            },
            _ => loose.push(line),
        }
    }

    let unused = (0..boxes.len()).filter(|&i| !used[i]);
    let mut regions: Vec<Region> = unused.map(|i| Region::new(boxes[i], Vec::new())).collect();
    let mut taken = vec![false; boxes.len()];
    for (i, members) in inside {
        taken[i] = true;
        let [x1, y1, x2, y2] = boxes[i];
        let chars = |l: &Line| l.text.chars().count();
        let all: usize = members.iter().map(chars).sum();
        let vertical: usize = members.iter().filter(|l| l.vertical()).map(chars).sum();
        let sideways = vertical as f64 > 0.6 * all as f64;
        // The detector often draws one box round a run of spines: split it.
        if sideways && !slim(boxes[i]) {
            let columns = cluster(members.clone(), same_spine);
            // Spines are far higher than thick; otherwise it is one book lying flat, with its
            // text across it.
            let thick = (x2 - x1) / columns.len() as f64;
            if columns.len() > 1 && thick < 0.5 * (y2 - y1) {
                regions.extend(columns.into_iter().map(|c| Region::new(bounds(&c), c)));
                continue;
            }
        }
        regions.push(Region::new(boxes[i], members));
    }
    let clusters = cluster(adopt(loose, &mut regions), near);
    // Leaning text that fits just one free box, alone, is on that book.
    let fits: Vec<Vec<usize>> = clusters
        .iter()
        .map(|c| {
            let b = bounds(c);
            let fit = |&i: &usize| {
                !taken[i] && shared(boxes[i], b) > 0.7 && area(b) < 1.2 * area(boxes[i])
            };
            (0..boxes.len()).filter(fit).collect()
        })
        .collect();
    let claims = |i: usize| fits.iter().flatten().filter(|&&f| f == i).count();
    let mut homes: Vec<(usize, Region)> = Vec::new();
    for (cluster, fit) in clusters.into_iter().zip(&fits) {
        match fit[..] {
            // Two lines of a title side by side come as two clusters, but a slim box is one book.
            [i] if used[i] && (claims(i) == 1 || slim(boxes[i])) => {
                match homes.iter_mut().find(|(home, _)| *home == i) {
                    Some((_, region)) => region.lines.extend(cluster),
                    None => homes.push((i, Region::new(boxes[i], cluster))),
                }
            }
            _ => {
                let around = bounds(&cluster);
                if among(around, &boxes) {
                    regions.push(Region::new(around, cluster));
                }
            }
        }
    }
    regions.extend(homes.into_iter().map(|(_, region)| region));
    for r in &mut regions {
        r.lines
            .sort_by(|a, b| order(a.bbox[1], b.bbox[1]).then(order(a.bbox[0], b.bbox[0])));
    }
    regions
}

/// Level rows of four or more small level titles, as on the spines of a set.
/// Each row holds one box per title, left to right.
pub fn title_rows(lines: &[Line]) -> Vec<Vec<Rect>> {
    let mut level: Vec<&Line> = lines
        .iter()
        .filter(|l| !l.vertical() && l.text.chars().filter(|&c| is_alnum(c)).count() >= 2)
        .collect();
    level.sort_by(|a, b| order(a.bbox[0], b.bbox[0]));
    let mut titles: Vec<(Rect, f64)> = Vec::new(); // box, height of one line
    for line in level {
        let (b, high) = (line.bbox, line.bbox[3] - line.bbox[1]);
        // lines of one title are stacked
        let stacked = titles.iter_mut().find(|(o, height)| {
            let (w, other_w) = (b[2] - b[0], o[2] - o[0]);
            let (narrow, wide) = (w.min(other_w), w.max(other_w));
            let ratio = high / height.max(1e-6);
            b[2].min(o[2]) - b[0].max(o[0]) > 0.5 * narrow
                && wide < 3.0 * narrow
                && b[1].max(o[1]) - b[3].min(o[3]) < 0.7 * high.min(*height)
                && 0.6 < ratio
                && ratio < 1.7
        });
        match stacked {
            Some((other, _)) => *other = around(*other, b),
            None => titles.push((b, high)),
        }
    }
    titles.sort_by(|a, b| order(a.0[0], b.0[0]));
    let mut rows: Vec<Vec<(Rect, f64)>> = Vec::new();
    for (b, high) in titles {
        let mut nearest: Option<(f64, usize)> = None;
        for (i, row) in rows.iter().enumerate() {
            let (last, height) = row[row.len() - 1];
            let step = (b[0] + b[2] - last[0] - last[2]) / 2.0;
            let wide = (b[2] - b[0]).max(last[2] - last[0]);
            let level = b[3].min(last[3]) - b[1].max(last[1]);
            let ratio = high / height.max(1e-6);
            if b[0] > last[2] - 0.1 * wide
                && step < 4.0 * wide
                && 0.5 < ratio
                && ratio < 2.0
                && level > 0.5 * (b[3] - b[1]).min(last[3] - last[1])
                && nearest.is_none_or(|(least, _)| step < least)
            {
                nearest = Some((step, i));
            }
        }
        match nearest {
            Some((_, i)) => rows[i].push((b, high)),
            None => rows.push(vec![(b, high)]),
        }
    }
    rows.retain(|row| row.len() >= 4);
    rows.into_iter()
        .map(|row| row.into_iter().map(|(b, _)| b).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, x: f64, y: f64, w: f64, h: f64) -> Line {
        Line::from_box(text, x, y, w, h)
    }

    /// Sideways text whose reading direction is `degrees` from horizontal.
    fn leaning(text: &str, cx: f64, cy: f64, length: f64, size: f64, degrees: f64) -> Line {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let (ux, uy) = (cos * length / 2.0, sin * length / 2.0);
        let (vx, vy) = (sin * size / 2.0, -cos * size / 2.0);
        Line::from_quad(
            text,
            [
                [cx - ux - vx, cy - uy - vy],
                [cx - ux + vx, cy - uy + vy],
                [cx + ux + vx, cy + uy + vy],
                [cx + ux - vx, cy + uy - vy],
            ],
        )
    }

    /// The texts on each book that has any.
    fn texts(lines: &[Line], boxes: &[Rect]) -> Vec<Vec<String>> {
        let mut books: Vec<Vec<String>> = group_lines(lines.to_vec(), boxes.to_vec())
            .into_iter()
            .filter(|r| !r.lines.is_empty())
            .map(|r| r.lines.into_iter().map(|l| l.text).collect())
            .collect();
        books.iter_mut().for_each(|b| b.sort());
        books.sort();
        books
    }

    fn after(before: &[(&str, f64, f64)], again: &[(&str, f64, f64)]) -> Vec<String> {
        // Each is a text, its score and where it starts on a level spine, at 10 a letter.
        let lines = |of: &[(&str, f64, f64)], size: f64| -> Vec<(Line, f64)> {
            of.iter()
                .map(|&(t, score, x)| (line(t, x, 10.0, 10.0 * t.len() as f64, size), score))
                .collect()
        };
        let mut found = reread(lines(before, 20.0), lines(again, 45.0), vec![]);
        assert!(before.is_empty() || found.iter().all(|l| l.size <= 20.0 || l.bbox[0] >= 500.0));
        found.sort_by(|a, b| order(a.bbox[0], b.bbox[0]));
        found.into_iter().map(|l| l.text).collect()
    }

    #[test]
    fn second_look_replaces_only_what_it_reads_more_fully() {
        // More of the title, though its box is far thicker.
        assert_eq!(
            after(&[("BRINGER", 0.9, 40.0)], &[("OATHBRINGER", 0.99, 0.0)]),
            ["OATHBRINGER"]
        );
        // Another version of the same is no second title.
        assert_eq!(
            after(
                &[("SDRENT's SHADOW", 0.8, 0.0)],
                &[("SDONTNI's SADOW", 0.8, 0.0)]
            ),
            ["SDRENT's SHADOW"]
        );
        // Two lines run together say no more than the two.
        let two = [("MICHAEL VEY", 0.95, 0.0), ("RICHARD", 0.95, 120.0)];
        assert_eq!(
            after(&two, &[("MCHAEL VEYRICHARD", 0.9, 0.0)]),
            ["MICHAEL VEY", "RICHARD"]
        );
    }

    #[test]
    fn second_look_adds_what_was_missed() {
        let author = [("SANDERSON", 0.99, 0.0)];
        assert_eq!(
            after(&author, &[("MISTBORN", 0.98, 500.0)]),
            ["SANDERSON", "MISTBORN"]
        );
        assert_eq!(after(&author, &[("NISTRN", 0.65, 500.0)]), ["SANDERSON"]); // too unsure
        assert_eq!(after(&[], &[("NISTRN", 0.65, 500.0)]), ["NISTRN"]); // better than nothing
        assert_eq!(after(&author, &[]), ["SANDERSON"]);
    }

    /// Text down a spine 30 wide that stands at 0: where it starts, at 20 a letter.
    fn down(text: &str, y: f64) -> Line {
        Line {
            direction: (0.0, 1.0),
            size: 30.0,
            ..line(text, 0.0, y, 30.0, 20.0 * text.len() as f64)
        }
    }

    #[test]
    fn piece_that_seems_to_run_the_other_way_gives_way_to_the_word() {
        let read = |piece: &str| {
            let before = vec![
                (line(piece, 0.0, 0.0, 30.0, 40.0), 1.0),
                (down("EPER", 40.0), 1.0),
            ];
            let found = reread(before, vec![(down("KEEPER", 0.0), 1.0)], vec![]);
            found.into_iter().map(|l| l.text).collect::<Vec<_>>()
        };
        assert_eq!(read("KE"), ["KEEPER"]);
        assert_eq!(read("10"), ["10", "EPER"]); // may be the number of the volume
    }

    #[test]
    fn spare_lines_only_fill_gaps() {
        let title = || vec![(down("KEEPR", 0.0), 0.8)];
        let texts = |lines: Vec<Line>| lines.into_iter().map(|l| l.text).collect::<Vec<_>>();
        let spare = || vec![(down("KEEPER", 0.0), 1.0), (down("MESSENGER", 200.0), 0.9)];
        assert_eq!(
            texts(reread(title(), vec![], spare())),
            ["KEEPR", "MESSENGER"]
        );
        assert_eq!(
            texts(reread(vec![], title(), spare())),
            ["KEEPR", "MESSENGER"]
        );
        let unsure = vec![(down("MESSENGER", 200.0), 0.7)];
        assert_eq!(texts(reread(title(), vec![], unsure)), ["KEEPR"]);
    }

    #[test]
    fn line_that_runs_on_to_the_next_book_is_parted() {
        let boxes = [[0.0, 0.0, 95.0, 400.0], [100.0, 0.0, 195.0, 400.0]];
        let parted = |text: &str, x: f64, w: f64, boxes: &[Rect]| -> Vec<(String, Rect)> {
            part_lines(vec![Line::from_box(text, x, 20.0, w, 30.0)], boxes)
                .into_iter()
                .map(|l| (l.text, l.bbox))
                .collect()
        };
        assert_eq!(
            parted("SANDERSON SANDERSON", 2.0, 190.0, &boxes),
            [
                ("SANDERSON".to_string(), [2.0, 20.0, 92.0, 50.0]),
                ("SANDERSON".to_string(), [102.0, 20.0, 192.0, 50.0]),
            ]
        );
        // Lettering across a set has its gaps anywhere, or none.
        for text in ["THE GREATER SAGA OF", "WHEELOFTIME"] {
            assert_eq!(parted(text, 2.0, 190.0, &boxes).len(), 1, "{text}");
        }
        // One book's own two words, and a cover, which isn't a standing spine.
        assert_eq!(parted("GEORGE ELIOT", 2.0, 90.0, &boxes).len(), 1);
        let covers = [[0.0, 0.0, 95.0, 100.0], [100.0, 0.0, 195.0, 100.0]];
        assert_eq!(parted("SANDERSON SANDERSON", 2.0, 190.0, &covers).len(), 1);
    }

    #[test]
    fn two_leaning_lines_of_one_title_stay_together() {
        let lines = vec![
            leaning("THE MARK", 42.0, 150.0, 110.0, 18.0, 84.0),
            leaning("OF ATHENA", 18.0, 160.0, 110.0, 18.0, 84.0),
        ];
        let bbox = [0.0, 0.0, 60.0, 275.0];
        let regions = group_lines(lines, vec![bbox]);
        assert_eq!(regions.len(), 1, "{regions:?}");
        assert_eq!((regions[0].bbox, regions[0].lines.len()), (bbox, 2));
    }

    #[test]
    fn book_lying_flat_with_text_across_it_is_not_split() {
        let across = |text: &str, x: f64| {
            let quad = [[x + 20.0, 10.0], [x + 20.0, 65.0], [x, 65.0], [x, 10.0]];
            Line::from_quad(text, quad)
        };
        let lines = vec![
            across("FIRES", 60.0),
            across("HEAVEN", 85.0),
            across("Robert", 110.0),
            across("Jordan", 135.0),
        ];
        let bbox = [0.0, 0.0, 246.0, 75.0];
        let regions = group_lines(lines, vec![bbox]);
        assert_eq!(regions.len(), 1, "{regions:?}");
        assert_eq!((regions[0].bbox, regions[0].lines.len()), (bbox, 4));
    }

    #[test]
    fn adjacent_upright_spines_are_split() {
        let lines = [
            line("DUNE", 10.0, 10.0, 30.0, 100.0),
            line("HERBERT", 10.0, 150.0, 30.0, 120.0),
            line("EMMA", 60.0, 10.0, 30.0, 100.0),
            line("AUSTEN", 60.0, 150.0, 30.0, 120.0),
        ];
        let want = [["AUSTEN", "EMMA"], ["DUNE", "HERBERT"]];
        assert_eq!(texts(&lines, &[[0.0, 0.0, 100.0, 300.0]]), want); // one box for both
        assert_eq!(texts(&lines, &[]), want); // nothing detected
    }

    #[test]
    fn leaning_spines_are_split() {
        // Two parallel spines at 75 degrees whose upright boxes overlap.
        let (sin, cos) = 75f64.to_radians().sin_cos();
        let mut lines = Vec::new();
        for (x, title, author) in [(100.0, "DUNE", "HERBERT"), (150.0, "EMMA", "AUSTEN")] {
            lines.push(leaning(title, x, 100.0, 120.0, 30.0, 75.0));
            lines.push(leaning(
                author,
                x + 160.0 * cos,
                100.0 + 160.0 * sin,
                120.0,
                30.0,
                75.0,
            ));
        }
        let want = [["AUSTEN", "EMMA"], ["DUNE", "HERBERT"]];
        assert_eq!(texts(&lines, &[[0.0, 0.0, 300.0, 350.0]]), want);
    }

    #[test]
    fn leaning_text_keeps_the_box_round_its_book() {
        let bbox = [95.0, 20.0, 175.0, 420.0];
        let regions = group_lines(
            vec![leaning("BEYONDERS", 120.0, 120.0, 200.0, 30.0, 82.0)],
            vec![bbox],
        );
        assert_eq!(regions.iter().map(|r| r.bbox).collect::<Vec<_>>(), [bbox]);
    }

    #[test]
    fn cover_text_stays_together() {
        let lines = [
            line("DUNE", 50.0, 50.0, 200.0, 60.0),
            line("FRANK HERBERT", 50.0, 400.0, 200.0, 30.0),
        ];
        assert_eq!(
            texts(&lines, &[[0.0, 0.0, 300.0, 500.0]]),
            [["DUNE", "FRANK HERBERT"]]
        );
    }

    #[test]
    fn undetected_cover_with_distant_author() {
        let lines = [
            line("HOBBIT", 317.0, 86.0, 359.0, 104.0),
            line("J.R.R. TOLKIEN", 305.0, 546.0, 399.0, 66.0),
        ];
        assert_eq!(texts(&lines, &[]), [["HOBBIT", "J.R.R. TOLKIEN"]]);
    }

    #[test]
    fn text_away_from_all_books_is_dropped() {
        let shelf = [[100.0, 100.0, 140.0, 400.0], [140.0, 100.0, 180.0, 400.0]];
        let kept = |text| !texts(&[text], &shelf).concat().is_empty();
        // on a cover further along the shelf, on a poster, and on a label under the shelf
        assert!(kept(line("EMINENCE", 300.0, 300.0, 120.0, 30.0)));
        assert!(!kept(line("METALLICA", 700.0, 300.0, 120.0, 30.0)));
        assert!(!kept(line("EPSON", 100.0, 500.0, 120.0, 30.0)));
        // on a spine beside them, and too far along
        assert!(kept(line("PERSUASION", 190.0, 150.0, 20.0, 200.0)));
        assert!(!kept(line("PERSUASION", 400.0, 150.0, 20.0, 200.0)));
    }

    #[test]
    fn text_on_the_edge_of_a_cover_is_kept() {
        let lines = [
            line("PAINTER", 170.0, 60.0, 140.0, 50.0),
            line("BRANDON", 150.0, 420.0, 180.0, 45.0),
            line("SANDERSON", 130.0, 465.0, 220.0, 48.0),
            line("SOMETHING ELSE", 130.0, 600.0, 220.0, 48.0),
        ];
        let want = [
            vec!["BRANDON", "PAINTER", "SANDERSON"],
            vec!["SOMETHING ELSE"],
        ];
        assert_eq!(texts(&lines, &[[0.0, 0.0, 360.0, 482.0]]), want);
    }

    #[test]
    fn text_on_the_edge_of_a_spine_is_not_taken() {
        let lines = [
            line("DUNE HERBERT", 10.0, 10.0, 30.0, 200.0),
            line("OTHER", 0.0, 294.0, 50.0, 20.0),
        ];
        assert_eq!(
            texts(&lines, &[[0.0, 0.0, 50.0, 300.0]]),
            [["DUNE HERBERT"], ["OTHER"]]
        );
    }

    #[test]
    fn stacked_letters_become_words() {
        let column = |word: &str, x: f64, y: f64, size: f64| -> Vec<(String, [[f64; 2]; 4])> {
            let quad = |i: usize| {
                let y = y + i as f64 * size * 1.4;
                [[x, y], [x + size, y], [x + size, y + size], [x, y + size]]
            };
            word.chars()
                .enumerate()
                .map(|(i, c)| (c.to_string(), quad(i)))
                .collect()
        };
        let pieces = [
            column("DUNE", 10.0, 0.0, 40.0),
            column("EMMA", 100.0, 0.0, 40.0),
            column("AUSTEN", 105.0, 270.0, 22.0),
        ];
        let mut found: Vec<String> = join_letters(&pieces.concat())
            .into_iter()
            .map(|l| l.text)
            .collect();
        found.sort();
        assert_eq!(found, ["AUSTEN", "DUNE", "EMMA"]);
        assert_eq!(join_letters(&column("1234", 10.0, 0.0, 40.0)), []); // volume numbers in a stack
    }

    #[test]
    fn repeat_readings_keep_the_fullest() {
        let full = line("CYBER CRIME", 10.0, 10.0, 30.0, 200.0);
        let part = line("CRIME", 11.0, 100.0, 29.0, 110.0);
        assert_eq!(
            merge_lines(vec![(part, 0.99), (full.clone(), 0.95)]),
            [full]
        );
    }

    #[test]
    fn small_label_does_not_hide_title() {
        let title = line("HOBBIT", 317.0, 86.0, 359.0, 104.0);
        let label = line("31143010068998", 577.0, 85.0, 102.0, 20.0);
        assert_eq!(merge_lines(vec![(title, 0.99), (label, 0.99)]).len(), 2);
    }

    const PHOTO: Rect = [0.0, 0.0, 1000.0, 1000.0];

    fn find(b: [f64; 4], score: f64) -> Find {
        Find { bbox: b, score }
    }

    fn combine(views: &[(Rect, &[Find])], lines: &[Line]) -> Vec<Rect> {
        let views: Vec<_> = views
            .iter()
            .map(|(seen, finds)| (*seen, finds.to_vec()))
            .collect();
        let boxes = combine_boxes(&views, lines, GENERAL_CUTS);
        boxes
            .into_iter()
            .map(|b| b.map(f64::round_ties_even))
            .collect()
    }

    /// What is kept when two views agree on everything.
    fn twice(finds: &[Find], lines: &[Line]) -> Vec<Rect> {
        let mut boxes = combine(&[(PHOTO, finds), (PHOTO, finds)], lines);
        boxes.sort_by(|a, b| a.partial_cmp(b).unwrap());
        boxes
    }

    fn boxes(finds: &[Find]) -> Vec<Rect> {
        finds.iter().map(|f| f.bbox).collect()
    }

    const SPINE: Rect = [100.0, 100.0, 140.0, 400.0];

    #[test]
    fn views_of_one_book_are_averaged_towards_the_surest() {
        let (faint, sure) = (
            [find(SPINE, 0.2)],
            [find([104.0, 100.0, 144.0, 400.0], 0.6)],
        );
        let got = combine(&[(PHOTO, &faint), ([0.0, 0.0, 500.0, 500.0], &sure)], &[]);
        assert_eq!(got, [[103.0, 100.0, 143.0, 400.0]]);
    }

    #[test]
    fn box_round_several_books_is_dropped() {
        let spines = [100.0, 140.0, 180.0].map(|x| find([x, 100.0, x + 40.0, 400.0], 0.5));
        let shelf = find([95.0, 95.0, 225.0, 405.0], 0.4);
        assert_eq!(
            combine(&[(PHOTO, &[&[shelf], &spines[..]].concat())], &[]),
            boxes(&spines)
        );
    }

    #[test]
    fn cover_wins_over_less_likely_pieces_of_its_picture() {
        let cover = find([100.0, 100.0, 400.0, 550.0], 0.42);
        let pieces = [110.0, 200.0, 300.0].map(|x| find([x, 110.0, x + 60.0, 380.0], 0.4));
        let title = line("YUMI", 115.0, 150.0, 50.0, 20.0); // text in a piece doesn't put it first
        assert_eq!(
            combine(&[(PHOTO, &[&[cover], &pieces[..]].concat())], &[title]),
            [cover.bbox]
        );
    }

    #[test]
    fn least_scores_depend_on_the_detector() {
        let views = [(PHOTO, vec![find(SPINE, 0.3)])];
        assert_eq!(combine_boxes(&views, &[], GENERAL_CUTS).len(), 1);
        assert_eq!(combine_boxes(&views, &[], TRAINED_CUTS).len(), 0);
    }

    #[test]
    fn find_that_other_views_missed_needs_to_be_strong() {
        let with = |score| {
            let found = [find(SPINE, score)];
            let tiles: [(Rect, &[Find]); 2] = [
                ([0.0, 0.0, 500.0, 500.0], &[]),
                ([0.0, 0.0, 400.0, 500.0], &[]),
            ];
            combine(&[(PHOTO, &found[..]), tiles[0], tiles[1]], &[]).len()
        };
        assert_eq!((with(0.3), with(0.9)), (0, 1));
    }

    #[test]
    fn views_that_could_not_see_the_book_do_not_count_against_it() {
        let found = [find(SPINE, 0.3)];
        let elsewhere = [[500.0, 0.0, 1000.0, 500.0], [0.0, 500.0, 500.0, 1000.0]];
        assert_eq!(
            combine(
                &[(PHOTO, &found), (elsewhere[0], &[]), (elsewhere[1], &[])],
                &[]
            )
            .len(),
            1
        );
    }

    #[test]
    fn tile_holding_part_of_a_cover_does_not_shrink_it() {
        let cover = [find([100.0, 100.0, 500.0, 700.0], 0.5)];
        let part = [find([100.0, 210.0, 500.0, 700.0], 0.9)];
        let got = combine(&[(PHOTO, &cover), ([0.0, 200.0, 600.0, 800.0], &part)], &[]);
        assert_eq!(got, boxes(&cover));
    }

    #[test]
    fn piece_of_a_book_is_dropped() {
        let finds = [find(SPINE, 0.8), find([102.0, 250.0, 138.0, 400.0], 0.4)];
        assert_eq!(combine(&[(PHOTO, &finds)], &[]), [SPINE]);
    }

    #[test]
    fn books_in_a_row_vouch_for_faint_ones_between_and_beyond() {
        let row = [
            find(SPINE, 0.6),
            find([140.0, 110.0, 180.0, 402.0], 0.06),
            find([180.0, 100.0, 220.0, 401.0], 0.06),
        ];
        assert_eq!(twice(&row, &[]), boxes(&row));
    }

    #[test]
    fn books_in_a_pile_vouch_for_faint_ones() {
        let pile = [
            find([100.0, 100.0, 400.0, 140.0], 0.6),
            find([102.0, 140.0, 380.0, 175.0], 0.06),
        ];
        assert_eq!(twice(&pile, &[]), boxes(&pile));
    }

    #[test]
    fn faint_finds_out_of_line_are_dropped() {
        for other in [
            [140.0, 180.0, 180.0, 480.0], // stands lower than the shelf
            [300.0, 100.0, 340.0, 400.0], // too far away
            [140.0, 300.0, 180.0, 400.0], // much shorter
        ] {
            assert_eq!(twice(&[find(SPINE, 0.6), find(other, 0.06)], &[]), [SPINE]);
        }
    }

    #[test]
    fn faint_finds_cannot_vouch_for_each_other() {
        let vent =
            [100.0, 120.0, 140.0, 160.0, 180.0].map(|x| find([x, 100.0, x + 20.0, 200.0], 0.08));
        assert!(twice(&vent, &[]).is_empty()); // a wall vent
    }

    #[test]
    fn faint_find_does_not_push_out_a_book() {
        let row = [find(SPINE, 0.6), find([140.0, 100.0, 200.0, 400.0], 0.4)];
        let faint = find([125.0, 100.0, 165.0, 400.0], 0.11);
        assert_eq!(twice(&[row[0], row[1], faint], &[]), boxes(&row));
    }

    #[test]
    fn weak_box_on_its_own_needs_text() {
        let weak = [find(SPINE, 0.15)];
        assert!(twice(&weak, &[]).is_empty());
        assert_eq!(
            twice(&weak, &[line("DUNE", 105.0, 150.0, 30.0, 120.0)]),
            [SPINE]
        );
        assert!(twice(&weak, &[line("DUNE", 60.0, 150.0, 120.0, 30.0)]).is_empty()); // runs off the box
    }

    #[test]
    fn nothing_found() {
        assert!(combine(&[(PHOTO, &[])], &[]).is_empty());
    }
}
