//! Telling the volumes of a series apart in a row of similar spines.

use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

use bookspotter_core::blurbs::without_blurbs;
use bookspotter_core::grouping::overlap;
use bookspotter_core::matching::{STOPWORDS, is_alpha, line_words, words};
use bookspotter_core::{Book, Found, Rect, Tint, fuzz, round_to, sum_floats};
use indexmap::IndexMap;
use regex::Regex;

use crate::catalogue::length;
use crate::numbered;
use crate::{Catalogue, Scene};

/// A value for each spine and volume.
type Table = Vec<Vec<f64>>;

/// Where a box has its near and far side along the row, and then across it. Upright
/// books stand from left to right, others lie in a pile.
pub fn axes(upright: bool) -> (usize, usize, usize, usize) {
    if upright { (0, 2, 1, 3) } else { (1, 3, 0, 2) }
}

fn median(values: impl Iterator<Item = f64>) -> f64 {
    let mut values: Vec<f64> = values.collect();
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        (values[half - 1] + values[half]) / 2.0
    }
}

/// Split books into unbroken rows (or flat stacks), in shelf order, and say whether
/// they stand upright. A book is its number and its box.
pub fn rows(members: &[(usize, Rect)]) -> (Vec<Vec<usize>>, bool) {
    if members.is_empty() {
        return (Vec::new(), true);
    }
    let total = |a: usize, b: usize| {
        sum_floats(&members.iter().map(|(_, r)| r[b] - r[a]).collect::<Vec<_>>())
    };
    let upright = total(1, 3) >= total(0, 2);
    let (lo, hi, s1, s2) = axes(upright);
    let thick = median(members.iter().map(|(_, b)| b[hi] - b[lo]));
    let mut order: Vec<&(usize, Rect)> = members.iter().collect();
    order.sort_by(|(_, a), (_, b)| (a[lo] + a[hi]).total_cmp(&(b[lo] + b[hi])));
    let mut rows: Vec<Vec<&(usize, Rect)>> = Vec::new();
    for item in order {
        let b = item.1;
        let follows = |row: &&mut Vec<&(usize, Rect)>| {
            let last = row[row.len() - 1].1;
            overlap(b[s1], b[s2], last[s1], last[s2]) > 0.4 && b[lo] - last[hi] < 1.6 * thick
        };
        match rows.iter_mut().find(follows) {
            Some(row) => {
                let last = row[row.len() - 1].1;
                // Two boxes on one spine count once.
                if (b[lo] + b[hi]) / 2.0 - (last[lo] + last[hi]) / 2.0 > 0.4 * thick {
                    row.push(item);
                }
            }
            None => rows.push(vec![item]),
        }
    }
    (
        rows.into_iter()
            .map(|row| row.into_iter().map(|(i, _)| *i).collect())
            .collect(),
        upright,
    )
}

/// Decide which volume each guess in a row is. `volumes` are the series' books by
/// number, in the catalogue's order.
pub fn fit(
    library: &dyn Catalogue,
    key: &str,
    row: &[usize],
    upright: bool,
    volumes: &IndexMap<i64, Book>,
    out: &mut [Found],
    scene: Option<&dyn Scene>,
) {
    let mut numbers: Vec<i64> = volumes.keys().copied().collect();
    numbers.sort_unstable();
    let mut series = volumes.values().flat_map(|b| &b.series);
    let Some(name) = series.find(|s| s.key == key).map(|s| s.name.as_str()) else {
        return;
    };
    // A spine's box may cover only its lettering; its neighbours show its full height.
    let boxes: Vec<Rect> = row.iter().map(|&i| out[i].0.straight()).collect();
    let (lo, hi, a, b) = axes(upright);
    let (start, end) = (
        median(boxes.iter().map(|r| r[a])),
        median(boxes.iter().map(|r| r[b])),
    );
    // Each with how far it is turned.
    let full: Vec<(Rect, f64)> = boxes
        .iter()
        .zip(row)
        .map(|(r, &i)| {
            let mut full = *r;
            (full[a], full[b]) = (start.min(r[a]), end.max(r[b]));
            (full, out[i].0.lean)
        })
        .collect();

    let (text, seen) = read_titles(name, &numbers, row, volumes, &full, out, scene);
    // Below 0.45, similarity between two words is noise.
    let mut score: Table = text
        .iter()
        .map(|spine| {
            spine
                .iter()
                .map(|t| 3.0 * ((t - 0.45) / 0.55).clamp(0.0, 1.0))
                .collect()
        })
        .collect();
    // The number of the volume, if just one can be read.
    let shown: Vec<Option<usize>> = row
        .iter()
        .map(|&i| {
            let mut shown = numbered::numbers(&out[i].0).into_iter();
            let (Some(n), None) = (shown.next(), shown.next()) else {
                return None;
            };
            numbers.iter().position(|&m| m == n)
        })
        .collect();
    for (score, y) in score.iter_mut().zip(&shown) {
        if let Some(y) = *y {
            score[y] += 3.0;
        }
    }
    let colour = compare_colours(library, &numbers, volumes, &full, scene);
    if let Some(colour) = &colour {
        for (score, colour) in score.iter_mut().flatten().zip(colour.iter().flatten()) {
            *score += colour;
        }
    }

    // People mostly own unbroken runs, so skipping volumes costs a little,
    // unless the shelf shows room for an unread book there.
    let thick = median(boxes.iter().map(|r| r[hi] - r[lo]));
    let steps: Vec<Table> = boxes
        .windows(2)
        .map(|pair| {
            let room = ((pair[1][lo] - pair[0][hi]) / thick)
                .round_ties_even()
                .max(0.0);
            let cost = |m: i64, n: i64| {
                if n > m {
                    -(0.35 * ((n - m - 1) as f64 - room).abs()).min(1.0)
                } else {
                    -1.5
                }
            };
            numbers
                .iter()
                .map(|&m| numbers.iter().map(|&n| cost(m, n)).collect())
                .collect()
        })
        .collect();
    let mut through = best_through(&score, &steps);
    if !upright {
        // Upright books run left to right; a flat stack may run either way.
        let turned: Vec<Table> = steps
            .iter()
            .map(|step| {
                (0..numbers.len())
                    .map(|n| step.iter().map(|from| from[n]).collect())
                    .collect()
            })
            .collect();
        let other = best_through(&score, &turned);
        let best = |t: &Table| {
            t.iter()
                .flatten()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        };
        if best(&other) > best(&through) {
            through = other;
        }
    }
    let order: Vec<usize> = through.iter().map(|t| first_largest(t)).collect();
    let clue = |x: usize, y: usize| {
        text[x][y] >= 0.5 || shown[x] == Some(y) || colour.as_ref().is_some_and(|c| c[x][y] >= 0.3)
    };
    if !order.iter().enumerate().any(|(x, &y)| clue(x, y)) {
        return; // the order says nothing about which volume the row begins with
    }
    let leads: Vec<f64> = through
        .iter()
        .zip(&order)
        .map(|(t, &y)| t[y] - largest_but(t, y))
        .collect();
    if leads.iter().all(|&lead| lead < 0.5) {
        return; // nothing in this row is solid enough to build on
    }

    for (x, &i) in row.iter().enumerate() {
        let y = order[x];
        let (n, lead, read) = (numbers[y], leads[x], text[x][y]);
        let Some(old) = out[i].1.as_mut().filter(|b| b.is_guess()) else {
            continue;
        }; // already confirmed
        let mut clues = Vec::new();
        if shown[x] == Some(y) {
            clues.push("its number is on the spine".into());
        }
        if read >= 0.5 {
            let how = if read >= 0.7 {
                "reads"
            } else {
                "looks faintly"
            };
            clues.push(format!("title {how} like \"{}\"", seen[&(x, y)]));
        }
        if colour.as_ref().is_some_and(|c| c[x][y] >= 0.3) {
            clues.push("colour fits this volume".into());
        }
        clues.push("shelf order".into());
        if lead < 0.1 {
            let rival = numbers[ascending(&through[x])[numbers.len() - 2]];
            clues.push(format!("but #{rival} fits almost as well"));
        }
        let why = format!(
            "#{n} is the best fit in a row of {} from {name} ({})",
            row.len(),
            clues.join(", ")
        );
        let clear = read >= 0.85 && read - largest_but(&text[x], y) > 0.2;
        let (confidence, reason, basis) = if clear {
            (0.88, String::new(), why)
        } else {
            (
                round_to(0.4 + 0.35 * (lead / 1.5).min(1.0), 2),
                why,
                String::new(),
            )
        };
        *old = Book {
            confidence,
            isbn: None,
            reason,
            basis,
            ..volumes[&n].clone()
        };
    }
}

/// How well what is read on each spine fits each volume's own title, 0..1, and the
/// word that does.
fn read_titles(
    name: &str,
    numbers: &[i64],
    row: &[usize],
    volumes: &IndexMap<i64, Book>,
    full: &[(Rect, f64)],
    out: &[Found],
    scene: Option<&dyn Scene>,
) -> (Table, HashMap<(usize, usize), String>) {
    static ASIDE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\(.*?\)").expect("pattern is valid"));
    let mut generic: BTreeSet<String> = words(name).into_iter().collect();
    let authors = volumes.values().flat_map(|b| &b.authors);
    generic.extend(authors.flat_map(|a| words(a)));
    generic.extend(
        STOPWORDS
            .iter()
            .chain(&["book", "volume"])
            .map(|w| w.to_string()),
    );
    let own: Vec<Vec<String>> = numbers
        .iter()
        .map(|n| {
            let title = words(&ASIDE.replace_all(&volumes[n].title, ""));
            title
                .into_iter()
                .filter(|w| !generic.contains(w) && length(w) >= 4)
                .collect()
        })
        .collect();
    generic.retain(|g| length(g) >= 4);

    let mut text = vec![vec![0.0; numbers.len()]; row.len()];
    let mut seen = HashMap::new();
    for (x, &i) in row.iter().enumerate() {
        let mut read = line_words(&without_blurbs(&out[i].0.lines));
        if let Some(scene) = scene {
            let (bbox, lean) = full[x];
            read.extend(scene.zoom(bbox, lean).iter().flat_map(|t| words(t)));
        }
        read.retain(|w| {
            length(w) >= 4
                && is_alpha(w)
                && !generic
                    .iter()
                    .any(|g| fuzz::ratio(w, g) >= 70.0 || g.starts_with(w.as_str()))
        });
        for (y, title) in own.iter().enumerate() {
            for t in title {
                for w in &read {
                    let mut like = fuzz::ratio(t, w) / 100.0;
                    if w.contains(t.as_str())
                        || t.starts_with(w.as_str())
                        || t.ends_with(w.as_str())
                    {
                        // stuck to another word, or cut off
                        let most = length(w) as f64 >= 0.6 * length(t) as f64;
                        like = like.max(if most { 0.9 } else { 0.7 });
                    }
                    if like > text[x][y] {
                        text[x][y] = like;
                        seen.insert((x, y), w.clone());
                    }
                }
            }
        }
    }
    (text, seen)
}

/// How well each spine's colours fit each volume's cover. Compares "bluest of the row"
/// with "bluest of the covers", so that the room's lighting drops out.
fn compare_colours(
    library: &dyn Catalogue,
    numbers: &[i64],
    volumes: &IndexMap<i64, Book>,
    full: &[(Rect, f64)],
    scene: Option<&dyn Scene>,
) -> Option<Table> {
    let scene = scene?;
    let covers = numbers.iter().map(|n| {
        let cover = volumes[n].cover;
        library.cover_look(cover);
        library.cover_tint(cover)
    });
    let (have, covers): (Vec<usize>, Vec<Tint>) = covers
        .enumerate()
        .filter_map(|(y, tint)| Some((y, tint?)))
        .unzip();
    if have.len() < 3 {
        return None;
    }
    let spines: Vec<Tint> = full
        .iter()
        .map(|&(bbox, lean)| scene.tint(bbox, lean))
        .collect::<Option<_>>()?;
    let (spines, covers) = (relative(&spines), relative(&covers));
    let table = spines.iter().map(|p| {
        let near: Vec<f64> = covers
            .iter()
            .map(|q| {
                -p.iter()
                    .zip(q)
                    .map(|(p, q)| (p - q) * (p - q))
                    .sum::<f64>()
                    .sqrt()
            })
            .collect();
        let (mean, spread) = mean_and_spread(&near, sum_by_eights);
        let mut colour = vec![0.0; numbers.len()];
        for (&y, near) in have.iter().zip(&near) {
            colour[y] = 0.35 * (near - mean) / (spread + 1e-6);
        }
        colour
    });
    Some(table.collect())
}

/// Each measure as its distance from the average, in typical distances.
fn relative(tints: &[Tint]) -> Vec<Tint> {
    let mut out = tints.to_vec();
    for i in 0..tints[0].len() {
        let (mean, spread) = mean_and_spread(
            &tints.iter().map(|t| t[i]).collect::<Vec<_>>(),
            sum_one_by_one,
        );
        for tint in &mut out {
            tint[i] = (tint[i] - mean) / (spread + 1e-6);
        }
    }
    out
}

/// numpy's `mean` and `std`, given its way of adding up.
fn mean_and_spread(values: &[f64], sum: fn(&[f64]) -> f64) -> (f64, f64) {
    let count = values.len() as f64;
    let mean = sum(values) / count;
    let squares: Vec<f64> = values.iter().map(|v| (v - mean) * (v - mean)).collect();
    (mean, (sum(&squares) / count).sqrt())
}

/// How numpy adds up the columns of a table.
fn sum_one_by_one(values: &[f64]) -> f64 {
    values.iter().sum()
}

/// How numpy adds up a row (of at most 128). Shelf positions are often exactly tied, so
/// a difference in rounding would pick another volume than the Python version does.
fn sum_by_eights(values: &[f64]) -> f64 {
    let (eights, rest) = values.as_chunks::<8>();
    let Some((first, more)) = eights.split_first() else {
        return sum_one_by_one(values);
    };
    let mut r = *first;
    for eight in more {
        for (r, v) in r.iter_mut().zip(eight) {
            *r += v;
        }
    }
    let total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    rest.iter().fold(total, |total, v| total + v)
}

/// For each spine and volume, the best total of any arrangement of the
/// whole row that puts that volume there. `steps[x]` links spine x to x + 1.
fn best_through(score: &Table, steps: &[Table]) -> Table {
    let volumes = 0..score[0].len();
    let most = |totals: &mut dyn Iterator<Item = f64>| totals.fold(f64::NEG_INFINITY, f64::max);
    let (mut ahead, mut behind) = (score.clone(), vec![vec![0.0; score[0].len()]; score.len()]);
    for x in 1..score.len() {
        for n in volumes.clone() {
            ahead[x][n] += most(
                &mut volumes
                    .clone()
                    .map(|m| ahead[x - 1][m] + steps[x - 1][m][n]),
            );
        }
    }
    for x in (0..score.len() - 1).rev() {
        for m in volumes.clone() {
            behind[x][m] = most(
                &mut volumes
                    .clone()
                    .map(|n| steps[x][m][n] + score[x + 1][n] + behind[x + 1][n]),
            );
        }
    }
    ahead
        .iter()
        .zip(&behind)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
        .collect()
}

fn first_largest(values: &[f64]) -> usize {
    (0..values.len())
        .reduce(|best, y| if values[y] > values[best] { y } else { best })
        .unwrap_or(0)
}

/// The largest value, leaving out one.
fn largest_but(values: &[f64], out: usize) -> f64 {
    let others = values.iter().enumerate().filter(|(y, _)| *y != out);
    others.map(|(_, &v)| v).fold(f64::NEG_INFINITY, f64::max)
}

/// The places of the values from least to most.
fn ascending(values: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    order
}
