//! Comparing outlines with books marked by hand.

use bookspotter_core::marks::{Mark, Marks, agreement, part_in};
use bookspotter_core::{Quad, Region, turned};

/// How the outlines of one photo fared.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Score {
    /// Outline and marked book, best overlap first.
    pub pairs: Vec<(usize, usize)>,
    /// The overlap of each pair.
    pub fit: Vec<f64>,
    pub missed: Vec<usize>,
    pub wrong: Vec<usize>,
}

fn corners(region: &Region) -> Quad {
    region.corners.unwrap_or_else(|| turned(region.bbox, 0.0))
}

/// Shared area over combined area. A straight book is compared by upright boxes.
fn overlap(region: &Region, mark: &Mark) -> f64 {
    if mark.lean == 0.0 {
        agreement(&turned(region.bbox, 0.0), &mark.corners())
    } else {
        agreement(&corners(region), &mark.corners())
    }
}

/// Match outlines to marked books, best overlap first. An outline finds a book when their
/// overlap is at least half; one mostly inside an unclear area is not counted as wrong.
pub fn score(found: &[Region], marks: &Marks) -> Score {
    let Marks { books, unsure } = marks;
    let mut overlaps: Vec<(f64, usize, usize)> = Vec::new();
    for (i, a) in found.iter().enumerate() {
        overlaps.extend(
            books
                .iter()
                .enumerate()
                .map(|(j, b)| (overlap(a, b), i, j))
                .filter(|o| o.0 >= 0.5),
        );
    }
    overlaps.sort_by(|a, b| b.0.total_cmp(&a.0)); // stable: the first of equals goes first
    let mut result = Score::default();
    for (fit, i, j) in overlaps {
        if result.pairs.iter().all(|&(a, b)| a != i && b != j) {
            result.pairs.push((i, j));
            result.fit.push(fit);
        }
    }
    let excused = |region: &Region| {
        let shape = corners(region);
        unsure.iter().any(|u| part_in(&shape, *u) > 0.5)
    };
    result.missed = (0..books.len())
        .filter(|j| result.pairs.iter().all(|p| p.1 != *j))
        .collect();
    result.wrong = (0..found.len())
        .filter(|&i| result.pairs.iter().all(|p| p.0 != i) && !excused(&found[i]))
        .collect();
    result
}

pub const HEADING: &str =
    "photo          books  found         missed  false  correct  tight    fit";

/// One line of the table.
pub fn summary(name: &str, books: usize, results: &[Score]) -> String {
    let found: usize = results.iter().map(|r| r.pairs.len()).sum();
    let wrong: usize = results.iter().map(|r| r.wrong.len()).sum();
    let fit: Vec<f64> = results.iter().flat_map(|r| r.fit.iter().copied()).collect();
    let share = |of: usize| format!("{:.0}%", 100.0 * found as f64 / of.max(1) as f64);
    let tight = fit.iter().filter(|f| **f >= 0.75).count();
    let mean = fit.iter().sum::<f64>() / fit.len().max(1) as f64;
    format!(
        "{name:<14}{books:>6}{found:>7}{:>7}{:>8}{wrong:>7}{:>9}{tight:>7}{mean:>7.2}",
        share(books),
        books - found,
        share(found + wrong)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use bookspotter_core::Rect;

    fn marks(unsure: Vec<Rect>) -> Marks {
        let books = [[0.0, 0.0, 10.0, 100.0], [10.0, 0.0, 20.0, 100.0]];
        Marks {
            books: books.map(Mark::from).to_vec(),
            unsure,
        }
    }

    fn regions(boxes: &[Rect]) -> Vec<Region> {
        boxes.iter().map(|b| Region::new(*b, vec![])).collect()
    }

    #[test]
    fn each_book_is_found_once_by_the_best_outline() {
        let found = regions(&[
            [0.0, 0.0, 10.0, 80.0],
            [0.0, 0.0, 10.0, 100.0],
            [200.0, 0.0, 210.0, 100.0],
        ]);
        let got = score(&found, &marks(vec![]));
        assert_eq!((got.pairs, got.fit), (vec![(1, 0)], vec![1.0]));
        assert_eq!((got.missed, got.wrong), (vec![1], vec![0, 2]));
    }

    #[test]
    fn a_leaning_book_is_found_only_by_an_outline_that_leans() {
        let bbox = [0.0, 0.0, 20.0, 200.0];
        let mark = Mark { bbox, lean: 0.3 };
        let marks = Marks {
            books: vec![mark],
            unsure: vec![],
        };
        let mut region = Region::new(mark.round(), vec![]);
        assert!(
            score(std::slice::from_ref(&region), &marks)
                .pairs
                .is_empty()
        );
        region.corners = Some(mark.corners());
        assert_eq!(score(&[region], &marks).pairs, [(0, 0)]);
    }

    #[test]
    fn outlines_in_unclear_areas_are_excused() {
        let found = regions(&[[200.0, 0.0, 210.0, 100.0]]);
        let got = score(&found, &marks(vec![[195.0, 0.0, 300.0, 90.0]]));
        assert!(got.wrong.is_empty());
    }

    #[test]
    fn lines_match_the_heading() {
        let one = Score {
            pairs: vec![(0, 0)],
            fit: vec![0.8],
            missed: vec![1],
            wrong: vec![],
        };
        assert_eq!(
            summary("shelf", 2, &[one]),
            "shelf              2      1    50%       1      0     100%      1   0.80"
        );
        assert_eq!(summary("", 0, &[]).len(), HEADING.len());
    }
}
