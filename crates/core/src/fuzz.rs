//! The three RapidFuzz measures that bookspotter uses, each 0..100.

use crate::matching::is_space;

/// Length of the longest common subsequence, 64 characters of `a` at a time (Hyyrö 2004).
fn common_letters(a: &[char], b: &[char]) -> usize {
    let mut rows = vec![!0u64; a.len().div_ceil(64)];
    for c in b {
        let mut carry = false;
        for (row, part) in rows.iter_mut().zip(a.chunks(64)) {
            let same = part
                .iter()
                .enumerate()
                .fold(0, |m, (i, x)| m | (u64::from(x == c) << i));
            let used = *row & same;
            let (sum, over) = row.overflowing_add(used);
            let (sum, over_too) = sum.overflowing_add(u64::from(carry));
            *row = sum | (*row - used);
            carry = over || over_too;
        }
    }
    rows.iter().map(|r| r.count_zeros() as usize).sum()
}

/// Similarity given the common letters and the two lengths together.
fn score(common: usize, total: usize) -> f64 {
    let distance = if total == 0 {
        0.0
    } else {
        (total - 2 * common) as f64 / total as f64
    };
    (1.0 - distance) * 100.0
}

/// `rapidfuzz.fuzz.ratio`
pub fn ratio(a: &str, b: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    score(common_letters(&a, &b), a.len() + b.len())
}

/// The best score of `short` against any part of `long` that is as long as it, or
/// shorter at either end. One pass finds them all (seaweed combing, Tiskin 2008),
/// as in RapidFuzz.
fn best_part(short: &[char], long: &[char]) -> f64 {
    let (n, m) = (short.len(), long.len());
    let mut down: Vec<usize> = (n..n + m).collect();
    for (i, a) in short.iter().enumerate() {
        let mut strand = n - 1 - i;
        for (b, below) in long.iter().zip(&mut down) {
            if a == b || strand > *below {
                std::mem::swap(&mut strand, below);
            }
        }
    }
    // Where the strand from the top of each column leaves at the bottom, and the reverse.
    let (mut end, mut start) = (vec![None; m], vec![None; m]);
    for (column, strand) in down.into_iter().enumerate() {
        if strand >= n {
            start[column] = Some(strand - n);
            end[strand - n] = Some(column);
        }
    }
    // Common letters of long[i..j] = its length less the strands that stay within it.
    let touching = |k: usize, i: usize, j: usize| {
        let within = |at: Option<usize>| at.is_some_and(|x| (i..j).contains(&x));
        usize::from(within(end[k])) + usize::from(within(start[k])) - usize::from(end[k] == Some(k))
    };
    let (mut common, mut length) = (0, n);
    let mut offer = |strands: usize, len: usize| {
        if (len - strands) * (n + length) > common * (n + len) {
            (common, length) = (len - strands, len);
        }
    };
    let mut strands = 0;
    for k in 0..n {
        strands += touching(k, 0, k + 1);
        offer(strands, k + 1);
    }
    for i in 0..m - n {
        strands -= touching(i, i, i + n);
        strands += touching(i + n, i + 1, i + n + 1);
        offer(strands, n);
    }
    for k in m - n..m - 1 {
        strands -= touching(k, k, m);
        offer(strands, m - k - 1);
    }
    if common == 0 {
        0.0
    } else {
        score(common, n + length)
    }
}

/// `rapidfuzz.fuzz.partial_ratio`
pub fn partial_ratio(a: &str, b: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let (short, long) = if a.len() <= b.len() {
        (&a, &b)
    } else {
        (&b, &a)
    };
    if short.is_empty() {
        return if long.is_empty() { 100.0 } else { 0.0 };
    }
    let best = best_part(short, long);
    if short.len() == long.len() {
        best.max(best_part(long, short))
    } else {
        best
    }
}

/// `rapidfuzz.fuzz.token_sort_ratio`
pub fn token_sort_ratio(a: &str, b: &str) -> f64 {
    let sorted = |text: &str| {
        let mut tokens: Vec<&str> = text.split(is_space).filter(|t| !t.is_empty()).collect();
        tokens.sort_unstable();
        tokens.join(" ")
    };
    ratio(&sorted(a), &sorted(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_scores_as_rapidfuzz() {
        assert_eq!(
            ratio("this is a test", "this is a test!"),
            96.55172413793103
        );
        assert_eq!(ratio("lewenstein", "levenshtein"), 85.71428571428572);
        assert_eq!(
            partial_ratio("thehobbit", "xxthehobb1txx"),
            88.88888888888889
        );
        assert_eq!(
            token_sort_ratio("fuzzy wuzzy was a bear", "wuzzy fuzzy was a bear"),
            100.0
        );
    }

    #[test]
    fn nothing_to_compare() {
        assert_eq!((ratio("", ""), ratio("", "a")), (100.0, 0.0));
        assert_eq!(
            (partial_ratio("", ""), partial_ratio("", "a")),
            (100.0, 0.0)
        );
        assert_eq!(
            (partial_ratio("ab", "cd"), token_sort_ratio(" ", "")),
            (0.0, 100.0)
        );
    }
}
