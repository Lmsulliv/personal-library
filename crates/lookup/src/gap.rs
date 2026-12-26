//! Volumes missing from a run: in #1, #2, ?, #4 the unknown book is probably #3.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use bookspotter_core::grouping::{overlap, shared};
use bookspotter_core::matching::{is_alpha, is_stopword, likeness, line_words, shown_title, words};
use bookspotter_core::{Book, Found, Line, Rect, fuzz, round_to};

use crate::catalogue::length;
use crate::row;
use crate::second_look::{names_on, own_text, position};

/// How like a word of the title some word on the spine must be to count as that word misread.
const RESEMBLES: f64 = 0.65;

/// More missing volumes than this say nothing about which one a spine is.
const MOST: i64 = 10;

/// A place in a row where volumes of a series are missing.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Gap {
    pub key: String,
    name: String,
    /// The numbers this spine could have, in shelf order. Just one if there are as many
    /// unknown spines as missing volumes.
    pub numbers: Vec<i64>,
    /// How likely each of them is, going by the number of spines and volumes.
    share: f64,
    /// How many known books stand in unbroken order round the gap, those at its ends included.
    run: usize,
    /// The titles at its ends.
    ends: [String; 2],
}

/// What a book in a row says about a series.
#[derive(Clone, Copy, PartialEq)]
enum Place {
    Volume(i64),
    /// Not known, or no more than guessed.
    Open,
    /// Surely some other book.
    Other,
}

/// The gaps that a spine stands in, the likeliest first.
pub(crate) fn gaps(at: usize, found: &[Found]) -> Vec<Gap> {
    let row = row_of(at, found);
    let Some(here) = row.iter().position(|&i| i == at) else {
        return Vec::new();
    };
    let known = |i: &&usize| **i != at && found[**i].1.as_ref().is_some_and(own_text);
    let series = row
        .iter()
        .filter(known)
        .filter_map(|&i| found[i].1.as_ref());
    let names: BTreeMap<&str, &str> = series
        .flat_map(|b| &b.series)
        .map(|s| (s.key.as_str(), s.name.as_str()))
        .collect();
    let mut gaps: Vec<Gap> = names
        .into_iter()
        .filter_map(|(key, name)| gap(key, name, here, &row, found))
        .collect();
    gaps.sort_by(|a, b| (b.share.total_cmp(&a.share)).then(b.run.cmp(&a.run)));
    gaps
}

fn gap(key: &str, name: &str, here: usize, row: &[usize], found: &[Found]) -> Option<Gap> {
    // Any volume may show the name of its series, which is often the first one's title too.
    let vague = |b: &Book| named(b, name);
    let here_vague = found[row[here]].1.as_ref().is_some_and(vague);
    let place = |x: usize| match &found[row[x]].1 {
        _ if x == here => Place::Open,
        Some(b) if vague(b) && (here_vague || b.is_guess()) => Place::Open,
        Some(b) => match position(b, key).filter(|&n| n != 0 && own_text(b)) {
            Some(n) => Place::Volume(n),
            None if b.is_guess() || vague(b) => Place::Open,
            None => Place::Other,
        },
        None => Place::Open,
    };
    let volume = |x: usize| match place(x) {
        Place::Volume(n) => Some(n),
        _ => None,
    };
    let left = (0..here).rev().find(|&x| place(x) != Place::Open)?;
    let right = (here + 1..row.len()).find(|&x| place(x) != Place::Open)?;
    let (from, to) = (volume(left)?, volume(right)?);
    let step = (to - from).signum();
    let apart = (to - from).abs();
    if !(2..=MOST + 1).contains(&apart) {
        return None;
    }
    let missing: Vec<i64> = (1..apart).map(|n| from + n * step).collect();
    // With a spine for each volume, order says which is which.
    let spines = right - left - 1;
    let (numbers, share) = if spines == missing.len() {
        (vec![missing[here - left - 1]], 1.0)
    } else {
        let share = 1.0 / spines.max(missing.len()) as f64;
        (missing, share)
    };
    let before = (0..left)
        .rev()
        .zip(1..)
        .take_while(|&(x, n)| volume(x) == Some(from - n * step));
    let after = (right + 1..row.len())
        .zip(1..)
        .take_while(|&(x, n)| volume(x) == Some(to + n * step));
    let book = |x: usize| found[row[x]].1.as_ref();
    Some(Gap {
        key: key.into(),
        name: name.into(),
        numbers,
        share,
        run: 2 + before.count() + after.count(),
        ends: [book(left)?.title.clone(), book(right)?.title.clone()],
    })
}

/// Whether a book's title is just the name of a series.
fn named(book: &Book, series: &str) -> bool {
    words(&book.title) == words(series)
}

/// The unbroken row, or pile, that a spine is part of, in shelf order.
fn row_of(at: usize, found: &[Found]) -> Vec<usize> {
    let a = found[at].0.straight();
    let across = a[3] - a[1] >= a[2] - a[0]; // upright books have neighbours left and right
    let (lo, hi, s1, s2) = row::axes(across);
    let thick = a[hi] - a[lo];
    let mut beside: Vec<(usize, Rect)> = Vec::new();
    // Known books first, as what is left is often a mere patch of one.
    let (known, open): (Vec<usize>, Vec<usize>) =
        (0..found.len()).partition(|&i| i != at && found[i].1.is_some());
    for i in known.into_iter().chain([at]).chain(open) {
        let b = found[i].0.straight();
        let level = overlap(a[s1], a[s2], b[s1], b[s2]) > 0.5;
        let patch = |(j, c): &(usize, Rect)| *j == i || shared(b, *c) > 0.3;
        if level && !beside.iter().any(patch) {
            beside.push((i, b));
        }
    }
    let middle = |b: &Rect| b[lo] + b[hi];
    beside.sort_by(|(_, b), (_, c)| middle(b).total_cmp(&middle(c)));
    let Some(here) = beside.iter().position(|(i, _)| *i == at) else {
        return Vec::new();
    };
    let apart = |x: usize| beside[x + 1].1[lo] - beside[x].1[hi] >= 3.0 * thick;
    let start = (0..here).rev().find(|&x| apart(x)).map_or(0, |x| x + 1);
    let end = (here..beside.len() - 1)
        .find(|&x| apart(x))
        .unwrap_or(beside.len() - 1);
    beside[start..=end].iter().map(|(i, _)| *i).collect()
}

impl Gap {
    fn why(&self, number: i64) -> String {
        let [left, right] = &self.ends;
        let run = if self.run > 2 {
            format!(", in a run of {} in order", self.run)
        } else {
            String::new()
        };
        format!(
            "#{number} of {} would fit between \"{left}\" and \"{right}\"{run}",
            self.name
        )
    }

    /// Whether all that is known of a book is that it is from this series, going by its title.
    pub fn vague(&self, book: &Book) -> bool {
        named(book, &self.name) && !self.wants(book)
    }

    /// Whether there is just one volume that it can be.
    pub fn certain(&self) -> bool {
        self.numbers.len() == 1
    }

    /// Whether one volume is at least as likely as all others together.
    pub fn sure(&self) -> bool {
        self.share >= 0.5
    }

    /// What the order adds to a book that is suggested by its own text too.
    fn support(&self) -> f64 {
        self.share * (0.08 + 0.02 * self.run.min(5) as f64)
    }

    /// Whether a guess is a volume that is missing here.
    pub fn wants(&self, book: &Book) -> bool {
        position(book, &self.key).is_some_and(|n| self.numbers.contains(&n))
    }

    /// Raise a guess that is one of the missing volumes.
    pub fn back(&self, book: &mut Book) {
        if let Some(n) = position(book, &self.key) {
            book.confidence = round_to((book.confidence + self.support()).min(0.79), 2);
            book.reason = format!("{}; {}", book.reason, self.why(n));
        }
    }

    /// The missing volume that the text on the spine suggests.
    pub fn by_text(&self, volumes: &[Book], lines: &[Line]) -> Option<Book> {
        let seen = line_words(lines);
        let fits = volumes.iter().map(|b| {
            let title = shown_title(&b.title, &seen);
            let (whole, word) = (likeness(&title, &b.authors, lines), self.hint(b, &seen));
            (whole.max(0.8 * word), whole, word, title, b)
        });
        let mut fits: Vec<_> = fits.collect();
        fits.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (fit, whole, word, title, book) = fits.first()?.clone();
        // Two volumes that fit alike are not told apart by this text.
        if whole < 0.55 && word < RESEMBLES || fits.get(1).is_some_and(|b| fit - b.0 < 0.05) {
            return None;
        }
        let number = position(book, &self.key)?;
        let how = if whole >= 0.55 {
            "partly matches the text"
        } else {
            "faintly resembles the text"
        };
        Some(Book {
            title,
            confidence: round_to((0.55 * fit + 0.3 + self.support()).min(0.79), 2),
            isbn: None,
            reason: format!("{how}; {}", self.why(number)),
            ..book.clone()
        })
    }

    /// The missing volume, if the text says nothing about it. `is_word` tells words from
    /// misread letters.
    pub fn by_order(
        &self,
        volumes: &[Book],
        lines: &[Line],
        is_word: impl Fn(&str) -> bool,
    ) -> Option<Book> {
        let book = volumes.first()?;
        // One odd word is often a misreading or a publisher, but more are another book.
        let mut odd = self.unexplained(book, lines);
        if odd.len() > 1 {
            odd.retain(|w| is_word(w));
        }
        let odd = odd.len();
        if odd > 1 || odd == 1 && !self.sure() {
            return None;
        }
        let known = if odd == 0 { 0.6 } else { 0.45 };
        Some(Book {
            confidence: round_to(
                self.share * (known + 0.05 * (self.run.min(5) - 2) as f64),
                2,
            ),
            isbn: None,
            reason: format!(
                "title not legible; {}",
                self.why(position(book, &self.key)?)
            ),
            ..book.clone()
        })
    }

    /// How like a word of a volume's own title some word on the spine is.
    fn hint(&self, book: &Book, seen: &[String]) -> f64 {
        let common: HashSet<String> = words(&self.name)
            .into_iter()
            .chain(names_on(book))
            .collect();
        let telling = |w: &String| length(w) >= 4 && is_alpha(w) && !is_stopword(w);
        let title = words(&book.title);
        let title = title.iter().filter(|w| telling(w) && !common.contains(*w));
        let read: Vec<&String> = seen
            .iter()
            .filter(|w| telling(w) && !common.iter().any(|c| fuzz::ratio(w, c) >= 70.0))
            .collect();
        title
            .flat_map(|t| read.iter().map(move |w| fuzz::ratio(t, w) / 100.0))
            .fold(0.0, f64::max)
    }

    /// The words on a spine that are not from this book, its author or its series.
    fn unexplained(&self, book: &Book, lines: &[Line]) -> BTreeSet<String> {
        let mut expected = names_on(book);
        expected.extend(words(&book.title));
        line_words(lines)
            .into_iter()
            .filter(|w| length(w) >= 4 && is_alpha(w) && !is_stopword(w))
            .filter(|w| !expected.iter().any(|e| fuzz::ratio(w, e) >= 65.0))
            .collect()
    }
}
