//! Putting books in order of how closely they match something typed, which may be misspelled or
//! not typed to its end yet. For people searching, not for reading spines: see `matching` for that.

use bookspotter_core::matching::is_stopword;
use serde_json::Value;

use crate::catalogue::{editions, strings, title};
use crate::local::folded;

/// What a word like "the" counts for beside another word.
const LITTLE: f64 = 0.2;
/// What it counts for that nothing of the title is missing. Not much, as it may not be typed yet.
const WHOLE_TITLE: f64 = 0.6;
/// What the logarithm of a book's number of editions counts for beside how well it matches. This
/// and `WHOLE_TITLE` were chosen by searching for known books, misspelled and half typed.
const POPULARITY: f64 = 0.16;
/// How much further a word is from one that only begins like it.
pub(crate) const UNFINISHED: f64 = 0.5;

/// How many letters may be wrong in a word.
pub(crate) fn slips(word: &str) -> u8 {
    if !word.chars().all(char::is_alphabetic) {
        return 0; // another number is another number
    }
    match word.chars().count() {
        0..=2 => 0,
        3..=5 => 1,
        _ => 2,
    }
}

/// How many letters were left out, added, changed or swapped with the next between two texts. If
/// the first is `begun`, it may also be compared with just the start of the second, for a bit more.
pub(crate) fn apart(typed: &str, real: &str, begun: bool) -> f64 {
    let (typed, real): (Vec<char>, Vec<char>) = (typed.chars().collect(), real.chars().collect());
    let mut before: Vec<usize> = Vec::new();
    let mut row: Vec<usize> = (0..=real.len()).collect();
    for i in 1..=typed.len() {
        let mut next = vec![i];
        for j in 1..=real.len() {
            let same = typed[i - 1] == real[j - 1];
            let mut least = (row[j - 1] + usize::from(!same)).min(row[j].min(next[j - 1]) + 1);
            if i > 1 && j > 1 && typed[i - 1] == real[j - 2] && typed[i - 2] == real[j - 1] {
                least = least.min(before[j - 2] + 1);
            }
            next.push(least);
        }
        before = std::mem::replace(&mut row, next);
    }
    let whole = row[real.len()] as f64;
    match row.iter().min() {
        Some(&start) if begun => whole.min(start as f64 + UNFINISHED),
        _ => whole,
    }
}

/// "citie" for "city" and the reverse: what `folded` leaves of "cities", which many misspell.
pub(crate) fn other_ending(word: &str) -> Option<String> {
    match word.strip_suffix("ie") {
        Some(start) => Some(format!("{start}y")),
        None => Some(format!("{}ie", word.strip_suffix('y')?)),
    }
}

/// How much a word is like another, from 0 to 1.
fn alike(typed: &str, real: &str, begun: bool) -> f64 {
    if typed == real {
        return 1.0;
    }
    if other_ending(typed).is_some_and(|word| word == real) {
        return 0.95;
    }
    let apart = apart(typed, real, begun);
    if apart == UNFINISHED {
        return 0.9;
    }
    if apart.floor() > f64::from(slips(typed)) || apart >= 1.0 && slips(real) == 0 {
        return 0.0;
    }
    1.0 - (1.3 * apart / typed.chars().count() as f64).clamp(0.1, 1.0)
}

/// The share of these words that are among the others, or are like one of them.
fn share<'a>(words: &[String], likest: impl Fn(usize, &'a str) -> f64, all: &'a [String]) -> f64 {
    let (mut found, mut total) = (0.0, 0.0);
    for (i, word) in words.iter().enumerate() {
        let weight = if is_stopword(word) { LITTLE } else { 1.0 };
        let best = all.iter().map(|other| likest(i, other));
        found += weight * best.fold(0.0, f64::max);
        total += weight;
    }
    if total > 0.0 { found / total } else { 0.0 }
}

/// How closely a book matches the words typed: whether each is in it, whether they are all of its
/// title, and whether the letters are the same in the same order, wherever the spaces are.
fn closeness(typed: &[String], doc: &Value) -> f64 {
    let names = title(doc).map(folded).unwrap_or_default();
    let authors = strings(doc, "author_name");
    let authors: Vec<Vec<String>> = authors.iter().map(|a| folded(a)).collect();
    let series = strings(doc, "series_name");
    let mut all = names.clone();
    all.extend(authors.iter().flatten().cloned());
    all.extend(series.iter().flat_map(|s| folded(s)));

    let last = typed.len().saturating_sub(1);
    let given = share(typed, |i, real| alike(&typed[i], real, i == last), &all);
    let title = share(
        &names,
        |i, word| alike(word, &names[i], std::ptr::eq(word, &*typed[last])),
        typed,
    );
    let (run, name) = (typed.concat(), names.concat());
    let author = authors.first().map(Vec::as_slice).unwrap_or_default();
    let (author, surname) = (author.concat(), author.last().map_or("", |s| s));
    let orders = [
        name.clone(),
        format!("{name}{surname}"),
        format!("{surname}{name}"),
        format!("{name}{author}"),
        format!("{author}{name}"),
    ];
    let letters = orders.iter().map(|real| {
        let most = run.chars().count().max(1) as f64;
        // Typed to its end, a longer text would be further off, which `title` already counts.
        1.0 - (apart(&run, real, true) / most).min(1.0)
    });
    let letters = letters.fold(0.0, f64::max);
    // Words run together, or taken apart, are in none of the lists.
    let given = given.max(if letters >= 0.85 { letters } else { 0.0 });
    2.0 * given + WHOLE_TITLE * title + letters + POPULARITY * (1.0 + editions(doc)).ln()
}

/// The books that a search found, those that match what was typed most closely first.
pub fn closest(typed: &str, docs: Vec<Value>) -> Vec<Value> {
    let typed = folded(typed);
    if typed.is_empty() {
        return docs;
    }
    let scored = docs.into_iter().map(|doc| (closeness(&typed, &doc), doc));
    let mut scored: Vec<(f64, Value)> = scored.collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().map(|(_, doc)| doc).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn letters_apart() {
        assert_eq!(apart("hobit", "hobbit", false), 1.0);
        assert_eq!(apart("skywrad", "skyward", false), 1.0);
        assert_eq!(apart("phycology", "psychology", false), 2.0);
        assert_eq!(apart("dun", "dune", false), 1.0);
        assert_eq!(apart("mess", "messenger", true), 0.5);
        assert_eq!(apart("dune", "dune", true), 0.0);
        assert_eq!(apart("", "ab", false), 2.0);
    }

    #[test]
    fn short_words_and_numbers_must_be_right() {
        assert_eq!(alike("1984", "1985", false), 0.0);
        assert_eq!(alike("ox", "ax", false), 0.0);
        assert!(alike("jakson", "jackson", false) > alike("jakson", "nelson", false));
        assert!(alike("du", "dune", true) > 0.0 && alike("du", "dune", false) == 0.0);
    }

    #[test]
    fn the_closest_book_comes_first() {
        let doc = |title: &str, author: &str, editions: u64| json!({"title": title, "author_name": [author], "edition_count": editions});
        let docs = vec![
            doc("Five Children and It", "Edith Nesbit", 900),
            doc("It", "Stephen King", 100),
            doc("It", "Alexa Chung", 3),
            doc("Skyward", "Richard Byrd", 5),
            doc("Skyward", "Brandon Sanderson", 5),
            doc("Lord of the Flies", "William Golding", 300),
            doc("The Lord of the Rings", "J.R.R. Tolkien", 900),
            doc("Lords of the Fly", "Monte Burke", 1),
        ];
        let first = |typed: &str| {
            let doc = closest(typed, docs.clone()).swap_remove(0);
            let words = |field: &Value| folded(field.as_str().unwrap()).pop().unwrap();
            words(&doc["title"]) + " " + &words(&doc["author_name"][0])
        };
        assert_eq!(first("it"), "it king");
        assert_eq!(first("sandersen skywrad"), "skyward sanderson");
        assert_eq!(first("lord of the flys"), "flie golding");
        assert_eq!(first("lordoftheflies"), "flie golding");
        assert_eq!(first("lord of the r"), "ring tolkien");
    }
}
