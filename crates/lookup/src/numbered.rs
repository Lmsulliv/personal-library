//! Series whose spines all show its name in large letters, and only a small number for the volume,
//! as with manga: "DEMON SLAYER" and somewhere "7", "VII" or "SEVEN".

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::LazyLock;

use bookspotter_core::blurbs::without_blurbs;
use bookspotter_core::matching::{bare, is_alpha, is_stopword, main_title, words};
use bookspotter_core::types::Series;
use bookspotter_core::{Book, Region, fuzz};
use regex::Regex;
use serde_json::Value;

use crate::catalogue::{books, length};

/// What the keys of these series start with. They mean nothing to a catalogue.
pub(crate) const KEY: &str = "numbered:";

/// With fewer volumes than this, a number in a title may be part of it, as in "Catch-22".
const LEAST: usize = 3;

const SPELLED: [&str; 20] = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
];

/// What may go before the number of a volume.
const LABELS: [&str; 9] = [
    "vol", "volume", "book", "tome", "tom", "band", "part", "no", "number",
];

/// A Roman numeral up to 39, which is where they stop being used for volumes.
fn roman(word: &str) -> Option<i64> {
    static ROMAN: LazyLock<Regex> =
        LazyLock::new(|| Regex::new("^(x{0,3})(ix|iv|v?i{0,3})$").expect("pattern is valid"));
    let parts = ROMAN.captures(word).filter(|_| !word.is_empty())?;
    let ones = match &parts[2] {
        "ix" => 9,
        "iv" => 4,
        ones => 5 * i64::from(ones.starts_with('v')) + ones.matches('i').count() as i64,
    };
    Some(10 * parts[1].len() as i64 + ones)
}

fn digits(word: &str) -> Option<i64> {
    let short = length(word) <= 3 && word.bytes().all(|c| c.is_ascii_digit());
    word.parse().ok().filter(|&n| short && n > 0)
}

/// The number that a text consists of, in digits, Roman numerals or words: "7", "VII", "Vol. 7" or
/// "SEVEN". One letter of a longer word may be misread or missing.
pub(crate) fn number(text: &str) -> Option<i64> {
    let words = words(text);
    let word = match &words[..] {
        [word] => word,
        [label, word] if LABELS.contains(&label.as_str()) => word,
        _ => return None,
    };
    digits(word).or_else(|| roman(word)).or_else(|| {
        let like = |spelled: &str| fuzz::ratio(word, spelled) >= 85.0;
        let at = SPELLED.iter().position(|spelled| like(spelled))?;
        Some(at as i64 + 1)
    })
}

/// Every number on a spine that may be that of the volume.
pub(crate) fn numbers(region: &Region) -> BTreeSet<i64> {
    let lines = without_blurbs(&region.lines);
    let lines: Vec<&str> = lines.iter().map(|l| l.text.as_str()).collect();
    let marks = region.marks.iter().map(String::as_str);
    let within = lines.iter().flat_map(|text| words(text));
    let within: BTreeSet<i64> = within.filter_map(|w| digits(&w)).collect();
    let whole = lines.iter().copied().chain(marks).filter_map(number);
    whole.chain(within).collect()
}

/// The name of the series and the number in a title such as "Naruto, Vol. 53: The Birth of Naruto".
fn parted(title: &str) -> Option<(&str, i64)> {
    static VOLUME: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(
            r"(?ix)^(.*?\p{L}.*?) (?: [\s,.:;(\#–—-]+ (?:vol(?:ume)?|book|tome|tom|band|bd|part|n[ºo°]|t|v)?
              [\s.\#]* ) (\d{1,3}) (?: \s*$ | \s*[:)] .* | \s+[–—-]\s .* )$",
        )
        .expect("pattern is valid")
    });
    let parts = VOLUME.captures(title)?;
    let name = parts.get(1)?.as_str();
    let name = name.trim_end_matches(|c: char| !c.is_alphanumeric() && !"!?)".contains(c));
    let number = parts[2].parse().ok().filter(|&n| n > 0)?;
    (!words(name).is_empty()).then_some((name, number))
}

/// Whether a title says which volume it is.
pub(crate) fn is_volume(title: &str) -> bool {
    parted(title).is_some()
}

/// A series and its volumes.
#[derive(Clone, Debug)]
pub(crate) struct Set {
    pub key: String,
    pub name: String,
    pub volumes: BTreeMap<i64, Book>,
}

impl Set {
    /// How well a text fits the name of the series, with or without its subtitle, 0..100.
    pub fn fits(&self, text: &str) -> f64 {
        let names = [Some(self.name.as_str()), main_title(&self.name)];
        let like = |name: &str| fuzz::ratio(&bare(name), text);
        names.into_iter().flatten().map(like).fold(0.0, f64::max)
    }

    pub fn authors(&self) -> &[String] {
        self.volumes.values().next().map_or(&[], |b| &b.authors)
    }
}

/// How often a series is called what, and its volumes.
type Entries = (HashMap<String, usize>, BTreeMap<i64, Book>);

/// The numbered series that some catalogue entries are from. Of several entries for one volume, the
/// first counts.
pub(crate) fn sets(docs: &[Value]) -> Vec<Set> {
    let mut found: BTreeMap<String, Entries> = BTreeMap::new();
    for book in books(docs) {
        // Series by different authors may share a name, and entries without one are poor.
        let Some(author) = book.authors.first().and_then(|a| words(a).pop()) else {
            continue;
        };
        let listed = book.series.iter().filter_map(|s| {
            let n: i64 = s.position.parse().ok().filter(|&n| n > 0)?;
            Some((s.name.clone(), n))
        });
        let named = parted(&book.title).map(|(name, n)| (name.to_string(), n));
        for (name, n) in listed.chain(named).collect::<Vec<_>>() {
            // Such as "(Novel)", which can't be told from the name on a spine.
            let name = match name.split_once(" (") {
                Some((name, _)) if !name.trim().is_empty() => name.trim().to_string(),
                _ => name,
            };
            let short = bare(main_title(&name).unwrap_or(&name));
            let (names, volumes) = found.entry(format!("{KEY}{short}/{author}")).or_default();
            *names.entry(name).or_default() += 1;
            volumes.entry(n).or_insert_with(|| book.clone());
        }
    }
    let large = found.into_iter().filter(|(_, (_, v))| v.len() >= LEAST);
    large
        .map(|(key, (names, mut volumes))| {
            let usual = names
                .into_iter()
                .max_by(|(a, n), (b, m)| n.cmp(m).then_with(|| b.cmp(a)));
            let name = usual.map(|(name, _)| name).unwrap_or_default();
            for (n, book) in &mut volumes {
                book.series = vec![Series {
                    key: key.clone(),
                    name: name.clone(),
                    position: n.to_string(),
                }];
            }
            Set { key, name, volumes }
        })
        .collect()
}

/// The words of a text that say something, without spaces between them.
pub(crate) fn telling(text: &str) -> String {
    let words = words(text).into_iter();
    words
        .filter(|w| length(w) > 2 && is_alpha(w) && !is_stopword(w))
        .collect()
}

/// What on a spine may be the name of a series, without spaces, small words and numbers: its most
/// prominent line, and all of its text.
pub(crate) fn names(region: &Region) -> Option<(String, String)> {
    let mut lines = without_blurbs(&region.lines);
    lines.retain(|l| number(&l.text).is_none());
    let largest = lines.iter().max_by(|a, b| {
        let weight = |l: &bookspotter_core::Line| l.size * length(&telling(&l.text)) as f64;
        weight(a).total_cmp(&weight(b))
    })?;
    let all = lines.iter().map(|l| telling(&l.text)).collect();
    let largest = telling(&largest.text);
    (length(&largest) >= 5).then_some((largest, all))
}

/// How well a name has to fit: two letters of eleven may be wrong, but none of a short one.
pub(crate) fn enough(name: &str) -> f64 {
    if length(name) >= 8 { 80.0 } else { 90.0 }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn numbers_however_they_are_written() {
        for text in ["8", "08", "VIII", "EIGHT", "Vol. 8", "BOOK EIGHT", "tome 8"] {
            assert_eq!(number(text), Some(8), "{text}");
        }
        assert_eq!(number("INE"), Some(9)); // its N was missed
        assert_eq!((number("XIV"), number("IV")), (Some(14), Some(4)));
        for text in ["", "0", "1984", "LIGHT", "MIX", "THE", "VX", "8 9", "FINE"] {
            assert_eq!(number(text), None, "{text}");
        }
    }

    #[test]
    fn series_and_number_in_titles() {
        let name = "Demon Slayer: Kimetsu no Yaiba";
        let title = "Demon Slayer: Kimetsu no Yaiba, Vol. 7";
        assert_eq!(parted(title), Some((name, 7)));
        for (title, n) in [
            ("Naruto 5", 5),
            ("Naruto #23", 23),
            ("Naruto nº 08", 8),
            ("Naruto, Vol. 53:  The Birth of Naruto", 53),
            ("Naruto - Volume 38", 38),
            ("Naruto -, Vol. 4", 4),
            ("Naruto. 6", 6),
            ("Naruto (Volume 2)", 2),
        ] {
            assert_eq!(parted(title), Some(("Naruto", n)), "{title}");
        }
        for title in [
            "Naruto",
            "1984",
            "Naruto 2019 Calendar",
            "Naruto 1-3",
            "Room 101b",
        ] {
            assert_ne!(parted(title).map(|p| p.0), Some("Naruto"), "{title}");
        }
    }

    #[test]
    fn a_few_numbered_titles_by_one_author_are_a_series() {
        let doc = |title: &str, author: &str| json!({"key": title, "title": title, "author_name": [author]});
        let mut docs: Vec<Value> = (1..=4)
            .map(|n| doc(&format!("Blade Song: Kaze, Vol. {n}"), "Aki Mori"))
            .collect();
        docs.push(doc("Blade Song 3", "Aki Mori")); // another entry for one of them
        docs.push(doc("Blade Song", "Someone Else"));
        docs.push(doc("Catch 22", "Joseph Heller"));
        let found = sets(&docs);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "Blade Song: Kaze");
        assert_eq!(found[0].volumes.len(), 4);
        assert_eq!(found[0].volumes[&3].title, "Blade Song: Kaze, Vol. 3");
        assert_eq!(found[0].fits("bladesong"), 100.0);
    }
}
