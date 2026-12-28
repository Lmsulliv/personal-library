//! Comparing the text read from a book with a catalogue's title and authors.

use std::sync::LazyLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

use crate::fuzz;
use crate::types::{Book, Line};

/// Words too common to identify a book.
pub const STOPWORDS: [&str; 13] = [
    "a", "an", "the", "of", "and", "in", "to", "on", "for", "by", "with", "at", "from",
];

/// Last words of publishers' names, which catalogues sometimes give as an author.
const PUBLISHERS: [&str; 8] = [
    "books",
    "book",
    "press",
    "publishing",
    "publishers",
    "publications",
    "classics",
    "editions",
];

pub fn is_stopword(word: &str) -> bool {
    STOPWORDS.contains(&word)
}

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("pattern is valid")
}

fn is_letter(c: char) -> bool {
    static LETTER: LazyLock<Regex> = LazyLock::new(|| regex(r"\p{L}"));
    if c.is_ascii() {
        c.is_ascii_alphabetic()
    } else {
        LETTER.is_match(c.encode_utf8(&mut [0; 4]))
    }
}

/// Python's `str.isalpha`; Rust's `is_alphabetic` also takes vowel signs and circled letters.
pub fn is_alpha(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_letter)
}

/// Python's `str.isalnum` for one character.
pub fn is_alnum(c: char) -> bool {
    is_letter(c) || c.is_numeric()
}

/// Python's `str.isspace` for one character.
pub fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Value of a decimal digit of any script, as Python's `int` reads it.
pub fn digit(c: char) -> Option<u32> {
    static DIGIT: LazyLock<Regex> = LazyLock::new(|| regex(r"\p{Nd}"));
    let is_digit = |c: char| DIGIT.is_match(c.encode_utf8(&mut [0; 4]));
    if c.is_ascii() || !is_digit(c) {
        return c.to_digit(10);
    }
    // Every script has its ten digits in order, from zero.
    let before = (0..c as u32)
        .rev()
        .take_while(|&i| char::from_u32(i).is_some_and(is_digit));
    Some(before.count() as u32 % 10)
}

/// A title without its subtitle, which spines often leave out: what goes before the first colon,
/// bracket, or dash between spaces. None if there is none.
pub fn main_title(title: &str) -> Option<&str> {
    static REST: LazyLock<Regex> = LazyLock::new(|| regex(r"[\s\x1c-\x1f]*(?:[:(\[]|\s[-–—]\s)"));
    let main = &title[..REST.find(title)?.start()];
    (!words(main).is_empty()).then_some(main)
}

pub fn valid_isbn(code: &str) -> bool {
    let Some(digits) = code.chars().map(digit).collect::<Option<Vec<u32>>>() else {
        return false;
    };
    digits.len() == 13
        && (code.starts_with("978") || code.starts_with("979"))
        && digits
            .iter()
            .enumerate()
            .map(|(i, d)| d * if i % 2 == 1 { 3 } else { 1 })
            .sum::<u32>()
            % 10
            == 0
}

/// Lowercase words without accents or apostrophes.
pub fn words(text: &str) -> Vec<String> {
    let plain: String = text
        .nfkd()
        .filter(|&c| canonical_combining_class(c) == 0)
        .collect();
    let mut plain = plain.to_lowercase();
    plain.retain(|c| !matches!(c, '\'' | '’' | '`'));
    plain
        .split(|c| !(c == '_' || is_alnum(c)))
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect()
}

/// `[w for l in lines for w in words(l.text)]`
pub fn line_words(lines: &[Line]) -> Vec<String> {
    lines.iter().flat_map(|l| words(&l.text)).collect()
}

/// Drop "Vol. 3" from a catalogue title unless that number is on the book.
pub fn shown_title(title: &str, seen: &[String]) -> String {
    static VOLUME: LazyLock<Regex> = LazyLock::new(|| {
        regex(r"(?i)(?:vol(?:ume)?\.?|tome|book|part)[\s\x1c-\x1f]*(\d+)[\s\x1c-\x1f]*$")
    });
    let Some(found) = VOLUME.captures(title) else {
        return title.into();
    };
    let before = &title[..found.get(0).map_or(0, |m| m.start())];
    let part_of_a_word = before.ends_with(|c| c == '_' || is_alnum(c)); // "Counterpart 2"
    let start = before.trim_end_matches(is_space);
    let start = start.strip_suffix(',').unwrap_or(start);
    if part_of_a_word || start.is_empty() || seen.iter().any(|s| s == &found[1]) {
        return title.into();
    }
    start.trim_end_matches([' ', '-', ':', ',']).into()
}

fn letters<S: AsRef<str>>(words: &[S]) -> usize {
    words.iter().map(|w| w.as_ref().chars().count()).sum()
}

/// Fraction of `wanted` (by letters) found in `seen`, tolerating OCR slips.
pub fn coverage(wanted: &[String], seen: &[String]) -> f64 {
    if wanted.is_empty() {
        return 0.0;
    }
    let joined = wanted.concat();
    let length = joined.chars().count();
    // OCR frequently drops spaces: THEHOBBIT
    if length >= 6
        && seen
            .iter()
            .any(|s| s.chars().count() >= length && fuzz::partial_ratio(&joined, s) >= 85.0)
    {
        return 1.0;
    }
    let found = |w: &&String| {
        let long = w.chars().count() > 3;
        seen.iter()
            .any(|s| *w == s || (long && fuzz::ratio(w, s) >= 80.0))
    };
    letters(&wanted.iter().filter(found).collect::<Vec<_>>()) as f64 / length as f64
}

#[derive(Clone, Copy, PartialEq)]
enum Evidence {
    None,
    Author,
    Namesake,
}

/// Whether this author, or somebody else of that surname, is on the book.
fn author_evidence(name: &[String], title_words: &[String], lines: &[Line]) -> Evidence {
    let Some((surname, given)) = name.split_last() else {
        return Evidence::None;
    };
    let surname_only = std::slice::from_ref(surname);
    // "The Jungle Book" does not name "Campbell Books", nor does the title "Frank Herbert's
    // Dune" name "Brian Herbert".
    if surname.chars().count() <= 2
        || PUBLISHERS.contains(&surname.as_str())
        || coverage(surname_only, title_words) == 1.0
    {
        return Evidence::None;
    }
    let known = [title_words, surname_only].concat();
    let mut verdict = Evidence::None;
    for line in lines {
        let ws = words(&line.text);
        if coverage(surname_only, &ws) < 1.0 {
            continue;
        }
        let others: Vec<&String> = ws
            .iter()
            .filter(|w| is_alpha(w) && !is_stopword(w))
            .filter(|w| !["dr", "prof", "sir", "mr", "mrs"].contains(&w.as_str()))
            .filter(|w| coverage(std::slice::from_ref(*w), &known) < 1.0)
            .collect();
        let same_initial = || {
            others
                .iter()
                .any(|o| given.iter().any(|g| o.chars().next() == g.chars().next()))
        };
        // "Bijay Kant" is not "Shashi Kant", but "M. Saiyid" may be "Matlubul Saiyid".
        if ws.len() <= 4
            && !others.is_empty()
            && !given.is_empty()
            && surname.chars().count() < letters(&ws)
            && !same_initial()
        {
            if verdict == Evidence::None {
                verdict = Evidence::Namesake;
            }
        } else {
            verdict = Evidence::Author;
        }
    }
    verdict
}

/// Whether a title has a number, and the book only others: "Learn French in 3 Weeks" is not
/// "LEARN FRENCH IN 12 WEEKS".
fn other_number(title_words: &[String], seen: &[String]) -> bool {
    let is_number = |w: &&String| w.chars().all(|c| digit(c).is_some());
    let mut numbers = title_words.iter().filter(is_number).peekable();
    numbers.peek().is_some()
        && seen.iter().any(|w| is_number(&w))
        && !numbers.any(|n| seen.contains(n))
}

/// 0..1 confidence that `lines` came from this book; 0 means rejected.
pub fn score_match(title: &str, authors: &[String], lines: &[Line]) -> f64 {
    let seen = line_words(lines);
    let title_words = words(title);
    let title_cov = coverage(&title_words, &seen);
    if title_cov < 0.75 {
        return 0.0;
    }
    let verdicts: Vec<Evidence> = authors
        .iter()
        .take(4)
        .map(|a| author_evidence(&words(a), &title_words, lines))
        .collect();
    let author_hit = verdicts.contains(&Evidence::Author);
    if !author_hit && other_number(&title_words, &seen) {
        return 0.0;
    }
    if !author_hit && verdicts.contains(&Evidence::Namesake) {
        return 0.0; // same surname, different person
    }
    // How much of the prominent (large) lettering does this book explain?
    let joined = title_words.concat();
    let mut known = title_words.clone();
    known.extend(authors.iter().flat_map(|a| words(a)));
    known.push(joined.clone());
    let (mut weight, mut explained) = (0.0, 0.0);
    for line in lines {
        let ws = words(&line.text);
        let n = letters(&ws) as f64 * line.size;
        weight += n;
        explained += n * coverage(&ws, &known);
    }
    explained /= if weight == 0.0 { 1.0 } else { weight };

    if !author_hit {
        // Without an author, only a distinctive title that accounts for most
        // of the lettering is believable.
        let run_together = seen.contains(&joined);
        // Only words that are on the book: "Supernova (Supernova Saga)" is no better a match
        // for "SUPERNOVA" than "Supernova" is.
        let mut distinctive: Vec<&String> = title_words
            .iter()
            .filter(|w| !is_stopword(w))
            .filter(|w| run_together || coverage(std::slice::from_ref(*w), &seen) == 1.0)
            .collect();
        distinctive.sort();
        distinctive.dedup();
        if distinctive.len() < 2 || letters(&distinctive) < 8 || explained < 0.6 {
            return 0.0;
        }
        let exact: Vec<&String> = title_words
            .iter()
            .filter(|w| run_together || seen.contains(w))
            .collect();
        if (letters(&exact) as f64) < 0.8 * joined.chars().count() as f64 {
            return 0.0;
        }
    }
    0.5 * title_cov + if author_hit { 0.3 } else { 0.0 } + 0.2 * explained
}

/// How well a book fits text with misread letters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resemblance {
    /// Similarity of the title, and the author if that is on the book, 0..100.
    pub alike: f64,
    /// The same, but mostly by `fuzz::misreading`: tells apart books that are about as similar.
    pub close: f64,
    /// Similarity of the title by itself and all of the text.
    pub whole: f64,
    /// How much of the lettering the book accounts for, 0..1.
    pub explained: f64,
    /// Whether only the title without its subtitle fits.
    pub main: bool,
    /// Whether that is too much for chance.
    pub sure: bool,
    /// Whether it is enough for a guess.
    pub likely: bool,
    /// Whether the author is on the book.
    pub author: bool,
}

/// Compare a title and its authors with text in which letters were misread, as a whole: single
/// words can be far off, but a title and an author that both nearly fit are no coincidence. The
/// fewer letters there are, the better they have to fit. A book with many editions is likelier to be
/// on a shelf, so it needn't fit quite as well. None if they don't resemble the text.
pub fn resemblance(
    title: &str,
    authors: &[String],
    editions: f64,
    lines: &[Line],
) -> Option<Resemblance> {
    let whole = resembles(title, authors, editions, lines, 0.0);
    if whole.is_some_and(|r| r.sure) {
        return whole;
    }
    // Going by less of a title is a little less certain.
    let main = main_title(title).and_then(|main| resembles(main, authors, editions, lines, 3.0));
    let main = main.map(|r| Resemblance { main: true, ..r });
    let rank = |r: &Resemblance| (r.sure, r.likely, r.alike);
    match (whole, main) {
        (Some(a), Some(b)) if rank(&a) >= rank(&b) => Some(a),
        (a, b) => b.or(a),
    }
}

fn resembles(
    title: &str,
    authors: &[String],
    editions: f64,
    lines: &[Line],
    less: f64,
) -> Option<Resemblance> {
    const LEAST: f64 = 72.0;
    const NAME: f64 = 64.0; // for a long one: two unrelated names seldom reach 55
    let seen = line_words(lines);
    let mut title_words = words(title);
    // One word by itself is compared whole, so there it has to stay if it was run together with that:
    // "THERECRUIT".
    let stuck = title_words.len() == 2 && seen.contains(&title_words.concat());
    if title_words.len() > 1 && is_stopword(&title_words[0]) && !stuck {
        title_words.remove(0); // often in small letters, or left out
    }
    let wanted = title_words.concat();
    // Like `partial_ratio`, but all of the title has to be there.
    let within = |wanted: &str, seen: &str| {
        if wanted.chars().count() <= seen.chars().count() {
            fuzz::partial_ratio(wanted, seen)
        } else {
            fuzz::ratio(wanted, seen)
        }
    };
    let count = |text: &str| text.chars().count() as f64;
    // Small words are often left out or in small letters: "NATURE s HUMAN SOUL".
    let large = |words: &[String]| -> String {
        let large = words.iter().filter(|w| !is_stopword(w));
        large.map(String::as_str).collect()
    };
    let (large_wanted, large_seen) = (large(&title_words), large(&seen));
    let mut title_fit = if title_words.len() > 1 {
        within(&wanted, &seen.concat())
    } else {
        // A title of one word has to be all of a word: "Logic" isn't "LOGICOMIX".
        let words = seen.iter().map(|w| fuzz::ratio(w, &wanted));
        words.fold(fuzz::ratio(&seen.concat(), &wanted), f64::max)
    };
    if count(&large_wanted) >= 10.0 && large_wanted != wanted {
        title_fit = title_fit.max(within(&large_wanted, &large_seen) - 2.0);
    }
    if title_fit < LEAST || count(&wanted) < 3.0 {
        return None;
    }
    // A short title has to be a word of its own: "Dune" isn't "DUNEOFTHE".
    if count(&wanted) < 6.0 && !seen.iter().any(|w| fuzz::ratio(w, &wanted) >= 80.0) {
        return None;
    }
    let near = |w: &String, others: &[String]| others.iter().any(|o| fuzz::ratio(w, o) >= 60.0);
    // The title is no sign of the author, as in "Frank Herbert's Dune".
    let rest: Vec<String> = seen
        .iter()
        .filter(|w| !near(w, &title_words))
        .cloned()
        .collect();
    let joined = rest.concat();
    let mut author: Option<(f64, f64, bool)> = None; // how well it fits, its letters, if in full
    for name in authors.iter().take(4) {
        // Also as "Somerville, William".
        let (surname, first) = name.split_once(',').unwrap_or((name, ""));
        let surname = words(surname);
        let name = [words(first), surname.clone()].concat();
        let Some(surname) = surname.last() else {
            continue;
        };
        // "Brandon Sanderson Sampler" is more than the name of who wrote it.
        if name.len() > 1 && name.iter().all(|n| title_words.contains(n)) {
            let own = |w: &&String| !name.contains(w) && !is_stopword(w);
            if !title_words.iter().filter(own).all(|w| near(w, &seen)) {
                return None;
            }
        }
        let nobody = ["none", "unknown", "anonymous", "various"].contains(&surname.as_str());
        if count(surname) < 4.0 || nobody || PUBLISHERS.contains(&surname.as_str()) {
            continue;
        }
        // A surname by itself has to be a word: "west" is on "westem", but isn't what that says.
        let whole = rest.iter().map(|w| fuzz::ratio(w, surname));
        let whole = whole.fold(0.0, f64::max);
        let least = if count(surname) <= 5.0 { 85.0 } else { 75.0 };
        let whole = if whole >= least { whole } else { 0.0 };
        let full = name.concat();
        // Many share a first name, so "MICHAEL" alone isn't Michael Burn.
        let there =
            fuzz::partial_ratio(surname, &joined) >= 50.0 || count(&full) - count(surname) >= 9.0;
        for (fit, name, in_full) in [
            (
                if there { within(&full, &joined) } else { 0.0 },
                &full,
                true,
            ),
            (whole, surname, false),
        ] {
            let letters = count(name);
            if fit >= if letters < 10.0 { LEAST } else { NAME }
                && author.is_none_or(|(f, n, _)| fit * letters > f * n)
            {
                author = Some((fit, letters, in_full && name != surname));
            }
        }
    }
    // How much of the lettering that is, the large counting for more.
    let names = authors.iter().map(|a| words(a));
    let names: Vec<String> = names
        .flat_map(|n| [n.concat()].into_iter().chain(n))
        .collect();
    let known = [&title_words[..], &names, std::slice::from_ref(&wanted)].concat();
    let (mut weight, mut explained) = (0.0, 0.0);
    for line in lines {
        for word in words(&line.text)
            .iter()
            .filter(|w| count(w) > 2.0 && !is_stopword(w))
        {
            weight += count(word) * line.size;
            explained += if near(word, &known) {
                count(word) * line.size
            } else {
                0.0
            };
        }
    }
    let mut explained = explained / f64::max(weight, 1e-6);
    if lines.len() == 1 && count(&wanted) >= 8.0 {
        // Words may have been run together or taken apart in the wrong places.
        let whole = fuzz::ratio(&wanted, &large_or_all(&seen, &title_words)) / 100.0;
        explained = explained.max(if whole >= 0.8 { whole } else { 0.0 });
    }
    let (fit, letters, in_full) = author.unwrap_or_default();
    let all = count(&wanted) + letters;
    let alike = (title_fit * count(&wanted) + fit * letters) / all - less;
    let telling = title_words.iter().filter(|w| !is_stopword(w)).count();
    // Most words of the title have to be there: "OFFICIAL HADES" isn't "Official's Blessing".
    let run = seen.concat();
    let absent = title_words.iter().filter(|w| {
        let best = seen.iter().map(|s| fuzz::ratio(w, s)).fold(0.0, f64::max);
        count(w) >= 3.0 && !is_stopword(w) && best < 60.0 && fuzz::misreading(w, &run) < 80.0
    });
    let absent = absent.map(|w| count(w)).sum::<f64>() / count(&wanted);
    let ease = (1.6 * (1.0 + editions).ln()).min(8.0);
    // All of the text, as a longer one is more likely to have part of it be like some title. The
    // lines may be in another order.
    let whole = (0..lines.len()).map(|first| {
        let seen = line_words(&[&lines[first..], &lines[..first]].concat());
        let all = fuzz::ratio(&wanted, &large_or_all(&seen, &title_words));
        all.max(fuzz::ratio(&large_wanted, &large(&seen)))
    });
    let whole = whole.fold(0.0, f64::max);
    let misread = if title_words.len() > 1 {
        // With nothing else on the book, letters left over count against the title too.
        let like = |wanted: &str, seen: &str| {
            let there = fuzz::misreading(wanted, seen);
            if author.is_none() && lines.len() == 1 {
                there.min(fuzz::misreading(seen, wanted))
            } else {
                there
            }
        };
        let all = like(&wanted, &large_or_all(&seen, &title_words));
        all.max(like(&large_wanted, &large_seen))
    } else {
        let like = |w: &String| fuzz::misreading(&wanted, w).min(fuzz::misreading(w, &wanted));
        seen.iter().map(like).fold(0.0, f64::max)
    };
    // Unless its start or end was cut off: "PAT BARKER DOUBLEV" is "Double Vision".
    let ends = |word: Option<&String>| word.map_or(0.0, |w| count(w));
    let (first, last) = (ends(title_words.first()), ends(title_words.last()));
    let cut_off = seen.iter().any(|w| {
        count(w) > first && wanted.starts_with(w.as_str())
            || count(w) > last && wanted.ends_with(w.as_str())
    });
    let need = (102.0 - all).clamp(82.0, 90.0);
    let sure = absent <= if in_full && cut_off { 0.6 } else { 0.25 }
        && if author.is_some() {
            alike >= (102.0 - all).clamp(77.0, 92.0)
                && explained >= if in_full { 0.5 } else { 0.75 }
        } else {
            alike >= need && all >= 14.0 && whole >= need - 3.0 && telling >= 2 && explained >= 0.85
        };
    let likely = sure
        || absent <= 0.25
            && title_fit - less >= 91.0 - ease
            && (count(&wanted) >= 8.0 && whole >= if author.is_some() { 60.0 } else { 75.0 }
                || count(&wanted) >= 5.0 && whole == 100.0)
            && explained >= 0.6;
    Some(Resemblance {
        alike,
        close: (alike + misread - less) / 2.0,
        whole,
        explained,
        main: false,
        sure,
        likely,
        author: author.is_some(),
    })
}

/// The words read without spaces, less the first if it is a small word that the title starts with
/// too, as `resembles` drops that.
fn large_or_all(seen: &[String], title_words: &[String]) -> String {
    let small = |w: &&String| is_stopword(w) && title_words.first() != Some(*w);
    let skip = usize::from(seen.len() > 1 && seen.first().as_ref().is_some_and(small));
    seen[skip..].concat()
}

/// How alike two words are, 0..100, for `likeness`.
fn close(need: &str, have: &str) -> f64 {
    // A cut-off or run-together word: "pathfi", "goldenkamuy". The reverse,
    // "vidya" for "vidyasagar", is a different word.
    if need == have {
        100.0
    } else if need.chars().count() >= 4 && (have.starts_with(need) || have.ends_with(need)) {
        95.0
    } else {
        fuzz::ratio(need, have)
    }
}

/// Loose 0..1 similarity for partly legible text; ignores filler words.
pub fn likeness(title: &str, authors: &[String], lines: &[Line]) -> f64 {
    let solid = |ws: Vec<String>| -> Vec<String> {
        ws.into_iter()
            .filter(|w| w.chars().count() > 2 && !is_stopword(w))
            .collect()
    };
    let seen = solid(line_words(lines));
    let wanted = solid(words(title));
    if seen.is_empty() || wanted.is_empty() {
        return 0.0;
    }
    let cover = |need: &[String], have: &[String]| {
        let mut total = 0.0;
        for n in need {
            let best = have.iter().map(|h| close(n, h)).fold(0.0, f64::max);
            total += n.chars().count() as f64 * if best >= 70.0 { best / 100.0 } else { 0.0 };
        }
        total / letters(need) as f64
    };
    // "BRANDON SANDERSON" alone is an author, not "Brandon Sanderson Sampler".
    let names = solid(authors.iter().flat_map(|a| words(a)).collect());
    if wanted.iter().any(|w| names.contains(w)) && cover(&seen, &names) >= 0.8 {
        return 0.0;
    }
    let title_cov = cover(&wanted, &seen);
    if title_cov < 0.5 {
        return 0.0;
    }
    let joined = wanted.concat();
    0.6 * title_cov + 0.4 * cover(&seen, &[wanted, vec![joined], names].concat())
}

/// Equal for versions of one title: "The Mall" and "Mall", "Soul Smith" and "Soulsmith".
pub fn bare(title: &str) -> String {
    words(title)
        .into_iter()
        .filter(|w| !is_stopword(w))
        .collect()
}

/// Title and surname, as in Python: a list whose first item is the title.
/// Open Library often lists one book under several entries.
pub fn identity(book: &Book) -> Vec<String> {
    let title = words(&book.title).join(" ");
    let mut identity = vec![if title.is_empty() {
        book.key.clone()
    } else {
        title
    }];
    identity.extend(book.authors.first().and_then(|a| words(a).pop()));
    identity
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, x: f64, y: f64, w: f64, h: f64) -> Line {
        Line::from_box(text, x, y, w, h)
    }

    fn by(author: &str) -> [String; 1] {
        [author.into()]
    }

    #[test]
    fn tolerates_ocr_slips_and_missing_spaces() {
        let lines = [
            line("THEHOBB1T", 0.0, 0.0, 300.0, 60.0),
            line("J.R.R. TOLKEIN", 0.0, 100.0, 300.0, 30.0),
        ];
        assert!(score_match("The Hobbit", &by("J.R.R. Tolkien"), &lines) > 0.8);
    }

    #[test]
    fn misread_letters_need_title_and_author_to_fit() {
        let fit = |title: &str, author: &str, texts: &[&str]| {
            let lines = texts.iter().enumerate();
            let lines = lines.map(|(i, t)| line(t, 0.0, 50.0 * i as f64, 400.0, 30.0));
            resemblance(title, &by(author), 0.0, &lines.collect::<Vec<_>>())
        };
        let sure = |title: &str, author: &str, texts: &[&str]| {
            fit(title, author, texts).is_some_and(|r| r.sure)
        };
        let spine = ["RHYTHMOWAR", "BRANDON SANDERSO"];
        assert!(sure("Rhythm of War", "Brandon Sanderson", &spine));
        assert!(sure("Rhythm of War", "Sanderson, Brandon", &spine));
        assert!(!sure("Rhythm of War", "Jane Austen", &spine));
        assert_eq!(fit("Pride and Prejudice", "Jane Austen", &spine), None);
        // A name on a book is not a book about them, and one word more is not that word less.
        let name = ["BRANDON SANDERSON"];
        assert_eq!(
            fit("Brandon Sanderson Sampler", "Brandon Sanderson", &name),
            None
        );
        let murder = ["WEEGEE MURDER IS MY BUSINESS"];
        assert!(!sure("E-Business", "Klaus Weege", &murder));
        // Without an author only a long title is enough.
        assert!(sure(
            "City Farmhouse Style",
            "Kim Leggett",
            &["CITY FARMHOUSE STYLF"]
        ));
        assert!(!sure("Farmhouse", "Kim Leggett", &["FARMHOUSF"]));
        // Titles may miss their subtitle, or their end, but not another word.
        let tarot = "Meditations on the Tarot: A Journey into Christian Hermeticism";
        let r = fit(tarot, "Valentin Tomberg", &["MEDITATIONS  TAROT"]).unwrap();
        assert!(r.sure && r.main);
        let double = ["PAT BARKER DOUBLEV"];
        assert!(sure("Double Vision", "Pat Barker", &double));
        assert!(!sure(
            "Brave Princess",
            "Alex Little",
            &["A Little Princess"]
        ));
        // A first name is no author, and part of a word is no title.
        let michael = ["MICHAEL VEYRICHARD"];
        assert!(!sure("Mary and Richard", "Michael Burn", &michael));
        assert!(fit("Logic", "Jc Beall", &["LOGICOMIX"]).is_none_or(|r| !r.likely));
    }

    #[test]
    fn main_titles() {
        assert_eq!(main_title("Logicomix: An Epic Search"), Some("Logicomix"));
        assert_eq!(main_title("Dune (Dune #1)"), Some("Dune"));
        assert_eq!(main_title("Emma - A Novel"), Some("Emma"));
        assert_eq!(main_title("Catch-22"), None);
        assert_eq!(main_title("(Untitled)"), None);
    }

    #[test]
    fn short_title_needs_author() {
        let lines = [line("what is it about", 0.0, 0.0, 300.0, 40.0)];
        assert_eq!(score_match("It", &by("Stephen King"), &lines), 0.0);
    }

    #[test]
    fn title_with_another_number_is_another_book() {
        let score = |title: &str, text: &str| {
            let lines = [line(text, 0.0, 0.0, 400.0, 30.0)];
            score_match(title, &by("Ronaldo Joseph"), &lines)
        };
        assert_eq!(
            score("Learn French in 3 Weeks", "LEARN FRENCH IN 12 WEEKS"),
            0.0
        );
        assert!(score("Learn French in 12 Weeks", "LEARN FRENCH IN 12 WEEKS") > 0.6);
        assert!(score("Learn French in 3 Weeks", "LEARN FRENCH IN WEEKS") > 0.6); // not read
    }

    #[test]
    fn small_word_may_be_run_together_with_the_only_other() {
        let fit = |title: &str| {
            let lines = [line("THERECRUIT", 0.0, 0.0, 400.0, 30.0)];
            resemblance(title, &by("Robert Muchamore"), 0.0, &lines)
        };
        let recruit = fit("The Recruit").unwrap();
        assert!(recruit.likely && !recruit.sure);
        assert!(fit("The Recluse").is_none_or(|r| !r.likely));
    }

    #[test]
    fn namesake_author_rejected() {
        let lines = [
            line("Dr. Bijay Kant", 0.0, 0.0, 200.0, 30.0),
            line("Political History of North India", 0.0, 50.0, 400.0, 30.0),
        ];
        let title = "Political History of Mid-North India";
        assert_eq!(score_match(title, &by("Shashi Kant"), &lines), 0.0);
        assert!(score_match(title, &by("B. Kant"), &lines) > 0.8);
    }

    #[test]
    fn title_lettering_is_not_the_author() {
        let score = |title, author, texts: &[&str]| {
            let lines = texts.iter().zip([0.0, 50.0]);
            let lines: Vec<Line> = lines.map(|(t, y)| line(t, 0.0, y, 300.0, 30.0)).collect();
            score_match(title, &by(author), &lines)
        };
        let jungle = ["The Jungle Book"];
        assert_eq!(score("In The Jungle", "Campbell Books", &jungle), 0.0);
        assert!(score("The Jungle Book", "Rudyard Kipling", &jungle) > 0.6);
        let herbert = ["FRANK", "HERBERT"];
        assert_eq!(
            score("Frank Herbert's Dune", "Brian Herbert", &herbert),
            0.0
        );
        assert!(score("Dune", "Frank Herbert", &["DUNE", "FRANK HERBERT"]) > 0.9);
    }

    #[test]
    fn only_title_words_on_the_book_count() {
        let lines = [
            line("SUPERNOVA", 0.0, 0.0, 300.0, 40.0),
            line("MEYER", 0.0, 50.0, 90.0, 20.0),
        ];
        let title = "Supernova (Supernova Saga)";
        assert_eq!(score_match("Supernova Supernova", &[], &lines), 0.0);
        assert!(score_match("Supernova", &by("Marissa Meyer"), &lines) > 0.9);
        assert_eq!(score_match(title, &by("CL Parker"), &lines), 0.0);
    }

    #[test]
    fn unrelated_book_rejected() {
        let lines = [line("DUNE", 0.0, 0.0, 100.0, 40.0)];
        assert_eq!(score_match("Emma", &by("Jane Austen"), &lines), 0.0);
    }

    #[test]
    fn volume_number_is_shown_only_if_seen() {
        let title = "A Centaur's Life Vol. 1";
        assert_eq!(
            shown_title(title, &words("A Centaur's Life")),
            "A Centaur's Life"
        );
        assert_eq!(shown_title(title, &words("1 Murayama")), title);
        for whole in ["Book 1", "Counterpart 2", "Part 3 of 4"] {
            assert_eq!(shown_title(whole, &[]), whole);
        }
    }

    #[test]
    fn isbn_checksum() {
        assert!(valid_isbn("9780441172719"));
        assert!(!valid_isbn("9780441172718"));
        assert!(!valid_isbn("4006381333931")); // valid EAN, not a book
    }

    #[test]
    fn likeness_of_damaged_words() {
        let like = |title, text| likeness(title, &[], &[line(text, 0.0, 0.0, 200.0, 30.0)]);
        assert!(like("Golden Kamuy", "GOLDENKAMUY*") > 0.8);
        assert!(like("Mayangnokcha, the pathfinder", "MAYANGNOKCH The Pathfind") > 0.8);
        assert!(like("Vidyasagar", "Bo.k of Vidyasagar") > 0.8);
        assert!(like("I am Vidya", "Bo.k of Vidyasagar") < 0.7);
    }

    #[test]
    fn author_name_is_not_a_title() {
        let lines = [line("BRANDON SANDERSIN", 0.0, 0.0, 200.0, 30.0)];
        assert_eq!(
            likeness(
                "Brandon Sanderson Sampler",
                &by("Brandon Sanderson"),
                &lines
            ),
            0.0
        );
    }

    #[test]
    fn words_lose_accents_case_and_apostrophes() {
        assert_eq!(
            words("Ernst JÜNGER’s “Eumeswil”, no_1"),
            ["ernst", "jungers", "eumeswil", "no_1"]
        );
    }
}
