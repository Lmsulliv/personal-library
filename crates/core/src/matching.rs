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

/// `BLURB.search(text)`: a cover blurb, which can equal the title of some unrelated book.
pub fn is_blurb(text: &str) -> bool {
    // Python takes the Turkish i's for an i when ignoring case.
    static BLURB: LazyLock<Regex> = LazyLock::new(|| {
        let phrases = "motion picture|best.?sell|new york times|anniversary|now a major|award|winner|\
                       soon to be|netflix|million copies|introduction by|foreword by|special edition";
        regex(&format!("(?i){}", phrases.replace('i', "[iİı]")))
    });
    BLURB.is_match(text)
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
    fn short_title_needs_author() {
        let lines = [line("what is it about", 0.0, 0.0, 300.0, 40.0)];
        assert_eq!(score_match("It", &by("Stephen King"), &lines), 0.0);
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
