//! Praise and advertising on covers ("#1 New York Times bestseller", "Winner of the Pulitzer Prize",
//! "By the author of ..."), which says nothing about which book it is, or names another one.

use std::sync::LazyLock;

use regex::Regex;

use crate::fuzz;
use crate::matching::words;
use crate::types::Line;

fn regex(pattern: &str) -> Regex {
    // Python takes the Turkish i's for an i when ignoring case.
    Regex::new(&format!("(?i){}", pattern.replace('i', "[iİı]"))).expect("pattern is valid")
}

/// What only blurbs say. Many titles have a word like "winner", so that needs more to go by.
const PHRASES: [&str; 22] = [
    r"best.?sell",
    r"new york times",
    r"motion.?picture",
    r"now an? (?:major|hit|netflix|hbo|hulu|apple|amazon|original)\b",
    r"soon to be",
    r"netflix",
    r"\bhbo\b",
    r"(?:original|television|tv) series",
    r"million (?:copies|readers|sold)",
    r"(?:introduction|foreword|afterword|preface) by",
    r"special edition",
    r"(?:\d|th|st|nd|rd)\W*anniversary|anniversary\W*edition|^\W*anniversary\W*$",
    r"\bawards?\b|\baward.?winn|(?:book|choice)awards?\b",
    r"\bwinner\W*(?:of|for)(?:the)?\b|^[\W\d]*winner[\W\d]*$",
    r"(?:prize|medal|honou?r|pulitzer|booker|newbery|caldecott)\W*(?:winn|finalist)",
    r"(?:pulitzer|nobel|booker|orange|women.?s|costa|whitbread|giller|goncourt)\W*prize",
    r"(?:newbery|newberry|caldecott|carnegie|printz)\W*(?:medal|honou?r)",
    r"\bfinalist\W*(?:for|in)\b|^[\W\d]*finalist[\W\d]*$|\b(?:short|long)\W?listed\b",
    r"book of the (?:year|month)",
    r"(?:oprah|reese|jenna|gma|today|america)\W*s?\W*book\W*club|book\W*club\W*(?:pick|selection|edition|choice)",
    r"\bauthors?\W*of(?:the)?\b",
    r"^\W*(?:the\W+)?(?:usa today|wall street journal|washington post|publishers weekly|kirkus reviews)\W*$",
];

/// The same for small letters, which are often misread: "NED YORK TINES BESTBELLER".
const MISREAD: [&str; 8] = [
    "newyorktimes",
    "bestseller",
    "motionpicture",
    "millioncopies",
    "barnesnoble",
    "pulitzerprize",
    "nationalbookaward",
    "newberymedal",
];

/// Words that blurbs are made of. A line of nothing else is the rest of a blurb if it is beside
/// one, but may well be a title otherwise: "New York", "The Book Club".
const VOCABULARY: &str = "\
    a an the of and in for to by from with on now soon be is over more than no number one new \
    york times usa today international internationally national sunday instant best seller \
    sellers bestseller selling bestselling acclaimed author book books club pick selection \
    choice goodreads oprah oprahs reeses winner winning award awards prize medal honor finalist \
    nominee shortlisted pulitzer man booker nobel newbery caldecott hugo nebula edgar literature \
    fiction novel year major motion picture film original series television tv netflix million \
    copies sold readers review";

/// Whether a line of text is, or has, a blurb, which can equal the title of some unrelated book.
pub fn is_blurb(text: &str) -> bool {
    static BLURB: LazyLock<Regex> = LazyLock::new(|| regex(&PHRASES.join("|")));
    BLURB.is_match(text) || {
        let run: Vec<char> = words(text).concat().chars().collect();
        // All of the phrase has to be there: "New York, Edward Rutherfurd" begins like one.
        let like = |phrase: &&str| {
            run.windows(phrase.len())
                .any(|part| fuzz::ratio(phrase, &part.iter().collect::<String>()) >= 80.0)
        };
        MISREAD.iter().any(|phrase| like(&phrase))
    }
}

/// Whether a line has only words that blurbs are made of, perhaps misread, and numbers.
fn only_blurb_words(text: &str) -> bool {
    let known = |w: &String| {
        // One letter of three may be wrong, or of four or five.
        let least = if w.chars().count() <= 3 { 66.0 } else { 75.0 };
        w.chars().all(char::is_numeric) || VOCABULARY.split(' ').any(|v| fuzz::ratio(v, w) >= least)
    };
    let words = words(text);
    !words.is_empty() && words.iter().all(known)
}

/// Whether one line reads on in another: in letters about as large, and right below or after it.
fn reads_on(line: &Line, next: &Line, larger: f64) -> bool {
    let (small, large) = (line.size.min(next.size), line.size.max(next.size));
    let (x, y) = line.direction;
    if large > larger * small || x * next.direction.0 + y * next.direction.1 < 0.9 {
        return false;
    }
    let (from, to) = (line.centre(), next.centre());
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let (along, down) = (dx * x + dy * y, dy * x - dx * y);
    let reach = (line.length() + next.length()) / 2.0;
    if down.abs() < 0.5 * large {
        along > 0.0 && along < reach + 2.0 * large
    } else {
        down > 0.0 && down < 2.5 * large && along.abs() < reach
    }
}

/// The nearest line that one reads on in.
fn following(lines: &[Line], from: usize, larger: f64) -> Option<usize> {
    let far = |i: usize| {
        let (from, to) = (lines[from].centre(), lines[i].centre());
        (to.0 - from.0).hypot(to.1 - from.1)
    };
    (0..lines.len())
        .filter(|&i| i != from && reads_on(&lines[from], &lines[i], larger))
        .min_by(|&a, &b| far(a).total_cmp(&far(b)))
}

/// Which lines on a book are blurbs, or part of one that takes up several lines.
pub fn blurbs(lines: &[Line]) -> Vec<bool> {
    const ALIKE: f64 = 1.5; // the height of a line depends on which letters are in it
    const MOST: usize = 4;
    let mut blurb: Vec<bool> = lines.iter().map(|l| is_blurb(&l.text)).collect();

    // "NEW YORK / TIMES / BESTSELLER": every line down from each that makes a blurb with it.
    for first in 0..lines.len() {
        let (mut run, mut text) = (vec![first], lines[first].text.clone());
        while run.len() < MOST {
            let Some(next) = following(lines, run[run.len() - 1], ALIKE) else {
                break;
            };
            if run.contains(&next) {
                break;
            }
            run.push(next);
            text = format!("{text} {}", lines[next].text);
            if is_blurb(&text) {
                // Its other lines may be a title or an author all the same.
                for &i in &run {
                    blurb[i] |= only_blurb_words(&lines[i].text);
                }
            }
        }
    }

    // "BY THE AUTHOR OF / THE HUNGER GAMES": the title of another book, by the same author at that.
    static OPEN: LazyLock<Regex> = LazyLock::new(|| {
        regex(
            r"(?:\bauthors?\W*of|\b(?:introduction|foreword|afterword|preface) by)(?: the| an?)?\W*$",
        )
    });
    static AUTHOR: LazyLock<Regex> = LazyLock::new(|| regex(r"\bauthors?\W*$"));
    static OF: LazyLock<Regex> = LazyLock::new(|| regex(r"^\W*of\b"));
    static MORE: LazyLock<Regex> = LazyLock::new(|| regex(r"\bauthors?\W*of\b"));
    static AND: LazyLock<Regex> = LazyLock::new(|| regex(r"^\W*(?:and\b|&)"));
    for first in 0..lines.len() {
        let (mut last, mut named) = (first, false);
        // The title of the book itself is nearly always much larger.
        while let Some(next) = following(lines, last, 1.35).filter(|&i| !blurb[i]) {
            let (text, more) = (&lines[last].text, &lines[next].text);
            let goes_on = OPEN.is_match(text)
                || AUTHOR.is_match(text) && OF.is_match(more)
                || (named || MORE.is_match(text)) && AND.is_match(more);
            if !goes_on {
                break;
            }
            (blurb[last], blurb[next]) = (true, true);
            (last, named) = (next, true);
        }
    }
    blurb
}

/// The lines that may say which book it is. Of "BESTSELLING AUTHOR COLLEEN HOOVER" the name is kept.
pub fn without_blurbs(lines: &[Line]) -> Vec<Line> {
    static NAME: LazyLock<Regex> = LazyLock::new(|| {
        regex(
            r"(?:best.?selling|award.?winning) authors?\W+(\p{L}[\p{L}.'’-]*(?: \p{L}[\p{L}.'’-]*){1,3})\W*$",
        )
    });
    let kept = |(line, blurb): (&Line, bool)| {
        if !blurb {
            return Some(line.clone());
        }
        let name = NAME.captures(&line.text)?.get(1)?.as_str();
        let own = !name.to_lowercase().starts_with("of ") && !is_blurb(name);
        (own && !only_blurb_words(name)).then(|| Line {
            text: name.into(),
            ..line.clone()
        })
    };
    lines.iter().zip(blurbs(lines)).filter_map(kept).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines below each other about one middle, each with the height of its letters.
    fn cover(texts: &[(f64, &str)]) -> Vec<Line> {
        let mut y = 0.0;
        let line = |&(size, text): &(f64, &str)| {
            let wide = 0.6 * size * text.chars().count() as f64;
            let line = Line::from_box(text, 300.0 - wide / 2.0, y, wide, size);
            y += 1.4 * size;
            line
        };
        texts.iter().map(line).collect()
    }

    fn left(texts: &[(f64, &str)]) -> Vec<String> {
        let kept = without_blurbs(&cover(texts));
        kept.into_iter().map(|l| l.text).collect()
    }

    #[test]
    fn praise_is_a_blurb() {
        for text in [
            "NED YORK TINES BESTBELLER",
            "A Major Motion Picture",
            "Barnes & Noble",
            "Winner of the Pulitzer Prize",
            "WINNER OF THE",
            "PULITZER PRIZE FINALIST",
            "National Book Award",
            "THE NEWBERY MEDAL",
            "Shortlisted for the Man Booker Prize",
            "Reese's Book Club",
            "From the author of The Martian",
            "NOW AN HBO ORIGINAL SERIES",
            "Over 3 million copies sold",
            "25th Anniversary Edition",
        ] {
            assert!(is_blurb(text), "{text}");
        }
    }

    #[test]
    fn titles_are_not_blurbs() {
        for text in [
            "NEW YORK",
            "The Best of Everything",
            "Song of Achilles",
            "The Breadwinner",
            "Seaward",
            "The Winner",
            "Winners Take All",
            "The Anniversary",
            "The Jane Austen Book Club",
            "The Prize",
            "A Million Open Doors",
            "New York Edward Rutherfurd",
            "The Egyptian Book of the Dead",
        ] {
            assert!(!is_blurb(text), "{text}");
        }
    }

    #[test]
    fn blurbs_take_up_several_lines() {
        let title = [(60.0, "HIDDEN PICTURES"), (40.0, "JASON REKULAK")];
        for banner in [
            &["#1", "NEW YORK", "TIMES", "BESTSELLER"][..],
            &["#1 NEV YORK", "TINES", "BESTSELER"],
            &["NEW YORK", "TIMES BOOK REVIEW"],
            &["PULITZER", "PRIZE", "WINNER"],
            &["WINNER OF THE NATIONAL", "BOOK AWARD", "FOR FICTION"],
            &["OVER 12 MILLION", "COPIES SOLD"],
        ] {
            let banner: Vec<_> = banner.iter().map(|t| (20.0, *t)).collect();
            assert_eq!(left(&banner), [""; 0]);
            let above = [&banner[..], &title].concat();
            assert_eq!(left(&above), ["HIDDEN PICTURES", "JASON REKULAK"]);
            let below = [&title[..], &banner].concat();
            assert_eq!(left(&below), ["HIDDEN PICTURES", "JASON REKULAK"]);
        }
    }

    #[test]
    fn large_letters_are_a_title() {
        let book = [
            (70.0, "NEW YORK"),
            (50.0, "EDWARD RUTHERFURD"),
            (20.0, "THE NEW YORK TIMES BESTSELLER"),
        ];
        assert_eq!(left(&book), ["NEW YORK", "EDWARD RUTHERFURD"]);
        let club = [(20.0, "NATIONAL BESTSELLER"), (60.0, "THE BOOK CLUB")];
        assert_eq!(left(&club), ["THE BOOK CLUB"]);
    }

    #[test]
    fn other_books_by_the_author_are_not_this_one() {
        let title = [(50.0, "AND THE MOUNTAINS ECHOED")];
        for blurb in [
            &["BY THE AUTHOR OF", "THE KITE RUNNER"][..],
            &["FROM THE AUTHOR", "OF THE KITE RUNNER"],
            &["AUTHOR OF THE KITE RUNNER", "AND A THOUSAND SPLENDID SUNS"],
            &[
                "AUTHOR OF",
                "THE KITE RUNNER",
                "AND A THOUSAND SPLENDID SUNS",
            ],
        ] {
            let blurb: Vec<_> = blurb.iter().map(|t| (22.0, *t)).collect();
            assert_eq!(left(&[&blurb[..], &title].concat()), [title[0].1]);
        }
    }

    #[test]
    fn authors_name_after_a_blurb_is_kept() {
        let name = |text| left(&[(20.0, text)]);
        assert_eq!(
            name("#1 NEW YORK TIMES BESTSELLING AUTHOR COLLEEN HOOVER"),
            ["COLLEEN HOOVER"]
        );
        assert_eq!(name("BESTSELLING AUTHOR OF THE MARTIAN"), [""; 0]);
        assert_eq!(name("NEW YORK TIMES BESTSELLING AUTHOR"), [""; 0]);
    }

    #[test]
    fn sideways_blurbs() {
        // Read from top to bottom, so the next line is to the left.
        let line = |text, x| Line::from_box(text, x, 0.0, 20.0, 200.0);
        let lines = [
            line("NEW YORK", 60.0),
            line("TIMES", 32.0),
            line("DUNE", 200.0),
        ];
        assert_eq!(blurbs(&lines), [true, true, false]);
        assert_eq!(blurbs(&lines[..1]), [false]);
    }
}
