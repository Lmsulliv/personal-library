//! Three volumes on a shelf; the middle one is unrecognised.

use bookspotter_core::Look;

use super::*;

const VOLUMES: [(usize, &str); 4] = [
    (9, "The Carnivorous Carnival"),
    (10, "The Slippery Slope"),
    (11, "The Grim Grotto"),
    (12, "The Penultimate Peril"),
];

fn docs() -> Vec<Value> {
    VOLUMES
        .iter()
        .map(|(n, t)| volume(t, "Lemony Snicket", "S", "Unfortunate Events", *n))
        .collect()
}

fn known(volume: usize) -> Option<Book> {
    Some(book(&docs()[volume], 0.9))
}

fn shelf(middle: Vec<Line>, right: usize) -> Option<Book> {
    let found = vec![
        (Region::new([0.0, 0.0, 40.0, 300.0], vec![]), known(1)),
        (Region::new([50.0, 0.0, 90.0, 300.0], middle), None),
        (
            Region::new([100.0, 0.0, 140.0, 300.0], vec![]),
            known(right),
        ),
    ];
    second_look(Arc::new(FakeLibrary(docs())), found).swap_remove(1)
}

#[test]
fn blank_spine_fills_series_gap() {
    let guess = shelf(vec![], 3).unwrap();
    assert_eq!(guess.title, "The Grim Grotto");
    assert!(guess.reason.contains("#11"));
}

#[test]
fn blank_spine_without_gap_is_not_guessed() {
    assert_eq!(shelf(vec![], 2), None);
}

#[test]
fn partial_text_uses_neighbours() {
    let guess = shelf(vec![line("PENULTIM", 55.0, 20.0, 30.0, 200.0)], 2).unwrap();
    assert_eq!(guess.title, "The Penultimate Peril");
    assert!((guess.reason + &guess.basis).contains("same series"));
}

#[test]
fn contradicting_text_is_not_guessed() {
    assert_eq!(
        shelf(vec![line("COOKING PASTA", 55.0, 20.0, 30.0, 200.0)], 2),
        None
    );
}

#[test]
fn series_and_number_pick_the_volume() {
    let text = vec![
        line("Unfortunate Events", 55.0, 20.0, 30.0, 150.0),
        line("12", 55.0, 200.0, 30.0, 30.0),
    ];
    assert_eq!(shelf(text, 2).unwrap().title, "The Penultimate Peril");
}

fn red() -> Option<Look> {
    Some([0.9, 0.1, 0.0].into())
}

fn blue() -> Option<Look> {
    Some([0.0, 0.1, 0.9].into())
}

/// The title given to the one unknown among upright books side by side.
fn row(books: &[(Option<usize>, Option<Look>)], text: Vec<Line>) -> Option<String> {
    let mut text = Some(text);
    let found = books.iter().enumerate().map(|(i, (volume, look))| {
        let x = 50.0 * i as f64;
        let lines = if volume.is_none() {
            text.take().unwrap()
        } else {
            vec![]
        };
        let region = Region {
            look: look.clone(),
            ..Region::new([x, 0.0, x + 45.0, 300.0], lines)
        };
        (region, volume.and_then(known))
    });
    let unknown = books
        .iter()
        .position(|(volume, _)| volume.is_none())
        .unwrap();
    second_look(Arc::new(FakeLibrary(docs())), found.collect())
        .swap_remove(unknown)
        .map(|b| b.title)
}

#[test]
fn series_name_alone_uses_position() {
    let text = vec![line("Unfortunate Events", 105.0, 20.0, 30.0, 200.0)];
    let guess = row(
        &[(Some(1), blue()), (Some(2), blue()), (None, blue())],
        text,
    );
    assert_eq!(guess.unwrap(), "The Penultimate Peril");
}

#[test]
fn matching_colours_suggest_next_volume() {
    assert_eq!(
        row(&[(Some(2), red()), (None, red())], vec![]).unwrap(),
        "The Penultimate Peril"
    );
    assert_eq!(
        row(&[(None, red()), (Some(2), red())], vec![]).unwrap(),
        "The Slippery Slope"
    );
    assert_eq!(row(&[(Some(2), red()), (None, blue())], vec![]), None);
}

#[test]
fn run_of_volumes_is_continued() {
    let guess = row(
        &[(Some(1), red()), (Some(2), red()), (None, blue())],
        vec![],
    );
    assert_eq!(guess.unwrap(), "The Penultimate Peril");
}

/// Volumes of a made-up series on a shelf, by number; 0 is unknown, with the next of `texts` on it,
/// and -1 is a book from no series. Gives what each unknown one is taken for.
fn run(shelf: &[i64], texts: &[&str]) -> Vec<Option<Book>> {
    let names = [
        "Ember", "Granite", "Whisper", "Lantern", "Thicket", "Compass",
    ];
    let mut docs: Vec<Value> = names
        .iter()
        .enumerate()
        .map(|(i, t)| volume(t, "Ann Quill", "Q", "Hollow Saga", i + 1))
        .collect();
    docs.push(doc("Dragons", "Someone Else"));
    let mut texts = texts.iter();
    let found = shelf.iter().enumerate().map(|(i, &n)| {
        let x = 50.0 * i as f64;
        let text = if n == 0 { *texts.next().unwrap() } else { "" };
        let words = text.split_whitespace().enumerate();
        let lines = words.map(|(j, w)| line(w, x + 5.0, 10.0 + 70.0 * j as f64, 30.0, 60.0));
        let book = match n {
            0 => None,
            -1 => Some(book(&doc("Cooking", "A Chef"), 0.9)),
            n => Some(book(&docs[n as usize - 1], 0.9)),
        };
        (
            Region::new([x, 0.0, x + 45.0, 300.0], lines.collect()),
            book,
        )
    });
    let books = second_look(Arc::new(ShelfLibrary(docs.clone())), found.collect());
    let unknown = shelf.iter().zip(books).filter(|(n, _)| **n == 0);
    unknown.map(|(_, b)| b).collect()
}

fn named(books: &[Option<Book>]) -> Vec<&str> {
    books
        .iter()
        .map(|b| b.as_ref().map_or("", |b| b.title.as_str()))
        .collect()
}

#[test]
fn longer_runs_make_the_missing_volume_likelier() {
    let sure = |shelf: &[i64]| run(shelf, &[""]).remove(0).unwrap().confidence;
    let (short, long) = (sure(&[2, 0, 4]), sure(&[1, 2, 0, 4]));
    assert!(long > short, "{long} should be more than {short}");
    let guess = run(&[1, 2, 0, 4], &[""]).remove(0).unwrap();
    assert_eq!(guess.title, "Whisper");
    assert!(guess.is_guess() && guess.reason.contains("in a run of 3 in order"));
}

#[test]
fn order_and_misread_text_support_each_other() {
    let guess = |text: &str| run(&[2, 0, 4], &[text]).remove(0).unwrap();
    let (blank, faint, partial) = (guess(""), guess("WHSPFRXQ"), guess("WHSPER"));
    assert_eq!([&blank.title, &faint.title, &partial.title], ["Whisper"; 3]);
    assert!(faint.is_guess() && faint.reason.contains("faintly resembles the text"));
    assert!(blank.confidence < faint.confidence && faint.confidence < partial.confidence);
}

#[test]
fn readable_title_in_its_place_is_confirmed() {
    let book = run(&[1, 2, 0, 4], &["WHISPER"]).remove(0).unwrap();
    assert!(book.title == "Whisper" && !book.is_guess());
}

#[test]
fn one_odd_word_does_not_hide_the_gap() {
    assert_eq!(named(&run(&[1, 2, 0, 4], &["XQZVK"])), ["Whisper"]);
    // A stranger that one word would fit is less likely than the missing volume.
    assert_eq!(named(&run(&[1, 2, 0, 4], &["DRAGONS"])), ["Whisper"]);
}

#[test]
fn several_other_words_are_another_book() {
    assert_eq!(run(&[1, 2, 0, 4], &["COOKING PASTA TONIGHT"]), [None]);
}

#[test]
fn as_many_spines_as_volumes_are_told_apart_by_order() {
    let blank = ["", "", ""];
    assert_eq!(named(&run(&[1, 0, 0, 4], &blank)), ["Granite", "Whisper"]);
    assert_eq!(
        named(&run(&[5, 0, 0, 2], &blank)), // from right to left
        ["Lantern", "Whisper"]
    );
}

#[test]
fn too_few_spines_leave_it_less_certain() {
    let one = run(&[1, 2, 0, 4], &[""]).remove(0).unwrap().confidence;
    let two = run(&[1, 2, 0, 5], &[""]).remove(0).unwrap().confidence;
    assert!(two < one);
    // Unless the text tells which it is.
    assert_eq!(named(&run(&[1, 2, 0, 5], &["LANTFRN"])), ["Lantern"]);
}

#[test]
fn another_book_in_between_breaks_the_run() {
    assert_eq!(run(&[1, 2, -1, 0, 4], &[""]), [None]);
}

/// Every spine of a series may show its name, which is also the title of the first.
#[test]
fn series_name_in_a_gap_is_not_the_first_volume() {
    let names = ["Hollow Saga", "Granite", "Whisper", "Lantern", "Thicket"];
    let docs: Vec<Value> = names
        .iter()
        .enumerate()
        .map(|(i, t)| volume(t, "Ann Quill", "Q", "Hollow Saga", i + 1))
        .collect();
    let taken_for_first = |shelf: &[usize], reason: &str| {
        let found = shelf.iter().enumerate().map(|(i, &n)| {
            let x = 50.0 * i as f64;
            let name = line("HOLLOW SAGA", x + 5.0, 20.0, 30.0, 200.0);
            let reason = if n == 1 { reason } else { "" }.into();
            let book = Book {
                reason,
                ..book(&docs[n - 1], 0.9)
            };
            (
                Region::new([x, 0.0, x + 45.0, 300.0], vec![name]),
                Some(book),
            )
        });
        second_look(Arc::new(ShelfLibrary(docs.clone())), found.collect())
    };
    for reason in ["partly matches the text", ""] {
        let books = taken_for_first(&[2, 1, 1, 5], reason);
        assert_eq!(named(&books), ["Granite", "Whisper", "Lantern", "Thicket"]);
        assert!(books[1].as_ref().unwrap().is_guess());
    }
    // Some entries of the first volume don't say that it is in a series.
    let stray = Some(book(&doc("Hollow Saga", "Ann Quill"), 0.9));
    let shelf = [2, 0, 0, 5].iter().enumerate().map(|(i, &n)| {
        let x = 50.0 * i as f64;
        let name = line("HOLLOW SAGA", x + 5.0, 20.0, 30.0, 200.0);
        let known = (n > 0).then(|| book(&docs[n - 1], 0.9));
        let region = Region::new([x, 0.0, x + 45.0, 300.0], vec![name]);
        (region, known.or(stray.clone()))
    });
    let books = second_look(Arc::new(ShelfLibrary(docs.clone())), shelf.collect());
    assert_eq!(named(&books), ["Granite", "Whisper", "Lantern", "Thicket"]);
    // The first volume in its own place stays.
    let books = taken_for_first(&[1, 2, 3], "");
    assert_eq!(named(&books), ["Hollow Saga", "Granite", "Whisper"]);
    assert!(!books[0].as_ref().unwrap().is_guess());
}

/// As in the numbered lists of some publishers.
#[test]
fn volumes_far_apart_leave_no_gap_to_fill() {
    let docs = [12, 2_000_000_000].map(|n| {
        volume(
            &format!("Classic {n}"),
            &format!("Writer {n}"),
            "P",
            "Classics",
            n,
        )
    });
    let found = [Some(&docs[0]), None, Some(&docs[1])];
    let found = found.into_iter().enumerate().map(|(i, doc)| {
        let x = 50.0 * i as f64;
        let region = Region::new([x, 0.0, x + 45.0, 300.0], vec![]);
        (region, doc.map(|d| book(d, 0.9)))
    });
    let library = Arc::new(ShelfLibrary(docs.to_vec()));
    assert_eq!(second_look(library, found.collect())[1], None);
}
