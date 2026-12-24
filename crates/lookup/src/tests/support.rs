//! Books that vouch for each other, and volumes in a row.

use super::*;
use crate::second_look::reinforce;

fn shelf(docs: Vec<Value>, texts: &[&str]) -> Vec<Option<Book>> {
    let found = texts.iter().enumerate().map(|(i, t)| {
        let x = 50.0 * i as f64;
        (
            Region::new(
                [x, 0.0, x + 40.0, 300.0],
                vec![line(t, x, 10.0, 30.0, 200.0)],
            ),
            None,
        )
    });
    second_look(Arc::new(ShelfLibrary(docs)), found.collect())
}

fn is_sure(book: &Option<Book>) -> bool {
    book.as_ref().is_some_and(|b| !b.is_guess())
}

#[test]
fn one_word_titles_by_one_author_confirm_each_other() {
    let titles = ["Unsouled", "Blackflame", "Skysworn", "Ghostwater", "Reaper"];
    let mut docs: Vec<Value> = titles.iter().map(|t| doc(t, "Will Wight")).collect();
    docs.extend([
        doc("Reaper", "Someone Else"),
        doc("Blackflame", "Another Person"),
    ]);
    let books = shelf(
        docs,
        &["UNSOULED", "BLACKFLAME", "SKYSWORN", "REAPER", "CHOSTWATER"],
    );
    assert!(
        books
            .iter()
            .all(|b| b.as_ref().unwrap().authors[0] == "Will Wight")
    );
    assert!(books[..4].iter().all(is_sure));
    assert_eq!(books[4].as_ref().unwrap().title, "Ghostwater"); // misread, found on the author's list
}

#[test]
fn unrelated_one_word_titles_stay_unconfirmed() {
    let docs = vec![
        doc("Reaper", "A Person"),
        doc("Calamity", "B Person"),
        doc("Hunter", "C Person"),
    ];
    assert!(
        !shelf(docs, &["REAPER", "CALAMITY", "HUNTER"])
            .iter()
            .any(is_sure)
    );
}

#[test]
fn one_spine_has_one_vote() {
    let docs = ["Mall", "The Mall", "Mall, The", "Lifeguard"]
        .map(|t| doc(t, "R. T. Cusick"))
        .to_vec();
    let books = shelf(docs, &["MALL", "SONTX"]);
    assert!(!books.iter().any(is_sure));
    assert!(
        !books
            .iter()
            .flatten()
            .any(|b| b.reason.contains("books here fit"))
    );
}

fn reinforced(gap: f64, titles: [&str; 3], reason: &str) -> Vec<(String, f64)> {
    let found = titles.iter().enumerate().map(|(i, t)| {
        let x = gap * i as f64;
        let book = book(&volume(t, "A Writer", "S", "Greek", i + 1), 0.67);
        (
            Region::new([x, 0.0, x + 40.0, 300.0], vec![]),
            Some(Book {
                reason: reason.into(),
                ..book
            }),
        )
    });
    let mut found: Vec<Found> = found.collect();
    reinforce(&mut found);
    found
        .into_iter()
        .map(|(_, b)| b.map(|b| (b.reason, b.confidence)).unwrap())
        .collect()
}

const GREEK: [&str; 3] = ["Alpha", "Beta", "Gamma"];

#[test]
fn adjacent_series_guesses_strengthen_each_other() {
    assert_eq!(
        reinforced(50.0, GREEK, "partly matches the text"),
        vec![(String::new(), 0.86); 3]
    );
}

#[test]
fn scattered_or_circular_guesses_do_not() {
    let unchanged =
        |books: Vec<(String, f64)>| books.iter().all(|(_, confidence)| *confidence == 0.67);
    assert!(unchanged(reinforced(
        500.0,
        GREEK,
        "partly matches the text"
    )));
    assert!(unchanged(reinforced(
        50.0,
        ["Alpha"; 3],
        "partly matches the text"
    )));
    assert!(unchanged(reinforced(50.0, GREEK, "title not legible")));
}

const KEEPER: [&str; 8] = [
    "Keeper Saga",
    "Exile",
    "Everblaze",
    "Neverseen",
    "Lodestar",
    "Nightfall",
    "Flashback",
    "Legacy",
];

fn keeper(titles: &[&str]) -> Vec<Value> {
    titles
        .iter()
        .enumerate()
        .map(|(i, t)| volume(t, "S. M.", "K", "Keeper Saga", i + 1))
        .collect()
}

fn vague(reason: &str) -> Option<Book> {
    Some(Book {
        reason: reason.into(),
        ..book(&keeper(&KEEPER)[0], 0.5)
    })
}

fn fitted(docs: Vec<Value>, mut found: Vec<Found>) -> Vec<Found> {
    let look = SecondLook::new(Arc::new(ShelfLibrary(docs)), true, None, None);
    look.volumes(&mut found, None).unwrap();
    found
}

/// Fit a row of spines; labels are what is read of each volume title.
fn volumes(labels: &[&str], gap_after: Option<usize>, same_look: Option<usize>) -> Vec<Found> {
    let mut x = 0.0;
    let mut found = Vec::new();
    for (i, label) in labels.iter().enumerate() {
        let why = if same_look == Some(i) {
            "title not legible; same colours"
        } else {
            "volume not legible"
        };
        let lines = if label.is_empty() {
            vec![]
        } else {
            vec![line(label, x, 200.0, 38.0, 10.0)]
        };
        found.push((Region::new([x, 0.0, x + 40.0, 300.0], lines), vague(why)));
        x += if gap_after == Some(i) { 90.0 } else { 45.0 };
    }
    fitted(keeper(&KEEPER), found)
}

#[test]
fn volumes_between_readable_ones_follow_from_order() {
    let found = volumes(&["EXILE", "", "", "", "NIGHTFALL"], None, None);
    assert_eq!(
        titles(&found),
        ["Exile", "Everblaze", "Neverseen", "Lodestar", "Nightfall"]
    );
    let sure: Vec<bool> = found.iter().map(|(_, b)| is_sure(b)).collect();
    assert_eq!(sure, [true, false, false, false, true]); // only what was read
}

#[test]
fn garbled_volume_titles() {
    let found = volumes(&["", "EVERBIAZE", "MVERSEEN", "BACK"], None, None);
    assert_eq!(
        titles(&found),
        ["Exile", "Everblaze", "Neverseen", "Flashback"]
    );
    assert!(!is_sure(&volumes(&["", "", "BACK"], None, None)[2].1)); // four letters don't confirm
}

#[test]
fn books_out_of_order_are_believed_if_readable() {
    let found = volumes(&["NIGHTFALL", "EXILE", "LODESTAR"], None, None);
    assert_eq!(titles(&found), ["Nightfall", "Exile", "Lodestar"]);
}

#[test]
fn gap_on_shelf_leaves_room_for_a_volume() {
    let found = volumes(&["EXILE", "", ""], Some(0), None);
    assert_eq!(titles(&found), ["Exile", "Neverseen", "Lodestar"]);
}

#[test]
fn lookalike_at_the_end_is_not_a_volume() {
    let found = volumes(&["", "EXILE", "EVERBLAZE", "NEVERSEEN"], None, Some(0));
    assert!(found[0].1.as_ref().unwrap().reason.starts_with("title not"));
}

#[test]
fn nothing_to_go_on_changes_nothing() {
    let found = volumes(&["", "", ""], None, None);
    assert!(
        found
            .iter()
            .all(|(_, b)| b.as_ref().unwrap().reason == "volume not legible")
    );
}

#[test]
fn misread_spine_between_members_joins_the_row() {
    let spine = |i: usize, text: &str| {
        let x = 45.0 * i as f64;
        Region::new(
            [x, 0.0, x + 40.0, 300.0],
            vec![line(text, x, 20.0, 30.0, 150.0)],
        )
    };
    let member = || vague("volume not legible");
    let found = vec![
        (spine(0, "KEEPER"), member()),
        (spine(1, "KEFPE"), None),
        (spine(2, "EVERBLAZE"), member()),
        (spine(3, "KEFPE"), None),
    ];
    assert_eq!(
        titles(&fitted(keeper(&KEEPER[..4]), found)),
        ["Keeper Saga", "Exile", "Everblaze", ""]
    );
}
