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
