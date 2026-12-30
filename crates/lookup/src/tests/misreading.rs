//! Choosing between books that are spelled much like a misread text.

use super::*;

/// Suggests all its books for any misread text, and otherwise only knows its authors.
struct Suggesting(Vec<Value>);

impl Catalogue for Suggesting {
    fn get(&self, params: &[(&str, &str)]) -> Result<Docs, LookupFailed> {
        let by = |d: &&Value, name: &str| d["author_name"][0].as_str() == Some(name);
        let docs = match params {
            [("author", name), ..] => self.0.iter().filter(|d| by(d, name)).cloned().collect(),
            _ => Vec::new(),
        };
        Ok(Arc::new(docs))
    }

    fn misread(&self, _words: &[String]) -> Result<Vec<Value>, LookupFailed> {
        Ok(self.0.clone())
    }

    fn requests(&self) -> u64 {
        0
    }
}

/// Of books with a title, an author and a number of editions, the one a spine is taken for.
fn choose(books: &[(&str, &str, u64)], texts: &[&str]) -> Option<Book> {
    let books = books
        .iter()
        .enumerate()
        .map(|(i, (title, author, editions))| {
            let authors: Vec<&str> = [*author].into_iter().filter(|a| !a.is_empty()).collect();
            json!({"key": format!("/works/OL{i}W"), "title": title, "author_name": authors,
               "edition_count": editions})
        });
    let library = Arc::new(Suggesting(books.collect()));
    let lines = texts.iter().enumerate();
    let lines = lines.map(|(i, t)| line(t, 0.0, 40.0 * i as f64, 300.0, 30.0));
    let found = [(region(lines.collect()), None)];
    let mut look = SecondLook::new(library, true, None, None);
    look.look(&found, true, None).unwrap().swap_remove(0).1
}

#[test]
fn the_closest_title_is_not_passed_over_for_a_surer_one() {
    // One word is never sure, but it does show that the longer title is wrong.
    let books = [
        ("Dragons of the Watch", "Donita Paul", 9),
        ("Dragonwatch", "Brandon Mull", 9),
    ];
    let book = choose(&books, &["DRAGONWATCH"]).unwrap();
    assert!(book.title == "Dragonwatch" && book.is_guess(), "{book:?}");
}

#[test]
fn a_shorter_title_does_not_rule_out_one_that_says_more() {
    let books = [
        ("Communication", "Ann Other", 60),
        ("Nonviolent Communication", "Marshall Rosenberg", 5),
    ];
    let book = choose(&books, &["NONVIOLENT COMMUNICATIOM"]).unwrap();
    assert_eq!(book.title, "Nonviolent Communication");
    assert!(!book.is_guess(), "{book:?}");
}

#[test]
fn a_title_of_one_word_has_to_stand_out() {
    let of = |editions| {
        let books = [
            ("Beyond", "Ann Other", editions),
            ("Beyond", "Bertha Mason", 9),
            ("Beyond", "Oswald Quimby", 9),
            ("Beyond", "Klaus Weege", 9),
            ("Beyond", "Ridgley Minos", 9),
        ];
        choose(&books, &["BEYOND"])
    };
    assert_eq!(of(2), None);
    assert_eq!(of(80).unwrap().authors, ["Ann Other"]);
}

#[test]
fn of_two_spellings_the_common_one_counts() {
    let books = [
        ("Rythm of War", "Brandon Sanderson", 1),
        ("Rhythm of War", "Brandon Sanderson", 30),
    ];
    let book = choose(&books, &["YTHMOFWAR", "BRANDON SANDERSON"]).unwrap();
    assert_eq!(book.title, "Rhythm of War");
}

#[test]
fn an_entry_without_an_author_is_never_sure() {
    let books = [("City Farmhouse Style", "", 1)];
    let book = choose(&books, &["CITY FARMHOUSE STYLF"]);
    assert!(book.is_none_or(|b| b.is_guess()));
}

#[test]
fn a_title_that_is_little_of_what_is_there_is_not_sure() {
    let books = [("The American People", "Gary Nash", 9)];
    let lines = [
        "AMERICAM PEOPLE",
        "IN DEPRESSION AND",
        "WAR, 1929-1945",
        "OXFORD",
    ];
    assert!(choose(&books, &lines).unwrap().is_guess());
    let book = choose(&books, &["AMERICAM PEOPLE", "OXFORD"]).unwrap();
    assert!(!book.is_guess(), "{book:?}");
}

#[test]
fn of_several_lines_the_one_read_best_counts() {
    let books = [
        ("Leading by Meaning", "Ann Other", 1),
        ("Nurturing Resilience", "Kathy Kain", 3),
    ];
    let lines = ["LENDING BY MEANIMG", "NURTURING RESILIEMCE", "TERDELL KRIN"];
    let book = choose(&books, &lines).unwrap();
    assert!(
        book.title == "Nurturing Resilience" && book.is_guess(),
        "{book:?}"
    );
}

/// The book that a spine is taken for beside one of Brandon Sanderson's.
fn beside_sanderson(texts: &[&str]) -> Option<Book> {
    let docs = ["Mistborn", "Skyward", "Mistakes"].map(|t| doc(t, "Brandon Sanderson"));
    let mut docs = docs.to_vec();
    docs[0]["edition_count"] = json!(30);
    docs.push(doc("Mistress", "James Patterson"));
    let lines = texts.iter().enumerate();
    let lines = lines.map(|(i, t)| line(t, 60.0 + 20.0 * i as f64, 0.0, 15.0, 200.0));
    let known = Book {
        key: "/works/Elantris".into(),
        title: "Elantris".into(),
        authors: vec!["Brandon Sanderson".into()],
        confidence: 0.9,
        ..Book::default()
    };
    let title = line("ELANTRIS", 0.0, 0.0, 30.0, 200.0);
    let found = [
        (region(vec![title]), Some(known)),
        (region(lines.collect()), None),
    ];
    struct Authors(Vec<Value>);
    impl Catalogue for Authors {
        fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
            let author = param(params, "author").unwrap_or_default();
            Ok(Arc::new(by_author(&self.0, author)))
        }
    }
    let mut look = SecondLook::new(Arc::new(Authors(docs)), true, None, None);
    look.look(&found, true, None).unwrap().swap_remove(1).1
}

#[test]
fn the_start_of_a_title_will_do_beside_its_author() {
    let book = beside_sanderson(&["BRANDOD SAODERSON", "MIST"]).unwrap();
    assert!(book.title == "Mistborn" && book.is_guess(), "{book:?}");
    // Not without the author, if it could be any of several words, or if none begins like it.
    for texts in [
        &["MIST"][..],
        &["SANDERSON", "MIST", "FALLEN"],
        &["SANDERSON", "WARB"],
    ] {
        let book = beside_sanderson(texts);
        assert!(book.is_none_or(|b| b.title != "Mistborn"), "{texts:?}");
    }
}

/// What a spine is taken for between two books by Rick Riordan.
fn beside_riordan(texts: &[&str]) -> Option<Book> {
    let of = |title: &str| volume(title, "Rick Riordan", "K", "Kane Chronicles", 1);
    let docs = vec![
        doc("The Lost Hero", "Rick Riordan"),
        doc("The Titan's Curse", "Rick Riordan"),
        doc("The Lightning Thief", "Rick Riordan"),
        doc("Rick Riordan", "Rick Riordan"),
        of("The Red Pyramid"),
        of("Kane Chronicles"),
    ];
    let place = |x: f64| Region::new([x, 0.0, x + 40.0, 300.0], vec![]);
    let mut middle = place(50.0);
    let lines = texts.iter().enumerate();
    middle.lines = lines
        .map(|(i, t)| line(t, 55.0 + 12.0 * i as f64, 20.0, 10.0, 200.0))
        .collect();
    let known = |i: usize| Some(book(&docs[i], 0.9));
    let found = vec![
        (place(0.0), known(0)),
        (middle, None),
        (place(100.0), known(4)),
    ];
    second_look(Arc::new(ShelfLibrary(docs)), found).swap_remove(1)
}

#[test]
fn badly_read_titles_are_compared_with_books_by_authors_around_them() {
    for (texts, title) in [
        (&["011", "FHE TIRAN'T CURSE"][..], "The Titan's Curse"),
        (&["TNTHE", "LICHINING THEP"], "The Lightning Thief"),
    ] {
        let book = beside_riordan(texts).unwrap();
        assert!(book.title == title && book.is_guess(), "{book:?}");
        assert!(book.reason.contains("same author"), "{book:?}");
    }
    // Not what is like none of them, or only says who wrote it or which series it is from, nor a
    // misread and small part of a longer text.
    for texts in [
        &["GARDEN KITCHENS"][..],
        &["RICK RIORDON"],
        &["KANE CHRONIGLES"],
        &["FHE TIRAN'T CURSE", "A HISTORY OF SHIPBUILDING IN NORWAY"],
    ] {
        let book = beside_riordan(texts);
        let read = |b: &Book| !b.is_guess() || b.reason.starts_with("partly matches");
        assert!(!book.as_ref().is_some_and(read), "{texts:?}: {book:?}");
    }
}
