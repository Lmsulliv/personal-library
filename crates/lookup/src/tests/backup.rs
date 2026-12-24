//! Hardcover, asked only about what Open Library lacks.

use std::path::Path;

use tempfile::TempDir;

use super::*;
use crate::{Hardcover, OpenLibrary, SavedLookups};

fn emma() -> Value {
    json!({"slug": "emma", "title": "Emma", "author_names": ["Jane Austen"], "release_year": 1815,
           "isbns": ["9780141439587"]})
}

fn answer(found: &[Value]) -> Value {
    let hits: Vec<Value> = found.iter().map(|d| json!({"document": d})).collect();
    json!({"data": {"search": {"results": {"hits": hits}}}})
}

type Web = Arc<FakeWeb<Box<dyn Fn(&str) -> (u16, Value) + Send + Sync>>>;

fn hardcover(folder: Option<&Path>, status: u16, body: Value) -> (Arc<Hardcover>, Web) {
    let web: Web = FakeWeb::new(Box::new(move |_: &str| (status, body.clone())));
    let saved = folder.map(|f| Arc::new(SavedLookups::open(&f.join("lookups.sqlite"))));
    let backup =
        Hardcover::new("Bearer secret", saved).over(web.clone(), Arc::new(FakeClock::default()));
    (Arc::new(backup), web)
}

fn spine(texts: &[&str]) -> Region {
    region(
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| line(t, 10.0 * i as f64, 10.0, 9.0, 200.0))
            .collect(),
    )
}

fn look(backup: Arc<Hardcover>, region: Region, guess: bool) -> Option<Book> {
    let mut look = SecondLook::new(Arc::new(ShelfLibrary(vec![])), guess, None, Some(backup));
    look.look(&[(region, None)], true, None)
        .unwrap()
        .swap_remove(0)
        .1
}

#[test]
fn finds_what_open_library_lacks() {
    for guess in [true, false] {
        let (backup, _) = hardcover(None, 200, answer(&[emma()]));
        let book = look(backup, spine(&["EMMA", "JANE AUSTEN"]), guess).unwrap();
        assert_eq!(
            (&*book.key, &*book.title, &*book.authors[0]),
            ("hardcover:emma", "Emma", "Jane Austen")
        );
        assert_eq!((book.year, &*book.reason), (Some(1815), ""));
        assert!(book.basis.contains("Hardcover"));
    }
}

#[test]
fn not_asked_about_books_already_found() {
    let (backup, web) = hardcover(None, 200, answer(&[emma()]));
    let found = [(
        spine(&["DUNE", "HERBERT"]),
        Some(book(&doc("Dune", "Frank Herbert"), 0.9)),
    )];
    let mut look = SecondLook::new(Arc::new(ShelfLibrary(vec![])), true, None, Some(backup));
    assert_eq!(look.look(&found, true, None).unwrap()[0].1, found[0].1);
    assert!(web.sent().is_empty());
}

#[test]
fn matches_as_strictly_as_open_library() {
    for texts in [["DUNE", "FRANK HERBERT"], ["EMMA", "SOMETHING"]] {
        let (backup, _) = hardcover(None, 200, answer(&[emma()]));
        assert_eq!(look(backup, spine(&texts), true), None);
    }
}

#[test]
fn only_the_exact_isbn_counts() {
    let find = |isbn: &str| {
        let (backup, _) = hardcover(None, 200, answer(&[emma()]));
        look(
            backup,
            Region {
                isbn: Some(isbn.into()),
                ..spine(&[])
            },
            true,
        )
        .and_then(|b| b.isbn)
    };
    assert_eq!(find("9780141439587").unwrap(), "9780141439587");
    assert_eq!(find("9780441172719"), None);
}

#[test]
fn token_is_sent_once_prefixed() {
    let (backup, web) = hardcover(None, 200, answer(&[]));
    backup.get(&[("q", "emma")]).unwrap();
    assert!(
        web.sent()[0]
            .headers
            .contains(r#"("Authorization", "Bearer secret")"#)
    );
}

#[test]
fn refused_token_is_reported_and_not_retried() {
    let (backup, web) = hardcover(None, 401, json!({"error": "secret"}));
    let mut look = SecondLook::new(
        Arc::new(ShelfLibrary(vec![])),
        true,
        None,
        Some(backup.clone()),
    );
    let found = [
        (spine(&["EMMA", "JANE AUSTEN"]), None),
        (spine(&["DUNE", "FRANK HERBERT"]), None),
    ];
    assert!(
        look.look(&found, true, None)
            .unwrap()
            .iter()
            .all(|(_, b)| b.is_none())
    );
    assert_eq!(web.sent().len(), 1);
    let failed = backup.get(&[("q", "emma")]).unwrap_err().to_string();
    assert!(failed.contains("HARDCOVER_TOKEN") && !failed.contains("secret"));
}

#[test]
fn token_stays_out_of_messages() {
    let (backup, _) = hardcover(None, 200, json!({"errors": "Bearer secret has expired"}));
    let failed = backup.get(&[("q", "emma")]).unwrap_err().to_string();
    assert_eq!(
        failed,
        r#"unexpected answer: {"errors":"Bearer ... has expired"}"#
    );
}

#[test]
fn failures_are_not_saved_as_nothing_found() {
    let folder = TempDir::new().unwrap();
    for (status, body) in [
        (429, answer(&[])),
        (200, json!({"errors": [{"message": "timeout"}]})),
    ] {
        let (failing, web) = hardcover(Some(folder.path()), status, body);
        assert!(failing.get(&[("q", "emma")]).is_err());
        assert_eq!(web.sent().len(), 3);
    }
    let (working, _) = hardcover(Some(folder.path()), 200, answer(&[emma()]));
    assert_eq!(working.get(&[("q", "emma")]).unwrap().len(), 1);
}

#[test]
fn answers_are_saved_apart_from_open_librarys() {
    let folder = TempDir::new().unwrap();
    hardcover(Some(folder.path()), 200, answer(&[emma()]))
        .0
        .get(&[("q", "emma")])
        .unwrap();
    let (again, web) = hardcover(Some(folder.path()), 200, answer(&[]));
    assert_eq!(again.get(&[("q", "emma")]).unwrap()[0]["title"], "Emma");
    assert!(web.sent().is_empty());
    let saved = Arc::new(SavedLookups::open(&folder.path().join("lookups.sqlite")));
    let empty = FakeWeb::new(|_| (200, json!({"docs": []})));
    let library =
        OpenLibrary::new(Some(saved), "", None).over(empty, Arc::new(FakeClock::default()));
    assert!(library.get(&[("q", "emma")]).unwrap().is_empty());
}
