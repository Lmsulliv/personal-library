use std::fs;
use std::path::Path;

use tempfile::TempDir;

use super::*;
use crate::Memory;

const TITLES: [&str; 4] = ["Unsouled", "Blackflame", "Skysworn", "Reaper"];

fn confirmed(title: &str) -> Book {
    book(&doc(title, "Will Wight"), 0.9)
}

/// A memory of these titles, as the next run would read it.
fn remember(path: &Path, titles: &[&str], reason: &str) -> Memory {
    let memory = Memory::open(path.into());
    for t in titles {
        memory.add(&Book {
            reason: reason.into(),
            ..confirmed(t)
        });
    }
    Memory::open(path.into())
}

fn look(text: &str, remembered: &[&str]) -> Option<Book> {
    let folder = TempDir::new().unwrap();
    let memory = Arc::new(remember(
        &folder.path().join("library.json"),
        remembered,
        "",
    ));
    let mut docs: Vec<Value> = TITLES.iter().map(|t| doc(t, "Will Wight")).collect();
    docs.push(doc("Reaper", "Someone Else"));
    let found = [(region(vec![line(text, 0.0, 10.0, 30.0, 200.0)]), None)];
    let mut look = SecondLook::new(Arc::new(ShelfLibrary(docs)), true, Some(memory), None);
    look.look(&found, true, None).unwrap().swap_remove(0).1
}

#[test]
fn guesses_are_not_remembered() {
    let folder = TempDir::new().unwrap();
    assert!(
        remember(&folder.path().join("library.json"), &["Reaper"], "a hunch")
            .books()
            .is_empty()
    );
}

#[test]
fn remembered_book_is_recognised_again() {
    let book = look("REAPER", &["Unsouled", "Blackflame", "Reaper"]).unwrap();
    assert_eq!(
        (&*book.title, &*book.authors[0], &*book.reason),
        ("Reaper", "Will Wight", "")
    );
    assert!(book.basis.contains("earlier scan"));
}

#[test]
fn memory_alone_only_guesses_at_new_books() {
    let book = look("REAPER", &["Unsouled", "Blackflame", "Skysworn"]).unwrap();
    assert_eq!(book.authors, ["Will Wight"]);
    assert!(book.reason.contains("earlier scans"));
}

#[test]
fn memory_needs_support_from_the_scene() {
    assert_eq!(look("COOKING PASTA", &TITLES), None);
    assert_eq!(look("REAPER", &[]), None);
}

#[test]
fn two_runs_at_once_keep_each_others_books() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("library.json");
    let (a, b) = (Memory::open(path.clone()), Memory::open(path.clone()));
    a.add(&confirmed("Unsouled"));
    b.add(&confirmed("Reaper"));
    assert_eq!(Memory::open(path).books().len(), 2);
}

#[test]
fn damaged_file_is_left_alone() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("library.json");
    for damaged in [
        "[{oops",
        r#"[{"key": "a", "title": "A", "authors": [], "series": [], "cover": null}]"#,
    ] {
        fs::write(&path, damaged).unwrap();
        assert!(remember(&path, &["Reaper"], "").books().is_empty());
        assert_eq!(fs::read_to_string(&path).unwrap(), damaged);
    }
}

#[test]
fn file_looks_as_python_writes_it() {
    let folder = TempDir::new().unwrap();
    let path = folder.path().join("library.json");
    let mut book = book(&volume("Käse \"x\"", "É", "S", "Set", 1), 0.9);
    (book.key, book.year) = ("/works/1".into(), Some(1999));
    Memory::open(path.clone()).add(&book);
    let expected = "[\n {\n  \"key\": \"/works/1\",\n  \"title\": \"Käse \\\"x\\\"\",\n  \"authors\": [\n   \"É\"\n  ],\n  \
                    \"year\": 1999,\n  \"series\": [\n   [\n    \"S\",\n    \"Set\",\n    \"1\"\n   ]\n  ],\n  \
                    \"cover\": null\n }\n]";
    assert_eq!(fs::read_to_string(&path).unwrap(), expected);
}
