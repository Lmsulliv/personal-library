//! The books found so far: printed, and saved as CSV or JSON.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Arc, LazyLock};

use anyhow::Result;
use bookspotter_core::Book;
use bookspotter_core::matching::identity;
use bookspotter_lookup::{Hardcover, Memory};
use regex::Regex;
use serde::Serialize;

/// Pixels on the long side; below this, a full shelf's spines are hard to read.
const SMALL_PHOTO: i32 = 1600;

/// One saved book. The order of the fields is that of the columns.
#[derive(Clone, Debug, Serialize)]
pub struct Row {
    pub status: &'static str,
    pub title: String,
    pub authors: String,
    pub year: Option<i64>,
    pub isbn: Option<String>,
    pub confidence: f64,
    pub source: String,
    pub openlibrary: String,
    pub guess_reason: String,
    pub hardcover: String,
}

const GUESS: &str = "guess";
const IDENTIFIED: &str = "identified";

/// Distinct books seen so far.
pub struct Results {
    path: Option<PathBuf>,
    memory: Option<Arc<Memory>>,
    rows: Vec<Row>,
    places: HashMap<Vec<String>, usize>,
}

impl Results {
    pub fn new(path: Option<PathBuf>, memory: Option<Arc<Memory>>) -> Results {
        Results {
            path,
            memory,
            rows: Vec::new(),
            places: HashMap::new(),
        }
    }

    pub fn add(&mut self, book: &Book, source: &str) -> Result<()> {
        if let Some(memory) = &self.memory {
            memory.add(book);
        }
        let key = identity(book);
        let place = self.places.get(&key).copied();
        let old = place.map(|i| &self.rows[i]);
        if old.is_some_and(|o| o.status == IDENTIFIED) && book.is_guess() {
            return Ok(());
        }
        let upgraded = old.is_some_and(|o| o.status == GUESS) && !book.is_guess();
        if old.is_none() || upgraded {
            println!("{}", announce(book, source));
        } else if old.is_some_and(|o| o.confidence >= book.confidence) {
            return Ok(());
        }
        let backup = book.key.strip_prefix(Hardcover::KEY);
        let row = Row {
            status: if book.is_guess() { GUESS } else { IDENTIFIED },
            title: book.title.clone(),
            authors: book.authors.join("; "),
            year: book.year,
            isbn: book.isbn.clone(),
            confidence: book.confidence,
            source: old.map_or_else(|| source.to_owned(), |o| o.source.clone()),
            openlibrary: if backup.is_some() {
                String::new()
            } else {
                format!("https://openlibrary.org{}", book.key)
            },
            guess_reason: book.reason.clone(),
            hardcover: backup
                .map(|slug| format!("https://hardcover.app/books/{slug}"))
                .unwrap_or_default(),
        };
        match place {
            Some(i) => self.rows[i] = row,
            None => {
                self.places.insert(key, self.rows.len());
                self.rows.push(row);
            }
        }
        self.save()
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    /// Written beside the file and then moved, so that it is never half there.
    pub fn save(&self) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let mut name = path.file_name().unwrap_or_default().to_owned();
        name.push(".part");
        let part = path.with_file_name(name);
        let mut file = BufWriter::new(File::create(&part)?);
        if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            serde_json::to_writer_pretty(&mut file, &self.rows)?;
        } else {
            let mut table = csv::WriterBuilder::new()
                .has_headers(false)
                .terminator(csv::Terminator::CRLF)
                .from_writer(&mut file);
            table.write_record([
                "status",
                "title",
                "authors",
                "year",
                "isbn",
                "confidence",
                "source",
                "openlibrary",
                "guess_reason",
                "hardcover",
            ])?;
            for row in &self.rows {
                table.serialize(row)?;
            }
            table.flush()?;
        }
        file.flush()?;
        drop(file);
        std::fs::rename(part, path)?;
        Ok(())
    }
}

fn announce(book: &Book, source: &str) -> String {
    let guess = if book.is_guess() { "guess " } else { "" };
    let isbn = book
        .isbn
        .as_ref()
        .map(|i| format!("  ISBN {i}"))
        .unwrap_or_default();
    let why = if book.is_guess() {
        &book.reason
    } else {
        &book.basis
    };
    let why = if why.is_empty() {
        String::new()
    } else {
        format!("\n    why: {why}")
    };
    format!(
        "[{guess}{:.0}%] {book}{isbn}  <- {source}{why}",
        book.confidence * 100.0
    )
}

/// Advice for a crowded photo with too few pixels; a few large covers are fine.
pub fn small_photo(height: i32, width: i32, name: &str, count: usize) -> Option<String> {
    static REDUCED: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"_1_\d{3}_[a-z]\.\w+$").unwrap());
    if height.max(width) >= SMALL_PHOTO || count <= 5 {
        return None;
    }
    let advice = if REDUCED.is_match(name) {
        // what Apple Photos calls its reduced copies
        "the name suggests a reduced copy from Apple Photos, so try File > Export > Export Unmodified Original there"
    } else {
        "use the original photo if you have it, or photograph fewer books at a time"
    };
    Some(format!(
        "{name}: only {width}x{height} pixels, so small lettering may be misread; {advice}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book(key: &str, title: &str, author: &str, confidence: f64) -> Book {
        Book {
            key: key.into(),
            title: title.into(),
            authors: vec![author.into()],
            confidence,
            ..Book::default()
        }
    }

    #[test]
    fn saved_results_link_to_the_right_site() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("books.csv");
        let mut results = Results::new(Some(path.clone()), None);
        results
            .add(&book("/works/Dune", "Dune", "Frank Herbert", 0.9), "a.jpg")
            .unwrap();
        results
            .add(&book("hardcover:emma", "Emma", "Jane Austen", 1.0), "a.jpg")
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(path).unwrap(),
            "status,title,authors,year,isbn,confidence,source,openlibrary,guess_reason,hardcover\r\n\
             identified,Dune,Frank Herbert,,,0.9,a.jpg,https://openlibrary.org/works/Dune,,\r\n\
             identified,Emma,Jane Austen,,,1.0,a.jpg,,,https://hardcover.app/books/emma\r\n"
        );
    }

    #[test]
    fn json_is_written_when_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("books.JSON");
        let results = Results::new(Some(path.clone()), None);
        results.save().unwrap();
        assert_eq!(std::fs::read_to_string(path).unwrap(), "[]");
    }

    #[test]
    fn only_confirmed_results_are_added_to_memory() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("library.json");
        let mut results = Results::new(None, Some(Arc::new(Memory::open(path.clone()))));
        results
            .add(
                &book("/works/Unsouled", "Unsouled", "Will Wight", 0.9),
                "a.jpg",
            )
            .unwrap();
        let hunch = Book {
            reason: "a hunch".into(),
            ..book("/works/Reaper", "Reaper", "Will Wight", 0.5)
        };
        results.add(&hunch, "a.jpg").unwrap();
        let titles: Vec<String> = Memory::open(path)
            .books()
            .into_iter()
            .map(|b| b.title)
            .collect();
        assert_eq!(titles, ["Unsouled"]);
    }

    #[test]
    fn a_guess_gives_way_to_a_confirmed_book_but_not_the_reverse() {
        let mut results = Results::new(None, None);
        let sure = book("/works/Dune", "Dune", "Frank Herbert", 0.8);
        let guess = Book {
            reason: "a hunch".into(),
            confidence: 0.9,
            ..sure.clone()
        };
        for (b, source, status) in [
            (&guess, "a", GUESS),
            (&sure, "b", IDENTIFIED),
            (&guess, "c", IDENTIFIED),
        ] {
            results.add(b, source).unwrap();
            assert_eq!(
                (results.rows().len(), results.rows()[0].status),
                (1, status)
            );
        }
        assert_eq!(
            (
                results.rows()[0].source.as_str(),
                results.rows()[0].confidence
            ),
            ("a", 0.8)
        );
    }

    #[test]
    fn warns_only_when_crowded_and_small() {
        assert!(
            small_photo(1024, 768, "shelf.jpg", 60)
                .unwrap()
                .contains("768x1024")
        );
        assert_eq!(small_photo(1024, 768, "covers.jpg", 5), None);
        assert_eq!(small_photo(4032, 3024, "shelf.jpg", 60), None);
    }

    #[test]
    fn recognises_reduced_copies_from_apple_photos() {
        let advice = |name| {
            small_photo(1024, 768, name, 60)
                .unwrap()
                .contains("Export Unmodified")
        };
        assert!(advice("3584C51A_1_105_c.jpeg"));
        assert!(!advice("shelf_1.jpeg"));
    }
}
