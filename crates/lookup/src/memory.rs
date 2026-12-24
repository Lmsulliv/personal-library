//! Confirmed books from every scan so far.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use bookspotter_core::matching::identity;
use bookspotter_core::{Book, Series, log};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::ser::{PrettyFormatter, Serializer};

use crate::catalogue::locked;

type Books = IndexMap<Vec<String>, Book>;

/// Confirmed books from every scan so far. Guesses are never kept: they would
/// count as evidence next time, and so confirm their own mistakes.
///
/// Cheap to share between threads: methods take `&self`.
pub struct Memory(Mutex<Shelf>);

struct Shelf {
    /// None if the file should be left alone.
    path: Option<PathBuf>,
    books: Books,
}

/// A book as the file has it. A row that lacks a field is damaged.
#[derive(Serialize, Deserialize)]
struct Row {
    key: String,
    title: String,
    authors: Vec<String>,
    #[serde(deserialize_with = "Option::deserialize")]
    year: Option<i64>,
    series: Vec<(String, String, String)>,
    #[serde(deserialize_with = "Option::deserialize")]
    cover: Option<i64>,
}

impl Memory {
    /// Never fails: a damaged file is reported and left alone.
    pub fn open(path: PathBuf) -> Memory {
        Memory(Mutex::new(match load(&path) {
            Ok(books) => Shelf {
                path: Some(path),
                books,
            },
            Err(e) => {
                log(format!(
                    "Not using remembered books, {} is unreadable: {e}",
                    path.display()
                ));
                Shelf {
                    path: None,
                    books: Books::new(),
                } // it may be repairable
            }
        }))
    }

    /// Remember a confirmed book; guesses are ignored.
    pub fn add(&self, book: &Book) {
        let shelf = &mut *locked(&self.0);
        let name = identity(book);
        if book.is_guess() || shelf.books.contains_key(&name) {
            return;
        }
        shelf.books.insert(name, book.clone());
        let Some(path) = &shelf.path else { return };
        // Another run may have added some.
        let saved = load(path).and_then(|mut books| {
            books.extend(shelf.books.clone());
            shelf.books = books;
            save(path, &shelf.books)
        });
        if let Err(e) = saved {
            log(format!("Could not save remembered books: {e}"));
            shelf.path = None;
        }
    }

    /// In the order they were first remembered.
    pub fn books(&self) -> Vec<Book> {
        locked(&self.0).books.values().cloned().collect()
    }
}

fn load(path: &Path) -> anyhow::Result<Books> {
    let text = match fs::read_to_string(path) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Books::new()),
        text => text?,
    };
    let books = serde_json::from_str::<Vec<Row>>(&text)?
        .into_iter()
        .map(|row| {
            let series = row.series.into_iter().map(|(key, name, position)| Series {
                key,
                name,
                position,
            });
            let book = Book {
                key: row.key,
                title: row.title,
                authors: row.authors,
                year: row.year,
                confidence: 1.0,
                series: series.collect(),
                cover: row.cover,
                ..Book::default()
            };
            (identity(&book), book)
        });
    Ok(books.collect())
}

/// Written as the Python version does: `json.dumps(rows, indent=1, ensure_ascii=False)`.
fn save(path: &Path, books: &Books) -> anyhow::Result<()> {
    let rows: Vec<Row> = books
        .values()
        .cloned()
        .map(|b| Row {
            key: b.key,
            title: b.title,
            authors: b.authors,
            year: b.year,
            series: b
                .series
                .into_iter()
                .map(|s| (s.key, s.name, s.position))
                .collect(),
            cover: b.cover,
        })
        .collect();
    let mut text = Vec::new();
    rows.serialize(&mut Serializer::with_formatter(
        &mut text,
        PrettyFormatter::with_indent(b" "),
    ))?;
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder)?;
    }
    let part = path.with_extension(format!("{}.part", std::process::id()));
    fs::write(&part, text)?;
    fs::rename(&part, path)?;
    Ok(())
}
