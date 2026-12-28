//! Makes a `LocalLibrary` from Hardcover's catalogue.
//!
//! Hardcover publishes no files to download, so its books are asked for a page at a time, as many
//! in each as it allows. Every page is kept as a file, so an interrupted download can carry on.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use bookspotter_core::log;
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use serde::Deserialize;
use serde_json::{Value, json};
use tantivy::TantivyDocument;

use crate::catalogue::{Hardcover, bearer, locked};
use crate::dump::{Summary, write_index};
use crate::local::{Fields, isbn_core, isbn_from_core};
use crate::web::{Clock, Http, Request, SystemClock, Transport};

/// The most books that Hardcover gives at once.
const PAGE: usize = 1000;
/// Seconds between requests: it allows 60 a minute.
const GAP: f64 = 1.0;
/// Seconds to wait for an answer. Hardcover itself gives up after 30.
const PATIENCE: u64 = 45;
/// Tries for one page, with waits that double from 2 seconds to at most a minute.
const TRIES: i32 = 8;

/// Only books in good standing, not those deleted or merged with others.
const BOOKS: &str = r#"query ($after: Int!, $limit: Int!) {
  books(limit: $limit, order_by: {id: asc}, where: {id: {_gt: $after}, book_status_id: {_eq: 1}}) {
    id slug title subtitle release_year editions_count alternative_titles
    contributions(order_by: {id: asc}) { author { name } }
    book_series { position series { id name } }
    editions(order_by: {users_count: desc},
             where: {_or: [{isbn_13: {_is_null: false}}, {isbn_10: {_is_null: false}}]}) { isbn_13 isbn_10 }
  }
}"#;
const LAST: &str = "query { books(limit: 1, order_by: {id: desc}) { id } }";

/// The pages downloaded so far, each named for the last book in it.
pub struct Pages {
    folder: PathBuf,
}

impl Pages {
    /// Its folder in the folder for downloads.
    pub const FOLDER: &str = "hardcover";
    /// Holds the day the download was begun.
    const DATE: &str = "date";
    /// There once every page is.
    const COMPLETE: &str = "complete";

    pub fn new(folder: &Path) -> Pages {
        Pages {
            folder: folder.into(),
        }
    }

    pub fn is_complete(&self) -> bool {
        self.folder.join(Self::COMPLETE).exists()
    }

    /// The pages in order, by the last book in each.
    fn files(&self) -> Result<Vec<(u64, PathBuf)>> {
        let mut files = Vec::new();
        let folder = &self.folder;
        for file in fs::read_dir(folder).with_context(|| format!("no folder {folder:?}"))? {
            let file = file?;
            let name = file.file_name().to_string_lossy().into_owned();
            if let Some(last) = name.strip_suffix(".json.gz").and_then(|n| n.parse().ok()) {
                files.push((last, file.path()));
            }
        }
        files.sort();
        Ok(files)
    }

    fn save(&self, last: u64, books: &Value) -> Result<()> {
        let part = self.folder.join("page.part");
        let mut file = GzEncoder::new(File::create(&part)?, Compression::default());
        serde_json::to_writer(&mut file, books)?;
        file.finish()?.sync_all()?;
        fs::rename(part, self.folder.join(format!("{last}.json.gz")))?;
        Ok(())
    }

    /// Forget them, once there is an index.
    pub fn delete(self) -> Result<()> {
        Ok(fs::remove_dir_all(self.folder)?)
    }
}

/// Asks Hardcover for all its books.
pub struct Download {
    headers: Vec<(&'static str, String)>,
    /// Kept to take it out of messages.
    token: String,
    http: Arc<dyn Transport>,
    clock: Arc<dyn Clock>,
    /// When the next request may be sent.
    next: Mutex<f64>,
}

impl Download {
    pub fn new(token: &str) -> Download {
        let token = bearer(token);
        Download {
            headers: vec![
                ("User-Agent", "bookspotter/1.0".into()),
                ("Authorization", format!("Bearer {token}")),
            ],
            token,
            http: Arc::new(Http::default()),
            clock: Arc::new(SystemClock::default()),
            next: Mutex::new(0.0),
        }
    }

    /// The same over another network and clock, for tests.
    pub fn over(mut self, http: Arc<dyn Transport>, clock: Arc<dyn Clock>) -> Download {
        (self.http, self.clock) = (http, clock);
        self
    }

    /// Get the pages that aren't there yet. `today` is noted if there are none.
    pub fn run(&self, pages: &Pages, today: &str) -> Result<()> {
        if pages.is_complete() {
            return Ok(());
        }
        fs::create_dir_all(&pages.folder)?;
        let mut after = pages.files()?.last().map_or(0, |(last, _)| *last);
        if after == 0 {
            fs::write(pages.folder.join(Pages::DATE), today)?;
        } else {
            log(format!("Carrying on after book {after}."));
        }
        let end = self.books(&json!({"query": LAST}))?;
        let end = last_id(&end).context("Hardcover has no books")?;
        for n in 1.. {
            let variables = json!({"after": after, "limit": PAGE});
            let books = self.books(&json!({"query": BOOKS, "variables": variables}))?;
            // Only an empty page is the last: a short one may be due to a new limit.
            let Some(last) = last_id(&books) else { break };
            ensure!(last > after, "Hardcover sent the same books again");
            pages.save(last, &books)?;
            after = last;
            if n % 100 == 0 {
                let part = 100.0 * after as f64 / end.max(after) as f64;
                let left = end.saturating_sub(after).div_ceil(PAGE as u64 * 60);
                log(format!("  {part:.0}%, about {left} minutes left"));
            }
        }
        ensure!(after > 0, "Hardcover has no books");
        fs::write(pages.folder.join(Pages::COMPLETE), "")?;
        Ok(())
    }

    /// The books in the answer to one question, which is asked again if need be.
    fn books(&self, question: &Value) -> Result<Value> {
        let mut why = String::new();
        for n in 0..TRIES {
            if n > 0 {
                self.clock.sleep(2_f64.powi(n).min(60.0));
            }
            self.wait_turn();
            let reply = self.http.send(Request {
                url: Hardcover::URL,
                params: Vec::new(),
                post: Some(question.clone()),
                headers: &self.headers,
                timeout: Duration::from_secs(PATIENCE),
            });
            let reply = match reply {
                Ok(reply) => reply,
                Err(e) => {
                    why = self.without_token(&e);
                    continue;
                }
            };
            let start: String = String::from_utf8_lossy(&reply.body)
                .chars()
                .take(200)
                .collect();
            let start = self.without_token(&start);
            if matches!(reply.status, 400 | 401 | 403) {
                bail!(
                    "Hardcover refused the request or the token in HARDCOVER_TOKEN (HTTP {}): {start}",
                    reply.status
                );
            }
            // GraphQL reports errors with HTTP 200
            if reply.ok()
                && let Ok(mut answer) = serde_json::from_slice::<Value>(&reply.body)
                && answer["data"]["books"].is_array()
            {
                return Ok(answer["data"]["books"].take());
            }
            why = format!("HTTP {}: {start}", reply.status);
        }
        bail!(
            "Hardcover isn't answering ({why}). It allows 5000 requests a day, so try again later: \
             the download carries on where it stopped."
        )
    }

    /// Space out requests from one to the next, however long the answers take.
    fn wait_turn(&self) {
        let mut next = locked(&self.next);
        self.clock.sleep((*next - self.clock.now()).max(0.0));
        *next = self.clock.now() + GAP;
    }

    fn without_token(&self, message: &str) -> String {
        if self.token.is_empty() {
            message.into()
        } else {
            message.replace(&self.token, "...")
        }
    }
}

fn last_id(books: &Value) -> Option<u64> {
    books.as_array()?.last()?["id"].as_u64()
}

// ---------------------------------------------------------------- books

#[derive(Deserialize)]
struct Entry {
    slug: Option<String>,
    title: Option<String>,
    subtitle: Option<String>,
    release_year: Option<i64>,
    editions_count: Option<u64>,
    #[serde(default)]
    alternative_titles: Value,
    contributions: Vec<Contribution>,
    book_series: Vec<Part>,
    editions: Vec<Edition>,
}

#[derive(Deserialize)]
struct Contribution {
    author: Option<Named>,
}

#[derive(Deserialize)]
struct Part {
    position: Option<f64>,
    series: Option<Group>,
}

#[derive(Deserialize)]
struct Group {
    id: Option<u64>,
    name: Option<String>,
}

#[derive(Deserialize)]
struct Named {
    name: Option<String>,
}

#[derive(Deserialize)]
struct Edition {
    isbn_13: Option<String>,
    isbn_10: Option<String>,
}

/// The entry for one book, with its answer in the form that `Hardcover` gives. That passes the series
/// on only if asked for one, for the reason given there.
fn entry(book: &Entry, fields: &Fields) -> Option<TantivyDocument> {
    let filled = |text: &Option<String>| {
        let text = text.as_deref().map(str::trim).filter(|t| !t.is_empty());
        text.map(String::from)
    };
    let (slug, title) = (filled(&book.slug)?, filled(&book.title)?);
    let count = book.editions_count.unwrap_or(0);
    let mut doc = TantivyDocument::new();
    doc.add_text(fields.title, &title);
    doc.add_u64(fields.editions, count);
    let others = book.alternative_titles.as_array().into_iter().flatten();
    let others = others.filter_map(Value::as_str).map(String::from);
    for text in others.chain(filled(&book.subtitle)) {
        doc.add_text(fields.subtitle, text);
    }
    let mut authors: Vec<String> = Vec::new();
    for person in &book.contributions {
        if let Some(name) = person.author.as_ref().and_then(|a| filled(&a.name))
            && !authors.contains(&name)
        {
            doc.add_text(fields.author, &name);
            authors.push(name);
        }
    }
    let (mut keys, mut names, mut positions) = (Vec::new(), Vec::new(), Vec::new());
    for part in &book.book_series {
        let Some(series) = &part.series else { continue };
        let Some(name) = filled(&series.name) else {
            continue;
        };
        doc.add_text(fields.series_name, &name);
        keys.push(format!("{}{}", Hardcover::SERIES, series.id.unwrap_or(0)));
        names.push(name);
        // 3 for 3.0, but 1.5 as it is
        positions.push(part.position.map_or(String::new(), |n| n.to_string()));
    }
    let codes = book.editions.iter().flat_map(|e| [&e.isbn_13, &e.isbn_10]);
    let mut cores: Vec<u64> = Vec::new();
    for core in codes.filter_map(|code| isbn_core(code.as_deref()?.trim())) {
        if !cores.contains(&core) {
            doc.add_u64(fields.isbn, core);
            cores.push(core);
        }
    }
    let isbn: Vec<String> = cores
        .first()
        .map(|&c| isbn_from_core(c))
        .into_iter()
        .collect();
    let answer = json!({"key": format!("{}{slug}", Hardcover::KEY), "title": title,
                        "author_name": authors, "first_publish_year": book.release_year,
                        "isbn": isbn, "edition_count": count, "series_key": keys,
                        "series_name": names, "series_position": positions});
    doc.add_bytes(fields.answer, &serde_json::to_vec(&answer).ok()?);
    Some(doc)
}

/// Make the index in `target` from a complete download, replacing any that is there only once
/// the new one is complete.
pub fn build(pages: &Pages, target: &Path) -> Result<Summary> {
    ensure!(pages.is_complete(), "the download is unfinished");
    let date = fs::read_to_string(pages.folder.join(Pages::DATE))?;
    let mut made = Summary::default();
    write_index(target, date.trim(), |writer, fields| {
        for (_, path) in pages.files()? {
            let page = || -> Result<Vec<Value>> {
                Ok(serde_json::from_reader(std::io::BufReader::new(
                    GzDecoder::new(File::open(&path)?),
                ))?)
            };
            for book in page().with_context(|| format!("{} is damaged", path.display()))? {
                let Ok(book) = serde_json::from_value::<Entry>(book) else {
                    made.unreadable += 1;
                    continue;
                };
                match entry(&book, fields) {
                    Some(doc) => {
                        writer.add_document(doc)?;
                        made.books += 1;
                    }
                    None => made.left_out += 1,
                }
            }
        }
        Ok(())
    })?;
    Ok(made)
}
