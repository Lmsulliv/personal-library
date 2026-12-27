//! Makes a `LocalLibrary` from the files that Open Library publishes each month.
//!
//! Works, which this program calls books, name neither their authors nor their ISBNs: those are
//! in the authors and editions files. So these are read first, and what is needed of them is
//! kept in memory (about 2 GB with the index's own) in as few bytes as possible.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, mpsc};
use std::thread;

use anyhow::{Context, Result, anyhow, bail, ensure};
use bookspotter_core::log;
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tantivy::{Index, IndexWriter, TantivyDocument};

use crate::catalogue::locked;
use crate::local::{Fields, LocalLibrary, Words, isbn_core, isbn_from_core};

/// Numbers of works go up to about 45 million; this leaves some years to spare.
const MOST_WORKS: usize = 64_000_000;
/// Threads that read records, and that write the index.
const READERS: usize = 3;
const WRITERS: usize = 3;
/// Bytes the index writers may fill before they save.
const BUFFER: usize = 450 << 20;
/// Bytes of a file handed to one thread at a time.
const BATCH: usize = 1 << 20;

#[derive(Debug, Default, PartialEq)]
pub struct Summary {
    pub books: u64,
    /// Works without a title or any edition.
    pub left_out: u64,
    /// Lines that could not be read.
    pub unreadable: u64,
}

/// The files of one month, e.g. ol_dump_works_2026-11-30.txt.gz.
struct Dump {
    folder: PathBuf,
    date: String,
}

impl Dump {
    /// The latest complete one in a folder.
    fn latest(folder: &Path) -> Result<Dump> {
        let names = fs::read_dir(folder).with_context(|| format!("no folder {folder:?}"))?;
        let mut dates = Vec::new();
        for file in names {
            let name = file?.file_name().to_string_lossy().into_owned();
            let date = name.strip_prefix("ol_dump_works_");
            dates.extend(
                date.and_then(|d| d.strip_suffix(".txt.gz"))
                    .map(String::from),
            );
        }
        let folder = folder.to_path_buf();
        let date = dates.into_iter().max();
        let date = date.with_context(|| format!("no ol_dump_works_DATE.txt.gz in {folder:?}"))?;
        let dump = Dump { folder, date };
        for kind in ["authors", "editions", "other"] {
            let file = dump.file(kind);
            ensure!(file.exists(), "{} is missing", file.display());
        }
        Ok(dump)
    }

    fn file(&self, kind: &str) -> PathBuf {
        let name = format!("ol_dump_{kind}_{}.txt.gz", self.date);
        self.folder.join(name)
    }

    /// Go through a file's records on several threads: their type, key and JSON.
    /// Returns how many could not be read.
    fn each(
        &self,
        kind: &str,
        record: impl Fn(&[u8], &[u8], &[u8]) -> Result<()> + Sync,
    ) -> Result<u64> {
        let path = self.file(kind);
        let file = File::open(&path)?;
        let mut lines = BufReader::with_capacity(BATCH, MultiGzDecoder::new(BufReader::new(file)));
        let (sender, batches) = mpsc::sync_channel::<Vec<u8>>(READERS * 2);
        let batches = Mutex::new(batches);
        let unreadable = AtomicU64::new(0);
        let read = || -> Result<()> {
            loop {
                let next = locked(&batches).recv();
                let Ok(batch) = next else { return Ok(()) };
                for line in batch.split(|&b| b == b'\n').filter(|l| !l.is_empty()) {
                    // type, key, revision, date, JSON
                    let mut columns = line.splitn(5, |&b| b == b'\t');
                    let (kind, key) = (columns.next(), columns.next());
                    let (Some(kind), Some(key), Some(json)) = (kind, key, columns.nth(2)) else {
                        unreadable.fetch_add(1, Ordering::Relaxed);
                        continue;
                    };
                    if let Err(e) = record(kind, key, json) {
                        if !e.is::<serde_json::Error>() {
                            return Err(e);
                        }
                        unreadable.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        };
        thread::scope(|scope| {
            let threads: Vec<_> = (0..READERS).map(|_| scope.spawn(read)).collect();
            let mut send = || -> Result<()> {
                loop {
                    let mut batch = Vec::with_capacity(BATCH + BATCH / 4);
                    (&mut lines).take(BATCH as u64).read_to_end(&mut batch)?;
                    if batch.is_empty() {
                        return Ok(());
                    }
                    lines.read_until(b'\n', &mut batch)?; // the rest of the last line
                    if threads.iter().any(|t| t.is_finished()) || sender.send(batch).is_err() {
                        return Ok(()); // a thread failed; it says why below
                    }
                }
            };
            let sent = send().with_context(|| format!("{} is damaged", path.display()));
            drop(sender);
            for thread in threads {
                thread.join().map_err(|_| anyhow!("a thread failed"))??;
            }
            sent
        })?;
        Ok(unreadable.into_inner())
    }
}

/// The number in a key such as /works/OL45804W.
fn number(key: &str) -> Option<usize> {
    let name = &key[key.rfind('/').map_or(0, |i| i + 1)..];
    let digits = name
        .strip_prefix("OL")?
        .trim_end_matches(|c: char| c.is_ascii_uppercase());
    digits.parse().ok()
}

/// The last part of a key: OL45804W.
fn last_part(key: &str) -> &str {
    key.rsplit('/').next().unwrap_or(key)
}

// ---------------------------------------------------------------- authors

/// Names by the authors' numbers, end to end in one long text.
#[derive(Default)]
struct Names {
    text: Vec<u8>,
    /// Where each name begins and how long it is; 0 long if there is none.
    places: Vec<(u32, u16)>,
}

impl Names {
    fn add(&mut self, number: usize, name: &str) -> Result<()> {
        ensure!(number < 1 << 28, "author number {number} is out of range");
        if self.places.len() <= number {
            self.places.resize(number + 1, (0, 0));
        }
        let start = u32::try_from(self.text.len()).context("too many names")?;
        let mut end = name.len().min(300);
        while !name.is_char_boundary(end) {
            end -= 1;
        }
        self.places[number] = (start, end as u16);
        self.text.extend(&name.as_bytes()[..end]);
        Ok(())
    }

    fn get(&self, number: usize) -> Option<&str> {
        let &(start, length) = self.places.get(number).filter(|(_, length)| *length > 0)?;
        let start = start as usize;
        std::str::from_utf8(&self.text[start..start + usize::from(length)]).ok()
    }
}

fn authors(dump: &Dump) -> Result<(Names, u64)> {
    #[derive(Deserialize)]
    struct Author {
        #[serde(default)]
        name: Value,
    }
    let names = Mutex::new(Names::default());
    let unreadable = dump.each("authors", |_, key, json| {
        let author: Author = serde_json::from_slice(json)?;
        let name = author
            .name
            .as_str()
            .map(str::trim)
            .filter(|n| !n.is_empty());
        if let (Some(name), Some(number)) = (name, number(&String::from_utf8_lossy(key))) {
            locked(&names).add(number, name)?;
        }
        Ok(())
    })?;
    Ok((
        names.into_inner().map_err(|_| anyhow!("a thread failed"))?,
        unreadable,
    ))
}

/// The names of series, by the last part of their keys.
fn series(dump: &Dump) -> Result<HashMap<String, String>> {
    let names = Mutex::new(HashMap::new());
    dump.each("other", |kind, key, json| {
        if kind == b"/type/series" {
            let series: Value = serde_json::from_slice(json)?;
            if let Some(name) = series["name"].as_str() {
                let key = String::from_utf8_lossy(key);
                locked(&names).insert(last_part(&key).to_owned(), name.trim().to_owned());
            }
        }
        Ok(())
    })?;
    names.into_inner().map_err(|_| anyhow!("a thread failed"))
}

// ---------------------------------------------------------------- editions

/// What a work's editions say about it.
struct Editions {
    /// By number of work: how many there are in the lower half, and in the upper half
    /// `LATEST` minus the year of the first, so that zero means none.
    tallies: Vec<AtomicU32>,
    /// The number of a work and, in the lowest 31 bits, the core of one of its ISBNs. Sorted.
    isbns: Vec<u64>,
}

const LATEST: u32 = 2100;

impl Editions {
    fn count(&self, work: usize) -> u32 {
        self.tallies[work].load(Ordering::Relaxed) & 0xffff
    }

    fn first_year(&self, work: usize) -> Option<u32> {
        let age = self.tallies[work].load(Ordering::Relaxed) >> 16;
        (age > 0).then(|| LATEST - age)
    }

    /// The cores of its ISBNs. English ones come first, as they start with 0 or 1.
    fn isbns(&self, work: usize) -> impl Iterator<Item = u64> {
        let work = work as u64;
        let start = self.isbns.partition_point(|&i| i >> 31 < work);
        let its = self.isbns[start..]
            .iter()
            .take_while(move |&&i| i >> 31 == work);
        its.map(|i| i & 0x7fff_ffff)
    }
}

/// The first number of four digits in a date such as "July 16, 2003" that can be a year.
fn year(date: &str) -> Option<u32> {
    date.split(|c: char| !c.is_ascii_digit())
        .filter(|digits| digits.len() == 4)
        .filter_map(|digits| digits.parse().ok())
        .find(|year| (1000..LATEST).contains(year))
}

fn editions(dump: &Dump) -> Result<(Editions, u64)> {
    #[derive(Deserialize)]
    struct Edition {
        #[serde(default)]
        works: Value,
        #[serde(default)]
        isbn_10: Value,
        #[serde(default)]
        isbn_13: Value,
        #[serde(default)]
        publish_date: Value,
    }
    let tallies: Vec<AtomicU32> = (0..MOST_WORKS).map(|_| AtomicU32::new(0)).collect();
    let isbns = Mutex::new(Vec::with_capacity(60_000_000));
    let unreadable = dump.each("editions", |_, _, json| {
        let edition: Edition = serde_json::from_slice(json)?;
        let age = edition
            .publish_date
            .as_str()
            .and_then(year)
            .map_or(0, |y| LATEST - y);
        let codes = [&edition.isbn_13, &edition.isbn_10]
            .into_iter()
            .filter_map(Value::as_array);
        let mut cores: Vec<u64> = codes
            .flatten()
            .filter_map(|code| isbn_core(code.as_str()?.trim()))
            .collect();
        cores.sort_unstable();
        cores.dedup();
        for work in edition.works.as_array().into_iter().flatten() {
            let Some(work) = work["key"].as_str().and_then(number) else {
                continue;
            };
            let Some(tally) = tallies.get(work) else {
                bail!("work number {work} is out of range; raise MOST_WORKS");
            };
            let add = |t: u32| Some((t >> 16).max(age) << 16 | ((t & 0xffff) + 1).min(0xffff));
            let _ = tally.try_update(Ordering::Relaxed, Ordering::Relaxed, add);
            if !cores.is_empty() {
                locked(&isbns).extend(cores.iter().map(|core| (work as u64) << 31 | core));
            }
        }
        Ok(())
    })?;
    let mut isbns = isbns.into_inner().map_err(|_| anyhow!("a thread failed"))?;
    isbns.sort_unstable();
    isbns.dedup();
    Ok((Editions { tallies, isbns }, unreadable))
}

// ---------------------------------------------------------------- works

#[derive(Deserialize)]
struct Work {
    #[serde(default)]
    title: Value,
    #[serde(default)]
    subtitle: Value,
    #[serde(default)]
    authors: Value,
    #[serde(default)]
    subjects: Value,
    #[serde(default)]
    covers: Value,
    #[serde(default)]
    series: Value,
}

fn items(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_array().into_iter().flatten()
}

/// A key that is given by itself or, more often, as {"key": ...}.
fn key_in(value: &Value) -> Option<&str> {
    value.as_str().or_else(|| value["key"].as_str())
}

/// The entry for one work, with its answer in the form of openlibrary.org's.
fn entry(
    key: &str,
    work: &Work,
    names: &Names,
    series: &HashMap<String, String>,
    editions: &Editions,
    fields: &Fields,
) -> Option<TantivyDocument> {
    let title = work
        .title
        .as_str()
        .map(str::trim)
        .filter(|t| !t.is_empty())?;
    let id = number(key).filter(|&n| n < MOST_WORKS)?;
    let count = editions.count(id);
    if count == 0 {
        return None;
    }
    let mut doc = TantivyDocument::new();
    let mut answer = Map::new();
    answer.insert("key".into(), key.into());
    answer.insert("title".into(), title.into());
    answer.insert("edition_count".into(), count.into());
    doc.add_text(fields.title, title);
    doc.add_u64(fields.editions, count.into());
    if let Some(subtitle) = work.subtitle.as_str() {
        doc.add_text(fields.subtitle, subtitle);
    }
    let authors = items(&work.authors).filter_map(|a| number(key_in(&a["author"])?));
    let authors: Vec<&str> = authors.filter_map(|n| names.get(n)).collect();
    for author in &authors {
        doc.add_text(fields.author, author);
    }
    let subjects: Vec<&str> = items(&work.subjects).filter_map(Value::as_str).collect();
    for subject in &subjects {
        doc.add_text(fields.subject, subject);
    }
    let mut isbns = editions.isbns(id).peekable();
    if let Some(&first) = isbns.peek() {
        answer.insert("isbn".into(), json!([isbn_from_core(first)]));
    }
    for core in isbns {
        doc.add_u64(fields.isbn, core);
    }
    let mut parts = [Vec::new(), Vec::new(), Vec::new()];
    for item in items(&work.series) {
        let Some(key) = key_in(&item["series"]).map(last_part) else {
            continue;
        };
        let Some(name) = series.get(key) else {
            continue;
        };
        let position = match &item["position"] {
            Value::String(s) => s.trim().to_owned(),
            Value::Number(n) => n.to_string(),
            _ => String::new(),
        };
        doc.add_text(fields.series_key, key);
        doc.add_text(fields.series_name, name);
        for (part, text) in parts.iter_mut().zip([key, name, &position]) {
            part.push(text.to_owned());
        }
    }
    let mut list = |name: &str, texts: Value| {
        if texts.as_array().is_some_and(|t| !t.is_empty()) {
            answer.insert(name.into(), texts);
        }
    };
    list("author_name", json!(authors));
    list("subject", json!(subjects));
    for (name, part) in ["series_key", "series_name", "series_position"]
        .iter()
        .zip(parts)
    {
        list(name, json!(part));
    }
    if let Some(year) = editions.first_year(id) {
        answer.insert("first_publish_year".into(), year.into());
    }
    if let Some(cover) = items(&work.covers)
        .filter_map(Value::as_i64)
        .find(|&c| c > 0)
    {
        answer.insert("cover_i".into(), cover.into());
    }
    doc.add_bytes(fields.answer, &serde_json::to_vec(&answer).ok()?);
    Some(doc)
}

/// Make the index in `target` from the latest files in `folder`, replacing any that is there
/// only once the new one is complete.
pub fn build(folder: &Path, target: &Path) -> Result<Summary> {
    let dump = Dump::latest(folder)?;
    log(format!("Reading authors and editions of {}...", dump.date));
    let (authors, editions, series) = thread::scope(|scope| {
        let authors = scope.spawn(|| authors(&dump));
        let series = scope.spawn(|| series(&dump));
        let editions = editions(&dump);
        (authors.join(), editions, series.join())
    });
    let (names, unreadable_authors) = authors.map_err(|_| anyhow!("a thread failed"))??;
    let (editions, unreadable_editions) = editions?;
    let series = series.map_err(|_| anyhow!("a thread failed"))??;

    let (books, left_out) = (AtomicU64::new(0), AtomicU64::new(0));
    let mut unreadable = unreadable_authors + unreadable_editions;
    write_index(target, &dump.date, |writer, fields| {
        unreadable += dump.each("works", |_, key, json| {
            let work: Work = serde_json::from_slice(json)?;
            let key = String::from_utf8_lossy(key);
            let Some(doc) = entry(&key, &work, &names, &series, &editions, fields) else {
                left_out.fetch_add(1, Ordering::Relaxed);
                return Ok(());
            };
            writer.add_document(doc)?;
            let n = books.fetch_add(1, Ordering::Relaxed) + 1;
            if n.is_multiple_of(5_000_000) {
                log(format!("  {} million books", n / 1_000_000));
            }
            Ok(())
        })?;
        Ok(())
    })?;
    Ok(Summary {
        books: books.into_inner(),
        left_out: left_out.into_inner(),
        unreadable,
    })
}

/// Make an index in `target` of the books that `fill` adds, replacing any that is there only once
/// the new one is complete. `date` is the day the catalogue was copied.
pub(crate) fn write_index(
    target: &Path,
    date: &str,
    fill: impl FnOnce(&IndexWriter, &Fields) -> Result<()>,
) -> Result<()> {
    log("Writing the index...");
    let beside = |ending: &str| {
        let mut name = target.file_name().unwrap_or_default().to_owned();
        name.push(ending);
        target.with_file_name(name)
    };
    let (new, old) = (beside(".new"), beside(".old"));
    for leftover in [&new, &old] {
        if leftover.exists() {
            fs::remove_dir_all(leftover)?;
        }
    }
    fs::create_dir_all(&new)?;
    let (schema, fields) = Fields::schema();
    let index = Index::create_in_dir(&new, schema)?;
    index.tokenizers().register(Words::NAME, Words);
    let mut writer: IndexWriter = index.writer_with_num_threads(WRITERS, BUFFER)?;
    fill(&writer, &fields)?;
    let mut commit = writer.prepare_commit()?;
    commit.set_payload(&LocalLibrary::note(date));
    commit.commit()?;
    writer.wait_merging_threads()?;
    drop(index);
    LocalLibrary::try_open(&new).context("the new index does not work")?;
    if target.exists() {
        fs::rename(target, &old)?;
    }
    fs::rename(&new, target)?;
    if old.exists() {
        fs::remove_dir_all(&old)?;
    }
    Ok(())
}
