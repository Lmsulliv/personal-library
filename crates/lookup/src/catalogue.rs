//! `SavedLookups`, `OpenLibrary` and `Hardcover`: asking catalogues about books.

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};
use std::io::{Read, Write as _};
use std::num::NonZero;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, mpsc};
use std::thread;
use std::time::Duration;

use bookspotter_core::blurbs::without_blurbs;
use bookspotter_core::matching::{
    digit, is_stopword, line_words, score_match, shown_title, valid_isbn, words,
};
use bookspotter_core::{Book, Line, Look, Region, Series, Tint, log, round_to};
use flate2::Compression;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use regex::Regex;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};

use crate::web::{Clock, Http, Reply, Request, SystemClock, Transport};
use crate::{CoverColours, LocalLibrary, closest};

/// Subjects that say nothing about a book.
const VAGUE_SUBJECTS: [&str; 11] = [
    "fiction",
    "general",
    "nonfiction",
    "non-fiction",
    "large type books",
    "accessible book",
    "protected daisy",
    "in library",
    "fiction, general",
    "new york times bestseller",
    "open library staff picks",
];

/// Lookups under way together on a website; replies take longer than the gaps between requests.
pub(crate) const AT_ONCE: usize = 3;

/// The catalogue could not be reached (as opposed to: found nothing).
#[derive(Clone, Debug, PartialEq)]
pub struct LookupFailed(pub String);

impl fmt::Display for LookupFailed {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LookupFailed {}

pub type Docs = Arc<Vec<Value>>;
pub type Identified = Result<Option<Book>, LookupFailed>;

/// A query's parameters, e.g. `[("q", "dune"), ("limit", "60")]`.
pub type Params<'a> = &'a [(&'a str, &'a str)];

/// What `SecondLook` and the app need of a catalogue. Tests put a fake here by
/// implementing `get`, as FakeLibrary does in Python.
pub trait Catalogue: Send + Sync {
    /// `_get`
    fn get(&self, params: Params) -> Result<Docs, LookupFailed>;

    /// Requests so far, including those answered from disk.
    fn requests(&self) -> u64 {
        0
    }

    /// Whether it answers at once, so that there is no need to save questions.
    fn quick(&self) -> bool {
        false
    }

    /// Get ready for searching, if that takes long. Lookups wait for it if they come sooner.
    fn prepare(&self) {}

    /// How many lookups to have under way together. Those in a copy on this computer keep a
    /// processor busy rather than wait.
    fn at_once(&self) -> usize {
        if self.quick() {
            thread::available_parallelism().map_or(AT_ONCE, NonZero::get)
        } else {
            AT_ONCE
        }
    }

    /// Colours of a cover picture; None if there isn't one to be had.
    fn cover_look(&self, _cover: Option<i64>) -> Option<Look> {
        None
    }

    /// Known only after `cover_look`.
    fn cover_tint(&self, _cover: Option<i64>) -> Option<Tint> {
        None
    }

    /// The words that were run together in one (THEHOBBIT); None if there is no telling.
    fn split_word(&self, _word: &str) -> Option<Vec<String>> {
        None
    }

    /// Whether a word is a real one, and not misread letters. True if there is no telling.
    fn is_word(&self, _word: &str) -> bool {
        true
    }

    /// Books with at least two of these words (or the only one), or words spelled much like them, in
    /// their title or author. Empty if the catalogue can't search that way.
    fn misread(&self, _words: &[String]) -> Result<Vec<Value>, LookupFailed> {
        Ok(Vec::new())
    }

    /// Books that someone typing this may be looking for, in no particular order: see `closest`.
    /// Spelling mistakes are only seen through with a copy of the catalogue on this computer.
    fn typed(&self, text: &str) -> Result<Vec<Value>, LookupFailed> {
        as_typed(self, text)
    }

    fn identify(&self, region: &Region, tries: usize) -> Identified {
        if let Some(isbn) = &region.isbn
            && let Some(doc) = self
                .get(&[("isbn", isbn)])?
                .first()
                .filter(|d| title(d).is_some())
        {
            return Ok(Some(Book {
                isbn: Some(isbn.clone()),
                ..book(doc, 1.0)
            }));
        }
        let lines = without_blurbs(&region.lines);
        let text = line_words(&lines);
        if text
            .iter()
            .filter(|w| length(w) > 2 && !is_stopword(w))
            .count()
            < 2
        {
            return Ok(None); // one word can't be confirmed on its own; saves lookups
        }
        let (mut best, mut best_rank, mut best_editions) = (None::<Book>, 0.0, 0.0);
        for q in queries(&lines).iter().take(tries) {
            for doc in self.get(&[("q", q)])?.iter() {
                let Some(full_title) = title(doc) else {
                    continue;
                };
                let title = shown_title(full_title, &text);
                let score = score_match(&title, &strings(doc, "author_name"), &lines);
                if score == 0.0 {
                    continue;
                }
                // Break near-ties by exact wording ("Saga", not "Sagas"), then popularity.
                let title_words = words(&title);
                let exact = title_words
                    .iter()
                    .filter(|w| text.contains(w))
                    .map(|w| length(w))
                    .sum::<usize>() as f64
                    / title_words.iter().map(|w| length(w)).sum::<usize>().max(1) as f64;
                let rank = score + 0.1 * exact + 0.02 * (1.0 + editions(doc)).log10();
                if rank > best_rank {
                    let mut found = book(doc, score);
                    if title != full_title {
                        // right series, volume unknown
                        (found.title, found.isbn) = (title, None);
                    }
                    (best, best_rank, best_editions) = (Some(found), rank, editions(doc));
                }
            }
            if best.as_ref().is_some_and(|b| b.confidence >= 0.85) {
                break;
            }
        }
        // Scores of 0.8+ need an author match. Below that, a cover showing only
        // an author's name could match a biography titled with that name.
        if let Some(b) = &best
            && b.confidence < 0.8
            && is_author(self, &b.title, best_editions)?
        {
            return Ok(None);
        }
        Ok(best)
    }

    /// Identify regions (each with its number of tries) a few at a time, passing on
    /// each answer as soon as it and all those before it are in.
    fn identify_each(&self, regions: &[(&Region, usize)], each: &mut dyn FnMut(usize, Identified)) {
        let identify = |i: usize| self.identify(regions[i].0, regions[i].1);
        together(regions.len(), self.at_once(), identify, |i, answer| {
            each(i, answer);
            true
        });
    }

    /// `together` with `identify`: a few at a time, answers in the order given.
    fn identify_all(&self, regions: &[(&Region, usize)]) -> Vec<Identified> {
        let mut answers = Vec::with_capacity(regions.len());
        self.identify_each(regions, &mut |_, answer| answers.push(answer));
        answers
    }
}

pub(crate) fn is_author<C: Catalogue + ?Sized>(
    catalogue: &C,
    name: &str,
    book_editions: f64,
) -> Result<bool, LookupFailed> {
    let sorted = |name: &str| {
        let mut words = words(name);
        words.sort();
        words
    };
    let wanted = sorted(name);
    let docs = catalogue.get(&[("author", name)])?;
    let own = |d: &&Value| {
        strings(d, "author_name")
            .iter()
            .any(|a| sorted(a) == wanted)
    };
    let works: Vec<f64> = docs.iter().filter(own).map(editions).collect();
    // Some titles were entered as an author by mistake, or are the name of who makes notebooks for
    // fans. They have few books, all less known than the one with that title.
    let known = |&n: &f64| book_editions <= 1.0 || n >= book_editions;
    Ok(works.len() >= 5 || works.iter().any(known))
}

/// Make `count` lookups, `at_once` at a time, and hand over the results in order, until
/// `each` returns false. Lookups not yet begun are then dropped.
pub(crate) fn together<T: Send>(
    count: usize,
    at_once: usize,
    lookup: impl Fn(usize) -> T + Sync,
    mut each: impl FnMut(usize, T) -> bool,
) {
    let next = AtomicUsize::new(0);
    let (sender, results) = mpsc::channel();
    thread::scope(|scope| {
        for _ in 0..count.min(at_once) {
            let sender = sender.clone();
            scope.spawn(|| {
                let sender = sender; // moved in, so that `results` ends with the last thread
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= count || sender.send((i, lookup(i))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(sender);
        let (mut early, mut due) = (BTreeMap::new(), 0);
        for (i, result) in results {
            early.insert(i, result);
            while let Some(result) = early.remove(&due) {
                if !each(due, result) {
                    next.store(count, Ordering::Relaxed);
                    return;
                }
                due += 1;
            }
        }
    });
}

/// Like `together`, but stops at the first failure.
pub(crate) fn all<T: Send>(
    count: usize,
    at_once: usize,
    lookup: impl Fn(usize) -> Result<T, LookupFailed> + Sync,
) -> Result<Vec<T>, LookupFailed> {
    let (mut found, mut failed) = (Vec::with_capacity(count), None);
    together(count, at_once, lookup, |_, result| match result {
        Ok(result) => {
            found.push(result);
            true
        }
        Err(e) => {
            failed = Some(e);
            false
        }
    });
    failed.map_or(Ok(found), Err)
}

// ----------------------------------------------------------- reading answers

/// Python's `len` of a text.
pub(crate) fn length(text: &str) -> usize {
    text.chars().count()
}

fn text(value: &Value) -> Option<String> {
    match value {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// A field that lists texts; empty if it is missing or something else.
pub(crate) fn strings(doc: &Value, field: &str) -> Vec<String> {
    doc[field]
        .as_array()
        .map_or_else(Vec::new, |items| items.iter().filter_map(text).collect())
}

/// The title, unless it is missing or empty: such an entry is no use.
pub(crate) fn title(doc: &Value) -> Option<&str> {
    doc["title"].as_str().filter(|t| !t.is_empty())
}

pub(crate) fn editions(doc: &Value) -> f64 {
    doc["edition_count"].as_f64().map_or(0.0, |n| n.max(0.0))
}

/// A catalogue entry as a book (`_book`).
pub fn book(doc: &Value, confidence: f64) -> Book {
    let lists = ["series_key", "series_name", "series_position"].map(|field| match &doc[field] {
        Value::Array(items) => items.iter().map(|v| text(v).unwrap_or_default()).collect(),
        _ => Vec::new(),
    });
    let [keys, names, positions] = lists;
    let series = keys.into_iter().zip(names).zip(positions);
    let subjects = strings(doc, "subject")
        .into_iter()
        .map(|s| s.to_lowercase());
    Book {
        key: text(&doc["key"]).unwrap_or_default(),
        title: title(doc).unwrap_or_default().into(),
        authors: strings(doc, "author_name"),
        year: doc["first_publish_year"].as_i64(),
        isbn: strings(doc, "isbn").into_iter().find(|i| valid_isbn(i)),
        confidence: round_to(confidence, 2),
        series: series
            .map(|((key, name), position)| Series {
                key,
                name,
                position,
            })
            .collect(),
        subjects: subjects
            .filter(|s| !VAGUE_SUBJECTS.contains(&s.as_str()))
            .collect(),
        cover: doc["cover_i"].as_i64(),
        ..Book::default()
    }
}

/// All the entries that have a title, as books of no particular confidence.
pub(crate) fn books(docs: &[Value]) -> impl Iterator<Item = Book> {
    docs.iter()
        .filter(|d| title(d).is_some())
        .map(|d| book(d, 0.0))
}

/// The books that have all these words, the last of which may not be typed to its end yet.
fn as_typed<C: Catalogue + ?Sized>(library: &C, text: &str) -> Result<Vec<Value>, LookupFailed> {
    // Only words, as catalogues give a meaning to some signs.
    let wanted = words(text).join(" ");
    let ask = |q: &str| library.get(&[("q", q), ("limit", "50")]);
    let mut docs = ask(&wanted)?.to_vec();
    if wanted.rsplit(' ').next().is_some_and(|w| length(w) >= 3) {
        docs.extend(ask(&format!("{wanted}*"))?.iter().cloned());
    }
    Ok(docs)
}

/// The same without repeats, each where it first came.
pub(crate) fn distinct(texts: impl IntoIterator<Item = String>) -> Vec<String> {
    texts
        .into_iter()
        .collect::<indexmap::IndexSet<_>>()
        .into_iter()
        .collect()
}

/// Searches for the text of a book, most specific first. Every word must match, so
/// also try subsets.
pub(crate) fn queries(lines: &[Line]) -> Vec<String> {
    let mut big: Vec<&Line> = lines.iter().collect();
    big.sort_by(|a, b| b.size.total_cmp(&a.size));
    // Long digit runs are library labels and barcodes, never titles.
    let label = |w: &String| length(w) >= 5 && w.chars().all(|c| digit(c).is_some());
    let texts = big.iter().map(|l| {
        words(&l.text)
            .into_iter()
            .filter(|w| !label(w))
            .collect::<Vec<_>>()
    });
    let texts: Vec<Vec<String>> = texts.filter(|t| !t.is_empty()).take(4).collect();
    let joined: Vec<String> = texts.iter().map(|t| t.join(" ")).collect();
    let mut options = Vec::new();
    if texts.iter().map(Vec::len).sum::<usize>() <= 10 {
        options.push(joined.join(" "));
    }
    options.push(joined[..joined.len().min(2)].join(" "));
    // Survive one bad word per line: a title's first word + a surname.
    if let [one, two, ..] = &texts[..] {
        for (a, b) in [(one, two), (two, one)] {
            let last = &b[b.len() - 1];
            if let Some(first) = a.iter().find(|w| length(w) >= 4)
                && length(last) >= 4
            {
                options.push(format!("{first} {last}"));
            }
        }
    }
    if let [one, two, three, ..] = &joined[..] {
        options.extend([format!("{one} {three}"), format!("{two} {three}")]);
    }
    options.extend(joined.iter().take(2).cloned());
    // Words at either end are often cut off or misread; try the solid middle.
    for t in texts.iter().take(2) {
        let core: Vec<&str> = t
            .iter()
            .map(String::as_str)
            .filter(|w| length(w) >= 4)
            .collect();
        if core.len() >= 3 {
            options.extend([core[..3].join(" "), core[core.len() - 3..].join(" ")]);
        }
    }
    distinct(options)
        .into_iter()
        .filter(|q| length(q) >= 4)
        .take(8)
        .collect()
}

// ------------------------------------------------------------- saved lookups

/// The catalogues' answers, kept on disk so that later runs need not ask again.
/// The Python version reads and writes the same file.
pub struct SavedLookups {
    /// None if the file turned out to be unusable.
    db: Mutex<Option<Connection>>,
    clock: Arc<dyn Clock>,
}

impl SavedLookups {
    /// Seconds. Books do get added, so recheck misses sooner.
    const KEEP: f64 = 30.0 * 86400.0;
    const KEEP_EMPTY: f64 = 7.0 * 86400.0;

    /// Never fails: if the file is unusable it says so and saves nothing.
    pub fn open(path: &Path) -> SavedLookups {
        SavedLookups::open_with(path, Arc::new(SystemClock::default()))
    }

    pub fn open_with(path: &Path, clock: Arc<dyn Clock>) -> SavedLookups {
        let open = || -> anyhow::Result<Connection> {
            if let Some(folder) = path.parent() {
                std::fs::create_dir_all(folder)?;
            }
            let db = Connection::open(path)?;
            db.busy_timeout(Duration::from_secs(5))?;
            db.execute("CREATE TABLE IF NOT EXISTS lookups (query TEXT PRIMARY KEY, expires REAL, docs BLOB)", [])?;
            db.execute("DELETE FROM lookups WHERE expires < ?", [clock.date()])?;
            Ok(db)
        };
        let db = open().map_err(give_up).ok();
        SavedLookups {
            db: Mutex::new(db),
            clock,
        }
    }

    pub fn get(&self, query: &str) -> Option<Vec<Value>> {
        self.attempt(|db| {
            let find = "SELECT docs FROM lookups WHERE query = ? AND expires >= ?";
            let row = db.query_row(find, params![query, self.clock.date()], |row| {
                row.get::<_, Vec<u8>>(0)
            });
            let Some(packed) = row.optional()? else {
                return Ok(None);
            };
            let mut docs = Vec::new();
            ZlibDecoder::new(&packed[..]).read_to_end(&mut docs)?;
            Ok(Some(serde_json::from_slice(&docs)?))
        })?
    }

    pub fn put(&self, query: &str, docs: &[Value]) {
        self.attempt(|db| {
            let keep = if docs.is_empty() {
                Self::KEEP_EMPTY
            } else {
                Self::KEEP
            };
            let mut packed = ZlibEncoder::new(Vec::new(), Compression::default());
            packed.write_all(&serde_json::to_vec(docs)?)?;
            let row = params![query, self.clock.date() + keep, packed.finish()?];
            Ok(db.execute("INSERT OR REPLACE INTO lookups VALUES (?, ?, ?)", row)?)
        });
    }

    /// Use the file, or stop using it for good if that fails.
    fn attempt<T>(&self, work: impl FnOnce(&Connection) -> anyhow::Result<T>) -> Option<T> {
        let mut db = locked(&self.db);
        let result = work(db.as_ref()?).map_err(give_up).ok();
        if result.is_none() {
            *db = None;
        }
        result
    }
}

fn give_up(error: anyhow::Error) {
    log(format!("Not using saved lookups: {error}"));
}

/// A thread that panicked leaves nothing half done here, so its lock can be taken over.
pub(crate) fn locked<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A query's parameters in order of name, so that the same query is always the same key.
type Key = Vec<(String, String)>;

/// The name a query is saved under: Python's `json.dumps([fields, key])`, to the letter.
fn query_name(fields: &str, key: &[(String, String)]) -> String {
    let pairs: Vec<String> = key
        .iter()
        .map(|(name, value)| match value.parse::<u32>() {
            Ok(limit) if name == "limit" => format!("[\"limit\", {limit}]"),
            _ => format!("[{}, {}]", python_json(name), python_json(value)),
        })
        .collect();
    format!("[{}, [{}]]", python_json(fields), pairs.join(", "))
}

/// A text as Python's json module writes it, in plain ASCII.
fn python_json(text: &str) -> String {
    let mut out = String::from("\"");
    for unit in text.encode_utf16() {
        match u8::try_from(unit) {
            Ok(b'"') => out += "\\\"",
            Ok(b'\\') => out += "\\\\",
            Ok(b'\n') => out += "\\n",
            Ok(b'\r') => out += "\\r",
            Ok(b'\t') => out += "\\t",
            Ok(0x08) => out += "\\b",
            Ok(0x0c) => out += "\\f",
            Ok(c @ b' '..=b'~') => out.push(char::from(c)),
            _ => write!(out, "\\u{unit:04x}").expect("a String takes any text"),
        }
    }
    out + "\""
}

// ---------------------------------------------------------------- catalogues

/// Why one request came to nothing.
enum Refusal {
    /// Worth another try.
    Hitch(String),
    Final(LookupFailed),
}

/// What the catalogues share: each query is sent once, requests are spaced out, and
/// everyone backs off after a failure.
struct Desk {
    saved: Option<Arc<SavedLookups>>,
    /// Part of the saved queries: asking for new fields must not find old answers.
    fields: &'static str,
    headers: Vec<(&'static str, String)>,
    /// Seconds between requests.
    gap: f64,
    http: Arc<dyn Transport>,
    clock: Arc<dyn Clock>,
    /// The answers so far. An entry is locked while its query is under way.
    answers: Mutex<HashMap<Key, Arc<Mutex<Option<Docs>>>>>,
    /// When the next request may be sent.
    next: Mutex<f64>,
    stopped: AtomicBool,
    requests: AtomicU64,
}

impl Desk {
    /// Seconds between requests, per Open Library's guidelines.
    const MIN_GAP: f64 = 1.0;
    /// The same for programs that give a contact email: 3 a second.
    const KNOWN_GAP: f64 = 0.35;

    fn new(saved: Option<Arc<SavedLookups>>, fields: &'static str, email: &str) -> Desk {
        let contact = if email.is_empty() {
            String::new()
        } else {
            format!(" ({email})")
        };
        Desk {
            saved,
            fields,
            headers: vec![("User-Agent", format!("bookspotter/1.0{contact}"))],
            gap: if email.is_empty() {
                Self::MIN_GAP
            } else {
                Self::KNOWN_GAP
            },
            http: Arc::new(Http::default()),
            clock: Arc::new(SystemClock::default()),
            answers: Mutex::default(),
            next: Mutex::new(0.0),
            stopped: AtomicBool::new(false),
            requests: AtomicU64::new(0),
        }
    }

    fn get(
        &self,
        params: Params,
        ask: impl Fn() -> Result<Option<Vec<Value>>, Refusal>,
    ) -> Result<Docs, LookupFailed> {
        let mut key: Vec<(String, String)> =
            params.iter().map(|&(k, v)| (k.into(), v.into())).collect();
        key.sort();
        let entry = locked(&self.answers)
            .entry(key.clone())
            .or_default()
            .clone();
        let mut answer = locked(&entry);
        if let Some(docs) = &*answer {
            return Ok(docs.clone());
        }
        let docs = Arc::new(self.fetch(&key, ask)?);
        *answer = Some(docs.clone());
        Ok(docs)
    }

    fn fetch(
        &self,
        key: &[(String, String)],
        ask: impl Fn() -> Result<Option<Vec<Value>>, Refusal>,
    ) -> Result<Vec<Value>, LookupFailed> {
        let query = query_name(self.fields, key);
        if let Some(docs) = self.saved.as_ref().and_then(|s| s.get(&query)) {
            // Counted, so that effort limits, and thus results, are the same on every run.
            self.requests.fetch_add(1, Ordering::Relaxed);
            return Ok(docs);
        }
        let mut hitch = String::new();
        let mut pause = Self::MIN_GAP;
        for _ in 0..3 {
            if !self.stopped.load(Ordering::Relaxed) {
                self.wait_turn();
            }
            if self.stopped.load(Ordering::Relaxed) {
                return Err(LookupFailed("stopped".into()));
            }
            match ask() {
                Ok(docs) => {
                    if let (Some(saved), Some(docs)) = (&self.saved, &docs) {
                        saved.put(&query, docs);
                    }
                    return Ok(docs.unwrap_or_default());
                }
                Err(Refusal::Final(failed)) => return Err(failed),
                Err(Refusal::Hitch(why)) => hitch = why,
            }
            pause *= 2.0;
            let mut next = locked(&self.next); // everyone backs off
            *next = next.max(self.clock.now() + pause);
        }
        Err(LookupFailed(hitch))
    }

    /// Space out requests, whichever threads they come from.
    fn wait_turn(&self) {
        let wait = {
            let mut next = locked(&self.next);
            let now = self.clock.now();
            let turn = next.max(now);
            *next = turn + self.gap;
            self.requests.fetch_add(1, Ordering::Relaxed);
            turn - now
        };
        self.clock.sleep(wait);
    }

    fn send(
        &self,
        url: &str,
        params: Params,
        post: Option<Value>,
        seconds: u64,
    ) -> Result<Reply, String> {
        let timeout = Duration::from_secs(seconds);
        self.http.send(Request {
            url,
            params: params.to_vec(),
            post,
            headers: &self.headers,
            timeout,
        })
    }
}

/// The colours of a cover, once they are known. None if there is no picture to be had.
type Cover = OnceLock<Option<(Look, Tint)>>;

pub struct OpenLibrary {
    desk: Desk,
    /// Asked instead of the website, except for covers.
    local: Option<LocalLibrary>,
    colours: Option<Arc<dyn CoverColours>>,
    covers: Mutex<HashMap<i64, Arc<Cover>>>,
}

impl OpenLibrary {
    const URL: &str = "https://openlibrary.org/search.json";
    const FIELDS: &str = "key,title,author_name,first_publish_year,isbn,edition_count,\
                          series_key,series_name,series_position,subject,cover_i";

    pub fn new(
        saved: Option<Arc<SavedLookups>>,
        email: &str,
        covers: Option<Arc<dyn CoverColours>>,
    ) -> OpenLibrary {
        OpenLibrary {
            desk: Desk::new(saved, Self::FIELDS, email),
            local: None,
            colours: covers,
            covers: Mutex::default(),
        }
    }

    /// Look books up in a copy on this computer, if there is one.
    pub fn with_local(mut self, local: Option<LocalLibrary>) -> OpenLibrary {
        self.local = local;
        self
    }

    pub fn local(&self) -> Option<&LocalLibrary> {
        self.local.as_ref()
    }

    /// The same over another network and clock, for tests.
    pub fn over(mut self, http: Arc<dyn Transport>, clock: Arc<dyn Clock>) -> OpenLibrary {
        (self.desk.http, self.desk.clock) = (http, clock);
        self
    }

    /// Give up on lookups still queued, or they would hold up quitting.
    pub fn stop(&self) {
        self.desk.stopped.store(true, Ordering::Relaxed);
    }

    /// Send one request. None means the query was refused, which isn't worth saving.
    fn ask(&self, params: Params) -> Result<Option<Vec<Value>>, Refusal> {
        let mut all = vec![("limit", "10")];
        all.retain(|(name, _)| params.iter().all(|(given, _)| given != name));
        all.extend(params);
        all.push(("fields", Self::FIELDS));
        let reply = self
            .desk
            .send(Self::URL, &all, None, 15)
            .map_err(Refusal::Hitch)?;
        if reply.status == 429 || reply.status >= 500 {
            return Err(Refusal::Hitch(format!("HTTP {}", reply.status)));
        }
        if !reply.ok() {
            return Ok(None); // the query itself was unusable, so no results
        }
        match serde_json::from_slice(&reply.body) {
            Ok(Value::Object(mut answer)) => match answer.remove("docs") {
                Some(Value::Array(docs)) => Ok(Some(docs)),
                Some(_) => Ok(None),
                None => Ok(Some(Vec::new())),
            },
            Ok(_) => Err(Refusal::Hitch("unexpected answer".into())),
            Err(e) => Err(Refusal::Hitch(e.to_string())),
        }
    }

    fn cover(&self, cover: Option<i64>) -> Option<(Look, Tint)> {
        let cover = cover.filter(|&c| c > 0)?;
        let colours = self.colours.as_ref()?;
        let entry = locked(&self.covers).entry(cover).or_default().clone();
        // Another thread that wants the same one waits for it here.
        let found = entry.get_or_init(|| {
            // Only ever a tie-breaker, so carry on without it if it can't be had.
            let url = format!("https://covers.openlibrary.org/b/id/{cover}-M.jpg");
            let reply = self
                .desk
                .send(&url, &[], None, 8)
                .ok()
                .filter(|r| r.ok() && !r.body.is_empty());
            colours.colours(&reply?.body)
        });
        found.clone()
    }
}

impl Catalogue for OpenLibrary {
    fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
        if let Some(local) = &self.local {
            return local.search(params).map(Arc::new);
        }
        self.desk.get(params, || self.ask(params))
    }

    fn split_word(&self, word: &str) -> Option<Vec<String>> {
        self.local.as_ref()?.split(word)
    }

    fn is_word(&self, word: &str) -> bool {
        self.local
            .as_ref()
            .is_none_or(|local| local.is_common(word))
    }

    fn misread(&self, words: &[String]) -> Result<Vec<Value>, LookupFailed> {
        self.local()
            .map_or(Ok(Vec::new()), |local| local.misread(words))
    }

    fn typed(&self, text: &str) -> Result<Vec<Value>, LookupFailed> {
        if let Some(local) = &self.local {
            return local.typed(text);
        }
        as_typed(self, text)
    }

    fn quick(&self) -> bool {
        self.local.is_some()
    }

    fn prepare(&self) {
        if let Some(local) = &self.local {
            local.prepare();
        }
    }

    /// Stays at none with a copy on this computer, where there is no need to save effort.
    fn requests(&self) -> u64 {
        self.desk.requests.load(Ordering::Relaxed)
    }

    fn cover_look(&self, cover: Option<i64>) -> Option<Look> {
        Some(self.cover(cover)?.0)
    }

    fn cover_tint(&self, cover: Option<i64>) -> Option<Tint> {
        let entry = locked(&self.covers).get(&cover?)?.clone();
        entry.get()?.as_ref().map(|(_, tint)| *tint)
    }
}

fn without_series(mut docs: Vec<Value>) -> Vec<Value> {
    for doc in docs.iter_mut().filter_map(Value::as_object_mut) {
        for field in ["series_key", "series_name", "series_position"] {
            doc.remove(field);
        }
    }
    docs
}

/// A token by itself, as it may be given with the word that goes before it in requests.
pub(crate) fn bearer(token: &str) -> String {
    static BEARER: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)^bearer\s+").expect("pattern is valid"));
    BEARER.replace(token.trim(), "").into_owned()
}

/// A second catalogue, for books that the first lacks. Its answers are put in Open Library's
/// form, so both are matched equally strictly. Series are left out, except from searches by their name:
/// their keys mean nothing to Open Library, which is what the rest of the program asks about them.
pub struct Hardcover {
    desk: Desk,
    /// Asked instead of the website.
    local: Option<LocalLibrary>,
    /// Kept to take it out of messages.
    token: String,
}

impl Hardcover {
    /// What its book keys start with.
    pub const KEY: &str = "hardcover:";
    /// What the keys of its series start with.
    pub(crate) const SERIES: &str = "hardcover-series:";
    /// Allows 60 requests a minute, 5000 a day.
    pub(crate) const URL: &str = "https://api.hardcover.app/v1/graphql";
    /// Books with the right words to choose the closest from, in a copy on this computer. The most
    /// popular come first, so with fewer the book with just the right title may not be among them.
    const PLENTY: &str = "1000";
    /// Also sets its saved lookups apart.
    const FIELDS: &str = "hardcover: slug,title,author_names,release_year,isbns";
    const QUERY: &str = r#"query ($q: String!) { search(query: $q, query_type: "Book", per_page: 10) { results } }"#;

    pub fn new(token: &str, saved: Option<Arc<SavedLookups>>) -> Hardcover {
        let token = bearer(token);
        let mut desk = Desk::new(saved, Self::FIELDS, "");
        desk.headers
            .push(("Authorization", format!("Bearer {token}")));
        Hardcover {
            desk,
            local: None,
            token,
        }
    }

    /// Look books up in a copy on this computer, if there is one. No token is needed then.
    pub fn with_local(mut self, local: Option<LocalLibrary>) -> Hardcover {
        self.local = local;
        self
    }

    /// The same over another network and clock, for tests.
    pub fn over(mut self, http: Arc<dyn Transport>, clock: Arc<dyn Clock>) -> Hardcover {
        (self.desk.http, self.desk.clock) = (http, clock);
        self
    }

    /// Give up on lookups still queued, or they would hold up quitting.
    pub fn stop(&self) {
        self.desk.stopped.store(true, Ordering::Relaxed);
    }

    /// One of q, isbn or author; all go in the same search box.
    fn ask(&self, params: Params) -> Result<Option<Vec<Value>>, Refusal> {
        let &[(kind, wanted)] = params else {
            return Err(Refusal::Final(LookupFailed(
                "Hardcover takes one search term".into(),
            )));
        };
        let hitch = |why: String| Refusal::Hitch(self.without_token(why));
        let question = json!({"query": Self::QUERY, "variables": {"q": wanted}});
        let reply = self
            .desk
            .send(Self::URL, &[], Some(question), 15)
            .map_err(hitch)?;
        if matches!(reply.status, 401 | 403) {
            let why = format!(
                "it refused the token in HARDCOVER_TOKEN (HTTP {})",
                reply.status
            );
            return Err(Refusal::Final(LookupFailed(why)));
        }
        if !reply.ok() {
            return Err(Refusal::Hitch(format!("HTTP {}", reply.status)));
        }
        let answer: Value =
            serde_json::from_slice(&reply.body).map_err(|e| hitch(e.to_string()))?;
        let hits = answer["data"]["search"]["results"]["hits"].as_array();
        let found: Option<Vec<&Value>> =
            hits.and_then(|hits| hits.iter().map(|h| h.get("document")).collect());
        let Some(found) = found else {
            // GraphQL reports errors with HTTP 200
            let start: String = String::from_utf8_lossy(&reply.body)
                .chars()
                .take(200)
                .collect();
            return Err(hitch(format!("unexpected answer: {start}")));
        };
        let docs = found.into_iter().filter_map(|d| {
            let slug = d["slug"].as_str().filter(|s| !s.is_empty())?;
            Some(json!({"key": format!("{}{slug}", Self::KEY), "title": title(d)?,
                        "author_name": strings(d, "author_names"), "first_publish_year": d["release_year"],
                        "isbn": strings(d, "isbns")}))
        });
        // The search tolerates typos, which must not turn one ISBN into another.
        let exact = |d: &Value| kind != "isbn" || strings(d, "isbn").iter().any(|i| i == wanted);
        Ok(Some(docs.filter(exact).collect()))
    }

    fn without_token(&self, message: String) -> String {
        if self.token.is_empty() {
            message
        } else {
            message.replace(&self.token, "...")
        }
    }
}

impl Catalogue for Hardcover {
    fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
        if let Some(local) = &self.local {
            let mut docs = match params {
                [q @ ("q", text)] => {
                    let mut docs = local.search(&[*q, ("limit", Self::PLENTY)])?;
                    if docs.is_empty() {
                        // The website sees through words that were run together, so do that here
                        // too. What is found is matched just as strictly.
                        let mut wanted = Vec::new();
                        let mut joined = false;
                        for word in words(text).into_iter().filter(|w| !is_stopword(w)) {
                            let parts = local.split(&word).unwrap_or_default();
                            joined |= !parts.is_empty();
                            wanted.extend(parts.into_iter().filter(|w| !is_stopword(w)));
                            wanted.push(word);
                        }
                        if joined {
                            docs = local.misread(&wanted)?;
                        }
                    }
                    closest(text, docs)
                }
                _ => local.search(params)?,
            };
            // Among equals the first counts, so the closest go first. The number of editions is
            // left out, as on the website, as it would count for more.
            for doc in docs.iter_mut().filter_map(Value::as_object_mut) {
                doc.remove("edition_count");
            }
            if !matches!(params, [("q", text)] if text.starts_with("series_name:")) {
                docs = without_series(docs);
            }
            // Some titles were entered as an author by mistake, once each. They would rule out
            // the books that are really called that.
            if let [("author", _)] = params
                && docs.len() == 1
            {
                docs.clear();
            }
            return Ok(Arc::new(docs));
        }
        self.desk.get(params, || self.ask(params))
    }

    fn quick(&self) -> bool {
        self.local.is_some()
    }

    fn prepare(&self) {
        if let Some(local) = &self.local {
            local.prepare();
        }
    }

    fn misread(&self, words: &[String]) -> Result<Vec<Value>, LookupFailed> {
        let local = self.local.as_ref();
        local.map_or(Ok(Vec::new()), |local| {
            local.misread(words).map(without_series)
        })
    }

    fn requests(&self) -> u64 {
        self.desk.requests.load(Ordering::Relaxed)
    }
}
