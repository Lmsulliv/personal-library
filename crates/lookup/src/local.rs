//! `LocalLibrary`: a catalogue on this computer, searched without the network.
//!
//! `dump` makes it from Open Library's monthly files, and `hardcover_copy` from Hardcover. It understands the searches this program
//! makes, not all that openlibrary.org does, and answers in the same form.

use std::collections::HashMap;
use std::hash::Hash;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use bookspotter_core::log;
use bookspotter_core::matching::{is_alpha, is_stopword, valid_isbn, words};
use regex::Regex;
use serde_json::{Value, json};
use tantivy::collector::{Collector, TopDocs};
use tantivy::query::{
    BooleanQuery, BoostQuery, DisjunctionMaxQuery, EnableScoring, FuzzyTermQuery, Occur,
    PhraseQuery, Query, QueryClone, RegexQuery, TermQuery,
};
use tantivy::schema::{
    FAST, Field, INDEXED, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::tokenizer::{Token, TokenStream, Tokenizer};
use tantivy::{
    DocAddress, DocId, Executor, Index, IndexReader, ReloadPolicy, Score, Searcher, SegmentReader,
    TantivyDocument, Term,
};

use crate::LookupFailed;
use crate::catalogue::{Params, locked};
use crate::closest::{UNFINISHED, apart, other_ending, slips};
use crate::several::{Ways, several};
use crate::vocabulary::Vocabulary;

/// Goes up when an index made by an older version can no longer be used.
const VERSION: u64 = 2;
/// How much a book's number of editions counts beside how well its words match. Chosen, like
/// `USUAL`, for finding most of what openlibrary.org found for 1500 searches made there.
const POPULARITY: Score = 10.0;
/// Answers when no limit is given: more than the website's 10, as they cost next to nothing.
const USUAL: usize = 50;
/// A word is a common one if at least one in this many books has it in its title or author.
const COMMON: u64 = 200_000;
/// The fewest letters that are taken for words run together.
const RUN: usize = 6;
/// The most letters in one of those words.
const LONGEST: usize = 16;
/// Words are left out of the vocabulary if fewer books than this have them, in each part of the
/// index, or if they have fewer letters than this.
const RARE_IN_PART: u32 = 3;
/// A part of the index with fewer books than this has few words, so all of them are used.
const SMALL_PART: u32 = 10_000;
const SHORTEST: usize = 4;
/// The most real words to try for a misread one.
const SPELLINGS: usize = 32;
/// The same for a word that someone typed, for which a fast answer matters more.
const TYPED: usize = 16;
/// Books to choose the closest from: this many that have many editions, and this many that needn't.
const CANDIDATES: usize = 150;
/// The same for misread words.
const MISREAD: usize = 150;
/// If fewer than this have every word typed, books that lack some are looked at too.
const PLENTY: usize = 60;
/// A last word with fewer letters than this may become nearly any word.
const TELLING: usize = 3;
const HELPERS: usize = 4;
/// Typed words that are kept in mind.
const MOST_KNOWN: usize = 2000;
/// Searches of which the results are kept in mind, and entries.
const MOST_SEARCHES: usize = 5000;
const MOST_ENTRIES: usize = 60_000;
/// The most words of a search that are used.
const MOST_TYPED: usize = 12;

#[derive(Clone, Copy)]
pub(crate) struct Fields {
    pub title: Field,
    pub author: Field,
    /// Subtitles: searched, but never shown.
    pub subtitle: Field,
    pub subject: Field,
    pub series_key: Field,
    pub series_name: Field,
    /// See `isbn_core`.
    pub isbn: Field,
    pub editions: Field,
    /// The answer itself, as JSON.
    pub answer: Field,
}

impl Fields {
    pub fn schema() -> (Schema, Fields) {
        let mut schema = Schema::builder();
        let mut text = |name: &str, record| {
            let indexing = TextFieldIndexing::default()
                .set_tokenizer(Words::NAME)
                .set_index_option(record);
            schema.add_text_field(name, TextOptions::default().set_indexing_options(indexing))
        };
        let title = text("title", IndexRecordOption::WithFreqs);
        let author = text("author", IndexRecordOption::WithFreqs);
        let subtitle = text("subtitle", IndexRecordOption::Basic);
        let subject = text("subject", IndexRecordOption::Basic);
        let series_name = text("series_name", IndexRecordOption::WithFreqsAndPositions);
        let fields = Fields {
            title,
            author,
            subtitle,
            subject,
            series_name,
            series_key: schema.add_text_field("series_key", STRING),
            isbn: schema.add_u64_field("isbn", INDEXED),
            editions: schema.add_u64_field("editions", FAST),
            answer: schema.add_bytes_field("answer", STORED),
        };
        (schema.build(), fields)
    }
}

/// A text's words as they are in the index: those that matching compares, less the s of plurals,
/// as spines are often cut off there.
pub(crate) fn folded(text: &str) -> Vec<String> {
    let mut words = words(text);
    for word in &mut words {
        if word.len() > 3 && word.ends_with('s') && !word.ends_with("ss") {
            word.pop();
        }
    }
    words
}

/// Splits text for the index with `folded`.
#[derive(Clone, Default)]
pub(crate) struct Words;

impl Words {
    pub const NAME: &str = "words";
}

pub(crate) struct WordStream {
    words: std::vec::IntoIter<String>,
    token: Token,
}

impl Tokenizer for Words {
    type TokenStream<'a> = WordStream;

    fn token_stream<'a>(&'a mut self, text: &'a str) -> WordStream {
        WordStream {
            words: folded(text).into_iter(),
            token: Token::default(),
        }
    }
}

impl TokenStream for WordStream {
    fn advance(&mut self) -> bool {
        let Some(word) = self.words.next() else {
            return false;
        };
        self.token.position = self.token.position.wrapping_add(1); // starts one before zero
        self.token.text = word;
        true
    }

    fn token(&self) -> &Token {
        &self.token
    }

    fn token_mut(&mut self) -> &mut Token {
        &mut self.token
    }
}

/// What tells one ISBN from another, whether written with 10 or 13 digits: the nine digits
/// before the check digit, plus a billion for those that start with 979. Fits in 31 bits.
pub(crate) fn isbn_core(isbn: &str) -> Option<u64> {
    let code: String = isbn.chars().filter(|c| !matches!(c, '-' | ' ')).collect();
    let digits = |text: &str| -> Option<u64> {
        let plain = text.bytes().all(|b| b.is_ascii_digit());
        plain.then(|| text.parse().ok()).flatten()
    };
    match code.len() {
        10 if code.is_ascii() => digits(&code[..9]),
        13 if valid_isbn(&code) => {
            Some(digits(&code[3..12])? + u64::from(code.starts_with("979")) * 1_000_000_000)
        }
        _ => None,
    }
}

/// The 13 digits again.
pub(crate) fn isbn_from_core(core: u64) -> String {
    let start = 978 + core / 1_000_000_000;
    let isbn = format!("{start}{:09}", core % 1_000_000_000);
    let sum: u32 = isbn
        .bytes()
        .enumerate()
        .map(|(i, d)| u32::from(d - b'0') * if i % 2 == 1 { 3 } else { 1 })
        .sum();
    format!("{isbn}{}", (10 - sum % 10) % 10)
}

/// What was found before, by what was asked. It is all dropped once there is too much.
struct Before<K, V> {
    known: Mutex<HashMap<K, V>>,
    most: usize,
}

impl<K: Hash + Eq, V: Clone> Before<K, V> {
    fn new(most: usize) -> Before<K, V> {
        Before {
            known: Mutex::default(),
            most,
        }
    }

    fn get(&self, asked: &K) -> Option<V> {
        locked(&self.known).get(asked).cloned()
    }

    fn put(&self, asked: K, found: V) {
        let mut known = locked(&self.known);
        if known.len() >= self.most {
            known.clear();
        }
        known.insert(asked, found);
    }
}

/// Words, and what each counts for in a search.
type Weighed = Vec<(String, Score)>;

pub struct LocalLibrary {
    reader: IndexReader,
    fields: Fields,
    /// Whose catalogue it is, for messages.
    name: &'static str,
    date: String,
    /// Words in titles and authors that aren't rare, and how many books have them. Listed when
    /// first needed.
    vocabulary: OnceLock<Vocabulary>,
    /// Held while they are listed.
    listing: Mutex<()>,
    /// What `respelled` found before.
    spellings: Mutex<HashMap<String, Weighed>>,
    /// What `near` found before, as each letter typed searches for all the words again.
    near: Mutex<HashMap<(String, bool), Weighed>>,
    helpers: OnceLock<Executor>,
    /// Where the books that searches found are. Several spines, and several steps for one spine, make
    /// the same searches.
    places: Before<String, Arc<[DocAddress]>>,
    /// Entries as they are in the index, where they are packed many together, so that getting one out
    /// takes longer than anything else here. The same well-known books come up in search after search.
    entries: Before<DocAddress, Arc<[u8]>>,
}

impl LocalLibrary {
    /// Its folder in the cache folder.
    pub const FOLDER: &str = "openlibrary";
    /// The same for the copy of Hardcover.
    pub const HARDCOVER_FOLDER: &str = "hardcover";

    /// None if there isn't one. One that cannot be used is reported and passed over.
    pub fn open(folder: &Path) -> Option<LocalLibrary> {
        LocalLibrary::open_as("Open Library", folder)
    }

    /// The same for another catalogue than Open Library's.
    pub fn open_as(name: &'static str, folder: &Path) -> Option<LocalLibrary> {
        if !folder.exists() {
            return None;
        }
        match LocalLibrary::try_open(folder) {
            Ok(library) => Some(LocalLibrary { name, ..library }),
            Err(e) => {
                log(format!("Not using the local copy of {name}: {e:#}"));
                None
            }
        }
    }

    pub(crate) fn try_open(folder: &Path) -> Result<LocalLibrary> {
        let index = Index::open_in_dir(folder)?;
        let note = index.load_metas()?.payload.context("it is unfinished")?;
        let note: Value = serde_json::from_str(&note)?;
        let (schema, fields) = Fields::schema();
        ensure!(
            note["version"] == VERSION && index.schema() == schema,
            "it was made by another version of this program; make it again"
        );
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()?;
        Ok(LocalLibrary {
            reader,
            fields,
            name: "Open Library",
            date: note["dump"].as_str().unwrap_or_default().into(),
            vocabulary: OnceLock::new(),
            listing: Mutex::default(),
            spellings: Mutex::default(),
            near: Mutex::default(),
            helpers: OnceLock::new(),
            places: Before::new(MOST_SEARCHES),
            entries: Before::new(MOST_ENTRIES),
        })
    }

    /// Kept in the index once it is complete.
    pub(crate) fn note(date: &str) -> String {
        json!({"version": VERSION, "dump": date}).to_string()
    }

    fn failed(&self, error: &anyhow::Error) -> LookupFailed {
        LookupFailed(format!("local copy of {}: {error:#}", self.name))
    }

    /// The day the catalogue was copied, e.g. 2026-11-30.
    pub fn date(&self) -> &str {
        &self.date
    }

    pub fn books(&self) -> u64 {
        self.reader.searcher().num_docs()
    }

    pub fn search(&self, params: Params) -> Result<Vec<Value>, LookupFailed> {
        self.find(params).map_err(|e| self.failed(&e))
    }

    /// Whether a word is a common one in titles and authors, and so not just misread letters.
    pub(crate) fn is_common(&self, word: &str) -> bool {
        let searcher = self.reader.searcher();
        let common = (searcher.num_docs() / COMMON).max(1);
        self.uses(&searcher, word).is_some_and(|n| n >= common)
    }

    /// How many titles and authors have a word.
    fn uses(&self, searcher: &Searcher, word: &str) -> Option<u64> {
        let [word] = &folded(word)[..] else {
            return None;
        };
        let fields = [self.fields.title, self.fields.author].into_iter();
        let uses = fields.map(|f| searcher.doc_freq(&Term::from_field_text(f, word)));
        uses.sum::<tantivy::Result<u64>>().ok()
    }

    /// The words that were run together in one, such as "thehobbit": the likeliest way to make it
    /// up from common words of titles and authors. None if it is a common word itself, or if there
    /// is no such way.
    pub(crate) fn split(&self, word: &str) -> Option<Vec<String>> {
        let letters: Vec<char> = word.chars().collect();
        if letters.len() < RUN || !is_alpha(word) {
            return None;
        }
        let searcher = self.reader.searcher();
        let books = searcher.num_docs().max(1);
        let common = (books / COMMON).max(1);
        let uses = |word: &str| self.uses(&searcher, word).filter(|&n| n >= common);
        if uses(word).is_some() {
            return None;
        }
        // For each number of letters, the cost of the best way to make them up, and where its
        // last word starts. Rare words cost more, and each word costs something.
        let mut best: Vec<Option<(f64, usize)>> = vec![None; letters.len() + 1];
        best[0] = Some((0.0, 0));
        for end in 1..=letters.len() {
            for start in end.saturating_sub(LONGEST)..end {
                let Some((before, _)) = best[start] else {
                    continue;
                };
                let part: String = letters[start..end].iter().collect();
                if end - start < 3 && !is_stopword(&part) {
                    continue; // nearly every pair of letters is a word somewhere
                }
                let Some(uses) = uses(&part) else { continue };
                let cost = before + 2.0 + (books as f64 / uses as f64).ln().max(0.0);
                if best[end].is_none_or(|(least, _)| cost < least) {
                    best[end] = Some((cost, start));
                }
            }
        }
        let (mut parts, mut end) = (Vec::new(), letters.len());
        while end > 0 {
            let (_, start) = best[end]?;
            parts.push(letters[start..end].iter().collect());
            end = start;
        }
        parts.reverse();
        Some(parts)
    }

    /// List the words now, which takes seconds, rather than when the first misread word comes.
    pub(crate) fn prepare(&self) {
        let _ = self.vocabulary(); // if this fails, so will the search that needs it, and say so
    }

    fn vocabulary(&self) -> Result<&Vocabulary> {
        // Lookups come a few at a time, so without this each would start to list them.
        let _listing = self.listing.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(words) = self.vocabulary.get() {
            return Ok(words);
        }
        let searcher = self.reader.searcher();
        let fields = [self.fields.title, self.fields.author].into_iter();
        let places = fields.flat_map(|f| searcher.segment_readers().iter().map(move |s| (f, s)));
        let list = |(field, segment): (Field, &SegmentReader)| {
            let least = if segment.max_doc() < SMALL_PART {
                1
            } else {
                RARE_IN_PART
            };
            let index = segment.inverted_index(field)?;
            let mut words = index.terms().stream()?;
            let mut list: Vec<(String, u64)> = Vec::new();
            while let Some((word, info)) = words.next() {
                // Most are in a book or two, and those would fill the memory.
                if info.doc_freq >= least
                    && let Ok(word) = std::str::from_utf8(word)
                    && word.chars().count() >= SHORTEST
                    && is_alpha(word)
                {
                    list.push((word.into(), info.doc_freq.into()));
                }
            }
            Ok(list)
        };
        let mut uses: HashMap<String, u64> = HashMap::new();
        for (word, count) in self.helpers().map(list, places)?.into_iter().flatten() {
            *uses.entry(word).or_default() += count;
        }
        Ok(self.vocabulary.get_or_init(|| Vocabulary::new(uses)))
    }

    /// Real words that a word may be a misreading of, itself included, the likeliest first, and what
    /// each should count for.
    fn respelled(&self, word: &str) -> Result<Weighed> {
        let [word] = &folded(word)[..] else {
            return Ok(Vec::new());
        };
        let known = || self.spellings.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(near) = known().get(word) {
            return Ok(near.clone());
        }
        // One letter of four, two of six, three of eleven.
        let least = if word.chars().count() <= 5 {
            74.0
        } else {
            66.0
        };
        let near = self.vocabulary()?.nearest(word, least, SPELLINGS);
        let searcher = self.reader.searcher();
        let books = searcher.num_docs() as f64;
        // As in `near`, a rare word isn't likelier to be meant than a common one.
        let rarity = |word: &str| {
            let uses = self.uses(&searcher, word).unwrap_or(0) as f64;
            (1.0 + books / (uses + 0.5)).ln()
        };
        let near: Vec<(String, f64, f64)> = near
            .into_iter()
            .map(|(word, alike)| (rarity(&word), word, alike))
            .map(|(rarity, word, alike)| (word, alike, rarity))
            .collect();
        let least = near.iter().map(|n| n.2).fold(f64::INFINITY, f64::min);
        let near: Weighed = near
            .into_iter()
            .map(|(word, alike, rarity)| {
                (word, ((alike / 100.0).powi(2) * least / rarity) as Score)
            })
            .collect();
        known().insert(word.clone(), near.clone());
        Ok(near)
    }

    /// See `Catalogue::misread`.
    pub(crate) fn misread(&self, words: &[String]) -> Result<Vec<Value>, LookupFailed> {
        let search = || -> Result<Arc<[DocAddress]>> {
            let fields = [self.fields.title, self.fields.author];
            let mut wanted: Vec<Ways> = Vec::new();
            for word in words {
                let spellings = self.respelled(word)?;
                let ways = spellings
                    .iter()
                    .flat_map(|(w, n)| fields.map(|f| (Term::from_field_text(f, w), *n)));
                wanted.push(ways.collect());
            }
            let searcher = self.reader.searcher();
            let least = words.len().min(2);
            // Well-known books, and those that fit best, which may be neither.
            let rankings = [(MISREAD, POPULARITY), (MISREAD, 1.0)];
            let [famous, others] = several(
                &searcher,
                self.helpers(),
                &wanted,
                least,
                rankings,
                "editions",
            )?;
            let places = famous.into_iter().chain(others).map(|(_, place)| place);
            let mut places: Vec<DocAddress> = places.collect();
            places.sort();
            places.dedup();
            Ok(places.into())
        };
        self.remembered(format!("misread {words:?}"), search)
            .map_err(|e| self.failed(&e))
    }

    /// See `Catalogue::typed`.
    pub(crate) fn typed(&self, text: &str) -> Result<Vec<Value>, LookupFailed> {
        self.candidates(text).map_err(|e| self.failed(&e))
    }

    fn candidates(&self, text: &str) -> Result<Vec<Value>> {
        let mut typed = folded(text);
        typed.truncate(MOST_TYPED);
        let searcher = self.reader.searcher();
        let f = &self.fields;
        let anywhere = [f.title, f.author, f.series_name];
        // Words like "the" are in millions of books, so only look for them if there is nothing else.
        let telling = |word: &String| !is_stopword(word);
        let only_little = !typed.iter().any(telling);
        let mut wanted: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        // The last word if hardly any of it is typed yet. It favours books but rules none out.
        let mut start: Option<Box<dyn Query>> = None;
        for (i, word) in typed.iter().enumerate() {
            let last = i + 1 == typed.len();
            if !telling(word) && !only_little {
                continue;
            }
            let mut ways: Vec<Box<dyn Query>> = Vec::new();
            for (real, weight) in self.near(&searcher, word, last)? {
                let terms = anywhere.map(|field| scored(Term::from_field_text(field, &real)));
                let any = DisjunctionMaxQuery::new(terms.into());
                ways.push(Box::new(BoostQuery::new(Box::new(any), weight)));
            }
            ways.push(exactly(Term::from_field_text(f.subtitle, word)));
            // One word typed as two, or two as one.
            let pairs = [
                i.checked_sub(1).map(|b| (b, i)),
                (!last).then_some((i, i + 1)),
            ];
            for (a, b) in pairs.into_iter().flatten() {
                let joined = format!("{}{}", typed[a], typed[b]);
                ways.push(scored(Term::from_field_text(f.title, &joined)));
            }
            if let Some(parts) = self.split(word) {
                let parts = parts.into_iter().filter(|p| !is_stopword(p));
                let parts = self.every(&anywhere, &parts.collect::<Vec<_>>().join(" "));
                ways.extend(both(parts));
            }
            let ways = Box::new(DisjunctionMaxQuery::new(ways));
            if last && word.chars().count() < TELLING && !wanted.is_empty() {
                start = Some(ways);
            } else {
                wanted.push((Occur::Should, ways));
            }
        }
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        // Books with every word if there are plenty. If not, one word in three may be wrong
        // altogether, or in a part of the title that isn't known. If need be, any
        // one word will do.
        let all = wanted.len();
        let mut query = BooleanQuery::with_minimum_required_clauses(wanted, all);
        let search = |query: &BooleanQuery| {
            let best = (popular(CANDIDATES, POPULARITY), popular(CANDIDATES, 1.0));
            let mut parts: Vec<(Occur, Box<dyn Query>)> = vec![(Occur::Must, query.box_clone())];
            parts.extend(start.iter().map(|start| (Occur::Should, start.box_clone())));
            let query = BooleanQuery::new(parts);
            let scoring = EnableScoring::enabled_from_searcher(&searcher);
            searcher.search_with_executor(&query, &best, self.helpers(), scoring)
        };
        let (mut famous, mut others) = search(&query)?;
        for least in [all - all.div_ceil(3), 1] {
            if famous.len() < PLENTY && (1..all).contains(&least) {
                query.set_minimum_number_should_match(least);
                let more = search(&query)?;
                famous.extend(more.0);
                others.extend(more.1);
            }
        }
        let mut places: Vec<DocAddress> = Vec::new();
        places.extend(famous.into_iter().chain(others).map(|(_, place)| place));
        places.sort();
        places.dedup();
        self.answers(&searcher, &places)
    }

    /// The books that a search finds, without searching again if that was done before.
    fn remembered(
        &self,
        asked: String,
        search: impl FnOnce() -> Result<Arc<[DocAddress]>>,
    ) -> Result<Vec<Value>> {
        let places = match self.places.get(&asked) {
            Some(places) => places,
            None => {
                let places = search()?;
                self.places.put(asked, places.clone());
                places
            }
        };
        self.answers(&self.reader.searcher(), &places)
    }

    /// Threads that share the work of one search for something typed.
    fn helpers(&self) -> &Executor {
        self.helpers.get_or_init(|| {
            Executor::multi_thread(HELPERS, "search").unwrap_or_else(|_| Executor::single_thread())
        })
    }

    /// Words in titles, authors and series that someone may have meant by one they typed, and what
    /// each should count for. Unlike `respelled` it knows the rare ones too.
    fn near(&self, searcher: &Searcher, word: &str, begun: bool) -> Result<Weighed> {
        let f = &self.fields;
        let known = || self.near.lock().unwrap_or_else(|e| e.into_inner());
        let key = (word.to_owned(), begun);
        if let Some(near) = known().get(&key) {
            return Ok(near.clone());
        }
        let slips = slips(word);
        let query = |field, begun: bool| {
            let term = Term::from_field_text(field, word);
            if begun {
                FuzzyTermQuery::new_prefix(term, slips.min(1), true)
            } else {
                FuzzyTermQuery::new(term, slips, true)
            }
        };
        // How far each word is from it, and how many books have it.
        let mut found: HashMap<String, (f64, u64)> = HashMap::new();
        let longer = begun && word.chars().count() >= 2;
        for longer in [false, true].into_iter().take(1 + usize::from(longer)) {
            let fields = [f.title, f.author, f.series_name].into_iter();
            let places =
                fields.flat_map(|f| searcher.segment_readers().iter().map(move |s| (f, s)));
            let list = |(field, segment): (Field, &SegmentReader)| {
                let index = segment.inverted_index(field)?;
                let automaton = query(field, longer).automaton()?;
                let mut words = index.terms().search(automaton).into_stream()?;
                let mut list = Vec::new();
                while let Some((real, info)) = words.next() {
                    let real = String::from_utf8_lossy(real).into_owned();
                    list.push((real, u64::from(info.doc_freq)));
                }
                Ok(list)
            };
            let mut uses: HashMap<String, u64> = HashMap::new();
            for (real, count) in self.helpers().map(list, places)?.into_iter().flatten() {
                *uses.entry(real).or_default() += count;
            }
            for (real, uses) in uses {
                let apart = apart(word, &real, begun);
                found.insert(real, (apart, uses));
            }
        }
        if let Some(other) = other_ending(word)
            && let Some(uses) = self.uses(searcher, &other).filter(|&n| n > 0)
        {
            found.insert(other, (UNFINISHED, uses));
        }
        let uses = found.remove(word).map_or(0, |(_, uses)| uses);
        let (mut longer, mut others): (Vec<_>, Vec<_>) =
            found.into_iter().partition(|(_, (apart, _))| *apart < 1.0);
        let likely = |(_, (apart, uses)): &(String, (f64, u64))| (*uses as f64).ln() - 3.0 * apart;
        // The word itself always counts, however rare. Those that only go on from it have places of
        // their own, or common words that are a letter away would leave none.
        let mut near = vec![(word.to_owned(), (0.0, uses))];
        for words in [&mut longer, &mut others] {
            words.sort_by(|a, b| likely(b).total_cmp(&likely(a)));
            near.extend(words.drain(..).take(TYPED));
        }
        // The index has rare words count for more, but one isn't likelier to be meant for that. So
        // let all of them count as much as the commonest.
        let books = searcher.num_docs() as f64;
        let rarity = |uses: u64| (1.0 + books / (uses as f64 + 0.5)).ln();
        let least = near.iter().map(|(_, (_, uses))| rarity(*uses));
        let least = least.fold(f64::INFINITY, f64::min);
        let weighed = near.into_iter().map(|(real, (apart, uses))| {
            let weight = least / rarity(uses) / (1.0 + apart);
            (real, weight as Score)
        });
        let near: Weighed = weighed.collect();
        let mut known = known();
        if known.len() >= MOST_KNOWN {
            known.clear();
        }
        known.insert(key, near.clone());
        Ok(near)
    }

    fn find(&self, params: Params) -> Result<Vec<Value>> {
        let mut limit = USUAL;
        let mut wanted: Vec<Box<dyn Query>> = Vec::new();
        for &(name, value) in params {
            match name {
                "limit" => limit = value.parse()?,
                "isbn" => match isbn_core(value) {
                    Some(core) => {
                        wanted.push(exactly(Term::from_field_u64(self.fields.isbn, core)))
                    }
                    None => return Ok(Vec::new()),
                },
                "author" => wanted.extend(self.every(&[self.fields.author], value)),
                "q" => wanted.extend(self.clauses(value)?),
                _ => anyhow::bail!("cannot search by {name}"),
            }
        }
        if wanted.is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        self.remembered(format!("{params:?}"), || {
            self.best(&BooleanQuery::intersection(wanted), limit)
        })
    }

    /// The books that fit a query best, with those that have many editions first among equals.
    fn best(&self, query: &dyn Query, limit: usize) -> Result<Arc<[DocAddress]>> {
        let searcher = self.reader.searcher();
        let best = searcher.search(query, &popular(limit, POPULARITY))?;
        Ok(best.into_iter().map(|(_, place)| place).collect())
    }

    fn answers(&self, searcher: &Searcher, places: &[DocAddress]) -> Result<Vec<Value>> {
        let entry = |&place: &DocAddress| -> Result<Value> {
            if let Some(entry) = self.entries.get(&place) {
                return Ok(serde_json::from_slice(&entry)?);
            }
            let doc: TantivyDocument = searcher.doc(place)?;
            let entry = doc.get_first(self.fields.answer);
            let entry = entry.and_then(|v| tantivy::schema::Value::as_bytes(&v));
            let entry = entry.context("an entry is empty")?;
            self.entries.put(place, entry.into());
            Ok(serde_json::from_slice(entry)?)
        };
        places.iter().map(entry).collect()
    }

    /// The parts of a search such as `athen* subject:(greece OR myth)`; all must hold.
    fn clauses(&self, q: &str) -> Result<Vec<Box<dyn Query>>> {
        static CLAUSE: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r#"(?:([a-z_]+):)?(?:\(([^)]*)\)|"([^"]*)"|(\S+))"#)
                .expect("pattern is valid")
        });
        let f = &self.fields;
        let anywhere = [f.title, f.author, f.subtitle, f.series_name];
        let mut all: Vec<Box<dyn Query>> = Vec::new();
        for part in CLAUSE.captures_iter(q) {
            let fields = match part.get(1).map(|m| m.as_str()) {
                None => &anywhere[..],
                Some("title") => &[f.title],
                Some("subject") => &[f.subject],
                Some("series_name") => &[f.series_name],
                Some("series_key") => {
                    let key = part.get(4).map_or("", |m| m.as_str());
                    all.push(exactly(Term::from_field_text(f.series_key, key)));
                    continue;
                }
                Some(other) => anyhow::bail!("cannot search by {other}"),
            };
            if let Some(options) = part.get(2) {
                let options = options.as_str().split(" OR ");
                let options: Vec<Box<dyn Query>> = options
                    .filter_map(|text| both(self.every(fields, text)))
                    .collect();
                if !options.is_empty() {
                    all.push(Box::new(BooleanQuery::union(options)));
                }
            } else if let Some(phrase) = part.get(3) {
                let terms = folded(phrase.as_str());
                let terms = terms.iter().map(|w| Term::from_field_text(fields[0], w));
                let terms: Vec<Term> = terms.collect();
                match &terms[..] {
                    [] => {}
                    [one] => all.push(exactly(one.clone())),
                    _ => all.push(Box::new(PhraseQuery::new(terms))),
                }
            } else if let Some(start) = part[4].strip_suffix('*') {
                for start in words(start) {
                    let pattern = format!("{}.*", regex::escape(&start));
                    let begins = |field| -> Result<Box<dyn Query>> {
                        Ok(Box::new(RegexQuery::from_pattern(&pattern, field)?))
                    };
                    let begins = [f.title, f.author].map(begins).into_iter();
                    all.push(Box::new(BooleanQuery::union(
                        begins.collect::<Result<_>>()?,
                    )));
                }
            } else {
                all.extend(self.every(fields, &part[4]));
            }
        }
        Ok(all)
    }

    /// Each word of a text, in any of these fields.
    fn every(&self, fields: &[Field], text: &str) -> Vec<Box<dyn Query>> {
        let somewhere = |word: String| -> Box<dyn Query> {
            let term = |field: &Field| scored(Term::from_field_text(*field, &word));
            match fields {
                [one] => term(one),
                _ => Box::new(BooleanQuery::union(fields.iter().map(term).collect())),
            }
        };
        folded(text).into_iter().map(somewhere).collect()
    }
}

/// Collects the books that fit best. `weight` is how much the number of editions counts.
fn popular(limit: usize, weight: Score) -> impl Collector<Fruit = Vec<(Score, DocAddress)>> {
    TopDocs::with_limit(limit).tweak_score(move |segment: &SegmentReader| {
        let editions = segment.fast_fields().u64("editions");
        let editions = editions.map(|column| column.first_or_default_col(0)).ok();
        move |doc: DocId, score: Score| {
            let editions = editions.as_ref().map_or(0, |e| e.get_val(doc));
            score + weight * (1.0 + editions as Score).ln()
        }
    })
}

fn both(mut all: Vec<Box<dyn Query>>) -> Option<Box<dyn Query>> {
    match all.len() {
        0 | 1 => all.pop(),
        _ => {
            let all = all.into_iter().map(|q| (Occur::Must, q));
            Some(Box::new(BooleanQuery::new(all.collect())))
        }
    }
}

fn exactly(term: Term) -> Box<dyn Query> {
    Box::new(TermQuery::new(term, IndexRecordOption::Basic))
}

fn scored(term: Term) -> Box<dyn Query> {
    Box::new(TermQuery::new(term, IndexRecordOption::WithFreqs))
}
