//! `LocalLibrary`: Open Library's catalogue on this computer, searched without the network.
//!
//! `dump` makes it from Open Library's monthly files. It understands the searches this program
//! makes, not all that openlibrary.org does, and answers in the same form.

use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result, ensure};
use bookspotter_core::log;
use bookspotter_core::matching::{is_alpha, is_stopword, valid_isbn, words};
use regex::Regex;
use serde_json::{Value, json};
use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, PhraseQuery, Query, RegexQuery, TermQuery};
use tantivy::schema::{
    FAST, Field, INDEXED, IndexRecordOption, STORED, STRING, Schema, TextFieldIndexing, TextOptions,
};
use tantivy::tokenizer::{Token, TokenStream, Tokenizer};
use tantivy::{
    DocId, Index, IndexReader, ReloadPolicy, Score, SegmentReader, TantivyDocument, Term,
};

use crate::LookupFailed;
use crate::catalogue::Params;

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
fn folded(text: &str) -> Vec<String> {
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

pub struct LocalLibrary {
    reader: IndexReader,
    fields: Fields,
    date: String,
}

impl LocalLibrary {
    /// Its folder in the cache folder.
    pub const FOLDER: &str = "openlibrary";

    /// None if there isn't one. One that cannot be used is reported and passed over.
    pub fn open(folder: &Path) -> Option<LocalLibrary> {
        if !folder.exists() {
            return None;
        }
        match LocalLibrary::try_open(folder) {
            Ok(library) => Some(library),
            Err(e) => {
                log(format!("Not using the local copy of Open Library: {e:#}"));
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
            date: note["dump"].as_str().unwrap_or_default().into(),
        })
    }

    /// Kept in the index once it is complete.
    pub(crate) fn note(date: &str) -> String {
        json!({"version": VERSION, "dump": date}).to_string()
    }

    /// The day the catalogue was copied, e.g. 2026-11-30.
    pub fn date(&self) -> &str {
        &self.date
    }

    pub fn books(&self) -> u64 {
        self.reader.searcher().num_docs()
    }

    pub fn search(&self, params: Params) -> Result<Vec<Value>, LookupFailed> {
        self.find(params)
            .map_err(|e| LookupFailed(format!("local copy of Open Library: {e:#}")))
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
        let uses = |word: &str| -> Option<u64> {
            let [word] = &folded(word)[..] else {
                return None;
            };
            let fields = [self.fields.title, self.fields.author].into_iter();
            let uses = fields.map(|f| searcher.doc_freq(&Term::from_field_text(f, word)));
            let uses: u64 = uses.sum::<tantivy::Result<u64>>().ok()?;
            (uses >= common).then_some(uses)
        };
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
        let query = BooleanQuery::intersection(wanted);
        let best = TopDocs::with_limit(limit).tweak_score(|segment: &SegmentReader| {
            let editions = segment.fast_fields().u64("editions");
            let editions = editions.map(|column| column.first_or_default_col(0)).ok();
            move |doc: DocId, score: Score| {
                let editions = editions.as_ref().map_or(0, |e| e.get_val(doc));
                score + POPULARITY * (1.0 + editions as Score).ln()
            }
        });
        let searcher = self.reader.searcher();
        let mut answers = Vec::new();
        for (_, place) in searcher.search(&query, &best)? {
            let doc: TantivyDocument = searcher.doc(place)?;
            let answer = doc.get_first(self.fields.answer);
            let answer = answer.and_then(|v| tantivy::schema::Value::as_bytes(&v));
            answers.push(serde_json::from_slice(
                answer.context("an entry is empty")?,
            )?);
        }
        Ok(answers)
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
