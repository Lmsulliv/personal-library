//! `SecondLook`: revisits a whole scene once the easy books are known.

use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use bookspotter_core::blurbs;
use bookspotter_core::fuzz;
use bookspotter_core::grouping::{bounds, overlap, shared};
use bookspotter_core::matching::{
    Resemblance, bare, coverage, digit, identity, is_alpha, is_stopword, likeness, line_words,
    main_title, resemblance, shown_title, words,
};
use bookspotter_core::{Book, Found, Line, Rect, Region, alike, log, round_to};
use indexmap::IndexMap;
use regex::Regex;

use crate::catalogue::{
    AT_ONCE, all, book as entry, books, distinct, editions, is_author, length, locked, queries,
    strings, title, together,
};
use crate::gap::{Gap, gaps};
use crate::numbered::{self, Set};
use crate::{Catalogue, Hardcover, LookupFailed, Memory, Scene, row};

type Result<T> = std::result::Result<T, LookupFailed>;

/// On test shelves: same-title spines ~0.93, others ~0.81.
const LOOKALIKE: f64 = 0.92;

/// Words that say little about what a book is about.
const DULL: [&str; 17] = [
    "fiction",
    "general",
    "books",
    "book",
    "juvenile",
    "stories",
    "translations",
    "into",
    "english",
    "literature",
    "series",
    "york",
    "times",
    "bestseller",
    "other",
    "life",
    "form",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Kind {
    Author,
    Series,
}

/// Something that books can have in common: an author's name or a series' key.
type Label = (Kind, String);

/// Revisits a whole scene once the easy books are known.
///
/// 1. Separates stacked books whose text was read as one block.
/// 2. Lets books vouch for each other: several titles by one author, or from
///    one series, are no coincidence. That author's other books are then
///    compared with whatever is still unrecognised.
/// 3. Joins a title and author printed as parallel lines on one spine.
/// 4. Takes words apart that were run together, and looks those books up again.
/// 5. Looks for books that are spelled much like text with misread letters.
/// 6. Asks the backup catalogue, if any, about books still not found.
/// 7. Tells series that show only their name and a small number from other books of that name.
/// 8. Works out which volume is which in a row from one series.
/// 9. Guesses what is left, from partial text, series and volume numbers,
///    spine colours, and neighbouring books.
/// 10. Compares text that is hard to read with all books by the authors around it.
///
/// Books remembered from earlier scans vouch too, but more weakly: they only
/// back up what some text here already suggests, and can only confirm a book
/// that is itself remembered. Anything else they support is a guess.
pub struct SecondLook {
    library: Arc<dyn Catalogue>,
    guessing: bool,
    memory: Option<Arc<Memory>>,
    backup: Option<Arc<dyn Catalogue>>,
    /// When the backup may next be used.
    backup_from: Mutex<Option<Instant>>,
    /// The number of requests after which to stop chasing hard cases.
    stop_at: u64,
    /// Remembered books not already confirmed in this scene.
    recalled: IndexMap<Vec<String>, Book>,
    /// Their labels -> bare title -> title.
    past: HashMap<Label, IndexMap<String, String>>,
    /// What misread texts of this scene were taken for, by whether that is in `library`, and the
    /// lines and their sizes. Searching for them takes the most time, and is wanted several times.
    readings: Mutex<HashMap<Lettering, Reading>>,
    /// The numbered series that names on spines may be, likeliest first.
    named: Mutex<HashMap<String, Vec<Arc<Set>>>>,
    /// The books to compare text with that is hard to read, by an author and series.
    shelves: Mutex<HashMap<Vec<String>, Arc<Vec<Kin>>>>,
    /// Whether to compare spines with the pictures of covers, which have to be downloaded.
    covers: bool,
}

/// See `SecondLook::readings`.
type Lettering = (bool, Vec<(String, u64)>);

/// The book that a misread text is surely from, or if there is none, the likeliest.
#[derive(Clone, Default)]
struct Reading {
    sure: Option<Book>,
    likely: Option<Book>,
}

impl SecondLook {
    /// How long to leave the backup catalogue alone after it fails.
    const BACKUP_PAUSE: Duration = Duration::from_secs(300);

    pub fn new(
        library: Arc<dyn Catalogue>,
        guess: bool,
        memory: Option<Arc<Memory>>,
        backup: Option<Arc<dyn Catalogue>>,
    ) -> SecondLook {
        SecondLook {
            library,
            guessing: guess,
            memory,
            backup,
            backup_from: Mutex::default(),
            stop_at: u64::MAX,
            recalled: IndexMap::new(),
            past: HashMap::new(),
            readings: Mutex::default(),
            named: Mutex::default(),
            shelves: Mutex::default(),
            covers: true,
        }
    }

    /// Another one with the same catalogues, for trying other readings of a scene at the same time.
    /// It knows the series and authors that were looked up here, and does without pictures of covers.
    pub fn sibling(&self) -> SecondLook {
        SecondLook {
            covers: false,
            named: Mutex::new(locked(&self.named).clone()),
            shelves: Mutex::new(locked(&self.shelves).clone()),
            ..SecondLook::new(
                self.library.clone(),
                self.guessing,
                self.memory.clone(),
                self.backup.clone(),
            )
        }
    }

    /// `__call__`. `scene` rereads spines; without it only known text is used.
    pub fn look(
        &mut self,
        found: &[Found],
        blanks: bool,
        scene: Option<&dyn Scene>,
    ) -> Result<Vec<Found>> {
        /// Authors whose books to remember from one scene to the next.
        const MOST_SHELVES: usize = 300;
        locked(&self.readings).clear();
        if locked(&self.shelves).len() > MOST_SHELVES {
            locked(&self.shelves).clear();
        }
        let mut found = self.split(found)?;
        let here: HashSet<Vec<String>> = found
            .iter()
            .filter_map(|(_, b)| b.as_ref())
            .map(identity)
            .collect();
        let remembered = self.memory.as_ref().map_or_else(Vec::new, |m| m.books());
        let remembered = remembered.into_iter().map(|b| (identity(&b), b));
        self.recalled = remembered
            .filter(|(name, _)| !here.contains(name))
            .collect();
        self.past.clear();
        for b in self.recalled.values() {
            for label in labels(b) {
                self.past
                    .entry(label)
                    .or_default()
                    .insert(bare(&b.title), b.title.clone());
            }
        }
        self.agree(&mut found)?;
        // Everything after this chases the hardest cases, so cap the effort.
        self.stop_at = self.library.requests() + 50;
        let mut found = self.join(found)?;
        self.respace(&mut found)?;
        // Asking a website takes long, so only do that for what can't be found otherwise.
        let quick = self.backup.as_ref().is_some_and(|b| b.quick());
        let known = if quick {
            self.backup_answers(&found, |backup, region| backup.identify(region, 3))
        } else {
            HashMap::new()
        };
        self.respell(&mut found, &known)?;
        self.ask_backup(&mut found, known);
        self.number(&mut found, false)?;
        if self.guessing {
            self.guess(&mut found, blanks)?;
            self.kin(&mut found)?;
            self.number(&mut found, true)?;
            reinforce(&mut found);
            self.volumes(&mut found, scene)?;
        }
        Ok(found)
    }

    fn tired(&self) -> bool {
        self.library.requests() >= self.stop_at
    }

    /// `known` are answers that the backup catalogue gave before.
    fn ask_backup(&self, found: &mut [Found], known: HashMap<u64, Option<Book>>) {
        let answers = self.backup_answers(found, |backup, region| {
            let exact = match known.get(&region.id) {
                Some(book) => book.clone(),
                None => backup.identify(region, 2)?,
            };
            if exact.is_some() || region.isbn.is_some() {
                return Ok(exact);
            }
            self.misread(backup, &without_blurbs(region), false)
        });
        for (region, book) in found.iter_mut().filter(|(_, b)| b.is_none()) {
            *book = answers.get(&region.id).cloned().flatten().map(from_backup);
        }
    }

    /// Ask the backup catalogue about all that is unknown until it fails: a few at a time if that is
    /// a copy on this computer, but a website only one by one.
    fn backup_answers(
        &self,
        found: &[Found],
        ask: impl Fn(&dyn Catalogue, &Region) -> Result<Option<Book>> + Sync,
    ) -> HashMap<u64, Option<Book>> {
        let mut answers = HashMap::new();
        let Some(backup) = &self.backup else {
            return answers;
        };
        let mut from = locked(&self.backup_from);
        if from.is_some_and(|from| Instant::now() < from) {
            return answers;
        }
        let open: Vec<&Region> = found
            .iter()
            .filter(|(_, b)| b.is_none())
            .map(|(r, _)| r)
            .collect();
        let look = |i: usize| ask(&**backup, open[i]);
        let mut take = |i: usize, answer| match answer {
            Ok(book) => {
                answers.insert(open[i].id, book);
                true
            }
            Err(e) => {
                // it's only a backup, so carry on without it
                *from = Some(Instant::now() + Self::BACKUP_PAUSE);
                let minutes = Self::BACKUP_PAUSE.as_secs() / 60;
                log(format!(
                    "Not using Hardcover for the next {minutes} minutes: {e}"
                ));
                false
            }
        };
        if backup.quick() {
            together(open.len(), backup.at_once(), look, take);
        } else {
            let _ = (0..open.len()).all(|i| take(i, look(i)));
        }
        answers
    }

    // -- series that show only their name and a number

    /// Find spines that show the name of a numbered series, as manga do. Books by others that are
    /// just called that give way to it, unless their author can be read.
    ///
    /// `rest` is for what is still unknown after guessing: there the name by itself will do.
    fn number(&self, found: &mut [Found], rest: bool) -> Result<()> {
        // Finding a series takes searches for misread words, which a website doesn't have.
        let catalogues: Vec<&dyn Catalogue> = [self.backup.as_deref(), Some(&*self.library)]
            .into_iter()
            .flatten()
            .filter(|c| c.quick())
            .collect();
        if catalogues.is_empty() {
            return Ok(());
        }
        let open: Vec<(usize, String, String)> = found
            .iter()
            .enumerate()
            .filter(|(_, (region, book))| {
                region.isbn.is_none()
                    && match book {
                        None => true,
                        Some(b) => !rest && b.series.is_empty(),
                    }
            })
            .filter_map(|(i, (region, _))| {
                let (name, all) = numbered::names(region)?;
                Some((i, name, all))
            })
            .collect();
        let wanted = distinct(open.iter().map(|(_, name, _)| name.clone()));
        let texts: HashMap<&String, &Region> = open
            .iter()
            .map(|(i, name, _)| (name, &found[*i].0))
            .collect();
        let sets = all(wanted.len(), self.library.at_once(), |n| {
            self.series(&catalogues, &wanted[n], texts[&wanted[n]])
        })?;
        let sets: HashMap<String, Vec<Arc<Set>>> = wanted.into_iter().zip(sets).collect();
        let by = |set: &Set, region: &Region| {
            let seen = line_words(&without_blurbs(region));
            set.authors().iter().any(|a| {
                let surname = words(a).pop().filter(|name| length(name) >= 4);
                surname.is_some_and(|name| coverage(&[name], &seen) == 1.0)
            })
        };
        // A misread name may be nearer to that of some other series, and several series may have one
        // name. So it is the one whose author is on this spine, or else on another here, or else the
        // one that most spines seem to be from.
        let mut signed_here: HashSet<&str> = HashSet::new();
        let mut votes: HashMap<&str, usize> = HashMap::new();
        for (i, name, _) in &open {
            let signed = sets[name].iter().filter(|set| by(set, &found[*i].0));
            signed_here.extend(signed.map(|set| set.key.as_str()));
            if let Some(first) = sets[name].first() {
                *votes.entry(&first.key).or_default() += 1;
            }
        }
        let every: BTreeMap<&str, &Arc<Set>> = sets
            .values()
            .flatten()
            .map(|s| (s.key.as_str(), s))
            .collect();
        let chosen: Vec<Option<&Arc<Set>>> = open
            .iter()
            .map(|(i, name, _)| {
                let fitting = every.values().copied();
                let fitting = fitting.filter(|set| set.fits(name) >= numbered::enough(name));
                fitting.max_by_key(|set| {
                    let key = set.key.as_str();
                    let votes = votes.get(key).copied().unwrap_or(0);
                    (
                        by(set, &found[*i].0),
                        signed_here.contains(key),
                        votes,
                        (100.0 * set.fits(name)) as usize + set.volumes.len(),
                    )
                })
            })
            .collect();
        let mut spines: HashMap<&str, usize> = HashMap::new();
        for set in chosen.iter().flatten() {
            *spines.entry(&set.key).or_default() += 1;
        }
        for ((i, name, all), set) in open.iter().zip(&chosen) {
            let Some(set) = set else { continue };
            let (region, book) = &mut found[*i];
            let mut numbers = numbered::numbers(region).into_iter();
            let number = match (numbers.next(), numbers.next()) {
                (Some(n), None) => Some(n).filter(|n| set.volumes.contains_key(n)),
                _ => None,
            };
            let author = by(set, region);
            let beside = spines[set.key.as_str()];
            if let Some(b) = book {
                // What was found says more than the name of the series, or is by who it says.
                let title = bare(main_title(&b.title).unwrap_or(&b.title));
                let of_set = set.volumes.values().next().is_some_and(|v| by_same(b, v));
                let volume = of_set && number.is_some();
                if set.fits(&title) < 80.0 || signed(b, region) && !of_set {
                    continue;
                }
                // It may be right already, as far as can be told without a number. Its series tells
                // which volumes the spines beside it are.
                let right = signed(b, region) || !b.is_guess() && !numbered::is_volume(&b.title);
                if of_set && !volume && right {
                    if let Some(s) = set.volumes.values().next().and_then(|v| v.series.first()) {
                        b.series = vec![bookspotter_core::types::Series {
                            position: String::new(),
                            ..s.clone()
                        }];
                    }
                    continue;
                }
            }
            // A single spine might as well be some other book with this name, unless that is only
            // known to the backup, which doesn't tell well-known books from others.
            let backup = book
                .as_ref()
                .is_some_and(|b| b.key.starts_with(Hardcover::KEY));
            // One common word, such as "Rangers", is in the name of many a series.
            let telling = length(name) >= 8 || set.volumes.len() >= 10;
            if number.is_none() && !author && !telling {
                continue;
            }
            let whole = set.fits(all) >= 95.0 && set.volumes.len() >= 5;
            if number.is_none() && beside < 2 && !author && !(whole && (rest || backup)) {
                continue;
            }
            // "Pride and Prejudice" is no volume of the comics called that. But several spines that all show just one
            // name are a series, however well known a book of that name is.
            if number.is_none() && beside < 3 && !author && self.well_known(name, all, region)? {
                continue;
            }
            let shown = &set.name;
            let guess = match number {
                Some(n) => {
                    let reason = format!("spine shows volume {n} of {shown}");
                    // All that there is to read on it agrees.
                    let sure = author && set.fits(name) >= 90.0;
                    Book {
                        confidence: if sure {
                            0.85
                        } else if beside >= 2 {
                            0.75
                        } else {
                            0.65
                        },
                        reason: if sure { String::new() } else { reason.clone() },
                        basis: if sure { reason } else { String::new() },
                        ..set.volumes[&n].clone()
                    }
                }
                None => {
                    let spines = if beside >= 2 {
                        format!("on {beside} spines here, ")
                    } else {
                        String::new()
                    };
                    // It links to the first volume, but isn't known to be that.
                    let mut first = set.volumes.values().next().cloned().unwrap_or_default();
                    for s in &mut first.series {
                        s.position.clear();
                    }
                    Book {
                        title: shown.clone(),
                        year: None,
                        isbn: None,
                        confidence: if beside >= 2 || author { 0.6 } else { 0.5 },
                        reason: format!("{spines}the name of a series; volume not legible"),
                        ..first
                    }
                }
            };
            *book = Some(guess).filter(|b| self.guessing || !b.is_guess());
        }
        Ok(())
    }

    /// Whether what a spine shows is just the title of a book with many editions.
    fn well_known(&self, name: &str, all: &str, region: &Region) -> Result<bool> {
        const MANY: f64 = 10.0; // novels and fan books that share a name with a manga have about 3
        let lines = without_blurbs(region);
        let largest = lines.iter().map(|l| l.text.as_str());
        let largest = largest.filter(|t| numbered::telling(t) == name).take(1);
        let whole = line_words(&lines).join(" ");
        for q in distinct(largest.map(String::from).chain([whole])) {
            let docs = self.library.get(&[("q", &q)])?;
            let just_that = |d: &serde_json::Value| {
                let title = numbered::telling(title(d).unwrap_or_default());
                editions(d) >= MANY && (title == name || title == all)
            };
            if docs.iter().any(just_that) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// The numbered series that a spine may show the name of, likeliest first.
    fn series(
        &self,
        catalogues: &[&dyn Catalogue],
        name: &str,
        region: &Region,
    ) -> Result<Vec<Arc<Set>>> {
        if let Some(known) = locked(&self.named).get(name) {
            return Ok(known.clone());
        }
        let lines = without_blurbs(region);
        let largest = lines.iter().map(|l| words(&l.text));
        let spelled = largest.filter(|ws| {
            let run: String = ws.concat();
            fuzz::partial_ratio(name, &run) >= 80.0
        });
        let telling: Vec<String> = spelled
            .flatten()
            .filter(|w| length(w) >= 4 && is_alpha(w) && !is_stopword(w))
            .collect();
        let best = |docs: &[serde_json::Value]| {
            let fit = |set: &Set| set.fits(name);
            let fitting = numbered::sets(docs).into_iter();
            let mut fitting: Vec<Set> = fitting
                .filter(|set| fit(set) >= numbered::enough(name))
                .collect();
            // Of those that fit equally well, the one with most volumes.
            let rank = |set: &Set| fit(set) + 0.01 * set.volumes.len() as f64;
            fitting.sort_by(|a, b| rank(b).total_cmp(&rank(a)));
            fitting
        };
        let mut docs = Vec::new();
        for catalogue in catalogues {
            docs.extend(catalogue.misread(&telling)?);
            // It may be in none of the titles.
            let q = format!("series_name:({})", telling.join(" "));
            if !telling.is_empty() {
                docs.extend(catalogue.get(&[("q", &q)])?.iter().cloned());
            }
        }
        let mut sets = best(&docs);
        // Volumes may have titles of their own, but the first often has the name of the series.
        let like = |title: &str| fuzz::ratio(&bare(title), name);
        let titles = docs.iter().filter_map(title);
        let titles = titles.map(|t| main_title(t).unwrap_or(t));
        let title = first_max(titles, |t| like(t)).filter(|t| like(t) >= numbered::enough(name));
        let rough = sets.first().map(|set| set.name.as_str());
        let rough = rough.map(|name| main_title(name).unwrap_or(name));
        if let Some(rough) = rough.or(title) {
            // Now that its name is known, get all of it.
            let name = words(rough).join(" ");
            let mut docs = Vec::new();
            for catalogue in catalogues {
                for q in [name.clone(), format!("series_name:({name})")] {
                    docs.extend(catalogue.get(&[("q", &q)])?.iter().cloned());
                }
            }
            let all = best(&docs);
            if !all.is_empty() {
                sets = all;
            }
        }
        let sets: Vec<Arc<Set>> = sets.into_iter().map(Arc::new).collect();
        locked(&self.named).insert(name.into(), sets.clone());
        Ok(sets)
    }

    // -- telling volumes apart

    /// Fit whole rows of one series to its list of volumes.
    ///
    /// Each spine is scored against each volume on its volume title (reread
    /// enlarged, since only a few titles are possible) and on colour relative
    /// to the rest of the row. Shelf order then links the spines: consecutive
    /// volumes are favoured, out-of-order ones cost something but are allowed.
    pub(crate) fn volumes(&self, out: &mut [Found], scene: Option<&dyn Scene>) -> Result<()> {
        let series = out
            .iter()
            .filter_map(|(_, b)| b.as_ref())
            .flat_map(|b| &b.series);
        let keys: BTreeSet<String> = series.map(|s| s.key.clone()).collect();
        for key in &keys {
            let member =
                |b: &Option<Book>| b.as_ref().is_some_and(|b| series_name(b, key).is_some());
            let mut members: Vec<usize> = (0..out.len()).filter(|&i| member(&out[i].1)).collect();
            let unknown = |i: &usize| out[*i].1.as_ref().is_some_and(|b| volume_unknown(b, key));
            if !members.iter().any(unknown) {
                continue;
            }
            let mut volumes: IndexMap<i64, Book> = IndexMap::new();
            for b in self.members(key)? {
                if let Some(n) = position(&b, key).filter(|&n| n != 0) {
                    volumes.entry(n).or_insert(b);
                }
            }
            // Rereading a row to compare it with titles is no use if those are only numbers.
            let titled = !key.starts_with(numbered::KEY) || {
                let own = |b: &Book| {
                    let known = names_on(b);
                    let telling = |w: &String| length(w) >= 4 && is_alpha(w) && !known.contains(w);
                    words(&b.title).iter().any(telling)
                };
                // With gaps in the list, the order on the shelf would point to the wrong ones.
                let last = volumes.keys().max().copied().unwrap_or(0) as f64;
                2 * volumes.values().filter(|b| own(b)).count() >= volumes.len()
                    && volumes.len() as f64 >= 0.8 * last
            };
            // A badly misread spine standing between two members belongs too.
            let first = out[members[0]].1.as_ref();
            let name = first
                .and_then(|b| series_name(b, key))
                .unwrap_or_default()
                .to_string();
            let name_words: Vec<String> = words(&name)
                .into_iter()
                .filter(|w| length(w) >= 4)
                .collect();
            let resembles =
                |w: &String| length(w) >= 4 && name_words.iter().any(|g| fuzz::ratio(w, g) >= 65.0);
            for i in 0..out.len() {
                let (region, None) = &out[i] else { continue };
                let Some(least) = volumes.keys().min() else {
                    break;
                };
                if !line_words(&without_blurbs(region)).iter().any(resembles) {
                    continue;
                }
                let with: Vec<(usize, Rect)> = members
                    .iter()
                    .chain([&i])
                    .map(|&j| (j, out[j].0.straight()))
                    .collect();
                let (rows, _) = row::rows(&with);
                let row = rows
                    .into_iter()
                    .find(|row| row.contains(&i))
                    .unwrap_or_else(|| vec![i]);
                if row[0] != i && row[row.len() - 1] != i {
                    members.push(i);
                    out[i].1 = Some(Book {
                        title: name.clone(),
                        confidence: 0.3,
                        isbn: None,
                        reason: format!(
                            "text resembles the books on both sides, from {name}; volume not legible"
                        ),
                        ..volumes[least].clone()
                    });
                }
            }
            let boxes: Vec<(usize, Rect)> =
                members.iter().map(|&i| (i, out[i].0.straight())).collect();
            let (rows, upright) = row::rows(&boxes);
            for row in rows {
                // Looking similar isn't enough to join a row at its end.
                let stranger = |i: &usize| {
                    out[*i]
                        .1
                        .as_ref()
                        .is_some_and(|b| b.reason.starts_with("title not legible"))
                };
                let Some(start) = row.iter().position(|i| !stranger(i)) else {
                    continue;
                };
                let end = row
                    .iter()
                    .rposition(|i| !stranger(i))
                    .map_or(start, |end| end + 1);
                let row = &row[start..end];
                if row.len() >= 3 && volumes.len() >= row.len() && titled {
                    row::fit(&*self.library, key, row, upright, &volumes, out, scene);
                }
            }
        }
        Ok(())
    }

    // -- books that were read as one, or in pieces

    fn split(&self, found: &[Found]) -> Result<Vec<Found>> {
        let maybe: Vec<Vec<(usize, Region)>> =
            found.iter().map(|(r, b)| parts(r, b.as_ref())).collect();
        let every: Vec<&Region> = maybe.iter().flatten().map(|(_, part)| part).collect();
        let mut matches = all(every.len(), self.library.at_once(), |i| {
            self.library.identify(every[i], 2)
        })?
        .into_iter();
        let mut out = Vec::new();
        for ((region, book), some) in found.iter().zip(&maybe) {
            let mut taken = HashSet::new();
            let mut parts = Vec::new();
            for ((line, part), found) in some.iter().zip(matches.by_ref().take(some.len())) {
                // A single line can equal some obscure title, so demand an author.
                if let Some(found) = found
                    && found.confidence >= 0.8
                    && book.as_ref().is_none_or(|b| b.key != found.key)
                {
                    taken.insert(*line);
                    parts.push((part.clone(), Some(found)));
                }
            }
            if book.is_some() || parts.is_empty() {
                out.push((region.clone(), book.clone()));
            } else {
                let rest = region
                    .lines
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !taken.contains(i));
                let rest: Vec<Line> = rest.map(|(_, l)| l.clone()).collect();
                if !rest.is_empty() {
                    out.push((region.child(bounds(&rest), rest), None));
                }
            }
            out.extend(parts);
        }
        Ok(out)
    }

    fn join(&self, found: Vec<Found>) -> Result<Vec<Found>> {
        let open: Vec<&Region> = found
            .iter()
            .filter(|(r, b)| {
                b.is_none() && !r.lines.is_empty() && r.lines.iter().all(Line::vertical)
            })
            .map(|(r, _)| r)
            .collect();
        // The first of a pair becomes the whole book, the second goes.
        let mut joined: HashMap<u64, Option<Found>> = HashMap::new();
        for (i, a) in open.iter().enumerate() {
            if words(&a.text()).len() > 5 {
                continue; // already a full title; it had its chance
            }
            for b in &open[i + 1..] {
                if joined.contains_key(&a.id)
                    || joined.contains_key(&b.id)
                    || self.library.requests() >= self.stop_at - 25
                {
                    continue;
                }
                let (la, lb) = (longest_line(a), longest_line(b));
                let (dx, dy) = (lb.centre().0 - la.centre().0, lb.centre().1 - la.centre().1);
                let offset = (dx * la.direction.1 - dy * la.direction.0).abs();
                if offset > 0.9 * (la.size + lb.size)
                    || overlap(a.bbox[1], a.bbox[3], b.bbox[1], b.bbox[3]) < 0.5
                {
                    continue;
                }
                let lines = [&a.lines[..], &b.lines[..]].concat();
                let both = a.child(bounds(&lines), lines);
                if let Some(book) = self
                    .library
                    .identify(&both, 3)?
                    .filter(|m| m.confidence >= 0.8)
                {
                    joined.insert(a.id, Some((both, Some(book))));
                    joined.insert(b.id, None);
                }
            }
        }
        Ok(found
            .into_iter()
            .filter_map(|(region, book)| match joined.remove(&region.id) {
                None => Some((region, book)),
                Some(whole) => whole,
            })
            .collect())
    }

    /// Look up what is still unknown with run-together words (THELOSTHERO) taken apart.
    ///
    /// This comes after books have vouched for each other, because it makes words that may match
    /// a stranger: ARCHENEMIES is not "Arch Enemies" if its author's other books are here.
    fn respace(&self, found: &mut [Found]) -> Result<()> {
        let mut open: Vec<(usize, Region, Vec<String>)> = Vec::new();
        for (i, (region, book)) in found.iter().enumerate() {
            if book.is_some() {
                continue;
            }
            let (mut lines, mut parted) = (without_blurbs(region), Vec::new());
            for line in &mut lines {
                let before = parted.len();
                let mut spaced = Vec::new();
                for word in words(&line.text) {
                    match self.library.split_word(&word) {
                        Some(parts) => {
                            parted.extend(parts.iter().cloned());
                            spaced.extend(parts);
                        }
                        None => spaced.push(word),
                    }
                }
                if parted.len() > before {
                    line.text = spaced.join(" ");
                }
            }
            if !parted.is_empty() {
                open.push((i, region.child(region.bbox, lines), parted));
            }
        }
        let answers = all(open.len(), self.library.at_once(), |n| {
            self.library.identify(&open[n].1, 3)
        })?;
        for ((i, region, parted), book) in open.iter().zip(answers) {
            if let Some(book) = book.filter(|b| explains(b, region, parted)) {
                found[*i].1 = Some(book);
            }
        }
        Ok(())
    }

    /// Look for books whose title and author are spelled much like what is still unknown. Only a
    /// copy of the catalogue on this computer can be searched for that.
    ///
    /// `known` are exact answers from the backup catalogue. Those go before books that are only
    /// spelled much like the text, unless these fit better.
    fn respell(&self, found: &mut [Found], known: &HashMap<u64, Option<Book>>) -> Result<()> {
        let open = |(i, (region, book)): (usize, &Found)| {
            (book.is_none() && region.isbn.is_none()).then(|| (i, without_blurbs(region)))
        };
        let open: Vec<(usize, Vec<Line>)> = found.iter().enumerate().filter_map(open).collect();
        let answers = all(open.len(), self.library.at_once(), |n| {
            let lines = &open[n].1;
            let mut book = self.misread(&*self.library, lines, false)?;
            // Two books may have been taken for one. The one that is read best counts.
            if book.is_none() && lines.len() > 1 {
                let mut best: Option<(&Line, Book)> = None;
                for line in lines.iter().filter(|l| letters_on(l) >= 14) {
                    let one = self.misread(&*self.library, std::slice::from_ref(line), false)?;
                    let known = best.as_ref().map_or(0.0, |(_, b)| b.confidence);
                    let better = one.filter(|b| b.confidence > known);
                    best = better.map(|b| (line, b)).or(best);
                }
                // A title that leaves out most of what is on the book may be part of another.
                let all: usize = lines.iter().map(letters_on).sum();
                book = best.map(|(line, b)| {
                    if 2 * letters_on(line) > all || by_author(&b, lines) {
                        return b;
                    }
                    Book {
                        confidence: b.confidence.min(0.6),
                        reason: b.basis,
                        basis: String::new(),
                        ..b
                    }
                });
            }
            Ok(book)
        })?;
        for ((i, lines), alike) in open.iter().zip(answers) {
            let (region, book) = &mut found[*i];
            let exact = known.get(&region.id).cloned().flatten();
            *book = match (exact, alike) {
                // This has more to say about it, such as its series.
                (Some(exact), Some(alike)) if same_book(&exact, &alike) => Some(Book {
                    confidence: exact.confidence.max(alike.confidence),
                    ..alike
                }),
                (Some(exact), Some(alike))
                    if fits_text(&alike, lines)
                        > fits_text(&exact, lines)
                            - if exact.confidence >= 0.8 { 0.0 } else { 2.0 } =>
                {
                    Some(alike)
                }
                (Some(exact), alike) if exact.confidence >= 0.8 || alike.is_some() => {
                    Some(from_backup(exact))
                }
                (_, alike) => alike,
            };
        }
        Ok(())
    }

    /// The book that some lines with misread letters are from. With `guess`, also if only its
    /// title fits, which other books may have too. That has no confidence if it is one word that is
    /// the title of many books.
    fn misread(
        &self,
        catalogue: &dyn Catalogue,
        lines: &[Line],
        guess: bool,
    ) -> Result<Option<Book>> {
        let texts = lines.iter().map(|l| (l.text.clone(), l.size.to_bits()));
        let key = (
            std::ptr::addr_eq(catalogue, &*self.library),
            texts.collect::<Vec<_>>(),
        );
        let known = locked(&self.readings).get(&key).cloned();
        let reading = match known {
            Some(reading) => reading,
            None => {
                let reading = self.read(catalogue, lines)?;
                locked(&self.readings).insert(key, reading.clone());
                reading
            }
        };
        Ok(if guess { reading.likely } else { reading.sure })
    }

    fn read(&self, catalogue: &dyn Catalogue, lines: &[Line]) -> Result<Reading> {
        let (mut whole, mut wanted) = (Vec::new(), Vec::new());
        for word in line_words(lines).iter().filter_map(|w| lettered(w)) {
            wanted.extend(self.library.split_word(&word).unwrap_or_default());
            wanted.push(word.clone());
            whole.push(word);
        }
        let telling = |words: Vec<String>| {
            distinct(
                words
                    .into_iter()
                    .filter(|w| length(w) >= 4 && !is_stopword(w)),
            )
        };
        let (whole, wanted) = (telling(whole), telling(wanted));
        if wanted.is_empty() {
            return Ok(Reading::default());
        }
        let mut docs = catalogue.misread(&wanted)?;
        if whole.len() < wanted.len() {
            docs.extend(catalogue.misread(&whole)?); // it may have been one word after all
        }
        let seen = line_words(lines);
        let mut close: Vec<Close> = Vec::new();
        for doc in docs.iter().filter(|d| title(d).is_some()) {
            let mut book = entry(doc, 0.0);
            let (title, editions) = (shown_title(&book.title, &seen), editions(doc));
            if let Some(mut r) = resemblance(&title, &book.authors, editions, lines)
                && r.likely
            {
                // An entry without an author is a poor one.
                let poor = book.authors.is_empty();
                r.sure &= !poor;
                let shown = main_title(&title).filter(|_| r.main).unwrap_or(&title);
                if shown != book.title {
                    // A subtitle that isn't on the book may be that of another volume.
                    (book.title, book.isbn) = (shown.into(), None);
                }
                // The first author counts for more than a translator.
                let first = book.authors.first().map(|a| words(a)).unwrap_or_default();
                let first = first.last().is_some_and(|name| seen.contains(name));
                let author = 6.0 * f64::from(u8::from(r.author)) + 2.0 * f64::from(u8::from(first));
                close.push(Close {
                    rank: r.close + 20.0 * r.explained + 1.5 * (1.0 + editions).ln() + author
                        - if poor { 10.0 } else { 0.0 },
                    editions,
                    fit: r,
                    book,
                });
            }
        }
        close.sort_by(|a, b| b.rank.total_cmp(&a.rank));
        let sure = if wanted.len() >= 2 {
            self.choose(&docs, &close, lines, false)?
        } else {
            None
        };
        let likely = if sure.is_none() {
            self.choose(&docs, &close, lines, true)?
        } else {
            None
        };
        Ok(Reading { sure, likely })
    }

    /// The best of the books that are close to some lines, closest first, if it stands out.
    fn choose(
        &self,
        docs: &[serde_json::Value],
        close: &[Close],
        lines: &[Line],
        guess: bool,
    ) -> Result<Option<Book>> {
        let seen = line_words(lines);
        let Some(Close {
            editions,
            fit: best,
            book,
            ..
        }) = close.first().map(|first| {
            // One that says more of what is on the book isn't ruled out by a shorter title.
            let more = |c: &&Close| c.fit.sure && c.fit.explained >= first.fit.explained + 0.1;
            let best = if guess || first.fit.sure {
                first
            } else {
                close.iter().find(more).unwrap_or(first)
            };
            // Entries for one book may differ in spelling. The one with most editions has it right.
            let same = close
                .iter()
                .filter(|c| c.fit.sure == best.fit.sure && variant(c, best));
            first_max(same, |c| c.editions).unwrap_or(best).clone()
        })
        else {
            return Ok(None);
        };
        // If what fits best isn't sure, then others that fit less well aren't either.
        if !best.sure && !guess {
            return Ok(None);
        }
        // Titles that have all of the other are not rivals: the one that says more has gone first.
        let rival = |other: &Close| {
            other.fit.author == best.author
                && other.fit.sure >= best.sure
                && other.fit.close > best.close - 3.0
                && other.fit.explained > best.explained - 0.1
                && fuzz::partial_ratio(&bare(&other.book.title), &bare(&book.title)) < 85.0
        };
        if close.iter().any(rival) || !best.author && is_name(docs, &seen, best.whole, guess) {
            return Ok(None);
        }
        if !best.author {
            for title in [Some(book.title.as_str()), main_title(&book.title)] {
                if let Some(title) = title
                    && is_author(&*self.library, title, editions)?
                {
                    return Ok(None);
                }
            }
        }
        if guess {
            // Many books are called "Beyond" or "Peter". Going by that alone only makes sense if
            // one of them has a good part of all their editions.
            let vague = !best.author && words(&book.title).len() == 1 && !stands_out(docs, &book);
            return Ok(Some(Book {
                confidence: if vague {
                    0.0
                } else {
                    round_to((best.alike / 100.0 - 0.4).min(0.6), 2)
                },
                isbn: None,
                reason: "partly matches the text".into(),
                ..book
            }));
        }
        let read = lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>();
        Ok(Some(Book {
            confidence: round_to((best.alike / 100.0 - 0.15).min(0.79), 2),
            basis: format!("some letters were misread: \"{}\"", read.join(" / ")),
            ..book
        }))
    }

    // -- books vouching for each other

    fn agree(&self, out: &mut [Found]) -> Result<()> {
        let known: Vec<&Book> = out.iter().filter_map(|(_, b)| b.as_ref()).collect();
        let mut open: BTreeMap<usize, Region> = BTreeMap::new();
        for (i, (region, book)) in out.iter().enumerate() {
            let lines = without_blurbs(region);
            if book.is_none() && legible(&lines) && !only_series(region, &known) {
                open.insert(
                    i,
                    Region {
                        lines,
                        ..region.clone()
                    },
                );
            }
        }
        if open.len() < if self.recalled.is_empty() { 2 } else { 1 } {
            return Ok(());
        }
        // Every book each spine might be, going by its title alone.
        let mut searches: Vec<(usize, String)> = Vec::new();
        for (&i, region) in &open {
            let mut lines: Vec<&Line> = region.lines.iter().collect();
            lines.sort_by(|a, b| b.size.total_cmp(&a.size));
            let solid = lines.iter().flat_map(|l| words(&l.text));
            let solid = solid.filter(|w| length(w) >= 4 && !is_stopword(w) && is_alpha(w));
            let mut solid: Vec<String> = solid.take(4).collect();
            // Any one readable word will do. Small words often stick: OFATHENA.
            static STUCK: LazyLock<Regex> =
                LazyLock::new(|| pattern(r"^(?:ofthe|the|of)(\w{4,})$"));
            let loose: Vec<String> = solid
                .iter()
                .filter_map(|w| STUCK.captures(w))
                .map(|m| m[1].to_string())
                .collect();
            solid.extend(loose);
            if !solid.is_empty() {
                searches.push((i, format!("title:({})", distinct(solid).join(" OR "))));
            }
        }
        let answers = all(searches.len(), self.library.at_once(), |n| {
            self.library.get(&[("q", &searches[n].1), ("limit", "100")])
        })?;
        let answers: HashMap<usize, _> = searches.iter().map(|(i, _)| *i).zip(answers).collect();
        // Each with how well it fits, and what it could have in common with others.
        let mut maybe: BTreeMap<usize, Vec<(f64, Book, BTreeSet<Label>)>> = BTreeMap::new();
        let spines: Vec<(&usize, &Region)> = open.iter().collect();
        let compare = |n: usize| -> Vec<(f64, Book, BTreeSet<Label>)> {
            let (i, region) = spines[n];
            let found = answers.get(i).into_iter().flat_map(|docs| books(docs));
            let found = found
                .chain(self.recalled.values().cloned())
                .map(|b| (fit(&b, region), b));
            let likely = found.filter(|(fit, _)| *fit >= 0.8);
            likely
                .map(|(fit, b)| (fit, labels(&b), b))
                .map(|(f, l, b)| (f, b, l))
                .collect()
        };
        together(
            spines.len(),
            self.library.at_once(),
            compare,
            |n, likely| {
                maybe.insert(*spines[n].0, likely);
                true
            },
        );

        let texts: Vec<Vec<String>> = out
            .iter()
            .flat_map(|(r, _)| &r.lines)
            .map(|l| words(&l.text))
            .collect();
        // Whether an author's full name appears on some spine.
        let printed: RefCell<HashMap<String, bool>> = RefCell::default();
        let name_seen = |author: &str| {
            *printed
                .borrow_mut()
                .entry(author.into())
                .or_insert_with(|| {
                    let name = words(author);
                    name.len() >= 2
                        && texts
                            .iter()
                            .any(|t| t.len() >= 2 && coverage(&name, t) >= 0.9)
                })
        };
        // Two titles from one series, or three by one author, are convincing.
        let strength = |(kind, value): &Label, titles: usize| {
            let known = titles >= 2 && (*kind == Kind::Series || name_seen(value));
            let n = titles + usize::from(known);
            if n >= 3 { n } else { 0 }
        };
        let mut spent: HashSet<Label> = HashSet::new();
        loop {
            // One vote per spine, however many versions of its title exist.
            let mut ballots: HashMap<&Label, IndexMap<usize, (f64, &str)>> = HashMap::new();
            for (&i, likely) in &maybe {
                if out[i].1.is_some() {
                    continue;
                }
                for (fit, b, labels) in likely {
                    let vote = (*fit, b.title.as_str());
                    for label in labels.iter().filter(|l| !spent.contains(*l)) {
                        let best = ballots.entry(label).or_default().entry(i).or_insert(vote);
                        if vote > *best {
                            *best = vote;
                        }
                    }
                }
            }
            let sure: Vec<(usize, &Book, BTreeSet<Label>)> = out
                .iter()
                .enumerate()
                .filter_map(|(i, (_, b))| b.as_ref().map(|b| (i, b, labels(b))))
                .collect();
            for (i, b, labels) in &sure {
                for label in labels.iter().filter(|l| !spent.contains(*l)) {
                    ballots
                        .entry(label)
                        .or_default()
                        .insert(*i, (1.0, &b.title));
                }
            }
            // What this scene shows by itself goes ahead of anything that leans on memory.
            let contenders = ballots.into_iter().filter_map(|(label, ballot)| {
                let voters: HashMap<String, &str> =
                    ballot.values().map(|(_, t)| (bare(t), *t)).collect();
                let past = self.past.get(label).into_iter().flatten();
                let mut before: Vec<&str> = past
                    .filter(|(k, _)| !voters.contains_key(*k))
                    .map(|(_, t)| t.as_str())
                    .collect();
                before.sort_unstable();
                let power = (
                    strength(label, voters.len()),
                    strength(label, voters.len() + before.len()),
                );
                let voters: BTreeSet<&str> = voters.into_values().collect();
                (power != (0, 0)).then_some(((power, label), voters, before))
            });
            let strongest = contenders.max_by(|(a, ..), (b, ..)| a.cmp(b));
            let Some((((alone, _), label), voters, before)) = strongest else {
                break;
            };
            let label = label.clone();
            let voters: Vec<String> = voters.into_iter().map(String::from).collect();
            let before: Vec<String> = before.into_iter().map(String::from).collect();
            self.apply(&label, &voters, &before, alone > 0, &open, out)?;
            spent.insert(label);
        }
        self.repeats(&open, out)
    }

    /// The same word on several spines is probably the name of a series.
    fn repeats(&self, open: &BTreeMap<usize, Region>, out: &mut [Found]) -> Result<()> {
        let mut counts: IndexMap<String, usize> = IndexMap::new();
        for (_, region) in open.iter().filter(|(i, _)| out[**i].1.is_none()) {
            for w in distinct(line_words(&region.lines)) {
                if length(&w) >= 5 && is_alpha(&w) {
                    *counts.entry(w).or_default() += 1;
                }
            }
        }
        let mut counts: Vec<(String, usize)> = counts.into_iter().collect();
        counts.sort_by_key(|(_, n)| Reverse(*n));
        for (word, n) in counts.iter().take(3).take_while(|(_, n)| *n >= 3) {
            // By series: its books and how many editions they have together.
            let mut found: IndexMap<String, (Vec<Book>, f64)> = IndexMap::new();
            let docs = self
                .library
                .get(&[("q", &format!("series_name:({word})")), ("limit", "100")])?;
            for doc in docs.iter().filter(|d| title(d).is_some()) {
                let book = entry(doc, 0.0);
                for s in book.series.iter().filter(|s| words(&s.name).contains(word)) {
                    let (books, weight) = found.entry(s.key.clone()).or_default();
                    books.push(book.clone());
                    *weight += editions(doc);
                }
            }
            let Some((key, (mut volumes, _))) = first_max(found, |(_, (_, weight))| *weight) else {
                continue;
            };
            volumes.sort_by_key(|b| position(b, &key).filter(|&n| n != 0).unwrap_or(999));
            let name = series_name(&volumes[0], &key)
                .unwrap_or_default()
                .to_string();
            let why = format!("\"{word}\" is on {n} spines here, which fits the series {name}");
            for (&i, region) in open {
                let similar = |w: &String| fuzz::ratio(word, w) >= 80.0;
                if out[i].1.is_some() || !line_words(&region.lines).iter().any(similar) {
                    continue;
                }
                let best = first_max(volumes.iter().map(|b| (fit(b, region), b)), |(fit, _)| *fit);
                out[i].1 = Some(match best {
                    Some((fit, book)) if fit >= 0.7 && words(&book.title) != words(&name) => Book {
                        confidence: round_to(0.75 * fit, 2),
                        isbn: None,
                        reason: format!("partly matches the text; {why}"),
                        ..book.clone()
                    },
                    _ => Book {
                        title: name.clone(),
                        confidence: 0.5,
                        isbn: None,
                        reason: format!("{why}; volume not legible"),
                        ..volumes[0].clone()
                    },
                });
            }
        }
        Ok(())
    }

    /// Compare everything unrecognised with one author's or series' books.
    ///
    /// `voters` are titles in this scene and `before` those from earlier scans;
    /// `enough` says whether the voters are convincing without the latter.
    fn apply(
        &self,
        label: &Label,
        voters: &[String],
        before: &[String],
        enough: bool,
        open: &BTreeMap<usize, Region>,
        out: &mut [Found],
    ) -> Result<()> {
        let (kind, value) = label;
        let docs = match kind {
            Kind::Series => self
                .library
                .get(&[("q", &format!("series_key:{value}")), ("limit", "100")])?,
            Kind::Author => self.library.get(&[("author", value), ("limit", "100")])?,
        };
        let books: Vec<Book> = books(&docs).filter(|b| labels(b).contains(label)).collect();
        let name = match kind {
            Kind::Author => value,
            Kind::Series => books
                .iter()
                .find_map(|b| series_name(b, value))
                .unwrap_or("a series"),
        };
        for (&i, region) in open {
            if out[i].1.is_some() {
                continue;
            }
            let best = first_max(books.iter().map(|b| (fit(b, region), b)), |(fit, _)| *fit);
            let Some((fit, book)) = best.filter(|(fit, _)| *fit >= 0.7) else {
                continue;
            };
            let title = words(&book.title);
            let others: Vec<&str> = voters
                .iter()
                .filter(|v| words(v) != title)
                .take(3)
                .map(String::as_str)
                .collect();
            let sure = |confidence: f64, basis: String| Book {
                confidence,
                isbn: None,
                basis,
                ..book.clone()
            };
            let partly = |why: String| Book {
                confidence: round_to(0.75 * fit, 2),
                isbn: None,
                reason: format!("partly matches the text; {why}"),
                ..book.clone()
            };
            out[i].1 = Some(if enough {
                let also = if others.is_empty() {
                    String::new()
                } else {
                    format!(" (also {})", others.join(", "))
                };
                let why = format!("{} books here fit {name}{also}", voters.len());
                if fit >= 0.9 && others.len() >= 2 {
                    sure(
                        round_to((0.6 + 0.05 * voters.len() as f64).min(0.9), 2),
                        why,
                    )
                } else {
                    partly(why)
                }
            } else {
                let this = bare(&book.title);
                let past: Vec<&str> = before
                    .iter()
                    .filter(|t| bare(t) != this)
                    .map(String::as_str)
                    .collect();
                let like = if past.is_empty() {
                    &others[..]
                } else {
                    &past[..past.len().min(3)]
                };
                let why = format!("fits {name}, like {} from earlier scans", like.join(", "));
                if fit >= 0.9
                    && self.recalled.contains_key(&identity(book))
                    && past.len() + others.len() >= 2
                {
                    sure(0.8, format!("already seen in an earlier scan; {why}"))
                } else {
                    partly(why)
                }
            });
        }
        Ok(())
    }

    // -- guessing

    fn guess(&self, found: &mut [Found], blanks: bool) -> Result<()> {
        self.rename(found)?;
        let sure: Vec<(Region, Book)> = found
            .iter()
            .filter_map(|(r, b)| Some((r.clone(), b.clone()?)))
            .collect();
        // A book of which only the series is known doesn't stand in the way of the first volume.
        let vague = |b: &Book| b.series.iter().any(|s| volume_unknown(b, &s.key));
        let mut taken: HashSet<String> = sure
            .iter()
            .filter(|(_, b)| !vague(b))
            .map(|(_, b)| b.key.clone())
            .collect();
        let is_word = |w: &str| self.library.is_word(w);
        // Gaps are judged by what was known before any of this guessing.
        let before = found.to_vec();
        let mut texts = self.texts(&before, &sure);
        for (i, (region, book)) in found.iter_mut().enumerate() {
            if book.as_ref().is_some_and(|b| !b.is_guess()) {
                continue;
            }
            let gaps = if region.isbn.is_none() {
                gaps(i, &before)
            } else {
                Vec::new()
            };
            if let Some(guess) = book {
                self.back_guess(guess, region, &gaps, &mut taken)?;
                continue;
            }
            let near = neighbours(region, &sure);
            // Not merely a patch of a book that is already known.
            let apart = !sure
                .iter()
                .any(|(r, _)| shared(region.straight(), r.straight()) > 0.3);
            if legible(&without_blurbs(region)) {
                // An author's series may stand on several shelves, so first those on this one.
                let (level, other): (Vec<_>, Vec<_>) = by_distance(region, &sure)
                    .into_iter()
                    .partition(|(r, _)| on_one_shelf(region.straight(), r.straight()));
                let elsewhere = |n: &&Book| other.iter().any(|(_, b)| std::ptr::eq(*b, *n));
                let known: Vec<&Book> = near.iter().copied().filter(elsewhere).collect();
                *book = self.by_volume(region, &level, &known, &taken)?;
                if book.is_none() {
                    *book = self.missing(&gaps, &taken, |gap, volumes| {
                        gap.by_text(volumes, &without_blurbs(region))
                    })?;
                } else if let Some((gap, b)) = wanted(&gaps, book) {
                    gap.back(b);
                }
                if book.is_none() {
                    *book = self.cut_off(region, &sure, &taken)?;
                }
                if book.is_none() {
                    let lines = without_blurbs(region);
                    let mut alike = self.misread(&*self.library, &lines, true)?;
                    if alike.is_none()
                        && let Some(backup) = &self.backup
                    {
                        alike = self.misread(&**backup, &lines, true)?;
                    }
                    // Books that go with those around them have more confidence.
                    let alike = alike.filter(|b| b.confidence > 0.0);
                    let seen = line_words(&lines);
                    // "DRAGONWATCH" is "Dragonwatch" rather than "Dragon Watch".
                    let exact = |b: &Book| {
                        let title = words(&b.title);
                        let same = title.iter().all(|w| seen.contains(w));
                        fuzz::ratio(&title.concat(), &seen.concat()) + f64::from(u8::from(same))
                    };
                    let better = |b: &Book| match &alike {
                        Some(a) => link(b, &near).0 >= 0.25 || exact(b) > exact(a),
                        None => true,
                    };
                    let by_text = match texts.remove(&i) {
                        Some(guess) => guess,
                        None => self.by_text(region, &near),
                    };
                    *book = by_text?.filter(better).or(alike);
                    if let Some((gap, b)) = wanted(&gaps, book) {
                        gap.back(b);
                    } else {
                        // A book that has nothing to do with those around it is less likely
                        // than the one missing between them, unless much of its text was read.
                        let missing = self
                            .missing(&gaps, &taken, |gap, vs| gap.by_order(vs, &lines, is_word))?;
                        let related = |b: &Book, m: &Book| !labels(b).is_disjoint(&labels(m));
                        if let Some(m) = missing
                            && !book.as_ref().is_some_and(|b| related(b, &m))
                        {
                            *book = Some(m);
                        }
                    }
                }
                if book.is_none() && apart && only_series(region, &near) {
                    *book = self.by_position(region, &sure, &taken)?;
                }
            } else if blanks && region.isbn.is_none() && apart {
                *book = self.missing(&gaps, &taken, |gap, volumes| {
                    gap.by_order(volumes, &[], is_word)
                })?;
                if book.is_none() {
                    *book = self.by_position(region, &sure, &taken)?;
                }
            }
            if let Some(guess) = book
                && let Some(gap) = gaps.iter().find(|gap| gap.vague(guess))
            {
                self.place(guess, region, gap, &mut taken)?;
            }
            taken.extend(book.as_ref().map(|b| b.key.clone()));
        }
        Ok(())
    }

    /// What `by_text` says of the books that are still unknown, by their place in `found`. It takes
    /// longest of all guessing, mostly waiting for cover pictures, and nearly every one of them gets
    /// that far, so several are done at a time. Only with a catalogue on this computer: a website may
    /// be asked only so much, and what it is asked first then matters.
    fn texts(
        &self,
        found: &[Found],
        sure: &[(Region, Book)],
    ) -> HashMap<usize, Result<Option<Book>>> {
        let mut texts = HashMap::new();
        if !self.library.quick() {
            return texts;
        }
        let open: Vec<usize> = (0..found.len())
            .filter(|&i| found[i].1.is_none() && legible(&without_blurbs(&found[i].0)))
            .collect();
        let look = |n: usize| {
            let region = &found[open[n]].0;
            self.by_text(region, &neighbours(region, sure))
        };
        // Covers come from a website, which should not get more requests at a time.
        let at_once = if self.covers {
            AT_ONCE
        } else {
            self.library.at_once()
        };
        together(open.len(), at_once, look, |n, guess| {
            texts.insert(open[n], guess);
            true
        });
        texts
    }

    /// Tell the later volumes of a series from the first, if that has the name of the series: every
    /// spine may show that, so a "first" volume just where #4 is missing is #4.
    fn rename(&self, found: &mut [Found]) -> Result<()> {
        let mut taken: HashSet<String> = found
            .iter()
            .filter_map(|(_, b)| Some(b.as_ref()?.key.clone()))
            .collect();
        let before = found.to_vec();
        for (i, (region, book)) in found.iter_mut().enumerate() {
            let Some(book) = book.as_mut().filter(|b| !b.is_guess()) else {
                continue;
            };
            if region.isbn.is_some() {
                continue;
            }
            let gaps = gaps(i, &before);
            if let Some(gap) = gaps.iter().find(|gap| gap.certain() && gap.vague(book)) {
                self.place(book, region, gap, &mut taken)?;
            }
        }
        Ok(())
    }

    /// The first book that `pick` finds among the volumes missing from some gap.
    fn missing(
        &self,
        gaps: &[Gap],
        taken: &HashSet<String>,
        pick: impl Fn(&Gap, &[Book]) -> Option<Book>,
    ) -> Result<Option<Book>> {
        for gap in gaps {
            let mut volumes = Vec::new();
            for &n in &gap.numbers {
                volumes.extend(self.volume(&gap.key, n, taken)?);
            }
            if let Some(book) = pick(gap, &volumes) {
                return Ok(Some(book));
            }
        }
        Ok(None)
    }

    /// Compare an earlier guess with the volumes missing where it stands.
    fn back_guess(
        &self,
        guess: &mut Book,
        region: &Region,
        gaps: &[Gap],
        taken: &mut HashSet<String>,
    ) -> Result<()> {
        if let Some(gap) = gaps.iter().find(|gap| gap.vague(guess)) {
            self.place(guess, region, gap, taken)?;
        } else if own_text(guess)
            && let Some(gap) = gaps.iter().find(|gap| gap.wants(guess))
        {
            gap.back(guess);
        }
        Ok(())
    }

    /// Replace a book of which only the series is known by the volume missing where it stands.
    fn place(
        &self,
        guess: &mut Book,
        region: &Region,
        gap: &Gap,
        taken: &mut HashSet<String>,
    ) -> Result<()> {
        let lines = without_blurbs(region);
        let others: HashSet<String> = taken.iter().filter(|k| **k != guess.key).cloned().collect();
        let found = self.missing(std::slice::from_ref(gap), &others, |gap, volumes| {
            let by_text = gap.by_text(volumes, &lines);
            by_text.or_else(|| {
                gap.by_order(volumes, &lines, |w| self.library.is_word(w))
                    .filter(|_| gap.sure())
            })
        })?;
        if let Some(found) = found {
            taken.insert(found.key.clone());
            *guess = found;
        }
        Ok(())
    }

    /// Other books in the same series, then by the same author.
    fn related(&self, book: &Book) -> Result<Vec<Book>> {
        let mut found = Vec::new();
        for s in book.series.iter().take(2) {
            found.extend(self.members(&s.key)?);
        }
        if let Some(author) = book.authors.first() {
            found.extend(books(
                &self.library.get(&[("author", author), ("limit", "60")])?,
            ));
        }
        Ok(found)
    }

    /// Like `link`, for earlier scans: worth less than a neighbour, more than a shared topic.
    fn recall_link(&self, book: &Book) -> (f64, String) {
        if self.recalled.contains_key(&identity(book)) {
            return (0.2, "already seen in an earlier scan".into());
        }
        let this = bare(&book.title);
        for label in labels(book).iter().rev() {
            // series first
            let mut past = self.past.get(label).into_iter().flatten();
            if let Some((_, title)) = past.find(|(bare, _)| **bare != this) {
                let kind = if label.0 == Kind::Series {
                    "series"
                } else {
                    "author"
                };
                return (
                    0.2,
                    format!("same {kind} as \"{title}\" from an earlier scan"),
                );
            }
        }
        (0.0, String::new())
    }

    /// A series (or its author) and a volume number say exactly which book.
    fn by_volume(
        &self,
        region: &Region,
        level: &[(&Region, &Book)],
        other: &[&Book],
        taken: &HashSet<String>,
    ) -> Result<Option<Book>> {
        let near = level.iter().map(|(_, b)| *b).chain(other.iter().copied());
        let seen = line_words(&without_blurbs(region));
        let mut numbers = numbered::numbers(region).into_iter();
        let (Some(number), None) = (numbers.next(), numbers.next()) else {
            return Ok(None);
        };
        let mut series: IndexMap<String, (String, String)> = IndexMap::new();
        for n in near {
            let surname: Vec<String> = n
                .authors
                .first()
                .and_then(|a| words(a).pop())
                .into_iter()
                .collect();
            for s in &n.series {
                if coverage(&words(&s.name), &seen) >= 0.75 || coverage(&surname, &seen) == 1.0 {
                    let place = format!(" (as is nearby \"{}\")", n.title);
                    series.insert(s.key.clone(), (s.name.clone(), place));
                }
            }
        }
        if series.is_empty() {
            // nothing nearby to go on; the spine may name its own series
            for line in &without_blurbs(region) {
                let ws: Vec<String> = words(&line.text)
                    .into_iter()
                    .filter(|w| !is_number(w, usize::MAX))
                    .collect();
                if ws
                    .iter()
                    .filter(|w| length(w) >= 4 && !is_stopword(w))
                    .count()
                    < 2
                {
                    continue;
                }
                for d in self
                    .library
                    .get(&[("q", &format!("series_name:\"{}\"", ws.join(" ")))])?
                    .iter()
                {
                    for (key, name) in strings(d, "series_key")
                        .into_iter()
                        .zip(strings(d, "series_name"))
                    {
                        if coverage(&words(&name), &ws) >= 0.9 {
                            series.insert(key, (name, String::new()));
                        }
                    }
                }
            }
        }
        // An author may have several series here, so one with room for this volume comes first: of
        // five books, no two can come after #4.
        let mut fitting = Vec::new();
        for (key, (name, place)) in &series {
            let volumes = self.members(key)?;
            let last = volumes.iter().filter_map(|b| position(b, key)).max();
            let wanted = |b: &Book| !taken.contains(&b.key) && position(b, key) == Some(number);
            if let Some(b) = volumes.into_iter().find(wanted) {
                let (before, after) = around(region, level, key);
                let room = before < number && after <= last.unwrap_or(number) - number;
                fitting.push((!room, b, name, place));
            }
        }
        if let Some((_, b, name, place)) = fitting.into_iter().min_by_key(|(full, ..)| *full) {
            return Ok(Some(Book {
                confidence: if place.is_empty() { 0.65 } else { 0.75 },
                isbn: None,
                reason: format!("spine shows volume {number} of {name}{place}"),
                ..b
            }));
        }
        Ok(None)
    }

    /// A book that shows its author and just the start of its title, if there are others by that
    /// author here: "SANDERSON / MIST" is "Mistborn".
    fn cut_off(
        &self,
        region: &Region,
        sure: &[(Region, Book)],
        taken: &HashSet<String>,
    ) -> Result<Option<Book>> {
        let seen = line_words(&without_blurbs(region));
        let around = by_distance(region, sure).into_iter();
        let around = around.filter(|(_, b)| own_text(b));
        for author in distinct(around.filter_map(|(_, b)| b.authors.first().cloned())) {
            let name = words(&author);
            let Some(surname) = name.last().filter(|n| length(n) >= 4) else {
                continue;
            };
            let least = if length(surname) >= 8 { 75.0 } else { 85.0 };
            if !seen.iter().any(|w| fuzz::ratio(w, surname) >= least) {
                continue;
            }
            // There has to be one other word, and no more.
            let of_name = |w: &String| name.iter().any(|n| fuzz::ratio(w, n) >= 60.0);
            let rest = seen
                .iter()
                .filter(|w| length(w) >= 3 && !is_stopword(w) && !of_name(w));
            let rest: Vec<&String> = rest.collect();
            let [start] = rest[..] else { continue };
            let letters = length(start);
            if letters < 4 || !is_alpha(start) {
                continue;
            }
            let fit = |b: &Book| {
                let first = words(&b.title).into_iter().find(|w| !is_stopword(w));
                let longer = first.filter(|w| length(w) > letters);
                longer.map_or(0.0, |w| {
                    fuzz::ratio(&w.chars().take(letters).collect::<String>(), start)
                })
            };
            let docs = self.library.get(&[("author", &author), ("limit", "100")])?;
            let fitting = counted(&docs)
                .map(|(b, editions)| (fit(&b), editions, b))
                .filter(|(fit, _, b)| *fit >= 75.0 && !taken.contains(&b.key));
            let best = first_max(fitting, |(fit, editions, _)| fit + (1.0 + editions).ln());
            if let Some((_, _, book)) = best {
                return Ok(Some(Book {
                    confidence: 0.5,
                    isbn: None,
                    reason: format!(
                        "partly matches the text; {author} is on it, and \"{start}\" is like the start of the title"
                    ),
                    ..book
                }));
            }
        }
        Ok(None)
    }

    fn by_text(&self, region: &Region, near: &[&Book]) -> Result<Option<Book>> {
        let lines = without_blurbs(region);
        if lines.is_empty() {
            return Ok(None);
        }
        let seen = line_words(&lines);
        for n in near {
            // A stray author or series name from the book next door.
            let mut known = words(&n.title);
            known.extend(names_on(n));
            if coverage(&seen, &known) >= 0.75 {
                return Ok(None);
            }
        }
        let mut pool = Vec::new();
        for n in near {
            pool.extend(self.related(n)?.into_iter().map(|b| (b, 0.0)));
        }
        pool.extend(self.recalled.values().map(|b| (b.clone(), 0.0)));
        // The least common words are usually the longest; one may be misread.
        let long: BTreeSet<&String> = seen
            .iter()
            .filter(|w| length(w) >= 5 && is_alpha(w))
            .collect();
        let mut longest: Vec<&str> = long.into_iter().map(String::as_str).collect();
        longest.sort_by_key(|w| Reverse(length(w)));
        longest.truncate(3);
        let two = &longest[..longest.len().min(2)];
        let mut searches = queries(&lines); // already cached
        searches.truncate(3);
        searches.push(two.join(" "));
        searches.extend(longest.first().map(|w| w.to_string()));
        let genre = genre(near);
        if !genre.is_empty() && !self.tired() {
            // The start of a word survives cut-offs and run-together text.
            for w in two {
                let begins = |letters: usize| {
                    let start: String = w.chars().take(letters).collect();
                    self.library
                        .get(&[("q", &format!("{start}*{genre}")), ("limit", "40")])
                };
                let docs = begins(5)?;
                pool.extend(counted(&docs));
                if docs.len() == 40 && length(w) >= 9 {
                    pool.extend(counted(&begins(7)?)); // too many to be sure it's among them
                }
            }
        }
        for q in distinct(searches) {
            if self.tired() {
                break;
            }
            pool.extend(counted(&self.library.get(&[("q", &q)])?));
        }
        let pool: IndexMap<String, (Book, f64)> =
            pool.into_iter().map(|b| (b.0.key.clone(), b)).collect();
        let mut options = Vec::new();
        for (b, editions) in pool.into_values() {
            let title = shown_title(&b.title, &seen);
            let text = likeness(&title, &b.authors, &lines);
            let (beside, before) = (link(&b, near), self.recall_link(&b));
            let (link, why) = if before.0 > beside.0 { before } else { beside };
            // With no neighbour to back it up, one matching word is just chance.
            let solid = words(&b.title)
                .iter()
                .filter(|w| length(w) >= 4 && !is_stopword(w))
                .count();
            // A shared subject is weaker backing than a shared author or series.
            let needed = if link == 0.0 {
                0.85
            } else if link >= 0.25 {
                0.55
            } else {
                0.75
            };
            if link < 0.25 && seen.iter().map(|w| length(w)).sum::<usize>() < 6 {
                continue;
            }
            if text < needed || (link == 0.0 && solid < 2) {
                continue;
            }
            let why = if why.is_empty() {
                why
            } else {
                format!("; {why}")
            };
            let confidence = round_to((0.55 * text + link).min(0.79), 2);
            // Among books that fit alike, the one with just this title, and then the best known.
            let exact = fuzz::ratio(&words(&title).concat(), &seen.concat()) / 100.0;
            let rank = confidence + 0.1 * exact + 0.01 * (1.0 + editions).ln();
            let book = Book {
                title,
                confidence,
                isbn: None,
                reason: format!("partly matches the text{why}"),
                ..b
            };
            options.push((rank, book));
        }
        options.sort_by(|(a, _), (b, _)| b.total_cmp(a));
        let options: Vec<Book> = options.into_iter().map(|(_, b)| b).collect();
        let Some(best) = options.first().map(|b| b.confidence) else {
            return Ok(None);
        };
        let mut close: Vec<Book> = options
            .into_iter()
            .filter(|b| (best - 0.08..=best).contains(&b.confidence))
            .take(4)
            .collect();
        if close.len() < 2 || !self.covers {
            return Ok(first_max(close, |b| b.confidence));
        }
        // Cover pictures are often of another edition, so colour only settles
        // near-ties: it moves a score by at most 0.05.
        for b in &mut close {
            let similar = alike(
                region.look.as_ref(),
                self.library.cover_look(b.cover).as_ref(),
            );
            if similar != 0.0 {
                b.confidence = round_to(
                    b.confidence + ((similar - 0.81) / 2.0).clamp(-0.05, 0.05),
                    2,
                );
                if similar >= 0.9 {
                    b.reason += "; cover colours are similar";
                }
            }
        }
        Ok(first_max(close, |b| b.confidence))
    }

    /// Compare what is still unclear with all books by the authors, and in the series, that stand
    /// around it. Those are so few that the text may be further off than if it could be any book:
    /// beside others by Rick Riordan, "FHE TIRAN'T CURSE" can only be "The Titan's Curse".
    fn kin(&self, found: &mut [Found]) -> Result<()> {
        // What the first round finds may be what the second needs.
        for _ in 0..2 {
            let known: Vec<(Region, Book)> = found
                .iter()
                .filter_map(|(r, b)| Some((r.clone(), b.clone().filter(own_text)?)))
                .collect();
            let settled = |b: &Book| {
                !b.is_guess()
                    || b.reason.starts_with("spine shows")
                    || b.reason.contains("best fit")
                    || b.reason.contains("would fit between")
                    || b.reason.contains("the name of a series")
            };
            let look = |i: usize| -> Result<Option<Book>> {
                let (region, book) = &found[i];
                if region.isbn.is_some() || book.as_ref().is_some_and(settled) {
                    return Ok(None);
                }
                let around: Vec<&Book> = by_distance(region, &known)
                    .into_iter()
                    .filter(|(r, _)| r.id != region.id)
                    .map(|(_, b)| b)
                    .collect();
                let old = book.as_ref().filter(|b| own_text(b));
                if old.is_some_and(|b| link(b, &around).0 >= 0.25) {
                    return Ok(None);
                }
                let texts = whole_texts(&without_blurbs(region));
                let least = old.map_or(0.0, |b| Kin::new(b.clone()).fit(&texts));
                let akin = self.akin(&texts, &around)?;
                Ok(akin.filter(|(fit, _)| *fit >= least).map(|(_, new)| new))
            };
            let better = all(found.len(), self.library.at_once(), look)?;
            if better.iter().all(Option::is_none) {
                break;
            }
            for ((_, book), new) in found.iter_mut().zip(better) {
                *book = new.or(book.take());
            }
        }
        Ok(())
    }

    /// The books by the author of one and in its series.
    fn shelf(&self, book: &Book) -> Result<Arc<Vec<Kin>>> {
        let series = book.series.iter().take(2).map(|s| s.key.clone());
        let name: Vec<String> = book
            .authors
            .first()
            .cloned()
            .into_iter()
            .chain(series)
            .collect();
        if let Some(shelf) = locked(&self.shelves).get(&name) {
            return Ok(shelf.clone());
        }
        let books = self.related(book)?.into_iter().filter(tells_volume);
        let shelf = Arc::new(books.map(Kin::new).collect::<Vec<_>>());
        locked(&self.shelves).insert(name, shelf.clone());
        Ok(shelf)
    }

    /// The one book by an author or in a series around a spine that its text looks like, and how
    /// much.
    fn akin(&self, texts: &[Vec<String>], around: &[&Book]) -> Result<Option<(f64, Book)>> {
        /// How many authors to go through, the nearest first.
        const AUTHORS: usize = 12;
        /// How well the text has to fit, and how much better than any other title.
        const LEAST: f64 = 103.0;
        const APART: f64 = 10.0;
        if texts.is_empty() {
            return Ok(None);
        }
        let mut near: IndexMap<&str, &Book> = IndexMap::new();
        for book in around {
            if let Some(author) = book.authors.first()
                && near.len() < AUTHORS
            {
                near.entry(author).or_insert(book);
            }
        }
        // "Fablehaven" would fit all spines of that set.
        let of_series: BTreeSet<String> = (around.iter().flat_map(|b| &b.series))
            .map(|s| bare(&s.name))
            .collect();
        let mut shelves = Vec::with_capacity(near.len());
        for book in near.values() {
            shelves.push((*book, self.shelf(book)?));
        }
        let fits = shelves.iter().flat_map(|(near, books)| {
            let books = books.iter();
            let books = books.filter(|kin| !of_series.contains(&bare(&kin.book.title)));
            books.map(|kin| (kin.fit(texts), &kin.book, *near))
        });
        let fits: Vec<(f64, &Book, &Book)> = fits.collect();
        let Some(&(fit, book, near)) = first_max(&fits, |(fit, ..)| *fit) else {
            return Ok(None);
        };
        let this = bare(&book.title);
        let rival = fits.iter().filter(|(_, b, _)| {
            let title = bare(&b.title);
            !title.contains(&this) && !this.contains(&title)
        });
        let rival = rival.map(|(fit, ..)| *fit).fold(0.0, f64::max);
        if fit < LEAST || fit - rival < APART {
            return Ok(None);
        }
        let (linked, why) = link(book, &[near]);
        let guess = Book {
            confidence: round_to((0.3 * fit / 100.0 + linked).min(0.7), 2),
            isbn: None,
            reason: format!("partly matches the text; {why}"),
            ..book.clone()
        };
        Ok(Some((fit, guess)))
    }

    /// A book whose title cannot be read: use series order, a volume number,
    /// and whether it looks like the book beside it.
    fn by_position(
        &self,
        region: &Region,
        sure: &[(Region, Book)],
        taken: &HashSet<String>,
    ) -> Result<Option<Book>> {
        let a = region.straight();
        let across = a[3] - a[1] >= a[2] - a[0]; // upright books have neighbours left and right
        let (lo, hi, s1, s2) = row::axes(across);
        let (thick, mid) = (a[hi] - a[lo], (a[lo] + a[hi]) / 2.0);
        let beside = |r: &Region| {
            let b = r.straight();
            overlap(a[s1], a[s2], b[s1], b[s2]) > 0.5
        };
        let row = sure.iter().filter(|(r, _)| beside(r));
        let place = |r: &Region| (r.straight()[lo] + r.straight()[hi]) / 2.0;
        let mut left: Vec<&(Region, Book)> = row.clone().filter(|(r, _)| place(r) < mid).collect();
        left.sort_by(|(p, _), (q, _)| place(q).total_cmp(&place(p)));
        let mut right: Vec<&(Region, Book)> = row.filter(|(r, _)| place(r) > mid).collect();
        right.sort_by(|(p, _), (q, _)| place(p).total_cmp(&place(q)));
        let gap_left = |r: &Region| a[lo] - r.straight()[hi];
        let gap_right = |r: &Region| r.straight()[lo] - a[hi];
        if left
            .first()
            .is_some_and(|(r, _)| gap_left(r) >= 3.0 * thick)
        {
            left.clear();
        }
        if right
            .first()
            .is_some_and(|(r, _)| gap_right(r) >= 3.0 * thick)
        {
            right.clear();
        }

        if let (Some((_, p)), Some((_, n))) = (left.first(), right.first()) {
            for s in &p.series {
                if position(n, &s.key).is_none() || whole(&s.position).is_none() {
                    continue;
                }
                return Ok(None); // what may be missing between them has been tried
            }
        }

        // The nearest book on either side that touches this one and is as thick.
        let mut beside = Vec::new();
        for (side, step) in [(&left, 1), (&right, -1)] {
            if let Some((r, _)) = side.first() {
                let gap = if step == 1 { gap_left(r) } else { gap_right(r) };
                let ratio = (r.straight()[hi] - r.straight()[lo]) / thick.max(1.0);
                if gap < 0.6 * thick && 0.5 < ratio && ratio < 2.0 {
                    beside.push((side, step, alike(region.look.as_ref(), r.look.as_ref())));
                }
            }
        }
        beside.sort_by(|x, y| y.2.total_cmp(&x.2));

        let seen = line_words(&without_blurbs(region));
        let numbers: HashSet<&String> = seen.iter().filter(|w| is_number(w, 2)).collect();
        for &(side, step, similar) in &beside {
            let near = &side[0].1;
            for s in &near.series {
                let Some(at) = whole(&s.position) else {
                    continue;
                };
                if numbers.len() == 1 {
                    let number = numbers.iter().find_map(|w| whole(w)).unwrap_or_default();
                    if let Some(book) = self.volume(&s.key, number, taken)? {
                        return Ok(Some(Book {
                            confidence: 0.5,
                            isbn: None,
                            reason: format!(
                                "spine shows only \"{number}\"; that volume of {} would suit nearby \"{}\"",
                                s.name, near.title
                            ),
                            ..book
                        }));
                    }
                    continue;
                }
                // Extend a run (#11, #12, ...) that was read, not guessed from its order, or a set with matching spines.
                let run = side
                    .get(1)
                    .is_some_and(|(_, b)| own_text(b) && position(b, &s.key) == Some(at - step));
                if across
                    && (run || similar >= LOOKALIKE)
                    && let Some(book) = self.volume(&s.key, at + step, taken)?
                {
                    let why = if run {
                        "continues the order of the books beside it"
                    } else {
                        "its colours match"
                    };
                    return Ok(Some(Book {
                        confidence: if run && similar >= LOOKALIKE {
                            0.45
                        } else {
                            0.35
                        },
                        isbn: None,
                        reason: format!(
                            "title not legible; next to \"{}\" ({} #{}) and {why}",
                            near.title, s.name, s.position
                        ),
                        ..book
                    }));
                }
            }
        }

        if let (Some((_, p)), Some((_, n))) = (left.first(), right.first())
            && let Some(author) = p.authors.first()
            && n.authors.first() == Some(author)
        {
            let another = |b: &Book| !taken.contains(&b.key) && b.authors.first() == Some(author);
            if let Some(book) = self.related(p)?.into_iter().find(another) {
                return Ok(Some(Book {
                    confidence: 0.15,
                    isbn: None,
                    reason: format!(
                        "title not legible; {author} is on both sides, and this is a well-known title"
                    ),
                    ..book
                }));
            }
        }
        if let Some((side, _, similar)) = beside.first()
            && *similar >= LOOKALIKE
            && numbers.is_empty()
        {
            let near = &side[0].1;
            return Ok(Some(Book {
                confidence: 0.3,
                isbn: None,
                reason: format!(
                    "title not legible; same colours as \"{}\" beside it, so perhaps another volume or copy",
                    near.title
                ),
                ..near.clone()
            }));
        }
        Ok(None)
    }

    /// Volume `number` of a series.
    fn volume(&self, key: &str, number: i64, taken: &HashSet<String>) -> Result<Option<Book>> {
        let mut volumes = self.members(key)?.into_iter();
        Ok(volumes.find(|b| !taken.contains(&b.key) && position(b, key) == Some(number)))
    }

    /// The books of a series.
    fn members(&self, key: &str) -> Result<Vec<Book>> {
        if key.starts_with(numbered::KEY) {
            let named = locked(&self.named);
            let set = named.values().flatten().find(|set| set.key == key);
            return Ok(set.map_or(Vec::new(), |set| set.volumes.values().cloned().collect()));
        }
        let q = format!("series_key:{key}");
        Ok(books(&self.library.get(&[("q", &q), ("limit", "60")])?).collect())
    }
}

/// Books with their numbers of editions.
fn counted(docs: &[serde_json::Value]) -> impl Iterator<Item = (Book, f64)> {
    let docs = docs.iter().filter(|d| title(d).is_some());
    docs.map(|d| (entry(d, 0.0), editions(d)))
}

/// Whether a book has at least a third of the editions of all books with its title.
fn stands_out(docs: &[serde_json::Value], book: &Book) -> bool {
    let name = |title: &str| bare(main_title(title).unwrap_or(title));
    let wanted = name(&book.title);
    let (mut own, mut others) = (0.0, 0.0);
    let mut seen = HashSet::new();
    for (b, n) in counted(docs).filter(|(b, _)| name(&b.title) == wanted) {
        if seen.insert(b.key.clone()) {
            *if by_same(&b, book) {
                &mut own
            } else {
                &mut others
            } += n.max(1.0);
        }
    }
    2.0 * own >= others
}

/// Whether two books share an author, whose name may be written in other ways.
fn by_same(a: &Book, b: &Book) -> bool {
    let names = |b: &Book| -> HashSet<String> {
        let names = b.authors.iter().flat_map(|a| words(a));
        names.filter(|w| length(w) >= 4).collect()
    };
    !names(a).is_disjoint(&names(b))
}

/// Whether two entries are one book that is spelled in two ways. Volumes differ in their numbers.
fn variant(a: &Close, b: &Close) -> bool {
    let digits = |c: &Close| -> String {
        c.book
            .title
            .chars()
            .filter(|c| digit(*c).is_some())
            .collect()
    };
    (a.fit.close - b.fit.close).abs() <= 6.0
        && fuzz::ratio(&bare(&a.book.title), &bare(&b.book.title)) >= 90.0
        && digits(a) == digits(b)
        && by_same(&a.book, &b.book)
}

/// Whether two catalogues' entries are one book.
fn same_book(a: &Book, b: &Book) -> bool {
    let title = |b: &Book| bare(main_title(&b.title).unwrap_or(&b.title));
    let surnames = |b: &Book| -> HashSet<String> {
        let authors = b.authors.iter().map(|a| words(a));
        authors.filter_map(|mut a| a.pop()).collect()
    };
    title(a) == title(b) && !surnames(a).is_disjoint(&surnames(b))
}

/// How well a book fits some lines, and how much of them it accounts for.
fn fits_text(book: &Book, lines: &[Line]) -> f64 {
    let fit = resemblance(&book.title, &book.authors, 0.0, lines);
    fit.map_or(0.0, |r| r.close + 20.0 * r.explained)
}

/// Whether the author of a book can be read on it.
fn signed(book: &Book, region: &Region) -> bool {
    by_author(book, &without_blurbs(region))
}

fn by_author(book: &Book, lines: &[Line]) -> bool {
    let fit = resemblance(&book.title, &book.authors, 0.0, lines);
    fit.is_some_and(|r| r.author)
}

fn from_backup(book: Book) -> Book {
    let more = if book.basis.is_empty() { "" } else { "; " };
    let basis = format!(
        "found on Hardcover, not on Open Library{more}{}",
        book.basis
    );
    Book { basis, ..book }
}

/// A book that a misread text may be from.
#[derive(Clone)]
struct Close {
    /// How well it fits, with something added for many editions: entries with mistakes in them,
    /// and lesser books of the same name, have few.
    rank: f64,
    editions: f64,
    fit: Resemblance,
    book: Book,
}

/// A word with digits that were read for letters put right, as in "JACK5ON". Those at its ends may
/// be volume numbers or dirt. None if there are none but digits.
fn lettered(word: &str) -> Option<String> {
    if is_alpha(word) {
        return Some(word.into());
    }
    let ends = |c: char| digit(c).is_some() || c == '_';
    let letter = |c: char| match c {
        '0' => 'o',
        '1' => 'i',
        '3' => 'e',
        '4' => 'a',
        '5' => 's',
        '6' => 'g',
        '7' => 't',
        '8' => 'b',
        c => c,
    };
    let word: String = word.trim_matches(ends).chars().map(letter).collect();
    Some(word).filter(|w| is_alpha(w))
}

/// Whether the text is the name of the author of some of these books rather than a title that is
/// this much like it: "JAANES PATTERSON" isn't "Japanese Pattern". For a guess it has to be more so.
fn is_name(docs: &[serde_json::Value], seen: &[String], alike: f64, guess: bool) -> bool {
    let run = seen.concat();
    let authors = docs.iter().flat_map(|d| strings(d, "author_name"));
    let names = authors.map(|a| words(&a)).filter(|name| name.len() >= 2);
    let mut fits = names.map(|mut name| {
        let straight = fuzz::ratio(&name.concat(), &run);
        name.rotate_right(1); // the surname first
        straight.max(fuzz::ratio(&name.concat(), &run))
    });
    fits.any(|fit| fit >= 80.0 && if guess { fit > alike } else { fit >= alike })
}

fn pattern(pattern: &str) -> Regex {
    Regex::new(pattern).expect("pattern is valid")
}

/// Python's `max(items, key=key)`: the first of equals.
fn first_max<T>(items: impl IntoIterator<Item = T>, key: impl Fn(&T) -> f64) -> Option<T> {
    items
        .into_iter()
        .reduce(|best, item| if key(&item) > key(&best) { item } else { best })
}

/// Up to `most` digits and nothing else.
fn is_number(word: &str, most: usize) -> bool {
    !word.is_empty() && length(word) <= most && word.chars().all(|c| digit(c).is_some())
}

/// A whole number: "3", but not "1.5" or "".
fn whole(text: &str) -> Option<i64> {
    let digits = text.chars().map(digit).collect::<Option<Vec<u32>>>()?;
    let number = digits
        .iter()
        .try_fold(0_i64, |n, &d| n.checked_mul(10)?.checked_add(d.into()));
    number.filter(|_| !digits.is_empty())
}

/// Which volume of this series a book is, if that is a whole number.
pub(crate) fn position(book: &Book, key: &str) -> Option<i64> {
    book.series
        .iter()
        .filter(|s| s.key == key)
        .find_map(|s| whole(&s.position))
}

fn series_name<'a>(book: &'a Book, key: &str) -> Option<&'a str> {
    book.series
        .iter()
        .find(|s| s.key == key)
        .map(|s| s.name.as_str())
}

/// The guess and the gap it would fill, if it is a volume missing from one of these.
fn wanted<'a>(gaps: &'a [Gap], book: &'a mut Option<Book>) -> Option<(&'a Gap, &'a mut Book)> {
    let book = book.as_mut()?;
    Some((gaps.iter().find(|gap| gap.wants(book))?, book))
}

fn volume_unknown(book: &Book, key: &str) -> bool {
    let title = words(&book.title);
    book.is_guess()
        && book
            .series
            .iter()
            .any(|s| s.key == key && words(&s.name) == title)
}

fn without_blurbs(region: &Region) -> Vec<Line> {
    blurbs::without_blurbs(&region.lines)
}

/// Whether a book accounts for words that were taken apart, and not for just a few of them:
/// KEEPEROFTHELOST is not "Lost" by a Keeper. Without an author it also takes a title of three
/// words or more, in the same order.
fn explains(book: &Book, region: &Region, parted: &[String]) -> bool {
    let title = words(&book.title);
    let known: Vec<String> = [title.clone(), words(&book.authors.join(" "))].concat();

    let all: usize = parted.iter().map(|w| length(w)).sum();
    let fits = |w: &&String| known.iter().any(|k| fuzz::ratio(w, k) >= 85.0);
    let explained: usize = parted.iter().filter(fits).map(|w| length(w)).sum();
    let read = line_words(&region.lines).concat();
    let in_order = || title.len() >= 3 && fuzz::partial_ratio(&title.concat(), &read) >= 85.0;
    explained as f64 >= 0.8 * all as f64 && (book.confidence >= 0.8 || in_order())
}

fn legible(lines: &[Line]) -> bool {
    line_words(lines)
        .iter()
        .any(|w| length(w) >= 4 && is_alpha(w))
}

fn letters_on(line: &Line) -> usize {
    words(&line.text).iter().map(|w| length(w)).sum()
}

fn longest_line(region: &Region) -> &Line {
    first_max(&region.lines, |l| length(&l.text) as f64).expect("a region being joined has text")
}

/// The words of a book's authors and series.
pub(crate) fn names_on(book: &Book) -> Vec<String> {
    book.authors
        .iter()
        .chain(book.series.iter().map(|s| &s.name))
        .flat_map(|name| words(name))
        .collect()
}

/// Lines that might each be a book of their own, with their places in the region.
fn parts(region: &Region, book: Option<&Book>) -> Vec<(usize, Region)> {
    if region.lines.len() < 2 || region.lines.iter().any(Line::vertical) || region.isbn.is_some() {
        return Vec::new();
    }
    let known: Option<Vec<String>> = book.map(|b| {
        [&b.title]
            .into_iter()
            .chain(&b.authors)
            .flat_map(|name| words(name))
            .collect()
    });
    let apart = |l: &Line| {
        let ws = words(&l.text);
        ws.len() >= 3
            && !known
                .as_ref()
                .is_some_and(|known| coverage(&ws, known) > 0.4)
    };
    let blurbs = blurbs::blurbs(&region.lines);
    let lines = region.lines.iter().take(8).enumerate();
    lines
        .filter(|(i, l)| !blurbs[*i] && apart(l))
        .map(|(i, l)| (i, region.child(l.bbox, vec![l.clone()])))
        .collect()
}

fn fit(book: &Book, region: &Region) -> f64 {
    let names: Vec<String> = book
        .authors
        .iter()
        .chain(book.series.iter().map(|s| &s.name))
        .cloned()
        .collect();
    likeness(&book.title, &names, &without_blurbs(region))
}

/// A book by an author who is on the shelf, for comparing with text that is hard to read.
struct Kin {
    book: Book,
    /// Its title without spaces, with and without what is often left out.
    titles: Vec<String>,
    names: Vec<String>,
}

impl Kin {
    fn new(book: Book) -> Kin {
        let forms = |title: &str| {
            let words = words(title);
            let skip = usize::from(words.len() > 1 && is_stopword(&words[0]));
            [words.concat(), words[skip..].concat()]
        };
        let names = names_on(&book);
        // Not "Joseph Brodsky" for "Joseph Brodsky: Selected Poems".
        let telling = |title: &&str| words(title).iter().any(|w| !names.contains(w));
        let main = main_title(&book.title).filter(telling);
        let main = main.into_iter().flat_map(forms);
        let titles = distinct(forms(&book.title).into_iter().chain(main));
        Kin {
            titles: titles.into_iter().filter(|t| length(t) >= 4).collect(),
            names,
            book,
        }
    }

    /// How much the title is like some text as a whole. 100 is about what chance can do among a few
    /// hundred titles; the shorter the text, the more alike it has to be.
    fn fit(&self, texts: &[Vec<String>]) -> f64 {
        let mut best = 0.0;
        for text in texts {
            let of_name = |w: &&String| {
                length(w) >= 4 && self.names.iter().any(|n| fuzz::ratio(w, n) >= 70.0)
            };
            let title: String = text.iter().filter(|w| !of_name(w)).cloned().collect();
            for text in [title, text.concat()].iter().filter(|t| length(t) >= 4) {
                for wanted in &self.titles {
                    let ratio = fuzz::ratio(wanted, text);
                    if ratio < 50.0 {
                        continue; // the rest takes longer, and can't make up for that
                    }
                    let (this, that) = (
                        fuzz::misreading(wanted, text),
                        fuzz::misreading(text, wanted),
                    );
                    let letters = length(wanted).min(length(text)) as f64;
                    let need = (100.0 - 3.0 * letters).clamp(58.0, 88.0);
                    best = f64::max(best, 50.0 * (ratio + this.min(that)) / need);
                }
            }
        }
        best
    }
}

/// The words of a text in the orders in which its lines may belong, and of each line that has most
/// of the letters by itself.
fn whole_texts(lines: &[Line]) -> Vec<Vec<String>> {
    let all: usize = lines.iter().map(letters_on).sum();
    if all < 4 {
        return Vec::new();
    }
    let turns =
        (0..lines.len()).map(|first| line_words(&[&lines[first..], &lines[..first]].concat()));
    let long = lines.iter().filter(|l| 2 * letters_on(l) > all);
    let long = long.map(|l| line_words(std::slice::from_ref(l)));
    turns.chain(long).collect()
}

/// Whether a title says more than which series the book is from, or who wrote it: "Maximum Ride,
/// Vol. 3" would fit all spines of a set, and "Joseph Brodsky" all books by him.
fn tells_volume(book: &Book) -> bool {
    let named = names_on(book);
    let title = words(&book.title);
    !title.iter().any(|w| is_number(w, 4))
        && !title.iter().all(|w| named.contains(w) || is_stopword(w))
}

/// What this book could have in common with others.
fn labels(book: &Book) -> BTreeSet<Label> {
    let nobody =
        |a: &str| ["anonymous", "various", "various authors"].contains(&a.to_lowercase().as_str());
    let authors = book
        .authors
        .iter()
        .take(2)
        .filter(|a| !nobody(a))
        .map(|a| (Kind::Author, a.clone()));
    book.series
        .iter()
        .map(|s| (Kind::Series, s.key.clone()))
        .chain(authors)
        .collect()
}

/// The four closest confirmed books, leaving out the far side of the scene.
fn neighbours<'a>(region: &Region, sure: &'a [(Region, Book)]) -> Vec<&'a Book> {
    // Guesses come on top, so that they don't push out anything surer.
    let mut known = 0;
    by_distance(region, sure)
        .into_iter()
        .map(|(_, b)| b)
        .take_while(|b| {
            known += usize::from(!b.is_guess());
            known <= 4
        })
        .collect()
}

/// Whether two boxes are level with each other along their length.
fn on_one_shelf(a: Rect, b: Rect) -> bool {
    let tall = (a[3] - a[1]) + (b[3] - b[1]) >= (a[2] - a[0]) + (b[2] - b[0]);
    let (_, _, s1, s2) = row::axes(tall);
    overlap(a[s1], a[s2], b[s1], b[s2]) > 0.4
}

/// How many books of a series stand before and after a spine on its shelf.
fn around(region: &Region, level: &[(&Region, &Book)], key: &str) -> (i64, i64) {
    let a = region.straight();
    let (lo, hi, ..) = row::axes(a[3] - a[1] >= a[2] - a[0]);
    let of_series = |b: &Book| b.series.iter().any(|s| s.key == key);
    let there = level.iter().filter(|(_, b)| of_series(b));
    let (mut before, mut after) = (0, 0);
    for (r, _) in there {
        let b = r.straight();
        if b[lo] + b[hi] < a[lo] + a[hi] {
            before += 1;
        } else {
            after += 1;
        }
    }
    (before, after)
}

/// The known books within reach with their places, nearest first.
fn by_distance<'a>(region: &Region, sure: &'a [(Region, Book)]) -> Vec<(&'a Region, &'a Book)> {
    let a = region.bbox;
    let gap = |b: Rect| {
        let (x, y) = (
            (b[0] - a[2]).max(a[0] - b[2]),
            (b[1] - a[3]).max(a[1] - b[3]),
        );
        x.max(0.0).hypot(y.max(0.0))
    };
    let spread = sure.iter().map(|(r, _)| r.bbox).fold(a, |s, b| {
        [
            s[0].min(b[0]),
            s[1].min(b[1]),
            s[2].max(b[2]),
            s[3].max(b[3]),
        ]
    });
    let reach = 0.6 * (spread[2] - spread[0]).hypot(spread[3] - spread[1]);
    let mut close: Vec<(f64, &Region, &Book)> =
        sure.iter().map(|(r, b)| (gap(r.bbox), r, b)).collect();
    close.sort_by(|(g, ..), (h, ..)| g.total_cmp(h));
    close
        .into_iter()
        .take_while(|(gap, ..)| *gap <= reach)
        .map(|(_, r, b)| (r, b))
        .collect()
}

/// Individual words from a book's subjects, minus uninformative ones.
fn topics(book: &Book) -> BTreeSet<String> {
    let telling = |w: &String| {
        w.len() >= 4 && w.bytes().all(|c| c.is_ascii_alphabetic()) && !DULL.contains(&w.as_str())
    };
    book.subjects
        .iter()
        .flat_map(|s| words(s))
        .filter(telling)
        .collect()
}

/// Search filter for the topics these books have most in common.
fn genre(near: &[&Book]) -> String {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for w in near.iter().flat_map(|b| topics(b)) {
        *counts.entry(w).or_default() += 1;
    }
    let mut top: Vec<(String, usize)> = counts.into_iter().collect();
    top.sort_by_key(|(_, n)| Reverse(*n));
    let top: Vec<String> = top.into_iter().take(6).map(|(w, _)| w).collect();
    if top.is_empty() {
        String::new()
    } else {
        format!(" subject:({})", top.join(" OR "))
    }
}

/// How strongly a candidate belongs beside these books, and why.
fn link(book: &Book, near: &[&Book]) -> (f64, String) {
    for n in near {
        if let Some(s) = book
            .series
            .iter()
            .find(|s| series_name(n, &s.key).is_some())
        {
            return (
                0.3,
                format!("same series as nearby \"{}\" ({})", n.title, s.name),
            );
        }
    }
    for n in near {
        if n.authors.first().is_some_and(|a| book.authors.contains(a)) {
            return (0.25, format!("same author as nearby \"{}\"", n.title));
        }
    }
    let mine = topics(book);
    for n in near {
        let shared: Vec<String> = mine.intersection(&topics(n)).cloned().collect();
        if shared.len() >= 2 || !book.subjects.is_disjoint(&n.subjects) {
            let list = if shared.is_empty() {
                String::new()
            } else {
                format!(" ({})", shared[..shared.len().min(4)].join(", "))
            };
            return (
                0.12,
                format!("similar subject to nearby \"{}\"{list}", n.title),
            );
        }
    }
    (0.0, String::new())
}

/// Whether the text is just a neighbour's series or author name.
fn only_series(region: &Region, near: &[&Book]) -> bool {
    let seen = line_words(&without_blurbs(region));
    near.iter()
        .any(|n| !n.series.is_empty() && coverage(&seen, &names_on(n)) >= 0.75)
}

/// Whether a book was recognised from its own text, and not from what stands beside it.
pub(crate) fn own_text(book: &Book) -> bool {
    !book.is_guess()
        || book.reason.starts_with("partly matches")
        || book.reason.starts_with("spine shows volume")
}

/// Raise guesses that stand beside other books of the same series, or
/// less so by the same author where Open Library lists no series.
///
/// Only books recognised from their own text count as support. A guess
/// made from its neighbours can gain from them, but not vouch for them.
pub(crate) fn reinforce(out: &mut [Found]) {
    let found = out.to_vec();
    let sets: Vec<IndexMap<&str, &str>> = found
        .iter()
        .map(|(_, b)| b.as_ref().map(sets).unwrap_or_default())
        .collect();
    let keys: BTreeSet<&str> = sets.iter().flat_map(|s| s.keys().copied()).collect();
    for key in keys {
        // In shelf order where Python has the arbitrary order of a set. That can only
        // matter if a title is there twice, for which copy counts as beside the others.
        let mut todo: BTreeSet<usize> = (0..found.len())
            .filter(|&i| sets[i].contains_key(key))
            .collect();
        while let Some(start) = todo.pop_first() {
            let (mut run, mut edge) = (BTreeSet::new(), vec![start]);
            while let Some(i) = edge.pop() {
                run.insert(i);
                let beside: Vec<usize> = todo
                    .iter()
                    .copied()
                    .filter(|&j| side_by_side(found[i].0.straight(), found[j].0.straight()))
                    .collect();
                todo.retain(|j| !beside.contains(j));
                edge.extend(beside);
            }
            let members = run
                .iter()
                .filter_map(|&j| Some((&found[j].0, found[j].1.as_ref()?)));
            let vouching: Vec<(&Region, &Book)> = members.filter(|(_, b)| own_text(b)).collect();
            for &i in &run {
                let (region, Some(book)) = &mut out[i] else {
                    continue;
                };
                let title = words(&book.title);
                let others: HashMap<&str, (&Region, &Book)> = vouching
                    .iter()
                    .filter(|(_, b)| words(&b.title) != title)
                    .map(|&(r, b)| (b.title.as_str(), (r, b)))
                    .collect();
                if !book.is_guess() || others.is_empty() {
                    continue;
                }
                let (link, step) = if book.series.is_empty() {
                    ("by", 0.04)
                } else {
                    ("from", 0.07)
                };
                let mut boost = step * others.len().min(3) as f64;
                let mut why = format!("beside {} other(s) {link} {}", others.len(), sets[i][key]);
                // Standing in volume order is evidence in its own right.
                let at = |r: &Region| (r.bbox[0] + r.bbox[2]) / 2.0;
                let in_order = |mine: i64, (r, b): &(&Region, &Book)| {
                    position(b, key).filter(|&v| v != 0).is_some_and(|v| {
                        (v - mine).abs() == 1
                            && (v > mine) == (at(r) > at(region))
                            && overlap(region.bbox[1], region.bbox[3], r.bbox[1], r.bbox[3]) > 0.4
                    })
                };
                if let Some(mine) = position(book, key).filter(|&n| n != 0)
                    && own_text(book)
                    && others.values().any(|other| in_order(mine, other))
                {
                    boost += 0.05;
                    why += ", in volume order";
                }
                let raised = round_to((book.confidence + boost).min(0.95), 2);
                let why = format!("{}; {why}", book.reason);
                if own_text(book) && others.len() >= 2 && raised >= 0.8 {
                    (book.confidence, book.reason, book.basis) = (raised, String::new(), why);
                } else {
                    (book.confidence, book.reason) = (raised.min(0.79), why);
                }
            }
        }
    }
}

/// The sets a book belongs to, with their names: its series, or else its author's books.
fn sets(book: &Book) -> IndexMap<&str, &str> {
    if book.series.is_empty() {
        return book
            .authors
            .iter()
            .take(1)
            .map(|a| (a.as_str(), a.as_str()))
            .collect();
    }
    book.series
        .iter()
        .map(|s| (s.key.as_str(), s.name.as_str()))
        .collect()
}

fn side_by_side(a: Rect, b: Rect) -> bool {
    let tall = (a[3] - a[1]) + (b[3] - b[1]) >= (a[2] - a[0]) + (b[2] - b[0]);
    let (lo, hi, s1, s2) = row::axes(tall);
    let thick = (a[hi] - a[lo]).max(b[hi] - b[lo]);
    let gap = a[lo].max(b[lo]) - a[hi].min(b[hi]);
    overlap(a[s1], a[s2], b[s1], b[s2]) > 0.4 && gap < 1.5 * thick
}
