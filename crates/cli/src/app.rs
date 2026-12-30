//! One run of the program: every source goes through here.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, mpsc};
use std::thread;

use anyhow::{Context, Result, bail, ensure};
use bookspotter_core::matching::{bare, identity};
use bookspotter_core::shelf::Shelved;
use bookspotter_core::{Book, Found, Look, Rect, Region, Tint, log};
use bookspotter_lookup::{
    Catalogue, CoverColours, Hardcover, LocalLibrary, Memory, OpenLibrary, SavedLookups, Scene,
    SecondLook,
};
use bookspotter_vision::{Closer, Reader, colour, files, images};
use opencv::core::{Mat, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, videoio};
use regex::Regex;

use crate::annotate::annotate;
use crate::live::Live;
use crate::output::{Results, small_photo};
use crate::review::{Review, fingerprint};
use crate::shelf::{marked, whole};

const IMAGE_EXTS: [&str; 9] = [
    "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "heic", "heif",
];
/// Videos scanned when found in a folder. One given by name can be of any kind.
const VIDEO_EXTS: [&str; 1] = ["mov"];

pub struct Options {
    pub output: Option<PathBuf>,
    pub annotate: Option<PathBuf>,
    pub review: Option<PathBuf>,
    pub interval: f64,
    pub detail: bool,
    pub no_guess: bool,
    pub no_memory: bool,
    pub no_window: bool,
    pub online: bool,
    pub verbose: bool,
}

/// Shared by the threads of live video, which each use a different part.
pub struct App {
    pub options: Options,
    pub reader: Mutex<Reader>,
    /// Set once a photo was read. The reader itself is mostly busy with the next photo.
    closer: OnceLock<Closer>,
    pub library: Arc<OpenLibrary>,
    pub second_look: Mutex<SecondLook>,
    pub results: Mutex<Results>,
    review: Option<Review>,
    errors: AtomicUsize,
    written: Mutex<HashSet<PathBuf>>,
}

/// A thread that failed has said so already; what it held is still sound.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Make things one after another, while the one before is used on another thread. They are used in
/// the order they are made, and at most one waits, as photos take a lot of memory.
fn overlapping<T: Send>(making: impl Iterator<Item = T>, using: impl FnMut(T) + Send) {
    let (sender, made) = mpsc::sync_channel(0);
    thread::scope(|scope| {
        scope.spawn(|| made.into_iter().for_each(using));
        for thing in making {
            if sender.send(thing).is_err() {
                break; // the other thread panicked, which the scope passes on
            }
        }
        drop(sender);
    });
}

fn sure(book: &Option<Book>) -> bool {
    book.as_ref().is_some_and(|b| !b.is_guess())
}

/// Whether a region found in a photo is the one that `moved` was made from.
fn came_from(found: &Region, moved: &Region) -> bool {
    let from = moved.ancestors.first();
    from.is_some_and(|id| found.id == *id || found.ancestors.contains(id))
}

/// What a book on a shelf was taken for in each photo by itself.
fn answers<'a>(book: &Shelved, seen: &'a [Vec<Found>]) -> Vec<&'a Found> {
    let mut answers = Vec::new();
    for region in std::iter::once(&book.region).chain(&book.others) {
        let of = seen
            .iter()
            .flatten()
            .filter(|(found, _)| came_from(found, region));
        // Several, if it turned out to be several books. Those are told apart again later.
        if let [one] = of.collect::<Vec<_>>()[..] {
            answers.push(one);
        }
    }
    answers
}

/// The surest of the books that photos gave for one place, and how it was read there. Photos that
/// agree make each other surer.
fn surest<'a>(answers: &[&'a Found]) -> Option<(&'a Region, &'a Book)> {
    let known: Vec<(&Region, &Book)> = answers
        .iter()
        .filter(|(_, book)| sure(book))
        .filter_map(|(region, book)| Some((region, book.as_ref()?)))
        .collect();
    let score = |book: &Book| {
        let name = identity(book);
        let agree = known.iter().filter(|(_, b)| identity(b) == name).count();
        book.confidence + 0.1 * agree as f64
    };
    // The last of equals is taken, so the sharpest photo has to come last.
    let last = known.iter().rev();
    last.max_by(|a, b| score(a.1).total_cmp(&score(b.1)))
        .copied()
}

/// The books of a shelf, with those that aren't sure as another photo shows them. `ids` are those
/// of the regions that `others` are readings of. None if that changes nothing.
fn other_readings(
    found: &[Found],
    ids: &[u64],
    others: &[Vec<Region>],
    turn: usize,
) -> Option<Vec<Found>> {
    let mut changed = false;
    let trial = found.iter().map(|(region, book)| {
        if book.as_ref().is_some_and(|b| !b.is_guess()) {
            return (region.clone(), book.clone());
        }
        let place = ids.iter().position(|id| *id == region.id);
        let other = place.and_then(|i| others[i].get(turn));
        let mut region = region.clone();
        if let Some(other) = other.filter(|o| !o.lines.is_empty() && o.lines != region.lines) {
            region.lines = other.lines.clone();
            changed = true;
        }
        (region, None)
    });
    let trial = trial.collect();
    changed.then_some(trial)
}

/// Take over what became clearer in a trial with other readings: books that are sure now, and
/// better guesses.
fn keep_better(found: &mut [Found], trial: Vec<Found>) {
    for (region, book) in trial {
        let Some(book) = book else { continue };
        let Some(i) = found.iter().position(|(r, _)| r.id == region.id) else {
            continue;
        };
        let better = match &found[i].1 {
            Some(old) if !old.is_guess() => false,
            _ if !book.is_guess() => true,
            old => {
                // A guess may only fit here as this trial had something else at another place.
                let name = identity(&book);
                let elsewhere = |(r, b): &Found| {
                    r.id != region.id && b.as_ref().is_some_and(|b| identity(b) == name)
                };
                old.as_ref().is_none_or(|o| o.confidence < book.confidence)
                    && !found.iter().any(elsewhere)
            }
        };
        if better {
            found[i] = (region, Some(book));
        }
    }
}

/// Take over what other readings of the same spines say, each tried by itself. With more readings
/// there are more chances for one to look like some other book, so a short title only counts as sure
/// if several agree on it, and a series' name, which all its spines may show, never does.
fn keep_agreed(found: &mut [Found], mut trials: Vec<Vec<Found>>) {
    let title = |book: &Option<Book>| book.as_ref().map(|b| bare(&b.title));
    let mut names: HashMap<u64, Vec<String>> = HashMap::new();
    let mut series: HashSet<String> = HashSet::new();
    for (region, book) in found.iter().chain(trials.iter().flatten()) {
        names.entry(region.id).or_default().extend(title(book));
        series.extend(book.iter().flat_map(|b| &b.series).map(|s| bare(&s.name)));
    }
    for (region, book) in trials.iter_mut().flatten() {
        let Some(name) = title(book) else { continue };
        let agree = names[&region.id].iter().filter(|n| **n == name).count();
        let letters = match agree {
            0 | 1 => 10,
            2 => 6,
            _ => 0,
        };
        if let Some(book) = book.as_mut().filter(|b| !b.is_guess())
            && (series.contains(&name) || name.chars().count() < letters)
        {
            let why = if series.contains(&name) {
                "this may only be the name of its series"
            } else {
                "not every reading of it agrees"
            };
            book.confidence = book.confidence.min(0.6);
            book.reason = format!("partly matches the text; {why}");
            (book.basis, book.isbn) = (String::new(), None);
        }
    }
    for trial in trials {
        keep_better(found, trial);
    }
}

/// Take over guesses that are better than what is there. Only the book is taken, not the region.
fn keep_guesses(found: &mut [Found], guesses: Vec<Found>) {
    let regions: Vec<Region> = found.iter().map(|(r, _)| r.clone()).collect();
    keep_better(found, guesses);
    for ((region, _), before) in found.iter_mut().zip(regions) {
        *region = before;
    }
}

struct Covers;

impl CoverColours for Covers {
    fn colours(&self, picture: &[u8]) -> Option<(Look, Tint)> {
        let image = images::decode(picture)?;
        Some((
            colour::colours(&image, None).ok()??,
            colour::tint(&image, None).ok()??,
        ))
    }
}

struct Picture<'a> {
    reader: &'a Mutex<Reader>,
    image: &'a Mat,
    detail: bool,
}

impl Scene for Picture<'_> {
    fn zoom(&self, bbox: Rect, lean: f64) -> Vec<String> {
        lock(self.reader)
            .zoom(self.image, bbox, lean, self.detail)
            .unwrap_or_else(|e| {
                log(format!("  could not reread a spine: {e:#}"));
                Vec::new()
            })
    }

    fn tint(&self, bbox: Rect, lean: f64) -> Option<Tint> {
        colour::tint_of(self.image, bbox, lean).ok().flatten()
    }
}

/// The address to give Open Library: empty if there is none, or it isn't one.
fn contact_email(setting: Option<String>) -> String {
    static EMAIL: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^[!-~]+@[!-~]+\.[!-~]+$").unwrap());
    let email = setting.unwrap_or_default().trim().to_owned();
    if !email.is_empty() && !EMAIL.is_match(&email) {
        log("Ignoring OPENLIBRARY_EMAIL, which is not an email address; lookups will be slower.");
        return String::new();
    }
    email
}

/// The answers saved from earlier lookups.
pub fn saved_lookups() -> Arc<SavedLookups> {
    Arc::new(SavedLookups::open(
        &files::cache_dir().join("lookups.sqlite"),
    ))
}

fn announce(name: &str, local: &LocalLibrary) {
    let (books, date) = (local.books() as f64 / 1e6, local.date());
    log(format!(
        "Using the copy of {name} on this computer: {books:.1} million books, from {date}."
    ));
}

/// Hardcover: the copy on this computer if there is one, unless told to go online. None if there
/// is no token for that.
fn hardcover(saved: Arc<SavedLookups>, online: bool) -> Option<Hardcover> {
    let token = std::env::var("HARDCOVER_TOKEN").unwrap_or_default();
    let folder = files::cache_dir().join(LocalLibrary::HARDCOVER_FOLDER);
    let local = (!online).then(|| LocalLibrary::open_as("Hardcover", &folder));
    let local = local.flatten();
    match &local {
        Some(local) => announce("Hardcover", local),
        None if token.trim().is_empty() => {
            log(
                "Using Open Library only; set HARDCOVER_TOKEN to try Hardcover for books it lacks (see README).",
            );
            return None;
        }
        None => {}
    }
    Some(Hardcover::new(&token, Some(saved)).with_local(local))
}

/// Open Library: the copy on this computer if there is one, unless told to go online.
pub fn open_library(saved: Arc<SavedLookups>, online: bool) -> OpenLibrary {
    let email = contact_email(std::env::var("OPENLIBRARY_EMAIL").ok());
    let local = if online {
        None
    } else {
        LocalLibrary::open(&files::cache_dir().join(LocalLibrary::FOLDER))
    };
    if let Some(local) = &local {
        announce("Open Library", local);
    }
    OpenLibrary::new(Some(saved), &email, Some(Arc::new(Covers))).with_local(local)
}

impl App {
    pub fn new(options: Options) -> Result<App> {
        let review = options.review.as_deref().map(Review::open).transpose()?;
        let reader = Reader::new(&crate::trained_model())?;
        let cache = files::cache_dir();
        let saved = saved_lookups();
        let library = Arc::new(open_library(saved.clone(), options.online));
        let backup = hardcover(saved, options.online).map(|h| Arc::new(h) as Arc<dyn Catalogue>);
        // Goes on while the first picture is read.
        let catalogues = [Some(library.clone() as Arc<dyn Catalogue>), backup.clone()];
        thread::spawn(move || catalogues.iter().flatten().for_each(|c| c.prepare()));
        let memory =
            (!options.no_memory).then(|| Arc::new(Memory::open(cache.join("library.json"))));
        let count = memory.as_ref().map_or(0, |m| m.books().len());
        if count > 0 {
            log(format!("Remembering {count} book(s) from earlier scans."));
        }
        let second_look =
            SecondLook::new(library.clone(), !options.no_guess, memory.clone(), backup);
        let results = Results::new(options.output.clone(), memory);
        Ok(App {
            options,
            reader: Mutex::new(reader),
            closer: OnceLock::new(),
            library,
            second_look: Mutex::new(second_look),
            results: Mutex::new(results),
            review,
            errors: AtomicUsize::new(0),
            written: Mutex::new(HashSet::new()),
        })
    }

    pub fn errors(&self) -> usize {
        self.errors.load(Ordering::Relaxed)
    }

    pub fn count_error(&self) {
        self.errors.fetch_add(1, Ordering::Relaxed);
    }

    /// Find out which books the regions read in an image are, and add them to the results.
    fn look_up(
        &self,
        image: &Mat,
        regions: Vec<Region>,
        source: &str,
        detail: bool,
        still: bool,
    ) -> Result<Vec<Found>> {
        let found = self.identify(image, regions, source, still, true)?;
        let mut found = self.look_again(image, found, source, detail);
        if still
            && detail
            && let Err(e) = self.look_closer(image, &mut found, source)
        {
            self.count_error();
            log(format!("  could not look closer at some spines: {e:#}"));
        }
        self.report_books(&found, source)?;
        Ok(found)
    }

    /// Read the spines that are still unsure in other ways, and try each with the books around it.
    /// Only with a catalogue on this computer, as it takes many lookups.
    fn look_closer(&self, image: &Mat, found: &mut [Found], source: &str) -> Result<()> {
        let (Some(closer), Some(_)) = (self.closer.get(), self.library.local()) else {
            return Ok(());
        };
        let open = found.iter().filter(|(r, b)| !sure(b) && r.isbn.is_none());
        let open: Vec<Region> = open.map(|(r, _)| r.clone()).collect();
        if open.is_empty() {
            return Ok(());
        }
        let ids: Vec<u64> = open.iter().map(|r| r.id).collect();
        let others = closer.read(image, &open)?;
        let turns = others.iter().map(Vec::len).max().unwrap_or(0);
        let trials: Vec<Vec<Found>> = thread::scope(|scope| {
            let trials = (0..turns).filter_map(|turn| other_readings(found, &ids, &others, turn));
            let threads: Vec<_> = trials
                .map(|trial| {
                    let mut second_look = lock(&self.second_look).sibling();
                    scope.spawn(move || -> Result<Vec<Found>> {
                        let (known, left): (Vec<_>, Vec<_>) =
                            trial.into_iter().partition(|(_, b)| sure(b));
                        let left = left.into_iter().map(|(r, _)| r).collect();
                        let mut trial = self.identify(image, left, source, false, false)?;
                        trial.extend(known);
                        Ok(second_look.look(&trial, true, None)?)
                    })
                })
                .collect();
            let done = threads
                .into_iter()
                .map(|t| t.join().expect("a trial panicked"));
            done.collect::<Result<_>>()
        })?;
        keep_agreed(found, trials);
        Ok(())
    }

    fn report_books(&self, found: &[Found], source: &str) -> Result<()> {
        for (region, book) in found {
            if let Some(book) = book {
                lock(&self.results).add(book, source)?;
            } else if self.options.verbose && !region.text().is_empty() {
                log(format!("  no match ({source}): {}", region.text()));
            }
        }
        Ok(())
    }

    /// Look up the text of each region by itself. `report` says whether to add the books to the
    /// results as they arrive.
    fn identify(
        &self,
        image: &Mat,
        regions: Vec<Region>,
        source: &str,
        still: bool,
        report: bool,
    ) -> Result<Vec<Found>> {
        let count = regions
            .iter()
            .filter(|r| !r.lines.is_empty() || r.isbn.is_some())
            .count();
        if still && let Some(warning) = small_photo(image.rows(), image.cols(), source, count) {
            log(warning);
        }
        if count > 15 && self.library.local().is_none() {
            log(format!(
                "{source}: looking up {count} pieces of text; this may take a few minutes"
            ));
        }
        // On a full shelf, books vouching for each other does more than persistence.
        let tries = if count <= 15 { 6 } else { 3 };
        let wanted: Vec<(&Region, usize)> = regions.iter().map(|r| (r, tries)).collect();
        let mut books: Vec<Option<Book>> = Vec::with_capacity(regions.len());
        let mut saved = Ok(());
        // Reported as they arrive, so that stopping a long scan loses nothing.
        self.library.identify_each(&wanted, &mut |i, answer| {
            let book = answer.unwrap_or_else(|e| {
                self.count_error();
                log(format!(
                    "  lookup failed for \"{}\": {e}",
                    regions[i].text()
                ));
                None
            });
            if let (Some(book), true, true) = (&book, report, saved.is_ok()) {
                saved = lock(&self.results).add(book, source);
            }
            books.push(book);
        });
        saved?;
        Ok(regions.into_iter().zip(books).collect())
    }

    /// Let the books in an image help to recognise each other.
    fn look_again(&self, image: &Mat, found: Vec<Found>, source: &str, detail: bool) -> Vec<Found> {
        let read = found.iter().filter(|(r, _)| !r.lines.is_empty());
        let (known, left): (Vec<&Found>, Vec<&Found>) = read.partition(|(_, b)| b.is_some());
        if known.len() + left.len() > 15 {
            log(format!(
                "{source}: taking a second look at the {} unrecognised",
                left.len()
            ));
        }
        let scene = Picture {
            reader: &self.reader,
            image,
            detail,
        };
        match lock(&self.second_look).look(&found, true, Some(&scene)) {
            Ok(better) => better,
            Err(e) => {
                self.count_error();
                log(format!("  could not finish guessing: {e}"));
                found
            }
        }
    }

    /// Find out which books are on a shelf. `seen` has what was found in each photo by itself.
    fn look_up_shelf(
        &self,
        picture: &Mat,
        books: Vec<Shelved>,
        seen: &[Vec<Found>],
        name: &str,
    ) -> Result<Vec<Found>> {
        // The text of the photos together may tell what none of them does.
        let together: Vec<Option<Region>> = books.iter().map(Shelved::together).collect();
        let known: Vec<Vec<&Found>> = books.iter().map(|b| answers(b, seen)).collect();
        let open: Vec<usize> = (0..books.len())
            .filter(|&i| together[i].is_some() && known[i].iter().all(|(_, b)| !sure(b)))
            .collect();
        let regions = open.iter().filter_map(|&i| together[i].clone()).collect();
        let joined = self.identify(picture, regions, name, false, false)?;

        let mut shelf: Vec<Found> = Vec::with_capacity(books.len());
        let mut readings: Vec<Vec<Region>> = Vec::with_capacity(books.len());
        for (i, book) in books.into_iter().enumerate() {
            let all: Vec<Region> = std::iter::once(book.region.clone())
                .chain(book.others)
                .collect();
            let mut region = book.region;
            let mut answer = None;
            if let Some((reading, book)) = surest(&known[i]) {
                // As it was read in the photo that tells which book it is
                if let Some(from) = all.iter().find(|r| came_from(reading, r)) {
                    region.lines = from.lines.clone();
                }
                answer = Some(book.clone());
            } else if let Some(k) = open.iter().position(|&o| o == i)
                && let (joined, Some(book)) = &joined[k]
            {
                region.lines = joined.lines.clone();
                answer = Some(book.clone());
            }
            shelf.push((region, answer));
            readings.push(all.into_iter().chain(together[i].clone()).collect());
        }
        let ids: Vec<u64> = shelf.iter().map(|(r, _)| r.id).collect();
        let mut found = self.look_again(picture, shelf, name, true);
        // What is still unsure is tried as other photos show it, now beside books that are known.
        for turn in 0..readings.iter().map(Vec::len).max().unwrap_or(0) {
            if let Some(trial) = other_readings(&found, &ids, &readings, turn) {
                let trial = self.look_again(picture, trial, name, true);
                keep_better(&mut found, trial);
            }
        }
        // Then the guesses made in single photos, where they are better.
        let guesses = ids.iter().zip(&known).flat_map(|(id, known)| {
            let place = |book: &Book| {
                let mut region = Region::new([0.0; 4], Vec::new());
                region.id = *id;
                (region, Some(book.clone()))
            };
            known.iter().filter_map(move |(_, b)| b.as_ref().map(place))
        });
        let guesses: Vec<Found> = guesses.collect();
        keep_guesses(&mut found, guesses);
        self.report_books(&found, name)?;
        Ok(found)
    }

    fn read(&self, photo: &Photo) -> Result<(Mat, Vec<Region>)> {
        let image = images::load_image(&photo.place)?;
        let mut reader = lock(&self.reader);
        let regions = reader.read(&image, true)?;
        if self.closer.get().is_none() {
            let _ = self.closer.set(reader.closer()?);
        }
        Ok((image, regions))
    }

    /// Lookups mostly wait for websites, so each photo's are made while the next photo is read.
    fn photos(&self, photos: &[Photo]) {
        let read = photos.iter().filter_map(|photo| {
            let (image, regions) = self.read(photo).map_err(|e| self.report(e)).ok()?;
            Some((photo, image, regions))
        });
        overlapping(read, |(photo, image, regions)| {
            if let Err(e) = self.photo(&image, regions, photo) {
                self.report(e);
            }
        });
    }

    fn photo(&self, image: &Mat, regions: Vec<Region>, photo: &Photo) -> Result<()> {
        let name = photo.name.as_str();
        let found = self.look_up(image, regions, name, true, true)?;
        if let Some(review) = &self.review {
            review.add(&photo.id()?, name, image, &found)?;
        }
        self.finish(name, image, &found)
    }

    /// Say so if there are no books in a picture, and save a copy with those that there are.
    fn finish(&self, name: &str, image: &Mat, found: &[Found]) -> Result<()> {
        if found.iter().all(|(_, b)| b.is_none()) {
            log(format!(
                "{name}: no books identified ({} candidate(s), use -v for the text read)",
                found.len()
            ));
        }
        if self.options.annotate.is_some() {
            let stem = Path::new(name).file_stem().unwrap_or_default();
            self.save_picture(&stem.to_string_lossy(), "_books", &annotate(image, found)?)?;
        }
        Ok(())
    }

    /// Save a picture in the folder for them, if there is one, under a name that is still free.
    fn save_picture(&self, stem: &str, kind: &str, picture: &Mat) -> Result<()> {
        let Some(folder) = &self.options.annotate else {
            return Ok(());
        };
        std::fs::create_dir_all(folder)?;
        let mut target = folder.join(format!("{stem}{kind}.jpg"));
        let mut written = lock(&self.written);
        let mut n = 2;
        while written.contains(&target) {
            target = folder.join(format!("{stem}{kind}_{n}.jpg"));
            n += 1;
        }
        written.insert(target.clone());
        let done = imgcodecs::imwrite(&target, picture, &Vector::new())?;
        ensure!(done, "could not write {}", target.display());
        Ok(())
    }

    /// Several photos of one bookshelf give one picture of it, in which each book is once. Photos
    /// that don't fit with the others are scanned by themselves.
    fn shelf(&self, shelf: &Shelf) -> Result<()> {
        let name = shelf.name.as_str();
        let (mut photos, mut read) = (Vec::new(), Vec::new());
        for photo in &shelf.photos {
            log(format!("{name}: reading {}", photo.name));
            let look = || self.read(photo);
            match look() {
                Ok(seen) => {
                    photos.push(photo);
                    read.push(seen);
                }
                Err(e) => self.report(e),
            }
        }
        let whole = whole(&read)?;
        let left = match &whole {
            Some(whole) => whole.left.clone(),
            None => (0..photos.len()).collect(),
        };
        if let Some(whole) = whole {
            let fitted: Vec<&&Photo> = (0..photos.len())
                .filter(|i| !left.contains(i))
                .map(|i| &photos[i])
                .collect();
            let several = whole.books.iter().filter(|b| !b.others.is_empty()).count();
            log(format!(
                "{name}: put {} photos together; of {} outlines, {several} are in more than one",
                fitted.len(),
                whole.books.len()
            ));
            self.save_picture(name, "_shelf", &whole.picture)?;
            let mut seen = Vec::new();
            for (i, (image, regions)) in read.iter().enumerate() {
                if !left.contains(&i) {
                    let (regions, photo) = (regions.clone(), photos[i].name.as_str());
                    let found = self.identify(image, regions, photo, true, false)?;
                    seen.push(self.look_again(image, found, photo, true));
                }
            }
            let found = self.look_up_shelf(&whole.picture, whole.books, &seen, name)?;
            if let Some(review) = &self.review {
                let ids: Vec<String> = fitted.iter().map(|p| p.id()).collect::<Result<_>>()?;
                let id = fingerprint(ids.join(" ").as_bytes());
                review.add(&id, name, &whole.picture, &found)?;
            }
            self.finish(&format!("{name}_shelf.jpg"), &whole.picture, &found)?;
        }
        for i in left {
            if photos.len() > 1 {
                log(format!(
                    "{name}: {} shows too little of what the other photos do, so it is scanned by itself",
                    photos[i].name
                ));
            }
            let (image, regions) = &mut read[i];
            if let Err(e) = self.photo(image, std::mem::take(regions), photos[i]) {
                self.report(e);
            }
        }
        Ok(())
    }

    fn report(&self, e: anyhow::Error) {
        self.count_error();
        log(format!("error: {e:#}"));
    }

    fn video_file(&self, path: &Path) -> Result<()> {
        let shown = path.display();
        let mut video = videoio::VideoCapture::from_file(path, videoio::CAP_ANY)?;
        ensure!(video.is_opened()?, "cannot open video: {shown}");
        let fps = match video.get(videoio::CAP_PROP_FPS)? {
            0.0 => 30.0,
            fps => fps,
        };
        let step = ((fps * self.options.interval).round_ties_even() as u64).max(1);
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        // For review: which frames are whose, and the books already queued from this video.
        let id = fingerprint(format!("{name} {}", std::fs::metadata(path)?.len()).as_bytes());
        let mut queued = HashSet::new();
        if let Some(review) = &self.review {
            review.drop_film(&id)?;
        }
        let mut n = 0;
        while video.grab()? {
            if n % step == 0 {
                let mut frame = Mat::default();
                if video.retrieve(&mut frame, 0)? {
                    let t = (n as f64 / fps) as u64;
                    let detail = self.options.detail;
                    let regions = lock(&self.reader).read(&frame, detail)?;
                    let place = format!("{name}@{}:{:02}", t / 60, t % 60);
                    let found = self.look_up(&frame, regions, &place, detail, false)?;
                    if let Some(review) = &self.review {
                        // A book is in many frames; seeing it once is enough.
                        let new = |(_, book): &&Found| {
                            book.as_ref().is_some_and(|b| queued.insert(identity(b)))
                        };
                        let new: Vec<&Found> = found.iter().filter(new).collect();
                        if !new.is_empty() {
                            review.add(&format!("{id}-{n}"), &place, &frame, new)?;
                        }
                    }
                }
            }
            n += 1;
        }
        ensure!(n > 0, "no readable frames in {shown}");
        Ok(())
    }
}

fn has_extension(path: &Path, known: &[&str]) -> bool {
    let ext = path.extension().unwrap_or_default().to_string_lossy();
    known.contains(&ext.to_lowercase().as_str())
}

fn is_image(path: &Path) -> bool {
    has_extension(path, &IMAGE_EXTS)
}

fn is_video(path: &Path) -> bool {
    has_extension(path, &VIDEO_EXTS)
}

/// Where a camera or stream is found.
#[derive(Clone, Debug)]
pub enum Source {
    Camera(i32),
    Stream(String),
}

/// An image file or address, and what to call it.
#[derive(Debug, PartialEq)]
struct Photo {
    place: String,
    name: String,
}

impl Photo {
    fn file(path: &Path) -> Photo {
        Photo {
            place: path.to_string_lossy().into_owned(),
            name: file_name(path),
        }
    }

    /// Stays the same if the file is moved or renamed.
    fn id(&self) -> Result<String> {
        Ok(if self.place.contains("://") {
            fingerprint(self.place.as_bytes())
        } else {
            fingerprint(&std::fs::read(&self.place)?)
        })
    }
}

fn file_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default();
    name.to_string_lossy().into_owned()
}

/// Photos of one bookshelf.
#[derive(Debug, PartialEq)]
struct Shelf {
    name: String,
    photos: Vec<Photo>,
}

/// What a source given by the user turns out to be. A folder is several of them.
#[derive(Debug)]
enum Given {
    Photo(Photo),
    Shelf(Shelf),
    Film(PathBuf),
    Live(Source),
}

impl Given {
    fn file(path: PathBuf) -> Given {
        if is_image(&path) {
            Given::Photo(Photo::file(&path))
        } else {
            Given::Film(path)
        }
    }
}

fn given(source: &str) -> Result<Vec<Given>> {
    if !source.is_empty() && source.bytes().all(|b| b.is_ascii_digit()) {
        let number = source.parse().context("no such camera")?;
        return Ok(vec![Given::Live(Source::Camera(number))]);
    }
    if let Some((_, rest)) = source.split_once("://") {
        let place = rest.split(['?', '#']).next().unwrap_or_default();
        let path = Path::new(place.find('/').map_or("", |i| &place[i..]));
        if is_image(path) {
            return Ok(vec![Given::Photo(Photo {
                place: source.to_owned(),
                name: file_name(path),
            })]);
        }
        return Ok(vec![Given::Live(Source::Stream(source.to_owned()))]);
    }
    // PowerShell, unlike other shells, passes ~ on as it is, and completes paths with \
    let in_home = source
        .strip_prefix("~/")
        .or_else(|| source.strip_prefix("~\\").filter(|_| cfg!(windows)));
    let path = match (in_home, std::env::home_dir()) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => PathBuf::from(source),
    };
    if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&path)?
            .map(|f| Ok(f?.path()))
            .collect::<Result<Vec<_>>>()?;
        files.retain(|p| is_image(p) || is_video(p));
        files.sort();
        if files.is_empty() {
            bail!("no images or .mov videos in {}", path.display());
        }
        let shelves = marked(&path)?;
        files.retain(|f| shelves.iter().all(|(_, photos)| !photos.contains(f)));
        let shelves = shelves.into_iter().map(|(name, photos)| {
            let photos = photos.iter().map(|p| Photo::file(p)).collect();
            Given::Shelf(Shelf { name, photos })
        });
        return Ok(shelves.chain(files.into_iter().map(Given::file)).collect());
    }
    ensure!(path.exists(), "no such file: {source}");
    Ok(vec![Given::file(path)])
}

/// The photos of one bookshelf, given as files, addresses and folders. A shelf is called after its
/// folder, or else after its first photo.
fn given_shelf(sources: &[String]) -> Result<Shelf> {
    let mut photos = Vec::new();
    for source in sources {
        for one in given(source)? {
            match one {
                Given::Photo(photo) => photos.push(photo),
                Given::Shelf(shelf) => photos.extend(shelf.photos),
                Given::Film(_) | Given::Live(_) => bail!("--shelf takes photos only, not {source}"),
            }
        }
    }
    let first = Path::new(match sources {
        [folder] if Path::new(folder).is_dir() => folder.as_str(),
        _ => photos
            .first()
            .context("--shelf needs photos")?
            .name
            .as_str(),
    });
    // The name of "." or ".." is only known once it is followed.
    let real = first.canonicalize().ok().filter(|p| p.is_dir());
    let name = match &real {
        Some(folder) => folder.file_name(),
        None => first.file_stem(),
    };
    Ok(Shelf {
        name: name.unwrap_or_default().to_string_lossy().into_owned(),
        photos,
    })
}

/// Go through the shelves, each given as several sources, and then the other sources in order.
/// Photos that follow each other are done together, whether they were given one by one or as
/// folders. Problems are reported and counted.
pub fn run_sources(app: &Arc<App>, shelves: &[Vec<String>], sources: &[String]) {
    let shelves = shelves.iter().map(|s| given_shelf(s).map(Given::Shelf));
    let sources = sources.iter().flat_map(|source| match given(source) {
        Ok(several) => several.into_iter().map(Ok).collect(),
        Err(e) => vec![Err(e)],
    });
    let mut photos = Vec::new();
    for one in shelves.chain(sources) {
        let done = match one {
            Ok(Given::Photo(photo)) => {
                photos.push(photo);
                continue;
            }
            other => {
                app.photos(&std::mem::take(&mut photos));
                other.and_then(|other| match other {
                    Given::Photo(_) => Ok(()), // dealt with above
                    Given::Shelf(shelf) => app.shelf(&shelf),
                    Given::Film(path) => app.video_file(&path),
                    Given::Live(source) => Live::run(app.clone(), source),
                })
            }
        };
        if let Err(e) = done {
            app.report(e);
        }
    }
    app.photos(&photos);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use bookspotter_core::Series;

    use super::*;

    #[test]
    fn bad_address_is_ignored() {
        let email = |s: &str| contact_email(Some(s.into()));
        assert_eq!(email(" me@example.com "), "me@example.com");
        assert_eq!(email("your email"), "");
        assert_eq!(contact_email(None), "");
    }

    #[test]
    fn pictures_are_known_by_their_names() {
        assert!(is_image(Path::new("a/IMG_1.HEIC")) && is_image(Path::new("b.jpeg")));
        assert!(!is_image(Path::new("tour.mp4")) && !is_image(Path::new("jpg")));
        assert!(is_video(Path::new("a/IMG_2.MOV")) && !is_video(Path::new("mov")));
    }

    fn book(title: &str, confidence: f64, reason: &str) -> Book {
        Book {
            key: format!("/works/{title}"),
            title: title.into(),
            confidence,
            reason: reason.into(),
            ..Book::default()
        }
    }

    #[test]
    fn photos_that_agree_outweigh_one_that_is_surer() {
        let own: Vec<Region> = (0..4)
            .map(|_| Region::new([0.0, 0.0, 10.0, 90.0], vec![]))
            .collect();
        let there: Vec<Region> = own.iter().map(|r| r.moved(|p| p)).collect();
        let shelved = Shelved {
            region: there[0].clone(),
            photo: 0,
            others: there[1..].to_vec(),
            photos: vec![0, 1, 2, 3],
        };
        let books = [
            Some(book("Emma", 0.75, "")),
            Some(book("Dune", 0.7, "")),
            Some(book("Dune", 0.68, "")),
            Some(book("Persuasion", 0.95, "a hunch")),
        ];
        let seen = [own.iter().cloned().zip(books).collect::<Vec<Found>>()];
        let all = answers(&shelved, &seen);
        assert_eq!(all.len(), 4);
        let (region, best) = surest(&all).unwrap();
        assert_eq!((region.id, best.title.as_str()), (own[1].id, "Dune"));
        assert_eq!(surest(&all[..2]).unwrap().1.title, "Emma");
        assert!(surest(&all[3..]).is_none()); // only a guess
    }

    #[test]
    fn short_titles_need_readings_that_agree() {
        let region = || Region::new([0.0, 0.0, 10.0, 90.0], vec![]);
        let mut found: Vec<Found> = (0..6).map(|_| (region(), None)).collect();
        found[3].1 = Some(book("The Reaper", 0.5, "a hunch"));
        let mut volume = book("Exile", 0.9, "");
        volume.series = vec![Series {
            key: "K".into(),
            name: "Keeper of the Lost Cities".into(),
            position: "2".into(),
        }];
        found[5].1 = Some(volume);
        let as_read = |books: [Option<Book>; 5]| -> Vec<Found> {
            let regions = found.iter().map(|(r, _)| r.clone());
            regions.zip(books).collect()
        };
        let sure = |title: &str| Some(book(title, 0.75, ""));
        let (long, series) = ("Therapy with Substance", "Keeper of the Lost Cities");
        let (max, dune, reaper) = (sure("Max"), sure("Dune"), sure("Reaper"));
        let trials = vec![
            as_read([max, sure(long), dune.clone(), reaper, sure(series)]),
            as_read([None, None, dune, None, sure(series)]),
        ];
        keep_agreed(&mut found, trials);
        let got = found[..5].iter().map(|(_, b)| b.as_ref().unwrap());
        let got: Vec<(&str, bool)> = got.map(|b| (b.title.as_str(), b.is_guess())).collect();
        let want = [
            ("Max", true),
            (long, false),
            ("Dune", true),
            ("Reaper", false),
            (series, true),
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn other_photos_only_help_with_books_that_are_not_sure() {
        let region = |x: f64, text: &str| {
            let line = bookspotter_core::Line::from_box(text, x, 0.0, 90.0, 10.0);
            Region::new([x, 0.0, x + 90.0, 20.0], vec![line])
        };
        let mut found = vec![
            (region(0.0, "EMMA"), Some(book("Emma", 0.9, ""))),
            (region(100.0, "DVNE"), Some(book("Divine", 0.4, "a hunch"))),
            (region(200.0, "PERSUA"), None),
        ];
        let ids: Vec<u64> = found.iter().map(|(r, _)| r.id).collect();
        let others = [
            vec![region(0.0, "ENNA")],
            vec![region(100.0, "DUNE")],
            vec![],
        ];
        let mut trial = other_readings(&found, &ids, &others, 0).unwrap();
        let texts: Vec<String> = trial.iter().map(|(r, _)| r.text()).collect();
        assert_eq!(texts, ["EMMA", "DUNE", "PERSUA"]);
        assert!(trial[1].1.is_none());
        assert!(other_readings(&found, &ids, &others, 1).is_none());

        // Emma as a guess at a second place is no news.
        trial[1].1 = Some(book("Dune", 0.3, "a hunch"));
        trial[2].1 = Some(book("Emma", 0.5, "a hunch"));
        keep_better(&mut found, trial.clone());
        assert_eq!(found[1].1.as_ref().unwrap().title, "Divine"); // no surer than before
        assert!(found[2].1.is_none());
        trial[1].1 = Some(book("Dune", 0.3, ""));
        keep_better(&mut found, trial);
        assert_eq!(found[1].1.as_ref().unwrap().title, "Dune");
        assert_eq!(found[1].0.text(), "DUNE");
    }

    #[test]
    fn one_is_used_while_the_next_is_made() {
        let (began, begun) = mpsc::channel();
        let making = (0..4).inspect(|&n| began.send(n).unwrap());
        let mut used = Vec::new();
        let list = &mut used;
        overlapping(making, move |n| {
            // Only ends if the next one is begun meanwhile.
            while n < 3 && begun.recv_timeout(Duration::from_secs(10)).unwrap() <= n {}
            list.push(n);
        });
        assert_eq!(used, [0, 1, 2, 3]);
    }

    #[test]
    fn no_more_than_one_is_made_ahead() {
        let (made, used) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let making = (0..20).inspect(|_| {
            let made = made.fetch_add(1, Ordering::SeqCst) + 1;
            // This one, the one in use, and one whose use ended but isn't counted yet.
            assert!(made - used.load(Ordering::SeqCst) <= 3);
        });
        overlapping(making, |_| {
            thread::sleep(Duration::from_millis(2));
            used.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(used.into_inner(), 20);
    }

    #[test]
    fn folders_give_their_photos_and_videos_in_order() {
        let dir = tempfile::tempdir().unwrap();
        let folder = dir.path().to_str().unwrap();
        assert!(given(folder).is_err()); // nothing in it
        for name in ["c.jpg", "b.MOV", "a.heic", "notes.txt", "tour.mp4"] {
            std::fs::write(dir.path().join(name), "").unwrap();
        }
        let kinds = |source: &str| -> Vec<String> {
            let all = given(source).unwrap().into_iter();
            all.map(|one| match one {
                Given::Photo(photo) => format!("photo {}", photo.name),
                Given::Shelf(shelf) => format!("shelf {} of {}", shelf.name, shelf.photos.len()),
                Given::Film(path) => format!("film {}", file_name(&path)),
                Given::Live(Source::Camera(n)) => format!("camera {n}"),
                Given::Live(Source::Stream(address)) => format!("stream {address}"),
            })
            .collect()
        };
        assert_eq!(kinds(folder), ["photo a.heic", "film b.MOV", "photo c.jpg"]);
        assert_eq!(kinds(&format!("{folder}/c.jpg")), ["photo c.jpg"]);
        assert_eq!(kinds(&format!("{folder}/b.MOV")), ["film b.MOV"]);
        assert_eq!(kinds(&format!("{folder}/tour.mp4")), ["film tour.mp4"]);
        assert_eq!(
            kinds("https://example.com/shelf.png?size=2"),
            ["photo shelf.png"]
        );
        assert_eq!(kinds("1"), ["camera 1"]);
        assert_eq!(kinds("rtsp://host/stream"), ["stream rtsp://host/stream"]);
        assert!(given("missing.jpg").is_err());
        let marks = dir.path().join(crate::shelf::MARKS);
        std::fs::write(marks, r#"{"Hall": ["c.jpg", "a.heic"]}"#).unwrap();
        assert_eq!(kinds(folder), ["shelf Hall of 2", "film b.MOV"]);
    }

    #[test]
    fn a_shelf_is_called_after_its_folder_or_first_photo() {
        let dir = tempfile::tempdir().unwrap();
        let hall = dir.path().join("Hall 2.0");
        std::fs::create_dir(&hall).unwrap();
        for name in ["a.jpg", "b.jpg"] {
            std::fs::write(hall.join(name), "").unwrap();
        }
        let folder = hall.to_string_lossy().into_owned();
        let shelf = |sources: &[&str]| {
            let sources: Vec<String> = sources.iter().map(|s| s.to_string()).collect();
            given_shelf(&sources).map(|s| (s.name, s.photos.len()))
        };
        assert_eq!(shelf(&[&folder]).unwrap(), ("Hall 2.0".into(), 2));
        let (a, b) = (format!("{folder}/a.jpg"), format!("{folder}/b.jpg"));
        assert_eq!(shelf(&[&b, &a]).unwrap(), ("b".into(), 2));
        assert!(shelf(&["0"]).is_err()); // a camera
    }
}
