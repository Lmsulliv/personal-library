//! One run of the program: every source goes through here.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use anyhow::{Context, Result, bail, ensure};
use bookspotter_core::{Book, Found, Look, Rect, Region, Tint, log};
use bookspotter_lookup::{
    Catalogue, CoverColours, Hardcover, LocalLibrary, Memory, OpenLibrary, SavedLookups, Scene,
    SecondLook,
};
use bookspotter_vision::{Reader, colour, files, images};
use opencv::core::{Mat, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, videoio};
use regex::Regex;

use crate::annotate::annotate;
use crate::live::Live;
use crate::output::{Results, small_photo};

const IMAGE_EXTS: [&str; 9] = [
    "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "heic", "heif",
];

pub struct Options {
    pub output: Option<PathBuf>,
    pub annotate: Option<PathBuf>,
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
    pub library: Arc<OpenLibrary>,
    pub second_look: Mutex<SecondLook>,
    pub results: Mutex<Results>,
    errors: AtomicUsize,
    written: Mutex<HashSet<PathBuf>>,
}

/// A thread that failed has said so already; what it held is still sound.
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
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
    fn zoom(&self, bbox: Rect) -> Vec<String> {
        lock(self.reader)
            .zoom(self.image, bbox, self.detail)
            .unwrap_or_else(|e| {
                log(format!("  could not reread a spine: {e:#}"));
                Vec::new()
            })
    }

    fn tint(&self, bbox: Rect) -> Option<Tint> {
        colour::tint(self.image, Some(bbox)).ok().flatten()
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

impl App {
    pub fn new(options: Options) -> Result<App> {
        let reader = Reader::new(&crate::trained_model())?;
        let cache = files::cache_dir();
        let saved = Arc::new(SavedLookups::open(&cache.join("lookups.sqlite")));
        let email = contact_email(std::env::var("OPENLIBRARY_EMAIL").ok());
        let local = if options.online {
            None
        } else {
            LocalLibrary::open(&cache.join(LocalLibrary::FOLDER))
        };
        if let Some(local) = &local {
            let (books, date) = (local.books() as f64 / 1e6, local.date());
            log(format!(
                "Using the copy of Open Library on this computer: {books:.1} million books, from {date}."
            ));
        }
        let library = OpenLibrary::new(Some(saved.clone()), &email, Some(Arc::new(Covers)));
        let library = Arc::new(library.with_local(local));
        let token = std::env::var("HARDCOVER_TOKEN")
            .unwrap_or_default()
            .trim()
            .to_owned();
        if token.is_empty() {
            log(
                "Using Open Library only; set HARDCOVER_TOKEN to try Hardcover for books it lacks (see README).",
            );
        }
        let memory =
            (!options.no_memory).then(|| Arc::new(Memory::open(cache.join("library.json"))));
        let count = memory.as_ref().map_or(0, |m| m.books().len());
        if count > 0 {
            log(format!("Remembering {count} book(s) from earlier scans."));
        }
        let backup = (!token.is_empty())
            .then(|| Arc::new(Hardcover::new(&token, Some(saved))) as Arc<dyn Catalogue>);
        let second_look =
            SecondLook::new(library.clone(), !options.no_guess, memory.clone(), backup);
        let results = Results::new(options.output.clone(), memory);
        Ok(App {
            options,
            reader: Mutex::new(reader),
            library,
            second_look: Mutex::new(second_look),
            results: Mutex::new(results),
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

    fn process(&self, image: &Mat, source: &str, detail: bool, still: bool) -> Result<Vec<Found>> {
        let regions = lock(&self.reader).read(image, detail)?;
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
            if let (Some(book), true) = (&book, saved.is_ok()) {
                saved = lock(&self.results).add(book, source);
            }
            books.push(book);
        });
        saved?;
        let mut found: Vec<Found> = regions.into_iter().zip(books).collect();
        if count > 15 {
            let left = found
                .iter()
                .filter(|(r, b)| b.is_none() && !r.lines.is_empty())
                .count();
            log(format!(
                "{source}: taking a second look at the {left} unrecognised"
            ));
        }
        let scene = Picture {
            reader: &self.reader,
            image,
            detail,
        };
        match lock(&self.second_look).look(&found, true, Some(&scene)) {
            Ok(better) => found = better,
            Err(e) => {
                self.count_error();
                log(format!("  could not finish guessing: {e}"));
            }
        }
        for (region, book) in &found {
            if let Some(book) = book {
                lock(&self.results).add(book, source)?;
            } else if self.options.verbose && !region.text().is_empty() {
                log(format!("  no match ({source}): {}", region.text()));
            }
        }
        Ok(found)
    }

    fn image(&self, image: &Mat, name: &str) -> Result<()> {
        let found = self.process(image, name, true, true)?;
        if found.iter().all(|(_, b)| b.is_none()) {
            log(format!(
                "{name}: no books identified ({} candidate(s), use -v for the text read)",
                found.len()
            ));
        }
        let Some(folder) = &self.options.annotate else {
            return Ok(());
        };
        std::fs::create_dir_all(folder)?;
        let stem = Path::new(name)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        let mut target = folder.join(format!("{stem}_books.jpg"));
        let mut written = lock(&self.written);
        let mut n = 2;
        while written.contains(&target) {
            target = folder.join(format!("{stem}_books_{n}.jpg"));
            n += 1;
        }
        written.insert(target.clone());
        let done = imgcodecs::imwrite(&target, &annotate(image, &found)?, &Vector::new())?;
        ensure!(done, "could not write {}", target.display());
        Ok(())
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
        let mut n = 0;
        while video.grab()? {
            if n % step == 0 {
                let mut frame = Mat::default();
                if video.retrieve(&mut frame, 0)? {
                    let t = (n as f64 / fps) as u64;
                    self.process(
                        &frame,
                        &format!("{name}@{}:{:02}", t / 60, t % 60),
                        self.options.detail,
                        false,
                    )?;
                }
            }
            n += 1;
        }
        ensure!(n > 0, "no readable frames in {shown}");
        Ok(())
    }
}

fn is_image(path: &Path) -> bool {
    let ext = path
        .extension()
        .unwrap_or_default()
        .to_string_lossy()
        .to_lowercase();
    IMAGE_EXTS.contains(&ext.as_str())
}

/// Where a camera or stream is found.
#[derive(Clone, Debug)]
pub enum Source {
    Camera(i32),
    Stream(String),
}

pub fn run_source(app: &Arc<App>, source: &str) -> Result<()> {
    if !source.is_empty() && source.bytes().all(|b| b.is_ascii_digit()) {
        return Live::run(
            app.clone(),
            Source::Camera(source.parse().context("no such camera")?),
        );
    }
    if let Some((_, rest)) = source.split_once("://") {
        let place = rest.split(['?', '#']).next().unwrap_or_default();
        let path = Path::new(place.find('/').map_or("", |i| &place[i..]));
        if is_image(path) {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            return app.image(&images::load_image(source)?, &name);
        }
        return Live::run(app.clone(), Source::Stream(source.to_owned()));
    }
    let path = match (source.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
        _ => PathBuf::from(source),
    };
    if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&path)?
            .map(|f| Ok(f?.path()))
            .collect::<Result<Vec<_>>>()?;
        files.retain(|p| is_image(p));
        files.sort();
        if files.is_empty() {
            bail!("no images in {}", path.display());
        }
        for file in &files {
            if let Err(e) = load_and_read(app, file) {
                app.count_error();
                log(format!("error: {e:#}"));
            }
        }
        return Ok(());
    }
    ensure!(path.exists(), "no such file: {source}");
    if is_image(&path) {
        load_and_read(app, &path)
    } else {
        app.video_file(&path)
    }
}

fn load_and_read(app: &App, path: &Path) -> Result<()> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    app.image(&images::load_image(&path.to_string_lossy())?, &name)
}

#[cfg(test)]
mod tests {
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
    }
}
