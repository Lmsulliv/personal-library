//! One run of the program: every source goes through here.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, mpsc};
use std::thread;

use anyhow::{Context, Result, bail, ensure};
use bookspotter_core::matching::identity;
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
use crate::review::{Review, fingerprint};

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

    /// Find out which books the regions read in an image are.
    fn look_up(
        &self,
        image: &Mat,
        regions: Vec<Region>,
        source: &str,
        detail: bool,
        still: bool,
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

    /// Lookups mostly wait for websites, so each photo's are made while the next photo is read.
    fn photos(&self, photos: &[Photo]) {
        let failed = |e: anyhow::Error| {
            self.count_error();
            log(format!("error: {e:#}"));
        };
        let read = photos.iter().filter_map(|photo| {
            let read = || {
                let image = images::load_image(&photo.place)?;
                let regions = lock(&self.reader).read(&image, true)?;
                Ok((photo, image, regions))
            };
            read().map_err(failed).ok()
        });
        overlapping(read, |(photo, image, regions)| {
            if let Err(e) = self.photo(&image, regions, photo) {
                failed(e);
            }
        });
    }

    fn photo(&self, image: &Mat, regions: Vec<Region>, photo: &Photo) -> Result<()> {
        let name = photo.name.as_str();
        let found = self.look_up(image, regions, name, true, true)?;
        if let Some(review) = &self.review {
            review.add(&photo.id()?, name, image, &found)?;
        }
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

/// What a source given by the user turns out to be. A folder is several of them.
#[derive(Debug)]
enum Given {
    Photo(Photo),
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
    let path = match (source.strip_prefix("~/"), std::env::var_os("HOME")) {
        (Some(rest), Some(home)) => Path::new(&home).join(rest),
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
        return Ok(files.into_iter().map(Given::file).collect());
    }
    ensure!(path.exists(), "no such file: {source}");
    Ok(vec![Given::file(path)])
}

/// Go through the sources in order. Photos that follow each other are done together, whether they
/// were given one by one or as folders. Problems are reported and counted.
pub fn run_sources(app: &Arc<App>, sources: &[String]) {
    let all = sources.iter().flat_map(|source| match given(source) {
        Ok(several) => several.into_iter().map(Ok).collect(),
        Err(e) => vec![Err(e)],
    });
    let mut photos = Vec::new();
    for one in all {
        let done = match one {
            Ok(Given::Photo(photo)) => {
                photos.push(photo);
                continue;
            }
            other => {
                app.photos(&std::mem::take(&mut photos));
                other.and_then(|other| match other {
                    Given::Photo(_) => Ok(()), // dealt with above
                    Given::Film(path) => app.video_file(&path),
                    Given::Live(source) => Live::run(app.clone(), source),
                })
            }
        };
        if let Err(e) = done {
            app.count_error();
            log(format!("error: {e:#}"));
        }
    }
    app.photos(&photos);
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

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
    }
}
