//! Checking scans by hand: the books waiting to be looked at, and what was said of them.
//!
//! The scanner puts two files in the folder for each picture, `ID.jpg` and `ID.json`. Verdicts are
//! kept apart from them, in `verdicts.json`, which only `review_books` writes. So books can be
//! reviewed while others are still being scanned, and verdicts outlast the scan they were made
//! on: they are tied to a place in a picture, and a later scan of it is judged by them.

use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail, ensure};
use bookspotter_core::matching::identity;
use bookspotter_core::{Book, Found, Quad, Region, around};
use bookspotter_vision::face::{Outline, extent, faces, flat, level};
use bookspotter_vision::images::load_image;
use opencv::core::{Mat, Vector};
use opencv::imgcodecs;
use opencv::prelude::*;
use serde::{Deserialize, Serialize};

const VERDICTS: &str = "verdicts.json";
/// Outlines that overlap this much (shared area over combined area) are round the same book.
const SAME_BOOK: f64 = 0.8;
/// An outline that was bad is only taken to be still bad if it has hardly changed.
const SAME_OUTLINE: f64 = 0.95;

/// How large a book facing the viewer is shown: this long, unless that enlarges it more than so.
const FACE: f64 = 1600.0;
const MOST_ZOOM: f64 = 3.0;

/// Which book something is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Answer {
    /// As in `Book`; empty for a book that was typed in.
    pub key: String,
    pub title: String,
    pub authors: Vec<String>,
    pub year: Option<i64>,
    pub isbn: Option<String>,
    /// For showing, e.g. "Mistborn #2".
    pub series: Vec<String>,
}

impl From<&Book> for Answer {
    fn from(book: &Book) -> Answer {
        let series = book.series.iter().filter(|s| !s.name.is_empty());
        Answer {
            key: book.key.clone(),
            title: book.title.clone(),
            authors: book.authors.clone(),
            year: book.year.filter(|&y| y != 0),
            isbn: book.isbn.clone(),
            series: series
                .map(|s| match s.position.as_str() {
                    "" => s.name.clone(),
                    position => format!("{} #{position}", s.name),
                })
                .collect(),
        }
    }
}

impl Answer {
    /// Whether both are one book, though perhaps under different entries of the catalogue.
    fn is(&self, other: &Answer) -> bool {
        let name = |a: &Answer| {
            identity(&Book {
                key: a.key.clone(),
                title: a.title.clone(),
                authors: a.authors.clone(),
                ..Book::default()
            })
        };
        !self.key.is_empty() && self.key == other.key || name(self) == name(other)
    }
}

/// One outline, and what the scan made of it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scanned {
    /// Changes if the outline or the answer does, so a verdict can't land on something else.
    pub id: String,
    pub corners: Quad,
    /// Which way the longest line of text runs, clockwise in radians from level.
    pub reading: Option<f64>,
    pub text: Vec<String>,
    pub book: Option<Answer>,
    pub confidence: f64,
    pub guess: bool,
    pub why: String,
}

impl Scanned {
    fn new(picture: &str, region: &Region, book: Option<&Book>) -> Scanned {
        let [x1, y1, x2, y2] = region.bbox;
        let corners = region
            .corners
            .unwrap_or([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            .map(|p| p.map(|v| (v * 10.0).round() / 10.0));
        let longest = region
            .lines
            .iter()
            .max_by(|a, b| a.length().total_cmp(&b.length()));
        let answer = book.map(Answer::from);
        let known = answer.as_ref().map_or("", |a| &a.key);
        Scanned {
            id: fingerprint(format!("{picture} {corners:?} {known}").as_bytes()),
            corners,
            reading: longest.map(|l| l.direction.1.atan2(l.direction.0)),
            text: region.lines.iter().map(|l| l.text.clone()).collect(),
            book: answer,
            confidence: book.map_or(0.0, |b| b.confidence),
            guess: book.is_some_and(Book::is_guess),
            why: book.map_or(String::new(), |b| match b.is_guess() {
                true => b.reason.clone(),
                false => b.basis.clone(),
            }),
        }
    }
}

/// A photo or a frame of a video, with the books outlined in it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Picture {
    pub id: String,
    pub name: String,
    pub width: i32,
    pub height: i32,
    pub scanned: String,
    pub books: Vec<Scanned>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mark {
    Correct,
    /// Another book, which the verdict names. Also for one that wasn't identified.
    Wrong,
    /// There is no telling which book it is.
    Unknown,
    BadOutline,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Verdict {
    /// The picture's id, and its name for people reading the file.
    pub picture: String,
    pub name: String,
    pub corners: Quad,
    pub mark: Mark,
    pub scanned: Option<Answer>,
    /// The book it really is, if correct or wrong.
    pub book: Option<Answer>,
    pub when: String,
}

impl Verdict {
    /// How well the outline fits the one this is about; None if it is about another book.
    fn fit(&self, picture: &str, corners: &Quad) -> Option<f64> {
        let fit = (self.picture == picture).then(|| overlap(&self.corners, corners));
        fit.filter(|&f| f >= SAME_BOOK)
    }

    /// What this says of an outline, which may be from a later scan with another answer.
    fn judge(&self, fit: f64, scanned: &Scanned) -> Option<Mark> {
        match (self.mark, &self.book) {
            (Mark::BadOutline, _) => (fit >= SAME_OUTLINE).then_some(Mark::BadOutline),
            (Mark::Correct | Mark::Wrong, Some(truth)) if self.scanned != scanned.book => {
                let right = scanned.book.as_ref().is_some_and(|b| b.is(truth));
                Some(if right { Mark::Correct } else { Mark::Wrong })
            }
            (mark, _) => Some(mark),
        }
    }
}

/// An outline with its verdict, if there is one.
#[derive(Clone, Debug, Serialize)]
pub struct Judged {
    #[serde(flatten)]
    pub scanned: Scanned,
    pub mark: Option<Mark>,
    /// The book it really is, if known.
    pub truth: Option<Answer>,
}

/// A picture as the review page gets it.
#[derive(Clone, Debug, Serialize)]
pub struct Sheet {
    pub id: String,
    pub name: String,
    pub width: i32,
    pub height: i32,
    pub books: Vec<Judged>,
}

/// A picture with the books in it as they are when seen from the front.
struct Fitted {
    picture: Picture,
    image: Mat,
    faces: Vec<Quad>,
}

/// The folder with everything to review.
pub struct Review {
    folder: PathBuf,
    /// Held while verdicts are read and written back.
    writing: Mutex<()>,
    /// The picture last asked for, as reading one and fitting its books takes a while.
    fitted: Mutex<Option<Fitted>>,
}

impl Review {
    pub fn open(folder: &Path) -> Result<Review> {
        fs::create_dir_all(folder)
            .with_context(|| format!("cannot make the folder {}", folder.display()))?;
        Ok(Review {
            folder: folder.to_owned(),
            writing: Mutex::default(),
            fitted: Mutex::default(),
        })
    }

    /// Queue the books in a picture, in place of those from an earlier scan of it.
    pub fn add<'a>(
        &self,
        id: &str,
        name: &str,
        image: &Mat,
        found: impl IntoIterator<Item = &'a Found>,
    ) -> Result<()> {
        let target = self.picture(id);
        if !target.exists() {
            let part = self.folder.join(format!("{id}.part.jpg"));
            let quality = Vector::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, 90]);
            let done = imgcodecs::imwrite(&part, image, &quality)?;
            ensure!(done, "could not write {}", part.display());
            fs::rename(part, target)?;
        }
        let books = found.into_iter();
        let picture = Picture {
            id: id.into(),
            name: name.into(),
            width: image.cols(),
            height: image.rows(),
            scanned: now(),
            books: books
                .map(|(region, book)| Scanned::new(id, region, book.as_ref()))
                .collect(),
        };
        write(&self.folder.join(format!("{id}.json")), &picture)
    }

    /// Take the frames of a video out of the queue, before it is scanned again.
    pub fn drop_film(&self, id: &str) -> Result<()> {
        for file in fs::read_dir(&self.folder)? {
            let file = file?;
            let name = file.file_name();
            if name.to_string_lossy().starts_with(&format!("{id}-")) {
                fs::remove_file(file.path())?;
            }
        }
        Ok(())
    }

    /// Where the copy of a picture is.
    pub fn picture(&self, id: &str) -> PathBuf {
        self.folder.join(format!("{id}.jpg"))
    }

    /// The pictures scanned, the earliest first.
    fn pictures(&self) -> Result<Vec<Picture>> {
        let mut pictures = Vec::new();
        for file in fs::read_dir(&self.folder)? {
            let path = file?.path();
            if path.extension().is_some_and(|e| e == "json") && !path.ends_with(VERDICTS) {
                pictures.push(read::<Picture>(&path)?);
            }
        }
        pictures.sort_by(|a, b| (&a.scanned, &a.name, &a.id).cmp(&(&b.scanned, &b.name, &b.id)));
        Ok(pictures)
    }

    /// One book by itself as a JPEG, turned to face the viewer, with its text level. None if there is
    /// no such outline.
    pub fn face(&self, id: &str) -> Result<Option<Vec<u8>>> {
        let mut fitted = self.fitted.lock().unwrap_or_else(|e| e.into_inner());
        let find = |p: &Picture| p.books.iter().position(|b| b.id == id);
        if fitted.as_ref().is_none_or(|f| find(&f.picture).is_none()) {
            let mut pictures = self.pictures()?.into_iter();
            let Some(picture) = pictures.find(|p| find(p).is_some()) else {
                return Ok(None);
            };
            *fitted = None; // the one before takes much memory
            let image = load_image(&self.picture(&picture.id).to_string_lossy())?;
            let outlines: Vec<Outline> = (picture.books.iter())
                .map(|b| Outline {
                    corners: b.corners,
                    reading: b.reading,
                })
                .collect();
            let faces = faces(&image, &outlines)?;
            *fitted = Some(Fitted {
                picture,
                image,
                faces,
            });
        }
        let Some((fitted, i)) = fitted.as_ref().and_then(|f| Some((f, find(&f.picture)?))) else {
            return Ok(None);
        };
        let face = level(fitted.faces[i], fitted.picture.books[i].reading);
        let size = extent(face);
        let zoom = (FACE / size[0].max(size[1]).max(1.0)).min(MOST_ZOOM);
        let shown = size.map(|v| (v * zoom).round().max(1.0) as i32);
        let picture = flat(&fitted.image, face, size, shown)?;
        let mut data = Vector::new();
        let quality = Vector::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, 90]);
        let done = imgcodecs::imencode(".jpg", &picture, &mut data, &quality)?;
        ensure!(done, "could not make the picture");
        Ok(Some(data.to_vec()))
    }

    pub fn verdicts(&self) -> Result<Vec<Verdict>> {
        let path = self.folder.join(VERDICTS);
        match fs::metadata(&path) {
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Vec::new()),
            _ => read(&path),
        }
    }

    /// Everything scanned, with the verdicts so far.
    pub fn sheets(&self) -> Result<Vec<Sheet>> {
        let verdicts = self.verdicts()?;
        let judged = |picture: &str, scanned: Scanned| {
            let about = verdicts
                .iter()
                .filter_map(|v| Some((v.fit(picture, &scanned.corners)?, v)));
            let best = about.max_by(|a, b| a.0.total_cmp(&b.0));
            let mark = best.and_then(|(fit, v)| v.judge(fit, &scanned));
            Judged {
                truth: mark.and(best).and_then(|(_, v)| v.book.clone()),
                mark,
                scanned,
            }
        };
        let sheets = self.pictures()?.into_iter().map(|p| Sheet {
            books: by_shelf(p.books)
                .into_iter()
                .map(|b| judged(&p.id, b))
                .collect(),
            id: p.id,
            name: p.name,
            width: p.width,
            height: p.height,
        });
        Ok(sheets.collect())
    }

    /// Set the verdict on a scanned book, or take it back. `book` is what a wrong one really is.
    pub fn decide(&self, id: &str, mark: Option<Mark>, book: Option<Answer>) -> Result<()> {
        let _writing = self.writing.lock().unwrap_or_else(|e| e.into_inner());
        let pictures = self.pictures()?;
        let found = pictures
            .iter()
            .find_map(|p| Some((p, p.books.iter().find(|b| b.id == id)?)));
        let (picture, scanned) =
            found.context("This photo has been scanned again, and this outline is gone.")?;
        let truth = match mark {
            Some(Mark::Correct) => {
                let book = scanned.book.clone();
                Some(book.context("The scan gave no book here that could be correct.")?)
            }
            Some(Mark::Wrong) => {
                let book = book.filter(|b| !b.title.trim().is_empty());
                let book = book.context("Say which book it is.")?;
                if scanned.book.as_ref() == Some(&book) {
                    bail!("That is the book the scan found, so mark it correct instead.");
                }
                Some(book)
            }
            _ => None,
        };
        let mut verdicts = self.verdicts()?;
        verdicts.retain(|v| v.fit(&picture.id, &scanned.corners).is_none());
        if let Some(mark) = mark {
            verdicts.push(Verdict {
                picture: picture.id.clone(),
                name: picture.name.clone(),
                corners: scanned.corners,
                mark,
                scanned: scanned.book.clone(),
                book: truth,
                when: now(),
            });
        }
        write(&self.folder.join(VERDICTS), &verdicts)
    }
}

/// In the order they stand: shelf by shelf from the top, each from left to right.
fn by_shelf(books: Vec<Scanned>) -> Vec<Scanned> {
    let middle = |b: &Scanned, i: usize| b.corners.iter().map(|p| p[i]).sum::<f64>() / 4.0;
    let mut left = books;
    left.sort_by(|a, b| middle(a, 1).total_cmp(&middle(b, 1)));
    let mut ordered = Vec::with_capacity(left.len());
    while !left.is_empty() {
        // The middles of the next shelf's books are below the foot of all of this one's.
        let low = |b: &Scanned| around(&b.corners)[3];
        let (mut foot, mut count) = (low(&left[0]), 0);
        while count < left.len() && middle(&left[count], 1) <= foot {
            foot = foot.max(low(&left[count]));
            count += 1;
        }
        let mut shelf: Vec<Scanned> = left.drain(..count).collect();
        shelf.sort_by(|a, b| middle(a, 0).total_cmp(&middle(b, 0)));
        ordered.extend(shelf);
    }
    ordered
}

fn now() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

fn read<T: for<'a> Deserialize<'a>>(path: &Path) -> Result<T> {
    let read = || -> Result<T> { Ok(serde_json::from_slice(&fs::read(path)?)?) };
    read().with_context(|| format!("cannot read {}", path.display()))
}

/// Written beside the file and then moved, so that it is never half there.
fn write(path: &Path, value: &impl Serialize) -> Result<()> {
    let part = path.with_extension("part");
    fs::write(&part, serde_json::to_vec_pretty(value)?)?;
    fs::rename(&part, path).with_context(|| format!("could not write {}", path.display()))
}

/// A short name for some data (64-bit FNV-1a). Must never change: verdicts are found by it.
pub fn fingerprint(data: &[u8]) -> String {
    let hash = data.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    });
    format!("{hash:016x}")
}

/// Twice the area, positive if the corners go clockwise (with y downwards).
fn double_area(points: &[[f64; 2]]) -> f64 {
    let next = points.iter().cycle().skip(1);
    points
        .iter()
        .zip(next)
        .map(|(a, b)| a[0] * b[1] - b[0] * a[1])
        .sum()
}

/// Shared area over combined area. Boxes round diagonal neighbours overlap a lot, so this goes by
/// the outlines themselves, which have to be convex.
fn overlap(a: &Quad, b: &Quad) -> f64 {
    let clockwise = |q: &Quad| {
        let mut points = q.to_vec();
        if double_area(&points) < 0.0 {
            points.reverse();
        }
        points
    };
    let (a, b) = (clockwise(a), clockwise(b));
    // Cut away what is outside each side of b in turn.
    let mut shared = a.clone();
    for i in 0..b.len() {
        let (from, to) = (b[i], b[(i + 1) % b.len()]);
        let inside = |p: [f64; 2]| {
            (to[0] - from[0]) * (p[1] - from[1]) - (to[1] - from[1]) * (p[0] - from[0])
        };
        let mut kept = Vec::with_capacity(shared.len() + 1);
        for j in 0..shared.len() {
            let (p, q) = (shared[j], shared[(j + 1) % shared.len()]);
            let (at_p, at_q) = (inside(p), inside(q));
            if at_p >= 0.0 {
                kept.push(p);
            }
            if (at_p >= 0.0) != (at_q >= 0.0) {
                let t = at_p / (at_p - at_q);
                kept.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
        shared = kept;
    }
    let shared = double_area(&shared);
    shared / (double_area(&a) + double_area(&b) - shared).max(1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bookspotter_core::{Line, turned};
    use opencv::core::{CV_8UC3, Scalar};

    fn book(key: &str, title: &str, author: &str) -> Book {
        Book {
            key: key.into(),
            title: title.into(),
            authors: vec![author.into()],
            confidence: 0.9,
            ..Book::default()
        }
    }

    fn spine(left: f64, book: Option<Book>) -> Found {
        let line = Line::from_box("TITLE", left, 10.0, 20.0, 100.0);
        (
            Region::new([left, 0.0, left + 30.0, 200.0], vec![line]),
            book,
        )
    }

    struct Desk {
        review: Review,
        _folder: tempfile::TempDir,
    }

    impl Desk {
        fn new() -> Desk {
            let folder = tempfile::tempdir().unwrap();
            Desk {
                review: Review::open(&folder.path().join("review")).unwrap(),
                _folder: folder,
            }
        }

        fn scan(&self, found: &[Found]) {
            let image =
                Mat::new_rows_cols_with_default(200, 300, CV_8UC3, Scalar::all(9.0)).unwrap();
            self.review.add("abc", "shelf.jpg", &image, found).unwrap();
        }

        fn books(&self) -> Vec<Judged> {
            self.review.sheets().unwrap().remove(0).books
        }

        fn marks(&self) -> Vec<Option<Mark>> {
            self.books().iter().map(|b| b.mark).collect()
        }

        fn mark(&self, i: usize, mark: Mark, book: Option<&Book>) -> Result<()> {
            let id = self.books()[i].scanned.id.clone();
            self.review.decide(&id, Some(mark), book.map(Answer::from))
        }
    }

    #[test]
    fn a_book_is_shown_by_itself_with_its_text_level() {
        let desk = Desk::new();
        let mut leaning = spine(0.0, None);
        let title = turned([170.0, 100.0, 260.0, 112.0], 0.1);
        leaning.0.lines = vec![Line::from_quad("A CLOTH COVER", title)];
        leaning.0.corners = Some(turned([150.0, 60.0, 280.0, 170.0], 0.1)); // not a spine
        desk.scan(&[spine(20.0, None), leaning]);
        let size = |id: &str| {
            let data = desk.review.face(id).unwrap()?;
            let picture = bookspotter_vision::images::decode(&data).unwrap();
            Some((picture.cols(), picture.rows()))
        };
        let books = desk.books();
        assert_eq!(size(&books[0].scanned.id), Some((600, 90))); // 200 by 30, laid level
        assert_eq!(size(&books[1].scanned.id), Some((390, 330)));
        assert_eq!(size("abc"), None);
        // An outline that is hardly there still gives a picture.
        let mut thin = spine(0.0, None);
        thin.0.corners = Some([[9.0, 5.0], [15.0, 90.0], [9.0, 90.0], [9.0, 5.0]]);
        let mut none = spine(0.0, None);
        none.0.corners = Some([[9.0, 5.0]; 4]);
        desk.scan(&[thin, none]);
        for book in desk.books() {
            assert!(size(&book.scanned.id).is_some());
        }
        // Scanned again, with the outline elsewhere.
        desk.scan(&[spine(50.0, None)]);
        assert!(size(&desk.books()[0].scanned.id).is_some());
    }

    #[test]
    fn verdicts_are_kept_and_can_be_taken_back() {
        let desk = Desk::new();
        let (dune, emma) = (
            book("/works/1", "Dune", "Frank Herbert"),
            book("/works/2", "Emma", "Jane Austen"),
        );
        desk.scan(&[
            spine(0.0, Some(dune.clone())),
            spine(30.0, Some(dune.clone())),
            spine(60.0, None),
            spine(90.0, None),
        ]);
        assert!(desk.review.picture("abc").exists());
        assert_eq!(desk.marks(), [None; 4]);
        desk.mark(0, Mark::Correct, None).unwrap();
        desk.mark(1, Mark::Wrong, Some(&emma)).unwrap();
        desk.mark(2, Mark::Unknown, None).unwrap();
        desk.mark(3, Mark::BadOutline, None).unwrap();
        let all = [Mark::Correct, Mark::Wrong, Mark::Unknown, Mark::BadOutline];
        assert_eq!(desk.marks(), all.map(Some));
        let truth = |i: usize| desk.books()[i].truth.clone().map(|a| a.title);
        assert_eq!(
            [0, 1, 2].map(truth),
            [Some("Dune".into()), Some("Emma".into()), None]
        );
        // Marking again replaces the verdict, and taking it back leaves none.
        desk.mark(1, Mark::Correct, None).unwrap();
        assert_eq!(desk.review.verdicts().unwrap().len(), 4);
        let id = desk.books()[1].scanned.id.clone();
        desk.review.decide(&id, None, None).unwrap();
        assert_eq!(desk.marks()[1], None);
        assert_eq!(desk.review.verdicts().unwrap().len(), 3);
    }

    #[test]
    fn verdicts_that_make_no_sense_are_refused() {
        let desk = Desk::new();
        let dune = book("/works/1", "Dune", "Frank Herbert");
        desk.scan(&[spine(0.0, Some(dune.clone())), spine(30.0, None)]);
        assert!(desk.mark(1, Mark::Correct, None).is_err()); // there is no answer to be correct
        assert!(desk.mark(0, Mark::Wrong, None).is_err());
        assert!(desk.mark(0, Mark::Wrong, Some(&book("", " ", ""))).is_err());
        assert!(desk.mark(0, Mark::Wrong, Some(&dune)).is_err());
        assert!(
            desk.review
                .decide("gone", Some(Mark::Unknown), None)
                .is_err()
        );
        assert_eq!(desk.marks(), [None, None]);
    }

    #[test]
    fn a_later_scan_is_judged_by_earlier_verdicts() {
        let desk = Desk::new();
        let (dune, emma) = (
            book("/works/1", "Dune", "Frank Herbert"),
            book("/works/2", "Emma", "Jane Austen"),
        );
        let first = [
            spine(0.0, Some(dune.clone())),
            spine(30.0, Some(dune.clone())),
            spine(60.0, None),
            spine(90.0, None),
            spine(120.0, None),
        ];
        desk.scan(&first);
        desk.mark(0, Mark::Correct, None).unwrap();
        desk.mark(1, Mark::Wrong, Some(&emma)).unwrap();
        desk.mark(2, Mark::Wrong, Some(&emma)).unwrap();
        desk.mark(3, Mark::BadOutline, None).unwrap();
        // One got worse, one better (under another entry), one is as it was, one has a new
        // outline and has to be looked at again, and so does the one without a verdict.
        desk.scan(&[
            spine(1.0, Some(emma)),
            spine(31.0, Some(book("/works/7", "Emma", "J. Austen"))),
            spine(60.0, None),
            spine(92.0, None),
            spine(120.0, None),
        ]);
        let expected = [
            Some(Mark::Wrong),
            Some(Mark::Correct),
            Some(Mark::Wrong),
            None,
            None,
        ];
        assert_eq!(desk.marks(), expected);
        // Nothing is lost by scanning: with the old answers back, so are the old marks.
        desk.scan(&first);
        assert_eq!(desk.marks()[3], Some(Mark::BadOutline));
    }

    #[test]
    fn a_damaged_file_of_verdicts_is_left_alone() {
        let desk = Desk::new();
        desk.scan(&[spine(0.0, None)]);
        let id = desk.books()[0].scanned.id.clone();
        let file = desk.review.folder.join(VERDICTS);
        fs::write(&file, "[{").unwrap();
        assert!(desk.review.sheets().is_err());
        assert!(desk.review.decide(&id, Some(Mark::Unknown), None).is_err());
        assert_eq!(fs::read_to_string(file).unwrap(), "[{");
    }

    #[test]
    fn frames_of_a_video_are_dropped_together() {
        let desk = Desk::new();
        let image = Mat::new_rows_cols_with_default(20, 30, CV_8UC3, Scalar::all(9.0)).unwrap();
        for id in ["f1-0", "f1-15", "f12-0"] {
            desk.review.add(id, "tour.mov@0:00", &image, &[]).unwrap();
        }
        desk.review.drop_film("f1").unwrap();
        let left = desk.review.sheets().unwrap();
        assert_eq!(left.len(), 1);
        assert_eq!(left[0].id, "f12-0");
        assert!(!desk.review.picture("f1-0").exists());
    }

    #[test]
    fn books_come_shelf_by_shelf() {
        let desk = Desk::new();
        let at = |x: f64, y: f64, wide: f64, high: f64| -> Found {
            (Region::new([x, y, x + wide, y + high], vec![]), None)
        };
        // Two shelves of books of different heights, standing on the shelf, the lower one with a pile.
        desk.scan(&[
            at(60.0, 230.0, 80.0, 20.0),
            at(30.0, 20.0, 20.0, 80.0),
            at(0.0, 170.0, 20.0, 80.0),
            at(60.0, 0.0, 20.0, 100.0),
            at(30.0, 150.0, 20.0, 100.0),
            at(0.0, 10.0, 20.0, 90.0),
        ]);
        let corner = |b: &Judged| b.scanned.corners[0].map(|v| v as i32);
        let order: Vec<[i32; 2]> = desk.books().iter().map(corner).collect();
        assert_eq!(
            order,
            [[0, 10], [30, 20], [60, 0], [0, 170], [30, 150], [60, 230]]
        );
    }

    #[test]
    fn overlap_goes_by_the_outlines_themselves() {
        let square = |x: f64| [[x, 0.0], [x + 10.0, 0.0], [x + 10.0, 10.0], [x, 10.0]];
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-9, "{a} is not {b}");
        near(overlap(&square(0.0), &square(0.0)), 1.0);
        near(overlap(&square(0.0), &square(5.0)), 1.0 / 3.0);
        near(overlap(&square(0.0), &square(20.0)), 0.0);
        let mut backwards = square(5.0);
        backwards.reverse();
        near(overlap(&square(0.0), &backwards), 1.0 / 3.0);
        // Two thin spines side by side, both leaning.
        let lean = |x: f64| turned([x, 0.0, x + 20.0, 400.0], 0.0);
        let about = |q: Quad| {
            let (sin, cos) = 0.7_f64.sin_cos();
            q.map(|[x, y]| [x * cos - y * sin, x * sin + y * cos])
        };
        near(overlap(&about(lean(0.0)), &about(lean(20.0))), 0.0);
        near(overlap(&about(lean(0.0)), &about(lean(0.0))), 1.0);
    }
}
