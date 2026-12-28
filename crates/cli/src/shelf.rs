//! Several photos of one bookshelf: which ones those are, and what they show together.
//!
//! Photos are marked as being of one shelf with `--shelf`, or in a file `shelves.json` in the
//! folder they are in, which has the names of shelves with those of their photos:
//!
//! ```json
//! { "Bedroom": ["IMG_1.jpg", "IMG_2.heic"], "Hall": ["IMG_7.jpg", "IMG_8.jpg"] }
//! ```

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use bookspotter_core::shelf::{Shelved, Sight, join};
use bookspotter_core::{Quad, Region};
use bookspotter_vision::align::{Place, align};
use bookspotter_vision::colour;
use bookspotter_vision::stitch::{Canvas, Copies, stitch};
use opencv::core::Mat;

pub const MARKS: &str = "shelves.json";
/// Outlines closer to the edge of a photo than this share of its short side may be cut off.
const EDGE: f64 = 0.006;
/// Photos that are less alike than this at one place show different things there.
const SAME_THING: f64 = 0.55;

/// The shelves marked in a folder, with their photos. Empty if none are.
pub fn marked(folder: &Path) -> Result<Vec<(String, Vec<PathBuf>)>> {
    let path = folder.join(MARKS);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let read = || -> Result<Vec<(String, Vec<PathBuf>)>> {
        let text = std::fs::read_to_string(&path)?;
        // Unlike a plain map, this keeps the order of the file.
        let shelves: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&text)?;
        let shelves = shelves.into_iter().map(|(name, photos)| {
            let photos: Vec<String> = serde_json::from_value(photos)
                .with_context(|| format!("\"{name}\" needs a list of photos"))?;
            let photos: Vec<PathBuf> = photos.iter().map(|p| folder.join(p)).collect();
            for photo in &photos {
                ensure!(photo.is_file(), "\"{name}\": no photo {}", photo.display());
            }
            Ok((name, photos))
        });
        shelves.collect()
    };
    read().with_context(|| format!("cannot use {}", path.display()))
}

/// A bookshelf put together from photos.
pub struct Whole {
    pub picture: Mat,
    /// The books, with outlines in the picture.
    pub books: Vec<Shelved>,
    /// The photos that didn't fit with the others, by their place in the list.
    pub left: Vec<usize>,
}

/// Put photos of one shelf together, given with what was read in each. None if no two fit.
pub fn whole(photos: &[(Mat, Vec<Region>)]) -> Result<Option<Whole>> {
    let images: Vec<&Mat> = photos.iter().map(|p| &p.0).collect();
    let places = align(&images)?;
    let left: Vec<usize> = (0..photos.len()).filter(|&i| places[i].is_none()).collect();
    let used: Vec<(usize, &Place)> = places
        .iter()
        .enumerate()
        .filter_map(|(i, place)| Some((i, place.as_ref()?)))
        .collect();
    if used.len() < 2 {
        return Ok(None);
    }
    let outlines: Vec<Quad> = used
        .iter()
        .flat_map(|&(i, place)| photos[i].1.iter().map(move |r| (r, place)))
        .map(|(region, place)| region.outline().map(|p| place.enter(p)))
        .collect();
    let layers: Vec<(&Mat, &Place)> = used.iter().map(|&(i, place)| (images[i], place)).collect();
    let places: Vec<&Place> = layers.iter().map(|l| l.1).collect();
    let canvas = Canvas::round(&places, &outlines);

    let mut sights = Vec::with_capacity(outlines.len());
    for (photo, &(i, place)) in used.iter().enumerate() {
        for region in &photos[i].1 {
            let outline = region.outline();
            let middle = [0, 1].map(|k| outline.iter().map(|p| p[k]).sum::<f64>() / 4.0);
            sights.push(Sight {
                photo,
                worth: place.worth_at(middle),
                cut: outline.iter().any(|&p| place.depth(p) < EDGE),
                region: region.moved(|p| canvas.enter(place.enter(p))),
            });
        }
    }
    let covers = |photo: usize, point: [f64; 2]| {
        let place = places[photo];
        place.depth(place.leave(canvas.leave(point))) > EDGE
    };
    let mut books = join(sights, &covers);
    // Something without text that a better photo doesn't show is no book that was missed there. It
    // was moved, or isn't on the shelf.
    let copies = Copies::new(&layers, &canvas)?;
    books.retain(|book| {
        let outline = book.region.outline();
        let differs = |&other: &usize| {
            !book.photos.contains(&other)
                && places[other].worth() > places[book.photo].worth()
                && outline.iter().all(|&p| covers(other, p))
                && copies.alike(book.photo, other, &outline) < SAME_THING
        };
        !book.region.lines.is_empty() || !(0..places.len()).any(|p| differs(&p))
    });
    let shown: Vec<(Quad, usize)> = books
        .iter()
        .map(|b| (b.region.outline(), b.photo))
        .collect();
    let picture = stitch(&layers, &canvas, &shown)?;
    for book in &mut books {
        // The colours are compared between books, so take them all from the one picture.
        book.region.look = colour::of_book(&picture, &book.region)?;
        book.photo = used[book.photo].0;
    }
    Ok(Some(Whole {
        picture,
        books,
        left,
    }))
}

#[cfg(test)]
mod tests {
    use bookspotter_core::Line;
    use opencv::core::{CV_8UC3, Scalar};
    use opencv::imgproc::{FILLED, rectangle};
    use opencv::prelude::*;

    use super::*;

    #[test]
    fn shelves_are_marked_in_a_file() {
        let dir = tempfile::tempdir().unwrap();
        assert!(marked(dir.path()).unwrap().is_empty());
        for name in ["a.jpg", "b.jpg", "c.jpg"] {
            std::fs::write(dir.path().join(name), "").unwrap();
        }
        let file = dir.path().join(MARKS);
        std::fs::write(
            &file,
            r#"{"Hall": ["c.jpg", "a.jpg"], "Bedroom": ["b.jpg"]}"#,
        )
        .unwrap();
        let shelves = marked(dir.path()).unwrap();
        assert_eq!(shelves[0].0, "Hall");
        assert_eq!(
            shelves[0].1,
            [dir.path().join("c.jpg"), dir.path().join("a.jpg")]
        );
        assert_eq!(shelves[1].0, "Bedroom");
        for (wrong, why) in [
            (r#"{"Hall": ["d.jpg"]}"#, "no photo"),
            (r#"{"Hall": "a.jpg"}"#, "needs a list"),
        ] {
            std::fs::write(&file, wrong).unwrap();
            let error = format!("{:#}", marked(dir.path()).unwrap_err());
            assert!(error.contains(why) && error.contains(MARKS), "{error}");
        }
    }

    /// Standing books, 60 wide, each with patches that tell it from the others.
    fn drawn(seed: u32) -> Mat {
        let mut image =
            Mat::new_rows_cols_with_default(600, 1200, CV_8UC3, Scalar::all(60.0)).unwrap();
        let mut dice = seed;
        let mut below = |most: u32| {
            dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((dice >> 8) % most) as i32
        };
        for book in 0..18 {
            for _ in 0..90 {
                let (x, y) = (60 + book * 60 + below(48), 80 + below(420));
                let patch = opencv::core::Rect::new(x, y, 4 + below(8), 4 + below(16));
                let shade = [0; 3].map(|_| f64::from(30 + below(220)));
                let shade = Scalar::new(shade[0], shade[1], shade[2], 0.0);
                rectangle(&mut image, patch, shade, FILLED, 8, 0).unwrap();
            }
        }
        image
    }

    fn books(which: std::ops::Range<i32>, left: f64) -> Vec<Region> {
        let book = |i: i32| {
            let x = 60.0 + 60.0 * f64::from(i) - left;
            let title = format!("{0}{0}{0} TITLE {i}", char::from(b'A' + i as u8));
            let line = Line::from_box(title, x + 5.0, 100.0, 50.0, 12.0);
            Region::new([x, 80.0, x + 58.0, 520.0], vec![line])
        };
        which.map(book).collect()
    }

    #[test]
    fn photos_of_parts_make_one_shelf_with_each_book_once() {
        let shelf = drawn(5);
        let part = |x: i32, wide: i32| {
            let area = opencv::core::Rect::new(x, 0, wide, 600);
            Mat::roi(&shelf, area).unwrap().try_clone().unwrap()
        };
        let photos = [
            (part(0, 760), books(0..11, 0.0)),
            (drawn(77), books(0..18, 0.0)),
            (part(440, 760), books(7..18, 440.0)),
        ];
        let whole = whole(&photos).unwrap().unwrap();
        assert_eq!(whole.left, [1]); // another shelf
        assert_eq!(whole.books.len(), 18);
        let twice = whole.books.iter().filter(|b| b.others.len() == 1);
        assert_eq!(twice.count(), 4);
        let mut places: Vec<(f64, String)> = whole
            .books
            .iter()
            .map(|b| (b.region.bbox[0], b.region.text()))
            .collect();
        places.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (i, (_, text)) in places.iter().enumerate() {
            assert!(text.ends_with(&format!("TITLE {i}")), "{text} at {i}");
        }
        for (a, b) in places.iter().zip(&places[1..]) {
            assert!((b.0 - a.0 - 60.0).abs() < 2.0);
        }
        assert!(whole.picture.cols() > 1080);
        let alone = [(part(0, 700), books(0..10, 0.0)), (drawn(77), Vec::new())];
        assert!(super::whole(&alone).unwrap().is_none());
    }
}
