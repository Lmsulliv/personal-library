//! One bookshelf in several photos: which outlines are of the same book.
//!
//! Everything here is in one picture of the whole shelf, into which the outlines of each photo have
//! been moved.

use crate::fuzz::ratio;
use crate::grouping::reread;
use crate::marks::{agreement, part_within};
use crate::matching::is_alnum;
use crate::types::{Quad, Region};

/// Outlines of one book in two photos agree at least this much (shared area over combined area).
const SAME_PLACE: f64 = 0.4;
/// This much is enough if they show the same text.
const NEARBY: f64 = 0.15;
/// The text of two outlines is the same, or that of different books (0 to 1).
const SAME_TEXT: f64 = 0.6;
const OTHER_TEXT: f64 = 0.35;
/// Outlines that others cover this much are of nothing new.
const COVERED: f64 = 0.4;
/// A book may be this far within another outline, or that within it, and still be a book by itself.
const BETWEEN: f64 = 0.7;
/// The text of a book that was moved is this much the same in two photos.
const MOVED_TEXT: f64 = 0.75;

/// A book as it was seen in one of the photos.
#[derive(Clone, Debug)]
pub struct Sight {
    pub photo: usize,
    /// How well the photo shows it, compared with other photos: more is sharper.
    pub worth: f64,
    /// Whether it touches the edge of the photo, so that part of the book may be missing.
    pub cut: bool,
    pub region: Region,
}

/// A book on the shelf.
#[derive(Clone, Debug)]
pub struct Shelved {
    /// As the sharpest photo that has all of it shows it.
    pub region: Region,
    /// Which photo that is.
    pub photo: usize,
    /// The same book in other photos, sharpest first.
    pub others: Vec<Region>,
    /// All photos that it is in.
    pub photos: Vec<usize>,
}

impl Shelved {
    /// The book with what could be read of it in all the photos together. None if the others add
    /// nothing.
    pub fn together(&self) -> Option<Region> {
        let mut lines = self.region.lines.clone();
        for other in &self.others {
            let before = lines.into_iter().map(|l| (l, 1.0)).collect();
            // Of two readings that are as full, the sharper one stays.
            let again = other.lines.iter().map(|l| (l.clone(), 0.95)).collect();
            lines = reread(before, again, Vec::new());
        }
        (lines != self.region.lines).then(|| Region {
            lines,
            ..self.region.clone()
        })
    }
}

/// Letters and digits only, as spaces and marks are often misread.
fn letters(region: &Region) -> String {
    let text = region.lines.iter().flat_map(|l| l.text.chars());
    let kept = text.filter(|&c| is_alnum(c));
    kept.flat_map(char::to_lowercase).collect()
}

/// How alike the texts of two outlines are, 0 to 1. None if there is too little to tell.
fn text_alike(a: &str, b: &str) -> Option<f64> {
    let enough = |t: &str| t.chars().count() >= 4;
    (enough(a) && enough(b)).then(|| ratio(a, b) / 100.0)
}

struct Place {
    outline: Quad,
    worth: f64,
    text: String,
    book: Shelved,
}

impl Place {
    /// Add how another photo shows the book. If that is better, it is what counts from now on.
    fn see(&mut self, sight: &Sight, text: &str) {
        let book = &mut self.book;
        let mut other = sight.region.clone();
        // A photo that has only part of a book comes after those that have all of it.
        if !sight.cut && sight.worth > self.worth {
            std::mem::swap(&mut book.region, &mut other);
            (book.photo, self.worth) = (sight.photo, sight.worth);
            (self.outline, self.text) = (sight.region.outline(), text.to_owned());
        }
        if book.region.isbn.is_none() {
            book.region.isbn = other.isbn.clone();
        }
        if book.region.marks.is_empty() {
            book.region.marks = other.marks.clone();
        }
        book.others.push(other);
        book.photos.push(sight.photo);
    }
}

/// How surely an outline is of the book that is known to be at a place; None if it isn't.
fn same(sight: &Sight, outline: &Quad, text: &str, place: &Place) -> Option<f64> {
    let fit = if sight.cut {
        // Only part of the book may be there.
        part_within(outline, &place.outline).max(part_within(&place.outline, outline))
    } else {
        agreement(outline, &place.outline)
    };
    let alike = text_alike(text, &place.text);
    let same = match alike {
        Some(alike) if alike >= SAME_TEXT => fit >= NEARBY,
        // Another book may stand there by now, or the next one is a little out of place.
        Some(alike) if alike < OTHER_TEXT => fit >= 0.7,
        _ => fit >= SAME_PLACE,
    };
    same.then(|| fit + alike.unwrap_or(0.5))
}

/// Whether an outline is round books that are known, or round a part of one.
fn known(outline: &Quad, text: &str, places: &[Place]) -> bool {
    let over: Vec<(f64, &Place)> = places
        .iter()
        .map(|p| (part_within(outline, &p.outline), p))
        .filter(|(part, _)| *part > 0.0)
        .collect();
    // With text of its own it is another book, a little out of place between two that are known.
    let between = over.iter().all(|(part, place)| {
        *part < BETWEEN && text_alike(text, &place.text).is_some_and(|alike| alike < OTHER_TEXT)
    });
    let covered: f64 = over.iter().map(|(part, _)| part).sum();
    let least = if between { BETWEEN } else { 0.5 };
    let holds = |(_, p): &(f64, &Place)| part_within(&p.outline, outline) >= least;
    !between && covered >= COVERED || over.iter().any(holds)
}

/// Leave out books that were moved between two photos, where an earlier or blurred one shows them:
/// such a book is at one place in one photo and at another in the other, though each photo shows
/// both places. `covers` says whether a photo shows a point.
fn without_moved(places: Vec<Place>, covers: &dyn Fn(usize, [f64; 2]) -> bool) -> Vec<Place> {
    let middle = |p: &Place| [0, 1].map(|k| p.outline.iter().map(|c| c[k]).sum::<f64>() / 4.0);
    let same_text = |a: &Place, b: &Place| {
        let enough = a.text.chars().count().min(b.text.chars().count()) >= 8;
        enough && ratio(&a.text, &b.text) >= 100.0 * MOVED_TEXT
    };
    let gone = |i: usize| {
        let place = &places[i];
        let alike = (0..places.len()).filter(|&j| j != i && same_text(place, &places[j]));
        // Volumes of a series often show the same text, but there are more than two of them.
        let [other] = alike.collect::<Vec<_>>()[..] else {
            return false;
        };
        let (a, b) = (&place.book, &places[other].book);
        place.worth < places[other].worth
            && a.others.is_empty()
            && a.photo != b.photo
            && b.photos.iter().all(|&p| p != a.photo)
            && covers(b.photo, middle(place))
            && covers(a.photo, middle(&places[other]))
    };
    let gone: Vec<bool> = (0..places.len()).map(gone).collect();
    let kept = places.into_iter().zip(gone).filter(|(_, gone)| !gone);
    kept.map(|(place, _)| place).collect()
}

/// Find out which outlines in different photos are of the same book. The photo that shows a book
/// best decides on its outline, and the others add what it lacks. `covers` says whether a photo shows a
/// point of the shelf.
pub fn join(sights: Vec<Sight>, covers: &dyn Fn(usize, [f64; 2]) -> bool) -> Vec<Shelved> {
    // Photos in order of sharpness. A book that is whole in any photo goes before one cut off.
    let mut photos: Vec<usize> = sights.iter().map(|s| s.photo).collect();
    photos.sort_unstable();
    photos.dedup();
    let typical = |photo: &usize| {
        let mut worth: Vec<f64> = sights
            .iter()
            .filter(|s| s.photo == *photo)
            .map(|s| s.worth)
            .collect();
        worth.sort_by(f64::total_cmp);
        worth[worth.len() / 2]
    };
    photos.sort_by(|a, b| typical(b).total_cmp(&typical(a)));

    let mut places: Vec<Place> = Vec::new();
    for cut in [false, true] {
        for &photo in &photos {
            let own: Vec<(&Sight, Quad, String)> = sights
                .iter()
                .filter(|s| s.photo == photo && s.cut == cut)
                .map(|s| (s, s.region.outline(), letters(&s.region)))
                .collect();
            let mut pairs = Vec::new();
            for (i, (sight, outline, text)) in own.iter().enumerate() {
                let fits = places.iter().enumerate();
                pairs
                    .extend(fits.filter_map(|(j, p)| Some((same(sight, outline, text, p)?, i, j))));
            }
            // Best first, each once: two outlines in a photo are two books.
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
            let (mut placed, mut taken) = (vec![false; own.len()], vec![false; places.len()]);
            for (_, i, j) in pairs {
                if placed[i] || taken[j] {
                    continue;
                }
                (placed[i], taken[j]) = (true, true);
                places[j].see(own[i].0, &own[i].2);
            }
            let before = places.len();
            for ((sight, outline, text), placed) in own.into_iter().zip(placed) {
                if !placed && !known(&outline, &text, &places[..before]) {
                    places.push(Place {
                        outline,
                        worth: sight.worth,
                        text,
                        book: Shelved {
                            region: sight.region.clone(),
                            photo,
                            others: Vec::new(),
                            photos: vec![photo],
                        },
                    });
                }
            }
        }
    }
    let places = without_moved(places, covers);
    places.into_iter().map(|p| p.book).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Line;

    /// A standing book at x, 20 wide, with a title down it.
    fn book(x: f64, title: &str) -> Region {
        let quad = [
            [x + 15.0, 20.0],
            [x + 15.0, 180.0],
            [x + 5.0, 180.0],
            [x + 5.0, 20.0],
        ];
        let lines = if title.is_empty() {
            vec![]
        } else {
            vec![Line::from_quad(title, quad)]
        };
        Region::new([x, 0.0, x + 20.0, 200.0], lines)
    }

    fn sight(photo: usize, worth: f64, region: Region) -> Sight {
        Sight {
            photo,
            worth,
            cut: false,
            region,
        }
    }

    fn titles(shelf: &[Shelved]) -> Vec<String> {
        shelf.iter().map(|s| s.region.text()).collect()
    }

    #[test]
    fn a_book_in_two_photos_is_one_book() {
        let far = [
            book(0.0, "DUNF"),
            book(20.0, ""),
            book(40.0, "EMMA WOODHOUSE"),
        ];
        let near = [book(2.0, "DUNE"), book(21.0, "PERSUASION")];
        let mut all: Vec<Sight> = far.map(|r| sight(0, 1.0, r)).to_vec();
        all.extend(near.map(|r| sight(1, 3.0, r)));
        let shelf = join(all, &|_, _| true);
        assert_eq!(titles(&shelf), ["DUNE", "PERSUASION", "EMMA WOODHOUSE"]);
        assert_eq!(shelf.iter().map(|s| s.photo).collect::<Vec<_>>(), [1, 1, 0]);
        assert_eq!(shelf[0].others[0].text(), "DUNF");
    }

    #[test]
    fn text_tells_neighbours_apart_when_outlines_are_out_of_place() {
        // Off by over half a spine, so each is nearer to the wrong one.
        let mut all = vec![
            sight(0, 1.0, book(12.0, "NORTHANGER ABBEY")),
            sight(0, 1.0, book(32.0, "SENSE AND SENSIBILITY")),
        ];
        all.push(sight(1, 3.0, book(0.0, "NORTHANGER ABBEY")));
        all.push(sight(1, 3.0, book(20.0, "SENSE AND SENSIBILITY")));
        let shelf = join(all, &|_, _| true);
        assert_eq!(shelf.len(), 2);
        assert!(shelf.iter().all(|s| s.others[0].text() == s.region.text()));
    }

    #[test]
    fn an_outline_round_known_books_is_left_out() {
        let mut wide = book(0.0, "");
        wide.bbox[2] = 60.0;
        let near = [book(0.0, "ONE"), book(20.0, "TWO"), book(40.0, "THREE")];
        let mut all = vec![sight(0, 1.0, wide)];
        all.extend(near.map(|r| sight(1, 3.0, r)));
        assert_eq!(titles(&join(all, &|_, _| true)), ["ONE", "TWO", "THREE"]);
    }

    #[test]
    fn a_book_cut_off_by_a_photo_gives_way_to_the_whole_one() {
        let mut part = book(0.0, "THE LAST");
        part.bbox[3] = 90.0;
        let cut = Sight {
            cut: true,
            ..sight(1, 3.0, part)
        };
        let shelf = join(
            vec![sight(0, 1.0, book(0.0, "THE LAST UNICORN")), cut],
            &|_, _| true,
        );
        assert_eq!(titles(&shelf), ["THE LAST UNICORN"]);
        assert_eq!((shelf[0].photo, shelf[0].others.len()), (0, 1));
    }

    #[test]
    fn a_book_that_replaced_another_does_not_take_its_text() {
        let shelf = join(
            vec![
                sight(0, 1.0, book(5.0, "MOBY DICK")),
                sight(1, 3.0, book(0.0, "FRANKENSTEIN")),
            ],
            &|_, _| true,
        );
        assert_eq!(titles(&shelf), ["FRANKENSTEIN"]);
        assert!(shelf[0].others.is_empty());
    }

    #[test]
    fn what_one_photo_lacks_is_read_in_another() {
        let mut author = book(0.0, "");
        author.lines = vec![Line::from_box("AUSTEN", 2.0, 185.0, 16.0, 6.0)];
        let shelf = join(
            vec![
                sight(0, 1.0, author),
                sight(1, 3.0, book(0.0, "PERSUASION")),
            ],
            &|_, _| true,
        );
        let both = shelf[0].together().unwrap();
        assert_eq!(both.text(), "PERSUASION / AUSTEN");
        assert!(
            join(vec![sight(0, 1.0, book(0.0, "EMMA"))], &|_, _| true)[0]
                .together()
                .is_none()
        );
    }

    #[test]
    fn the_photo_that_shows_a_book_best_gives_its_outline() {
        // The first photo is the better one, but not at its edge.
        let shelf = join(
            vec![
                sight(0, 3.0, book(100.0, "EMMA WOODHOUSE")),
                sight(0, 3.0, book(80.0, "PERSUASION")),
                sight(0, 0.5, book(18.0, "MOBY DICK")),
                sight(1, 1.0, book(4.0, "MOBY DICK")),
                sight(1, 1.0, book(24.0, "GULLIVER")),
            ],
            &|_, _| true,
        );
        assert_eq!(shelf.len(), 4);
        let moby = shelf.iter().find(|s| s.region.text() == "MOBY DICK");
        let moby = moby.unwrap();
        assert_eq!((moby.photo, moby.region.bbox[0]), (1, 4.0));
        assert!(titles(&shelf).contains(&"GULLIVER".into()));
    }

    #[test]
    fn a_book_out_of_place_between_others_is_kept_if_it_has_other_text() {
        let shelf = |title: &str| {
            let near = [book(0.0, "PERSUASION"), book(20.0, "MOBY DICK")];
            let mut all = near.map(|r| sight(1, 3.0, r)).to_vec();
            all.push(sight(0, 1.0, book(10.0, title)));
            titles(&join(all, &|_, _| true))
        };
        assert_eq!(shelf("GULLIVER"), ["PERSUASION", "MOBY DICK", "GULLIVER"]);
        assert_eq!(shelf(""), ["PERSUASION", "MOBY DICK"]);
    }

    #[test]
    fn a_book_that_was_moved_is_shown_once() {
        let all = || {
            vec![
                sight(0, 1.0, book(400.0, "THE LAST UNICORN")),
                sight(1, 3.0, book(0.0, "THE LAST UNICORN")),
            ]
        };
        let shelf = join(all(), &|_, _| true);
        assert_eq!(shelf.len(), 1);
        assert_eq!(shelf[0].region.bbox[0], 0.0);
        // Two copies, if the sharper photo doesn't show the place of the other.
        assert_eq!(
            join(all(), &|photo, [x, _]| photo == 0 || x < 100.0).len(),
            2
        );
        // Or if one photo has both.
        let mut both = all();
        both.push(sight(0, 1.0, book(2.0, "THE LAST UNICORN")));
        assert_eq!(join(both, &|_, _| true).len(), 2);
    }
}
