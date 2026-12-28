//! The copy of Hardcover on this computer, downloaded from a pretend one.

use std::fs;
use std::path::Path;

use tempfile::TempDir;

use super::*;
use crate::hardcover_copy::{Download, Pages, build};
use crate::{Hardcover, LocalLibrary};

const DATE: &str = "2026-12-26";

fn entry(id: u64, title: &str, author: &str, more: Value) -> Value {
    let mut entry = json!({
        "id": id, "slug": title.to_lowercase().replace(' ', "-"), "title": title, "subtitle": null,
        "release_year": 1990, "editions_count": 2, "alternative_titles": [],
        "contributions": [{"author": {"name": author}}, {"author": null}, {"author": {"name": author}}],
        "book_series": [], "editions": [],
    });
    let more = more.as_object().unwrap().clone();
    entry.as_object_mut().unwrap().extend(more);
    entry
}

fn catalogue() -> Vec<Value> {
    vec![
        entry(
            1,
            "Emma",
            "Jane Austen",
            json!({"editions": [{"isbn_13": "9780141439587", "isbn_10": "0141439580"},
                                {"isbn_13": null, "isbn_10": "0441172717"}]}),
        ),
        entry(
            4,
            "Utility of Fences",
            "Ridgley Minos",
            json!({"book_series": [{"position": 2.0, "series": {"id": 7, "name": "Garden Walls"}}], "subtitle": "A History",
                   "alternative_titles": ["Hedgerows"], "release_year": null}),
        ),
        entry(7, "Nameless", "Nobody", json!({"title": null})),
        entry(9, "Broken", "Nobody", json!({"contributions": "odd"})),
        entry(
            10,
            "Crimson Lanterns",
            "Bertha Mason",
            json!({"slug": "another", "editions_count": 9}),
        ),
        entry(12, "Crimson Lanterns", "Oswald Quimby", json!({})),
        entry(14, "Odd One Out", "Crimson Lanterns", json!({})),
        entry(
            15,
            "Velvet Harbour",
            "Bertha Mason",
            json!({"editions_count": 1}),
        ),
        entry(
            16,
            "The Old Velvet Harbour",
            "Agnes Grey",
            json!({"editions_count": 900}),
        ),
    ]
}

/// Gives two books at a time, and the statuses first. Notes the `after` of each question.
struct Site {
    statuses: Mutex<Vec<u16>>,
    /// Fails for good after this many pages.
    pages: usize,
    asked: Mutex<Vec<u64>>,
}

fn site(statuses: &[u16], pages: usize) -> Arc<Site> {
    Arc::new(Site {
        statuses: Mutex::new(statuses.to_vec()),
        pages,
        asked: Mutex::default(),
    })
}

impl Transport for Site {
    fn send(&self, request: Request) -> Result<Reply, String> {
        let reply = |status, body: Value| {
            let body = body.to_string().into_bytes();
            Ok(Reply { status, body })
        };
        if let Some(status) = self.statuses.lock().unwrap().pop() {
            return reply(status, json!({"error": "secret is no good"}));
        }
        let post = request.post.unwrap();
        let Some(after) = post["variables"]["after"].as_u64() else {
            return reply(200, json!({"data": {"books": [{"id": 16}]}}));
        };
        let mut asked = self.asked.lock().unwrap();
        if asked.len() >= self.pages {
            return Err("no network".into());
        }
        asked.push(after);
        let books = catalogue().into_iter();
        let books = books.filter(|b| b["id"].as_u64().unwrap() > after).take(2);
        reply(200, json!({"data": {"books": books.collect::<Vec<_>>()}}))
    }
}

fn download(site: &Arc<Site>, folder: &Path, today: &str) -> anyhow::Result<Pages> {
    let pages = Pages::new(folder);
    Download::new("Bearer secret")
        .over(site.clone(), Arc::new(FakeClock::default()))
        .run(&pages, today)?;
    Ok(pages)
}

/// The folder has to be kept for as long as the copy is used.
fn copy() -> (TempDir, Arc<Hardcover>) {
    let folder = TempDir::new().unwrap();
    let pages = download(&site(&[], 99), &folder.path().join("pages"), DATE).unwrap();
    let target = folder.path().join("index");
    let made = build(&pages, &target).unwrap();
    assert_eq!((made.books, made.left_out, made.unreadable), (7, 1, 1));
    let local = LocalLibrary::open_as("Hardcover", &target).unwrap();
    assert_eq!((local.date(), local.books()), (DATE, 7));
    // There is no answer to requests, so any would fail.
    let hardcover = Hardcover::new("", None)
        .over(site(&[], 0), Arc::new(FakeClock::default()))
        .with_local(Some(local));
    (folder, Arc::new(hardcover))
}

fn look(texts: &[&str]) -> Option<Book> {
    let (_folder, hardcover) = copy();
    let lines = texts.iter().enumerate();
    let lines = lines.map(|(i, t)| line(t, 10.0 * i as f64, 10.0, 9.0, 200.0));
    let library = Arc::new(ShelfLibrary(vec![]));
    let mut look = SecondLook::new(library, false, None, Some(hardcover));
    let found = [(region(lines.collect()), None)];
    look.look(&found, true, None).unwrap().swap_remove(0).1
}

#[test]
fn answers_have_the_form_of_the_websites() {
    let (_folder, hardcover) = copy();
    let docs = hardcover.get(&[("q", "emma austen")]).unwrap();
    let expected = json!({"key": "hardcover:emma", "title": "Emma", "author_name": ["Jane Austen"],
                          "first_publish_year": 1990, "isbn": ["9780141439587"]});
    assert_eq!(docs[..], [expected]);
    // subtitles, other titles and series can be searched for, but don't show
    for q in ["fences history", "hedgerows minos", "garden walls"] {
        let docs = hardcover.get(&[("q", q)]).unwrap();
        assert_eq!(docs[0]["title"], "Utility of Fences", "{q}");
        assert_eq!(docs[0].get("series_name"), None);
    }
    // unless it is the series that is searched for
    let docs = hardcover
        .get(&[("q", "series_name:(garden walls)")])
        .unwrap();
    let series = book(&docs[0], 0.0).series.swap_remove(0);
    assert_eq!((&*series.name, &*series.position), ("Garden Walls", "2"));
}

#[test]
fn every_isbn_is_found_however_it_is_written() {
    let (_folder, hardcover) = copy();
    let count = |isbn| hardcover.get(&[("isbn", isbn)]).unwrap().len();
    for isbn in ["9780141439587", "0441172717", "9780441172719"] {
        assert_eq!(count(isbn), 1, "{isbn}");
    }
    assert_eq!(count("9791032305690"), 0);
}

#[test]
fn finds_books_without_the_network() {
    let book = look(&["CRIMSON LANTERNS", "OSWALD QUIMBY"]).unwrap();
    assert_eq!(book.key, "hardcover:crimson-lanterns");
    assert_eq!(book.basis, "found on Hardcover, not on Open Library");
    assert_eq!(look(&["CRIMSON TIDE", "SOMEBODY ELSE"]), None);
}

#[test]
fn sees_through_joined_and_misread_words() {
    for texts in [
        ["CRIMSONLANTERNS", "OSWALDQUIMBY"],
        ["CRIMSOM LANTEBNS", "OSWALO QUIMBV"],
    ] {
        let book = look(&texts).unwrap();
        assert_eq!(book.title, "Crimson Lanterns", "{texts:?}");
        assert!(book.basis.starts_with("found on Hardcover"));
    }
}

#[test]
fn of_books_with_one_title_the_closest_author_counts() {
    // Too far off to count as the author, but closer than the other, which has more editions.
    let book = look(&["CRIMSONLANTERNS", "QUIMDV"]).unwrap();
    assert_eq!(book.authors, ["Oswald Quimby"]);
}

#[test]
fn just_the_right_title_goes_before_popular_ones() {
    assert_eq!(look(&["VELVET HARBOUR"]).unwrap().title, "Velvet Harbour");
}

#[test]
fn a_title_entered_as_an_author_rules_nothing_out() {
    assert_eq!(
        look(&["CRIMSON LANTERNS"]).unwrap().title,
        "Crimson Lanterns"
    );
    let name = look(&["BERTHA MASON"]); // who has more than one book, as real authors do
    assert_eq!(name, None);
}

#[test]
fn a_download_carries_on_where_it_stopped() {
    let folder = TempDir::new().unwrap();
    let stopped = download(&site(&[], 1), folder.path(), DATE).err().unwrap();
    assert!(stopped.to_string().contains("carries on"), "{stopped}");
    assert!(build(&Pages::new(folder.path()), &folder.path().join("index")).is_err());
    let again = site(&[], 99);
    let pages = download(&again, folder.path(), "2027-01-01").unwrap();
    assert_eq!(*again.asked.lock().unwrap(), [4, 9, 12, 15, 16]);
    assert_eq!(
        fs::read_to_string(folder.path().join("date")).unwrap(),
        DATE
    );
    // and there is nothing left to ask for once it is complete
    let idle = site(&[], 0);
    assert!(pages.is_complete() && download(&idle, folder.path(), DATE).is_ok());
}

#[test]
fn requests_are_a_second_apart() {
    let (folder, clock) = (TempDir::new().unwrap(), Arc::new(FakeClock::default()));
    let download = Download::new("secret").over(site(&[], 99), clock.clone());
    download.run(&Pages::new(folder.path()), DATE).unwrap();
    assert_eq!(
        *clock.waits.lock().unwrap(),
        [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    );
}

#[test]
fn hitches_are_waited_out_but_refusals_are_not() {
    let folder = TempDir::new().unwrap();
    assert!(download(&site(&[429, 503, 408], 99), &folder.path().join("a"), DATE).is_ok());
    let refused = site(&[401], 99);
    let failed = download(&refused, &folder.path().join("b"), DATE);
    let failed = failed.err().unwrap().to_string();
    assert!(
        failed.contains("HTTP 401") && !failed.contains("secret"),
        "{failed}"
    );
    assert!(refused.asked.lock().unwrap().is_empty());
}
