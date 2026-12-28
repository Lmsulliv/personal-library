//! The copy of Open Library on this computer, made from small files like those it publishes.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use flate2::Compression;
use flate2::write::GzEncoder;
use tempfile::TempDir;

use super::*;
use crate::dump::{Summary, build};
use crate::local::{isbn_core, isbn_from_core};
use crate::{LocalLibrary, OpenLibrary, closest};

const DATE: &str = "2026-11-30";

fn file(folder: &Path, kind: &str, records: &[Value]) {
    let path = folder.join(format!("ol_dump_{kind}_{DATE}.txt.gz"));
    let mut file = GzEncoder::new(File::create(path).unwrap(), Compression::fast());
    for record in records {
        let (key, kind) = (record["key"].as_str().unwrap(), &record["type"]["key"]);
        let kind = kind.as_str().unwrap();
        writeln!(file, "{kind}\t{key}\t1\t2026-01-01T00:00:00\t{record}").unwrap();
    }
    if kind == "works" {
        writeln!(file, "/type/work\t/works/OL99W\t1\tdate\t{{broken").unwrap();
    }
    file.finish().unwrap();
}

fn record(kind: &str, key: &str, more: Value) -> Value {
    let mut record = json!({"key": key, "type": {"key": format!("/type/{kind}")}});
    record
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    record
}

fn work(n: usize, title: &str, author: usize, more: Value) -> Value {
    let author = json!([{"author": {"key": format!("/authors/OL{author}A")}}]);
    let mut work = record("work", &format!("/works/OL{n}W"), more);
    work["title"] = title.into();
    work["authors"] = author;
    work
}

fn edition(n: usize, work: usize, more: Value) -> Value {
    let mut edition = record("edition", &format!("/books/OL{n}M"), more);
    edition["works"] = json!([{"key": format!("/works/OL{work}W")}]);
    edition
}

fn write_files(folder: &Path) {
    let author =
        |n: usize, name: &str| record("author", &format!("/authors/OL{n}A"), json!({"name": name}));
    let authors = [
        author(1, "Frank Herbert"),
        author(2, "Rick Riordan"),
        author(3, "Émile Zola"),
        author(4, "Herbert Frank"),
    ];
    file(folder, "authors", &authors);
    let named = json!({"name": "Heroes of Olympus"});
    let other = [
        record("series", "/series/OL7L", named),
        record("language", "/languages/eng", json!({"name": "English"})),
    ];
    file(folder, "other", &other);
    let part = |n: &str| json!({"series": [{"series": {"key": "/series/OL7L"}, "position": n}], "subjects": ["Greek mythology"]});
    let works = [
        work(
            1,
            "Dune",
            1,
            json!({"subjects": ["Science fiction", "Deserts"], "covers": [-1, 55], "subtitle": "a novel of Arrakis"}),
        ),
        work(2, "Dune", 4, json!({})),
        work(3, "The Mark of Athena", 2, part("3")),
        work(4, "The Lost Hero", 2, part("1")),
        work(5, "Thérèse Raquin", 3, json!({})),
        work(6, "Never printed", 3, json!({})),
        work(
            7,
            "Philosopher's Stone",
            3,
            json!({"authors": null, "subjects": "odd", "covers": [null]}),
        ),
    ];
    file(folder, "works", &works);
    let mut editions = vec![
        edition(
            1,
            1,
            json!({"publish_date": "June 1984", "isbn_10": ["0441172717"]}),
        ),
        edition(
            2,
            1,
            json!({"publish_date": "c1965", "isbn_13": ["978-0-441-17271-9", "bad"]}),
        ),
        edition(
            3,
            1,
            json!({"publish_date": "12/5/03", "isbn_13": ["9791032305690"]}),
        ),
        edition(4, 2, json!({"publish_date": 1990})),
    ];
    editions.extend(
        (3..=7)
            .filter(|&n| n != 6)
            .map(|n| edition(10 + n, n, json!({}))),
    );
    editions.push(record(
        "edition",
        "/books/OL90M",
        json!({"title": "No work"}),
    ));
    file(folder, "editions", &editions);
}

/// The folder has to be kept for as long as the library is used.
fn library() -> (TempDir, LocalLibrary) {
    let folder = tempfile::tempdir().unwrap();
    write_files(folder.path());
    let target = folder.path().join("index");
    let made = build(folder.path(), &target).unwrap();
    let expected = Summary {
        books: 6,
        left_out: 1,
        unreadable: 1,
    };
    assert_eq!(made, expected);
    let library = LocalLibrary::open(&target).unwrap();
    assert_eq!((library.date(), library.books()), (DATE, 6));
    (folder, library)
}

fn found(library: &LocalLibrary, name: &str, value: &str) -> Vec<String> {
    let docs = library.search(&[(name, value)]).unwrap();
    docs.iter()
        .map(|d| d["key"].as_str().unwrap()[9..].to_string())
        .collect()
}

#[test]
fn answers_have_the_form_of_open_librarys() {
    let (_folder, library) = library();
    let docs = library.search(&[("q", "dune frank herbert")]).unwrap();
    let dune = json!({
        "key": "/works/OL1W", "title": "Dune", "edition_count": 3, "isbn": ["9780441172719"],
        "author_name": ["Frank Herbert"], "subject": ["Science fiction", "Deserts"],
        "first_publish_year": 1965, "cover_i": 55,
    });
    assert_eq!(docs[0], dune); // more editions than the other
    let hero = &library.search(&[("q", "lost hero")]).unwrap()[0];
    let series = book(hero, 1.0).series;
    let series = (&*series[0].key, &*series[0].name, &*series[0].position);
    assert_eq!(series, ("OL7L", "Heroes of Olympus", "1"));
}

#[test]
fn every_kind_of_search_is_understood() {
    let (_folder, library) = library();
    let q = |q: &str| {
        let mut found = found(&library, "q", q);
        found.sort();
        found.join(" ")
    };
    assert_eq!(q("DUNE"), "1W 2W");
    assert_eq!(q("dune arrakis"), "1W"); // in the subtitle
    assert_eq!(q("dune riordan"), ""); // every word must match
    assert_eq!(q("therese zola"), "5W"); // accents don't matter
    assert_eq!(q("philosophers stone"), "7W"); // nor do apostrophes
    assert_eq!(q("desert philosopher"), ""); // subjects are only searched by name
    assert_eq!(q("dunes"), "1W 2W"); // nor do plurals
    assert_eq!(q("title:(dune OR athena OR herbert)"), "1W 2W 3W");
    assert_eq!(q("series_key:OL7L"), "3W 4W");
    assert_eq!(q("series_name:(olympus)"), "3W 4W");
    assert_eq!(q("series_name:\"heroes of olympus\""), "3W 4W");
    assert_eq!(q("series_name:\"olympus heroes\""), "");
    assert_eq!(q("athen* subject:(mythology OR deserts)"), "3W");
    assert_eq!(q("athen* subject:(deserts)"), "");
    assert_eq!(q("herb* subject:(deserts)"), "1W");
    assert_eq!((q(""), q("...")), (String::new(), String::new()));
    assert_eq!(found(&library, "author", "Rick Riordan").len(), 2);
    let one = library.search(&[("author", "Rick Riordan"), ("limit", "1")]);
    assert_eq!(one.unwrap().len(), 1);
    assert!(library.search(&[("q", "publisher:ace")]).is_err());
}

#[test]
fn asking_again_gives_the_same_answer() {
    let (_folder, library) = library();
    let misread = ["athenna", "riordan"].map(String::from);
    let ask = || {
        let dune = library.search(&[("q", "dune")]).unwrap();
        let one = library.search(&[("q", "dune"), ("limit", "1")]).unwrap();
        assert_eq!((dune.len(), one.len()), (2, 1));
        (dune, one, library.misread(&misread).unwrap())
    };
    let first = ask();
    assert!(!first.2.is_empty());
    assert_eq!(ask(), first);
}

#[test]
fn isbns_of_all_editions_are_known() {
    let (_folder, library) = library();
    for isbn in ["9780441172719", "9791032305690"] {
        assert_eq!(found(&library, "isbn", isbn), ["1W"]);
    }
    assert!(found(&library, "isbn", "9780441172710").is_empty()); // wrong check digit
    assert!(found(&library, "isbn", "9780140449136").is_empty());
    for isbn in ["9780441172719", "9791032305690"] {
        assert_eq!(isbn_from_core(isbn_core(isbn).unwrap()), isbn);
    }
    assert_eq!(isbn_core("080442957X"), isbn_core("9780804429573"));
}

#[test]
fn local_answers_need_no_network() {
    let (_folder, local) = library();
    let web = FakeWeb::new(|_| (500, json!({})));
    let library = OpenLibrary::new(None, "", None)
        .over(web.clone(), Arc::new(FakeClock::default()))
        .with_local(Some(local));
    let spine = region(vec![
        line("DUNE", 0.0, 0.0, 40.0, 100.0),
        line("FRANK HERBERT", 0.0, 120.0, 20.0, 100.0),
    ]);
    let book = library.identify(&spine, 3).unwrap().unwrap();
    assert_eq!((&*book.key, book.confidence >= 0.8), ("/works/OL1W", true));
    assert_eq!((web.sent().len(), library.requests()), (0, 0));
}

#[test]
fn words_run_together_are_taken_apart() {
    let (_folder, library) = library();
    let split = |word: &str| library.split(word).map(|parts| parts.join(" "));
    assert_eq!(split("thelosthero").unwrap(), "the lost hero");
    assert_eq!(split("markofathena").unwrap(), "mark of athena");
    assert_eq!(split("riordan"), None); // a word as it is
    assert_eq!(split("thelosthxro"), None); // a part that is no word
    assert_eq!(split("dune"), None); // too short to be two
    assert_eq!(split("losthero1"), None);
}

#[test]
fn words_are_told_from_misread_letters() {
    let (_folder, library) = library();
    assert!(library.is_common("athena") && library.is_common("riordan"));
    assert!(!library.is_common("athxna"));
}

#[test]
fn books_are_found_though_spaces_were_missed() {
    let (_folder, local) = library();
    let web = FakeWeb::new(|_| (500, json!({})));
    let library = OpenLibrary::new(None, "", None)
        .over(web.clone(), Arc::new(FakeClock::default()))
        .with_local(Some(local));
    let library: Arc<dyn Catalogue> = Arc::new(library);
    let title = |texts: &[&str]| {
        let lines = texts.iter().enumerate();
        let lines = lines.map(|(i, t)| line(t, 0.0, 40.0 * i as f64, 300.0, 30.0));
        let found = vec![(region(lines.collect()), None)];
        let looked = SecondLook::new(library.clone(), false, None, None).look(&found, true, None);
        looked.unwrap().swap_remove(0).1.map(|b| b.title)
    };
    assert_eq!(title(&["THELOSTHERO"]).unwrap(), "The Lost Hero");
    assert_eq!(
        title(&["MARKOFATHENA", "RICKRIORDAN"]).unwrap(),
        "The Mark of Athena"
    );
    assert_eq!(title(&["THERESERAQUIN"]), None); // two words may be anyone's
    assert_eq!(title(&["THERESERAQUIN", "ZOLA"]).unwrap(), "Thérèse Raquin");
    assert_eq!(title(&["HEROLOSTTHE"]), None); // not in that order
    assert_eq!(title(&["DUNEOFTHE", "FRANKHERBERT"]), None); // of the what?
    assert_eq!(title(&["RICKRIORDAN"]), None);
    assert!(web.sent().is_empty());
}

#[test]
fn books_are_found_though_letters_were_misread() {
    let (_folder, local) = library();
    let web = FakeWeb::new(|_| (500, json!({})));
    let library = OpenLibrary::new(None, "", None)
        .over(web.clone(), Arc::new(FakeClock::default()))
        .with_local(Some(local));
    let library: Arc<dyn Catalogue> = Arc::new(library);
    let look = |texts: &[&str]| {
        let lines = texts.iter().enumerate();
        let lines = lines.map(|(i, t)| line(t, 0.0, 40.0 * i as f64, 300.0, 30.0));
        let found = vec![(region(lines.collect()), None)];
        let looked = SecondLook::new(library.clone(), false, None, None).look(&found, true, None);
        looked.unwrap().swap_remove(0).1
    };
    let book = look(&["TBE MORK OF ATHCNA", "RICK RIORDNN"]).unwrap();
    assert_eq!(book.title, "The Mark of Athena");
    assert!(!book.is_guess() && book.confidence < 0.8, "{book:?}");
    assert!(book.basis.contains("misread"), "{book:?}");
    // The title by itself may be another book's.
    assert!(look(&["TBE MORK OF ATHCNA"]).is_none_or(|b| b.is_guess()));
    assert!(look(&["RICK RIORDNN"]).is_none());
    assert!(look(&["THE MARSH OF ATHOL", "RICHARD RIDLEY"]).is_none());
    assert!(web.sent().is_empty());
}

#[test]
fn typed_books_are_found_though_misspelled_or_unfinished() {
    let (_folder, library) = library();
    let first = |typed: &str| {
        let docs = closest(typed, library.typed(typed).unwrap());
        docs.first()
            .map(|d| d["key"].as_str().unwrap()[9..].to_string())
    };
    let mark = Some("3W".to_string());
    for typed in [
        "mark of athena",
        "teh mrak of athenna",
        "riordan athina",
        "mark ath",
        "the mark of a",
        "markofathena",
        "mark of athena xyzzy",
        "rick roirdan mark",
    ] {
        assert_eq!(first(typed), mark, "{typed}");
    }
    assert_eq!(first("dnue frank herbret").as_deref(), Some("1W"));
    assert_eq!(first("dune arrakis").as_deref(), Some("1W")); // in the subtitle
    assert_eq!(first("therese raquim").as_deref(), Some("5W"));
    assert_eq!(first("heros of olimpus lost").as_deref(), Some("4W")); // by its series
    assert_eq!((first(""), first("...")), (None, None));
    assert_eq!(first("xyzzy"), None);
}

#[test]
fn a_new_index_replaces_the_old_only_when_complete() {
    let (folder, first) = library();
    drop(first);
    let target = folder.path().join("index");
    let works = folder.path().join(format!("ol_dump_works_{DATE}.txt.gz"));
    let whole = fs::read(&works).unwrap();
    fs::write(&works, &whole[..whole.len() / 2]).unwrap();
    assert!(build(folder.path(), &target).is_err());
    assert_eq!(LocalLibrary::open(&target).unwrap().books(), 6);
    fs::write(&works, &whole).unwrap();
    build(folder.path(), &target).unwrap();
    assert_eq!(LocalLibrary::open(&target).unwrap().books(), 6);
    let left = |name: &str| folder.path().join(name).exists();
    assert!(!left("index.new") && !left("index.old"));
    fs::remove_file(folder.path().join(format!("ol_dump_other_{DATE}.txt.gz"))).unwrap();
    assert!(build(folder.path(), &target).is_err());
}

#[test]
fn unusable_index_is_passed_over() {
    let folder = tempfile::tempdir().unwrap();
    assert!(LocalLibrary::open(&folder.path().join("none")).is_none());
    assert!(LocalLibrary::open(folder.path()).is_none());
    fs::write(folder.path().join("meta.json"), "nonsense").unwrap();
    assert!(LocalLibrary::open(folder.path()).is_none());
}
