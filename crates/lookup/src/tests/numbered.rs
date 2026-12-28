//! Series that show their name large on every spine, and the volume only as a small number.

use bookspotter_core::fuzz;
use bookspotter_core::matching::words;

use super::*;

/// A catalogue on this computer, which finds misread words too.
struct Copy(Vec<Value>);

impl Catalogue for Copy {
    fn quick(&self) -> bool {
        true
    }

    fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
        let q = param(params, "q").unwrap_or_default();
        let (field, wanted) = match q.strip_prefix("series_name:") {
            Some(name) => ("series_name", words(name)),
            None => ("title", words(q)),
        };
        let has = |d: &&Value| {
            let text = words(&d[field].to_string());
            !wanted.is_empty() && wanted.iter().all(|w| text.contains(w))
        };
        let mut found: Vec<Value> = self.0.iter().filter(has).cloned().collect();
        if field == "title" {
            // as Hardcover does
            for doc in &mut found {
                doc["series_key"] = json!([]);
            }
        }
        Ok(Arc::new(found))
    }

    fn misread(&self, wanted: &[String]) -> Result<Vec<Value>, LookupFailed> {
        let has = |d: &&Value| {
            let text = words(&d["title"].to_string());
            let near = |w: &String| text.iter().any(|t| fuzz::ratio(w, t) >= 66.0);
            wanted.iter().filter(|w| near(w)).count() >= wanted.len().min(2)
        };
        let mut found: Vec<Value> = self.0.iter().filter(has).cloned().collect();
        for doc in &mut found {
            doc["series_key"] = json!([]);
        }
        Ok(found)
    }
}

fn manga() -> Vec<Value> {
    let volumes = (1..=12).map(|n| {
        let title = format!("Demon Slayer: Kimetsu no Yaiba, Vol. {n}");
        doc(&title, "Koyoharu Gotouge")
    });
    let mut docs = vec![doc("Demon Slayer", "Linsey Hall")];
    docs[0]["key"] = json!("hardcover:demon-slayer");
    docs.extend(volumes);
    docs
}

/// Each spine is its lines, the first in large letters, and its marks.
fn shelf(backup: Vec<Value>, spines: &[(&[&str], &[&str])]) -> Vec<Option<Book>> {
    let spines = spines.iter().enumerate().map(|(i, (texts, marks))| {
        let x = 50.0 * i as f64;
        let lines = texts.iter().enumerate().map(|(n, text)| {
            let (across, long) = if n == 0 { (30.0, 150.0) } else { (12.0, 60.0) };
            line(text, x, 10.0 + 160.0 * n as f64, across, long)
        });
        let mut region = Region::new([x, 0.0, x + 40.0, 300.0], lines.collect());
        region.marks = marks.iter().map(|m| m.to_string()).collect();
        (region, None)
    });
    let backup: Arc<dyn Catalogue> = Arc::new(Copy(backup));
    SecondLook::new(Arc::new(ShelfLibrary(vec![])), true, None, Some(backup))
        .look(&spines.collect::<Vec<_>>(), true, None)
        .unwrap()
        .into_iter()
        .map(|(_, b)| b)
        .collect()
}

#[test]
fn a_run_of_manga_is_not_a_novel_of_that_name() {
    let books = shelf(
        manga(),
        &[
            (&["DEMON SLAYER"], &[]),
            (&["DENON SLAYER"], &["7"]),
            (&["DEMON SLAVER", "VIII"], &[]),
            (&["DEMON SLAYER", "Vol. 11"], &[]),
        ],
    );
    let books: Vec<Book> = books.into_iter().flatten().collect();
    assert_eq!(books.len(), 4);
    assert!(books.iter().all(|b| b.authors[0] == "Koyoharu Gotouge"));
    assert_eq!(books[0].title, "Demon Slayer: Kimetsu no Yaiba");
    assert!(books[0].is_guess() && books[0].reason.contains("volume not legible"));
    assert_eq!(books[0].series[0].position, "");
    for (book, n) in books[1..].iter().zip([7, 8, 11]) {
        assert_eq!(
            book.title,
            format!("Demon Slayer: Kimetsu no Yaiba, Vol. {n}")
        );
    }
}

#[test]
fn a_single_one_is_not_sure_to_be_the_novel_either() {
    let book = shelf(manga(), &[(&["DEMON SLAYER"], &[])]).swap_remove(0);
    let book = book.unwrap();
    assert!(book.is_guess());
    assert_eq!(book.authors[0], "Koyoharu Gotouge");
}

#[test]
fn the_novel_is_found_by_its_author() {
    let spines: [(&[&str], &[&str]); 2] = [
        (&["DEMON SLAYER", "LINSEY HALL"], &[]),
        (&["DEMON SLAYER"], &[]),
    ];
    let book = shelf(manga(), &spines).swap_remove(0).unwrap();
    assert!(!book.is_guess());
    assert_eq!(book.authors[0], "Linsey Hall");
}

#[test]
fn everything_read_makes_a_volume_sure() {
    let spine: (&[&str], &[&str]) = (&["DEMON SLAYER", "KOYOHARU GOTOUGE"], &["4"]);
    let book = shelf(manga(), &[spine]).swap_remove(0).unwrap();
    assert!(!book.is_guess());
    assert_eq!(book.title, "Demon Slayer: Kimetsu no Yaiba, Vol. 4");
}

#[test]
fn a_number_that_is_no_volume_is_ignored() {
    let spine: (&[&str], &[&str]) = (&["DEMON SLAYER", "101"], &[]);
    let book = shelf(manga(), &[spine, spine]).swap_remove(0).unwrap();
    assert_eq!(book.title, "Demon Slayer: Kimetsu no Yaiba");
}

#[test]
fn volumes_with_titles_of_their_own() {
    let titles = [
        "Fablehaven",
        "Evening Star",
        "Shadow Plague",
        "Dragon Sanctuary",
    ];
    let volumes = titles.iter().enumerate();
    let docs = volumes.map(|(i, t)| volume(t, "Brandon Mull", "F", "Fablehaven", i + 1));
    let spines: [(&[&str], &[&str]); 3] = [
        (&["FABLEHEVEN", "Mull", "II"], &[]),
        (&["FABLEHAVEN", "Mull"], &["3"]),
        (&["Mull", "IV"], &[]), // the name can't be read, but is on the books beside it
    ];
    let books = shelf(docs.collect(), &spines);
    let titles: Vec<&str> = books.iter().flatten().map(|b| &*b.title).collect();
    assert_eq!(
        titles,
        ["Evening Star", "Shadow Plague", "Dragon Sanctuary"]
    );
}

#[test]
fn the_author_tells_series_of_one_name_apart() {
    let by = |author: &str, key: &str, count: usize| -> Vec<Value> {
        let title = |n| {
            format!(
                "{author} {}",
                ["Ash", "Birch", "Cedar", "Dogwood", "Elm"][n - 1]
            )
        };
        let volumes = (1..=count).map(|n| volume(&title(n), author, key, "Five Kingdoms", n));
        volumes.collect()
    };
    let mut docs = by("Toby Neighbors", "T", 5);
    docs.extend(by("Brandon Mull", "M", 4));
    let spines: [(&[&str], &[&str]); 2] = [
        (&["FIVE KINGDOMS", "Mull", "II"], &[]),
        (&["FIVE KINGDOMS", "III"], &[]), // by the same author as the one beside it
    ];
    let books = shelf(docs, &spines);
    let titles: Vec<&str> = books.iter().flatten().map(|b| &*b.title).collect();
    assert_eq!(titles, ["Brandon Mull Birch", "Brandon Mull Cedar"]);
}

#[test]
fn a_misread_name_goes_by_the_spines_around_it() {
    let mut docs = manga();
    docs.extend((1..=14).map(|n| doc(&format!("Demon Slave {n}"), "Takahiro")));
    let slayer: (&[&str], &[&str]) = (&["DEMON SLAYER"], &[]);
    let books = shelf(docs, &[slayer, slayer, (&["DENON SLAVER", "11"], &[])]);
    let title = &books[2].as_ref().unwrap().title;
    assert_eq!(title, "Demon Slayer: Kimetsu no Yaiba, Vol. 11");
}

#[test]
fn a_single_name_has_to_fit_well() {
    let docs = (1..=3).map(|n| doc(&format!("The New Recruit: Episode {n}"), "Andy McNab"));
    assert_eq!(shelf(docs.collect(), &[(&["THERECRUIT"], &[])]), [None]);
}

#[test]
fn a_book_with_the_name_of_its_series_tells_the_volumes_beside_it() {
    let titles = [
        "Sky Raiders",
        "Rogue Knight",
        "Crystal Keepers",
        "Death Weavers",
    ];
    let volumes = titles.iter().enumerate();
    let mut docs: Vec<Value> = volumes
        .map(|(i, t)| volume(t, "Brandon Mull", "K", "Five Kingdoms", i + 1))
        .collect();
    docs.push(doc("Five Kingdoms", "Brandon Mull"));
    let spines: [(&[&str], &[&str]); 2] = [
        (&["FIVE KINGDOMS", "Brandon Mull"], &[]),
        (&["Mull", "IV"], &[]),
    ];
    let books = shelf(docs, &spines);
    let titles: Vec<&str> = books.iter().flatten().map(|b| &*b.title).collect();
    assert_eq!(titles, ["Five Kingdoms", "Death Weavers"]);
    assert!(!books[0].as_ref().unwrap().is_guess());
}

#[test]
fn of_an_authors_series_the_one_on_the_same_shelf_counts() {
    let volumes = |key: &str, name: &str| -> Vec<Value> {
        let each = ["Ash", "Birch", "Cedar", "Dogwood"].iter().enumerate();
        each.map(|(i, t)| volume(&format!("{name} {t}"), "Brandon Mull", key, name, i + 1))
            .collect()
    };
    let mut docs = volumes("F", "Fablehaven");
    docs.extend(volumes("K", "Five Kingdoms"));
    let spine = |x: f64, y: f64, texts: &[&str]| {
        let lines = texts.iter().enumerate();
        let lines = lines.map(|(n, t)| line(t, x, y + 110.0 * n as f64, 30.0, 100.0));
        (
            Region::new([x, y, x + 40.0, y + 300.0], lines.collect()),
            None,
        )
    };
    let found = [
        spine(0.0, 0.0, &["FIVE KINGDOMS", "Mull"]),
        spine(200.0, 0.0, &["Mull", "IV"]),
        spine(200.0, 310.0, &["FABLEHAVEN", "Mull"]), // nearer, but below
    ];
    let backup: Arc<dyn Catalogue> = Arc::new(Copy(docs));
    let mut look = SecondLook::new(Arc::new(ShelfLibrary(vec![])), true, None, Some(backup));
    let books = look.look(&found, true, None).unwrap();
    assert_eq!(books[1].1.as_ref().unwrap().title, "Five Kingdoms Dogwood");
}

#[test]
fn a_volume_is_of_the_series_with_room_for_it() {
    let volumes = |key: &str, name: &str| -> Vec<Value> {
        let each = ["Ash", "Birch", "Cedar", "Dogwood", "Elm"]
            .iter()
            .enumerate();
        each.map(|(i, t)| volume(&format!("{name} {t}"), "Brandon Mull", key, name, i + 1))
            .collect()
    };
    let mut docs = volumes("D", "Dragonwatch");
    docs.extend(volumes("K", "Five Kingdoms"));
    // The others are nearer to #4, but two of them after it would make six.
    let spines: [(&[&str], &[&str]); 5] = [
        (&["FIVE KINGDOMS", "Mull"], &[]),
        (&["Mull", "II"], &[]),
        (&["Mull", "IV"], &[]),
        (&["DRAGONWATCH", "Mull"], &[]),
        (&["DRAGONWATCH", "Mull"], &[]),
    ];
    let books = shelf(docs, &spines);
    let titles: Vec<&str> = books[1..3].iter().flatten().map(|b| &*b.title).collect();
    assert_eq!(titles, ["Five Kingdoms Birch", "Five Kingdoms Dogwood"]);
}

#[test]
fn one_common_word_is_no_series() {
    let docs = (1..=4).map(|n| doc(&format!("The Rangers {n}"), "Hadley Finn"));
    let spine: (&[&str], &[&str]) = (&["RANGERS"], &[]);
    let books = shelf(docs.collect(), &[spine, spine]);
    let vague = |b: &Book| b.reason.contains("the name of a series");
    assert!(!books.iter().flatten().any(vague));
}

#[test]
fn a_well_known_book_is_no_volume_of_a_series_with_its_name() {
    let volumes = (1..=5).map(|n| doc(&format!("Pride & Prejudice, Vol. {n}"), "Nancy Butler"));
    let docs = |editions| {
        let mut novel = doc("Pride and Prejudice", "Jane Austen");
        novel["edition_count"] = json!(editions);
        volumes.clone().chain([novel]).collect::<Vec<_>>()
    };
    let look = |editions, spines: usize| {
        let library = Arc::new(Copy(docs(editions)));
        let spine = |i| {
            let text = line("PRIDE AND PREJUDICE", 50.0 * i as f64, 10.0, 30.0, 150.0);
            (region(vec![text]), None)
        };
        second_look(library, (0..spines).map(spine).collect())
    };
    let vague = |b: &Option<Book>| {
        let vague = |b: &Book| b.reason.contains("volume not legible");
        b.as_ref().is_some_and(vague)
    };
    assert!(!look(90, 2).iter().any(vague));
    assert!(look(2, 2).iter().all(vague));
    assert!(look(90, 3).iter().all(vague)); // so many are a series after all
}
