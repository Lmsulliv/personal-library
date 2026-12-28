use super::*;

fn spine(texts: &[&str]) -> Region {
    region(
        texts
            .iter()
            .enumerate()
            .map(|(i, t)| line(t, 0.0, 40.0 * i as f64, 300.0, 30.0))
            .collect(),
    )
}

fn identified(docs: Vec<Value>, texts: &[&str]) -> Option<String> {
    FakeLibrary(docs)
        .identify(&spine(texts), 6)
        .unwrap()
        .map(|b| b.title)
}

#[test]
fn volume_number_is_not_invented() {
    let docs = || vec![doc("A Centaur's Life Vol. 1", "Kei Murayama")];
    assert_eq!(
        identified(docs(), &["A Centaur's Life"]).unwrap(),
        "A Centaur's Life"
    );
    assert_eq!(
        identified(docs(), &["A Centaur's Life", "1 Murayama"]).unwrap(),
        "A Centaur's Life Vol. 1"
    );
}

#[test]
fn author_name_alone_is_not_a_biography() {
    let docs = vec![
        doc("Ernst Jünger", "Yves de Smet"),
        doc("Eumeswil", "Ernst Jünger"),
    ];
    assert_eq!(identified(docs, &["Ernst Jünger"]), None);
}

#[test]
fn blurb_is_not_a_title() {
    let docs = vec![doc("Now a Major Motion Picture", "Cori McCarthy")];
    assert_eq!(identified(docs, &["NOW A MAJOR MOTION PICTURE"]), None);
}

#[test]
fn blurb_on_several_lines_is_not_a_title() {
    let docs = || {
        vec![
            doc("Pulitzer Prize", "L. B. Strawn"),
            doc("The New York Times Book Review", "The New York Times"),
            doc("The Goldfinch", "Donna Tartt"),
        ]
    };
    for blurb in [
        ["WINNER OF THE", "PULITZER PRIZE"],
        ["NEW YORK", "TIMES BOOK REVIEW"],
    ] {
        assert_eq!(identified(docs(), &blurb), None);
        let cover = [&blurb[..], &["THE GOLDFINCH", "DONNA TARTT"]].concat();
        assert_eq!(identified(docs(), &cover).unwrap(), "The Goldfinch");
    }
}

#[test]
fn authors_other_book_in_a_blurb_is_not_this_one() {
    let docs = vec![
        doc("The Hunger Games", "Suzanne Collins"),
        doc("Mockingjay", "Suzanne Collins"),
    ];
    let cover = ["BY THE AUTHOR OF", "THE HUNGER GAMES", "SUZANNE COLLINS"];
    assert_eq!(identified(docs, &cover), None); // its own title could not be read
}

#[test]
fn titles_with_words_of_blurbs_are_found() {
    for (title, author) in [
        ("The Breadwinner", "Deborah Ellis"),
        ("Seaward", "Susan Cooper"),
        ("The Winner", "David Baldacci"),
        ("New York", "Edward Rutherfurd"),
    ] {
        let docs = vec![doc(title, author)];
        assert_eq!(identified(docs, &[title, author]).unwrap(), title);
    }
}

#[test]
fn entries_with_missing_or_odd_fields_do_no_harm() {
    let odd = json!({"key": 5, "title": "Emma", "author_name": ["Jane Austen", null], "isbn": null,
                     "subject": "novel", "series_key": ["S", null], "series_name": ["Set", null],
                     "series_position": [1, null], "edition_count": null, "first_publish_year": "1815"});
    let docs = vec![
        json!({}),
        json!(null),
        json!({"title": null}),
        json!({"title": "Emma"}),
        odd,
    ];
    assert_eq!(identified(docs, &["EMMA", "JANE AUSTEN"]).unwrap(), "Emma");
}
