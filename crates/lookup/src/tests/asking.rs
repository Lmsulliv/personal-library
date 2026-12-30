//! Sending requests: how often, how many at once, and what is kept on disk.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread::sleep;
use std::time::{Duration, Instant};

use bookspotter_core::{Look, Tint};
use tempfile::TempDir;

use super::*;
use crate::catalogue::together;
use crate::{CoverColours, Hardcover, OpenLibrary, SavedLookups};

const DAY: f64 = 86400.0;

fn emma() -> Vec<Value> {
    vec![doc("Emma", "Jane Austen")]
}

/// What a run on this day gets for a query, and how many requests it sent and counted.
fn ask_on(
    day: f64,
    folder: &Path,
    docs: Vec<Value>,
    status: u16,
    q: &str,
) -> (Vec<Value>, usize, u64) {
    let clock = Arc::new(FakeClock {
        date: day * DAY,
        ..FakeClock::default()
    });
    let saved = SavedLookups::open_with(&folder.join("lookups.sqlite"), clock.clone());
    let web = FakeWeb::new(move |_| (status, json!({"docs": docs})));
    let library = OpenLibrary::new(Some(Arc::new(saved)), "", None).over(web.clone(), clock);
    let found = library.get(&[("q", q)]).unwrap().to_vec();
    (found, web.sent().len(), library.requests())
}

#[test]
fn next_run_does_not_ask_again() {
    let folder = TempDir::new().unwrap();
    let ask = |docs, q| ask_on(0.0, folder.path(), docs, 200, q);
    assert_eq!(ask(emma(), "emma"), (emma(), 1, 1));
    assert_eq!(ask(vec![], "emma"), (emma(), 0, 1)); // still counts towards effort limits
    assert_eq!(ask(vec![], "dune").1, 1); // another query
}

#[test]
fn nothing_found_is_saved_too() {
    let folder = TempDir::new().unwrap();
    let sent = |day| ask_on(day, folder.path(), vec![], 200, "sontx").1;
    assert_eq!([sent(0.0), sent(6.0), sent(8.0)], [1, 0, 1]); // but not for as long
}

#[test]
fn answers_expire() {
    let folder = TempDir::new().unwrap();
    let sent = |day| ask_on(day, folder.path(), emma(), 200, "emma").1;
    assert_eq!([sent(0.0), sent(29.0), sent(31.0)], [1, 0, 1]);
}

#[test]
fn refusals_are_not_saved() {
    let folder = TempDir::new().unwrap();
    assert_eq!(
        ask_on(0.0, folder.path(), emma(), 403, "emma"),
        (vec![], 1, 1)
    );
    assert_eq!(ask_on(0.0, folder.path(), vec![], 200, "emma").1, 1);
}

#[test]
fn damaged_file_does_not_stop_lookups() {
    let folder = TempDir::new().unwrap();
    fs::write(
        folder.path().join("lookups.sqlite"),
        "not a database".repeat(100),
    )
    .unwrap();
    assert_eq!(
        ask_on(0.0, folder.path(), emma(), 200, "emma"),
        (emma(), 1, 1)
    );
}

/// Seconds waited before each request, if the replies took no time.
fn waits(email: &str, statuses: &[u16]) -> Vec<f64> {
    let (clock, next) = (Arc::new(FakeClock::default()), AtomicUsize::new(0));
    let answers = statuses.to_vec();
    let web = FakeWeb::new(move |_| {
        (
            answers[next.fetch_add(1, Ordering::SeqCst)],
            json!({"docs": []}),
        )
    });
    let library = OpenLibrary::new(None, email, None).over(web, clock.clone());
    for (i, _) in statuses.iter().enumerate().filter(|(_, s)| **s == 200) {
        library.get(&[("q", &i.to_string())]).unwrap();
    }
    clock.waits.lock().unwrap().clone()
}

#[test]
fn only_with_an_email_are_lookups_faster() {
    assert_eq!(waits("me@example.com", &[200; 3]), [0.0, 0.35, 0.35]);
    assert_eq!(waits("", &[200; 3]), [0.0, 1.0, 1.0]);
}

#[test]
fn failures_still_slow_it_down() {
    assert_eq!(waits("me@example.com", &[429, 503, 200]), [0.0, 2.0, 4.0]);
}

#[test]
fn email_goes_to_open_library_only() {
    let web = FakeWeb::new(|_| (200, json!({"docs": []})));
    let clock = Arc::new(FakeClock::default());
    let library = OpenLibrary::new(None, "me@example.com", None).over(web.clone(), clock.clone());
    library.get(&[("q", "emma")]).unwrap();
    assert_eq!(
        web.sent()[0].headers,
        r#"[("User-Agent", "bookspotter/1.0 (me@example.com)")]"#
    );
    let anonymous = OpenLibrary::new(None, "", None).over(web.clone(), clock.clone());
    anonymous.get(&[("q", "emma")]).unwrap();
    assert_eq!(
        web.sent()[1].headers,
        r#"[("User-Agent", "bookspotter/1.0")]"#
    );
    let backup = Hardcover::new("secret", None).over(web.clone(), clock);
    backup.get(&[("q", "emma")]).unwrap_err();
    let sent = &web.sent()[2..];
    assert!(
        sent.iter()
            .all(|s| s.url.contains("hardcover") && !s.headers.contains("me@example.com"))
    );
}

/// A clock on which the usual second between requests takes 40 ms.
struct FastClock(Instant);

const SPEED: f64 = 25.0;

impl Clock for FastClock {
    fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * SPEED
    }

    fn sleep(&self, seconds: f64) {
        sleep(Duration::from_secs_f64(seconds / SPEED));
    }

    fn date(&self) -> f64 {
        0.0
    }
}

#[test]
fn requests_from_all_threads_are_spaced_out() {
    let times = Arc::new(Mutex::new(Vec::new()));
    let sent = times.clone();
    let web = FakeWeb::new(move |_| {
        sent.lock().unwrap().push(Instant::now());
        sleep(Duration::from_millis(100));
        (200, json!({"docs": []}))
    });
    let started = Instant::now();
    let library = OpenLibrary::new(None, "", None).over(web, Arc::new(FastClock(started)));
    together(6, 3, |i| library.get(&[("q", &i.to_string())]), |_, _| true);
    let mut times = times.lock().unwrap().clone();
    times.sort();
    assert_eq!(times.len(), 6);
    // None before its turn, though a busy computer may send them later.
    assert!(
        (0..)
            .zip(&times)
            .all(|(i, t)| *t - started >= Duration::from_millis(39 * i))
    );
}

#[test]
fn three_at_once_answered_in_order() {
    let (busy, most) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let mut answers = Vec::new();
    let lookup = |i| {
        most.fetch_max(busy.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
        sleep(Duration::from_millis(if i == 0 { 60 } else { 20 }));
        busy.fetch_sub(1, Ordering::SeqCst);
        i
    };
    together(7, 3, lookup, |i, answer| {
        answers.push((i, answer));
        true
    });
    assert_eq!(answers, (0..7).map(|i| (i, i)).collect::<Vec<_>>());
    assert_eq!(most.into_inner(), 3);
}

#[test]
fn nothing_more_is_begun_after_stopping() {
    let begun = AtomicUsize::new(0);
    let lookup = |_| {
        begun.fetch_add(1, Ordering::SeqCst);
        sleep(Duration::from_millis(10));
    };
    together(50, 3, lookup, |i, ()| i < 2);
    assert!(begun.into_inner() < 12);
}

fn search(q: &str) -> Region {
    region(vec![line(&format!("{q} austen"), 0.0, 0.0, 300.0, 30.0)])
}

#[test]
fn same_question_is_sent_and_counted_once() {
    let web = FakeWeb::new(|_| (200, json!({"docs": []})));
    let library =
        OpenLibrary::new(None, "", None).over(web.clone(), Arc::new(FakeClock::default()));
    let queries = ["a", "a", "a", "b"];
    together(
        4,
        3,
        |i| library.get(&[("q", queries[i])]).unwrap(),
        |_, _| true,
    );
    let mut sent: Vec<String> = web.sent().into_iter().map(|s| s.query).collect();
    sent.sort();
    assert_eq!(
        (sent, library.requests()),
        (vec!["a".to_string(), "b".to_string()], 2)
    );
}

#[test]
fn one_failure_does_not_spoil_the_others() {
    let web = FakeWeb::new(|q| match q {
        "broken austen" => (500, json!({})),
        _ => (200, json!({"docs": emma()})),
    });
    let library = OpenLibrary::new(None, "", None).over(web, Arc::new(FakeClock::default()));
    let regions = ["emma", "broken", "emma"].map(search);
    let answers = library.identify_all(&regions.each_ref().map(|r| (r, 6)));
    assert_eq!(answers[0].as_ref().unwrap().as_ref().unwrap().title, "Emma");
    assert_eq!(answers[1], Err(LookupFailed("HTTP 500".into())));
    assert_eq!(answers[2], answers[0]);
}

#[test]
fn quitting_drops_queued_lookups() {
    let web = FakeWeb::new(|_| (200, json!({"docs": []})));
    let clock = Arc::new(FakeClock::default());
    let library = OpenLibrary::new(None, "", None).over(web.clone(), clock.clone());
    library.stop();
    let regions = ["one", "two", "three", "four"].map(search);
    let answers = library.identify_all(&regions.each_ref().map(|r| (r, 6)));
    assert!(
        answers
            .iter()
            .all(|a| *a == Err(LookupFailed("stopped".into())))
    );
    assert!(web.sent().is_empty() && clock.waits.lock().unwrap().is_empty());
}

struct NoColours;

impl CoverColours for NoColours {
    fn colours(&self, _: &[u8]) -> Option<(Look, Tint)> {
        None
    }
}

#[test]
fn a_cover_that_several_want_at_once_is_fetched_once() {
    let web = FakeWeb::new(|_| {
        sleep(Duration::from_millis(50)); // long enough for all to ask
        (200, json!({}))
    });
    let clock = Arc::new(FakeClock::default());
    let library = OpenLibrary::new(None, "", Some(Arc::new(NoColours))).over(web.clone(), clock);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| library.cover_look(Some(5)));
        }
    });
    library.cover_look(Some(5));
    assert_eq!(web.sent().len(), 1);
    library.cover_look(Some(6));
    assert_eq!(web.sent().len(), 2);
}
