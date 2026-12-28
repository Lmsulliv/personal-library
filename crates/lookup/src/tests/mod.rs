//! Offline tests, after those of the Python version.

mod asking;
mod backup;
mod guessing;
mod hardcover_copy;
mod identifying;
mod local;
mod misreading;
mod network;
mod numbered;
mod remembering;
mod support;

use std::sync::{Arc, Mutex};

use bookspotter_core::{Book, Found, Line, Region};
use serde_json::{Value, json};

use crate::catalogue::{Docs, LookupFailed, Params, book, strings};
use crate::web::{Clock, Reply, Request, Transport};
use crate::{Catalogue, SecondLook};

fn line(text: &str, x: f64, y: f64, w: f64, h: f64) -> Line {
    Line::from_box(text, x, y, w, h)
}

fn doc(title: &str, author: &str) -> Value {
    json!({"key": format!("/works/{title}"), "title": title, "author_name": [author], "edition_count": 1})
}

fn volume(title: &str, author: &str, key: &str, series: &str, number: usize) -> Value {
    let mut doc = doc(title, author);
    doc["series_key"] = json!([key]);
    doc["series_name"] = json!([series]);
    doc["series_position"] = json!([number.to_string()]);
    doc
}

fn titles(found: &[Found]) -> Vec<&str> {
    found
        .iter()
        .map(|(_, b)| b.as_ref().map_or("", |b| b.title.as_str()))
        .collect()
}

/// The books of a finished second look at regions of which nothing is known.
fn second_look(library: Arc<dyn Catalogue>, found: Vec<Found>) -> Vec<Option<Book>> {
    let looked = SecondLook::new(library, true, None, None).look(&found, true, None);
    looked
        .expect("a fake never fails")
        .into_iter()
        .map(|(_, b)| b)
        .collect()
}

/// Gives the same books whatever is asked, unless it is about an author.
struct FakeLibrary(Vec<Value>);

fn by_author(docs: &[Value], author: &str) -> Vec<Value> {
    docs.iter()
        .filter(|d| strings(d, "author_name").iter().any(|a| a == author))
        .cloned()
        .collect()
}

fn param<'a>(params: Params<'a>, name: &str) -> Option<&'a str> {
    params
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, value)| *value)
}

impl Catalogue for FakeLibrary {
    fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
        Ok(Arc::new(match param(params, "author") {
            Some(author) => by_author(&self.0, author),
            None => self.0.clone(),
        }))
    }
}

/// Answers title:, series_key: and author searches from a fixed list.
struct ShelfLibrary(Vec<Value>);

impl Catalogue for ShelfLibrary {
    fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
        let q = param(params, "q").unwrap_or_default();
        let having = |wanted: &dyn Fn(&Value) -> bool| {
            self.0.iter().filter(|d| wanted(d)).cloned().collect()
        };
        Ok(Arc::new(if let Some(author) = param(params, "author") {
            by_author(&self.0, author)
        } else if let Some(key) = q.strip_prefix("series_key:") {
            having(&|d| strings(d, "series_key").iter().any(|k| k == key))
        } else if let Some(wanted) = q.strip_prefix("title:(").and_then(|q| q.strip_suffix(')')) {
            let wanted = wanted.to_lowercase();
            having(&|d| {
                wanted
                    .split(" or ")
                    .any(|w| book(d, 0.0).title.to_lowercase().contains(w))
            })
        } else {
            Vec::new()
        }))
    }
}

/// What a request consisted of.
#[derive(Clone, Debug, Default)]
struct Sent {
    url: String,
    query: String,
    headers: String,
}

/// Answers requests without a network, and notes what was sent.
struct FakeWeb<F> {
    reply: F,
    sent: Mutex<Vec<Sent>>,
}

impl<F: Fn(&str) -> (u16, Value) + Send + Sync> FakeWeb<F> {
    /// `reply` gets what is searched for.
    fn new(reply: F) -> Arc<FakeWeb<F>> {
        Arc::new(FakeWeb {
            reply,
            sent: Mutex::default(),
        })
    }

    fn sent(&self) -> Vec<Sent> {
        self.sent.lock().unwrap().clone()
    }
}

impl<F: Fn(&str) -> (u16, Value) + Send + Sync> Transport for FakeWeb<F> {
    fn send(&self, request: Request) -> Result<Reply, String> {
        let posted = request
            .post
            .as_ref()
            .and_then(|json| json["variables"]["q"].as_str());
        let searched = request
            .params
            .iter()
            .find(|(name, _)| *name == "q")
            .map(|(_, q)| *q);
        let query = posted.or(searched).unwrap_or_default().to_string();
        let headers = format!("{:?}", request.headers);
        self.sent.lock().unwrap().push(Sent {
            url: request.url.into(),
            query: query.clone(),
            headers,
        });
        let (status, body) = (self.reply)(&query);
        Ok(Reply {
            status,
            body: body.to_string().into_bytes(),
        })
    }
}

/// Time that passes only by sleeping.
#[derive(Default)]
struct FakeClock {
    now: Mutex<f64>,
    waits: Mutex<Vec<f64>>,
    date: f64,
}

impl Clock for FakeClock {
    fn now(&self) -> f64 {
        1000.0 + *self.now.lock().unwrap()
    }

    fn sleep(&self, seconds: f64) {
        *self.now.lock().unwrap() += seconds;
        self.waits
            .lock()
            .unwrap()
            .push((seconds * 100.0).round() / 100.0);
    }

    fn date(&self) -> f64 {
        self.date
    }
}

fn region(lines: Vec<Line>) -> Region {
    Region::new([0.0, 0.0, 40.0, 300.0], lines)
}
