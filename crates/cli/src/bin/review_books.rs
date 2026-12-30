//! Go through scanned books one at a time and say whether each is right, on a page in the browser.
//! `bookspotter --review DIR` queues them. The page can only be reached from this computer.

use std::io::Read;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::thread;

use anyhow::{Context, Result, anyhow, ensure};
use bookspotter::app::{open_library, saved_lookups};
use bookspotter::review::{Answer, Mark, Review};
use bookspotter_core::log;
use bookspotter_core::matching::{identity, valid_isbn, words};
use bookspotter_lookup::catalogue::book;
use bookspotter_lookup::{Catalogue, closest};
use clap::Parser;
use serde::Deserialize;
use serde_json::json;
use tiny_http::{Header, Method, Request, Response, Server};

const PAGE: &str = include_str!("../review.html");
/// The most books to offer for a search.
const OFFERED: usize = 25;
/// Requests answered at once, so that a slow search doesn't hold up the pictures.
const THREADS: usize = 4;

/// Check scanned books one at a time, in the browser.
#[derive(Parser)]
struct Args {
    /// folder that bookspotter --review saved to
    #[arg(value_name = "DIR", default_value = "review")]
    folder: PathBuf,
    #[arg(long, default_value_t = 8017)]
    port: u16,
    /// don't open the browser
    #[arg(long)]
    no_open: bool,
    /// search openlibrary.org even if there is a copy on this computer
    #[arg(long)]
    online: bool,
}

#[derive(Deserialize)]
struct Decision {
    id: String,
    /// None takes the verdict back.
    mark: Option<Mark>,
    book: Option<Answer>,
}

struct Reply {
    status: u16,
    kind: &'static str,
    body: Vec<u8>,
}

impl Reply {
    fn json(value: &impl serde::Serialize) -> Result<Reply> {
        Ok(Reply {
            status: 200,
            kind: "application/json",
            body: serde_json::to_vec(value)?,
        })
    }

    fn error(status: u16, message: impl ToString) -> Reply {
        Reply {
            status,
            kind: "application/json",
            body: json!({"error": message.to_string()})
                .to_string()
                .into_bytes(),
        }
    }
}

struct Site<C> {
    review: Review,
    library: C,
}

impl<C: Catalogue> Site<C> {
    fn answer(&self, method: &Method, address: &str, body: &[u8]) -> Result<Reply> {
        let (path, query) = address.split_once('?').unwrap_or((address, ""));
        match (method, path) {
            (Method::Get, "/") => Ok(Reply {
                status: 200,
                kind: "text/html; charset=utf-8",
                body: PAGE.into(),
            }),
            (Method::Get, "/api/queue") => Reply::json(&self.review.sheets()?),
            (Method::Get, "/api/search") => {
                let (name, value) = query.split_once('=').unwrap_or_default();
                Reply::json(&self.search(name, &decoded(value))?)
            }
            (Method::Post, "/api/verdict") => {
                let decision: Decision = serde_json::from_slice(body)?;
                self.review
                    .decide(&decision.id, decision.mark, decision.book)?;
                Reply::json(&json!({}))
            }
            (Method::Get, path) => {
                let named = |folder: &str| {
                    let id = path.strip_prefix(folder)?.strip_suffix(".jpg")?;
                    let plain = |b: u8| b.is_ascii_alphanumeric() || b == b'-';
                    id.bytes().all(plain).then_some(id)
                };
                let body = if let Some(id) = named("/faces/") {
                    self.review.face(id)?
                } else {
                    named("/pictures/").and_then(|id| std::fs::read(self.review.picture(id)).ok())
                };
                Ok(match body {
                    Some(body) => Reply {
                        status: 200,
                        kind: "image/jpeg",
                        body,
                    },
                    None => Reply::error(404, "not found"),
                })
            }
            _ => Ok(Reply::error(404, "not found")),
        }
    }

    /// Books by their title, author, series or ISBN, or all those of an author.
    fn search(&self, by: &str, text: &str) -> Result<Vec<Answer>> {
        let isbn: String = text.chars().filter(|c| !matches!(c, '-' | ' ')).collect();
        // Only words, as catalogues give a meaning to some signs.
        let wanted = words(text).join(" ");
        let mut docs = Vec::new();
        if by == "q" && valid_isbn(&isbn) {
            docs.extend(self.library.get(&[("isbn", &isbn)])?.iter().cloned());
        } else if wanted.is_empty() {
            return Ok(Vec::new());
        } else if by == "author" {
            let params = [("author", wanted.as_str()), ("limit", "100")];
            docs.extend(self.library.get(&params)?.iter().cloned());
        } else {
            docs = closest(&wanted, self.library.typed(&wanted)?);
        }
        let mut seen = std::collections::HashSet::new();
        let books = docs.iter().map(|doc| book(doc, 0.0));
        Ok(books
            .filter(|b| !b.title.is_empty() && seen.insert(identity(b)))
            .take(OFFERED)
            .map(|b| Answer::from(&b))
            .collect())
    }
}

/// Undo the encoding of a value in an address.
fn decoded(value: &str) -> String {
    let (mut bytes, mut rest) = (Vec::new(), value.as_bytes());
    while let [first, after @ ..] = rest {
        let code = after
            .get(..2)
            .and_then(|code| std::str::from_utf8(code).ok())
            .and_then(|code| u8::from_str_radix(code, 16).ok());
        (bytes, rest) = match (first, code) {
            (b'%', Some(byte)) => ([bytes, vec![byte]].concat(), &after[2..]),
            (b'+', _) => ([bytes, vec![b' ']].concat(), after),
            _ => ([bytes, vec![*first]].concat(), after),
        };
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Whether a request comes from the page itself. Other websites open in the same browser can send
/// requests here too, but not with this content type, nor under this name.
fn from_page(request: &Request, port: u16) -> bool {
    let header = |name: &'static str| {
        let mut headers = request.headers().iter();
        headers
            .find(|h| h.field.equiv(name))
            .map(|h| h.value.as_str().to_owned())
    };
    let host = header("Host").unwrap_or_default();
    let ours = ["127.0.0.1", "localhost"].map(|name| format!("{name}:{port}"));
    ours.contains(&host)
        && (*request.method() == Method::Get
            || header("Content-Type").is_some_and(|kind| kind == "application/json"))
}

fn serve<C: Catalogue>(site: &Site<C>, mut request: Request, port: u16) -> Result<()> {
    let face = request.url().starts_with("/faces/");
    let reply = if from_page(&request, port) {
        let mut body = Vec::new();
        request.as_reader().take(1 << 20).read_to_end(&mut body)?;
        let (method, address) = (request.method().clone(), request.url().to_owned());
        site.answer(&method, &address, &body)
            .unwrap_or_else(|e| Reply::error(400, format!("{e:#}")))
    } else {
        Reply::error(403, "only for the review page")
    };
    let header = |name: &str, value: &str| {
        Header::from_bytes(name, value).map_err(|()| anyhow!("bad header"))
    };
    // A picture never changes under its name. How a book is turned may, with the program.
    let keep = match reply.kind {
        "image/jpeg" if face => "private, max-age=600",
        "image/jpeg" => "private, max-age=86400, immutable",
        _ => "no-store",
    };
    let response = Response::from_data(reply.body)
        .with_status_code(reply.status)
        .with_header(header("Content-Type", reply.kind)?)
        .with_header(header("Cache-Control", keep)?);
    Ok(request.respond(response)?)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.folder.is_dir(),
        "there is no folder {0}; fill it with: bookspotter --review {0} PHOTOS",
        args.folder.display()
    );
    let review = Review::open(&args.folder)?;
    review.sheets()?; // better to hear of a damaged file now
    let server = Server::http(("127.0.0.1", args.port))
        .map_err(|e| anyhow!("{e}"))
        .with_context(|| format!("cannot use port {}; try another with --port", args.port))?;
    let port = server.server_addr().to_ip().map_or(args.port, |a| a.port());
    let site = Arc::new(Site {
        review,
        library: open_library(saved_lookups(), args.online),
    });
    let address = format!("http://127.0.0.1:{port}/");
    log(format!("Review books at {address} (Ctrl+C to stop)"));
    let opener = if cfg!(windows) { "explorer" } else { "open" };
    if !args.no_open
        && let Err(e) = Command::new(opener).arg(&address).status()
    {
        log(format!("could not open the browser: {e}"));
    }
    let server = Arc::new(server);
    let threads = (0..THREADS).map(|_| {
        let (server, site) = (server.clone(), site.clone());
        thread::spawn(move || {
            while let Ok(request) = server.recv() {
                // The browser may have gone away meanwhile, which is no matter.
                let _ = serve(&site, request, port);
            }
        })
    });
    for thread in threads.collect::<Vec<_>>() {
        let _ = thread.join();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use bookspotter_lookup::LookupFailed;
    use bookspotter_lookup::catalogue::{Docs, Params};

    use super::*;

    /// Knows two books, one of them twice, and what it was asked.
    #[derive(Default)]
    struct Fake(Mutex<Vec<String>>);

    impl Catalogue for Fake {
        fn get(&self, params: Params) -> Result<Docs, LookupFailed> {
            let (name, value) = params[0];
            self.0.lock().unwrap().push(format!("{name}={value}"));
            let dune =
                json!({"key": "/works/1", "title": "Dune", "author_name": ["Frank Herbert"]});
            let again = json!({"key": "/works/2", "title": "Dune", "author_name": ["F. Herbert"]});
            let other = json!({"key": "/works/3", "title": "Dune Messiah",
                               "author_name": ["Frank Herbert"]});
            Ok(Arc::new(vec![
                dune,
                again,
                json!({"key": "/works/4"}),
                other,
            ]))
        }
    }

    fn site(folder: &std::path::Path) -> Site<Fake> {
        Site {
            review: Review::open(folder).unwrap(),
            library: Fake::default(),
        }
    }

    #[test]
    fn search_offers_each_book_once() {
        let folder = tempfile::tempdir().unwrap();
        let site = site(folder.path());
        let titles = |by: &str, text: &str| -> Vec<String> {
            let found = site.search(by, text).unwrap();
            found.into_iter().map(|a| a.title).collect()
        };
        assert_eq!(titles("q", "title:(Dune"), ["Dune", "Dune Messiah"]);
        assert_eq!(titles("q", "978-0-441-17271-9").len(), 2);
        assert_eq!(titles("author", "Frank Herbert").len(), 2);
        assert!(titles("q", " - ").is_empty());
        let asked = site.library.0.lock().unwrap();
        assert_eq!(
            asked[..],
            [
                "q=title dune",
                "q=title dune*",
                "isbn=9780441172719",
                "author=frank herbert"
            ]
        );
    }

    #[test]
    fn only_pictures_can_be_fetched_from_the_folder() {
        let folder = tempfile::tempdir().unwrap();
        let site = site(folder.path());
        std::fs::write(folder.path().join("ab-1.jpg"), "picture").unwrap();
        let status = |address: &str| site.answer(&Method::Get, address, b"").unwrap().status;
        assert_eq!(status("/pictures/ab-1.jpg"), 200);
        for bad in [
            "/pictures/../ab-1.jpg",
            "/pictures/x.jpg",
            "/faces/x.jpg",
            "/faces/../ab-1.jpg",
            "/verdicts.json",
            "/pictures/.jpg",
        ] {
            assert_eq!(status(bad), 404, "{bad}");
        }
    }

    #[test]
    fn addresses_are_decoded() {
        assert_eq!(decoded("J%C3%BCnger+100%25"), "Jünger 100%");
        assert_eq!(decoded("50%"), "50%");
    }
}
