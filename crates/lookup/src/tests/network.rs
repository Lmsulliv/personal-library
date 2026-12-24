//! The real `Http`, against a server on this machine.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::web::{Http, Request, Transport};

/// Gives one answer, and returns its address and what it was sent.
fn server(answer: &'static str, delay: Duration) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/search", listener.local_addr().unwrap());
    let heard = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut heard = String::new();
        // A posted question ends with a brace, others with an empty line.
        while !(heard.ends_with("\r\n\r\n") && heard.starts_with("GET") || heard.ends_with('}')) {
            let mut buffer = [0; 4096];
            let n = stream.read(&mut buffer).unwrap();
            assert!(n > 0, "cut off: {heard}");
            heard += std::str::from_utf8(&buffer[..n]).unwrap();
        }
        thread::sleep(delay);
        let _ = stream.write_all(answer.as_bytes()); // the other side may have given up
        heard
    });
    (url, heard)
}

fn request<'a>(url: &'a str, headers: &'a [(&'static str, String)]) -> Request<'a> {
    Request {
        url,
        params: vec![],
        post: None,
        headers,
        timeout: Duration::from_secs(5),
    }
}

const REFUSED: &str = "HTTP/1.1 503 Busy\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy";

#[test]
fn search_is_sent_in_full_and_refusals_are_answers() {
    let (url, heard) = server(REFUSED, Duration::ZERO);
    let headers = [("User-Agent", "bookspotter/1.0 (me@example.com)".to_string())];
    let params = vec![("q", "title:(käse OR a&b)"), ("limit", "10")];
    let reply = Http::default()
        .send(Request {
            params,
            ..request(&url, &headers)
        })
        .unwrap();
    assert_eq!((reply.status, &reply.body[..]), (503, &b"busy"[..]));
    let heard = heard.join().unwrap();
    let query = heard.split([' ', '?']).nth(2).unwrap();
    assert!(
        query.contains("k%C3%A4se") && query.contains("%26b") && query.ends_with("&limit=10"),
        "{query}"
    );
    let agents: Vec<&str> = heard
        .lines()
        .filter(|l| l.to_lowercase().starts_with("user-agent"))
        .collect();
    assert_eq!(agents.len(), 1);
    assert!(agents[0].ends_with("bookspotter/1.0 (me@example.com)"));
}

#[test]
fn question_is_posted_as_json() {
    let (url, heard) = server(
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}",
        Duration::ZERO,
    );
    let headers = [("Authorization", "Bearer secret".to_string())];
    let post = Some(json!({"q": "emma"}));
    assert!(
        Http::default()
            .send(Request {
                post,
                ..request(&url, &headers)
            })
            .unwrap()
            .ok()
    );
    let heard = heard.join().unwrap();
    let (head, body) = heard.split_once("\r\n\r\n").unwrap();
    assert!(head.starts_with("POST /search "));
    assert_eq!(
        serde_json::from_str::<Value>(body).unwrap(),
        json!({"q": "emma"})
    );
    let sent = head.to_lowercase();
    assert!(
        sent.contains("authorization: bearer secret")
            && sent.contains("content-type: application/json")
    );
}

#[test]
fn slow_server_is_given_up_on() {
    let (url, _) = server(REFUSED, Duration::from_secs(3));
    let started = Instant::now();
    let failed = Http::default().send(Request {
        timeout: Duration::from_millis(200),
        ..request(&url, &[])
    });
    assert!(failed.is_err() && started.elapsed() < Duration::from_secs(2));
}

#[test]
fn unusable_header_is_not_repeated_in_the_message() {
    let headers = [("Authorization", "Bearer sec\nret".to_string())];
    let failed = Http::default()
        .send(request("http://127.0.0.1:9/", &headers))
        .err()
        .unwrap();
    assert!(
        !failed.contains("sec") && !failed.contains("ret"),
        "{failed}"
    );
}
