//! Sending requests and keeping time, apart from the rest so that tests can do without either.

use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::Value;

/// One HTTP request: a POST if there is something to post. It holds secrets, so it cannot be printed.
pub struct Request<'a> {
    pub url: &'a str,
    pub params: Vec<(&'a str, &'a str)>,
    pub post: Option<Value>,
    pub headers: &'a [(&'static str, String)],
    pub timeout: Duration,
}

pub struct Reply {
    pub status: u16,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn ok(&self) -> bool {
        self.status < 400
    }
}

pub trait Transport: Send + Sync {
    /// Whatever the server answers is a reply, errors included; `Err` means no answer came.
    fn send(&self, request: Request) -> Result<Reply, String>;
}

pub trait Clock: Send + Sync {
    /// Seconds from some fixed moment.
    fn now(&self) -> f64;
    fn sleep(&self, seconds: f64);
    /// Seconds since 1970.
    fn date(&self) -> f64;
}

/// The real network.
pub struct Http(ureq::Agent);

impl Default for Http {
    fn default() -> Http {
        Http(
            ureq::Agent::config_builder()
                .http_status_as_error(false)
                .build()
                .into(),
        )
    }
}

impl Transport for Http {
    fn send(&self, request: Request) -> Result<Reply, String> {
        const MOST: u64 = 100 << 20; // bytes; a hundred books with all their editions can be large
        let limit = Some(request.timeout);
        let fetch = || {
            let mut reply = match &request.post {
                Some(json) => {
                    let mut call = self.0.post(request.url);
                    for (name, value) in request.headers {
                        call = call.header(*name, value);
                    }
                    let call = call
                        .config()
                        .timeout_connect(limit)
                        .timeout_recv_response(limit);
                    call.timeout_per_read(limit).build().send_json(json)?
                }
                None => {
                    let mut call = self
                        .0
                        .get(request.url)
                        .query_pairs(request.params.iter().copied());
                    for (name, value) in request.headers {
                        call = call.header(*name, value);
                    }
                    let call = call
                        .config()
                        .timeout_connect(limit)
                        .timeout_recv_response(limit);
                    call.timeout_per_read(limit).build().call()?
                }
            };
            let body = reply.body_mut().with_config().limit(MOST).read_to_vec()?;
            Ok(Reply {
                status: reply.status().as_u16(),
                body,
            })
        };
        fetch().map_err(|e: ureq::Error| e.to_string())
    }
}

/// The real time.
pub struct SystemClock(Instant);

impl Default for SystemClock {
    fn default() -> SystemClock {
        SystemClock(Instant::now())
    }
}

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        self.0.elapsed().as_secs_f64()
    }

    fn sleep(&self, seconds: f64) {
        thread::sleep(Duration::from_secs_f64(seconds.max(0.0)));
    }

    fn date(&self) -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0.0, |d| d.as_secs_f64())
    }
}
