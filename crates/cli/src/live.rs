//! Live video. Three threads keep it smooth: capture, reading (OCR), and lookups.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};
use bookspotter_core::matching::words;
use bookspotter_core::{Book, Found, Region, fuzz, log};
use bookspotter_lookup::Catalogue;
use opencv::core::Mat;
use opencv::prelude::*;
use opencv::{highgui, videoio};

use crate::annotate::annotate;
use crate::app::{App, Source, lock};

/// Set by Ctrl+C, which ends live video but still lets the results be reported.
pub static INTERRUPTED: AtomicBool = AtomicBool::new(false);
/// Whether live video is running, and so will notice.
pub static RUNNING: AtomicBool = AtomicBool::new(false);

/// Text seen so far and what it resolved to.
struct Entry {
    text: String,
    seen: u32,
    queued: bool,
    done: bool,
    book: Option<Book>,
}

type Shared = Arc<Mutex<Entry>>;

enum Job {
    LookUp(Shared, Region),
    SecondLook(Vec<(Region, Shared)>),
}

/// The latest frame and its number.
type Frame = Option<(u64, Arc<Mat>)>;

pub struct Live {
    app: Arc<App>,
    source: Source,
    stop: AtomicBool,
    frame: Mutex<Frame>,
    failure: Mutex<Option<String>>,
    overlay: Mutex<Vec<Found>>,
    /// Scenes already given a second look.
    reviewed: Mutex<HashSet<BTreeSet<String>>>,
}

fn clock() -> String {
    format!("live {}", chrono::Local::now().format("%H:%M:%S"))
}

impl Live {
    pub fn run(app: Arc<App>, source: Source) -> Result<()> {
        let show = !app.options.no_window;
        let live = Arc::new(Live {
            app,
            source,
            stop: AtomicBool::new(false),
            frame: Mutex::default(),
            failure: Mutex::default(),
            overlay: Mutex::default(),
            reviewed: Mutex::default(),
        });
        let (send, jobs) = mpsc::channel();
        let threads = [
            live.start(|l| l.capture()),
            live.start(move |l| l.read(&send)),
            live.start(move |l| l.look_up(&jobs)),
        ];
        log(format!(
            "Watching. {}",
            if show {
                "Press q in the window to quit."
            } else {
                "Press Ctrl+C to quit."
            }
        ));
        INTERRUPTED.store(false, Ordering::SeqCst);
        RUNNING.store(true, Ordering::SeqCst);
        let shown = live.watch(show);
        RUNNING.store(false, Ordering::SeqCst);
        live.stop.store(true, Ordering::SeqCst);
        // A thread still busy after this is left behind, and ends with the program.
        let deadline = Instant::now() + Duration::from_secs(3);
        while threads.iter().any(|t| !t.is_finished()) && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(20));
        }
        if show {
            highgui::destroy_all_windows()?;
        }
        shown?;
        if let Some(failure) = lock(&live.failure).take() {
            bail!(failure);
        }
        Ok(())
    }

    /// A dead worker must not leave a frozen window.
    fn start(
        self: &Arc<Live>,
        work: impl FnOnce(&Live) -> Result<()> + Send + 'static,
    ) -> thread::JoinHandle<()> {
        let live = self.clone();
        thread::spawn(move || {
            let failure = match catch_unwind(AssertUnwindSafe(|| work(&live))) {
                Ok(Ok(())) => return,
                Ok(Err(e)) => format!("{e:#}"),
                Err(_) => "something went wrong inside; the details are above".into(),
            };
            live.fail(failure);
        })
    }

    fn fail(&self, why: String) {
        lock(&self.failure).get_or_insert(why);
        self.stop.store(true, Ordering::SeqCst);
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }

    /// Sleep, but wake up soon after being told to stop.
    fn pause(&self, time: Duration) {
        let end = Instant::now() + time;
        while !self.stopped() {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            thread::sleep(left.min(Duration::from_millis(50)));
        }
    }

    /// The window has to belong to the main thread.
    fn watch(&self, show: bool) -> Result<()> {
        while !self.stopped() && !INTERRUPTED.load(Ordering::SeqCst) {
            let frame = if show {
                lock(&self.frame).clone()
            } else {
                None
            };
            let Some((_, frame)) = frame else {
                self.pause(Duration::from_millis(50));
                continue;
            };
            let overlay = lock(&self.overlay).clone();
            highgui::imshow("bookspotter", &annotate(&frame, &overlay)?)?;
            if matches!(highgui::wait_key(15)? & 0xFF, 27 | 113) {
                break; // Esc or q
            }
        }
        Ok(())
    }

    fn capture(&self) -> Result<()> {
        let (mut opened_once, mut retries, mut number) = (false, 0, 0);
        while !self.stopped() {
            let mut video = match &self.source {
                Source::Camera(n) => videoio::VideoCapture::new(*n, videoio::CAP_ANY)?,
                Source::Stream(address) => {
                    videoio::VideoCapture::from_file(address, videoio::CAP_ANY)?
                }
            };
            if matches!(self.source, Source::Camera(_)) {
                video.set(videoio::CAP_PROP_FRAME_WIDTH, 1920.0)?;
                video.set(videoio::CAP_PROP_FRAME_HEIGHT, 1080.0)?;
            }
            while !self.stopped() {
                let mut frame = Mat::default();
                if !video.read(&mut frame)? {
                    break;
                }
                (opened_once, retries) = (true, 0);
                number += 1;
                *lock(&self.frame) = Some((number, Arc::new(frame)));
            }
            video.release()?;
            retries += 1;
            if self.stopped() {
                return Ok(());
            }
            let network = matches!(self.source, Source::Stream(_));
            if !network || !opened_once || retries > 5 {
                self.fail(match &self.source {
                    _ if opened_once => "video stream ended".into(),
                    Source::Stream(address) => format!("cannot open stream {address}"),
                    Source::Camera(n) => format!(
                        "cannot open camera {n} (on macOS, allow camera access for your terminal in \
                         System Settings > Privacy & Security > Camera)"
                    ),
                });
                return Ok(());
            }
            log("Stream dropped, reconnecting...");
            self.pause(Duration::from_secs(2u64.pow(retries).min(10)));
        }
        Ok(())
    }

    fn read(&self, jobs: &Sender<Job>) -> Result<()> {
        let mut known: Vec<Shared> = Vec::new();
        let mut done = 0;
        while !self.stopped() {
            let frame = lock(&self.frame)
                .clone()
                .filter(|(number, _)| *number != done);
            let Some((number, frame)) = frame else {
                self.pause(Duration::from_millis(20));
                continue;
            };
            done = number;
            let started = Instant::now();
            let regions = lock(&self.app.reader).read(&frame, self.app.options.detail)?;
            let scene: Vec<(Region, Option<Shared>)> = regions
                .into_iter()
                .map(|r| {
                    let entry = recall(&mut known, &r, jobs);
                    (r, entry)
                })
                .collect();
            *lock(&self.overlay) = scene
                .iter()
                .map(|(r, e)| (r.clone(), e.as_ref().and_then(|e| lock(e).book.clone())))
                .collect();
            self.review(scene, jobs);
            self.pause(
                Duration::from_secs_f64(self.app.options.interval)
                    .saturating_sub(started.elapsed()),
            );
        }
        Ok(())
    }

    /// Once everything steady in view is looked up, work on the rest.
    fn review(&self, scene: Vec<(Region, Option<Shared>)>, jobs: &Sender<Job>) {
        let scene: Vec<(Region, Shared)> = scene
            .into_iter()
            .filter_map(|(r, e)| Some((r, e.filter(|e| lock(e).seen >= 2)?)))
            .collect();
        let confirmed = |e: &Shared| lock(e).book.as_ref().is_some_and(|b| !b.is_guess());
        if !scene.iter().all(|(_, e)| lock(e).done) || scene.iter().all(|(_, e)| confirmed(e)) {
            return; // the second is also true of an empty scene
        }
        let key = scene.iter().map(|(_, e)| lock(e).text.clone()).collect();
        if lock(&self.reviewed).insert(key) {
            let _ = jobs.send(Job::SecondLook(scene)); // nobody listens once we are stopping
        }
    }

    fn second_look(
        &self,
        scene: &[(Region, Shared)],
    ) -> Result<Result<(), bookspotter_lookup::LookupFailed>> {
        let entries: HashMap<u64, &Shared> = scene.iter().map(|(r, e)| (r.id, e)).collect();
        let found: Vec<Found> = scene
            .iter()
            .map(|(r, e)| (r.clone(), lock(e).book.clone().filter(|b| !b.is_guess())))
            .collect();
        let better = match lock(&self.app.second_look).look(&found, false, None) {
            Ok(better) => better,
            Err(e) => return Ok(Err(e)),
        };
        for (region, book) in better {
            let Some(book) = book else { continue };
            let line = std::iter::once(&region.id).chain(&region.ancestors);
            if let Some(entry) = line.into_iter().find_map(|id| entries.get(id)) {
                let mut entry = lock(entry);
                if entry.book.as_ref().is_none_or(Book::is_guess) {
                    entry.book = Some(book.clone());
                }
            }
            lock(&self.app.results).add(&book, &clock())?;
        }
        Ok(Ok(()))
    }

    fn look_up(&self, jobs: &Receiver<Job>) -> Result<()> {
        let unavailable = |e| log(format!("Open Library unavailable, will retry: {e}"));
        while !self.stopped() {
            let job = match jobs.recv_timeout(Duration::from_millis(200)) {
                Ok(job) => job,
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return Ok(()),
            };
            match job {
                Job::SecondLook(scene) => {
                    if let Err(e) = self.second_look(&scene)? {
                        unavailable(e);
                        lock(&self.reviewed).clear();
                    }
                }
                Job::LookUp(entry, region) => match self.app.library.identify(&region, 6) {
                    Err(e) => {
                        unavailable(e);
                        lock(&entry).queued = false;
                    }
                    Ok(book) => {
                        let mut held = lock(&entry);
                        (held.book, held.done) = (book.clone(), true);
                        drop(held);
                        if let Some(book) = book {
                            lock(&self.app.results).add(&book, &clock())?;
                        } else if self.app.options.verbose {
                            log(format!("  no match: {}", region.text()));
                        }
                    }
                },
            }
        }
        Ok(())
    }
}

/// What we know of this text, queueing a lookup the first time.
fn recall(known: &mut Vec<Shared>, region: &Region, jobs: &Sender<Job>) -> Option<Shared> {
    let text = region
        .isbn
        .clone()
        .unwrap_or_else(|| words(&region.text()).join(" "));
    if text.chars().count() < 4 {
        return None;
    }
    let same = |e: &&Shared| {
        let old = &lock(e).text;
        *old == text || (region.isbn.is_none() && fuzz::token_sort_ratio(old, &text) >= 88.0)
    };
    let entry = known.iter().find(same).cloned().unwrap_or_else(|| {
        let new = Entry {
            text: text.clone(),
            seen: 0,
            queued: false,
            done: false,
            book: None,
        };
        let new = Arc::new(Mutex::new(new));
        if known.len() >= 500 {
            known.remove(0);
        }
        known.push(new.clone());
        new
    });
    let mut held = lock(&entry);
    held.seen += 1;
    // Text must persist across two reads, which filters motion blur.
    if !held.queued && (region.isbn.is_some() || held.seen >= 2) {
        held.queued = true;
        let _ = jobs.send(Job::LookUp(entry.clone(), region.clone()));
    }
    drop(held);
    Some(entry)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bookspotter_core::Line;

    fn spine(text: &str) -> Region {
        Region::new(
            [0.0, 0.0, 40.0, 300.0],
            vec![Line::from_box(text, 0.0, 0.0, 30.0, 200.0)],
        )
    }

    #[test]
    fn text_is_looked_up_once_and_only_if_it_persists() {
        let (send, jobs) = mpsc::channel();
        let mut known = Vec::new();
        for (text, queued) in [
            ("DUNE HERBERT", 0),
            ("HERBERT DUNE", 1),
            ("DUNE HERBERT", 0),
            ("ab", 0),
        ] {
            recall(&mut known, &spine(text), &send);
            assert_eq!(jobs.try_iter().count(), queued, "{text}");
        }
        assert_eq!((known.len(), lock(&known[0]).seen), (1, 3));
    }

    #[test]
    fn barcodes_are_looked_up_at_once() {
        let (send, jobs) = mpsc::channel();
        let region = Region {
            isbn: Some("9780441172719".into()),
            ..spine("")
        };
        recall(&mut Vec::new(), &region, &send);
        assert_eq!(jobs.try_iter().count(), 1);
    }
}
