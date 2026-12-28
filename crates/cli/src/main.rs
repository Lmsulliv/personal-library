//! Identify books in images, video files, webcams and network video streams.

use std::path::PathBuf;
use std::process::{ExitCode, exit};
use std::sync::Arc;
use std::sync::atomic::Ordering;

use bookspotter::app::{App, Options, lock, run_sources};
use bookspotter::live::{INTERRUPTED, RUNNING};
use bookspotter_core::log;
use clap::{CommandFactory, FromArgMatches, Parser};

/// Identify books in images or live video.
#[derive(Parser)]
#[command(name = "bookspotter", version)]
struct Args {
    /// image, folder of images and .mov videos, video file, stream URL (rtsp/http), or camera number
    /// [default: 0]
    #[arg(value_name = "SOURCE")]
    sources: Vec<String>,
    /// photos of one bookshelf, or a folder of them, to put together to one picture of all of it;
    /// give it again for another shelf
    #[arg(short, long, value_name = "PHOTO", num_args = 1..)]
    shelf: Vec<String>,
    /// save the books found to a .csv or .json file
    #[arg(short, long, value_parser = output_file)]
    output: Option<PathBuf>,
    /// save images with the books outlined
    #[arg(short, long, value_name = "DIR")]
    annotate: Option<PathBuf>,
    /// queue the books found in images and video files for checking with review_books
    #[arg(short, long, value_name = "DIR")]
    review: Option<PathBuf>,
    /// seconds between analysed video frames
    #[arg(long, default_value_t = 0.5, value_parser = seconds, allow_negative_numbers = true)]
    interval: f64,
    /// read video frames in enlarged tiles too, for crowded shelves (slower; images always do this)
    #[arg(long)]
    detail: bool,
    /// only report confirmed books
    #[arg(long)]
    no_guess: bool,
    /// don't use or add to the books remembered from earlier scans (for shelves that aren't yours)
    #[arg(long)]
    no_memory: bool,
    /// don't open a preview window for live video
    #[arg(long)]
    no_window: bool,
    /// look books up on openlibrary.org and hardcover.app even if there are copies on this computer
    #[arg(long)]
    online: bool,
    /// also show text that matched no book
    #[arg(short, long)]
    verbose: bool,
}

fn output_file(value: &str) -> Result<PathBuf, String> {
    let path = PathBuf::from(value);
    let ext = path.extension().unwrap_or_default().to_ascii_lowercase();
    if ext == "csv" || ext == "json" {
        Ok(path)
    } else {
        Err("must end in .csv or .json".into())
    }
}

fn seconds(value: &str) -> Result<f64, String> {
    match value.parse::<f64>() {
        Ok(v) if (0.0..1e9).contains(&v) => Ok(v),
        Ok(_) => Err("cannot be negative or endless".into()),
        Err(e) => Err(e.to_string()),
    }
}

fn main() -> ExitCode {
    let matches = Args::command().get_matches();
    let mut args = Args::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());
    // Each time that --shelf is given is another shelf.
    let shelves: Vec<Vec<String>> = matches
        .get_occurrences::<String>("shelf")
        .map(|shelves| shelves.map(|photos| photos.cloned().collect()).collect())
        .unwrap_or_default();
    if args.sources.is_empty() && shelves.is_empty() {
        args.sources.push("0".into());
    }
    let interrupted = || {
        // Results are saved as they are found, so stopping at once loses nothing.
        if INTERRUPTED.swap(true, Ordering::SeqCst) || !RUNNING.load(Ordering::SeqCst) {
            exit(130);
        }
    };
    if let Err(e) = ctrlc::set_handler(interrupted) {
        log(format!("Ctrl+C may lose the summary: {e}"));
    }
    let app = match App::new(Options {
        output: args.output,
        annotate: args.annotate,
        review: args.review,
        interval: args.interval,
        detail: args.detail,
        no_guess: args.no_guess,
        no_memory: args.no_memory,
        no_window: args.no_window,
        online: args.online,
        verbose: args.verbose,
    }) {
        Ok(app) => Arc::new(app),
        Err(e) => {
            log(format!("error: {e:#}"));
            return ExitCode::FAILURE;
        }
    };
    run_sources(&app, &shelves, &args.sources);
    app.library.stop();
    let results = lock(&app.results);
    if let Err(e) = results.save() {
        log(format!("error: {e:#}"));
        app.count_error();
    }
    let guesses = results
        .rows()
        .iter()
        .filter(|r| r.status == "guess")
        .count();
    let guessed = if guesses > 0 {
        format!(", {guesses} guessed.")
    } else {
        ".".into()
    };
    log(format!(
        "{} book(s) identified{guessed}",
        results.rows().len() - guesses
    ));
    ExitCode::from(u8::from(app.errors() > 0))
}
