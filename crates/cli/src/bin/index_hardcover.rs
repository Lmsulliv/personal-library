//! Make a copy of Hardcover's catalogue that bookspotter can search without the network: download
//! it, which takes about an hour, then make the index. An interrupted download carries on where it
//! stopped when this is run again.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Result, ensure};
use bookspotter_core::log;
use bookspotter_lookup::LocalLibrary;
use bookspotter_lookup::hardcover_copy::{Download, Pages, build};
use bookspotter_vision::files::cache_dir;
use clap::Parser;

/// Download Hardcover's catalogue and make a searchable copy of it. Needs HARDCOVER_TOKEN.
#[derive(Parser)]
struct Args {
    /// where to put the copy, if not where bookspotter looks for it
    #[arg(short, long, value_name = "FOLDER")]
    output: Option<PathBuf>,
    /// don't delete the downloaded files afterwards
    #[arg(long)]
    keep: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    let pages = Pages::new(&cache_dir().join("dumps").join(Pages::FOLDER));
    if !pages.is_complete() {
        let token = std::env::var("HARDCOVER_TOKEN").unwrap_or_default();
        ensure!(
            !token.trim().is_empty(),
            "Set HARDCOVER_TOKEN first (see README)"
        );
        log("Downloading Hardcover's catalogue. This can be stopped, and carried on later.");
        let today = chrono::Local::now().format("%Y-%m-%d").to_string();
        Download::new(&token).run(&pages, &today)?;
    }
    let output = args
        .output
        .unwrap_or_else(|| cache_dir().join(LocalLibrary::HARDCOVER_FOLDER));
    let made = build(&pages, &output)?;
    if !args.keep {
        pages.delete()?;
    }
    log(format!(
        "{} books in {}, after {} minutes. Left out {} without a title; {} were unreadable.",
        made.books,
        output.display(),
        started.elapsed().as_secs().div_ceil(60),
        made.left_out,
        made.unreadable
    ));
    Ok(())
}
