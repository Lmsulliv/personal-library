//! Make a copy of Open Library's catalogue that bookspotter can search without the network.
//! `scripts/build-library.sh` downloads the files this needs, then runs it.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use bookspotter_core::log;
use bookspotter_lookup::{LocalLibrary, dump};
use bookspotter_vision::files::cache_dir;
use clap::Parser;

/// Make a searchable copy of Open Library from its monthly files.
#[derive(Parser)]
struct Args {
    /// folder with ol_dump_authors, _editions, _works and _other_DATE.txt.gz
    #[arg(value_name = "FOLDER")]
    dumps: PathBuf,
    /// where to put the copy, if not where bookspotter looks for it
    #[arg(short, long, value_name = "FOLDER")]
    output: Option<PathBuf>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let started = Instant::now();
    let output = args
        .output
        .unwrap_or_else(|| cache_dir().join(LocalLibrary::FOLDER));
    let made = dump::build(&args.dumps, &output)?;
    log(format!(
        "{} books in {}, after {} minutes. Left out {} without a title or edition; {} lines were unreadable.",
        made.books,
        output.display(),
        started.elapsed().as_secs().div_ceil(60),
        made.left_out,
        made.unreadable
    ));
    Ok(())
}
