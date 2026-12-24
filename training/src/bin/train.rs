//! Step 2: tune the book detector on the crops made by crops.
//!
//!     train CROPS_DIR book_detector.onnx
//!
//! It starts from the general YOLOX-s detector, which bookspotter downloads.

use std::{collections::VecDeque, f64::consts::PI, path::PathBuf, time::Instant};

use anyhow::{Context, Result, ensure};
use clap::Parser;
use training::{data::Crops, learn::Trainer, network::Network, shuffle::Rng};

const BATCH: usize = 8;
const RATE: f64 = 1.5e-4;
const PASSES: usize = 2;

/// Tune the book detector on crops made by crops.
#[derive(Parser)]
struct Args {
    crops: PathBuf,
    output: PathBuf,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = std::env::home_dir()
        .context("no home folder")?
        .join(".cache/bookspotter/yolox_s.onnx");
    ensure!(
        start.exists(),
        "{} is missing: delete book_detector.onnx and run bookspotter once to download it.",
        start.display()
    );
    let mut crops = Crops::open(&args.crops)?;
    let device = training::device();
    let mut trainer = Trainer::new(Network::load(&start, &device)?, &device);

    let mut rng = Rng::new(0);
    let order: Vec<_> = (0..PASSES)
        .flat_map(|_| rng.permutation(crops.len()))
        .collect();
    let steps = order.len() / BATCH;
    let (began, mut recent) = (Instant::now(), VecDeque::new());
    for (step, pick) in order.as_chunks::<BATCH>().0.iter().enumerate() {
        let mut pick = pick.to_vec();
        pick.sort_unstable();
        let (books, ignore) = [&crops.books, &crops.ignore]
            .map(|all| pick.iter().map(|&i| all[i].clone()).collect::<Vec<_>>())
            .into();
        let done = step as f64;
        let rate = RATE
            * ((done + 1.0) / 60.0).min(1.0)
            * (0.03 + 0.97 * 0.5 * (1.0 + (PI * done / steps as f64).cos()));
        let keep = ((1.0 + done) / (10.0 + done)).min(0.995);
        recent.push_back(trainer.learn(crops.images.read(&pick)?, &books, &ignore, rate, keep)?);
        if recent.len() > 50 {
            recent.pop_front();
        }
        if (step + 1) % 50 == 0 || step + 1 == steps {
            let mean = |k: usize| recent.iter().map(|r| r[k]).sum::<f64>() / recent.len() as f64;
            let seconds = began.elapsed().as_secs_f64();
            println!(
                "step {}/{steps}  {seconds:.0}s  loss {:.2}  overlap {:.2}",
                step + 1,
                mean(0),
                mean(1)
            );
        }
    }
    trainer.save(&args.output)?;
    println!("Saved {}", args.output.display());
    Ok(())
}
