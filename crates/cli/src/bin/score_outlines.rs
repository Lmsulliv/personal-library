//! Score book outlines against the hand-marked books in outlines/truth.json.
//!
//! An outline counts as finding a book when their overlap (shared area over combined area)
//! is at least half, one outline per book. It is "tight" at three quarters. Outlines mostly
//! inside an "unsure" area, too cluttered to mark by hand, are not counted as false. Nothing
//! is looked up online.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use bookspotter::score::{HEADING, Score, score, summary};
use bookspotter::{project_dir, trained_model};
use bookspotter_core::marks::Marks;
use bookspotter_core::{Quad, Rect, Region, turned};
use bookspotter_vision::{Reader, images};
use clap::Parser;
use opencv::core::{Mat, Point, Scalar, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, imgproc};

/// Score book outlines against hand-marked photos.
#[derive(Parser)]
struct Args {
    /// draw found books green, missed ones red and false outlines orange
    #[arg(short, long, value_name = "DIR")]
    annotate: Option<PathBuf>,
    /// detector to test instead of book_detector.onnx
    #[arg(short, long)]
    model: Option<PathBuf>,
    /// also save the outlines found, as JSON, for comparing two versions
    #[arg(long, value_name = "FILE")]
    save: Option<PathBuf>,
    /// only photos whose names start with this
    #[arg(value_name = "NAME")]
    photos: Vec<String>,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(model) = &args.model {
        ensure!(model.exists(), "{} not found", model.display());
    }
    let folder = project_dir();
    let truth = folder.join("outlines/truth.json");
    let truth = std::fs::read_to_string(&truth)
        .with_context(|| format!("cannot read {}", truth.display()))?;
    // A map that keeps the order of the file.
    let truth: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&truth)?;
    let mut reader = Reader::new(&args.model.unwrap_or_else(trained_model))?;
    let (mut results, mut total, mut outlines) = (Vec::new(), 0, BTreeMap::new());
    println!("{HEADING}");
    for (name, marks) in truth {
        if !args.photos.is_empty() && !args.photos.iter().any(|p| name.starts_with(p.as_str())) {
            continue;
        }
        let marks: Marks = serde_json::from_value(marks)?;
        let places = ["outlines", "toScan"].map(|place| folder.join(place).join(&name));
        let Some(path) = places.iter().find(|p| p.exists()) else {
            println!("{name}: photo not found, skipped");
            continue;
        };
        let mut image = images::load_image(&path.to_string_lossy())?;
        let found = reader.read(&image, true)?;
        let result = score(&found, &marks);
        total += marks.books.len();
        let short: String = name.chars().take(12).collect();
        println!(
            "{}",
            summary(&short, marks.books.len(), std::slice::from_ref(&result))
        );
        if let Some(folder) = &args.annotate {
            draw(&mut image, &found, &marks, &result)?;
            std::fs::create_dir_all(folder)?;
            let stem = Path::new(&name)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy();
            let target = folder.join(format!("{stem}_score.jpg"));
            let done = imgcodecs::imwrite(&target, &image, &Vector::new())?;
            ensure!(done, "could not write {}", target.display());
        }
        results.push(result);
        let boxes: Vec<Rect> = found.iter().map(|r| r.bbox).collect();
        outlines.insert(name, boxes);
    }
    if results.len() > 1 {
        println!("{}", summary("all", total, &results));
    }
    if let Some(file) = args.save {
        std::fs::write(file, serde_json::to_string(&outlines)?)?;
    }
    Ok(())
}

fn draw(image: &mut Mat, regions: &[Region], marks: &Marks, result: &Score) -> Result<()> {
    let thick =
        ((f64::from(image.rows().max(image.cols())) / 900.0).round_ties_even() as i32).max(1);
    let corners = |i: usize| -> Quad {
        let region = &regions[i];
        region.corners.unwrap_or_else(|| turned(region.bbox, 0.0))
    };
    let found = result
        .pairs
        .iter()
        .map(|p| (corners(p.0), Scalar::new(60.0, 200.0, 60.0, 0.0)));
    let wrong = result
        .wrong
        .iter()
        .map(|&i| (corners(i), Scalar::new(0.0, 140.0, 255.0, 0.0)));
    let missed = result
        .missed
        .iter()
        .map(|&j| (marks.books[j].corners(), Scalar::new(0.0, 0.0, 255.0, 0.0)));
    for (outline, colour) in found.chain(wrong).chain(missed) {
        let corners = outline.map(|[x, y]| Point::new(x as i32, y as i32));
        for (from, to) in (0..4).map(|i| (corners[i], corners[(i + 1) % 4])) {
            imgproc::line(image, from, to, colour, thick, imgproc::LINE_8, 0)?;
        }
    }
    Ok(())
}
