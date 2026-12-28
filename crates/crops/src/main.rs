//! Step 1 of tuning the detector: make training pictures from the photos marked in
//! outlines/truth.json.
//!
//! Two thirds are pieces of the photos at the sizes bookspotter looks at, turned, tilted,
//! mirrored and recoloured. The rest are invented: shelves and piles built from cut-out
//! spines, and front covers. preview.png shows the first few.

mod chance;
mod numpy;
mod pixels;
mod scenes;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use bookspotter_core::grouping::area;
use bookspotter_core::marks::Marks;
use bookspotter_core::{Rect, STRAIGHT};
use bookspotter_vision::images::load_image;
use clap::Parser;
use opencv::core::{self, Mat, Point, Scalar, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, imgproc};

use chance::Chance;
use scenes::{Photo, Sample, from_photo, invented, recolour};

/// Pixels; must match the training program.
pub const SIZE: i32 = 448;
/// Invented scenes are drawn this big, then cropped.
pub const SCENE: i32 = 640;
const MOST_BOOKS: usize = 160;
const MOST_IGNORED: usize = 24;

/// Make training pictures from the marked photos.
#[derive(Parser)]
struct Args {
    /// folder for the pictures; about 2 GB
    output: PathBuf,
    #[arg(short, long, default_value_t = 3000)]
    number: usize,
    /// leave out photos whose names start with this
    #[arg(short, long, value_name = "NAME", num_args = 1..)]
    without: Vec<String>,
}

fn load_photos(without: &[String]) -> Result<Vec<Photo>> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let truth = std::fs::read_to_string(folder.join("outlines/truth.json"))
        .context("cannot read outlines/truth.json")?;
    let truth: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&truth)?;
    let mut photos = Vec::new();
    for (name, marks) in truth {
        let marks: Marks = serde_json::from_value(marks)?;
        let places = ["outlines", "toScan"].map(|place| folder.join(place).join(&name));
        match places.iter().find(|p| p.exists()) {
            None => println!("{name}: photo not found, skipped"),
            Some(path)
                if !marks.books.is_empty()
                    && !without.iter().any(|w| name.starts_with(w.as_str())) =>
            {
                photos.push(Photo::new(
                    load_image(&path.to_string_lossy())?,
                    marks.books,
                    marks.unsure,
                )?);
            }
            Some(_) => {}
        }
    }
    ensure!(!photos.is_empty(), "No marked photos to use.");
    Ok(photos)
}

/// The boxes as one row of the file, with zeros for the rest.
fn row(boxes: &[Rect], most: usize) -> Vec<f32> {
    let mut out: Vec<f32> = boxes
        .iter()
        .take(most)
        .flatten()
        .map(|v| *v as f32)
        .collect();
    out.resize(most * 4, 0.0);
    out
}

fn draw(image: &mut Mat, boxes: &[Rect], colour: Scalar) -> Result<()> {
    for [x1, y1, x2, y2] in boxes.iter().map(|b| b.map(|v| v as i32)) {
        let (from, to) = (Point::new(x1, y1), Point::new(x2, y2));
        imgproc::rectangle_points(image, from, to, colour, 1, imgproc::LINE_8, 0)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let photos = load_photos(&args.without)?;
    let (mut spines, mut covers) = (Vec::new(), Vec::new());
    let marked = photos.iter().enumerate();
    for (photo, book) in marked.flat_map(|(i, p)| p.books.iter().map(move |b| (i, *b))) {
        if book.lean.abs() > STRAIGHT {
            continue; // cutting it out would take parts of its neighbours along
        }
        let bbox = book.round();
        let (w, h) = (bbox[2] - bbox[0], bbox[3] - bbox[1]);
        if h > 1.8 * w && w > 10.0 {
            spines.push(Sample { photo, bbox });
        }
        if w.max(h) < 1.8 * w.min(h) && w > 100.0 {
            covers.push(Sample { photo, bbox });
        }
    }
    std::fs::create_dir_all(&args.output)?;
    let side = SIZE as usize;
    let mut images = BufWriter::new(File::create(args.output.join("images.npy"))?);
    images.write_all(&numpy::header("|u1", &[args.number, side, side, 3]))?;
    let (mut books, mut ignored, mut preview) = (Vec::new(), Vec::new(), Vec::new());
    let mut rng = Chance::new(7);
    for i in 0..args.number {
        let mut crop = if rng.of(0.35) {
            invented(&photos, &spines, &covers, &mut rng)?
        } else {
            from_photo(&photos, &mut rng)?
        };
        let mut image = recolour(&crop.image, &mut rng)?;
        images.write_all(image.data_bytes()?)?;
        crop.ignore.sort_by(|a, b| area(*b).total_cmp(&area(*a))); // the largest, if there are too many
        books.extend(row(&crop.books, MOST_BOOKS));
        ignored.extend(row(&crop.ignore, MOST_IGNORED));
        if i < 12 {
            draw(&mut image, &crop.books, Scalar::new(60.0, 230.0, 60.0, 0.0))?;
            draw(
                &mut image,
                &crop.ignore,
                Scalar::new(0.0, 140.0, 255.0, 0.0),
            )?;
            preview.push(image);
        }
    }
    images.flush()?;
    let marks: [(&str, &[usize], &[f32]); 2] = [
        ("books", &[args.number, MOST_BOOKS, 4], &books),
        ("ignore", &[args.number, MOST_IGNORED, 4], &ignored),
    ];
    numpy::save_floats(&args.output.join("marks.npz"), &marks)?;
    if preview.len() == 12 {
        let mut rows = Vector::<Mat>::new();
        for four in preview.chunks(4) {
            let mut joined = Mat::default();
            core::hconcat(&Vector::<Mat>::from_iter(four.iter().cloned()), &mut joined)?;
            rows.push(joined);
        }
        let mut sheet = Mat::default();
        core::vconcat(&rows, &mut sheet)?;
        let file = args.output.join("preview.png");
        ensure!(
            imgcodecs::imwrite(&file, &sheet, &Vector::new())?,
            "could not write the preview"
        );
    }
    println!(
        "{} pictures from {} photos in {}",
        args.number,
        photos.len(),
        args.output.display()
    );
    Ok(())
}
