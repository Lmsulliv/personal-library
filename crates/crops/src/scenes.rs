//! The pictures themselves: pieces of the marked photos, and invented scenes.

use std::f64::consts::PI;

use anyhow::Result;
use bookspotter_core::Rect;
use bookspotter_core::grouping::area;
use bookspotter_core::marks::Mark;
use opencv::core::{self, Mat, Point, Scalar, Size, Vector};
use opencv::prelude::*;
use opencv::{imgcodecs, imgproc};

use crate::chance::Chance;
use crate::pixels::{blur, change, darken, part, paste, plain, resize};
use crate::{SCENE, SIZE};

pub struct Photo {
    pub image: Mat,
    longest: f64,
    pub books: Vec<Mark>,
    unsure: Vec<Rect>,
    /// Smaller copies and their zoom, so that shrinking stays smooth.
    levels: Vec<(f64, Mat)>,
}

impl Photo {
    pub fn new(image: Mat, books: Vec<Mark>, unsure: Vec<Rect>) -> Result<Photo> {
        let longest = f64::from(image.rows().max(image.cols()));
        let mut levels = Vec::new();
        for times in [1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0] {
            let zoom = (640.0 * times / longest).min(1.0);
            if zoom == 1.0 {
                levels.push((zoom, image.try_clone()?));
                break;
            }
            let mut small = Mat::default();
            imgproc::resize(
                &image,
                &mut small,
                Size::default(),
                zoom,
                zoom,
                imgproc::INTER_AREA,
            )?;
            levels.push((zoom, small));
        }
        Ok(Photo {
            image,
            longest,
            books,
            unsure,
            levels,
        })
    }
}

/// One training picture, the books in it, and areas that count neither way.
pub struct Crop {
    pub image: Mat,
    pub books: Vec<Rect>,
    pub ignore: Vec<Rect>,
}

/// Other lighting, tints, blur, noise and compression.
pub fn recolour(image: &Mat, rng: &mut Chance) -> Result<Mat> {
    let mut out = image.try_clone()?;
    if rng.of(0.8) {
        let mut hsv = Mat::default();
        imgproc::cvt_color_def(&out, &mut hsv, imgproc::COLOR_BGR2HSV)?;
        let far = if rng.of(0.3) {
            rng.uniform(-90.0, 90.0)
        } else {
            0.0
        };
        let (hue, strength) = (far + rng.uniform(-8.0, 8.0), rng.uniform(0.5, 1.4));
        change(&mut hsv, |_, channel, v| match channel {
            0 => (v + hue).rem_euclid(180.0),
            1 => v * strength,
            _ => v,
        })?;
        imgproc::cvt_color_def(&hsv, &mut out, imgproc::COLOR_HSV2BGR)?;
    }
    let gamma = rng.uniform(-0.45, 0.45).exp();
    let (contrast, light) = (rng.uniform(0.7, 1.25), rng.uniform(-25.0, 25.0));
    let tints = [0; 3].map(|_| 1.0 + rng.uniform(-0.07, 0.07));
    let sigma = if rng.of(0.3) {
        rng.uniform(0.4, 1.2)
    } else {
        0.0
    };
    let noise = if rng.of(0.4) {
        rng.uniform(2.0, 9.0)
    } else {
        0.0
    };
    // Values stay whole until the end, or bright areas would be cut off before the blur.
    let mut exact = Mat::default();
    out.convert_to(&mut exact, core::CV_32FC3, 1.0, 0.0)?;
    for y in 0..exact.rows() {
        for pixel in exact.at_row_mut::<core::Vec3f>(y)? {
            for (value, tint) in pixel.0.iter_mut().zip(tints) {
                let bright = 255.0 * (f64::from(*value) / 255.0).powf(gamma);
                *value = (((bright - 128.0) * contrast + 128.0 + light) * tint) as f32;
            }
        }
    }
    if sigma > 0.0 {
        exact = blur(&exact, sigma)?;
    }
    for y in 0..exact.rows() {
        let from = exact.at_row::<core::Vec3f>(y)?;
        for (to, from) in out.at_row_mut::<core::Vec3b>(y)?.iter_mut().zip(from) {
            for (to, from) in to.0.iter_mut().zip(from.0) {
                let grain = if noise > 0.0 {
                    rng.normal(0.0, noise)
                } else {
                    0.0
                };
                *to = (f64::from(from) + grain).clamp(0.0, 255.0) as u8;
            }
        }
    }
    if rng.of(0.3) {
        let quality = rng.uniform(35.0, 80.0) as i32;
        let mut data = Vector::<u8>::new();
        let settings = Vector::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, quality]);
        imgcodecs::imencode(".jpg", &out, &mut data, &settings)?;
        out = imgcodecs::imdecode(&data, imgcodecs::IMREAD_COLOR)?;
    }
    Ok(out)
}

/// How a piece is cut from a picture. Angles are in degrees.
pub struct Cut {
    pub centre: [f64; 2],
    pub zoom: f64,
    pub turn: f64,
    pub tilt: f64,
    pub mirror: bool,
    pub stretch: f64,
}

fn rotation(degrees: f64) -> [[f64; 2]; 2] {
    let (sin, cos) = (degrees * PI / 180.0).sin_cos();
    [[cos, -sin], [sin, cos]]
}

fn apply(m: [[f64; 2]; 2], [x, y]: [f64; 2]) -> [f64; 2] {
    m.map(|row| row[0] * x + row[1] * y)
}

impl Cut {
    fn matrix(&self) -> ([[f64; 2]; 2], [f64; 2]) {
        let across = self.zoom * self.stretch * if self.mirror { -1.0 } else { 1.0 };
        let turn = rotation(self.turn + self.tilt);
        let change = turn.map(|row| [row[0] * across, row[1] * self.zoom / self.stretch]);
        let middle = apply(change, self.centre);
        (change, middle.map(|m| f64::from(SIZE) / 2.0 - m))
    }

    /// The square piece round the centre.
    pub fn picture(&self, image: &Mat) -> Result<Mat> {
        let (m, shift) = self.matrix();
        let rows = [[m[0][0], m[0][1], shift[0]], [m[1][0], m[1][1], shift[1]]];
        let matrix = Mat::from_slice_2d(&rows)?;
        let mut out = Mat::default();
        let (size, grey) = (Size::new(SIZE, SIZE), Scalar::new(114.0, 114.0, 114.0, 0.0));
        imgproc::warp_affine(
            image,
            &mut out,
            &matrix,
            size,
            imgproc::INTER_LINEAR,
            core::BORDER_CONSTANT,
            grey,
        )?;
        Ok(out)
    }

    /// A box as it lies in the piece.
    pub fn place(&self, bbox: Rect) -> Rect {
        self.show(&Mark::from(bbox)).0
    }

    /// A book's box in the piece, and the degrees that the book still leans there.
    pub fn show(&self, book: &Mark) -> (Rect, f64) {
        let (m, shift) = self.matrix();
        let corners = book.corners().map(|p| {
            let [x, y] = apply(m, p);
            [x + shift[0], y + shift[1]]
        });
        // Seen in a mirror it leans the other way.
        let lean = book.lean.to_degrees() * if self.mirror { -1.0 } else { 1.0 } + self.tilt;
        let middle = [0, 1].map(|i| corners.iter().map(|c| c[i]).sum::<f64>() / 4.0);
        let level = rotation(-lean);
        let straight = corners.map(|[x, y]| {
            let [x, y] = apply(level, [x - middle[0], y - middle[1]]);
            [x + middle[0], y + middle[1]]
        });
        // A lean makes the upright box of a thin book much too wide: go halfway.
        let (a, b) = (around(&corners), around(&straight));
        ([0, 1, 2, 3].map(|i| (a[i] + b[i]) / 2.0), lean)
    }
}

fn around(corners: &[[f64; 2]; 4]) -> Rect {
    let least = |i: usize| corners.iter().map(|c| c[i]).fold(f64::INFINITY, f64::min);
    let most = |i: usize| {
        corners
            .iter()
            .map(|c| c[i])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    [least(0), least(1), most(0), most(1)]
}

/// Books mostly in the picture, and areas that count neither way.
pub fn visible(books: &[Rect], unsure: &[Rect]) -> (Vec<Rect>, Vec<Rect>) {
    let inside = |b: &Rect| b.map(|v| v.clamp(0.0, f64::from(SIZE)));
    let (mut keep, mut ignore) = (Vec::new(), unsure.iter().map(inside).collect::<Vec<_>>());
    for book in books {
        let seen = inside(book);
        let (w, h) = (seen[2] - seen[0], seen[3] - seen[1]);
        if w > 1.0 && h > 1.0 {
            let enough = w * h >= 0.45 * area(*book) && w.min(h) >= 3.5;
            if enough { &mut keep } else { &mut ignore }.push(seen);
        }
    }
    (keep, ignore)
}

/// Some photo; more often one with many books, as there is more to learn from it.
fn some_photo<'a>(photos: &'a [Photo], rng: &mut Chance) -> &'a Photo {
    let weight = |p: &Photo| (p.books.len() as f64).sqrt();
    let mut left = rng.uniform(0.0, photos.iter().map(weight).sum());
    for photo in photos {
        left -= weight(photo);
        if left < 0.0 {
            return photo;
        }
    }
    &photos[photos.len() - 1]
}

/// Degrees that a book may lean for the detector to be asked for it. The reader turns pictures
/// until the books on them are about straight.
const MOST_LEAN: f64 = 6.0;

pub fn from_photo(photos: &[Photo], rng: &mut Chance) -> Result<Crop> {
    let photo = some_photo(photos, rng);
    let largest = if photo.longest >= 4000.0 {
        6.0
    } else {
        (photo.longest / 640.0 * 1.3).max(1.0)
    };
    let most = (largest * 1.25_f64).min(7.5);
    let zoom = 640.0 / photo.longest * rng.uniform(0.8_f64.ln(), most.ln()).exp();
    let last = &photo.levels[photo.levels.len() - 1];
    let (level, image) = photo
        .levels
        .iter()
        .find(|l| l.0 >= zoom * 0.99)
        .unwrap_or(last);
    let mirror = rng.of(0.35);
    let (centre, lean) = if rng.of(0.12) {
        let anywhere = [
            rng.uniform(0.0, photo.image.cols().into()),
            rng.uniform(0.0, photo.image.rows().into()),
        ];
        (anywhere, 0.0)
    } else {
        let book = rng.pick(&photo.books);
        let [x1, y1, x2, y2] = book.round();
        let near = [
            rng.uniform(x1, x2) + rng.normal(0.0, 90.0) / zoom,
            rng.uniform(y1, y2) + rng.normal(0.0, 90.0) / zoom,
        ];
        (
            near,
            book.lean.to_degrees() * if mirror { -1.0 } else { 1.0 },
        )
    };
    let cut = Cut {
        centre: centre.map(|v| v * level),
        zoom: zoom / level,
        turn: if rng.of(0.24) {
            *rng.pick(&[90.0, -90.0])
        } else {
            0.0
        },
        // A leaning book is turned straight, as it is for the reader.
        tilt: rng.normal(0.0, 1.2) - lean,
        mirror,
        stretch: rng.uniform(-0.2, 0.2).exp(),
    };
    let mut unsure: Vec<Rect> = photo
        .unsure
        .iter()
        .map(|b| cut.place(b.map(|v| v * level)))
        .collect();
    let mut books = Vec::new();
    for book in &photo.books {
        let bbox = book.bbox.map(|v| v * level);
        let (bbox, lean) = cut.show(&Mark { bbox, ..*book });
        // Upright boxes round books that lean more say little about them.
        if lean.abs() < MOST_LEAN {
            &mut books
        } else {
            &mut unsure
        }
        .push(bbox);
    }
    let (books, ignore) = visible(&books, &unsure);
    Ok(Crop {
        image: cut.picture(image)?,
        books,
        ignore,
    })
}

/// A wall, plank or dark gap: a plain colour, or a stretched sliver of a photo.
fn surface(photos: &[Photo], h: i32, w: i32, rng: &mut Chance) -> Result<Mat> {
    let mut base = if rng.of(0.35) {
        plain(h, w, [0; 3].map(|_| rng.uniform(10.0, 200.0)))?
    } else {
        let image = &rng.pick(photos).image;
        let (y, x) = (
            rng.integer(0, image.rows() - 12),
            rng.integer(0, image.cols() - 12),
        );
        let sliver = part(image, x, y, x + rng.integer(3, 12), y + rng.integer(3, 12))?;
        resize(&sliver, w, h, imgproc::INTER_CUBIC)?
    };
    let (top, foot) = (rng.uniform(0.5, 1.2), rng.uniform(0.5, 1.2));
    change(&mut base, |y, _, v| {
        let shade = top + (foot - top) * f64::from(y) / f64::from((h - 1).max(1));
        v * shade + rng.normal(0.0, 3.0)
    })?;
    Ok(base)
}

fn any_colour(rng: &mut Chance) -> Scalar {
    let [b, g, r] = [0; 3].map(|_| f64::from(rng.integer(0, 255)));
    Scalar::new(b, g, r, 0.0)
}

/// Some picture or pattern with large lettering.
fn invented_cover(photos: &[Photo], h: i32, w: i32, rng: &mut Chance) -> Result<Mat> {
    let kind = rng.uniform(0.0, 1.0);
    let mut cover = if kind < 0.5 {
        let image = &rng.pick(photos).image;
        let side =
            ((f64::from(image.rows().min(image.cols())) * rng.uniform(0.03, 0.25)) as i32).max(8);
        let (y, x) = (
            rng.integer(0, image.rows() - side),
            rng.integer(0, image.cols() - side),
        );
        let picture = resize(
            &part(image, x, y, x + side, y + side)?,
            w,
            h,
            imgproc::INTER_CUBIC,
        )?;
        blur(&picture, rng.uniform(0.5, 6.0))?
    } else if kind < 0.8 {
        let mut blobs = plain(rng.integer(2, 7), rng.integer(2, 6), [0.0; 3])?;
        change(&mut blobs, |_, _, _| f64::from(rng.integer(0, 255)))?;
        resize(&blobs, w, h, imgproc::INTER_CUBIC)?
    } else {
        plain(h, w, [0; 3].map(|_| f64::from(rng.integer(0, 255))))?
    };
    let (wide, tall) = (f64::from(w), f64::from(h));
    let point = |rng: &mut Chance| Point::new(rng.integer(0, w), rng.integer(0, h));
    for _ in 0..rng.integer(0, 7) {
        let shape = rng.uniform(0.0, 1.0);
        if shape < 0.4 {
            let (at, radius) = (point(rng), (rng.uniform(0.03, 0.4) * wide) as i32);
            let colour = any_colour(rng);
            let line = if rng.of(0.6) { imgproc::FILLED } else { 3 };
            imgproc::circle(&mut cover, at, radius, colour, line, imgproc::LINE_AA, 0)?;
        } else if shape < 0.7 {
            let at = point(rng);
            let mut near = |v: i32| (f64::from(v) + rng.normal(0.0, 0.25 * wide)) as i32;
            let mut points: Vec<Point> =
                (0..6).map(|_| Point::new(near(at.x), near(at.y))).collect();
            points.truncate(rng.integer(3, 7) as usize);
            let outline: Vector<Vector<Point>> = [Vector::from(points)].into_iter().collect();
            imgproc::fill_poly(
                &mut cover,
                &outline,
                any_colour(rng),
                imgproc::LINE_AA,
                0,
                Point::default(),
            )?;
        } else {
            let (from, to, colour) = (point(rng), point(rng), any_colour(rng));
            imgproc::line(
                &mut cover,
                from,
                to,
                colour,
                rng.integer(1, 8),
                imgproc::LINE_AA,
                0,
            )?;
        }
    }
    let mean = core::mean_def(&cover)?;
    let ink = if rng.of(0.3) {
        any_colour(rng)
    } else if (mean[0] + mean[1] + mean[2]) / 3.0 < 120.0 {
        Scalar::new(255.0, 255.0, 255.0, 0.0)
    } else {
        Scalar::new(15.0, 15.0, 15.0, 0.0)
    };
    let starts: &[f64] = if rng.of(0.7) { &[0.06, 0.75] } else { &[0.4] };
    for start in starts {
        let mut y = tall * start;
        for _ in 0..rng.integer(1, 4) {
            let letters = b"ABCDEFGHIJKLMNOPRSTUVWY";
            let text: String = (0..rng.integer(3, 10))
                .map(|_| char::from(*rng.pick(letters)))
                .collect();
            let font = *rng.pick(&[0, 2, 3, 4, 6]);
            let mut base = 0;
            let size = imgproc::get_text_size(&text, font, 1.0, 2, &mut base)?;
            let (tw, th) = (f64::from(size.width), f64::from(size.height));
            let scale = (wide * rng.uniform(0.45, 0.92) / tw).min(tall * 0.13 / th);
            y += th * scale * 1.35;
            if y < tall * 0.97 {
                let at = Point::new(((wide - tw * scale) / 2.0) as i32, y as i32);
                let line = ((scale * rng.uniform(1.0, 4.0)) as i32).max(1);
                imgproc::put_text(
                    &mut cover,
                    &text,
                    at,
                    font,
                    scale,
                    ink,
                    line,
                    imgproc::LINE_AA,
                    false,
                )?;
            }
        }
    }
    if rng.of(0.25) {
        let edge = (wide * 0.04) as i32;
        let (from, to) = (Point::new(edge, edge), Point::new(w - edge, h - edge));
        imgproc::rectangle_points(&mut cover, from, to, ink, 2, imgproc::LINE_8, 0)?;
    }
    if rng.of(0.5) {
        darken(&mut cover, 0..(w / 40).max(2), 0..h, 2)?; // the crease by the spine
    }
    Ok(cover)
}

/// A marked book, cut out of its photo.
#[derive(Clone, Copy)]
pub struct Sample {
    pub photo: usize,
    pub bbox: Rect,
}

fn cut_out(photos: &[Photo], from: Sample, height: f64) -> Result<Mat> {
    let [x1, y1, x2, y2] = from.bbox.map(|v| v.round_ties_even() as i32);
    let piece = part(&photos[from.photo].image, x1, y1, x2, y2)?;
    let zoom = height / f64::from(piece.rows());
    let wide = ((f64::from(piece.cols()) * zoom).round_ties_even() as i32).max(4);
    let how = if zoom < 1.0 {
        imgproc::INTER_AREA
    } else {
        imgproc::INTER_LINEAR
    };
    resize(&piece, wide, height.round_ties_even() as i32, how)
}

/// A box in whole pixels.
type Place = [i32; 4];

fn cover_scene(
    photos: &[Photo],
    covers: &[Sample],
    scene: &mut Mat,
    rng: &mut Chance,
) -> Result<Vec<Place>> {
    let mut books: Vec<Place> = Vec::new();
    for _ in 0..rng.integer(1, 7) {
        let h = rng.uniform(170.0, 470.0) as i32;
        let cover = if !covers.is_empty() && rng.of(0.25) {
            cut_out(photos, *rng.pick(covers), h.into())?
        } else {
            let w = (f64::from(h) * rng.uniform(0.6, 0.85)) as i32;
            invented_cover(photos, h, w, rng)?
        };
        let (x, y) = (rng.integer(0, SCENE - 60), rng.integer(0, SCENE - 120));
        let cover = part(&cover, 0, 0, SCENE - x, SCENE - y)?;
        let new = [x, y, x + cover.cols(), y + cover.rows()];
        let apart = |b: &Place| (0..2).any(|i| new[i + 2].min(b[i + 2]) <= new[i].max(b[i]) + 4);
        if books.iter().all(apart) {
            paste(scene, &cover, x, y)?;
            books.push(new);
        }
    }
    Ok(books)
}

fn shelf_scene(
    photos: &[Photo],
    spines: &[Sample],
    scene: &mut Mat,
    rng: &mut Chance,
) -> Result<Vec<Place>> {
    let mut books = Vec::new();
    let mut y = rng.integer(20, 120);
    while y < SCENE - 60 {
        let height = rng.uniform(90.0, 300.0);
        let foot = (f64::from(y) + height * 1.12) as i32;
        let photo = rng.pick(spines).photo; // shelves often hold books that look alike
        let alike = rng.of(0.6);
        let pool: Vec<Sample> = spines
            .iter()
            .filter(|s| !alike || s.photo == photo)
            .copied()
            .collect();
        let (mut x, mut last) = (rng.integer(-40, 60), None);
        while x < SCENE {
            if rng.of(0.07) {
                let gap = rng.uniform(5.0, 120.0) as i32;
                let (a, b) = (x.max(0), (x + gap).min(SCENE));
                let (top, bottom) = ((y - 25).max(0), foot.min(SCENE));
                if gap < 38 && rng.of(0.8) && b > a + 3 && bottom > top + 5 {
                    // a post, not a book
                    let mut post = Mat::default();
                    core::transpose(&surface(photos, b - a, 40, rng)?, &mut post)?;
                    paste(
                        scene,
                        &resize(&post, b - a, bottom - top, imgproc::INTER_LINEAR)?,
                        a,
                        top,
                    )?;
                }
                x += gap;
            }
            let from = match last {
                Some(sample) if rng.of(0.12) => sample,
                _ => *rng.pick(&pool),
            };
            last = Some(from);
            let spine = cut_out(photos, from, height * rng.uniform(0.75, 1.05))?;
            let wide = ((f64::from(spine.cols()) * rng.uniform(0.75, 1.3)) as i32).max(5);
            let spine = resize(&spine, wide, spine.rows(), imgproc::INTER_LINEAR)?;
            let (top, bottom) = (foot - spine.rows(), foot.min(SCENE));
            let (a, b) = (x.max(0), (x + wide).min(SCENE));
            if bottom > top + 5 && b > a && top >= 0 {
                let mut seen = part(&spine, a - x, 0, b - x, bottom - top)?;
                let light = rng.uniform(0.75, 1.15);
                change(&mut seen, |_, _, v| v * light)?;
                paste(scene, &seen, a, top)?;
                if f64::from(b - a) > 0.5 * f64::from(wide)
                    && f64::from(bottom - top) > 0.6 * f64::from(spine.rows())
                {
                    books.push([a, top, b, bottom]);
                }
                if rng.of(0.5) && b < SCENE {
                    darken(scene, b - 1..b, top..bottom, 3)?;
                }
            }
            x += wide + if rng.of(0.2) { rng.integer(0, 4) } else { 0 };
        }
        let plank = rng.integer(4, 22);
        if foot < SCENE {
            let shelf = surface(photos, plank.min(SCENE - foot), SCENE, rng)?;
            paste(scene, &shelf, 0, foot)?;
        }
        y = foot + plank + rng.integer(5, 50);
    }
    Ok(books)
}

pub fn invented(
    photos: &[Photo],
    spines: &[Sample],
    covers: &[Sample],
    rng: &mut Chance,
) -> Result<Crop> {
    let (scene, books) = loop {
        let mut scene = surface(photos, SCENE, SCENE, rng)?;
        let books = if rng.of(0.4) || spines.is_empty() {
            cover_scene(photos, covers, &mut scene, rng)?
        } else {
            shelf_scene(photos, spines, &mut scene, rng)?
        };
        if !books.is_empty() {
            break (
                scene,
                books
                    .into_iter()
                    .map(|b| b.map(f64::from))
                    .collect::<Vec<Rect>>(),
            );
        }
    };
    let [x1, y1, x2, y2] = *rng.pick(&books);
    let cut = Cut {
        centre: [
            (x1 + x2) / 2.0 + rng.normal(0.0, 70.0),
            (y1 + y2) / 2.0 + rng.normal(0.0, 70.0),
        ],
        zoom: rng.uniform(0.6, 1.25),
        turn: *rng.pick(&[0.0, 0.0, 90.0, -90.0]),
        tilt: rng.normal(0.0, 1.0),
        mirror: false,
        stretch: 1.0,
    };
    let moved: Vec<Rect> = books.iter().map(|b| cut.place(*b)).collect();
    let (books, ignore) = visible(&moved, &[]);
    Ok(Crop {
        image: cut.picture(&scene)?,
        books,
        ignore,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(turn: f64, mirror: bool) -> Cut {
        Cut {
            centre: [100.0, 200.0],
            zoom: 2.0,
            turn,
            tilt: 0.0,
            mirror,
            stretch: 1.0,
        }
    }

    fn close(a: Rect, b: Rect) {
        assert!(
            a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9),
            "{a:?} {b:?}"
        );
    }

    #[test]
    fn boxes_follow_the_picture() {
        let book = [90.0, 180.0, 110.0, 240.0];
        close(cut(0.0, false).place(book), [204.0, 184.0, 244.0, 304.0]);
        close(cut(90.0, false).place(book), [144.0, 204.0, 264.0, 244.0]);
        close(
            cut(0.0, true).place([90.0, 180.0, 100.0, 240.0]),
            [224.0, 184.0, 244.0, 304.0],
        );
        // and the picture itself agrees
        let mut image = plain(400, 300, [0.0; 3]).unwrap();
        paste(&mut image, &plain(60, 20, [255.0; 3]).unwrap(), 90, 180).unwrap();
        let out = cut(90.0, false).picture(&image).unwrap();
        let at = |x, y| out.at_2d::<core::Vec3b>(y, x).unwrap().0[0];
        assert_eq!(
            (at(150, 220), at(255, 220), at(138, 220), at(150, 196)),
            (255, 255, 0, 0)
        );
    }

    #[test]
    fn a_leaning_book_can_be_turned_straight() {
        let book = Mark {
            bbox: [90.0, 170.0, 110.0, 230.0],
            lean: 15.0_f64.to_radians(),
        };
        for mirror in [false, true] {
            let tilt = if mirror { 15.0 } else { -15.0 };
            let cut = Cut {
                tilt,
                ..cut(0.0, mirror)
            };
            let (bbox, lean) = cut.show(&book);
            assert!(lean.abs() < 1e-9);
            close(bbox, [204.0, 164.0, 244.0, 284.0]);
        }
        assert!((cut(0.0, true).show(&book).1 + 15.0).abs() < 1e-9);
    }

    #[test]
    fn cut_off_books_are_ignored_or_left_out() {
        let edge = f64::from(SIZE);
        let books = [
            [10.0, 10.0, 50.0, 100.0],
            [edge - 10.0, 0.0, edge + 90.0, 100.0],
            [edge + 5.0, 0.0, edge + 9.0, 9.0],
        ];
        let (keep, ignore) = visible(&books, &[]);
        assert_eq!(
            (keep, ignore),
            (vec![books[0]], vec![[edge - 10.0, 0.0, edge, 100.0]])
        );
    }

    #[test]
    fn pictures_of_every_kind_can_be_made() {
        let mut rng = Chance::new(1);
        let mut image = plain(900, 700, [0.0; 3]).unwrap();
        change(&mut image, |_, _, _| f64::from(rng.integer(0, 255))).unwrap();
        let books: Vec<Rect> = (0..8)
            .map(|i| {
                [
                    50.0 * f64::from(i),
                    100.0,
                    50.0 * f64::from(i) + 45.0,
                    400.0,
                ]
            })
            .collect();
        let samples: Vec<Sample> = books
            .iter()
            .map(|b| Sample { photo: 0, bbox: *b })
            .collect();
        let books = books.into_iter().map(Mark::from).collect();
        let photos = [Photo::new(image, books, vec![[0.0, 500.0, 300.0, 800.0]]).unwrap()];
        for _ in 0..12 {
            for crop in [
                from_photo(&photos, &mut rng),
                invented(&photos, &samples, &samples[..1], &mut rng),
            ] {
                let crop = crop.unwrap();
                let image = recolour(&crop.image, &mut rng).unwrap();
                assert_eq!((image.rows(), image.cols()), (SIZE, SIZE));
                assert!(
                    crop.books
                        .iter()
                        .flatten()
                        .all(|v| (0.0..=f64::from(SIZE)).contains(v))
                );
            }
        }
    }
}
