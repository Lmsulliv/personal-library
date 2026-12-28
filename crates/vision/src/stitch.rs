//! One picture of a bookshelf from several photos that were laid over each other.

use std::thread;

use anyhow::{Result, ensure};
use bookspotter_core::{Quad, Rect, around};
use opencv::core::{CV_8UC3, Mat, Point, Scalar, Size, Vec3b, Vector};
use opencv::{imgproc, prelude::*};

use crate::align::Place;
use crate::pixels::{blur, resize};

/// The picture has this many pixels at most, and this many on its long side.
const PIXELS: f64 = 60e6;
const LONGEST: f64 = 16000.0;
/// Room left round the books, as a share of the long side of what they cover.
const MARGIN: f64 = 0.05;
/// Which photo is used is decided for blocks of this many pixels each way.
const BLOCK: usize = 4;
const NOTHING: u8 = 255;
/// Shown where there is no photo.
const BLANK: f64 = 40.0;

/// The part of the frame that the picture shows, and how large.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Canvas {
    left: f64,
    top: f64,
    /// Pixels of the picture to one of the frame.
    pub scale: f64,
    pub width: i32,
    pub height: i32,
}

impl Canvas {
    /// Round the books, given by their outlines in the frame, or everything if there are none. As
    /// large as the sharpest photo is there, within reason.
    pub fn round(places: &[&Place], books: &[Quad]) -> Canvas {
        let all: Vec<[f64; 2]> = places.iter().flat_map(|p| p.corners()).collect();
        let [x1, y1, x2, y2] = around(&all);
        let area = if books.is_empty() {
            [x1, y1, x2, y2]
        } else {
            let [a, b, c, d]: Rect = around(books.as_flattened());
            let room = MARGIN * (c - a).max(d - b);
            [
                (a - room).max(x1),
                (b - room).max(y1),
                (c + room).min(x2),
                (d + room).min(y2),
            ]
        };
        let (w, h) = ((area[2] - area[0]).max(1.0), (area[3] - area[1]).max(1.0));
        let scale = places
            .iter()
            .map(|p| sharpness(p))
            .fold(1.0, f64::max)
            .min((PIXELS / (w * h)).sqrt())
            .min(LONGEST / w.max(h));
        Canvas {
            left: area[0],
            top: area[1],
            scale,
            width: ((w * scale).round() as i32).max(1),
            height: ((h * scale).round() as i32).max(1),
        }
    }

    /// Where a point of the frame is in the picture.
    pub fn enter(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        [(x - self.left) * self.scale, (y - self.top) * self.scale]
    }

    /// Where a point of the picture is in the frame.
    pub fn leave(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        [x / self.scale + self.left, y / self.scale + self.top]
    }
}

/// A photo to take pixels from.
struct Layer<'a> {
    place: &'a Place,
    /// By row, with `width` in each. Not a `Mat`, as threads can't share that.
    pixels: Vec<Vec3b>,
    width: usize,
    height: usize,
}

impl<'a> Layer<'a> {
    /// `detail` is how many pixels there will be to one of the frame. A photo that has more is
    /// made smaller first, as skipping pixels would make it grainy.
    fn new(photo: &Mat, place: &'a Place, detail: f64) -> Result<Layer<'a>> {
        let shrink = (detail / sharpness(place)).min(1.0);
        let small = |v: i32| ((f64::from(v) * shrink).round() as i32).max(2);
        let size = Size::new(small(photo.cols()), small(photo.rows()));
        let pixels = resize(photo, size, imgproc::INTER_AREA)?;
        Ok(Layer {
            place,
            pixels: pixels.data_typed::<Vec3b>()?.to_vec(),
            width: size.width as usize,
            height: size.height as usize,
        })
    }

    /// The colour at a point of the frame, blended from the nearest four pixels.
    fn colour(&self, at: [f64; 2]) -> [f32; 3] {
        let [x, y] = self.place.leave(at);
        let along = |v: f64, whole: f64, count: usize| {
            let v = (v / whole * count as f64 - 0.5).clamp(0.0, (count - 1) as f64);
            let first = (v as usize).min(count - 2);
            (first, (v - first as f64) as f32)
        };
        let (i, s) = along(x, self.place.size[0], self.width);
        let (j, t) = along(y, self.place.size[1], self.height);
        let (above, below) = (j * self.width + i, (j + 1) * self.width + i);
        [0, 1, 2].map(|c| {
            let across = |k: usize| {
                f32::from(self.pixels[k][c]) * (1.0 - s) + f32::from(self.pixels[k + 1][c]) * s
            };
            across(above) * (1.0 - t) + across(below) * t
        })
    }
}

/// How many pixels a photo has to one of the frame, in its middle.
fn sharpness(place: &Place) -> f64 {
    place.detail(place.enter([place.size[0] / 2.0, place.size[1] / 2.0]))
}

/// Makes the colours of a photo like those of the frame: a factor for each channel, and one for the
/// brightness that varies across the picture, as light falls differently on a shelf in each photo.
struct Gain {
    channels: [f32; 3],
    across: usize,
    /// Pixels of the picture between two of these.
    step: f64,
    light: Vec<f32>,
}

impl Gain {
    /// `x` and `y` are in the picture.
    fn at(&self, x: f64, y: f64) -> [f32; 3] {
        let along = |v: f64, count: usize| {
            let v = (v / self.step - 0.5).clamp(0.0, (count - 1) as f64);
            let first = (v as usize).min(count - 2);
            (first, (v - first as f64) as f32)
        };
        let down = self.light.len() / self.across;
        let ((i, s), (j, t)) = (along(x, self.across), along(y, down));
        let row = |j: usize| {
            let k = j * self.across + i;
            self.light[k] * (1.0 - s) + self.light[k + 1] * s
        };
        let light = row(j) * (1.0 - t) + row(j + 1) * t;
        self.channels.map(|c| c * light)
    }
}

/// Smooth numbers on a grid. Where there are none, they are 0 unless there are some nearby.
fn smooth(values: &[Option<f32>], across: usize, reach: f64) -> Result<Vec<f32>> {
    let soft = |of: Vec<f32>| -> Result<Vec<f32>> {
        let rows = (of.len() / across) as i32;
        let grid = Mat::new_rows_cols_with_data(rows, across as i32, &of)?;
        Ok(blur(&grid, 0, (reach, reach))?
            .data_typed::<f32>()?
            .to_vec())
    };
    let sums = soft(values.iter().map(|v| v.unwrap_or(0.0)).collect())?;
    let says = soft(values.iter().map(|v| f32::from(v.is_some())).collect())?;
    let mixed = sums.iter().zip(says);
    Ok(mixed.map(|(sum, say)| sum / (say + 0.1)).collect())
}

fn median(mut values: Vec<f32>) -> Option<f32> {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied()
}

/// Make the colours of each photo like those of the ones before it, where they overlap. The first
/// stays as it is.
fn match_colours(photos: &[(&Mat, &Place)], canvas: &Canvas, order: &[usize]) -> Result<Vec<Gain>> {
    let step = (f64::from(canvas.width.max(canvas.height)) / 300.0).max(1.0);
    let count = |size: i32| ((f64::from(size) / step).ceil() as usize).max(2);
    let (across, down) = (count(canvas.width), count(canvas.height));
    let mut seen: Vec<Option<[f32; 3]>> = vec![None; across * down];
    let mut gains: Vec<Option<Gain>> = photos.iter().map(|_| None).collect();
    for &i in order {
        let (photo, place) = photos[i];
        let layer = Layer::new(photo, place, canvas.scale / step)?;
        let at = |k: usize| {
            let point = [k % across, k / across].map(|v| (v as f64 + 0.5) * step);
            let point = canvas.leave(point);
            (place.depth(place.leave(point)) > 0.0).then(|| layer.colour(point))
        };
        let here: Vec<Option<[f32; 3]>> = (0..across * down).map(at).collect();
        // How many times as bright the others are, as a logarithm. None where it is too dark or too
        // bright to tell.
        let clear = |v: &[f32; 3]| v.iter().all(|v| (12.0..243.0).contains(v));
        let ratios: Vec<Option<[f32; 3]>> = seen
            .iter()
            .zip(&here)
            .map(|(a, b)| {
                let (a, b) = (a.as_ref()?, b.as_ref()?);
                (clear(a) && clear(b)).then(|| [0, 1, 2].map(|c| (a[c] / b[c]).ln()))
            })
            .collect();
        let known: Vec<[f32; 3]> = ratios.iter().flatten().copied().collect();
        let mut usual = [0.0; 3];
        if known.len() >= 50 {
            usual = [0, 1, 2].map(|c| median(known.iter().map(|k| k[c]).collect()).unwrap_or(0.0));
        }
        let light = |ratio: &Option<[f32; 3]>| {
            let ratio = ratio.as_ref()?;
            let light = (0..3).map(|c| ratio[c] - usual[c]).sum::<f32>() / 3.0;
            // More than this, and it is something else that stands there in the other photo.
            (light.abs() < 0.7).then_some(light)
        };
        let light: Vec<Option<f32>> = ratios.iter().map(light).collect();
        let gain = Gain {
            channels: usual.map(|u| u.exp().clamp(0.4, 2.5)),
            across,
            step,
            light: smooth(&light, across, 10.0)?
                .into_iter()
                .map(f32::exp)
                .collect(),
        };
        for (k, (seen, here)) in seen.iter_mut().zip(here).enumerate() {
            if let (None, Some(here)) = (&seen, here) {
                let by = gain.channels.map(|c| c * gain.light[k]);
                *seen = Some([0, 1, 2].map(|c| here[c] * by[c]));
            }
        }
        gains[i] = Some(gain);
    }
    Ok(gains.into_iter().flatten().collect())
}

/// Small copies of the photos, to compare what they show at one place.
pub struct Copies<'a>(Vec<Layer<'a>>, Canvas);

impl<'a> Copies<'a> {
    pub fn new(photos: &[(&Mat, &'a Place)], canvas: &Canvas) -> Result<Copies<'a>> {
        let long = f64::from(canvas.width.max(canvas.height)) / canvas.scale;
        let copy = |&(photo, place): &(&Mat, &'a Place)| Layer::new(photo, place, 1200.0 / long);
        Ok(Copies(
            photos.iter().map(copy).collect::<Result<_>>()?,
            *canvas,
        ))
    }

    /// How alike two photos are at an outline in the picture and just around it: 1 if they show the
    /// same, and about 0 if they show different things. How bright they are doesn't matter.
    pub fn alike(&self, a: usize, b: usize, outline: &Quad) -> f64 {
        let long = f64::from(self.1.width.max(self.1.height));
        let side = |i: usize, j: usize| {
            let (p, q) = (outline[i], outline[j]);
            (p[0] - q[0]).hypot(p[1] - q[1])
        };
        // A spine by itself is often too narrow to show much.
        let room = 0.5 * (side(0, 1) + side(3, 2)).min(side(0, 3) + side(1, 2));
        let middle = [0, 1].map(|i| outline.iter().map(|p| p[i]).sum::<f64>() / 4.0);
        let around = outline.map(|p| [0, 1].map(|i| p[i] + room * (p[i] - middle[i]).signum()));
        let shades = |photo: usize, dx: f64, dy: f64| -> Vec<f64> {
            let [p, q, r, s] = around;
            let points = (0..12 * 36).map(|k| {
                // Finer along the longer side
                let tall = (s[1] - p[1]).abs() > (q[0] - p[0]).abs();
                let (n, m) = if tall { (12, 36) } else { (36, 12) };
                let (u, v) = (
                    ((k % n) as f64 + 0.5) / n as f64,
                    ((k / n) as f64 + 0.5) / m as f64,
                );
                [(0, dx), (1, dy)].map(|(i, shift)| {
                    let (top, foot) = (p[i] * (1.0 - u) + q[i] * u, s[i] * (1.0 - u) + r[i] * u);
                    top * (1.0 - v) + foot * v + shift
                })
            });
            let shade = |p| self.0[photo].colour(self.1.leave(p)).iter().sum::<f32>();
            points.map(|p| f64::from(shade(p))).collect()
        };
        let still = shades(a, 0.0, 0.0);
        // They may be a little out of place.
        let nudge = long / 1200.0 * 2.0;
        let shifts = (0..25).map(|k| (f64::from(k % 5 - 2) * nudge, f64::from(k / 5 - 2) * nudge));
        shifts
            .map(|(dx, dy)| correlation(&still, &shades(b, dx, dy)))
            .fold(-1.0, f64::max)
    }
}

/// From -1 to 1; 0 if either has no contrast.
fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (x, y) = (mean(a), mean(b));
    let sum =
        |f: &dyn Fn(f64, f64) -> f64| a.iter().zip(b).map(|(a, b)| f(a - x, b - y)).sum::<f64>();
    let (own, other) = (sum(&|a, _| a * a), sum(&|_, b| b * b));
    sum(&|a, b| a * b) / (own * other).sqrt().max(1e-6)
}

/// How much each photo counts in each block of the picture.
struct Shares {
    across: usize,
    down: usize,
    /// For each photo, by row
    of: Vec<Vec<f32>>,
}

impl Shares {
    /// The sharpest photo counts at each place, except that each book is shown by one photo, so
    /// that no seam runs through it. `books` has the outlines in the picture, and the photo of each.
    fn new(places: &[&Place], canvas: &Canvas, books: &[(Quad, usize)]) -> Result<Shares> {
        let across = canvas.width as usize / BLOCK + 2;
        let down = canvas.height as usize / BLOCK + 2;
        let worth = |photo: usize, k: usize| {
            let point = [k % across, k / across].map(|v| (v * BLOCK) as f64);
            let place = places[photo];
            place.worth_at(place.leave(canvas.leave(point)))
        };
        let worths: Vec<Vec<f64>> = (0..places.len())
            .map(|p| (0..across * down).map(|k| worth(p, k)).collect())
            .collect();
        let best = |k: usize| {
            let shown = (0..places.len()).filter(|&p| worths[p][k] > 0.0);
            shown
                .max_by(|&a, &b| worths[a][k].total_cmp(&worths[b][k]))
                .map_or(NOTHING, |p| p as u8)
        };
        let chosen: Vec<u8> = (0..across * down).map(best).collect();
        let mut map =
            Mat::new_rows_cols_with_data(down as i32, across as i32, &chosen)?.try_clone()?;
        for (outline, photo) in books {
            let corner = |[x, y]: [f64; 2]| {
                Point::new(
                    (x / BLOCK as f64).round() as i32,
                    (y / BLOCK as f64).round() as i32,
                )
            };
            let corners: Vector<Point> = outline.iter().map(|&p| corner(p)).collect();
            let colour = Scalar::all(*photo as f64);
            imgproc::fill_convex_poly(&mut map, &corners, colour, imgproc::LINE_8, 0)?;
        }
        let map = map.data_typed::<u8>()?;
        let mut of = Vec::with_capacity(places.len());
        for (p, worths) in worths.iter().enumerate() {
            let owned = map
                .iter()
                .zip(&chosen)
                .zip(worths)
                // a book's outline may reach beyond its photo
                .map(|((&m, &c), &w)| {
                    let m = if usize::from(m) == p && w <= 0.0 {
                        c
                    } else {
                        m
                    };
                    f32::from(u8::from(usize::from(m) == p))
                })
                .collect::<Vec<f32>>();
            let owned = Mat::new_rows_cols_with_data(down as i32, across as i32, &owned)?;
            let soft = blur(&owned, 3, (0.0, 0.0))?;
            let share = soft.data_typed::<f32>()?.iter().zip(worths);
            of.push(
                share
                    .map(|(&s, &d)| if d > 0.0 { s } else { 0.0 })
                    .collect(),
            );
        }
        Ok(Shares { across, down, of })
    }

    fn at(&self, photo: usize, x: usize, y: usize) -> f32 {
        let (i, j) = (x / BLOCK, (y / BLOCK).min(self.down - 2));
        let (s, t) = (
            (x % BLOCK) as f32 / BLOCK as f32,
            (y % BLOCK) as f32 / BLOCK as f32,
        );
        let of = &self.of[photo];
        let row = |j: usize| of[j * self.across + i] * (1.0 - s) + of[j * self.across + i + 1] * s;
        row(j) * (1.0 - t) + row(j + 1) * t
    }
}

/// Put the photos together to one picture. `books` has the outlines of the books in it, and which
/// photo shows each best.
pub fn stitch(photos: &[(&Mat, &Place)], canvas: &Canvas, books: &[(Quad, usize)]) -> Result<Mat> {
    ensure!(photos.len() < usize::from(NOTHING), "too many photos");
    let places: Vec<&Place> = photos.iter().map(|p| p.1).collect();
    let shares = Shares::new(&places, canvas, books)?;
    // The frame sets the colours, as it overlaps with most.
    let mut order: Vec<usize> = (0..photos.len()).collect();
    let shown = |p: &Place| (!p.is_frame, sharpness(p));
    order.sort_by(|&a, &b| {
        let (a, b) = (shown(places[a]), shown(places[b]));
        a.0.cmp(&b.0).then(a.1.total_cmp(&b.1))
    });
    let gains = match_colours(photos, canvas, &order)?;
    let mut layers = Vec::with_capacity(photos.len());
    for ((photo, place), gain) in photos.iter().zip(gains) {
        layers.push((Layer::new(photo, place, canvas.scale)?, gain));
    }

    let size = Size::new(canvas.width, canvas.height);
    let mut out = Mat::new_size_with_default(size, CV_8UC3, Scalar::all(BLANK))?;
    let width = canvas.width as usize;
    let workers = thread::available_parallelism().map_or(4, usize::from);
    let band = (canvas.height as usize).div_ceil(workers);
    let paint = |k: usize, pixel: &mut Vec3b| {
        let (x, y) = (k % width, k / width);
        let at = canvas.leave([x as f64 + 0.5, y as f64 + 0.5]);
        let (mut sum, mut total) = ([0.0_f32; 3], 0.0);
        for (i, (layer, gain)) in layers.iter().enumerate() {
            let share = shares.at(i, x, y);
            if share > 0.0 {
                let (colour, gain) = (layer.colour(at), gain.at(x as f64, y as f64));
                sum = [0, 1, 2].map(|c| sum[c] + share * colour[c] * gain[c]);
                total += share;
            }
        }
        if total > 0.0 {
            *pixel = Vec3b::from(sum.map(|v| (v / total).round() as u8));
        }
    };
    let bands = out.data_typed_mut::<Vec3b>()?.chunks_mut(band * width);
    thread::scope(|scope| {
        for (n, pixels) in bands.enumerate() {
            let paint = &paint;
            scope.spawn(move || {
                let first = n * band * width;
                let numbered = pixels.iter_mut().enumerate();
                numbered.for_each(|(k, pixel)| paint(first + k, pixel));
            });
        }
    });
    Ok(out)
}
