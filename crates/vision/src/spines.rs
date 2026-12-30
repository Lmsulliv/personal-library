//! Reading each spine by itself: laid level, made one size, and packed on sheets with others.
//!
//! Small lettering between busy neighbours is often lost in a view of a whole shelf.
//!
//! Many spines have the title down them and the author, volume or publisher across. A standing spine
//! is therefore packed laid level for the one, and as it stands for the other: small, and enlarged on
//! sheets of their own.

use anyhow::Result;
use bookspotter_core::Region;
use opencv::core::{
    CV_8UC3, Mat, Point2f, Rect as Pixels, Scalar, Size, Vector, merge, perspective_transform,
    split,
};
use opencv::{imgproc, prelude::*};

use crate::face::flat;

/// Four corners, clockwise from where the top left is on the sheet.
type Quad = [[f64; 2]; 4];

/// How thick spines are made. The reading network takes lines 48 pixels high.
const THICK: f64 = 48.0;
/// The same for a closer look at words across a standing spine. They have to fit in its thickness, so
/// their letters are much smaller than that.
const ACROSS: f64 = 96.0;
/// Covers and other shapes less long than this are read well enough in the photo.
const LONG: f64 = 2.0;
const MOST_ZOOM: f64 = 6.0;
/// Other ways to look at a spine that is hard to read: how thick it is made, and whether its contrast
/// is raised. Each by itself reads about as many as the usual one, but not the same ones.
pub const OTHER_LOOKS: [(f64, bool); 2] = [(96.0, false), (64.0, true)];
const THINNEST: f64 = 6.0;
/// The same for a second look at one on which no text was found.
const BLANK: f64 = 18.0;
const SHEET: i32 = 1536;
/// The text finder enlarges images that are lower than this.
const LOWEST: i32 = 736;
const GAP: i32 = 16;
/// How far to look beyond the outline, which is tight, as a part of the thickness.
const SLACK: f64 = 0.06;

/// A picture of one spine, on its way to a sheet.
struct Strip {
    region: usize,
    image: Mat,
    /// Its corners in the photo.
    from: Quad,
    pose: Pose,
}

/// How a spine is put on a sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pose {
    /// A standing one, laid level.
    Laid,
    /// A standing one, as it stands.
    Standing,
    /// The same, enlarged.
    Enlarged,
    /// One that lies flat, as it lies.
    Flat,
}

/// Where on a sheet a spine is, and how to get from there to the photo.
struct Place {
    region: usize,
    on: Pixels,
    back: Mat,
    pose: Pose,
}

pub struct Sheet {
    pub image: Mat,
    places: Vec<Place>,
}

impl Sheet {
    /// The place that has the middle of some text, and the text's corners in the photo.
    pub fn locate(&self, quad: Quad) -> Result<Option<(usize, Quad)>> {
        let [x, y] = [0, 1].map(|i| quad.iter().map(|p| p[i]).sum::<f64>() / 4.0);
        let holds = |p: &Place| {
            let (left, top) = (f64::from(p.on.x), f64::from(p.on.y));
            (left..left + f64::from(p.on.width)).contains(&x)
                && (top..top + f64::from(p.on.height)).contains(&y)
        };
        let Some(i) = self.places.iter().position(holds) else {
            return Ok(None);
        };
        let place = &self.places[i];
        let points: Vector<Point2f> = quad.iter().map(|&[x, y]| point([x, y])).collect();
        let mut there = Vector::<Point2f>::new();
        perspective_transform(&points, &mut there, &place.back)?;
        let mut out = quad;
        for (to, p) in out.iter_mut().zip(there) {
            *to = [f64::from(p.x), f64::from(p.y)];
        }
        Ok(Some((i, out)))
    }

    /// How the spine at a place was put there.
    pub fn pose(&self, place: usize) -> Pose {
        self.places[place].pose
    }

    /// The region whose spine is at a place.
    pub fn region(&self, place: usize) -> usize {
        self.places[place].region
    }
}

/// Whether text stands on end, so that it is turned on its side to be read. That can come out upside
/// down, and is then read as other letters.
pub fn on_end([a, b, c, d]: Quad) -> bool {
    let side = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
    side(a, d).max(side(b, c)) >= 1.5 * side(a, b).max(side(c, d))
}

fn point([x, y]: [f64; 2]) -> Point2f {
    Point2f::new(x as f32, y as f32)
}

/// Every spine among the regions, on as few sheets as will hold them.
pub fn sheets(image: &Mat, regions: &[Region]) -> Result<Vec<Sheet>> {
    let (mut strips, mut enlarged) = (Vec::new(), Vec::new());
    for (i, region) in regions.iter().enumerate() {
        let Some((quad, [wide, high])) = spine(region) else {
            continue;
        };
        if high > wide {
            // Level for a title that runs down the spine, and as it stands for one across it.
            let [a, b, c, d] = quad;
            let laid = [b, c, d, a];
            strips.push(strip(image, i, laid, [high, wide], Pose::Laid, THICK)?);
            strips.push(strip(image, i, quad, [wide, high], Pose::Standing, THICK)?);
            enlarged.push(strip(image, i, quad, [wide, high], Pose::Enlarged, ACROSS)?);
        } else {
            strips.push(strip(image, i, quad, [wide, high], Pose::Flat, THICK)?);
        }
    }
    let mut sheets = pack(strips)?;
    sheets.extend(pack(enlarged)?);
    Ok(sheets)
}

/// Every spine among the regions laid level, in one of the `OTHER_LOOKS`. One that showed no text
/// before seldom does now, so those are only enlarged, and not if they are thin.
pub fn other_sheets(
    image: &Mat,
    regions: &[Region],
    (thick, clear): (f64, bool),
) -> Result<Vec<Sheet>> {
    let mut strips = Vec::new();
    for (i, region) in regions.iter().enumerate() {
        let Some((quad, [wide, high])) = spine(region) else {
            continue;
        };
        if region.lines.is_empty() && (clear || wide.min(high) < BLANK) {
            continue;
        }
        let mut strip = if high > wide {
            let [a, b, c, d] = quad;
            strip(image, i, [b, c, d, a], [high, wide], Pose::Laid, thick)?
        } else {
            strip(image, i, quad, [wide, high], Pose::Flat, thick)?
        };
        if clear {
            strip.image = clearer(&strip.image)?;
        }
        strips.push(strip);
    }
    pack(strips)
}

/// The corners of a spine with a little around it, and about how wide and high it is. None if it is
/// too thin to read, or isn't a spine.
fn spine(region: &Region) -> Option<(Quad, [f64; 2])> {
    let [x1, y1, x2, y2] = region.bbox;
    let quad = region
        .corners
        .unwrap_or([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]);
    let [a, b, c, d] = quad;
    let side = |p: [f64; 2], q: [f64; 2]| (p[0] - q[0]).hypot(p[1] - q[1]);
    let (wide, high) = (
        (side(a, b) + side(d, c)) / 2.0,
        (side(a, d) + side(b, c)) / 2.0,
    );
    if wide.min(high) < THINNEST || wide.max(high) < LONG * wide.min(high) {
        return None;
    }
    Some((grown(quad, SLACK * wide.min(high)), [wide, high]))
}

/// Raise the contrast of each part of a spine by itself, leaving its colours.
fn clearer(image: &Mat) -> Result<Mat> {
    let (mut lab, mut light, mut out) = (Mat::default(), Mat::default(), Mat::default());
    imgproc::cvt_color_def(image, &mut lab, imgproc::COLOR_BGR2Lab)?;
    let mut channels = Vector::<Mat>::new();
    split(&lab, &mut channels)?;
    imgproc::create_clahe(3.0, Size::new(8, 1))?.apply(&channels.get(0)?, &mut light)?;
    channels.set(0, light)?;
    merge(&channels, &mut lab)?;
    imgproc::cvt_color_def(&lab, &mut out, imgproc::COLOR_Lab2BGR)?;
    Ok(out)
}

/// Move each corner outwards along both of its sides.
fn grown(quad: Quad, by: f64) -> Quad {
    std::array::from_fn(|i| {
        let here = quad[i];
        let push = |other: [f64; 2]| {
            let (dx, dy) = (here[0] - other[0], here[1] - other[1]);
            let length = dx.hypot(dy).max(1e-6);
            [dx / length * by, dy / length * by]
        };
        let (p, q) = (push(quad[(i + 1) % 4]), push(quad[(i + 3) % 4]));
        [here[0] + p[0] + q[0], here[1] + p[1] + q[1]]
    })
}

/// Cut out a spine that is about `wide` by `high`, and make it the wanted size.
fn strip(
    image: &Mat,
    region: usize,
    from: Quad,
    [wide, high]: [f64; 2],
    pose: Pose,
    thick: f64,
) -> Result<Strip> {
    let most = f64::from(SHEET - 2 * GAP);
    let zoom = (thick / wide.min(high))
        .min(MOST_ZOOM)
        .min(most / wide.max(high));
    let size = [wide, high].map(|v| (v * zoom).round().max(1.0) as i32);
    Ok(Strip {
        region,
        image: flat(image, from, [wide, high], size)?,
        from,
        pose,
    })
}

fn rectangle(size: Size, x: i32, y: i32) -> Vector<Point2f> {
    let (w, h) = (size.width, size.height);
    [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
        .into_iter()
        .map(|(x, y)| Point2f::new(x as f32, y as f32))
        .collect()
}

/// Lay out strips in rows, the highest first.
fn pack(mut strips: Vec<Strip>) -> Result<Vec<Sheet>> {
    strips.sort_by_key(|s| -s.image.rows());
    let mut out = Vec::new();
    let mut spots: Vec<(Strip, i32, i32)> = Vec::new();
    let (mut x, mut y, mut tall) = (GAP, GAP, 0);
    for strip in strips {
        let Size { width, height } = strip.image.size()?;
        if x + width + GAP > SHEET {
            (x, y, tall) = (GAP, y + tall + GAP, 0);
        }
        if y + height + GAP > SHEET {
            out.push(sheet(std::mem::take(&mut spots))?);
            (x, y, tall) = (GAP, GAP, 0);
        }
        spots.push((strip, x, y));
        x += width + GAP;
        tall = tall.max(height);
    }
    if !spots.is_empty() {
        out.push(sheet(spots)?);
    }
    Ok(out)
}

fn sheet(spots: Vec<(Strip, i32, i32)>) -> Result<Sheet> {
    let end = spots.iter().map(|(s, _, y)| y + s.image.rows() + GAP).max();
    let height = (end.unwrap_or(0).max(LOWEST) + 31) / 32 * 32;
    let mut image = Mat::new_rows_cols_with_default(height, SHEET, CV_8UC3, Scalar::all(127.0))?;
    let mut places = Vec::with_capacity(spots.len());
    for (strip, x, y) in spots {
        let size = strip.image.size()?;
        let on = Pixels::new(x, y, size.width, size.height);
        strip.image.copy_to(&mut Mat::roi_mut(&mut image, on)?)?;
        let from: Vector<Point2f> = strip.from.into_iter().map(point).collect();
        places.push(Place {
            region: strip.region,
            on,
            back: imgproc::get_perspective_transform_def(&rectangle(size, x, y), &from)?,
            pose: strip.pose,
        });
    }
    Ok(Sheet { image, places })
}

/// Some pictures side by side, for reading all at once. By itself, each would be enlarged to
/// `LOWEST` first, and finding text in that takes far longer than reading it.
pub fn grid(pictures: &[Mat]) -> Result<Mat> {
    let most = |side: fn(&Mat) -> i32| pictures.iter().map(side).max().unwrap_or(0) + GAP;
    let (wide, high) = (most(Mat::cols), most(Mat::rows));
    let count = pictures.len() as i32;
    let full = |side: i32| ((side + GAP).max(LOWEST) + 31) / 32 * 32;
    let size = |across: i32| {
        let down = (count + across - 1) / across;
        Size::new(full(across * wide), full(down * high))
    };
    // As square as can be, since very long images are shrunk.
    let shape = |&across: &i32| {
        let Size { width, height } = size(across);
        (width.max(height), width.min(height))
    };
    let across = (1..=count).min_by_key(shape).unwrap_or(1);
    let grey = Scalar::all(127.0);
    let mut image = Mat::new_size_with_default(size(across), CV_8UC3, grey)?;
    for (i, picture) in (0..).zip(pictures) {
        let (x, y) = (GAP + i % across * wide, GAP + i / across * high);
        let on = Pixels::new(x, y, picture.cols(), picture.rows());
        picture.copy_to(&mut Mat::roi_mut(&mut image, on)?)?;
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use opencv::core::{Point, Vec3b};

    use super::*;

    fn plain(width: i32, height: i32) -> Mat {
        Mat::new_rows_cols_with_default(height, width, CV_8UC3, Scalar::all(200.0)).unwrap()
    }

    fn upright(x: f64, y: f64, w: f64, h: f64) -> Region {
        Region::new([x, y, x + w, y + h], vec![])
    }

    /// The middle of what is red on a sheet, within one place.
    fn red(sheet: &Sheet, on: Pixels) -> [f64; 2] {
        let (mut sum, mut count) = ([0.0, 0.0], 0.0);
        for y in on.y..on.y + on.height {
            for x in on.x..on.x + on.width {
                let [b, _, r] = sheet.image.at_2d::<Vec3b>(y, x).unwrap().0;
                if r > 200 && b < 80 {
                    sum = [sum[0] + f64::from(x) + 0.5, sum[1] + f64::from(y) + 0.5];
                    count += 1.0;
                }
            }
        }
        assert!(count > 0.0, "the mark is not at {on:?}");
        sum.map(|v| v / count)
    }

    #[test]
    fn places_on_a_sheet_lead_back_to_the_photo() {
        let mut image = plain(400, 600);
        let mark = Point::new(130, 180); // near the top of a leaning spine
        let colour = Scalar::new(0.0, 0.0, 255.0, 0.0);
        imgproc::circle(
            &mut image,
            mark,
            6,
            colour,
            imgproc::FILLED,
            imgproc::LINE_8,
            0,
        )
        .unwrap();
        let mut leaning = upright(80.0, 100.0, 80.0, 400.0);
        leaning.corners = Some([
            [110.0, 100.0],
            [160.0, 105.0],
            [130.0, 500.0],
            [80.0, 495.0],
        ]);
        let sheets = sheets(&image, &[upright(300.0, 50.0, 30.0, 300.0), leaning]).unwrap();
        assert_eq!(sheets.len(), 2); // the second for the enlarged ones
        assert!(sheets[1].places.iter().all(|p| p.pose == Pose::Enlarged));
        let sheet = &sheets[0];
        let shapes: Vec<_> = (sheet.places.iter())
            .filter(|p| p.region == 1)
            .map(|p| p.on)
            .collect();
        assert_eq!(shapes.len(), 2); // as it stands and laid level
        assert!(shapes[0].height > shapes[0].width && shapes[1].width > shapes[1].height);
        // A title that runs down the spine starts on the left once it is level.
        assert!(red(sheet, shapes[1])[0] < f64::from(shapes[1].x + shapes[1].width / 2));
        for on in shapes {
            let [x, y] = red(sheet, on);
            let quad = [
                [x - 2.0, y - 1.0],
                [x + 2.0, y - 1.0],
                [x + 2.0, y + 1.0],
                [x - 2.0, y + 1.0],
            ];
            let (place, there) = sheet.locate(quad).unwrap().unwrap();
            assert_eq!(sheet.region(place), 1);
            let middle = [0, 1].map(|i| there.iter().map(|p| p[i]).sum::<f64>() / 4.0);
            assert!(
                (middle[0] - 130.5).abs() < 1.5 && (middle[1] - 180.5).abs() < 1.5,
                "{middle:?}"
            );
        }
        assert!(sheet.locate([[2.0, 2.0]; 4]).unwrap().is_none()); // in the margin
    }

    #[test]
    fn text_taller_than_wide_stands_on_end() {
        let text = |w: f64, h: f64| {
            [
                [5.0, 5.0],
                [5.0 + w, 5.0],
                [5.0 + w, 5.0 + h],
                [5.0, 5.0 + h],
            ]
        };
        assert!(on_end(text(20.0, 80.0)) && on_end(text(20.0, 30.0)));
        assert!(!on_end(text(80.0, 20.0)) && !on_end(text(20.0, 25.0)));
    }

    #[test]
    fn every_spine_gets_its_own_place_and_covers_get_none() {
        let mut regions: Vec<Region> = (0..150)
            .map(|i| upright(f64::from(i) * 20.0, 10.0, 18.0, 400.0))
            .collect();
        regions.push(upright(0.0, 500.0, 300.0, 40.0)); // lying flat
        regions.push(upright(400.0, 500.0, 200.0, 300.0)); // a cover
        regions.push(upright(700.0, 500.0, 4.0, 300.0)); // too thin
        let sheets = sheets(&plain(3000, 900), &regions).unwrap();
        assert!(sheets.len() > 1);
        let mut count = vec![0; regions.len()];
        for sheet in &sheets {
            assert!(sheet.image.cols() == SHEET && (LOWEST..=SHEET).contains(&sheet.image.rows()));
            for (i, p) in sheet.places.iter().enumerate() {
                count[p.region] += 1;
                let enlarged = p.pose == Pose::Enlarged;
                let thick = if enlarged { 68 } else { 48 }; // as long as fits on a sheet
                assert_eq!(p.on.width.min(p.on.height), thick);
                assert!(p.on.x + p.on.width < SHEET && p.on.y + p.on.height < sheet.image.rows());
                let apart = |q: &Place| (p.on & q.on).area() == 0;
                assert!(sheet.places[..i].iter().all(apart));
            }
        }
        assert!(count[..150].iter().all(|&n| n == 3));
        assert_eq!(count[150..], [1, 0, 0]);
    }

    #[test]
    fn other_looks_lay_each_spine_level_once() {
        let mut image = plain(900, 600);
        let mark = Point::new(315, 100);
        let red_ink = Scalar::new(0.0, 0.0, 255.0, 0.0);
        imgproc::circle(&mut image, mark, 5, red_ink, -1, imgproc::LINE_8, 0).unwrap();
        let regions = [
            upright(300.0, 50.0, 30.0, 300.0),
            upright(400.0, 50.0, 200.0, 300.0), // a cover
            upright(20.0, 500.0, 300.0, 30.0),  // lying flat
        ];
        let title = bookspotter_core::Line::from_box("TITLE", 0.0, 0.0, 50.0, 10.0);
        let regions = regions.map(|r| Region {
            lines: vec![title.clone()],
            ..r
        });
        for look in OTHER_LOOKS {
            let sheets = other_sheets(&image, &regions, look).unwrap();
            let places: Vec<&Place> = sheets.iter().flat_map(|s| &s.places).collect();
            let mut poses: Vec<_> = places.iter().map(|p| (p.region, p.pose)).collect();
            poses.sort_by_key(|p| p.0);
            assert_eq!(poses, [(0, Pose::Laid), (2, Pose::Flat)]);
            assert!(places.iter().all(|p| p.on.width > 5 * p.on.height));
            assert!(places.iter().all(|p| f64::from(p.on.height) == look.0));
            // What is read there is put back where it is in the photo.
            let place = places.iter().find(|p| p.region == 0).unwrap();
            let [x, y] = red(&sheets[0], place.on);
            let spot = [[x, y]; 4];
            let (_, back) = sheets[0].locate(spot).unwrap().unwrap();
            assert!((back[0][0] - 315.0).abs() < 1.5 && (back[0][1] - 100.0).abs() < 1.5);
        }
        // Without text, only the enlarged look, and only if there is something to enlarge.
        let blank = [
            upright(300.0, 50.0, 30.0, 300.0),
            upright(340.0, 50.0, 12.0, 300.0),
        ];
        let count = OTHER_LOOKS.map(|look| {
            let sheets = other_sheets(&image, &blank, look).unwrap();
            sheets.iter().map(|s| s.places.len()).sum::<usize>()
        });
        assert_eq!(count, [1, 0]);
    }

    #[test]
    fn a_grid_holds_every_picture_whole() {
        for (count, width, height, size) in [
            (9, 300, 362, (992, 1152)), // the slices of a usual spine: three by three
            (9, 880, 1360, (2720, 4160)), // of a thick one: not one long row
            (1, 900, 130, (960, 736)),  // a book lying flat
            (2, 100, 100, (736, 736)),
        ] {
            let pictures: Vec<Mat> = (0..count)
                .map(|i| {
                    let colour = Scalar::new(f64::from(i), 0.0, 255.0, 0.0);
                    Mat::new_rows_cols_with_default(height, width, CV_8UC3, colour).unwrap()
                })
                .collect();
            let grid = grid(&pictures).unwrap();
            assert_eq!((grid.cols(), grid.rows()), size);
            let mut seen = vec![0; count as usize];
            for pixel in grid.data_typed::<Vec3b>().unwrap() {
                if let [i, 0, 255] = pixel.0 {
                    seen[usize::from(i)] += 1;
                }
            }
            assert!(seen.iter().all(|&n| n == width * height), "{seen:?}");
        }
    }

    #[test]
    fn no_spines_no_sheets() {
        assert!(sheets(&plain(50, 50), &[]).unwrap().is_empty());
    }
}
