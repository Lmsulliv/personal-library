//! A drawn bookshelf, photographed in parts: laying the photos over each other and stitching them.

use bookspotter_vision::align::{Place, align};
use bookspotter_vision::stitch::{Canvas, Copies, stitch};
use opencv::core::{
    BORDER_REPLICATE, CV_8UC3, Mat, Point, ROTATE_90_CLOCKWISE, Rect, Scalar, Size, Vec3b, mean,
    no_array, rotate,
};
use opencv::imgproc;
use opencv::prelude::*;

const WIDE: i32 = 1800;
const HIGH: i32 = 1200;

/// Numbers that look random but are always the same.
struct Dice(u32);

impl Dice {
    fn below(&mut self, most: i32) -> i32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) % most as u32) as i32
    }

    fn colour(&mut self) -> Scalar {
        let mut shade = || f64::from(40 + self.below(180));
        Scalar::new(shade(), shade(), shade(), 0.0)
    }
}

/// Three rows of books with lettering.
fn shelf(seed: u32) -> Mat {
    let mut dice = Dice(seed);
    let mut image =
        Mat::new_rows_cols_with_default(HIGH, WIDE, CV_8UC3, Scalar::all(70.0)).unwrap();
    for row in 0..3 {
        let mut x = 20;
        while x < WIDE - 80 {
            let (wide, high) = (30 + dice.below(35), 280 + dice.below(80));
            let foot = 390 * (row + 1);
            let book = Rect::new(x, foot - high, wide, high);
            let colour = dice.colour();
            imgproc::rectangle(&mut image, book, colour, imgproc::FILLED, 8, 0).unwrap();
            for line in 0..high / 24 {
                let word: String = (0..3)
                    .map(|_| char::from(b'A' + dice.below(26) as u8))
                    .collect();
                let at = Point::new(x + 2, foot - high + 18 + 24 * line);
                let colour = dice.colour();
                let font = imgproc::FONT_HERSHEY_SIMPLEX;
                imgproc::put_text(&mut image, &word, at, font, 0.5, colour, 1, 8, false).unwrap();
            }
            x += wide + 2;
        }
    }
    image
}

/// A photo of the shelf, given where the shelf's points are in it.
fn photo(shelf: &Mat, to: [[f64; 3]; 3], size: (i32, i32)) -> Mat {
    let mut out = Mat::default();
    imgproc::warp_perspective(
        shelf,
        &mut out,
        &Mat::from_slice_2d(&to).unwrap(),
        Size::new(size.0, size.1),
        imgproc::INTER_AREA,
        BORDER_REPLICATE,
        Scalar::default(),
    )
    .unwrap();
    out
}

fn apply(m: [[f64; 3]; 3], [x, y]: [f64; 2]) -> [f64; 2] {
    let [a, b, w] = m.map(|r| r[0] * x + r[1] * y + r[2]);
    [a / w, b / w]
}

const FAR: [[f64; 3]; 3] = [[0.6, 0.0, 60.0], [0.0, 0.6, 40.0], [0.0, 0.0, 1.0]];
/// The left part, from a little to the side
const LEFT: [[f64; 3]; 3] = [[1.0, 0.03, 0.0], [0.02, 1.0, -20.0], [6e-5, 0.0, 1.0]];
const RIGHT: [[f64; 3]; 3] = [[1.0, -0.02, -800.0], [0.0, 1.0, 0.0], [0.0, 2e-5, 1.0]];

fn off(place: &Place, own: [[f64; 3]; 3], frame: [[f64; 3]; 3], point: [f64; 2]) -> f64 {
    let (got, want) = (place.enter(apply(own, point)), apply(frame, point));
    (got[0] - want[0]).hypot(got[1] - want[1])
}

#[test]
fn close_photos_are_laid_over_the_one_of_everything() {
    let shelf_ = shelf(7);
    let far = photo(&shelf_, FAR, (1200, 800));
    let left = photo(&shelf_, LEFT, (1000, 1100));
    let right = photo(&shelf_, RIGHT, (950, 1150));
    let other = shelf(99);
    let places = align(&[&left, &other, &far, &right]).unwrap();
    assert!(places[1].is_none(), "another shelf was taken for this one");
    let [left_place, far_place, right_place] = [0, 2, 3].map(|i| places[i].as_ref().unwrap());
    assert_eq!(far_place.enter([100.0, 50.0]), [100.0, 50.0]); // it is the frame
    for (place, own, x) in [(left_place, LEFT, 150.0), (right_place, RIGHT, 1000.0)] {
        for (dx, y) in [
            (0.0, 150.0),
            (600.0, 150.0),
            (300.0, 600.0),
            (600.0, 1000.0),
        ] {
            let off = off(place, own, FAR, [x + dx, y]);
            assert!(off < 1.5, "{off} pixels off at {}, {y}", x + dx);
        }
    }

    // The far photo is darker and blurred, but the picture has the colours and size of the others.
    let photos = [
        (&left, left_place),
        (&far, far_place),
        (&right, right_place),
    ];
    let used: Vec<&Place> = photos.iter().map(|p| p.1).collect();
    let books = [FAR; 1].map(|m| {
        [
            [20.0, 30.0],
            [1700.0, 30.0],
            [1700.0, 1170.0],
            [20.0, 1170.0],
        ]
        .map(|p| apply(m, p))
    });
    let canvas = Canvas::round(&used, &books);
    assert!((canvas.scale - 1.0 / 0.6).abs() < 0.15, "{}", canvas.scale);
    let picture = stitch(&photos, &canvas, &[]).unwrap();
    let to = |p| canvas.enter(apply(FAR, p));
    let mut wrong = 0;
    for i in 0..400 {
        let point = [
            60.0 + f64::from(i % 20) * 80.0,
            60.0 + f64::from(i / 20) * 53.0,
        ];
        let [x, y] = to(point);
        let patch = |image: &Mat, x: f64, y: f64, half: f64| {
            let side = (2.0 * half).round() as i32;
            let area = Rect::new((x - half) as i32, (y - half) as i32, side, side);
            mean(&Mat::roi(image, area).unwrap(), &no_array()).unwrap()
        };
        let got = patch(&picture, x, y, 6.0 * canvas.scale * 0.6);
        let want = patch(&shelf_, point[0], point[1], 6.0);
        wrong += usize::from((0..3).any(|c| (got[c] - want[c]).abs() > 30.0));
    }
    assert!(wrong < 20, "{wrong} of 400 places look different");
}

#[test]
fn parts_of_a_shelf_make_a_wider_picture() {
    let shelf = shelf(7);
    let left = photo(&shelf, LEFT, (1000, 1100));
    let right = photo(&shelf, RIGHT, (950, 1150));
    let places = align(&[&left, &right]).unwrap();
    let places: Vec<&Place> = places.iter().map(|p| p.as_ref().unwrap()).collect();
    let canvas = Canvas::round(&places, &[]);
    assert!(canvas.width > 1500, "{}", canvas.width);
    let photos = [(&left, places[0]), (&right, places[1])];
    let picture = stitch(&photos, &canvas, &[]).unwrap();
    assert_eq!(
        (picture.cols(), picture.rows()),
        (canvas.width, canvas.height)
    );
}

#[test]
fn each_book_is_shown_by_one_photo() {
    let plain = |shade: f64| {
        Mat::new_rows_cols_with_default(200, 200, CV_8UC3, Scalar::all(shade)).unwrap()
    };
    // Too dark and too bright for their colours to be matched.
    let (dark, bright) = (plain(5.0), plain(250.0));
    let place = Place::frame([200.0, 200.0]);
    let canvas = Canvas::round(&[&place], &[]);
    let book = [[40.0, 40.0], [120.0, 40.0], [120.0, 160.0], [40.0, 160.0]];
    let photos = [(&dark, &place), (&bright, &place)];
    let shade = |photo: usize| {
        let picture = stitch(&photos, &canvas, &[(book, photo)]).unwrap();
        picture.at_2d::<Vec3b>(100, 80).unwrap()[0]
    };
    assert_eq!([shade(0), shade(1)], [5, 250]);
}

#[test]
fn plain_photos_have_nothing_to_go_by() {
    let plain = Mat::new_rows_cols_with_default(300, 300, CV_8UC3, Scalar::all(128.0)).unwrap();
    let places = align(&[&plain, &plain]).unwrap();
    assert_eq!(places.iter().filter(|p| p.is_some()).count(), 1);
}

#[test]
fn photos_are_compared_at_one_place() {
    let shelf_ = shelf(7);
    // Darker, and with another thing where some books were
    let mut later = Mat::default();
    shelf_.convert_to(&mut later, -1, 0.6, 5.0).unwrap();
    let area = Rect::new(600, 420, 300, 360);
    let mut other = Mat::default(); // a pile of books that lie there
    let standing = shelf(99);
    let standing = Mat::roi(&standing, Rect::new(200, 420, 360, 300)).unwrap();
    rotate(&standing, &mut other, ROTATE_90_CLOCKWISE).unwrap();
    let mut there = Mat::roi_mut(&mut later, area).unwrap();
    other.copy_to(&mut there).unwrap();
    drop(there);
    let place = Place::frame([f64::from(WIDE), f64::from(HIGH)]);
    let canvas = Canvas::round(&[&place], &[]);
    let copies = Copies::new(&[(&shelf_, &place), (&later, &place)], &canvas).unwrap();
    let spine = |x: f64| [[x, 450.0], [x + 40.0, 450.0], [x + 40.0, 750.0], [x, 750.0]];
    assert!(copies.alike(0, 1, &spine(200.0)) > 0.95);
    for x in [660.0, 730.0, 800.0] {
        let alike = copies.alike(0, 1, &spine(x));
        assert!(alike < 0.55, "{alike} at {x}");
    }
}

#[test]
fn another_photo_has_to_be_clearly_sharper_than_the_frame() {
    let shelf = shelf(7);
    let far = photo(&shelf, FAR, (1200, 800));
    let (left, right) = (
        photo(&shelf, LEFT, (1000, 1100)),
        photo(&shelf, RIGHT, (950, 1150)),
    );
    let places = align(&[&far, &left, &right]).unwrap();
    let worth: Vec<f64> = places.iter().map(|p| p.as_ref().unwrap().worth()).collect();
    assert!((1.0..1.5).contains(&worth[0])); // more than its detail, which is 1
    assert!(worth[1] > worth[0] && worth[2] > worth[0], "{worth:?}");
}
