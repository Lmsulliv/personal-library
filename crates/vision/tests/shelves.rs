//! Drawn books: parting sets, fitting outlines and telling colours apart.

use bookspotter_core::{Line, Look, Rect, Region, alike};
use bookspotter_vision::colour::{colours, tint};
use bookspotter_vision::outlines::{fit_outlines, split_sets};
use opencv::core::{CV_8UC3, Mat, Point, Rect as Pixels, Scalar, Size, Vec3b, Vector};
use opencv::imgproc;

fn plain(width: i32, height: i32, colour: (f64, f64, f64)) -> Mat {
    Mat::new_rows_cols_with_default(
        height,
        width,
        CV_8UC3,
        Scalar::new(colour.0, colour.1, colour.2, 0.0),
    )
    .unwrap()
}

fn grey(width: i32, height: i32, shade: f64) -> Mat {
    plain(width, height, (shade, shade, shade))
}

/// Paint x1, y1 up to x2, y2.
fn fill(image: &mut Mat, [x1, y1, x2, y2]: [i32; 4], shade: f64) {
    let colour = Scalar::new(shade, shade, shade, 0.0);
    imgproc::rectangle(
        image,
        Pixels::new(x1, y1, x2 - x1, y2 - y1),
        colour,
        imgproc::FILLED,
        imgproc::LINE_8,
        0,
    )
    .unwrap();
}

/// Sideways text whose reading direction is `degrees` from horizontal.
fn leaning(text: &str, cx: f64, cy: f64, length: f64, size: f64, degrees: f64) -> Line {
    let a = degrees.to_radians();
    let (ux, uy) = (a.cos() * length / 2.0, a.sin() * length / 2.0);
    let (vx, vy) = (a.sin() * size / 2.0, -a.cos() * size / 2.0);
    let quad = [
        [cx - ux - vx, cy - uy - vy],
        [cx - ux + vx, cy - uy + vy],
        [cx + ux + vx, cy + uy + vy],
        [cx + ux - vx, cy + uy - vy],
    ];
    Line::from_quad(text, quad)
}

fn close(got: &[f64], want: &[f64], within: f64) {
    let near =
        got.len() == want.len() && got.iter().zip(want).all(|(g, w)| (g - w).abs() <= within);
    assert!(near, "{got:?} is not within {within} of {want:?}");
}

// ---------------------------------------- a set of six books, x = 100 to 580, whose lettering runs across them

fn set_of_six() -> Mat {
    // Patches of many colours, blended, with a groove between each two books.
    let shade = |i: u32| (90 + i.wrapping_mul(2_654_435_761) % 1009 * 7 % 160) as u8;
    let patches: Vec<Vec3b> = (0..120)
        .map(|i| Vec3b::from([shade(3 * i), shade(3 * i + 1), shade(3 * i + 2)]))
        .collect();
    let patches = Mat::new_rows_cols_with_data(10, 12, &patches).unwrap();
    let mut image = grey(700, 600, 30.0);
    let mut books = Mat::roi_mut(&mut image, Pixels::new(100, 100, 480, 400)).unwrap();
    imgproc::resize(
        &patches,
        &mut books,
        Size::new(480, 400),
        0.0,
        0.0,
        imgproc::INTER_LINEAR,
    )
    .unwrap();
    drop(books);
    for x in (180..580).step_by(80) {
        fill(&mut image, [x - 1, 100, x + 2, 500], 10.0);
    }
    image
}

fn titles() -> Vec<Line> {
    (0..6)
        .map(|i| {
            Line::from_box(
                format!("TITLE {i}"),
                110.0 + 80.0 * f64::from(i),
                470.0,
                60.0,
                15.0,
            )
        })
        .collect()
}

fn with_saga(mut lines: Vec<Line>) -> Vec<Line> {
    lines.push(Line::from_box("THE GREAT SAGA", 140.0, 200.0, 400.0, 80.0));
    lines
}

#[test]
fn set_is_parted_at_its_grooves() {
    let (lines, boxes) = split_sets(
        &set_of_six(),
        with_saga(titles()),
        vec![[90.0, 90.0, 590.0, 510.0]],
    )
    .unwrap();
    assert_eq!(lines, titles()); // shared lettering is on no single book
    assert_eq!(boxes.len(), 6);
    for (i, bbox) in boxes.iter().enumerate() {
        let left = 100.0 + 80.0 * i as f64;
        close(bbox, &[left, 100.0, left + 80.0, 500.0], 5.0);
    }
}

#[test]
fn title_that_was_not_read_still_leaves_its_book() {
    let mut read = titles();
    read.remove(2);
    let (_, boxes) = split_sets(&set_of_six(), with_saga(read), vec![]).unwrap();
    assert_eq!(boxes.len(), 6);
}

#[test]
fn books_already_found_are_left_alone() {
    let found: Vec<Rect> = (0..6)
        .map(|i| 80.0 * f64::from(i))
        .map(|x| [98.0 + x, 105.0, 181.0 + x, 495.0])
        .collect();
    assert_eq!(
        split_sets(&set_of_six(), titles(), found.clone()).unwrap(),
        (titles(), found)
    );
}

#[test]
fn separate_books_with_a_level_row_of_words_are_no_set() {
    // The publisher's name at one height on four thick books, each with a crease in its spine.
    let mut image = grey(700, 600, 30.0);
    let boxes: Vec<Rect> = (0..4)
        .map(|i| 100.0 + 110.0 * f64::from(i))
        .map(|x| [x, 100.0, x + 100.0, 500.0])
        .collect();
    let mut lines = Vec::new();
    for [x, ..] in &boxes {
        let left = *x as i32;
        fill(&mut image, [left, 100, left + 100, 500], 160.0);
        fill(&mut image, [left + 24, 100, left + 27, 500], 10.0);
        fill(&mut image, [left + 74, 100, left + 77, 500], 10.0);
        lines.push(Line::from_box("TOR", x + 35.0, 470.0, 30.0, 15.0));
        lines.push(Line::from_box("SANDERSON", x + 5.0, 120.0, 90.0, 30.0));
    }
    let got = split_sets(&image, lines.clone(), boxes.clone()).unwrap();
    assert_eq!(got, (lines, boxes));
}

#[test]
fn no_grooves_no_split() {
    let boxes = vec![[90.0, 90.0, 590.0, 510.0]];
    let got = split_sets(&grey(700, 600, 200.0), with_saga(titles()), boxes.clone()).unwrap();
    assert_eq!(got, (with_saga(titles()), boxes));
}

// ---------------------------------------------------------- outlines

#[test]
fn cut_off_tilted_cover_is_followed_on_all_sides() {
    let book = [(100, 110), (398, 100), (410, 540), (112, 550)];
    let mut image = grey(550, 700, 200.0);
    let outline: Vector<Point> = book.iter().map(|&(x, y)| Point::new(x, y)).collect();
    imgproc::fill_poly_def(&mut image, &outline, Scalar::new(60.0, 40.0, 30.0, 0.0)).unwrap();
    let mut regions = [Region::new([95.0, 95.0, 415.0, 500.0], vec![])]; // misses the bottom
    fit_outlines(&image, &mut regions).unwrap();
    let want = book.map(|(x, y)| [f64::from(x), f64::from(y)]);
    close(
        regions[0].corners.unwrap().as_flattened(),
        want.as_flattened(),
        5.0,
    );
    close(&regions[0].bbox, &[100.0, 100.0, 410.0, 550.0], 5.0);
}

#[test]
fn neighbours_share_a_boundary() {
    let boxes = [[50.0, 50.0, 104.0, 400.0], [96.0, 60.0, 150.0, 400.0]];
    let mut regions = boxes.map(|b| Region::new(b, vec![]));
    fit_outlines(&grey(300, 500, 128.0), &mut regions).unwrap();
    assert_eq!((regions[0].bbox[2], regions[1].bbox[0]), (100.0, 100.0));
    close(&regions[0].bbox, &[50.0, 50.0, 100.0, 400.0], 0.01); // nothing to snap to elsewhere
}

#[test]
fn spine_end_moves_to_the_edge_but_not_to_the_shelf() {
    let mut image = grey(300, 600, 200.0);
    fill(&mut image, [50, 100, 100, 500], 40.0);
    fill(&mut image, [0, 40, 300, 44], 0.0); // a shelf above
    let mut regions = [Region::new([50.0, 110.0, 100.0, 495.0], vec![])];
    fit_outlines(&image, &mut regions).unwrap();
    close(&regions[0].bbox, &[50.0, 100.0, 100.0, 500.0], 3.0);
}

#[test]
fn spine_leans_with_its_text() {
    let text = leaning("BEYONDERS", 110.0, 100.0, 200.0, 25.0, 80.0);
    let mut regions = [Region::new([80.0, 50.0, 140.0, 400.0], vec![text])];
    fit_outlines(&grey(300, 500, 128.0), &mut regions).unwrap();
    let corners = regions[0].corners.unwrap();
    close(
        &[corners[3][0] - corners[0][0]],
        &[-350.0 / 100_f64.to_radians().tan()],
        1.0,
    );
    close(&regions[0].bbox, &[80.0, 50.0, 140.0, 400.0], 0.01);
}

#[test]
fn no_regions() {
    fit_outlines(&grey(50, 50, 0.0), &mut []).unwrap();
}

// ---------------------------------------------------------- colours

fn swatch(b: f64, g: f64, r: f64) -> Option<Look> {
    colours(&plain(60, 300, (b, g, r)), None).unwrap()
}

#[test]
fn shades_of_a_colour_are_alike_and_other_colours_are_not() {
    // Flat swatches are the hardest case: real spines have a spread of shades.
    assert!(
        alike(
            swatch(30.0, 30.0, 200.0).as_ref(),
            swatch(35.0, 35.0, 180.0).as_ref()
        ) > 0.5
    );
    assert!(
        alike(
            swatch(30.0, 30.0, 200.0).as_ref(),
            swatch(200.0, 60.0, 30.0).as_ref()
        ) < 0.3
    );
}

#[test]
fn colours_are_of_the_box_only_and_an_empty_one_has_none() {
    let mut image = grey(100, 100, 255.0);
    fill(&mut image, [0, 0, 50, 100], 0.0);
    let halves = [[-5.0, 0.0, 50.0, 100.0], [50.0, 0.0, 200.0, 100.0]]
        .map(|b| tint(&image, Some(b)).unwrap().unwrap());
    assert_eq!(
        halves,
        [
            [0.0, 128.0, 128.0, 128.0, 128.0, 128.0, 128.0],
            [255.0, 128.0, 128.0, 128.0, 128.0, 128.0, 128.0]
        ]
    );
    for empty in [
        [20.0, 20.0, 20.4, 90.0],
        [150.0, 0.0, 170.0, 50.0],
        [-20.0, 0.0, -10.0, 50.0],
    ] {
        assert!(
            colours(&image, Some(empty)).unwrap().is_none()
                && tint(&image, Some(empty)).unwrap().is_none()
        );
    }
}
