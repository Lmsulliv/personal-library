//! Reads text drawn here. Needs the model files; without them the tests pass with a message.

use std::path::PathBuf;

use bookspotter_ocr::{Networks, Ocr, Reading, TURN};
use opencv::core::{CV_8UC3, Mat, Point, ROTATE_90_CLOCKWISE, ROTATE_180, Scalar, rotate};
use opencv::imgproc::{COLOR_BGR2GRAY, FONT_HERSHEY_SIMPLEX, LINE_AA, cvt_color_def, put_text};

fn ocr() -> Option<Ocr> {
    with(Networks::Small)
}

fn with(networks: Networks) -> Option<Ocr> {
    let folder = std::env::var_os("BOOKSPOTTER_OCR_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".cache/bookspotter/ocr-models")
        });
    if [networks.detect(), TURN, networks.recognise()]
        .iter()
        .any(|name| !folder.join(name).exists())
    {
        eprintln!("skipped: no reading models in {}", folder.display());
        return None;
    }
    Some(Ocr::new(&folder, networks).unwrap())
}

fn blank(width: i32, height: i32) -> Mat {
    Mat::new_rows_cols_with_default(height, width, CV_8UC3, Scalar::all(255.0)).unwrap()
}

fn write(image: &mut Mat, text: &str, x: i32, y: i32, size: f64) {
    let black = Scalar::default();
    put_text(
        image,
        text,
        Point::new(x, y),
        FONT_HERSHEY_SIMPLEX,
        size,
        black,
        3,
        LINE_AA,
        false,
    )
    .unwrap();
}

fn page() -> Mat {
    let mut image = blank(900, 500);
    write(&mut image, "THE LONG WINTER", 60, 120, 2.0);
    write(&mut image, "Laura Wilder", 60, 260, 1.5);
    write(&mut image, "HARPER", 560, 262, 1.5);
    write(&mut image, "1940", 60, 420, 1.5);
    image
}

fn turned(image: &Mat, how: i32) -> Mat {
    let mut out = Mat::default();
    rotate(image, &mut out, how).unwrap();
    out
}

fn texts(readings: &[Reading]) -> Vec<String> {
    readings
        .iter()
        .map(|r| r.text.replace(' ', "").to_uppercase())
        .collect()
}

const PAGE: [&str; 4] = ["THELONGWINTER", "LAURAWILDER", "HARPER", "1940"];

#[test]
fn reads_lines_in_order_with_their_places() {
    let Some(mut ocr) = ocr() else { return };
    let readings = ocr.read(&page()).unwrap();
    assert_eq!(texts(&readings), PAGE);
    assert!(readings.iter().all(|r| r.score > 0.8 && r.score <= 1.0));
    let [top_left, top_right, bottom_right, bottom_left] = readings[0].quad;
    assert!(
        (40.0..=65.0).contains(&top_left[0]) && (55.0..=85.0).contains(&top_left[1]),
        "{top_left:?}"
    );
    assert!(top_right[0] > 500.0 && bottom_right[1] > 115.0 && bottom_left[0] < 65.0);
}

#[test]
fn reads_upside_down_and_upright_text() {
    let Some(mut ocr) = ocr() else { return };
    let mut upside_down = texts(&ocr.read(&turned(&page(), ROTATE_180)).unwrap());
    upside_down.sort();
    let mut expected = PAGE;
    expected.sort();
    assert_eq!(upside_down, expected);
    let mut spine = texts(&ocr.read(&turned(&page(), ROTATE_90_CLOCKWISE)).unwrap());
    spine.sort();
    assert_eq!(spine, expected);
}

#[test]
fn medium_networks_read_the_same_page() {
    let Some(mut ocr) = with(Networks::Medium) else {
        return;
    };
    assert_eq!(texts(&ocr.read(&page()).unwrap()), PAGE);
    let mut spine = texts(&ocr.read(&turned(&page(), ROTATE_90_CLOCKWISE)).unwrap());
    spine.sort();
    let mut expected = PAGE;
    expected.sort();
    assert_eq!(spine, expected);
}

#[test]
fn reads_a_long_strip_in_its_own_coordinates() {
    let Some(mut ocr) = ocr() else { return };
    let mut strip = blank(1200, 60); // gets black bands, which must not show in the places
    write(&mut strip, "A SHORT HISTORY", 300, 45, 1.4);
    let readings = ocr.read(&strip).unwrap();
    assert_eq!(texts(&readings), ["ASHORTHISTORY"]);
    assert!(
        readings[0]
            .quad
            .iter()
            .all(|&[x, y]| (270.0..=720.0).contains(&x) && (0.0..=60.0).contains(&y))
    );
}

#[test]
fn shrinks_a_huge_image_and_scales_the_places_back() {
    let Some(mut ocr) = ocr() else { return };
    let mut image = blank(3600, 1000);
    write(&mut image, "MIDDLEMARCH", 2400, 600, 4.0);
    let readings = ocr.read(&image).unwrap();
    assert_eq!(texts(&readings), ["MIDDLEMARCH"]);
    assert!(
        (2360.0..=2410.0).contains(&readings[0].quad[0][0]),
        "{:?}",
        readings[0].quad
    );
}

#[test]
fn reads_a_grey_image() {
    let Some(mut ocr) = ocr() else { return };
    let mut grey = Mat::default();
    cvt_color_def(&page(), &mut grey, COLOR_BGR2GRAY).unwrap();
    assert_eq!(texts(&ocr.read(&grey).unwrap()), PAGE);
}

#[test]
fn odd_images_do_not_panic() {
    let Some(mut ocr) = ocr() else { return };
    assert_eq!(ocr.read(&Mat::default()).unwrap(), []);
    for (width, height) in [(1, 1), (640, 480), (8, 60), (200, 2), (31, 31)] {
        assert_eq!(
            ocr.read(&blank(width, height)).unwrap(),
            [],
            "{width} x {height}"
        );
    }
    assert!(ocr.read(&blank(4000, 4)).is_err()); // nothing would be left of its height, as in Python
}

#[test]
fn says_which_model_is_missing() {
    for networks in [Networks::Small, Networks::Medium] {
        let error = Ocr::new("/nowhere".as_ref(), networks).err().unwrap();
        assert!(error.to_string().contains(networks.detect()), "{error}");
    }
}
