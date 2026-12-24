//! Loading pictures.

use bookspotter_vision::images::{decode, load_image};
use opencv::core::Vec3b;
use opencv::prelude::*;

/// Both files hold a picture that lies on its side, and say so: a red patch at the top left of
/// 64 x 32 pixels, which is at the top right of the upright picture.
#[test]
fn sideways_pictures_are_turned_upright_once() {
    for file in ["turned.jpg", "turned.heic"] {
        let image =
            load_image(&format!("{}/tests/data/{file}", env!("CARGO_MANIFEST_DIR"))).unwrap();
        assert_eq!((image.cols(), image.rows()), (32, 64), "{file}");
        for (x, y) in [(8, 16), (24, 16), (8, 48), (24, 48)] {
            let [blue, _, red] = image.at_2d::<Vec3b>(y, x).unwrap().0;
            assert_eq!(
                red > blue.saturating_add(100),
                (x, y) == (24, 16),
                "{file} at {x}, {y}"
            );
        }
    }
}

#[test]
fn unreadable_pictures_are_refused() {
    assert!(decode(b"").is_none() && decode(b"no picture").is_none());
    let folder = tempfile::tempdir().unwrap();
    for data in [&b""[..], b"no picture", b"\0\0\0\x18ftypheic\0\0\0\0"] {
        let path = folder.path().join("a.jpg").display().to_string();
        std::fs::write(&path, data).unwrap();
        assert_eq!(
            load_image(&path).unwrap_err().to_string(),
            format!("not a readable image: {path}")
        );
    }
    assert!(load_image("missing.jpg").is_err());
}
