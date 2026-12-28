//! What bookspotter knows about books and text, with no image or network code.

pub mod blurbs;
pub mod fuzz;
pub mod grouping;
pub mod marks;
pub mod matching;
pub mod shelf;
pub mod types;

pub use types::*;

/// Messages for the user go to stderr, so that results on stdout can be piped.
pub fn log(message: impl AsRef<str>) {
    eprintln!("{}", message.as_ref());
}
