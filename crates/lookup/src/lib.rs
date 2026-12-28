//! Which book is it: catalogues, memory, and evidence from the books around it.

pub mod catalogue;
mod closest;
pub mod dump;
mod gap;
pub mod hardcover_copy;
pub mod local;
pub mod memory;
mod numbered;
mod row;
pub mod second_look;
mod several;
mod vocabulary;
pub mod web;

#[cfg(test)]
mod tests;

use bookspotter_core::{Look, Rect, Tint};

pub use catalogue::{Catalogue, Hardcover, LookupFailed, OpenLibrary, SavedLookups};
pub use closest::closest;
pub use local::LocalLibrary;
pub use memory::Memory;
pub use second_look::SecondLook;

/// Turns the bytes of a cover picture into its colours. Kept abstract so that this
/// crate needs no image code.
pub trait CoverColours: Send + Sync {
    fn colours(&self, picture: &[u8]) -> Option<(Look, Tint)>;
}

/// The picture being looked at, for a closer look at single spines.
pub trait Scene {
    /// Read one spine again, much enlarged. Like for `tint`, the box is as it would be if the book
    /// were turned straight, and `lean` says how far it is turned.
    fn zoom(&self, bbox: Rect, lean: f64) -> Vec<String>;
    fn tint(&self, bbox: Rect, lean: f64) -> Option<Tint>;
}
