//! Which book is it: catalogues, memory, and evidence from the books around it.

pub mod catalogue;
pub mod dump;
pub mod local;
pub mod memory;
mod row;
pub mod second_look;
pub mod web;

#[cfg(test)]
mod tests;

use bookspotter_core::{Look, Rect, Tint};

pub use catalogue::{Catalogue, Hardcover, LookupFailed, OpenLibrary, SavedLookups};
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
    /// Read one spine again, much enlarged.
    fn zoom(&self, bbox: Rect) -> Vec<String>;
    fn tint(&self, bbox: Rect) -> Option<Tint>;
}
