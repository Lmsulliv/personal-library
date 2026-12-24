//! Random numbers, by the names that numpy gives them.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, StandardNormal};

pub struct Chance(StdRng);

impl Chance {
    pub fn new(seed: u64) -> Chance {
        Chance(StdRng::seed_from_u64(seed))
    }

    /// Whether something that happens with probability `p` does.
    pub fn of(&mut self, p: f64) -> bool {
        self.0.random::<f64>() < p
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.0.random::<f64>()
    }

    /// A whole number from `a` up to but not including `b`.
    pub fn integer(&mut self, a: i32, b: i32) -> i32 {
        self.0.random_range(a..b.max(a + 1))
    }

    pub fn normal(&mut self, mean: f64, spread: f64) -> f64 {
        let z: f64 = StandardNormal.sample(&mut self.0);
        mean + spread * z
    }

    pub fn pick<'a, T>(&mut self, from: &'a [T]) -> &'a T {
        &from[self.0.random_range(0..from.len())]
    }
}
