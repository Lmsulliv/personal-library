//! numpy's `default_rng(seed).permutation(n)`, so that pictures come in the same order as before.

/// numpy's PCG64, seeded through its SeedSequence.
pub struct Rng {
    state: u128,
    step: u128,
    spare: Option<u32>, // the other half of the last 64 bits
}

impl Rng {
    pub fn new(seed: u32) -> Self {
        let mut factor = 0x43b0_d7e5_u32;
        let mut scramble = |value: u32| {
            let value = value ^ factor;
            factor = factor.wrapping_mul(0x931e_8875);
            let value = value.wrapping_mul(factor);
            value ^ (value >> 16)
        };
        let mut pool = [seed, 0, 0, 0].map(&mut scramble);
        for from in 0..4 {
            for to in (0..4).filter(|&to| to != from) {
                let mixed = pool[to].wrapping_mul(0xca01_f9dd);
                let mixed = mixed.wrapping_sub(scramble(pool[from]).wrapping_mul(0x4973_f715));
                pool[to] = mixed ^ (mixed >> 16);
            }
        }
        let mut factor = 0x8b51_f9dd_u32;
        let words: [u32; 8] = std::array::from_fn(|i| {
            let value = pool[i % 4] ^ factor;
            factor = factor.wrapping_mul(0x58f3_8ded);
            let value = value.wrapping_mul(factor);
            value ^ (value >> 16)
        });
        let long = |i: usize| u128::from(words[2 * i]) | u128::from(words[2 * i + 1]) << 32;
        let mut rng = Self {
            state: 0,
            step: (long(2) << 64 | long(3)) << 1 | 1,
            spare: None,
        };
        rng.advance();
        rng.state = rng.state.wrapping_add(long(0) << 64 | long(1));
        rng.advance();
        rng
    }

    fn advance(&mut self) {
        self.state = self
            .state
            .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645)
            .wrapping_add(self.step);
    }

    fn next(&mut self) -> u32 {
        self.spare.take().unwrap_or_else(|| {
            self.advance();
            let folded = (self.state >> 64) as u64 ^ self.state as u64;
            let bits = folded.rotate_right((self.state >> 122) as u32);
            self.spare = Some((bits >> 32) as u32);
            bits as u32
        })
    }

    /// An even pick from 0..=most, which must be above 0.
    fn up_to(&mut self, most: u32) -> usize {
        let mask = u32::MAX >> most.leading_zeros();
        loop {
            let pick = self.next() & mask;
            if pick <= most {
                return pick as usize;
            }
        }
    }

    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut order: Vec<_> = (0..n).collect();
        for i in (1..n).rev() {
            order.swap(i, self.up_to(i as u32));
        }
        order
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_order_as_numpy() {
        let mut rng = Rng::new(0);
        assert_eq!(rng.permutation(12), [9, 2, 7, 4, 5, 11, 0, 3, 6, 10, 8, 1]);
        assert_eq!(rng.permutation(12), [10, 9, 5, 4, 2, 7, 6, 1, 3, 11, 8, 0]);
    }
}
