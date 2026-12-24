//! Statistics that come out as numpy's do, to the last bit, so that ties break the same way.

/// `np.median`
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let half = values.len() / 2;
    if values.len() % 2 == 1 {
        values[half]
    } else {
        (values[half - 1] + values[half]) / 2.0
    }
}

/// `np.percentile` of 32-bit floats, which it interpolates in 32 bits. Reorders the values.
pub fn percentile(values: &mut [f32], percent: f64) -> f32 {
    let at = (values.len() - 1) as f64 * (percent / 100.0);
    let below = at as usize;
    let part = at - below as f64;
    let (_, &mut a, above) = values.select_nth_unstable_by(below, f32::total_cmp);
    let b = above.iter().copied().min_by(f32::total_cmp).unwrap_or(a);
    if part >= 0.5 {
        b - (b - a) * (1.0 - part) as f32
    } else {
        a + (b - a) * part as f32
    }
}

/// `np.sum` of 32-bit floats: pairwise, eight running sums to a block.
pub fn sum(values: &[f32]) -> f32 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |total, v| total + v);
    }
    if n > 128 {
        let half = n / 2 - n / 2 % 8;
        return sum(&values[..half]) + sum(&values[half..]);
    }
    let (blocks, rest) = values.as_chunks::<8>();
    let r = blocks[1..].iter().fold(blocks[0], |r, block| {
        std::array::from_fn(|i| r[i] + block[i])
    });
    let total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    rest.iter().fold(total, |total, v| total + v)
}

/// `np.mean` of 32-bit floats
pub fn mean(values: &[f32]) -> f64 {
    f64::from((f64::from(sum(values)) / values.len() as f64) as f32)
}

/// Where the greatest value is, the first of them if several are equal: `np.argmax`
pub fn greatest(values: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, value) in values.into_iter().enumerate() {
        if value > best.1 {
            best = (i, value);
        }
    }
    best.0
}
