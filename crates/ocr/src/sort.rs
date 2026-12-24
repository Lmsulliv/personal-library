//! `numpy.argsort` as it is by default. It isn't stable, and the order decides which lines are read
//! together, and so how much padding each gets.

/// The order that sorts `values`, with equal ones in the order numpy leaves them (its quicksort).
pub fn argsort(values: &[f64]) -> Vec<usize> {
    const SMALL: usize = 16;
    let less = |a: usize, b: usize| values[a] < values[b];
    let mut order: Vec<usize> = (0..values.len()).collect();
    if values.len() < 2 {
        return order;
    }
    let (mut low, mut high) = (0, values.len() - 1);
    let mut depth = 2 * values.len().ilog2() as i32;
    let mut waiting = vec![];
    loop {
        // numpy turns to a heap sort here. Only input made to defeat quicksort gets so deep.
        if depth < 0 {
            order[low..=high].sort_by(|&a, &b| values[a].total_cmp(&values[b]));
        } else {
            while high.saturating_sub(low) >= SMALL {
                let middle = low + (high - low) / 2;
                for (a, b) in [(middle, low), (high, middle), (middle, low)] {
                    if less(order[a], order[b]) {
                        order.swap(a, b);
                    }
                }
                let pivot = order[middle];
                let (mut i, mut j) = (low, high - 1);
                order.swap(middle, j);
                loop {
                    i += 1;
                    while less(order[i], pivot) {
                        i += 1;
                    }
                    j -= 1;
                    while less(pivot, order[j]) {
                        j -= 1;
                    }
                    if i >= j {
                        break;
                    }
                    order.swap(i, j);
                }
                order.swap(i, high - 1);
                depth -= 1;
                // The larger part waits.
                if i - low < high - i {
                    waiting.push((i + 1, high, depth));
                    high = i - 1;
                } else {
                    waiting.push((low, i - 1, depth));
                    low = i + 1;
                }
            }
            for i in low + 1..=high {
                let (item, mut j) = (order[i], i);
                while j > low && less(item, order[j - 1]) {
                    order[j] = order[j - 1];
                    j -= 1;
                }
                order[j] = item;
            }
        }
        match waiting.pop() {
            Some(next) => (low, high, depth) = next,
            None => return order,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::argsort;

    #[test]
    fn few_values_keep_the_order_of_equals() {
        assert_eq!(argsort(&[]), []);
        assert_eq!(argsort(&[2.0]), [0]);
        assert_eq!(argsort(&[3.0, 1.0, 2.0, 1.0]), [1, 3, 2, 0]);
    }

    #[test]
    fn many_values_leave_equals_as_numpy_does() {
        let values: Vec<f64> = (0..24).map(|i| (i * 7 % 5) as f64).collect();
        let numpy = [
            0, 20, 15, 5, 10, 18, 13, 8, 23, 3, 6, 16, 1, 21, 11, 9, 4, 14, 19, 22, 12, 17, 2, 7,
        ];
        assert_eq!(argsort(&values), numpy);
        let sorted: Vec<f64> = argsort(&values).into_iter().map(|i| values[i]).collect();
        assert!(sorted.is_sorted());
    }
}
