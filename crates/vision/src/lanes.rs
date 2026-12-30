//! Doing several pieces of work at a time.

use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use anyhow::Result;

/// How many parts of a photo to work on at a time. Each network takes one at a time, so while one
/// thread has lines found and another has lines read, a third gets the next picture ready. More
/// would only wait, and need more memory.
pub const LANES: usize = 3;

/// The results of `work` for each number below `count`, in order, or the first failure.
pub fn each<T: Send>(count: usize, work: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let next = AtomicUsize::new(0);
    let some = || {
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                return done;
            }
            let result = work(i);
            if result.is_err() {
                next.store(count, Ordering::Relaxed); // the rest is of no use
            }
            done.push((i, result));
        }
    };
    let mut done = thread::scope(|scope| {
        let lanes: Vec<_> = (0..count.min(LANES)).map(|_| scope.spawn(some)).collect();
        let lanes = lanes.into_iter();
        lanes
            .flat_map(|lane| lane.join().unwrap_or_else(|panic| resume_unwind(panic)))
            .collect::<Vec<_>>()
    });
    done.sort_by_key(|(i, _)| *i);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Barrier;
    use std::time::Duration;

    use anyhow::bail;

    use super::*;

    #[test]
    fn results_are_in_order() {
        let slow_first = |i: usize| {
            thread::sleep(Duration::from_millis(10 - i as u64));
            Ok(i * i)
        };
        let squares: Vec<usize> = (0..10).map(|i| i * i).collect();
        assert_eq!(each(10, slow_first).unwrap(), squares);
        assert!(each(0, slow_first).unwrap().is_empty());
    }

    #[test]
    fn several_are_done_at_a_time() {
        let all = Barrier::new(LANES); // never opens for fewer
        each(LANES, |_| {
            all.wait();
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn a_failure_stops_the_rest() {
        let begun = AtomicUsize::new(0);
        let failed = each(1000, |i| {
            begun.fetch_add(1, Ordering::Relaxed);
            thread::sleep(Duration::from_millis(1));
            if i == 1 {
                bail!("no good")
            }
            Ok(())
        });
        assert_eq!(failed.unwrap_err().to_string(), "no good");
        assert!(begun.into_inner() < 100);
    }
}
