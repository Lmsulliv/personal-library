//! Growing a box, as Clipper 6 does it (Angus Johnson's library, which RapidOCR calls through pyclipper).

use std::f64::consts::{PI, TAU};

const ARC_TOLERANCE: f64 = 0.25;

/// The outline of a box after moving its edges out by `distance`, with rounded corners. Clipper then
/// merges the outline with itself, which can only drop points inside it, so for the smallest
/// rectangle round the result that step makes no difference. Empty if the box has no area.
pub fn grow(corners: &[[f32; 2]; 4], distance: f64) -> Vec<[i32; 2]> {
    // Clipper works in whole numbers, and pyclipper cuts the fractions off.
    let mut path: Vec<[f64; 2]> = corners
        .iter()
        .map(|c| c.map(|v| v.trunc() as f64))
        .collect();
    path.dedup();
    while path.len() > 1 && path.first() == path.last() {
        path.pop();
    }
    let twice_area = twice_area(&path);
    if path.len() < 3 || twice_area == 0.0 || distance <= 0.0 {
        return vec![];
    }
    if twice_area < 0.0 {
        path.reverse();
    }

    let tolerance = ARC_TOLERANCE.min(distance * ARC_TOLERANCE);
    let steps = (PI / (1.0 - tolerance / distance).acos()).min(distance * PI);
    let (sin, cos) = (TAU / steps).sin_cos();
    let steps_per_radian = steps / TAU;

    let n = path.len();
    let normals: Vec<[f64; 2]> = (0..n).map(|i| normal(path[i], path[(i + 1) % n])).collect();
    let mut out = vec![];
    let mut k = n - 1;
    for j in 0..n {
        let mut push = |[x, y]: [f64; 2]| {
            out.push([
                away(path[j][0] + x * distance),
                away(path[j][1] + y * distance),
            ]);
        };
        let (a, b) = (normals[k], normals[j]);
        let cross = a[0] * b[1] - b[0] * a[1];
        let dot = a[0] * b[0] + b[1] * a[1];
        if (cross * distance).abs() < 1.0 && dot > 0.0 {
            push(a); // next to no corner; the next one is still measured from the edge before it
            continue;
        }
        let cross = cross.clamp(-1.0, 1.0);
        if cross < 0.0 {
            push(a);
            push([0.0, 0.0]);
            push(b);
        } else {
            let arc = away(steps_per_radian * cross.atan2(dot).abs()).max(1);
            let [mut x, mut y] = a;
            for _ in 0..arc {
                push([x, y]);
                (x, y) = (x * cos - sin * y, x * sin + y * cos);
            }
            push(b);
        }
        k = j;
    }
    out
}

/// Round to a whole number, halves away from zero.
fn away(v: f64) -> i32 {
    (v + 0.5f64.copysign(v)) as i32
}

fn normal(from: [f64; 2], to: [f64; 2]) -> [f64; 2] {
    let (dx, dy) = (to[0] - from[0], to[1] - from[1]);
    let scale = 1.0 / (dx * dx + dy * dy).sqrt();
    [dy * scale, -(dx * scale)]
}

fn twice_area(path: &[[f64; 2]]) -> f64 {
    let n = path.len();
    (0..n)
        .map(|i| (path[(i + n - 1) % n], path[i]))
        .map(|(a, b)| -(a[0] + b[0]) * (a[1] - b[1]))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::grow;

    /// The answers are pyclipper 1.4's, plus the points along straight edges that it drops.
    #[test]
    fn grows_like_pyclipper() {
        let mut level = grow(
            &[[10.0, 10.0], [60.0, 10.0], [60.0, 30.0], [10.0, 30.0]],
            6.4,
        );
        level.sort();
        level.dedup();
        assert_eq!(
            level,
            [
                [4, 10],
                [4, 30],
                [4, 33],
                [5, 7],
                [7, 4],
                [7, 35],
                [10, 4],
                [10, 36],
                [60, 4],
                [60, 36],
                [63, 5],
                [63, 36],
                [65, 33],
                [66, 7],
                [66, 10],
                [66, 30]
            ]
        );
        let mut tilted = grow(
            &[[10.7, 20.9], [90.2, 40.3], [84.6, 63.8], [5.1, 44.4]],
            9.3,
        );
        tilted.sort();
        tilted.dedup();
        assert_eq!(
            tilted,
            [
                [-4, 42],
                [-4, 48],
                [-1, 51],
                [1, 18],
                [3, 14],
                [3, 53],
                [6, 12],
                [12, 11],
                [82, 72],
                [88, 72],
                [91, 69],
                [92, 31],
                [93, 65],
                [96, 33],
                [99, 36],
                [99, 42]
            ]
        );
    }

    #[test]
    fn a_box_without_area_gives_nothing() {
        assert!(grow(&[[1.2, 1.0], [1.4, 9.0], [1.6, 9.0], [1.8, 1.0]], 2.0).is_empty());
        assert!(grow(&[[5.0; 2]; 4], 0.0).is_empty());
    }
}
