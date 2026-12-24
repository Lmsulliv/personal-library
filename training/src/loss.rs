//! How wrong the network's finds are, as in YOLOX.

use std::sync::LazyLock;

use anyhow::Result;
use burn::tensor::{Device, Tensor, TensorData, Transaction, activation, s};

use crate::{SIZE, data::Box4, network::Network};

const BOOK: usize = 73; // among the 80 kinds of thing that the network knows

/// A place in the picture where the network can find something.
struct Anchor {
    x: f32, // in strides
    y: f32,
    stride: f32,
}

impl Anchor {
    fn centre(&self) -> [f32; 2] {
        [(self.x + 0.5) * self.stride, (self.y + 0.5) * self.stride]
    }
}

static ANCHORS: LazyLock<Vec<Anchor>> = LazyLock::new(|| {
    let level = |stride: usize| {
        let side = SIZE / stride;
        (0..side * side).map(move |i| Anchor {
            x: (i % side) as f32,
            y: (i / side) as f32,
            stride: stride as f32,
        })
    };
    [8, 16, 32].into_iter().flat_map(level).collect()
});

fn area(b: &Box4) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

fn shared(a: &Box4, b: &Box4) -> f32 {
    area(&[
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ])
}

/// The book that an anchor answers for, and how well it fits it now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Answer {
    pub book: usize,
    pub fit: f32,
}

/// Which anchors of one picture answer for a book, and for which one.
/// Each book gets the few anchors that suit it best (YOLOX's SimOTA).
pub fn assign(boxes: &[Box4], scores: &[f32], books: &[Box4]) -> Vec<Option<Answer>> {
    let mut answers: Vec<Option<(f32, Answer)>> = vec![None; ANCHORS.len()];
    let mut able = vec![]; // anchor, fit, cost
    for (book, b) in books.iter().enumerate().filter(|(_, b)| b[2] > 0.0) {
        able.clear();
        for (i, anchor) in ANCHORS.iter().enumerate() {
            let at = anchor.centre();
            let inside = (0..2).all(|k| at[k] > b[k] && at[k] < b[k + 2]);
            let near =
                (0..2).all(|k| (at[k] - (b[k] + b[k + 2]) / 2.0).abs() < 2.5 * anchor.stride);
            if inside || near {
                let common = shared(b, &boxes[i]);
                let fit = common / (area(b) + area(&boxes[i]) - common).max(1e-6);
                let doubt = if inside && near { 0.0 } else { 1e5 };
                able.push((
                    i,
                    fit,
                    -scores[i].clamp(1e-6, 1.0).ln() - 3.0 * (fit + 1e-8).ln() + doubt,
                ));
            }
        }
        able.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let count = (able.iter().take(10).map(|a| a.1).sum::<f32>() as usize).clamp(1, 10);
        able.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
        let limit = able.get(count - 1).map_or(f32::INFINITY, |a| a.2);
        for &(i, fit, cost) in able.iter().take_while(|a| a.2 <= limit) {
            if answers[i].is_none_or(|(least, _)| cost < least) {
                answers[i] = Some((cost, Answer { book, fit }));
            }
        }
    }
    answers
        .into_iter()
        .map(|a| a.map(|(_, answer)| answer))
        .collect()
}

/// What the network should have said, for each anchor of each picture.
struct Truth {
    answers: Tensor<2>, // 1 where an anchor answers for a book
    fit: Tensor<2>,
    judged: Tensor<2>, // 0 where it is neither right nor wrong
    target: Tensor<3>,
    count: f32,
}

impl Truth {
    fn new(
        boxes: &[Box4],
        scores: &[f32],
        books: &[Vec<Box4>],
        ignore: &[Vec<Box4>],
        device: &Device,
    ) -> Self {
        let (mut answers, mut fit, mut judged, mut target) = (vec![], vec![], vec![], vec![]);
        let size = ANCHORS.len();
        for (i, (books, ignore)) in books.iter().zip(ignore).enumerate() {
            let found = assign(
                &boxes[i * size..][..size],
                &scores[i * size..][..size],
                books,
            );
            for (anchor, answer) in ANCHORS.iter().zip(found) {
                let at = anchor.centre();
                // Cut-off and unclear books are neither right nor wrong.
                let unclear = ignore
                    .iter()
                    .any(|b| (0..2).all(|k| at[k] > b[k] && at[k] < b[k + 2]));
                answers.push(f32::from(answer.is_some()));
                judged.push(f32::from(answer.is_some() || !unclear));
                fit.push(answer.map_or(0.0, |a| a.fit));
                target.extend(answer.map_or([0.0; 4], |a| books[a.book]));
            }
        }
        let count = answers.iter().sum::<f32>().max(1.0);
        let table =
            |values| Tensor::from_data(TensorData::new(values, [books.len(), size]), device);
        Self {
            answers: table(answers),
            fit: table(fit),
            judged: table(judged),
            target: Tensor::from_data(TensorData::new(target, [books.len(), size, 4]), device),
            count,
        }
    }
}

/// Binary cross-entropy of unsquashed scores.
fn entropy(target: Tensor<2>, score: Tensor<2>) -> Tensor<2> {
    activation::relu(score.clone()) - score.clone() * target + score.abs().neg().exp().log1p()
}

fn product(sides: Tensor<3>) -> Tensor<2> {
    let [n, m, _] = sides.dims();
    let side = |k| sides.clone().narrow(2, k, 1).reshape([n, m]);
    side(0) * side(1)
}

/// The finds as boxes in the picture (top left and bottom right corners), and
/// the unsquashed scores for being something and for being a book.
pub struct Finds {
    corners: [Tensor<3>; 2],
    object: Tensor<2>,
    book: Tensor<2>,
}

impl Finds {
    pub fn new(out: Tensor<3>) -> Self {
        let (device, [n, m, _]) = (out.device().without_autodiff(), out.dims());
        let grid: Vec<_> = ANCHORS.iter().flat_map(|a| [a.x, a.y]).collect();
        let grid = Tensor::<3>::from_data(TensorData::new(grid, [1, m, 2]), &device);
        let stride: Vec<_> = ANCHORS.iter().map(|a| a.stride).collect();
        let stride = Tensor::<3>::from_data(TensorData::new(stride, [1, m, 1]), &device);
        let centre = (out.clone().slice(s![.., .., 0..2]) + grid) * stride.clone();
        let half = out.clone().slice(s![.., .., 2..4]).clamp_max(6.0).exp() * stride / 2.0;
        let score = |k| out.clone().narrow(2, k, 1).reshape([n, m]);
        Self {
            corners: [centre.clone() - half.clone(), centre + half],
            object: score(4),
            book: score(5 + BOOK),
        }
    }

    /// The boxes and scores as plain numbers.
    pub fn read(&self) -> Result<(Vec<Box4>, Vec<f32>)> {
        let boxes = Tensor::cat(self.corners.clone().map(Tensor::inner).to_vec(), 2);
        let scores = activation::sigmoid(self.object.clone().inner())
            * activation::sigmoid(self.book.clone().inner());
        let read = Transaction::default()
            .register(boxes)
            .register(scores)
            .try_execute();
        let [boxes, scores] = read
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .try_into()
            .expect("two were asked for");
        let numbers = |data: TensorData| {
            data.try_into_vec::<f32>()
                .map_err(|e| anyhow::anyhow!("{e:?}"))
        };
        Ok((numbers(boxes)?.as_chunks().0.to_vec(), numbers(scores)?))
    }
}

/// The loss, and the mean overlap of the finds with their books.
pub fn loss(
    network: &Network,
    images: Tensor<4>,
    books: &[Vec<Box4>],
    ignore: &[Vec<Box4>],
) -> Result<[Tensor<1>; 2]> {
    let finds = Finds::new(network.forward(images));
    let (boxes, scores) = finds.read()?;
    let Finds {
        corners: [low, high],
        object,
        book,
    } = finds;
    let device = object.device().without_autodiff();
    let Truth {
        answers,
        fit,
        judged,
        target,
        count,
    } = Truth::new(&boxes, &scores, books, ignore, &device);
    let (from, to) = (target.clone().narrow(2, 0, 2), target.narrow(2, 2, 2));
    let between = |low: Tensor<3>, high: Tensor<3>| product((high - low).clamp_min(0.0));
    let common = between(
        low.clone().max_pair(from.clone()),
        high.clone().min_pair(to.clone()),
    );
    let union =
        between(from.clone(), to.clone()) + between(low.clone(), high.clone()) - common.clone();
    let around = product(high.max_pair(to) - low.min_pair(from));
    let overlap = common / union.clone().clamp_min(1e-6);
    let off: Tensor<2> = 1.0 - overlap.clone() + (around.clone() - union) / around.clamp_min(1e-6);
    let total: Tensor<1> = (off * answers.clone()).sum() * 5.0
        + (entropy(answers.clone(), object) * judged).sum()
        + (entropy(fit * answers.clone(), book) * answers.clone()).sum();
    Ok([total / count, (overlap.inner() * answers).sum() / count])
}

#[cfg(test)]
mod tests {
    use super::*;

    // The expected numbers in these tests come from the TensorFlow version.

    #[test]
    fn each_book_gets_the_anchors_that_suit_it_best() {
        let finds = ANCHORS.iter().enumerate().map(|(i, a)| {
            let ([x, y], w, h) = (
                a.centre(),
                (1 + i % 5) as f32 * a.stride / 2.0,
                (2 + i % 7) as f32 * a.stride / 2.0,
            );
            [x - w, y - h, x + w, y + h]
        });
        let scores: Vec<_> = (0..ANCHORS.len())
            .map(|i| (i * 37 % 101 + 1) as f32 / 102.0)
            .collect();
        let books = [
            [40.0, 30.0, 76.0, 90.0],
            [60.0, 40.0, 100.0, 100.0],
            [200.0, 200.0, 420.0, 400.0],
            [300.0, 10.0, 304.0, 14.0],
        ];
        let found = assign(&finds.collect::<Vec<_>>(), &scores, &books);
        let found: Vec<_> = found
            .iter()
            .enumerate()
            .filter_map(|(i, a)| a.map(|a| (i, a.book, a.fit)))
            .collect();
        let expected = [
            (92, 3, 0.0277778),
            (398, 0, 0.664557),
            (454, 0, 0.57754),
            (458, 1, 0.533333),
            (513, 1, 0.426667),
            (514, 1, 0.5625),
            (3223, 0, 0.421875),
            (3251, 0, 0.648045),
            (3281, 1, 0.390335),
            (4029, 2, 0.316234),
            (4042, 2, 0.325947),
            (4069, 2, 0.465455),
        ];
        assert_eq!(found.len(), expected.len(), "{found:?}");
        for (found, expected) in found.iter().zip(expected) {
            assert!(
                (found.0, found.1) == (expected.0, expected.1)
                    && (found.2 - expected.2).abs() < 1e-5,
                "{found:?}"
            );
        }
    }

    #[test]
    fn a_picture_without_books_has_no_answers() {
        let (boxes, scores) = (
            vec![[0.0, 0.0, 9.0, 9.0]; ANCHORS.len()],
            vec![0.5; ANCHORS.len()],
        );
        assert!(assign(&boxes, &scores, &[]).iter().all(Option::is_none));
    }

    #[test]
    fn entropy_holds_for_extreme_scores() {
        let table = |v: [f32; 4]| Tensor::<2>::from_data([v], &Device::flex());
        let found = entropy(
            table([1.0, 0.0, 0.25, 1.0]),
            table([200.0, 200.0, 0.5, -200.0]),
        );
        let expected = [0.0, 200.0, 0.849077, 200.0];
        for (found, expected) in found
            .into_data()
            .try_into_vec::<f32>()
            .unwrap()
            .iter()
            .zip(expected)
        {
            assert!((found - expected).abs() < 1e-5, "{found} {expected}");
        }
    }
}
