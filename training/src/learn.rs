//! One step of training after another: slopes, AdamW, and a running average of the weights.

use std::ops::Range;

use anyhow::Result;
use burn::tensor::{Device, Tensor, TensorData, Transaction};

use crate::{SIZE, data::Box4, loss::loss, network::Network};

const FROZEN: f64 = 0.45; // share of the layers, from the first, left as they were

/// AdamW as in Keras: 1e-7 is added before the bias correction, and the decay comes first.
pub struct AdamW {
    mean: Tensor<1>,
    spread: Tensor<1>,
    steps: i32,
}

impl AdamW {
    const DECAY: f64 = 1e-4;
    const BETAS: [f64; 2] = [0.9, 0.99];

    pub fn new(size: usize, device: &Device) -> Self {
        Self {
            mean: Tensor::zeros([size], device),
            spread: Tensor::zeros([size], device),
            steps: 0,
        }
    }

    pub fn step(&mut self, weights: Tensor<1>, slopes: Tensor<1>, rate: f64) -> Tensor<1> {
        self.steps += 1;
        let [a, b] = Self::BETAS;
        self.mean
            .inplace(|mean| mean * a + slopes.clone() * (1.0 - a));
        self.spread
            .inplace(|spread| spread * b + slopes.square() * (1.0 - b));
        let rate_now = rate * (1.0 - b.powi(self.steps)).sqrt() / (1.0 - a.powi(self.steps));
        weights * (1.0 - Self::DECAY * rate)
            - self.mean.clone() * rate_now / (self.spread.clone().sqrt() + 1e-7)
    }
}

/// Shortens the slopes if they are longer than `most` altogether.
pub fn clip(slopes: Tensor<1>, most: f64) -> Tensor<1> {
    let length = slopes.clone().square().sum().sqrt();
    slopes * (length.clamp_min(most).recip() * most)
}

pub struct Trainer {
    pub network: Network,
    tuned: Range<usize>, // layers
    weights: Tensor<1>,  // of those layers, end to end
    smooth: Tensor<1>,   // running average, steadier than the last step
    optimiser: AdamW,
    device: Device,
}

impl Trainer {
    pub fn new(network: Network, device: &Device) -> Self {
        let tuned = (network.layers.len() as f64 * FROZEN) as usize..network.layers.len();
        let parts = network.layers[tuned.clone()].iter();
        let parts = parts
            .flat_map(|l| [l.weight.clone().flatten(0, 3), l.bias.clone()])
            .collect();
        let weights = Tensor::cat(parts, 0);
        let optimiser = AdamW::new(weights.dims()[0], device);
        let mut trainer = Self {
            network,
            tuned,
            smooth: weights.clone(),
            weights,
            optimiser,
            device: device.clone(),
        };
        trainer.install(trainer.weights.clone());
        trainer
    }

    /// Puts weights that lie end to end into the network, ready to have slopes.
    fn install(&mut self, weights: Tensor<1>) {
        let mut at = 0;
        let mut next = |size| {
            at += size;
            weights.clone().narrow(0, at - size, size)
        };
        for layer in &mut self.network.layers[self.tuned.clone()] {
            let shape = layer.weight.dims();
            layer.weight = next(shape.iter().product())
                .reshape(shape)
                .autodiff()
                .require_grad();
            layer.bias = next(layer.bias.dims()[0]).autodiff().require_grad();
        }
    }

    /// The loss and overlap for these pictures (planes of blue, green and red), and the slopes, end to end.
    pub fn slopes(
        &self,
        images: Vec<f32>,
        books: &[Vec<Box4>],
        ignore: &[Vec<Box4>],
    ) -> Result<([Tensor<1>; 2], Tensor<1>)> {
        let images = Tensor::from_data(
            TensorData::new(images, [books.len(), 3, SIZE, SIZE]),
            &self.device,
        );
        let [value, overlap] = loss(&self.network, images, books, ignore)?;
        let mut slopes = value.backward();
        let mut parts = vec![];
        for layer in &self.network.layers[self.tuned.clone()] {
            parts.push(
                layer
                    .weight
                    .grad_remove(&mut slopes)
                    .expect("every weight matters")
                    .flatten(0, 3),
            );
            parts.push(
                layer
                    .bias
                    .grad_remove(&mut slopes)
                    .expect("every weight matters"),
            );
        }
        Ok(([value.inner(), overlap], Tensor::cat(parts, 0)))
    }

    /// Learns from a few pictures; `keep` is the share of the running average that stays.
    pub fn learn(
        &mut self,
        images: Vec<f32>,
        books: &[Vec<Box4>],
        ignore: &[Vec<Box4>],
        rate: f64,
        keep: f64,
    ) -> Result<[f64; 2]> {
        let ([value, overlap], slopes) = self.slopes(images, books, ignore)?;
        self.weights = self
            .optimiser
            .step(self.weights.clone(), clip(slopes, 10.0), rate);
        self.smooth
            .inplace(|smooth| smooth * keep + self.weights.clone() * (1.0 - keep));
        self.install(self.weights.clone());
        let read = Transaction::default()
            .register(value)
            .register(overlap)
            .try_execute();
        let numbers = read.map_err(|e| anyhow::anyhow!("{e:?}"))?;
        Ok([0, 1].map(|i| f64::from(numbers[i].as_slice::<f32>().expect("asked for as f32")[0])))
    }

    /// Ends the training: saves the network with the running average of its weights.
    pub fn save(mut self, path: &std::path::Path) -> Result<()> {
        self.install(self.smooth.clone());
        self.network.save(path, self.tuned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_like_keras() {
        let device = Device::flex();
        let mut weights = Tensor::<1>::from_data([1.0, -2.0, 0.5, 3.0], &device);
        let mut optimiser = AdamW::new(4, &device);
        let steps = [
            (
                [10.0, -4.0, 0.0, 1e-7],
                0.01,
                [0.989999, -1.989998, 0.49999949, 2.9991474],
            ),
            (
                [-30.0, 2.0, 40.0, 1e-6],
                0.02,
                [0.98681355, -1.9782372, 0.48514929, 2.9956925],
            ),
        ];
        for (slopes, rate, expected) in steps {
            weights = optimiser.step(
                weights,
                clip(Tensor::from_data(slopes, &device), 10.0),
                rate,
            );
            for (found, expected) in weights
                .to_data()
                .try_into_vec::<f32>()
                .unwrap()
                .iter()
                .zip(expected)
            {
                assert!((found - expected as f32).abs() < 1e-6, "{found} {expected}");
            }
        }
    }

    #[test]
    fn short_slopes_are_left_alone() {
        let slopes = clip(Tensor::from_data([3.0, 4.0], &Device::flex()), 10.0);
        assert_eq!(
            slopes.into_data().try_into_vec::<f32>().unwrap(),
            [3.0, 4.0]
        );
    }
}
