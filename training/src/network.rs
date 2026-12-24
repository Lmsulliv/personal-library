//! The YOLOX book detector as a trainable network, run step by step from its ONNX file.

use std::{collections::HashMap, path::Path};

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{
    Device, Tensor, TensorData, activation,
    module::{conv2d, max_pool2d},
    ops::{ConvOptions, MaxPoolOptions},
    s,
};

use crate::onnx::Model;

/// What a step does, with only the settings that this network uses.
enum Op {
    /// The picture's four interleaved quarters, one after another.
    Quarters,
    Conv {
        layer: usize,
        stride: usize,
        pad: usize,
    },
    /// Kept unsquashed: later steps only need it that way.
    Sigmoid,
    /// x * sigmoid(x)
    Silu,
    Concat,
    Add,
    MaxPool(usize),
    Double,
    /// One of the outputs, as one row per anchor.
    Rows,
}

struct Step {
    op: Op,
    inputs: Vec<String>,
    output: String,
}

/// A convolution's weights and their names in the file.
pub struct Layer {
    pub names: [String; 2],
    pub weight: Tensor<4>,
    pub bias: Tensor<1>,
}

pub struct Network {
    model: Model,
    steps: Vec<Step>,
    pub layers: Vec<Layer>,
}

impl Network {
    pub fn load(path: &Path, device: &Device) -> Result<Self> {
        let data =
            std::fs::read(path).with_context(|| format!("cannot read {}", path.display()))?;
        let model = Model::new(data)?;
        let (mut steps, mut layers) = (vec![], vec![]);
        for step in &model.steps {
            let mut inputs = step.inputs.clone();
            let op = match step.op.as_str() {
                "Slice" => continue, // only the first steps, done in one go by Quarters
                "Concat" if step.setting("axis")? == 2 => break,
                "Concat" if steps.is_empty() => {
                    inputs.clear();
                    Op::Quarters
                }
                "Concat" => Op::Concat,
                "Conv" => {
                    ensure!(
                        inputs.len() == 3,
                        "a Conv step has no bias in the ONNX file"
                    );
                    let names: [String; 2] = [inputs[1].clone(), inputs[2].clone()];
                    let (shape, values) = model.weight(&names[0])?;
                    let weight = Tensor::from_data(TensorData::new(values, shape), device);
                    let (shape, values) = model.weight(&names[1])?;
                    let bias = Tensor::from_data(TensorData::new(values, shape), device);
                    layers.push(Layer {
                        names,
                        weight,
                        bias,
                    });
                    inputs.truncate(1);
                    Op::Conv {
                        layer: layers.len() - 1,
                        stride: step.setting("strides")?,
                        pad: step.setting("pads")?,
                    }
                }
                "Sigmoid" => Op::Sigmoid,
                "Mul" => {
                    inputs.truncate(1);
                    Op::Silu
                }
                "Add" => Op::Add,
                "MaxPool" => Op::MaxPool(step.setting("kernel_shape")?),
                "Resize" => {
                    inputs.truncate(1);
                    Op::Double
                }
                "Reshape" => {
                    inputs.truncate(1);
                    Op::Rows
                }
                other => bail!("unexpected step {other} in the ONNX file"),
            };
            let output = step
                .outputs
                .first()
                .context("a step without output in the ONNX file")?
                .clone();
            steps.push(Step { op, inputs, output });
        }
        Ok(Self {
            model,
            steps,
            layers,
        })
    }

    /// BGR images (0-255), as [batch, 3, height, width] -> one row per anchor: box, then unsquashed scores.
    pub fn forward(&self, images: Tensor<4>) -> Tensor<3> {
        // How often each result is still needed, to let go of it after that.
        let mut needed = HashMap::<&str, usize>::new();
        for name in self.steps.iter().flat_map(|step| &step.inputs) {
            *needed.entry(name).or_default() += 1;
        }
        let mut made = HashMap::<&str, Tensor<4>>::new();
        let mut outputs = vec![];
        for step in &self.steps {
            let mut take = step.inputs.iter().map(|name| {
                let left = needed.get_mut(name.as_str()).expect("counted above");
                *left -= 1;
                if *left == 0 {
                    made.remove(name.as_str())
                } else {
                    made.get(name.as_str()).cloned()
                }
                .expect("steps come in order")
            });
            let result = match step.op {
                Op::Quarters => {
                    let quarter = |(x, y)| images.clone().slice(s![.., .., y..;2, x..;2]);
                    Tensor::cat([(0, 0), (0, 1), (1, 0), (1, 1)].map(quarter).to_vec(), 1)
                }
                Op::Conv { layer, stride, pad } => {
                    let Layer { weight, bias, .. } = &self.layers[layer];
                    let options = ConvOptions::new([stride; 2], [pad; 2], [1; 2], 1);
                    conv2d(
                        take.next().unwrap(),
                        weight.clone(),
                        Some(bias.clone()),
                        options,
                    )
                }
                Op::Sigmoid => take.next().unwrap(),
                Op::Silu => activation::silu(take.next().unwrap()),
                Op::Concat => Tensor::cat(take.collect(), 1),
                Op::Add => take.next().unwrap() + take.next().unwrap(),
                Op::MaxPool(size) => {
                    let mut options = MaxPoolOptions::new([size; 2]);
                    (options.stride, options.padding) = ([1; 2], [(size / 2, size / 2); 2]);
                    max_pool2d(take.next().unwrap(), options)
                }
                Op::Double => {
                    let value = take.next().unwrap();
                    let [n, c, h, w] = value.dims();
                    let twice = value.reshape([n, c, h, 1, w, 1]).expand([n, c, h, 2, w, 2]);
                    twice.reshape([n, c, 2 * h, 2 * w])
                }
                Op::Rows => {
                    let value = take.next().unwrap();
                    let [n, c, h, w] = value.dims();
                    outputs.push(value.reshape([n, c, h * w]).swap_dims(1, 2));
                    continue;
                }
            };
            made.insert(&step.output, result);
        }
        Tensor::cat(outputs, 1)
    }

    /// Writes the network with these layers' present weights; the rest stay as they were read.
    pub fn save(&mut self, path: &Path, changed: std::ops::Range<usize>) -> Result<()> {
        for layer in &self.layers[changed] {
            let values = [layer.weight.to_data(), layer.bias.to_data()];
            for (name, value) in layer.names.iter().zip(values) {
                self.model.set_weight(
                    name,
                    value.as_slice().map_err(|e| anyhow::anyhow!("{e:?}"))?,
                )?;
            }
        }
        std::fs::write(path, self.model.bytes())
            .with_context(|| format!("cannot write {}", path.display()))
    }
}
