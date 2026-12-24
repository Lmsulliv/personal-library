//! The few parts of the ONNX format (protobuf) used here: the network's steps,
//! and where in the file each weight lies, so tuned ones can replace it there.

use std::{collections::HashMap, ops::Range};

use anyhow::{Context, Result, bail, ensure};

/// One step of the network.
#[derive(Debug, Default, Clone)]
pub struct Step {
    pub op: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub settings: HashMap<String, Vec<usize>>,
}

impl Step {
    /// The first number of a setting.
    pub fn setting(&self, name: &str) -> Result<usize> {
        let found = self.settings.get(name).and_then(|v| v.first());
        found
            .copied()
            .with_context(|| format!("a {} step lacks {name} in the ONNX file", self.op))
    }
}

/// A weight's shape and place in the file.
#[derive(Debug, Default, Clone)]
pub struct Place {
    pub shape: Vec<usize>,
    pub bytes: Range<usize>,
}

pub struct Model {
    data: Vec<u8>,
    pub steps: Vec<Step>,
    pub places: HashMap<String, Place>,
}

enum Value {
    Number(u64),
    Span(Range<usize>),
    Real,
}

/// Goes through the protobuf fields in part of the file.
struct Fields<'a> {
    data: &'a [u8],
    at: usize,
    end: usize,
}

impl<'a> Fields<'a> {
    fn new(data: &'a [u8], span: Range<usize>) -> Self {
        Self {
            data,
            at: span.start,
            end: span.end,
        }
    }

    fn number(&mut self) -> Result<u64> {
        let mut value = 0;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .data
                .get(self.at)
                .context("the ONNX file is cut short")?;
            self.at += 1;
            value |= u64::from(byte & 127) << shift;
            if byte < 128 {
                return Ok(value);
            }
        }
        bail!("a number in the ONNX file is too long")
    }

    fn next(&mut self) -> Result<Option<(u64, Value)>> {
        if self.at >= self.end {
            return Ok(None);
        }
        let key = self.number()?;
        let value = match key & 7 {
            0 => Value::Number(self.number()?),
            2 => {
                let size = self.number()? as usize;
                let start = self.at;
                self.at = start
                    .checked_add(size)
                    .filter(|&e| e <= self.end)
                    .context("the ONNX file is cut short")?;
                Value::Span(start..self.at)
            }
            5 => {
                self.at += 4;
                Value::Real
            }
            kind => bail!("unexpected field kind {kind} in the ONNX file"),
        };
        Ok(Some((key >> 3, value)))
    }
}

fn text(data: &[u8], span: Range<usize>) -> Result<String> {
    Ok(std::str::from_utf8(&data[span])?.to_owned())
}

/// Whole numbers come one by one, or packed together.
fn integers(data: &[u8], value: Value) -> Result<Vec<usize>> {
    match value {
        Value::Number(one) => Ok(vec![one as usize]),
        Value::Span(span) => {
            let (mut fields, mut found) = (Fields::new(data, span), vec![]);
            while fields.at < fields.end {
                found.push(fields.number()? as usize);
            }
            Ok(found)
        }
        Value::Real => bail!("expected whole numbers in the ONNX file"),
    }
}

fn read_step(data: &[u8], span: Range<usize>) -> Result<Step> {
    let (mut step, mut fields) = (Step::default(), Fields::new(data, span));
    while let Some(field) = fields.next()? {
        match field {
            (1, Value::Span(name)) => step.inputs.push(text(data, name)?),
            (2, Value::Span(name)) => step.outputs.push(text(data, name)?),
            (4, Value::Span(name)) => step.op = text(data, name)?,
            (5, Value::Span(setting)) => {
                let (mut name, mut values) = (String::new(), vec![]);
                let mut parts = Fields::new(data, setting);
                while let Some(part) = parts.next()? {
                    match part {
                        (1, Value::Span(span)) => name = text(data, span)?,
                        (3 | 8, value) => values.extend(integers(data, value)?),
                        _ => {}
                    }
                }
                step.settings.insert(name, values);
            }
            _ => {}
        }
    }
    Ok(step)
}

fn read_place(data: &[u8], span: Range<usize>) -> Result<(String, Place)> {
    let (mut name, mut place, mut fields) =
        (String::new(), Place::default(), Fields::new(data, span));
    while let Some(field) = fields.next()? {
        match field {
            (1, value) => place.shape.extend(integers(data, value)?),
            (8, Value::Span(span)) => name = text(data, span)?,
            (9, Value::Span(span)) => place.bytes = span,
            _ => {}
        }
    }
    Ok((name, place))
}

impl Model {
    pub fn new(data: Vec<u8>) -> Result<Self> {
        let mut fields = Fields::new(&data, 0..data.len());
        let graph = loop {
            match fields
                .next()?
                .context("there is no network in the ONNX file")?
            {
                (7, Value::Span(span)) => break span,
                _ => continue,
            }
        };
        let (mut steps, mut places, mut fields) =
            (vec![], HashMap::new(), Fields::new(&data, graph));
        while let Some(field) = fields.next()? {
            match field {
                (1, Value::Span(span)) => steps.push(read_step(&data, span)?),
                (5, Value::Span(span)) => places.extend([read_place(&data, span)?]),
                _ => {}
            }
        }
        Ok(Self {
            data,
            steps,
            places,
        })
    }

    fn place(&self, name: &str) -> Result<&Place> {
        let place = self
            .places
            .get(name)
            .with_context(|| format!("weight {name} is not in the ONNX file"))?;
        let size = 4 * place.shape.iter().product::<usize>();
        ensure!(
            place.bytes.len() == size,
            "weight {name} is not stored as plain 32-bit numbers in the ONNX file"
        );
        Ok(place)
    }

    /// A weight's shape and values.
    pub fn weight(&self, name: &str) -> Result<(&[usize], Vec<f32>)> {
        let place = self.place(name)?;
        let (numbers, _) = self.data[place.bytes.clone()].as_chunks();
        Ok((
            &place.shape,
            numbers.iter().map(|&b| f32::from_le_bytes(b)).collect(),
        ))
    }

    /// Puts new values in a weight's place. Nothing else in the file changes.
    pub fn set_weight(&mut self, name: &str, values: &[f32]) -> Result<()> {
        let bytes = self.place(name)?.bytes.clone();
        ensure!(
            bytes.len() == 4 * values.len(),
            "weight {name} changed size"
        );
        let (places, _) = self.data[bytes].as_chunks_mut();
        for (place, value) in places.iter_mut().zip(values) {
            *place = value.to_le_bytes();
        }
        Ok(())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(number: u8, content: &[u8]) -> Vec<u8> {
        [&[number << 3 | 2, content.len() as u8], content].concat()
    }

    /// A network of one convolution, with a 1x3 weight.
    fn small() -> Vec<u8> {
        let numbers: Vec<_> = [1.0f32, 2.0, 3.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let weight = [
            vec![1 << 3, 1, 1 << 3, 3, 2 << 3, 1],
            field(8, b"w"),
            field(9, &numbers),
        ]
        .concat();
        let pads = [field(1, b"pads"), field(8, &[1, 1, 200, 1])].concat();
        let group = [field(1, b"group"), vec![3 << 3, 1]].concat();
        let step = [
            field(1, b"x"),
            field(1, b"w"),
            field(2, b"y"),
            field(4, b"Conv"),
            field(5, &pads),
            field(5, &group),
        ];
        let graph = [field(1, &step.concat()), field(5, &weight)].concat();
        [vec![1 << 3, 7], field(7, &graph), field(2, b"the end")].concat()
    }

    #[test]
    fn reads_steps_and_weights() {
        let model = Model::new(small()).unwrap();
        let [step] = &model.steps[..] else {
            panic!("{:?}", model.steps)
        };
        assert_eq!(
            (step.op.as_str(), &step.inputs[..], &step.outputs[..]),
            ("Conv", &["x".into(), "w".into()][..], &["y".into()][..])
        );
        assert_eq!(step.settings["pads"], [1, 1, 200]);
        assert_eq!(step.setting("group").unwrap(), 1);
        assert!(step.setting("strides").is_err());
        assert_eq!(
            model.weight("w").unwrap(),
            (&[1, 3][..], vec![1.0, 2.0, 3.0])
        );
    }

    #[test]
    fn saving_changes_only_the_weight() {
        let (before, mut model) = (small(), Model::new(small()).unwrap());
        model.set_weight("w", &[1.0, -5.5, 3.0]).unwrap();
        let place = model.places["w"].bytes.clone();
        assert_eq!(model.weight("w").unwrap().1, [1.0, -5.5, 3.0]);
        assert_eq!(model.bytes()[..place.start], before[..place.start]);
        assert_eq!(model.bytes()[place.end..], before[place.end..]);
        assert!(model.set_weight("w", &[1.0]).is_err());
        assert!(model.set_weight("v", &[1.0]).is_err());
    }

    #[test]
    fn a_damaged_file_is_an_error() {
        let whole = small();
        assert!(Model::new(whole[..whole.len() / 2].to_vec()).is_err());
        assert!(Model::new(vec![]).is_err());
    }
}
