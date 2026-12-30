//! Running a network: on Windows with the graphics card if that works, else with the processor.

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use anyhow::{Context, Result};
use ort::ep::CPU;
use ort::logging::LogLevel;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::TensorRef;

use crate::runtime;

/// Can be shared by threads, which then take turns.
pub struct Network {
    model: PathBuf,
    loaded: Mutex<Loaded>,
}

struct Loaded {
    session: Session,
    /// Whether the graphics card runs it.
    on_card: bool,
    /// The same network made for input of one shape only, by shape. None if that didn't work.
    fixed: Vec<([usize; 4], Option<Session>)>,
}

impl Loaded {
    /// For the processor, with the options that RapidOCR uses.
    fn on_processor(model: &Path) -> Result<Loaded> {
        let environment = runtime()?;
        let load = || -> ort::Result<Session> {
            Session::builder(environment)?
                .with_log_level(LogLevel::Fatal)?
                .with_optimization_level(GraphOptimizationLevel::All)?
                .with_execution_providers([CPU::default().with_arena_allocator(false).build()])?
                .commit_from_file(model)
        };
        let session = load().with_context(|| format!("can't load {}", model.display()))?;
        Ok(Loaded {
            session,
            on_card: false,
            fixed: Vec::new(),
        })
    }

    /// The session made for just this shape, if the graphics card is used and that works.
    #[cfg(windows)]
    fn fixed(&mut self, model: &Path, shape: [usize; 4]) -> Option<&mut Session> {
        if !self.on_card {
            return None;
        }
        let known = self.fixed.iter().position(|(of, _)| *of == shape);
        let place = known.unwrap_or_else(|| {
            let sizes = card::sizes(&self.session, shape);
            let made = sizes.and_then(|sizes| card::load(model, &sizes).ok());
            self.fixed.push((shape, made));
            self.fixed.len() - 1
        });
        self.fixed[place].1.as_mut()
    }
}

impl Network {
    pub fn on_processor(model: &Path) -> Result<Network> {
        Ok(Network::with(model, Loaded::on_processor(model)?))
    }

    /// For the graphics card if there is a suitable one, else for the processor. Only worth it for
    /// large networks: handing over the data takes time too.
    pub fn new(model: &Path) -> Result<Network> {
        #[cfg(windows)]
        if card::wanted() {
            match card::load(model, &[]) {
                Ok(session) => {
                    let loaded = Loaded {
                        session,
                        on_card: true,
                        fixed: Vec::new(),
                    };
                    return Ok(Network::with(model, loaded));
                }
                // What is wrong with the file itself is reported below.
                Err(_) if !model.exists() => {}
                Err(e) => card::given_up(&e),
            }
        }
        Network::on_processor(model)
    }

    fn with(model: &Path, loaded: Loaded) -> Network {
        Network {
            model: model.into(),
            loaded: Mutex::new(loaded),
        }
    }

    /// A thread that failed leaves nothing half done here.
    fn loaded(&self) -> MutexGuard<'_, Loaded> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn on_card(&self) -> bool {
        self.loaded().on_card
    }

    /// Something that the file with the network says about it.
    pub fn note(&self, name: &str) -> Result<Option<String>> {
        Ok(self.loaded().session.metadata()?.custom(name))
    }

    /// Give the network its input, and `take` what is needed from the shape and values of its first output.
    pub fn run<T>(
        &self,
        shape: [usize; 4],
        input: &[f32],
        take: impl Fn(&[i64], &[f32]) -> Result<T>,
    ) -> Result<T> {
        let mut loaded = self.loaded();
        match once(&mut loaded.session, shape, input, &take) {
            // Its memory may be full, for one, as other programs use it too.
            #[cfg(windows)]
            Err(e) if loaded.on_card => {
                card::given_up(&e);
                *loaded = Loaded::on_processor(&self.model)?;
                once(&mut loaded.session, shape, input, &take)?
            }
            done => done?,
        }
    }

    /// The same for a shape that comes up again and again. The graphics card is up to three times as
    /// fast if it knows the shape beforehand, but getting ready for one takes it a third of a second
    /// and some 300 MB, so there should be few of them.
    pub fn run_often<T>(
        &self,
        shape: [usize; 4],
        input: &[f32],
        take: impl Fn(&[i64], &[f32]) -> Result<T>,
    ) -> Result<T> {
        #[cfg(windows)]
        {
            let mut loaded = self.loaded();
            let done = loaded
                .fixed(&self.model, shape)
                .map(|session| once(session, shape, input, &take));
            match done {
                Some(Ok(done)) => return done,
                // Its memory is given back, which may be all that the usual one needs.
                Some(Err(_)) => loaded
                    .fixed
                    .iter_mut()
                    .filter(|(of, _)| *of == shape)
                    .for_each(|(_, session)| *session = None),
                None => {}
            }
        }
        self.run(shape, input, take)
    }
}

/// The outer error is the network's, the inner one from `take`.
fn once<T>(
    session: &mut Session,
    shape: [usize; 4],
    input: &[f32],
    take: &impl Fn(&[i64], &[f32]) -> Result<T>,
) -> ort::Result<Result<T>> {
    let input = TensorRef::from_array_view((shape, input))?;
    let output = session.run(ort::inputs![input])?;
    let (shape, values) = output[0].try_extract_tensor::<f32>()?;
    Ok(take(shape, values))
}

/// The graphics card, by way of DirectML, which is part of Windows and works with any make.
#[cfg(windows)]
mod card {
    use std::path::Path;
    use std::sync::Once;

    use bookspotter_core::log;
    use ort::ep::{DirectML, directml::PerformancePreference};
    use ort::logging::LogLevel;
    use ort::session::{Session, builder::GraphOptimizationLevel};
    use ort::value::ValueType;

    use crate::runtime;

    /// BOOKSPOTTER_DEVICE=cpu leaves the card alone.
    pub fn wanted() -> bool {
        !std::env::var("BOOKSPOTTER_DEVICE").is_ok_and(|d| d.eq_ignore_ascii_case("cpu"))
    }

    /// What the network calls the sides of its input that may vary, and how long they are in `shape`.
    /// None if it has one name for sides of different lengths, so that they can't be told apart.
    pub fn sizes(session: &Session, shape: [usize; 4]) -> Option<Vec<(String, i64)>> {
        let ValueType::Tensor {
            dimension_symbols, ..
        } = session.inputs().first()?.dtype()
        else {
            return None;
        };
        let mut sizes: Vec<(String, i64)> = Vec::new();
        for (name, size) in dimension_symbols.iter().zip(shape.map(|size| size as i64)) {
            match sizes.iter().find(|(known, _)| known == name.as_str()) {
                _ if name.is_empty() => {}
                Some((_, known)) if *known != size => return None,
                Some(_) => {}
                None => sizes.push((name.to_string(), size)),
            }
        }
        Some(sizes)
    }

    /// `sizes` are those of the input, by name, if they are always the same.
    pub fn load(model: &Path, sizes: &[(String, i64)]) -> anyhow::Result<Session> {
        let card =
            DirectML::default().with_performance_preference(PerformancePreference::HighPerformance);
        let load = || -> ort::Result<Session> {
            let mut builder =
                Session::builder(runtime().map_err(|e| ort::Error::new(e.to_string()))?)?
                    .with_log_level(LogLevel::Fatal)?
                    .with_optimization_level(GraphOptimizationLevel::All)?
                    // DirectML allows neither of these
                    .with_memory_pattern(false)?
                    .with_parallel_execution(false)?
                    .with_execution_providers([card.build().error_on_failure()])?;
            for (name, size) in sizes {
                builder = builder.with_dimension_override(name, *size)?;
            }
            builder.commit_from_file(model)
        };
        Ok(load()?)
    }

    /// Say so, but only once: it is likely to be the same for every network.
    pub fn given_up(why: &impl std::fmt::Display) {
        static SAID: Once = Once::new();
        SAID.call_once(|| {
            log(format!(
                "Not using the graphics card, so this will take longer: {why}"
            ));
        });
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn processor_takes_over_when_the_card_fails() {
        let home = std::env::home_dir().unwrap_or_default();
        let model = home.join(".cache/bookspotter/ocr-models").join(crate::TURN);
        if !model.exists() {
            eprintln!("skipped: no {}", model.display());
            return;
        }
        let network = Network::new(&model).unwrap();
        if !network.on_card() {
            eprintln!("skipped: no graphics card in use");
            return;
        }
        let count = |shape: &[i64], _: &[f32]| Ok(shape[0]);
        let good = ([2, 3, 48, 192], vec![0.0; 2 * 3 * 48 * 192]);
        assert_eq!(network.run(good.0, &good.1, count).unwrap(), 2);
        assert_eq!(network.run_often(good.0, &good.1, count).unwrap(), 2);
        assert!(network.on_card());
        // The network has no use for five colours, which stands in for a card that fails.
        assert!(
            network
                .run([1, 5, 48, 192], &[0.0; 5 * 48 * 192], count)
                .is_err()
        );
        assert!(!network.on_card());
        assert_eq!(network.run_often(good.0, &good.1, count).unwrap(), 2);
    }

    #[test]
    fn a_fixed_shape_gives_the_same_answer() {
        let home = std::env::home_dir().unwrap_or_default();
        let folder = home.join(".cache/bookspotter/ocr-models");
        let model = folder.join(crate::Networks::Medium.recognise());
        if !model.exists() {
            eprintln!("skipped: no {}", model.display());
            return;
        }
        let network = Network::new(&model).unwrap();
        if !network.on_card() {
            eprintln!("skipped: no graphics card in use");
            return;
        }
        let shape = [2, 3, 48, 320];
        let input: Vec<f32> = (0..shape.iter().product())
            .map(|i| (i % 17) as f32 / 17.0)
            .collect();
        let all = |_: &[i64], values: &[f32]| Ok(values.to_vec());
        let usual = network.run(shape, &input, all).unwrap();
        let fixed = network.run_often(shape, &input, all).unwrap();
        assert!(network.loaded().fixed[0].1.is_some() && network.on_card());
        assert_eq!(usual.len(), fixed.len());
        let apart = usual.iter().zip(&fixed).map(|(a, b)| (a - b).abs());
        assert!(apart.fold(0.0, f32::max) < 1e-3);
    }

    #[test]
    fn the_card_goes_on_when_only_a_fixed_shape_fails() {
        let home = std::env::home_dir().unwrap_or_default();
        let model = home.join(".cache/bookspotter/ocr-models").join(crate::TURN);
        if !model.exists() {
            eprintln!("skipped: no {}", model.display());
            return;
        }
        let network = Network::new(&model).unwrap();
        if !network.on_card() {
            eprintln!("skipped: no graphics card in use");
            return;
        }
        // One made for another shape stands in for one that fails.
        let other = card::sizes(&network.loaded().session, [7; 4]).unwrap();
        let wrong = card::load(&model, &other).unwrap();
        let shape = [2, 3, 48, 192];
        network.loaded().fixed.push((shape, Some(wrong)));
        let input = vec![0.0; shape.iter().product()];
        let count = |shape: &[i64], _: &[f32]| Ok(shape[0]);
        assert_eq!(network.run_often(shape, &input, count).unwrap(), 2);
        assert!(network.loaded().fixed[0].1.is_none()); // it was tried, and given up
        assert!(network.on_card());
    }
}
