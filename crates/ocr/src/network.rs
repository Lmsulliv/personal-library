//! Running a network: on Windows with the graphics card if that works, else with the processor.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use ort::ep::CPU;
use ort::logging::LogLevel;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::TensorRef;

use crate::runtime;

pub struct Network {
    model: PathBuf,
    session: Session,
    /// Whether the graphics card runs it.
    on_card: bool,
}

impl Network {
    /// For the processor, with the options that RapidOCR uses.
    pub fn on_processor(model: &Path) -> Result<Network> {
        let environment = runtime()?;
        let load = || -> ort::Result<Session> {
            Session::builder(environment)?
                .with_log_level(LogLevel::Fatal)?
                .with_optimization_level(GraphOptimizationLevel::All)?
                .with_execution_providers([CPU::default().with_arena_allocator(false).build()])?
                .commit_from_file(model)
        };
        let session = load().with_context(|| format!("can't load {}", model.display()))?;
        Ok(Network {
            model: model.into(),
            session,
            on_card: false,
        })
    }

    /// For the graphics card if there is a suitable one, else for the processor. Only worth it for
    /// large networks: handing over the data takes time too.
    pub fn new(model: &Path) -> Result<Network> {
        #[cfg(windows)]
        if card::wanted() {
            match card::load(model) {
                Ok(session) => {
                    return Ok(Network {
                        model: model.into(),
                        session,
                        on_card: true,
                    });
                }
                // What is wrong with the file itself is reported below.
                Err(_) if !model.exists() => {}
                Err(e) => card::given_up(&e),
            }
        }
        Network::on_processor(model)
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    /// Give the network its input, and `take` what is needed from the shape and values of its first output.
    pub fn run<T>(
        &mut self,
        shape: [usize; 4],
        input: &[f32],
        take: impl Fn(&[i64], &[f32]) -> Result<T>,
    ) -> Result<T> {
        match self.once(shape, input, &take) {
            // Its memory may be full, for one, as other programs use it too.
            #[cfg(windows)]
            Err(e) if self.on_card => {
                card::given_up(&e);
                *self = Network::on_processor(&self.model)?;
                self.once(shape, input, &take)?
            }
            done => done?,
        }
    }

    /// The outer error is the network's, the inner one from `take`.
    fn once<T>(
        &mut self,
        shape: [usize; 4],
        input: &[f32],
        take: &impl Fn(&[i64], &[f32]) -> Result<T>,
    ) -> ort::Result<Result<T>> {
        let input = TensorRef::from_array_view((shape, input))?;
        let output = self.session.run(ort::inputs![input])?;
        let (shape, values) = output[0].try_extract_tensor::<f32>()?;
        Ok(take(shape, values))
    }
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

    use crate::runtime;

    /// BOOKSPOTTER_DEVICE=cpu leaves the card alone.
    pub fn wanted() -> bool {
        !std::env::var("BOOKSPOTTER_DEVICE").is_ok_and(|d| d.eq_ignore_ascii_case("cpu"))
    }

    pub fn load(model: &Path) -> anyhow::Result<Session> {
        let card =
            DirectML::default().with_performance_preference(PerformancePreference::HighPerformance);
        let load = || -> ort::Result<Session> {
            Session::builder(runtime().map_err(|e| ort::Error::new(e.to_string()))?)?
                .with_log_level(LogLevel::Fatal)?
                .with_optimization_level(GraphOptimizationLevel::All)?
                // DirectML allows neither of these
                .with_memory_pattern(false)?
                .with_parallel_execution(false)?
                .with_execution_providers([card.build().error_on_failure()])?
                .commit_from_file(model)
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
        let mut network = Network::new(&model).unwrap();
        if !network.on_card {
            eprintln!("skipped: no graphics card in use");
            return;
        }
        let count = |shape: &[i64], _: &[f32]| Ok(shape[0]);
        let good = ([2, 3, 48, 192], vec![0.0; 2 * 3 * 48 * 192]);
        assert_eq!(network.run(good.0, &good.1, count).unwrap(), 2);
        assert!(network.on_card);
        // The network has no use for five colours, which stands in for a card that fails.
        assert!(
            network
                .run([1, 5, 48, 192], &[0.0; 5 * 48 * 192], count)
                .is_err()
        );
        assert!(!network.on_card);
        assert_eq!(network.run(good.0, &good.1, count).unwrap(), 2);
    }
}
