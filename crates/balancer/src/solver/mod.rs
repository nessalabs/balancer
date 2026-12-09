pub mod exhaustive;
pub mod greedy;

use crate::compiled::{CompileError, CompiledModel};
use crate::model::Problem;
use crate::verifier::Solution;
use std::time::Duration;
use thiserror::Error;

pub use exhaustive::ExhaustiveEngine;
pub use greedy::GreedyEngine;

/// Resource limits and determinism controls for a solver run.
#[derive(Clone, Debug)]
pub struct Budget {
    pub max_duration: Option<Duration>,
    pub max_evaluations: Option<u64>,
    pub seed: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_duration: Some(Duration::from_secs(5)),
            max_evaluations: None,
            seed: 0,
        }
    }
}

impl Budget {
    pub fn millis(ms: u64) -> Self {
        Self {
            max_duration: Some(Duration::from_millis(ms)),
            ..Self::default()
        }
    }
}

#[derive(Debug, Error)]
pub enum SolveError {
    #[error(transparent)]
    Compile(#[from] CompileError),
}

/// Pluggable solver engine interface. Every engine operates on the same [`CompiledModel`]
/// and returns an independently verified [`Solution`].
pub trait Solver: Send + Sync {
    fn name(&self) -> &'static str;

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError>;

    fn solve(&self, problem: &Problem, budget: Budget) -> Result<Solution, SolveError> {
        let model = CompiledModel::compile(problem.clone())?;
        self.solve_compiled(&model, budget)
    }
}
