pub(crate) mod dual_field;
pub mod exhaustive;
pub mod greedy;
pub mod local_search;
pub mod pop;

use crate::compiled::{CompileError, CompiledModel};
use crate::model::Problem;
use crate::verifier::Solution;
use std::time::Duration;
use thiserror::Error;

pub use exhaustive::ExhaustiveEngine;
pub use greedy::GreedyEngine;
pub use local_search::LocalSearchEngine;
pub use pop::PopEngine;

/// Resource limits and determinism controls for a solver run.
#[derive(Clone, Debug)]
pub struct Budget {
    pub max_duration: Option<Duration>,
    pub max_evaluations: Option<u64>,
    pub seed: u64,
    /// When `None`, explanations are collected automatically for small problems
    /// (`units <= 256 && targets <= 64`) and skipped at large scale to avoid O(N*M) report overhead.
    pub collect_explanations: Option<bool>,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_duration: Some(Duration::from_secs(5)),
            max_evaluations: None,
            seed: 0,
            collect_explanations: None,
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

    pub fn with_explanations(mut self, enabled: bool) -> Self {
        self.collect_explanations = Some(enabled);
        self
    }

    pub(crate) fn should_explain(&self, model: &CompiledModel) -> bool {
        self.collect_explanations
            .unwrap_or_else(|| model.num_units() <= 256 && model.num_targets() <= 64)
    }
}

#[derive(Debug, Error)]
pub enum SolveError {
    #[error(transparent)]
    Compile(#[from] CompileError),
    #[error("unsupported problem for solver: {0}")]
    Unsupported(String),
    #[error("invalid initial state: {0}")]
    InvalidState(String),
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

/// High-level solver presets combining engine selection and search depth for common workloads.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum SolverPreset {
    /// General-purpose default: `LocalSearchEngine` with LAHC + LNS, switching to `PopEngine`
    /// sharding on large fleets (`units > 20_000 && targets >= 32`; `PopEngine` automatically
    /// delegates back to `LocalSearchEngine` when cross-shard constraints are present).
    #[default]
    BalancedStable,
    /// Low-latency placement: `GreedyEngine` on small/medium fleets, switching to `PopEngine`
    /// sharding on large fleets (`units > 10_000 && targets >= 32`).
    FastPlace,
    /// Deeper packing search: `LocalSearchEngine` with `deep_search = true` (3-way cycle swaps,
    /// 2-for-1 swaps, and extended LAHC/LNS depth for tight packing instances).
    TightPack,
    /// Maintenance and churn-bounded rebalancing: runs `LocalSearchEngine` directly on the full
    /// fleet without `PopEngine` sharding, keeping global `Drain` and `MaxChurn` constraints intact
    /// regardless of fleet size.
    DrainSafely,
}

impl Solver for SolverPreset {
    fn name(&self) -> &'static str {
        match self {
            Self::BalancedStable => "preset:balanced_stable",
            Self::FastPlace => "preset:fast_place",
            Self::TightPack => "preset:tight_pack",
            Self::DrainSafely => "preset:drain_safely",
        }
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        match self {
            Self::BalancedStable => {
                if model.num_units() > 20_000 && model.num_targets() >= 32 {
                    PopEngine::default().solve_compiled(model, budget)
                } else {
                    LocalSearchEngine.solve_compiled(model, budget)
                }
            }
            Self::FastPlace => {
                if model.num_units() > 10_000 && model.num_targets() >= 32 {
                    PopEngine::default().solve_compiled(model, budget)
                } else {
                    GreedyEngine.solve_compiled(model, budget)
                }
            }
            Self::TightPack => LocalSearchEngine.solve_with_depth(model, budget, true),
            Self::DrainSafely => LocalSearchEngine.solve_compiled(model, budget),
        }
    }
}
