pub mod builder;
pub mod compiled;
pub mod model;
pub mod scenarios;
pub mod solver;
pub mod verifier;

pub use builder::{ProblemBuilder, TargetBuilder, UnitBuilder};
pub use compiled::{AssignmentState, CompileError, CompiledModel, TieredScore};
pub use model::{
    BalanceFormula, ConstraintSpec, DampingSpec, GoalKind, GoalSpec, LabelExpr, LabelOp,
    LabelValue, PreferenceSpec, Problem, SolveMode, TargetSpec, TargetTier, UnitExpr, UnitSpec,
};
pub use scenarios::ScenarioKind;
pub use solver::{Budget, ExhaustiveEngine, GreedyEngine, LocalSearchEngine, SolveError, Solver};
pub use verifier::{
    verify_independent, CandidateReport, ConstraintViolation, Explanation, Move, Solution,
    SolveStats, SolveStatus, UnitDecision,
};
