use crate::compiled::{cmp_dense_lex, AssignmentState, CompiledModel};
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution, CandidateReport, Explanation, Solution, SolveStats, UnitDecision,
};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

/// Exact depth-first enumeration solver for small atomic problems (and CI oracle for testing
/// heuristic engines).
#[derive(Clone, Debug, Default)]
pub struct ExhaustiveEngine;

struct SearchCtx<'a> {
    model: &'a CompiledModel,
    units: Vec<usize>,
    budget: Budget,
    start: Instant,
    evaluations: u64,
    exhausted: bool,
    best_score: Option<Vec<f64>>,
    best_assignment: Option<Vec<Option<usize>>>,
    scratch: Vec<f64>,
}

impl<'a> SearchCtx<'a> {
    fn budget_exceeded(&self) -> bool {
        if let Some(max_evals) = self.budget.max_evaluations
            && self.evaluations >= max_evals
        {
            return true;
        }
        if let Some(max_dur) = self.budget.max_duration
            && self.start.elapsed() >= max_dur
        {
            return true;
        }
        false
    }

    fn dfs(&mut self, depth: usize, state: &mut AssignmentState) {
        if self.budget_exceeded() {
            self.exhausted = false;
            return;
        }

        if depth == self.units.len() {
            if !state.depend_all_ok(self.model) {
                return;
            }
            self.evaluations += 1;
            state.evaluate_dense(self.model, &mut self.scratch);
            let is_better = match &self.best_score {
                None => true,
                Some(best) => cmp_dense_lex(&self.scratch, best) == Ordering::Less,
            };
            if is_better {
                self.best_score = Some(self.scratch.clone());
                self.best_assignment = Some(state.unit_to_target.clone());
            }
            return;
        }

        let u = self.units[depth];
        for &t in self.model.eligible_targets_for(u) {
            self.evaluations += 1;
            if !state.fast_can_place_defer_depend(self.model, u, t) {
                continue;
            }
            state.place(self.model, u, t);
            self.dfs(depth + 1, state);
            state.unplace(self.model, u);
            if !self.exhausted {
                return;
            }
        }
    }
}

impl Solver for ExhaustiveEngine {
    fn name(&self) -> &'static str {
        "exhaustive"
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        if model.has_splittable_units {
            return Err(SolveError::Unsupported(
                "ExhaustiveEngine only enumerates atomic assignments and does not support splittable units".to_string(),
            ));
        }
        let start = Instant::now();
        let mut state = model.initial_state_for_solving();
        let mut units = model.units_to_place();
        let explain = budget.should_explain(model);

        units.sort_by(|&a, &b| {
            model.unit_priority[b]
                .cmp(&model.unit_priority[a])
                .then_with(|| {
                    model
                        .eligible_targets_for(a)
                        .len()
                        .cmp(&model.eligible_targets_for(b).len())
                })
                .then_with(|| model.unit_names[a].cmp(&model.unit_names[b]))
        });

        let mut ctx = SearchCtx {
            model,
            units: units.clone(),
            budget,
            start,
            evaluations: 0,
            exhausted: true,
            best_score: None,
            best_assignment: None,
            scratch: vec![0.0; model.num_tiers()],
        };

        ctx.dfs(0, &mut state);

        let final_vec = ctx.best_assignment.unwrap_or(state.unit_to_target);
        let mut assignments = BTreeMap::new();
        for (u, assigned) in final_vec.iter().enumerate() {
            if let Some(t) = *assigned {
                assignments.insert(model.unit_names[u].clone(), model.target_names[t].clone());
            }
        }

        let mut decisions = Vec::new();
        if explain {
            let mut final_state = AssignmentState::new(model);
            for (u, assigned) in final_vec.iter().enumerate() {
                if let Some(t) = *assigned {
                    final_state.place(model, u, t);
                }
            }

            decisions.reserve(units.len());
            for u in units {
                let chosen_idx = final_state.unplace(model, u);
                let mut candidates = Vec::with_capacity(model.num_targets());
                for t in 0..model.num_targets() {
                    let reasons = final_state.check_place(model, u, t);
                    if !reasons.is_empty() {
                        candidates.push(CandidateReport {
                            target: model.target_names[t].clone(),
                            feasible: false,
                            score: None,
                            rejection_reasons: reasons,
                        });
                    } else {
                        final_state.place(model, u, t);
                        let score = final_state.evaluate_score(model);
                        final_state.unplace(model, u);
                        candidates.push(CandidateReport {
                            target: model.target_names[t].clone(),
                            feasible: true,
                            score: Some(score),
                            rejection_reasons: Vec::new(),
                        });
                    }
                }
                if let Some(t) = chosen_idx {
                    final_state.place(model, u, t);
                }
                candidates.sort_by(|a, b| match (&a.score, &b.score) {
                    (Some(sa), Some(sb)) => sa.cmp_lex_total(sb).then_with(|| a.target.cmp(&b.target)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => a.target.cmp(&b.target),
                });
                decisions.push(UnitDecision {
                    unit: model.unit_names[u].clone(),
                    chosen: chosen_idx.map(|t| model.target_names[t].clone()),
                    candidates,
                });
            }
        }

        let stats = SolveStats {
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations: ctx.evaluations,
        };

        Ok(verify_and_build_solution(
            model,
            assignments,
            ctx.exhausted,
            Explanation {
                decisions,
                damping_note: None,
            },
            stats,
        ))
    }
}
