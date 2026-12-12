use crate::compiled::{cmp_dense_lex, AssignmentState, CompiledModel, EPSILON};
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution, verify_independent, CandidateReport, Explanation, Solution,
    SolveStats, SolveStatus, UnitDecision,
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
    has_preplaced: bool,
    budget: Budget,
    start: Instant,
    evaluations: u64,
    exhausted: bool,
    best_score: Option<Vec<f64>>,
    best_assignment: Option<Vec<Option<usize>>>,
    /// Dense score of the complete, feasible initial assignment when `damping.min_improvement > 0`.
    hysteresis_init_score: Option<Vec<f64>>,
    /// Best feasible assignment that strictly satisfies `damping.min_improvement` over initial.
    best_hysteresis_score: Option<Vec<f64>>,
    best_hysteresis_assignment: Option<Vec<Option<usize>>>,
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

    fn passes_hysteresis(&self, init_score: &[f64]) -> bool {
        for (&cand, &base) in self.scratch.iter().zip(init_score.iter()) {
            let delta = base - cand;
            if delta.abs() > EPSILON {
                return delta >= self.model.damping_min_improvement - EPSILON;
            }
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
            if self.has_preplaced && state.violation_score(self.model) > EPSILON {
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
            if let Some(ref init_score) = self.hysteresis_init_score
                && self.passes_hysteresis(init_score)
            {
                let is_better_hyst = match &self.best_hysteresis_score {
                    None => true,
                    Some(best) => cmp_dense_lex(&self.scratch, best) == Ordering::Less,
                };
                if is_better_hyst {
                    self.best_hysteresis_score = Some(self.scratch.clone());
                    self.best_hysteresis_assignment = Some(state.unit_to_target.clone());
                }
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
        let has_preplaced = units.len() < model.num_units();
        let explain = budget.should_explain(model);

        // If hysteresis (`damping.min_improvement`) is active and the initial assignment is
        // complete and feasible, compute its exact dense score so DFS tracks the best
        // hysteresis-admissible assignment across all tiers (preventing false Optimal when an
        // inadmissible tier-0 nudge masks a valid tier-1+ improvement).
        let hysteresis_init_score = if model.damping_min_improvement > 0.0
            && model.initial_assignment.iter().all(Option::is_some)
        {
            let initial_map: BTreeMap<String, String> = model
                .initial_assignment
                .iter()
                .enumerate()
                .filter_map(|(u, opt_t)| {
                    opt_t.map(|t| (model.unit_names[u].clone(), model.target_names[t].clone()))
                })
                .collect();
            if verify_independent(&model.problem, &initial_map).is_empty() {
                let mut init_state = AssignmentState::new(model);
                for (u, opt_t) in model.initial_assignment.iter().enumerate() {
                    if let Some(t) = *opt_t {
                        init_state.place(model, u, t);
                    }
                }
                let mut init_dense = vec![0.0; model.num_tiers()];
                init_state.evaluate_dense(model, &mut init_dense);
                Some(init_dense)
            } else {
                None
            }
        } else {
            None
        };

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
            has_preplaced,
            budget,
            start,
            evaluations: 0,
            exhausted: true,
            best_score: None,
            best_assignment: None,
            hysteresis_init_score,
            best_hysteresis_score: None,
            best_hysteresis_assignment: None,
            scratch: vec![0.0; model.num_tiers()],
        };

        ctx.dfs(0, &mut state);

        let chosen_assignment = if ctx.hysteresis_init_score.is_some() {
            ctx.best_hysteresis_assignment.or(ctx.best_assignment)
        } else {
            ctx.best_assignment
        };
        let proved_infeasible = ctx.exhausted && chosen_assignment.is_none();
        let final_vec = chosen_assignment.unwrap_or(state.unit_to_target);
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

        let mut sol = verify_and_build_solution(
            model,
            assignments,
            ctx.exhausted,
            Explanation {
                decisions,
                damping_note: None,
            },
            stats,
        );
        if proved_infeasible {
            sol.status = SolveStatus::Infeasible;
        }
        Ok(sol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ConstraintSpec, DampingSpec, GoalKind, GoalSpec, Problem, SolveMode,
    };

    fn cpu_cap() -> ConstraintSpec {
        ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: Some(1.0),
            max_absolute: None,
            scope: None,
            transient: false,
        }
    }

    #[test]
    fn exhaustive_returns_infeasible_not_partial_when_pinned_unit_blocks_movable() {
        let problem = Problem::builder()
            .mode(SolveMode::PlacePending)
            .target("t0")
            .capacity([("cpu", 4.0)])
            .done()
            .unit("pinned_u")
            .demand([("cpu", 4.0)])
            .assigned("t0")
            .pinned(true)
            .done()
            .unit("new_u")
            .demand([("cpu", 1.0)])
            .done()
            .constraint(cpu_cap())
            .build();

        let sol = ExhaustiveEngine
            .solve(&problem, Budget::millis(200))
            .expect("solve");
        assert_eq!(
            sol.status,
            SolveStatus::Infeasible,
            "proved-infeasible problem with pinned units must return Infeasible, got {:?}",
            sol.status
        );
    }

    #[test]
    fn exhaustive_multi_tier_hysteresis_finds_admissible_tier1_improvement() {
        // Initial on t0: tier 0 (FixedCost) = 10.0, tier 1 (-Affinity) = 0.0.
        // Moving to t1: tier 0 = 9.9 (improves by 0.1 < min_improvement 5.0 -> rejected by hysteresis).
        // Moving to t2: tier 0 = 10.0 (tied!), tier 1 = -100.0 (improves by 100.0 >= 5.0 -> accepted!).
        let problem = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("cpu", 10.0)])
            .fixed_cost(10.0)
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .fixed_cost(9.9)
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .fixed_cost(10.0)
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .assigned("t0")
            .prefer_target("t2", 100.0)
            .done()
            .constraint(cpu_cap())
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            })
            .goal(GoalSpec {
                priority: 1,
                weight: 1.0,
                kind: GoalKind::Affinity,
            })
            .damping(DampingSpec::new().min_improvement(5.0))
            .build();

        let sol = ExhaustiveEngine
            .solve(&problem, Budget::millis(200))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Optimal);
        assert_eq!(
            sol.assignments.get("u0").map(String::as_str),
            Some("t2"),
            "ExhaustiveEngine must select hysteresis-admissible t2 instead of reverting t1 to t0"
        );
        assert!(sol.explanation.damping_note.is_none());
    }
}
