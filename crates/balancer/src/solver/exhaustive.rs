use crate::compiled::{cmp_dense_lex_with_err, AssignmentState, CompiledModel};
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
    non_finite_seen: bool,
    best_score: Option<Vec<f64>>,
    best_err: Vec<f64>,
    best_assignment: Option<Vec<Option<usize>>>,
    scratch: Vec<f64>,
    scratch_err: Vec<f64>,
    /// Pre-allocated per-depth snapshots of `state.separable_scores` (`units.len() * num_tiers`)
    /// so backtracking never accumulates floating-point drift across branches.
    sep_stack: Vec<f64>,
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
            state.evaluate_dense_err_bound(self.model, &mut self.scratch_err);
            let is_finite = self.scratch.iter().all(|v| v.is_finite());
            if !is_finite {
                self.non_finite_seen = true;
            }
            match &mut self.best_score {
                None => {
                    self.best_score = Some(self.scratch.clone());
                    self.best_err.copy_from_slice(&self.scratch_err);
                    self.best_assignment = Some(state.unit_to_target.clone());
                }
                Some(best) => {
                    if cmp_dense_lex_with_err(&self.scratch, &self.scratch_err, best, &self.best_err)
                        == Ordering::Less
                    {
                        // Always store the exact realized score of `best_assignment` (never a
                        // synthetic elementwise minimum across leaves).
                        best.copy_from_slice(&self.scratch);
                        self.best_err.copy_from_slice(&self.scratch_err);
                        self.best_assignment = Some(state.unit_to_target.clone());
                    }
                }
            }
            return;
        }

        let u = self.units[depth];
        let nt = self.model.num_tiers();
        let snap_start = depth * nt;
        let snap_end = snap_start + nt;
        self.sep_stack[snap_start..snap_end].copy_from_slice(&state.separable_scores);
        for &t in self.model.eligible_targets_for(u) {
            if self.budget_exceeded() {
                self.exhausted = false;
                return;
            }
            self.evaluations += 1;
            if !state.fast_can_place_defer_depend(self.model, u, t) {
                continue;
            }
            state.place(self.model, u, t);
            self.dfs(depth + 1, state);
            state.unplace(self.model, u);
            state
                .separable_scores
                .copy_from_slice(&self.sep_stack[snap_start..snap_end]);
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

        let num_tiers = model.num_tiers();
        let mut ctx = SearchCtx {
            model,
            units: units.clone(),
            budget,
            start,
            evaluations: 0,
            exhausted: true,
            non_finite_seen: false,
            best_score: None,
            best_err: vec![0.0; num_tiers],
            best_assignment: None,
            scratch: vec![0.0; num_tiers],
            scratch_err: vec![0.0; num_tiers],
            sep_stack: vec![0.0; units.len() * num_tiers],
        };

        ctx.dfs(0, &mut state);

        // When `ctx.exhausted` is true:
        // - If `best_assignment` is `Some` and all evaluated scores were finite,
        //   optimality is mathematically proved (`Optimal`).
        // - If `best_assignment` is `None`, infeasibility is mathematically proved (`Infeasible`),
        //   even if pinned/fixed units remain in `state.unit_to_target`.
        // When `ctx.exhausted` is false (budget expired): `proved_optimal = false` so `best == None`
        // honestly reports `Partial` (never false `Infeasible`).
        let proved_optimal = if ctx.best_assignment.is_some() {
            ctx.exhausted && !ctx.non_finite_seen
        } else {
            ctx.exhausted
        };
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
                    let mut reasons = final_state.check_place(model, u, t);
                    if let Some(from_t) = chosen_idx
                        && !final_state.can_leave_scope(model, u, from_t, t)
                    {
                        reasons.push(format!(
                            "depend violated: moving '{}' off '{}' leaves a dependent group without its required provider",
                            model.unit_names[u], model.target_names[from_t]
                        ));
                    }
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
            proved_optimal,
            Explanation {
                decisions,
                damping_note: None,
            },
            stats,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{BalanceFormula, ConstraintSpec, GoalKind, GoalSpec, Problem};
    use crate::verifier::SolveStatus;

    #[test]
    fn zero_floor_cancellation_noise_is_tie_while_small_scale_squares_distinguished() {
        // Tier 0 Affinity: u0+u1+u2 colocated on t0 give (-0.1) + (-0.2) + 0.3 = -5.55e-17
        // (IEEE 754 cancellation noise), while colocated on t1 they give exact 0.0.
        // Tier 1 FixedCost strictly prefers t1 (cost 1) over t0 (cost 10).
        // Without tier_floor, -5.55e-17 < 0.0 would wrongly pick t0.
        let mut p_cancel = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .group("g", "all")
            .prefer_target("t0", 0.1)
            .done()
            .unit("u1")
            .demand([("cpu", 1.0)])
            .group("g", "all")
            .prefer_target("t0", 0.2)
            .done()
            .unit("u2")
            .demand([("cpu", 1.0)])
            .group("g", "all")
            .prefer_target("t0", -0.3)
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Colocate {
                group: Some("g".to_string()),
                where_unit: Vec::new(),
                scope: None,
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            })
            .goal(GoalSpec::affinity().priority(0))
            .goal(GoalSpec {
                priority: 1,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            })
            .build();
        p_cancel.targets.get_mut("t0").unwrap().fixed_cost = 10.0;
        p_cancel.targets.get_mut("t1").unwrap().fixed_cost = 1.0;

        let sol = ExhaustiveEngine.solve(&p_cancel, Budget::default()).unwrap();
        assert_eq!(sol.status, SolveStatus::Optimal);
        assert_eq!(sol.assignments["u0"], "t1");
        assert_eq!(sol.assignments["u1"], "t1");
        assert_eq!(sol.assignments["u2"], "t1");

        // Small-scale Balance::Squares with cap = 100_000: 2e-10 (split) < 4e-10 (stacked).
        let p_small = Problem::builder()
            .target("t0")
            .capacity([("cpu", 100_000.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 100_000.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .assigned("t0")
            .pinned(true)
            .done()
            .unit("u1")
            .demand([("cpu", 1.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
            .build();
        let sol_small = ExhaustiveEngine.solve(&p_small, Budget::default()).unwrap();
        assert_eq!(sol_small.status, SolveStatus::Optimal);
        assert_eq!(sol_small.assignments["u1"], "t1");
    }

    #[test]
    fn no_phantom_hybrid_anchor_and_strict_eval_budget() {
        // Leaf t0: [1.0, 10.0]; Leaf t1: [1.0 + 5e-13, 1.0] (tied on tier 0, wins on tier 1);
        // Leaf t2: [1.0 - 8e-13, 5.0] (strictly better on tier 0 than t1 by 1.3e-12 > 1e-12).
        // A phantom hybrid anchor `[min(1.0, 1.0+5e-13), 1.0] = [1.0, 1.0]` would wrongly reject t2!
        let mut p_hybrid = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .prefer_target("t0", -1.0)
            .prefer_target("t1", -(1.0 + 5e-13))
            .prefer_target("t2", -(1.0 - 8e-13))
            .done()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::affinity().priority(0))
            .goal(GoalSpec {
                priority: 1,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            })
            .build();
        p_hybrid.targets.get_mut("t0").unwrap().fixed_cost = 10.0;
        p_hybrid.targets.get_mut("t1").unwrap().fixed_cost = 1.0;
        p_hybrid.targets.get_mut("t2").unwrap().fixed_cost = 5.0;

        let sol_h = ExhaustiveEngine.solve(&p_hybrid, Budget::default()).unwrap();
        assert_eq!(sol_h.status, SolveStatus::Optimal);
        assert_eq!(sol_h.assignments["u0"], "t2");

        // max_evaluations = Some(1) must stop immediately inside the target loop even when all
        // tried targets fail `fast_can_place_defer_depend`, and must report Partial (not Infeasible).
        let p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 1.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 5.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let sol = ExhaustiveEngine
            .solve(
                &p,
                Budget {
                    max_evaluations: Some(1),
                    ..Budget::default()
                },
            )
            .unwrap();
        assert_eq!(sol.stats.evaluations, 1);
        assert_eq!(sol.status, SolveStatus::Partial);
    }

    #[test]
    fn exact_large_affinity_and_dominated_option_never_erase_true_optimum() {
        use crate::solver::GreedyEngine;
        use crate::verifier::verify_independent;

        // Case 1: Both 1e13 and 1e13 + 1.0 are exact in binary64; Greedy and Exhaustive must
        // both pick "b" and certify Optimal with exact score -10_000_000_000_001.0.
        let p_large = Problem::builder()
            .target("a")
            .done()
            .target("b")
            .done()
            .unit("j")
            .prefer_target("a", 10_000_000_000_000.0)
            .prefer_target("b", 10_000_000_000_001.0)
            .done()
            .goal(GoalSpec::affinity())
            .build();
        for engine in [&GreedyEngine as &dyn Solver, &ExhaustiveEngine] {
            let sol = engine.solve(&p_large, Budget::default()).unwrap();
            assert_eq!(sol.status, SolveStatus::Optimal, "engine={}", engine.name());
            assert_eq!(sol.assignments["j"], "b", "engine={}", engine.name());
            assert_eq!(sol.objective.tiers[&0], -10_000_000_000_001.0);
            assert!(verify_independent(&p_large, &sol.assignments).is_empty());
        }

        // Case 2: Adding a dominated target "c" with -1e13 preference must never inflate the
        // tolerance when comparing "a" (0.0) vs "b" (1.0).
        for add_c in [false, true] {
            let mut b = Problem::builder().target("a").done().target("b").done();
            if add_c {
                b = b.target("c").done();
            }
            let mut u = b.unit("j").prefer_target("b", 1.0);
            if add_c {
                u = u.prefer_target("c", -10_000_000_000_000.0);
            }
            let p_dom = u.done().goal(GoalSpec::affinity()).build();
            for engine in [&GreedyEngine as &dyn Solver, &ExhaustiveEngine] {
                let sol = engine.solve(&p_dom, Budget::default()).unwrap();
                assert_eq!(
                    sol.status,
                    SolveStatus::Optimal,
                    "add_c={add_c}, engine={}",
                    engine.name()
                );
                assert_eq!(
                    sol.assignments["j"],
                    "b",
                    "add_c={add_c}, engine={}",
                    engine.name()
                );
                assert_eq!(sol.objective.tiers[&0], -1.0);
                assert!(verify_independent(&p_dom, &sol.assignments).is_empty());
            }
        }
    }

    #[test]
    fn non_finite_accumulated_preference_rejected_and_runtime_overflow_never_optimal() {
        use crate::compiled::CompileError;

        // Negative test 1: Two finite f64::MAX preferences on the same target overflow to +inf
        // and must be rejected at compile time with InvalidPreference.
        let p_overflow = Problem::builder()
            .target("a")
            .done()
            .target("b")
            .done()
            .unit("j")
            .prefer_target("a", f64::MAX)
            .prefer_target("a", f64::MAX)
            .done()
            .goal(GoalSpec::affinity())
            .build();
        assert!(matches!(
            ExhaustiveEngine.solve(&p_overflow, Budget::default()),
            Err(SolveError::Compile(CompileError::InvalidPreference { .. }))
        ));

        // Negative test 2: Multi-unit overflow (each individual unit's preference is finite,
        // but their combined sum overflows to -inf) must never be certified SolveStatus::Optimal.
        let p_multi_overflow = Problem::builder()
            .target("a")
            .done()
            .target("b")
            .done()
            .unit("u0")
            .prefer_target("a", f64::MAX * 0.75)
            .done()
            .unit("u1")
            .prefer_target("a", f64::MAX * 0.75)
            .done()
            .goal(GoalSpec::affinity())
            .build();
        let sol = ExhaustiveEngine
            .solve(&p_multi_overflow, Budget::default())
            .unwrap();
        assert_ne!(
            sol.status,
            SolveStatus::Optimal,
            "non-finite aggregate objective must never be certified Optimal"
        );
    }
}
