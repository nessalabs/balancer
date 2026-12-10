use crate::compiled::{cmp_dense_lex, AssignmentState, CompiledModel};
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution_with_splits, CandidateReport, Explanation, Solution, SolveStats,
    SplitPart, UnitDecision,
};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

/// Fast greedy placement engine with Priority-first + Minimum Remaining Values (MRV) ordering
/// and zero-allocation $O(D)$ incremental scoring.
///
/// Places highest-priority units first (so high-priority projects claim scarce pools like `macos`
/// under overload), breaking ties by fewest eligible targets (MRV) and highest demand.
#[derive(Clone, Debug, Default)]
pub struct GreedyEngine;

impl GreedyEngine {
    /// Runs the core greedy placement pass directly on an [`AssignmentState`] and returns
    /// `(evaluations, decisions)` so other engines (like [`crate::LocalSearchEngine`]) can reuse it
    /// as a fast feasible seed.
    pub(crate) fn seed_state(
        model: &CompiledModel,
        state: &mut AssignmentState,
        mut units: Vec<usize>,
        explain: bool,
    ) -> (u64, Vec<UnitDecision>) {
        // Priority descending -> MRV (fewest eligible targets) ascending -> total demand descending -> name.
        units.sort_by(|&a, &b| {
            model.unit_priority[b]
                .cmp(&model.unit_priority[a])
                .then_with(|| {
                    model
                        .eligible_targets_for(a)
                        .len()
                        .cmp(&model.eligible_targets_for(b).len())
                })
                .then_with(|| {
                    let dem_a = model.sort_demand(a);
                    let dem_b = model.sort_demand(b);
                    dem_b.partial_cmp(&dem_a).unwrap_or(Ordering::Equal)
                })
                .then_with(|| model.unit_names[a].cmp(&model.unit_names[b]))
        });

        let num_tiers = model.num_tiers();
        let mut evaluations: u64 = 0;
        let mut decisions = if explain {
            Vec::with_capacity(units.len())
        } else {
            Vec::new()
        };
        let mut cand_delta = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut cur_score = vec![0.0; num_tiers];

        for (step, u) in units.into_iter().enumerate() {
            let mut best_target: Option<usize> = None;

            if explain {
                let mut candidates = Vec::with_capacity(model.num_targets());
                for t in 0..model.num_targets() {
                    evaluations += 1;
                    let reasons = state.check_place(model, u, t);
                    if !reasons.is_empty() {
                        candidates.push(CandidateReport {
                            target: model.target_names[t].clone(),
                            feasible: false,
                            score: None,
                            rejection_reasons: reasons,
                        });
                        continue;
                    }

                    if model.has_non_separable_goals {
                        state.place(model, u, t);
                        state.evaluate_dense(model, &mut cur_score);
                        state.unplace(model, u);
                    } else {
                        state.delta_place_separable(model, u, t, &mut cand_delta);
                        for k in 0..num_tiers {
                            cur_score[k] = state.separable_scores[k] + cand_delta[k];
                        }
                    }

                    let is_better = match best_target {
                        None => true,
                        Some(bt) => match cmp_dense_lex(&cur_score, &best_score) {
                            Ordering::Less => true,
                            Ordering::Greater => false,
                            Ordering::Equal => model.target_names[t] < model.target_names[bt],
                        },
                    };
                    if is_better {
                        best_target = Some(t);
                        best_score.copy_from_slice(&cur_score);
                    }

                    candidates.push(CandidateReport {
                        target: model.target_names[t].clone(),
                        feasible: true,
                        score: Some(model.dense_to_tiered(&cur_score)),
                        rejection_reasons: Vec::new(),
                    });
                }

                candidates.sort_by(|a, b| match (&a.score, &b.score) {
                    (Some(sa), Some(sb)) => sa.cmp_lex_total(sb).then_with(|| a.target.cmp(&b.target)),
                    (Some(_), None) => Ordering::Less,
                    (None, Some(_)) => Ordering::Greater,
                    (None, None) => a.target.cmp(&b.target),
                });

                let chosen = if model.splittable[u] {
                    let split_opt = state.find_best_split(model, u);
                    let pick_split = match (best_target, &split_opt) {
                        (None, Some(_)) => true,
                        (Some(_), Some((_, split_delta))) => {
                            let split_score: Vec<f64> = state
                                .separable_scores
                                .iter()
                                .zip(split_delta.iter())
                                .map(|(&s, &d)| s + d)
                                .collect();
                            cmp_dense_lex(&split_score, &best_score) == Ordering::Less
                        }
                        _ => false,
                    };
                    if pick_split && let Some((parts, _)) = split_opt {
                        let label = parts
                            .iter()
                            .map(|&(t, f)| format!("{}({:.2})", model.target_names[t], f))
                            .collect::<Vec<_>>()
                            .join("+");
                        state.place_split(model, u, parts);
                        Some(label)
                    } else if let Some(t) = best_target {
                        state.place(model, u, t);
                        Some(model.target_names[t].clone())
                    } else {
                        None
                    }
                } else {
                    best_target.map(|t| {
                        state.place(model, u, t);
                        model.target_names[t].clone()
                    })
                };
                decisions.push(UnitDecision {
                    unit: model.unit_names[u].clone(),
                    chosen,
                    candidates,
                });
            } else {
                // Fast zero-allocation path: iterate only over statically eligible targets.
                let elig = model.eligible_targets_for(u);
                // For very large target pools (> 256 eligible targets), sample a deterministic
                // strided window of 128 targets + any sparse affinity targets to stay O(N).
                let use_window = elig.len() > 512;
                let window_len = if use_window { 128 } else { elig.len() };
                let stride = if use_window {
                    (elig.len() / window_len).max(1)
                } else {
                    1
                };
                let offset = if use_window {
                    (step * 17) % elig.len()
                } else {
                    0
                };

                let mut eval_target = |t: usize,
                                       state: &mut AssignmentState,
                                       best_target: &mut Option<usize>,
                                       best_score: &mut [f64]| {
                    evaluations += 1;
                    if !state.fast_can_place(model, u, t) {
                        return;
                    }
                    if model.has_non_separable_goals {
                        state.place(model, u, t);
                        state.evaluate_dense(model, &mut cur_score);
                        state.unplace(model, u);
                    } else {
                        state.delta_place_separable(model, u, t, &mut cand_delta);
                        for k in 0..num_tiers {
                            cur_score[k] = state.separable_scores[k] + cand_delta[k];
                        }
                    }

                    let is_better = match *best_target {
                        None => true,
                        Some(bt) => match cmp_dense_lex(&cur_score, best_score) {
                            Ordering::Less => true,
                            Ordering::Greater => false,
                            Ordering::Equal => t < bt,
                        },
                    };
                    if is_better {
                        *best_target = Some(t);
                        best_score.copy_from_slice(&cur_score);
                    }
                };

                if use_window {
                    // Always check sparse affinity targets and initial target first.
                    if let Some(init_t) = model.initial_assignment[u]
                        && model.is_statically_eligible(u, init_t)
                    {
                        eval_target(init_t, state, &mut best_target, &mut best_score);
                    }
                    for &(aff_t, _) in &model.unit_affinity_sparse[u] {
                        if model.is_statically_eligible(u, aff_t) {
                            eval_target(aff_t, state, &mut best_target, &mut best_score);
                        }
                    }
                    for k in 0..window_len {
                        let t = elig[(offset + k * stride) % elig.len()];
                        eval_target(t, state, &mut best_target, &mut best_score);
                    }
                    // If the sampled window was saturated, fall back to a linear scan to guarantee
                    // Greedy never drops a unit when a feasible target exists.
                    if best_target.is_none() {
                        for &t in elig {
                            eval_target(t, state, &mut best_target, &mut best_score);
                            if best_target.is_some() {
                                break;
                            }
                        }
                    }
                } else {
                    for &t in elig {
                        eval_target(t, state, &mut best_target, &mut best_score);
                    }
                }

                if model.splittable[u] {
                    let split_opt = state.find_best_split(model, u);
                    let pick_split = match (best_target, &split_opt) {
                        (None, Some(_)) => true,
                        (Some(_), Some((_, split_delta))) => {
                            for k in 0..num_tiers {
                                cur_score[k] = state.separable_scores[k] + split_delta[k];
                            }
                            cmp_dense_lex(&cur_score, &best_score) == Ordering::Less
                        }
                        _ => false,
                    };
                    if pick_split && let Some((parts, _)) = split_opt {
                        state.place_split(model, u, parts);
                    } else if let Some(t) = best_target {
                        state.place(model, u, t);
                    }
                } else if let Some(t) = best_target {
                    state.place(model, u, t);
                }
            }
        }

        (evaluations, decisions)
    }
}

impl Solver for GreedyEngine {
    fn name(&self) -> &'static str {
        "greedy"
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        let start = Instant::now();
        let mut state = model.initial_state_for_solving();
        let units = model.units_to_place();
        let unit_count = units.len();
        let first_u = units.first().copied();
        let explain = budget.should_explain(model);

        let (evaluations, decisions) = Self::seed_state(model, &mut state, units, explain);

        let mut assignments = BTreeMap::new();
        for (u, assigned) in state.unit_to_target.iter().enumerate() {
            if let Some(t) = *assigned {
                assignments.insert(model.unit_names[u].clone(), model.target_names[t].clone());
            }
        }
        let mut split_assignments = BTreeMap::new();
        for (&u, parts) in &state.unit_splits {
            split_assignments.insert(
                model.unit_names[u].clone(),
                parts
                    .iter()
                    .map(|&(t, fraction)| SplitPart {
                        target: model.target_names[t].clone(),
                        fraction,
                    })
                    .collect(),
            );
        }

        let proved_optimal = match first_u {
            None => true,
            Some(u) => {
                unit_count == 1
                    && !model.splittable[u]
                    && model.eligible_targets_for(u).len() <= 256
            }
        };

        let stats = SolveStats {
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations,
        };

        Ok(verify_and_build_solution_with_splits(
            model,
            assignments,
            split_assignments,
            proved_optimal,
            Explanation {
                decisions,
                damping_note: None,
            },
            stats,
        ))
    }
}
