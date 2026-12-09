use crate::compiled::{
    cmp_dense_lex, AssignmentState, CompiledConstraint, CompiledModel, EPSILON,
};
use crate::model::SolveMode;
use crate::solver::greedy::GreedyEngine;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{verify_and_build_solution, Explanation, Solution, SolveStats};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::Instant;

/// Incremental Local Search engine supporting:
/// - **Tier `-1` violation descent** (repairs overloaded/draining initial states automatically),
/// - **Best-improvement selection under `MaxChurn`** (uses limited move budgets on the highest-gain
///   units rather than burning churn on whichever unit is visited first),
/// - **Incremental 1-Move and 2-Swap** neighborhoods with zero-allocation $O(D)$ delta scoring and
///   deterministic seeded candidate sampling for large fleets ($N = 100\text{k}, M = 2\text{k}$).
#[derive(Clone, Debug, Default)]
pub struct LocalSearchEngine;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

impl Solver for LocalSearchEngine {
    fn name(&self) -> &'static str {
        "local_search"
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        let start = Instant::now();
        let movable = model.units_to_place();
        let num_tiers = model.num_tiers();
        let mut evaluations: u64 = 0;

        // Check if we can start directly from initial_assignment (in Rebalance mode when all
        // units already have an initial target — preserves MaxChurn budget for best moves!).
        let all_initially_assigned = model.initial_assignment.iter().all(Option::is_some);
        let mut state = if model.mode == SolveMode::Rebalance && all_initially_assigned {
            let mut s = AssignmentState::new(model);
            for u in 0..model.num_units() {
                if let Some(t) = model.initial_assignment[u] {
                    s.place(model, u, t);
                }
            }
            s
        } else {
            let mut s = model.initial_state_for_solving();
            let (seed_evals, _) = GreedyEngine::seed_state(model, &mut s, movable.clone(), false);
            evaluations += seed_evals;
            s
        };

        let mut rng = SplitMix64(budget.seed.wrapping_add(0x517c_c1b7_2722_0a95));
        let mut cur_score = vec![0.0; num_tiers];
        let mut cand_score = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut delta_buf = vec![0.0; num_tiers];
        state.evaluate_dense(model, &mut cur_score);

        // Detect small MaxChurn budget for exact best-improvement 1-move selection.
        let small_churn_cap = model.constraints.iter().find_map(|c| match c {
            CompiledConstraint::MaxChurn {
                max_total_moves: Some(k),
                ..
            } if *k <= 8 => Some(*k),
            _ => None,
        });

        let time_exceeded = |evals: u64| -> bool {
            if let Some(max_e) = budget.max_evaluations
                && evals >= max_e
            {
                return true;
            }
            if let Some(max_d) = budget.max_duration
                && start.elapsed() >= max_d
            {
                return true;
            }
            false
        };

        // Phase A: Tier `-1` violation repair (if initial state has capacity/drain/quota violations).
        let mut cur_viol = state.violation_score(model);
        if cur_viol > EPSILON && !movable.is_empty() {
            for _pass in 0..8 {
                if cur_viol <= EPSILON || time_exceeded(evaluations) {
                    break;
                }
                let mut improved = false;
                for &u in &movable {
                    if time_exceeded(evaluations) {
                        break;
                    }
                    let Some(from_t) = state.unit_to_target[u] else {
                        continue;
                    };
                    let elig = model.eligible_targets_for(u);
                    if elig.is_empty() {
                        continue;
                    }
                    state.unplace(model, u);
                    let mut best_t: Option<usize> = None;
                    let mut best_v = cur_viol;

                    let sample_k = elig.len().min(64);
                    for s_i in 0..sample_k {
                        let t = if elig.len() <= 64 {
                            elig[s_i]
                        } else {
                            elig[rng.range(elig.len())]
                        };
                        if t == from_t {
                            continue;
                        }
                        evaluations += 1;
                        state.place(model, u, t);
                        let v = state.violation_score(model);
                        state.unplace(model, u);
                        if v + EPSILON < best_v {
                            best_v = v;
                            best_t = Some(t);
                        }
                    }

                    if let Some(t) = best_t {
                        state.place(model, u, t);
                        cur_viol = best_v;
                        improved = true;
                    } else {
                        state.place(model, u, from_t);
                    }
                }
                if !improved {
                    break;
                }
            }
            state.evaluate_dense(model, &mut cur_score);
        }

        // Phase B: Best-improvement 1-move passes under small MaxChurn (picks highest-value moves).
        if let Some(max_k) = small_churn_cap
            && !movable.is_empty()
            && cur_viol <= EPSILON
        {
            for _step in 0..max_k {
                if time_exceeded(evaluations) {
                    break;
                }
                let mut best_move: Option<(usize, usize)> = None;
                best_score.copy_from_slice(&cur_score);

                for &u in &movable {
                    if time_exceeded(evaluations) {
                        break;
                    }
                    let Some(from_t) = state.unit_to_target[u] else {
                        continue;
                    };
                    let elig = model.eligible_targets_for(u);
                    state.unplace(model, u);
                    for &t in elig {
                        if t == from_t {
                            continue;
                        }
                        evaluations += 1;
                        if !state.fast_can_place(model, u, t) {
                            continue;
                        }
                        if model.has_non_separable_goals {
                            state.place(model, u, t);
                            state.evaluate_dense(model, &mut cand_score);
                            state.unplace(model, u);
                        } else {
                            state.delta_place_separable(model, u, t, &mut delta_buf);
                            for k in 0..num_tiers {
                                cand_score[k] = state.separable_scores[k] + delta_buf[k];
                            }
                        }
                        if cmp_dense_lex(&cand_score, &best_score) == Ordering::Less {
                            best_score.copy_from_slice(&cand_score);
                            best_move = Some((u, t));
                        }
                    }
                    state.place(model, u, from_t);
                }

                if let Some((u, new_t)) = best_move {
                    state.unplace(model, u);
                    state.place(model, u, new_t);
                    cur_score.copy_from_slice(&best_score);
                } else {
                    break;
                }
            }
        } else if !movable.is_empty() && cur_viol <= EPSILON {
            // Phase C: General incremental 1-Move + 2-Swap hill-climbing passes.
            let max_passes = if movable.len() > 20_000 { 2 } else { 12 };
            let target_sample = 32usize;

            for _pass in 0..max_passes {
                if time_exceeded(evaluations) {
                    break;
                }
                let mut improved_pass = false;

                // 1-Move sweep
                for &u in &movable {
                    if time_exceeded(evaluations) {
                        break;
                    }
                    let Some(from_t) = state.unit_to_target[u] else {
                        continue;
                    };
                    let elig = model.eligible_targets_for(u);
                    if elig.len() <= 1 {
                        continue;
                    }

                    state.unplace(model, u);
                    let mut best_t: Option<usize> = None;
                    best_score.copy_from_slice(&cur_score);

                    let check_count = elig.len().min(target_sample);
                    for k in 0..check_count {
                        let t = if elig.len() <= target_sample {
                            elig[k]
                        } else {
                            elig[rng.range(elig.len())]
                        };
                        if t == from_t {
                            continue;
                        }
                        evaluations += 1;
                        if !state.fast_can_place(model, u, t) {
                            continue;
                        }
                        if model.has_non_separable_goals {
                            state.place(model, u, t);
                            state.evaluate_dense(model, &mut cand_score);
                            state.unplace(model, u);
                        } else {
                            state.delta_place_separable(model, u, t, &mut delta_buf);
                            for idx in 0..num_tiers {
                                cand_score[idx] = state.separable_scores[idx] + delta_buf[idx];
                            }
                        }
                        if cmp_dense_lex(&cand_score, &best_score) == Ordering::Less {
                            best_score.copy_from_slice(&cand_score);
                            best_t = Some(t);
                        }
                    }

                    if let Some(new_t) = best_t {
                        state.place(model, u, new_t);
                        cur_score.copy_from_slice(&best_score);
                        improved_pass = true;
                    } else {
                        state.place(model, u, from_t);
                    }
                }

                // 2-Swap sampling (breaks tight capacity deadlocks between pairs of units).
                let swap_attempts = (movable.len() * 2).min(4_000);
                if movable.len() >= 2 {
                    for _ in 0..swap_attempts {
                        if time_exceeded(evaluations) {
                            break;
                        }
                        let u1 = movable[rng.range(movable.len())];
                        let u2 = movable[rng.range(movable.len())];
                        if u1 == u2 {
                            continue;
                        }
                        let (Some(t1), Some(t2)) =
                            (state.unit_to_target[u1], state.unit_to_target[u2])
                        else {
                            continue;
                        };
                        if t1 == t2 {
                            continue;
                        }
                        if !model.is_statically_eligible(u1, t2)
                            || !model.is_statically_eligible(u2, t1)
                        {
                            continue;
                        }
                        evaluations += 1;
                        state.unplace(model, u1);
                        state.unplace(model, u2);
                        let feasible = state.fast_can_place(model, u1, t2) && {
                            state.place(model, u1, t2);
                            let ok2 = state.fast_can_place(model, u2, t1);
                            if ok2 {
                                state.place(model, u2, t1);
                                true
                            } else {
                                state.unplace(model, u1);
                                false
                            }
                        };
                        if feasible {
                            state.evaluate_dense(model, &mut cand_score);
                            if cmp_dense_lex(&cand_score, &cur_score) == Ordering::Less {
                                cur_score.copy_from_slice(&cand_score);
                                improved_pass = true;
                            } else {
                                state.unplace(model, u2);
                                state.unplace(model, u1);
                                state.place(model, u1, t1);
                                state.place(model, u2, t2);
                            }
                        } else {
                            state.place(model, u1, t1);
                            state.place(model, u2, t2);
                        }
                    }
                }

                if !improved_pass {
                    break;
                }
            }
        }

        let mut assignments = BTreeMap::new();
        for (u, assigned) in state.unit_to_target.iter().enumerate() {
            if let Some(t) = *assigned {
                assignments.insert(model.unit_names[u].clone(), model.target_names[t].clone());
            }
        }

        let stats = SolveStats {
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations,
        };

        Ok(verify_and_build_solution(
            model,
            assignments,
            false,
            Explanation::default(),
            stats,
        ))
    }
}
