use crate::compiled::{
    cmp_dense_lex, AssignmentState, CompiledConstraint, CompiledGoalKind, CompiledModel, EPSILON,
};
use crate::model::SolveMode;
use crate::solver::dual_field::{self, DualField};
use crate::solver::greedy::GreedyEngine;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution_with_splits, Explanation, Solution, SolveStats, SplitPart,
};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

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

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

impl LocalSearchEngine {
    /// Solves with optional deep-search mode (`TightPack`: extended LAHC ring, 3-way cycle swaps,
    /// and 2-for-1 swaps to escape tight inversely-correlated packing deadlocks).
    pub fn solve_with_depth(
        &self,
        model: &CompiledModel,
        budget: Budget,
        deep_search: bool,
    ) -> Result<Solution, SolveError> {
        let start = Instant::now();
        let movable = model.units_to_place();
        let mut is_movable = vec![false; model.num_units()];
        for &u in &movable {
            is_movable[u] = true;
        }
        let num_tiers = model.num_tiers();
        let mut evaluations: u64 = 0;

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

        // Fast budget guard for inner candidate/target probe loops: always enforces
        // `max_evaluations` strictly on every probe, and throttles clock checks to every 64 evals.
        let inner_exceeded = |evals: u64| -> bool {
            if let Some(max_e) = budget.max_evaluations
                && evals >= max_e
            {
                return true;
            }
            if (evals & 63) == 0
                && let Some(max_d) = budget.max_duration
                && start.elapsed() >= max_d
            {
                return true;
            }
            false
        };

        // Check whether any active constraint or goal couples movable units to
        // `initial_assignment` (pinned/cooldown units are always preserved by
        // `initial_state_for_solving()`).
        let has_initial_coupling = !model.churn_constraints.is_empty()
            || model.damping_min_improvement > 0.0
            || model.constraints.iter().any(|c| {
                matches!(
                    c,
                    CompiledConstraint::Capacity {
                        transient: true,
                        ..
                    }
                )
            })
            || model.goals.iter().any(|g| {
                g.weight > 0.0
                    && matches!(
                        g.kind,
                        CompiledGoalKind::MinimizeMovement
                            | CompiledGoalKind::MovedResource { .. }
                            | CompiledGoalKind::DampingMoveCost { .. }
                    )
            });

        // Start directly from `initial_assignment` in Rebalance mode when all units are already
        // assigned AND either the initial state is already feasible or the model couples movable
        // units to `initial_assignment` (MaxChurn / movement / damping / transient capacity).
        // When `initial_assignment` starts infeasible with no such coupling, seed a clean starting
        // placement via Greedy instead of burning budget repairing a broken initial state.
        let all_initially_assigned = model.initial_assignment.iter().all(Option::is_some);
        let (mut state, mut cur_viol) = if model.mode == SolveMode::Rebalance
            && all_initially_assigned
        {
            let mut s = AssignmentState::new(model);
            for u in 0..model.num_units() {
                if let Some(t) = model.initial_assignment[u] {
                    s.place(model, u, t);
                }
            }
            let init_viol = s.violation_score(model);
            if !has_initial_coupling && init_viol > EPSILON && !time_exceeded(evaluations) {
                let mut g = model.initial_state_for_solving();
                let (seed_evals, _, budget_hit) = GreedyEngine::seed_state_with_budget(
                    model,
                    &mut g,
                    movable.clone(),
                    false,
                    Some(&budget),
                    Some(start),
                );
                evaluations += seed_evals;
                let g_viol = g.violation_score(model);
                let g_placed = movable.iter().filter(|&&u| g.is_unit_placed(u)).count();
                if !budget_hit || (g_viol <= EPSILON && g_placed == movable.len()) {
                    (g, g_viol)
                } else {
                    (s, init_viol)
                }
            } else {
                (s, init_viol)
            }
        } else {
            let mut s = model.initial_state_for_solving();
            let (seed_evals, _, _) = GreedyEngine::seed_state_with_budget(
                model,
                &mut s,
                movable.clone(),
                false,
                Some(&budget),
                Some(start),
            );
            evaluations += seed_evals;
            let v = s.violation_score(model);
            (s, v)
        };

        let mut rng = SplitMix64(budget.seed.wrapping_add(0x517c_c1b7_2722_0a95));
        let mut cur_score = vec![0.0; num_tiers];
        let mut cand_score = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut delta_buf = vec![0.0; num_tiers];
        state.evaluate_dense(model, &mut cur_score);

        // Detect small MaxChurn budget for exact best-improvement 1-move prefix selection.
        let small_churn_cap = model
            .constraints
            .iter()
            .filter_map(|c| match c {
                CompiledConstraint::MaxChurn {
                    max_total_moves: Some(k),
                    ..
                } if *k <= 8 => Some(*k),
                _ => None,
            })
            .min();

        // Phase A0: If greedy seeding left movable units unassigned (tight capacity packing),
        // force-place them onto lowest-violation targets and attempt Tier `-1` feasibility repair.
        // If full feasibility cannot be reached (genuinely oversubscribed fleet), roll back to
        // the valid partial placement so we never return an overloaded assignment.
        let unplaced_movable: Vec<usize> = movable
            .iter()
            .copied()
            .filter(|&u| {
                state.unit_to_target[u].is_none()
                    && !state.unit_splits.contains_key(&u)
                    && !model.eligible_targets_for(u).is_empty()
            })
            .collect();
        let globally_plausible = if !unplaced_movable.is_empty() && model.unit_target_demand.is_none()
        {
            let nr = model.num_resources();
            let nt = model.num_targets();
            let mut constrained = vec![false; nr];
            let mut eff_lim = vec![f64::INFINITY; nt * nr];
            for c in &model.constraints {
                if let CompiledConstraint::Capacity {
                    resource_idx,
                    scope_key: None,
                    target_limits,
                    ..
                } = c
                {
                    let r = *resource_idx;
                    constrained[r] = true;
                    for (t, &lim) in target_limits.iter().enumerate() {
                        let slot = t * nr + r;
                        eff_lim[slot] = eff_lim[slot].min(lim);
                    }
                }
            }
            (0..nr).all(|r| {
                if !constrained[r] {
                    return true;
                }
                let total_cap: f64 = (0..nt)
                    .filter(|&t| !model.drained[t])
                    .map(|t| eff_lim[t * nr + r])
                    .sum();
                let total_dem: f64 = (0..model.num_units())
                    .filter(|&u| {
                        state.unit_to_target[u].is_some_and(|t| !model.drained[t])
                            || state.unit_splits.contains_key(&u)
                            || (state.unit_to_target[u].is_none()
                                && !model.eligible_targets_for(u).is_empty())
                    })
                    .map(|u| model.unit_demand[u * nr + r])
                    .sum();
                total_dem <= total_cap + EPSILON
            })
        } else {
            true
        };
        let fast_delta_viol = model.constraints.iter().all(|c| {
            matches!(
                c,
                CompiledConstraint::Capacity { .. }
                    | CompiledConstraint::Quota { .. }
                    | CompiledConstraint::Drain { .. }
                    | CompiledConstraint::Spread { .. }
                    | CompiledConstraint::MaxChurn { .. }
                    | CompiledConstraint::MaxDistinctGroups { .. }
            )
        });
        let has_min_scopes = model.constraints.iter().any(|c| {
            matches!(
                c,
                CompiledConstraint::Spread {
                    min_scopes: Some(_),
                    ..
                }
            )
        });
        let fallback_partial: Option<AssignmentState> = if !unplaced_movable.is_empty()
            && globally_plausible
            && movable.len() <= 20_000
            && !time_exceeded(evaluations)
        {
            let snapshot = state.clone();
            let mut timed_out = false;
            for &u in &unplaced_movable {
                if time_exceeded(evaluations) {
                    timed_out = true;
                    break;
                }
                let elig = model.eligible_targets_for(u);
                let mut best_t = elig[0];
                let mut best_v = f64::INFINITY;
                if fast_delta_viol {
                    for &t in elig {
                        if time_exceeded(evaluations) {
                            timed_out = true;
                            break;
                        }
                        evaluations += 1;
                        let v = state.delta_violation_place(model, u, t);
                        if v < best_v {
                            best_v = v;
                            best_t = t;
                        }
                    }
                } else {
                    for &t in elig.iter().take(64) {
                        if time_exceeded(evaluations) {
                            timed_out = true;
                            break;
                        }
                        evaluations += 1;
                        state.place(model, u, t);
                        let v = state.violation_score(model);
                        state.unplace(model, u);
                        if v < best_v {
                            best_v = v;
                            best_t = t;
                        }
                    }
                }
                if timed_out {
                    break;
                }
                state.place(model, u, best_t);
            }
            if timed_out {
                state = snapshot;
                None
            } else {
                Some(snapshot)
            }
        } else {
            None
        };
        if fallback_partial.is_some() {
            state.evaluate_dense(model, &mut cur_score);
            cur_viol = state.violation_score(model);
        }

        // Phase A: Tier `-1` violation repair (objective-aware 1-move/2-swap over both atomic and
        // split units, with stall-triggered splittable rescue).
        if cur_viol > EPSILON && !movable.is_empty() {
            let mut best_viol = cur_viol;
            let mut best_viol_score = cur_score.clone();
            let mut best_viol_state: Option<AssignmentState> = None;
            let mut best_is_current = true;
            let v_hist_len = 64usize;
            let mut v_hist = vec![cur_viol; v_hist_len];
            let mut v_step = 0usize;
            let allow_neutral_lahc = fallback_partial.is_some() || movable.len() <= 2_000;
            let allow_equal_viol_obj = model.churn_constraints.is_empty();
            let mut strict_repair_stalled = false;
            let mut accepted_since_reconcile = 0usize;
            let max_repair_passes = if fallback_partial.is_some() {
                120
            } else if movable.len() <= 2_000 {
                48
            } else {
                16
            };
            let mut best_cand_score = vec![f64::INFINITY; num_tiers];

            for pass in 0..max_repair_passes {
                if cur_viol <= EPSILON || time_exceeded(evaluations) {
                    break;
                }
                let mut improved = false;

                // 1-Move violation descent with objective-aware tie-breaking (never floods
                // last-resort targets on equal violation). Includes both atomic and currently-split
                // units so split units sitting on overloaded quotas can coalesce/move freely.
                for &u in &movable {
                    if cur_viol <= EPSILON || time_exceeded(evaluations) {
                        break;
                    }
                    let from_t = state.unit_to_target[u];
                    let old_parts = if from_t.is_none() {
                        if !state.unit_splits.contains_key(&u) {
                            continue;
                        }
                        state.unplace_split(model, u)
                    } else {
                        None
                    };
                    let elig = model.eligible_targets_for(u);
                    if elig.is_empty() || (elig.len() == 1 && from_t == Some(elig[0])) {
                        if let Some(parts) = old_parts {
                            state.place_split(model, u, parts);
                        }
                        continue;
                    }
                    let base_viol = if let Some(ft) = from_t {
                        state.unplace(model, u);
                        if fast_delta_viol {
                            let rm_dv = state.delta_violation_place(model, u, ft);
                            if !has_min_scopes
                                && movable.len() > 2_000
                                && !strict_repair_stalled
                                && rm_dv <= EPSILON
                            {
                                state.place(model, u, ft);
                                continue;
                            }
                            (cur_viol - rm_dv).max(0.0)
                        } else {
                            0.0
                        }
                    } else if fast_delta_viol {
                        state.violation_score(model)
                    } else {
                        0.0
                    };

                    let mut best_t: Option<usize> = None;
                    let mut best_v = f64::INFINITY;
                    best_cand_score.fill(f64::INFINITY);

                    let eval_cand = |t: usize,
                                         state: &mut AssignmentState,
                                         best_v: &mut f64,
                                         best_t: &mut Option<usize>,
                                         best_cand_score: &mut [f64],
                                         cand_score: &mut [f64],
                                         delta_buf: &mut [f64],
                                         evaluations: &mut u64| {
                        if Some(t) == from_t {
                            return;
                        }
                        *evaluations += 1;
                        if fast_delta_viol {
                            let v = base_viol + state.delta_violation_place(model, u, t);
                            if v < *best_v - EPSILON {
                                if model.has_non_separable_goals {
                                    state.place(model, u, t);
                                    state.evaluate_dense(model, best_cand_score);
                                    state.unplace(model, u);
                                } else {
                                    state.delta_place_separable(model, u, t, delta_buf);
                                    for idx in 0..num_tiers {
                                        best_cand_score[idx] =
                                            state.separable_scores[idx] + delta_buf[idx];
                                    }
                                }
                                *best_v = v;
                                *best_t = Some(t);
                            } else if (v - *best_v).abs() <= EPSILON {
                                if model.has_non_separable_goals {
                                    state.place(model, u, t);
                                    state.evaluate_dense(model, cand_score);
                                    state.unplace(model, u);
                                } else {
                                    state.delta_place_separable(model, u, t, delta_buf);
                                    for idx in 0..num_tiers {
                                        cand_score[idx] =
                                            state.separable_scores[idx] + delta_buf[idx];
                                    }
                                }
                                if cmp_dense_lex(cand_score, best_cand_score) == Ordering::Less {
                                    best_cand_score.copy_from_slice(cand_score);
                                    *best_v = v;
                                    *best_t = Some(t);
                                }
                            }
                        } else {
                            state.place(model, u, t);
                            let v = state.violation_score(model);
                            if v < *best_v - EPSILON {
                                state.evaluate_dense(model, best_cand_score);
                                *best_v = v;
                                *best_t = Some(t);
                            } else if (v - *best_v).abs() <= EPSILON {
                                state.evaluate_dense(model, cand_score);
                                if cmp_dense_lex(cand_score, best_cand_score) == Ordering::Less {
                                    best_cand_score.copy_from_slice(cand_score);
                                    *best_v = v;
                                    *best_t = Some(t);
                                }
                            }
                            state.unplace(model, u);
                        }
                    };

                    if elig.len() <= 64 {
                        for &t in elig {
                            eval_cand(
                                t,
                                &mut state,
                                &mut best_v,
                                &mut best_t,
                                &mut best_cand_score,
                                &mut cand_score,
                                &mut delta_buf,
                                &mut evaluations,
                            );
                        }
                    } else {
                        if let Some(init_t) = model.initial_assignment[u]
                            && Some(init_t) != from_t
                            && model.is_statically_eligible(u, init_t)
                        {
                            eval_cand(
                                init_t,
                                &mut state,
                                &mut best_v,
                                &mut best_t,
                                &mut best_cand_score,
                                &mut cand_score,
                                &mut delta_buf,
                                &mut evaluations,
                            );
                        }
                        if let Some(ref parts) = old_parts {
                            for &(pt, _) in parts {
                                if model.is_statically_eligible(u, pt) {
                                    eval_cand(
                                        pt,
                                        &mut state,
                                        &mut best_v,
                                        &mut best_t,
                                        &mut best_cand_score,
                                        &mut cand_score,
                                        &mut delta_buf,
                                        &mut evaluations,
                                    );
                                }
                            }
                        }
                        for _ in 0..64 {
                            let t = elig[rng.range(elig.len())];
                            eval_cand(
                                t,
                                &mut state,
                                &mut best_v,
                                &mut best_t,
                                &mut best_cand_score,
                                &mut cand_score,
                                &mut delta_buf,
                                &mut evaluations,
                            );
                        }
                    }

                    let h_idx = v_step % v_hist_len;
                    let accept = best_t.is_some()
                        && (best_v + EPSILON < cur_viol
                            || (allow_equal_viol_obj
                                && (best_v - cur_viol).abs() <= EPSILON
                                && cmp_dense_lex(&best_cand_score, &cur_score) == Ordering::Less)
                            || (allow_neutral_lahc
                                && pass >= 2
                                && best_v <= v_hist[h_idx] + EPSILON));
                    if accept && let Some(t) = best_t {
                        state.place(model, u, t);
                        accepted_since_reconcile += 1;
                        let exact_v = if fast_delta_viol {
                            let approx = best_v.max(0.0);
                            if approx <= 1e-4 || accepted_since_reconcile >= 4_096 {
                                accepted_since_reconcile = 0;
                                state.violation_score(model)
                            } else {
                                approx
                            }
                        } else {
                            best_v
                        };
                        if exact_v + EPSILON < cur_viol {
                            improved = true;
                        }
                        let is_new_best = exact_v + EPSILON < best_viol
                            || ((exact_v - best_viol).abs() <= EPSILON
                                && cmp_dense_lex(&best_cand_score, &best_viol_score)
                                    != Ordering::Greater);
                        if is_new_best {
                            best_viol = exact_v;
                            best_viol_score.copy_from_slice(&best_cand_score);
                            best_is_current = true;
                        } else if best_is_current {
                            // Snapshot the pre-move best state lazily before stepping uphill.
                            state.unplace(model, u);
                            if let Some(ft) = from_t {
                                state.place(model, u, ft);
                                best_viol_state = Some(state.clone());
                                state.unplace(model, u);
                            } else if let Some(parts) = old_parts {
                                state.place_split(model, u, parts);
                                best_viol_state = Some(state.clone());
                                state.unplace_split(model, u);
                            }
                            state.place(model, u, t);
                            best_is_current = false;
                        }
                        cur_viol = exact_v;
                        cur_score.copy_from_slice(&best_cand_score);
                    } else if let Some(ft) = from_t {
                        state.place(model, u, ft);
                    } else if let Some(parts) = old_parts {
                        state.place_split(model, u, parts);
                    }
                    if cur_viol < v_hist[h_idx] {
                        v_hist[h_idx] = cur_viol;
                    }
                    v_step += 1;
                }

                // 2-Swap violation repair (breaks tight heterogeneous-demand capacity deadlocks).
                if cur_viol > EPSILON && movable.len() >= 2 {
                    let swap_k = (movable.len() * 3).min(2000);
                    for _ in 0..swap_k {
                        if cur_viol <= EPSILON || time_exceeded(evaluations) {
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
                        if t1 == t2
                            || !model.is_statically_eligible(u1, t2)
                            || !model.is_statically_eligible(u2, t1)
                        {
                            continue;
                        }
                        evaluations += 1;
                        let h_idx = v_step % v_hist_len;
                        let v = if fast_delta_viol {
                            state.unplace(model, u1);
                            let d1_rm = state.delta_violation_place(model, u1, t1);
                            state.unplace(model, u2);
                            let d2_rm = state.delta_violation_place(model, u2, t2);
                            let base_v = (cur_viol - d1_rm - d2_rm).max(0.0);
                            let d1_add = state.delta_violation_place(model, u1, t2);
                            state.place(model, u1, t2);
                            let d2_add = state.delta_violation_place(model, u2, t1);
                            base_v + d1_add + d2_add
                        } else {
                            state.unplace(model, u1);
                            state.unplace(model, u2);
                            state.place(model, u1, t2);
                            state.place(model, u2, t1);
                            state.violation_score(model)
                        };
                        let better_viol = v + EPSILON < cur_viol;
                        let accept = if better_viol
                            || (allow_neutral_lahc && pass >= 2 && v <= v_hist[h_idx] + EPSILON)
                        {
                            if fast_delta_viol {
                                state.place(model, u2, t1);
                            }
                            true
                        } else if allow_equal_viol_obj && (v - cur_viol).abs() <= EPSILON {
                            if fast_delta_viol {
                                state.place(model, u2, t1);
                            }
                            state.evaluate_dense(model, &mut cand_score);
                            let ok = cmp_dense_lex(&cand_score, &cur_score) == Ordering::Less;
                            if !ok && fast_delta_viol {
                                state.unplace(model, u2);
                            }
                            ok
                        } else {
                            false
                        };
                        if accept {
                            accepted_since_reconcile += 1;
                            let exact_v = if fast_delta_viol {
                                let approx = v.max(0.0);
                                if approx <= 1e-4 || accepted_since_reconcile >= 4_096 {
                                    accepted_since_reconcile = 0;
                                    state.violation_score(model)
                                } else {
                                    approx
                                }
                            } else {
                                v
                            };
                            if exact_v + EPSILON < cur_viol {
                                improved = true;
                            }
                            state.evaluate_dense(model, &mut cand_score);
                            let is_new_best = exact_v + EPSILON < best_viol
                                || ((exact_v - best_viol).abs() <= EPSILON
                                    && cmp_dense_lex(&cand_score, &best_viol_score)
                                        != Ordering::Greater);
                            if is_new_best {
                                best_viol = exact_v;
                                best_viol_score.copy_from_slice(&cand_score);
                                best_is_current = true;
                            } else if best_is_current {
                                state.unplace(model, u2);
                                state.unplace(model, u1);
                                state.place(model, u1, t1);
                                state.place(model, u2, t2);
                                best_viol_state = Some(state.clone());
                                state.unplace(model, u1);
                                state.unplace(model, u2);
                                state.place(model, u1, t2);
                                state.place(model, u2, t1);
                                best_is_current = false;
                            }
                            cur_viol = exact_v;
                            cur_score.copy_from_slice(&cand_score);
                        } else {
                            if !fast_delta_viol {
                                state.unplace(model, u2);
                            }
                            state.unplace(model, u1);
                            state.place(model, u1, t1);
                            state.place(model, u2, t2);
                        }
                        if cur_viol < v_hist[h_idx] {
                            v_hist[h_idx] = cur_viol;
                        }
                        v_step += 1;
                    }
                }

                // Colocate bucket macro-move repair: moving a single member of a Colocate bucket
                // hits a +100 violation barrier; relocating all movable members of a bucket
                // together onto another agreed location crosses that barrier cleanly.
                if cur_viol > EPSILON
                    && !model.colocate_table_sizes.is_empty()
                    && !time_exceeded(evaluations)
                {
                    let mut placed_movable: Vec<(usize, usize)> = Vec::new();
                    let mut cand_agreed: Vec<usize> = Vec::new();
                    let mut bucket_placed: Vec<(usize, usize)> = Vec::new();
                    'coloc_repair: for &ci in &model.non_quota_constraints {
                        if let CompiledConstraint::Colocate {
                            bucket_units,
                            target_agreed_id,
                            ..
                        } = &model.constraints[ci]
                        {
                            for members in bucket_units.iter().take(128) {
                                if cur_viol <= EPSILON || time_exceeded(evaluations) {
                                    break 'coloc_repair;
                                }
                                placed_movable.clear();
                                for &v in members {
                                    if is_movable[v]
                                        && let Some(vt) = state.unit_to_target[v]
                                    {
                                        placed_movable.push((v, vt));
                                    }
                                }
                                if placed_movable.len() < 2 || placed_movable.len() > 16 {
                                    continue;
                                }
                                placed_movable.sort_by(|a, b| {
                                    model
                                        .sort_demand(b.0)
                                        .total_cmp(&model.sort_demand(a.0))
                                        .then_with(|| a.0.cmp(&b.0))
                                });
                                let cur_agreed = target_agreed_id[placed_movable[0].1];
                                let all_same_agreed = placed_movable
                                    .iter()
                                    .all(|&(_, vt)| target_agreed_id[vt] == cur_agreed);

                                cand_agreed.clear();
                                for &t in model.eligible_targets_for(placed_movable[0].0) {
                                    if let Some(aid) = target_agreed_id[t]
                                        && !(all_same_agreed && Some(aid) == cur_agreed)
                                        && !cand_agreed.contains(&aid)
                                    {
                                        cand_agreed.push(aid);
                                        if cand_agreed.len() >= 16 {
                                            break;
                                        }
                                    }
                                }
                                if cand_agreed.is_empty() {
                                    continue;
                                }

                                for &(v, _) in &placed_movable {
                                    state.unplace(model, v);
                                }
                                let mut committed_bucket = false;
                                let h_idx = v_step % v_hist_len;
                                for &aid in &cand_agreed {
                                    if time_exceeded(evaluations) {
                                        break;
                                    }
                                    bucket_placed.clear();
                                    let mut all_ok = true;
                                    for &(v, _) in &placed_movable {
                                        let mut best_t: Option<usize> = None;
                                        let mut best_v = f64::INFINITY;
                                        for &t in model.eligible_targets_for(v).iter().take(64) {
                                            if target_agreed_id[t] != Some(aid) {
                                                continue;
                                            }
                                            evaluations += 1;
                                            state.place(model, v, t);
                                            let vt_score = state.violation_score(model);
                                            state.unplace(model, v);
                                            if vt_score < best_v - EPSILON {
                                                best_v = vt_score;
                                                best_t = Some(t);
                                            }
                                        }
                                        if let Some(bt) = best_t {
                                            state.place(model, v, bt);
                                            bucket_placed.push((v, bt));
                                        } else {
                                            all_ok = false;
                                            break;
                                        }
                                    }
                                    if all_ok {
                                        let v_new = state.violation_score(model);
                                        let accept = v_new + EPSILON < cur_viol
                                            || (allow_neutral_lahc
                                                && pass >= 1
                                                && v_new <= v_hist[h_idx] + EPSILON);
                                        if accept {
                                            if v_new + EPSILON < cur_viol {
                                                improved = true;
                                            }
                                            state.evaluate_dense(model, &mut cand_score);
                                            let is_new_best = v_new + EPSILON < best_viol
                                                || ((v_new - best_viol).abs() <= EPSILON
                                                    && cmp_dense_lex(&cand_score, &best_viol_score)
                                                        != Ordering::Greater);
                                            if is_new_best {
                                                best_viol = v_new;
                                                best_viol_score.copy_from_slice(&cand_score);
                                                best_is_current = true;
                                            } else if best_is_current {
                                                for &(v, _) in bucket_placed.iter().rev() {
                                                    state.unplace(model, v);
                                                }
                                                for &(v, old_t) in &placed_movable {
                                                    state.place(model, v, old_t);
                                                }
                                                best_viol_state = Some(state.clone());
                                                for &(v, _) in &placed_movable {
                                                    state.unplace(model, v);
                                                }
                                                for &(v, new_t) in &bucket_placed {
                                                    state.place(model, v, new_t);
                                                }
                                                best_is_current = false;
                                            }
                                            cur_viol = v_new;
                                            cur_score.copy_from_slice(&cand_score);
                                            committed_bucket = true;
                                            break;
                                        }
                                    }
                                    for &(v, _) in bucket_placed.iter().rev() {
                                        state.unplace(model, v);
                                    }
                                }
                                if !committed_bucket {
                                    for &(v, old_t) in &placed_movable {
                                        state.place(model, v, old_t);
                                    }
                                }
                                if cur_viol < v_hist[h_idx] {
                                    v_hist[h_idx] = cur_viol;
                                }
                                v_step += 1;
                            }
                        }
                    }
                }

                // MaxDistinctGroups group-exchange macro-move repair: under tight `max_distinct`
                // caps (e.g. tenant isolation `mdg = 1`), exchanging a multi-unit group `g1` on
                // target `t1` with a group `g2` on `t2` (or relocating all of `g1` to `t2`) cannot
                // be decomposed into 1-moves/2-swaps without crossing a +100..+200 violation wall.
                if cur_viol > EPSILON
                    && !model.distinct_group_table_sizes.is_empty()
                    && !time_exceeded(evaluations)
                {
                    let nt = model.num_targets();
                    let mut by_t: Vec<Vec<usize>> = vec![Vec::new(); nt];
                    for &u in &movable {
                        if let Some(t) = state.unit_to_target[u] {
                            by_t[t].push(u);
                        }
                    }
                    let non_empty_t: Vec<usize> = (0..nt)
                        .filter(|&t| !model.drained[t] && !by_t[t].is_empty())
                        .collect();
                    let mut grp1: Vec<usize> = Vec::new();
                    let mut grp2: Vec<usize> = Vec::new();
                    let mut groups_t1: Vec<usize> = Vec::new();
                    let mut groups_t2: Vec<Option<usize>> = Vec::new();
                    let max_pairs = 64usize;
                    let mut pairs_tried = 0usize;

                    'mdg_repair: for &ci in &model.non_quota_constraints {
                        if let CompiledConstraint::MaxDistinctGroups {
                            unit_group_id, ..
                        } = &model.constraints[ci]
                        {
                            for &t1 in &non_empty_t {
                                if cur_viol <= EPSILON
                                    || pairs_tried >= max_pairs
                                    || time_exceeded(evaluations)
                                {
                                    break 'mdg_repair;
                                }
                                groups_t1.clear();
                                for &v in &by_t[t1] {
                                    if let Some(g) = unit_group_id[v]
                                        && !groups_t1.contains(&g)
                                    {
                                        groups_t1.push(g);
                                    }
                                }
                                if groups_t1.is_empty() {
                                    continue;
                                }
                                let t2_limit = nt.min(16);
                                for k2 in 0..t2_limit {
                                    if cur_viol <= EPSILON
                                        || pairs_tried >= max_pairs
                                        || time_exceeded(evaluations)
                                    {
                                        break 'mdg_repair;
                                    }
                                    let t2 = if nt <= 16 { k2 } else { rng.range(nt) };
                                    if t2 == t1 || model.drained[t2] {
                                        continue;
                                    }
                                    pairs_tried += 1;
                                    groups_t2.clear();
                                    groups_t2.push(None); // relocate all of g1 onto t2 without swap
                                    for &v in &by_t[t2] {
                                        if let Some(g) = unit_group_id[v]
                                            && !groups_t2.contains(&Some(g))
                                        {
                                            groups_t2.push(Some(g));
                                        }
                                    }

                                    'g1_loop: for &g1 in &groups_t1 {
                                        if cur_viol <= EPSILON || time_exceeded(evaluations) {
                                            break 'mdg_repair;
                                        }
                                        grp1.clear();
                                        let mut g1_ok = true;
                                        for &v in &by_t[t1] {
                                            if state.unit_to_target[v] == Some(t1)
                                                && unit_group_id[v] == Some(g1)
                                            {
                                                if !model.is_statically_eligible(v, t2) {
                                                    g1_ok = false;
                                                    break;
                                                }
                                                grp1.push(v);
                                            }
                                        }
                                        if !g1_ok || grp1.is_empty() || grp1.len() > 16 {
                                            continue;
                                        }

                                        for &g2_opt in &groups_t2 {
                                            if cur_viol <= EPSILON || time_exceeded(evaluations) {
                                                break 'mdg_repair;
                                            }
                                            if g2_opt == Some(g1) {
                                                continue;
                                            }
                                            grp2.clear();
                                            let mut g2_ok = true;
                                            if let Some(g2) = g2_opt {
                                                for &v in &by_t[t2] {
                                                    if state.unit_to_target[v] == Some(t2)
                                                        && unit_group_id[v] == Some(g2)
                                                    {
                                                        if !model.is_statically_eligible(v, t1) {
                                                            g2_ok = false;
                                                            break;
                                                        }
                                                        grp2.push(v);
                                                    }
                                                }
                                            }
                                            if !g2_ok || grp2.len() > 16 {
                                                continue;
                                            }
                                            // Skip 1-unit relocations/swaps already handled above.
                                            if grp1.len() <= 1 && grp2.len() <= 1 {
                                                continue;
                                            }
                                            evaluations += 1;
                                            for &v in &grp1 {
                                                state.unplace(model, v);
                                            }
                                            for &v in &grp2 {
                                                state.unplace(model, v);
                                            }
                                            for &v in &grp1 {
                                                state.place(model, v, t2);
                                            }
                                            for &v in &grp2 {
                                                state.place(model, v, t1);
                                            }
                                            let v_new = state.violation_score(model);
                                            let h_idx = v_step % v_hist_len;
                                            let accept = v_new + EPSILON < cur_viol
                                                || (allow_neutral_lahc
                                                    && pass >= 1
                                                    && v_new <= v_hist[h_idx] + EPSILON);
                                            if accept {
                                                if v_new + EPSILON < cur_viol {
                                                    improved = true;
                                                }
                                                state.evaluate_dense(model, &mut cand_score);
                                                let is_new_best = v_new + EPSILON < best_viol
                                                    || ((v_new - best_viol).abs() <= EPSILON
                                                        && cmp_dense_lex(
                                                            &cand_score,
                                                            &best_viol_score,
                                                        ) != Ordering::Greater);
                                                if is_new_best {
                                                    best_viol = v_new;
                                                    best_viol_score.copy_from_slice(&cand_score);
                                                    best_is_current = true;
                                                } else if best_is_current {
                                                    for &v in &grp1 {
                                                        state.unplace(model, v);
                                                    }
                                                    for &v in &grp2 {
                                                        state.unplace(model, v);
                                                    }
                                                    for &v in &grp1 {
                                                        state.place(model, v, t1);
                                                    }
                                                    for &v in &grp2 {
                                                        state.place(model, v, t2);
                                                    }
                                                    best_viol_state = Some(state.clone());
                                                    for &v in &grp1 {
                                                        state.unplace(model, v);
                                                    }
                                                    for &v in &grp2 {
                                                        state.unplace(model, v);
                                                    }
                                                    for &v in &grp1 {
                                                        state.place(model, v, t2);
                                                    }
                                                    for &v in &grp2 {
                                                        state.place(model, v, t1);
                                                    }
                                                    best_is_current = false;
                                                }
                                                cur_viol = v_new;
                                                cur_score.copy_from_slice(&cand_score);
                                                if cur_viol < v_hist[h_idx] {
                                                    v_hist[h_idx] = cur_viol;
                                                }
                                                v_step += 1;
                                                // Refresh `by_t` for the two mutated targets.
                                                by_t[t1].retain(|v| !grp1.contains(v));
                                                by_t[t2].retain(|v| !grp2.contains(v));
                                                by_t[t2].extend_from_slice(&grp1);
                                                by_t[t1].extend_from_slice(&grp2);
                                                break 'g1_loop;
                                            }
                                            for &v in &grp1 {
                                                state.unplace(model, v);
                                            }
                                            for &v in &grp2 {
                                                state.unplace(model, v);
                                            }
                                            for &v in &grp1 {
                                                state.place(model, v, t1);
                                            }
                                            for &v in &grp2 {
                                                state.place(model, v, t2);
                                            }
                                            if cur_viol < v_hist[h_idx] {
                                                v_hist[h_idx] = cur_viol;
                                            }
                                            v_step += 1;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                if fast_delta_viol && accepted_since_reconcile > 0 {
                    accepted_since_reconcile = 0;
                    cur_viol = state.violation_score(model);
                    if best_is_current {
                        best_viol = cur_viol;
                    }
                }

                // Stall-triggered A1 split rescue: only split still-violating splittable units
                // once atomic 1-move/2-swap descent stalls (preserves full 2-swap mobility when
                // an atomic feasible state exists, while rescuing units that genuinely require
                // splitting).
                if cur_viol > EPSILON && !improved && model.has_splittable_units {
                    for &u in &movable {
                        if cur_viol <= EPSILON || time_exceeded(evaluations) {
                            break;
                        }
                        if !model.splittable[u] {
                            continue;
                        }
                        let Some(from_t) = state.unit_to_target[u] else {
                            continue;
                        };
                        state.unplace(model, u);
                        let v_without = if fast_delta_viol {
                            (cur_viol - state.delta_violation_place(model, u, from_t)).max(0.0)
                        } else {
                            state.violation_score(model)
                        };
                        if v_without + EPSILON < cur_viol
                            && let Some((parts, _)) = state.find_best_split(model, u)
                        {
                            state.place_split(model, u, parts);
                            let exact_v = state.violation_score(model);
                            if exact_v + EPSILON < cur_viol {
                                improved = true;
                            }
                            state.evaluate_dense(model, &mut cand_score);
                            let is_new_best = exact_v + EPSILON < best_viol
                                || ((exact_v - best_viol).abs() <= EPSILON
                                    && cmp_dense_lex(&cand_score, &best_viol_score)
                                        != Ordering::Greater);
                            if is_new_best {
                                best_viol = exact_v;
                                best_viol_score.copy_from_slice(&cand_score);
                                best_is_current = true;
                            } else if best_is_current {
                                let saved_parts = state.unplace_split(model, u);
                                state.place(model, u, from_t);
                                best_viol_state = Some(state.clone());
                                state.unplace(model, u);
                                if let Some(sp) = saved_parts {
                                    state.place_split(model, u, sp);
                                }
                                best_is_current = false;
                            }
                            cur_viol = exact_v;
                            cur_score.copy_from_slice(&cand_score);
                        } else {
                            state.place(model, u, from_t);
                        }
                    }
                }

                if !improved && !strict_repair_stalled && cur_viol > EPSILON {
                    strict_repair_stalled = true;
                } else if !improved && pass >= 20 {
                    break;
                }
            }

            if !best_is_current
                && let Some(best_st) = best_viol_state
            {
                state = best_st;
                cur_viol = state.violation_score(model);
            } else if fast_delta_viol && accepted_since_reconcile > 0 {
                cur_viol = state.violation_score(model);
            }

            // If Phase A0 force-placed unassigned units and we still have violations, restore
            // the valid partial placement.
            if cur_viol > EPSILON {
                if let Some(snapshot) = fallback_partial {
                    state = snapshot;
                    cur_viol = state.violation_score(model);
                } else if !time_exceeded(evaluations) {
                    // Infeasible Rebalance start could not be repaired atomically (e.g. an atomic
                    // unit exceeds every target's hard cap): fall back to a clean Greedy valid
                    // partial so we never return overloaded targets or last-resort flooding.
                    // Never overwrite `state` with an aborted timeout prefix when budget expires.
                    let mut g_budget = budget.clone();
                    if let Some(max_e) = g_budget.max_evaluations {
                        g_budget.max_evaluations = Some(max_e.saturating_sub(evaluations));
                    }
                    let mut greedy_state = model.initial_state_for_solving();
                    let (g_evals, _, g_budget_hit) = GreedyEngine::seed_state_with_budget(
                        model,
                        &mut greedy_state,
                        movable.clone(),
                        false,
                        Some(&g_budget),
                        Some(start),
                    );
                    evaluations += g_evals;
                    let g_placed = movable
                        .iter()
                        .filter(|&&u| greedy_state.is_unit_placed(u))
                        .count();
                    if greedy_state.violation_score(model) <= EPSILON
                        && (!g_budget_hit || g_placed == movable.len())
                    {
                        state = greedy_state;
                        cur_viol = 0.0;
                    }
                }
            }
            state.evaluate_dense(model, &mut cur_score);
        }

        // Phase A1: Indexed ejection repair (direct, 1-hop, 2-hop chain, 2-unit eviction, and
        // `Depend` provider-pull) for any still-unassigned movable units across all fleet sizes.
        // Solves tight `MaxDistinctGroups`, `Spread`, `Colocate`, `Depend`, and `Capacity`
        // deadlocks without any scale-gated brute-force DFS fallback.
        if cur_viol <= EPSILON && !movable.is_empty() && !time_exceeded(evaluations) {
            let mut still_unplaced: Vec<usize> = movable
                .iter()
                .copied()
                .filter(|&u| {
                    state.unit_to_target[u].is_none()
                        && !state.unit_splits.contains_key(&u)
                        && !model.eligible_targets_for(u).is_empty()
                })
                .collect();
            if !still_unplaced.is_empty() {
                still_unplaced.sort_by(|&a, &b| {
                    model.unit_priority[b]
                        .cmp(&model.unit_priority[a])
                        .then_with(|| model.sort_demand(b).total_cmp(&model.sort_demand(a)))
                        .then_with(|| a.cmp(&b))
                });
                let mut target_units: Vec<Vec<usize>> = vec![Vec::new(); model.num_targets()];
                for &u in &movable {
                    if let Some(t) = state.unit_to_target[u] {
                        target_units[t].push(u);
                    }
                }
                let move_in_index = |tu: &mut [Vec<usize>], unit: usize, old_t: usize, new_t: usize| {
                    if let Some(pos) = tu[old_t].iter().position(|&x| x == unit) {
                        tu[old_t].swap_remove(pos);
                    }
                    tu[new_t].push(unit);
                };

                // Multi-resource complementary shape-swap repair: when >= 2 capacity-constrained
                // resources exist, pair targets with complementary bottlenecks (e.g. RAM-starved
                // with spare CPU paired against CPU-starved with spare RAM) and perform 1-for-1 /
                // 1-for-0 hard-feasible swaps that increase combined minimum normalized slack, then
                // re-admit unassigned units in strict descending `unit_priority` order.
                if model.unit_target_demand.is_none()
                    && model.num_resources() >= 2
                    && !inner_exceeded(evaluations)
                {
                    let nr = model.num_resources();
                    let nt = model.num_targets();
                    let mut eff_lim = vec![f64::INFINITY; nt * nr];
                    let mut res_con = vec![false; nr];
                    for c in &model.constraints {
                        if let CompiledConstraint::Capacity {
                            resource_idx,
                            target_limits,
                            scope_key: None,
                            ..
                        } = c
                        {
                            res_con[*resource_idx] = true;
                            for (t, &lim) in target_limits.iter().enumerate() {
                                let slot = &mut eff_lim[t * nr + *resource_idx];
                                *slot = slot.min(lim);
                            }
                        }
                    }
                    let con_res: Vec<usize> = (0..nr).filter(|&r| res_con[r]).collect();
                    let mut active_targets: Vec<usize> =
                        (0..nt).filter(|&t| !model.drained[t]).collect();
                    if con_res.len() >= 2 && active_targets.len() >= 2 {
                        let mut inv_mean_cap = vec![1.0_f64; nr];
                        let at_f = active_targets.len() as f64;
                        for &r in &con_res {
                            let sum_c: f64 = active_targets
                                .iter()
                                .map(|&t| {
                                    let lim = eff_lim[t * nr + r];
                                    if lim.is_finite() {
                                        lim
                                    } else {
                                        model.target_capacity[t * nr + r]
                                    }
                                })
                                .sum();
                            let mean_c = sum_c / at_f;
                            if mean_c > EPSILON {
                                inv_mean_cap[r] = 1.0 / mean_c;
                            }
                        }
                        let mut touched_stamp = vec![0u32; nt];
                        let mut touched_list: Vec<usize> = Vec::with_capacity(nt);
                        let mut stamp: u32 = 0;

                        let slack_phi = |t: usize, used: &[f64]| -> (f64, usize) {
                            let mut min_s = f64::INFINITY;
                            let mut min_r = con_res[0];
                            for &r in &con_res {
                                let lim = eff_lim[t * nr + r];
                                if !lim.is_finite() {
                                    continue;
                                }
                                let s = (lim - used[t * nr + r]).max(0.0) * inv_mean_cap[r];
                                if s < min_s {
                                    min_s = s;
                                    min_r = r;
                                }
                            }
                            if !min_s.is_finite() {
                                min_s = 0.0;
                            }
                            (min_s * (1.0 + 0.05 * min_s), min_r)
                        };

                        let num_pairs_res = con_res.len() * (con_res.len() - 1) / 2;
                        for round in 0..16usize {
                            if still_unplaced.is_empty() || inner_exceeded(evaluations) {
                                break;
                            }
                            if round % 2 == 0 {
                                active_targets.sort_unstable_by(|&a, &b| {
                                    let (pa, ra) = slack_phi(a, &state.target_used);
                                    let (pb, rb) = slack_phi(b, &state.target_used);
                                    ra.cmp(&rb).then_with(|| pa.total_cmp(&pb))
                                });
                            } else {
                                let pair_idx = (round / 2) % num_pairs_res.max(1);
                                let mut ra = con_res[0];
                                let mut rb = con_res[1];
                                let mut idx_p = 0usize;
                                'find_pair: for i in 0..con_res.len() {
                                    for j in (i + 1)..con_res.len() {
                                        if idx_p == pair_idx {
                                            ra = con_res[i];
                                            rb = con_res[j];
                                            break 'find_pair;
                                        }
                                        idx_p += 1;
                                    }
                                }
                                active_targets.sort_unstable_by(|&a, &b| {
                                    let da = (eff_lim[a * nr + ra] - state.target_used[a * nr + ra])
                                        .max(0.0)
                                        * inv_mean_cap[ra]
                                        - (eff_lim[a * nr + rb] - state.target_used[a * nr + rb])
                                            .max(0.0)
                                            * inv_mean_cap[rb];
                                    let db = (eff_lim[b * nr + ra] - state.target_used[b * nr + ra])
                                        .max(0.0)
                                        * inv_mean_cap[ra]
                                        - (eff_lim[b * nr + rb] - state.target_used[b * nr + rb])
                                            .max(0.0)
                                            * inv_mean_cap[rb];
                                    da.total_cmp(&db)
                                });
                            }

                            stamp = stamp.wrapping_add(1);
                            if stamp == 0 {
                                touched_stamp.fill(0);
                                stamp = 1;
                            }
                            touched_list.clear();
                            let mut swaps_this_round = 0usize;
                            let m_act = active_targets.len();

                            for p in 0..(m_act / 2) {
                                if inner_exceeded(evaluations) {
                                    break;
                                }
                                let t1 = active_targets[p];
                                let t2 = active_targets[m_act - 1 - p];
                                if t1 == t2 {
                                    continue;
                                }
                                let (phi1, _) = slack_phi(t1, &state.target_used);
                                let (phi2, _) = slack_phi(t2, &state.target_used);
                                let mut best_phi = phi1 + phi2 + 1e-9;
                                let mut best_cand: Option<(Option<usize>, Option<usize>)> = None;

                                let n1 = target_units[t1].len().min(32);
                                let n2 = target_units[t2].len().min(32);
                                let off1 = if target_units[t1].len() > n1 {
                                    (round * 13 + p) % target_units[t1].len()
                                } else {
                                    0
                                };
                                let off2 = if target_units[t2].len() > n2 {
                                    (round * 17 + p) % target_units[t2].len()
                                } else {
                                    0
                                };

                                for i1 in 0..=n1 {
                                    let opt_a = if i1 < n1 {
                                        let u = target_units[t1][(off1 + i1) % target_units[t1].len()];
                                        if !model.is_statically_eligible(u, t2) {
                                            continue;
                                        }
                                        Some(u)
                                    } else {
                                        None
                                    };
                                    for i2 in 0..=n2 {
                                        if i1 == n1 && i2 == n2 {
                                            continue;
                                        }
                                        let opt_b = if i2 < n2 {
                                            let v = target_units[t2]
                                                [(off2 + i2) % target_units[t2].len()];
                                            if !model.is_statically_eligible(v, t1) {
                                                continue;
                                            }
                                            Some(v)
                                        } else {
                                            None
                                        };
                                        let mut min1 = f64::INFINITY;
                                        let mut min2 = f64::INFINITY;
                                        let mut fits_arith = true;
                                        for &r in &con_res {
                                            let l1 = eff_lim[t1 * nr + r];
                                            let l2 = eff_lim[t2 * nr + r];
                                            let da = opt_a.map_or(0.0, |u| model.unit_demand[u * nr + r]);
                                            let db = opt_b.map_or(0.0, |v| model.unit_demand[v * nr + r]);
                                            let f1 = l1 - (state.target_used[t1 * nr + r] - da + db);
                                            let f2 = l2 - (state.target_used[t2 * nr + r] - db + da);
                                            if f1 < -EPSILON || f2 < -EPSILON {
                                                fits_arith = false;
                                                break;
                                            }
                                            if l1.is_finite() {
                                                min1 = min1.min(f1.max(0.0) * inv_mean_cap[r]);
                                            }
                                            if l2.is_finite() {
                                                min2 = min2.min(f2.max(0.0) * inv_mean_cap[r]);
                                            }
                                        }
                                        if !fits_arith {
                                            continue;
                                        }
                                        let np1 = if min1.is_finite() {
                                            min1 * (1.0 + 0.05 * min1)
                                        } else {
                                            0.0
                                        };
                                        let np2 = if min2.is_finite() {
                                            min2 * (1.0 + 0.05 * min2)
                                        } else {
                                            0.0
                                        };
                                        if np1 + np2 > best_phi {
                                            best_phi = np1 + np2;
                                            best_cand = Some((opt_a, opt_b));
                                        }
                                    }
                                }

                                if let Some((opt_a, opt_b)) = best_cand {
                                    evaluations += 1;
                                    if let Some(a) = opt_a {
                                        state.unplace(model, a);
                                    }
                                    if let Some(b) = opt_b {
                                        state.unplace(model, b);
                                    }
                                    let leave_ok = opt_a
                                        .is_none_or(|a| state.can_leave_scope(model, a, t1, t2))
                                        && opt_b
                                            .is_none_or(|b| state.can_leave_scope(model, b, t2, t1));
                                    let mut ok = leave_ok;
                                    if ok && let Some(a) = opt_a {
                                        if state.fast_can_place(model, a, t2) {
                                            state.place(model, a, t2);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    if ok && let Some(b) = opt_b {
                                        if state.fast_can_place(model, b, t1) {
                                            state.place(model, b, t1);
                                        } else {
                                            ok = false;
                                            if let Some(a) = opt_a {
                                                state.unplace(model, a);
                                            }
                                        }
                                    }
                                    if ok
                                        && !model.depend_table_sizes.is_empty()
                                        && !state.depend_all_ok(model)
                                    {
                                        ok = false;
                                        if let Some(a) = opt_a {
                                            state.unplace(model, a);
                                        }
                                        if let Some(b) = opt_b {
                                            state.unplace(model, b);
                                        }
                                    }
                                    if ok {
                                        if let Some(a) = opt_a {
                                            move_in_index(&mut target_units, a, t1, t2);
                                        }
                                        if let Some(b) = opt_b {
                                            move_in_index(&mut target_units, b, t2, t1);
                                        }
                                        swaps_this_round += 1;
                                        for t_mark in [t1, t2] {
                                            if touched_stamp[t_mark] != stamp {
                                                touched_stamp[t_mark] = stamp;
                                                touched_list.push(t_mark);
                                            }
                                        }
                                    } else {
                                        if let Some(a) = opt_a {
                                            state.place(model, a, t1);
                                        }
                                        if let Some(b) = opt_b {
                                            state.place(model, b, t2);
                                        }
                                    }
                                }
                            }

                            // Re-admit unassigned units (strict descending priority) onto targets
                            // that just gained headroom.
                            let mut admitted_this_round = 0usize;
                            if !touched_list.is_empty() {
                                let mut next_unplaced = Vec::with_capacity(still_unplaced.len());
                                for &u in &still_unplaced {
                                    if inner_exceeded(evaluations) {
                                        next_unplaced.push(u);
                                        continue;
                                    }
                                    let mut placed = false;
                                    for &t in &touched_list {
                                        if !model.is_statically_eligible(u, t) {
                                            continue;
                                        }
                                        let mut fits_cap = true;
                                        for &r in &con_res {
                                            if state.target_used[t * nr + r]
                                                + model.unit_demand[u * nr + r]
                                                > eff_lim[t * nr + r] + EPSILON
                                            {
                                                fits_cap = false;
                                                break;
                                            }
                                        }
                                        if !fits_cap {
                                            continue;
                                        }
                                        evaluations += 1;
                                        if state.fast_can_place(model, u, t) {
                                            state.place(model, u, t);
                                            if model.depend_table_sizes.is_empty()
                                                || state.depend_all_ok(model)
                                            {
                                                target_units[t].push(u);
                                                placed = true;
                                                admitted_this_round += 1;
                                                break;
                                            }
                                            state.unplace(model, u);
                                        }
                                    }
                                    if !placed {
                                        next_unplaced.push(u);
                                    }
                                }
                                still_unplaced = next_unplaced;
                            }
                            if swaps_this_round == 0 && admitted_this_round == 0 {
                                break;
                            }
                        }
                    }
                }

                let mut changed = true;
                while changed && !still_unplaced.is_empty() && !time_exceeded(evaluations) {
                    changed = false;
                    let mut remaining = Vec::new();
                    for u in still_unplaced {
                        if time_exceeded(evaluations) {
                            remaining.push(u);
                            continue;
                        }
                        let elig_u = model.eligible_targets_for(u);

                        // 1. Direct feasible placement (a previous ejection may have opened a slot).
                        let mut placed_u = false;
                        for &t in elig_u {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            evaluations += 1;
                            if state.fast_can_place(model, u, t) {
                                state.place(model, u, t);
                                if model.depend_table_sizes.is_empty() || state.depend_all_ok(model)
                                {
                                    target_units[t].push(u);
                                    placed_u = true;
                                    changed = true;
                                    break;
                                }
                                state.unplace(model, u);
                            }
                        }
                        if placed_u {
                            continue;
                        }

                        // 2. 1-hop ejection: move one placed movable unit `v` off `t` to `t2`.
                        let mut commit_1hop: Option<(usize, usize, usize)> = None;
                        'eject1: for &t in elig_u.iter().take(64) {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            for &v in target_units[t].iter().take(64) {
                                if time_exceeded(evaluations) {
                                    break 'eject1;
                                }
                                if v == u {
                                    continue;
                                }
                                let elig_v = model.eligible_targets_for(v);
                                if elig_v.len() <= 1 {
                                    continue;
                                }
                                state.unplace(model, v);
                                // Exact fast pruning: if `u` cannot fit on `t` even with `v`
                                // removed, moving `v` elsewhere cannot unblock `u` (except Depend,
                                // which `fast_can_place_defer_depend` defers).
                                if !state.fast_can_place_defer_depend(model, u, t) {
                                    state.place(model, v, t);
                                    continue;
                                }
                                for &t2 in elig_v.iter().take(64) {
                                    if t2 == t {
                                        continue;
                                    }
                                    if time_exceeded(evaluations) {
                                        break;
                                    }
                                    evaluations += 1;
                                    if !state.can_leave_scope(model, v, t, t2)
                                        || !state.fast_can_place(model, v, t2)
                                    {
                                        continue;
                                    }
                                    state.place(model, v, t2);
                                    evaluations += 1;
                                    if state.fast_can_place(model, u, t) {
                                        state.place(model, u, t);
                                        if model.depend_table_sizes.is_empty()
                                            || state.depend_all_ok(model)
                                        {
                                            commit_1hop = Some((v, t, t2));
                                            break 'eject1;
                                        }
                                        state.unplace(model, u);
                                    }
                                    state.unplace(model, v);
                                }
                                state.place(model, v, t);
                            }
                        }
                        if let Some((v, t, t2)) = commit_1hop {
                            move_in_index(&mut target_units, v, t, t2);
                            target_units[t].push(u);
                            changed = true;
                            continue;
                        }

                        // 3. 2-hop ejection chain: `u -> t`, `v` off `t -> t2`, `w` off `t2 -> t3`.
                        let mut commit_2hop: Option<(usize, usize, usize, usize, usize)> = None;
                        'eject2: for &t in elig_u.iter().take(16) {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            for &v in target_units[t].iter().take(12) {
                                if time_exceeded(evaluations) {
                                    break 'eject2;
                                }
                                if v == u {
                                    continue;
                                }
                                let elig_v = model.eligible_targets_for(v);
                                if elig_v.len() <= 1 {
                                    continue;
                                }
                                state.unplace(model, v);
                                if !state.fast_can_place_defer_depend(model, u, t) {
                                    state.place(model, v, t);
                                    continue;
                                }
                                for &t2 in elig_v.iter().take(12) {
                                    if t2 == t || time_exceeded(evaluations) {
                                        continue;
                                    }
                                    if !state.can_leave_scope(model, v, t, t2) {
                                        continue;
                                    }
                                    for &w in target_units[t2].iter().take(12) {
                                        if time_exceeded(evaluations) {
                                            break;
                                        }
                                        if w == u || w == v {
                                            continue;
                                        }
                                        let elig_w = model.eligible_targets_for(w);
                                        if elig_w.len() <= 1 {
                                            continue;
                                        }
                                        state.unplace(model, w);
                                        if !state.fast_can_place_defer_depend(model, v, t2) {
                                            state.place(model, w, t2);
                                            continue;
                                        }
                                        for &t3 in elig_w.iter().take(16) {
                                            if t3 == t2 {
                                                continue;
                                            }
                                            if time_exceeded(evaluations) {
                                                break;
                                            }
                                            evaluations += 1;
                                            if !state.can_leave_scope(model, w, t2, t3)
                                                || !state.fast_can_place(model, w, t3)
                                            {
                                                continue;
                                            }
                                            state.place(model, w, t3);
                                            evaluations += 1;
                                            if state.fast_can_place(model, v, t2) {
                                                state.place(model, v, t2);
                                                evaluations += 1;
                                                if state.fast_can_place(model, u, t) {
                                                    state.place(model, u, t);
                                                    if model.depend_table_sizes.is_empty()
                                                        || state.depend_all_ok(model)
                                                    {
                                                        commit_2hop = Some((v, t, t2, w, t3));
                                                        break 'eject2;
                                                    }
                                                    state.unplace(model, u);
                                                }
                                                state.unplace(model, v);
                                            }
                                            state.unplace(model, w);
                                        }
                                        state.place(model, w, t2);
                                    }
                                }
                                state.place(model, v, t);
                            }
                        }
                        if let Some((v, t, t2, w, t3)) = commit_2hop {
                            move_in_index(&mut target_units, w, t2, t3);
                            move_in_index(&mut target_units, v, t, t2);
                            target_units[t].push(u);
                            changed = true;
                            continue;
                        }

                        // 4. 2-unit eviction from `t`: move two units `(v1, v2)` off `t` to `(t2, t3)`
                        //    (resolves MaxDistinctGroups multi-unit groups, Colocate, and big-unit Capacity).
                        let mut commit_evict2: Option<(usize, usize, usize, usize, usize)> = None;
                        'evict2: for &t in elig_u.iter().take(16) {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            let n_v = target_units[t].len().min(16);
                            if n_v < 2 {
                                continue;
                            }
                            for (i1, &v1) in target_units[t].iter().take(n_v).enumerate() {
                                if v1 == u || model.eligible_targets_for(v1).len() <= 1 {
                                    continue;
                                }
                                for &v2 in target_units[t].iter().take(n_v).skip(i1 + 1) {
                                    if time_exceeded(evaluations) {
                                        break 'evict2;
                                    }
                                    if v2 == u || model.eligible_targets_for(v2).len() <= 1 {
                                        continue;
                                    }
                                    state.unplace(model, v1);
                                    state.unplace(model, v2);
                                    if !state.fast_can_place_defer_depend(model, u, t) {
                                        state.place(model, v2, t);
                                        state.place(model, v1, t);
                                        continue;
                                    }
                                    let mut tried_t2 = 0usize;
                                    for &t2 in model.eligible_targets_for(v1).iter().take(16) {
                                        if t2 == t || tried_t2 >= 4 || time_exceeded(evaluations) {
                                            continue;
                                        }
                                        evaluations += 1;
                                        if !state.can_leave_scope(model, v1, t, t2)
                                            || !state.fast_can_place(model, v1, t2)
                                        {
                                            continue;
                                        }
                                        tried_t2 += 1;
                                        state.place(model, v1, t2);
                                        for &t3 in model.eligible_targets_for(v2).iter().take(16) {
                                            if t3 == t || time_exceeded(evaluations) {
                                                continue;
                                            }
                                            evaluations += 1;
                                            if !state.can_leave_scope(model, v2, t, t3)
                                                || !state.fast_can_place(model, v2, t3)
                                            {
                                                continue;
                                            }
                                            state.place(model, v2, t3);
                                            evaluations += 1;
                                            if state.fast_can_place(model, u, t) {
                                                state.place(model, u, t);
                                                if model.depend_table_sizes.is_empty()
                                                    || state.depend_all_ok(model)
                                                {
                                                    commit_evict2 = Some((v1, t, t2, v2, t3));
                                                    break 'evict2;
                                                }
                                                state.unplace(model, u);
                                            }
                                            state.unplace(model, v2);
                                        }
                                        state.unplace(model, v1);
                                    }
                                    state.place(model, v2, t);
                                    state.place(model, v1, t);
                                }
                            }
                        }
                        if let Some((v1, t, t2, v2, t3)) = commit_evict2 {
                            move_in_index(&mut target_units, v1, t, t2);
                            move_in_index(&mut target_units, v2, t, t3);
                            target_units[t].push(u);
                            changed = true;
                            continue;
                        }

                        // 4b. Whole-group eviction for `MaxDistinctGroups` (group size 3..=8 on `t`):
                        //     evicts all movable members of a single group off `t` at once to free
                        //     a distinct-group slot when 1- or 2-unit eviction cannot empty the group.
                        if !model.distinct_group_table_sizes.is_empty()
                            && !time_exceeded(evaluations)
                        {
                            let mut committed_grp: Option<(usize, Vec<(usize, usize)>)> = None;
                            'evict_grp: for &t in elig_u.iter().take(16) {
                                if time_exceeded(evaluations) {
                                    break;
                                }
                                if target_units[t].len() < 3 {
                                    continue;
                                }
                                for &ci in &model.non_quota_constraints {
                                    if let CompiledConstraint::MaxDistinctGroups {
                                        unit_group_id,
                                        target_loc_id,
                                        ..
                                    } = &model.constraints[ci]
                                        && target_loc_id[t].is_some()
                                    {
                                        let mut seen_groups: Vec<usize> = Vec::new();
                                        for &v in &target_units[t] {
                                            if let Some(gid) = unit_group_id[v]
                                                && !seen_groups.contains(&gid)
                                            {
                                                seen_groups.push(gid);
                                            }
                                        }
                                        for gid in seen_groups {
                                            if time_exceeded(evaluations) {
                                                break 'evict_grp;
                                            }
                                            let evict_list: Vec<usize> = target_units[t]
                                                .iter()
                                                .copied()
                                                .filter(|&v| {
                                                    v != u
                                                        && unit_group_id[v] == Some(gid)
                                                        && model.eligible_targets_for(v).len() > 1
                                                })
                                                .collect();
                                            if evict_list.len() < 3 || evict_list.len() > 8 {
                                                continue;
                                            }
                                            for &v in &evict_list {
                                                state.unplace(model, v);
                                            }
                                            if !state.fast_can_place_defer_depend(model, u, t) {
                                                for &v in &evict_list {
                                                    state.place(model, v, t);
                                                }
                                                continue;
                                            }
                                            let mut moved: Vec<(usize, usize)> =
                                                Vec::with_capacity(evict_list.len());
                                            for &v in &evict_list {
                                                let mut dst = None;
                                                for &t2 in model.eligible_targets_for(v).iter().take(16) {
                                                    if t2 == t {
                                                        continue;
                                                    }
                                                    evaluations += 1;
                                                    if state.can_leave_scope(model, v, t, t2)
                                                        && state.fast_can_place(model, v, t2)
                                                    {
                                                        dst = Some(t2);
                                                        break;
                                                    }
                                                }
                                                if let Some(t2) = dst {
                                                    state.place(model, v, t2);
                                                    moved.push((v, t2));
                                                } else {
                                                    break;
                                                }
                                            }
                                            if moved.len() == evict_list.len() {
                                                evaluations += 1;
                                                if state.fast_can_place(model, u, t) {
                                                    state.place(model, u, t);
                                                    if model.depend_table_sizes.is_empty()
                                                        || state.depend_all_ok(model)
                                                    {
                                                        committed_grp = Some((t, moved));
                                                        break 'evict_grp;
                                                    }
                                                    state.unplace(model, u);
                                                }
                                            }
                                            for &(v, _) in moved.iter().rev() {
                                                state.unplace(model, v);
                                            }
                                            for &v in &evict_list {
                                                state.place(model, v, t);
                                            }
                                        }
                                    }
                                }
                            }
                            if let Some((t, moved)) = committed_grp {
                                for (v, t2) in moved {
                                    move_in_index(&mut target_units, v, t, t2);
                                }
                                target_units[t].push(u);
                                changed = true;
                                continue;
                            }
                        }

                        // 4c. Whole-bucket relocation for `Colocate`: when `u`'s Colocate peers are
                        //     locked into an incompatible or full scope/target, relocate the entire
                        //     movable bucket together onto a fresh feasible location.
                        if !model.colocate_table_sizes.is_empty() && !time_exceeded(evaluations) {
                            let mut committed_coloc = None;
                            'reloc_coloc: for &ci in &model.non_quota_constraints {
                                if let CompiledConstraint::Colocate {
                                    unit_bucket_id,
                                    bucket_units,
                                    ..
                                } = &model.constraints[ci]
                                    && let Some(bid) = unit_bucket_id[u]
                                {
                                    let members: Vec<(usize, usize)> = bucket_units[bid]
                                        .iter()
                                        .copied()
                                        .filter_map(|v| {
                                            if v != u
                                                && is_movable[v]
                                                && let Some(vt) = state.unit_to_target[v]
                                            {
                                                Some((v, vt))
                                            } else {
                                                None
                                            }
                                        })
                                        .collect();
                                    if members.is_empty() || members.len() > 12 {
                                        continue;
                                    }
                                    for &(v, _) in &members {
                                        state.unplace(model, v);
                                    }
                                    for &t in elig_u.iter().take(16) {
                                        if time_exceeded(evaluations) {
                                            break;
                                        }
                                        evaluations += 1;
                                        if !state.fast_can_place_defer_depend(model, u, t) {
                                            continue;
                                        }
                                        state.place(model, u, t);
                                        let mut moved: Vec<(usize, usize, usize)> =
                                            Vec::with_capacity(members.len());
                                        for &(v, v_old) in &members {
                                            let mut dst = None;
                                            for &t2 in model.eligible_targets_for(v).iter().take(32)
                                            {
                                                evaluations += 1;
                                                if state.can_leave_scope(model, v, v_old, t2)
                                                    && state.fast_can_place(model, v, t2)
                                                {
                                                    dst = Some(t2);
                                                    break;
                                                }
                                            }
                                            if let Some(t2) = dst {
                                                state.place(model, v, t2);
                                                moved.push((v, v_old, t2));
                                            } else {
                                                break;
                                            }
                                        }
                                        if moved.len() == members.len()
                                            && (model.depend_table_sizes.is_empty()
                                                || state.depend_all_ok(model))
                                        {
                                            committed_coloc = Some((t, moved));
                                            break 'reloc_coloc;
                                        }
                                        for &(v, _, _) in moved.iter().rev() {
                                            state.unplace(model, v);
                                        }
                                        state.unplace(model, u);
                                    }
                                    for &(v, v_old) in &members {
                                        state.place(model, v, v_old);
                                    }
                                }
                            }
                            if let Some((t, moved)) = committed_coloc {
                                for (v, v_old, t2) in moved {
                                    move_in_index(&mut target_units, v, v_old, t2);
                                }
                                target_units[t].push(u);
                                changed = true;
                                continue;
                            }
                        }

                        // 5. Depend provider-pull: if `u` fits on `t` modulo `Depend`, try moving
                        //    a movable provider unit `v` into `t`'s scope to unlock `u -> t`.
                        if !model.depend_table_sizes.is_empty() && !time_exceeded(evaluations) {
                            let mut commit_dep: Option<(usize, usize, usize, usize)> = None;
                            'dep_pull: for &t in elig_u.iter().take(16) {
                                if time_exceeded(evaluations) {
                                    break;
                                }
                                if !state.fast_can_place_defer_depend(model, u, t) {
                                    continue;
                                }
                                // Find a missing dependency group for `u` on `t` and try pulling a provider.
                                for &ci in &model.non_quota_constraints {
                                    if let CompiledConstraint::Depend {
                                        depend_idx,
                                        unit_group_id,
                                        target_scope_id,
                                        num_scopes,
                                        deps_of,
                                        ..
                                    } = &model.constraints[ci]
                                        && let Some(g) = unit_group_id[u]
                                        && !deps_of[g].is_empty()
                                        && let Some(t_scope) = target_scope_id[t]
                                    {
                                        let missing_g = deps_of[g].iter().copied().find(|&dg| {
                                            state.depend_counts[*depend_idx]
                                                [dg * *num_scopes + t_scope]
                                                == 0
                                        });
                                        let Some(req_g) = missing_g else {
                                            continue;
                                        };
                                        for &v in movable.iter().take(512) {
                                            if time_exceeded(evaluations) {
                                                break 'dep_pull;
                                            }
                                            if v == u || unit_group_id[v] != Some(req_g) {
                                                continue;
                                            }
                                            let Some(v_old) = state.unit_to_target[v] else {
                                                continue;
                                            };
                                            if target_scope_id[v_old] == Some(t_scope) {
                                                continue;
                                            }
                                            state.unplace(model, v);
                                            for &t2 in model.eligible_targets_for(v).iter().take(32)
                                            {
                                                if target_scope_id[t2] != Some(t_scope) {
                                                    continue;
                                                }
                                                evaluations += 1;
                                                if !state.can_leave_scope(model, v, v_old, t2)
                                                    || !state.fast_can_place(model, v, t2)
                                                {
                                                    continue;
                                                }
                                                state.place(model, v, t2);
                                                evaluations += 1;
                                                if state.fast_can_place(model, u, t) {
                                                    state.place(model, u, t);
                                                    if state.depend_all_ok(model) {
                                                        commit_dep = Some((v, v_old, t2, t));
                                                        break 'dep_pull;
                                                    }
                                                    state.unplace(model, u);
                                                }
                                                state.unplace(model, v);
                                            }
                                            state.place(model, v, v_old);
                                        }
                                    }
                                }
                            }
                            if let Some((v, v_old, t2, t)) = commit_dep {
                                move_in_index(&mut target_units, v, v_old, t2);
                                target_units[t].push(u);
                                changed = true;
                                continue;
                            }
                        }

                        remaining.push(u);
                    }
                    still_unplaced = remaining;
                }
                state.evaluate_dense(model, &mut cur_score);
            }
        }

        // Phase A1b: Tier-0 `LastResort` spillover admission repair — when units spilled onto a
        // `last_resort` target while primary targets exist, consolidate/align primary-host free
        // capacity via complementary shape-swaps and 1-out/k-in trades to pull spillover units
        // onto primary hosts (strictly honoring `unit_priority`, hard constraints, and monotonic
        // lexicographic improvement).
        if cur_viol <= EPSILON
            && !movable.is_empty()
            && model.unit_target_demand.is_none()
            && !inner_exceeded(evaluations)
            && let Some(lr_pen) = model.goals.iter().find_map(|g| match &g.kind {
                CompiledGoalKind::LastResort { target_penalties }
                    if g.tier_idx == 0 && g.weight > 0.0 =>
                {
                    Some(target_penalties.as_slice())
                }
                _ => None,
            })
        {
            let nt = model.num_targets();
            let nr = model.num_resources();
            let mut primary_targets: Vec<usize> = (0..nt)
                .filter(|&t| !model.drained[t] && lr_pen[t] <= EPSILON)
                .collect();
            let mut spillover: Vec<usize> = movable
                .iter()
                .copied()
                .filter(|&u| state.unit_to_target[u].is_some_and(|t| lr_pen[t] > EPSILON))
                .collect();

            if !primary_targets.is_empty() && !spillover.is_empty() && nr > 0 {
                let mut eff_lim = vec![f64::INFINITY; nt * nr];
                let mut res_con = vec![false; nr];
                for c in &model.constraints {
                    if let CompiledConstraint::Capacity {
                        resource_idx,
                        target_limits,
                        scope_key: None,
                        ..
                    } = c
                    {
                        res_con[*resource_idx] = true;
                        for (t, &lim) in target_limits.iter().enumerate() {
                            let slot = &mut eff_lim[t * nr + *resource_idx];
                            *slot = slot.min(lim);
                        }
                    }
                }
                let con_res: Vec<usize> = (0..nr).filter(|&r| res_con[r]).collect();
                if !con_res.is_empty() {
                    let snapshot = state.clone();
                    spillover.sort_by(|&a, &b| {
                        let pa = state.unit_to_target[a].map_or(0.0, |t| lr_pen[t]);
                        let pb = state.unit_to_target[b].map_or(0.0, |t| lr_pen[t]);
                        model.unit_priority[b]
                            .cmp(&model.unit_priority[a])
                            .then_with(|| pb.total_cmp(&pa))
                            .then_with(|| model.sort_demand(a).total_cmp(&model.sort_demand(b)))
                            .then_with(|| a.cmp(&b))
                    });

                    let mut target_units: Vec<Vec<usize>> = vec![Vec::new(); nt];
                    for &u in &movable {
                        if let Some(t) = state.unit_to_target[u]
                            && lr_pen[t] <= EPSILON
                        {
                            target_units[t].push(u);
                        }
                    }
                    let move_in_primary =
                        |tu: &mut [Vec<usize>], unit: usize, old_t: usize, new_t: usize| {
                            if let Some(pos) = tu[old_t].iter().position(|&x| x == unit) {
                                tu[old_t].swap_remove(pos);
                            }
                            tu[new_t].push(unit);
                        };

                    let mut inv_mean_cap = vec![1.0_f64; nr];
                    let pt_f = primary_targets.len() as f64;
                    for &r in &con_res {
                        let sum_c: f64 = primary_targets
                            .iter()
                            .map(|&t| {
                                let lim = eff_lim[t * nr + r];
                                if lim.is_finite() {
                                    lim
                                } else {
                                    model.target_capacity[t * nr + r]
                                }
                            })
                            .sum();
                        let mean_c = sum_c / pt_f;
                        if mean_c > EPSILON {
                            inv_mean_cap[r] = 1.0 / mean_c;
                        }
                    }

                    let mut touched_stamp = vec![0u32; nt];
                    let mut touched_list: Vec<usize> = Vec::with_capacity(nt);
                    let mut stamp: u32 = 0;

                    let slack_phi = |t: usize, used: &[f64]| -> (f64, usize) {
                        let mut min_s = f64::INFINITY;
                        let mut min_r = con_res[0];
                        for &r in &con_res {
                            let lim = eff_lim[t * nr + r];
                            if !lim.is_finite() {
                                continue;
                            }
                            let s = (lim - used[t * nr + r]).max(0.0) * inv_mean_cap[r];
                            if s < min_s {
                                min_s = s;
                                min_r = r;
                            }
                        }
                        if !min_s.is_finite() {
                            min_s = 0.0;
                        }
                        (min_s * (1.0 + 0.1 * min_s), min_r)
                    };

                    let num_pairs_res = if con_res.len() >= 2 {
                        con_res.len() * (con_res.len() - 1) / 2
                    } else {
                        0
                    };
                    let mut total_admitted = 0usize;

                    for round in 0..24usize {
                        if spillover.is_empty() || inner_exceeded(evaluations) {
                            break;
                        }
                        stamp = stamp.wrapping_add(1);
                        if stamp == 0 {
                            touched_stamp.fill(0);
                            stamp = 1;
                        }
                        touched_list.clear();
                        let mut swaps_this_round = 0usize;
                        let mut admitted_this_round = 0usize;

                        // 1. Complementary primary-host shape-swaps to concentrate & align slack.
                        if con_res.len() >= 2 && primary_targets.len() >= 2 {
                            if round % 3 == 0 {
                                primary_targets.sort_unstable_by(|&a, &b| {
                                    let (pa, ra) = slack_phi(a, &state.target_used);
                                    let (pb, rb) = slack_phi(b, &state.target_used);
                                    ra.cmp(&rb).then_with(|| pa.total_cmp(&pb))
                                });
                            } else if round % 3 == 1 {
                                let pair_idx = (round / 3) % num_pairs_res.max(1);
                                let mut ra = con_res[0];
                                let mut rb = con_res[1];
                                let mut idx_p = 0usize;
                                'find_lr_pair: for i in 0..con_res.len() {
                                    for j in (i + 1)..con_res.len() {
                                        if idx_p == pair_idx {
                                            ra = con_res[i];
                                            rb = con_res[j];
                                            break 'find_lr_pair;
                                        }
                                        idx_p += 1;
                                    }
                                }
                                primary_targets.sort_unstable_by(|&a, &b| {
                                    let da = (eff_lim[a * nr + ra] - state.target_used[a * nr + ra])
                                        .max(0.0)
                                        * inv_mean_cap[ra]
                                        - (eff_lim[a * nr + rb] - state.target_used[a * nr + rb])
                                            .max(0.0)
                                            * inv_mean_cap[rb];
                                    let db = (eff_lim[b * nr + ra] - state.target_used[b * nr + ra])
                                        .max(0.0)
                                        * inv_mean_cap[ra]
                                        - (eff_lim[b * nr + rb] - state.target_used[b * nr + rb])
                                            .max(0.0)
                                            * inv_mean_cap[rb];
                                    da.total_cmp(&db)
                                });
                            } else {
                                primary_targets.sort_unstable_by(|&a, &b| {
                                    let (pa, _) = slack_phi(a, &state.target_used);
                                    let (pb, _) = slack_phi(b, &state.target_used);
                                    pa.total_cmp(&pb)
                                });
                            }

                            let m_act = primary_targets.len();
                            for p in 0..(m_act / 2) {
                                if inner_exceeded(evaluations) {
                                    break;
                                }
                                let t1 = primary_targets[p];
                                let t2 = primary_targets[m_act - 1 - p];
                                if t1 == t2 {
                                    continue;
                                }
                                let (phi1, _) = slack_phi(t1, &state.target_used);
                                let (phi2, _) = slack_phi(t2, &state.target_used);
                                let mut best_phi = phi1 + phi2 + 1e-9;
                                let mut best_cand: Option<(Option<usize>, Option<usize>)> = None;

                                let n1 = target_units[t1].len().min(32);
                                let n2 = target_units[t2].len().min(32);
                                let off1 = if target_units[t1].len() > n1 {
                                    (round * 13 + p) % target_units[t1].len()
                                } else {
                                    0
                                };
                                let off2 = if target_units[t2].len() > n2 {
                                    (round * 17 + p) % target_units[t2].len()
                                } else {
                                    0
                                };

                                for i1 in 0..=n1 {
                                    let opt_a = if i1 < n1 {
                                        let u =
                                            target_units[t1][(off1 + i1) % target_units[t1].len()];
                                        if !model.is_statically_eligible(u, t2) {
                                            continue;
                                        }
                                        Some(u)
                                    } else {
                                        None
                                    };
                                    for i2 in 0..=n2 {
                                        if i1 == n1 && i2 == n2 {
                                            continue;
                                        }
                                        let opt_b = if i2 < n2 {
                                            let v = target_units[t2]
                                                [(off2 + i2) % target_units[t2].len()];
                                            if !model.is_statically_eligible(v, t1) {
                                                continue;
                                            }
                                            Some(v)
                                        } else {
                                            None
                                        };
                                        let mut min1 = f64::INFINITY;
                                        let mut min2 = f64::INFINITY;
                                        let mut fits_arith = true;
                                        for &r in &con_res {
                                            let l1 = eff_lim[t1 * nr + r];
                                            let l2 = eff_lim[t2 * nr + r];
                                            let da =
                                                opt_a.map_or(0.0, |u| model.unit_demand[u * nr + r]);
                                            let db =
                                                opt_b.map_or(0.0, |v| model.unit_demand[v * nr + r]);
                                            let f1 =
                                                l1 - (state.target_used[t1 * nr + r] - da + db);
                                            let f2 =
                                                l2 - (state.target_used[t2 * nr + r] - db + da);
                                            if f1 < -EPSILON || f2 < -EPSILON {
                                                fits_arith = false;
                                                break;
                                            }
                                            if l1.is_finite() {
                                                min1 = min1.min(f1.max(0.0) * inv_mean_cap[r]);
                                            }
                                            if l2.is_finite() {
                                                min2 = min2.min(f2.max(0.0) * inv_mean_cap[r]);
                                            }
                                        }
                                        if !fits_arith {
                                            continue;
                                        }
                                        let np1 = if min1.is_finite() {
                                            min1 * (1.0 + 0.1 * min1)
                                        } else {
                                            0.0
                                        };
                                        let np2 = if min2.is_finite() {
                                            min2 * (1.0 + 0.1 * min2)
                                        } else {
                                            0.0
                                        };
                                        if np1 + np2 > best_phi {
                                            best_phi = np1 + np2;
                                            best_cand = Some((opt_a, opt_b));
                                        }
                                    }
                                }

                                if let Some((opt_a, opt_b)) = best_cand {
                                    evaluations += 1;
                                    if let Some(a) = opt_a {
                                        state.unplace(model, a);
                                    }
                                    if let Some(b) = opt_b {
                                        state.unplace(model, b);
                                    }
                                    let leave_ok = opt_a
                                        .is_none_or(|a| state.can_leave_scope(model, a, t1, t2))
                                        && opt_b
                                            .is_none_or(|b| state.can_leave_scope(model, b, t2, t1));
                                    let mut ok = leave_ok;
                                    if ok && let Some(a) = opt_a {
                                        if state.fast_can_place(model, a, t2) {
                                            state.place(model, a, t2);
                                        } else {
                                            ok = false;
                                        }
                                    }
                                    if ok && let Some(b) = opt_b {
                                        if state.fast_can_place(model, b, t1) {
                                            state.place(model, b, t1);
                                        } else {
                                            ok = false;
                                            if let Some(a) = opt_a {
                                                state.unplace(model, a);
                                            }
                                        }
                                    }
                                    if ok
                                        && !model.depend_table_sizes.is_empty()
                                        && !state.depend_all_ok(model)
                                    {
                                        ok = false;
                                        if let Some(a) = opt_a {
                                            state.unplace(model, a);
                                        }
                                        if let Some(b) = opt_b {
                                            state.unplace(model, b);
                                        }
                                    }
                                    if ok {
                                        if let Some(a) = opt_a {
                                            move_in_primary(&mut target_units, a, t1, t2);
                                        }
                                        if let Some(b) = opt_b {
                                            move_in_primary(&mut target_units, b, t2, t1);
                                        }
                                        swaps_this_round += 1;
                                        for t_mark in [t1, t2] {
                                            if touched_stamp[t_mark] != stamp {
                                                touched_stamp[t_mark] = stamp;
                                                touched_list.push(t_mark);
                                            }
                                        }
                                    } else {
                                        if let Some(a) = opt_a {
                                            state.place(model, a, t1);
                                        }
                                        if let Some(b) = opt_b {
                                            state.place(model, b, t2);
                                        }
                                    }
                                }
                            }
                        }

                        // 2. Direct spillover pull onto touched primary targets (all primary on round 0).
                        let scan_targets: &[usize] = if round == 0 {
                            &primary_targets
                        } else {
                            &touched_list
                        };
                        if !scan_targets.is_empty() {
                            let mut next_spill = Vec::with_capacity(spillover.len());
                            for &u in &spillover {
                                if inner_exceeded(evaluations) {
                                    next_spill.push(u);
                                    continue;
                                }
                                let Some(from_lr) = state.unit_to_target[u] else {
                                    continue;
                                };
                                let mut best_t: Option<(usize, f64)> = None;
                                for &t in scan_targets {
                                    if !model.is_statically_eligible(u, t) {
                                        continue;
                                    }
                                    let mut fits_cap = true;
                                    let mut min_after = f64::INFINITY;
                                    for &r in &con_res {
                                        let lim = eff_lim[t * nr + r];
                                        let rem = lim
                                            - (state.target_used[t * nr + r]
                                                + model.unit_demand[u * nr + r]);
                                        if rem < -EPSILON {
                                            fits_cap = false;
                                            break;
                                        }
                                        if lim.is_finite() {
                                            min_after = min_after.min(rem.max(0.0) * inv_mean_cap[r]);
                                        }
                                    }
                                    if !fits_cap {
                                        continue;
                                    }
                                    let (phi_before, _) = slack_phi(t, &state.target_used);
                                    let loss = phi_before
                                        - if min_after.is_finite() {
                                            min_after * (1.0 + 0.1 * min_after)
                                        } else {
                                            0.0
                                        };
                                    if best_t.is_none_or(|(_, bl)| loss < bl) {
                                        best_t = Some((t, loss));
                                    }
                                }
                                let mut moved = false;
                                if let Some((t, _)) = best_t {
                                    evaluations += 1;
                                    state.unplace(model, u);
                                    if state.can_leave_scope(model, u, from_lr, t)
                                        && state.fast_can_place(model, u, t)
                                    {
                                        state.place(model, u, t);
                                        if model.depend_table_sizes.is_empty()
                                            || state.depend_all_ok(model)
                                        {
                                            target_units[t].push(u);
                                            admitted_this_round += 1;
                                            total_admitted += 1;
                                            moved = true;
                                        } else {
                                            state.unplace(model, u);
                                            state.place(model, u, from_lr);
                                        }
                                    } else {
                                        state.place(model, u, from_lr);
                                    }
                                }
                                if !moved {
                                    next_spill.push(u);
                                }
                            }
                            spillover = next_spill;
                        }

                        // 3. 1-out / k-in trade: evict 1 large resident from a primary host to
                        //    last_resort whenever >= 2 spillover units of >= priority fit in its
                        //    place and strictly reduce total Tier-0 LastResort penalty.
                        if spillover.len() >= 2 && !inner_exceeded(evaluations) {
                            let min_spill_dem = model.sort_demand(spillover[0]);
                            let mut traded_any = false;
                            for &t in &primary_targets {
                                if spillover.len() < 2 || inner_exceeded(evaluations) {
                                    break;
                                }
                                // Find the largest resident on `t` that could be displaced to last_resort.
                                let Some((v_pos, &v)) = target_units[t]
                                    .iter()
                                    .enumerate()
                                    .max_by(|(_, a), (_, b)| {
                                        model.sort_demand(**a).total_cmp(&model.sort_demand(**b))
                                    })
                                else {
                                    continue;
                                };
                                if model.sort_demand(v) <= 1.25 * min_spill_dem {
                                    continue;
                                }
                                let Some(t_lr) = state.unit_to_target[spillover[0]] else {
                                    continue;
                                };
                                if !model.is_statically_eligible(v, t_lr) {
                                    continue;
                                }
                                // Quick check: collect up to 4 candidate spillover units of >= priority
                                // that fit arithmetically into `t` once `v` is removed.
                                let mut cand_admit: Vec<(usize, usize)> = Vec::new();
                                let mut added_dem = vec![0.0_f64; nr];
                                let mut saved_pen = 0.0_f64;
                                for (si, &u) in spillover.iter().take(64).enumerate() {
                                    if model.unit_priority[u] < model.unit_priority[v]
                                        || !model.is_statically_eligible(u, t)
                                    {
                                        continue;
                                    }
                                    let mut fits = true;
                                    for &r in &con_res {
                                        if state.target_used[t * nr + r]
                                            - model.unit_demand[v * nr + r]
                                            + added_dem[r]
                                            + model.unit_demand[u * nr + r]
                                            > eff_lim[t * nr + r] + EPSILON
                                        {
                                            fits = false;
                                            break;
                                        }
                                    }
                                    if fits {
                                        for &r in &con_res {
                                            added_dem[r] += model.unit_demand[u * nr + r];
                                        }
                                        saved_pen +=
                                            state.unit_to_target[u].map_or(0.0, |lt| lr_pen[lt]);
                                        cand_admit.push((si, u));
                                        if cand_admit.len() >= 4 {
                                            break;
                                        }
                                    }
                                }
                                if cand_admit.len() < 2 || saved_pen <= lr_pen[t_lr] + EPSILON {
                                    continue;
                                }

                                // Attempt exact hard-feasible commit of v -> t_lr and cand_admit -> t.
                                evaluations += 1;
                                state.unplace(model, v);
                                if !state.can_leave_scope(model, v, t, t_lr)
                                    || !state.fast_can_place(model, v, t_lr)
                                {
                                    state.place(model, v, t);
                                    continue;
                                }
                                state.place(model, v, t_lr);

                                let mut placed_cands: Vec<(usize, usize, usize)> = Vec::new();
                                let mut actual_saved = 0.0_f64;
                                for &(si, u) in &cand_admit {
                                    let Some(from_lr) = state.unit_to_target[u] else {
                                        continue;
                                    };
                                    state.unplace(model, u);
                                    if state.can_leave_scope(model, u, from_lr, t)
                                        && state.fast_can_place(model, u, t)
                                    {
                                        state.place(model, u, t);
                                        actual_saved += lr_pen[from_lr];
                                        placed_cands.push((si, u, from_lr));
                                    } else {
                                        state.place(model, u, from_lr);
                                    }
                                }

                                let trade_ok = placed_cands.len() >= 2
                                    && actual_saved > lr_pen[t_lr] + EPSILON
                                    && (model.depend_table_sizes.is_empty()
                                        || state.depend_all_ok(model));
                                if trade_ok {
                                    target_units[t].swap_remove(v_pos);
                                    for &(_, u, _) in &placed_cands {
                                        target_units[t].push(u);
                                    }
                                    // Remove admitted units from `spillover` (reverse index order) and append `v`.
                                    for &(si, _, _) in placed_cands.iter().rev() {
                                        spillover.swap_remove(si);
                                    }
                                    spillover.push(v);
                                    spillover.sort_by(|&a, &b| {
                                        let pa = state.unit_to_target[a].map_or(0.0, |lt| lr_pen[lt]);
                                        let pb = state.unit_to_target[b].map_or(0.0, |lt| lr_pen[lt]);
                                        model.unit_priority[b]
                                            .cmp(&model.unit_priority[a])
                                            .then_with(|| pb.total_cmp(&pa))
                                            .then_with(|| {
                                                model.sort_demand(a).total_cmp(&model.sort_demand(b))
                                            })
                                            .then_with(|| a.cmp(&b))
                                    });
                                    admitted_this_round += placed_cands.len() - 1;
                                    total_admitted += placed_cands.len() - 1;
                                    traded_any = true;
                                } else {
                                    for &(_, u, from_lr) in placed_cands.iter().rev() {
                                        state.unplace(model, u);
                                        state.place(model, u, from_lr);
                                    }
                                    state.unplace(model, v);
                                    state.place(model, v, t);
                                }
                            }
                            if traded_any {
                                swaps_this_round += 1;
                            }
                        }

                        if swaps_this_round == 0 && admitted_this_round == 0 {
                            break;
                        }
                    }

                    if total_admitted > 0 {
                        state.evaluate_dense(model, &mut cand_score);
                        if cmp_dense_lex(&cand_score, &cur_score) == Ordering::Less {
                            cur_score.copy_from_slice(&cand_score);
                        } else {
                            state = snapshot;
                        }
                    } else {
                        state = snapshot;
                    }
                }
            }
        }

        // Phase A2: Objective-aware splitting pass — evaluate splitting splittable units that are
        // currently placed atomically whenever splitting strictly improves the tiered objective
        // (e.g. eliminating soft_capacity or quota_overage penalties).
        if cur_viol <= EPSILON && model.has_splittable_units && !movable.is_empty() {
            for &u in &movable {
                if time_exceeded(evaluations) {
                    break;
                }
                if !model.splittable[u] {
                    continue;
                }
                let Some(from_t) = state.unit_to_target[u] else {
                    continue;
                };
                state.unplace(model, u);
                let mut committed = false;
                if let Some((parts, _)) = state.find_best_split(model, u) {
                    evaluations += 1;
                    state.place_split(model, u, parts);
                    let dep_ok = model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                    if dep_ok {
                        state.evaluate_dense(model, &mut cand_score);
                        if cmp_dense_lex(&cand_score, &cur_score) == Ordering::Less {
                            cur_score.copy_from_slice(&cand_score);
                            committed = true;
                        } else {
                            state.unplace_split(model, u);
                        }
                    } else {
                        state.unplace_split(model, u);
                    }
                }
                if !committed {
                    state.place(model, u, from_t);
                }
            }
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
                        if inner_exceeded(evaluations) {
                            break;
                        }
                        if t == from_t {
                            continue;
                        }
                        evaluations += 1;
                        if !state.can_leave_scope(model, u, from_t, t)
                            || !state.fast_can_place(model, u, t)
                        {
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
            // After Phase B 1-moves, try un-splitting any currently-split unit (coalescing back
            // to `initial_assignment` also reclaims 1 move of churn budget).
            if model.has_splittable_units && !state.unit_splits.is_empty() {
                for &u in &movable {
                    if time_exceeded(evaluations) {
                        break;
                    }
                    if !state.unit_splits.contains_key(&u) {
                        continue;
                    }
                    let Some(old_parts) = state.unplace_split(model, u) else {
                        continue;
                    };
                    let mut best_atomic: Option<usize> = None;
                    best_score.copy_from_slice(&cur_score);
                    for &t in model.eligible_targets_for(u) {
                        if inner_exceeded(evaluations) {
                            break;
                        }
                        evaluations += 1;
                        if !state.fast_can_place(model, u, t) {
                            continue;
                        }
                        if !model.depend_table_sizes.is_empty() || model.has_non_separable_goals {
                            state.place(model, u, t);
                            let dep_ok =
                                model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                            if dep_ok {
                                state.evaluate_dense(model, &mut cand_score);
                            }
                            state.unplace(model, u);
                            if !dep_ok {
                                continue;
                            }
                        } else {
                            state.delta_place_separable(model, u, t, &mut delta_buf);
                            for idx in 0..num_tiers {
                                cand_score[idx] = state.separable_scores[idx] + delta_buf[idx];
                            }
                        }
                        if cmp_dense_lex(&cand_score, &best_score) == Ordering::Less {
                            best_score.copy_from_slice(&cand_score);
                            best_atomic = Some(t);
                        }
                    }
                    if let Some(t) = best_atomic {
                        state.place(model, u, t);
                        cur_score.copy_from_slice(&best_score);
                    } else {
                        state.place_split(model, u, old_parts);
                    }
                }
            }
        }

        if !movable.is_empty() && cur_viol <= EPSILON {
            // Phase C: General incremental 1-Move + 2-Swap hill-climbing passes.
            // Smoothly scale pass cap and target sample size with fleet size (no cliff at 20k);
            // `time_exceeded` governs wall-clock / evaluation budgets throughout.
            let max_passes = if movable.len() <= 5_000 {
                200
            } else {
                ((200 * 5_000) / movable.len()).clamp(20, 200)
            };
            let target_sample = if movable.len() <= 10_000 {
                128
            } else {
                ((128 * 10_000) / movable.len()).clamp(24, 128)
            };
            let allow_2swap = small_churn_cap.is_none_or(|k| k >= 2);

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
                        if inner_exceeded(evaluations) {
                            break;
                        }
                        let t = if elig.len() <= target_sample {
                            elig[k]
                        } else {
                            elig[rng.range(elig.len())]
                        };
                        if t == from_t {
                            continue;
                        }
                        evaluations += 1;
                        if !state.can_leave_scope(model, u, from_t, t)
                            || !state.fast_can_place(model, u, t)
                        {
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
                if allow_2swap && movable.len() >= 2 {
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
                                if state.depend_all_ok(model) {
                                    true
                                } else {
                                    state.unplace(model, u2);
                                    state.unplace(model, u1);
                                    false
                                }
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

                // Split-unit optimization sweep (un-split to atomic, re-split to better targets/weights,
                // then atomic-to-split if anything in the pass changed). Zero overhead when no units are splittable.
                if model.has_splittable_units {
                    // 1. Un-split / re-split for currently-split movable units.
                    for &u in &movable {
                        if time_exceeded(evaluations) {
                            break;
                        }
                        if !model.splittable[u] || !state.unit_splits.contains_key(&u) {
                            continue;
                        }
                        let Some(old_parts) = state.unplace_split(model, u) else {
                            continue;
                        };
                        let mut best_atomic: Option<usize> = None;
                        best_score.copy_from_slice(&cur_score);

                        // Try un-splitting (coalescing onto a single atomic target).
                        // When sampling, deterministically probe `initial_assignment[u]` and
                        // `old_parts` targets first so home/split targets are never missed.
                        let elig = model.eligible_targets_for(u);
                        let eval_atomic_cand = |t: usize,
                                                    state: &mut AssignmentState,
                                                    best_score: &mut [f64],
                                                    best_atomic: &mut Option<usize>,
                                                    cand_score: &mut [f64],
                                                    delta_buf: &mut [f64],
                                                    evaluations: &mut u64| {
                            *evaluations += 1;
                            if !state.fast_can_place(model, u, t) {
                                return;
                            }
                            if !model.depend_table_sizes.is_empty() || model.has_non_separable_goals
                            {
                                state.place(model, u, t);
                                let dep_ok = model.depend_table_sizes.is_empty()
                                    || state.depend_all_ok(model);
                                if dep_ok {
                                    state.evaluate_dense(model, cand_score);
                                }
                                state.unplace(model, u);
                                if !dep_ok {
                                    return;
                                }
                            } else {
                                state.delta_place_separable(model, u, t, delta_buf);
                                for idx in 0..num_tiers {
                                    cand_score[idx] = state.separable_scores[idx] + delta_buf[idx];
                                }
                            }
                            if cmp_dense_lex(cand_score, best_score) == Ordering::Less {
                                best_score.copy_from_slice(cand_score);
                                *best_atomic = Some(t);
                            }
                        };

                        if elig.len() <= target_sample {
                            for &t in elig {
                                if inner_exceeded(evaluations) {
                                    break;
                                }
                                eval_atomic_cand(
                                    t,
                                    &mut state,
                                    &mut best_score,
                                    &mut best_atomic,
                                    &mut cand_score,
                                    &mut delta_buf,
                                    &mut evaluations,
                                );
                            }
                        } else {
                            if !inner_exceeded(evaluations)
                                && let Some(init_t) = model.initial_assignment[u]
                                && model.is_statically_eligible(u, init_t)
                            {
                                eval_atomic_cand(
                                    init_t,
                                    &mut state,
                                    &mut best_score,
                                    &mut best_atomic,
                                    &mut cand_score,
                                    &mut delta_buf,
                                    &mut evaluations,
                                );
                            }
                            for &(pt, _) in &old_parts {
                                if inner_exceeded(evaluations) {
                                    break;
                                }
                                if model.initial_assignment[u] != Some(pt)
                                    && model.is_statically_eligible(u, pt)
                                {
                                    eval_atomic_cand(
                                        pt,
                                        &mut state,
                                        &mut best_score,
                                        &mut best_atomic,
                                        &mut cand_score,
                                        &mut delta_buf,
                                        &mut evaluations,
                                    );
                                }
                            }
                            for _ in 0..target_sample {
                                if inner_exceeded(evaluations) {
                                    break;
                                }
                                let t = elig[rng.range(elig.len())];
                                eval_atomic_cand(
                                    t,
                                    &mut state,
                                    &mut best_score,
                                    &mut best_atomic,
                                    &mut cand_score,
                                    &mut delta_buf,
                                    &mut evaluations,
                                );
                            }
                        }

                        // Try re-splitting (migrating parts / rebalancing fractions).
                        let mut committed_split = false;
                        if !inner_exceeded(evaluations)
                            && let Some((new_parts, _)) = state.find_best_split(model, u)
                        {
                            evaluations += 1;
                            state.place_split(model, u, new_parts);
                            let dep_ok =
                                model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                            if dep_ok {
                                state.evaluate_dense(model, &mut cand_score);
                                if cmp_dense_lex(&cand_score, &best_score) == Ordering::Less {
                                    cur_score.copy_from_slice(&cand_score);
                                    improved_pass = true;
                                    committed_split = true;
                                } else {
                                    state.unplace_split(model, u);
                                }
                            } else {
                                state.unplace_split(model, u);
                            }
                        }

                        if !committed_split {
                            if let Some(t) = best_atomic {
                                state.place(model, u, t);
                                cur_score.copy_from_slice(&best_score);
                                improved_pass = true;
                            } else {
                                state.place_split(model, u, old_parts);
                            }
                        }
                    }

                    // 2. If any 1-move, 2-swap, un-split, or re-split changed the fleet in this
                    //    pass, re-check currently-atomic splittable units for atomic -> split.
                    if improved_pass {
                        for &u in &movable {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            if !model.splittable[u] {
                                continue;
                            }
                            let Some(from_t) = state.unit_to_target[u] else {
                                continue;
                            };
                            state.unplace(model, u);
                            let mut committed = false;
                            if let Some((parts, _)) = state.find_best_split(model, u) {
                                evaluations += 1;
                                state.place_split(model, u, parts);
                                let dep_ok = model.depend_table_sizes.is_empty()
                                    || state.depend_all_ok(model);
                                if dep_ok {
                                    state.evaluate_dense(model, &mut cand_score);
                                    if cmp_dense_lex(&cand_score, &cur_score) == Ordering::Less {
                                        cur_score.copy_from_slice(&cand_score);
                                        improved_pass = true;
                                        committed = true;
                                    } else {
                                        state.unplace_split(model, u);
                                    }
                                } else {
                                    state.unplace_split(model, u);
                                }
                            }
                            if !committed {
                                state.place(model, u, from_t);
                            }
                        }
                    }
                }

                if !improved_pass {
                    break;
                }
            }

            // Phase C2: Scale-invariant Shifted Log-Sum-Exp Homotopy for
            // `GoalKind::PeakQuotaUtilization` (zero overhead when no finite quotas exist).
            let has_finite_quotas = model.quota_inv_limit.iter().any(|&inv| inv > 0.0);
            if model.has_peak_quota_goal
                && has_finite_quotas
                && cur_viol <= EPSILON
                && !movable.is_empty()
                && model.num_targets() >= 2
                && !time_exceeded(evaluations)
            {
                run_peak_quota_homotopy(
                    model,
                    &mut state,
                    &movable,
                    &mut cur_score,
                    &mut cand_score,
                    target_sample,
                    &mut rng,
                    &mut evaluations,
                    &time_exceeded,
                );
            }

            // Phase D: Alternating Scale-Invariant Late Acceptance Hill Climbing (LAHC),
            // Targeted Hot-Target 2-Swap, and Adaptive Multi-Mode Ruin-and-Recreate (ALNS).
            // Only skip Phase D when `PeakQuotaUtilization` is the SOLE active goal across all
            // tiers, at least one finite positive quota exists, `deep_search` is false, and
            // `movable.len() <= 5_000` (so `TightPack` and large atomic fleets still get Phase D).
            let peak_is_sole_goal = model.has_peak_quota_goal
                && has_finite_quotas
                && model.goals.iter().any(|g| {
                    g.weight > 0.0
                        && matches!(
                            g.kind,
                            crate::compiled::CompiledGoalKind::PeakQuotaUtilization
                        )
                })
                && model.goals.iter().all(|g| {
                    g.weight <= 0.0
                        || matches!(
                            g.kind,
                            crate::compiled::CompiledGoalKind::PeakQuotaUtilization
                        )
                });
            let skip_phase_d_for_peak =
                peak_is_sole_goal && !deep_search && movable.len() <= 5_000;
            let at_global_opt =
                model.all_goals_non_negative && cur_score.iter().all(|&s| s <= EPSILON);
            if cur_viol <= EPSILON
                && !at_global_opt
                && !skip_phase_d_for_peak
                && model.num_targets() >= 2
                && !time_exceeded(evaluations)
            {
                let mut global_best_assign = state.unit_to_target.clone();
                let mut global_best_score = cur_score.clone();

                // Online Proximal-Entropic Dual Field (L_tau(pi)): activates ONLY on discrete
                // FixedCost or pure-capacity Affinity problems (0% overhead on Balance/Spread/stream).
                // When `budget.max_duration` is `None`, run purely iteration-capped (deterministic)
                // and charge its iterations to `evaluations`.
                let dual_field: Option<DualField> = if !time_exceeded(evaluations)
                    && dual_field::is_eligible_for_dual_field(model, &movable)
                {
                    let cap: Option<Duration> = budget.max_duration.map(|max_d| {
                        (max_d.saturating_sub(start.elapsed()) / 10).min(Duration::from_millis(60))
                    });
                    if cap.is_some_and(|c| c.is_zero()) {
                        None
                    } else {
                        let df = dual_field::compute_dual_field(model, &state, &movable, cap);
                        if let Some(ref d) = df {
                            evaluations = evaluations.saturating_add(d.iterations);
                        }
                        df
                    }
                } else {
                    None
                };

                if let Some(ref df) = dual_field
                    && !time_exceeded(evaluations)
                {
                    run_dual_field_multistart(
                        model,
                        &mut state,
                        &movable,
                        &is_movable,
                        df,
                        &mut cur_score,
                        &mut cand_score,
                        &mut delta_buf,
                        &mut global_best_score,
                        &mut global_best_assign,
                        &mut evaluations,
                        &mut rng,
                        &time_exceeded,
                    );
                }

                // Scale-invariant LAHC history ring buffer (Burke & Bykov 2017):
                // single contiguous flat slab of length `lahc_len * num_tiers` (zero inner heap allocs).
                let lahc_len = if movable.len() <= 10 {
                    16
                } else if deep_search {
                    256
                } else {
                    128
                };
                let mut history: Vec<f64> = Vec::with_capacity(lahc_len * num_tiers);
                for _ in 0..lahc_len {
                    history.extend_from_slice(&cur_score);
                }
                let mut lahc_step: usize = 0;

                let mut target_units: Vec<Vec<usize>> = vec![Vec::new(); model.num_targets()];
                let mut target_heat: Vec<(f64, usize)> = Vec::with_capacity(model.num_targets());
                let mut ruined: Vec<(usize, usize)> = Vec::with_capacity(64);
                let mut picked_targets: Vec<usize> = Vec::with_capacity(6);
                let mut order: Vec<usize> = Vec::with_capacity(64);
                let mut placed_order: Vec<usize> = Vec::with_capacity(64);
                let mut cache_dirty = true;
                let mut stale_best = 0usize;
                let base_max_stale = if movable.len() <= 10 {
                    60
                } else if deep_search {
                    6000
                } else {
                    1200
                };
                let max_stale = if movable.len() <= 20_000 {
                    base_max_stale
                } else {
                    (base_max_stale * 20_000 / movable.len()).clamp(24, base_max_stale)
                };
                let max_trials = if movable.len() <= 20_000 {
                    usize::MAX
                } else {
                    max_stale.saturating_mul(8)
                };

                // Zero-allocation ALNS adaptive roulette-wheel operator weights.
                let mut ruin_weights = [1.0_f64; 3];
                let mut recreate_weights = [1.0_f64; 3];

                let mut trial = 0usize;
                let mut escape_attempts = 0usize;
                while stale_best < max_stale
                    && trial < max_trials
                    && !time_exceeded(evaluations)
                    && !(model.all_goals_non_negative
                        && global_best_score.iter().all(|&s| s <= EPSILON))
                {
                    trial += 1;

                    if cache_dirty {
                        rebuild_phase_d_cache(
                            model,
                            &state,
                            &movable,
                            &mut target_units,
                            &mut target_heat,
                        );
                        cache_dirty = false;
                    }

                    // Penalty-guided feasibility escape on tight pure-capacity discrete problems:
                    // briefly relaxes unscoped Capacity into linear overage penalties, takes
                    // penalized 1-move steps, then escalates penalties to repair feasibility.
                    if escape_attempts < 8
                        && stale_best >= 12
                        && trial.is_multiple_of(32)
                        && movable.len() <= 2_000
                        && !model.has_splittable_units
                        && !model.has_hard_quotas
                        && !model.has_scoped_capacity
                        && model.depend_table_sizes.is_empty()
                        && model.distinct_group_table_sizes.is_empty()
                        && model.colocate_table_sizes.is_empty()
                        && model.churn_constraints.is_empty()
                    {
                        escape_attempts += 1;
                        let (escaped_mutated, escaped_beat_global) = run_penalty_feasibility_escape(
                            model,
                            &mut state,
                            &movable,
                            &mut cur_score,
                            &mut cand_score,
                            &mut delta_buf,
                            &mut global_best_score,
                            &mut global_best_assign,
                            &mut evaluations,
                            &mut rng,
                            &time_exceeded,
                            escape_attempts,
                        );
                        if escaped_mutated {
                            cache_dirty = true;
                            if escaped_beat_global {
                                stale_best = 0;
                            } else {
                                stale_best += 1;
                            }
                            continue;
                        }
                    }

                    let slot = trial % 8;

                    // Slot 0: targeted hot-unit 1-move + 2-swap LAHC burst.
                    if slot == 0 {
                        let hot_pool = target_heat.len().min(16);
                        let burst_moves = (movable.len() / 2).clamp(32, 400);
                        let mut burst_changed = false;
                        let mut burst_beat_global = false;
                        for b_i in 0..burst_moves {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            // Pick u1 preferentially from a hot target.
                            let u1 = if hot_pool > 0
                                && target_heat[0].0 > EPSILON
                                && !b_i.is_multiple_of(4)
                            {
                                let ht = target_heat[rng.range(hot_pool)].1;
                                if target_units[ht].is_empty() {
                                    movable[rng.range(movable.len())]
                                } else {
                                    target_units[ht][rng.range(target_units[ht].len())]
                                }
                            } else {
                                movable[rng.range(movable.len())]
                            };
                            let Some(t1) = state.unit_to_target[u1] else {
                                continue;
                            };

                            if b_i.is_multiple_of(2) || !allow_2swap {
                                // Targeted 1-move with LAHC acceptance.
                                let elig = model.eligible_targets_for(u1);
                                if elig.len() <= 1 {
                                    continue;
                                }
                                state.unplace(model, u1);
                                let mut cand_t: Option<usize> = None;
                                let check_k = elig.len().min(32);
                                for _ in 0..check_k {
                                    if inner_exceeded(evaluations) {
                                        break;
                                    }
                                    let t = elig[rng.range(elig.len())];
                                    if t == t1 {
                                        continue;
                                    }
                                    evaluations += 1;
                                    if !state.can_leave_scope(model, u1, t1, t)
                                        || !state.fast_can_place(model, u1, t)
                                    {
                                        continue;
                                    }
                                    if model.has_non_separable_goals {
                                        state.place(model, u1, t);
                                        state.evaluate_dense(model, &mut cand_score);
                                        state.unplace(model, u1);
                                    } else {
                                        state.delta_place_separable(model, u1, t, &mut delta_buf);
                                        for idx in 0..num_tiers {
                                            cand_score[idx] =
                                                state.separable_scores[idx] + delta_buf[idx];
                                        }
                                    }
                                    if cand_t.is_none()
                                        || cmp_dense_lex(&cand_score, &best_score) == Ordering::Less
                                    {
                                        best_score.copy_from_slice(&cand_score);
                                        cand_t = Some(t);
                                    }
                                }
                                let h_off = (lahc_step % lahc_len) * num_tiers;
                                let accept = cand_t.is_some()
                                    && (cmp_dense_lex(&best_score, &cur_score) != Ordering::Greater
                                        || cmp_dense_lex(
                                            &best_score,
                                            &history[h_off..h_off + num_tiers],
                                        ) == Ordering::Less);
                                if accept && let Some(nt) = cand_t {
                                    state.place(model, u1, nt);
                                    cur_score.copy_from_slice(&best_score);
                                    burst_changed = true;
                                    if cmp_dense_lex(&cur_score, &global_best_score)
                                        == Ordering::Less
                                    {
                                        global_best_score.copy_from_slice(&cur_score);
                                        global_best_assign.clone_from(&state.unit_to_target);
                                        stale_best = 0;
                                        burst_beat_global = true;
                                    }
                                } else {
                                    state.place(model, u1, t1);
                                }
                                if cmp_dense_lex(&cur_score, &history[h_off..h_off + num_tiers])
                                    == Ordering::Less
                                {
                                    history[h_off..h_off + num_tiers].copy_from_slice(&cur_score);
                                }
                                lahc_step += 1;
                            } else {
                                // Targeted 2-swap (hot u1 <-> random u2) with LAHC acceptance.
                                let u2 = movable[rng.range(movable.len())];
                                if u1 == u2 {
                                    continue;
                                }
                                let Some(t2) = state.unit_to_target[u2] else {
                                    continue;
                                };
                                if t1 == t2
                                    || !model.is_statically_eligible(u1, t2)
                                    || !model.is_statically_eligible(u2, t1)
                                {
                                    continue;
                                }
                                evaluations += 1;
                                state.unplace(model, u1);
                                state.unplace(model, u2);
                                let feasible = state.fast_can_place(model, u1, t2) && {
                                    state.place(model, u1, t2);
                                    if state.fast_can_place(model, u2, t1) {
                                        state.place(model, u2, t1);
                                        if state.depend_all_ok(model) {
                                            true
                                        } else {
                                            state.unplace(model, u2);
                                            state.unplace(model, u1);
                                            false
                                        }
                                    } else {
                                        state.unplace(model, u1);
                                        false
                                    }
                                };
                                let h_off = (lahc_step % lahc_len) * num_tiers;
                                if feasible {
                                    state.evaluate_dense(model, &mut cand_score);
                                    let accept = cmp_dense_lex(&cand_score, &cur_score)
                                        != Ordering::Greater
                                        || cmp_dense_lex(
                                            &cand_score,
                                            &history[h_off..h_off + num_tiers],
                                        ) == Ordering::Less;
                                    if accept {
                                        cur_score.copy_from_slice(&cand_score);
                                        burst_changed = true;
                                        if cmp_dense_lex(&cur_score, &global_best_score)
                                            == Ordering::Less
                                        {
                                            global_best_score.copy_from_slice(&cur_score);
                                            global_best_assign.clone_from(&state.unit_to_target);
                                            stale_best = 0;
                                            burst_beat_global = true;
                                        }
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
                                if cmp_dense_lex(&cur_score, &history[h_off..h_off + num_tiers])
                                    == Ordering::Less
                                {
                                    history[h_off..h_off + num_tiers].copy_from_slice(&cur_score);
                                }
                                lahc_step += 1;
                            }
                        }
                        if burst_changed {
                            cache_dirty = true;
                        }
                        if !burst_beat_global {
                            stale_best += 1;
                        }
                        continue;
                    }

                    // Slot 4 (deep_search / `TightPack`): 3-Way Cycle Swaps and 2-for-1 Swaps.
                    // Dispatched ahead of `fixed_cost_vnd_pass` so FixedCost problems never shadow it.
                    if slot == 4 && deep_search && movable.len() >= 3 {
                        let cycle_attempts = (movable.len() * 2).clamp(120, 800);
                        let mut deep_changed = false;
                        let mut deep_beat_global = false;
                        for c_i in 0..cycle_attempts {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            let u1 = movable[rng.range(movable.len())];
                            let u2 = movable[rng.range(movable.len())];
                            let u3 = movable[rng.range(movable.len())];
                            if u1 == u2 || u2 == u3 || u1 == u3 {
                                continue;
                            }
                            let (Some(t1), Some(t2), Some(t3)) = (
                                state.unit_to_target[u1],
                                state.unit_to_target[u2],
                                state.unit_to_target[u3],
                            ) else {
                                continue;
                            };

                            if c_i.is_multiple_of(2) {
                                // 3-way cycle: u1 -> t2, u2 -> t3, u3 -> t1
                                if t1 == t2 || t2 == t3 || t1 == t3 {
                                    continue;
                                }
                                if !model.is_statically_eligible(u1, t2)
                                    || !model.is_statically_eligible(u2, t3)
                                    || !model.is_statically_eligible(u3, t1)
                                {
                                    continue;
                                }
                                evaluations += 1;
                                state.unplace(model, u1);
                                state.unplace(model, u2);
                                state.unplace(model, u3);
                                let ok = if state.fast_can_place(model, u1, t2) {
                                    state.place(model, u1, t2);
                                    if state.fast_can_place(model, u2, t3) {
                                        state.place(model, u2, t3);
                                        if state.fast_can_place(model, u3, t1) {
                                            state.place(model, u3, t1);
                                            if state.depend_all_ok(model) {
                                                true
                                            } else {
                                                state.unplace(model, u3);
                                                state.unplace(model, u2);
                                                state.unplace(model, u1);
                                                false
                                            }
                                        } else {
                                            state.unplace(model, u2);
                                            state.unplace(model, u1);
                                            false
                                        }
                                    } else {
                                        state.unplace(model, u1);
                                        false
                                    }
                                } else {
                                    false
                                };
                                let h_off = (lahc_step % lahc_len) * num_tiers;
                                if ok {
                                    state.evaluate_dense(model, &mut cand_score);
                                    let accept = cmp_dense_lex(&cand_score, &cur_score)
                                        != Ordering::Greater
                                        || cmp_dense_lex(
                                            &cand_score,
                                            &history[h_off..h_off + num_tiers],
                                        ) == Ordering::Less;
                                    if accept {
                                        cur_score.copy_from_slice(&cand_score);
                                        deep_changed = true;
                                        if cmp_dense_lex(&cur_score, &global_best_score)
                                            == Ordering::Less
                                        {
                                            global_best_score.copy_from_slice(&cur_score);
                                            global_best_assign.clone_from(&state.unit_to_target);
                                            stale_best = 0;
                                            deep_beat_global = true;
                                        }
                                    } else {
                                        state.unplace(model, u3);
                                        state.unplace(model, u2);
                                        state.unplace(model, u1);
                                        state.place(model, u1, t1);
                                        state.place(model, u2, t2);
                                        state.place(model, u3, t3);
                                    }
                                } else {
                                    state.place(model, u1, t1);
                                    state.place(model, u2, t2);
                                    state.place(model, u3, t3);
                                }
                                if cmp_dense_lex(&cur_score, &history[h_off..h_off + num_tiers])
                                    == Ordering::Less
                                {
                                    history[h_off..h_off + num_tiers].copy_from_slice(&cur_score);
                                }
                                lahc_step += 1;
                            } else {
                                // 2-for-1 swap: u1 (on t1) swaps with two units u2, u3 (both on t2).
                                if t1 == t2 || target_units[t2].len() < 2 {
                                    continue;
                                }
                                let u2b = target_units[t2][rng.range(target_units[t2].len())];
                                let u3b = target_units[t2][rng.range(target_units[t2].len())];
                                if u2b == u3b
                                    || u1 == u2b
                                    || u1 == u3b
                                    || state.unit_to_target[u2b] != Some(t2)
                                    || state.unit_to_target[u3b] != Some(t2)
                                    || !model.is_statically_eligible(u1, t2)
                                    || !model.is_statically_eligible(u2b, t1)
                                    || !model.is_statically_eligible(u3b, t1)
                                {
                                    continue;
                                }
                                evaluations += 1;
                                state.unplace(model, u1);
                                state.unplace(model, u2b);
                                state.unplace(model, u3b);
                                let ok = if state.fast_can_place(model, u1, t2) {
                                    state.place(model, u1, t2);
                                    if state.fast_can_place(model, u2b, t1) {
                                        state.place(model, u2b, t1);
                                        if state.fast_can_place(model, u3b, t1) {
                                            state.place(model, u3b, t1);
                                            if state.depend_all_ok(model) {
                                                true
                                            } else {
                                                state.unplace(model, u3b);
                                                state.unplace(model, u2b);
                                                state.unplace(model, u1);
                                                false
                                            }
                                        } else {
                                            state.unplace(model, u2b);
                                            state.unplace(model, u1);
                                            false
                                        }
                                    } else {
                                        state.unplace(model, u1);
                                        false
                                    }
                                } else {
                                    false
                                };
                                let h_off = (lahc_step % lahc_len) * num_tiers;
                                if ok {
                                    state.evaluate_dense(model, &mut cand_score);
                                    let accept = cmp_dense_lex(&cand_score, &cur_score)
                                        != Ordering::Greater
                                        || cmp_dense_lex(
                                            &cand_score,
                                            &history[h_off..h_off + num_tiers],
                                        ) == Ordering::Less;
                                    if accept {
                                        cur_score.copy_from_slice(&cand_score);
                                        deep_changed = true;
                                        if cmp_dense_lex(&cur_score, &global_best_score)
                                            == Ordering::Less
                                        {
                                            global_best_score.copy_from_slice(&cur_score);
                                            global_best_assign.clone_from(&state.unit_to_target);
                                            stale_best = 0;
                                            deep_beat_global = true;
                                        }
                                    } else {
                                        state.unplace(model, u3b);
                                        state.unplace(model, u2b);
                                        state.unplace(model, u1);
                                        state.place(model, u1, t1);
                                        state.place(model, u2b, t2);
                                        state.place(model, u3b, t2);
                                    }
                                } else {
                                    state.place(model, u1, t1);
                                    state.place(model, u2b, t2);
                                    state.place(model, u3b, t2);
                                }
                                if cmp_dense_lex(&cur_score, &history[h_off..h_off + num_tiers])
                                    == Ordering::Less
                                {
                                    history[h_off..h_off + num_tiers].copy_from_slice(&cur_score);
                                }
                                lahc_step += 1;
                            }
                        }
                        if deep_changed {
                            cache_dirty = true;
                        }
                        if !deep_beat_global {
                            stale_best += 1;
                        }
                        continue;
                    }

                    // Facility-level VND (CloseTarget / OpenTarget / SwapTarget) + Dual-Guided ILS
                    // perturbation when `GoalKind::FixedCost` is active. Leaves slot 6 free for
                    // Adaptive LNS (and slots 0 / 4 already ran LAHC / TightPack above).
                    if model.has_fixed_cost_goal && slot != 6 {
                        if dual_field.is_some() && stale_best > 0 && stale_best.is_multiple_of(25) {
                            restore_movable_snapshot(
                                model,
                                &mut state,
                                &movable,
                                &global_best_assign,
                            );
                            state.evaluate_dense(model, &mut cur_score);
                            rebuild_phase_d_cache(
                                model,
                                &state,
                                &movable,
                                &mut target_units,
                                &mut target_heat,
                            );
                            cache_dirty = false;
                        }
                        let do_perturb = if dual_field.is_some() {
                            true
                        } else {
                            stale_best >= 4 && (slot == 3 || slot == 7)
                        };
                        let (fc_beat_global, fc_mutated) = fixed_cost_vnd_pass(
                            model,
                            &mut state,
                            &movable,
                            &is_movable,
                            &target_units,
                            dual_field.as_ref(),
                            &mut cur_score,
                            &mut cand_score,
                            &mut delta_buf,
                            &mut global_best_score,
                            &mut global_best_assign,
                            &mut evaluations,
                            &mut rng,
                            &time_exceeded,
                            do_perturb,
                        );
                        if fc_mutated {
                            cache_dirty = true;
                        }
                        if fc_beat_global {
                            stale_best = 0;
                            continue;
                        } else if dual_field.is_some() || fc_mutated {
                            stale_best += 1;
                            continue;
                        }
                    }

                    // Adaptive Multi-Mode Ruin-and-Recreate (ALNS):
                    // Roulette-wheel selection over 3 ruin operators and 3 recreate orders,
                    // updated online via exponential decay from actual incumbent/global gains.
                    ruined.clear();
                    let hot_pool = target_heat.len().min(16);
                    let ruin_op = weighted_sample_index(&ruin_weights, &mut rng);
                    let recreate_op = weighted_sample_index(&recreate_weights, &mut rng);
                    match ruin_op {
                        2 => {
                            // Focused unit-subset ruin across hot targets (preserves Depend providers).
                            let subset_k = 8 + rng.range(17);
                            for _ in 0..subset_k {
                                let u = if hot_pool > 0
                                    && target_heat[0].0 > EPSILON
                                    && rng.range(3) != 0
                                {
                                    let ht = target_heat[rng.range(hot_pool)].1;
                                    if target_units[ht].is_empty() {
                                        movable[rng.range(movable.len())]
                                    } else {
                                        target_units[ht][rng.range(target_units[ht].len())]
                                    }
                                } else {
                                    movable[rng.range(movable.len())]
                                };
                                if let Some(t) = state.unit_to_target[u]
                                    && !ruined.iter().any(|&(ru, _)| ru == u)
                                {
                                    ruined.push((u, t));
                                }
                            }
                        }
                        0 if model.has_pack_goal => {
                            // Consolidation ruin: pick 1-2 lightest non-empty targets (to empty
                            // them) plus 1-2 random active targets to repack together.
                            picked_targets.clear();
                            for &(_, t) in target_heat.iter().rev() {
                                if !target_units[t].is_empty() && !picked_targets.contains(&t) {
                                    picked_targets.push(t);
                                    if picked_targets.len() >= 2 {
                                        break;
                                    }
                                }
                            }
                            for _ in 0..2 {
                                let rt = rng.range(model.num_targets());
                                if !model.drained[rt]
                                    && !target_units[rt].is_empty()
                                    && !picked_targets.contains(&rt)
                                {
                                    picked_targets.push(rt);
                                }
                            }
                            for &t in &picked_targets {
                                for &u in &target_units[t] {
                                    if is_movable[u] {
                                        ruined.push((u, t));
                                    }
                                }
                            }
                        }
                        _ => {
                            // Mode 0 (non-pack): 2 hot targets + 1-2 random targets.
                            // Mode 1: 1 hot target + 2-3 random targets for wider diversification.
                            picked_targets.clear();
                            let n_hot = if ruin_op == 0 { 2 } else { 1 };
                            if hot_pool > 0 && target_heat[0].0 > EPSILON {
                                for _ in 0..n_hot.min(hot_pool) {
                                    let ht = target_heat[rng.range(hot_pool)].1;
                                    if !picked_targets.contains(&ht) {
                                        picked_targets.push(ht);
                                    }
                                }
                            }
                            let extra = if ruin_op == 0 {
                                1 + rng.range(2)
                            } else {
                                2 + rng.range(2)
                            };
                            for _ in 0..extra {
                                let rt = rng.range(model.num_targets());
                                if !model.drained[rt] && !picked_targets.contains(&rt) {
                                    picked_targets.push(rt);
                                }
                            }
                            for &t in &picked_targets {
                                for &u in &target_units[t] {
                                    if is_movable[u] {
                                        ruined.push((u, t));
                                    }
                                }
                            }
                        }
                    }

                    if ruined.len() < 2 {
                        ruin_weights[ruin_op] = (0.8 * ruin_weights[ruin_op]).max(0.1);
                        stale_best += 1;
                        continue;
                    }
                    let cap_ruin = if trial.is_multiple_of(5) { 64 } else { 36 };
                    if ruined.len() > cap_ruin {
                        for i in 0..cap_ruin {
                            let j = i + rng.range(ruined.len() - i);
                            ruined.swap(i, j);
                        }
                        ruined.truncate(cap_ruin);
                    }

                    for &(u, _) in &ruined {
                        state.unplace(model, u);
                    }

                    order.clear();
                    order.extend(ruined.iter().map(|&(u, _)| u));
                    match recreate_op {
                        0 => {
                            // Largest total/average demand first (works for target_demand too).
                            order.sort_by(|&a, &b| {
                                let da = model.sort_demand(a);
                                let db = model.sort_demand(b);
                                db.partial_cmp(&da).unwrap_or(Ordering::Equal)
                            });
                        }
                        1 => {
                            // Largest peak single-resource demand first (O(1) precomputed).
                            order.sort_by(|&a, &b| {
                                let da = model.peak_demand(a);
                                let db = model.peak_demand(b);
                                db.partial_cmp(&da).unwrap_or(Ordering::Equal)
                            });
                        }
                        _ => {
                            // Randomized order for diversification.
                            for i in 0..order.len() {
                                let j = i + rng.range(order.len() - i);
                                order.swap(i, j);
                            }
                        }
                    }

                    let mut all_placed = true;
                    placed_order.clear();
                    'recreate: for &u in &order {
                        if time_exceeded(evaluations) {
                            all_placed = false;
                            break;
                        }
                        let elig = model.eligible_targets_for(u);
                        let mut best_t: Option<usize> = None;
                        let check_count = elig.len().min(target_sample);
                        for k in 0..check_count {
                            if time_exceeded(evaluations) {
                                all_placed = false;
                                break 'recreate;
                            }
                            let t = if elig.len() <= target_sample {
                                elig[k]
                            } else {
                                elig[rng.range(elig.len())]
                            };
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
                            if best_t.is_none()
                                || cmp_dense_lex(&cand_score, &best_score) == Ordering::Less
                            {
                                best_score.copy_from_slice(&cand_score);
                                best_t = Some(t);
                            }
                        }
                        if let Some(bt) = best_t {
                            state.place(model, u, bt);
                            placed_order.push(u);
                        } else {
                            all_placed = false;
                            break;
                        }
                    }

                    let h_off = (lahc_step % lahc_len) * num_tiers;
                    let (accepted, improved_incumbent) = if all_placed && state.depend_all_ok(model)
                    {
                        state.evaluate_dense(model, &mut cand_score);
                        let cmp_cur = cmp_dense_lex(&cand_score, &cur_score);
                        let acc = cmp_cur != Ordering::Greater
                            || cmp_dense_lex(&cand_score, &history[h_off..h_off + num_tiers])
                                == Ordering::Less;
                        (acc, cmp_cur == Ordering::Less)
                    } else {
                        (false, false)
                    };

                    let mut reward = 0.0_f64;
                    if accepted {
                        cur_score.copy_from_slice(&cand_score);
                        cache_dirty = true;
                        if cmp_dense_lex(&cur_score, &global_best_score) == Ordering::Less {
                            global_best_score.copy_from_slice(&cur_score);
                            global_best_assign.clone_from(&state.unit_to_target);
                            stale_best = 0;
                            reward = 4.0;
                        } else {
                            stale_best += 1;
                            reward = if improved_incumbent { 2.0 } else { 0.5 };
                        }
                    } else {
                        for &u in &placed_order {
                            state.unplace(model, u);
                        }
                        for &(u, old_t) in &ruined {
                            state.place(model, u, old_t);
                        }
                        stale_best += 1;
                    }
                    ruin_weights[ruin_op] = (0.8 * ruin_weights[ruin_op] + 0.2 * reward).max(0.1);
                    recreate_weights[recreate_op] =
                        (0.8 * recreate_weights[recreate_op] + 0.2 * reward).max(0.1);
                    if cmp_dense_lex(&cur_score, &history[h_off..h_off + num_tiers])
                        == Ordering::Less
                    {
                        history[h_off..h_off + num_tiers].copy_from_slice(&cur_score);
                    }
                    lahc_step += 1;
                }

                // Restore the global best feasible assignment discovered across LAHC/LNS.
                state.unit_to_target = global_best_assign;
            }
        }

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

        let stats = SolveStats {
            engine: if deep_search {
                "tight_pack".to_string()
            } else {
                self.name().to_string()
            },
            elapsed_micros: start.elapsed().as_micros(),
            evaluations,
        };

        Ok(verify_and_build_solution_with_splits(
            model,
            assignments,
            split_assignments,
            false,
            Explanation::default(),
            stats,
        ))
    }
}

impl Solver for LocalSearchEngine {
    fn name(&self) -> &'static str {
        "local_search"
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        self.solve_with_depth(model, budget, false)
    }
}

/// Rebuilds Phase D's `target_units` and `target_heat` caches in sync from `state`.
fn rebuild_phase_d_cache(
    model: &CompiledModel,
    state: &AssignmentState,
    movable: &[usize],
    target_units: &mut [Vec<usize>],
    target_heat: &mut Vec<(f64, usize)>,
) {
    let nr = model.num_resources();
    for v in target_units.iter_mut() {
        v.clear();
    }
    for &u in movable {
        if let Some(t) = state.unit_to_target[u] {
            target_units[t].push(u);
        }
    }
    target_heat.clear();
    let mut any_soft_excess = false;
    for t in 0..model.num_targets() {
        if model.drained[t] {
            continue;
        }
        let mut soft_heat = 0.0_f64;
        let mut util_heat = 0.0_f64;
        for r in 0..nr {
            let slot = t * nr + r;
            let used = state.target_used[slot];
            let soft = model.target_soft_capacity[slot];
            let cap = model.target_capacity[slot];
            if used > soft {
                soft_heat += (used - soft) / cap.max(1.0);
                any_soft_excess = true;
            }
            if cap > 0.0 {
                util_heat += used / cap;
            }
        }
        target_heat.push((
            if soft_heat > 0.0 {
                soft_heat
            } else {
                util_heat * 1e-4
            },
            t,
        ));
    }
    if !any_soft_excess {
        for (h, _) in target_heat.iter_mut() {
            *h *= 1e4;
        }
    }
    target_heat.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
}

/// Evaluates variable placement delta of `u` onto `t` while suppressing the one-time
/// `FixedCost` opening step when `t == newly_opened` so units can populate a candidate facility
/// before the exact full objective (including fixed cost) is checked.
fn delta_ignoring_open_cost(
    model: &CompiledModel,
    state: &AssignmentState,
    u: usize,
    t: usize,
    newly_opened: Option<usize>,
    delta_buf: &mut [f64],
) {
    state.delta_place_separable(model, u, t, delta_buf);
    if newly_opened == Some(t) && state.target_unit_count[t] == 0 {
        for g in &model.goals {
            if matches!(g.kind, crate::compiled::CompiledGoalKind::FixedCost) {
                delta_buf[g.tier_idx] -= model.target_fixed_cost[t] * g.weight;
            }
        }
    }
}

/// Attempts to place all `units` onto `allowed` targets using Martello–Toth regret ordering
/// (units with the largest gap between 2nd-best and best feasible allowed target are placed
/// first, breaking ties by descending demand). Returns `Some(placed)` if all units fit;
/// otherwise rolls back any partial placements and returns `None`.
#[allow(clippy::too_many_arguments)]
fn try_place_units_allowed(
    model: &CompiledModel,
    state: &mut AssignmentState,
    units: &[usize],
    allowed: &[bool],
    newly_opened: Option<usize>,
    delta_buf: &mut [f64],
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) -> Option<Vec<usize>> {
    let nt = model.num_tiers();
    let mut placed = Vec::with_capacity(units.len());
    let mut best_delta = vec![0.0_f64; nt];

    // Pre-order by static regret (2nd-best minus best affinity on allowed targets), then demand.
    let mut ordered: Vec<(f64, f64, usize)> = Vec::with_capacity(units.len());
    for &u in units {
        if time_exceeded(*evaluations) {
            return None;
        }
        let mut best1 = f64::NEG_INFINITY;
        let mut best2 = f64::NEG_INFINITY;
        for &t in model.eligible_targets_for(u) {
            if !allowed[t] {
                continue;
            }
            let a = model.affinity_for(u, t);
            if a > best1 {
                best2 = best1;
                best1 = a;
            } else if a > best2 {
                best2 = a;
            }
        }
        let regret = if best2.is_finite() { best1 - best2 } else { f64::MAX };
        ordered.push((regret, model.sort_demand(u), u));
    }
    ordered.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal))
    });

    for &(_, _, u) in &ordered {
        if time_exceeded(*evaluations) {
            for &pu in placed.iter().rev() {
                state.unplace(model, pu);
            }
            return None;
        }
        let mut best_t: Option<usize> = None;
        for &t in model.eligible_targets_for(u) {
            if !allowed[t] {
                continue;
            }
            if time_exceeded(*evaluations) {
                for &pu in placed.iter().rev() {
                    state.unplace(model, pu);
                }
                return None;
            }
            *evaluations += 1;
            if !state.fast_can_place(model, u, t) {
                continue;
            }
            delta_ignoring_open_cost(model, state, u, t, newly_opened, delta_buf);
            if best_t.is_none() || cmp_dense_lex(delta_buf, &best_delta) == Ordering::Less {
                best_delta.copy_from_slice(delta_buf);
                best_t = Some(t);
            }
        }
        if let Some(bt) = best_t {
            state.place(model, u, bt);
            placed.push(u);
        } else {
            for &pu in placed.iter().rev() {
                state.unplace(model, pu);
            }
            return None;
        }
    }
    Some(placed)
}

/// Samples one index from `weights` proportionally to its positive weight.
fn weighted_sample_index(weights: &[f64], rng: &mut SplitMix64) -> usize {
    let total: f64 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return rng.range(weights.len());
    }
    let mut r = rng.next_f64() * total;
    for (idx, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return idx;
        }
    }
    weights.len() - 1
}

/// Attempts to assign all `movable` units onto `open_mask` targets using regret-per-demand
/// ordering with dual-unit-consistent reduced costs
/// `-aff_weight * affinity(u, t) + shadow_weight * lambda_t * sum_r alpha_r * demand_on(u, t, r)`.
/// Enforces 100% hard feasibility via `state.fast_can_place` and `state.depend_all_ok`;
/// on any failure or timeout, restores the exact previous assignment and returns `false`.
#[allow(clippy::too_many_arguments)]
fn try_assign_open_set(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    open_mask: &[bool],
    df: &DualField,
    shadow_weight: f64,
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) -> bool {
    let m = model.num_targets();
    let nr = model.num_resources();

    // Fast residual open-capacity pre-check over constrained resources (skip when target-dependent
    // demands exist). Properly subtracts non-movable usage on open targets while ignoring pinned
    // units sitting on closed targets.
    if model.unit_target_demand.is_none() {
        let mut has_cap_r = vec![false; nr];
        let mut eff_lim = vec![f64::INFINITY; m * nr];
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Capacity {
                resource_idx,
                scope_key: None,
                transient: false,
                target_limits,
                ..
            } = &model.constraints[ci]
            {
                let r = *resource_idx;
                has_cap_r[r] = true;
                for (t, &lim) in target_limits.iter().enumerate() {
                    let slot = t * nr + r;
                    eff_lim[slot] = eff_lim[slot].min(lim);
                }
            }
        }
        let mut movable_dem = vec![0.0_f64; nr];
        let mut movable_on_open = vec![0.0_f64; nr];
        for &u in movable {
            let on_open = state.unit_to_target[u].is_some_and(|t| open_mask[t] && !model.drained[t]);
            for r in 0..nr {
                if has_cap_r[r] {
                    let d = model.unit_demand[u * nr + r];
                    movable_dem[r] += d;
                    if on_open {
                        movable_on_open[r] += d;
                    }
                }
            }
        }
        for r in 0..nr {
            if !has_cap_r[r] {
                continue;
            }
            let mut residual_open_cap = 0.0_f64;
            let mut all_finite = true;
            for (t, &open) in open_mask[..m].iter().enumerate() {
                if open && !model.drained[t] {
                    let slot = t * nr + r;
                    let lim = eff_lim[slot];
                    if !lim.is_finite() {
                        all_finite = false;
                        break;
                    }
                    residual_open_cap += lim - state.target_used[slot];
                }
            }
            if all_finite && residual_open_cap + movable_on_open[r] + EPSILON < movable_dem[r] {
                return false;
            }
        }
    }

    let open_list: Vec<usize> = (0..m)
        .filter(|&t| open_mask[t] && !model.drained[t])
        .collect();
    if open_list.is_empty() {
        return false;
    }

    let mut saved: Vec<(usize, Option<usize>)> = Vec::with_capacity(movable.len());
    for &u in movable {
        let prev = state.unit_to_target[u];
        saved.push((u, prev));
        if prev.is_some() {
            state.unplace(model, u);
        }
    }

    let surrogate_dem = |u: usize, t: usize| -> f64 {
        let mut w_agg = 0.0_f64;
        for (r, &a) in df.alpha.iter().enumerate() {
            if a > 0.0 {
                w_agg += a * model.demand_on(u, t, r);
            }
        }
        w_agg
    };

    // Order movable units by descending (2nd-best eff_cost - 1st-best eff_cost) / demand.
    let mut ordered: Vec<(f64, f64, usize)> = Vec::with_capacity(movable.len());
    for &u in movable {
        if time_exceeded(*evaluations) {
            for &(su, prev) in &saved {
                if let Some(pt) = prev {
                    state.place(model, su, pt);
                }
            }
            return false;
        }
        let mut best1 = f64::INFINITY;
        let mut best2 = f64::INFINITY;
        let mut w_sum = 0.0_f64;
        let mut w_cnt = 0usize;
        for &t in &open_list {
            if !model.is_statically_eligible(u, t) {
                continue;
            }
            let w_agg = surrogate_dem(u, t);
            w_sum += w_agg;
            w_cnt += 1;
            let mut eff = -model.affinity_for(u, t) * df.aff_weight;
            if shadow_weight > 0.0 {
                eff += shadow_weight * df.target_shadow_price[t] * w_agg;
            }
            if eff < best1 {
                best2 = best1;
                best1 = eff;
            } else if eff < best2 {
                best2 = eff;
            }
        }
        let dem = if w_cnt > 0 && w_sum > 1e-9 {
            w_sum / w_cnt as f64
        } else {
            model.sort_demand(u).max(1e-6)
        };
        let regret = if best2.is_finite() {
            (best2 - best1) / dem
        } else {
            f64::MAX
        };
        ordered.push((regret, dem, u));
    }
    ordered.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal))
    });

    let mut placed: Vec<usize> = Vec::with_capacity(movable.len());
    for &(_, _, u) in &ordered {
        if time_exceeded(*evaluations) {
            for &pu in placed.iter().rev() {
                state.unplace(model, pu);
            }
            for &(su, prev) in &saved {
                if let Some(pt) = prev {
                    state.place(model, su, pt);
                }
            }
            return false;
        }
        let mut best_t: Option<usize> = None;
        let mut best_eff = f64::INFINITY;
        for &t in &open_list {
            if !model.is_statically_eligible(u, t) {
                continue;
            }
            if time_exceeded(*evaluations) {
                for &pu in placed.iter().rev() {
                    state.unplace(model, pu);
                }
                for &(su, prev) in &saved {
                    if let Some(pt) = prev {
                        state.place(model, su, pt);
                    }
                }
                return false;
            }
            *evaluations += 1;
            if !state.fast_can_place(model, u, t) {
                continue;
            }
            let mut eff = -model.affinity_for(u, t) * df.aff_weight;
            if shadow_weight > 0.0 {
                eff += shadow_weight * df.target_shadow_price[t] * surrogate_dem(u, t);
            }
            if eff < best_eff {
                best_eff = eff;
                best_t = Some(t);
            }
        }
        if let Some(bt) = best_t {
            state.place(model, u, bt);
            placed.push(u);
        } else {
            for &pu in placed.iter().rev() {
                state.unplace(model, pu);
            }
            for &(su, prev) in &saved {
                if let Some(pt) = prev {
                    state.place(model, su, pt);
                }
            }
            return false;
        }
    }

    if !state.depend_all_ok(model) {
        for &pu in placed.iter().rev() {
            state.unplace(model, pu);
        }
        for &(su, prev) in &saved {
            if let Some(pt) = prev {
                state.place(model, su, pt);
            }
        }
        return false;
    }

    true
}

/// Restores `state` to a saved `unit_to_target` assignment snapshot for all `movable` units.
fn restore_movable_snapshot(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    snapshot: &[Option<usize>],
) {
    for &u in movable {
        if state.unit_to_target[u].is_some() {
            state.unplace(model, u);
        }
    }
    for &u in movable {
        if let Some(t) = snapshot[u] {
            state.place(model, u, t);
        }
    }
}

/// Dual-Guided Multi-Start Facility Seeding driven by the online Proximal-Entropic Dual Field
/// $(y_i^*, \lambda_i^*)$. Samples top-$k$ prefix sets and Bernoulli draws from $y_i^*$,
/// assigns customers via dual-guided regret ordering, polishes promising feasible states,
/// and leaves `state` at the best verified solution found.
#[allow(clippy::too_many_arguments)]
fn run_dual_field_multistart(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    is_movable: &[bool],
    df: &DualField,
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    delta_buf: &mut [f64],
    global_best_score: &mut [f64],
    global_best_assign: &mut Vec<Option<usize>>,
    evaluations: &mut u64,
    rng: &mut SplitMix64,
    time_exceeded: &impl Fn(u64) -> bool,
) {
    let m = model.num_targets();
    let nr = model.num_resources();

    if !model.has_fixed_cost_goal {
        // Pure-capacity Affinity (e.g. GAP): try shadow-price-guided regret assignment across all targets.
        let open_mask: Vec<bool> = (0..m).map(|t| !model.drained[t]).collect();
        for &sw in &[0.5_f64, 1.0_f64] {
            if time_exceeded(*evaluations) {
                break;
            }
            if try_assign_open_set(
                model,
                state,
                movable,
                &open_mask,
                df,
                sw,
                evaluations,
                time_exceeded,
            ) {
                state.evaluate_dense(model, cand_score);
                polish_open_targets(
                    model,
                    state,
                    is_movable,
                    cand_score,
                    cur_score,
                    delta_buf,
                    evaluations,
                    time_exceeded,
                );
                if cmp_dense_lex(cand_score, global_best_score) == Ordering::Less {
                    global_best_score.copy_from_slice(cand_score);
                    global_best_assign.clone_from(&state.unit_to_target);
                }
            }
        }
        restore_movable_snapshot(model, state, movable, global_best_assign);
        state.evaluate_dense(model, cur_score);
        return;
    }

    // FixedCost + Affinity: sort non-drained targets by descending entropic marginal y_i^*.
    let mut ranked: Vec<usize> = (0..m).filter(|&t| !model.drained[t]).collect();
    ranked.sort_by(|&a, &b| {
        df.target_marginal[b]
            .partial_cmp(&df.target_marginal[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| {
                model.target_fixed_cost[a]
                    .partial_cmp(&model.target_fixed_cost[b])
                    .unwrap_or(Ordering::Equal)
            })
    });

    // Residual target capacity (eff_lim minus pinned/non-movable usage) and total movable demand
    // for Bernoulli top-up on constrained resources only.
    let mut eff_lim = vec![f64::INFINITY; m * nr];
    for &ci in &model.non_quota_constraints {
        if let CompiledConstraint::Capacity {
            resource_idx,
            scope_key: None,
            transient: false,
            target_limits,
            ..
        } = &model.constraints[ci]
        {
            let r = *resource_idx;
            for (t, &lim) in target_limits.iter().enumerate() {
                let slot = t * nr + r;
                eff_lim[slot] = eff_lim[slot].min(lim);
            }
        }
    }
    let mut non_movable_used = vec![0.0_f64; m * nr];
    for (u, &movable) in is_movable[..model.num_units()].iter().enumerate() {
        if movable {
            continue;
        }
        if let Some(t) = state.unit_to_target[u] {
            for r in 0..nr {
                non_movable_used[t * nr + r] += model.demand_on(u, t, r);
            }
        } else if let Some(parts) = state.unit_splits.get(&u) {
            for &(t, frac) in parts {
                for r in 0..nr {
                    non_movable_used[t * nr + r] += model.demand_on(u, t, r) * frac;
                }
            }
        }
    }
    let movable_dem: Vec<f64> = (0..nr)
        .map(|r| movable.iter().map(|&u| model.unit_demand[u * nr + r]).sum())
        .collect();

    let n05 = ranked
        .iter()
        .filter(|&&t| df.target_marginal[t] > 0.5)
        .count();
    let n01 = ranked
        .iter()
        .filter(|&&t| df.target_marginal[t] > 0.05)
        .count();

    let mut candidates: Vec<(Vec<bool>, f64)> = Vec::new();
    let k_lo = n05.saturating_sub(2).max(1);
    let k_hi = (n01 + 6).min(ranked.len());
    for k in k_lo..=k_hi {
        let mut mask = vec![false; m];
        for &t in &ranked[..k] {
            mask[t] = true;
        }
        candidates.push((mask.clone(), 0.0));
        candidates.push((mask, 0.5));
    }

    // Add 20 randomized Bernoulli draws from y_i^* (clamped to [0.02, 0.98]), topped up by y_i^*.
    for sample_idx in 0..20usize {
        let mut mask = vec![false; m];
        for &t in &ranked {
            let p = df.target_marginal[t].clamp(0.02, 0.98);
            if rng.next_f64() < p {
                mask[t] = true;
            }
        }
        if model.unit_target_demand.is_none() {
            let slack_mult = 1.02 + 0.02 * (sample_idx % 4) as f64;
            for &t in &ranked {
                let enough = (0..nr).all(|r| {
                    if df.alpha[r] <= 0.0 {
                        return true;
                    }
                    let mut cap_sum = 0.0_f64;
                    for (i, &open) in mask[..m].iter().enumerate() {
                        if open && !model.drained[i] {
                            let slot = i * nr + r;
                            if !eff_lim[slot].is_finite() {
                                return true;
                            }
                            cap_sum += (eff_lim[slot] - non_movable_used[slot]).max(0.0);
                        }
                    }
                    cap_sum >= movable_dem[r] * slack_mult
                });
                if enough {
                    break;
                }
                mask[t] = true;
            }
        }
        let sw = if sample_idx.is_multiple_of(2) {
            0.0
        } else {
            0.5
        };
        candidates.push((mask, sw));
    }

    let mut scratch_score = vec![0.0_f64; model.num_tiers()];
    for (mask, sw) in &candidates {
        if time_exceeded(*evaluations) {
            break;
        }
        if try_assign_open_set(
            model,
            state,
            movable,
            mask,
            df,
            *sw,
            evaluations,
            time_exceeded,
        ) {
            state.evaluate_dense(model, cand_score);
            let promising = cmp_dense_lex(cand_score, global_best_score) == Ordering::Less
                || (cand_score[0] - global_best_score[0])
                    <= 0.05 * global_best_score[0].abs().max(1.0);
            if promising {
                polish_open_targets(
                    model,
                    state,
                    is_movable,
                    cand_score,
                    &mut scratch_score,
                    delta_buf,
                    evaluations,
                    time_exceeded,
                );
            }
            if cmp_dense_lex(cand_score, global_best_score) == Ordering::Less {
                global_best_score.copy_from_slice(cand_score);
                global_best_assign.clone_from(&state.unit_to_target);
            }
        }
    }

    restore_movable_snapshot(model, state, movable, global_best_assign);
    state.evaluate_dense(model, cur_score);
}

/// Fast 1-move + bounded 2-swap customer polish restricted to currently open targets.
/// Keeps the open-facility set fixed (never opens a closed target) while tightening customer
/// assignments to a local optimum before the next facility-level move.
#[allow(clippy::too_many_arguments)]
fn polish_open_targets(
    model: &CompiledModel,
    state: &mut AssignmentState,
    is_movable: &[bool],
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    delta_buf: &mut [f64],
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) {
    let nt = model.num_tiers();
    let m = model.num_targets();
    let mut open_list: Vec<usize> = (0..m)
        .filter(|&t| !model.drained[t] && state.target_unit_count[t] > 0)
        .collect();
    if open_list.len() <= 1 {
        return;
    }

    let mut best_s = vec![0.0_f64; nt];
    for _round in 0..4 {
        let mut improved = false;
        // 1-move across currently open targets.
        for (u, &movable) in is_movable[..model.num_units()].iter().enumerate() {
            if time_exceeded(*evaluations) {
                break;
            }
            if !movable {
                continue;
            }
            let Some(cur_t) = state.unit_to_target[u] else {
                continue;
            };
            state.unplace(model, u);
            let mut best_t = cur_t;
            best_s.copy_from_slice(cur_score);
            for &t in &open_list {
                if t == cur_t || !model.is_statically_eligible(u, t) {
                    continue;
                }
                *evaluations += 1;
                if !state.can_leave_scope(model, u, cur_t, t) || !state.fast_can_place(model, u, t) {
                    continue;
                }
                if model.has_non_separable_goals {
                    state.place(model, u, t);
                    state.evaluate_dense(model, cand_score);
                    state.unplace(model, u);
                } else {
                    state.delta_place_separable(model, u, t, delta_buf);
                    for i in 0..nt {
                        cand_score[i] = state.separable_scores[i] + delta_buf[i];
                    }
                }
                if cmp_dense_lex(cand_score, &best_s) == Ordering::Less {
                    best_s.copy_from_slice(cand_score);
                    best_t = t;
                }
            }
            state.place(model, u, best_t);
            if best_t != cur_t {
                cur_score.copy_from_slice(&best_s);
                improved = true;
            }
        }

        // Bounded 2-swap across open targets (resolves tight capacity exchanges where 1-move stalls).
        if !time_exceeded(*evaluations)
            && model.num_units() <= 600
            && open_list.len() >= 2
            && open_list.len() <= 40
        {
            let mut by_target: Vec<Vec<usize>> = vec![Vec::new(); m];
            for (u, &movable) in is_movable[..model.num_units()].iter().enumerate() {
                if movable
                    && let Some(t) = state.unit_to_target[u]
                {
                    by_target[t].push(u);
                }
            }
            // Only apply the `aff <= 0` fast-skip when Affinity and FixedCost are the ONLY active
            // goals across ALL tiers (never ignore lower-tier tie-breakers).
            let pure_aff_fc = !model.has_non_separable_goals
                && model.goals.iter().all(|g| {
                    g.weight <= 0.0
                        || matches!(
                            g.kind,
                            crate::compiled::CompiledGoalKind::Affinity
                                | crate::compiled::CompiledGoalKind::FixedCost
                        )
                });
            let mut top_t: Vec<(f64, usize)> = Vec::with_capacity(open_list.len());
            'u1_loop: for (u1, &movable) in is_movable[..model.num_units()].iter().enumerate() {
                if time_exceeded(*evaluations) {
                    break;
                }
                if !movable {
                    continue;
                }
                let Some(t1) = state.unit_to_target[u1] else {
                    continue;
                };
                let aff11 = model.affinity_for(u1, t1);
                top_t.clear();
                for &t2 in &open_list {
                    if t2 != t1 && model.is_statically_eligible(u1, t2) {
                        top_t.push((model.affinity_for(u1, t2), t2));
                    }
                }
                top_t.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                let mut swapped = false;
                for &(aff12, t2) in top_t.iter().take(4) {
                    for &u2 in &by_target[t2] {
                        if time_exceeded(*evaluations) {
                            break 'u1_loop;
                        }
                        if state.unit_to_target[u2] != Some(t2)
                            || !model.is_statically_eligible(u2, t1)
                        {
                            continue;
                        }
                        if pure_aff_fc {
                            let aff22 = model.affinity_for(u2, t2);
                            let aff21 = model.affinity_for(u2, t1);
                            if (aff12 + aff21) <= (aff11 + aff22) + EPSILON {
                                continue;
                            }
                        }
                        *evaluations += 1;
                        state.unplace(model, u1);
                        state.unplace(model, u2);
                        let feasible = state.fast_can_place_defer_depend(model, u1, t2) && {
                            state.place(model, u1, t2);
                            let ok2 = state.fast_can_place_defer_depend(model, u2, t1);
                            if ok2 {
                                state.place(model, u2, t1);
                                if model.depend_table_sizes.is_empty() || state.depend_all_ok(model)
                                {
                                    true
                                } else {
                                    state.unplace(model, u2);
                                    state.unplace(model, u1);
                                    false
                                }
                            } else {
                                state.unplace(model, u1);
                                false
                            }
                        };
                        if feasible {
                            state.evaluate_dense(model, cand_score);
                            if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
                                cur_score.copy_from_slice(cand_score);
                                improved = true;
                                swapped = true;
                                break;
                            }
                            state.unplace(model, u2);
                            state.unplace(model, u1);
                        }
                        state.place(model, u1, t1);
                        state.place(model, u2, t2);
                    }
                    if swapped {
                        break;
                    }
                }
            }
        }

        open_list.retain(|&t| state.target_unit_count[t] > 0);
        if !improved || open_list.len() <= 1 || time_exceeded(*evaluations) {
            break;
        }
    }
}

/// Greedily pulls movable units from other open targets into `t_open` when doing so improves
/// affinity (or variable cost), sorted by descending gain-per-demand. Returns `(u, old_t)` log
/// for rollback if the overall facility move is rejected.
fn pull_units_into_target(
    model: &CompiledModel,
    state: &mut AssignmentState,
    t_open: usize,
    is_movable: &[bool],
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) -> Vec<(usize, usize)> {
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for (u, &movable) in is_movable[..model.num_units()].iter().enumerate() {
        if time_exceeded(*evaluations) {
            return Vec::new();
        }
        if !movable {
            continue;
        }
        let Some(cur_t) = state.unit_to_target[u] else {
            continue;
        };
        if cur_t == t_open || !model.is_statically_eligible(u, t_open) {
            continue;
        }
        *evaluations += 1;
        let gain = model.affinity_for(u, t_open) - model.affinity_for(u, cur_t);
        if gain > EPSILON {
            let ratio = gain / model.sort_demand(u).max(1e-6);
            cands.push((ratio, u, cur_t));
        }
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let mut pulled = Vec::new();
    for &(_, u, cur_t) in &cands {
        if time_exceeded(*evaluations) {
            break;
        }
        *evaluations += 1;
        state.unplace(model, u);
        if !state.can_leave_scope(model, u, cur_t, t_open) || !state.fast_can_place(model, u, t_open)
        {
            state.place(model, u, cur_t);
            continue;
        }
        state.place(model, u, t_open);
        pulled.push((u, cur_t));
    }
    pulled
}

/// Runs one pass of generic facility-level VND (`CloseTarget`, `OpenTarget`, `SwapTarget`)
/// and optional Dual-Guided ILS perturbation for problems with `GoalKind::FixedCost`.
/// Returns `(beat_global_best, state_mutated)` where `beat_global_best` is true ONLY when
/// `global_best_score` strictly improved.
#[allow(clippy::too_many_arguments)]
fn fixed_cost_vnd_pass(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    is_movable: &[bool],
    target_units: &[Vec<usize>],
    dual_field: Option<&DualField>,
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    delta_buf: &mut [f64],
    global_best_score: &mut [f64],
    global_best_assign: &mut Vec<Option<usize>>,
    evaluations: &mut u64,
    rng: &mut SplitMix64,
    time_exceeded: &impl Fn(u64) -> bool,
    perturb: bool,
) -> (bool, bool) {
    let m = model.num_targets();
    let mut open_targets = Vec::new();
    let mut closed_targets = Vec::new();
    for (t, units) in target_units[..m].iter().enumerate() {
        if model.drained[t] {
            continue;
        }
        if state.target_unit_count[t] > 0 {
            // Only targets whose every unit is an atomic movable unit in `target_units[t]` can
            // actually be closed (excludes targets holding pinned, non-movable, or split units).
            if state.target_unit_count[t] == units.len() {
                open_targets.push(t);
            }
        } else {
            closed_targets.push(t);
        }
    }

    // Order open targets by ascending dual marginal y_i^* (weakest closed first)
    // and closed targets by descending y_i^* (strongest opened first).
    if let Some(df) = dual_field {
        open_targets.sort_by(|&a, &b| {
            df.target_marginal[a]
                .partial_cmp(&df.target_marginal[b])
                .unwrap_or(Ordering::Equal)
        });
        closed_targets.sort_by(|&a, &b| {
            df.target_marginal[b]
                .partial_cmp(&df.target_marginal[a])
                .unwrap_or(Ordering::Equal)
        });
    }

    let mut allowed = vec![false; m];
    let mut unit_buf: Vec<usize> = Vec::new();

    // 1. CloseTarget (Drop): try closing each open target and absorbing its units into other open targets.
    for &t_close in &open_targets {
        if time_exceeded(*evaluations) {
            return (false, false);
        }
        allowed.fill(false);
        for (t, allow) in allowed.iter_mut().enumerate() {
            if t != t_close && !model.drained[t] && state.target_unit_count[t] > 0 {
                *allow = true;
            }
        }
        unit_buf.clear();
        unit_buf.extend_from_slice(&target_units[t_close]);
        unit_buf.sort_by(|&a, &b| {
            model
                .sort_demand(b)
                .partial_cmp(&model.sort_demand(a))
                .unwrap_or(Ordering::Equal)
        });

        for &u in &unit_buf {
            state.unplace(model, u);
        }
        if let Some(placed) = try_place_units_allowed(
            model,
            state,
            &unit_buf,
            &allowed,
            None,
            delta_buf,
            evaluations,
            time_exceeded,
        ) {
            if state.depend_all_ok(model) {
                state.evaluate_dense(model, cand_score);
                if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
                    cur_score.copy_from_slice(cand_score);
                    polish_open_targets(
                        model,
                        state,
                        is_movable,
                        cur_score,
                        cand_score,
                        delta_buf,
                        evaluations,
                        time_exceeded,
                    );
                    let beat_global = cmp_dense_lex(cur_score, global_best_score) == Ordering::Less;
                    if beat_global {
                        global_best_score.copy_from_slice(cur_score);
                        global_best_assign.clone_from(&state.unit_to_target);
                    }
                    return (beat_global, true);
                }
            }
            for &u in placed.iter().rev() {
                state.unplace(model, u);
            }
        }
        for &u in &unit_buf {
            state.place(model, u, t_close);
        }
    }

    // 2. OpenTarget (Add): try opening top closed targets and pulling highest gain/demand units into them.
    let max_open_try = if dual_field.is_some() {
        closed_targets.len().min(20)
    } else {
        closed_targets.len()
    };
    for &t_open in closed_targets.iter().take(max_open_try) {
        if time_exceeded(*evaluations) {
            return (false, false);
        }
        let pulled = pull_units_into_target(
            model,
            state,
            t_open,
            is_movable,
            evaluations,
            time_exceeded,
        );
        if pulled.is_empty() {
            continue;
        }
        if state.depend_all_ok(model) {
            state.evaluate_dense(model, cand_score);
            if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
                cur_score.copy_from_slice(cand_score);
                polish_open_targets(
                    model,
                    state,
                    is_movable,
                    cur_score,
                    cand_score,
                    delta_buf,
                    evaluations,
                    time_exceeded,
                );
                let beat_global = cmp_dense_lex(cur_score, global_best_score) == Ordering::Less;
                if beat_global {
                    global_best_score.copy_from_slice(cur_score);
                    global_best_assign.clone_from(&state.unit_to_target);
                }
                return (beat_global, true);
            }
        }
        for &(u, old_t) in pulled.iter().rev() {
            state.unplace(model, u);
            state.place(model, u, old_t);
        }
    }

    // 3. SwapTarget (Interchange): close an open target `t_close` and open a closed target `t_open`.
    if !open_targets.is_empty() && !closed_targets.is_empty() {
        let max_closed_per_open = if dual_field.is_some() {
            closed_targets.len().min(16)
        } else {
            closed_targets.len().min(32)
        };
        let open_start = if dual_field.is_some() {
            0
        } else {
            rng.range(open_targets.len())
        };
        for oi in 0..open_targets.len() {
            if time_exceeded(*evaluations) {
                return (false, false);
            }
            let t_close = open_targets[(open_start + oi) % open_targets.len()];
            unit_buf.clear();
            unit_buf.extend_from_slice(&target_units[t_close]);
            unit_buf.sort_by(|&a, &b| {
                model
                    .sort_demand(b)
                    .partial_cmp(&model.sort_demand(a))
                    .unwrap_or(Ordering::Equal)
            });

            let closed_start = if dual_field.is_some() {
                0
            } else {
                rng.range(closed_targets.len())
            };
            for ci in 0..max_closed_per_open {
                if time_exceeded(*evaluations) {
                    return (false, false);
                }
                let t_open = closed_targets[(closed_start + ci) % closed_targets.len()];
                allowed.fill(false);
                for (t, allow) in allowed.iter_mut().enumerate() {
                    if t == t_open
                        || (t != t_close && !model.drained[t] && state.target_unit_count[t] > 0)
                    {
                        *allow = true;
                    }
                }
                for &u in &unit_buf {
                    state.unplace(model, u);
                }
                if let Some(placed) = try_place_units_allowed(
                    model,
                    state,
                    &unit_buf,
                    &allowed,
                    Some(t_open),
                    delta_buf,
                    evaluations,
                    time_exceeded,
                ) {
                    let pulled = pull_units_into_target(
                        model,
                        state,
                        t_open,
                        is_movable,
                        evaluations,
                        time_exceeded,
                    );
                    let ok = state.depend_all_ok(model);
                    if ok {
                        state.evaluate_dense(model, cand_score);
                        if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
                            cur_score.copy_from_slice(cand_score);
                            polish_open_targets(
                                model,
                                state,
                                is_movable,
                                cur_score,
                                cand_score,
                                delta_buf,
                                evaluations,
                                time_exceeded,
                            );
                            let beat_global =
                                cmp_dense_lex(cur_score, global_best_score) == Ordering::Less;
                            if beat_global {
                                global_best_score.copy_from_slice(cur_score);
                                global_best_assign.clone_from(&state.unit_to_target);
                            }
                            return (beat_global, true);
                        }
                    }
                    for &(u, old_t) in pulled.iter().rev() {
                        state.unplace(model, u);
                        state.place(model, u, old_t);
                    }
                    for &u in placed.iter().rev() {
                        state.unplace(model, u);
                    }
                }
                for &u in &unit_buf {
                    state.place(model, u, t_close);
                }
            }
        }
    }

    // 4. Dual-Guided ILS Perturbation (or random fallback when DualField is absent).
    if perturb && !open_targets.is_empty() && !closed_targets.is_empty() {
        if let Some(df) = dual_field {
            let close_w: Vec<f64> = open_targets
                .iter()
                .map(|&t| (1.2 - df.target_marginal[t]).max(0.05))
                .collect();
            let open_w: Vec<f64> = closed_targets
                .iter()
                .map(|&t| (0.15 + df.target_marginal[t]).max(0.05))
                .collect();
            let cur_snapshot = state.unit_to_target.clone();
            let temp = (cur_score[0].abs() * 0.002).max(1e-3);
            let mut scratch = vec![0.0_f64; model.num_tiers()];

            for attempt in 0..16usize {
                if time_exceeded(*evaluations) {
                    break;
                }
                allowed.fill(false);
                for (t, allow) in allowed.iter_mut().enumerate() {
                    if !model.drained[t] && state.target_unit_count[t] > 0 {
                        *allow = true;
                    }
                }

                let r_move = rng.next_f64();
                if r_move < 0.65 {
                    let k_sw = if rng.next_f64() < 0.65 { 1 } else { 2 }
                        .min(open_targets.len())
                        .min(closed_targets.len());
                    for _ in 0..k_sw {
                        let tc = open_targets[weighted_sample_index(&close_w, rng)];
                        let to = closed_targets[weighted_sample_index(&open_w, rng)];
                        allowed[tc] = false;
                        allowed[to] = true;
                    }
                } else if r_move < 0.85 {
                    let tc = open_targets[weighted_sample_index(&close_w, rng)];
                    allowed[tc] = false;
                } else {
                    let to = closed_targets[weighted_sample_index(&open_w, rng)];
                    allowed[to] = true;
                }

                let sw = if attempt.is_multiple_of(2) { 0.0 } else { 0.5 };
                if !try_assign_open_set(
                    model,
                    state,
                    movable,
                    &allowed,
                    df,
                    sw,
                    evaluations,
                    time_exceeded,
                ) {
                    continue;
                }
                state.evaluate_dense(model, cand_score);
                let promising = cmp_dense_lex(cand_score, cur_score) == Ordering::Less
                    || (cand_score[0] - cur_score[0]) <= 0.05 * cur_score[0].abs().max(1.0);
                if promising {
                    polish_open_targets(
                        model,
                        state,
                        is_movable,
                        cand_score,
                        &mut scratch,
                        delta_buf,
                        evaluations,
                        time_exceeded,
                    );
                }

                let is_better = cmp_dense_lex(cand_score, cur_score) == Ordering::Less;
                let accept_metropolis = if !is_better
                    && cand_score.iter().all(|v| v.is_finite())
                    && cur_score.iter().all(|v| v.is_finite())
                {
                    if let Some((k, (&cs, &bs))) = cand_score
                        .iter()
                        .zip(cur_score.iter())
                        .enumerate()
                        .find(|(_, (a, b))| (*a - *b).abs() > EPSILON)
                    {
                        let diff = cs - bs;
                        if diff > 0.0 {
                            let t_k = if k == 0 {
                                temp
                            } else {
                                (bs.abs() * 0.002).max(1e-3)
                            };
                            rng.next_f64() < (-diff / t_k).exp()
                        } else {
                            true
                        }
                    } else {
                        rng.next_f64() < 0.5
                    }
                } else {
                    false
                };

                let beat_global = cmp_dense_lex(cand_score, global_best_score) == Ordering::Less;
                if beat_global {
                    global_best_score.copy_from_slice(cand_score);
                    global_best_assign.clone_from(&state.unit_to_target);
                }

                if beat_global || is_better || accept_metropolis {
                    cur_score.copy_from_slice(cand_score);
                    return (beat_global, true);
                }
                restore_movable_snapshot(model, state, movable, &cur_snapshot);
            }
            return (false, false);
        }

        // Fallback when DualField is unavailable: random feasible facility swap.
        for _ in 0..6 {
            if time_exceeded(*evaluations) {
                break;
            }
            let t_close = open_targets[rng.range(open_targets.len())];
            let t_open1 = closed_targets[rng.range(closed_targets.len())];
            let t_open2 = closed_targets[rng.range(closed_targets.len())];
            unit_buf.clear();
            unit_buf.extend_from_slice(&target_units[t_close]);
            unit_buf.sort_by(|&a, &b| {
                model
                    .sort_demand(b)
                    .partial_cmp(&model.sort_demand(a))
                    .unwrap_or(Ordering::Equal)
            });
            allowed.fill(false);
            for (t, allow) in allowed.iter_mut().enumerate() {
                if t == t_open1
                    || t == t_open2
                    || (t != t_close && !model.drained[t] && state.target_unit_count[t] > 0)
                {
                    *allow = true;
                }
            }
            for &u in &unit_buf {
                state.unplace(model, u);
            }
            if let Some(placed) = try_place_units_allowed(
                model,
                state,
                &unit_buf,
                &allowed,
                Some(t_open1),
                delta_buf,
                evaluations,
                time_exceeded,
            ) {
                let pulled = pull_units_into_target(
                    model,
                    state,
                    t_open1,
                    is_movable,
                    evaluations,
                    time_exceeded,
                );
                if state.depend_all_ok(model) {
                    state.evaluate_dense(model, cur_score);
                    polish_open_targets(
                        model,
                        state,
                        is_movable,
                        cur_score,
                        cand_score,
                        delta_buf,
                        evaluations,
                        time_exceeded,
                    );
                    let beat_global = cmp_dense_lex(cur_score, global_best_score) == Ordering::Less;
                    if beat_global {
                        global_best_score.copy_from_slice(cur_score);
                        global_best_assign.clone_from(&state.unit_to_target);
                    }
                    return (beat_global, true);
                }
                for &(u, old_t) in pulled.iter().rev() {
                    state.unplace(model, u);
                    state.place(model, u, old_t);
                }
                for &u in placed.iter().rev() {
                    state.unplace(model, u);
                }
            }
            for &u in &unit_buf {
                state.place(model, u, t_close);
            }
        }
    }

    (false, false)
}

/// Scale-invariant Shifted Log-Sum-Exp Homotopy for `GoalKind::PeakQuotaUtilization`:
///
/// Minimizes the smooth strictly convex surrogate
/// $S_\beta(x) = \sum_{q: L_q > 0} \exp(\operatorname{clamp}(\beta_{\text{eff}} (\rho_q(x) - \rho_{\text{ref}}), -60, 60))$
/// with $\beta_{\text{eff}} = \beta / \max(\rho_{\text{ref}}, 10^{-9})$ across an increasing
/// inverse-temperature schedule $\beta \in \{4, 16, 64, 256, 1024\}$.
///
/// - For atomic units: performs $O(|Q(u, t_{\text{from}})| + |Q(u, t_{\text{to}})|)$ exact LSE
///   1-move sweeps.
/// - For splittable units: performs exact 1D convex pairwise Frank–Wolfe / Away-Step transfers on
///   the simplex (with exact `quantum_denominator`, `min_fraction`, `max_parts`, and `same_label`
///   handling), seamlessly covering atomic-to-split, split-to-split, and split-to-atomic moves.
/// - Strictly preserves all higher-priority goal tiers (`0..peak_tier`) and all hard constraints.
/// - Tracks and restores the best exact `evaluate_dense` state discovered across all temperatures.
#[allow(clippy::too_many_arguments)]
fn run_peak_quota_homotopy(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    target_sample: usize,
    rng: &mut SplitMix64,
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) {
    let peak_tier = model
        .goals
        .iter()
        .filter(|g| {
            g.weight > 0.0
                && matches!(g.kind, crate::compiled::CompiledGoalKind::PeakQuotaUtilization)
        })
        .map(|g| g.tier_idx)
        .min()
        .unwrap_or(0);

    let mut best_exact_score = cur_score.to_vec();
    let mut best_exact_atomic = state.unit_to_target.clone();
    let mut best_exact_splits = state.unit_splits.clone();

    let mut scratch: Vec<(usize, f64)> = Vec::with_capacity(16);
    let mut atomic_cands: Vec<(f64, usize)> = Vec::with_capacity(32);
    let mut split_cands: Vec<(f64, usize, usize, f64)> = Vec::with_capacity(32);
    let mut cur_parts: Vec<(usize, f64)> = Vec::with_capacity(8);

    const BETAS: [f64; 5] = [4.0, 16.0, 64.0, 256.0, 1024.0];
    const MAX_SWEEPS_PER_BETA: usize = 10;

    for &beta in &BETAS {
        if time_exceeded(*evaluations) {
            break;
        }
        for _sweep in 0..MAX_SWEEPS_PER_BETA {
            if time_exceeded(*evaluations) {
                break;
            }
            let mut rho_ref = state.peak_quota_utilization(model).max(1e-9);
            if rho_ref <= EPSILON {
                break;
            }
            let mut beta_eff = beta / rho_ref;
            let mut sweep_improved = false;

            for &u in movable {
                if time_exceeded(*evaluations) {
                    break;
                }
                let elig = model.eligible_targets_for(u);
                if elig.len() < 2 {
                    continue;
                }

                if !model.splittable[u] {
                    // Atomic 1-move minimizing shifted LSE potential.
                    let Some(from_t) = state.unit_to_target[u] else {
                        continue;
                    };
                    atomic_cands.clear();
                    if elig.len() <= target_sample {
                        for &t in elig {
                            if t == from_t {
                                continue;
                            }
                            *evaluations += 1;
                            let dlse = state.delta_quota_lse_transfer(
                                model,
                                u,
                                from_t,
                                t,
                                1.0,
                                beta_eff,
                                rho_ref,
                                &mut scratch,
                            );
                            if dlse < -1e-12 {
                                atomic_cands.push((dlse, t));
                            }
                        }
                    } else {
                        for _ in 0..target_sample {
                            let t = elig[rng.range(elig.len())];
                            if t == from_t || atomic_cands.iter().any(|&(_, ct)| ct == t) {
                                continue;
                            }
                            *evaluations += 1;
                            let dlse = state.delta_quota_lse_transfer(
                                model,
                                u,
                                from_t,
                                t,
                                1.0,
                                beta_eff,
                                rho_ref,
                                &mut scratch,
                            );
                            if dlse < -1e-12 {
                                atomic_cands.push((dlse, t));
                            }
                        }
                    }

                    if atomic_cands.is_empty() {
                        continue;
                    }
                    atomic_cands.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                    state.unplace(model, u);
                    let mut committed = false;
                    for &(_, t) in &atomic_cands {
                        if !state.can_leave_scope(model, u, from_t, t)
                            || !state.fast_can_place(model, u, t)
                        {
                            continue;
                        }
                        state.place(model, u, t);
                        let dep_ok =
                            model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                        if dep_ok {
                            let higher_ok = if peak_tier == 0 {
                                true
                            } else {
                                state.evaluate_dense(model, cand_score);
                                cmp_dense_lex(
                                    &cand_score[..peak_tier],
                                    &best_exact_score[..peak_tier],
                                ) != Ordering::Greater
                            };
                            if higher_ok {
                                sweep_improved = true;
                                committed = true;
                                break;
                            }
                        }
                        state.unplace(model, u);
                    }
                    if !committed {
                        state.place(model, u, from_t);
                    } else if beta >= 64.0 {
                        rho_ref = state.peak_quota_utilization(model).max(1e-9);
                        beta_eff = beta / rho_ref;
                    }
                } else {
                    // Splittable unit: exact 1D convex pairwise simplex transfer (Frank-Wolfe /
                    // Away-Step) covering atomic->atomic, atomic->split, split->split, split->atomic.
                    cur_parts.clear();
                    let was_atomic = if let Some(t) = state.unit_to_target[u] {
                        cur_parts.push((t, 1.0));
                        true
                    } else if let Some(parts) = state.unit_splits.get(&u) {
                        cur_parts.extend_from_slice(parts);
                        false
                    } else {
                        continue;
                    };

                    let sp = model.unit_split[u].as_ref();
                    let max_parts = sp.and_then(|s| s.max_parts).unwrap_or(usize::MAX);
                    let q_den = sp.and_then(|s| s.quantum_denominator);
                    let same_label = sp.and_then(|s| s.same_label.as_deref());

                    split_cands.clear();
                    for &(t_from, f_from) in &cur_parts {
                        if f_from <= EPSILON {
                            continue;
                        }
                        let min_f_from = sp.map_or(0.0, |s| s.min_frac_on(model, u, t_from));
                        let mut eval_to = |t_to: usize| {
                            if t_to == t_from {
                                return;
                            }
                            let to_existing = cur_parts.iter().any(|&(pt, _)| pt == t_to);
                            let only_full_replace = !to_existing && cur_parts.len() >= max_parts;

                            // `same_label` compatibility check: all parts of a multi-part split
                            // must carry `lbl` with equal value. When splitting an atomic unit
                            // (`cur_parts.len() == 1`), also compare `t_from` against `t_to` so
                            // incompatible targets can only be considered for a full atomic move
                            // and never crowd out valid splits beyond `.take(8)`.
                            let mut same_label_compatible = true;
                            if let Some(lbl) = same_label {
                                let to_lbl = model.target_labels[t_to].get(lbl);
                                for &(pt, _) in &cur_parts {
                                    if pt == t_from && only_full_replace {
                                        continue;
                                    }
                                    match (model.target_labels[pt].get(lbl), to_lbl) {
                                        (Some(p_lbl), Some(tl))
                                            if crate::model::values_equal(p_lbl, tl) => {}
                                        _ => {
                                            same_label_compatible = false;
                                            break;
                                        }
                                    }
                                }
                                if !same_label_compatible && cur_parts.len() > 1 {
                                    return;
                                }
                            }
                            let effective_only_full_replace = only_full_replace
                                || (cur_parts.len() == 1 && !same_label_compatible);
                            let min_f_to = sp.map_or(0.0, |s| s.min_frac_on(model, u, t_to));

                            *evaluations += 1;
                            if let Some((df, dlse)) = best_lse_transfer_step(
                                model,
                                state,
                                u,
                                t_from,
                                t_to,
                                f_from,
                                to_existing,
                                effective_only_full_replace,
                                min_f_from,
                                min_f_to,
                                q_den,
                                beta_eff,
                                rho_ref,
                                &mut scratch,
                            ) {
                                split_cands.push((dlse, t_from, t_to, df));
                            }
                        };

                        if elig.len() <= target_sample {
                            for &t_to in elig {
                                eval_to(t_to);
                            }
                        } else {
                            for &(pt, _) in &cur_parts {
                                if pt != t_from {
                                    eval_to(pt);
                                }
                            }
                            for _ in 0..target_sample {
                                let t_to = elig[rng.range(elig.len())];
                                eval_to(t_to);
                            }
                        }
                    }

                    if split_cands.is_empty() {
                        continue;
                    }
                    split_cands.sort_by(|a, b| {
                        a.0.total_cmp(&b.0)
                            .then_with(|| a.1.cmp(&b.1))
                            .then_with(|| a.2.cmp(&b.2))
                    });

                    // Unplace `u` once, try candidate transfers in ascending LSE-delta order.
                    let old_atomic = if was_atomic {
                        let t = cur_parts[0].0;
                        state.unplace(model, u);
                        Some(t)
                    } else {
                        None
                    };
                    let old_split = if !was_atomic {
                        state.unplace_split(model, u)
                    } else {
                        None
                    };

                    let mut committed = false;
                    for &(_, t_from, t_to, df) in split_cands.iter().take(8) {
                        let mut new_parts: Vec<(usize, f64)> =
                            Vec::with_capacity(cur_parts.len() + 1);
                        if let Some(q) = q_den {
                            // Exact integer-tick arithmetic so quantized weights never drift off-grid.
                            let qf = q as f64;
                            let df_ticks = (df * qf).round() as u32;
                            if df_ticks == 0 {
                                continue;
                            }
                            let mut tick_parts: Vec<(usize, u32)> =
                                Vec::with_capacity(cur_parts.len() + 1);
                            let mut found_to = false;
                            let mut valid_ticks = true;
                            for &(pt, pf) in &cur_parts {
                                let pt_ticks = (pf * qf).round() as u32;
                                if pt == t_from {
                                    if df_ticks > pt_ticks {
                                        valid_ticks = false;
                                        break;
                                    }
                                    let rem = pt_ticks - df_ticks;
                                    if rem > 0 {
                                        tick_parts.push((pt, rem));
                                    }
                                } else if pt == t_to {
                                    tick_parts.push((pt, pt_ticks + df_ticks));
                                    found_to = true;
                                } else if pt_ticks > 0 {
                                    tick_parts.push((pt, pt_ticks));
                                }
                            }
                            if !valid_ticks {
                                continue;
                            }
                            if !found_to {
                                tick_parts.push((t_to, df_ticks));
                            }
                            let sum_ticks: u32 = tick_parts.iter().map(|&(_, tk)| tk).sum();
                            if sum_ticks != q {
                                continue;
                            }
                            for (pt, tk) in tick_parts {
                                new_parts.push((pt, (tk as f64) / qf));
                            }
                        } else {
                            let mut found_to = false;
                            for &(pt, pf) in &cur_parts {
                                if pt == t_from {
                                    let rem = pf - df;
                                    if rem > EPSILON {
                                        new_parts.push((pt, rem));
                                    }
                                } else if pt == t_to {
                                    new_parts.push((pt, pf + df));
                                    found_to = true;
                                } else {
                                    new_parts.push((pt, pf));
                                }
                            }
                            if !found_to && df > EPSILON {
                                new_parts.push((t_to, df));
                            }
                            // Normalize tiny float drift so continuous parts sum to exact 1.0.
                            let sum_f: f64 = new_parts.iter().map(|&(_, f)| f).sum();
                            if sum_f <= EPSILON {
                                continue;
                            }
                            if (sum_f - 1.0).abs() > 1e-12 {
                                for (_, f) in &mut new_parts {
                                    *f /= sum_f;
                                }
                            }
                        }

                        if new_parts.len() == 1 {
                            let target_t = new_parts[0].0;
                            if !state.fast_can_place(model, u, target_t) {
                                continue;
                            }
                            state.place(model, u, target_t);
                            let dep_ok =
                                model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                            if dep_ok {
                                let higher_ok = if peak_tier == 0 {
                                    true
                                } else {
                                    state.evaluate_dense(model, cand_score);
                                    cmp_dense_lex(
                                        &cand_score[..peak_tier],
                                        &best_exact_score[..peak_tier],
                                    ) != Ordering::Greater
                                };
                                if higher_ok {
                                    sweep_improved = true;
                                    committed = true;
                                    break;
                                }
                            }
                            state.unplace(model, u);
                        } else {
                            if !state.can_place_split_parts(model, u, &new_parts) {
                                continue;
                            }
                            state.place_split(model, u, new_parts);
                            let dep_ok =
                                model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                            if dep_ok {
                                let higher_ok = if peak_tier == 0 {
                                    true
                                } else {
                                    state.evaluate_dense(model, cand_score);
                                    cmp_dense_lex(
                                        &cand_score[..peak_tier],
                                        &best_exact_score[..peak_tier],
                                    ) != Ordering::Greater
                                };
                                if higher_ok {
                                    sweep_improved = true;
                                    committed = true;
                                    break;
                                }
                            }
                            state.unplace_split(model, u);
                        }
                    }

                    if !committed {
                        if let Some(t) = old_atomic {
                            state.place(model, u, t);
                        } else if let Some(parts) = old_split {
                            state.place_split(model, u, parts);
                        }
                    } else if beta >= 64.0 {
                        rho_ref = state.peak_quota_utilization(model).max(1e-9);
                        beta_eff = beta / rho_ref;
                    }
                }
            }

            if sweep_improved {
                state.evaluate_dense(model, cand_score);
                if cmp_dense_lex(cand_score, &best_exact_score) == Ordering::Less {
                    best_exact_score.copy_from_slice(cand_score);
                    best_exact_atomic.clone_from(&state.unit_to_target);
                    best_exact_splits.clone_from(&state.unit_splits);
                }
            } else {
                break;
            }
        }
    }

    // Restore the best exact `evaluate_dense` state discovered across all temperatures.
    state.evaluate_dense(model, cur_score);
    if cmp_dense_lex(&best_exact_score, cur_score) == Ordering::Less {
        let mut rebuilt = AssignmentState::new(model);
        for (u, &opt_t) in best_exact_atomic.iter().enumerate() {
            if let Some(t) = opt_t {
                rebuilt.place(model, u, t);
            }
        }
        for (u, parts) in best_exact_splits {
            rebuilt.place_split(model, u, parts);
        }
        *state = rebuilt;
        state.evaluate_dense(model, cur_score);
    }

    // For atomic movable units, break discrete local minima via:
    // 1. Virtual Relax-Then-Round (Convex Shifted LSE Relaxation + Raghavan 1988
    //    Log-Space Conditional-Expectation MGF Rounding).
    // 2. Bottleneck Ejection Chains (2-move compound ejection q* -> q2 — Glover 1996).
    let has_atomic_movable = movable
        .iter()
        .any(|&u| !model.splittable[u] && state.unit_to_target[u].is_some());
    if has_atomic_movable && model.num_quotas > 0 && !time_exceeded(*evaluations) {
        run_atomic_relax_and_round(
            model,
            state,
            movable,
            peak_tier,
            cur_score,
            cand_score,
            target_sample,
            rng,
            evaluations,
            time_exceeded,
        );
        if !time_exceeded(*evaluations) {
            run_bottleneck_ejection_chains(
                model,
                state,
                movable,
                peak_tier,
                cur_score,
                cand_score,
                evaluations,
                time_exceeded,
            );
        }
    }
}

/// Computes the optimal feasible step `df` in `(0, f_from]` and its exact Shifted LSE delta
/// when transferring fraction `df` of splittable unit `u` from `t_from` to `t_to`.
/// Uses the strict convexity of $S_\beta(\text{df})$ for $O(|Q|)$ directional-derivative
/// screening and 16-iteration bisection on $g'(\text{df}) = 0$ (evaluating both `lo` and midpoint
/// so steep high-$\beta$ walls never reject a strictly improving `lo`).
#[allow(clippy::too_many_arguments)]
fn best_lse_transfer_step(
    model: &CompiledModel,
    state: &AssignmentState,
    u: usize,
    t_from: usize,
    t_to: usize,
    f_from: f64,
    to_existing: bool,
    only_full_replace: bool,
    min_f_from: f64,
    min_f_to: f64,
    q_den: Option<u32>,
    beta_eff: f64,
    rho_ref: f64,
    scratch: &mut Vec<(usize, f64)>,
) -> Option<(f64, f64)> {
    scratch.clear();
    model.for_each_matching_quota(u, t_from, |q, resource_idx, _limit, _soft| {
        let inv_lim = model.quota_inv_limit[q];
        if inv_lim > 0.0 {
            let dec = match resource_idx {
                Some(ri) => model.demand_on(u, t_from, ri),
                None => 1.0,
            };
            if dec > 0.0 {
                scratch.push((q, -dec));
            }
        }
    });
    model.for_each_matching_quota(u, t_to, |q, resource_idx, _limit, _soft| {
        let inv_lim = model.quota_inv_limit[q];
        if inv_lim > 0.0 {
            let inc = match resource_idx {
                Some(ri) => model.demand_on(u, t_to, ri),
                None => 1.0,
            };
            if inc > 0.0 {
                if let Some(entry) = scratch.iter_mut().find(|(eq, _)| *eq == q) {
                    entry.1 += inc;
                } else {
                    scratch.push((q, inc));
                }
            }
        }
    });

    // Retain only quotas with a non-zero net change.
    scratch.retain(|&(_, c)| c.abs() > EPSILON);
    if scratch.is_empty() {
        return None;
    }

    let eval_deriv = |df: f64| -> f64 {
        let mut g = 0.0_f64;
        for &(q, c) in scratch.iter() {
            let inv_lim = model.quota_inv_limit[q];
            let rho = (state.quota_used[q] + c * df).max(0.0) * inv_lim;
            let arg = beta_eff * (rho - rho_ref);
            if arg >= -60.0 {
                g += beta_eff * (c * inv_lim) * arg.min(60.0).exp();
            }
        }
        g
    };

    // Strict convexity: if directional derivative at 0 is >= 0, no positive df can decrease S_beta.
    if eval_deriv(0.0) >= -1e-12 {
        return None;
    }

    let eval_delta = |df: f64| -> f64 {
        let mut d = 0.0_f64;
        for &(q, c) in scratch.iter() {
            let inv_lim = model.quota_inv_limit[q];
            let cur = state.quota_used[q];
            let rho_old = cur * inv_lim;
            let rho_new = (cur + c * df).max(0.0) * inv_lim;
            let e_old = (beta_eff * (rho_old - rho_ref)).clamp(-60.0, 60.0).exp();
            let e_new = (beta_eff * (rho_new - rho_ref)).clamp(-60.0, 60.0).exp();
            d += e_new - e_old;
        }
        d
    };

    if only_full_replace {
        if !to_existing && f_from < 1.0 - EPSILON && min_f_to > 0.0 && f_from + EPSILON < min_f_to {
            return None;
        }
        let d = eval_delta(f_from);
        return if d < -1e-12 { Some((f_from, d)) } else { None };
    }

    // Unconstrained 1D convex minimizer on [0, f_from].
    let df_star = if eval_deriv(f_from) <= 0.0 {
        f_from
    } else {
        let mut lo = 0.0_f64;
        let mut hi = f_from;
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            if eval_deriv(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mid = 0.5 * (lo + hi);
        if lo > 0.0 && eval_delta(lo) < eval_delta(mid) {
            lo
        } else {
            mid
        }
    };

    // Build discrete/feasible candidate steps respecting `quantum_denominator`, `min_f_from`, and
    // `min_f_to` (note: a full atomic transfer `df == 1.0` leaves `new_parts.len() == 1` and is
    // not constrained by split-only `min_fraction` / `min_amount`).
    let mut best: Option<(f64, f64)> = None;
    let mut consider = |df: f64| {
        if df <= EPSILON || df > f_from + EPSILON {
            return;
        }
        let df = df.min(f_from);
        let rem = f_from - df;
        if !to_existing && df < 1.0 - EPSILON && min_f_to > 0.0 && df + EPSILON < min_f_to {
            return;
        }
        if rem > EPSILON && min_f_from > 0.0 && rem + EPSILON < min_f_from {
            return;
        }
        let d = eval_delta(df);
        if d < -1e-12 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((df, d));
        }
    };

    if let Some(q) = q_den {
        let qf = q as f64;
        let max_ticks = (f_from * qf).round() as u32;
        if max_ticks == 0 {
            return None;
        }
        let t_lo = ((df_star * qf).floor() as u32).clamp(1, max_ticks);
        let t_hi = ((df_star * qf).ceil() as u32).clamp(1, max_ticks);
        consider((t_lo as f64) / qf);
        if t_hi != t_lo {
            consider((t_hi as f64) / qf);
        }
        if !to_existing && min_f_to > 0.0 && min_f_to.is_finite() {
            let min_to_ticks = (min_f_to * qf - 1e-9).ceil().max(1.0) as u32;
            if min_to_ticks <= max_ticks {
                consider((min_to_ticks as f64) / qf);
            }
        }
        if min_f_from > 0.0 && min_f_from.is_finite() {
            let min_from_ticks = (min_f_from * qf - 1e-9).ceil().max(1.0) as u32;
            if max_ticks > min_from_ticks {
                consider(((max_ticks - min_from_ticks) as f64) / qf);
            }
        }
        consider((max_ticks as f64) / qf);
    } else {
        consider(df_star);
        if min_f_to > 0.0 || min_f_from > 0.0 {
            if !to_existing && min_f_to.is_finite() && df_star < min_f_to {
                consider(min_f_to);
            }
            let rem = f_from - df_star;
            if min_f_from > 0.0
                && min_f_from.is_finite()
                && rem > EPSILON
                && rem < min_f_from
                && f_from > min_f_from
            {
                consider(f_from - min_f_from);
            }
            consider(f_from);
        }
    }

    best
}

/// Virtual Relax-Then-Round for atomic `GoalKind::PeakQuotaUtilization`:
/// 1. Stage 1 relaxes quotas only, lifting atomic movable units into continuous probability
///    distributions over their eligible targets on a lightweight `rel_quota: Vec<f64>` and solving
///    the convex Shifted LSE relaxation via 1D pairwise Frank-Wolfe coordinate descent.
/// 2. Stage 2 rounds units via **Raghavan (1988) Log-Space Conditional-Expectation MGF Rounding**:
///    precomputes exact per-unit log-MGF factors $\ln M_{q, u} = \ln(\sum_t p_{u, t} \exp(\beta c_{q, u, t} / L_q))$
///    stably via log-sum-exp, maintains `placed_rho[q]` and `log_prod[q] = sum_{v unrounded} ln M_{q, v}`,
///    and selects the `fast_can_place`-feasible target minimizing exact per-target log-sum-exp
///    $\ln \Delta \Phi(u \to t)$ without clamping. Because Stage 1 relaxes quotas only and Stage 2
///    filters candidates by `fast_can_place`, the Raghavan conditional-expectation upper-bound
///    invariant holds strictly on pure quota instances and serves as a guided rounding heuristic
///    when additional hard constraints prune support targets.
/// 3. Verifies 100% hard feasibility, runs a short atomic LSE polish, and adopts the result if
///    and only if exact `evaluate_dense` strictly improves `cur_score`.
#[allow(clippy::too_many_arguments)]
fn run_atomic_relax_and_round(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    peak_tier: usize,
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    target_sample: usize,
    rng: &mut SplitMix64,
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) {
    let atomic_movable: Vec<usize> = movable
        .iter()
        .copied()
        .filter(|&u| {
            !model.splittable[u]
                && state.unit_to_target[u].is_some()
                && model.eligible_targets_for(u).len() >= 2
        })
        .collect();
    if atomic_movable.is_empty() || atomic_movable.len() > 5_000 {
        return;
    }

    let n_atom = atomic_movable.len();
    let mut rel_quota = state.quota_used.clone();
    let mut rel_parts: Vec<Vec<(usize, f64)>> = atomic_movable
        .iter()
        .map(|&u| vec![(state.unit_to_target[u].unwrap(), 1.0)])
        .collect();
    let mut scratch: Vec<(usize, f64)> = Vec::with_capacity(16);

    let peak_of = |rq: &[f64]| -> f64 {
        let mut mx = 0.0_f64;
        for (&used, &inv_lim) in rq.iter().zip(model.quota_inv_limit.iter()) {
            if inv_lim > 0.0 {
                let v = used * inv_lim;
                if v > mx {
                    mx = v;
                }
            }
        }
        mx
    };

    let apply_rel = |rq: &mut [f64], u: usize, t: usize, delta_frac: f64| {
        model.for_each_matching_quota(u, t, |q, resource_idx, _limit, _soft| {
            if model.quota_inv_limit[q] > 0.0 {
                let inc = match resource_idx {
                    Some(ri) => model.demand_on(u, t, ri) * delta_frac,
                    None => delta_frac,
                };
                rq[q] = (rq[q] + inc).max(0.0);
            }
        });
    };

    // Helper: one fractional pairwise Frank-Wolfe sweep over units in `active`.
    let mut fractional_sweep = |rq: &mut [f64],
                                rparts: &mut [Vec<(usize, f64)>],
                                active: &[usize],
                                beta: f64,
                                evaluations: &mut u64,
                                rng: &mut SplitMix64|
     -> bool {
        let mut rho_ref = peak_of(rq).max(1e-9);
        if rho_ref <= EPSILON {
            return false;
        }
        let mut beta_eff = beta / rho_ref;
        let mut improved = false;

        for &idx in active {
            if time_exceeded(*evaluations) {
                break;
            }
            let u = atomic_movable[idx];
            let elig = model.eligible_targets_for(u);

            let mut best_move: Option<(f64, usize, usize, f64)> = None;
            for &(t_from, f_from) in &rparts[idx] {
                if f_from <= EPSILON {
                    continue;
                }
                let mut eval_to = |t_to: usize| {
                    if t_to == t_from {
                        return;
                    }
                    *evaluations += 1;
                    scratch.clear();
                    model.for_each_matching_quota(u, t_from, |q, ri, _, _| {
                        if model.quota_inv_limit[q] > 0.0 {
                            let dec = match ri {
                                Some(r) => model.demand_on(u, t_from, r),
                                None => 1.0,
                            };
                            if dec > 0.0 {
                                scratch.push((q, -dec));
                            }
                        }
                    });
                    model.for_each_matching_quota(u, t_to, |q, ri, _, _| {
                        if model.quota_inv_limit[q] > 0.0 {
                            let inc = match ri {
                                Some(r) => model.demand_on(u, t_to, r),
                                None => 1.0,
                            };
                            if inc > 0.0 {
                                if let Some(e) = scratch.iter_mut().find(|(eq, _)| *eq == q) {
                                    e.1 += inc;
                                } else {
                                    scratch.push((q, inc));
                                }
                            }
                        }
                    });
                    scratch.retain(|&(_, c)| c.abs() > EPSILON);
                    if scratch.is_empty() {
                        return;
                    }

                    let eval_deriv = |df: f64| -> f64 {
                        let mut g = 0.0_f64;
                        for &(q, c) in &scratch {
                            let inv = model.quota_inv_limit[q];
                            let rho = (rq[q] + c * df).max(0.0) * inv;
                            let arg = beta_eff * (rho - rho_ref);
                            if arg >= -60.0 {
                                g += beta_eff * (c * inv) * arg.min(60.0).exp();
                            }
                        }
                        g
                    };
                    if eval_deriv(0.0) >= -1e-12 {
                        return;
                    }
                    let eval_delta = |df: f64| -> f64 {
                        let mut d = 0.0_f64;
                        for &(q, c) in &scratch {
                            let inv = model.quota_inv_limit[q];
                            let r0 = rq[q] * inv;
                            let r1 = (rq[q] + c * df).max(0.0) * inv;
                            d += (beta_eff * (r1 - rho_ref)).clamp(-60.0, 60.0).exp()
                                - (beta_eff * (r0 - rho_ref)).clamp(-60.0, 60.0).exp();
                        }
                        d
                    };
                    let (df, dlse) = if eval_deriv(f_from) <= 0.0 {
                        (f_from, eval_delta(f_from))
                    } else {
                        let mut lo = 0.0_f64;
                        let mut hi = f_from;
                        for _ in 0..16 {
                            let mid = 0.5 * (lo + hi);
                            if eval_deriv(mid) < 0.0 {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        let mid = 0.5 * (lo + hi);
                        let d_mid = eval_delta(mid);
                        if lo > 0.0 {
                            let d_lo = eval_delta(lo);
                            if d_lo < d_mid {
                                (lo, d_lo)
                            } else {
                                (mid, d_mid)
                            }
                        } else {
                            (mid, d_mid)
                        }
                    };
                    if df <= 1e-6 {
                        return;
                    }
                    if dlse < -1e-12 && best_move.is_none_or(|(bd, _, _, _)| dlse < bd) {
                        best_move = Some((dlse, t_from, t_to, df));
                    }
                };

                if elig.len() <= target_sample {
                    for &t_to in elig {
                        eval_to(t_to);
                    }
                } else {
                    for _ in 0..target_sample {
                        eval_to(elig[rng.range(elig.len())]);
                    }
                }
            }

            if let Some((_, t_from, t_to, df)) = best_move {
                apply_rel(rq, u, t_from, -df);
                apply_rel(rq, u, t_to, df);
                let mut found_to = false;
                for p in &mut rparts[idx] {
                    if p.0 == t_from {
                        p.1 -= df;
                    } else if p.0 == t_to {
                        p.1 += df;
                        found_to = true;
                    }
                }
                if !found_to {
                    rparts[idx].push((t_to, df));
                }
                rparts[idx].retain(|&(_, f)| f > 1e-6);
                let sum_f: f64 = rparts[idx].iter().map(|&(_, f)| f).sum();
                if sum_f > EPSILON && (sum_f - 1.0).abs() > 1e-12 {
                    for (_, f) in &mut rparts[idx] {
                        *f /= sum_f;
                    }
                }
                improved = true;
                if beta >= 64.0 {
                    rho_ref = peak_of(rq).max(1e-9);
                    beta_eff = beta / rho_ref;
                }
            }
        }
        improved
    };

    // Stage 1: Solve convex continuous relaxation on `rel_quota`.
    let all_indices: Vec<usize> = (0..n_atom).collect();
    for &beta in &[4.0_f64, 16.0, 64.0, 256.0] {
        if time_exceeded(*evaluations) {
            break;
        }
        for _ in 0..6 {
            if time_exceeded(*evaluations) {
                break;
            }
            if !fractional_sweep(
                &mut rel_quota,
                &mut rel_parts,
                &all_indices,
                beta,
                evaluations,
                rng,
            ) {
                break;
            }
        }
    }

    if time_exceeded(*evaluations) {
        return;
    }

    // Stage 2: Raghavan (1988) Log-Space Conditional-Expectation MGF Rounding directly into a
    // hard-feasible `AssignmentState`.
    let mut is_atom_movable = vec![false; model.num_units()];
    for &u in &atomic_movable {
        is_atom_movable[u] = true;
    }

    let mut cand_state = AssignmentState::new(model);
    for (u, &opt_t) in state.unit_to_target.iter().enumerate() {
        if !is_atom_movable[u]
            && let Some(t) = opt_t
        {
            cand_state.place(model, u, t);
        }
    }
    for (&u, parts) in &state.unit_splits {
        cand_state.place_split(model, u, parts.clone());
    }

    let mut placed_rho = vec![0.0_f64; model.num_quotas];
    let mut active_quotas = 0usize;
    for (q, (&used, &inv)) in cand_state
        .quota_used
        .iter()
        .zip(model.quota_inv_limit.iter())
        .enumerate()
    {
        if inv > 0.0 {
            placed_rho[q] = used * inv;
            active_quotas += 1;
        }
    }
    if active_quotas == 0 {
        return;
    }

    let rho_frac = peak_of(&rel_quota).max(1e-9);
    let beta_round = (4.0 * ((active_quotas as f64) + 2.0).ln()).clamp(12.0, 64.0);
    let beta_eff = beta_round / rho_frac;

    // Precompute exact per-unit log-MGF factors `ln M_{q, u} = ln(sum_t p_{u,t} exp(beta * c_{q,u,t} / L_q))`
    // stably via log-sum-exp, and accumulate `log_prod[q] = sum_{v unrounded} ln M_{q, v}`.
    let mut log_prod = vec![0.0_f64; model.num_quotas];
    let mut unit_log_mgf: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_atom];
    let mut mgf_terms: Vec<(usize, f64, f64)> = Vec::with_capacity(32);

    for idx in 0..n_atom {
        if time_exceeded(*evaluations) {
            return;
        }
        let u = atomic_movable[idx];
        mgf_terms.clear();
        for &(pt, pf) in &rel_parts[idx] {
            if pf <= 0.0 {
                continue;
            }
            model.for_each_matching_quota(u, pt, |q, ri, _, _| {
                let inv = model.quota_inv_limit[q];
                if inv > 0.0 {
                    let load = match ri {
                        Some(r) => model.demand_on(u, pt, r),
                        None => 1.0,
                    };
                    if load > 0.0 {
                        mgf_terms.push((q, pf, beta_eff * load * inv));
                    }
                }
            });
        }
        if mgf_terms.is_empty() {
            continue;
        }
        mgf_terms.sort_unstable_by_key(|&(q, _, _)| q);
        let mut i = 0;
        while i < mgf_terms.len() {
            let q = mgf_terms[i].0;
            let mut j = i;
            let mut p_touched = 0.0_f64;
            let mut max_a = 0.0_f64;
            while j < mgf_terms.len() && mgf_terms[j].0 == q {
                p_touched += mgf_terms[j].1;
                if mgf_terms[j].2 > max_a {
                    max_a = mgf_terms[j].2;
                }
                j += 1;
            }
            let p_zero = (1.0 - p_touched).max(0.0);
            let mut sum_exp = if p_zero > 0.0 {
                p_zero * (-max_a).exp()
            } else {
                0.0
            };
            for &(_, pf, a) in &mgf_terms[i..j] {
                sum_exp += pf * (a - max_a).exp();
            }
            let ln_m = if sum_exp > 0.0 {
                (max_a + sum_exp.ln()).max(0.0)
            } else {
                0.0
            };
            if ln_m > 0.0 {
                unit_log_mgf[idx].push((q, ln_m));
                log_prod[q] += ln_m;
            }
            i = j;
        }
    }

    // Round largest-demand units first (breaking ties by higher fractionality) so big units
    // secure hard-feasible slots before smaller units while preserving exact MGF expectations.
    let mut round_order: Vec<(f64, f64, usize)> = (0..n_atom)
        .map(|idx| {
            let max_f = rel_parts[idx]
                .iter()
                .map(|&(_, f)| f)
                .fold(0.0_f64, f64::max);
            (model.sort_demand(atomic_movable[idx]), 1.0 - max_f, idx)
        })
        .collect();
    round_order.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut cand_targets: Vec<usize> = Vec::with_capacity(target_sample.min(model.num_targets()));
    let mut scratch_terms: Vec<f64> = Vec::with_capacity(16);
    for &(_, _, idx) in &round_order {
        if time_exceeded(*evaluations) {
            return;
        }
        let u = atomic_movable[idx];
        // Condition out unit `u`'s MGF factor before scoring candidate atomic placements.
        for &(q, ln_m) in &unit_log_mgf[idx] {
            log_prod[q] = (log_prod[q] - ln_m).max(0.0);
        }

        let elig = model.eligible_targets_for(u);
        cand_targets.clear();
        if elig.len() <= target_sample {
            for &t in elig {
                if time_exceeded(*evaluations) {
                    return;
                }
                *evaluations += 1;
                if cand_state.fast_can_place(model, u, t) {
                    cand_targets.push(t);
                }
            }
        } else {
            for &(pt, _) in &rel_parts[idx] {
                if time_exceeded(*evaluations) {
                    return;
                }
                *evaluations += 1;
                if cand_state.fast_can_place(model, u, pt) {
                    cand_targets.push(pt);
                }
            }
            if cand_targets.is_empty() {
                for &t in elig {
                    if time_exceeded(*evaluations) {
                        return;
                    }
                    *evaluations += 1;
                    if cand_state.fast_can_place(model, u, t) {
                        cand_targets.push(t);
                        if cand_targets.len() >= target_sample {
                            break;
                        }
                    }
                }
            }
        }
        if cand_targets.is_empty() {
            return;
        }

        let best_t = select_raghavan_target(
            model,
            u,
            &cand_targets,
            beta_eff,
            &placed_rho,
            &log_prod,
            &mut scratch_terms,
        );

        cand_state.place(model, u, best_t);
        model.for_each_matching_quota(u, best_t, |q, ri, _, _| {
            let inv = model.quota_inv_limit[q];
            if inv > 0.0 {
                let inc = match ri {
                    Some(r) => model.demand_on(u, best_t, r),
                    None => 1.0,
                };
                if inc > 0.0 {
                    placed_rho[q] += inc * inv;
                }
            }
        });
    }

    if (!model.depend_table_sizes.is_empty() && !cand_state.depend_all_ok(model))
        || cand_state.violation_score(model) > EPSILON
    {
        return;
    }

    // Adopt rounded state immediately if it already beats `cur_score`, then polish a clone so
    // an LSE-only polish step can never discard an already-improving rounded solution.
    cand_state.evaluate_dense(model, cand_score);
    if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
        *state = cand_state.clone();
        cur_score.copy_from_slice(cand_score);
    }

    // Short atomic LSE 1-move polish on `cand_state`.
    for &beta in &[64.0_f64, 256.0, 1024.0] {
        for _ in 0..3 {
            if time_exceeded(*evaluations) {
                break;
            }
            let mut rho_ref = cand_state.peak_quota_utilization(model).max(1e-9);
            let mut beta_eff = beta / rho_ref;
            let mut changed = false;
            for &u in &atomic_movable {
                if time_exceeded(*evaluations) {
                    break;
                }
                let Some(from_t) = cand_state.unit_to_target[u] else {
                    continue;
                };
                let elig = model.eligible_targets_for(u);
                let mut best_t: Option<usize> = None;
                let mut best_dlse = -1e-12;
                let check_len = elig.len().min(target_sample);
                for &t in elig.iter().take(check_len) {
                    if t == from_t {
                        continue;
                    }
                    *evaluations += 1;
                    let dlse = cand_state.delta_quota_lse_transfer(
                        model,
                        u,
                        from_t,
                        t,
                        1.0,
                        beta_eff,
                        rho_ref,
                        &mut scratch,
                    );
                    if dlse < best_dlse {
                        best_dlse = dlse;
                        best_t = Some(t);
                    }
                }
                if let Some(t) = best_t {
                    cand_state.unplace(model, u);
                    if cand_state.can_leave_scope(model, u, from_t, t)
                        && cand_state.fast_can_place(model, u, t)
                    {
                        cand_state.place(model, u, t);
                        let dep_ok =
                            model.depend_table_sizes.is_empty() || cand_state.depend_all_ok(model);
                        if dep_ok {
                            let higher_ok = if peak_tier == 0 {
                                true
                            } else {
                                cand_state.evaluate_dense(model, cand_score);
                                cmp_dense_lex(&cand_score[..peak_tier], &cur_score[..peak_tier])
                                    != Ordering::Greater
                            };
                            if higher_ok {
                                changed = true;
                                rho_ref = cand_state.peak_quota_utilization(model).max(1e-9);
                                beta_eff = beta / rho_ref;
                                continue;
                            }
                        }
                        cand_state.unplace(model, u);
                    }
                    cand_state.place(model, u, from_t);
                }
            }
            if !changed {
                break;
            }
        }
    }

    cand_state.evaluate_dense(model, cand_score);
    if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
        *state = cand_state;
        cur_score.copy_from_slice(cand_score);
    }
}

/// Selects the candidate target minimizing exact per-target log-sum-exp of positive Raghavan MGF
/// increments $\ln \Delta\Phi(u \to t) = \ln \sum_q e^{\text{post\_l}_q}(1 - e^{-d_q})$ with zero
/// clamping and zero overflow/underflow across the full `f64` range. Preserves candidate order on
/// exact ties (requires strictly `< best_log_dphi - 1e-12`).
fn select_raghavan_target(
    model: &CompiledModel,
    u: usize,
    cand_targets: &[usize],
    beta_eff: f64,
    placed_rho: &[f64],
    log_prod: &[f64],
    scratch_terms: &mut Vec<f64>,
) -> usize {
    let mut best_t = cand_targets[0];
    let mut best_log_dphi = f64::INFINITY;
    for (ci, &t) in cand_targets.iter().enumerate() {
        scratch_terms.clear();
        let mut max_l = f64::NEG_INFINITY;
        model.for_each_matching_quota(u, t, |q, ri, _, _| {
            let inv = model.quota_inv_limit[q];
            if inv > 0.0 {
                let inc = match ri {
                    Some(r) => model.demand_on(u, t, r),
                    None => 1.0,
                };
                if inc > 0.0 {
                    let d = beta_eff * inc * inv;
                    let post_l = beta_eff * placed_rho[q] + log_prod[q] + d;
                    let log_factor = if d >= 40.0 {
                        0.0
                    } else {
                        (-(-d).exp_m1()).ln()
                    };
                    let term_l = post_l + log_factor;
                    if term_l > max_l {
                        max_l = term_l;
                    }
                    scratch_terms.push(term_l);
                }
            }
        });
        let log_dphi = if scratch_terms.is_empty() {
            f64::NEG_INFINITY
        } else {
            let mut sum_exp = 0.0_f64;
            for &tl in scratch_terms.iter() {
                sum_exp += (tl - max_l).exp();
            }
            max_l + sum_exp.ln()
        };
        if ci == 0 || log_dphi < best_log_dphi - 1e-12 {
            best_log_dphi = log_dphi;
            best_t = t;
        }
    }
    best_t
}

/// Bottleneck Ejection Chains (2-move compound ejection $q^* \to q_2$, Glover 1996):
/// Repeatedly identifies the exact bottleneck quota $q^* = \arg\max_q \rho_q$ and searches for
/// either a 1-move or a 2-move compound ejection (`u1` off $q^*$ onto `t1_new` creating new peak
/// $q_2$, immediately followed by `u2` off $q_2$ onto `t2_new`) that strictly improves the exact
/// `evaluate_dense` score while preserving all hard constraints and higher-priority tiers.
#[allow(clippy::too_many_arguments)]
fn run_bottleneck_ejection_chains(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    peak_tier: usize,
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    evaluations: &mut u64,
    time_exceeded: &impl Fn(u64) -> bool,
) {
    if movable.len() > 5_000 {
        return;
    }
    let peak_with_idx = |st: &AssignmentState| -> (f64, Option<usize>) {
        let mut mx = 0.0_f64;
        let mut q_mx = None;
        for (q, (&used, &inv)) in st
            .quota_used
            .iter()
            .zip(model.quota_inv_limit.iter())
            .enumerate()
        {
            if inv > 0.0 {
                let v = used * inv;
                if v > mx {
                    mx = v;
                    q_mx = Some(q);
                }
            }
        }
        (mx, q_mx)
    };

    let load_on_quota = |u: usize, t: usize, q_target: usize| -> f64 {
        let mut load = 0.0_f64;
        model.for_each_matching_quota(u, t, |q, ri, _, _| {
            if q == q_target {
                load += match ri {
                    Some(r) => model.demand_on(u, t, r),
                    None => 1.0,
                };
            }
        });
        load
    };

    let mut q_star_units: Vec<(f64, usize, usize)> = Vec::new();
    let mut q2_units: Vec<(f64, usize, usize)> = Vec::new();

    for _round in 0..16 {
        if time_exceeded(*evaluations) {
            break;
        }
        let (cur_peak, Some(q_star)) = peak_with_idx(state) else {
            break;
        };
        if cur_peak <= EPSILON {
            break;
        }

        // Collect atomic movable units loading q_star (descending load on q_star).
        q_star_units.clear();
        for &u in movable {
            if !model.splittable[u]
                && let Some(t) = state.unit_to_target[u]
            {
                let l = load_on_quota(u, t, q_star);
                if l > EPSILON {
                    q_star_units.push((l, u, t));
                }
            }
        }
        if q_star_units.is_empty() {
            break;
        }
        q_star_units.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut committed_round = false;

        'outer: for &(l1, u1, t1) in q_star_units.iter().take(32) {
            if time_exceeded(*evaluations) {
                break;
            }
            let elig1 = model.eligible_targets_for(u1);
            for &t1_new in elig1.iter().take(16) {
                if time_exceeded(*evaluations) {
                    break 'outer;
                }
                if t1_new == t1 {
                    continue;
                }
                // Must strictly reduce load on q_star.
                if load_on_quota(u1, t1_new, q_star) >= l1 - EPSILON {
                    continue;
                }
                *evaluations += 1;

                state.unplace(model, u1);
                if !state.can_leave_scope(model, u1, t1, t1_new)
                    || !state.fast_can_place(model, u1, t1_new)
                {
                    state.place(model, u1, t1);
                    continue;
                }
                state.place(model, u1, t1_new);
                let dep1_ok = model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                let (mid_peak, q2_opt) = peak_with_idx(state);

                // Direct 1-move improvement.
                if dep1_ok && mid_peak < cur_peak - EPSILON {
                    state.evaluate_dense(model, cand_score);
                    if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
                        cur_score.copy_from_slice(cand_score);
                        committed_round = true;
                        break 'outer;
                    }
                }

                // 2-move compound ejection: eject a unit `u2` off the newly-hot quota `q2`.
                if let Some(q2) = q2_opt
                    && q2 != q_star
                    && mid_peak >= cur_peak - EPSILON
                {
                    let q2_inv = model.quota_inv_limit[q2];
                    let q2_need = (state.quota_used[q2] - (cur_peak - EPSILON) / q2_inv).max(0.0);

                    q2_units.clear();
                    for &u2 in movable {
                        if u2 != u1
                            && !model.splittable[u2]
                            && let Some(t2) = state.unit_to_target[u2]
                        {
                            let l2 = load_on_quota(u2, t2, q2);
                            if l2 > q2_need + EPSILON {
                                q2_units.push((l2, u2, t2));
                            }
                        }
                    }
                    q2_units.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

                    for &(l2, u2, t2) in q2_units.iter().take(24) {
                        if time_exceeded(*evaluations) {
                            break;
                        }
                        for &t2_new in model.eligible_targets_for(u2).iter().take(16) {
                            if t2_new == t2 {
                                continue;
                            }
                            let l2_new = load_on_quota(u2, t2_new, q2);
                            if l2 - l2_new <= q2_need + EPSILON {
                                continue;
                            }
                            // Fast O(|Q|) screen: ensure no quota hit by (u2, t2_new) exceeds cur_peak.
                            let mut screen_ok = true;
                            model.for_each_matching_quota(u2, t2_new, |q, ri, _, _| {
                                let inv = model.quota_inv_limit[q];
                                if inv > 0.0 && q != q2 {
                                    let add = match ri {
                                        Some(r) => model.demand_on(u2, t2_new, r),
                                        None => 1.0,
                                    };
                                    let sub = load_on_quota(u2, t2, q);
                                    let new_rho = (state.quota_used[q] + add - sub).max(0.0) * inv;
                                    if new_rho >= cur_peak - EPSILON {
                                        screen_ok = false;
                                    }
                                }
                            });
                            if !screen_ok {
                                continue;
                            }
                            *evaluations += 1;

                            state.unplace(model, u2);
                            if state.can_leave_scope(model, u2, t2, t2_new)
                                && state.fast_can_place(model, u2, t2_new)
                            {
                                state.place(model, u2, t2_new);
                                let dep2_ok = model.depend_table_sizes.is_empty()
                                    || state.depend_all_ok(model);
                                if dep2_ok {
                                    state.evaluate_dense(model, cand_score);
                                    let higher_ok = peak_tier == 0
                                        || cmp_dense_lex(
                                            &cand_score[..peak_tier],
                                            &cur_score[..peak_tier],
                                        ) != Ordering::Greater;
                                    if higher_ok
                                        && cmp_dense_lex(cand_score, cur_score) == Ordering::Less
                                    {
                                        cur_score.copy_from_slice(cand_score);
                                        committed_round = true;
                                        break 'outer;
                                    }
                                }
                                state.unplace(model, u2);
                            }
                            state.place(model, u2, t2);
                        }
                    }
                }

                // Roll back u1 if no 1-move or 2-move chain succeeded.
                state.unplace(model, u1);
                state.place(model, u1, t1);
            }
        }

        if !committed_round {
            break;
        }
    }
}

/// Penalty-Guided Feasibility Escape for tight pure-capacity discrete problems:
///
/// On tight capacity-constrained discrete problems (GAP, Bin Packing, SSCFLP), feasible solutions
/// can form disconnected basins under strictly feasible 1-moves. This heuristic pass:
/// 1. Relaxes unscoped non-transient `Capacity` into per-(target, resource) linear overage
///    penalties $\lambda_{t,r} > 0$, minimizing
///    $P(x, \lambda) = f_0(x) + \sum_{t,r} \lambda_{t,r} \max(0, \text{used}_{t,r} - \text{lim}_{t,r})$.
/// 2. Takes 2 penalized 1-move sweeps (plus an optional closable-target disperse probe when
///    `FixedCost` is active) to cross narrow capacity barriers.
/// 3. Escalates penalties multiplicatively ($\lambda_{t,r} \leftarrow 2\lambda_{t,r}$) on
///    overloaded slots and ejects lowest-cost units back to hard feasibility.
/// 4. Commits if and only if the landed state is 100% feasible and strictly improves `cur_score`;
///    otherwise restores the exact pre-escape feasible state.
///
/// Returns `(mutated, beat_global_best)`.
#[allow(clippy::too_many_arguments)]
fn run_penalty_feasibility_escape(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    cur_score: &mut [f64],
    cand_score: &mut [f64],
    delta_buf: &mut [f64],
    global_best_score: &mut [f64],
    global_best_assign: &mut Vec<Option<usize>>,
    evaluations: &mut u64,
    rng: &mut SplitMix64,
    time_exceeded: &impl Fn(u64) -> bool,
    attempt: usize,
) -> (bool, bool) {
    let nr = model.num_resources();
    let nt = model.num_targets();
    if nr == 0 || nt < 2 || cur_score.is_empty() || model.has_non_separable_goals {
        return (false, false);
    }

    // Verify every non-quota constraint is strictly unscoped non-transient `Capacity` or `Drain`
    // so no `Spread`, `Colocate`, `Depend`, or `MaxChurn` rule can ever be bypassed.
    let mut cap_lim = vec![f64::INFINITY; nt * nr];
    let mut has_cap = false;
    for &ci in &model.non_quota_constraints {
        match &model.constraints[ci] {
            crate::compiled::CompiledConstraint::Capacity {
                resource_idx,
                scope_key: None,
                transient: false,
                target_limits,
                ..
            } => {
                has_cap = true;
                for (t, &lim) in target_limits.iter().enumerate() {
                    let slot = t * nr + *resource_idx;
                    cap_lim[slot] = cap_lim[slot].min(lim);
                }
            }
            crate::compiled::CompiledConstraint::Drain { .. } => {}
            _ => return (false, false),
        }
    }
    if !has_cap {
        return (false, false);
    }

    // Bit-exact snapshot of pre-escape feasible state for guaranteed safe rollback.
    let saved_state = state.clone();

    // Scale-calibrate initial overage penalties from current tier-0 score & demand.
    // Floor at `1e-6` (not `1.0`) so small-scale objectives like `Balance::Squares` remain active.
    let mut total_dem = 0.0_f64;
    for &u in movable {
        total_dem += model.sort_demand(u);
    }
    let avg_cost = (cur_score[0].abs() / (movable.len() as f64).max(1.0)).max(1e-6);
    let avg_dem = (total_dem / (movable.len() as f64).max(1.0)).max(1e-6);
    const SCALES: [f64; 4] = [0.25, 0.6, 1.1, 1.8];
    let init_lambda = (avg_cost / avg_dem) * SCALES[attempt % SCALES.len()];
    let mut lambda = vec![init_lambda; nt * nr];

    let cap_excess = |st: &AssignmentState| -> f64 {
        let mut ex = 0.0_f64;
        for (slot, &lim) in cap_lim.iter().enumerate() {
            if lim.is_finite() {
                let ov = st.target_used[slot] - lim;
                if ov > EPSILON {
                    ex += ov;
                }
            }
        }
        ex
    };

    // Helper: evaluate penalized delta of placing unplaced `u` onto `t` (vs. current state).
    let penalized_place_cost = |st: &AssignmentState,
                                u: usize,
                                t: usize,
                                lam: &[f64],
                                dbuf: &mut [f64]|
     -> f64 {
        st.delta_place_separable(model, u, t, dbuf);
        let mut pen = 0.0_f64;
        for r in 0..nr {
            let slot = t * nr + r;
            let lim = cap_lim[slot];
            if lim.is_finite() {
                let d = model.demand_on(u, t, r);
                if d > 0.0 {
                    let cur = st.target_used[slot];
                    let dex = (cur + d - lim).max(0.0) - (cur - lim).max(0.0);
                    pen += lam[slot] * dex;
                }
            }
        }
        dbuf[0] + pen
    };

    // Optional FixedCost probe: close 1 random closable open target by dispersing its units to
    // other currently-open targets under linear overage penalties (temporarily overflowing them).
    if model.has_fixed_cost_goal && attempt.is_multiple_of(2) {
        let mut movable_count = vec![0usize; nt];
        for &u in movable {
            if let Some(t) = state.unit_to_target[u] {
                movable_count[t] += 1;
            }
        }
        let open_targets: Vec<usize> = (0..nt)
            .filter(|&t| {
                !model.drained[t]
                    && state.target_unit_count[t] > 0
                    && state.target_unit_count[t] == movable_count[t]
            })
            .collect();
        if open_targets.len() >= 2 {
            let t_close = open_targets[rng.range(open_targets.len())];
            let victims: Vec<usize> = movable
                .iter()
                .copied()
                .filter(|&u| state.unit_to_target[u] == Some(t_close))
                .collect();
            for &u in &victims {
                if time_exceeded(*evaluations) {
                    break;
                }
                state.unplace(model, u);
                let mut best_t = None;
                let mut best_c = f64::INFINITY;
                for &t in model.eligible_targets_for(u) {
                    if t == t_close || state.target_unit_count[t] == 0 {
                        continue;
                    }
                    *evaluations += 1;
                    let c = penalized_place_cost(state, u, t, &lambda, delta_buf);
                    if c < best_c {
                        best_c = c;
                        best_t = Some(t);
                    }
                }
                if let Some(bt) = best_t {
                    state.place(model, u, bt);
                } else {
                    state.place(model, u, t_close);
                }
            }
        }
    }

    // Phase 1: Explore slightly-infeasible region (2 penalized 1-move sweeps).
    for _ in 0..2 {
        if time_exceeded(*evaluations) {
            break;
        }
        let mut changed = false;
        for &u in movable {
            if time_exceeded(*evaluations) {
                break;
            }
            let Some(from_t) = state.unit_to_target[u] else {
                continue;
            };
            let elig = model.eligible_targets_for(u);
            if elig.len() < 2 {
                continue;
            }
            state.unplace(model, u);
            let cur_c = penalized_place_cost(state, u, from_t, &lambda, delta_buf);
            let mut best_t = from_t;
            let mut best_c = cur_c - 1e-9;
            for &t in elig {
                if t == from_t {
                    continue;
                }
                *evaluations += 1;
                let c = penalized_place_cost(state, u, t, &lambda, delta_buf);
                if c < best_c {
                    best_c = c;
                    best_t = t;
                }
            }
            state.place(model, u, best_t);
            if best_t != from_t {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Phase 2: Multiplicative penalty escalation + lowest-cost feasibility repair (up to 8 rounds).
    let mut landed_feasible = cap_excess(state) <= EPSILON;
    let mut target_over = vec![false; nt];
    for _round in 0..8 {
        if landed_feasible || time_exceeded(*evaluations) {
            break;
        }
        target_over.fill(false);
        for (t, over_flag) in target_over.iter_mut().enumerate() {
            for r in 0..nr {
                let slot = t * nr + r;
                if cap_lim[slot].is_finite() && state.target_used[slot] > cap_lim[slot] + EPSILON {
                    lambda[slot] = (lambda[slot] * 2.0).min(1e12);
                    *over_flag = true;
                }
            }
        }

        // Eject cheapest penalized-cost units off overloaded targets.
        let mut any_moved = false;
        for &u in movable {
            if time_exceeded(*evaluations) {
                break;
            }
            let Some(from_t) = state.unit_to_target[u] else {
                continue;
            };
            if !target_over[from_t] {
                continue;
            }
            state.unplace(model, u);
            let cur_c = penalized_place_cost(state, u, from_t, &lambda, delta_buf);
            let mut best_t = from_t;
            let mut best_c = cur_c - 1e-9;
            for &t in model.eligible_targets_for(u) {
                if t == from_t {
                    continue;
                }
                *evaluations += 1;
                let c = penalized_place_cost(state, u, t, &lambda, delta_buf);
                if c < best_c {
                    best_c = c;
                    best_t = t;
                }
            }
            state.place(model, u, best_t);
            if best_t != from_t {
                any_moved = true;
            }
        }
        landed_feasible = cap_excess(state) <= EPSILON;
        if !any_moved && !landed_feasible {
            // Escalate penalties faster if stuck on an overloaded target.
            for slot in 0..(nt * nr) {
                if cap_lim[slot].is_finite() && state.target_used[slot] > cap_lim[slot] + EPSILON {
                    lambda[slot] = (lambda[slot] * 4.0).min(1e12);
                }
            }
        }
    }

    if landed_feasible && state.violation_score(model) <= EPSILON {
        state.evaluate_dense(model, cand_score);
        if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
            cur_score.copy_from_slice(cand_score);
            let beat_global = cmp_dense_lex(cur_score, global_best_score) == Ordering::Less;
            if beat_global {
                global_best_score.copy_from_slice(cur_score);
                global_best_assign.clone_from(&state.unit_to_target);
            }
            return (true, beat_global);
        }
    }

    // Bit-exact safe rollback to pre-escape feasible state.
    *state = saved_state;
    (false, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        ConstraintSpec, GoalKind, GoalSpec, LabelExpr, PreferenceSpec, Problem, SplitSpec,
        TargetSpec, UnitSpec,
    };
    use crate::verifier::{verify_independent_full, SolveStatus};

    #[test]
    fn fixed_cost_without_time_budget_terminates_cleanly() {
        // Exercises both DualField-guided ILS/VND and non-DualField fallback with NO wall-clock
        // or evaluation cap: `stale_best` must advance strictly unless `global_best_score` improves.
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            });
        for t in 0..4 {
            let fc = if t % 2 == 0 { 50.0 } else { 200.0 };
            b = b
                .target(format!("f{t}"))
                .capacity([("cpu", 10.0)])
                .fixed_cost(fc)
                .done();
        }
        for u in 0..6 {
            let pref = if u < 3 { "f0" } else { "f2" };
            b = b
                .unit(format!("u{u}"))
                .demand([("cpu", 3.0)])
                .prefer_target(pref, 100.0)
                .done();
        }
        let prob = b.build();
        let unbudgeted = Budget {
            max_duration: None,
            max_evaluations: None,
            ..Budget::default()
        };
        let sol = LocalSearchEngine.solve(&prob, unbudgeted).expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
        // Optimal cost: f0(50) + f2(50) - 6*100 = -500 (also verifies negative tier-0 scores!).
        let t0_score = sol.objective.tiers.get(&0).copied().unwrap_or(0.0);
        assert!(
            t0_score <= -499.9,
            "expected optimal negative tier-0 score -500.0, got {t0_score}"
        );
    }

    #[test]
    fn fixed_cost_without_dual_field_terminates_and_respects_depend() {
        // Adding a `Depend` constraint disables `DualField`, exercising the fallback random swap
        // plus `pull_units_into_target` and `polish_open_targets` `can_leave_scope` ordering.
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Depend {
                group: "role".to_string(),
                scope: "zone".to_string(),
                dependencies: vec![("app".to_string(), "db".to_string())],
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            });
        for t in 0..4 {
            let zone = if t < 2 { "z0" } else { "z1" };
            let fc = if t == 0 || t == 2 { 40.0 } else { 150.0 };
            b = b
                .target(format!("t{t}"))
                .capacity([("cpu", 10.0)])
                .scope("zone", zone)
                .fixed_cost(fc)
                .done();
        }
        b = b
            .unit("db0")
            .demand([("cpu", 2.0)])
            .group("role", "db")
            .prefer_target("t2", 50.0)
            .done();
        for i in 0..4 {
            b = b
                .unit(format!("app{i}"))
                .demand([("cpu", 2.0)])
                .group("role", "app")
                .prefer_target("t0", 10.0)
                .done();
        }
        let prob = b.build();
        let unbudgeted = Budget {
            max_duration: None,
            max_evaluations: None,
            ..Budget::default()
        };
        let sol = LocalSearchEngine.solve(&prob, unbudgeted).expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
    }

    #[test]
    fn small_churn_cap_allows_two_swap_on_full_targets() {
        // Two completely full targets (`cpu = 4`), `MaxChurn(max_total_moves = Some(2))`.
        // No 1-move fits, so only a 2-swap (`u0: t0->t1`, `u1: t1->t0`) improves Affinity!
        let prob = Problem::builder()
            .mode(SolveMode::Rebalance)
            .capacity_limit("cpu", 1.0)
            .max_churn(Some(2), None)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            })
            .target("t0")
            .capacity([("cpu", 4.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 4.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 4.0)])
            .assigned("t0")
            .prefer_target("t1", 100.0)
            .done()
            .unit("u1")
            .demand([("cpu", 4.0)])
            .assigned("t1")
            .prefer_target("t0", 100.0)
            .done()
            .build();

        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(200))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
        assert_eq!(sol.assignments.get("u0").map(String::as_str), Some("t1"));
        assert_eq!(sol.assignments.get("u1").map(String::as_str), Some("t0"));
    }

    #[test]
    fn peak_quota_with_secondary_goal_runs_phase_d_and_raghavan_rounding() {
        // Tier 0: PeakQuotaUtilization across 2 targets with overlapping quotas (2 units each).
        // Tier 1: Affinity tie-breaker (must NOT be skipped by `peak_is_sole_goal`!).
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            })
            .goal(GoalSpec {
                priority: 1,
                weight: 1.0,
                kind: GoalKind::Affinity,
            });
        for t in 0..2 {
            b = b
                .target(format!("t{t}"))
                .capacity([("cpu", 100.0)])
                .label("id", format!("t{t}"))
                .done();
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("id", format!("t{t}"))],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            });
        }
        // Symmetric peak (2+2 = 4 on each target -> peak 0.4), but u0,u1 prefer t0 and u2,u3 prefer t1.
        for u in 0..4 {
            let pref = if u < 2 { "t0" } else { "t1" };
            b = b
                .unit(format!("u{u}"))
                .demand([("cpu", 2.0)])
                .prefer_target(pref, 50.0)
                .done();
        }
        let prob = b.build();
        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(300))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
        let peak = sol.objective.tiers.get(&0).copied().unwrap_or(99.0);
        let aff = sol.objective.tiers.get(&1).copied().unwrap_or(0.0);
        assert!(peak <= 0.4 + 1e-6, "expected balanced peak 0.4, got {peak}");
        assert!(
            aff <= -199.9,
            "expected Phase D to optimize tier-1 Affinity to -200, got {aff}"
        );
    }

    #[test]
    fn peak_quota_homotopy_respects_same_label_when_splitting_atomic_unit() {
        // 12 targets in zone "B" (empty) and 2 targets in zone "A" (`a0`, `a1`).
        // Unit `u0` starts atomically on `a0` with `same_label: "zone"`.
        // Incompatible zone-"B" targets must NOT crowd out `a1` beyond `.take(8)`.
        let mut b = Problem::builder()
            .mode(SolveMode::Rebalance)
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            });
        let add_quota = |b: crate::builder::ProblemBuilder, id: &str| {
            b.constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("id", id)],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            })
        };
        for i in 0..12 {
            let id = format!("b{i}");
            b = b
                .target(&id)
                .capacity([("cpu", 10.0)])
                .label("zone", "B")
                .label("id", id.as_str())
                .done();
            b = add_quota(b, &id);
        }
        for i in 0..2 {
            let id = format!("a{i}");
            b = b
                .target(&id)
                .capacity([("cpu", 10.0)])
                .label("zone", "A")
                .label("id", id.as_str())
                .done();
            b = add_quota(b, &id);
        }
        // Pin an unmovable load on every zone-B target slightly below a0 so zone-B looks attractive
        // to partial splits, while only a1 shares zone="A" with a0!
        for i in 0..12 {
            b = b
                .unit(format!("pin_b{i}"))
                .demand([("cpu", 1.0)])
                .assigned(format!("b{i}"))
                .pinned(true)
                .done();
        }
        // Put u0 atomically on a0, splittable with same_label = "zone".
        let mut prob = b.build();
        prob.units.insert(
            "u0".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 8.0)]),
                assigned: Some("a0".to_string()),
                splittable: true,
                split: Some(SplitSpec {
                    max_parts: Some(2),
                    min_fraction: Some(0.1),
                    min_amount: None,
                    same_label: Some("zone".to_string()),
                    quantum_denominator: None,
                }),
                ..Default::default()
            },
        );
        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(300))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
        let peak = sol.objective.tiers.get(&0).copied().unwrap_or(1.0);
        assert!(
            peak <= 0.45,
            "expected u0 to split across zone-A targets a0 & a1 to peak 0.4, got {peak}"
        );
    }

    #[test]
    fn fixed_cost_respects_pinned_unit_on_open_target() {
        let mut targets = BTreeMap::new();
        for (name, fc) in [("f0", 500.0), ("f1", 50.0), ("f2", 50.0)] {
            targets.insert(
                name.to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                    fixed_cost: fc,
                    ..Default::default()
                },
            );
        }
        let mut units = BTreeMap::new();
        units.insert(
            "pin0".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 4.0)]),
                assigned: Some("f0".to_string()),
                pinned: true,
                ..Default::default()
            },
        );
        for i in 0..3 {
            units.insert(
                format!("m{i}"),
                UnitSpec {
                    demand: BTreeMap::from([("cpu".to_string(), 2.0)]),
                    prefer: vec![PreferenceSpec {
                        target: Some("f0".to_string()),
                        scope: None,
                        scope_value: None,
                        score: 20.0,
                    }],
                    ..Default::default()
                },
            );
        }
        let prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::FixedCost,
                },
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Affinity,
                },
            ],
            damping: None,
        };
        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(200))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
        // Since f0 is already opened by pin0 (residual cap 6), all 3 movable units (3*2=6) belong on f0!
        for i in 0..3 {
            assert_eq!(
                sol.assignments.get(&format!("m{i}")).map(String::as_str),
                Some("f0")
            );
        }
    }

    #[test]
    fn place_pending_colocate_never_moves_healthy_preassigned_units() {
        // Two healthy pre-assigned units (u0, u1) fill t0 (zone z0, cap 6) while pending unit u2
        // (demand 4) belongs to the same Colocate bucket and cannot fit on t0. Both Phase A
        // Colocate repair and Phase A1 4c whole-bucket relocation must treat u0 and u1 as
        // immutable in SolveMode::PlacePending (neither moved nor pushed into `target_units`).
        let prob = Problem::builder()
            .mode(SolveMode::PlacePending)
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Colocate {
                group: Some("svc".to_string()),
                where_unit: vec![],
                scope: Some("zone".to_string()),
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Pack,
            })
            .target("t0")
            .capacity([("cpu", 6.0)])
            .scope("zone", "z0")
            .done()
            .target("t1")
            .capacity([("cpu", 20.0)])
            .scope("zone", "z1")
            .done()
            .unit("u0")
            .demand([("cpu", 3.0)])
            .group("svc", "web")
            .assigned("t0")
            .done()
            .unit("u1")
            .demand([("cpu", 3.0)])
            .group("svc", "web")
            .assigned("t0")
            .done()
            .unit("u2")
            .demand([("cpu", 4.0)])
            .group("svc", "web")
            .done()
            .build();

        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(200))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Partial);
        assert!(verify_independent_full(&prob, &sol.assignments, &sol.split_assignments).is_empty());
        assert_eq!(sol.assignments.get("u0").map(String::as_str), Some("t0"));
        assert_eq!(sol.assignments.get("u1").map(String::as_str), Some("t0"));
        assert_eq!(sol.assignments.get("u2"), None);
    }

    #[test]
    fn raghavan_per_target_lse_distinguishes_under_hot_baseline() {
        // Three targets with one quota each (limit = 10 -> inv = 0.1). Unit u0 has cpu = 6,
        // beta_eff = 10 -> d = 6.0.
        // t0 (hot): base_l = 84 -> e^90 - e^84
        // t1 (mid): base_l = 18 -> e^24 - e^18
        // t2 (cold): base_l = 0 -> e^6 - 1
        // Exact per-target LSE must select t2 even when t0 (base_l = 84) and t1 precede it.
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            });
        for name in ["t0", "t1", "t2"] {
            b = b
                .target(name)
                .capacity([("cpu", 100.0)])
                .label("id", name)
                .done()
                .constraint(ConstraintSpec::Quota {
                    where_unit: vec![],
                    where_target: vec![LabelExpr::eq("id", name)],
                    resource: "cpu".to_string(),
                    max_absolute: Some(10.0),
                    max_share: None,
                    soft: true,
                });
        }
        let prob = b.unit("u0").demand([("cpu", 6.0)]).done().build();
        let model = CompiledModel::compile(prob).expect("compile");
        let u = model.unit_index["u0"];
        let t0 = model.target_index["t0"];
        let t1 = model.target_index["t1"];
        let t2 = model.target_index["t2"];

        let mut placed_rho = vec![0.0_f64; model.num_quotas];
        let log_prod = vec![0.0_f64; model.num_quotas];
        let set_rho = |placed: &mut [f64], t: usize, rho: f64| {
            model.for_each_matching_quota(u, t, |q, _, _, _| {
                placed[q] = rho;
            });
        };
        set_rho(&mut placed_rho, t0, 8.4); // base_l = 84.0
        set_rho(&mut placed_rho, t1, 1.8); // base_l = 18.0 -> e^24 - e^18
        set_rho(&mut placed_rho, t2, 0.0); // base_l = 0.0  -> e^6 - 1

        let mut scratch_terms = Vec::new();
        let chosen = select_raghavan_target(
            &model,
            u,
            &[t0, t1, t2],
            10.0,
            &placed_rho,
            &log_prod,
            &mut scratch_terms,
        );
        assert_eq!(
            chosen, t2,
            "per-target LSE must pick cold t2 (e^6 - 1) over mid t1 (e^24 - e^18) despite hot t0 (base_l = 84)"
        );

        // Exact ties preserve candidate order.
        set_rho(&mut placed_rho, t1, 0.0);
        let tied = select_raghavan_target(
            &model,
            u,
            &[t0, t1, t2],
            10.0,
            &placed_rho,
            &log_prod,
            &mut scratch_terms,
        );
        assert_eq!(tied, t1, "exact ties must preserve candidate order");
    }

    #[test]
    fn lse_transfer_step_high_beta_bisection_and_continuous_full_transfer() {
        // Case 1: Steep high-beta (beta = 1024) 1D LSE bisection where 10-step midpoint overshoots
        // onto the exponential wall, while 16-step bisection + evaluating `lo` vs `mid` finds a
        // strictly improving transfer.
        let prob_steep = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            })
            .target("t0")
            .capacity([("cpu", 100.0)])
            .label("id", "t0")
            .done()
            .target("t1")
            .capacity([("cpu", 100.0)])
            .label("id", "t1")
            .done()
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("id", "t0")],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("id", "t1")],
                resource: "cpu".to_string(),
                max_absolute: Some(0.2),
                max_share: None,
                soft: true,
            })
            .unit("u0")
            .demand([("cpu", 10.0)])
            .assigned("t0")
            .done()
            .unit("bg1")
            .demand([("cpu", 0.199)])
            .assigned("t1")
            .pinned(true)
            .done()
            .build();
        let m_steep = CompiledModel::compile(prob_steep).expect("compile steep");
        let mut st_steep = AssignmentState::new(&m_steep);
        let u0 = m_steep.unit_index["u0"];
        let bg1 = m_steep.unit_index["bg1"];
        let t0 = m_steep.target_index["t0"];
        let t1 = m_steep.target_index["t1"];
        st_steep.place(&m_steep, u0, t0);
        st_steep.place(&m_steep, bg1, t1);

        let mut scratch = Vec::new();
        let step_steep = best_lse_transfer_step(
            &m_steep,
            &st_steep,
            u0,
            t0,
            t1,
            1.0,
            false,
            false,
            0.0,
            0.0,
            None,
            1024.0,
            1.0,
            &mut scratch,
        );
        let (df_steep, dlse_steep) =
            step_steep.expect("beta=1024 bisection must find strictly improving transfer");
        assert!(df_steep > 0.0 && df_steep < 1e-4, "unexpected df={df_steep}");
        assert!(dlse_steep < -1e-3, "expected negative dlse, got {dlse_steep}");

        // Case 2: Continuous `min_f = 0.25, f_from = 0.4` where unconstrained `df_star ≈ 0.11 < 0.25`
        // and `rem = f_from - df_star ≈ 0.29 >= 0.25`, so both `df_star` and `min_f` are infeasible,
        // while the full transfer `df = f_from = 0.4` is feasible and strictly improves LSE.
        let prob_cont = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            })
            .target("t0")
            .capacity([("cpu", 200.0)])
            .label("id", "t0")
            .done()
            .target("t1")
            .capacity([("cpu", 200.0)])
            .label("id", "t1")
            .done()
            .target("t2")
            .capacity([("cpu", 200.0)])
            .label("id", "t2")
            .done()
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("id", "t0")],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("id", "t1")],
                resource: "cpu".to_string(),
                max_absolute: Some(100.0),
                max_share: None,
                soft: true,
            })
            .unit("u0")
            .demand([("cpu", 10.0)])
            .done()
            .unit("bg0")
            .demand([("cpu", 5.0)])
            .assigned("t0")
            .pinned(true)
            .done()
            .unit("bg1")
            .demand([("cpu", 79.0)])
            .assigned("t1")
            .pinned(true)
            .done()
            .build();
        let m_cont = CompiledModel::compile(prob_cont).expect("compile cont");
        let mut st_cont = AssignmentState::new(&m_cont);
        let u0 = m_cont.unit_index["u0"];
        let bg0 = m_cont.unit_index["bg0"];
        let bg1 = m_cont.unit_index["bg1"];
        let t0 = m_cont.target_index["t0"];
        let t1 = m_cont.target_index["t1"];
        let t2 = m_cont.target_index["t2"];
        st_cont.place(&m_cont, bg0, t0);
        st_cont.place(&m_cont, bg1, t1);
        // u0 split: 0.4 on t0 (total t0 = 9.0 -> rho = 0.90), 0.6 on t2; t1 = 79/100 -> rho = 0.79.
        st_cont.place_split(&m_cont, u0, vec![(t0, 0.4), (t2, 0.6)]);

        let step_cont = best_lse_transfer_step(
            &m_cont,
            &st_cont,
            u0,
            t0,
            t1,
            0.4,
            false,
            false,
            0.25,
            0.25,
            None,
            16.0 / 0.90,
            0.90,
            &mut scratch,
        );
        let (df_cont, dlse_cont) =
            step_cont.expect("continuous min_f=0.25, f_from=0.4 full transfer must succeed");
        assert!(
            (df_cont - 0.4).abs() < 1e-9,
            "expected full transfer df=0.4, got {df_cont}"
        );
        assert!(dlse_cont < -1e-3, "expected negative dlse, got {dlse_cont}");
    }

    #[test]
    fn rebalance_broken_spread_start_seeds_and_repairs_full_fleet() {
        use crate::model::{BalanceFormula, ConstraintSpec, GoalSpec, Problem, SolveMode};
        use crate::verifier::SolveStatus;

        // 40 targets across 10 racks, 400 units in 80 spread groups (5 units/group), all stacked
        // onto the first 4 targets so initial_assignment massively violates Capacity and Spread.
        // Without movement/churn coupling, LocalSearchEngine must seed cleanly via Greedy and
        // return a 0-violation Feasible placement with all 400 units placed (never wiped to 0).
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..40 {
            b = b
                .target(format!("t{t:02}"))
                .capacity([("cpu", 100.0)])
                .scope("rack", format!("r{}", t / 4))
                .done();
        }
        for u in 0..400 {
            b = b
                .unit(format!("u{u:03}"))
                .demand([("cpu", 5.0)])
                .group("svc", format!("s{}", u / 5))
                .assigned(format!("t{:02}", u % 4))
                .done();
        }
        let prob = b
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                max_per_target: Some(1),
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: Some(1),
                min_scopes: None,
                where_unit: vec![],
            })
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
            .build();

        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(1_000))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.assignments.len(), 400);
        assert!(sol.unassigned.is_empty());
    }

    #[test]
    fn rebalance_broken_spread_start_with_movement_cost_repairs_via_fast_phase_a() {
        use crate::model::{BalanceFormula, ConstraintSpec, GoalSpec, Problem, SolveMode};
        use crate::verifier::SolveStatus;

        // Same broken-start Spread + Capacity setup, but WITH MinimizeMovement so LocalSearch
        // preserves `initial_assignment` and repairs via Phase A incremental delta_violation_place.
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..40 {
            b = b
                .target(format!("t{t:02}"))
                .capacity([("cpu", 100.0)])
                .scope("rack", format!("r{}", t / 4))
                .done();
        }
        for u in 0..200 {
            b = b
                .unit(format!("u{u:03}"))
                .demand([("cpu", 5.0)])
                .group("svc", format!("s{}", u / 5))
                .assigned(format!("t{:02}", u % 4))
                .done();
        }
        let prob = b
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                max_per_target: Some(1),
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: Some(1),
                min_scopes: None,
                where_unit: vec![],
            })
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
            .goal(GoalSpec::minimize_movement().priority(1))
            .build();

        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(1_000))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.assignments.len(), 200);
        assert!(sol.unassigned.is_empty());
    }

    #[test]
    fn rebalance_broken_start_expired_budget_never_wipes_fleet_to_empty() {
        use crate::model::{BalanceFormula, GoalSpec, Problem, SolveMode};

        // Overloaded initial Rebalance state with MinimizeMovement and a tiny evaluation budget
        // that expires mid-Phase A before all violations are repaired. LocalSearch must keep its
        // best partially-repaired assignment rather than overwriting with a 0-unit Greedy timeout.
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..20 {
            b = b
                .target(format!("t{t:02}"))
                .capacity([("cpu", 10.0)])
                .done();
        }
        for u in 0..40 {
            b = b
                .unit(format!("u{u:02}"))
                .demand([("cpu", 4.0)])
                .assigned("t00")
                .done();
        }
        let prob = b
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
            .goal(GoalSpec::minimize_movement().priority(1))
            .build();

        let mut tight_budget = Budget::millis(1_000);
        tight_budget.max_evaluations = Some(20);
        let sol = LocalSearchEngine.solve(&prob, tight_budget).expect("solve");
        assert_eq!(
            sol.assignments.len(),
            40,
            "expired budget must never wipe placed units to an empty fallback"
        );
        assert!(sol.unassigned.is_empty());
    }

    #[test]
    fn local_search_strictly_respects_max_evaluations_inside_target_loops() {
        use crate::model::{BalanceFormula, GoalSpec, Problem, SolveMode};
        use crate::verifier::verify_independent;

        let mut b = Problem::builder()
            .mode(SolveMode::Rebalance)
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares));
        for i in 0..128 {
            b = b.target(format!("t{i}")).capacity([("cpu", 5.0)]).done();
        }
        let prob = b
            .unit("j")
            .assigned("t0")
            .demand([("cpu", 1.0)])
            .done()
            .unit("k")
            .assigned("t0")
            .demand([("cpu", 1.0)])
            .done()
            .build();

        for lim in [1, 2, 126, 127, 128] {
            let sol = LocalSearchEngine
                .solve(
                    &prob,
                    Budget {
                        max_evaluations: Some(lim),
                        max_duration: None,
                        ..Budget::default()
                    },
                )
                .expect("solve");
            assert!(
                sol.stats.evaluations <= lim,
                "max_evaluations={lim} exceeded: actual={}",
                sol.stats.evaluations
            );
            assert_eq!(sol.status, SolveStatus::Feasible);
            assert!(verify_independent(&prob, &sol.assignments).is_empty());
            assert_eq!(sol.assignments.len(), 2);
        }
    }

    #[test]
    fn phase_a1_shape_swap_repairs_2d_stranded_fleet() {
        // Construct a 2D-stranded initial state:
        // t0 (comp-heavy: 10 cpu, 4 ram) holds m0 (1 cpu, 4 ram) -> 0 ram left, 9 cpu idle.
        // t1 (mem-heavy:  4 cpu, 10 ram) holds c0 (4 cpu, 1 ram) -> 0 cpu left, 9 ram idle.
        // Pending units p_comp (4 cpu, 1 ram) and p_mem (1 cpu, 4 ram) cannot fit directly,
        // nor via 1-hop move, until m0 and c0 swap between t0 and t1.
        let prob = Problem::builder()
            .mode(SolveMode::Rebalance)
            .capacity_limit("cpu", 1.0)
            .capacity_limit("ram", 1.0)
            .target("t0")
            .capacity([("cpu", 10.0), ("ram", 4.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 4.0), ("ram", 10.0)])
            .done()
            .unit("m0")
            .assigned("t0")
            .demand([("cpu", 1.0), ("ram", 4.0)])
            .done()
            .unit("c0")
            .assigned("t1")
            .demand([("cpu", 4.0), ("ram", 1.0)])
            .done()
            .unit("p_comp")
            .demand([("cpu", 4.0), ("ram", 1.0)])
            .priority(10)
            .done()
            .unit("p_mem")
            .demand([("cpu", 1.0), ("ram", 4.0)])
            .priority(5)
            .done()
            .build();
        let sol = LocalSearchEngine
            .solve(&prob, Budget::millis(500).with_explanations(false))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert_eq!(sol.assignments.len(), 4);
        assert!(crate::verify_independent(&prob, &sol.assignments).is_empty());
    }

    #[test]
    fn last_resort_overload_maximizes_count_and_preserves_priority_tiers() {
        // Equal priority: 1 primary target of cap 10, 1 big unit (8) + 4 small units (2 each),
        // plus virtual `unplaced` last_resort target. Should place all 4 small units on primary
        // (leaving 1 on `unplaced`) instead of placing the 1 big unit + 1 small unit (3 on `unplaced`).
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::last_resort().priority(0))
            .target("p0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("unplaced")
            .capacity([("cpu", 1000.0)])
            .last_resort()
            .done()
            .unit("big")
            .demand([("cpu", 8.0)])
            .done();
        for i in 0..4 {
            b = b.unit(format!("s{i}")).demand([("cpu", 2.0)]).done();
        }
        let prob_eq = b.build();
        let sol_eq = LocalSearchEngine
            .solve(&prob_eq, Budget::millis(300).with_explanations(false))
            .expect("solve eq");
        assert_eq!(sol_eq.status, SolveStatus::Feasible);
        assert!(crate::verify_independent(&prob_eq, &sol_eq.assignments).is_empty());
        let primary_eq = sol_eq
            .assignments
            .values()
            .filter(|t| t.as_str() == "p0")
            .count();
        assert_eq!(primary_eq, 4, "should place 4 small units on primary");

        // Priority-tiered: give `big` priority 10 > small units priority 0.
        // `big` MUST stay on `p0`, and at most 1 small unit fits alongside it.
        let mut b2 = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::last_resort().priority(0))
            .target("p0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("unplaced")
            .capacity([("cpu", 1000.0)])
            .last_resort()
            .done()
            .unit("big")
            .demand([("cpu", 8.0)])
            .priority(10)
            .done();
        for i in 0..4 {
            b2 = b2.unit(format!("s{i}")).demand([("cpu", 2.0)]).done();
        }
        let prob_prio = b2.build();
        let sol_prio = GreedyEngine
            .solve(&prob_prio, Budget::millis(300).with_explanations(false))
            .expect("solve prio");
        assert_eq!(sol_prio.assignments["big"], "p0");
        assert!(crate::verify_independent(&prob_prio, &sol_prio.assignments).is_empty());
    }
}


