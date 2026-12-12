use crate::compiled::{
    cmp_dense_lex, AssignmentState, CompiledConstraint, CompiledModel, EPSILON,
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
            let (seed_evals, _, _) = GreedyEngine::seed_state_with_budget(
                model,
                &mut s,
                movable.clone(),
                false,
                Some(&budget),
                Some(start),
            );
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
            (0..nr).all(|r| {
                let total_cap: f64 = (0..model.num_targets())
                    .filter(|&t| !model.drained[t])
                    .map(|t| model.target_capacity[t * nr + r])
                    .sum();
                let total_dem: f64 = (0..model.num_units())
                    .map(|u| model.unit_demand[u * nr + r])
                    .sum();
                total_dem <= total_cap + EPSILON
            })
        } else {
            true
        };
        let only_cap_quota_drain = model.constraints.iter().all(|c| match c {
            CompiledConstraint::Capacity { scope_key, .. } => scope_key.is_none(),
            CompiledConstraint::Quota { .. } | CompiledConstraint::Drain { .. } => true,
            _ => false,
        });
        let fallback_partial: Option<AssignmentState> = if !unplaced_movable.is_empty()
            && globally_plausible
            && movable.len() <= 20_000
            && !time_exceeded(evaluations)
        {
            let snapshot = state.clone();
            let mut timed_out = false;
            for (u_idx, &u) in unplaced_movable.iter().enumerate() {
                if (u_idx & 63) == 0 && time_exceeded(evaluations) {
                    timed_out = true;
                    break;
                }
                let elig = model.eligible_targets_for(u);
                let mut best_t = elig[0];
                let mut best_v = f64::INFINITY;
                if only_cap_quota_drain {
                    for (t_i, &t) in elig.iter().enumerate() {
                        if (t_i & 255) == 0 && time_exceeded(evaluations) {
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

        // Phase A: Tier `-1` violation repair (objective-aware 1-move/2-swap over both atomic and
        // split units, with stall-triggered splittable rescue).
        let mut cur_viol = state.violation_score(model);
        if cur_viol > EPSILON && !movable.is_empty() {
            let mut best_viol = cur_viol;
            let mut best_viol_score = cur_score.clone();
            let mut best_viol_state = state.clone();
            let v_hist_len = 64usize;
            let mut v_hist = vec![cur_viol; v_hist_len];
            let mut v_step = 0usize;
            let allow_neutral_lahc = fallback_partial.is_some();
            let max_repair_passes = if allow_neutral_lahc { 120 } else { 16 };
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
                        if only_cap_quota_drain {
                            (cur_viol - state.delta_violation_place(model, u, ft)).max(0.0)
                        } else {
                            0.0
                        }
                    } else if only_cap_quota_drain {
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
                        if only_cap_quota_drain {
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
                    let allow_equal_viol_obj = model.churn_constraints.is_empty();
                    let accept = best_t.is_some()
                        && (best_v + EPSILON < cur_viol
                            || (allow_equal_viol_obj
                                && (best_v - cur_viol).abs() <= EPSILON
                                && cmp_dense_lex(&best_cand_score, &cur_score) == Ordering::Less)
                            || (allow_neutral_lahc
                                && allow_equal_viol_obj
                                && pass >= 2
                                && best_v <= v_hist[h_idx] + EPSILON));
                    if accept && let Some(t) = best_t {
                        state.place(model, u, t);
                        let exact_v = if only_cap_quota_drain {
                            state.violation_score(model)
                        } else {
                            best_v
                        };
                        if exact_v + EPSILON < cur_viol {
                            improved = true;
                        }
                        cur_viol = exact_v;
                        cur_score.copy_from_slice(&best_cand_score);
                        if cur_viol + EPSILON < best_viol
                            || ((cur_viol - best_viol).abs() <= EPSILON
                                && cmp_dense_lex(&cur_score, &best_viol_score) == Ordering::Less)
                        {
                            best_viol = cur_viol;
                            best_viol_score.copy_from_slice(&cur_score);
                            best_viol_state = state.clone();
                        }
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
                        let v = if only_cap_quota_drain {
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
                        let allow_equal_viol_obj = model.churn_constraints.is_empty();
                        let better_viol = v + EPSILON < cur_viol;
                        let accept = if better_viol
                            || (allow_neutral_lahc
                                && allow_equal_viol_obj
                                && pass >= 2
                                && v <= v_hist[h_idx] + EPSILON)
                        {
                            if only_cap_quota_drain {
                                state.place(model, u2, t1);
                            }
                            true
                        } else if allow_equal_viol_obj && (v - cur_viol).abs() <= EPSILON {
                            if only_cap_quota_drain {
                                state.place(model, u2, t1);
                            }
                            state.evaluate_dense(model, &mut cand_score);
                            let ok = cmp_dense_lex(&cand_score, &cur_score) == Ordering::Less;
                            if !ok && only_cap_quota_drain {
                                state.unplace(model, u2);
                            }
                            ok
                        } else {
                            false
                        };
                        if accept {
                            let exact_v = if only_cap_quota_drain {
                                state.violation_score(model)
                            } else {
                                v
                            };
                            if exact_v + EPSILON < cur_viol {
                                improved = true;
                            }
                            cur_viol = exact_v;
                            state.evaluate_dense(model, &mut cur_score);
                            if cur_viol + EPSILON < best_viol
                                || ((cur_viol - best_viol).abs() <= EPSILON
                                    && cmp_dense_lex(&cur_score, &best_viol_score)
                                        == Ordering::Less)
                            {
                                best_viol = cur_viol;
                                best_viol_score.copy_from_slice(&cur_score);
                                best_viol_state = state.clone();
                            }
                        } else {
                            if !only_cap_quota_drain {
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
                        let v_without = if only_cap_quota_drain {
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
                            cur_viol = exact_v;
                            state.evaluate_dense(model, &mut cur_score);
                            if cur_viol + EPSILON < best_viol
                                || ((cur_viol - best_viol).abs() <= EPSILON
                                    && cmp_dense_lex(&cur_score, &best_viol_score)
                                        == Ordering::Less)
                            {
                                best_viol = cur_viol;
                                best_viol_score.copy_from_slice(&cur_score);
                                best_viol_state = state.clone();
                            }
                        } else {
                            state.place(model, u, from_t);
                        }
                    }
                }

                if !improved && pass >= 20 {
                    break;
                }
            }

            if cur_viol > best_viol + EPSILON
                || ((cur_viol - best_viol).abs() <= EPSILON
                    && cmp_dense_lex(&cur_score, &best_viol_score) == Ordering::Greater)
            {
                state = best_viol_state;
                cur_viol = best_viol;
            }

            // If Phase A0 force-placed unassigned units and we still have violations, restore
            // the valid partial placement.
            if cur_viol > EPSILON {
                if let Some(snapshot) = fallback_partial {
                    state = snapshot;
                    cur_viol = state.violation_score(model);
                } else {
                    // Infeasible Rebalance start could not be repaired atomically (e.g. an atomic
                    // unit exceeds every target's hard cap): fall back to a clean Greedy valid
                    // partial so we never return overloaded targets or last-resort flooding.
                    let mut greedy_state = model.initial_state_for_solving();
                    let (g_evals, _, _) = GreedyEngine::seed_state_with_budget(
                        model,
                        &mut greedy_state,
                        movable.clone(),
                        false,
                        Some(&budget),
                        Some(start),
                    );
                    evaluations += g_evals;
                    if greedy_state.violation_score(model) <= EPSILON {
                        state = greedy_state;
                        cur_viol = 0.0;
                    }
                }
            }
            state.evaluate_dense(model, &mut cur_score);
        }

        // Phase A1: 1-hop ejection repair for any still-unassigned movable units (handles tight
        // `MaxDistinctGroups`, `Spread`, `Colocate`, and `Capacity` deadlocks where moving one
        // placed unit frees a legal target for an unassigned unit).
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
            if !still_unplaced.is_empty() && movable.len() <= 2_000 {
                let mut changed = true;
                while changed && !still_unplaced.is_empty() && !time_exceeded(evaluations) {
                    changed = false;
                    let mut remaining = Vec::new();
                    for u in still_unplaced {
                        let elig_u = model.eligible_targets_for(u);
                        // First try direct feasible placement (a previous ejection may have opened a slot).
                        let mut placed_u = false;
                        for &t in elig_u {
                            evaluations += 1;
                            if state.fast_can_place(model, u, t) {
                                state.place(model, u, t);
                                if model.depend_table_sizes.is_empty() || state.depend_all_ok(model)
                                {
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
                        // Try 1-hop ejection: move one placed movable unit `v` off `t` to `t2`.
                        'eject: for &t in elig_u {
                            if time_exceeded(evaluations) {
                                break;
                            }
                            for &v in &movable {
                                if v == u || state.unit_to_target[v] != Some(t) {
                                    continue;
                                }
                                let elig_v = model.eligible_targets_for(v);
                                state.unplace(model, v);
                                for &t2 in elig_v {
                                    if t2 == t {
                                        continue;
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
                                            placed_u = true;
                                            changed = true;
                                            break 'eject;
                                        }
                                        state.unplace(model, u);
                                    }
                                    state.unplace(model, v);
                                }
                                state.place(model, v, t);
                            }
                        }
                        if !placed_u {
                            remaining.push(u);
                        }
                    }
                    still_unplaced = remaining;
                }
                if !still_unplaced.is_empty()
                    && !model.has_splittable_units
                    && movable.len() <= 12
                    && model.num_targets() <= 8
                    && !time_exceeded(evaluations)
                {
                    let mut bt_state = model.initial_state_for_solving();
                    let mut bt_units = movable.clone();
                    bt_units.sort_by_key(|&u| model.eligible_targets_for(u).len());
                    let mut bt_nodes = 0usize;
                    fn bt_find(
                        depth: usize,
                        units: &[usize],
                        model: &CompiledModel,
                        st: &mut AssignmentState,
                        nodes: &mut usize,
                    ) -> bool {
                        if *nodes >= 4096 {
                            return false;
                        }
                        if depth == units.len() {
                            return st.depend_all_ok(model);
                        }
                        let u = units[depth];
                        for &t in model.eligible_targets_for(u) {
                            *nodes += 1;
                            if !st.fast_can_place_defer_depend(model, u, t) {
                                continue;
                            }
                            st.place(model, u, t);
                            if bt_find(depth + 1, units, model, st, nodes) {
                                return true;
                            }
                            st.unplace(model, u);
                            if *nodes >= 4096 {
                                return false;
                            }
                        }
                        false
                    }
                    if bt_find(0, &bt_units, model, &mut bt_state, &mut bt_nodes) {
                        state = bt_state;
                    }
                    evaluations += bt_nodes as u64;
                }
                state.evaluate_dense(model, &mut cur_score);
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
        } else if !movable.is_empty() && cur_viol <= EPSILON {
            // Phase C: General incremental 1-Move + 2-Swap hill-climbing passes.
            let n_mov = movable.len().max(1);
            let max_passes = (400_000 / n_mov).clamp(4, 200);
            let target_sample = (1_280_000 / n_mov).clamp(32, 128);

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
                            if let Some(init_t) = model.initial_assignment[u]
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
                        if let Some((new_parts, _)) = state.find_best_split(model, u) {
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

            // Phase C2: Scale-invariant Shifted Log-Sum-Exp (Entropic Potential) Homotopy for
            // `GoalKind::PeakQuotaUtilization` (zero overhead when no PeakQuotaUtilization goal).
            if model.has_peak_quota_goal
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
            // Targeted Hot-Target 2-Swap, and Adaptive Multi-Mode Ruin-and-Recreate (LNS).
            let peak_is_sole_goal = model.has_peak_quota_goal
                && model.num_tiers() == 1
                && model.goals.iter().all(|g| {
                    g.weight <= 0.0
                        || matches!(
                            g.kind,
                            crate::compiled::CompiledGoalKind::PeakQuotaUtilization
                        )
                });
            let at_global_opt =
                model.all_goals_non_negative && cur_score.iter().all(|&s| s <= EPSILON);
            if cur_viol <= EPSILON
                && !at_global_opt
                && !peak_is_sole_goal
                && model.num_targets() >= 2
                && !time_exceeded(evaluations)
            {
                let nr = model.num_resources();
                let mut is_movable = vec![false; model.num_units()];
                for &u in &movable {
                    is_movable[u] = true;
                }
                let mut global_best_assign = state.unit_to_target.clone();
                let mut global_best_score = cur_score.clone();

                // Online Proximal-Entropic Dual Field (L_tau(pi)): activates ONLY on discrete
                // FixedCost or pure-capacity Affinity problems (0% overhead on Balance/Spread/stream).
                let dual_field: Option<DualField> =
                    if dual_field::is_eligible_for_dual_field(model, &movable) {
                        let cap = budget
                            .max_duration
                            .map(|d| (d / 10).min(Duration::from_millis(60)))
                            .unwrap_or(Duration::from_millis(40));
                        dual_field::compute_dual_field(model, &state, &movable, cap)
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
                let max_stale = if movable.len() <= 10 {
                    60
                } else if deep_search {
                    (40_000_000 / movable.len().max(1)).clamp(80, 6000)
                } else {
                    (12_000_000 / movable.len().max(1)).clamp(40, 1200)
                };

                let mut trial = 0usize;
                let mut tunnel_attempts = 0usize;
                while stale_best < max_stale
                    && !time_exceeded(evaluations)
                    && !(model.all_goals_non_negative
                        && global_best_score.iter().all(|&s| s <= EPSILON))
                {
                    trial += 1;

                    if cache_dirty {
                        for v in &mut target_units {
                            v.clear();
                        }
                        for &u in &movable {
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
                            for (h, _) in &mut target_heat {
                                *h *= 1e4;
                            }
                        }
                        target_heat
                            .sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
                        cache_dirty = false;
                    }

                    // Facility-level VND (CloseTarget / OpenTarget / SwapTarget) + Dual-Guided ILS
                    // perturbation when `GoalKind::FixedCost` is active. Leave slots for hot-target
                    // LAHC bursts (`trial % 8 == 0`), TightPack 3-way/2-for-1 swaps (`deep_search &&
                    // trial % 8 == 4`), and LNS ruin-and-recreate (`trial % 8 == 6`).
                    let run_fixed_cost_vnd = model.has_fixed_cost_goal
                        && if dual_field.is_some() {
                            !trial.is_multiple_of(8)
                                && trial % 8 != 6
                                && !(deep_search && trial % 8 == 4)
                        } else {
                            !trial.is_multiple_of(4)
                        };
                    if run_fixed_cost_vnd {
                        if dual_field.is_some() && stale_best > 0 && stale_best.is_multiple_of(25) {
                            restore_movable_snapshot(
                                model,
                                &mut state,
                                &movable,
                                &global_best_assign,
                            );
                            state.evaluate_dense(model, &mut cur_score);
                            cache_dirty = true;
                        }
                        if cache_dirty {
                            for v in &mut target_units {
                                v.clear();
                            }
                            for &u in &movable {
                                if let Some(t) = state.unit_to_target[u] {
                                    target_units[t].push(u);
                                }
                            }
                            cache_dirty = false;
                        }
                        let do_perturb = if dual_field.is_some() {
                            true
                        } else {
                            stale_best >= 4 && trial % 4 == 3
                        };
                        let (fc_improved_best, fc_mutated) = fixed_cost_vnd_pass(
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
                        if fc_improved_best {
                            stale_best = 0;
                            // Polish customer assignments via 1-move + 2-swap on the next burst.
                            continue;
                        } else if dual_field.is_some() {
                            stale_best += 1;
                            continue;
                        }
                    }

                    // Lagrangian Feasibility Tunneling (Strategic Oscillation + Dual Shadow Prices,
                    // Yagiura-Ibaraki-Glover 2004): on tight capacity-constrained discrete problems,
                    // temporarily relax capacity into per-(target,resource) dual prices lambda,
                    // tunnel through thin infeasible barriers, and repair via subgradient dual ascent.
                    if tunnel_attempts < 8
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
                        tunnel_attempts += 1;
                        if run_lagrangian_tunneling_pass(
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
                            tunnel_attempts,
                        ) {
                            cache_dirty = true;
                            stale_best = 0;
                            continue;
                        }
                    }

                    // Deep-search (`TightPack`): 3-Way Cycle Swaps (u1: t1->t2, u2: t2->t3, u3: t3->t1)
                    // and 2-for-1 Swaps (u1: t1->t2, u2+u3: t2->t1) on trial % 8 == 4 so trial % 8 == 0
                    // hot-target 1-move/2-swap bursts still execute!
                    if deep_search && trial % 8 == 4 && movable.len() >= 3 {
                        let cycle_attempts = (movable.len() * 2).clamp(120, 800);
                        let mut deep_changed = false;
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
                        continue;
                    }

                    // Every 8th trial, run a targeted hot-unit 1-move + 2-swap LAHC burst.
                    if trial.is_multiple_of(8) {
                        let hot_pool = target_heat.len().min(16);
                        let burst_moves = (movable.len() / 2).clamp(32, 400);
                        let mut burst_changed = false;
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

                            if b_i.is_multiple_of(2) {
                                // Targeted 1-move with LAHC acceptance.
                                let elig = model.eligible_targets_for(u1);
                                if elig.len() <= 1 {
                                    continue;
                                }
                                state.unplace(model, u1);
                                let mut cand_t: Option<usize> = None;
                                let check_k = elig.len().min(32);
                                for _ in 0..check_k {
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
                        continue;
                    }

                    // Adaptive Multi-Mode Ruin-and-Recreate LNS:
                    // Mode 0/1: Hot-target + random-target ruin (good for vector packing).
                    // Mode 2: Focused unit-subset ruin across hot targets (preserves Depend providers).
                    ruined.clear();
                    let hot_pool = target_heat.len().min(16);
                    if trial % 3 == 2 {
                        let subset_k = 8 + rng.range(17);
                        for _ in 0..subset_k {
                            let u = if hot_pool > 0 && target_heat[0].0 > EPSILON && rng.range(3) != 0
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
                    } else {
                        picked_targets.clear();
                        if model.has_pack_goal && trial.is_multiple_of(3) {
                            // Consolidation LNS mode: pick 1-2 lightest non-empty targets (to
                            // empty them) plus 1-2 random active targets to repack together.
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
                        } else {
                            if hot_pool > 0 && target_heat[0].0 > EPSILON {
                                picked_targets.push(target_heat[rng.range(hot_pool)].1);
                                if hot_pool > 1 {
                                    let t2 = target_heat[rng.range(hot_pool)].1;
                                    if !picked_targets.contains(&t2) {
                                        picked_targets.push(t2);
                                    }
                                }
                            }
                            let extra = 1 + (trial % 3);
                            for _ in 0..extra {
                                let rt = rng.range(model.num_targets());
                                if !model.drained[rt] && !picked_targets.contains(&rt) {
                                    picked_targets.push(rt);
                                }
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

                    if ruined.len() < 2 {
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
                    match trial % 3 {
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
                    for &u in &order {
                        let elig = model.eligible_targets_for(u);
                        let mut best_t: Option<usize> = None;
                        let check_count = elig.len().min(target_sample);
                        for k in 0..check_count {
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
                    let accepted = if all_placed && state.depend_all_ok(model) {
                        state.evaluate_dense(model, &mut cand_score);
                        cmp_dense_lex(&cand_score, &cur_score) != Ordering::Greater
                            || cmp_dense_lex(&cand_score, &history[h_off..h_off + num_tiers])
                                == Ordering::Less
                    } else {
                        false
                    };

                    if accepted {
                        cur_score.copy_from_slice(&cand_score);
                        cache_dirty = true;
                        if cmp_dense_lex(&cur_score, &global_best_score) == Ordering::Less {
                            global_best_score.copy_from_slice(&cur_score);
                            global_best_assign.clone_from(&state.unit_to_target);
                            stale_best = 0;
                        } else {
                            stale_best += 1;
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
) -> Option<Vec<usize>> {
    let nt = model.num_tiers();
    let mut placed = Vec::with_capacity(units.len());
    let mut best_delta = vec![0.0_f64; nt];

    // Pre-order by static regret (2nd-best minus best affinity on allowed targets), then demand.
    let mut ordered: Vec<(f64, f64, usize)> = Vec::with_capacity(units.len());
    for &u in units {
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
        let mut best_t: Option<usize> = None;
        for &t in model.eligible_targets_for(u) {
            if !allowed[t] {
                continue;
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
/// ordering with optional dual capacity shadow prices `shadow_weight * lambda_t * w_agg(u, t)`
/// scaled consistently with `df.aff_weight` and `df.resource_weights`.
/// Enforces 100% hard feasibility via `state.fast_can_place` and `state.depend_all_ok`;
/// on any failure, restores the exact previous assignment and returns `false`.
#[allow(clippy::too_many_arguments)]
fn try_assign_open_set(
    model: &CompiledModel,
    state: &mut AssignmentState,
    movable: &[usize],
    open_mask: &[bool],
    dual_field: Option<&DualField>,
    shadow_weight: f64,
    evaluations: &mut u64,
) -> bool {
    let m = model.num_targets();
    let nr = model.num_resources();
    let aff_weight = dual_field.map_or(1.0, |df| df.aff_weight);
    let w_agg_for = |u: usize, t: usize| -> f64 {
        if let Some(df) = dual_field {
            let mut w = 0.0_f64;
            for (r, &a) in df.resource_weights.iter().enumerate().take(nr) {
                w += a * model.demand_on(u, t, r).max(0.0);
            }
            w
        } else {
            model.sort_demand(u)
        }
    };

    // Fast global capacity pre-check (skip when target-dependent demands exist).
    if model.unit_target_demand.is_none() {
        for r in 0..nr {
            let mut open_cap = 0.0_f64;
            for t in 0..m {
                if open_mask[t] && !model.drained[t] {
                    open_cap += model.target_capacity[t * nr + r];
                }
            }
            let mut total_dem = 0.0_f64;
            for u in 0..model.num_units() {
                total_dem += model.unit_demand[u * nr + r];
            }
            if open_cap + EPSILON < total_dem {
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

    // Order movable units by descending (2nd-best eff_cost - 1st-best eff_cost) / demand.
    let mut ordered: Vec<(f64, f64, usize)> = Vec::with_capacity(movable.len());
    for &u in movable {
        let dem = model.sort_demand(u).max(1e-6);
        let mut best1 = f64::INFINITY;
        let mut best2 = f64::INFINITY;
        for &t in &open_list {
            if !model.is_statically_eligible(u, t) {
                continue;
            }
            let mut eff = -model.affinity_for(u, t) * aff_weight;
            if shadow_weight > 0.0
                && let Some(df) = dual_field
            {
                eff += shadow_weight * df.target_shadow_price[t] * w_agg_for(u, t);
            }
            if eff < best1 {
                best2 = best1;
                best1 = eff;
            } else if eff < best2 {
                best2 = eff;
            }
        }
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
    for &(_, _dem, u) in &ordered {
        let mut best_t: Option<usize> = None;
        let mut best_eff = f64::INFINITY;
        for &t in &open_list {
            if !model.is_statically_eligible(u, t) {
                continue;
            }
            *evaluations += 1;
            if !state.fast_can_place(model, u, t) {
                continue;
            }
            let mut eff = -model.affinity_for(u, t) * aff_weight;
            if shadow_weight > 0.0
                && let Some(df) = dual_field
            {
                eff += shadow_weight * df.target_shadow_price[t] * w_agg_for(u, t);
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
                Some(df),
                sw,
                evaluations,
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

    let total_dem: Vec<f64> = (0..nr)
        .map(|r| {
            (0..model.num_units())
                .map(|u| model.unit_demand[u * nr + r])
                .sum()
        })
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
    for sample_idx in 0..20 {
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
                    let cap_sum: f64 = (0..m)
                        .filter(|&i| mask[i])
                        .map(|i| model.target_capacity[i * nr + r])
                        .sum();
                    cap_sum >= total_dem[r] * slack_mult
                });
                if enough {
                    break;
                }
                mask[t] = true;
            }
        }
        let sw = if sample_idx % 2 == 0 { 0.0 } else { 0.5 };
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
            Some(df),
            *sw,
            evaluations,
        ) {
            state.evaluate_dense(model, cand_score);
            let promising = cmp_dense_lex(cand_score, global_best_score) == Ordering::Less
                || (global_best_score[0] > 0.0 && cand_score[0] <= global_best_score[0] * 1.04);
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

    for _round in 0..4 {
        let mut improved = false;
        // 1-move across currently open targets.
        for u in 0..model.num_units() {
            if !is_movable[u] || time_exceeded(*evaluations) {
                continue;
            }
            let Some(cur_t) = state.unit_to_target[u] else {
                continue;
            };
            state.unplace(model, u);
            let mut best_t = cur_t;
            let mut best_s = cur_score.to_vec();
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
        if model.num_units() <= 600 && open_list.len() >= 2 && open_list.len() <= 40 {
            let mut by_target: Vec<Vec<usize>> = vec![Vec::new(); m];
            for u in 0..model.num_units() {
                if is_movable[u]
                    && let Some(t) = state.unit_to_target[u]
                {
                    by_target[t].push(u);
                }
            }
            let pure_aff_fc = !model.has_non_separable_goals
                && model.goals.iter().all(|g| {
                    g.tier_idx != 0
                        || matches!(
                            g.kind,
                            crate::compiled::CompiledGoalKind::Affinity
                                | crate::compiled::CompiledGoalKind::FixedCost
                        )
                });
            let mut top_t: Vec<(f64, usize)> = Vec::with_capacity(open_list.len());
            for u1 in 0..model.num_units() {
                if !is_movable[u1] || time_exceeded(*evaluations) {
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
                        let feasible = state.can_leave_scope(model, u1, t1, t2)
                            && state.can_leave_scope(model, u2, t2, t1)
                            && state.fast_can_place(model, u1, t2)
                            && {
                                state.place(model, u1, t2);
                                let ok2 = state.fast_can_place(model, u2, t1);
                                if !ok2 {
                                    state.unplace(model, u1);
                                }
                                ok2
                            };
                        if feasible {
                            state.place(model, u2, t1);
                            let dep_ok =
                                model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                            if dep_ok {
                                state.evaluate_dense(model, cand_score);
                                if cmp_dense_lex(cand_score, cur_score) == Ordering::Less {
                                    cur_score.copy_from_slice(cand_score);
                                    improved = true;
                                    swapped = true;
                                    break;
                                }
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
        if !improved || open_list.len() <= 1 {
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
) -> Vec<(usize, usize)> {
    let mut cands: Vec<(f64, usize, usize)> = Vec::new();
    for u in 0..model.num_units() {
        if !is_movable[u] {
            continue;
        }
        let Some(cur_t) = state.unit_to_target[u] else {
            continue;
        };
        if cur_t == t_open || !model.is_statically_eligible(u, t_open) {
            continue;
        }
        let gain = model.affinity_for(u, t_open) - model.affinity_for(u, cur_t);
        if gain > EPSILON {
            let ratio = gain / model.sort_demand(u).max(1e-6);
            cands.push((ratio, u, cur_t));
        }
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));

    let mut pulled = Vec::new();
    for &(_, u, cur_t) in &cands {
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
/// Returns `(improved_global_best, state_mutated)`.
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
    for t in 0..m {
        if model.drained[t] {
            continue;
        }
        if state.target_unit_count[t] > 0 {
            // Only targets with zero pinned/non-movable units can actually be closed.
            if target_units[t].len() == state.target_unit_count[t] {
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
        for t in 0..m {
            if t != t_close && !model.drained[t] && state.target_unit_count[t] > 0 {
                allowed[t] = true;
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
        if let Some(placed) =
            try_place_units_allowed(model, state, &unit_buf, &allowed, None, delta_buf, evaluations)
        {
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
                    let mut improved_best = false;
                    if cmp_dense_lex(cur_score, global_best_score) == Ordering::Less {
                        global_best_score.copy_from_slice(cur_score);
                        global_best_assign.clone_from(&state.unit_to_target);
                        improved_best = true;
                    }
                    return (improved_best, true);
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
        let pulled = pull_units_into_target(model, state, t_open, is_movable, evaluations);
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
                let mut improved_best = false;
                if cmp_dense_lex(cur_score, global_best_score) == Ordering::Less {
                    global_best_score.copy_from_slice(cur_score);
                    global_best_assign.clone_from(&state.unit_to_target);
                    improved_best = true;
                }
                return (improved_best, true);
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
                for t in 0..m {
                    if t == t_open
                        || (t != t_close && !model.drained[t] && state.target_unit_count[t] > 0)
                    {
                        allowed[t] = true;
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
                ) {
                    let pulled =
                        pull_units_into_target(model, state, t_open, is_movable, evaluations);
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
                            let mut improved_best = false;
                            if cmp_dense_lex(cur_score, global_best_score) == Ordering::Less {
                                global_best_score.copy_from_slice(cur_score);
                                global_best_assign.clone_from(&state.unit_to_target);
                                improved_best = true;
                            }
                            return (improved_best, true);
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

            for attempt in 0..16 {
                if time_exceeded(*evaluations) {
                    break;
                }
                allowed.fill(false);
                for t in 0..m {
                    if !model.drained[t] && state.target_unit_count[t] > 0 {
                        allowed[t] = true;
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

                let sw = if attempt % 2 == 0 { 0.0 } else { 0.5 };
                if !try_assign_open_set(
                    model,
                    state,
                    movable,
                    &allowed,
                    Some(df),
                    sw,
                    evaluations,
                ) {
                    continue;
                }
                state.evaluate_dense(model, cand_score);
                let promising = cmp_dense_lex(cand_score, cur_score) == Ordering::Less
                    || (cur_score[0] > 0.0 && cand_score[0] <= cur_score[0] * 1.035);
                if promising {
                    let mut scratch = vec![0.0_f64; model.num_tiers()];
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

                // Compare full lexicographic tiers: only apply Metropolis to worsening tier 0,
                // never accept a move that ties tier 0 and worsens tier 1+.
                let first_diff = cand_score
                    .iter()
                    .zip(cur_score.iter())
                    .enumerate()
                    .find(|(_, (c, cur))| (*c - *cur).abs() > EPSILON);
                let is_better = matches!(first_diff, Some((_, (c, cur))) if c < cur);
                let accept_metropolis = match first_diff {
                    Some((0, (&c, &cur))) if c > cur && c.is_finite() && cur.is_finite() => {
                        rng.next_f64() < (-(c - cur) / temp).exp()
                    }
                    _ => false,
                };

                let mut improved_best = false;
                if cmp_dense_lex(cand_score, global_best_score) == Ordering::Less {
                    global_best_score.copy_from_slice(cand_score);
                    global_best_assign.clone_from(&state.unit_to_target);
                    improved_best = true;
                }

                if is_better || accept_metropolis {
                    cur_score.copy_from_slice(cand_score);
                    return (improved_best, true);
                }
                restore_movable_snapshot(model, state, movable, &cur_snapshot);
            }
            return (false, false);
        }

        // Fallback when DualField is unavailable: random feasible facility swap.
        for _ in 0..6 {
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
            for t in 0..m {
                if t == t_open1
                    || t == t_open2
                    || (t != t_close && !model.drained[t] && state.target_unit_count[t] > 0)
                {
                    allowed[t] = true;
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
            ) {
                let pulled = pull_units_into_target(model, state, t_open1, is_movable, evaluations);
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
                    let mut improved_best = false;
                    if cmp_dense_lex(cur_score, global_best_score) == Ordering::Less {
                        global_best_score.copy_from_slice(cur_score);
                        global_best_assign.clone_from(&state.unit_to_target);
                        improved_best = true;
                    }
                    return (improved_best, true);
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

/// Scale-invariant Shifted Log-Sum-Exp (Entropic Potential) Homotopy for
/// `GoalKind::PeakQuotaUtilization`:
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
                    let min_f = sp.map_or(0.0, |s| s.min_fraction);
                    let q_den = sp.and_then(|s| s.quantum_denominator);
                    let same_label = sp.and_then(|s| s.same_label.as_deref());

                    split_cands.clear();
                    for &(t_from, f_from) in &cur_parts {
                        if f_from <= EPSILON {
                            continue;
                        }
                        let mut eval_to = |t_to: usize| {
                            if t_to == t_from {
                                return;
                            }
                            let to_existing = cur_parts.iter().any(|&(pt, _)| pt == t_to);
                            let only_full_replace = !to_existing && cur_parts.len() >= max_parts;

                            // Quick `same_label` compatibility check with remaining parts
                            // (all parts of a split must carry the label with equal value).
                            if let Some(lbl) = same_label {
                                let will_be_split = cur_parts.len() > 1 || !only_full_replace;
                                if will_be_split {
                                    let Some(to_lbl) = model.target_labels[t_to].get(lbl) else {
                                        return;
                                    };
                                    for &(pt, _) in &cur_parts {
                                        if pt == t_from && (only_full_replace || cur_parts.len() == 1)
                                        {
                                            continue;
                                        }
                                        let Some(p_lbl) = model.target_labels[pt].get(lbl) else {
                                            return;
                                        };
                                        if !crate::model::values_equal(p_lbl, to_lbl) {
                                            return;
                                        }
                                    }
                                }
                            }

                            *evaluations += 1;
                            if let Some((df, dlse)) = best_lse_transfer_step(
                                model,
                                state,
                                u,
                                t_from,
                                t_to,
                                f_from,
                                to_existing,
                                only_full_replace,
                                min_f,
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
    // 1. Virtual Relax-Then-Round (Convex LSE Relaxation + Iterative Pessimistic-Estimator
    //    Rounding on S_beta — Raghavan 1988 / Jain 2001).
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
/// screening and 10-iteration bisection on $g'(\text{df}) = 0$.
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
    min_f: f64,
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
                let e = arg.min(60.0).exp();
                g += beta_eff * (c * inv_lim) * e;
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
        let d = eval_delta(f_from);
        return if d < -1e-12 { Some((f_from, d)) } else { None };
    }

    // Unconstrained 1D convex minimizer on [0, f_from].
    let df_star = if eval_deriv(f_from) <= 0.0 {
        f_from
    } else {
        let mut lo = 0.0_f64;
        let mut hi = f_from;
        for _ in 0..10 {
            let mid = 0.5 * (lo + hi);
            if eval_deriv(mid) < 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    // Build discrete/feasible candidate steps respecting `quantum_denominator` and `min_fraction`.
    let mut best: Option<(f64, f64)> = None;
    let mut consider = |df: f64| {
        if df <= EPSILON || df > f_from + EPSILON {
            return;
        }
        let df = df.min(f_from);
        let rem = f_from - df;
        if min_f > 0.0 {
            if !to_existing && df + EPSILON < min_f {
                return;
            }
            if rem > EPSILON && rem + EPSILON < min_f {
                return;
            }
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
        if min_f > 0.0 {
            let min_ticks = (min_f * qf - 1e-9).ceil().max(1.0) as u32;
            if min_ticks <= max_ticks {
                consider((min_ticks as f64) / qf);
                if max_ticks > min_ticks {
                    consider(((max_ticks - min_ticks) as f64) / qf);
                }
            }
        }
        consider((max_ticks as f64) / qf);
    } else {
        consider(df_star);
        if min_f > 0.0 {
            if !to_existing && df_star < min_f {
                consider(min_f);
            }
            let rem = f_from - df_star;
            if rem > EPSILON && rem < min_f {
                consider(f_from);
                if f_from > min_f {
                    consider(f_from - min_f);
                }
            }
        }
    }

    best
}

/// Virtual Relax-Then-Round for atomic `GoalKind::PeakQuotaUtilization`:
/// 1. Relaxes atomic movable units into continuous probability distributions over their eligible
///    targets on a lightweight `rel_quota: Vec<f64>` and solves the convex Shifted LSE relaxation
///    via 1D pairwise Frank–Wolfe coordinate descent.
/// 2. Rounds fractional units via **Iterative Pessimistic-Estimator Rounding** (Raghavan 1988 +
///    Jain 2001): rounds waves of largest-impact fractional units to the atomic target minimizing
///    $S_\beta$, re-optimizing remaining unrounded fractional units between waves to absorb
///    rounding discrepancy.
/// 3. Builds a 100%-feasible atomic `AssignmentState`, runs a short atomic LSE polish, and adopts
///    the result if and only if exact `evaluate_dense` strictly improves `cur_score`.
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
    let mut locked = vec![false; n_atom];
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

    // Helper: one fractional pairwise Frank-Wolfe sweep over unlocked units in `active_indices`.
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
                                let e = arg.min(60.0).exp();
                                g += beta_eff * (c * inv) * e;
                            }
                        }
                        g
                    };
                    if eval_deriv(0.0) >= -1e-12 {
                        return;
                    }
                    let df = if eval_deriv(f_from) <= 0.0 {
                        f_from
                    } else {
                        let mut lo = 0.0_f64;
                        let mut hi = f_from;
                        for _ in 0..8 {
                            let mid = 0.5 * (lo + hi);
                            if eval_deriv(mid) < 0.0 {
                                lo = mid;
                            } else {
                                hi = mid;
                            }
                        }
                        0.5 * (lo + hi)
                    };
                    if df <= 1e-6 {
                        return;
                    }
                    let mut dlse = 0.0_f64;
                    for &(q, c) in &scratch {
                        let inv = model.quota_inv_limit[q];
                        let r0 = rq[q] * inv;
                        let r1 = (rq[q] + c * df).max(0.0) * inv;
                        dlse += (beta_eff * (r1 - rho_ref)).clamp(-60.0, 60.0).exp()
                            - (beta_eff * (r0 - rho_ref)).clamp(-60.0, 60.0).exp();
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

    // Stage 2: Iterative Pessimistic-Estimator Rounding (Raghavan 1988 + Jain 2001).
    loop {
        if time_exceeded(*evaluations) {
            return;
        }
        let mut frac_indices: Vec<(f64, usize)> = Vec::new();
        for idx in 0..n_atom {
            if !locked[idx] && rel_parts[idx].len() > 1 {
                let max_f = rel_parts[idx]
                    .iter()
                    .map(|&(_, f)| f)
                    .fold(0.0_f64, f64::max);
                let impact = model.sort_demand(atomic_movable[idx]) * (1.0 - max_f);
                frac_indices.push((impact, idx));
            }
        }
        if frac_indices.is_empty() {
            break;
        }
        frac_indices.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let wave_len = if frac_indices.len() <= 8 {
            1
        } else {
            (frac_indices.len() / 4).max(1)
        };
        let round_beta = 256.0_f64;

        for &(_, idx) in frac_indices.iter().take(wave_len) {
            let u = atomic_movable[idx];
            // Remove fractional allocation from `rel_quota`.
            for &(pt, pf) in &rel_parts[idx] {
                apply_rel(&mut rel_quota, u, pt, -pf);
            }
            let rho_ref = peak_of(&rel_quota).max(1e-9);
            let beta_eff = round_beta / rho_ref;

            // Pick the single atomic target minimizing exact Shifted LSE (pessimistic estimator).
            let elig = model.eligible_targets_for(u);
            let mut best_t = rel_parts[idx][0].0;
            let mut best_lse = f64::INFINITY;
            let mut eval_cand = |t: usize| {
                *evaluations += 1;
                let mut dlse = 0.0_f64;
                model.for_each_matching_quota(u, t, |q, ri, _, _| {
                    let inv = model.quota_inv_limit[q];
                    if inv > 0.0 {
                        let inc = match ri {
                            Some(r) => model.demand_on(u, t, r),
                            None => 1.0,
                        };
                        if inc > 0.0 {
                            let r0 = rel_quota[q] * inv;
                            let r1 = (rel_quota[q] + inc) * inv;
                            dlse += (beta_eff * (r1 - rho_ref)).clamp(-60.0, 60.0).exp()
                                - (beta_eff * (r0 - rho_ref)).clamp(-60.0, 60.0).exp();
                        }
                    }
                });
                if dlse < best_lse {
                    best_lse = dlse;
                    best_t = t;
                }
            };
            if elig.len() <= target_sample {
                for &t in elig {
                    eval_cand(t);
                }
            } else {
                for &(pt, _) in &rel_parts[idx] {
                    eval_cand(pt);
                }
            }

            rel_parts[idx].clear();
            rel_parts[idx].push((best_t, 1.0));
            apply_rel(&mut rel_quota, u, best_t, 1.0);
            locked[idx] = true;
        }

        // Re-optimize remaining unrounded fractional units to absorb rounding discrepancy.
        let remaining: Vec<usize> = frac_indices
            .iter()
            .skip(wave_len)
            .map(|&(_, idx)| idx)
            .collect();
        if !remaining.is_empty() {
            for _ in 0..2 {
                if !fractional_sweep(
                    &mut rel_quota,
                    &mut rel_parts,
                    &remaining,
                    256.0,
                    evaluations,
                    rng,
                ) {
                    break;
                }
            }
        }
    }

    // Stage 3: Build & verify a real 100%-feasible atomic `AssignmentState` from the rounded targets.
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

    for (idx, &u) in atomic_movable.iter().enumerate() {
        let rounded_t = rel_parts[idx][0].0;
        if cand_state.fast_can_place(model, u, rounded_t) {
            cand_state.place(model, u, rounded_t);
        } else {
            // Fallback to best feasible eligible target minimizing LSE.
            let rho_ref = cand_state.peak_quota_utilization(model).max(1e-9);
            let beta_eff = 256.0 / rho_ref;
            let mut fb_t: Option<usize> = None;
            let mut fb_lse = f64::INFINITY;
            for &t in model.eligible_targets_for(u) {
                if time_exceeded(*evaluations) {
                    return;
                }
                *evaluations += 1;
                if cand_state.fast_can_place(model, u, t) {
                    let dlse = cand_state.delta_quota_lse(model, u, t, 1.0, beta_eff, rho_ref);
                    if dlse < fb_lse {
                        fb_lse = dlse;
                        fb_t = Some(t);
                    }
                }
            }
            if let Some(t) = fb_t {
                cand_state.place(model, u, t);
            } else {
                return;
            }
        }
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
                let stride = if elig.len() > check_len {
                    (elig.len() / check_len.max(1)).max(1)
                } else {
                    1
                };
                let start_off = if elig.len() > check_len {
                    (u * 17) % elig.len()
                } else {
                    0
                };
                for k in 0..check_len {
                    let t = elig[(start_off + k * stride) % elig.len()];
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

    for round in 0..16 {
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
        let mut q_star_units: Vec<(f64, usize, usize)> = Vec::new();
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
            let n1 = elig1.len().min(64);
            let stride1 = if elig1.len() > n1 {
                (elig1.len() / n1.max(1)).max(1)
            } else {
                1
            };
            let off1 = if elig1.len() > n1 {
                (round * 13 + u1 * 7) % elig1.len()
            } else {
                0
            };
            for k1 in 0..n1 {
                let t1_new = elig1[(off1 + k1 * stride1) % elig1.len()];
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

                    let mut q2_units: Vec<(f64, usize, usize)> = Vec::new();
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
                        let elig2 = model.eligible_targets_for(u2);
                        let n2 = elig2.len().min(64);
                        let stride2 = if elig2.len() > n2 {
                            (elig2.len() / n2.max(1)).max(1)
                        } else {
                            1
                        };
                        let off2 = if elig2.len() > n2 {
                            (round * 19 + u2 * 11) % elig2.len()
                        } else {
                            0
                        };
                        for k2 in 0..n2 {
                            let t2_new = elig2[(off2 + k2 * stride2) % elig2.len()];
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

/// Lagrangian Feasibility Tunneling (Strategic Oscillation + Dual Shadow Prices,
/// Yagiura–Ibaraki–Glover 2004):
///
/// On tight pure-capacity discrete problems (GAP, Bin Packing, SSCFLP), feasible solutions often
/// form disconnected islands under feasible 1-moves. This pass:
/// 1. Relaxes unscoped `Capacity` into per-(target, resource) shadow prices $\lambda_{t,r} > 0$,
///    minimizing $L(x, \lambda) = f_0(x) + \sum_{t,r} \lambda_{t,r} \max(0, \text{used}_{t,r} - \text{lim}_{t,r})$.
/// 2. Tunnels briefly into the slightly-infeasible region (2 Lagrangian 1-move sweeps, plus a
///    Lagrangian facility-close probe when `FixedCost` is active).
/// 3. Repairs back to the feasible boundary via multiplicative subgradient dual ascent
///    ($\lambda_{t,r} \leftarrow 2.0\,\lambda_{t,r}$ on overloaded slots) and reduced-cost
///    ejections.
/// 4. Commits if and only if the landed state is 100% feasible and strictly improves `cur_score`;
///    otherwise restores the exact pre-tunnel feasible state.
#[allow(clippy::too_many_arguments)]
fn run_lagrangian_tunneling_pass(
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
) -> bool {
    let nr = model.num_resources();
    let nt = model.num_targets();
    if nr == 0 || nt < 2 || cur_score.is_empty() || model.has_non_separable_goals {
        return false;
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
            _ => return false,
        }
    }
    if !has_cap {
        return false;
    }

    // Bit-exact snapshot of pre-tunnel feasible state for guaranteed safe rollback.
    let saved_state = state.clone();

    // Scale-calibrate initial Lagrangian shadow prices from current tier-0 score & demand.
    let mut total_dem = 0.0_f64;
    for &u in movable {
        total_dem += model.sort_demand(u);
    }
    let avg_cost = (cur_score[0].abs() / (movable.len() as f64).max(1.0)).max(1.0);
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

    // Helper: evaluate exact Lagrangian delta of placing unplaced `u` onto `t` (vs. current state).
    let lagrangian_place_cost = |st: &AssignmentState,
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

    // Optional FixedCost tunneling kick: close 1 random open target by dispersing its units to
    // other currently-open targets under Lagrangian pricing (temporarily overflowing them).
    if model.has_fixed_cost_goal && attempt.is_multiple_of(2) {
        let open_targets: Vec<usize> = (0..nt)
            .filter(|&t| !model.drained[t] && state.target_unit_count[t] > 0)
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
                    let c = lagrangian_place_cost(state, u, t, &lambda, delta_buf);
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

    // Phase 1: Tunnel into slightly-infeasible region (2 Lagrangian 1-move sweeps).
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
            let cur_c = lagrangian_place_cost(state, u, from_t, &lambda, delta_buf);
            let mut best_t = from_t;
            let mut best_c = cur_c - 1e-9;
            for &t in elig {
                if t == from_t {
                    continue;
                }
                *evaluations += 1;
                let c = lagrangian_place_cost(state, u, t, &lambda, delta_buf);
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

    // Phase 2: Subgradient dual ascent + reduced-cost feasibility repair (up to 8 rounds).
    let mut landed_feasible = cap_excess(state) <= EPSILON;
    for _round in 0..8 {
        if landed_feasible || time_exceeded(*evaluations) {
            break;
        }
        // Multiplicative dual ascent on overloaded (target, resource) slots.
        let mut target_over = vec![false; nt];
        for (t, over_flag) in target_over.iter_mut().enumerate() {
            for r in 0..nr {
                let slot = t * nr + r;
                if cap_lim[slot].is_finite() && state.target_used[slot] > cap_lim[slot] + EPSILON {
                    lambda[slot] = (lambda[slot] * 2.0).min(1e12);
                    *over_flag = true;
                }
            }
        }

        // Eject cheapest reduced-cost units off overloaded targets.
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
            let cur_c = lagrangian_place_cost(state, u, from_t, &lambda, delta_buf);
            let mut best_t = from_t;
            let mut best_c = cur_c - 1e-9;
            for &t in model.eligible_targets_for(u) {
                if t == from_t {
                    continue;
                }
                *evaluations += 1;
                let c = lagrangian_place_cost(state, u, t, &lambda, delta_buf);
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
            // Escalate lambda faster if stuck on an overloaded target.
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
            if cmp_dense_lex(cur_score, global_best_score) == Ordering::Less {
                global_best_score.copy_from_slice(cur_score);
                global_best_assign.clone_from(&state.unit_to_target);
            }
            return true;
        }
    }

    // Bit-exact safe rollback to pre-tunnel feasible state.
    *state = saved_state;
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ConstraintSpec, GoalKind, GoalSpec, Problem, SolveMode};
    use crate::verifier::SolveStatus;

    fn cpu_cap_spec() -> ConstraintSpec {
        ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: Some(1.0),
            max_absolute: None,
            scope: None,
            transient: false,
        }
    }

    #[test]
    fn local_search_lse_derivative_bisects_under_large_beta_overshoot() {
        // Two targets each with a quota: t0 limit 10.0, t1 limit 1.0. Unit u0 (splittable,
        // demand 10.0) starts atomically on t0 (rho0 = 1.0, rho1 = 0.0). At beta = 1024,
        // transferring full f_from = 1.0 pushes rho1 to 10.0 -> arg = 1024 * 9.0 = 9216 >> 60.0!
        // With the old `(-60..=60).contains(&arg)` bug, the derivative term at f_from = 1.0 was
        // dropped to 0, skipping bisection and jumping to f_from = 1.0!
        let problem = Problem::builder()
            .mode(SolveMode::PlacePending)
            .target("t0")
            .capacity([("cpu", 100.0)])
            .label("pool", "p0")
            .done()
            .target("t1")
            .capacity([("cpu", 100.0)])
            .label("pool", "p1")
            .done()
            .unit("u0")
            .demand([("cpu", 10.0)])
            .splittable(true)
            .done()
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::Quota {
                where_unit: Vec::new(),
                where_target: vec![crate::model::LabelExpr::eq("pool", "p0")],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: Vec::new(),
                where_target: vec![crate::model::LabelExpr::eq("pool", "p1")],
                resource: "cpu".to_string(),
                max_absolute: Some(1.0),
                max_share: None,
                soft: true,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            })
            .build();

        let model = CompiledModel::compile(problem).expect("compile");
        let mut state = AssignmentState::new(&model);
        state.place(&model, 0, 0); // u0 atomically on t0: rho0=1.0, rho1=0.0
        let mut scratch = Vec::new();
        let (df, _dlse) = best_lse_transfer_step(
            &model,
            &state,
            0,
            0,
            1,
            1.0,
            false,
            false,
            0.0,
            None,
            1024.0,
            1.0,
            &mut scratch,
        )
        .expect("should find interior improving transfer step");
        // With beta_eff=1024, arg0 drops below -60 at df = 60/1024 ~ 0.0586, so the single step
        // cleanly bisects into the interior (0.04 < df < 0.12) instead of skipping bisection to
        // df = 1.0 and returning None; and full LocalSearch converges to the exact 10/11 ~ 0.9091 peak.
        assert!(
            df > 0.04 && df < 0.12,
            "expected interior bisection step under beta=1024 overshoot, got {df}"
        );
        let sol = LocalSearchEngine
            .solve_compiled(&model, Budget::millis(200))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty());
        let peak = sol.objective.tiers[&0];
        assert!(
            (peak - (10.0 / 11.0)).abs() < 1e-2,
            "expected converged PeakQuotaUtilization ~ 0.9091, got {peak}"
        );
    }

    #[test]
    fn local_search_peak_quota_with_secondary_goal_optimizes_both_tiers() {
        let mut b = Problem::builder().mode(SolveMode::PlacePending);
        for t in 0..4 {
            b = b
                .target(format!("t{t}"))
                .capacity([("cpu", 10.0)])
                .label("pool", if t < 2 { "p0" } else { "p1" })
                .done();
        }
        for u in 0..4 {
            b = b
                .unit(format!("u{u}"))
                .demand([("cpu", 2.0)])
                .prefer_target(if u % 2 == 0 { "t0" } else { "t3" }, 20.0)
                .done();
        }
        let problem = b
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::Quota {
                where_unit: Vec::new(),
                where_target: vec![crate::model::LabelExpr::eq("pool", "p0")],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: Vec::new(),
                where_target: vec![crate::model::LabelExpr::eq("pool", "p1")],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: true,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            })
            .goal(GoalSpec {
                priority: 1,
                weight: 1.0,
                kind: GoalKind::Affinity,
            })
            .build();

        let sol = LocalSearchEngine
            .solve(&problem, Budget::millis(300))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty());
        // Optimal tier 0 = 0.4 (2 units per pool), optimal tier 1 = -80.0 (even units on t0, odd on t3).
        assert!(
            (sol.objective.tiers[&0] - 0.4).abs() < 1e-6,
            "tier 0 peak quota = {}",
            sol.objective.tiers[&0]
        );
        assert!(
            (sol.objective.tiers[&1] - (-80.0)).abs() < 1e-6,
            "tier 1 affinity = {}",
            sol.objective.tiers[&1]
        );
    }

    #[test]
    fn local_search_fixed_cost_fallback_terminates_without_timeout_burn() {
        // FixedCost + Spread (ineligible for DualField -> exercises fallback perturbation path)
        // with a pinned unit on f0. Should terminate via stale_best well before a 2s timeout.
        let problem = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("f0")
            .capacity([("cpu", 10.0)])
            .fixed_cost(50.0)
            .done()
            .target("f1")
            .capacity([("cpu", 10.0)])
            .fixed_cost(50.0)
            .done()
            .target("f2")
            .capacity([("cpu", 10.0)])
            .fixed_cost(200.0)
            .done()
            .unit("u_pin")
            .demand([("cpu", 2.0)])
            .group("app", "web")
            .assigned("f0")
            .pinned(true)
            .done()
            .unit("u1")
            .demand([("cpu", 2.0)])
            .group("app", "web")
            .done()
            .unit("u2")
            .demand([("cpu", 2.0)])
            .group("app", "db")
            .done()
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::Spread {
                group: Some("app".to_string()),
                where_unit: Vec::new(),
                max_per_target: Some(1),
                max_per_scope: None,
                min_scopes: None,
                scope: None,
                on_target_label: None,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::FixedCost,
            })
            .build();

        let t0 = Instant::now();
        let sol = LocalSearchEngine
            .solve(&problem, Budget::millis(2000))
            .expect("solve");
        let elapsed = t0.elapsed();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty());
        assert!(
            elapsed < Duration::from_millis(500),
            "fallback FixedCost perturbation should terminate via stale_best, took {:?}",
            elapsed
        );
    }
}




