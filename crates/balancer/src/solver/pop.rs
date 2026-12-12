use crate::compiled::{
    cmp_dense_lex, CompiledConstraint, CompiledGoalKind, CompiledModel, EPSILON,
};
use crate::model::{BalanceFormula, ConstraintSpec, Problem, SolveMode, TargetTier};
use crate::solver::local_search::LocalSearchEngine;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution, verify_and_build_solution_with_splits, Explanation, Solution,
    SolveStats,
};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

/// Multi-core Partitioned Optimization Problems (POP) engine (Narayanan et al., SOSP '21).
///
/// Partitions large problems ($N$ units × $M$ targets) into $k$ capability- and capacity-stratified
/// shards, solves all shards in parallel using `rayon`, merges the assignments, and independently
/// verifies the global solution against the full original [`Problem`].
///
/// Execution paths:
/// - **Zero-copy fast path** (the 10k–500k scale path): for separable fleets, shards operate
///   directly over `&CompiledModel` index slices with zero `Problem` cloning or recompilation.
/// - **Per-shard sub-problem fallback**: for shardable problems using non-separable balance
///   formulas (`Linear`/`Max`), `target_demand`, `splittable` units, `MovedResource`, per-target
///   `MaxDistinctGroups`, shardable `MaxChurn`, or shard-local soft quotas, each shard is compiled
///   and solved independently via [`LocalSearchEngine`].
/// - **Direct unsharded delegation**: delegates directly to [`LocalSearchEngine`] on small
///   problems (`shards <= 1`, `targets < shards * 4`, or `units < shards * 4`), on cross-shard
///   constraints/goals (`Spread`, `Colocate`, `Depend`, scoped `Capacity`, `transient` `Capacity`
///   with pre-assigned units, non-target `MaxDistinctGroups`, `ConsistentHash`,
///   `PeakQuotaUtilization`, `QuotaOverage` over soft quotas spanning shards, or `MaxChurn` with
///   `Drain` / initial violations / tight budgets), and whenever pre-assigned usage already
///   exceeds a hard `Quota` limit (requiring global feasibility repair).
#[derive(Clone, Debug)]
pub struct PopEngine {
    pub shards: usize,
}

impl Default for PopEngine {
    fn default() -> Self {
        Self { shards: 8 }
    }
}

impl PopEngine {
    pub fn with_shards(shards: usize) -> Self {
        Self {
            shards: shards.max(1),
        }
    }
}

/// Exact parity with [`CompiledModel::units_to_place`]: returns `true` iff the solver may place or
/// relocate `u`.
#[inline]
fn is_unit_movable(model: &CompiledModel, u: usize) -> bool {
    match model.mode {
        SolveMode::PlacePending => match model.initial_assignment[u] {
            None => true,
            Some(t) => !model.pinned[u] && model.drained[t],
        },
        SolveMode::Rebalance => {
            if model.pinned[u] && model.initial_assignment[u].is_some() {
                return false;
            }
            if model.cooldown[u]
                && let Some(t) = model.initial_assignment[u]
                && !model.drained[t]
            {
                return false;
            }
            true
        }
    }
}

/// Exact remainder-aware split of `max_evaluations` across `k` shards so
/// `sum_{s=0..k} shard_max_evals(total, k, s) == total`.
#[inline]
fn shard_max_evals(max_evaluations: Option<u64>, k: usize, s: usize) -> Option<u64> {
    max_evaluations.map(|total| {
        let k64 = k as u64;
        let base = total / k64;
        let rem = total % k64;
        base + u64::from((s as u64) < rem)
    })
}

/// Snake-order shard index (`0, 1, ..., count-1, count-1, ..., 1, 0`) so descending-sorted items
/// balance total weight evenly across shards instead of piling heavy items into shard 0.
#[inline]
fn snake_shard(step: usize, count: usize) -> usize {
    let cycle = 2 * count;
    let pos = step % cycle;
    if pos < count {
        pos
    } else {
        cycle - 1 - pos
    }
}

fn can_use_zero_copy(model: &CompiledModel) -> bool {
    if model.has_non_separable_goals || model.unit_target_demand.is_some() {
        return false;
    }
    if model.has_splittable_units {
        return false;
    }
    if model.goals.iter().any(|g| {
        matches!(
            g.kind,
            CompiledGoalKind::ConsistentHash { .. }
                | CompiledGoalKind::QuotaOverage
                | CompiledGoalKind::PeakQuotaUtilization
                | CompiledGoalKind::MovedResource { .. }
        )
    }) {
        return false;
    }
    for c in &model.constraints {
        match c {
            CompiledConstraint::Capacity { scope_key, .. } if scope_key.is_some() => return false,
            CompiledConstraint::Capacity {
                transient: true, ..
            } => return false,
            CompiledConstraint::Quota { soft: true, .. } => return false,
            CompiledConstraint::Spread { .. }
            | CompiledConstraint::Colocate { .. }
            | CompiledConstraint::Depend { .. }
            | CompiledConstraint::MaxDistinctGroups { .. }
            | CompiledConstraint::MaxChurn { .. } => return false,
            _ => {}
        }
    }
    true
}

fn has_cross_shard_constraints(model: &CompiledModel, k: usize) -> bool {
    for g in &model.goals {
        match g.kind {
            // Sharding destroys global Rendezvous (HRW) preference ordering across all M targets.
            CompiledGoalKind::ConsistentHash { .. } => return true,
            // Global peak quota utilization couples quota ratios across shards.
            CompiledGoalKind::PeakQuotaUtilization if model.num_quotas > 0 => return true,
            _ => {}
        }
    }
    for c in &model.constraints {
        match c {
            CompiledConstraint::Capacity { scope_key, .. } if scope_key.is_some() => return true,
            // Moving or routing an initially-assigned unit out of its initial shard would erase
            // its `target_transient_base` contribution on the original target.
            CompiledConstraint::Capacity {
                transient: true, ..
            } if model.initial_assignment.iter().any(Option::is_some) => return true,
            CompiledConstraint::Spread { .. }
            | CompiledConstraint::Colocate { .. }
            | CompiledConstraint::Depend { .. } => return true,
            CompiledConstraint::MaxDistinctGroups { loc_name, .. } if loc_name != "target" => {
                return true;
            }
            CompiledConstraint::MaxChurn {
                max_total_moves,
                max_moves_per_target: _,
                max_moved_resource,
            } => {
                // Evacuating drained targets across shards breaks per-target outgoing churn counts
                // and would undercount or over-constrain global move budgets.
                if model.has_drained_targets {
                    return true;
                }
                // Under Rebalance + MaxChurn, any initially ineligible movable unit or overloaded
                // target may require cross-shard moves or more than `1/k` of the global churn cap.
                if model.mode == SolveMode::Rebalance {
                    let has_ineligible_initial = (0..model.num_units()).any(|u| {
                        is_unit_movable(model, u)
                            && model.initial_assignment[u]
                                .is_some_and(|init_t| !model.is_statically_eligible(u, init_t))
                    });
                    if has_ineligible_initial {
                        return true;
                    }
                    let nr = model.num_resources();
                    let has_overloaded_initial = model.non_quota_constraints.iter().any(|&ci| {
                        if let CompiledConstraint::Capacity {
                            resource_idx,
                            scope_key: None,
                            target_limits,
                            ..
                        } = &model.constraints[ci]
                        {
                            target_limits.iter().enumerate().any(|(t, &lim)| {
                                model.target_transient_base[t * nr + *resource_idx] > lim + EPSILON
                            })
                        } else {
                            false
                        }
                    });
                    if has_overloaded_initial {
                        return true;
                    }
                }
                if let Some(m) = max_total_moves
                    && *m < k
                {
                    return true;
                }
                if let Some((ri, _, max_abs)) = max_moved_resource {
                    let max_movable_dem = (0..model.num_units())
                        .filter_map(|u| {
                            if is_unit_movable(model, u) {
                                model.initial_assignment[u]
                                    .map(|init_t| model.demand_on(u, init_t, *ri))
                            } else {
                                None
                            }
                        })
                        .fold(0.0_f64, f64::max);
                    if max_movable_dem > 0.0
                        && (*max_abs / (k as f64)) + (EPSILON / (k as f64)) < max_movable_dem
                    {
                        return true;
                    }
                }
            }
            _ => {}
        }
    }
    false
}

/// Counts how many distinct shards contain at least one target matching `target_mask`.
fn count_spanned_shards(target_mask: &[bool], target_to_shard: &[usize], k: usize) -> usize {
    let mut seen = vec![false; k];
    let mut count = 0usize;
    for (gt, &matched) in target_mask.iter().enumerate() {
        if matched {
            let s = target_to_shard[gt];
            if !seen[s] {
                seen[s] = true;
                count += 1;
                if count == k {
                    break;
                }
            }
        }
    }
    count
}

/// Returns `true` when `QuotaOverage` is active and any `soft: true` quota spans targets across
/// `>= 2` shards (splitting a soft quota's hinge overage across shards distorts the global sum).
fn has_cross_shard_soft_quotas(model: &CompiledModel, target_to_shard: &[usize], k: usize) -> bool {
    let has_quota_overage = model
        .goals
        .iter()
        .any(|g| matches!(g.kind, CompiledGoalKind::QuotaOverage));
    if !has_quota_overage || model.num_quotas == 0 {
        return false;
    }
    for c in &model.constraints {
        if let CompiledConstraint::Quota {
            target_mask,
            soft: true,
            ..
        } = c
            && count_spanned_shards(target_mask, target_to_shard, k) >= 2
        {
            return true;
        }
    }
    false
}

/// Computes exact pre-assigned-aware per-shard limits for all hard (`!soft`) quotas.
///
/// For each hard quota `qi` with global `limit`:
/// - Sums `shard_pre_used[s][qi]` and `global_pre_used[qi]` across all initially-assigned units
///   remaining in their initial shard (`unit_stayed_on_init[u]`).
/// - Returns `None` if `global_pre_used[qi] > limit + EPSILON` (or `limit` is NaN), signaling the
///   caller to delegate the full problem to [`LocalSearchEngine`] for global feasibility repair.
/// - Otherwise distributes the remaining global slack `(limit - global_pre_used[qi]).max(0.0)`
///   equally across shards that can add new usage (`active_count`), giving
///   `shard_limit[s] = shard_pre_used[s] + slack / active_count`.
///   Because `sum_s shard_limit[s] == global_pre_used + slack == limit`, merging all `k` shards
///   is mathematically guaranteed to respect every global hard quota.
fn compute_shard_hard_quota_limits(
    model: &CompiledModel,
    k: usize,
    shard_targets: &[Vec<usize>],
    shard_units: &[Vec<usize>],
    target_to_shard: &[usize],
    unit_stayed_on_init: &[bool],
) -> Option<Vec<Vec<f64>>> {
    let nq = model.num_quotas;
    if model.hard_quota_constraints.is_empty() {
        return Some(vec![vec![f64::INFINITY; nq]; k]);
    }

    let mut shard_pre_used = vec![vec![0.0_f64; nq]; k];
    let mut global_pre_used = vec![0.0_f64; nq];

    for (u, &stayed) in unit_stayed_on_init.iter().enumerate() {
        if !stayed {
            continue;
        }
        let Some(gt) = model.initial_assignment[u] else {
            continue;
        };
        let s = target_to_shard[gt];
        model.for_each_matching_quota(u, gt, |qi, resource_idx, _limit, soft| {
            if !soft {
                let inc = match resource_idx {
                    Some(ri) => model.demand_on(u, gt, ri),
                    None => 1.0,
                };
                shard_pre_used[s][qi] += inc;
                global_pre_used[qi] += inc;
            }
        });
    }

    let mut shard_has_target = vec![vec![false; nq]; k];
    for (s, targets) in shard_targets.iter().enumerate() {
        for &gt in targets {
            if model.drained[gt] {
                continue;
            }
            for &ci in &model.quotas_by_target[gt] {
                if let CompiledConstraint::Quota {
                    quota_idx,
                    soft: false,
                    ..
                } = &model.constraints[ci]
                {
                    shard_has_target[s][*quota_idx] = true;
                }
            }
        }
    }

    let mut shard_has_movable_unit = vec![vec![!model.has_quotas_by_unit; nq]; k];
    if model.has_quotas_by_unit {
        for (s, units) in shard_units.iter().enumerate() {
            for &u in units {
                if !is_unit_movable(model, u) {
                    continue;
                }
                for &ci in &model.quotas_by_unit[u] {
                    if let CompiledConstraint::Quota {
                        quota_idx,
                        soft: false,
                        ..
                    } = &model.constraints[ci]
                    {
                        shard_has_movable_unit[s][*quota_idx] = true;
                    }
                }
            }
        }
    }

    let mut shard_limits = vec![vec![f64::INFINITY; nq]; k];
    for &ci in &model.hard_quota_constraints {
        if let CompiledConstraint::Quota {
            quota_idx, limit, ..
        } = &model.constraints[ci]
        {
            let qi = *quota_idx;
            if limit.is_nan() {
                return None;
            }
            if !limit.is_finite() {
                continue;
            }
            if global_pre_used[qi] > *limit + EPSILON {
                return None;
            }
            let slack = (*limit - global_pre_used[qi]).max(0.0);
            let active_count = (0..k)
                .filter(|&s| shard_has_target[s][qi] && shard_has_movable_unit[s][qi])
                .count();
            let per_active_slack = if active_count > 0 {
                slack / (active_count as f64)
            } else {
                0.0
            };
            for s in 0..k {
                shard_limits[s][qi] = if shard_has_target[s][qi] && shard_has_movable_unit[s][qi] {
                    shard_pre_used[s][qi] + per_active_slack
                } else {
                    shard_pre_used[s][qi]
                };
            }
        }
    }

    Some(shard_limits)
}

/// Borrowed read-only view of per-shard state for zero-allocation candidate evaluation.
struct ZeroCopyShardCtx<'a> {
    model: &'a CompiledModel,
    shard_targets: &'a [usize],
    local_limits: &'a [f64],
    local_used: &'a [f64],
    local_unit_count: &'a [usize],
    quota_used: &'a [f64],
    shard_quota_limits: &'a [f64],
    quota_eps: f64,
}

#[inline]
fn eval_candidate_zero_copy(
    ctx: &ZeroCopyShardCtx<'_>,
    u: usize,
    lt: usize,
    evals: &mut u64,
    cand_score: &mut [f64],
    best_score: &mut [f64],
    best_lt: &mut Option<usize>,
) {
    let model = ctx.model;
    let nr = model.num_resources();
    let gt = ctx.shard_targets[lt];
    *evals += 1;

    // Fast O(D) capacity check.
    for r in 0..nr {
        let dem = model.unit_demand[u * nr + r];
        if dem > 0.0 && ctx.local_used[lt * nr + r] + dem > ctx.local_limits[lt * nr + r] + EPSILON
        {
            return;
        }
    }

    // Fast O(min(|Q_u|, |Q_t|)) hard-quota check against exact per-shard caps.
    if model.num_quotas > 0 {
        let q_ok = model.for_each_matching_quota_while(u, gt, |qi, resource_idx, _limit, soft| {
            if soft {
                return true;
            }
            let inc = match resource_idx {
                Some(ri) => model.unit_demand[u * nr + ri],
                None => 1.0,
            };
            inc <= 0.0 || ctx.quota_used[qi] + inc <= ctx.shard_quota_limits[qi] + ctx.quota_eps
        });
        if !q_ok {
            return;
        }
    }

    // O(D + |G|) separable delta scoring.
    cand_score.fill(0.0);
    for g in &model.goals {
        let delta = match &g.kind {
            CompiledGoalKind::LastResort { target_penalties } => target_penalties[gt],
            CompiledGoalKind::ReserveSpecialized {
                unit_exempt,
                target_has_cap,
                penalty,
                ..
            } => {
                if target_has_cap[gt] && !unit_exempt[u] {
                    *penalty
                } else {
                    0.0
                }
            }
            CompiledGoalKind::Affinity => -model.affinity_for(u, gt),
            CompiledGoalKind::Balance {
                resource_idx,
                formula: BalanceFormula::Squares | BalanceFormula::Concentrate,
            } => {
                let slot = gt * nr + *resource_idx;
                let inv_sq = model.target_cap_inv_sq[slot];
                let sq = if inv_sq > 0.0 {
                    let d = model.unit_demand[u * nr + *resource_idx];
                    let cur = ctx.local_used[lt * nr + *resource_idx];
                    d * (d + 2.0 * cur) * inv_sq
                } else {
                    let cap = model.target_capacity[slot];
                    if cap > 0.0 {
                        let d = model.unit_demand[u * nr + *resource_idx];
                        let cur = ctx.local_used[lt * nr + *resource_idx];
                        let u_before = cur / cap;
                        let u_after = (cur + d) / cap;
                        u_after * u_after - u_before * u_before
                    } else {
                        0.0
                    }
                };
                if matches!(
                    g.kind,
                    CompiledGoalKind::Balance {
                        formula: BalanceFormula::Concentrate,
                        ..
                    }
                ) {
                    -sq
                } else {
                    sq
                }
            }
            CompiledGoalKind::SoftCapacity { resource_idx } => {
                let soft = model.target_soft_capacity[gt * nr + *resource_idx];
                let d = model.unit_demand[u * nr + *resource_idx];
                let cur = ctx.local_used[lt * nr + *resource_idx];
                (cur + d - soft).max(0.0) - (cur - soft).max(0.0)
            }
            CompiledGoalKind::ResourceRatio {
                resource_a,
                resource_b,
                target_ratio,
            } => {
                let cap_a = model.target_capacity[gt * nr + *resource_a];
                let cap_b = model.target_capacity[gt * nr + *resource_b];
                let used_a = ctx.local_used[lt * nr + *resource_a];
                let used_b = ctx.local_used[lt * nr + *resource_b];
                let d_a = model.unit_demand[u * nr + *resource_a];
                let d_b = model.unit_demand[u * nr + *resource_b];
                let before = (*target_ratio * (cap_a - used_a) - (cap_b - used_b)).max(0.0);
                let after = (*target_ratio * (cap_a - (used_a + d_a)) - (cap_b - (used_b + d_b)))
                    .max(0.0);
                after - before
            }
            CompiledGoalKind::Pack => {
                if ctx.local_unit_count[lt] == 0 {
                    1.0
                } else {
                    0.0
                }
            }
            CompiledGoalKind::FixedCost => {
                if ctx.local_unit_count[lt] == 0 {
                    model.target_fixed_cost[gt]
                } else {
                    0.0
                }
            }
            CompiledGoalKind::MinimizeMovement => {
                if model.initial_assignment[u].is_some_and(|init_t| init_t != gt) {
                    1.0 + model.stickiness[u]
                } else {
                    0.0
                }
            }
            CompiledGoalKind::DampingMoveCost { base_penalty } => {
                if model.initial_assignment[u].is_some_and(|init_t| init_t != gt) {
                    *base_penalty + model.stickiness[u]
                } else {
                    0.0
                }
            }
            CompiledGoalKind::ConsistentHash { .. }
            | CompiledGoalKind::Balance { .. }
            | CompiledGoalKind::QuotaOverage
            | CompiledGoalKind::PeakQuotaUtilization
            | CompiledGoalKind::MovedResource { .. } => 0.0,
        };
        cand_score[g.tier_idx] += delta * g.weight;
    }

    let is_better = match *best_lt {
        None => true,
        Some(blt) => match cmp_dense_lex(cand_score, best_score) {
            Ordering::Less => true,
            Ordering::Greater => false,
            Ordering::Equal => ctx.shard_targets[lt] < ctx.shard_targets[blt],
        },
    };
    if is_better {
        *best_lt = Some(lt);
        best_score.copy_from_slice(cand_score);
    }
}

/// Zero-copy parallel shard solver reading `&CompiledModel` directly with L1-sized per-shard state.
#[allow(clippy::too_many_arguments)]
fn solve_shard_zero_copy(
    model: &CompiledModel,
    shard_units: &[usize],
    shard_targets: &[usize],
    global_to_local_t: &[usize],
    target_to_shard: &[usize],
    shard_idx: usize,
    shard_elig_groups: &[Vec<usize>],
    shard_quota_limits: &[f64],
    k_shards: usize,
    seed: u64,
    max_evals: Option<u64>,
    deadline: Option<Instant>,
) -> (Vec<(usize, usize)>, u64) {
    let nr = model.num_resources();
    let nt = model.num_tiers();
    let local_m = shard_targets.len();

    // Compact per-shard target limits for direct capacity checks.
    let mut local_limits = vec![f64::INFINITY; local_m * nr];
    for &ci in &model.non_quota_constraints {
        if let CompiledConstraint::Capacity {
            resource_idx,
            scope_key: None,
            target_limits,
            ..
        } = &model.constraints[ci]
        {
            for (lt, &gt) in shard_targets.iter().enumerate() {
                let slot = lt * nr + *resource_idx;
                local_limits[slot] = local_limits[slot].min(target_limits[gt]);
            }
        }
    }

    let mut quota_used = vec![0.0_f64; model.num_quotas];
    // Per-shard epsilon so summing k shards never exceeds global `limit + EPSILON`.
    let quota_eps = EPSILON / (k_shards as f64);

    let mut local_used = vec![0.0_f64; local_m * nr];
    let mut local_unit_count = vec![0usize; local_m];
    let mut placed: Vec<(usize, usize)> = Vec::with_capacity(shard_units.len());

    // Pre-place fixed/kept units in this shard (PlacePending / pinned / cooldown).
    let mut to_place: Vec<usize> = Vec::with_capacity(shard_units.len());
    for &u in shard_units {
        if is_unit_movable(model, u) {
            to_place.push(u);
        } else if let Some(gt) = model.initial_assignment[u]
            && target_to_shard[gt] == shard_idx
        {
            let lt = global_to_local_t[gt];
            if lt < local_m {
                for r in 0..nr {
                    local_used[lt * nr + r] += model.unit_demand[u * nr + r];
                }
                local_unit_count[lt] += 1;
                if model.num_quotas > 0 {
                    model.for_each_matching_quota(u, gt, |qi, resource_idx, _limit, soft| {
                        if !soft {
                            quota_used[qi] += match resource_idx {
                                Some(ri) => model.unit_demand[u * nr + ri],
                                None => 1.0,
                            };
                        }
                    });
                }
                placed.push((u, gt));
            }
        }
    }

    // Order movable units: higher priority -> fewer eligible targets -> larger total demand.
    to_place.sort_by(|&a, &b| {
        model.unit_priority[b]
            .cmp(&model.unit_priority[a])
            .then_with(|| {
                shard_elig_groups[model.unit_elig_group[a]]
                    .len()
                    .cmp(&shard_elig_groups[model.unit_elig_group[b]].len())
            })
            .then_with(|| model.sort_demand(b).total_cmp(&model.sort_demand(a)))
            .then_with(|| a.cmp(&b))
    });

    let mut evals: u64 = 0;
    let eval_cap = max_evals.unwrap_or(u64::MAX);
    let mut budget_hit = eval_cap == 0 || deadline.is_some_and(|dl| Instant::now() >= dl);
    let check_budget = |cur_evals: u64| -> bool {
        if cur_evals >= eval_cap {
            return true;
        }
        if (cur_evals & 1023) == 0
            && let Some(dl) = deadline
            && Instant::now() >= dl
        {
            return true;
        }
        false
    };

    let sample_cap = 128usize;
    let mut cand_score = vec![0.0_f64; nt];
    let mut best_score = vec![0.0_f64; nt];
    let mut priority_cands: Vec<usize> = Vec::with_capacity(16);
    let mut prio_stamp: Vec<u32> = if local_m > sample_cap {
        vec![0u32; local_m]
    } else {
        Vec::new()
    };
    let mut prio_gen: u32 = 0;
    let mut rng_state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_rand = || -> usize {
        rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as usize
    };

    for &u in &to_place {
        if budget_hit {
            break;
        }
        let elig = &shard_elig_groups[model.unit_elig_group[u]];
        if elig.is_empty() {
            continue;
        }
        let mut best_lt: Option<usize> = None;

        // When sampling (elig.len() > sample_cap), always inspect the unit's initial target
        // and any strictly positive affinity targets in this shard first so stickiness & positive
        // affinity preferences are never missed by random sampling, while negative disaffinity
        // targets cannot poison `best_lt` before the deterministic fallback scan.
        priority_cands.clear();
        if elig.len() > sample_cap {
            prio_gen = prio_gen.wrapping_add(1);
            if prio_gen == 0 {
                prio_stamp.fill(0);
                prio_gen = 1;
            }
            if let Some(init_gt) = model.initial_assignment[u]
                && target_to_shard[init_gt] == shard_idx
                && model.is_statically_eligible(u, init_gt)
            {
                let lt = global_to_local_t[init_gt];
                if lt < local_m && prio_stamp[lt] != prio_gen {
                    prio_stamp[lt] = prio_gen;
                    priority_cands.push(lt);
                }
            }
            if let Some(aff) = model.unit_affinity_sparse.get(u) {
                for &(aff_gt, score) in aff {
                    if score > 0.0
                        && target_to_shard[aff_gt] == shard_idx
                        && model.is_statically_eligible(u, aff_gt)
                    {
                        let lt = global_to_local_t[aff_gt];
                        if lt < local_m && prio_stamp[lt] != prio_gen {
                            prio_stamp[lt] = prio_gen;
                            priority_cands.push(lt);
                        }
                    }
                }
            }
        }

        let check_k = elig.len().min(sample_cap);
        let total_checks = priority_cands.len() + check_k;
        {
            let ctx = ZeroCopyShardCtx {
                model,
                shard_targets,
                local_limits: &local_limits,
                local_used: &local_used,
                local_unit_count: &local_unit_count,
                quota_used: &quota_used,
                shard_quota_limits,
                quota_eps,
            };

            for idx in 0..total_checks {
                if check_budget(evals) {
                    budget_hit = true;
                    break;
                }
                let lt = if idx < priority_cands.len() {
                    priority_cands[idx]
                } else {
                    let s_idx = idx - priority_cands.len();
                    if elig.len() <= sample_cap {
                        elig[s_idx]
                    } else {
                        elig[next_rand() % elig.len()]
                    }
                };
                eval_candidate_zero_copy(
                    &ctx,
                    u,
                    lt,
                    &mut evals,
                    &mut cand_score,
                    &mut best_score,
                    &mut best_lt,
                );
            }

            // Deterministic linear fallback scan when random probing found no feasible target so
            // heavily loaded fleets never silently drop placeable units.
            if !budget_hit && elig.len() > sample_cap && best_lt.is_none() {
                for &lt in elig {
                    if check_budget(evals) {
                        budget_hit = true;
                        break;
                    }
                    eval_candidate_zero_copy(
                        &ctx,
                        u,
                        lt,
                        &mut evals,
                        &mut cand_score,
                        &mut best_score,
                        &mut best_lt,
                    );
                }
            }
        }

        if let Some(lt) = best_lt {
            let gt = shard_targets[lt];
            for r in 0..nr {
                local_used[lt * nr + r] += model.unit_demand[u * nr + r];
            }
            local_unit_count[lt] += 1;
            if model.num_quotas > 0 {
                model.for_each_matching_quota(u, gt, |qi, resource_idx, _limit, soft| {
                    if !soft {
                        quota_used[qi] += match resource_idx {
                            Some(ri) => model.unit_demand[u * nr + ri],
                            None => 1.0,
                        };
                    }
                });
            }
            placed.push((u, gt));
        }
    }

    (placed, evals)
}

impl Solver for PopEngine {
    fn name(&self) -> &'static str {
        "pop"
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        let start = Instant::now();
        let k = self.shards;
        let min_items = k.saturating_mul(4);
        if k <= 1
            || model.num_targets() < min_items
            || model.num_units() < min_items
            || has_cross_shard_constraints(model, k)
        {
            return LocalSearchEngine.solve_compiled(model, budget);
        }

        let problem = &model.problem;
        let nr = model.num_resources();
        let primary_r: Option<usize> = model
            .non_quota_constraints
            .iter()
            .find_map(|&ci| match &model.constraints[ci] {
                CompiledConstraint::Capacity { resource_idx, .. } => Some(*resource_idx),
                _ => None,
            })
            .or((nr > 0).then_some(0));

        // 1. Stratify targets by capability signature `(drained, tier, labels)`, sort each stratum
        // by primary resource capacity descending, and assign shards in snake order
        // (`0..k-1, k-1..0`) so heterogeneous-capacity targets balance evenly across all shards.
        let mut target_groups: BTreeMap<(bool, TargetTier, String), Vec<usize>> = BTreeMap::new();
        for (t_idx, t_name) in model.target_names.iter().enumerate() {
            let t_spec = &problem.targets[t_name];
            let label_sig = if t_spec.labels.is_empty() {
                String::new()
            } else {
                format!("{:?}", t_spec.labels)
            };
            target_groups
                .entry((model.drained[t_idx], t_spec.tier, label_sig))
                .or_default()
                .push(t_idx);
        }
        if let Some(pr) = primary_r {
            for group in target_groups.values_mut() {
                group.sort_by(|&a, &b| {
                    let ord = model.capacity(b, pr).total_cmp(&model.capacity(a, pr));
                    if ord != Ordering::Equal {
                        return ord;
                    }
                    for r in 0..nr {
                        if r == pr {
                            continue;
                        }
                        let o = model.capacity(b, r).total_cmp(&model.capacity(a, r));
                        if o != Ordering::Equal {
                            return o;
                        }
                    }
                    a.cmp(&b)
                });
            }
        }

        let mut shard_targets: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut target_to_shard = vec![0usize; model.num_targets()];
        let mut global_to_local_t = vec![usize::MAX; model.num_targets()];
        let mut rr = 0usize;
        for group in target_groups.values() {
            for &t_idx in group {
                let s = snake_shard(rr, k);
                let lt = shard_targets[s].len();
                shard_targets[s].push(t_idx);
                target_to_shard[t_idx] = s;
                global_to_local_t[t_idx] = lt;
                rr += 1;
            }
        }

        // Delegate if QuotaOverage is active on any soft quota whose targets span >= 2 shards.
        if has_cross_shard_soft_quotas(model, &target_to_shard, k) {
            return LocalSearchEngine.solve_compiled(model, budget);
        }

        // Precompute which shards hold at least one eligible target for each eligibility group so
        // rare capabilities (< k matching targets) never route units into incapable shards.
        let mut elig_group_shards: Vec<Vec<usize>> = Vec::with_capacity(model.elig_groups.len());
        let mut seen_shard = vec![false; k];
        for eg in &model.elig_groups {
            seen_shard.fill(false);
            let mut matching = Vec::new();
            for &gt in eg {
                let s = target_to_shard[gt];
                if !seen_shard[s] {
                    seen_shard[s] = true;
                    matching.push(s);
                    if matching.len() == k {
                        break;
                    }
                }
            }
            matching.sort_unstable();
            elig_group_shards.push(matching);
        }

        // 2. Partition units across shards:
        // - Already-assigned units on healthy targets (or pinned units) stay in the shard owning
        //   their assigned target.
        // - Unassigned units and unpinned evacuees on drained targets are stratified by
        //   `(priority, elig_group)` and distributed strictly across `elig_group_shards[eg]`.
        let mut shard_units: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut unit_stayed_on_init = vec![false; model.num_units()];
        let mut unassigned_groups: BTreeMap<(i32, usize), Vec<usize>> = BTreeMap::new();
        let no_churn = model.churn_constraints.is_empty();
        for u_idx in 0..model.num_units() {
            if let Some(t_idx) = model.initial_assignment[u_idx] {
                let eg = model.unit_elig_group[u_idx];
                let init_shard = target_to_shard[t_idx];
                let must_evacuate = !model.pinned[u_idx] && model.drained[t_idx];
                let stranded_in_incapable_shard = no_churn
                    && is_unit_movable(model, u_idx)
                    && !elig_group_shards[eg].is_empty()
                    && !elig_group_shards[eg].contains(&init_shard);
                if must_evacuate || stranded_in_incapable_shard {
                    unassigned_groups
                        .entry((model.unit_priority[u_idx], eg))
                        .or_default()
                        .push(u_idx);
                } else {
                    shard_units[init_shard].push(u_idx);
                    unit_stayed_on_init[u_idx] = true;
                }
            } else {
                unassigned_groups
                    .entry((model.unit_priority[u_idx], model.unit_elig_group[u_idx]))
                    .or_default()
                    .push(u_idx);
            }
        }
        let mut urr = 0usize;
        for ((_prio, eg_idx), mut group) in unassigned_groups {
            let matching = &elig_group_shards[eg_idx];
            if matching.is_empty() {
                shard_units[0].extend_from_slice(&group);
                continue;
            }
            group.sort_by(|&a, &b| {
                model
                    .sort_demand(b)
                    .total_cmp(&model.sort_demand(a))
                    .then_with(|| a.cmp(&b))
            });
            let m = matching.len();
            for u_idx in group {
                let s = matching[snake_shard(urr, m)];
                shard_units[s].push(u_idx);
                urr += 1;
            }
        }

        // 3. Compute exact pre-assigned-aware hard quota caps per shard. If pre-assigned usage
        // already exceeds any hard quota globally, delegate to LocalSearchEngine for global repair.
        let Some(shard_quota_limits) = compute_shard_hard_quota_limits(
            model,
            k,
            &shard_targets,
            &shard_units,
            &target_to_shard,
            &unit_stayed_on_init,
        ) else {
            return LocalSearchEngine.solve_compiled(model, budget);
        };

        // Fast path: zero-copy `&CompiledModel` parallel sharding (no Problem clone / recompile).
        if can_use_zero_copy(model) {
            let shard_elig: Vec<Vec<Vec<usize>>> = (0..k)
                .map(|s| {
                    model
                        .elig_groups
                        .iter()
                        .map(|eg| {
                            eg.iter()
                                .copied()
                                .filter(|&gt| target_to_shard[gt] == s)
                                .map(|gt| global_to_local_t[gt])
                                .collect()
                        })
                        .collect()
                })
                .collect();

            let deadline = budget.max_duration.and_then(|d| start.checked_add(d));
            let shard_outputs: Vec<(Vec<(usize, usize)>, u64)> = (0..k)
                .into_par_iter()
                .map(|s| {
                    solve_shard_zero_copy(
                        model,
                        &shard_units[s],
                        &shard_targets[s],
                        &global_to_local_t,
                        &target_to_shard,
                        s,
                        &shard_elig[s],
                        &shard_quota_limits[s],
                        k,
                        budget.seed.wrapping_add(s as u64),
                        shard_max_evals(budget.max_evaluations, k, s),
                        deadline,
                    )
                })
                .collect();

            let mut merged = BTreeMap::new();
            let mut total_evals: u64 = 0;
            for (pairs, evals) in shard_outputs {
                total_evals += evals;
                for (u, gt) in pairs {
                    merged.insert(model.unit_names[u].clone(), model.target_names[gt].clone());
                }
            }

            let stats = SolveStats {
                engine: self.name().to_string(),
                elapsed_micros: start.elapsed().as_micros(),
                evaluations: total_evals,
            };

            return Ok(verify_and_build_solution(
                model,
                merged,
                false,
                Explanation::default(),
                stats,
            ));
        }

        // Precompute shard span counts for any soft quotas in the fallback path.
        let mut quota_spanned_shards = vec![0usize; model.num_quotas];
        for c in &model.constraints {
            if let CompiledConstraint::Quota {
                quota_idx,
                target_mask,
                soft: true,
                ..
            } = c
            {
                quota_spanned_shards[*quota_idx] =
                    count_spanned_shards(target_mask, &target_to_shard, k);
            }
        }

        // Shrink per-shard hard Quota and MaxChurn::max_moved_resource caps by
        // `EPSILON * (k - 1) / k` so each shard accepts exact `cap` demands (up to
        // `cap + EPSILON / k`) while the merged global sum stays `<= global_limit + EPSILON`.
        let eps_shrink = EPSILON * ((k - 1) as f64 / (k as f64));
        let deadline = budget.max_duration.and_then(|d| start.checked_add(d));

        type ShardOutput = (
            BTreeMap<String, String>,
            BTreeMap<String, Vec<crate::verifier::SplitPart>>,
            u64,
        );
        // Per-shard sub-problem compilation fallback for shardable problems outside the zero-copy
        // fast path (e.g., Balance::Linear/Max, target_demand, splittable units, MovedResource,
        // per-target MaxDistinctGroups, or shardable MaxChurn).
        // Cross-shard constraints (Spread/Colocate/Depend/scoped Capacity/transient Capacity with
        // initial assignments/ConsistentHash/etc.) are already routed directly to unsharded
        // LocalSearchEngine above.
        let shard_results: Result<Vec<ShardOutput>, SolveError> = (0..k)
            .into_par_iter()
            .map(|s| {
                let expired_kept = || -> ShardOutput {
                    let mut kept = BTreeMap::new();
                    for &u_idx in &shard_units[s] {
                        if !is_unit_movable(model, u_idx)
                            && let Some(init_t) = model.initial_assignment[u_idx]
                            && target_to_shard[init_t] == s
                        {
                            kept.insert(
                                model.unit_names[u_idx].clone(),
                                model.target_names[init_t].clone(),
                            );
                        }
                    }
                    (kept, BTreeMap::new(), 0)
                };
                if deadline.is_some_and(|dl| Instant::now() >= dl) {
                    return Ok(expired_kept());
                }

                let mut sub_targets = BTreeMap::new();
                let mut sub_target_names: HashMap<&str, ()> =
                    HashMap::with_capacity(shard_targets[s].len());
                for &t_idx in &shard_targets[s] {
                    let name = &model.target_names[t_idx];
                    sub_targets.insert(name.clone(), problem.targets[name].clone());
                    sub_target_names.insert(name.as_str(), ());
                }

                let mut sub_units = BTreeMap::new();
                for &u_idx in &shard_units[s] {
                    let name = &model.unit_names[u_idx];
                    let mut u_spec = problem.units[name].clone();
                    // Clear `assigned` for all unpinned evacuees from drained targets (even when
                    // `init_t` lives in this shard, so `Rebalance` cannot enter
                    // `LocalSearchEngine`'s `all_initially_assigned` branch and violate
                    // `shard_quota_limits[s]` or healthy target capacity) as well as stranded
                    // movable units routed across shards.
                    if let Some(init_t) = model.initial_assignment[u_idx]
                        && ((!model.pinned[u_idx] && model.drained[init_t])
                            || target_to_shard[init_t] != s)
                    {
                        u_spec.assigned = None;
                    }
                    sub_units.insert(name.clone(), u_spec);
                }

                let mut sub_constraints = Vec::with_capacity(problem.constraints.len());
                let mut quota_cursor = 0usize;
                for c in &problem.constraints {
                    match c {
                        ConstraintSpec::Drain { targets } => {
                            let local: Vec<String> = targets
                                .iter()
                                .filter(|t| sub_target_names.contains_key(t.as_str()))
                                .cloned()
                                .collect();
                            if !local.is_empty() {
                                sub_constraints.push(ConstraintSpec::Drain { targets: local });
                            }
                        }
                        ConstraintSpec::MaxChurn {
                            max_total_moves,
                            max_moves_per_target,
                            max_moved_resource,
                        } => {
                            sub_constraints.push(ConstraintSpec::MaxChurn {
                                max_total_moves: max_total_moves
                                    .map(|m| (m / k) + usize::from(s < (m % k))),
                                max_moves_per_target: *max_moves_per_target,
                                max_moved_resource: max_moved_resource.as_ref().map(|lim| {
                                    let cap = lim.max_absolute / (k as f64);
                                    let sub_cap = if cap > 0.0 {
                                        (cap - eps_shrink).max(0.0)
                                    } else {
                                        0.0
                                    };
                                    crate::model::ResourceChurnLimit {
                                        resource: lim.resource.clone(),
                                        max_absolute: sub_cap,
                                    }
                                }),
                            });
                        }
                        ConstraintSpec::Quota {
                            where_unit,
                            where_target,
                            resource,
                            max_absolute,
                            max_share,
                            soft,
                        } => {
                            let qi = quota_cursor;
                            quota_cursor += 1;
                            if !*soft {
                                let cap = shard_quota_limits[s][qi];
                                if cap.is_finite() {
                                    // Convert both `max_absolute` and `max_share` into an exact
                                    // pre-assigned-aware per-shard `max_absolute` cap shrunk by
                                    // `eps_shrink` so merging all k shards stays `<= limit + EPSILON`.
                                    let sub_cap = if cap > 0.0 {
                                        (cap - eps_shrink).max(0.0)
                                    } else {
                                        0.0
                                    };
                                    sub_constraints.push(ConstraintSpec::Quota {
                                        where_unit: where_unit.clone(),
                                        where_target: where_target.clone(),
                                        resource: resource.clone(),
                                        max_absolute: Some(sub_cap),
                                        max_share: None,
                                        soft: false,
                                    });
                                } else {
                                    sub_constraints.push(ConstraintSpec::Quota {
                                        where_unit: where_unit.clone(),
                                        where_target: where_target.clone(),
                                        resource: resource.clone(),
                                        max_absolute: *max_absolute,
                                        max_share: *max_share,
                                        soft: false,
                                    });
                                }
                            } else {
                                let spanned = quota_spanned_shards[qi];
                                let scaled_abs = if spanned <= 1 {
                                    *max_absolute
                                } else {
                                    max_absolute.map(|a| a / (spanned as f64))
                                };
                                sub_constraints.push(ConstraintSpec::Quota {
                                    where_unit: where_unit.clone(),
                                    where_target: where_target.clone(),
                                    resource: resource.clone(),
                                    max_absolute: scaled_abs,
                                    max_share: *max_share,
                                    soft: true,
                                });
                            }
                        }
                        other => sub_constraints.push(other.clone()),
                    }
                }

                // Disable per-shard hysteresis deadband so shards do not prematurely reject
                // partial improvements that sum globally above `min_improvement`; the outer
                // `verify_and_build_solution_with_splits` applies the global deadband once.
                let sub_damping = problem.damping.as_ref().map(|d| {
                    let mut cloned = d.clone();
                    cloned.min_improvement = 0.0;
                    cloned
                });

                let sub_problem = Problem {
                    version: problem.version,
                    mode: problem.mode,
                    targets: sub_targets,
                    units: sub_units,
                    constraints: sub_constraints,
                    goals: problem.goals.clone(),
                    damping: sub_damping,
                };

                let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
                if rem == Some(Duration::ZERO) {
                    return Ok(expired_kept());
                }

                let mut sub_budget = budget.clone();
                sub_budget.collect_explanations = Some(false);
                sub_budget.seed = budget.seed.wrapping_add(s as u64);
                sub_budget.max_evaluations = shard_max_evals(budget.max_evaluations, k, s);
                sub_budget.max_duration = rem;

                let sol = LocalSearchEngine.solve(&sub_problem, sub_budget)?;
                Ok((sol.assignments, sol.split_assignments, sol.stats.evaluations))
            })
            .collect();

        let shard_results = shard_results?;
        let mut merged = BTreeMap::new();
        let mut merged_splits = BTreeMap::new();
        let mut total_evals: u64 = 0;
        for (part, splits, evals) in shard_results {
            total_evals += evals;
            merged.extend(part);
            merged_splits.extend(splits);
        }

        let stats = SolveStats {
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations: total_evals,
        };

        Ok(verify_and_build_solution_with_splits(
            model,
            merged,
            merged_splits,
            false,
            Explanation::default(),
            stats,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        DampingSpec, GoalKind, GoalSpec, LabelExpr, ResourceChurnLimit, TargetSpec, UnitSpec,
    };
    use crate::verifier::SolveStatus;

    fn make_target(cpu: f64) -> TargetSpec {
        let mut t = TargetSpec::default();
        t.capacity.insert("cpu".to_string(), cpu);
        t
    }

    fn make_unit(cpu: f64) -> UnitSpec {
        let mut u = UnitSpec::default();
        u.demand.insert("cpu".to_string(), cpu);
        u
    }

    #[test]
    fn hard_quota_skewed_preassigned_zero_copy_respects_global_cap() {
        let mut targets = BTreeMap::new();
        for i in 0..32 {
            targets.insert(format!("t{i:02}"), make_target(200.0));
        }

        let mut units = BTreeMap::new();
        // 60 pre-assigned units all on t00 (all live in one shard).
        for i in 0..60 {
            let mut u = make_unit(1.0);
            u.assigned = Some("t00".to_string());
            units.insert(format!("fixed_{i:02}"), u);
        }
        // 60 unassigned units (would overflow quota 100 if shards naively got 100/4 = 25 each).
        for i in 0..60 {
            units.insert(format!("new_{i:02}"), make_unit(1.0));
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Quota {
                    where_unit: vec![],
                    where_target: vec![],
                    resource: "cpu".to_string(),
                    max_absolute: Some(100.0),
                    max_share: None,
                    soft: false,
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let model = CompiledModel::compile(problem).unwrap();
        assert!(can_use_zero_copy(&model));
        let sol = PopEngine::with_shards(4)
            .solve_compiled(&model, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.assignments.len(), 100);
        assert_eq!(sol.unassigned.len(), 20);
    }

    #[test]
    fn hard_quota_preassigned_over_limit_delegates_for_global_repair() {
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            let mut t = make_target(100.0);
            t.labels.insert("zone".to_string(), "a".into());
            targets.insert(format!("ta_{i:02}"), t);
        }
        for i in 0..16 {
            let mut t = make_target(100.0);
            t.labels.insert("zone".to_string(), "b".into());
            targets.insert(format!("tb_{i:02}"), t);
        }

        let mut units = BTreeMap::new();
        for i in 0..20 {
            let mut u = make_unit(1.0);
            u.assigned = Some("ta_00".to_string());
            units.insert(format!("u_{i:02}"), u);
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Quota {
                    where_unit: vec![],
                    where_target: vec![LabelExpr::eq("zone", "a")],
                    resource: "cpu".to_string(),
                    max_absolute: Some(10.0),
                    max_share: None,
                    soft: false,
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let sol = PopEngine::with_shards(4)
            .solve(&problem, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert_eq!(sol.assignments.len(), 20);
    }

    #[test]
    fn hard_quota_max_share_fallback_path_respects_global_cap() {
        let mut targets = BTreeMap::new();
        for i in 0..32 {
            targets.insert(format!("t{i:02}"), make_target(10.0));
        }

        // t00 has 100 cpu, t01..t31 have 10 cpu each -> total 410 cpu, max_share 0.25 = 102.5 cpu.
        // Pre-assign 51 cpu on t00 (exceeds 1/4 of the global quota!) plus 5 cpu on t01..t05.
        targets
            .get_mut("t00")
            .unwrap()
            .capacity
            .insert("cpu".to_string(), 100.0);
        let mut units = BTreeMap::new();
        for i in 0..6 {
            let mut u = make_unit(1.0);
            u.assigned = Some(format!("t{i:02}"));
            units.insert(format!("fixed_{i:02}"), u);
        }
        for i in 0..50 {
            let mut u = make_unit(1.0);
            u.assigned = Some("t00".to_string());
            units.insert(format!("heavy_fixed_{i:02}"), u);
        }
        for i in 0..60 {
            units.insert(format!("new_{i:02}"), make_unit(1.0));
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Quota {
                    where_unit: vec![],
                    where_target: vec![],
                    resource: "cpu".to_string(),
                    max_absolute: None,
                    max_share: Some(0.25),
                    soft: false,
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    // Non-separable goal forces the sub-problem fallback path.
                    formula: BalanceFormula::Max,
                },
            }],
            damping: None,
        };

        let model = CompiledModel::compile(problem).unwrap();
        assert!(!can_use_zero_copy(&model));
        let sol = PopEngine::with_shards(4)
            .solve_compiled(&model, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert!(sol.assignments.len() <= 102);
    }

    #[test]
    fn rare_capability_single_gpu_target_places_all_gpu_units() {
        let mut targets = BTreeMap::new();
        for i in 0..31 {
            let mut t = make_target(100.0);
            t.labels.insert("gpu".to_string(), false.into());
            targets.insert(format!("cpu_{i:02}"), t);
        }
        let mut gpu_t = make_target(100.0);
        gpu_t.labels.insert("gpu".to_string(), true.into());
        targets.insert("gpu_00".to_string(), gpu_t);

        let mut units = BTreeMap::new();
        for i in 0..32 {
            units.insert(format!("cpu_u_{i:02}"), make_unit(5.0));
        }
        for i in 0..8 {
            let mut u = make_unit(10.0);
            u.require.push(LabelExpr::eq("gpu", true));
            units.insert(format!("gpu_u_{i:02}"), u);
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let sol = PopEngine::with_shards(4)
            .solve(&problem, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert_eq!(sol.assignments.len(), 40);
        for i in 0..8 {
            assert_eq!(
                sol.assignments.get(&format!("gpu_u_{i:02}")).map(String::as_str),
                Some("gpu_00")
            );
        }
    }

    #[test]
    fn concentrated_drain_evacuates_across_all_shards() {
        // 32 targets * 20 cpu = 640 total capacity; t00 is drained and holds 30 units * 10 cpu
        // = 300 cpu (more than any single shard's ~140 cpu capacity!).
        let mut targets = BTreeMap::new();
        for i in 0..32 {
            targets.insert(format!("t{i:02}"), make_target(20.0));
        }

        let mut units = BTreeMap::new();
        for i in 0..30 {
            let mut u = make_unit(10.0);
            u.assigned = Some("t00".to_string());
            units.insert(format!("evac_{i:02}"), u);
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Drain {
                    targets: vec!["t00".to_string()],
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let sol = PopEngine::with_shards(4)
            .solve(&problem, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert_eq!(sol.assignments.len(), 30);
    }

    #[test]
    fn cross_shard_delegation_catches_consistent_hash_churn_and_soft_quotas() {
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            targets.insert(format!("t{i:02}"), make_target(100.0));
        }
        let mut units = BTreeMap::new();
        for i in 0..16 {
            let mut u = make_unit(10.0);
            u.assigned = Some(format!("t{i:02}"));
            units.insert(format!("u{i:02}"), u);
        }

        // 1. ConsistentHash
        let p_hash = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: targets.clone(),
            units: units.clone(),
            constraints: vec![],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::ConsistentHash {
                    key_field: "name".to_string(),
                },
            }],
            damping: None,
        };
        let m_hash = CompiledModel::compile(p_hash).unwrap();
        assert!(has_cross_shard_constraints(&m_hash, 4));

        // 2. MaxChurn max_moved_resource / k < max_movable_dem (30 / 4 = 7.5 < 10.0)
        let p_churn = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: targets.clone(),
            units: units.clone(),
            constraints: vec![ConstraintSpec::MaxChurn {
                max_total_moves: None,
                max_moves_per_target: None,
                max_moved_resource: Some(ResourceChurnLimit {
                    resource: "cpu".to_string(),
                    max_absolute: 30.0,
                }),
            }],
            goals: vec![],
            damping: None,
        };
        let m_churn = CompiledModel::compile(p_churn).unwrap();
        assert!(has_cross_shard_constraints(&m_churn, 4));

        // 3. MaxChurn + Drain
        let p_drain_churn = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets: targets.clone(),
            units: units.clone(),
            constraints: vec![
                ConstraintSpec::Drain {
                    targets: vec!["t00".to_string()],
                },
                ConstraintSpec::MaxChurn {
                    max_total_moves: None,
                    max_moves_per_target: Some(2),
                    max_moved_resource: None,
                },
            ],
            goals: vec![],
            damping: None,
        };
        let m_drain_churn = CompiledModel::compile(p_drain_churn).unwrap();
        assert!(has_cross_shard_constraints(&m_drain_churn, 4));

        // 4. PeakQuotaUtilization
        let p_peak = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets: targets.clone(),
            units: units.clone(),
            constraints: vec![ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some(100.0),
                max_share: None,
                soft: true,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            }],
            damping: None,
        };
        let m_peak = CompiledModel::compile(p_peak).unwrap();
        assert!(has_cross_shard_constraints(&m_peak, 4));

        // 5. QuotaOverage with soft quota spanning shards
        let p_ov = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some(100.0),
                max_share: None,
                soft: true,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::QuotaOverage,
            }],
            damping: None,
        };
        let m_ov = CompiledModel::compile(p_ov).unwrap();
        let target_to_shard: Vec<usize> = (0..16).map(|i| i % 4).collect();
        assert!(has_cross_shard_soft_quotas(&m_ov, &target_to_shard, 4));
    }

    #[test]
    fn zero_copy_linear_fallback_scan_finds_sole_open_target() {
        // 600 targets across k=2 shards (300 per shard > sample_cap=128).
        // Fill 299 targets per shard completely with fixed units; leave only 1 open target per shard.
        let mut targets = BTreeMap::new();
        for i in 0..600 {
            targets.insert(format!("t{i:04}"), make_target(10.0));
        }

        // Under snake order with k=2:
        // t0000 -> shard 0, t0001 -> shard 1, t0002 -> shard 1, t0003 -> shard 0, ...
        // Leave t0598 (shard 1) and t0599 (shard 0) open.
        let mut units = BTreeMap::new();
        for i in 0..598 {
            let mut u = make_unit(10.0);
            u.assigned = Some(format!("t{i:04}"));
            units.insert(format!("fixed_{i:04}"), u);
        }
        units.insert("new_0".to_string(), make_unit(10.0));
        units.insert("new_1".to_string(), make_unit(10.0));

        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let model = CompiledModel::compile(problem).unwrap();
        assert!(can_use_zero_copy(&model));
        for seed in 0..5 {
            let mut budget = Budget::millis(2000);
            budget.seed = seed;
            let sol = PopEngine::with_shards(2)
                .solve_compiled(&model, budget)
                .unwrap();
            assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
            assert_eq!(sol.status, SolveStatus::Feasible);
            assert_eq!(sol.assignments.len(), 600);
        }
    }

    #[test]
    fn zero_copy_and_fallback_respect_max_evaluations() {
        let mut targets = BTreeMap::new();
        for i in 0..32 {
            targets.insert(format!("t{i:02}"), make_target(100.0));
        }
        let mut units = BTreeMap::new();
        for i in 0..64 {
            units.insert(format!("u{i:02}"), make_unit(2.0));
        }

        let base = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let mut budget = Budget::millis(2000);
        budget.max_evaluations = Some(40);

        // Zero-copy path
        let sol_zc = PopEngine::with_shards(4)
            .solve(&base, budget.clone())
            .unwrap();
        assert!(
            sol_zc.stats.evaluations <= 40,
            "zero-copy evals {} > 40",
            sol_zc.stats.evaluations
        );

        // Fallback path (BalanceFormula::Max)
        let mut fallback_prob = base;
        fallback_prob.goals[0].kind = GoalKind::Balance {
            resource: "cpu".to_string(),
            formula: BalanceFormula::Max,
        };
        let sol_fb = PopEngine::with_shards(4)
            .solve(&fallback_prob, budget)
            .unwrap();
        assert!(
            sol_fb.stats.evaluations <= 40,
            "fallback evals {} > 40",
            sol_fb.stats.evaluations
        );
    }

    #[test]
    fn fallback_damping_min_improvement_applies_globally_once() {
        // 16 targets (4 per shard for k=4), each cap=10.
        // Put 4 units (cpu=2 each -> util 0.8) on the first target of each shard:
        // mean util = 0.2; initial per-shard Balance::Linear = |0.8-0.2| + 3*|0-0.2| = 1.2.
        // Spreading onto all 4 targets in each shard reduces per-shard score to 0.0 (improvement
        // 1.2 per shard; 4.8 globally across 4 shards).
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            targets.insert(format!("t{i:02}"), make_target(10.0));
        }
        // Under snake order (k=4): t00->S0, t01->S1, t02->S2, t03->S3.
        let mut units = BTreeMap::new();
        for s in 0..4 {
            for j in 0..4 {
                let mut u = make_unit(2.0);
                u.assigned = Some(format!("t{s:02}"));
                units.insert(format!("u_{s}_{j}"), u);
            }
        }

        let make_prob = |min_imp: f64| Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: targets.clone(),
            units: units.clone(),
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    // Linear forces the sub-problem fallback path.
                    formula: BalanceFormula::Linear,
                },
            }],
            damping: Some(DampingSpec {
                move_penalty: 0.0,
                min_improvement: min_imp,
                penalty_priority: None,
            }),
        };

        // Set min_improvement = 2.0 (> single shard 1.2, < global 4.8).
        let sol_accept = PopEngine::with_shards(4)
            .solve(&make_prob(2.0), Budget::millis(2000))
            .unwrap();
        assert!(sol_accept.violations.is_empty());
        assert!(
            !sol_accept.moves.is_empty(),
            "global improvement 4.8 >= 2.0 should be accepted, got note: {:?}",
            sol_accept.explanation.damping_note
        );
        assert!(sol_accept.explanation.damping_note.is_none());

        // Set min_improvement = 10.0 (> global 4.8) -> outer verifier keeps initial assignment.
        let sol_hold = PopEngine::with_shards(4)
            .solve(&make_prob(10.0), Budget::millis(2000))
            .unwrap();
        assert!(sol_hold.violations.is_empty());
        assert!(sol_hold.moves.is_empty());
        assert!(sol_hold.explanation.damping_note.is_some());
    }

    #[test]
    fn concentrated_drain_evacuates_across_all_shards_fallback_path() {
        // Exercises the sub-problem fallback path when evacuees from drained target `t00` are
        // routed to shards that do not own `t00`.
        let mut targets = BTreeMap::new();
        for i in 0..32 {
            targets.insert(format!("t{i:02}"), make_target(20.0));
        }
        let mut units = BTreeMap::new();
        for i in 0..30 {
            let mut u = make_unit(10.0);
            u.assigned = Some("t00".to_string());
            units.insert(format!("evac_{i:02}"), u);
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Drain {
                    targets: vec!["t00".to_string()],
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    // Non-separable goal forces the sub-problem fallback path.
                    formula: BalanceFormula::Max,
                },
            }],
            damping: None,
        };

        let model = CompiledModel::compile(problem).unwrap();
        assert!(!can_use_zero_copy(&model));
        let sol = PopEngine::with_shards(4)
            .solve_compiled(&model, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert_eq!(sol.assignments.len(), 30);
    }

    #[test]
    fn snake_stratification_balances_heterogeneous_capacities() {
        let k = 4usize;
        let mut caps = vec![0.0_f64; k];
        for i in 0..32 {
            let cap = ((32 - i) * 10) as f64;
            caps[snake_shard(i, k)] += cap;
        }
        for &cap in &caps[1..] {
            assert!((cap - caps[0]).abs() <= EPSILON, "caps: {caps:?}");
        }
    }

    #[test]
    fn transient_capacity_with_initial_assignments_delegates_no_peak_violation() {
        // Stranded unit `u_strand` requires gpu=true but starts on cpu-only `t00` (demand 6/10).
        // If sharded without delegation, routing `u_strand` out of `t00`'s shard would erase its
        // `target_transient_base` on `t00` and allow a 6-CPU incoming unit onto `t00` (peak 12>10).
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            let mut t = make_target(10.0);
            t.labels.insert("gpu".to_string(), (i == 15).into());
            targets.insert(format!("t{i:02}"), t);
        }
        let mut units = BTreeMap::new();
        let mut stranded = make_unit(6.0);
        stranded.assigned = Some("t00".to_string());
        stranded.require.push(LabelExpr::eq("gpu", true));
        units.insert("u_strand".to_string(), stranded);
        for i in 0..15 {
            units.insert(format!("u_new_{i:02}"), make_unit(6.0));
        }

        let problem = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: targets.clone(),
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: true,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };

        let model = CompiledModel::compile(problem).unwrap();
        assert!(has_cross_shard_constraints(&model, 4));
        let sol = PopEngine::with_shards(4)
            .solve_compiled(&model, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.assignments.get("u_strand").map(String::as_str), Some("t15"));
        // t00 had transient base 6.0, so no 6.0-CPU incoming unit may land on t00.
        assert!(!sol.assignments.values().any(|t| t == "t00"));

        // Transient capacity with NO initially-assigned units still allows sharding.
        let mut fresh_units = BTreeMap::new();
        for i in 0..16 {
            fresh_units.insert(format!("fresh_{i:02}"), make_unit(4.0));
        }
        let fresh_prob = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units: fresh_units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: true,
            }],
            goals: vec![],
            damping: None,
        };
        let fresh_model = CompiledModel::compile(fresh_prob).unwrap();
        assert!(!has_cross_shard_constraints(&fresh_model, 4));
    }

    #[test]
    fn rebalance_drain_hard_quota_and_tight_capacity_fallback_no_violations() {
        // 1. Rebalance + Drain + Hard Quota in fallback path (BalanceFormula::Max):
        //    12 unpinned evacuees (5 CPU each = 60 CPU) start on drained `t00`; global hard quota
        //    is 40 CPU (8 units max, 2 per shard). Evacuees routed back into `t00`'s shard must
        //    have `assigned` cleared so `init_shard` cannot hit `all_initially_assigned` and
        //    violate quota or leave units on `t00`.
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            targets.insert(format!("t{i:02}"), make_target(10.0));
        }
        let mut units = BTreeMap::new();
        for i in 0..12 {
            let mut u = make_unit(5.0);
            u.assigned = Some("t00".to_string());
            units.insert(format!("evac_{i:02}"), u);
        }
        // Add 4 healthy units (one per shard on t04..t07) so init_shard has non-evacuees too.
        for i in 4..8 {
            let mut u = make_unit(5.0);
            u.assigned = Some(format!("t{i:02}"));
            units.insert(format!("keep_{i:02}"), u);
        }

        let quota_prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Drain {
                    targets: vec!["t00".to_string()],
                },
                ConstraintSpec::Quota {
                    where_unit: vec![],
                    where_target: vec![],
                    resource: "cpu".to_string(),
                    max_absolute: Some(40.0),
                    max_share: None,
                    soft: false,
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Max,
                },
            }],
            damping: None,
        };
        let model = CompiledModel::compile(quota_prob).unwrap();
        assert!(!can_use_zero_copy(&model));
        let sol = PopEngine::with_shards(4)
            .solve_compiled(&model, Budget::millis(2000))
            .unwrap();
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert!(sol.assignments.len() <= 8);

        // 2. Rebalance + Drain + tight healthy capacity (20 evacuees * 5 CPU = 100 CPU on t00,
        //    15 healthy targets * 5 CPU = 75 CPU total healthy capacity).
        let mut tight_targets = BTreeMap::new();
        for i in 0..16 {
            tight_targets.insert(format!("t{i:02}"), make_target(5.0));
        }
        let mut tight_units = BTreeMap::new();
        for i in 0..20 {
            let mut u = make_unit(5.0);
            u.assigned = Some("t00".to_string());
            tight_units.insert(format!("ev_{i:02}"), u);
        }
        let tight_prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: tight_targets,
            units: tight_units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Drain {
                    targets: vec!["t00".to_string()],
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Max,
                },
            }],
            damping: None,
        };
        let tight_sol = PopEngine::with_shards(4)
            .solve(&tight_prob, Budget::millis(2000))
            .unwrap();
        assert!(
            tight_sol.violations.is_empty(),
            "tight violations: {:?}",
            tight_sol.violations
        );
        assert_eq!(tight_sol.assignments.len(), 15);
    }

    #[test]
    fn max_churn_rebalance_delegates_on_ineligible_unit_or_overloaded_target() {
        // 1. Stranded ineligible movable unit under MaxChurn + Rebalance.
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            let mut t = make_target(10.0);
            t.labels.insert("gpu".to_string(), (i == 15).into());
            targets.insert(format!("t{i:02}"), t);
        }
        let mut units = BTreeMap::new();
        let mut u0 = make_unit(2.0);
        u0.assigned = Some("t00".to_string());
        u0.require.push(LabelExpr::eq("gpu", true));
        units.insert("u_gpu".to_string(), u0);
        for i in 1..16 {
            let mut u = make_unit(2.0);
            u.assigned = Some(format!("t{i:02}"));
            units.insert(format!("u_{i:02}"), u);
        }
        let p_strand = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: targets.clone(),
            units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::MaxChurn {
                    max_total_moves: Some(4),
                    max_moves_per_target: None,
                    max_moved_resource: None,
                },
            ],
            goals: vec![],
            damping: None,
        };
        let m_strand = CompiledModel::compile(p_strand).unwrap();
        assert!(has_cross_shard_constraints(&m_strand, 4));
        let sol_strand = PopEngine::with_shards(4)
            .solve_compiled(&m_strand, Budget::millis(2000))
            .unwrap();
        assert!(
            sol_strand.violations.is_empty(),
            "violations: {:?}",
            sol_strand.violations
        );
        assert_eq!(sol_strand.assignments.get("u_gpu").map(String::as_str), Some("t15"));

        // 2. Concentrated capacity overload on t00 (5 * 4 = 20 > 10, needs 3 moves > 4/4 = 1).
        let mut over_units = BTreeMap::new();
        for i in 0..5 {
            let mut u = make_unit(4.0);
            u.assigned = Some("t00".to_string());
            over_units.insert(format!("hot_{i}"), u);
        }
        for i in 1..12 {
            let mut u = make_unit(2.0);
            u.assigned = Some(format!("t{i:02}"));
            over_units.insert(format!("ok_{i:02}"), u);
        }
        let p_over = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets: targets.clone(),
            units: over_units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::MaxChurn {
                    max_total_moves: Some(4),
                    max_moves_per_target: None,
                    max_moved_resource: None,
                },
            ],
            goals: vec![],
            damping: None,
        };
        let m_over = CompiledModel::compile(p_over).unwrap();
        assert!(has_cross_shard_constraints(&m_over, 4));
        let sol_over = PopEngine::with_shards(4)
            .solve_compiled(&m_over, Budget::millis(2000))
            .unwrap();
        assert!(
            sol_over.violations.is_empty(),
            "violations: {:?}",
            sol_over.violations
        );
        assert!(sol_over.moves.len() <= 4);

        // 3. Healthy initial state under MaxChurn + Rebalance still shards normally.
        let mut healthy_units = BTreeMap::new();
        for i in 0..16 {
            let mut u = make_unit(2.0);
            u.assigned = Some(format!("t{i:02}"));
            healthy_units.insert(format!("ok_{i:02}"), u);
        }
        let p_ok = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units: healthy_units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::MaxChurn {
                    max_total_moves: Some(4),
                    max_moves_per_target: None,
                    max_moved_resource: None,
                },
            ],
            goals: vec![],
            damping: None,
        };
        let m_ok = CompiledModel::compile(p_ok).unwrap();
        assert!(!has_cross_shard_constraints(&m_ok, 4));
    }

    #[test]
    fn k_epsilon_accumulation_prevented_in_zero_copy_and_fallback() {
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            targets.insert(format!("t{i:02}"), make_target(100.0));
        }

        // Helper building a k=4 hard-quota (40.0) problem with 16 units of `dem` each.
        let make_quota_prob = |dem: f64, formula: BalanceFormula| {
            let mut units = BTreeMap::new();
            for i in 0..16 {
                units.insert(format!("u{i:02}"), make_unit(dem));
            }
            Problem {
                version: 1,
                mode: SolveMode::PlacePending,
                targets: targets.clone(),
                units,
                constraints: vec![
                    ConstraintSpec::Capacity {
                        resource: "cpu".to_string(),
                        max_utilization: Some(1.0),
                        max_absolute: None,
                        scope: None,
                        transient: false,
                    },
                    ConstraintSpec::Quota {
                        where_unit: vec![],
                        where_target: vec![],
                        resource: "cpu".to_string(),
                        max_absolute: Some(40.0),
                        max_share: None,
                        soft: false,
                    },
                ],
                goals: vec![GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Balance {
                        resource: "cpu".to_string(),
                        formula,
                    },
                }],
                damping: None,
            }
        };

        // 1. Zero-copy (Squares) and fallback (Max) reject 4 * (10 + 0.6e-9) = 40 + 2.4e-9 > 40+EPS.
        for formula in [BalanceFormula::Squares, BalanceFormula::Max] {
            let sol_over = PopEngine::with_shards(4)
                .solve(&make_quota_prob(10.0 + 0.6e-9, formula), Budget::millis(2000))
                .unwrap();
            assert!(
                sol_over.violations.is_empty(),
                "formula={formula:?} violations: {:?}",
                sol_over.violations
            );
            assert_eq!(sol_over.assignments.len(), 0);

            // Exact cap demands (10.0 per shard = 40.0 total) are still accepted cleanly.
            let sol_exact = PopEngine::with_shards(4)
                .solve(&make_quota_prob(10.0, formula), Budget::millis(2000))
                .unwrap();
            assert!(
                sol_exact.violations.is_empty(),
                "formula={formula:?} violations: {:?}",
                sol_exact.violations
            );
            assert_eq!(sol_exact.assignments.len(), 4);
        }

        // 2. Fallback MaxChurn::max_moved_resource (40.0 across k=4 -> 10.0 per shard):
        //    Each shard has 4 units of `5.0 + 0.3e-9` piled onto one target. Moving 2 units per
        //    shard would move `4 * (10.0 + 0.6e-9) = 40.0 + 2.4e-9 > 40.0 + EPSILON`.
        let mut churn_units = BTreeMap::new();
        for s in 0..4 {
            for j in 0..4 {
                let mut u = make_unit(5.0 + 0.3e-9);
                u.assigned = Some(format!("t{s:02}"));
                churn_units.insert(format!("c_{s}_{j}"), u);
            }
        }
        let churn_prob = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units: churn_units,
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::MaxChurn {
                    max_total_moves: None,
                    max_moves_per_target: None,
                    max_moved_resource: Some(ResourceChurnLimit {
                        resource: "cpu".to_string(),
                        max_absolute: 40.0,
                    }),
                },
            ],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };
        let churn_model = CompiledModel::compile(churn_prob).unwrap();
        assert!(!has_cross_shard_constraints(&churn_model, 4));
        let churn_sol = PopEngine::with_shards(4)
            .solve_compiled(&churn_model, Budget::millis(2000))
            .unwrap();
        assert!(
            churn_sol.violations.is_empty(),
            "churn violations: {:?}",
            churn_sol.violations
        );
    }

    #[test]
    fn fallback_deadline_extreme_shards_huge_cap_and_negative_disaffinity() {
        use crate::model::PreferenceSpec;

        // 1. Expired wall-clock deadline in fallback path preserves fixed units and does 0 evals.
        let mut targets = BTreeMap::new();
        for i in 0..16 {
            targets.insert(format!("t{i:02}"), make_target(20.0));
        }
        let mut units = BTreeMap::new();
        for i in 0..4 {
            let mut u = make_unit(5.0);
            u.assigned = Some(format!("t{i:02}"));
            units.insert(format!("fixed_{i}"), u);
        }
        for i in 0..12 {
            units.insert(format!("pending_{i:02}"), make_unit(5.0));
        }
        let fb_prob = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Max,
                },
            }],
            damping: None,
        };
        let zero_dur_budget = Budget {
            max_duration: Some(Duration::ZERO),
            ..Budget::default()
        };
        let sol_zero = PopEngine::with_shards(4)
            .solve(&fb_prob, zero_dur_budget)
            .unwrap();
        assert!(sol_zero.violations.is_empty());
        assert_eq!(sol_zero.stats.evaluations, 0);
        assert_eq!(sol_zero.assignments.len(), 4);

        // 2. Adversarial `shards: usize::MAX` must not overflow `k * 4` and must delegate cleanly.
        let sol_huge_k = PopEngine { shards: usize::MAX }
            .solve(&fb_prob, Budget::millis(500))
            .unwrap();
        assert!(sol_huge_k.violations.is_empty());
        assert_eq!(sol_huge_k.assignments.len(), 16);

        // 3. Huge capacity (`1e200`, where `target_cap_inv_sq == 0.0`) still balances in zero-copy.
        let mut huge_targets = BTreeMap::new();
        for i in 0..16 {
            huge_targets.insert(format!("t{i:02}"), make_target(1e200));
        }
        let mut huge_units = BTreeMap::new();
        for i in 0..16 {
            huge_units.insert(format!("u{i:02}"), make_unit(1e199));
        }
        let huge_prob = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets: huge_targets,
            units: huge_units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Balance {
                    resource: "cpu".to_string(),
                    formula: BalanceFormula::Squares,
                },
            }],
            damping: None,
        };
        let huge_model = CompiledModel::compile(huge_prob).unwrap();
        assert!(can_use_zero_copy(&huge_model));
        assert!(huge_model.target_cap_inv_sq.iter().all(|&v| v == 0.0));
        let huge_sol = PopEngine::with_shards(4)
            .solve_compiled(&huge_model, Budget::millis(2000))
            .unwrap();
        assert!(huge_sol.violations.is_empty());
        let distinct_targets: std::collections::BTreeSet<&String> =
            huge_sol.assignments.values().collect();
        assert_eq!(distinct_targets.len(), 16);

        // 4. Negative disaffinity in zero-copy with local_m = 150 > 128 must NOT poison `best_lt`
        //    before the deterministic linear fallback scan.
        let mut dis_targets = BTreeMap::new();
        for i in 0..300 {
            dis_targets.insert(format!("t{i:03}"), make_target(10.0));
        }
        // Compute shard membership (k=2 snake order) and find two targets per shard that are NOT
        // hit by the 128 random probes at budget.seed = 0, so the fallback scan is guaranteed to
        // decide between the dispreferred open target and the neutral open target.
        let mut s_targets: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        for i in 0..300 {
            s_targets[snake_shard(i, 2)].push(i);
        }
        let mut open_bad = [0usize; 2];
        let mut open_good = [0usize; 2];
        for s in 0..2 {
            let m = s_targets[s].len();
            let mut hit = vec![false; m];
            let mut rng_state = (s as u64).wrapping_add(0x9e37_79b9_7f4a_7c15);
            for _ in 0..128 {
                rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                hit[((z ^ (z >> 31)) as usize) % m] = true;
            }
            let unsampled: Vec<usize> = (0..m).filter(|&lt| !hit[lt]).collect();
            assert!(unsampled.len() >= 2);
            open_bad[s] = s_targets[s][unsampled[0]];
            open_good[s] = s_targets[s][unsampled[1]];
        }
        let mut dis_units = BTreeMap::new();
        for i in 0..300 {
            if open_bad.contains(&i) || open_good.contains(&i) {
                continue;
            }
            let mut u = make_unit(10.0);
            u.assigned = Some(format!("t{i:03}"));
            dis_units.insert(format!("fill_{i:03}"), u);
        }
        let mut u_dis = make_unit(10.0);
        for &bad_gt in &open_bad {
            u_dis.prefer.push(PreferenceSpec {
                target: Some(format!("t{bad_gt:03}")),
                scope: None,
                scope_value: None,
                score: -100.0,
            });
        }
        dis_units.insert("u_dis".to_string(), u_dis);
        let dis_prob = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets: dis_targets,
            units: dis_units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            }],
            damping: None,
        };
        let dis_model = CompiledModel::compile(dis_prob).unwrap();
        assert!(can_use_zero_copy(&dis_model));
        let mut b = Budget::millis(2000);
        b.seed = 0;
        let sol = PopEngine::with_shards(2)
            .solve_compiled(&dis_model, b)
            .unwrap();
        assert!(sol.violations.is_empty());
        let chosen = sol.assignments["u_dis"].as_str();
        let good0 = format!("t{:03}", open_good[0]);
        let good1 = format!("t{:03}", open_good[1]);
        assert!(
            chosen == good0 || chosen == good1,
            "negative disaffinity poisoned fallback scan: picked {chosen} (expected {good0} or {good1})"
        );
    }
}
