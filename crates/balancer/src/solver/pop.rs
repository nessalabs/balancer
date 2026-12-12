use crate::compiled::{
    cmp_dense_lex, CompiledConstraint, CompiledGoalKind, CompiledModel, EPSILON,
};
use crate::model::{BalanceFormula, ConstraintSpec, Problem, SolveMode};
use crate::solver::local_search::LocalSearchEngine;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution, verify_and_build_solution_with_splits, Explanation, Solution,
    SolveStats,
};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Multi-core Partitioned Optimization Problems (POP) engine (Narayanan et al., SOSP '21).
///
/// Partitions large problems ($N$ units × $M$ targets) into $k$ capability-stratified shards,
/// solves all shards in parallel using `rayon`, merges the assignments, and independently verifies
/// the global solution against the full original [`Problem`].
///
/// For separable fleets (the 10k–500k scale path), shards operate **zero-copy** directly over
/// `&CompiledModel` index slices (no `Problem` cloning or recompilation). Falls back to
/// per-shard sub-problem compilation for shard-safe non-separable goals, `target_demand`,
/// `splittable` units, soft `Quota`, transient `Capacity`, or target-level `MaxDistinctGroups`,
/// and directly to [`LocalSearchEngine`] on small problems (`targets < shards * 4`) or
/// cross-shard constraints (`Spread`/`Colocate`/`Depend`/scoped `Capacity`/hard `Quota` with
/// pre-placed units).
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
    // Hard global quotas with pre-placed/pinned units cannot be safely split by `limit / k`:
    // uneven pre-placed usage across shards lets empty shards spend `limit / k` each and exceed
    // the global limit.
    if model.has_hard_quotas && model.initial_assignment.iter().any(Option::is_some) {
        return true;
    }
    for c in &model.constraints {
        match c {
            CompiledConstraint::Capacity { scope_key, .. } if scope_key.is_some() => return true,
            CompiledConstraint::Spread { .. }
            | CompiledConstraint::Colocate { .. }
            | CompiledConstraint::Depend { .. } => return true,
            CompiledConstraint::MaxDistinctGroups { loc_name, .. } if loc_name != "target" => {
                return true;
            }
            CompiledConstraint::MaxChurn {
                max_total_moves: Some(m),
                ..
            } if *m < k => return true,
            _ => {}
        }
    }
    false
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
    k_shards: usize,
    seed: u64,
    deadline: Option<Instant>,
) -> (Vec<(usize, usize)>, u64) {
    let nr = model.num_resources();
    let nt = model.num_tiers();
    let local_m = shard_targets.len();

    // Compact per-shard target limits for direct capacity checks.
    let mut local_limits = vec![f64::INFINITY; local_m * nr];
    for c in &model.constraints {
        if let CompiledConstraint::Capacity {
            resource_idx,
            scope_key: None,
            target_limits,
            ..
        } = c
        {
            for (lt, &gt) in shard_targets.iter().enumerate() {
                let slot = lt * nr + *resource_idx;
                local_limits[slot] = local_limits[slot].min(target_limits[gt]);
            }
        }
    }

    // Per-shard quota budgets (proportional 1/k share of global quota limits).
    let mut quota_used = vec![0.0_f64; model.num_quotas];
    let mut quota_limits = vec![f64::INFINITY; model.num_quotas];
    for c in &model.constraints {
        if let CompiledConstraint::Quota {
            quota_idx, limit, ..
        } = c
        {
            quota_limits[*quota_idx] = *limit / (k_shards as f64);
        }
    }

    let mut local_used = vec![0.0_f64; local_m * nr];
    let mut local_unit_count = vec![0usize; local_m];
    let mut placed: Vec<(usize, usize)> = Vec::with_capacity(shard_units.len());

    // Pre-place fixed/kept units in this shard (PlacePending / pinned / cooldown).
    let mut to_place: Vec<usize> = Vec::with_capacity(shard_units.len());
    for &u in shard_units {
        let must_place = match model.mode {
            SolveMode::PlacePending => match model.initial_assignment[u] {
                None => true,
                Some(gt) => !model.pinned[u] && model.drained[gt],
            },
            SolveMode::Rebalance => {
                if model.pinned[u] {
                    false
                } else {
                    !(model.cooldown[u]
                        && model.initial_assignment[u].is_some_and(|gt| !model.drained[gt]))
                }
            }
        };
        if must_place {
            to_place.push(u);
        } else if let Some(gt) = model.initial_assignment[u] {
            let lt = global_to_local_t[gt];
            if lt < local_m {
                for r in 0..nr {
                    local_used[lt * nr + r] += model.unit_demand[u * nr + r];
                }
                local_unit_count[lt] += 1;
                for c in &model.constraints {
                    if let CompiledConstraint::Quota {
                        quota_idx,
                        unit_mask,
                        target_mask,
                        resource_idx,
                        ..
                    } = c
                        && unit_mask[u]
                        && target_mask[gt]
                    {
                        quota_used[*quota_idx] += match resource_idx {
                            Some(ri) => model.unit_demand[u * nr + *ri],
                            None => 1.0,
                        };
                    }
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
            .then_with(|| {
                model
                    .sort_demand(b)
                    .partial_cmp(&model.sort_demand(a))
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| a.cmp(&b))
    });

    let mut evals: u64 = 0;
    let mut cand_score = vec![0.0_f64; nt];
    let mut best_score = vec![0.0_f64; nt];
    let mut priority_cands: Vec<usize> = Vec::with_capacity(16);
    let mut rng_state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_rand = || -> usize {
        rng_state = rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as usize
    };

    let sample_cap = 128usize;
    for (u_step, &u) in to_place.iter().enumerate() {
        if u_step & 1023 == 0
            && let Some(dl) = deadline
            && Instant::now() >= dl
        {
            break;
        }
        let elig = &shard_elig_groups[model.unit_elig_group[u]];
        if elig.is_empty() {
            continue;
        }
        let mut best_lt: Option<usize> = None;

        // When sampling (elig.len() > sample_cap), always inspect the unit's initial target
        // and any explicit affinity targets in this shard first so stickiness & affinity
        // preferences are never missed by random sampling.
        priority_cands.clear();
        if elig.len() > sample_cap {
            if let Some(init_gt) = model.initial_assignment[u]
                && target_to_shard[init_gt] == shard_idx
                && model.is_statically_eligible(u, init_gt)
            {
                let lt = global_to_local_t[init_gt];
                if lt < local_m {
                    priority_cands.push(lt);
                }
            }
            if let Some(aff) = model.unit_affinity_sparse.get(u) {
                for &(aff_gt, _) in aff {
                    if target_to_shard[aff_gt] == shard_idx
                        && model.is_statically_eligible(u, aff_gt)
                    {
                        let lt = global_to_local_t[aff_gt];
                        if lt < local_m && !priority_cands.contains(&lt) {
                            priority_cands.push(lt);
                        }
                    }
                }
            }
        }

        let check_k = elig.len().min(sample_cap);
        let total_checks = priority_cands.len() + check_k;
        for idx in 0..total_checks {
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
            let gt = shard_targets[lt];
            evals += 1;

            // Fast O(D) capacity check.
            let mut fits = true;
            for r in 0..nr {
                let dem = model.unit_demand[u * nr + r];
                if dem > 0.0 && local_used[lt * nr + r] + dem > local_limits[lt * nr + r] + EPSILON
                {
                    fits = false;
                    break;
                }
            }
            if !fits {
                continue;
            }
            // Fast quota check.
            if model.num_quotas > 0 {
                let mut q_ok = true;
                for c in &model.constraints {
                    if let CompiledConstraint::Quota {
                        quota_idx,
                        unit_mask,
                        target_mask,
                        resource_idx,
                        ..
                    } = c
                        && unit_mask[u]
                        && target_mask[gt]
                    {
                        let inc = match resource_idx {
                            Some(ri) => model.unit_demand[u * nr + *ri],
                            None => 1.0,
                        };
                        if quota_used[*quota_idx] + inc > quota_limits[*quota_idx] + EPSILON {
                            q_ok = false;
                            break;
                        }
                    }
                }
                if !q_ok {
                    continue;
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
                        let inv_sq = model.target_cap_inv_sq[gt * nr + *resource_idx];
                        if inv_sq > 0.0 {
                            let d = model.unit_demand[u * nr + *resource_idx];
                            let cur = local_used[lt * nr + *resource_idx];
                            let sq = d * (d + 2.0 * cur) * inv_sq;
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
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::SoftCapacity { resource_idx } => {
                        let soft = model.target_soft_capacity[gt * nr + *resource_idx];
                        let d = model.unit_demand[u * nr + *resource_idx];
                        let cur = local_used[lt * nr + *resource_idx];
                        (cur + d - soft).max(0.0) - (cur - soft).max(0.0)
                    }
                    CompiledGoalKind::ResourceRatio {
                        resource_a,
                        resource_b,
                        target_ratio,
                    } => {
                        let cap_a = model.target_capacity[gt * nr + *resource_a];
                        let cap_b = model.target_capacity[gt * nr + *resource_b];
                        let used_a = local_used[lt * nr + *resource_a];
                        let used_b = local_used[lt * nr + *resource_b];
                        let d_a = model.unit_demand[u * nr + *resource_a];
                        let d_b = model.unit_demand[u * nr + *resource_b];
                        let before = (*target_ratio * (cap_a - used_a) - (cap_b - used_b)).max(0.0);
                        let after = (*target_ratio * (cap_a - (used_a + d_a))
                            - (cap_b - (used_b + d_b)))
                            .max(0.0);
                        after - before
                    }
                    CompiledGoalKind::Pack => {
                        if local_unit_count[lt] == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::FixedCost => {
                        if local_unit_count[lt] == 0 {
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

            let is_better = match best_lt {
                None => true,
                Some(blt) => match cmp_dense_lex(&cand_score, &best_score) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => shard_targets[lt] < shard_targets[blt],
                },
            };
            if is_better {
                best_lt = Some(lt);
                best_score.copy_from_slice(&cand_score);
            }
        }

        // If random sampling over a large shard missed open slots, linearly scan shard-eligible
        // targets so POP never drops a unit when a feasible target exists in the shard.
        if best_lt.is_none() && elig.len() > sample_cap {
            for (scan_i, &lt) in elig.iter().enumerate() {
                if scan_i & 255 == 0
                    && let Some(dl) = deadline
                    && Instant::now() >= dl
                {
                    break;
                }
                let gt = shard_targets[lt];
                evals += 1;
                let mut fits = true;
                for r in 0..nr {
                    let dem = model.unit_demand[u * nr + r];
                    if dem > 0.0
                        && local_used[lt * nr + r] + dem > local_limits[lt * nr + r] + EPSILON
                    {
                        fits = false;
                        break;
                    }
                }
                if !fits {
                    continue;
                }
                if model.num_quotas > 0 {
                    let mut q_ok = true;
                    for c in &model.constraints {
                        if let CompiledConstraint::Quota {
                            quota_idx,
                            unit_mask,
                            target_mask,
                            resource_idx,
                            ..
                        } = c
                            && unit_mask[u]
                            && target_mask[gt]
                        {
                            let inc = match resource_idx {
                                Some(ri) => model.unit_demand[u * nr + *ri],
                                None => 1.0,
                            };
                            if quota_used[*quota_idx] + inc > quota_limits[*quota_idx] + EPSILON {
                                q_ok = false;
                                break;
                            }
                        }
                    }
                    if !q_ok {
                        continue;
                    }
                }
                best_lt = Some(lt);
                break;
            }
        }

        if let Some(lt) = best_lt {
            let gt = shard_targets[lt];
            for r in 0..nr {
                local_used[lt * nr + r] += model.unit_demand[u * nr + r];
            }
            local_unit_count[lt] += 1;
            if model.num_quotas > 0 {
                for c in &model.constraints {
                    if let CompiledConstraint::Quota {
                        quota_idx,
                        unit_mask,
                        target_mask,
                        resource_idx,
                        ..
                    } = c
                        && unit_mask[u]
                        && target_mask[gt]
                    {
                        quota_used[*quota_idx] += match resource_idx {
                            Some(ri) => model.unit_demand[u * nr + *ri],
                            None => 1.0,
                        };
                    }
                }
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
        if k <= 1
            || model.num_targets() < k * 4
            || model.num_units() < k * 4
            || has_cross_shard_constraints(model, k)
        {
            return LocalSearchEngine.solve_compiled(model, budget);
        }

        let problem = &model.problem;

        // 1. Stratify targets by capability signature (drained + tier + labels) and round-robin
        // across k shards so every shard gets a proportional share of healthy hosts.
        let mut target_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (t_idx, t_name) in model.target_names.iter().enumerate() {
            let t_spec = &problem.targets[t_name];
            let sig = format!("{}|{:?}|{:?}", model.drained[t_idx], t_spec.tier, t_spec.labels);
            target_groups.entry(sig).or_default().push(t_idx);
        }

        let mut shard_targets: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut target_to_shard = vec![0usize; model.num_targets()];
        let mut global_to_local_t = vec![usize::MAX; model.num_targets()];
        let mut rr = 0usize;
        for group in target_groups.values() {
            for &t_idx in group {
                let s = rr % k;
                let lt = shard_targets[s].len();
                shard_targets[s].push(t_idx);
                target_to_shard[t_idx] = s;
                global_to_local_t[t_idx] = lt;
                rr += 1;
            }
        }

        // 2. Partition units across shards:
        // - Already-assigned units stay in the shard owning their assigned target (falling back to
        //   LocalSearchEngine if a non-pinned unit on a drained target has no eligible targets left
        //   in its own shard while other shards do).
        // - Unassigned units are stratified by (priority, elig_group) and routed ONLY to shards
        //   that contain at least one eligible target for their `elig_group`, in proportion to
        //   eligible target counts.
        let mut shard_units: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut unassigned_groups: BTreeMap<(i32, usize), Vec<usize>> = BTreeMap::new();
        for u_idx in 0..model.num_units() {
            if let Some(t_idx) = model.initial_assignment[u_idx] {
                let s = target_to_shard[t_idx];
                if model.drained[t_idx] && !model.pinned[u_idx] {
                    let elig = model.eligible_targets_for(u_idx);
                    if !elig.is_empty() && !elig.iter().any(|&gt| target_to_shard[gt] == s) {
                        return LocalSearchEngine.solve_compiled(model, budget);
                    }
                }
                shard_units[s].push(u_idx);
            } else {
                unassigned_groups
                    .entry((model.unit_priority[u_idx], model.unit_elig_group[u_idx]))
                    .or_default()
                    .push(u_idx);
            }
        }
        let mut urr = 0usize;
        for (&(_, eg_idx), group) in &unassigned_groups {
            let elig_targets = &model.elig_groups[eg_idx];
            if elig_targets.is_empty() {
                for &u_idx in group {
                    shard_units[urr % k].push(u_idx);
                    urr += 1;
                }
            } else {
                // If hard quotas are active and this group's eligible targets span fewer than `k`
                // shards, dividing global quotas by `k` would starve the active shards; fall back
                // to LocalSearchEngine for exact global quota accounting.
                if model.has_hard_quotas {
                    let mut seen = vec![false; k];
                    let mut unique_shards = 0usize;
                    for &gt in elig_targets {
                        let s = target_to_shard[gt];
                        if !seen[s] {
                            seen[s] = true;
                            unique_shards += 1;
                        }
                    }
                    if unique_shards < k {
                        return LocalSearchEngine.solve_compiled(model, budget);
                    }
                }
                for (local_rr, &u_idx) in group.iter().enumerate() {
                    let gt = elig_targets[local_rr % elig_targets.len()];
                    shard_units[target_to_shard[gt]].push(u_idx);
                }
            }
        }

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

            let deadline = budget.max_duration.map(|d| start + d);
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
                        k,
                        budget.seed.wrapping_add(s as u64),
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

        type ShardOutput = (
            BTreeMap<String, String>,
            BTreeMap<String, Vec<crate::verifier::SplitPart>>,
            u64,
        );
        // Sub-problem compilation path for shard-safe features outside zero-copy (non-separable
        // goals, `target_demand`, `splittable` units, soft `Quota`, transient `Capacity`,
        // target-level `MaxDistinctGroups`, or `MaxChurn` with `max_total_moves >= k`).
        let shard_results: Result<Vec<ShardOutput>, SolveError> = (0..k)
            .into_par_iter()
            .map(|s| {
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
                    sub_units.insert(name.clone(), problem.units[name].clone());
                }

                let mut sub_constraints = Vec::with_capacity(problem.constraints.len());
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
                                max_total_moves: max_total_moves.map(|m| (m / k).max(1)),
                                max_moves_per_target: *max_moves_per_target,
                                max_moved_resource: max_moved_resource.as_ref().map(|lim| {
                                    crate::model::ResourceChurnLimit {
                                        resource: lim.resource.clone(),
                                        max_absolute: lim.max_absolute / (k as f64),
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
                            sub_constraints.push(ConstraintSpec::Quota {
                                where_unit: where_unit.clone(),
                                where_target: where_target.clone(),
                                resource: resource.clone(),
                                max_absolute: max_absolute.map(|a| a / (k as f64)),
                                max_share: *max_share,
                                soft: *soft,
                            });
                        }
                        other => sub_constraints.push(other.clone()),
                    }
                }

                // Clear per-shard `min_improvement` (keeping `move_penalty` and `penalty_priority`)
                // so individual shards don't distort hysteresis; `verify_and_build_solution_with_splits`
                // applies global `model.damping_min_improvement` once to the merged solution.
                let sub_damping = problem.damping.as_ref().map(|d| {
                    let mut sub = d.clone();
                    sub.min_improvement = 0.0;
                    sub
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

                let mut sub_budget = budget.clone();
                sub_budget.collect_explanations = Some(false);
                sub_budget.seed = budget.seed.wrapping_add(s as u64);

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
    use crate::model::{DampingSpec, GoalSpec, LabelExpr, UnitExpr};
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
    fn pop_routes_scarce_require_pool_without_dropping_units() {
        // 32 targets across 8 shards; only 2 targets carry gpu=true, and 4 unassigned GPU units.
        let mut b = Problem::builder().mode(SolveMode::PlacePending);
        for t in 0..32 {
            let mut tb = b.target(format!("t{t:02}")).capacity([("cpu", 10.0)]);
            if t < 2 {
                tb = tb.label("gpu", true);
            }
            b = tb.done();
        }
        for u in 0..4 {
            b = b
                .unit(format!("gpu_u{u}"))
                .demand([("cpu", 4.0)])
                .require(LabelExpr::eq("gpu", true))
                .done();
        }
        for u in 0..32 {
            b = b.unit(format!("cpu_u{u}")).demand([("cpu", 1.0)]).done();
        }
        let problem = b
            .constraint(cpu_cap_spec())
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares))
            .build();

        let sol = PopEngine::with_shards(8)
            .solve(&problem, Budget::millis(1000))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(
            sol.unassigned.is_empty(),
            "scarce Require units must not be dropped: {:?}",
            sol.unassigned
        );
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    }

    #[test]
    fn pop_hard_quota_with_pinned_units_respects_global_limit() {
        // 32 targets, 4 shards, hard Quota max_absolute = 4.0 for tenant=alpha,
        // with 3 pinned alpha units already consuming 3.0.
        let mut b = Problem::builder().mode(SolveMode::PlacePending);
        for t in 0..32 {
            b = b.target(format!("t{t:02}")).capacity([("cpu", 10.0)]).done();
        }
        for u in 0..3 {
            b = b
                .unit(format!("pin_{u}"))
                .demand([("cpu", 1.0)])
                .label("tenant", "alpha")
                .assigned("t00")
                .pinned(true)
                .done();
        }
        for u in 0..30 {
            b = b
                .unit(format!("u_{u}"))
                .demand([("cpu", 1.0)])
                .label("tenant", "alpha")
                .done();
        }
        let problem = b
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("tenant", "alpha")],
                where_target: Vec::new(),
                resource: "cpu".to_string(),
                max_absolute: Some(4.0),
                max_share: None,
                soft: false,
            })
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares))
            .build();

        let sol = PopEngine::with_shards(4)
            .solve(&problem, Budget::millis(1000))
            .expect("solve");
        assert!(
            sol.violations.is_empty(),
            "POP must never violate hard Quota with pinned units: {:?}",
            sol.violations
        );
        assert_eq!(sol.assignments.len(), 4);
    }

    #[test]
    fn pop_damping_min_improvement_applied_globally_not_per_shard() {
        // 16 targets across 4 shards, sub-problem path via soft Quota while optimizing Affinity
        // in tier 0: each shard improves by 1.0 (< 3.0) while global improvement is 4.0 (>= 3.0).
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..16 {
            b = b.target(format!("t{t:02}")).capacity([("cpu", 10.0)]).done();
        }
        for u in 0..16 {
            let init_t = format!("t{:02}", u);
            let better_t = format!("t{:02}", (u + 4) % 16);
            b = b
                .unit(format!("u{u:02}"))
                .demand([("cpu", 1.0)])
                .assigned(&init_t)
                .prefer_target(&better_t, 0.25)
                .done();
        }
        let problem = b
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::Quota {
                where_unit: Vec::new(),
                where_target: Vec::new(),
                resource: "cpu".to_string(),
                max_absolute: Some(100.0),
                max_share: None,
                soft: true,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: crate::model::GoalKind::Affinity,
            })
            .damping(DampingSpec::new().min_improvement(3.0))
            .build();

        let sol = PopEngine::with_shards(4)
            .solve(&problem, Budget::millis(1000))
            .expect("solve");
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty());
        assert!(
            !sol.moves.is_empty(),
            "global improvement (4.0 >= 3.0) must not be suppressed by per-shard min_improvement"
        );
    }
}
