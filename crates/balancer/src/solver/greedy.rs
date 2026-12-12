use crate::compiled::{
    cmp_dense_lex, cmp_dense_lex_total, AssignmentState, CompiledConstraint, CompiledModel,
};
use crate::model::SolveMode;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution_with_splits, CandidateReport, Explanation, Solution, SolveStats,
    SplitPart, UnitDecision,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::time::Instant;

const EPSILON: f64 = 1e-9;

/// Candidate relocation for a placed unit in the churn-aware benefit-ranked move phase.
#[derive(Clone, Debug)]
enum MoveAction {
    Atomic(usize),
    Split(Vec<(usize, f64)>),
}

/// Heap entry ordered so the most-improving (most-negative lexicographical `delta`) move pops first.
#[derive(Clone, Debug)]
struct RankedMove {
    u: usize,
    action: MoveAction,
    delta: Vec<f64>,
    version: u64,
}

impl PartialEq for RankedMove {
    fn eq(&self, other: &Self) -> bool {
        self.u == other.u && cmp_dense_lex_total(&self.delta, &other.delta) == Ordering::Equal
    }
}

impl Eq for RankedMove {}

impl PartialOrd for RankedMove {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for RankedMove {
    fn cmp(&self, other: &Self) -> Ordering {
        // Max-heap: smaller (more negative) delta has higher priority; tie-break deterministically by unit index.
        cmp_dense_lex_total(&other.delta, &self.delta).then_with(|| other.u.cmp(&self.u))
    }
}

#[inline]
fn snap_delta_noise(delta: &mut [f64]) {
    for v in delta.iter_mut() {
        if v.abs() <= EPSILON {
            *v = 0.0;
        }
    }
}

#[inline]
fn is_strictly_improving(delta: &[f64]) -> bool {
    for &v in delta {
        if v < -EPSILON {
            return true;
        }
        if v > EPSILON {
            return false;
        }
    }
    false
}

#[inline]
fn churn_globally_exhausted(model: &CompiledModel, state: &AssignmentState) -> bool {
    for &ci in &model.churn_constraints {
        if let CompiledConstraint::MaxChurn {
            max_total_moves: Some(mt),
            ..
        } = &model.constraints[ci]
            && state.total_moves >= *mt
        {
            return true;
        }
    }
    false
}

#[inline]
fn can_unit_leave_home(
    model: &CompiledModel,
    state: &AssignmentState,
    u: usize,
    init_t: usize,
) -> bool {
    for &ci in &model.churn_constraints {
        if let CompiledConstraint::MaxChurn {
            max_total_moves,
            max_moves_per_target,
            max_moved_resource,
        } = &model.constraints[ci]
        {
            if let Some(mt) = max_total_moves
                && state.total_moves + 1 > *mt
            {
                return false;
            }
            if let Some(mpt) = max_moves_per_target
                && state.outgoing_moves[init_t] + 1 > *mpt
            {
                return false;
            }
            if let Some((ri, _, max_abs)) = max_moved_resource {
                let dem = model.demand_on(u, init_t, *ri);
                if dem > EPSILON {
                    if model.splittable[u] {
                        if state.moved_resource[*ri] >= *max_abs - EPSILON {
                            return false;
                        }
                    } else if state.moved_resource[*ri] + dem > *max_abs + EPSILON {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// Counts how many currently-unsatisfied `(depend_constraint, holder_group, scope)` requirements
/// placing `u` on `t` would newly satisfy. Only called when `!model.depend_table_sizes.is_empty()`.
#[inline]
fn depend_rescued_count(
    model: &CompiledModel,
    state: &AssignmentState,
    u: usize,
    t: usize,
) -> usize {
    let mut rescued = 0usize;
    for &ci in &model.non_quota_constraints {
        if let CompiledConstraint::Depend {
            depend_idx,
            unit_group_id,
            target_scope_id,
            num_scopes,
            rev_deps_of,
            ..
        } = &model.constraints[ci]
            && let Some(g) = unit_group_id[u]
            && !rev_deps_of[g].is_empty()
            && let Some(s) = target_scope_id[t]
        {
            let counts = &state.depend_counts[*depend_idx];
            if counts[g * *num_scopes + s] == 0 {
                for &dep_holder in &rev_deps_of[g] {
                    if counts[dep_holder * *num_scopes + s] > 0 {
                        rescued += 1;
                    }
                }
            }
        }
    }
    rescued
}

/// Counts total currently-unsatisfied `(depend_constraint, holder_group, provider_group, scope)`
/// requirements across the entire state. Only called when `!model.depend_table_sizes.is_empty()`.
fn unsatisfied_depend_count(model: &CompiledModel, state: &AssignmentState) -> usize {
    let mut missing = 0usize;
    for &ci in &model.non_quota_constraints {
        if let CompiledConstraint::Depend {
            depend_idx,
            num_scopes,
            deps_of,
            ..
        } = &model.constraints[ci]
        {
            let counts = &state.depend_counts[*depend_idx];
            for (g, deps) in deps_of.iter().enumerate() {
                if deps.is_empty() {
                    continue;
                }
                for s in 0..*num_scopes {
                    if counts[g * *num_scopes + s] > 0 {
                        for &dep_g in deps {
                            if counts[dep_g * *num_scopes + s] == 0 {
                                missing += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    missing
}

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
    #[allow(dead_code)]
    pub(crate) fn seed_state(
        model: &CompiledModel,
        state: &mut AssignmentState,
        units: Vec<usize>,
        explain: bool,
    ) -> (u64, Vec<UnitDecision>) {
        let (evals, decisions, _) =
            Self::seed_state_with_budget(model, state, units, explain, None, None);
        (evals, decisions)
    }

    /// Runs the core greedy placement pass with optional [`Budget`] enforcement and returns
    /// `(evaluations, decisions, hit_budget)`.
    pub(crate) fn seed_state_with_budget(
        model: &CompiledModel,
        state: &mut AssignmentState,
        mut units: Vec<usize>,
        explain: bool,
        budget: Option<&Budget>,
        start: Option<Instant>,
    ) -> (u64, Vec<UnitDecision>, bool) {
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

        // In Rebalance mode with active MaxChurn constraints and pre-assigned units, anchor
        // feasible units on their home targets at 0 moves first, repair displaced/pending units,
        // then spend remaining churn budget in descending global marginal benefit order.
        if model.mode == SolveMode::Rebalance
            && !model.churn_constraints.is_empty()
            && units.iter().any(|&u| model.initial_assignment[u].is_some())
        {
            return Self::seed_state_churn_rebalance(model, state, units, explain, budget, start);
        }

        let max_evals = budget.and_then(|b| b.max_evaluations);
        let max_dur = budget.and_then(|b| b.max_duration);
        let time_expired = || -> bool {
            matches!((max_dur, start), (Some(max_d), Some(t0)) if t0.elapsed() >= max_d)
        };
        let has_depend = !model.depend_table_sizes.is_empty();

        let num_tiers = model.num_tiers();
        let mut evaluations: u64 = 0;
        let mut hit_budget = false;
        let mut decisions = if explain {
            Vec::with_capacity(units.len())
        } else {
            Vec::new()
        };
        let mut cand_delta = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut cur_score = vec![0.0; num_tiers];

        for (step, u) in units.into_iter().enumerate() {
            if max_evals.is_some_and(|me| evaluations >= me)
                || ((step == 0 || (step & 255) == 0) && time_expired())
            {
                hit_budget = true;
                break;
            }
            let mut best_target: Option<usize> = None;
            let mut best_rescued: usize = 0;

            if explain {
                let mut candidates = Vec::with_capacity(model.num_targets());
                for t in 0..model.num_targets() {
                    if max_evals.is_some_and(|me| evaluations >= me) {
                        hit_budget = true;
                        break;
                    }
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

                    let rescued = if has_depend {
                        depend_rescued_count(model, state, u, t)
                    } else {
                        0
                    };
                    let is_better = match best_target {
                        None => true,
                        Some(bt) => match rescued.cmp(&best_rescued) {
                            Ordering::Greater => true,
                            Ordering::Less => false,
                            Ordering::Equal => match cmp_dense_lex(&cur_score, &best_score) {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => model.target_names[t] < model.target_names[bt],
                            },
                        },
                    };
                    if is_better {
                        best_target = Some(t);
                        best_rescued = rescued;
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
                        (Some(bt), Some((parts, split_delta))) => {
                            let dep_cmp = if has_depend {
                                state.place(model, u, bt);
                                let miss_atom = unsatisfied_depend_count(model, state);
                                state.unplace(model, u);
                                state.place_split(model, u, parts.clone());
                                let miss_split = unsatisfied_depend_count(model, state);
                                if model.has_non_separable_goals {
                                    state.evaluate_dense(model, &mut cur_score);
                                }
                                state.unplace_split(model, u);
                                miss_split.cmp(&miss_atom)
                            } else {
                                if model.has_non_separable_goals {
                                    state.place_split(model, u, parts.clone());
                                    state.evaluate_dense(model, &mut cur_score);
                                    state.unplace_split(model, u);
                                }
                                Ordering::Equal
                            };
                            if !model.has_non_separable_goals {
                                for k in 0..num_tiers {
                                    cur_score[k] = state.separable_scores[k] + split_delta[k];
                                }
                            }
                            match dep_cmp {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => {
                                    cmp_dense_lex(&cur_score, &best_score) == Ordering::Less
                                }
                            }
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
                // For very large target pools (> 512 eligible targets), sample a deterministic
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
                                       best_rescued: &mut usize,
                                       best_score: &mut [f64],
                                       hit_budget: &mut bool|
                 -> bool {
                    if max_evals.is_some_and(|me| evaluations >= me) {
                        *hit_budget = true;
                        return false;
                    }
                    evaluations += 1;
                    if !state.fast_can_place(model, u, t) {
                        return true;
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

                    let rescued = if has_depend {
                        depend_rescued_count(model, state, u, t)
                    } else {
                        0
                    };
                    let is_better = match *best_target {
                        None => true,
                        Some(bt) => match rescued.cmp(best_rescued) {
                            Ordering::Greater => true,
                            Ordering::Less => false,
                            Ordering::Equal => match cmp_dense_lex(&cur_score, best_score) {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => t < bt,
                            },
                        },
                    };
                    if is_better {
                        *best_target = Some(t);
                        *best_rescued = rescued;
                        best_score.copy_from_slice(&cur_score);
                    }
                    true
                };

                if use_window {
                    // Always check sparse affinity targets and initial target first.
                    if let Some(init_t) = model.initial_assignment[u]
                        && model.is_statically_eligible(u, init_t)
                    {
                        eval_target(
                            init_t,
                            state,
                            &mut best_target,
                            &mut best_rescued,
                            &mut best_score,
                            &mut hit_budget,
                        );
                    }
                    for &(aff_t, _) in &model.unit_affinity_sparse[u] {
                        if hit_budget {
                            break;
                        }
                        if model.is_statically_eligible(u, aff_t) {
                            eval_target(
                                aff_t,
                                state,
                                &mut best_target,
                                &mut best_rescued,
                                &mut best_score,
                                &mut hit_budget,
                            );
                        }
                    }
                    for k in 0..window_len {
                        if hit_budget {
                            break;
                        }
                        let t = elig[(offset + k * stride) % elig.len()];
                        eval_target(
                            t,
                            state,
                            &mut best_target,
                            &mut best_rescued,
                            &mut best_score,
                            &mut hit_budget,
                        );
                    }
                    // If the sampled window was saturated (or missed a needed Depend provider
                    // target), fall back to a linear scan to guarantee Greedy never drops a unit
                    // or strands a pinned dependent when a feasible target exists.
                    let need_depend_scan =
                        has_depend && best_rescued == 0 && !state.depend_all_ok(model);
                    if !hit_budget && (best_target.is_none() || need_depend_scan) {
                        for &t in elig {
                            if !eval_target(
                                t,
                                state,
                                &mut best_target,
                                &mut best_rescued,
                                &mut best_score,
                                &mut hit_budget,
                            ) {
                                break;
                            }
                            if (!need_depend_scan && best_target.is_some())
                                || (need_depend_scan && best_rescued > 0)
                            {
                                break;
                            }
                        }
                    }
                } else {
                    for &t in elig {
                        if !eval_target(
                            t,
                            state,
                            &mut best_target,
                            &mut best_rescued,
                            &mut best_score,
                            &mut hit_budget,
                        ) {
                            break;
                        }
                    }
                }

                if model.splittable[u] {
                    let split_opt = state.find_best_split(model, u);
                    let pick_split = match (best_target, &split_opt) {
                        (None, Some(_)) => true,
                        (Some(bt), Some((parts, split_delta))) => {
                            let dep_cmp = if has_depend {
                                state.place(model, u, bt);
                                let miss_atom = unsatisfied_depend_count(model, state);
                                state.unplace(model, u);
                                state.place_split(model, u, parts.clone());
                                let miss_split = unsatisfied_depend_count(model, state);
                                if model.has_non_separable_goals {
                                    state.evaluate_dense(model, &mut cur_score);
                                }
                                state.unplace_split(model, u);
                                miss_split.cmp(&miss_atom)
                            } else {
                                if model.has_non_separable_goals {
                                    state.place_split(model, u, parts.clone());
                                    state.evaluate_dense(model, &mut cur_score);
                                    state.unplace_split(model, u);
                                }
                                Ordering::Equal
                            };
                            if !model.has_non_separable_goals {
                                for k in 0..num_tiers {
                                    cur_score[k] = state.separable_scores[k] + split_delta[k];
                                }
                            }
                            match dep_cmp {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => {
                                    cmp_dense_lex(&cur_score, &best_score) == Ordering::Less
                                }
                            }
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
            if hit_budget {
                break;
            }
        }

        (evaluations, decisions, hit_budget)
    }

    /// Three-phase churn-aware rebalance:
    /// 1. Home-Anchor Phase (0 moves): place every statically eligible, non-drained pre-assigned
    ///    unit on its `initial_assignment[u]` when hard-feasible; defer others to `repair`, and
    ///    unassigned units to `pending`.
    /// 2. Feasibility Repair Phase: place `repair` and `pending` units first so feasibility claims
    ///    priority on churn budget.
    /// 3. Global Benefit-Ranked Move Selection Phase: lazily rank anchored units by exact
    ///    lexicographical improvement and commit strictly improving moves in descending benefit
    ///    order while churn budget and time budget remain.
    fn seed_state_churn_rebalance(
        model: &CompiledModel,
        state: &mut AssignmentState,
        units: Vec<usize>,
        explain: bool,
        budget: Option<&Budget>,
        start: Option<Instant>,
    ) -> (u64, Vec<UnitDecision>, bool) {
        let num_tiers = model.num_tiers();
        let mut evaluations: u64 = 0;
        let mut hit_budget = false;
        let max_evals = budget.and_then(|b| b.max_evaluations);
        let max_dur = budget.and_then(|b| b.max_duration);
        let time_expired = || -> bool {
            matches!((max_dur, start), (Some(max_d), Some(t0)) if t0.elapsed() >= max_d)
        };
        let budget_exceeded = |evals: u64| -> bool {
            if max_evals.is_some_and(|me| evals >= me) {
                return true;
            }
            time_expired()
        };
        let has_depend = !model.depend_table_sizes.is_empty();

        let mut anchored: Vec<usize> = Vec::with_capacity(units.len());
        let mut repair: Vec<usize> = Vec::new();
        let mut pending: Vec<usize> = Vec::new();

        // Phase 1: Home-Anchor (0 moves spent).
        for (idx, &u) in units.iter().enumerate() {
            if max_evals.is_some_and(|me| evaluations >= me)
                || ((idx == 0 || (idx & 255) == 0) && time_expired())
            {
                hit_budget = true;
                break;
            }
            if let Some(init_t) = model.initial_assignment[u] {
                evaluations += 1;
                if !model.drained[init_t]
                    && model.is_statically_eligible(u, init_t)
                    && state.fast_can_place(model, u, init_t)
                {
                    state.place(model, u, init_t);
                    anchored.push(u);
                } else {
                    repair.push(u);
                }
            } else {
                pending.push(u);
            }
        }

        // If Depend constraints exist, retry deferred home-anchors once now that providers placed
        // later in `units` are present on their home scopes (still 0 moves).
        if !hit_budget && has_depend && !repair.is_empty() {
            let mut still_repair = Vec::with_capacity(repair.len());
            for (idx, u) in repair.into_iter().enumerate() {
                if max_evals.is_some_and(|me| evaluations >= me)
                    || ((idx & 255) == 0 && time_expired())
                {
                    hit_budget = true;
                    still_repair.push(u);
                    break;
                }
                if let Some(init_t) = model.initial_assignment[u]
                    && !model.drained[init_t]
                    && model.is_statically_eligible(u, init_t)
                    && state.fast_can_place(model, u, init_t)
                {
                    evaluations += 1;
                    state.place(model, u, init_t);
                    anchored.push(u);
                } else {
                    still_repair.push(u);
                }
            }
            repair = still_repair;
        }

        let mut cand_delta = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut cur_score = vec![0.0; num_tiers];

        // Phase 2: Feasibility Repair (`repair` first, then `pending`).
        if !hit_budget {
            for (step, u) in repair.into_iter().chain(pending).enumerate() {
                if max_evals.is_some_and(|me| evaluations >= me)
                    || ((step == 0 || (step & 255) == 0) && time_expired())
                {
                    hit_budget = true;
                    break;
                }
                let mut best_target: Option<usize> = None;
                let mut best_rescued: usize = 0;
                let elig = model.eligible_targets_for(u);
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
                                       best_rescued: &mut usize,
                                       best_score: &mut [f64],
                                       hit_budget: &mut bool|
                 -> bool {
                    if max_evals.is_some_and(|me| evaluations >= me) {
                        *hit_budget = true;
                        return false;
                    }
                    evaluations += 1;
                    if !state.fast_can_place(model, u, t) {
                        return true;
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
                    let rescued = if has_depend {
                        depend_rescued_count(model, state, u, t)
                    } else {
                        0
                    };
                    let is_better = match *best_target {
                        None => true,
                        Some(bt) => match rescued.cmp(best_rescued) {
                            Ordering::Greater => true,
                            Ordering::Less => false,
                            Ordering::Equal => match cmp_dense_lex(&cur_score, best_score) {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => t < bt,
                            },
                        },
                    };
                    if is_better {
                        *best_target = Some(t);
                        *best_rescued = rescued;
                        best_score.copy_from_slice(&cur_score);
                    }
                    true
                };

                if use_window {
                    if let Some(init_t) = model.initial_assignment[u]
                        && model.is_statically_eligible(u, init_t)
                    {
                        eval_target(
                            init_t,
                            state,
                            &mut best_target,
                            &mut best_rescued,
                            &mut best_score,
                            &mut hit_budget,
                        );
                    }
                    for &(aff_t, _) in &model.unit_affinity_sparse[u] {
                        if hit_budget {
                            break;
                        }
                        if model.is_statically_eligible(u, aff_t) {
                            eval_target(
                                aff_t,
                                state,
                                &mut best_target,
                                &mut best_rescued,
                                &mut best_score,
                                &mut hit_budget,
                            );
                        }
                    }
                    for k in 0..window_len {
                        if hit_budget {
                            break;
                        }
                        let t = elig[(offset + k * stride) % elig.len()];
                        eval_target(
                            t,
                            state,
                            &mut best_target,
                            &mut best_rescued,
                            &mut best_score,
                            &mut hit_budget,
                        );
                    }
                    let need_depend_scan =
                        has_depend && best_rescued == 0 && !state.depend_all_ok(model);
                    if !hit_budget && (best_target.is_none() || need_depend_scan) {
                        for &t in elig {
                            if !eval_target(
                                t,
                                state,
                                &mut best_target,
                                &mut best_rescued,
                                &mut best_score,
                                &mut hit_budget,
                            ) {
                                break;
                            }
                            if (!need_depend_scan && best_target.is_some())
                                || (need_depend_scan && best_rescued > 0)
                            {
                                break;
                            }
                        }
                    }
                } else {
                    for &t in elig {
                        if !eval_target(
                            t,
                            state,
                            &mut best_target,
                            &mut best_rescued,
                            &mut best_score,
                            &mut hit_budget,
                        ) {
                            break;
                        }
                    }
                }

                if model.splittable[u] {
                    evaluations += 1;
                    let split_opt = state.find_best_split(model, u);
                    let pick_split = match (best_target, &split_opt) {
                        (None, Some(_)) => true,
                        (Some(_), Some((parts, split_delta))) => {
                            if model.has_non_separable_goals {
                                state.place_split(model, u, parts.clone());
                                state.evaluate_dense(model, &mut cur_score);
                                state.unplace_split(model, u);
                            } else {
                                for k in 0..num_tiers {
                                    cur_score[k] = state.separable_scores[k] + split_delta[k];
                                }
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

                if hit_budget {
                    break;
                }
            }
        }

        // Phase 3: Global Benefit-Ranked Move Selection via Lazy Max-Heap.
        if !hit_budget
            && !anchored.is_empty()
            && !churn_globally_exhausted(model, state)
            && budget_exceeded(evaluations)
        {
            hit_budget = true;
        }
        if !hit_budget
            && !anchored.is_empty()
            && !churn_globally_exhausted(model, state)
        {
            let mut before_score = vec![0.0; num_tiers];
            let mut move_delta = vec![0.0; num_tiers];
            let mut best_delta = vec![0.0; num_tiers];
            let mut moved = vec![false; model.num_units()];
            let mut heap: BinaryHeap<RankedMove> = BinaryHeap::new();
            let mut version: u64 = 0;

            let mut evaluate_best_move = |u: usize,
                                          cur_t: usize,
                                          step_hint: usize,
                                          state: &mut AssignmentState,
                                          evaluations: &mut u64|
             -> Option<(MoveAction, Vec<f64>)> {
                if !can_unit_leave_home(model, state, u, cur_t) {
                    return None;
                }
                if model.has_non_separable_goals {
                    state.evaluate_dense(model, &mut before_score);
                } else {
                    before_score.copy_from_slice(&state.separable_scores);
                }

                state.unplace(model, u);

                let mut best_action: Option<MoveAction> = None;
                let mut best_atomic_t: Option<usize> = None;
                let elig = model.eligible_targets_for(u);
                let use_window = elig.len() > 512;
                let window_len = if use_window { 128 } else { elig.len() };
                let stride = if use_window {
                    (elig.len() / window_len).max(1)
                } else {
                    1
                };
                let offset = if use_window {
                    (step_hint * 17) % elig.len()
                } else {
                    0
                };

                let mut consider_atomic = |t: usize,
                                           state: &mut AssignmentState,
                                           evaluations: &mut u64,
                                           best_action: &mut Option<MoveAction>,
                                           best_atomic_t: &mut Option<usize>,
                                           best_delta: &mut [f64]| {
                    if t == cur_t {
                        return;
                    }
                    *evaluations += 1;
                    if !state.can_leave_scope(model, u, cur_t, t)
                        || !state.fast_can_place(model, u, t)
                    {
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
                    for k in 0..num_tiers {
                        move_delta[k] = cur_score[k] - before_score[k];
                    }
                    snap_delta_noise(&mut move_delta);
                    if !is_strictly_improving(&move_delta) {
                        return;
                    }
                    let is_better = match *best_atomic_t {
                        None => true,
                        Some(bt) => match cmp_dense_lex(&move_delta, best_delta) {
                            Ordering::Less => true,
                            Ordering::Greater => false,
                            Ordering::Equal => t < bt,
                        },
                    };
                    if is_better {
                        *best_atomic_t = Some(t);
                        *best_action = Some(MoveAction::Atomic(t));
                        best_delta.copy_from_slice(&move_delta);
                    }
                };

                if use_window {
                    for &(aff_t, _) in &model.unit_affinity_sparse[u] {
                        if model.is_statically_eligible(u, aff_t) {
                            consider_atomic(
                                aff_t,
                                state,
                                evaluations,
                                &mut best_action,
                                &mut best_atomic_t,
                                &mut best_delta,
                            );
                        }
                    }
                    for k in 0..window_len {
                        let t = elig[(offset + k * stride) % elig.len()];
                        consider_atomic(
                            t,
                            state,
                            evaluations,
                            &mut best_action,
                            &mut best_atomic_t,
                            &mut best_delta,
                        );
                    }
                } else {
                    for &t in elig {
                        consider_atomic(
                            t,
                            state,
                            evaluations,
                            &mut best_action,
                            &mut best_atomic_t,
                            &mut best_delta,
                        );
                    }
                }

                if model.splittable[u] {
                    *evaluations += 1;
                    if let Some((parts, split_delta)) = state.find_best_split(model, u) {
                        let dep_ok = if model.has_non_separable_goals
                            || !model.depend_table_sizes.is_empty()
                        {
                            state.place_split(model, u, parts.clone());
                            let ok =
                                model.depend_table_sizes.is_empty() || state.depend_all_ok(model);
                            if ok {
                                state.evaluate_dense(model, &mut cur_score);
                            }
                            state.unplace_split(model, u);
                            ok
                        } else {
                            for k in 0..num_tiers {
                                cur_score[k] = state.separable_scores[k] + split_delta[k];
                            }
                            true
                        };
                        if dep_ok {
                            for k in 0..num_tiers {
                                move_delta[k] = cur_score[k] - before_score[k];
                            }
                            snap_delta_noise(&mut move_delta);
                            if is_strictly_improving(&move_delta) {
                                let pick_split = match best_action {
                                    None => true,
                                    Some(_) => {
                                        cmp_dense_lex(&move_delta, &best_delta) == Ordering::Less
                                    }
                                };
                                if pick_split {
                                    best_action = Some(MoveAction::Split(parts));
                                    best_delta.copy_from_slice(&move_delta);
                                }
                            }
                        }
                    }
                }

                state.place(model, u, cur_t);
                best_action.map(|action| (action, best_delta.clone()))
            };

            // Initial global ranking pass over all anchored units.
            for (idx, &u) in anchored.iter().enumerate() {
                if (idx == 0 || (idx & 63) == 0 || max_evals.is_some())
                    && budget_exceeded(evaluations)
                {
                    hit_budget = true;
                    break;
                }
                let Some(cur_t) = state.unit_to_target[u] else {
                    continue;
                };
                if let Some((action, delta)) =
                    evaluate_best_move(u, cur_t, idx, state, &mut evaluations)
                {
                    heap.push(RankedMove {
                        u,
                        action,
                        delta,
                        version,
                    });
                }
            }

            // Bounded lazy re-evaluation loop: guarantees every committed move is freshly
            // verified strictly improving at the current state, while preventing O(K^2)
            // re-evaluations when many identical units share a hot target.
            let max_revals_per_commit: usize = if model.has_splittable_units { 8 } else { 24 };

            while !churn_globally_exhausted(model, state) && !heap.is_empty() {
                if budget_exceeded(evaluations) {
                    hit_budget = true;
                    break;
                }
                let mut best_fresh: Option<RankedMove> = None;
                let mut revals = 0usize;

                while let Some(top) = heap.peek() {
                    if let Some(bf) = &best_fresh
                        && cmp_dense_lex_total(&bf.delta, &top.delta) != Ordering::Greater
                    {
                        break;
                    }
                    if revals >= max_revals_per_commit && best_fresh.is_some() {
                        break;
                    }

                    let Some(entry) = heap.pop() else {
                        break;
                    };
                    if moved[entry.u] {
                        continue;
                    }
                    let Some(cur_t) = state.unit_to_target[entry.u] else {
                        continue;
                    };

                    if entry.version == version {
                        // Already freshly evaluated at the current state and was heap top.
                        if let Some(prev) = best_fresh.take() {
                            if cmp_dense_lex_total(&entry.delta, &prev.delta) == Ordering::Less {
                                heap.push(prev);
                                best_fresh = Some(entry);
                            } else {
                                heap.push(entry);
                                best_fresh = Some(prev);
                            }
                        } else {
                            best_fresh = Some(entry);
                        }
                        break;
                    }

                    if budget_exceeded(evaluations) {
                        hit_budget = true;
                        heap.push(entry);
                        break;
                    }

                    revals += 1;
                    if let Some((new_action, new_delta)) =
                        evaluate_best_move(entry.u, cur_t, version as usize, state, &mut evaluations)
                    {
                        let fresh = RankedMove {
                            u: entry.u,
                            action: new_action,
                            delta: new_delta,
                            version,
                        };
                        match &best_fresh {
                            None => best_fresh = Some(fresh),
                            Some(bf)
                                if cmp_dense_lex_total(&fresh.delta, &bf.delta)
                                    == Ordering::Less =>
                            {
                                if let Some(old_bf) = best_fresh.replace(fresh) {
                                    heap.push(old_bf);
                                }
                            }
                            Some(_) => {
                                heap.push(fresh);
                            }
                        }
                    }
                }

                let Some(winner) = best_fresh else {
                    break;
                };
                state.unplace(model, winner.u);
                match winner.action {
                    MoveAction::Atomic(dst) => state.place(model, winner.u, dst),
                    MoveAction::Split(parts) => state.place_split(model, winner.u, parts),
                }
                moved[winner.u] = true;
                version += 1;
            }
        }

        let decisions = if explain {
            units
                .iter()
                .map(|&u| {
                    let chosen = if let Some(t) = state.unit_to_target[u] {
                        Some(model.target_names[t].clone())
                    } else if let Some(parts) = state.unit_splits.get(&u) {
                        Some(
                            parts
                                .iter()
                                .map(|&(t, f)| format!("{}({:.2})", model.target_names[t], f))
                                .collect::<Vec<_>>()
                                .join("+"),
                        )
                    } else {
                        None
                    };
                    let candidates = if chosen.is_none() {
                        (0..model.num_targets())
                            .map(|t| CandidateReport {
                                target: model.target_names[t].clone(),
                                feasible: false,
                                score: None,
                                rejection_reasons: state.check_place(model, u, t),
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    UnitDecision {
                        unit: model.unit_names[u].clone(),
                        chosen,
                        candidates,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        (evaluations, decisions, hit_budget)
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

        let (evaluations, decisions, hit_budget) = Self::seed_state_with_budget(
            model,
            &mut state,
            units,
            explain,
            Some(&budget),
            Some(start),
        );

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

        let proved_optimal = !hit_budget
            && match first_u {
                None => true,
                Some(u) => {
                    unit_count == 1
                        && !model.splittable[u]
                        && model.eligible_targets_for(u).len() <= 512
                        && !(model.damping_min_improvement > 0.0 && model.num_tiers() > 1)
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        BalanceFormula, ConstraintSpec, GoalKind, GoalSpec, Problem, ResourceChurnLimit,
    };
    use crate::verifier::SolveStatus;

    /// Builds a skewed pre-assigned rebalance scenario with hard capacity (`1.0`),
    /// tier-0 `SoftCapacity` (`soft_ratio * cap`), and tier-1 `Balance::Squares`.
    fn build_skewed_rebalance_problem(
        num_targets: usize,
        num_units: usize,
        splittable: bool,
        max_total_moves: usize,
    ) -> Problem {
        let cap = 100.0_f64;
        let soft_cap = 75.0_f64;

        let mut builder = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..num_targets {
            builder = builder
                .target(format!("t{t:02}"))
                .capacity([("cpu", cap)])
                .done();
        }

        // Pack the first third of targets near 95-99% capacity (well above 75% soft cap),
        // the middle third around 60%, and the final third lightly loaded (~20%).
        let hot_targets = (num_targets / 3).max(1);
        let warm_targets = (num_targets / 3).max(1);
        let mut target_used = vec![0.0_f64; num_targets];
        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u64 = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };

        for u in 0..num_units {
            // Deterministic varied demands in [0.5, 4.5] scaled so total fleet load ~ 60%.
            let avg_dem = (0.58 * cap * num_targets as f64) / (num_units as f64);
            let factor = 0.4 + ((next_u64() % 120) as f64) / 100.0; // [0.4, 1.59]
            let dem = (avg_dem * factor).max(0.05);

            // Try to place on a hot target up to 98% hard cap, then warm up to 65%, else cool.
            let mut home = None;
            let start_hot = u % hot_targets;
            for off in 0..hot_targets {
                let t = (start_hot + off) % hot_targets;
                if target_used[t] + dem <= cap * 0.98 {
                    home = Some(t);
                    break;
                }
            }
            if home.is_none() {
                let start_warm = u % warm_targets;
                for off in 0..warm_targets {
                    let t = hot_targets + (start_warm + off) % warm_targets;
                    if t < num_targets && target_used[t] + dem <= cap * 0.65 {
                        home = Some(t);
                        break;
                    }
                }
            }
            if home.is_none() {
                let cool_start = hot_targets + warm_targets;
                let cool_len = num_targets.saturating_sub(cool_start).max(1);
                let start_cool = u % cool_len;
                for off in 0..cool_len {
                    let t = (cool_start + (start_cool + off) % cool_len).min(num_targets - 1);
                    if target_used[t] + dem <= cap * 0.98 {
                        home = Some(t);
                        break;
                    }
                }
            }
            let home_t = home.unwrap_or_else(|| {
                (0..num_targets)
                    .min_by(|&a, &b| target_used[a].total_cmp(&target_used[b]))
                    .unwrap()
            });
            target_used[home_t] += dem;

            builder = builder
                .unit(format!("u{u:04}"))
                .demand([("cpu", dem)])
                .assigned(format!("t{home_t:02}"))
                .splittable(splittable)
                .done();
        }

        let mut problem = builder
            .capacity_limit("cpu", 1.0)
            .max_churn(Some(max_total_moves), None)
            .goal(GoalSpec {
                kind: GoalKind::SoftCapacity {
                    resource: "cpu".to_string(),
                },
                priority: 0,
                weight: 1.0,
            })
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            .build();

        for target in problem.targets.values_mut() {
            target.soft_capacity.insert("cpu".to_string(), soft_cap);
        }
        problem
    }

    #[test]
    fn churn_rebalance_monotonic_and_full_placement_atomic_and_splittable() {
        let budgets = [0usize, 10, 50, 100, 200, 500];

        for splittable in [false, true] {
            let mut prev_score = None;
            let mut prev_tier0 = None;
            let mut zero_score = None;

            for &max_moves in &budgets {
                let problem = build_skewed_rebalance_problem(12, 600, splittable, max_moves);
                let sol = GreedyEngine
                    .solve(&problem, Budget::millis(5000).with_explanations(false))
                    .expect("compile/solve");

                assert_eq!(
                    sol.status,
                    SolveStatus::Feasible,
                    "splittable={splittable} max_moves={max_moves}: status={:?}",
                    sol.status
                );
                assert!(
                    sol.unassigned.is_empty(),
                    "splittable={splittable} max_moves={max_moves}: expected 0 unassigned, got {}",
                    sol.unassigned.len()
                );
                assert!(
                    sol.violations.is_empty(),
                    "splittable={splittable} max_moves={max_moves}: violations={:?}",
                    sol.violations
                );
                let moved_units: std::collections::BTreeSet<&str> = sol
                    .moves
                    .iter()
                    .filter(|m| m.from.is_some())
                    .map(|m| m.unit.as_str())
                    .collect();
                assert!(
                    moved_units.len() <= max_moves,
                    "splittable={splittable} max_moves={max_moves}: moved {} unique units > budget",
                    moved_units.len()
                );

                let tier0 = sol.objective.tiers.get(&0).copied().unwrap_or(0.0);
                if let Some(prev) = &prev_score {
                    assert_ne!(
                        sol.objective.cmp_lex(prev),
                        Ordering::Greater,
                        "non-monotonic objective (splittable={splittable}) at max_moves={max_moves}: {:?} > {:?}",
                        sol.objective,
                        prev
                    );
                }
                if let Some(pt0) = prev_tier0 {
                    assert!(
                        tier0 <= pt0 + 1e-6,
                        "non-monotonic SoftCapacity overage (splittable={splittable}) at max_moves={max_moves}: {tier0} > {pt0}"
                    );
                }
                if max_moves == 0 {
                    zero_score = Some(sol.objective.clone());
                    assert_eq!(moved_units.len(), 0);
                } else {
                    // Must strictly improve over 0-move baseline (budget spent on improving moves).
                    assert_eq!(
                        sol.objective.cmp_lex(zero_score.as_ref().unwrap()),
                        Ordering::Less,
                        "expected strict improvement over 0-move baseline at max_moves={max_moves} (splittable={splittable})"
                    );
                }
                prev_score = Some(sol.objective.clone());
                prev_tier0 = Some(tier0);
            }
        }
    }

    #[test]
    fn churn_rebalance_does_not_waste_budget_on_zero_benefit_moves() {
        // Already perfectly balanced fleet below soft capacity: 0 moves should be spent even
        // when max_total_moves = 50.
        let mut builder = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..4 {
            builder = builder
                .target(format!("t{t}"))
                .capacity([("cpu", 100.0)])
                .done();
        }
        for u in 0..16 {
            builder = builder
                .unit(format!("u{u:02}"))
                .demand([("cpu", 10.0)])
                .assigned(format!("t{}", u % 4))
                .done();
        }
        let mut problem = builder
            .capacity_limit("cpu", 1.0)
            .max_churn(Some(50), None)
            .goal(GoalSpec {
                kind: GoalKind::SoftCapacity {
                    resource: "cpu".to_string(),
                },
                priority: 0,
                weight: 1.0,
            })
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            .build();
        for target in problem.targets.values_mut() {
            target.soft_capacity.insert("cpu".to_string(), 80.0);
        }

        let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.unassigned.is_empty());
        assert!(sol.violations.is_empty());
        assert_eq!(
            sol.moves.len(),
            0,
            "expected 0 moves on already-balanced fleet, got {:?}",
            sol.moves
        );
    }

    #[test]
    fn churn_rebalance_repairs_drained_and_pending_before_voluntary_moves() {
        // t0 is drained (2 units must evacuate), u_pending is unassigned, t1 is hot (80/100),
        // t2 and t3 are cool (10/100). With max_total_moves = 2, all budget must go to evacuating
        // t0 (2 moves), leaving 0 moves for voluntary rebalancing, with 100% placement & 0 violations.
        let problem = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("cpu", 100.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 100.0)])
            .done()
            .target("t2")
            .capacity([("cpu", 100.0)])
            .done()
            .target("t3")
            .capacity([("cpu", 100.0)])
            .done()
            .unit("u_drain_1")
            .demand([("cpu", 10.0)])
            .assigned("t0")
            .done()
            .unit("u_drain_2")
            .demand([("cpu", 10.0)])
            .assigned("t0")
            .done()
            .unit("u_pending")
            .demand([("cpu", 15.0)])
            .done()
            .unit("u_hot_1")
            .demand([("cpu", 40.0)])
            .assigned("t1")
            .done()
            .unit("u_hot_2")
            .demand([("cpu", 40.0)])
            .assigned("t1")
            .done()
            .unit("u_cool_2")
            .demand([("cpu", 10.0)])
            .assigned("t2")
            .done()
            .unit("u_cool_3")
            .demand([("cpu", 10.0)])
            .assigned("t3")
            .done()
            .capacity_limit("cpu", 1.0)
            .drain(["t0"])
            .max_churn(Some(2), None)
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
            .build();

        let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.unassigned.is_empty(), "unassigned: {:?}", sol.unassigned);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let relocated = sol.moves.iter().filter(|m| m.from.is_some()).count();
        assert_eq!(relocated, 2);
        assert_ne!(sol.assignments["u_drain_1"], "t0");
        assert_ne!(sol.assignments["u_drain_2"], "t0");
        assert!(sol.assignments.contains_key("u_pending"));
    }

    #[test]
    fn churn_rebalance_respects_per_target_and_moved_resource_limits() {
        for splittable in [false, true] {
            let mut builder = Problem::builder().mode(SolveMode::Rebalance);
            for t in 0..4 {
                builder = builder
                    .target(format!("t{t}"))
                    .capacity([("cpu", 100.0)])
                    .done();
            }
            for u in 0..8 {
                builder = builder
                    .unit(format!("u{u}"))
                    .demand([("cpu", 10.0)])
                    .assigned("t0")
                    .splittable(splittable)
                    .done();
            }
            let problem = builder
                .capacity_limit("cpu", 1.0)
                .constraint(ConstraintSpec::MaxChurn {
                    max_total_moves: None,
                    max_moves_per_target: Some(2),
                    max_moved_resource: Some(ResourceChurnLimit {
                        resource: "cpu".to_string(),
                        max_absolute: 15.0,
                    }),
                })
                .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
                .build();

            let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();
            assert_eq!(sol.status, SolveStatus::Feasible);
            assert!(sol.unassigned.is_empty(), "unassigned: {:?}", sol.unassigned);
            assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
            assert!(
                !sol.moves.is_empty(),
                "expected at least 1 improving move within per-target & resource churn limits"
            );
        }
    }

    #[test]
    fn churn_rebalance_8k_units_36_targets_scale_and_monotonicity() {
        let mut prev_score = None;
        for max_moves in [0usize, 200, 500] {
            let problem = build_skewed_rebalance_problem(36, 8_000, false, max_moves);
            let compiled = CompiledModel::compile(problem).expect("compile");
            let t0 = Instant::now();
            let sol = GreedyEngine
                .solve_compiled(&compiled, Budget::millis(5000).with_explanations(false))
                .expect("solve");
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

            assert_eq!(sol.status, SolveStatus::Feasible);
            assert!(
                sol.unassigned.is_empty(),
                "8k x 36 max_moves={max_moves}: expected 0 unassigned, got {}",
                sol.unassigned.len()
            );
            assert!(
                sol.violations.is_empty(),
                "8k x 36 max_moves={max_moves}: violations={:?}",
                sol.violations
            );
            assert!(sol.moves.len() <= max_moves);
            if let Some(prev) = &prev_score {
                assert_ne!(
                    sol.objective.cmp_lex(prev),
                    Ordering::Greater,
                    "non-monotonic on 8k x 36 at max_moves={max_moves}"
                );
            }
            eprintln!(
                "[8k x 36] max_moves={max_moves}: moves={}, tier0={:.4}, tier1={:.4}, elapsed={elapsed_ms:.1}ms",
                sol.moves.len(),
                sol.objective.tiers.get(&0).copied().unwrap_or(0.0),
                sol.objective.tiers.get(&1).copied().unwrap_or(0.0),
            );
            prev_score = Some(sol.objective.clone());
        }
    }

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
    fn greedy_budget_expiry_never_reports_optimal_on_single_unit_max_churn() {
        let problem = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 2.0)])
            .assigned("t0")
            .prefer_target("t1", 50.0)
            .done()
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(1),
                max_moves_per_target: None,
                max_moved_resource: None,
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            })
            .build();

        let tight = Budget {
            max_evaluations: Some(1),
            ..Budget::default()
        };
        let sol = GreedyEngine.solve(&problem, tight).expect("solve");
        assert_ne!(
            sol.status,
            SolveStatus::Optimal,
            "budget-expired 1-unit MaxChurn run must NOT claim Optimal"
        );
    }

    #[test]
    fn greedy_rescues_pinned_depend_provider() {
        let problem = Problem::builder()
            .mode(SolveMode::PlacePending)
            .target("t_a")
            .capacity([("cpu", 10.0)])
            .scope("zone", "a")
            .done()
            .target("t_b")
            .capacity([("cpu", 10.0)])
            .scope("zone", "b")
            .done()
            .unit("app_pinned")
            .demand([("cpu", 2.0)])
            .group("role", "app")
            .assigned("t_a")
            .pinned(true)
            .done()
            .unit("db_movable")
            .demand([("cpu", 2.0)])
            .group("role", "db")
            .prefer_target("t_b", 100.0)
            .done()
            .constraint(cpu_cap_spec())
            .constraint(ConstraintSpec::Depend {
                group: "role".to_string(),
                scope: "zone".to_string(),
                dependencies: vec![("app".to_string(), "db".to_string())],
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            })
            .build();

        let sol = GreedyEngine.solve(&problem, Budget::default()).expect("solve");
        assert!(
            sol.violations.is_empty(),
            "Greedy must rescue pinned Depend provider: violations={:?}",
            sol.violations
        );
        assert_eq!(sol.assignments.get("db_movable").map(String::as_str), Some("t_a"));
    }

    #[test]
    fn greedy_splittable_non_separable_compares_full_objective() {
        // Non-separable goal `Balance::Max`: splitting a unit across two empty 10-cpu targets
        // yields max util 0.4 instead of atomic 0.8 (whereas separable score is 0.0 for both).
        let problem = Problem::builder()
            .mode(SolveMode::PlacePending)
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 8.0)])
            .splittable(true)
            .done()
            .constraint(cpu_cap_spec())
            .goal(GoalSpec::balance("cpu", BalanceFormula::Max).priority(0))
            .build();

        for explain in [false, true] {
            let sol = GreedyEngine
                .solve(&problem, Budget::default().with_explanations(explain))
                .expect("solve");
            assert!(sol.violations.is_empty(), "violations={:?}", sol.violations);
            assert!(
                sol.objective.tiers.get(&0).copied().unwrap_or(1.0) <= 0.55,
                "explain={explain}: expected split to reduce Balance::Max peak, got {:?}",
                sol.objective
            );
        }
    }
}
