use crate::compiled::{
    cmp_dense_lex, cmp_dense_lex_total, cmp_dense_lex_with_err, AssignmentState,
    CompiledConstraint, CompiledGoalKind, CompiledModel,
};
use crate::model::SolveMode;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{
    verify_and_build_solution_with_splits, CandidateReport, Explanation, Solution, SolveStats,
    SplitPart, UnitDecision,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashSet};
use std::time::Instant;

const EPSILON: f64 = 1e-9;
const WINDOW_THRESHOLD: usize = 512;
const WINDOW_LEN: usize = 128;
const FALLBACK_PREFERRED_CAP: usize = 8;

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

/// Lightweight budget tracker that enforces `max_evaluations` on every evaluation and
/// checks `max_duration` periodically to avoid per-evaluation clock syscall overhead.
struct GreedyBudget {
    max_evals: u64,
    deadline: Option<Instant>,
    hit: bool,
}

impl GreedyBudget {
    fn new(budget: Option<&Budget>, start: Option<Instant>) -> Self {
        let max_evals = budget
            .and_then(|b| b.max_evaluations)
            .unwrap_or(u64::MAX);
        let deadline = match (budget.and_then(|b| b.max_duration), start) {
            (Some(d), Some(t0)) => Some(t0 + d),
            _ => None,
        };
        let hit = max_evals == 0 || deadline.is_some_and(|dl| Instant::now() >= dl);
        Self {
            max_evals,
            deadline,
            hit,
        }
    }

    #[inline]
    fn check(&mut self, evals: u64) -> bool {
        if self.hit {
            return true;
        }
        if evals >= self.max_evals {
            self.hit = true;
            return true;
        }
        if (evals & 1023) == 0
            && let Some(dl) = self.deadline
            && Instant::now() >= dl
        {
            self.hit = true;
            return true;
        }
        false
    }

    #[inline]
    fn check_now(&mut self, evals: u64) -> bool {
        if self.hit {
            return true;
        }
        if evals >= self.max_evals {
            self.hit = true;
            return true;
        }
        if let Some(dl) = self.deadline
            && Instant::now() >= dl
        {
            self.hit = true;
            return true;
        }
        false
    }
}

struct SeedOutcome {
    evaluations: u64,
    decisions: Vec<UnitDecision>,
    single_unit_exhausted: bool,
    budget_hit: bool,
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

struct SingleUnitErrCtx {
    base_err: Vec<f64>,
    tier_single_exact: Vec<bool>,
    cur_err: Vec<f64>,
    best_err: Vec<f64>,
    before_err: Vec<f64>,
    non_finite: bool,
}

impl SingleUnitErrCtx {
    fn new(model: &CompiledModel, state: &AssignmentState) -> Self {
        let num_tiers = model.num_tiers();
        let mut base_err = vec![0.0; num_tiers];
        state.evaluate_dense_err_bound(model, &mut base_err);

        let mut tier_goal_count = vec![0usize; num_tiers];
        let mut tier_exact_kind = vec![true; num_tiers];
        for g in &model.goals {
            if g.weight <= 0.0 || g.tier_idx >= num_tiers {
                continue;
            }
            tier_goal_count[g.tier_idx] += 1;
            let exact_kind = (g.weight - 1.0).abs() == 0.0
                && matches!(
                    g.kind,
                    CompiledGoalKind::Affinity
                        | CompiledGoalKind::FixedCost
                        | CompiledGoalKind::LastResort { .. }
                        | CompiledGoalKind::ReserveSpecialized { .. }
                        | CompiledGoalKind::MinimizeMovement
                        | CompiledGoalKind::MovedResource { .. }
                        | CompiledGoalKind::DampingMoveCost { .. }
                        | CompiledGoalKind::Pack
                        | CompiledGoalKind::ConsistentHash {
                            key_ranks: Some(_),
                            ..
                        }
                );
            if !exact_kind {
                tier_exact_kind[g.tier_idx] = false;
            }
        }
        let mut base_score = vec![0.0; num_tiers];
        state.evaluate_dense(model, &mut base_score);
        let tier_single_exact = (0..num_tiers)
            .map(|k| {
                base_err[k] == 0.0
                    && base_score[k] == 0.0
                    && tier_goal_count[k] <= 1
                    && tier_exact_kind[k]
            })
            .collect();

        Self {
            base_err,
            tier_single_exact,
            cur_err: vec![0.0; num_tiers],
            best_err: vec![0.0; num_tiers],
            before_err: vec![0.0; num_tiers],
            non_finite: false,
        }
    }

    #[inline]
    fn refresh_base(&mut self, model: &CompiledModel, state: &AssignmentState) {
        state.evaluate_dense_err_bound(model, &mut self.base_err);
    }

    #[inline]
    fn fill_cur_err(&mut self, cur_score: &[f64], cand_delta: &[f64]) {
        if !cur_score.iter().all(|v| v.is_finite()) {
            self.non_finite = true;
        }
        for (k, error) in self.cur_err.iter_mut().enumerate() {
            if self.tier_single_exact[k] && self.base_err[k] == 0.0 {
                *error = 0.0;
            } else {
                let d = cand_delta.get(k).copied().unwrap_or(0.0).abs();
                *error = self.base_err[k] + 4.0 * f64::EPSILON * cur_score[k].abs().max(d);
            }
        }
    }

    #[inline]
    fn commit_best(&mut self) {
        self.best_err.copy_from_slice(&self.cur_err);
    }

    #[inline]
    fn cmp_cur_vs_best(&self, cur_score: &[f64], best_score: &[f64]) -> Ordering {
        cmp_dense_lex_with_err(cur_score, &self.cur_err, best_score, &self.best_err)
    }

    #[inline]
    fn cmp_cur_vs_before(&self, cur_score: &[f64], before_score: &[f64]) -> Ordering {
        cmp_dense_lex_with_err(cur_score, &self.cur_err, before_score, &self.before_err)
    }
}

#[inline]
fn select_better_candidate(
    t: usize,
    cur_score: &[f64],
    cand_delta: &[f64],
    best_target: &mut Option<usize>,
    best_score: &mut [f64],
    err_ctx: Option<&mut SingleUnitErrCtx>,
) {
    match err_ctx {
        Some(ctx) => {
            ctx.fill_cur_err(cur_score, cand_delta);
            let better = match *best_target {
                None => true,
                Some(bt) => match ctx.cmp_cur_vs_best(cur_score, best_score) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => t < bt,
                },
            };
            if better {
                *best_target = Some(t);
                best_score.copy_from_slice(cur_score);
                ctx.commit_best();
            }
        }
        None => {
            let better = match *best_target {
                None => true,
                Some(bt) => match cmp_dense_lex(cur_score, best_score) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => t < bt,
                },
            };
            if better {
                *best_target = Some(t);
                best_score.copy_from_slice(cur_score);
            }
        }
    }
}

#[inline]
fn advance_stamp(stamp: &mut u32, seen_stamp: &mut [u32]) {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        seen_stamp.fill(0);
        *stamp = 1;
    }
}

#[inline]
fn last_resort_penalties(model: &CompiledModel) -> Option<&[f64]> {
    model.goals.iter().find_map(|g| match &g.kind {
        CompiledGoalKind::LastResort { target_penalties } if g.weight > 0.0 => {
            Some(target_penalties.as_slice())
        }
        _ => None,
    })
}

/// Returns `true` when `LastResort` is active at Tier 0 with both primary (`penalty <= 0`) and
/// spillover (`penalty > 0`) targets, and total demand of `units` exceeds primary capacity either
/// on a single constrained resource or jointly via the superadditive `min_r` normalized mass test.
fn is_last_resort_overloaded(model: &CompiledModel, units: &[usize]) -> bool {
    if model.unit_target_demand.is_some() || model.num_resources() == 0 || units.is_empty() {
        return false;
    }
    let Some(lr_pen) = model.goals.iter().find_map(|g| match &g.kind {
        CompiledGoalKind::LastResort { target_penalties } if g.tier_idx == 0 && g.weight > 0.0 => {
            Some(target_penalties.as_slice())
        }
        _ => None,
    }) else {
        return false;
    };
    let nt = model.num_targets();
    let nr = model.num_resources();
    let mut primary_targets = Vec::new();
    let mut has_spillover = false;
    for (t, &penalty) in lr_pen[..nt].iter().enumerate() {
        if model.drained[t] {
            continue;
        }
        if penalty > EPSILON {
            has_spillover = true;
        } else {
            primary_targets.push(t);
        }
    }
    if primary_targets.is_empty() || !has_spillover {
        return false;
    }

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
    if con_res.is_empty() {
        return false;
    }

    let mut inv_mean_cap = vec![1.0_f64; nr];
    let pt_f = primary_targets.len() as f64;
    for &r in &con_res {
        let mut cap_sum = 0.0_f64;
        let mut all_finite = true;
        for &t in &primary_targets {
            let lim = eff_lim[t * nr + r];
            if lim.is_finite() {
                cap_sum += lim;
            } else {
                all_finite = false;
                break;
            }
        }
        if !all_finite {
            continue;
        }
        let dem_sum: f64 = units.iter().map(|&u| model.unit_demand[u * nr + r]).sum();
        if dem_sum > cap_sum + EPSILON {
            return true;
        }
        let mean_c = cap_sum / pt_f;
        if mean_c > EPSILON {
            inv_mean_cap[r] = 1.0 / mean_c;
        }
    }

    if con_res.len() >= 2 {
        let mut cap_min_sum = 0.0_f64;
        for &t in &primary_targets {
            let mut m = f64::INFINITY;
            for &r in &con_res {
                let lim = eff_lim[t * nr + r];
                if lim.is_finite() {
                    m = m.min(lim * inv_mean_cap[r]);
                }
            }
            if m.is_finite() {
                cap_min_sum += m;
            }
        }
        let mut dem_min_sum = 0.0_f64;
        for &u in units {
            let mut m = f64::INFINITY;
            for &r in &con_res {
                m = m.min(model.unit_demand[u * nr + r] * inv_mean_cap[r]);
            }
            if m.is_finite() {
                dem_min_sum += m;
            }
        }
        if dem_min_sum > cap_min_sum + EPSILON {
            return true;
        }
    }
    false
}

fn format_split_label(model: &CompiledModel, parts: &[(usize, f64)]) -> String {
    parts
        .iter()
        .map(|&(t, f)| format!("{}({:.2})", model.target_names[t], f))
        .collect::<Vec<_>>()
        .join("+")
}

/// Orders units for greedy placement:
/// - Without `Depend` constraints: priority desc -> MRV asc -> demand desc (or asc under Tier-0
///   `LastResort` primary-capacity overload to maximize admitted count per priority tier) -> name asc.
/// - With `Depend` constraints: propagates dependent priority to providers and places providers
///   before dependents (`dep_depth` asc) so dependency chains place in topological order.
fn sort_units_for_greedy(model: &CompiledModel, units: &mut [usize]) {
    let smallest_first = is_last_resort_overloaded(model, units);
    if model.depend_table_sizes.is_empty() {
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
                    if smallest_first {
                        dem_a.partial_cmp(&dem_b).unwrap_or(Ordering::Equal)
                    } else {
                        dem_b.partial_cmp(&dem_a).unwrap_or(Ordering::Equal)
                    }
                })
                .then_with(|| model.unit_names[a].cmp(&model.unit_names[b]))
        });
        return;
    }

    let depend_cis: Vec<usize> = model
        .non_quota_constraints
        .iter()
        .copied()
        .filter(|&ci| matches!(model.constraints[ci], CompiledConstraint::Depend { .. }))
        .collect();
    let max_iters: usize = depend_cis
        .iter()
        .map(|&ci| match &model.constraints[ci] {
            CompiledConstraint::Depend { deps_of, .. } => deps_of.len(),
            _ => 0,
        })
        .sum::<usize>()
        .clamp(1, 64);

    let mut unit_depth = vec![0usize; model.num_units()];
    let mut eff_priority = model.unit_priority.clone();

    for _ in 0..max_iters {
        let mut changed = false;
        for &ci in &depend_cis {
            if let CompiledConstraint::Depend {
                unit_group_id,
                deps_of,
                rev_deps_of,
                ..
            } = &model.constraints[ci]
            {
                let ng = deps_of.len();
                let mut group_present = vec![false; ng];
                let mut group_max_depth = vec![0usize; ng];
                let mut group_max_prio = vec![i32::MIN; ng];
                for &u in units.iter() {
                    if let Some(g) = unit_group_id[u] {
                        group_present[g] = true;
                        group_max_depth[g] = group_max_depth[g].max(unit_depth[u]);
                        group_max_prio[g] = group_max_prio[g].max(eff_priority[u]);
                    }
                }
                for &u in units.iter() {
                    if let Some(g) = unit_group_id[u] {
                        for &dep_g in &deps_of[g] {
                            if group_present[dep_g] {
                                let cand = group_max_depth[dep_g].saturating_add(1);
                                if cand > unit_depth[u] {
                                    unit_depth[u] = cand;
                                    changed = true;
                                }
                            }
                        }
                        for &rev_g in &rev_deps_of[g] {
                            if group_present[rev_g] {
                                let cand_p = group_max_prio[rev_g];
                                if cand_p > eff_priority[u] {
                                    eff_priority[u] = cand_p;
                                    changed = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    units.sort_by(|&a, &b| {
        eff_priority[b]
            .cmp(&eff_priority[a])
            .then_with(|| unit_depth[a].cmp(&unit_depth[b]))
            .then_with(|| model.unit_priority[b].cmp(&model.unit_priority[a]))
            .then_with(|| {
                model
                    .eligible_targets_for(a)
                    .len()
                    .cmp(&model.eligible_targets_for(b).len())
            })
            .then_with(|| {
                let dem_a = model.sort_demand(a);
                let dem_b = model.sort_demand(b);
                if smallest_first {
                    dem_a.partial_cmp(&dem_b).unwrap_or(Ordering::Equal)
                } else {
                    dem_b.partial_cmp(&dem_a).unwrap_or(Ordering::Equal)
                }
            })
            .then_with(|| model.unit_names[a].cmp(&model.unit_names[b]))
    });
}

fn sort_candidate_reports(candidates: &mut [CandidateReport]) {
    candidates.sort_by(|a, b| match (&a.score, &b.score) {
        (Some(sa), Some(sb)) => sa.cmp_lex_total(sb).then_with(|| a.target.cmp(&b.target)),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => a.target.cmp(&b.target),
    });
}

/// Evaluates `state` after temporarily placing `u` on `t` (using `evaluate_dense` when
/// non-separable goals are active, or `O(D)` incremental delta otherwise).
#[inline]
fn eval_atomic_score(
    model: &CompiledModel,
    state: &mut AssignmentState,
    u: usize,
    t: usize,
    cand_delta: &mut [f64],
    cur_score: &mut [f64],
) {
    if model.has_non_separable_goals {
        state.place(model, u, t);
        state.evaluate_dense(model, cur_score);
        state.unplace(model, u);
    } else {
        state.delta_place_separable(model, u, t, cand_delta);
        for ((c, &s), &d) in cur_score
            .iter_mut()
            .zip(state.separable_scores.iter())
            .zip(cand_delta.iter())
        {
            *c = s + d;
        }
    }
}

/// Places a splittable unit `u` by comparing `find_best_split` against `best_target` using exact
/// scoring (including non-separable goals and nonlinear shared soft `QuotaOverage`).
/// Returns `Some(true)` if placed as split, `Some(false)` if placed atomically, `None` if unplaced.
fn place_unit_with_optional_split(
    model: &CompiledModel,
    state: &mut AssignmentState,
    u: usize,
    best_target: Option<usize>,
    best_score: &[f64],
    cur_score: &mut [f64],
    try_split: bool,
) -> Option<bool> {
    if model.splittable[u]
        && try_split
        && let Some((parts, split_delta)) = state.find_best_split(model, u)
    {
        match best_target {
            None => {
                state.place_split(model, u, parts);
                return Some(true);
            }
            Some(bt) => {
                if model.has_non_separable_goals || model.num_quotas > 0 {
                    state.place_split(model, u, parts);
                    state.evaluate_dense(model, cur_score);
                    if cmp_dense_lex(cur_score, best_score) == Ordering::Less {
                        return Some(true);
                    }
                    state.unplace_split(model, u);
                    state.place(model, u, bt);
                    return Some(false);
                }
                for ((c, &s), &d) in cur_score
                    .iter_mut()
                    .zip(state.separable_scores.iter())
                    .zip(split_delta.iter())
                {
                    *c = s + d;
                }
                if cmp_dense_lex(cur_score, best_score) == Ordering::Less {
                    state.place_split(model, u, parts);
                    return Some(true);
                }
                state.place(model, u, bt);
                return Some(false);
            }
        }
    }
    if let Some(t) = best_target {
        state.place(model, u, t);
        Some(false)
    } else {
        None
    }
}

/// Builds accurate per-target candidate reports for `u` against the finalized `state` in
/// churn-rebalance mode, temporarily unplacing `u` if placed so both placed and unplaced units
/// report true feasibility, scores, and rejection reasons. Honors `gb` / `evaluations`, samples
/// at most `WINDOW_LEN` (128) targets when `num_targets > WINDOW_THRESHOLD`, and checks
/// unit-specific `can_leave_scope` + outgoing `Depend` rather than global `depend_all_ok`.
fn build_churn_rebalance_decision(
    model: &CompiledModel,
    state: &mut AssignmentState,
    u: usize,
    step_hint: usize,
    scores: (&mut [f64], &mut [f64]),
    evaluations: &mut u64,
    gb: &mut GreedyBudget,
) -> UnitDecision {
    let (cand_delta, cur_score) = scores;
    let num_targets = model.num_targets();
    let sampled_targets: Option<Vec<usize>> = if num_targets > WINDOW_THRESHOLD {
        let mut targets = Vec::with_capacity(WINDOW_LEN);
        let mut seen = HashSet::with_capacity(WINDOW_LEN);
        if let Some(cur_t) = state.unit_to_target[u]
            && seen.insert(cur_t)
        {
            targets.push(cur_t);
        } else if let Some(parts) = state.unit_splits.get(&u) {
            for &(pt, _) in parts {
                if targets.len() < WINDOW_LEN && seen.insert(pt) {
                    targets.push(pt);
                }
            }
        }
        if let Some(init_t) = model.initial_assignment[u]
            && targets.len() < WINDOW_LEN
            && seen.insert(init_t)
        {
            targets.push(init_t);
        }
        let stride = (num_targets / WINDOW_LEN).max(1);
        let offset = (step_hint * 17) % num_targets;
        for k in 0..num_targets {
            if targets.len() >= WINDOW_LEN {
                break;
            }
            let t = (offset + k * stride) % num_targets;
            if seen.insert(t) {
                targets.push(t);
            }
        }
        if targets.len() < WINDOW_LEN {
            for k in 0..num_targets {
                if targets.len() >= WINDOW_LEN {
                    break;
                }
                let t = (offset + k) % num_targets;
                if seen.insert(t) {
                    targets.push(t);
                }
            }
        }
        Some(targets)
    } else {
        None
    };

    let mut candidates = Vec::with_capacity(sampled_targets.as_ref().map_or(num_targets, Vec::len));

    let eval_one = |t: usize,
                    state: &mut AssignmentState,
                    candidates: &mut Vec<CandidateReport>,
                    cand_delta: &mut [f64],
                    cur_score: &mut [f64],
                    evaluations: &mut u64,
                    gb: &mut GreedyBudget,
                    extra_depend_check: &dyn Fn(&AssignmentState, usize) -> bool|
     -> bool {
        if gb.check(*evaluations) {
            return false;
        }
        *evaluations += 1;
        let mut reasons = state.check_place(model, u, t);
        if !extra_depend_check(state, t) {
            reasons.push(
                "depend violated: moving unit leaves dependent without required provider"
                    .to_string(),
            );
        }
        if reasons.is_empty() {
            eval_atomic_score(model, state, u, t, cand_delta, cur_score);
            candidates.push(CandidateReport {
                target: model.target_names[t].clone(),
                feasible: true,
                score: Some(model.dense_to_tiered(cur_score)),
                rejection_reasons: Vec::new(),
            });
        } else {
            candidates.push(CandidateReport {
                target: model.target_names[t].clone(),
                feasible: false,
                score: None,
                rejection_reasons: reasons,
            });
        }
        true
    };

    if let Some(cur_t) = state.unit_to_target[u] {
        state.unplace(model, u);
        let dep_check = |st: &AssignmentState, t: usize| st.can_leave_scope(model, u, cur_t, t);
        if let Some(ref targets) = sampled_targets {
            for &t in targets {
                if !eval_one(
                    t,
                    state,
                    &mut candidates,
                    cand_delta,
                    cur_score,
                    evaluations,
                    gb,
                    &dep_check,
                ) {
                    break;
                }
            }
        } else {
            for t in 0..num_targets {
                if !eval_one(
                    t,
                    state,
                    &mut candidates,
                    cand_delta,
                    cur_score,
                    evaluations,
                    gb,
                    &dep_check,
                ) {
                    break;
                }
            }
        }
        state.place(model, u, cur_t);
        sort_candidate_reports(&mut candidates);
        UnitDecision {
            unit: model.unit_names[u].clone(),
            chosen: Some(model.target_names[cur_t].clone()),
            candidates,
        }
    } else if let Some(parts) = state.unplace_split(model, u) {
        let label = format_split_label(model, &parts);
        let dep_check = |st: &AssignmentState, t: usize| {
            model.depend_table_sizes.is_empty()
                || parts
                    .iter()
                    .all(|&(from_t, _)| st.can_leave_scope(model, u, from_t, t))
        };
        if let Some(ref targets) = sampled_targets {
            for &t in targets {
                if !eval_one(
                    t,
                    state,
                    &mut candidates,
                    cand_delta,
                    cur_score,
                    evaluations,
                    gb,
                    &dep_check,
                ) {
                    break;
                }
            }
        } else {
            for t in 0..num_targets {
                if !eval_one(
                    t,
                    state,
                    &mut candidates,
                    cand_delta,
                    cur_score,
                    evaluations,
                    gb,
                    &dep_check,
                ) {
                    break;
                }
            }
        }
        state.place_split(model, u, parts);
        sort_candidate_reports(&mut candidates);
        UnitDecision {
            unit: model.unit_names[u].clone(),
            chosen: Some(label),
            candidates,
        }
    } else {
        let dep_check = |_: &AssignmentState, _: usize| true;
        if let Some(ref targets) = sampled_targets {
            for &t in targets {
                if !eval_one(
                    t,
                    state,
                    &mut candidates,
                    cand_delta,
                    cur_score,
                    evaluations,
                    gb,
                    &dep_check,
                ) {
                    break;
                }
            }
        } else {
            for t in 0..num_targets {
                if !eval_one(
                    t,
                    state,
                    &mut candidates,
                    cand_delta,
                    cur_score,
                    evaluations,
                    gb,
                    &dep_check,
                ) {
                    break;
                }
            }
        }
        sort_candidate_reports(&mut candidates);
        UnitDecision {
            unit: model.unit_names[u].clone(),
            chosen: None,
            candidates,
        }
    }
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

/// Fast greedy placement engine with Priority-first + Minimum Remaining Values (MRV) ordering,
/// dependency-aware topological ordering when `Depend` constraints exist, and zero-allocation
/// $O(D)$ incremental scoring.
///
/// Places highest-priority units first (so high-priority projects claim scarce pools like `macos`
/// under overload), breaking ties by fewest eligible targets (MRV) and highest demand.
#[derive(Clone, Debug, Default)]
pub struct GreedyEngine;

impl GreedyEngine {
    /// Runs greedy placement honoring an optional [`Budget`] and start [`Instant`], returning
    /// `(evaluations, decisions, placement_budget_hit)`.
    pub(crate) fn seed_state_with_budget(
        model: &CompiledModel,
        state: &mut AssignmentState,
        units: Vec<usize>,
        explain: bool,
        budget: Option<&Budget>,
        start: Option<Instant>,
    ) -> (u64, Vec<UnitDecision>, bool) {
        let outcome = Self::seed_state_inner(model, state, units, explain, budget, start);
        (outcome.evaluations, outcome.decisions, outcome.budget_hit)
    }

    fn seed_state_inner(
        model: &CompiledModel,
        state: &mut AssignmentState,
        mut units: Vec<usize>,
        explain: bool,
        budget: Option<&Budget>,
        start: Option<Instant>,
    ) -> SeedOutcome {
        let unit_count = units.len();
        if unit_count == 0 {
            return SeedOutcome {
                evaluations: 0,
                decisions: Vec::new(),
                single_unit_exhausted: true,
                budget_hit: false,
            };
        }

        sort_units_for_greedy(model, &mut units);

        // In Rebalance mode with active MaxChurn constraints and pre-assigned units, anchor
        // feasible units on their home targets at 0 moves first, repair displaced/pending units,
        // then spend remaining churn budget in descending global marginal benefit order.
        if model.mode == SolveMode::Rebalance
            && !model.churn_constraints.is_empty()
            && units.iter().any(|&u| model.initial_assignment[u].is_some())
        {
            return Self::seed_state_churn_rebalance(model, state, units, explain, budget, start);
        }

        let first_u = units[0];
        let num_tiers = model.num_tiers();
        let has_depend = !model.depend_table_sizes.is_empty();
        let mut err_ctx = (unit_count == 1).then(|| SingleUnitErrCtx::new(model, state));
        let lr_penalties = last_resort_penalties(model);
        let mut gb = GreedyBudget::new(budget, start);
        let mut evaluations: u64 = 0;
        let mut used_sampling = false;
        let mut decisions = if explain {
            Vec::with_capacity(units.len())
        } else {
            Vec::new()
        };
        let mut decision_slots = if explain && has_depend {
            vec![usize::MAX; model.num_units()]
        } else {
            Vec::new()
        };
        let mut cand_delta = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut cur_score = vec![0.0; num_tiers];
        // Reusable stamp table for zero-allocation identical target deduplication on >512 targets
        // across both `explain == true` and `explain == false`.
        let mut seen_stamp: Vec<u32> = if model.num_targets() > WINDOW_THRESHOLD {
            vec![0u32; model.num_targets()]
        } else {
            Vec::new()
        };
        let mut current_stamp: u32 = 0;

        let mut pass_units = units;
        let mut deferred: Vec<usize> = Vec::new();
        let mut step_counter = 0usize;

        loop {
            let mut placed_in_pass = 0usize;
            deferred.clear();

            for u in pass_units.drain(..) {
                if (step_counter & 63) == 0 {
                    gb.check_now(evaluations);
                }
                if gb.hit {
                    break;
                }
                let step = step_counter;
                step_counter += 1;

                let mut best_target: Option<usize> = None;
                let elig = model.eligible_targets_for(u);
                let use_window = elig.len() > WINDOW_THRESHOLD;
                if use_window {
                    used_sampling = true;
                    advance_stamp(&mut current_stamp, &mut seen_stamp);
                }
                let window_len = if use_window { WINDOW_LEN } else { elig.len() };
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

                if explain {
                    let mut candidates = Vec::with_capacity(if use_window {
                        window_len + 16
                    } else {
                        model.num_targets()
                    });

                    if !use_window {
                        for t in 0..model.num_targets() {
                            if !model.is_statically_eligible(u, t) {
                                // Report static/dynamic rejection reasons without consuming
                                // dynamic evaluations so explain=true matches explain=false.
                                let reasons = state.check_place(model, u, t);
                                candidates.push(CandidateReport {
                                    target: model.target_names[t].clone(),
                                    feasible: false,
                                    score: None,
                                    rejection_reasons: reasons,
                                });
                                continue;
                            }
                            if gb.check(evaluations) {
                                break;
                            }
                            evaluations += 1;
                            let mut reasons = state.check_place(model, u, t);
                            if unit_count == 1
                                && has_depend
                                && !state.depend_ok_if_placed(model, u, t)
                            {
                                reasons.push(
                                    "depend violated: placing unit here leaves a dependent group without its required provider"
                                        .to_string(),
                                );
                            }
                            if !reasons.is_empty() {
                                candidates.push(CandidateReport {
                                    target: model.target_names[t].clone(),
                                    feasible: false,
                                    score: None,
                                    rejection_reasons: reasons,
                                });
                                continue;
                            }

                            eval_atomic_score(model, state, u, t, &mut cand_delta, &mut cur_score);

                            select_better_candidate(
                                t,
                                &cur_score,
                                &cand_delta,
                                &mut best_target,
                                &mut best_score,
                                err_ctx.as_mut(),
                            );

                            candidates.push(CandidateReport {
                                target: model.target_names[t].clone(),
                                feasible: true,
                                score: Some(model.dense_to_tiered(&cur_score)),
                                rejection_reasons: Vec::new(),
                            });
                        }
                    } else {
                        // Use the exact same candidate window, deduplication stamp, and fallback
                        // policy as the fast path so `--explain` on >512 targets has zero observer
                        // effect on evaluations or assignments.
                        let mut eval_explain = |t: usize,
                                                state: &mut AssignmentState,
                                                best_target: &mut Option<usize>,
                                                best_score: &mut [f64],
                                                gb: &mut GreedyBudget|
                         -> Option<bool> {
                            if seen_stamp[t] == current_stamp {
                                return Some(false);
                            }
                            seen_stamp[t] = current_stamp;
                            if gb.check(evaluations) {
                                return None;
                            }
                            evaluations += 1;
                            let mut reasons = state.check_place(model, u, t);
                            if unit_count == 1
                                && has_depend
                                && !state.depend_ok_if_placed(model, u, t)
                            {
                                reasons.push(
                                    "depend violated: placing unit here leaves a dependent group without its required provider"
                                        .to_string(),
                                );
                            }
                            if !reasons.is_empty() {
                                candidates.push(CandidateReport {
                                    target: model.target_names[t].clone(),
                                    feasible: false,
                                    score: None,
                                    rejection_reasons: reasons,
                                });
                                return Some(false);
                            }
                            eval_atomic_score(model, state, u, t, &mut cand_delta, &mut cur_score);
                            select_better_candidate(
                                t,
                                &cur_score,
                                &cand_delta,
                                best_target,
                                best_score,
                                err_ctx.as_mut(),
                            );
                            candidates.push(CandidateReport {
                                target: model.target_names[t].clone(),
                                feasible: true,
                                score: Some(model.dense_to_tiered(&cur_score)),
                                rejection_reasons: Vec::new(),
                            });
                            Some(true)
                        };

                        let mut stopped = false;
                        if let Some(init_t) = model.initial_assignment[u]
                            && model.is_statically_eligible(u, init_t)
                            && eval_explain(init_t, state, &mut best_target, &mut best_score, &mut gb)
                                .is_none()
                        {
                            stopped = true;
                        }
                        if !stopped
                            && !model.for_each_preferred_target(
                                u,
                                window_len.min(64),
                                offset,
                                stride,
                                |aff_t| {
                                    !model.is_statically_eligible(u, aff_t)
                                        || eval_explain(
                                            aff_t,
                                            state,
                                            &mut best_target,
                                            &mut best_score,
                                            &mut gb,
                                        )
                                        .is_some()
                                },
                            )
                        {
                            stopped = true;
                        }
                        if !stopped {
                            for k in 0..window_len {
                                let t = elig[(offset + k * stride) % elig.len()];
                                if eval_explain(t, state, &mut best_target, &mut best_score, &mut gb)
                                    .is_none()
                                {
                                    stopped = true;
                                    break;
                                }
                            }
                        }
                        if !stopped && best_target.is_none() {
                            let mut preferred_found = 0usize;
                            for i in 0..elig.len() {
                                let t = elig[(offset + i) % elig.len()];
                                match eval_explain(
                                    t,
                                    state,
                                    &mut best_target,
                                    &mut best_score,
                                    &mut gb,
                                ) {
                                    None => break,
                                    Some(true) => {
                                        if lr_penalties.is_none_or(|p| p[t] <= EPSILON) {
                                            preferred_found += 1;
                                            if preferred_found >= FALLBACK_PREFERRED_CAP {
                                                break;
                                            }
                                        }
                                    }
                                    Some(false) => {}
                                }
                            }
                        }
                    }

                    sort_candidate_reports(&mut candidates);

                    let try_split = model.splittable[u] && !gb.check(evaluations);
                    if try_split {
                        evaluations += 1;
                    }
                    let placed_kind = place_unit_with_optional_split(
                        model,
                        state,
                        u,
                        best_target,
                        &best_score,
                        &mut cur_score,
                        try_split,
                    );
                    let chosen = match placed_kind {
                        Some(true) => {
                            placed_in_pass += 1;
                            state
                                .unit_splits
                                .get(&u)
                                .map(|parts| format_split_label(model, parts))
                        }
                        Some(false) => {
                            placed_in_pass += 1;
                            state.unit_to_target[u].map(|t| model.target_names[t].clone())
                        }
                        None => {
                            if has_depend {
                                deferred.push(u);
                            }
                            None
                        }
                    };
                    let decision = UnitDecision {
                        unit: model.unit_names[u].clone(),
                        chosen,
                        candidates,
                    };
                    if has_depend {
                        let slot = decision_slots[u];
                        if slot == usize::MAX {
                            decision_slots[u] = decisions.len();
                            decisions.push(decision);
                        } else {
                            decisions[slot] = decision;
                        }
                    } else {
                        decisions.push(decision);
                    }
                } else {
                    // Fast zero-allocation path: iterate only over statically eligible targets.
                    let mut eval_target = |t: usize,
                                           state: &mut AssignmentState,
                                           best_target: &mut Option<usize>,
                                           best_score: &mut [f64],
                                           gb: &mut GreedyBudget|
                     -> Option<bool> {
                        if use_window {
                            if seen_stamp[t] == current_stamp {
                                return Some(false);
                            }
                            seen_stamp[t] = current_stamp;
                        }
                        if gb.check(evaluations) {
                            return None;
                        }
                        evaluations += 1;
                        if !state.fast_can_place(model, u, t)
                            || (unit_count == 1
                                && has_depend
                                && !state.depend_ok_if_placed(model, u, t))
                        {
                            return Some(false);
                        }
                        eval_atomic_score(model, state, u, t, &mut cand_delta, &mut cur_score);

                        select_better_candidate(
                            t,
                            &cur_score,
                            &cand_delta,
                            best_target,
                            best_score,
                            err_ctx.as_mut(),
                        );
                        Some(true)
                    };

                    if use_window {
                        let mut stopped = false;
                        // Always check sparse affinity targets and initial target first.
                        if let Some(init_t) = model.initial_assignment[u]
                            && model.is_statically_eligible(u, init_t)
                            && eval_target(init_t, state, &mut best_target, &mut best_score, &mut gb)
                                .is_none()
                        {
                            stopped = true;
                        }
                        if !stopped
                            && !model.for_each_preferred_target(
                                u,
                                window_len.min(64),
                                offset,
                                stride,
                                |aff_t| {
                                    !model.is_statically_eligible(u, aff_t)
                                        || eval_target(
                                            aff_t,
                                            state,
                                            &mut best_target,
                                            &mut best_score,
                                            &mut gb,
                                        )
                                        .is_some()
                                },
                            )
                        {
                            stopped = true;
                        }
                        if !stopped {
                            for k in 0..window_len {
                                let t = elig[(offset + k * stride) % elig.len()];
                                if eval_target(t, state, &mut best_target, &mut best_score, &mut gb)
                                    .is_none()
                                {
                                    stopped = true;
                                    break;
                                }
                            }
                        }
                        // If the sampled window was saturated, scan remaining eligible targets
                        // without breaking prematurely on a LastResort target when Primary targets
                        // remain available.
                        if !stopped && best_target.is_none() {
                            let mut preferred_found = 0usize;
                            for i in 0..elig.len() {
                                let t = elig[(offset + i) % elig.len()];
                                match eval_target(
                                    t,
                                    state,
                                    &mut best_target,
                                    &mut best_score,
                                    &mut gb,
                                ) {
                                    None => break,
                                    Some(true) => {
                                        if lr_penalties.is_none_or(|p| p[t] <= EPSILON) {
                                            preferred_found += 1;
                                            if preferred_found >= FALLBACK_PREFERRED_CAP {
                                                break;
                                            }
                                        }
                                    }
                                    Some(false) => {}
                                }
                            }
                        }
                    } else {
                        for &t in elig {
                            if eval_target(t, state, &mut best_target, &mut best_score, &mut gb)
                                .is_none()
                            {
                                break;
                            }
                        }
                    }

                    let try_split = model.splittable[u] && !gb.check(evaluations);
                    if try_split {
                        evaluations += 1;
                    }
                    let placed_kind = place_unit_with_optional_split(
                        model,
                        state,
                        u,
                        best_target,
                        &best_score,
                        &mut cur_score,
                        try_split,
                    );
                    if placed_kind.is_some() {
                        placed_in_pass += 1;
                    } else if has_depend {
                        deferred.push(u);
                    }
                }
            }

            if !has_depend || deferred.is_empty() || placed_in_pass == 0 || gb.hit {
                break;
            }
            std::mem::swap(&mut pass_units, &mut deferred);
        }

        let single_unit_exhausted = unit_count == 1
            && !model.splittable[first_u]
            && !used_sampling
            && !gb.hit
            && (!has_depend || state.depend_all_ok(model))
            && err_ctx.as_ref().is_none_or(|c| !c.non_finite);

        SeedOutcome {
            evaluations,
            decisions,
            single_unit_exhausted,
            budget_hit: gb.hit,
        }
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
    ) -> SeedOutcome {
        let unit_count = units.len();
        let first_u = units[0];
        let num_tiers = model.num_tiers();
        let has_depend = !model.depend_table_sizes.is_empty();
        let mut err_ctx = (unit_count == 1).then(|| SingleUnitErrCtx::new(model, state));
        let lr_penalties = last_resort_penalties(model);
        let mut gb = GreedyBudget::new(budget, start);
        let mut evaluations: u64 = 0;
        let mut used_sampling = false;
        let mut seen_stamp: Vec<u32> = if model.num_targets() > WINDOW_THRESHOLD {
            vec![0u32; model.num_targets()]
        } else {
            Vec::new()
        };
        let mut current_stamp: u32 = 0;

        let mut anchored: Vec<usize> = Vec::with_capacity(units.len());
        let mut repair: Vec<usize> = Vec::new();
        let mut pending: Vec<usize> = Vec::new();

        // Phase 1: Home-Anchor (0 moves spent).
        for &u in &units {
            if let Some(init_t) = model.initial_assignment[u] {
                if gb.check(evaluations) {
                    repair.push(u);
                    continue;
                }
                evaluations += 1;
                if !model.drained[init_t]
                    && model.is_statically_eligible(u, init_t)
                    && state.fast_can_place(model, u, init_t)
                    && (unit_count != 1 || !has_depend || state.depend_ok_if_placed(model, u, init_t))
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

        // If Depend constraints exist, retry deferred home-anchors in a fixed-point loop until no
        // further unit anchors (handles multi-level dependency chains like a -> b -> c -> d at 0 moves).
        if has_depend && !repair.is_empty() && !gb.hit {
            let mut progress = true;
            while progress && !repair.is_empty() && !gb.hit {
                progress = false;
                let mut still_repair = Vec::with_capacity(repair.len());
                for u in repair {
                    if gb.check(evaluations) {
                        still_repair.push(u);
                        continue;
                    }
                    if let Some(init_t) = model.initial_assignment[u]
                        && !model.drained[init_t]
                        && model.is_statically_eligible(u, init_t)
                    {
                        evaluations += 1;
                        if state.fast_can_place(model, u, init_t)
                            && (unit_count != 1
                                || !has_depend
                                || state.depend_ok_if_placed(model, u, init_t))
                        {
                            state.place(model, u, init_t);
                            anchored.push(u);
                            progress = true;
                            continue;
                        }
                    }
                    still_repair.push(u);
                }
                repair = still_repair;
            }
        }

        let mut cand_delta = vec![0.0; num_tiers];
        let mut best_score = vec![0.0; num_tiers];
        let mut cur_score = vec![0.0; num_tiers];

        // Phase 2: Feasibility Repair (`repair` first, then `pending`), with fixed-point retry
        // when `Depend` constraints are active.
        let mut phase2_units: Vec<usize> = repair.into_iter().chain(pending).collect();
        let mut phase2_deferred: Vec<usize> = Vec::new();
        let mut phase2_step = 0usize;

        while !phase2_units.is_empty() && !gb.hit {
            let mut placed_in_pass = 0usize;
            phase2_deferred.clear();

            for u in phase2_units.drain(..) {
                if (phase2_step & 63) == 0 {
                    gb.check_now(evaluations);
                }
                if gb.hit {
                    break;
                }
                let step = phase2_step;
                phase2_step += 1;

                let mut best_target: Option<usize> = None;
                let elig = model.eligible_targets_for(u);
                let use_window = elig.len() > WINDOW_THRESHOLD;
                if use_window {
                    used_sampling = true;
                    advance_stamp(&mut current_stamp, &mut seen_stamp);
                }
                let window_len = if use_window { WINDOW_LEN } else { elig.len() };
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
                                       best_score: &mut [f64],
                                       gb: &mut GreedyBudget|
                 -> Option<bool> {
                    if use_window {
                        if seen_stamp[t] == current_stamp {
                            return Some(false);
                        }
                        seen_stamp[t] = current_stamp;
                    }
                    if gb.check(evaluations) {
                        return None;
                    }
                    evaluations += 1;
                    if !state.fast_can_place(model, u, t)
                        || (unit_count == 1
                            && has_depend
                            && !state.depend_ok_if_placed(model, u, t))
                    {
                        return Some(false);
                    }
                    eval_atomic_score(model, state, u, t, &mut cand_delta, &mut cur_score);
                    select_better_candidate(
                        t,
                        &cur_score,
                        &cand_delta,
                        best_target,
                        best_score,
                        err_ctx.as_mut(),
                    );
                    Some(true)
                };

                if use_window {
                    let mut stopped = false;
                    if let Some(init_t) = model.initial_assignment[u]
                        && model.is_statically_eligible(u, init_t)
                        && eval_target(init_t, state, &mut best_target, &mut best_score, &mut gb)
                            .is_none()
                    {
                        stopped = true;
                    }
                    if !stopped
                        && !model.for_each_preferred_target(
                            u,
                            window_len.min(64),
                            offset,
                            stride,
                            |aff_t| {
                                !model.is_statically_eligible(u, aff_t)
                                    || eval_target(
                                        aff_t,
                                        state,
                                        &mut best_target,
                                        &mut best_score,
                                        &mut gb,
                                    )
                                    .is_some()
                            },
                        )
                    {
                        stopped = true;
                    }
                    if !stopped {
                        for k in 0..window_len {
                            let t = elig[(offset + k * stride) % elig.len()];
                            if eval_target(t, state, &mut best_target, &mut best_score, &mut gb)
                                .is_none()
                            {
                                stopped = true;
                                break;
                            }
                        }
                    }
                    if !stopped && best_target.is_none() {
                        let mut preferred_found = 0usize;
                        for i in 0..elig.len() {
                            let t = elig[(offset + i) % elig.len()];
                            match eval_target(t, state, &mut best_target, &mut best_score, &mut gb)
                            {
                                None => break,
                                Some(true) => {
                                    if lr_penalties.is_none_or(|p| p[t] <= EPSILON) {
                                        preferred_found += 1;
                                        if preferred_found >= FALLBACK_PREFERRED_CAP {
                                            break;
                                        }
                                    }
                                }
                                Some(false) => {}
                            }
                        }
                    }
                } else {
                    for &t in elig {
                        if eval_target(t, state, &mut best_target, &mut best_score, &mut gb)
                            .is_none()
                        {
                            break;
                        }
                    }
                }

                let try_split = model.splittable[u] && !gb.check(evaluations);
                if try_split {
                    evaluations += 1;
                }
                let placed_kind = place_unit_with_optional_split(
                    model,
                    state,
                    u,
                    best_target,
                    &best_score,
                    &mut cur_score,
                    try_split,
                );
                if placed_kind.is_some() {
                    placed_in_pass += 1;
                } else if has_depend {
                    phase2_deferred.push(u);
                }
            }

            if !has_depend || phase2_deferred.is_empty() || placed_in_pass == 0 || gb.hit {
                break;
            }
            std::mem::swap(&mut phase2_units, &mut phase2_deferred);
        }

        let placement_budget_hit = gb.hit;

        // Phase 3: Global Benefit-Ranked Move Selection via Lazy Max-Heap.
        let single_anchored_locked = unit_count == 1
            && anchored.len() == 1
            && state.unit_to_target[first_u].is_some_and(|cur_t| {
                churn_globally_exhausted(model, state)
                    || !can_unit_leave_home(model, state, first_u, cur_t)
            });

        let mut phase3_heap_drained = true;
        if !anchored.is_empty()
            && !churn_globally_exhausted(model, state)
            && !single_anchored_locked
            && !gb.check_now(evaluations)
        {
            let mut before_score = vec![0.0; num_tiers];
            let mut move_delta = vec![0.0; num_tiers];
            let mut best_delta = vec![0.0; num_tiers];
            let mut best_cur_score = vec![0.0; num_tiers];
            let mut moved = vec![false; model.num_units()];
            let mut heap: BinaryHeap<RankedMove> = BinaryHeap::new();
            let mut version: u64 = 0;

            let mut evaluate_best_move = |u: usize,
                                          cur_t: usize,
                                          step_hint: usize,
                                          prev_action: Option<&MoveAction>,
                                          state: &mut AssignmentState,
                                          evaluations: &mut u64,
                                          gb: &mut GreedyBudget|
             -> Option<(MoveAction, Vec<f64>)> {
                if !can_unit_leave_home(model, state, u, cur_t) {
                    return None;
                }
                if model.has_non_separable_goals {
                    state.evaluate_dense(model, &mut before_score);
                } else {
                    before_score.copy_from_slice(&state.separable_scores);
                }
                if let Some(ctx) = err_ctx.as_mut() {
                    state.evaluate_dense_err_bound(model, &mut ctx.before_err);
                }

                state.unplace(model, u);
                if let Some(ctx) = err_ctx.as_mut() {
                    ctx.refresh_base(model, state);
                }

                let mut best_action: Option<MoveAction> = None;
                let mut best_atomic_t: Option<usize> = None;
                let elig = model.eligible_targets_for(u);
                let use_window = elig.len() > WINDOW_THRESHOLD;
                if use_window {
                    used_sampling = true;
                    advance_stamp(&mut current_stamp, &mut seen_stamp);
                }
                let window_len = if use_window { WINDOW_LEN } else { elig.len() };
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
                                           gb: &mut GreedyBudget,
                                           best_action: &mut Option<MoveAction>,
                                           best_atomic_t: &mut Option<usize>,
                                           best_delta: &mut [f64]|
                 -> bool {
                    if t == cur_t {
                        return true;
                    }
                    if use_window {
                        if seen_stamp[t] == current_stamp {
                            return true;
                        }
                        seen_stamp[t] = current_stamp;
                    }
                    if gb.check(*evaluations) {
                        return false;
                    }
                    *evaluations += 1;
                    if !state.can_leave_scope(model, u, cur_t, t)
                        || !state.fast_can_place(model, u, t)
                        || (unit_count == 1
                            && has_depend
                            && !state.depend_ok_if_placed(model, u, t))
                    {
                        return true;
                    }
                    eval_atomic_score(model, state, u, t, &mut cand_delta, &mut cur_score);
                    let is_better = if let Some(ctx) = err_ctx.as_mut() {
                        ctx.fill_cur_err(&cur_score, &cand_delta);
                        if ctx.cmp_cur_vs_before(&cur_score, &before_score) != Ordering::Less {
                            return true;
                        }
                        for k in 0..num_tiers {
                            let diff = cur_score[k] - before_score[k];
                            let tol = ctx.cur_err[k] + ctx.before_err[k];
                            move_delta[k] = if diff.abs() <= tol { 0.0 } else { diff };
                        }
                        match *best_atomic_t {
                            None => true,
                            Some(bt) => match ctx.cmp_cur_vs_best(&cur_score, &best_cur_score) {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => t < bt,
                            },
                        }
                    } else {
                        for k in 0..num_tiers {
                            move_delta[k] = cur_score[k] - before_score[k];
                        }
                        snap_delta_noise(&mut move_delta);
                        if !is_strictly_improving(&move_delta) {
                            return true;
                        }
                        match *best_atomic_t {
                            None => true,
                            Some(bt) => match cmp_dense_lex(&move_delta, best_delta) {
                                Ordering::Less => true,
                                Ordering::Greater => false,
                                Ordering::Equal => t < bt,
                            },
                        }
                    };
                    if is_better {
                        *best_atomic_t = Some(t);
                        *best_action = Some(MoveAction::Atomic(t));
                        best_delta.copy_from_slice(&move_delta);
                        best_cur_score.copy_from_slice(&cur_score);
                        if let Some(ctx) = err_ctx.as_mut() {
                            ctx.commit_best();
                        }
                    }
                    true
                };

                if use_window {
                    let mut keep_going = true;
                    // On lazy re-evaluation, always re-check the previously winning target(s)
                    // so a valid improving move is never dropped when the strided window rotates.
                    if let Some(prev) = prev_action {
                        match prev {
                            MoveAction::Atomic(prev_t) => {
                                if model.is_statically_eligible(u, *prev_t) {
                                    keep_going = consider_atomic(
                                        *prev_t,
                                        state,
                                        evaluations,
                                        gb,
                                        &mut best_action,
                                        &mut best_atomic_t,
                                        &mut best_delta,
                                    );
                                }
                            }
                            MoveAction::Split(prev_parts) => {
                                for &(pt, _) in prev_parts {
                                    if model.is_statically_eligible(u, pt)
                                        && !consider_atomic(
                                            pt,
                                            state,
                                            evaluations,
                                            gb,
                                            &mut best_action,
                                            &mut best_atomic_t,
                                            &mut best_delta,
                                        )
                                    {
                                        keep_going = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if keep_going
                        && !model.for_each_preferred_target(
                            u,
                            window_len.min(64),
                            offset,
                            stride,
                            |aff_t| {
                                !model.is_statically_eligible(u, aff_t)
                                    || consider_atomic(
                                        aff_t,
                                        state,
                                        evaluations,
                                        gb,
                                        &mut best_action,
                                        &mut best_atomic_t,
                                        &mut best_delta,
                                    )
                            },
                        )
                    {
                        keep_going = false;
                    }
                    if keep_going {
                        for k in 0..window_len {
                            let t = elig[(offset + k * stride) % elig.len()];
                            if !consider_atomic(
                                t,
                                state,
                                evaluations,
                                gb,
                                &mut best_action,
                                &mut best_atomic_t,
                                &mut best_delta,
                            ) {
                                break;
                            }
                        }
                    }
                } else {
                    for &t in elig {
                        if !consider_atomic(
                            t,
                            state,
                            evaluations,
                            gb,
                            &mut best_action,
                            &mut best_atomic_t,
                            &mut best_delta,
                        ) {
                            break;
                        }
                    }
                }

                if model.splittable[u] && !gb.check(*evaluations) {
                    *evaluations += 1;
                    if let Some((parts, split_delta)) = state.find_best_split(model, u) {
                        let (parts, dep_ok) = if model.has_non_separable_goals
                            || model.num_quotas > 0
                            || has_depend
                        {
                            state.place_split(model, u, parts);
                            let ok = !has_depend || state.depend_all_ok(model);
                            if ok {
                                state.evaluate_dense(model, &mut cur_score);
                            }
                            let parts = state.unplace_split(model, u).unwrap();
                            (parts, ok)
                        } else {
                            for ((c, &s), &d) in cur_score
                                .iter_mut()
                                .zip(state.separable_scores.iter())
                                .zip(split_delta.iter())
                            {
                                *c = s + d;
                            }
                            (parts, true)
                        };
                        if dep_ok {
                            let pick_split = if let Some(ctx) = err_ctx.as_mut() {
                                ctx.fill_cur_err(&cur_score, &split_delta);
                                if ctx.cmp_cur_vs_before(&cur_score, &before_score)
                                    == Ordering::Less
                                {
                                    for k in 0..num_tiers {
                                        let diff = cur_score[k] - before_score[k];
                                        let tol = ctx.cur_err[k] + ctx.before_err[k];
                                        move_delta[k] = if diff.abs() <= tol { 0.0 } else { diff };
                                    }
                                    match best_action {
                                        None => true,
                                        Some(_) => {
                                            ctx.cmp_cur_vs_best(&cur_score, &best_cur_score)
                                                == Ordering::Less
                                        }
                                    }
                                } else {
                                    false
                                }
                            } else {
                                for k in 0..num_tiers {
                                    move_delta[k] = cur_score[k] - before_score[k];
                                }
                                snap_delta_noise(&mut move_delta);
                                is_strictly_improving(&move_delta)
                                    && match best_action {
                                        None => true,
                                        Some(_) => {
                                            cmp_dense_lex(&move_delta, &best_delta)
                                                == Ordering::Less
                                        }
                                    }
                            };
                            if pick_split {
                                best_action = Some(MoveAction::Split(parts));
                                best_delta.copy_from_slice(&move_delta);
                                best_cur_score.copy_from_slice(&cur_score);
                                if let Some(ctx) = err_ctx.as_mut() {
                                    ctx.commit_best();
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
                if (idx & 63) == 0 && gb.check_now(evaluations) {
                    break;
                }
                if gb.hit {
                    break;
                }
                let Some(cur_t) = state.unit_to_target[u] else {
                    continue;
                };
                if let Some((action, delta)) =
                    evaluate_best_move(u, cur_t, idx, None, state, &mut evaluations, &mut gb)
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
                // Allow committing a heap-top move that was already freshly verified at the
                // current `version` (0 extra evaluations), but stop if re-evaluation is needed
                // and budget is exhausted.
                if let Some(top) = heap.peek()
                    && top.version != version
                    && gb.check_now(evaluations)
                {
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

                    if gb.check_now(evaluations) {
                        heap.push(entry);
                        break;
                    }

                    revals += 1;
                    if let Some((new_action, new_delta)) = evaluate_best_move(
                        entry.u,
                        cur_t,
                        version as usize,
                        Some(&entry.action),
                        state,
                        &mut evaluations,
                        &mut gb,
                    ) {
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
            phase3_heap_drained = heap.is_empty();
        }

        // Capture optimality proof before explanation generation so `--explain` never alters
        // `SolveStatus` when explanation evaluation exhausts the remaining budget.
        let single_unit_exhausted = if unit_count == 1
            && !model.splittable[first_u]
            && (!has_depend || state.depend_all_ok(model))
            && err_ctx.as_ref().is_none_or(|c| !c.non_finite)
        {
            if anchored.is_empty() {
                !used_sampling && !gb.hit
            } else if single_anchored_locked {
                !gb.hit
            } else {
                !used_sampling && !gb.hit && phase3_heap_drained
            }
        } else {
            false
        };

        let mut decisions = Vec::new();
        if explain && !gb.check_now(evaluations) {
            decisions.reserve(units.len());
            for (idx, &u) in units.iter().enumerate() {
                if (idx & 63) == 0 && gb.check_now(evaluations) {
                    break;
                }
                if gb.hit {
                    break;
                }
                decisions.push(build_churn_rebalance_decision(
                    model,
                    state,
                    u,
                    idx,
                    (&mut cand_delta, &mut cur_score),
                    &mut evaluations,
                    &mut gb,
                ));
            }
        }

        SeedOutcome {
            evaluations,
            decisions,
            single_unit_exhausted,
            budget_hit: placement_budget_hit,
        }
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
        let explain = budget.should_explain(model);

        let outcome =
            Self::seed_state_inner(model, &mut state, units, explain, Some(&budget), Some(start));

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
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations: outcome.evaluations,
        };

        Ok(verify_and_build_solution_with_splits(
            model,
            assignments,
            split_assignments,
            outcome.single_unit_exhausted,
            Explanation {
                decisions: outcome.decisions,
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

    #[test]
    fn single_unit_provider_respects_pinned_dependent_in_both_modes() {
        // Pinned dependent `dep` (group svc=app) on t0 (zone=a) requires svc=db in zone=a.
        // Single movable provider `prov` (svc=db) strongly prefers t1 (zone=b).
        // Both seed_state_inner and seed_state_churn_rebalance must place `prov` on t0 as Optimal
        // (never picking t1 and returning false Infeasible).
        for (with_churn, explain) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut b = Problem::builder()
                .mode(if with_churn {
                    SolveMode::Rebalance
                } else {
                    SolveMode::PlacePending
                })
                .target("t0")
                .capacity([("cpu", 10.0)])
                .scope("zone", "a")
                .done()
                .target("t1")
                .capacity([("cpu", 10.0)])
                .scope("zone", "b")
                .done()
                .unit("dep")
                .demand([("cpu", 1.0)])
                .group("svc", "app")
                .assigned("t0")
                .pinned(true)
                .done();
            let mut prov_b = b
                .unit("prov")
                .demand([("cpu", 1.0)])
                .group("svc", "db")
                .prefer_target("t1", 100.0);
            if with_churn {
                prov_b = prov_b.assigned("t1");
            }
            b = prov_b
                .done()
                .capacity_limit("cpu", 1.0)
                .constraint(ConstraintSpec::Depend {
                    group: "svc".to_string(),
                    scope: "zone".to_string(),
                    dependencies: vec![("app".to_string(), "db".to_string())],
                })
                .goal(GoalSpec::affinity().priority(0));
            if with_churn {
                b = b.max_churn(Some(1), None);
            }
            let p = b.build();
            let sol = GreedyEngine
                .solve(&p, Budget::default().with_explanations(explain))
                .unwrap();
            assert_eq!(
                sol.status,
                SolveStatus::Optimal,
                "with_churn={with_churn} explain={explain}: status={:?}, viols={:?}",
                sol.status,
                sol.violations
            );
            assert_eq!(sol.assignments["prov"], "t0");
            assert!(sol.violations.is_empty());
        }
    }

    #[test]
    fn single_unit_small_scale_squares_finds_true_optimum() {
        // cap = 100_000, dem = 1.0: stacking on t0 gives 4e-10, splitting onto t1 gives 2e-10
        // (diff 2e-10 < EPSILON = 1e-9). Must still pick t1 and return Optimal in both modes.
        for with_churn in [false, true] {
            let mut b = Problem::builder()
                .mode(if with_churn {
                    SolveMode::Rebalance
                } else {
                    SolveMode::PlacePending
                })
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
                .done();
            let mut u1_b = b.unit("u1").demand([("cpu", 1.0)]);
            if with_churn {
                u1_b = u1_b.assigned("t0");
            }
            b = u1_b
                .done()
                .capacity_limit("cpu", 1.0)
                .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0));
            if with_churn {
                b = b.max_churn(Some(1), None);
            }
            let p = b.build();
            let sol = GreedyEngine.solve(&p, Budget::default()).unwrap();
            assert_eq!(sol.status, SolveStatus::Optimal);
            assert_eq!(sol.assignments["u1"], "t1");
        }
    }

    #[test]
    fn explain_over_512_targets_has_zero_observer_effect_under_tight_budget() {
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..600 {
            b = b
                .target(format!("t{t:03}"))
                .capacity([("cpu", 10.0)])
                .done();
        }
        // Overlapping init_t, affinity target, and strided window target t000 + tight eval cap.
        for u in 0..5 {
            b = b
                .unit(format!("u{u}"))
                .demand([("cpu", 1.0)])
                .assigned("t000")
                .prefer_target("t000", 1.0)
                .prefer_target("t004", 2.0)
                .done();
        }
        let p = b
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::affinity().priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            .build();
        let model = CompiledModel::compile(p).unwrap();

        let sol_no = GreedyEngine
            .solve_compiled(
                &model,
                Budget {
                    max_evaluations: Some(40),
                    ..Budget::default()
                }
                .with_explanations(false),
            )
            .unwrap();
        let sol_yes = GreedyEngine
            .solve_compiled(
                &model,
                Budget {
                    max_evaluations: Some(40),
                    ..Budget::default()
                }
                .with_explanations(true),
            )
            .unwrap();
        assert_eq!(sol_no.stats.evaluations, sol_yes.stats.evaluations);
        assert_eq!(sol_no.assignments, sol_yes.assignments);
        assert_eq!(sol_no.status, sol_yes.status);
    }

    #[test]
    fn churn_rebalance_explain_honors_budget_window_and_unit_specific_depend() {
        // 1. Over 512 targets: explain window caps candidates to <= WINDOW_LEN (128) and stops on budget.
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..600 {
            b = b
                .target(format!("t{t:03}"))
                .capacity([("cpu", 10.0)])
                .done();
        }
        b = b
            .unit("u0")
            .demand([("cpu", 1.0)])
            .assigned("t000")
            .done()
            .capacity_limit("cpu", 1.0)
            .max_churn(Some(1), None)
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0));
        let p = b.build();
        let sol = GreedyEngine
            .solve(&p, Budget::millis(2000).with_explanations(true))
            .unwrap();
        assert_eq!(sol.explanation.decisions.len(), 1);
        assert!(
            sol.explanation.decisions[0].candidates.len() <= WINDOW_LEN,
            "expected <= {WINDOW_LEN} sampled candidates, got {}",
            sol.explanation.decisions[0].candidates.len()
        );
        let sol_tight = GreedyEngine
            .solve(
                &p,
                Budget {
                    max_evaluations: Some(5),
                    ..Budget::default()
                }
                .with_explanations(true),
            )
            .unwrap();
        assert!(
            sol_tight.stats.evaluations <= 5,
            "churn-rebalance explain must honor eval budget, got {}",
            sol_tight.stats.evaluations
        );

        // 2. Unit-specific Depend attribution for split units in partial state with unrelated violation.
        let p_dep = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("cpu", 6.0)])
            .scope("zone", "a")
            .done()
            .target("t1")
            .capacity([("cpu", 6.0)])
            .scope("zone", "b")
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .scope("zone", "c")
            .done()
            .unit("u_unrelated_dep")
            .demand([("cpu", 1.0)])
            .group("svc", "broken_app")
            .assigned("t0")
            .pinned(true)
            .done()
            .unit("u_split")
            .demand([("cpu", 8.0)])
            .splittable(true)
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Depend {
                group: "svc".to_string(),
                scope: "zone".to_string(),
                dependencies: vec![("broken_app".to_string(), "missing_db".to_string())],
            })
            .build();
        let model = CompiledModel::compile(p_dep).unwrap();
        let mut state = model.initial_state_for_solving();
        let u_split = model.unit_index["u_split"];
        let t0 = model.target_index["t0"];
        let t1 = model.target_index["t1"];
        state.place_split(&model, u_split, vec![(t0, 0.5), (t1, 0.5)]);
        let mut cd = vec![0.0; model.num_tiers()];
        let mut cs = vec![0.0; model.num_tiers()];
        let mut evals = 0u64;
        let mut gb = GreedyBudget::new(None, None);
        let dec = build_churn_rebalance_decision(
            &model,
            &mut state,
            u_split,
            0,
            (&mut cd, &mut cs),
            &mut evals,
            &mut gb,
        );
        let t2_rep = dec.candidates.iter().find(|c| c.target == "t2").unwrap();
        assert!(
            t2_rep.feasible,
            "unrelated Depend violation must not mark u_split -> t2 infeasible: {:?}",
            t2_rep.rejection_reasons
        );
    }
}
