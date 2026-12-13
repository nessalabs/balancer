use crate::compiled::{
    cmp_dense_lex, hrw_hash, AssignmentState, CompiledConstraint, CompiledGoalKind, CompiledModel,
    EPSILON,
};
use crate::model::{
    BalanceFormula, ConstraintSpec, GoalKind, GoalSpec, LabelValue, Problem, UnitSpec,
};
use crate::solver::{Budget, GreedyEngine, SolveError, Solver};
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

/// Maximum fleet size for exact integer HRW rank precomputation per arrival in [`Session`].
const SESSION_CH_EXACT_RANK_LIMIT: usize = 16_384;

/// Resolves a unit group key for `MaxDistinctGroups`, matching `compiled.rs` and `verifier.rs`
/// (`spec.groups` first, falling back to `spec.labels`).
/// Note: `Spread`, `Colocate`, and `Depend` only inspect `spec.groups` directly.
fn unit_distinct_group_val(spec: &UnitSpec, key: &str) -> Option<String> {
    if let Some(v) = spec.groups.get(key) {
        return Some(v.clone());
    }
    spec.labels.get(key).map(LabelValue::to_string)
}

/// Resolves a Rendezvous (HRW) consistent-hash key into a reusable buffer, matching
/// `compiled.rs::resolve_hash_key` byte-for-byte with zero heap allocations on the hot path.
fn resolve_hash_key_into(key_field: &str, unit_name: &str, unit: &UnitSpec, out: &mut String) {
    out.clear();
    if let Some(k) = key_field.strip_prefix("label.") {
        if let Some(v) = unit.labels.get(k) {
            let _ = write!(out, "{v}");
        } else {
            out.push_str(unit_name);
        }
    } else if let Some(g) = key_field.strip_prefix("group.") {
        if let Some(v) = unit.groups.get(g) {
            out.push_str(v);
        } else {
            out.push_str(unit_name);
        }
    } else if key_field == "name" {
        out.push_str(unit_name);
    } else if let Some(v) = unit.labels.get(key_field) {
        let _ = write!(out, "{v}");
    } else if let Some(v) = unit.groups.get(key_field) {
        out.push_str(v);
    } else {
        out.push_str(unit_name);
    }
}

/// Validates that every constraint, goal, and policy in `model` is enforced online by [`Session`].
/// Rejects batch-only features explicitly with [`SolveError::Unsupported`] so [`Session`] can never
/// silently ignore a constraint or objective.
fn validate_session_model(model: &CompiledModel) -> Result<(), SolveError> {
    if model.has_splittable_units {
        return Err(SolveError::Unsupported(
            "Session does not support splittable units (UnitSpec::splittable / SplitSpec are batch-only)"
                .to_string(),
        ));
    }
    if let Some(ref damping) = model.problem.damping
        && (damping.move_penalty > 0.0 || damping.min_improvement > 0.0)
    {
        return Err(SolveError::Unsupported(
            "Session does not support DampingSpec (anti-oscillation damping is a batch-rebalance policy)"
                .to_string(),
        ));
    }
    for c in &model.problem.constraints {
        match c {
            ConstraintSpec::Spread {
                min_scopes: Some(m),
                ..
            } if *m >= 1 => {
                return Err(SolveError::Unsupported(
                    "Session does not support Spread.min_scopes >= 1 (requires multi-unit batch placement)"
                        .to_string(),
                ));
            }
            ConstraintSpec::MaxChurn { .. } => {
                return Err(SolveError::Unsupported(
                    "Session does not support MaxChurn constraints (batch rebalancing only)"
                        .to_string(),
                ));
            }
            ConstraintSpec::Capacity { .. }
            | ConstraintSpec::Require { .. }
            | ConstraintSpec::Spread { .. }
            | ConstraintSpec::Colocate { .. }
            | ConstraintSpec::Depend { .. }
            | ConstraintSpec::Drain { .. }
            | ConstraintSpec::Quota { .. }
            | ConstraintSpec::MaxDistinctGroups { .. } => {}
        }
    }
    for g in &model.goals {
        if g.weight <= 0.0 {
            continue;
        }
        match &g.kind {
            CompiledGoalKind::LastResort { .. }
            | CompiledGoalKind::ReserveSpecialized { .. }
            | CompiledGoalKind::ConsistentHash { .. }
            | CompiledGoalKind::Affinity
            | CompiledGoalKind::Balance {
                formula: BalanceFormula::Squares | BalanceFormula::Concentrate,
                ..
            }
            | CompiledGoalKind::SoftCapacity { .. }
            | CompiledGoalKind::QuotaOverage
            | CompiledGoalKind::ResourceRatio { .. }
            | CompiledGoalKind::Pack
            | CompiledGoalKind::FixedCost => {}
            CompiledGoalKind::Balance {
                formula: BalanceFormula::Linear,
                ..
            } => {
                return Err(SolveError::Unsupported(
                    "Session does not support BalanceFormula::Linear (non-separable batch goal); use BalanceFormula::Squares or Concentrate"
                        .to_string(),
                ));
            }
            CompiledGoalKind::Balance {
                formula: BalanceFormula::Max,
                ..
            } => {
                return Err(SolveError::Unsupported(
                    "Session does not support BalanceFormula::Max (non-separable batch goal); use BalanceFormula::Squares or SoftCapacity"
                        .to_string(),
                ));
            }
            CompiledGoalKind::PeakQuotaUtilization => {
                return Err(SolveError::Unsupported(
                    "Session does not support GoalKind::PeakQuotaUtilization (non-separable batch goal)"
                        .to_string(),
                ));
            }
            CompiledGoalKind::MinimizeMovement => {
                return Err(SolveError::Unsupported(
                    "Session does not support GoalKind::MinimizeMovement (batch rebalancing only)"
                        .to_string(),
                ));
            }
            CompiledGoalKind::MovedResource { .. } => {
                return Err(SolveError::Unsupported(
                    "Session does not support GoalKind::MovedResource (batch rebalancing only)"
                        .to_string(),
                ));
            }
            CompiledGoalKind::DampingMoveCost { .. } => {
                return Err(SolveError::Unsupported(
                    "Session does not support DampingSpec / move penalties (batch rebalancing only)"
                        .to_string(),
                ));
            }
        }
    }
    Ok(())
}

/// Resolves a target location from `on_target_label` (checked first) or `scope`,
/// matching `compiled.rs` and `verifier.rs`. Returns `None` when both are `None`
/// or when the target lacks the attribute.
fn target_location_opt(
    model: &CompiledModel,
    t: usize,
    scope: &Option<String>,
    on_target_label: &Option<String>,
) -> Option<String> {
    let t_spec = &model.problem.targets[&model.target_names[t]];
    if let Some(lbl) = on_target_label {
        t_spec.labels.get(lbl).map(LabelValue::to_string)
    } else if let Some(s) = scope {
        t_spec.scopes.get(s).cloned()
    } else {
        None
    }
}

/// Resolves a target location from `on_target_label` (checked first), then `scope`,
/// falling back to the target's own name when both are `None` (used by `MaxDistinctGroups`
/// and `Colocate` agreed location).
fn target_location_or_target(
    model: &CompiledModel,
    t: usize,
    scope: &Option<String>,
    on_target_label: &Option<String>,
) -> Option<String> {
    if on_target_label.is_some() || scope.is_some() {
        target_location_opt(model, t, scope, on_target_label)
    } else {
        Some(model.target_names[t].clone())
    }
}

#[inline]
fn clamp_neg_drift(v: f64) -> f64 {
    if v > -1e-9 && v <= 1e-12 {
        0.0
    } else {
        v
    }
}

fn update_count_map<K: Eq + std::hash::Hash>(map: &mut HashMap<K, usize>, key: K, sign: isize) {
    if sign > 0 {
        *map.entry(key).or_insert(0) += sign as usize;
    } else if let Entry::Occupied(mut occ) = map.entry(key) {
        let next = (*occ.get() as isize + sign).max(0) as usize;
        if next == 0 {
            occ.remove();
        } else {
            *occ.get_mut() = next;
        }
    }
}

fn update_nested_count_map<K1: Eq + std::hash::Hash, K2: Eq + std::hash::Hash>(
    map: &mut HashMap<K1, HashMap<K2, usize>>,
    outer_key: K1,
    inner_key: K2,
    sign: isize,
) {
    if sign > 0 {
        let inner = map.entry(outer_key).or_default();
        *inner.entry(inner_key).or_insert(0) += sign as usize;
    } else if let Entry::Occupied(mut outer) = map.entry(outer_key) {
        let inner = outer.get_mut();
        if let Entry::Occupied(mut occ) = inner.entry(inner_key) {
            let next = (*occ.get() as isize + sign).max(0) as usize;
            if next == 0 {
                occ.remove();
            } else {
                *occ.get_mut() = next;
            }
        }
        if inner.is_empty() {
            outer.remove();
        }
    }
}

struct QuotaInfo {
    problem_ci: usize,
    quota_idx: usize,
    resource_idx: Option<usize>,
    limit: f64,
    target_mask: Vec<bool>,
}

struct ArrivalCtx<'a> {
    unit_name: &'a str,
    spec: &'a UnitSpec,
    matching_requires: &'a [usize],
    matching_hard_quotas: &'a [usize],
    required_depend_scopes: &'a [(usize, String)],
}

struct PlacementEvent<'a> {
    unit_name: &'a str,
    spec: &'a UnitSpec,
    t: usize,
    demands: &'a [f64],
    sign: isize,
    init_t: Option<usize>,
}

/// Scoped capacity rule tuple: `(resource_idx, scope_key, max_utilization, max_absolute, transient)`.
type ScopedCapRule = (usize, String, Option<f64>, Option<f64>, bool);

/// Live counters for constraints beyond unscoped per-target capacity/drain.
/// Kept empty (zero allocation / zero per-arrival overhead) when a model only uses
/// unscoped `Capacity` and `Drain`.
#[derive(Default)]
struct ExtraTrackers {
    active: bool,
    /// True when `can_place` has at least one hard check (Require, hard Quota, scoped Capacity,
    /// Spread, MaxDistinctGroups, Colocate, or Depend).
    has_hard_checks: bool,
    /// True only when stateful per-unit counters require retaining a cloned `UnitSpec` on dynamic
    /// entries (`scoped_caps`, `spread`, `distinct`, `colocate`, or `depend` — NOT `Require` or
    /// `Quota`-only models).
    needs_saved_spec: bool,
    /// Indices of `ConstraintSpec::Require` in `model.problem.constraints`.
    require_rules: Vec<usize>,
    /// Hard quotas mapped back to their problem-level `where_unit` rules.
    hard_quotas: Vec<QuotaInfo>,
    /// Soft quotas mapped back to their problem-level `where_unit` rules for `QuotaOverage`.
    soft_quotas: Vec<QuotaInfo>,
    /// Scoped capacity rules: `(resource_idx, scope_key, max_utilization, max_absolute, transient)`.
    scoped_caps: Vec<ScopedCapRule>,
    /// Unique `(resource_idx, scope_key)` pairs so duplicate scoped capacity rules on the same
    /// resource/scope never double-count capacity or live usage.
    scoped_cap_keys: Vec<(usize, String)>,
    /// Unique `(resource_idx, scope_key)` pairs that have at least one `transient: true` rule.
    scoped_transient_keys: Vec<(usize, String)>,
    /// Current resource usage per `(scope_key, scope_val, resource_idx)` for scoped capacity.
    scope_res_used: HashMap<(String, String, usize), f64>,
    /// Total capacity per `(scope_key, scope_val, resource_idx)` for scoped capacity.
    scope_res_cap: HashMap<(String, String, usize), f64>,
    /// Initial resource usage per `(scope_key, scope_val, resource_idx)` for scoped transient capacity.
    scope_res_transient_base: HashMap<(String, String, usize), f64>,
    /// Incoming demand from moved base units (`init_scope != scope`) and all dynamic units.
    scope_res_transient_incoming: HashMap<(String, String, usize), f64>,
    /// Indices of `ConstraintSpec::Spread` in `model.problem.constraints`.
    spread_rules: Vec<usize>,
    /// Spread per-target counts: `(rule_pos, bucket_key, target_idx) -> count`.
    spread_target_counts: HashMap<(usize, String, usize), usize>,
    /// Spread per-scope counts: `(rule_pos, bucket_key, loc_val) -> count`.
    spread_scope_counts: HashMap<(usize, String, String), usize>,
    /// Indices of `ConstraintSpec::MaxDistinctGroups` in `model.problem.constraints`.
    distinct_rules: Vec<usize>,
    /// `(rule_pos, loc_val) -> { group_val -> count }`.
    distinct_counts: HashMap<(usize, String), HashMap<String, usize>>,
    /// Indices of `ConstraintSpec::Colocate` in `model.problem.constraints`.
    colocate_rules: Vec<usize>,
    /// `(rule_pos, bucket_key, within_val) -> { agreed_val -> count }`.
    colocate_counts: HashMap<(usize, String, String), HashMap<String, usize>>,
    /// Indices of `ConstraintSpec::Depend` in `model.problem.constraints`.
    depend_rules: Vec<usize>,
    /// Reverse dependencies per `Depend` rule: `provider_group -> [dependent_groups]` (excluding
    /// self-dependencies `dep_a == dep_b`).
    depend_rev_deps: Vec<HashMap<String, Vec<String>>>,
    /// `(rule_pos, scope_val, group_val) -> count`.
    depend_counts: HashMap<(usize, String, String), usize>,
}

impl ExtraTrackers {
    fn build(model: &CompiledModel, state: &AssignmentState) -> Self {
        let mut tr = Self::default();
        let nr = model.num_resources();

        for (ci, c) in model.problem.constraints.iter().enumerate() {
            match c {
                ConstraintSpec::Require { .. } => {
                    tr.active = true;
                    tr.has_hard_checks = true;
                    tr.require_rules.push(ci);
                }
                ConstraintSpec::Capacity {
                    resource,
                    max_utilization,
                    max_absolute,
                    scope: Some(scope_key),
                    transient,
                } => {
                    if let Some(&r_idx) = model.resource_index.get(resource) {
                        tr.active = true;
                        tr.has_hard_checks = true;
                        tr.needs_saved_spec = true;
                        let effective_util = match (*max_utilization, *max_absolute) {
                            (Some(u), _) => Some(u),
                            (None, None) => Some(1.0),
                            (None, Some(_)) => None,
                        };
                        tr.scoped_caps.push((
                            r_idx,
                            scope_key.clone(),
                            effective_util,
                            *max_absolute,
                            *transient,
                        ));
                        if !tr
                            .scoped_cap_keys
                            .iter()
                            .any(|(ri, sk)| *ri == r_idx && sk == scope_key)
                        {
                            tr.scoped_cap_keys.push((r_idx, scope_key.clone()));
                        }
                        if *transient
                            && !tr
                                .scoped_transient_keys
                                .iter()
                                .any(|(ri, sk)| *ri == r_idx && sk == scope_key)
                        {
                            tr.scoped_transient_keys.push((r_idx, scope_key.clone()));
                        }
                    }
                }
                ConstraintSpec::Spread {
                    max_per_target,
                    scope,
                    on_target_label,
                    max_per_scope,
                    ..
                } if max_per_target.is_some()
                    || (max_per_scope.is_some()
                        && (on_target_label.is_some() || scope.is_some())) =>
                {
                    tr.active = true;
                    tr.has_hard_checks = true;
                    tr.needs_saved_spec = true;
                    tr.spread_rules.push(ci);
                }
                ConstraintSpec::MaxDistinctGroups { .. } => {
                    tr.active = true;
                    tr.has_hard_checks = true;
                    tr.needs_saved_spec = true;
                    tr.distinct_rules.push(ci);
                }
                ConstraintSpec::Colocate { .. } => {
                    tr.active = true;
                    tr.has_hard_checks = true;
                    tr.needs_saved_spec = true;
                    tr.colocate_rules.push(ci);
                }
                ConstraintSpec::Depend { dependencies, .. } => {
                    tr.active = true;
                    tr.has_hard_checks = true;
                    tr.needs_saved_spec = true;
                    tr.depend_rules.push(ci);
                    let mut rev: HashMap<String, Vec<String>> = HashMap::new();
                    for (dep_a, dep_b) in dependencies {
                        if dep_a != dep_b {
                            let list = rev.entry(dep_b.clone()).or_default();
                            if !list.contains(dep_a) {
                                list.push(dep_a.clone());
                            }
                        }
                    }
                    tr.depend_rev_deps.push(rev);
                }
                _ => {}
            }
        }

        // Map compiled hard and soft quotas back to their problem-level `where_unit` rules.
        let mut problem_quota_indices = Vec::new();
        for (ci, c) in model.problem.constraints.iter().enumerate() {
            if matches!(c, ConstraintSpec::Quota { .. }) {
                problem_quota_indices.push(ci);
            }
        }
        let mut q_seen = 0usize;
        for c in &model.constraints {
            if let CompiledConstraint::Quota {
                quota_idx,
                resource_idx,
                limit,
                soft,
                target_mask,
                ..
            } = c
            {
                let problem_ci = problem_quota_indices.get(q_seen).copied();
                q_seen += 1;
                if let Some(pci) = problem_ci {
                    let info = QuotaInfo {
                        problem_ci: pci,
                        quota_idx: *quota_idx,
                        resource_idx: *resource_idx,
                        limit: *limit,
                        target_mask: target_mask.clone(),
                    };
                    tr.active = true;
                    if *soft {
                        tr.soft_quotas.push(info);
                    } else {
                        tr.has_hard_checks = true;
                        tr.hard_quotas.push(info);
                    }
                }
            }
        }

        if !tr.needs_saved_spec {
            return tr;
        }

        // Precompute total scope capacities for scoped capacity constraints.
        for &(r_idx, ref scope_key) in &tr.scoped_cap_keys {
            for (t, t_name) in model.target_names.iter().enumerate() {
                if let Some(sv) = model.problem.targets[t_name].scopes.get(scope_key) {
                    let cap = model.target_capacity[t * nr + r_idx];
                    *tr.scope_res_cap
                        .entry((scope_key.clone(), sv.clone(), r_idx))
                        .or_insert(0.0) += cap;
                }
            }
        }

        // Precompute initial scoped usage for `transient: true` scoped capacity rules.
        for &(r_idx, ref scope_key) in &tr.scoped_transient_keys {
            for (u, &init_opt) in model.initial_assignment.iter().enumerate() {
                if let Some(init_t) = init_opt
                    && let Some(init_sv) =
                        model.problem.targets[&model.target_names[init_t]]
                            .scopes
                            .get(scope_key)
                {
                    let dem = model.demand_on(u, init_t, r_idx);
                    if dem > 0.0 {
                        *tr.scope_res_transient_base
                            .entry((scope_key.clone(), init_sv.clone(), r_idx))
                            .or_insert(0.0) += dem;
                    }
                }
            }
        }

        // Seed counters from all units already placed in `state`, using target-specific demands.
        let mut demands = vec![0.0; nr];
        for u in 0..model.num_units() {
            let u_name = &model.unit_names[u];
            let u_spec = &model.problem.units[u_name];
            let init_t = model.initial_assignment[u];
            if let Some(t) = state.unit_to_target[u] {
                for (r, d) in demands.iter_mut().enumerate() {
                    *d = model.demand_on(u, t, r);
                }
                tr.record_placement(
                    model,
                    PlacementEvent {
                        unit_name: u_name,
                        spec: u_spec,
                        t,
                        demands: &demands,
                        sign: 1,
                        init_t,
                    },
                );
            } else if let Some(parts) = state.unit_splits.get(&u) {
                for &(t, frac) in parts {
                    for (r, d) in demands.iter_mut().enumerate() {
                        *d = model.demand_on(u, t, r) * frac;
                    }
                    tr.record_placement(
                        model,
                        PlacementEvent {
                            unit_name: u_name,
                            spec: u_spec,
                            t,
                            demands: &demands,
                            sign: 1,
                            init_t,
                        },
                    );
                }
            }
        }

        tr
    }

    /// Returns `false` if removing a unit with `spec` from `t` would leave any active dependent
    /// group in `t`'s scope without a required `Depend` provider.
    fn can_remove(&self, model: &CompiledModel, spec: &UnitSpec, t: usize) -> bool {
        if self.depend_rules.is_empty() {
            return true;
        }
        let t_spec = &model.problem.targets[&model.target_names[t]];
        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend { group, scope, .. } = &model.problem.constraints[ci]
                && let Some(gv) = spec.groups.get(group)
                && let Some(dependents) = self.depend_rev_deps[rule_pos].get(gv)
                && let Some(sv) = t_spec.scopes.get(scope)
            {
                let prov_cnt = self
                    .depend_counts
                    .get(&(rule_pos, sv.clone(), gv.clone()))
                    .copied()
                    .unwrap_or(0);
                if prov_cnt <= 1 {
                    for dep_a in dependents {
                        let dep_cnt = self
                            .depend_counts
                            .get(&(rule_pos, sv.clone(), dep_a.clone()))
                            .copied()
                            .unwrap_or(0);
                        if dep_cnt > 0 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// After temporarily removing `old_spec` from `old_t` during a re-place, collects any
    /// `(constraint_idx, required_scope_val)` that the replacement unit must occupy to avoid
    /// orphaning active `Depend` dependents. Returns `None` if `new_spec` no longer provides
    /// a required group (so no target can preserve `Depend`).
    fn required_scopes_for_replace(
        &self,
        model: &CompiledModel,
        old_spec: &UnitSpec,
        old_t: usize,
        new_spec: &UnitSpec,
    ) -> Option<Vec<(usize, String)>> {
        let mut required = Vec::new();
        if self.depend_rules.is_empty() {
            return Some(required);
        }
        let old_t_spec = &model.problem.targets[&model.target_names[old_t]];
        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend { group, scope, .. } = &model.problem.constraints[ci]
                && let Some(old_gv) = old_spec.groups.get(group)
                && let Some(dependents) = self.depend_rev_deps[rule_pos].get(old_gv)
                && let Some(old_sv) = old_t_spec.scopes.get(scope)
            {
                // `old_spec` has already been removed from `depend_counts`; if no other provider
                // remains in `old_sv` while at least one dependent is active there, the replacement
                // must keep the same provider group and stay in `old_sv`.
                let rem_prov = self
                    .depend_counts
                    .get(&(rule_pos, old_sv.clone(), old_gv.clone()))
                    .copied()
                    .unwrap_or(0);
                if rem_prov == 0 {
                    let has_active_dep = dependents.iter().any(|dep_a| {
                        self.depend_counts
                            .get(&(rule_pos, old_sv.clone(), dep_a.clone()))
                            .copied()
                            .unwrap_or(0)
                            > 0
                    });
                    if has_active_dep {
                        if new_spec.groups.get(group) != Some(old_gv) {
                            return None;
                        }
                        required.push((ci, old_sv.clone()));
                    }
                }
            }
        }
        Some(required)
    }

    fn can_place(
        &self,
        model: &CompiledModel,
        state: &AssignmentState,
        ctx: &ArrivalCtx<'_>,
        demands: &[f64],
        t: usize,
    ) -> bool {
        let unit_name = ctx.unit_name;
        let spec = ctx.spec;
        let t_labels = &model.target_labels[t];
        let t_spec = &model.problem.targets[&model.target_names[t]];

        // 0. If re-placing the sole provider of an active Depend dependent, target must remain
        //    in every scope that requires this provider.
        for &(ci, ref req_sv) in ctx.required_depend_scopes {
            if let ConstraintSpec::Depend { scope, .. } = &model.problem.constraints[ci]
                && t_spec.scopes.get(scope) != Some(req_sv)
            {
                return false;
            }
        }

        // 1. Model-level Require rules (already pre-filtered by `where_unit`).
        for &ci in ctx.matching_requires {
            if let ConstraintSpec::Require { require_target, .. } = &model.problem.constraints[ci]
                && !require_target.iter().all(|e| e.matches(t_labels))
            {
                return false;
            }
        }

        // 2. Scoped Capacity constraints (steady-state and transient migration peak).
        for &(r_idx, ref scope_key, max_util, max_abs, transient) in &self.scoped_caps {
            let dem = demands[r_idx];
            if dem <= 0.0 {
                continue;
            }
            if let Some(sv) = t_spec.scopes.get(scope_key) {
                let key = (scope_key.clone(), sv.clone(), r_idx);
                let used = self.scope_res_used.get(&key).copied().unwrap_or(0.0);
                let cap = self.scope_res_cap.get(&key).copied().unwrap_or(0.0);
                let mut lim = f64::INFINITY;
                if let Some(mu) = max_util {
                    lim = lim.min(cap * mu);
                }
                if let Some(ma) = max_abs {
                    lim = lim.min(ma);
                }
                if used + dem > lim + EPSILON {
                    return false;
                }
                if transient {
                    let base = self
                        .scope_res_transient_base
                        .get(&key)
                        .copied()
                        .unwrap_or(0.0);
                    let inc = self
                        .scope_res_transient_incoming
                        .get(&key)
                        .copied()
                        .unwrap_or(0.0);
                    if base + inc + dem > lim + EPSILON {
                        return false;
                    }
                }
            }
        }

        // 3. Hard Quota constraints.
        for &hq_pos in ctx.matching_hard_quotas {
            let hq = &self.hard_quotas[hq_pos];
            if hq.target_mask[t] {
                let inc = match hq.resource_idx {
                    Some(ri) => demands[ri],
                    None => 1.0,
                };
                if inc > 0.0 && state.quota_used[hq.quota_idx] + inc > hq.limit + EPSILON {
                    return false;
                }
            }
        }

        // 4. Spread constraints (max_per_target / max_per_scope).
        for (rule_pos, &ci) in self.spread_rules.iter().enumerate() {
            if let ConstraintSpec::Spread {
                group,
                where_unit,
                max_per_target,
                scope,
                on_target_label,
                max_per_scope,
                ..
            } = &model.problem.constraints[ci]
            {
                if !where_unit.iter().all(|e| e.matches(unit_name, spec)) {
                    continue;
                }
                let bucket = match group {
                    Some(g) => match spec.groups.get(g) {
                        Some(v) => v.clone(),
                        None => continue,
                    },
                    None => String::new(),
                };
                if let Some(mpt) = max_per_target {
                    let cur = self
                        .spread_target_counts
                        .get(&(rule_pos, bucket.clone(), t))
                        .copied()
                        .unwrap_or(0);
                    if cur + 1 > *mpt {
                        return false;
                    }
                }
                if let Some(mps) = max_per_scope
                    && let Some(loc) = target_location_opt(model, t, scope, on_target_label)
                {
                    let cur = self
                        .spread_scope_counts
                        .get(&(rule_pos, bucket, loc))
                        .copied()
                        .unwrap_or(0);
                    if cur + 1 > *mps {
                        return false;
                    }
                }
            }
        }

        // 5. MaxDistinctGroups constraints.
        for (rule_pos, &ci) in self.distinct_rules.iter().enumerate() {
            if let ConstraintSpec::MaxDistinctGroups {
                group,
                where_unit,
                scope,
                on_target_label,
                max_distinct,
            } = &model.problem.constraints[ci]
            {
                if !where_unit.iter().all(|e| e.matches(unit_name, spec)) {
                    continue;
                }
                let Some(gv) = unit_distinct_group_val(spec, group) else {
                    continue;
                };
                let Some(loc) = target_location_or_target(model, t, scope, on_target_label) else {
                    continue;
                };
                if let Some(map) = self.distinct_counts.get(&(rule_pos, loc))
                    && !map.contains_key(&gv)
                    && map.len() + 1 > *max_distinct
                {
                    return false;
                }
            }
        }

        // 6. Colocate constraints (global and partitioned within_scope / within_target_label).
        for (rule_pos, &ci) in self.colocate_rules.iter().enumerate() {
            if let ConstraintSpec::Colocate {
                group,
                where_unit,
                scope,
                on_target_label,
                within_scope,
                within_target_label,
            } = &model.problem.constraints[ci]
            {
                if !where_unit.iter().all(|e| e.matches(unit_name, spec)) {
                    continue;
                }
                let bucket = match group {
                    Some(g) => match spec.groups.get(g) {
                        Some(v) => v.clone(),
                        None => continue,
                    },
                    None => String::new(),
                };
                let within_val = if within_target_label.is_some() || within_scope.is_some() {
                    match target_location_opt(model, t, within_scope, within_target_label) {
                        Some(w) => w,
                        None => continue,
                    }
                } else {
                    String::new()
                };
                let Some(agreed) = target_location_or_target(model, t, scope, on_target_label)
                else {
                    return false;
                };
                if let Some(map) = self.colocate_counts.get(&(rule_pos, bucket, within_val))
                    && !map.is_empty()
                    && (map.len() > 1 || !map.contains_key(&agreed))
                {
                    return false;
                }
            }
        }

        // 7. Depend constraints: if `spec` is a dependent, target's scope must host its dependency.
        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend {
                group,
                scope,
                dependencies,
            } = &model.problem.constraints[ci]
            {
                let Some(gv) = spec.groups.get(group) else {
                    continue;
                };
                for (dep_a, dep_b) in dependencies {
                    if dep_a == gv {
                        let Some(sv) = t_spec.scopes.get(scope) else {
                            return false;
                        };
                        // Self-dependency ("A", "A") is satisfied by placing "A" itself on any
                        // target carrying the required `scope`.
                        if dep_b == gv {
                            continue;
                        }
                        let cnt = self
                            .depend_counts
                            .get(&(rule_pos, sv.clone(), dep_b.clone()))
                            .copied()
                            .unwrap_or(0);
                        if cnt == 0 {
                            return false;
                        }
                    }
                }
            }
        }

        true
    }

    fn record_placement(&mut self, model: &CompiledModel, ev: PlacementEvent<'_>) {
        if !self.needs_saved_spec {
            return;
        }
        let PlacementEvent {
            unit_name,
            spec,
            t,
            demands,
            sign,
            init_t,
        } = ev;
        let t_spec = &model.problem.targets[&model.target_names[t]];

        for &(r_idx, ref scope_key) in &self.scoped_cap_keys {
            let dem = demands[r_idx];
            if dem > 0.0
                && let Some(sv) = t_spec.scopes.get(scope_key)
            {
                let key = (scope_key.clone(), sv.clone(), r_idx);
                if sign > 0 {
                    *self.scope_res_used.entry(key).or_insert(0.0) += (sign as f64) * dem;
                } else if let Entry::Occupied(mut occ) = self.scope_res_used.entry(key) {
                    let next = clamp_neg_drift(*occ.get() + (sign as f64) * dem);
                    if next <= 1e-12 {
                        occ.remove();
                    } else {
                        *occ.get_mut() = next;
                    }
                }
            }
        }

        for &(r_idx, ref scope_key) in &self.scoped_transient_keys {
            let dem = demands[r_idx];
            if dem > 0.0
                && let Some(sv) = t_spec.scopes.get(scope_key)
            {
                let same_init_scope = init_t
                    .and_then(|it| {
                        model.problem.targets[&model.target_names[it]]
                            .scopes
                            .get(scope_key)
                    })
                    .is_some_and(|init_sv| init_sv == sv);
                if !same_init_scope {
                    let key = (scope_key.clone(), sv.clone(), r_idx);
                    if sign > 0 {
                        *self.scope_res_transient_incoming.entry(key).or_insert(0.0) +=
                            (sign as f64) * dem;
                    } else if let Entry::Occupied(mut occ) =
                        self.scope_res_transient_incoming.entry(key)
                    {
                        let next = clamp_neg_drift(*occ.get() + (sign as f64) * dem);
                        if next <= 1e-12 {
                            occ.remove();
                        } else {
                            *occ.get_mut() = next;
                        }
                    }
                }
            }
        }

        for (rule_pos, &ci) in self.spread_rules.iter().enumerate() {
            if let ConstraintSpec::Spread {
                group,
                where_unit,
                max_per_target,
                scope,
                on_target_label,
                max_per_scope,
                ..
            } = &model.problem.constraints[ci]
            {
                if !where_unit.iter().all(|e| e.matches(unit_name, spec)) {
                    continue;
                }
                let bucket = match group {
                    Some(g) => match spec.groups.get(g) {
                        Some(v) => v.clone(),
                        None => continue,
                    },
                    None => String::new(),
                };
                if max_per_target.is_some() {
                    update_count_map(
                        &mut self.spread_target_counts,
                        (rule_pos, bucket.clone(), t),
                        sign,
                    );
                }
                if max_per_scope.is_some()
                    && let Some(loc) = target_location_opt(model, t, scope, on_target_label)
                {
                    update_count_map(
                        &mut self.spread_scope_counts,
                        (rule_pos, bucket, loc),
                        sign,
                    );
                }
            }
        }

        for (rule_pos, &ci) in self.distinct_rules.iter().enumerate() {
            if let ConstraintSpec::MaxDistinctGroups {
                group,
                where_unit,
                scope,
                on_target_label,
                ..
            } = &model.problem.constraints[ci]
            {
                if !where_unit.iter().all(|e| e.matches(unit_name, spec)) {
                    continue;
                }
                let Some(gv) = unit_distinct_group_val(spec, group) else {
                    continue;
                };
                let Some(loc) = target_location_or_target(model, t, scope, on_target_label) else {
                    continue;
                };
                update_nested_count_map(&mut self.distinct_counts, (rule_pos, loc), gv, sign);
            }
        }

        for (rule_pos, &ci) in self.colocate_rules.iter().enumerate() {
            if let ConstraintSpec::Colocate {
                group,
                where_unit,
                scope,
                on_target_label,
                within_scope,
                within_target_label,
            } = &model.problem.constraints[ci]
            {
                if !where_unit.iter().all(|e| e.matches(unit_name, spec)) {
                    continue;
                }
                let bucket = match group {
                    Some(g) => match spec.groups.get(g) {
                        Some(v) => v.clone(),
                        None => continue,
                    },
                    None => String::new(),
                };
                let within_val = if within_target_label.is_some() || within_scope.is_some() {
                    match target_location_opt(model, t, within_scope, within_target_label) {
                        Some(w) => w,
                        None => continue,
                    }
                } else {
                    String::new()
                };
                if let Some(agreed) = target_location_or_target(model, t, scope, on_target_label) {
                    update_nested_count_map(
                        &mut self.colocate_counts,
                        (rule_pos, bucket, within_val),
                        agreed,
                        sign,
                    );
                }
            }
        }

        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend { group, scope, .. } = &model.problem.constraints[ci]
                && let Some(gv) = spec.groups.get(group)
                && let Some(sv) = t_spec.scopes.get(scope)
            {
                update_count_map(
                    &mut self.depend_counts,
                    (rule_pos, sv.clone(), gv.clone()),
                    sign,
                );
            }
        }
    }
}

struct DynamicEntry {
    target_idx: usize,
    demands: Vec<f64>,
    spec: Option<UnitSpec>,
    quota_deltas: Vec<(usize, f64)>,
}

/// Stateful in-memory continual placement session for long-running web servers.
///
/// Keeps the compiled fleet and live [`AssignmentState`] resident in memory so newly arriving
/// threads/tasks can be placed in $O(k \cdot D)$ time (**microseconds**, independent of total
/// active units $N$) without recompiling or rescanning the fleet.
///
/// # Strict & Honest Online Contract
///
/// [`Session::new`] and [`Session::try_from_compiled`] validate the model upfront and return
/// `Err(SolveError::Unsupported(_))` for any batch-only feature that cannot be enforced honestly
/// during single-unit online placement:
/// - **Enforced hard constraints:** `Capacity` (per-target, scoped, and `transient` for both),
///   `Drain`, `Require` (both per-unit and model-level), hard `Quota` (`soft: false`), `Spread`
///   (`max_per_target` and `max_per_scope`), `MaxDistinctGroups`, `Colocate` (global and
///   partitioned), and `Depend` (including safe provider removal/re-placement). Per-target
///   `UnitSpec::target_demand` overrides are respected for both base and dynamic units.
/// - **Scored online goals:** `LastResort`, `ReserveSpecialized` (including exemptions from
///   model-level `Require` rules), `Affinity`, `ConsistentHash`, `Balance` (`Squares` and
///   `Concentrate`), `SoftCapacity`, `QuotaOverage` (over `Quota { soft: true }`),
///   `ResourceRatio`, `Pack`, and `FixedCost`.
/// - **Rejected batch-only features (`Err(SolveError::Unsupported(_))`):** `UnitSpec::splittable`
///   / `SplitSpec`, `Spread.min_scopes >= 1`, `MaxChurn`, active `DampingSpec` / move penalties,
///   and batch-only goals (`Balance::Linear`, `Balance::Max`, `PeakQuotaUtilization`,
///   `MinimizeMovement`, `MovedResource`) with `weight > 0.0`.
///   Use a batch [`Solver`] ([`GreedyEngine`], [`crate::LocalSearchEngine`], [`crate::PopEngine`],
///   or [`crate::ExhaustiveEngine`]) for models requiring those features.
pub struct Session {
    model: CompiledModel,
    state: AssignmentState,
    extra: ExtraTrackers,
    /// Dynamically placed units added after initial session creation.
    dynamic_assignments: BTreeMap<String, DynamicEntry>,
    cursor: usize,
    has_affinity: bool,
    affinity_dirty_all: bool,
    /// `key_field` for each active (`weight > 0.0`) `ConsistentHash` goal.
    consistent_hash_key_fields: Vec<String>,
    /// O(1) map `goal_idx -> slot` in `consistent_hash_key_fields`.
    goal_to_ch_slot: Vec<Option<usize>>,
    scratch_demands: Vec<f64>,
    scratch_target_demands: Vec<f64>,
    scratch_best_score: Vec<f64>,
    scratch_cand_score: Vec<f64>,
    scratch_reserve_exempt: Vec<bool>,
    scratch_matching_requires: Vec<usize>,
    scratch_matching_quotas: Vec<usize>,
    scratch_matching_soft_quotas: Vec<usize>,
    scratch_affinity: Vec<f64>,
    scratch_affinity_touched: Vec<usize>,
    scratch_affinity_pos: Vec<usize>,
    scratch_scope_prefs: Vec<(u32, u32, f64)>,
    scratch_ch_keys: Vec<String>,
    scratch_ch_ranks: Vec<Vec<u32>>,
    scratch_ch_sort: Vec<(u64, usize)>,
}

impl Session {
    fn from_parts(model: CompiledModel, state: AssignmentState) -> Self {
        let extra = ExtraTrackers::build(&model, &state);
        let m = model.num_targets();
        let nr = model.num_resources();
        let nt = model.num_tiers();
        let ng = model.goals.len();
        let mut has_affinity = false;
        let mut consistent_hash_key_fields = Vec::new();
        let mut goal_to_ch_slot = vec![None; ng];
        for (g_idx, g) in model.goals.iter().enumerate() {
            if g.weight <= 0.0 {
                continue;
            }
            match &g.kind {
                CompiledGoalKind::Affinity => {
                    has_affinity = true;
                }
                CompiledGoalKind::ConsistentHash { .. } => {
                    if let Some(GoalSpec {
                        kind: GoalKind::ConsistentHash { key_field },
                        ..
                    }) = model.problem.goals.get(g_idx)
                    {
                        let slot = consistent_hash_key_fields.len();
                        consistent_hash_key_fields.push(key_field.clone());
                        goal_to_ch_slot[g_idx] = Some(slot);
                    }
                }
                _ => {}
            }
        }
        let num_ch = consistent_hash_key_fields.len();
        let use_ch_ranks = num_ch > 0 && m <= SESSION_CH_EXACT_RANK_LIMIT;
        Self {
            model,
            state,
            extra,
            dynamic_assignments: BTreeMap::new(),
            cursor: 0,
            has_affinity,
            affinity_dirty_all: false,
            consistent_hash_key_fields,
            goal_to_ch_slot,
            scratch_demands: vec![0.0; nr],
            scratch_target_demands: vec![0.0; nr],
            scratch_best_score: vec![0.0; nt],
            scratch_cand_score: vec![0.0; nt],
            scratch_reserve_exempt: vec![false; ng],
            scratch_matching_requires: Vec::new(),
            scratch_matching_quotas: Vec::new(),
            scratch_matching_soft_quotas: Vec::new(),
            scratch_affinity: if has_affinity { vec![0.0; m] } else { Vec::new() },
            scratch_affinity_touched: Vec::new(),
            scratch_affinity_pos: Vec::new(),
            scratch_scope_prefs: Vec::new(),
            scratch_ch_keys: vec![String::new(); num_ch],
            scratch_ch_ranks: if use_ch_ranks {
                vec![vec![0u32; m]; num_ch]
            } else {
                Vec::new()
            },
            scratch_ch_sort: if use_ch_ranks {
                Vec::with_capacity(m)
            } else {
                Vec::new()
            },
        }
    }

    /// Initializes a live session from a base [`Problem`], solving any initial pending units
    /// with [`GreedyEngine`] under the given [`Budget`].
    ///
    /// Returns `Err(SolveError::Compile(_))` if `problem` fails validation,
    /// `Err(SolveError::Unsupported(_))` if `problem` uses batch-only constraints or goals that
    /// [`Session`] does not enforce online, or `Err(SolveError::InvalidState(_))` if the initial
    /// or solved placement violates hard constraints.
    pub fn new(problem: Problem, budget: Budget) -> Result<Self, SolveError> {
        let model = CompiledModel::compile(problem)?;
        validate_session_model(&model)?;
        let units = model.units_to_place();
        let state = if !units.is_empty() {
            let sol = GreedyEngine.solve_compiled(&model, budget.with_explanations(false))?;
            if let Some(v) = sol.violations.first() {
                return Err(SolveError::InvalidState(format!(
                    "initial placement violates hard constraint '{}': {}",
                    v.kind, v.detail
                )));
            }
            let mut st = AssignmentState::new(&model);
            for (u_name, t_name) in &sol.assignments {
                let &u_idx = model.unit_index.get(u_name).ok_or_else(|| {
                    SolveError::InvalidState(format!(
                        "unknown unit '{u_name}' in initial assignments"
                    ))
                })?;
                let &t_idx = model.target_index.get(t_name).ok_or_else(|| {
                    SolveError::InvalidState(format!(
                        "unknown target '{t_name}' for unit '{u_name}' in initial assignments"
                    ))
                })?;
                st.place(&model, u_idx, t_idx);
            }
            st
        } else {
            let _ = budget;
            let st = model.initial_state_for_solving();
            let mut initial_map = BTreeMap::new();
            for (u_idx, assigned) in st.unit_to_target.iter().enumerate() {
                if let Some(t_idx) = *assigned {
                    initial_map.insert(
                        model.unit_names[u_idx].clone(),
                        model.target_names[t_idx].clone(),
                    );
                }
            }
            let violations = crate::verifier::verify_independent(&model.problem, &initial_map);
            if let Some(v) = violations.first() {
                return Err(SolveError::InvalidState(format!(
                    "initial placement violates hard constraint '{}': {}",
                    v.kind, v.detail
                )));
            }
            st
        };
        Ok(Self::from_parts(model, state))
    }

    /// Initializes a live session from an already-solved [`CompiledModel`] and assignments map,
    /// returning `Err(SolveError::Unsupported(_))` if `model` uses batch-only constraints or
    /// goals, or `Err(SolveError::InvalidState(_))` if `assignments` references unknown
    /// units/targets or violates hard constraints.
    pub fn try_from_compiled(
        model: CompiledModel,
        assignments: &BTreeMap<String, String>,
    ) -> Result<Self, SolveError> {
        validate_session_model(&model)?;
        let mut state = AssignmentState::new(&model);
        for (u_name, t_name) in assignments {
            let &u_idx = model.unit_index.get(u_name).ok_or_else(|| {
                SolveError::InvalidState(format!("unknown unit '{u_name}' in initial assignments"))
            })?;
            let &t_idx = model.target_index.get(t_name).ok_or_else(|| {
                SolveError::InvalidState(format!(
                    "unknown target '{t_name}' for unit '{u_name}' in initial assignments"
                ))
            })?;
            state.place(&model, u_idx, t_idx);
        }
        let violations = crate::verifier::verify_independent(&model.problem, assignments);
        if let Some(v) = violations.first() {
            return Err(SolveError::InvalidState(format!(
                "initial assignments violate hard constraint '{}': {}",
                v.kind, v.detail
            )));
        }
        Ok(Self::from_parts(model, state))
    }

    /// Initializes a live session from an already-solved [`CompiledModel`] and assignments map.
    ///
    /// # Panics
    ///
    /// Panics if `model` uses batch-only constraints or goals unsupported by [`Session`], or if
    /// `assignments` references unknown units/targets or violates hard constraints.
    /// Prefer [`Session::try_from_compiled`] when handling arbitrary or untrusted models.
    pub fn from_compiled(model: CompiledModel, assignments: &BTreeMap<String, String>) -> Self {
        Self::try_from_compiled(model, assignments)
            .expect("Session::from_compiled received an unsupported model or invalid initial state")
    }

    fn apply_dynamic_entry(&mut self, unit_name: &str, entry: &DynamicEntry) {
        let nr = self.model.num_resources();
        let t = entry.target_idx;
        self.state.target_unit_count[t] += 1;
        for (r, &d) in entry.demands.iter().enumerate() {
            let slot = t * nr + r;
            self.state.target_used[slot] += d;
            self.state.target_transient_incoming[slot] += d;
        }
        for &(quota_idx, inc) in &entry.quota_deltas {
            self.state.quota_used[quota_idx] += inc;
        }
        if let Some(ref spec) = entry.spec {
            self.extra.record_placement(
                &self.model,
                PlacementEvent {
                    unit_name,
                    spec,
                    t,
                    demands: &entry.demands,
                    sign: 1,
                    init_t: None,
                },
            );
        }
    }

    fn unapply_dynamic_entry(&mut self, unit_name: &str, entry: &DynamicEntry) {
        let nr = self.model.num_resources();
        let t = entry.target_idx;
        self.state.target_unit_count[t] -= 1;
        let target_empty = self.state.target_unit_count[t] == 0;
        for (r, &d) in entry.demands.iter().enumerate() {
            let slot = t * nr + r;
            if target_empty {
                self.state.target_used[slot] = 0.0;
                self.state.target_transient_incoming[slot] = 0.0;
            } else {
                self.state.target_used[slot] = clamp_neg_drift(self.state.target_used[slot] - d);
                self.state.target_transient_incoming[slot] =
                    clamp_neg_drift(self.state.target_transient_incoming[slot] - d);
            }
        }
        for &(quota_idx, inc) in &entry.quota_deltas {
            self.state.quota_used[quota_idx] =
                clamp_neg_drift(self.state.quota_used[quota_idx] - inc);
        }
        if let Some(ref spec) = entry.spec {
            self.extra.record_placement(
                &self.model,
                PlacementEvent {
                    unit_name,
                    spec,
                    t,
                    demands: &entry.demands,
                    sign: -1,
                    init_t: None,
                },
            );
        }
    }

    /// Places a single newly arriving (or re-placed dynamic) unit atomically onto one target in
    /// $O(k \cdot D)$ time (typically microseconds even when 500,000 units are already active).
    ///
    /// Returns `None` without modifying live state if:
    /// - `spec` carries batch/rebalance-only fields (`splittable`, `split`, `assigned`, `pinned`,
    ///   `cooldown`, or non-zero/non-finite `stickiness`),
    /// - `unit_name` collides with a base unit compiled into the session model,
    /// - any demand in `spec.demand` or `spec.target_demand` is negative or non-finite,
    /// - any preference in `spec.prefer` has a non-finite score or invalid target/scope fields, or
    /// - no feasible target satisfies the hard constraints (when re-placing an existing dynamic
    ///   unit, its previous placement is atomically restored).
    pub fn place_unit(&mut self, unit_name: impl Into<String>, spec: &UnitSpec) -> Option<String> {
        if spec.splittable
            || spec.split.is_some()
            || spec.assigned.is_some()
            || spec.pinned
            || spec.cooldown
            || !spec.stickiness.is_finite()
            || spec.stickiness != 0.0
        {
            return None;
        }
        let unit_name = unit_name.into();
        if !self.model.unit_index.is_empty() && self.model.unit_index.contains_key(&unit_name) {
            return None;
        }
        let m = self.model.num_targets();
        if m == 0 {
            return None;
        }
        let nr = self.model.num_resources();
        self.scratch_demands.fill(0.0);
        for (r_name, &d) in &spec.demand {
            if !d.is_finite() || d < 0.0 {
                return None;
            }
            if let Some(&r_idx) = self.model.resource_index.get(r_name) {
                self.scratch_demands[r_idx] = d;
            }
        }
        let has_target_demand = !spec.target_demand.is_empty();
        if has_target_demand {
            for res_map in spec.target_demand.values() {
                for &d in res_map.values() {
                    if !d.is_finite() || d < 0.0 {
                        return None;
                    }
                }
            }
        }
        for pref in &spec.prefer {
            if !pref.score.is_finite() {
                return None;
            }
            let valid_shape = matches!(
                (&pref.target, &pref.scope, &pref.scope_value),
                (Some(_), None, None) | (None, Some(_), Some(_))
            );
            if !valid_shape {
                return None;
            }
        }

        // If re-placing an existing dynamic unit, temporarily unapply it while keeping `old_entry`
        // so we can roll back atomically if no feasible target exists for the new `spec`.
        let old_entry = self.dynamic_assignments.remove(&unit_name);
        if let Some(ref entry) = old_entry {
            self.unapply_dynamic_entry(&unit_name, entry);
        }

        // If the temporarily removed unit was the sole provider of an active `Depend` dependent,
        // the replacement must keep the same provider group and remain within every such scope.
        let required_depend_scopes = if let Some(ref entry) = old_entry
            && let Some(ref old_spec) = entry.spec
            && !self.extra.depend_rules.is_empty()
        {
            match self.extra.required_scopes_for_replace(
                &self.model,
                old_spec,
                entry.target_idx,
                spec,
            ) {
                Some(reqs) => reqs,
                None => {
                    if let Some(entry) = old_entry {
                        self.apply_dynamic_entry(&unit_name, &entry);
                        self.dynamic_assignments.insert(unit_name, entry);
                    }
                    return None;
                }
            }
        } else {
            Vec::new()
        };

        // Precompute which model-level Require rules, hard quotas, and soft quotas match this
        // arriving unit (empty for simple fleets).
        self.scratch_matching_requires.clear();
        self.scratch_matching_quotas.clear();
        self.scratch_matching_soft_quotas.clear();
        if self.extra.active {
            for &ci in &self.extra.require_rules {
                if let ConstraintSpec::Require { where_unit, .. } =
                    &self.model.problem.constraints[ci]
                    && where_unit.iter().all(|e| e.matches(&unit_name, spec))
                {
                    self.scratch_matching_requires.push(ci);
                }
            }
            for (hq_pos, hq) in self.extra.hard_quotas.iter().enumerate() {
                if let ConstraintSpec::Quota { where_unit, .. } =
                    &self.model.problem.constraints[hq.problem_ci]
                    && where_unit.iter().all(|e| e.matches(&unit_name, spec))
                {
                    self.scratch_matching_quotas.push(hq_pos);
                }
            }
            for (sq_pos, sq) in self.extra.soft_quotas.iter().enumerate() {
                if let ConstraintSpec::Quota { where_unit, .. } =
                    &self.model.problem.constraints[sq.problem_ci]
                    && where_unit.iter().all(|e| e.matches(&unit_name, spec))
                {
                    self.scratch_matching_soft_quotas.push(sq_pos);
                }
            }
        }

        // Populate affinity scratch buffer ONLY when the model has an active Affinity goal and the
        // arriving unit specifies preferences (zero overhead on empty `spec.prefer`).
        let has_prefer = self.has_affinity && !spec.prefer.is_empty();
        let mut has_scope_prefer = false;
        self.scratch_affinity_pos.clear();
        self.scratch_scope_prefs.clear();
        if has_prefer {
            if self.affinity_dirty_all {
                self.scratch_affinity.fill(0.0);
                self.affinity_dirty_all = false;
                self.scratch_affinity_touched.clear();
            } else {
                for idx in self.scratch_affinity_touched.drain(..) {
                    self.scratch_affinity[idx] = 0.0;
                }
            }
            for pref in &spec.prefer {
                match (&pref.target, &pref.scope, &pref.scope_value) {
                    (Some(t_name), None, None) => {
                        if let Some(&t_idx) = self.model.target_index.get(t_name) {
                            self.scratch_affinity[t_idx] += pref.score;
                            self.scratch_affinity_touched.push(t_idx);
                        }
                    }
                    (None, Some(s_key), Some(s_val)) => {
                        has_scope_prefer = true;
                        if let Some(&kid) = self.model.scope_pref_key_index.get(s_key) {
                            if let Some(&vid) = self.model.scope_pref_val_index[kid].get(s_val) {
                                self.scratch_scope_prefs.push((kid as u32, vid, pref.score));
                            }
                        } else {
                            self.affinity_dirty_all = true;
                            for (t_idx, scopes) in self.model.target_scopes.iter().enumerate() {
                                if scopes.get(s_key).is_some_and(|v| v == s_val) {
                                    self.scratch_affinity[t_idx] += pref.score;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            // Probe only targets with net positive preference during large-fleet sampling so
            // negative disaffinity entries never poison `best_t` before the full-fleet fallback.
            if !has_scope_prefer {
                for &t_idx in &self.scratch_affinity_touched {
                    if self.scratch_affinity[t_idx] > 0.0 {
                        self.scratch_affinity_pos.push(t_idx);
                    }
                }
            }
        }

        // Resolve ConsistentHash keys (and exact HRW ranks for M <= SESSION_CH_EXACT_RANK_LIMIT)
        // into reusable scratch buffers with zero heap allocation on the hot path.
        let use_ch_ranks =
            !self.consistent_hash_key_fields.is_empty() && m <= SESSION_CH_EXACT_RANK_LIMIT;
        if !self.consistent_hash_key_fields.is_empty() {
            for (slot, key_field) in self.consistent_hash_key_fields.iter().enumerate() {
                resolve_hash_key_into(key_field, &unit_name, spec, &mut self.scratch_ch_keys[slot]);
                if use_ch_ranks {
                    let key = &self.scratch_ch_keys[slot];
                    self.scratch_ch_sort.clear();
                    for (t_idx, t_name) in self.model.target_names.iter().enumerate() {
                        self.scratch_ch_sort.push((hrw_hash(key, t_name), t_idx));
                    }
                    self.scratch_ch_sort
                        .sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    let row = &mut self.scratch_ch_ranks[slot];
                    for (rank, &(_, t_idx)) in self.scratch_ch_sort.iter().enumerate() {
                        row[t_idx] = rank as u32;
                    }
                }
            }
        }

        // Precompute exact per-goal ReserveSpecialized exemptions (zero heap allocation),
        // matching `compiled.rs` by inspecting both `spec.require` and matching model-level
        // `ConstraintSpec::Require` rules.
        for (g_idx, g) in self.model.goals.iter().enumerate() {
            self.scratch_reserve_exempt[g_idx] = match &g.kind {
                CompiledGoalKind::ReserveSpecialized { label, value, .. } => {
                    spec.require
                        .iter()
                        .any(|e| e.requires_capability(label, value))
                        || self.scratch_matching_requires.iter().any(|&ci| {
                            matches!(
                                &self.model.problem.constraints[ci],
                                ConstraintSpec::Require { require_target, .. }
                                    if require_target
                                        .iter()
                                        .any(|e| e.requires_capability(label, value))
                            )
                        })
                }
                _ => false,
            };
        }

        // Candidate window: scan all targets for M <= 256 (or when ConsistentHash or a scope
        // preference requires deterministic full-fleet evaluation), otherwise scan a deterministic
        // 128-target uniform grid spanning [0..m) with rotating offset across arrivals (plus any
        // explicitly preferred targets, and falling back to a full scan if no candidate fits).
        let sample_large =
            m > 256 && self.consistent_hash_key_fields.is_empty() && !has_scope_prefer;
        let offset = if sample_large { self.cursor % m } else { 0 };
        self.cursor = self.cursor.wrapping_add(1);

        let mut best_t: Option<usize> = None;
        let model = &self.model;
        let state = &self.state;
        let extra = &self.extra;
        let base_demands = &self.scratch_demands;
        let target_demands_buf = &mut self.scratch_target_demands;
        let reserve_exempt = &self.scratch_reserve_exempt;
        let affinity = &self.scratch_affinity;
        let affinity_pos = &self.scratch_affinity_pos;
        let scope_prefs = &self.scratch_scope_prefs;
        let matching_soft_quotas = &self.scratch_matching_soft_quotas;
        let goal_to_ch_slot = &self.goal_to_ch_slot;
        let ch_keys = &self.scratch_ch_keys;
        let ch_ranks = &self.scratch_ch_ranks;
        let arrival_ctx = ArrivalCtx {
            unit_name: &unit_name,
            spec,
            matching_requires: &self.scratch_matching_requires,
            matching_hard_quotas: &self.scratch_matching_quotas,
            required_depend_scopes: &required_depend_scopes,
        };
        let best_score = &mut self.scratch_best_score;
        let cand_score = &mut self.scratch_cand_score;

        let mut eval_one = |t: usize, best_t: &mut Option<usize>| {
            if model.drained[t] {
                return;
            }
            let t_labels = &model.target_labels[t];
            if !spec.require.iter().all(|e| e.matches(t_labels)) {
                return;
            }
            let demands_for_t: &[f64] = if has_target_demand
                && let Some(td_map) = spec.target_demand.get(&model.target_names[t])
            {
                target_demands_buf.copy_from_slice(base_demands);
                for (r_name, &d) in td_map {
                    if let Some(&r_idx) = model.resource_index.get(r_name) {
                        target_demands_buf[r_idx] = d;
                    }
                }
                target_demands_buf.as_slice()
            } else {
                base_demands.as_slice()
            };

            // Check per-target capacity limits (including transient peak limits) directly against
            // live `state.target_used` and `state.target_transient_incoming`.
            for &ci in &model.non_quota_constraints {
                if let CompiledConstraint::Capacity {
                    resource_idx,
                    scope_key,
                    transient,
                    target_limits,
                    ..
                } = &model.constraints[ci]
                    && scope_key.is_none()
                {
                    let dem = demands_for_t[*resource_idx];
                    if dem > 0.0 {
                        let slot = t * nr + *resource_idx;
                        if state.target_used[slot] + dem > target_limits[t] + EPSILON {
                            return;
                        }
                        if *transient
                            && model.target_transient_base[slot]
                                + state.target_transient_incoming[slot]
                                + dem
                                > target_limits[t] + EPSILON
                        {
                            return;
                        }
                    }
                }
            }
            if extra.has_hard_checks
                && !extra.can_place(model, state, &arrival_ctx, demands_for_t, t)
            {
                return;
            }

            cand_score.fill(0.0);
            for (g_idx, g) in model.goals.iter().enumerate() {
                let delta = match &g.kind {
                    CompiledGoalKind::LastResort { target_penalties } => target_penalties[t],
                    CompiledGoalKind::ReserveSpecialized {
                        target_has_cap,
                        penalty,
                        ..
                    } => {
                        if target_has_cap[t] && !reserve_exempt[g_idx] {
                            *penalty
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::ConsistentHash { .. } => {
                        if let Some(slot) = goal_to_ch_slot[g_idx] {
                            if use_ch_ranks {
                                ch_ranks[slot][t] as f64
                            } else {
                                let h = hrw_hash(&ch_keys[slot], &model.target_names[t]);
                                ((u64::MAX - h) as f64 / (u64::MAX as f64)) * (m as f64)
                            }
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::Affinity => {
                        if has_prefer {
                            let mut a = affinity[t];
                            if !scope_prefs.is_empty() {
                                let base = t * model.scope_pref_key_count;
                                for &(kid, vid, score) in scope_prefs {
                                    if model.target_scope_pref_val[base + kid as usize] == vid {
                                        a += score;
                                    }
                                }
                            }
                            -a
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::Balance {
                        resource_idx,
                        formula: BalanceFormula::Squares | BalanceFormula::Concentrate,
                    } => {
                        let slot = t * nr + *resource_idx;
                        let inv_sq = model.target_cap_inv_sq[slot];
                        let sq = if inv_sq > 0.0 {
                            let d = demands_for_t[*resource_idx];
                            let cur = state.target_used[slot];
                            d * (d + 2.0 * cur) * inv_sq
                        } else {
                            let cap = model.target_capacity[slot];
                            if cap > 0.0 {
                                let d = demands_for_t[*resource_idx];
                                let cur = state.target_used[slot];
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
                        let slot = t * nr + *resource_idx;
                        let soft = model.target_soft_capacity[slot];
                        let d = demands_for_t[*resource_idx];
                        let cur = state.target_used[slot];
                        (cur + d - soft).max(0.0) - (cur - soft).max(0.0)
                    }
                    CompiledGoalKind::ResourceRatio {
                        resource_a,
                        resource_b,
                        target_ratio,
                    } => {
                        let cap_a = model.target_capacity[t * nr + *resource_a];
                        let cap_b = model.target_capacity[t * nr + *resource_b];
                        let used_a = state.target_used[t * nr + *resource_a];
                        let used_b = state.target_used[t * nr + *resource_b];
                        let d_a = demands_for_t[*resource_a];
                        let d_b = demands_for_t[*resource_b];
                        let before = (*target_ratio * (cap_a - used_a) - (cap_b - used_b)).max(0.0);
                        let after = (*target_ratio * (cap_a - (used_a + d_a))
                            - (cap_b - (used_b + d_b)))
                            .max(0.0);
                        after - before
                    }
                    CompiledGoalKind::Pack => {
                        if state.target_unit_count[t] == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::FixedCost => {
                        if state.target_unit_count[t] == 0 {
                            model.target_fixed_cost[t]
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::QuotaOverage => {
                        let mut ov_delta = 0.0;
                        for &sq_pos in matching_soft_quotas {
                            let sq = &extra.soft_quotas[sq_pos];
                            if sq.target_mask[t] && sq.limit.is_finite() {
                                let inc = match sq.resource_idx {
                                    Some(ri) => demands_for_t[ri],
                                    None => 1.0,
                                };
                                if inc > 0.0 {
                                    let cur = state.quota_used[sq.quota_idx];
                                    ov_delta +=
                                        (cur + inc - sq.limit).max(0.0) - (cur - sq.limit).max(0.0);
                                }
                            }
                        }
                        ov_delta
                    }
                    // Batch-only goals with `weight > 0.0` are rejected by `validate_session_model`;
                    // a zero-weight batch goal contributes 0.0.
                    CompiledGoalKind::Balance {
                        formula: BalanceFormula::Linear | BalanceFormula::Max,
                        ..
                    }
                    | CompiledGoalKind::PeakQuotaUtilization
                    | CompiledGoalKind::MinimizeMovement
                    | CompiledGoalKind::MovedResource { .. }
                    | CompiledGoalKind::DampingMoveCost { .. } => 0.0,
                };
                cand_score[g.tier_idx] += delta * g.weight;
            }

            let is_better = match *best_t {
                None => true,
                Some(bt) => match cmp_dense_lex(cand_score, best_score) {
                    Ordering::Less => true,
                    Ordering::Greater => false,
                    Ordering::Equal => t < bt,
                },
            };
            if is_better {
                *best_t = Some(t);
                best_score.copy_from_slice(cand_score);
            }
        };

        if sample_large {
            // 128-point uniform grid across [0..m): `((k * m) >> 7)` spans the entire fleet with
            // step floor(m/128) or ceil(m/128), and `offset = cursor % m` rotates uniformly so
            // every target is visited within ceil(m/128) arrivals and exactly 128 times per m.
            for k in 0..128usize {
                let raw = offset + (((k as u64) * (m as u64)) >> 7) as usize;
                let t = if raw >= m { raw - m } else { raw };
                eval_one(t, &mut best_t);
            }
            if has_prefer {
                for &t in affinity_pos {
                    eval_one(t, &mut best_t);
                }
            }
            // If the sampled grid found no feasible target, fall back to a full scan so we never
            // falsely reject a unit that fits on an unsampled target.
            if best_t.is_none() {
                for t in 0..m {
                    eval_one(t, &mut best_t);
                }
            }
        } else {
            for t in 0..m {
                eval_one(t, &mut best_t);
            }
        }

        let Some(chosen) = best_t else {
            if let Some(entry) = old_entry {
                self.apply_dynamic_entry(&unit_name, &entry);
                self.dynamic_assignments.insert(unit_name, entry);
            }
            return None;
        };

        // Resolve actual per-target demands for `chosen` so committed counters and `DynamicEntry`
        // match exactly (and `remove_dynamic_unit` subtracts the exact same per-target amounts).
        if has_target_demand
            && let Some(td_map) = spec.target_demand.get(&self.model.target_names[chosen])
        {
            for (r_name, &d) in td_map {
                if let Some(&r_idx) = self.model.resource_index.get(r_name) {
                    self.scratch_demands[r_idx] = d;
                }
            }
        }

        let mut quota_deltas = Vec::new();
        if self.extra.active {
            for &hq_pos in &self.scratch_matching_quotas {
                let hq = &self.extra.hard_quotas[hq_pos];
                if hq.target_mask[chosen] {
                    let inc = match hq.resource_idx {
                        Some(ri) => self.scratch_demands[ri],
                        None => 1.0,
                    };
                    if inc > 0.0 {
                        quota_deltas.push((hq.quota_idx, inc));
                    }
                }
            }
            for &sq_pos in &self.scratch_matching_soft_quotas {
                let sq = &self.extra.soft_quotas[sq_pos];
                if sq.target_mask[chosen] {
                    let inc = match sq.resource_idx {
                        Some(ri) => self.scratch_demands[ri],
                        None => 1.0,
                    };
                    if inc > 0.0 {
                        quota_deltas.push((sq.quota_idx, inc));
                    }
                }
            }
        }
        let saved_spec = if self.extra.needs_saved_spec {
            Some(spec.clone())
        } else {
            None
        };
        let new_entry = DynamicEntry {
            target_idx: chosen,
            demands: self.scratch_demands.clone(),
            spec: saved_spec,
            quota_deltas,
        };
        self.apply_dynamic_entry(&unit_name, &new_entry);
        self.dynamic_assignments.insert(unit_name, new_entry);
        Some(self.model.target_names[chosen].clone())
    }

    /// Removes a dynamically placed unit and frees its resources in $O(D)$ time.
    ///
    /// Returns `false` without mutating state if `unit_name` is not a dynamic unit or if removing
    /// it would orphan an active dependent under a `Depend` constraint.
    pub fn remove_dynamic_unit(&mut self, unit_name: &str) -> bool {
        if self.extra.active
            && !self.extra.depend_rules.is_empty()
            && let Some(entry) = self.dynamic_assignments.get(unit_name)
            && let Some(ref spec) = entry.spec
            && !self.extra.can_remove(&self.model, spec, entry.target_idx)
        {
            return false;
        }
        let Some(entry) = self.dynamic_assignments.remove(unit_name) else {
            return false;
        };
        self.unapply_dynamic_entry(unit_name, &entry);
        true
    }

    pub fn active_unit_count(&self) -> usize {
        self.state.target_unit_count.iter().sum()
    }

    /// Runs a full solve on the base model using any pluggable [`Solver`].
    pub fn solve_base<S: Solver>(
        &self,
        engine: &S,
        budget: Budget,
    ) -> Result<crate::Solution, crate::SolveError> {
        engine.solve_compiled(&self.model, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{LabelExpr, SolveMode, TargetSpec, TargetTier, UnitExpr};
    use crate::verifier::verify_independent;

    #[test]
    fn scoped_capacity_defaults_to_full_utilization_and_handles_duplicate_rules() {
        let mut problem = Problem::builder()
            .target("t0")
            .scope("rack", "r0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .scope("rack", "r0")
            .capacity([("cpu", 10.0)])
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: None,
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: false,
            })
            // Duplicate scoped capacity rule on the same (rack, cpu) with tighter absolute cap.
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: None,
                max_absolute: Some(18.0),
                scope: Some("rack".to_string()),
                transient: false,
            })
            .build();

        let mut session = Session::new(problem.clone(), Budget::default()).unwrap();
        let mut assignments = BTreeMap::new();
        let mut spec = UnitSpec::default();
        spec.demand.insert("cpu".to_string(), 8.0);

        // Two 8-CPU units fit (16 <= 18 <= 20), third must be rejected (24 > 18).
        for i in 0..3 {
            let name = format!("u{i}");
            if let Some(t) = session.place_unit(name.clone(), &spec) {
                problem.units.insert(name.clone(), spec.clone());
                assignments.insert(name, t);
            }
        }
        assert_eq!(assignments.len(), 2);
        assert!(verify_independent(&problem, &assignments).is_empty());

        // Single rule with both max_utilization and max_absolute omitted must default to 1.0 (20.0).
        let mut p_default = Problem::builder()
            .target("t0")
            .scope("rack", "r0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .scope("rack", "r0")
            .capacity([("cpu", 10.0)])
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: None,
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: false,
            })
            .build();
        let mut s_default = Session::new(p_default.clone(), Budget::default()).unwrap();
        let mut asgn_default = BTreeMap::new();
        let mut big = UnitSpec::default();
        big.demand.insert("cpu".to_string(), 10.0);
        for i in 0..3 {
            let name = format!("b{i}");
            if let Some(t) = s_default.place_unit(name.clone(), &big) {
                p_default.units.insert(name.clone(), big.clone());
                asgn_default.insert(name, t);
            }
        }
        assert_eq!(asgn_default.len(), 2);
        assert!(verify_independent(&p_default, &asgn_default).is_empty());
    }

    #[test]
    fn target_demand_respected_for_base_and_dynamic_units_and_cleanup() {
        let mut targets = BTreeMap::new();
        for name in ["t0", "t1"] {
            targets.insert(
                name.to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                    scopes: BTreeMap::from([("rack".to_string(), "r0".to_string())]),
                    ..TargetSpec::default()
                },
            );
        }
        // Base unit uses 8.0 CPU on t0 via target_demand (base demand is only 1.0).
        let mut base_td = BTreeMap::new();
        base_td.insert("t0".to_string(), BTreeMap::from([("cpu".to_string(), 8.0)]));
        let mut units = BTreeMap::new();
        units.insert(
            "base-0".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 1.0)]),
                target_demand: base_td,
                assigned: Some("t0".to_string()),
                pinned: true,
                ..UnitSpec::default()
            },
        );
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
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: None,
                    max_absolute: Some(12.0),
                    scope: Some("rack".to_string()),
                    transient: false,
                },
            ],
            goals: vec![],
            damping: None,
        };
        let mut session = Session::new(problem, Budget::default()).unwrap();

        // Reject negative and NaN target_demand cleanly.
        let mut bad = UnitSpec::default();
        bad.target_demand.insert(
            "t1".to_string(),
            BTreeMap::from([("cpu".to_string(), -2.0)]),
        );
        assert_eq!(session.place_unit("bad-neg", &bad), None);
        bad.target_demand.insert(
            "t1".to_string(),
            BTreeMap::from([("cpu".to_string(), f64::NAN)]),
        );
        assert_eq!(session.place_unit("bad-nan", &bad), None);

        // Dynamic unit needs 5.0 on t0 (won't fit on t0: 8+5 > 10 AND scope 8+5 > 12),
        // but only 3.0 on t1 (fits on t1: 3 <= 10 and scope 8+3 = 11 <= 12).
        let mut dyn_spec = UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 1.0)]),
            ..UnitSpec::default()
        };
        dyn_spec.target_demand.insert(
            "t0".to_string(),
            BTreeMap::from([("cpu".to_string(), 5.0)]),
        );
        dyn_spec.target_demand.insert(
            "t1".to_string(),
            BTreeMap::from([("cpu".to_string(), 3.0)]),
        );
        assert_eq!(
            session.place_unit("dyn-1", &dyn_spec).as_deref(),
            Some("t1")
        );

        // Scope now has 8 + 3 = 11 / 12 used, so a 2.0 CPU unit must be rejected.
        let mut two = UnitSpec::default();
        two.demand.insert("cpu".to_string(), 2.0);
        assert_eq!(session.place_unit("dyn-2", &two), None);

        // Removing dyn-1 must subtract its exact target_demand (3.0), restoring scope usage to 8.0
        // and t1 usage to 0.0 so a 4.0 CPU unit now fits on t1.
        assert!(session.remove_dynamic_unit("dyn-1"));
        let t1_idx = session.model.target_index["t1"];
        assert_eq!(session.state.target_used[t1_idx], 0.0);
        let mut four = UnitSpec::default();
        four.demand.insert("cpu".to_string(), 4.0);
        assert_eq!(session.place_unit("dyn-3", &four).as_deref(), Some("t1"));
    }

    #[test]
    fn base_unit_collision_refused_and_replace_is_atomic() {
        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("base-u")
            .demand([("cpu", 3.0)])
            .assigned("t0")
            .pinned(true)
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let mut spec = UnitSpec::default();
        spec.demand.insert("cpu".to_string(), 4.0);

        // Colliding with a base unit must be refused without mutating state.
        assert_eq!(session.place_unit("base-u", &spec), None);
        assert_eq!(session.active_unit_count(), 1);

        // Place dynamic unit (3 + 4 = 7 / 10 used).
        assert_eq!(session.place_unit("dyn-u", &spec).as_deref(), Some("t0"));
        assert_eq!(session.active_unit_count(), 2);

        // Attempt infeasible re-place (demand 9.0 -> 3 + 9 = 12 > 10): must fail AND restore dyn-u.
        let mut huge = UnitSpec::default();
        huge.demand.insert("cpu".to_string(), 9.0);
        assert_eq!(session.place_unit("dyn-u", &huge), None);
        assert_eq!(session.active_unit_count(), 2);

        // Invalid demand on re-place must also preserve dyn-u untouched.
        let mut neg = UnitSpec::default();
        neg.demand.insert("cpu".to_string(), -1.0);
        assert_eq!(session.place_unit("dyn-u", &neg), None);
        assert_eq!(session.active_unit_count(), 2);

        // Because dyn-u was restored (7 / 10 used), 4.0 cannot fit while 3.0 can.
        assert_eq!(session.place_unit("probe-4", &spec), None);
        let mut three = UnitSpec::default();
        three.demand.insert("cpu".to_string(), 3.0);
        assert_eq!(session.place_unit("probe-3", &three).as_deref(), Some("t0"));
    }

    #[test]
    fn depend_prevents_orphaning_on_remove_and_replace_and_allows_self_dep() {
        let mut targets = BTreeMap::new();
        for (name, nbh) in [("m0", Some("n0")), ("m1", Some("n0")), ("m2", Some("n1")), ("m3", None)]
        {
            let mut scopes = BTreeMap::new();
            if let Some(n) = nbh {
                scopes.insert("nbh".to_string(), n.to_string());
            }
            targets.insert(
                name.to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                    scopes,
                    labels: BTreeMap::from([("host".to_string(), LabelValue::String(name.into()))]),
                    ..TargetSpec::default()
                },
            );
        }
        let problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units: BTreeMap::new(),
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                ConstraintSpec::Depend {
                    group: "svc".to_string(),
                    scope: "nbh".to_string(),
                    dependencies: vec![
                        ("web".to_string(), "db".to_string()),
                        ("self".to_string(), "self".to_string()),
                    ],
                },
            ],
            goals: vec![],
            damping: None,
        };
        let mut session = Session::new(problem, Budget::default()).unwrap();

        // Self-dependency ("self", "self"): cannot land on m3 (missing `nbh`), CAN land on m0.
        let mut self_on_m3 = UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 1.0)]),
            groups: BTreeMap::from([("svc".to_string(), "self".to_string())]),
            require: vec![LabelExpr::eq("host", "m3")],
            ..UnitSpec::default()
        };
        assert_eq!(session.place_unit("self-bad", &self_on_m3), None);
        self_on_m3.require = vec![LabelExpr::eq("host", "m0")];
        assert_eq!(
            session.place_unit("self-ok", &self_on_m3).as_deref(),
            Some("m0")
        );

        // Depend must ignore labels-only `svc=web` (only inspects `spec.groups`).
        let web_label_only = UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 1.0)]),
            labels: BTreeMap::from([("svc".to_string(), LabelValue::String("web".into()))]),
            require: vec![LabelExpr::eq("host", "m2")],
            ..UnitSpec::default()
        };
        assert_eq!(
            session.place_unit("web-lbl", &web_label_only).as_deref(),
            Some("m2")
        );
        assert!(session.remove_dynamic_unit("web-lbl"));

        // Place provider db-1 on m0 (nbh=n0) and dependent web-1 in n0.
        let db_m0 = UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 2.0)]),
            groups: BTreeMap::from([("svc".to_string(), "db".to_string())]),
            require: vec![LabelExpr::eq("host", "m0")],
            ..UnitSpec::default()
        };
        assert_eq!(session.place_unit("db-1", &db_m0).as_deref(), Some("m0"));

        let web_spec = UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 2.0)]),
            groups: BTreeMap::from([("svc".to_string(), "web".to_string())]),
            ..UnitSpec::default()
        };
        let web_t = session.place_unit("web-1", &web_spec).unwrap();
        assert!(web_t == "m0" || web_t == "m1");

        // Removing the sole provider db-1 must be refused.
        assert!(!session.remove_dynamic_unit("db-1"));

        // Re-placing db-1 into another scope (m2, nbh=n1) must be refused and restore db-1 on m0.
        let mut db_m2 = db_m0.clone();
        db_m2.require = vec![LabelExpr::eq("host", "m2")];
        assert_eq!(session.place_unit("db-1", &db_m2), None);

        // Re-placing db-1 with a different group must be refused and restore db-1.
        let mut db_changed = db_m0.clone();
        db_changed
            .groups
            .insert("svc".to_string(), "other".to_string());
        assert_eq!(session.place_unit("db-1", &db_changed), None);

        // Re-placing db-1 onto m1 (same scope nbh=n0) is allowed!
        let mut db_m1 = db_m0.clone();
        db_m1.require = vec![LabelExpr::eq("host", "m1")];
        assert_eq!(session.place_unit("db-1", &db_m1).as_deref(), Some("m1"));

        // Once a second provider db-2 exists in n0, db-1 can be removed; then removing web-1
        // allows db-2 to be removed as well.
        assert_eq!(session.place_unit("db-2", &db_m0).as_deref(), Some("m0"));
        assert!(session.remove_dynamic_unit("db-1"));
        assert!(!session.remove_dynamic_unit("db-2"));
        assert!(session.remove_dynamic_unit("web-1"));
        assert!(session.remove_dynamic_unit("db-2"));
    }

    #[test]
    fn semantic_parity_precedence_groups_vs_labels_and_reserve_exempt() {
        // 1. on_target_label takes precedence over scope; Spread.max_per_scope with both None is a
        //    no-op; Spread/Colocate only inspect spec.groups; MaxDistinctGroups falls back to labels.
        let mut targets = BTreeMap::new();
        targets.insert(
            "t0".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 20.0)]),
                scopes: BTreeMap::from([("zone".to_string(), "z0".to_string())]),
                labels: BTreeMap::from([("rack".to_string(), LabelValue::String("r0".into()))]),
                ..TargetSpec::default()
            },
        );
        targets.insert(
            "t1".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 20.0)]),
                scopes: BTreeMap::from([("zone".to_string(), "z0".to_string())]),
                labels: BTreeMap::from([("rack".to_string(), LabelValue::String("r1".into()))]),
                ..TargetSpec::default()
            },
        );
        let mut problem = Problem {
            version: 1,
            mode: SolveMode::PlacePending,
            targets,
            units: BTreeMap::new(),
            constraints: vec![
                ConstraintSpec::Capacity {
                    resource: "cpu".to_string(),
                    max_utilization: Some(1.0),
                    max_absolute: None,
                    scope: None,
                    transient: false,
                },
                // Both `on_target_label` and `scope` specified: `on_target_label` ("rack") wins,
                // so t0 (r0) and t1 (r1) are distinct locations even though both share zone=z0.
                ConstraintSpec::Spread {
                    group: Some("svc".to_string()),
                    where_unit: vec![],
                    max_per_target: None,
                    scope: Some("zone".to_string()),
                    on_target_label: Some("rack".to_string()),
                    max_per_scope: Some(1),
                    min_scopes: None,
                },
                // max_per_scope with both scope=None and on_target_label=None is a no-op.
                ConstraintSpec::Spread {
                    group: Some("noop_grp".to_string()),
                    where_unit: vec![],
                    max_per_target: None,
                    scope: None,
                    on_target_label: None,
                    max_per_scope: Some(1),
                    min_scopes: None,
                },
                // MaxDistinctGroups falls back to `spec.labels` and honors `on_target_label` first.
                ConstraintSpec::MaxDistinctGroups {
                    group: "tenant".to_string(),
                    where_unit: vec![],
                    scope: Some("zone".to_string()),
                    on_target_label: Some("rack".to_string()),
                    max_distinct: 1,
                },
                // Colocate only inspects `spec.groups` (not `spec.labels`).
                ConstraintSpec::Colocate {
                    group: Some("colo".to_string()),
                    where_unit: vec![],
                    scope: None,
                    on_target_label: None,
                    within_scope: None,
                    within_target_label: None,
                },
            ],
            goals: vec![],
            damping: None,
        };
        let mut session = Session::new(problem.clone(), Budget::default()).unwrap();
        let mut assignments = BTreeMap::new();

        // Two svc=api units fit on t0 (r0) and t1 (r1), third is rejected.
        let mut api = UnitSpec::default();
        api.demand.insert("cpu".to_string(), 1.0);
        api.groups.insert("svc".to_string(), "api".to_string());
        let t_a = session.place_unit("api-0", &api).unwrap();
        let t_b = session.place_unit("api-1", &api).unwrap();
        assert_ne!(t_a, t_b);
        assert_eq!(session.place_unit("api-2", &api), None);
        problem.units.insert("api-0".into(), api.clone());
        problem.units.insert("api-1".into(), api);
        assignments.insert("api-0".into(), t_a);
        assignments.insert("api-1".into(), t_b);

        // Label-only "svc=api" must NOT be blocked by Spread (groups only).
        let mut lbl_only = UnitSpec::default();
        lbl_only.demand.insert("cpu".to_string(), 1.0);
        lbl_only
            .labels
            .insert("svc".to_string(), LabelValue::String("api".into()));
        let t_lbl = session.place_unit("lbl-only", &lbl_only).unwrap();
        problem.units.insert("lbl-only".into(), lbl_only);
        assignments.insert("lbl-only".into(), t_lbl);

        // MaxDistinctGroups with label-only `tenant`: rack r0 and r1 allow 1 distinct tenant each,
        // so tenant A and B fit on different racks while tenant C is rejected.
        for (idx, ten) in ["ten-a", "ten-b"].iter().enumerate() {
            let mut u = UnitSpec::default();
            u.demand.insert("cpu".to_string(), 1.0);
            u.labels
                .insert("tenant".to_string(), LabelValue::String((*ten).into()));
            let name = format!("ten-u-{idx}");
            let t = session.place_unit(name.clone(), &u).unwrap();
            problem.units.insert(name.clone(), u);
            assignments.insert(name, t);
        }
        let mut ten_c = UnitSpec::default();
        ten_c.demand.insert("cpu".to_string(), 1.0);
        ten_c
            .labels
            .insert("tenant".to_string(), LabelValue::String("ten-c".into()));
        assert_eq!(session.place_unit("ten-u-2", &ten_c), None);

        // Colocate ignores label-only `colo=g1`: can place on both t0 and t1 without conflict.
        let mut colo_lbl0 = UnitSpec::default();
        colo_lbl0.demand.insert("cpu".to_string(), 1.0);
        colo_lbl0
            .labels
            .insert("colo".to_string(), LabelValue::String("g1".into()));
        colo_lbl0.require.push(LabelExpr::eq("rack", "r0"));
        let mut colo_lbl1 = colo_lbl0.clone();
        colo_lbl1.require = vec![LabelExpr::eq("rack", "r1")];
        let tc0 = session.place_unit("colo-lbl-0", &colo_lbl0).unwrap();
        let tc1 = session.place_unit("colo-lbl-1", &colo_lbl1).unwrap();
        assert_ne!(tc0, tc1);
        problem.units.insert("colo-lbl-0".into(), colo_lbl0);
        problem.units.insert("colo-lbl-1".into(), colo_lbl1);
        assignments.insert("colo-lbl-0".into(), tc0);
        assignments.insert("colo-lbl-1".into(), tc1);

        // No-op Spread (both scope and on_target_label None) allows 3 units of noop_grp=x.
        let mut noop_u = UnitSpec::default();
        noop_u.demand.insert("cpu".to_string(), 1.0);
        noop_u.groups.insert("noop_grp".to_string(), "x".to_string());
        for i in 0..3 {
            let name = format!("noop-{i}");
            let t = session.place_unit(name.clone(), &noop_u).unwrap();
            problem.units.insert(name.clone(), noop_u.clone());
            assignments.insert(name, t);
        }
        assert!(verify_independent(&problem, &assignments).is_empty());

        // 2. ReserveSpecialized exemption must honor model-level ConstraintSpec::Require.
        let res_prob = Problem::builder()
            .target("a-gpu")
            .label("gpu", "h100")
            .capacity([("cpu", 16.0)])
            .done()
            .target("z-cpu")
            .label("gpu", "none")
            .capacity([("cpu", 16.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Require {
                where_unit: vec![UnitExpr::label_eq("needs_gpu", true)],
                require_target: vec![LabelExpr::eq("gpu", "h100")],
            })
            .goal(GoalSpec {
                priority: 0,
                weight: 10.0,
                kind: GoalKind::ReserveSpecialized {
                    label: "gpu".to_string(),
                    value: LabelValue::String("h100".to_string()),
                    penalty: 10.0,
                },
            })
            .build();
        let mut res_sess = Session::new(res_prob, Budget::default()).unwrap();
        // Unit has empty `spec.require` but matches model-level Require via label `needs_gpu=true`.
        let mut ml_job = UnitSpec::default();
        ml_job.demand.insert("cpu".to_string(), 4.0);
        ml_job.labels.insert("needs_gpu".to_string(), true.into());
        assert_eq!(
            res_sess.place_unit("ml-1", &ml_job).as_deref(),
            Some("a-gpu")
        );
        assert!(res_sess.scratch_reserve_exempt[0]);
    }

    #[test]
    fn transient_capacity_enforced_and_tracked_on_dynamic_units() {
        // Base unit b0 (cpu=6) starts on t0 (soft_capacity=0) and moves to t1 during initial
        // rebalance, leaving t0 with target_used=0 but target_transient_base=6.0.
        let mut targets = BTreeMap::new();
        targets.insert(
            "t0".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                soft_capacity: BTreeMap::from([("cpu".to_string(), 0.0)]),
                ..TargetSpec::default()
            },
        );
        targets.insert(
            "t1".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                soft_capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                ..TargetSpec::default()
            },
        );
        let mut units = BTreeMap::new();
        units.insert(
            "b0".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 6.0)]),
                assigned: Some("t0".to_string()),
                ..UnitSpec::default()
            },
        );
        let mut problem = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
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
                weight: 10.0,
                kind: GoalKind::SoftCapacity {
                    resource: "cpu".to_string(),
                },
            }],
            damping: None,
        };
        let mut session = Session::new(problem.clone(), Budget::default()).unwrap();
        let t0_idx = session.model.target_index["t0"];
        assert_eq!(session.state.target_used[t0_idx], 0.0);
        assert_eq!(session.model.target_transient_base[t0_idx], 6.0);

        // t1 already uses 6/10; t0 has 0 used but 6 transient base (only 4 transient headroom).
        // A 5.0 CPU dynamic unit cannot fit on either t0 (6+5>10) or t1 (6+5>10).
        let mut five = UnitSpec::default();
        five.demand.insert("cpu".to_string(), 5.0);
        assert_eq!(session.place_unit("d-five", &five), None);

        // Two 4.0 CPU units fit (one on t1: 6+4=10, one on t0: transient 6+4=10),
        // third 1.0 CPU unit is rejected (transient 6+4+1 > 10 on t0, 10+1 > 10 on t1).
        let mut four = UnitSpec::default();
        four.demand.insert("cpu".to_string(), 4.0);
        let p1 = session.place_unit("d-1", &four).unwrap();
        let p2 = session.place_unit("d-2", &four).unwrap();
        assert_ne!(p1, p2);
        let mut one = UnitSpec::default();
        one.demand.insert("cpu".to_string(), 1.0);
        assert_eq!(session.place_unit("d-3", &one), None);

        // Removing the dynamic unit on t0 frees its transient incoming usage so another 4.0 fits.
        let t0_unit = if p1 == "t0" { "d-1" } else { "d-2" };
        let t1_unit = if p1 == "t0" { "d-2" } else { "d-1" };
        assert!(session.remove_dynamic_unit(t0_unit));
        assert_eq!(session.state.target_transient_incoming[t0_idx], 0.0);
        assert_eq!(session.place_unit("d-4", &four).as_deref(), Some("t0"));

        // Independently verify combined base + dynamic assignments against transient Capacity.
        problem.units.insert(t1_unit.to_string(), four.clone());
        problem.units.insert("d-4".to_string(), four);
        let mut assignments = BTreeMap::new();
        assignments.insert("b0".to_string(), "t1".to_string());
        assignments.insert(t1_unit.to_string(), "t1".to_string());
        assignments.insert("d-4".to_string(), "t0".to_string());
        assert!(verify_independent(&problem, &assignments).is_empty());
    }

    #[test]
    fn extra_trackers_prunes_zero_counters_and_clamps_float_drift() {
        let problem = Problem::builder()
            .target("t0")
            .scope("rack", "r0")
            .label("zone", "z0")
            .capacity([("cpu", 10.0)])
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: true,
            })
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                where_unit: vec![],
                max_per_target: Some(4),
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: Some(4),
                min_scopes: None,
            })
            .constraint(ConstraintSpec::MaxDistinctGroups {
                group: "tenant".to_string(),
                where_unit: vec![],
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_distinct: 4,
            })
            .constraint(ConstraintSpec::Colocate {
                group: Some("job".to_string()),
                where_unit: vec![],
                scope: Some("rack".to_string()),
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            })
            .constraint(ConstraintSpec::Depend {
                group: "role".to_string(),
                scope: "rack".to_string(),
                dependencies: vec![("child".to_string(), "parent".to_string())],
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some(10.0),
                max_share: None,
                soft: false,
            })
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        for i in 0..200 {
            let mut spec = UnitSpec::default();
            spec.demand.insert("cpu".to_string(), 0.5);
            spec.groups.insert("svc".to_string(), format!("svc-{i}"));
            spec.groups.insert("tenant".to_string(), format!("ten-{i}"));
            spec.groups.insert("job".to_string(), format!("job-{i}"));
            spec.groups.insert("role".to_string(), "parent".to_string());
            let name = format!("ephemeral-{i}");
            assert_eq!(session.place_unit(name.clone(), &spec).as_deref(), Some("t0"));
            assert!(session.remove_dynamic_unit(&name));
        }

        // All ExtraTrackers maps must be completely empty (zero leaked ephemeral keys).
        assert!(session.extra.spread_target_counts.is_empty());
        assert!(session.extra.spread_scope_counts.is_empty());
        assert!(session.extra.distinct_counts.is_empty());
        assert!(session.extra.colocate_counts.is_empty());
        assert!(session.extra.depend_counts.is_empty());
        assert!(session.extra.scope_res_used.is_empty());
        assert!(session.extra.scope_res_transient_incoming.is_empty());

        // Exercise tiny negative float drift clamping while target_unit_count > 0:
        // in IEEE-754 f64, `0.7 + 0.1 - 0.1 - 0.7 == -1.11e-16`.
        let zero = UnitSpec::default();
        assert!(session.place_unit("f-anchor", &zero).is_some());
        let mut a = UnitSpec::default();
        a.demand.insert("cpu".to_string(), 0.7);
        let mut b = UnitSpec::default();
        b.demand.insert("cpu".to_string(), 0.1);
        assert!(session.place_unit("f-a", &a).is_some());
        assert!(session.place_unit("f-b", &b).is_some());
        assert!(session.remove_dynamic_unit("f-b"));
        assert!(session.remove_dynamic_unit("f-a"));
        assert_eq!(session.state.target_used[0], 0.0);
        assert_eq!(session.state.target_transient_incoming[0], 0.0);
        assert_eq!(session.state.quota_used[0], 0.0);
        assert!(session.extra.scope_res_used.is_empty());
        assert!(session.extra.scope_res_transient_incoming.is_empty());
        assert!(session.remove_dynamic_unit("f-anchor"));
    }

    #[test]
    fn large_fleet_sampling_covers_full_target_space_on_first_arrival() {
        // 383 targets: 0..256 are Secondary, 256..383 are Primary.
        // Old stride = 383 / 128 = 2 skipped 255..382 completely on arrival 0!
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::LastResort {
                    secondary_penalty: 100.0,
                    last_resort_penalty: 1000.0,
                },
            });
        for i in 0..383 {
            let tier = if i < 256 {
                TargetTier::Secondary
            } else {
                TargetTier::Primary
            };
            b = b
                .target(format!("node-{i:03}"))
                .tier(tier)
                .capacity([("cpu", 10.0)])
                .done();
        }
        let mut session = Session::new(b.build(), Budget::default()).unwrap();
        let mut spec = UnitSpec::default();
        spec.demand.insert("cpu".to_string(), 1.0);
        let chosen = session.place_unit("first-arrival", &spec).unwrap();
        let idx: usize = chosen.strip_prefix("node-").unwrap().parse().unwrap();
        assert!(
            idx >= 256,
            "arrival 0 should sample 256..383 and pick a Primary target, got {chosen}"
        );
    }

    #[test]
    fn session_new_respects_budget_during_initial_rebalance() {
        let mut b = Problem::builder().mode(SolveMode::Rebalance);
        for t in 0..4 {
            b = b.target(format!("t{t}")).capacity([("cpu", 100.0)]).done();
        }
        for u in 0..16 {
            b = b
                .unit(format!("u{u:02}"))
                .demand([("cpu", 5.0)])
                .assigned("t0")
                .done();
        }
        let problem = b
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
            .build();

        let zero_budget = Budget {
            max_evaluations: Some(0),
            ..Budget::default()
        };
        let sess_zero = Session::new(problem.clone(), zero_budget).unwrap();
        let sess_full = Session::new(problem, Budget::default()).unwrap();

        // With max_evaluations=0, initial GreedyEngine stops immediately (0 placed / 0 moves),
        // whereas with default budget it places and balances units off t0.
        assert_eq!(sess_zero.active_unit_count(), 0);
        assert_eq!(sess_zero.state.total_moves, 0);
        assert_eq!(sess_full.active_unit_count(), 16);
        assert!(sess_full.state.total_moves > 0);
    }

    #[test]
    fn session_rejects_batch_only_constraints_and_goals() {
        use crate::model::{DampingSpec, SplitSpec};

        let base = || {
            Problem::builder()
                .target("t0")
                .scope("rack", "r0")
                .capacity([("cpu", 10.0)])
                .done()
                .target("t1")
                .scope("rack", "r1")
                .capacity([("cpu", 10.0)])
                .done()
                .capacity_limit("cpu", 1.0)
        };

        // 1. Splittable base unit (`splittable: true` and `split: Some(...)`).
        let p_split = base()
            .unit("u-split")
            .demand([("cpu", 4.0)])
            .splittable(true)
            .done()
            .build();
        assert!(matches!(
            Session::new(p_split.clone(), Budget::default()),
            Err(SolveError::Unsupported(_))
        ));
        let compiled_split = CompiledModel::compile(p_split).unwrap();
        assert!(matches!(
            Session::try_from_compiled(compiled_split, &BTreeMap::new()),
            Err(SolveError::Unsupported(_))
        ));

        let mut p_split_spec = base().build();
        p_split_spec.units.insert(
            "u-sp".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 4.0)]),
                split: Some(SplitSpec::default()),
                ..UnitSpec::default()
            },
        );
        assert!(matches!(
            Session::new(p_split_spec, Budget::default()),
            Err(SolveError::Unsupported(_))
        ));

        // 2. Spread.min_scopes >= 1 (while min_scopes: Some(0) is a no-op and allowed).
        let p_min_scopes = base()
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                where_unit: vec![],
                max_per_target: None,
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: None,
                min_scopes: Some(2),
            })
            .build();
        assert!(matches!(
            Session::new(p_min_scopes, Budget::default()),
            Err(SolveError::Unsupported(_))
        ));

        let p_min_scopes_zero = base()
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                where_unit: vec![],
                max_per_target: Some(2),
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: None,
                min_scopes: Some(0),
            })
            .build();
        assert!(Session::new(p_min_scopes_zero, Budget::default()).is_ok());

        // 3. MaxChurn.
        let p_churn = base().max_churn(Some(5), None).build();
        assert!(matches!(
            Session::new(p_churn, Budget::default()),
            Err(SolveError::Unsupported(_))
        ));

        // 4. Unsupported goals with weight > 0.0.
        let unsupported_goals = [
            GoalSpec::balance("cpu", BalanceFormula::Linear),
            GoalSpec::balance("cpu", BalanceFormula::Max),
            GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::PeakQuotaUtilization,
            },
            GoalSpec::minimize_movement(),
            GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::MovedResource {
                    resource: "cpu".to_string(),
                },
            },
        ];
        for g in unsupported_goals {
            let p = base().goal(g.clone()).build();
            assert!(
                matches!(
                    Session::new(p, Budget::default()),
                    Err(SolveError::Unsupported(_))
                ),
                "expected Session::new to reject unsupported goal {g:?}"
            );

            // A zero-weight goal is inactive and should not be spuriously rejected.
            let mut zero_g = g;
            zero_g.weight = 0.0;
            let p_zero = base().goal(zero_g).build();
            assert!(Session::new(p_zero, Budget::default()).is_ok());
        }

        // Soft quota paired with QuotaOverage IS supported online.
        let p_soft_quota = base()
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some(5.0),
                max_share: None,
                soft: true,
            })
            .goal(GoalSpec::quota_overage())
            .build();
        assert!(Session::new(p_soft_quota, Budget::default()).is_ok());

        // 5. DampingSpec (`move_penalty > 0` or `min_improvement > 0`).
        let p_damp_pen = base()
            .damping(DampingSpec::new().move_penalty(0.5))
            .build();
        assert!(matches!(
            Session::new(p_damp_pen, Budget::default()),
            Err(SolveError::Unsupported(_))
        ));
        let p_damp_imp = base()
            .damping(DampingSpec::new().min_improvement(0.1))
            .build();
        assert!(matches!(
            Session::new(p_damp_imp, Budget::default()),
            Err(SolveError::Unsupported(_))
        ));
    }

    #[test]
    fn place_unit_rejects_splittable_dynamic_arrivals() {
        use crate::model::SplitSpec;

        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let mut normal = UnitSpec::default();
        normal.demand.insert("cpu".to_string(), 3.0);
        assert_eq!(session.place_unit("dyn-a", &normal).as_deref(), Some("t0"));

        // Splittable via boolean flag.
        let mut split_flag = normal.clone();
        split_flag.splittable = true;
        assert_eq!(session.place_unit("dyn-split-1", &split_flag), None);

        // Splittable via SplitSpec.
        let mut split_spec = normal.clone();
        split_spec.split = Some(SplitSpec::default());
        assert_eq!(session.place_unit("dyn-split-2", &split_spec), None);

        // Re-placing existing dynamic unit with splittable=true must reject without removing it.
        assert_eq!(session.place_unit("dyn-a", &split_flag), None);
        assert_eq!(session.active_unit_count(), 1);
    }

    #[test]
    fn place_unit_scores_affinity_target_scope_and_large_fleet() {
        use crate::model::PreferenceSpec;

        let problem = Problem::builder()
            .target("t0")
            .scope("zone", "za")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .scope("zone", "zb")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t2")
            .scope("zone", "zb")
            .capacity([("cpu", 10.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::affinity().priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        // Target preference selects t2 over lexicographically earlier t0/t1.
        let mut pref_t2 = UnitSpec::default();
        pref_t2.demand.insert("cpu".to_string(), 2.0);
        pref_t2.prefer.push(PreferenceSpec {
            target: Some("t2".to_string()),
            scope: None,
            scope_value: None,
            score: 10.0,
        });
        assert_eq!(session.place_unit("u-t2", &pref_t2).as_deref(), Some("t2"));

        // Scope preference for zone=zb with Balance tie-break picks empty t1 over loaded t2.
        let mut pref_zb = UnitSpec::default();
        pref_zb.demand.insert("cpu".to_string(), 2.0);
        pref_zb.prefer.push(PreferenceSpec {
            target: None,
            scope: Some("zone".to_string()),
            scope_value: Some("zb".to_string()),
            score: 5.0,
        });
        assert_eq!(session.place_unit("u-zb", &pref_zb).as_deref(), Some("t1"));

        // Subsequent arrival with empty `spec.prefer` must not see stale affinity (picks empty t0).
        let mut plain = UnitSpec::default();
        plain.demand.insert("cpu".to_string(), 2.0);
        assert_eq!(session.place_unit("u-plain", &plain).as_deref(), Some("t0"));

        // Negative disaffinity steers away from t0 and t1 onto t2.
        let mut avoid = UnitSpec::default();
        avoid.demand.insert("cpu".to_string(), 1.0);
        avoid.prefer.push(PreferenceSpec {
            target: Some("t0".to_string()),
            scope: None,
            scope_value: None,
            score: -10.0,
        });
        avoid.prefer.push(PreferenceSpec {
            target: Some("t1".to_string()),
            scope: None,
            scope_value: None,
            score: -10.0,
        });
        assert_eq!(session.place_unit("u-avoid", &avoid).as_deref(), Some("t2"));

        // Invalid preferences (NaN score or invalid target+scope combination) return None cleanly.
        let mut bad_nan = plain.clone();
        bad_nan.prefer.push(PreferenceSpec {
            target: Some("t0".to_string()),
            scope: None,
            scope_value: None,
            score: f64::NAN,
        });
        assert_eq!(session.place_unit("u-bad-nan", &bad_nan), None);
        let mut bad_shape = plain;
        bad_shape.prefer.push(PreferenceSpec {
            target: Some("t0".to_string()),
            scope: Some("zone".to_string()),
            scope_value: Some("za".to_string()),
            score: 1.0,
        });
        assert_eq!(session.place_unit("u-bad-shape", &bad_shape), None);

        // Large fleet (M = 300 > 256): explicit target preference must be honored despite sampling.
        let mut big_b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::affinity().priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1));
        for i in 0..300 {
            big_b = big_b
                .target(format!("n-{i:03}"))
                .scope("rack", if i == 277 { "special" } else { "std" })
                .capacity([("cpu", 10.0)])
                .done();
        }
        let mut big_sess = Session::new(big_b.build(), Budget::default()).unwrap();
        let mut big_target_pref = UnitSpec::default();
        big_target_pref.demand.insert("cpu".to_string(), 1.0);
        big_target_pref.prefer.push(PreferenceSpec {
            target: Some("n-277".to_string()),
            scope: None,
            scope_value: None,
            score: 50.0,
        });
        assert_eq!(
            big_sess.place_unit("big-t", &big_target_pref).as_deref(),
            Some("n-277")
        );
        let mut big_scope_pref = UnitSpec::default();
        big_scope_pref.demand.insert("cpu".to_string(), 1.0);
        big_scope_pref.prefer.push(PreferenceSpec {
            target: None,
            scope: Some("rack".to_string()),
            scope_value: Some("special".to_string()),
            score: 50.0,
        });
        assert_eq!(
            big_sess.place_unit("big-s", &big_scope_pref).as_deref(),
            Some("n-277")
        );
    }

    #[test]
    fn place_unit_scores_consistent_hash_small_and_large_fleets() {
        // 1. Small fleet (M = 8 <= 64): exact HRW rank matching compiled base units + deterministic
        //    overflow fallback when the home target fills up.
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::consistent_hash("label.project").priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1));
        for i in 0..8 {
            b = b.target(format!("dev-{i}")).capacity([("cpu", 4.0)]).done();
        }
        b = b
            .unit("base-proj")
            .demand([("cpu", 2.0)])
            .label("project", "nessa")
            .done();
        let problem = b.build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let base_t = session.model.target_names[session.state.unit_to_target[0].unwrap()].clone();

        // Dynamic unit with the same label.project="nessa" must land on the exact same HRW home!
        let mut spec = UnitSpec::default();
        spec.demand.insert("cpu".to_string(), 2.0);
        spec.labels
            .insert("project".to_string(), LabelValue::String("nessa".into()));
        let t_same = session.place_unit("dyn-proj-1", &spec).unwrap();
        assert_eq!(t_same, base_t);

        // Home target is now full (4/4 CPU). Next two arrivals for "nessa" must both land on the
        // exact rank-1 deterministic HRW fallback target.
        let mut key_buf = String::new();
        resolve_hash_key_into("label.project", "dyn-proj-2", &spec, &mut key_buf);
        let mut ranked: Vec<(u64, String)> = session
            .model
            .target_names
            .iter()
            .map(|tn| (hrw_hash(&key_buf, tn), tn.clone()))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        assert_eq!(ranked[0].1, base_t);
        let expected_fallback = &ranked[1].1;

        let fb1 = session.place_unit("dyn-proj-2", &spec).unwrap();
        let fb2 = session.place_unit("dyn-proj-3", &spec).unwrap();
        assert_eq!(&fb1, expected_fallback);
        assert_eq!(&fb2, expected_fallback);

        // 2. Large fleet (M = 300 > 256): normalized HRW hash across full fleet with deterministic
        //    placement across arrivals regardless of cursor rotation.
        let mut big_b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::consistent_hash("group.shard").priority(0));
        for i in 0..300 {
            big_b = big_b
                .target(format!("host-{i:03}"))
                .capacity([("cpu", 10.0)])
                .done();
        }
        let mut big_sess = Session::new(big_b.build(), Budget::default()).unwrap();
        let mut shard_spec = UnitSpec::default();
        shard_spec.demand.insert("cpu".to_string(), 2.0);
        shard_spec
            .groups
            .insert("shard".to_string(), "shard-42".to_string());

        let first = big_sess.place_unit("s-0", &shard_spec).unwrap();
        for i in 1..5 {
            assert_eq!(
                big_sess.place_unit(format!("s-{i}"), &shard_spec).unwrap(),
                first,
                "ConsistentHash must deterministically pick the same target across arrivals"
            );
        }
    }

    #[test]
    fn scoped_transient_capacity_enforced_and_verified() {
        let mut targets = BTreeMap::new();
        targets.insert(
            "t0".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                soft_capacity: BTreeMap::from([("cpu".to_string(), 0.0)]),
                scopes: BTreeMap::from([("rack".to_string(), "r0".to_string())]),
                ..TargetSpec::default()
            },
        );
        targets.insert(
            "t1".to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                soft_capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                scopes: BTreeMap::from([("rack".to_string(), "r1".to_string())]),
                ..TargetSpec::default()
            },
        );
        let mut units = BTreeMap::new();
        units.insert(
            "b0".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 6.0)]),
                assigned: Some("t0".to_string()),
                ..UnitSpec::default()
            },
        );
        let mut problem = Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: None,
                max_absolute: Some(10.0),
                scope: Some("rack".to_string()),
                transient: true,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 10.0,
                kind: GoalKind::SoftCapacity {
                    resource: "cpu".to_string(),
                },
            }],
            damping: None,
        };
        let mut session = Session::new(problem.clone(), Budget::default()).unwrap();
        // Base unit b0 moved from r0 (t0) to r1 (t1); r0 has steady used=0 but transient_base=6.
        let t0_idx = session.model.target_index["t0"];
        assert_eq!(session.state.target_used[t0_idx], 0.0);

        // 5.0 CPU cannot fit on r0 (transient 6+5>10) or r1 (steady 6+5>10).
        let mut five = UnitSpec::default();
        five.demand.insert("cpu".to_string(), 5.0);
        assert_eq!(session.place_unit("d-five", &five), None);

        // Two 4.0 CPU units fit (one in r0, one in r1), third 1.0 CPU unit is rejected.
        let mut four = UnitSpec::default();
        four.demand.insert("cpu".to_string(), 4.0);
        let p1 = session.place_unit("d-1", &four).unwrap();
        let p2 = session.place_unit("d-2", &four).unwrap();
        assert_ne!(p1, p2);
        let mut one = UnitSpec::default();
        one.demand.insert("cpu".to_string(), 1.0);
        assert_eq!(session.place_unit("d-3", &one), None);

        // Removing the dynamic unit in r0 frees its scoped transient incoming usage.
        let r0_unit = if p1 == "t0" { "d-1" } else { "d-2" };
        let r1_unit = if p1 == "t0" { "d-2" } else { "d-1" };
        assert!(session.remove_dynamic_unit(r0_unit));
        assert_eq!(session.place_unit("d-4", &four).as_deref(), Some("t0"));

        problem.units.insert(r1_unit.to_string(), four.clone());
        problem.units.insert("d-4".to_string(), four);
        let mut assignments = BTreeMap::new();
        assignments.insert("b0".to_string(), "t1".to_string());
        assignments.insert(r1_unit.to_string(), "t1".to_string());
        assignments.insert("d-4".to_string(), "t0".to_string());
        assert!(verify_independent(&problem, &assignments).is_empty());
    }

    #[test]
    fn session_supports_soft_quota_and_quota_overage_online() {
        // 1. max_absolute soft quota on zone=a (limit 4.0) paired with QuotaOverage:
        //    zone=a target `a0` has cap 10, zone=b target `b0` has cap 6.
        //    Base unit uses 2.0 on `a0`.
        let mut problem = Problem::builder()
            .target("a0")
            .label("zone", "a")
            .capacity([("cpu", 10.0)])
            .done()
            .target("b0")
            .label("zone", "b")
            .capacity([("cpu", 6.0)])
            .done()
            .unit("base-a")
            .demand([("cpu", 2.0)])
            .label("team", "ml")
            .assigned("a0")
            .pinned(true)
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "ml")],
                where_target: vec![LabelExpr::eq("zone", "a")],
                resource: "cpu".to_string(),
                max_absolute: Some(4.0),
                max_share: None,
                soft: true,
            })
            .goal(GoalSpec::quota_overage().priority(0).weight(100.0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            .build();

        let mut session = Session::new(problem.clone(), Budget::default()).unwrap();
        assert!(!session.extra.has_hard_checks);
        assert!(!session.extra.needs_saved_spec);
        assert_eq!(session.state.quota_used[0], 2.0);

        let mut ml_unit = UnitSpec::default();
        ml_unit.demand.insert("cpu".to_string(), 3.0);
        ml_unit
            .labels
            .insert("team".to_string(), LabelValue::String("ml".into()));

        // Placing 3.0 on a0 would incur soft overage (2+3-4 = 1.0); placing on b0 has 0 overage.
        let p1 = session.place_unit("ml-1", &ml_unit).unwrap();
        assert_eq!(p1, "b0");
        assert_eq!(session.state.quota_used[0], 2.0);
        // Quota-only model must not clone UnitSpec into DynamicEntry.
        assert!(session.dynamic_assignments["ml-1"].spec.is_none());

        // Second 3.0 unit fills b0 (6/6) with 0 overage.
        let p2 = session.place_unit("ml-2", &ml_unit).unwrap();
        assert_eq!(p2, "b0");
        assert_eq!(session.state.quota_used[0], 2.0);

        // b0 is now full (6/6), so third 3.0 unit MUST still be placed onto a0 (exceeding the
        // soft quota: 2+3 = 5 > 4, unlike a hard quota which would return None!).
        let p3 = session.place_unit("ml-3", &ml_unit).unwrap();
        assert_eq!(p3, "a0");
        assert_eq!(session.state.quota_used[0], 5.0);

        // Failed re-place of ml-3 (too large for both targets) must roll back quota_used to 5.0.
        let mut huge = ml_unit.clone();
        huge.demand.insert("cpu".to_string(), 20.0);
        assert_eq!(session.place_unit("ml-3", &huge), None);
        assert_eq!(session.state.quota_used[0], 5.0);

        // Removing ml-3 must restore quota_used back to 2.0.
        assert!(session.remove_dynamic_unit("ml-3"));
        assert_eq!(session.state.quota_used[0], 2.0);

        // Re-place ml-3 and verify zero hard violations independently.
        let p3_again = session.place_unit("ml-3", &ml_unit).unwrap();
        assert_eq!(p3_again, "a0");
        let assignments = BTreeMap::from([
            ("base-a".to_string(), "a0".to_string()),
            ("ml-1".to_string(), p1),
            ("ml-2".to_string(), p2),
            ("ml-3".to_string(), p3_again),
        ]);
        for name in ["ml-1", "ml-2", "ml-3"] {
            problem.units.insert(name.to_string(), ml_unit.clone());
        }
        assert!(verify_independent(&problem, &assignments).is_empty());

        // 2. max_share soft quota (0.25 of 20.0 = 5.0) on zone=a vs unconstrained zone=b.
        let share_prob = Problem::builder()
            .target("a0")
            .label("zone", "a")
            .capacity([("cpu", 20.0)])
            .done()
            .target("b0")
            .label("zone", "b")
            .capacity([("cpu", 20.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("zone", "a")],
                resource: "cpu".to_string(),
                max_absolute: None,
                max_share: Some(0.25),
                soft: true,
            })
            .goal(GoalSpec::quota_overage().priority(0).weight(10.0))
            .build();
        let mut share_sess = Session::new(share_prob, Budget::default()).unwrap();
        let mut six = UnitSpec::default();
        six.demand.insert("cpu".to_string(), 6.0);
        // 6.0 exceeds a0's 25% soft share (5.0), so QuotaOverage steers it onto b0.
        assert_eq!(share_sess.place_unit("s-1", &six).as_deref(), Some("b0"));
        assert_eq!(share_sess.state.quota_used[0], 0.0);
        let mut four = UnitSpec::default();
        four.demand.insert("cpu".to_string(), 4.0);
        // 4.0 <= 5.0 fits on lexicographically earlier a0 with 0 overage.
        assert_eq!(share_sess.place_unit("s-2", &four).as_deref(), Some("a0"));
        assert_eq!(share_sess.state.quota_used[0], 4.0);
    }

    #[test]
    fn place_unit_rejects_batch_rebalance_unit_fields() {
        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let mut valid = UnitSpec::default();
        valid.demand.insert("cpu".to_string(), 2.0);
        assert_eq!(session.place_unit("u-ok", &valid).as_deref(), Some("t0"));

        let mut bad_assigned = valid.clone();
        bad_assigned.assigned = Some("t0".to_string());
        let mut bad_pinned = valid.clone();
        bad_pinned.pinned = true;
        let mut bad_cooldown = valid.clone();
        bad_cooldown.cooldown = true;
        let mut bad_sticky_pos = valid.clone();
        bad_sticky_pos.stickiness = 1.5;
        let mut bad_sticky_neg = valid.clone();
        bad_sticky_neg.stickiness = -0.1;
        let mut bad_sticky_nan = valid.clone();
        bad_sticky_nan.stickiness = f64::NAN;
        let mut bad_sticky_inf = valid.clone();
        bad_sticky_inf.stickiness = f64::INFINITY;

        for (tag, bad_spec) in [
            ("assigned", &bad_assigned),
            ("pinned", &bad_pinned),
            ("cooldown", &bad_cooldown),
            ("sticky_pos", &bad_sticky_pos),
            ("sticky_neg", &bad_sticky_neg),
            ("sticky_nan", &bad_sticky_nan),
            ("sticky_inf", &bad_sticky_inf),
        ] {
            assert_eq!(
                session.place_unit(format!("new-{tag}"), bad_spec),
                None,
                "expected new unit with {tag} to be rejected"
            );
            // Re-placing existing dynamic unit with unsupported field must fail atomically.
            assert_eq!(
                session.place_unit("u-ok", bad_spec),
                None,
                "expected re-place with {tag} to be rejected"
            );
            assert_eq!(session.active_unit_count(), 1);
        }
    }

    #[test]
    fn consistent_hash_exact_rank_parity_at_m65() {
        // M = 65 (> old 64 cutoff): rank-0 HRW target is Secondary (penalty 0.5), all others are
        // Primary (penalty 0.0), both ConsistentHash and LastResort in priority 0 (weight 1.0).
        // Under exact HRW ranks `0..64`, rank-0 scores `0.0 + 0.5 = 0.5 < rank-1 (1.0 + 0.0)`,
        // matching CompiledModel; under the old `[0, 1]` formula rank-1 beat rank-0!
        let m = 65usize;
        let key = "proj-scale-check";
        let mut dyn_spec = UnitSpec::default();
        dyn_spec.demand.insert("cpu".to_string(), 2.0);
        dyn_spec
            .labels
            .insert("project".to_string(), LabelValue::String(key.into()));
        let mut resolved_key = String::new();
        resolve_hash_key_into("label.project", "dyn-1", &dyn_spec, &mut resolved_key);
        let mut ranked: Vec<(u64, String)> = (0..m)
            .map(|i| {
                let name = format!("dev-{i:02}");
                (hrw_hash(&resolved_key, &name), name)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let rank0_name = ranked[0].1.clone();
        let rank1_name = ranked[1].1.clone();

        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::consistent_hash("label.project").priority(0).weight(1.0))
            .goal(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::LastResort {
                    secondary_penalty: 0.5,
                    last_resort_penalty: 10.0,
                },
            });
        for i in 0..m {
            let name = format!("dev-{i:02}");
            let tier = if name == rank0_name {
                TargetTier::Secondary
            } else {
                TargetTier::Primary
            };
            b = b.target(name).tier(tier).capacity([("cpu", 4.0)]).done();
        }
        b = b
            .unit("base-proj")
            .demand([("cpu", 2.0)])
            .label("project", key)
            .done();

        let mut session = Session::new(b.build(), Budget::default()).unwrap();
        let base_t = session.model.target_names[session.state.unit_to_target[0].unwrap()].clone();
        assert_eq!(base_t, rank0_name);

        // Must match CompiledModel and pick rank-0 Secondary (fills 4/4 CPU).
        assert_eq!(
            session.place_unit("dyn-1", &dyn_spec).as_deref(),
            Some(rank0_name.as_str())
        );
        // Next arrival overflows cleanly to exact rank-1 Primary.
        assert_eq!(
            session.place_unit("dyn-2", &dyn_spec).as_deref(),
            Some(rank1_name.as_str())
        );
    }

    #[test]
    fn negative_disaffinity_does_not_poison_large_fleet_fallback_scan() {
        use crate::model::PreferenceSpec;

        // M = 300 (> 256 sampling threshold). At cursor=0, the 128-point grid visits
        // `((k * 300) >> 7)`: k=0 -> 0, k=1 -> 2, k=2 -> 4, so indices 1 and 3 are NOT sampled!
        let mut b = Problem::builder()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::affinity().priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1));
        for i in 0..300 {
            b = b.target(format!("n-{i:03}")).capacity([("cpu", 10.0)]).done();
            if i != 1 && i != 3 {
                b = b
                    .unit(format!("fill-{i:03}"))
                    .demand([("cpu", 10.0)])
                    .assigned(format!("n-{i:03}"))
                    .pinned(true)
                    .done();
            }
        }
        let mut session = Session::new(b.build(), Budget::default()).unwrap();

        // Arriving unit has negative disaffinity against n-001 (unsampled, open) while n-003
        // (unsampled, open) is neutral (0.0). Negative disaffinity must NOT prevent the full-fleet
        // fallback scan from finding n-003!
        let mut avoid = UnitSpec::default();
        avoid.demand.insert("cpu".to_string(), 10.0);
        avoid.prefer.push(PreferenceSpec {
            target: Some("n-001".to_string()),
            scope: None,
            scope_value: None,
            score: -100.0,
        });
        assert_eq!(session.place_unit("u-1", &avoid).as_deref(), Some("n-003"));

        // When n-001 is the ONLY remaining open target, full-fleet fallback still places there.
        assert_eq!(session.place_unit("u-2", &avoid).as_deref(), Some("n-001"));
    }

    #[test]
    fn needs_saved_spec_and_positive_residual_drift_pruning() {
        // 1. Require + HardQuota only model must have `needs_saved_spec == false`.
        let req_quota_prob = Problem::builder()
            .target("t0")
            .label("tier", "fast")
            .capacity([("cpu", 10.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Require {
                where_unit: vec![],
                require_target: vec![LabelExpr::eq("tier", "fast")],
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some(8.0),
                max_share: None,
                soft: false,
            })
            .build();
        let mut rq_sess = Session::new(req_quota_prob, Budget::default()).unwrap();
        assert!(rq_sess.extra.active);
        assert!(rq_sess.extra.has_hard_checks);
        assert!(!rq_sess.extra.needs_saved_spec);
        let mut u = UnitSpec::default();
        u.demand.insert("cpu".to_string(), 2.0);
        assert_eq!(rq_sess.place_unit("u0", &u).as_deref(), Some("t0"));
        assert!(rq_sess.dynamic_assignments["u0"].spec.is_none());

        // 2. Positive IEEE-754 residual drift (`0.1 + 0.2 + 0.3 - 0.3 - 0.2 - 0.1 = +8.32e-17`)
        //    must be pruned from `scope_res_used` and `scope_res_transient_incoming`.
        let scoped_prob = Problem::builder()
            .target("t0")
            .scope("rack", "r0")
            .capacity([("cpu", 10.0)])
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: true,
            })
            .build();
        let mut sc_sess = Session::new(scoped_prob, Budget::default()).unwrap();
        assert!(sc_sess.extra.needs_saved_spec);
        for (name, cpu) in [("d1", 0.1), ("d2", 0.2), ("d3", 0.3)] {
            let mut s = UnitSpec::default();
            s.demand.insert("cpu".to_string(), cpu);
            assert_eq!(sc_sess.place_unit(name, &s).as_deref(), Some("t0"));
        }
        for name in ["d3", "d2", "d1"] {
            assert!(sc_sess.remove_dynamic_unit(name));
        }
        assert!(sc_sess.extra.scope_res_used.is_empty());
        assert!(sc_sess.extra.scope_res_transient_incoming.is_empty());
    }

    #[test]
    fn session_rejects_infeasible_initial_state_and_unknown_identities() {
        // Negative 1: Session::new must reject an overloaded fixed initial placement.
        let overloaded = Problem::builder()
            .target("a")
            .capacity([("cpu", 1.0)])
            .done()
            .unit("j")
            .assigned("a")
            .demand([("cpu", 2.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        assert!(matches!(
            Session::new(overloaded.clone(), Budget::default()),
            Err(SolveError::InvalidState(_))
        ));

        // Negative 2: Session::try_from_compiled must reject unknown target names.
        let compiled = CompiledModel::compile(overloaded.clone()).unwrap();
        assert!(matches!(
            Session::try_from_compiled(
                compiled,
                &BTreeMap::from([("j".to_string(), "ghost".to_string())]),
            ),
            Err(SolveError::InvalidState(_))
        ));

        // Negative 3: Session::try_from_compiled must reject unknown unit names.
        let compiled = CompiledModel::compile(overloaded.clone()).unwrap();
        assert!(matches!(
            Session::try_from_compiled(
                compiled,
                &BTreeMap::from([("ghost_unit".to_string(), "a".to_string())]),
            ),
            Err(SolveError::InvalidState(_))
        ));

        // Negative 4: Session::try_from_compiled must reject hard capacity violations.
        let compiled = CompiledModel::compile(overloaded).unwrap();
        assert!(matches!(
            Session::try_from_compiled(
                compiled,
                &BTreeMap::from([("j".to_string(), "a".to_string())]),
            ),
            Err(SolveError::InvalidState(_))
        ));

        // Positive: valid feasible mapping imports cleanly.
        let valid = Problem::builder()
            .target("a")
            .capacity([("cpu", 4.0)])
            .done()
            .unit("j")
            .assigned("a")
            .demand([("cpu", 2.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let compiled = CompiledModel::compile(valid).unwrap();
        let sess = Session::try_from_compiled(
            compiled,
            &BTreeMap::from([("j".to_string(), "a".to_string())]),
        )
        .expect("valid feasible initial state must be accepted");
        assert_eq!(sess.active_unit_count(), 1);
    }
}

