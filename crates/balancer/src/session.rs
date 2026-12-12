use crate::compiled::{
    cmp_dense_lex, hrw_hash, AssignmentState, CompileError, CompiledConstraint, CompiledGoalKind,
    CompiledModel, EPSILON,
};
use crate::model::{ConstraintSpec, GoalKind, LabelValue, Problem, UnitSpec};
use crate::solver::{Budget, GreedyEngine, Solver};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

/// Formats a [`LabelValue`] as a lookup key without wrapping strings in quotes, matching
/// raw `groups` strings when comparing group/label values.
fn label_value_key(v: &LabelValue) -> String {
    match v {
        LabelValue::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// Strictly reads `spec.groups[key]` (matching `CompiledModel` and `verify_independent` for
/// `Spread`, `Colocate`, and `Depend`).
fn unit_group_strict<'a>(spec: &'a UnitSpec, key: &str) -> Option<&'a str> {
    spec.groups.get(key).map(String::as_str)
}

/// Reads `spec.groups[key]`, falling back to `spec.labels[key]` with unquoted string keys
/// (matching `CompiledModel` and `verify_independent` for `MaxDistinctGroups`).
fn unit_group_or_label(spec: &UnitSpec, key: &str) -> Option<String> {
    if let Some(v) = spec.groups.get(key) {
        return Some(v.clone());
    }
    spec.labels.get(key).map(label_value_key)
}

/// Resolves a target location key with `on_target_label` taking precedence over `scope`
/// (matching `CompiledModel::build_target_locations` and `verify_independent`).
/// When both are `None`, returns `Some(target_name)` only if `default_to_target` is `true`.
fn target_location_val(
    model: &CompiledModel,
    t: usize,
    scope: &Option<String>,
    on_target_label: &Option<String>,
    default_to_target: bool,
) -> Option<String> {
    let t_spec = &model.problem.targets[&model.target_names[t]];
    if let Some(lbl) = on_target_label {
        t_spec.labels.get(lbl).map(label_value_key)
    } else if let Some(s) = scope {
        t_spec.scopes.get(s).cloned()
    } else if default_to_target {
        Some(model.target_names[t].clone())
    } else {
        None
    }
}

/// Resolves the Rendezvous (HRW) hash key for a dynamically arriving unit, matching
/// `compiled::resolve_hash_key`.
fn resolve_hash_key(key_field: &str, unit_name: &str, unit: &UnitSpec) -> String {
    if let Some(k) = key_field.strip_prefix("label.") {
        unit.labels
            .get(k)
            .map(ToString::to_string)
            .unwrap_or_else(|| unit_name.to_string())
    } else if let Some(g) = key_field.strip_prefix("group.") {
        unit.groups
            .get(g)
            .cloned()
            .unwrap_or_else(|| unit_name.to_string())
    } else if key_field == "name" {
        unit_name.to_string()
    } else {
        unit.labels
            .get(key_field)
            .map(ToString::to_string)
            .or_else(|| unit.groups.get(key_field).cloned())
            .unwrap_or_else(|| unit_name.to_string())
    }
}

struct QuotaInfo {
    problem_ci: usize,
    quota_idx: usize,
    resource_idx: Option<usize>,
    limit: f64,
    soft: bool,
    target_mask: Vec<bool>,
}

struct ArrivalCtx<'a> {
    unit_name: &'a str,
    spec: &'a UnitSpec,
    matching_quotas: &'a [usize],
}

/// Live counters for constraints beyond unscoped per-target capacity/drain.
/// Kept empty (zero allocation / zero per-arrival overhead) when a model only uses
/// unscoped `Capacity` and `Drain`.
#[derive(Default)]
struct ExtraTrackers {
    active: bool,
    /// Indices of `ConstraintSpec::Require` in `model.problem.constraints`.
    require_rules: Vec<usize>,
    /// All quotas (both hard and soft) mapped back to their problem-level `where_unit` rules.
    quotas: Vec<QuotaInfo>,
    /// Scoped capacity rules: `(resource_idx, scope_key, max_utilization, max_absolute)`.
    scoped_caps: Vec<(usize, String, Option<f64>, Option<f64>)>,
    /// Current resource usage per `(scope_key, scope_val, resource_idx)` for scoped capacity.
    scope_res_used: HashMap<(String, String, usize), f64>,
    /// Total capacity per `(scope_key, scope_val, resource_idx)` for scoped capacity.
    scope_res_cap: HashMap<(String, String, usize), f64>,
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
                    tr.require_rules.push(ci);
                }
                ConstraintSpec::Capacity {
                    resource,
                    max_utilization,
                    max_absolute,
                    scope: Some(scope_key),
                    ..
                } => {
                    if let Some(&r_idx) = model.resource_index.get(resource) {
                        tr.active = true;
                        let eff_max_util = match (*max_utilization, *max_absolute) {
                            (Some(u), _) => Some(u),
                            (None, None) => Some(1.0),
                            (None, Some(_)) => None,
                        };
                        tr.scoped_caps.push((
                            r_idx,
                            scope_key.clone(),
                            eff_max_util,
                            *max_absolute,
                        ));
                    }
                }
                ConstraintSpec::Spread {
                    max_per_target,
                    max_per_scope,
                    ..
                } if max_per_target.is_some() || max_per_scope.is_some() => {
                    tr.active = true;
                    tr.spread_rules.push(ci);
                }
                ConstraintSpec::MaxDistinctGroups { .. } => {
                    tr.active = true;
                    tr.distinct_rules.push(ci);
                }
                ConstraintSpec::Colocate { .. } => {
                    tr.active = true;
                    tr.colocate_rules.push(ci);
                }
                ConstraintSpec::Depend { .. } => {
                    tr.active = true;
                    tr.depend_rules.push(ci);
                }
                _ => {}
            }
        }

        // Map compiled quotas (both hard and soft) back to their problem-level `where_unit` rules.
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
                    tr.active = true;
                    tr.quotas.push(QuotaInfo {
                        problem_ci: pci,
                        quota_idx: *quota_idx,
                        resource_idx: *resource_idx,
                        limit: *limit,
                        soft: *soft,
                        target_mask: target_mask.clone(),
                    });
                }
            }
        }

        if !tr.active {
            return tr;
        }

        // Precompute total scope capacities for scoped capacity constraints.
        for &(r_idx, ref scope_key, _, _) in &tr.scoped_caps {
            for (t, t_name) in model.target_names.iter().enumerate() {
                if let Some(sv) = model.problem.targets[t_name].scopes.get(scope_key) {
                    let cap = model.target_capacity[t * nr + r_idx];
                    *tr.scope_res_cap
                        .entry((scope_key.clone(), sv.clone(), r_idx))
                        .or_insert(0.0) += cap;
                }
            }
        }

        // Seed counters from all units already placed in `state` using target-specific demands.
        let mut demands = vec![0.0; nr];
        for u in 0..model.num_units() {
            let u_name = &model.unit_names[u];
            let u_spec = &model.problem.units[u_name];
            if let Some(t) = state.unit_to_target[u] {
                for (r, d) in demands.iter_mut().enumerate() {
                    *d = model.demand_on(u, t, r);
                }
                tr.record_placement(model, u_name, u_spec, t, &demands, 1);
            } else if let Some(parts) = state.unit_splits.get(&u) {
                for &(t, frac) in parts {
                    for (r, d) in demands.iter_mut().enumerate() {
                        *d = model.demand_on(u, t, r) * frac;
                    }
                    tr.record_placement(model, u_name, u_spec, t, &demands, 1);
                }
            }
        }

        tr
    }

    fn can_place(
        &self,
        model: &CompiledModel,
        state: &AssignmentState,
        ctx: &ArrivalCtx<'_>,
        t: usize,
        demands: &[f64],
    ) -> bool {
        let unit_name = ctx.unit_name;
        let spec = ctx.spec;
        let t_labels = &model.target_labels[t];
        let t_spec = &model.problem.targets[&model.target_names[t]];

        // 1. Model-level Require rules.
        for &ci in &self.require_rules {
            if let ConstraintSpec::Require {
                where_unit,
                require_target,
            } = &model.problem.constraints[ci]
                && where_unit.iter().all(|e| e.matches(unit_name, spec))
                && !require_target.iter().all(|e| e.matches(t_labels))
            {
                return false;
            }
        }

        // 2. Scoped Capacity constraints.
        for &(r_idx, ref scope_key, max_util, max_abs) in &self.scoped_caps {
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
            }
        }

        // 3. Hard Quota constraints.
        for &q_pos in ctx.matching_quotas {
            let q = &self.quotas[q_pos];
            if !q.soft && q.target_mask[t] {
                let inc = match q.resource_idx {
                    Some(ri) => demands[ri],
                    None => 1.0,
                };
                if inc > 0.0 && state.quota_used[q.quota_idx] + inc > q.limit + EPSILON {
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
                    Some(g) => match unit_group_strict(spec, g) {
                        Some(v) => v.to_string(),
                        None => continue,
                    },
                    None => "*".to_string(),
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
                    && let Some(loc) = target_location_val(model, t, scope, on_target_label, false)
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
                let Some(gv) = unit_group_or_label(spec, group) else {
                    continue;
                };
                let Some(loc) = target_location_val(model, t, scope, on_target_label, true) else {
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
                    Some(g) => match unit_group_strict(spec, g) {
                        Some(v) => v.to_string(),
                        None => continue,
                    },
                    None => "*".to_string(),
                };
                let within_val = if within_target_label.is_some() || within_scope.is_some() {
                    match target_location_val(model, t, within_scope, within_target_label, false) {
                        Some(w) => w,
                        None => continue,
                    }
                } else {
                    String::new()
                };
                let Some(agreed) = target_location_val(model, t, scope, on_target_label, true)
                else {
                    return false;
                };
                if let Some(map) = self.colocate_counts.get(&(rule_pos, bucket, within_val))
                    && !map.is_empty()
                    && !map.contains_key(&agreed)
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
                let Some(gv) = unit_group_strict(spec, group) else {
                    continue;
                };
                for (dep_a, dep_b) in dependencies {
                    if dep_a == gv {
                        let Some(sv) = t_spec.scopes.get(scope) else {
                            return false;
                        };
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

    /// Checks whether removing a unit from target `t` would violate any `Depend` rule by dropping
    /// a provider group's count in scope `sv` to `0` while a dependent group still resides in `sv`.
    fn check_remove_depend(
        &self,
        model: &CompiledModel,
        unit_name: &str,
        spec: &UnitSpec,
        t: usize,
    ) -> Result<(), String> {
        if self.depend_rules.is_empty() {
            return Ok(());
        }
        let t_spec = &model.problem.targets[&model.target_names[t]];
        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend {
                group,
                scope,
                dependencies,
            } = &model.problem.constraints[ci]
            {
                let Some(gv) = unit_group_strict(spec, group) else {
                    continue;
                };
                let Some(sv) = t_spec.scopes.get(scope) else {
                    continue;
                };
                let cur = self
                    .depend_counts
                    .get(&(rule_pos, sv.clone(), gv.to_string()))
                    .copied()
                    .unwrap_or(0);
                if cur <= 1 {
                    for (dep_a, dep_b) in dependencies {
                        if dep_b == gv && dep_a != gv {
                            let dep_cnt = self
                                .depend_counts
                                .get(&(rule_pos, sv.clone(), dep_a.clone()))
                                .copied()
                                .unwrap_or(0);
                            if dep_cnt > 0 {
                                return Err(format!(
                                    "cannot remove '{unit_name}': {group}={dep_a} in {scope}={sv} still depends on {group}={dep_b}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn record_placement(
        &mut self,
        model: &CompiledModel,
        unit_name: &str,
        spec: &UnitSpec,
        t: usize,
        demands: &[f64],
        sign: isize,
    ) {
        if !self.active {
            return;
        }
        let t_spec = &model.problem.targets[&model.target_names[t]];

        for &(r_idx, ref scope_key, _, _) in &self.scoped_caps {
            let dem = demands[r_idx];
            if dem > 0.0
                && let Some(sv) = t_spec.scopes.get(scope_key)
            {
                let key = (scope_key.clone(), sv.clone(), r_idx);
                if sign > 0 {
                    *self.scope_res_used.entry(key).or_insert(0.0) += (sign as f64) * dem;
                } else if let Some(entry) = self.scope_res_used.get_mut(&key) {
                    *entry = (*entry + (sign as f64) * dem).max(0.0);
                    if *entry == 0.0 {
                        self.scope_res_used.remove(&key);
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
                    Some(g) => match unit_group_strict(spec, g) {
                        Some(v) => v.to_string(),
                        None => continue,
                    },
                    None => "*".to_string(),
                };
                if max_per_target.is_some() {
                    let key = (rule_pos, bucket.clone(), t);
                    if sign > 0 {
                        *self.spread_target_counts.entry(key).or_insert(0) += sign as usize;
                    } else if let Some(cnt) = self.spread_target_counts.get_mut(&key) {
                        let dec = (-sign) as usize;
                        if *cnt <= dec {
                            self.spread_target_counts.remove(&key);
                        } else {
                            *cnt -= dec;
                        }
                    }
                }
                if max_per_scope.is_some()
                    && let Some(loc) = target_location_val(model, t, scope, on_target_label, false)
                {
                    let key = (rule_pos, bucket, loc);
                    if sign > 0 {
                        *self.spread_scope_counts.entry(key).or_insert(0) += sign as usize;
                    } else if let Some(cnt) = self.spread_scope_counts.get_mut(&key) {
                        let dec = (-sign) as usize;
                        if *cnt <= dec {
                            self.spread_scope_counts.remove(&key);
                        } else {
                            *cnt -= dec;
                        }
                    }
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
                let Some(gv) = unit_group_or_label(spec, group) else {
                    continue;
                };
                let Some(loc) = target_location_val(model, t, scope, on_target_label, true) else {
                    continue;
                };
                let outer_key = (rule_pos, loc);
                if sign > 0 {
                    let map = self.distinct_counts.entry(outer_key).or_default();
                    *map.entry(gv).or_insert(0) += sign as usize;
                } else if let Some(map) = self.distinct_counts.get_mut(&outer_key) {
                    let dec = (-sign) as usize;
                    if let Some(cnt) = map.get_mut(&gv) {
                        if *cnt <= dec {
                            map.remove(&gv);
                        } else {
                            *cnt -= dec;
                        }
                    }
                    if map.is_empty() {
                        self.distinct_counts.remove(&outer_key);
                    }
                }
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
                    Some(g) => match unit_group_strict(spec, g) {
                        Some(v) => v.to_string(),
                        None => continue,
                    },
                    None => "*".to_string(),
                };
                let within_val = if within_target_label.is_some() || within_scope.is_some() {
                    match target_location_val(model, t, within_scope, within_target_label, false) {
                        Some(w) => w,
                        None => continue,
                    }
                } else {
                    String::new()
                };
                if let Some(agreed) = target_location_val(model, t, scope, on_target_label, true) {
                    let outer_key = (rule_pos, bucket, within_val);
                    if sign > 0 {
                        let map = self.colocate_counts.entry(outer_key).or_default();
                        *map.entry(agreed).or_insert(0) += sign as usize;
                    } else if let Some(map) = self.colocate_counts.get_mut(&outer_key) {
                        let dec = (-sign) as usize;
                        if let Some(cnt) = map.get_mut(&agreed) {
                            if *cnt <= dec {
                                map.remove(&agreed);
                            } else {
                                *cnt -= dec;
                            }
                        }
                        if map.is_empty() {
                            self.colocate_counts.remove(&outer_key);
                        }
                    }
                }
            }
        }

        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend { group, scope, .. } = &model.problem.constraints[ci]
                && let Some(gv) = unit_group_strict(spec, group)
                && let Some(sv) = t_spec.scopes.get(scope)
            {
                let key = (rule_pos, sv.clone(), gv.to_string());
                if sign > 0 {
                    *self.depend_counts.entry(key).or_insert(0) += sign as usize;
                } else if let Some(cnt) = self.depend_counts.get_mut(&key) {
                    let dec = (-sign) as usize;
                    if *cnt <= dec {
                        self.depend_counts.remove(&key);
                    } else {
                        *cnt -= dec;
                    }
                }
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
/// threads/tasks can be placed in $O(k \cdot D)$ time (**microseconds**, completely independent of
/// total active units $N$) without recompiling or rescanning the fleet.
///
/// ### Online Constraints Enforced
/// - `Capacity` (unscoped, scoped, and `transient: true`, including per-target `UnitSpec::target_demand`)
/// - `Drain`
/// - `Require` (both per-unit `UnitSpec::require` and model-level `ConstraintSpec::Require`)
/// - `Quota` (hard quotas enforced; soft quotas tracked live for `QuotaOverage`)
/// - `Spread` (`max_per_target` and `max_per_scope`)
/// - `MaxDistinctGroups`
/// - `Colocate` (global and partitioned `within_scope` / `within_target_label`)
/// - `Depend` (enforced on placement and guarded against breaking removal in `remove_dynamic_unit`)
///
/// ### Online Goals Scored
/// - `LastResort`, `ReserveSpecialized` (including model-level `Require` exemptions),
///   `ConsistentHash`, `Affinity`, `Balance` (`Squares` and `Concentrate`), `SoftCapacity`,
///   `QuotaOverage`, `ResourceRatio`, `Pack`, and `FixedCost`.
///
/// ### Batch-Only Features
/// Batch-global features — `splittable` units, `MaxChurn`, `Spread::min_scopes`, non-separable
/// `Balance` formulas (`MaxMin`, `Peak`), global `PeakQuotaUtilization`, `MinimizeMovement`,
/// `MovedResource`, and `Damping` — require full-fleet optimization and are handled by batch
/// solvers (e.g. via [`Session::solve_base`]), not online single-unit arrival placement.
pub struct Session {
    model: CompiledModel,
    state: AssignmentState,
    extra: ExtraTrackers,
    /// Dynamically placed units added after initial session creation.
    dynamic_assignments: BTreeMap<String, DynamicEntry>,
    cursor: usize,
    total_evaluations: u64,
    has_consistent_hash: bool,
    scratch_demands: Vec<f64>,
    scratch_target_demands: Vec<f64>,
    scratch_best_score: Vec<f64>,
    scratch_cand_score: Vec<f64>,
    scratch_reserve_exempt: Vec<bool>,
    scratch_matching_quotas: Vec<usize>,
    scratch_hash_keys: Vec<Option<(Option<usize>, String)>>,
}

impl Session {
    /// Initializes a live session from a base [`Problem`], solving any initial pending units.
    pub fn new(problem: Problem, budget: Budget) -> Result<Self, CompileError> {
        let model = CompiledModel::compile(problem)?;
        let mut state = model.initial_state_for_solving();
        let units = model.units_to_place();
        if !units.is_empty() {
            let _ = GreedyEngine::seed_state(&model, &mut state, units, false);
        } else {
            let _ = budget;
        }
        Ok(Self::from_model_and_state(model, state))
    }

    /// Initializes a live session from an already-solved [`CompiledModel`] and assignments map.
    pub fn from_compiled(model: CompiledModel, assignments: &BTreeMap<String, String>) -> Self {
        let mut state = AssignmentState::new(&model);
        for (u_name, t_name) in assignments {
            if let (Some(&u_idx), Some(&t_idx)) =
                (model.unit_index.get(u_name), model.target_index.get(t_name))
            {
                state.place(&model, u_idx, t_idx);
            }
        }
        Self::from_model_and_state(model, state)
    }

    fn from_model_and_state(model: CompiledModel, state: AssignmentState) -> Self {
        let extra = ExtraTrackers::build(&model, &state);
        let nr = model.num_resources();
        let nt = model.num_tiers();
        let ng = model.goals.len();
        let has_consistent_hash = model
            .goals
            .iter()
            .any(|g| matches!(g.kind, CompiledGoalKind::ConsistentHash { .. }));
        Self {
            model,
            state,
            extra,
            dynamic_assignments: BTreeMap::new(),
            cursor: 0,
            total_evaluations: 0,
            has_consistent_hash,
            scratch_demands: vec![0.0; nr],
            scratch_target_demands: vec![0.0; nr],
            scratch_best_score: vec![0.0; nt],
            scratch_cand_score: vec![0.0; nt],
            scratch_reserve_exempt: vec![false; ng],
            scratch_matching_quotas: Vec::new(),
            scratch_hash_keys: if has_consistent_hash {
                vec![None; ng]
            } else {
                Vec::new()
            },
        }
    }

    /// Places a single newly arriving unit onto the live fleet in $O(k \cdot D)$ time (typically
    /// microseconds even when 500,000 units are already active).
    ///
    /// Rejects (`None`) if `unit_name` collides with a base unit in the compiled model, if any
    /// demand or preference is non-finite/negative, or if no feasible target exists. If
    /// `unit_name` is already dynamically placed and re-placement fails (or removal is blocked by
    /// a `Depend` constraint), the previous dynamic placement is preserved intact.
    pub fn place_unit(&mut self, unit_name: impl Into<String>, spec: &UnitSpec) -> Option<String> {
        let unit_name = unit_name.into();
        // Reject base-unit ID collision rather than double-counting resources alongside base units.
        if self.model.unit_index.contains_key(&unit_name) {
            return None;
        }
        let m = self.model.num_targets();
        if m == 0 {
            return None;
        }
        // Validate all demands and preferences up front before touching any existing placement.
        for &d in spec.demand.values() {
            if !d.is_finite() || d < 0.0 {
                return None;
            }
        }
        for res_map in spec.target_demand.values() {
            for &d in res_map.values() {
                if !d.is_finite() || d < 0.0 {
                    return None;
                }
            }
        }
        if spec.prefer.iter().any(|p| !p.score.is_finite()) {
            return None;
        }

        // If `unit_name` is already dynamically placed, detach it safely (saving it for rollback).
        let saved_old = if self.dynamic_assignments.contains_key(&unit_name) {
            match self.remove_dynamic_entry(&unit_name) {
                Ok(entry) => entry,
                Err(_) => return None,
            }
        } else {
            None
        };

        let nr = self.model.num_resources();
        self.scratch_demands.fill(0.0);
        for (r_name, &d) in &spec.demand {
            if let Some(&r_idx) = self.model.resource_index.get(r_name) {
                self.scratch_demands[r_idx] = d;
            }
        }

        // Precompute exact per-goal ReserveSpecialized exemptions (unit + model Require rules).
        for (g_idx, g) in self.model.goals.iter().enumerate() {
            self.scratch_reserve_exempt[g_idx] = match &g.kind {
                CompiledGoalKind::ReserveSpecialized { label, value, .. } => {
                    spec.require
                        .iter()
                        .any(|e| e.requires_capability(label, value))
                        || self.extra.require_rules.iter().any(|&ci| {
                            matches!(
                                &self.model.problem.constraints[ci],
                                ConstraintSpec::Require {
                                    where_unit,
                                    require_target,
                                } if where_unit.iter().all(|e| e.matches(&unit_name, spec))
                                    && require_target
                                        .iter()
                                        .any(|e| e.requires_capability(label, value))
                            )
                        })
                }
                _ => false,
            };
        }

        // Precompute HRW keys for ConsistentHash goals (zero work when unused).
        if self.has_consistent_hash {
            for (g_idx, g) in self.model.goals.iter().enumerate() {
                self.scratch_hash_keys[g_idx] = if let CompiledGoalKind::ConsistentHash {
                    key_ranks,
                    unique_keys,
                    ..
                } = &g.kind
                {
                    if let Some(GoalKind::ConsistentHash { key_field }) =
                        self.model.problem.goals.get(g_idx).map(|gs| &gs.kind)
                    {
                        let key = resolve_hash_key(key_field, &unit_name, spec);
                        let known_kid = if key_ranks.is_some() {
                            unique_keys.iter().position(|k| k == &key)
                        } else {
                            None
                        };
                        Some((known_kid, key))
                    } else {
                        None
                    }
                } else {
                    None
                };
            }
        }

        // Precompute which quotas (hard + soft) match this arriving unit (empty for simple fleets).
        self.scratch_matching_quotas.clear();
        if self.extra.active {
            for (q_pos, q) in self.extra.quotas.iter().enumerate() {
                if let ConstraintSpec::Quota { where_unit, .. } =
                    &self.model.problem.constraints[q.problem_ci]
                    && where_unit.iter().all(|e| e.matches(&unit_name, spec))
                {
                    self.scratch_matching_quotas.push(q_pos);
                }
            }
        }

        // Candidate window: scan all targets for M <= 256, or a deterministic strided 128-target
        // window for huge M (falling back to a full scan if the sample finds no feasible target).
        let sample_k = if m <= 256 { m } else { 128 };
        let stride = (m / sample_k).max(1);
        let offset = if m <= 256 {
            0
        } else {
            (self.cursor * 17) % m
        };
        self.cursor = self.cursor.wrapping_add(1);

        let mut best_t: Option<usize> = None;
        let mut evals: u64 = 0;
        let base_demands = &self.scratch_demands;
        let target_demands_buf = &mut self.scratch_target_demands;
        let reserve_exempt = &self.scratch_reserve_exempt;
        let hash_keys = &self.scratch_hash_keys;
        let arrival_ctx = ArrivalCtx {
            unit_name: &unit_name,
            spec,
            matching_quotas: &self.scratch_matching_quotas,
        };
        let best_score = &mut self.scratch_best_score;
        let cand_score = &mut self.scratch_cand_score;

        let eval_one = |t: usize,
                        model: &CompiledModel,
                        state: &AssignmentState,
                        extra: &ExtraTrackers,
                        target_demands_buf: &mut [f64],
                        best_t: &mut Option<usize>,
                        best_score: &mut [f64],
                        cand_score: &mut [f64],
                        evals: &mut u64| {
            *evals += 1;
            if model.drained[t] {
                return;
            }
            let t_labels = &model.target_labels[t];
            if !spec.require.iter().all(|e| e.matches(t_labels)) {
                return;
            }

            // Resolve per-target demand overrides (fast zero-copy path when target_demand is empty).
            let t_demands: &[f64] = if !spec.target_demand.is_empty()
                && let Some(overrides) = spec.target_demand.get(&model.target_names[t])
            {
                target_demands_buf.copy_from_slice(base_demands);
                for (r_name, &d) in overrides {
                    if let Some(&r_idx) = model.resource_index.get(r_name) {
                        target_demands_buf[r_idx] = d;
                    }
                }
                target_demands_buf
            } else {
                base_demands
            };

            // Check per-target capacity limits (regular and transient) directly against live state.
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
                    let r = *resource_idx;
                    let dem = t_demands[r];
                    if dem > 0.0 {
                        let slot = t * nr + r;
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
            if extra.active && !extra.can_place(model, state, &arrival_ctx, t, t_demands) {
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
                    CompiledGoalKind::ConsistentHash { key_ranks, .. } => {
                        if let Some((known_kid, key)) =
                            hash_keys.get(g_idx).and_then(Option::as_ref)
                        {
                            if let (Some(ranks), Some(kid)) = (key_ranks, *known_kid) {
                                ranks[kid][t] as f64
                            } else {
                                let h = hrw_hash(key, &model.target_names[t]);
                                1.0 - (h as f64) / (u64::MAX as f64)
                            }
                        } else {
                            0.0
                        }
                    }
                    CompiledGoalKind::Affinity => {
                        if spec.prefer.is_empty() {
                            0.0
                        } else {
                            let t_name = &model.target_names[t];
                            let t_scopes = &model.target_scopes[t];
                            let mut aff = 0.0;
                            for pref in &spec.prefer {
                                match (&pref.target, &pref.scope, &pref.scope_value) {
                                    (Some(pt), None, None) if pt == t_name => {
                                        aff += pref.score;
                                    }
                                    (None, Some(sk), Some(sv))
                                        if t_scopes.get(sk).is_some_and(|v| v == sv) =>
                                    {
                                        aff += pref.score;
                                    }
                                    _ => {}
                                }
                            }
                            -aff
                        }
                    }
                    CompiledGoalKind::Balance {
                        resource_idx,
                        formula:
                            crate::model::BalanceFormula::Squares
                            | crate::model::BalanceFormula::Concentrate,
                    } => {
                        let inv_sq = model.target_cap_inv_sq[t * nr + *resource_idx];
                        if inv_sq > 0.0 {
                            let d = t_demands[*resource_idx];
                            let cur = state.target_used[t * nr + *resource_idx];
                            let sq = d * (d + 2.0 * cur) * inv_sq;
                            if matches!(
                                g.kind,
                                CompiledGoalKind::Balance {
                                    formula: crate::model::BalanceFormula::Concentrate,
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
                        let slot = t * nr + *resource_idx;
                        let soft = model.target_soft_capacity[slot];
                        let d = t_demands[*resource_idx];
                        let cur = state.target_used[slot];
                        (cur + d - soft).max(0.0) - (cur - soft).max(0.0)
                    }
                    CompiledGoalKind::QuotaOverage => {
                        let mut ov_delta = 0.0;
                        for &q_pos in arrival_ctx.matching_quotas {
                            let q = &extra.quotas[q_pos];
                            if q.soft && q.target_mask[t] {
                                let inc = match q.resource_idx {
                                    Some(ri) => t_demands[ri],
                                    None => 1.0,
                                };
                                if inc > 0.0 {
                                    let cur = state.quota_used[q.quota_idx];
                                    ov_delta +=
                                        (cur + inc - q.limit).max(0.0) - (cur - q.limit).max(0.0);
                                }
                            }
                        }
                        ov_delta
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
                        let d_a = t_demands[*resource_a];
                        let d_b = t_demands[*resource_b];
                        let before = (*target_ratio * (cap_a - used_a) - (cap_b - used_b)).max(0.0);
                        let after = (*target_ratio * (cap_a - (used_a + d_a))
                            - (cap_b - (used_b + d_b)))
                            .max(0.0);
                        after - before
                    }
                    CompiledGoalKind::Pack if state.target_unit_count[t] == 0 => 1.0,
                    CompiledGoalKind::FixedCost if state.target_unit_count[t] == 0 => {
                        model.target_fixed_cost[t]
                    }
                    _ => 0.0,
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

        for k in 0..sample_k {
            let t = (offset + k * stride) % m;
            eval_one(
                t,
                &self.model,
                &self.state,
                &self.extra,
                target_demands_buf,
                &mut best_t,
                best_score,
                cand_score,
                &mut evals,
            );
        }

        // If a sampled window on a large fleet found no feasible target, fall back to a full scan
        // so we never falsely reject a unit that fits on an unsampled target.
        if best_t.is_none() && sample_k < m {
            for t in 0..m {
                eval_one(
                    t,
                    &self.model,
                    &self.state,
                    &self.extra,
                    target_demands_buf,
                    &mut best_t,
                    best_score,
                    cand_score,
                    &mut evals,
                );
            }
        }
        self.total_evaluations += evals;

        let Some(chosen) = best_t else {
            if let Some(old_entry) = saved_old {
                self.restore_dynamic_entry(unit_name, old_entry);
            }
            return None;
        };

        // Compute exact applied per-resource demands for `chosen` (including target_demand overrides).
        self.scratch_target_demands
            .copy_from_slice(&self.scratch_demands);
        if !spec.target_demand.is_empty()
            && let Some(overrides) = spec.target_demand.get(&self.model.target_names[chosen])
        {
            for (r_name, &d) in overrides {
                if let Some(&r_idx) = self.model.resource_index.get(r_name) {
                    self.scratch_target_demands[r_idx] = d;
                }
            }
        }

        self.state.target_unit_count[chosen] += 1;
        for (r, &d) in self.scratch_target_demands.iter().enumerate() {
            let slot = chosen * nr + r;
            self.state.target_used[slot] += d;
            self.state.target_transient_incoming[slot] += d;
        }
        let mut quota_deltas = Vec::new();
        if self.extra.active {
            for &q_pos in &self.scratch_matching_quotas {
                let q = &self.extra.quotas[q_pos];
                if q.target_mask[chosen] {
                    let inc = match q.resource_idx {
                        Some(ri) => self.scratch_target_demands[ri],
                        None => 1.0,
                    };
                    if inc > 0.0 {
                        self.state.quota_used[q.quota_idx] += inc;
                        quota_deltas.push((q.quota_idx, inc));
                    }
                }
            }
            self.extra.record_placement(
                &self.model,
                &unit_name,
                spec,
                chosen,
                &self.scratch_target_demands,
                1,
            );
        }
        let saved_spec = if self.extra.active {
            Some(spec.clone())
        } else {
            None
        };
        self.dynamic_assignments.insert(
            unit_name,
            DynamicEntry {
                target_idx: chosen,
                demands: self.scratch_target_demands.clone(),
                spec: saved_spec,
                quota_deltas,
            },
        );
        Some(self.model.target_names[chosen].clone())
    }

    fn remove_dynamic_entry(&mut self, unit_name: &str) -> Result<Option<DynamicEntry>, String> {
        let Some(existing) = self.dynamic_assignments.get(unit_name) else {
            return Ok(None);
        };
        if self.extra.active
            && let Some(ref spec) = existing.spec
        {
            self.extra
                .check_remove_depend(&self.model, unit_name, spec, existing.target_idx)?;
        }
        let entry = self
            .dynamic_assignments
            .remove(unit_name)
            .expect("entry checked above");
        let nr = self.model.num_resources();
        let t = entry.target_idx;
        self.state.target_unit_count[t] -= 1;
        for (r, &d) in entry.demands.iter().enumerate() {
            let slot = t * nr + r;
            self.state.target_used[slot] = (self.state.target_used[slot] - d).max(0.0);
            self.state.target_transient_incoming[slot] =
                (self.state.target_transient_incoming[slot] - d).max(0.0);
        }
        for &(quota_idx, inc) in &entry.quota_deltas {
            self.state.quota_used[quota_idx] = (self.state.quota_used[quota_idx] - inc).max(0.0);
        }
        if let Some(ref spec) = entry.spec {
            self.extra
                .record_placement(&self.model, unit_name, spec, t, &entry.demands, -1);
        }
        Ok(Some(entry))
    }

    fn restore_dynamic_entry(&mut self, unit_name: String, entry: DynamicEntry) {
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
            self.extra
                .record_placement(&self.model, &unit_name, spec, t, &entry.demands, 1);
        }
        self.dynamic_assignments.insert(unit_name, entry);
    }

    /// Attempts to remove a dynamically placed unit and free its resources in $O(D)$ time.
    ///
    /// Returns `Ok(true)` if removed, `Ok(false)` if `unit_name` was not dynamically placed, or
    /// `Err(reason)` without modifying state if removal would violate an active `Depend` rule.
    pub fn try_remove_dynamic_unit(&mut self, unit_name: &str) -> Result<bool, String> {
        self.remove_dynamic_entry(unit_name)
            .map(|removed| removed.is_some())
    }

    /// Removes a dynamically placed unit and frees its resources in $O(D)$ time.
    ///
    /// Returns `false` without removing if `unit_name` is not dynamically placed or if removing it
    /// would violate an active `Depend` constraint (see [`Session::try_remove_dynamic_unit`]).
    pub fn remove_dynamic_unit(&mut self, unit_name: &str) -> bool {
        self.try_remove_dynamic_unit(unit_name).unwrap_or(false)
    }

    pub fn active_unit_count(&self) -> usize {
        self.state.target_unit_count.iter().sum()
    }

    /// Returns the cumulative number of candidate target evaluations performed by
    /// [`Session::place_unit`] across the lifetime of this session.
    pub fn total_evaluations(&self) -> u64 {
        self.total_evaluations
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
    use crate::model::{
        BalanceFormula, GoalSpec, LabelExpr, PreferenceSpec, SolveMode, TargetSpec, UnitExpr,
    };

    #[test]
    fn scoped_capacity_defaults_max_utilization_to_1() {
        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r1")
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: None,
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: false,
            })
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();
        let mut s1 = UnitSpec::default();
        s1.demand.insert("cpu".to_string(), 6.0);
        assert_eq!(session.place_unit("d1", &s1).as_deref(), Some("t0"));
        assert_eq!(session.place_unit("d2", &s1), None);
    }

    #[test]
    fn transient_capacity_blocks_incoming_over_transient_limit() {
        // u_base starts on t0 (6 CPU) and moves to t1 in Rebalance (since t0 is drained? No,
        // let's make t0 have a base unit that moved off t0 to t1 so t0 has transient_base=6, used=0).
        let mut targets = BTreeMap::new();
        for name in ["t0", "t1"] {
            targets.insert(
                name.to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                    ..TargetSpec::default()
                },
            );
        }
        let mut units = BTreeMap::new();
        units.insert(
            "u_base".to_string(),
            UnitSpec {
                demand: BTreeMap::from([("cpu".to_string(), 6.0)]),
                assigned: Some("t0".to_string()),
                require: vec![LabelExpr::eq("ok", true)],
                ..UnitSpec::default()
            },
        );
        targets
            .get_mut("t1")
            .unwrap()
            .labels
            .insert("ok".to_string(), LabelValue::Bool(true));

        let problem = Problem {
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
            goals: vec![],
            damping: None,
        };
        let mut session = Session::new(problem, Budget::default()).unwrap();
        // u_base moved from t0 -> t1: t0 has used=0, transient_base=6; t1 has used=6, transient_incoming=6.
        // A 5 CPU dynamic unit cannot fit on t0 (6+5=11>10) nor t1 (6+5=11>10).
        let mut dyn_big = UnitSpec::default();
        dyn_big.demand.insert("cpu".to_string(), 5.0);
        assert_eq!(session.place_unit("dyn-big", &dyn_big), None);

        // A 4 CPU dynamic unit fits on t0 (6+4=10<=10).
        let mut dyn_ok = UnitSpec::default();
        dyn_ok.demand.insert("cpu".to_string(), 4.0);
        assert_eq!(session.place_unit("dyn-ok", &dyn_ok).as_deref(), Some("t0"));
        // After removing dyn-ok, another 4 CPU unit can again fit on t0.
        assert!(session.remove_dynamic_unit("dyn-ok"));
        assert_eq!(
            session.place_unit("dyn-ok-2", &dyn_ok).as_deref(),
            Some("t0")
        );
    }

    #[test]
    fn target_demand_respected_on_place_and_remove() {
        let problem = Problem::builder()
            .target("a")
            .capacity([("cpu", 5.0)])
            .done()
            .target("b")
            .capacity([("cpu", 5.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let mut u = UnitSpec::default();
        u.demand.insert("cpu".to_string(), 1.0);
        u.target_demand
            .insert("a".to_string(), BTreeMap::from([("cpu".to_string(), 6.0)]));
        u.target_demand
            .insert("b".to_string(), BTreeMap::from([("cpu".to_string(), 4.0)]));
        // Too large for `a` (6 > 5), must land on `b` (4 <= 5).
        assert_eq!(session.place_unit("dyn-1", &u).as_deref(), Some("b"));

        // `b` has only 1 CPU left; a 2 CPU unit must land on `a`.
        let mut u2 = UnitSpec::default();
        u2.demand.insert("cpu".to_string(), 2.0);
        assert_eq!(session.place_unit("dyn-2", &u2).as_deref(), Some("a"));

        // Removing dyn-1 frees the full 4.0 CPU on `b`, so a 5.0 CPU unit now fits on `b`.
        assert!(session.remove_dynamic_unit("dyn-1"));
        let mut u3 = UnitSpec::default();
        u3.demand.insert("cpu".to_string(), 5.0);
        assert_eq!(session.place_unit("dyn-3", &u3).as_deref(), Some("b"));
    }

    #[test]
    fn base_unit_collision_and_failed_replacement_rollback() {
        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("base-1")
            .demand([("cpu", 4.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();
        assert_eq!(session.active_unit_count(), 1);

        // Collision with base unit must be rejected.
        let mut small = UnitSpec::default();
        small.demand.insert("cpu".to_string(), 2.0);
        assert_eq!(session.place_unit("base-1", &small), None);
        assert_eq!(session.active_unit_count(), 1);

        // Place dyn-1 (4 CPU), leaving 2 CPU free.
        let mut d1 = UnitSpec::default();
        d1.demand.insert("cpu".to_string(), 4.0);
        assert_eq!(session.place_unit("dyn-1", &d1).as_deref(), Some("t0"));
        assert_eq!(session.active_unit_count(), 2);

        // Failed re-placement of dyn-1 with 8 CPU (needs 4+8=12 > 10) must roll back cleanly!
        let mut too_big = UnitSpec::default();
        too_big.demand.insert("cpu".to_string(), 8.0);
        assert_eq!(session.place_unit("dyn-1", &too_big), None);
        assert_eq!(session.active_unit_count(), 2);

        // Because dyn-1's 4 CPU was restored, a 3 CPU unit still does not fit (4+4+3=11 > 10).
        let mut d2 = UnitSpec::default();
        d2.demand.insert("cpu".to_string(), 3.0);
        assert_eq!(session.place_unit("dyn-2", &d2), None);
    }

    #[test]
    fn depend_blocks_removing_last_provider_and_prunes_maps() {
        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .scope("nbh", "n0")
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Depend {
                group: "svc".to_string(),
                scope: "nbh".to_string(),
                dependencies: vec![("web".to_string(), "db".to_string())],
            })
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let mut db = UnitSpec::default();
        db.demand.insert("cpu".to_string(), 2.0);
        db.groups.insert("svc".to_string(), "db".to_string());
        assert_eq!(session.place_unit("db-1", &db).as_deref(), Some("t0"));

        let mut web = UnitSpec::default();
        web.demand.insert("cpu".to_string(), 2.0);
        web.groups.insert("svc".to_string(), "web".to_string());
        assert_eq!(session.place_unit("web-1", &web).as_deref(), Some("t0"));

        // Cannot remove db-1 while web-1 still depends on it in n0.
        assert!(session.try_remove_dynamic_unit("db-1").is_err());
        assert!(!session.remove_dynamic_unit("db-1"));
        assert_eq!(session.active_unit_count(), 2);

        // Once web-1 is removed, db-1 can be removed and depend_counts is pruned empty.
        assert!(session.remove_dynamic_unit("web-1"));
        assert!(session.remove_dynamic_unit("db-1"));
        assert_eq!(session.active_unit_count(), 0);
        assert!(session.extra.depend_counts.is_empty());
    }

    #[test]
    fn scores_affinity_consistent_hash_quota_overage_and_model_require_exemption() {
        // 1. Model-level Require grants ReserveSpecialized exemption.
        let prob_req = Problem::builder()
            .target("gpu-box")
            .label("gpu", "h100")
            .capacity([("cpu", 16.0)])
            .done()
            .target("cpu-box")
            .label("gpu", "none")
            .capacity([("cpu", 16.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Require {
                where_unit: vec![UnitExpr::label_eq("role", "ml")],
                require_target: vec![LabelExpr::eq("gpu", "h100")],
            })
            .goal(GoalSpec::reserve_specialized("gpu", "h100", 50.0).priority(0))
            .build();
        let mut s_req = Session::new(prob_req, Budget::default()).unwrap();
        let mut ml = UnitSpec::default();
        ml.demand.insert("cpu".to_string(), 4.0);
        ml.labels
            .insert("role".to_string(), LabelValue::from("ml"));
        assert_eq!(s_req.place_unit("ml-1", &ml).as_deref(), Some("gpu-box"));
        assert!(
            s_req.scratch_reserve_exempt[0],
            "model-level Require rule must grant ReserveSpecialized exemption"
        );

        // 2. Affinity + QuotaOverage scoring.
        let prob_aff = Problem::builder()
            .target("t0")
            .label("pool", "a")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .label("pool", "b")
            .capacity([("cpu", 10.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "x")],
                where_target: vec![LabelExpr::eq("pool", "a")],
                resource: "cpu".to_string(),
                max_absolute: Some(2.0),
                max_share: None,
                soft: true,
            })
            .goal(GoalSpec::quota_overage().priority(0))
            .goal(GoalSpec::affinity().priority(1))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(2))
            .build();
        let mut s_aff = Session::new(prob_aff, Budget::default()).unwrap();
        let mut u = UnitSpec::default();
        u.demand.insert("cpu".to_string(), 4.0);
        u.labels.insert("team".to_string(), LabelValue::from("x"));
        u.prefer.push(PreferenceSpec {
            target: Some("t0".to_string()),
            scope: None,
            scope_value: None,
            score: 10.0,
        });
        // Soft quota overage on t0 (priority 0) overrides affinity for t0 (priority 1) -> lands on t1!
        assert_eq!(s_aff.place_unit("u-1", &u).as_deref(), Some("t1"));
        // A non-team-x unit preferring t0 has 0 quota overage -> lands on t0 by Affinity!
        let mut u_other = UnitSpec::default();
        u_other.demand.insert("cpu".to_string(), 2.0);
        u_other.prefer.push(PreferenceSpec {
            target: Some("t0".to_string()),
            scope: None,
            scope_value: None,
            score: 10.0,
        });
        assert_eq!(s_aff.place_unit("u-2", &u_other).as_deref(), Some("t0"));

        // 3. ConsistentHash places units with same project label onto same home target.
        let prob_ch = Problem::builder()
            .target("dev-a")
            .capacity([("cpu", 8.0)])
            .done()
            .target("dev-b")
            .capacity([("cpu", 8.0)])
            .done()
            .target("dev-c")
            .capacity([("cpu", 8.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::consistent_hash("label.project").priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            .build();
        let mut s_ch = Session::new(prob_ch, Budget::default()).unwrap();
        let mut p_unit = UnitSpec::default();
        p_unit.demand.insert("cpu".to_string(), 4.0);
        p_unit
            .labels
            .insert("project".to_string(), LabelValue::from("nessa"));
        let first = s_ch.place_unit("p1", &p_unit).unwrap();
        let second = s_ch.place_unit("p2", &p_unit).unwrap();
        let third = s_ch.place_unit("p3", &p_unit).unwrap();
        assert_eq!(first, second);
        assert_ne!(first, third);
    }

    #[test]
    fn max_distinct_groups_unquoted_string_matches_group_and_label() {
        let problem = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .capacity_limit("cpu", 1.0)
            .constraint(ConstraintSpec::MaxDistinctGroups {
                group: "tenant".to_string(),
                where_unit: vec![],
                scope: None,
                on_target_label: None,
                max_distinct: 1,
            })
            .build();
        let mut session = Session::new(problem, Budget::default()).unwrap();

        let mut u_grp = UnitSpec::default();
        u_grp.demand.insert("cpu".to_string(), 2.0);
        u_grp.groups.insert("tenant".to_string(), "api".to_string());
        assert_eq!(session.place_unit("u1", &u_grp).as_deref(), Some("t0"));

        // Same tenant value `"api"` provided via `labels` must match `"api"` from `groups`.
        let mut u_lbl = UnitSpec::default();
        u_lbl.demand.insert("cpu".to_string(), 2.0);
        u_lbl
            .labels
            .insert("tenant".to_string(), LabelValue::from("api"));
        assert_eq!(session.place_unit("u2", &u_lbl).as_deref(), Some("t0"));

        // Different tenant value must be rejected (max_distinct = 1).
        let mut u_other = UnitSpec::default();
        u_other.demand.insert("cpu".to_string(), 2.0);
        u_other
            .labels
            .insert("tenant".to_string(), LabelValue::from("billing"));
        assert_eq!(session.place_unit("u3", &u_other), None);
    }
}

