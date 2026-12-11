use crate::compiled::{
    cmp_dense_lex, AssignmentState, CompileError, CompiledConstraint, CompiledModel, EPSILON,
};
use crate::model::{ConstraintSpec, LabelValue, Problem, UnitSpec};
use crate::solver::{Budget, GreedyEngine, Solver};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

fn unit_group_val(spec: &UnitSpec, key: &str) -> Option<String> {
    if let Some(v) = spec.groups.get(key) {
        return Some(v.clone());
    }
    spec.labels.get(key).map(LabelValue::to_string)
}

fn target_location_val(
    model: &CompiledModel,
    t: usize,
    scope: &Option<String>,
    on_target_label: &Option<String>,
) -> Option<String> {
    let t_spec = &model.problem.targets[&model.target_names[t]];
    if let Some(s) = scope {
        t_spec.scopes.get(s).cloned()
    } else if let Some(lbl) = on_target_label {
        t_spec.labels.get(lbl).map(LabelValue::to_string)
    } else {
        Some(model.target_names[t].clone())
    }
}

struct HardQuotaInfo {
    problem_ci: usize,
    quota_idx: usize,
    resource_idx: Option<usize>,
    limit: f64,
    target_mask: Vec<bool>,
}

struct ArrivalCtx<'a> {
    unit_name: &'a str,
    spec: &'a UnitSpec,
    demands: &'a [f64],
    matching_hard_quotas: &'a [usize],
}

/// Live counters for constraints beyond unscoped per-target capacity/drain.
/// Kept empty (zero allocation / zero per-arrival overhead) when a model only uses
/// unscoped `Capacity` and `Drain`.
#[derive(Default)]
struct ExtraTrackers {
    active: bool,
    /// Indices of `ConstraintSpec::Require` in `model.problem.constraints`.
    require_rules: Vec<usize>,
    /// Hard quotas mapped back to their problem-level `where_unit` rules.
    hard_quotas: Vec<HardQuotaInfo>,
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
                        tr.scoped_caps.push((
                            r_idx,
                            scope_key.clone(),
                            *max_utilization,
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

        // Map compiled hard quotas back to their problem-level `where_unit` rules.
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
                if !*soft
                    && let Some(pci) = problem_ci
                {
                    tr.active = true;
                    tr.hard_quotas.push(HardQuotaInfo {
                        problem_ci: pci,
                        quota_idx: *quota_idx,
                        resource_idx: *resource_idx,
                        limit: *limit,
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

        // Seed counters from all units already placed in `state`.
        let mut demands = vec![0.0; nr];
        for u in 0..model.num_units() {
            let u_name = &model.unit_names[u];
            let u_spec = &model.problem.units[u_name];
            for (r, d) in demands.iter_mut().enumerate() {
                *d = model.unit_demand[u * nr + r];
            }
            if let Some(t) = state.unit_to_target[u] {
                tr.record_placement(model, u_name, u_spec, t, &demands, 1);
            } else if let Some(parts) = state.unit_splits.get(&u) {
                for &(t, frac) in parts {
                    let scaled: Vec<f64> = demands.iter().map(|&d| d * frac).collect();
                    tr.record_placement(model, u_name, u_spec, t, &scaled, 1);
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
    ) -> bool {
        let unit_name = ctx.unit_name;
        let spec = ctx.spec;
        let demands = ctx.demands;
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
                    Some(g) => match unit_group_val(spec, g) {
                        Some(v) => v,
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
                    && let Some(loc) = target_location_val(model, t, scope, on_target_label)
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
                let Some(gv) = unit_group_val(spec, group) else {
                    continue;
                };
                let Some(loc) = target_location_val(model, t, scope, on_target_label) else {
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
                    Some(g) => match unit_group_val(spec, g) {
                        Some(v) => v,
                        None => continue,
                    },
                    None => String::new(),
                };
                let within_val = if within_scope.is_some() || within_target_label.is_some() {
                    match target_location_val(model, t, within_scope, within_target_label) {
                        Some(w) => w,
                        None => continue,
                    }
                } else {
                    String::new()
                };
                let Some(agreed) = target_location_val(model, t, scope, on_target_label) else {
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
                let Some(gv) = unit_group_val(spec, group) else {
                    continue;
                };
                for (dep_a, dep_b) in dependencies {
                    if *dep_a == gv {
                        let Some(sv) = t_spec.scopes.get(scope) else {
                            return false;
                        };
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
                let entry = self
                    .scope_res_used
                    .entry((scope_key.clone(), sv.clone(), r_idx))
                    .or_insert(0.0);
                *entry += (sign as f64) * dem;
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
                    Some(g) => match unit_group_val(spec, g) {
                        Some(v) => v,
                        None => continue,
                    },
                    None => String::new(),
                };
                if max_per_target.is_some() {
                    let key = (rule_pos, bucket.clone(), t);
                    let cnt = self.spread_target_counts.entry(key).or_insert(0);
                    *cnt = (*cnt as isize + sign).max(0) as usize;
                }
                if max_per_scope.is_some()
                    && let Some(loc) = target_location_val(model, t, scope, on_target_label)
                {
                    let key = (rule_pos, bucket, loc);
                    let cnt = self.spread_scope_counts.entry(key).or_insert(0);
                    *cnt = (*cnt as isize + sign).max(0) as usize;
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
                let Some(gv) = unit_group_val(spec, group) else {
                    continue;
                };
                let Some(loc) = target_location_val(model, t, scope, on_target_label) else {
                    continue;
                };
                let map = self.distinct_counts.entry((rule_pos, loc)).or_default();
                let next = (*map.get(&gv).unwrap_or(&0) as isize + sign).max(0) as usize;
                if next == 0 {
                    map.remove(&gv);
                } else {
                    map.insert(gv, next);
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
                    Some(g) => match unit_group_val(spec, g) {
                        Some(v) => v,
                        None => continue,
                    },
                    None => String::new(),
                };
                let within_val = if within_scope.is_some() || within_target_label.is_some() {
                    match target_location_val(model, t, within_scope, within_target_label) {
                        Some(w) => w,
                        None => continue,
                    }
                } else {
                    String::new()
                };
                if let Some(agreed) = target_location_val(model, t, scope, on_target_label) {
                    let map = self
                        .colocate_counts
                        .entry((rule_pos, bucket, within_val))
                        .or_default();
                    let next = (*map.get(&agreed).unwrap_or(&0) as isize + sign).max(0) as usize;
                    if next == 0 {
                        map.remove(&agreed);
                    } else {
                        map.insert(agreed, next);
                    }
                }
            }
        }

        for (rule_pos, &ci) in self.depend_rules.iter().enumerate() {
            if let ConstraintSpec::Depend { group, scope, .. } = &model.problem.constraints[ci]
                && let Some(gv) = unit_group_val(spec, group)
                && let Some(sv) = t_spec.scopes.get(scope)
            {
                let key = (rule_pos, sv.clone(), gv);
                let cnt = self.depend_counts.entry(key).or_insert(0);
                *cnt = (*cnt as isize + sign).max(0) as usize;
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
pub struct Session {
    model: CompiledModel,
    state: AssignmentState,
    extra: ExtraTrackers,
    /// Dynamically placed units added after initial session creation.
    dynamic_assignments: BTreeMap<String, DynamicEntry>,
    cursor: usize,
    scratch_demands: Vec<f64>,
    scratch_best_score: Vec<f64>,
    scratch_cand_score: Vec<f64>,
    scratch_reserve_exempt: Vec<bool>,
    scratch_matching_quotas: Vec<usize>,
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
        let extra = ExtraTrackers::build(&model, &state);
        let nr = model.num_resources();
        let nt = model.num_tiers();
        let ng = model.goals.len();
        Ok(Self {
            model,
            state,
            extra,
            dynamic_assignments: BTreeMap::new(),
            cursor: 0,
            scratch_demands: vec![0.0; nr],
            scratch_best_score: vec![0.0; nt],
            scratch_cand_score: vec![0.0; nt],
            scratch_reserve_exempt: vec![false; ng],
            scratch_matching_quotas: Vec::new(),
        })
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
        let extra = ExtraTrackers::build(&model, &state);
        let nr = model.num_resources();
        let nt = model.num_tiers();
        let ng = model.goals.len();
        Self {
            model,
            state,
            extra,
            dynamic_assignments: BTreeMap::new(),
            cursor: 0,
            scratch_demands: vec![0.0; nr],
            scratch_best_score: vec![0.0; nt],
            scratch_cand_score: vec![0.0; nt],
            scratch_reserve_exempt: vec![false; ng],
            scratch_matching_quotas: Vec::new(),
        }
    }

    /// Places a single newly arriving unit onto the live fleet in $O(k \cdot D)$ time (typically
    /// microseconds even when 500,000 units are already active), enforcing all model constraints
    /// (`Capacity`, `Drain`, `Require`, hard `Quota`, `Spread`, `MaxDistinctGroups`, `Colocate`,
    /// `Depend`).
    pub fn place_unit(&mut self, unit_name: impl Into<String>, spec: &UnitSpec) -> Option<String> {
        let unit_name = unit_name.into();
        if self.dynamic_assignments.contains_key(&unit_name) {
            self.remove_dynamic_unit(&unit_name);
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

        // Precompute exact per-goal ReserveSpecialized exemptions (zero heap allocation).
        for (g_idx, g) in self.model.goals.iter().enumerate() {
            self.scratch_reserve_exempt[g_idx] = match &g.kind {
                crate::compiled::CompiledGoalKind::ReserveSpecialized { label, value, .. } => spec
                    .require
                    .iter()
                    .any(|e| e.requires_capability(label, value)),
                _ => false,
            };
        }

        // Precompute which hard quotas match this arriving unit (empty for simple fleets).
        self.scratch_matching_quotas.clear();
        if self.extra.active {
            for (hq_pos, hq) in self.extra.hard_quotas.iter().enumerate() {
                if let ConstraintSpec::Quota { where_unit, .. } =
                    &self.model.problem.constraints[hq.problem_ci]
                    && where_unit.iter().all(|e| e.matches(&unit_name, spec))
                {
                    self.scratch_matching_quotas.push(hq_pos);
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
        let demands = &self.scratch_demands;
        let reserve_exempt = &self.scratch_reserve_exempt;
        let arrival_ctx = ArrivalCtx {
            unit_name: &unit_name,
            spec,
            demands,
            matching_hard_quotas: &self.scratch_matching_quotas,
        };
        let best_score = &mut self.scratch_best_score;
        let cand_score = &mut self.scratch_cand_score;

        let eval_one = |t: usize,
                        model: &CompiledModel,
                        state: &AssignmentState,
                        extra: &ExtraTrackers,
                        best_t: &mut Option<usize>,
                        best_score: &mut [f64],
                        cand_score: &mut [f64]| {
            if model.drained[t] {
                return;
            }
            let t_labels = &model.target_labels[t];
            if !spec.require.iter().all(|e| e.matches(t_labels)) {
                return;
            }
            // Check per-target capacity limits directly against live `state.target_used`.
            for &ci in &model.non_quota_constraints {
                if let CompiledConstraint::Capacity {
                    resource_idx,
                    scope_key,
                    target_limits,
                    ..
                } = &model.constraints[ci]
                    && scope_key.is_none()
                {
                    let dem = demands[*resource_idx];
                    if dem > 0.0
                        && state.target_used[t * nr + *resource_idx] + dem
                            > target_limits[t] + EPSILON
                    {
                        return;
                    }
                }
            }
            if extra.active && !extra.can_place(model, state, &arrival_ctx, t) {
                return;
            }

            cand_score.fill(0.0);
            for (g_idx, g) in model.goals.iter().enumerate() {
                let delta = match &g.kind {
                    crate::compiled::CompiledGoalKind::LastResort { target_penalties } => {
                        target_penalties[t]
                    }
                    crate::compiled::CompiledGoalKind::ReserveSpecialized {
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
                    crate::compiled::CompiledGoalKind::Balance {
                        resource_idx,
                        formula:
                            crate::model::BalanceFormula::Squares
                            | crate::model::BalanceFormula::Concentrate,
                    } => {
                        let inv_sq = model.target_cap_inv_sq[t * nr + *resource_idx];
                        if inv_sq > 0.0 {
                            let d = demands[*resource_idx];
                            let cur = state.target_used[t * nr + *resource_idx];
                            let sq = d * (d + 2.0 * cur) * inv_sq;
                            if matches!(
                                g.kind,
                                crate::compiled::CompiledGoalKind::Balance {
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
                    crate::compiled::CompiledGoalKind::SoftCapacity { resource_idx } => {
                        let slot = t * nr + *resource_idx;
                        let soft = model.target_soft_capacity[slot];
                        let d = demands[*resource_idx];
                        let cur = state.target_used[slot];
                        (cur + d - soft).max(0.0) - (cur - soft).max(0.0)
                    }
                    crate::compiled::CompiledGoalKind::ResourceRatio {
                        resource_a,
                        resource_b,
                        target_ratio,
                    } => {
                        let cap_a = model.target_capacity[t * nr + *resource_a];
                        let cap_b = model.target_capacity[t * nr + *resource_b];
                        let used_a = state.target_used[t * nr + *resource_a];
                        let used_b = state.target_used[t * nr + *resource_b];
                        let d_a = demands[*resource_a];
                        let d_b = demands[*resource_b];
                        let before = (*target_ratio * (cap_a - used_a) - (cap_b - used_b)).max(0.0);
                        let after = (*target_ratio * (cap_a - (used_a + d_a))
                            - (cap_b - (used_b + d_b)))
                            .max(0.0);
                        after - before
                    }
                    crate::compiled::CompiledGoalKind::Pack if state.target_unit_count[t] == 0 => {
                        1.0
                    }
                    crate::compiled::CompiledGoalKind::FixedCost
                        if state.target_unit_count[t] == 0 =>
                    {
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
                &mut best_t,
                best_score,
                cand_score,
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
                    &mut best_t,
                    best_score,
                    cand_score,
                );
            }
        }

        let chosen = best_t?;
        self.state.target_unit_count[chosen] += 1;
        for (r, &d) in self.scratch_demands.iter().enumerate() {
            self.state.target_used[chosen * nr + r] += d;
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
                        self.state.quota_used[hq.quota_idx] += inc;
                        quota_deltas.push((hq.quota_idx, inc));
                    }
                }
            }
            self.extra.record_placement(
                &self.model,
                &unit_name,
                spec,
                chosen,
                &self.scratch_demands,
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
                demands: self.scratch_demands.clone(),
                spec: saved_spec,
                quota_deltas,
            },
        );
        Some(self.model.target_names[chosen].clone())
    }

    /// Removes a dynamically placed unit and frees its resources in $O(D)$ time.
    pub fn remove_dynamic_unit(&mut self, unit_name: &str) -> bool {
        let Some(entry) = self.dynamic_assignments.remove(unit_name) else {
            return false;
        };
        let nr = self.model.num_resources();
        let t = entry.target_idx;
        self.state.target_unit_count[t] -= 1;
        for (r, &d) in entry.demands.iter().enumerate() {
            self.state.target_used[t * nr + r] -= d;
        }
        for (quota_idx, inc) in entry.quota_deltas {
            self.state.quota_used[quota_idx] -= inc;
        }
        if let Some(ref spec) = entry.spec {
            self.extra
                .record_placement(&self.model, unit_name, spec, t, &entry.demands, -1);
        }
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
