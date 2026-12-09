use crate::model::{
    values_equal, BalanceFormula, ConstraintSpec, GoalKind, LabelOp, LabelValue, Problem,
    SolveMode, TargetTier,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use thiserror::Error;

pub const EPSILON: f64 = 1e-9;

#[derive(Debug, Error)]
pub enum CompileError {
    #[error("unsupported problem version {0}; expected 1")]
    UnsupportedVersion(u32),
    #[error("problem has no targets")]
    NoTargets,
    #[error("target '{target}' has invalid capacity {value} for resource '{resource}'")]
    InvalidCapacity {
        target: String,
        resource: String,
        value: f64,
    },
    #[error("unit '{unit}' has invalid demand {value} for resource '{resource}'")]
    InvalidDemand {
        unit: String,
        resource: String,
        value: f64,
    },
    #[error("unit '{unit}' references unknown assigned target '{target}'")]
    UnknownAssignedTarget { unit: String, target: String },
    #[error("drain constraint references unknown target '{target}'")]
    UnknownDrainTarget { target: String },
    #[error("unit '{unit}' has invalid preference: specify either `target` or both `scope` and `scope_value`")]
    InvalidPreference { unit: String },
    #[error("unit '{unit}' has invalid label predicate '{predicate}' (missing value)")]
    InvalidPredicate { unit: String, predicate: String },
    #[error("constraint '{kind}' has invalid parameter: {detail}")]
    InvalidConstraint { kind: &'static str, detail: String },
    #[error("goal has invalid non-finite or negative weight/penalty: {detail}")]
    InvalidGoal { detail: String },
}

/// Lexicographically ordered score across goal priority tiers.
/// Lower priority index always decides first; within each tier, smaller is better.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TieredScore {
    pub tiers: BTreeMap<u32, f64>,
}

impl TieredScore {
    pub fn add(&mut self, priority: u32, delta: f64) {
        *self.tiers.entry(priority).or_insert(0.0) += delta;
    }

    pub fn cmp_lex(&self, other: &Self) -> Ordering {
        let mut keys: Vec<u32> = self
            .tiers
            .keys()
            .chain(other.tiers.keys())
            .copied()
            .collect();
        keys.sort_unstable();
        keys.dedup();

        for k in keys {
            let a = self.tiers.get(&k).copied().unwrap_or(0.0);
            let b = other.tiers.get(&k).copied().unwrap_or(0.0);
            if (a - b).abs() > EPSILON {
                return a.partial_cmp(&b).unwrap_or(Ordering::Equal);
            }
        }
        Ordering::Equal
    }

    /// Returns `(leading_tier, baseline_score - self_score)` for the highest-priority tier where
    /// `self` differs from `baseline`. Positive delta means `self` improved over `baseline`.
    pub fn improvement_over(&self, baseline: &Self) -> Option<(u32, f64)> {
        let mut keys: Vec<u32> = self
            .tiers
            .keys()
            .chain(baseline.tiers.keys())
            .copied()
            .collect();
        keys.sort_unstable();
        keys.dedup();

        for k in keys {
            let cur = self.tiers.get(&k).copied().unwrap_or(0.0);
            let base = baseline.tiers.get(&k).copied().unwrap_or(0.0);
            if (base - cur).abs() > EPSILON {
                return Some((k, base - cur));
            }
        }
        None
    }
}

#[derive(Clone, Debug)]
pub enum CompiledConstraint {
    Capacity {
        resource_idx: usize,
        resource_name: String,
        max_utilization: Option<f64>,
        max_absolute: Option<f64>,
        scope_key: Option<String>,
    },
    Spread {
        label: String,
        /// Per-unit cohort bucket (None if unit does not participate in this rule).
        unit_bucket: Vec<Option<String>>,
        max_per_target: Option<usize>,
        /// Optional location key (scope or target label) and per-target location value.
        location_key: Option<String>,
        target_location: Vec<Option<String>>,
        max_per_scope: Option<usize>,
    },
    Colocate {
        label: String,
        /// Per-unit cohort bucket (None if unit does not participate in this rule).
        unit_bucket: Vec<Option<String>>,
        /// Optional location key (scope or target label) and per-target location value.
        location_key: Option<String>,
        target_location: Vec<Option<String>>,
    },
    Drain {
        target_mask: Vec<bool>,
    },
    MaxChurn {
        max_total_moves: Option<usize>,
        max_moves_per_target: Option<usize>,
    },
}

#[derive(Clone, Debug)]
pub struct CompiledGoal {
    pub priority: u32,
    pub weight: f64,
    pub kind: CompiledGoalKind,
}

#[derive(Clone, Debug)]
pub enum CompiledGoalKind {
    LastResort {
        target_penalties: Vec<f64>,
    },
    ReserveSpecialized {
        label: String,
        value: LabelValue,
        /// penalty[u][t] = penalty if target t has capability and unit u does not require it.
        unit_target_penalty: Vec<Vec<f64>>,
    },
    /// Rendezvous (HRW) consistent hashing rank cost: 0.0 for preferred home target, 1.0 for 2nd, etc.
    ConsistentHash {
        unit_target_rank_cost: Vec<Vec<f64>>,
    },
    Affinity,
    Balance {
        resource_idx: usize,
        formula: BalanceFormula,
    },
    Pack,
    MinimizeMovement,
    /// Damping switching cost (`base_penalty + unit.stickiness` per moved unit).
    DampingMoveCost {
        base_penalty: f64,
    },
}

/// Indexed, validated representation of a [`Problem`] shared by all solver engines.
#[derive(Clone, Debug)]
pub struct CompiledModel {
    pub problem: Problem,
    pub mode: SolveMode,
    pub target_names: Vec<String>,
    pub target_index: HashMap<String, usize>,
    pub unit_names: Vec<String>,
    pub unit_index: HashMap<String, usize>,
    pub resource_names: Vec<String>,
    pub resource_index: HashMap<String, usize>,

    /// capacity[t][r]
    pub target_capacity: Vec<Vec<f64>>,
    /// demand[u][r]
    pub unit_demand: Vec<Vec<f64>>,
    /// initial_assignment[u]
    pub initial_assignment: Vec<Option<usize>>,
    /// pinned[u]
    pub pinned: Vec<bool>,
    /// cooldown[u]
    pub cooldown: Vec<bool>,
    /// stickiness[u]
    pub stickiness: Vec<f64>,
    /// drained[t]
    pub drained: Vec<bool>,
    /// target_scopes[t] -> scope_key -> scope_value
    pub target_scopes: Vec<BTreeMap<String, String>>,
    /// unit_groups[u] -> group_key -> group_value
    pub unit_groups: Vec<BTreeMap<String, String>>,
    /// affinity[u][t]
    pub unit_affinity: Vec<Vec<f64>>,
    /// static_rejections[u][t] = reasons target t fails unit u's static rules (Require, Drain)
    pub static_rejections: Vec<Vec<Vec<String>>>,
    /// eligible_targets[u] = targets with empty static_rejections[u][t]
    pub eligible_targets: Vec<Vec<usize>>,

    pub constraints: Vec<CompiledConstraint>,
    pub goals: Vec<CompiledGoal>,
    pub damping_min_improvement: f64,
}

impl CompiledModel {
    pub fn compile(problem: Problem) -> Result<Self, CompileError> {
        if problem.version != 1 {
            return Err(CompileError::UnsupportedVersion(problem.version));
        }
        if problem.targets.is_empty() {
            return Err(CompileError::NoTargets);
        }

        let target_names: Vec<String> = problem.targets.keys().cloned().collect();
        let target_index: HashMap<String, usize> = target_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();

        let unit_names: Vec<String> = problem.units.keys().cloned().collect();
        let unit_index: HashMap<String, usize> = unit_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();

        // Collect all resource names across targets, units, constraints, and goals.
        let mut resource_set = std::collections::BTreeSet::new();
        for t in problem.targets.values() {
            for r in t.capacity.keys() {
                resource_set.insert(r.clone());
            }
        }
        for u in problem.units.values() {
            for r in u.demand.keys() {
                resource_set.insert(r.clone());
            }
        }
        for c in &problem.constraints {
            if let ConstraintSpec::Capacity { resource, .. } = c {
                resource_set.insert(resource.clone());
            }
        }
        for g in &problem.goals {
            if let GoalKind::Balance { resource, .. } = &g.kind {
                resource_set.insert(resource.clone());
            }
        }

        let resource_names: Vec<String> = resource_set.into_iter().collect();
        let resource_index: HashMap<String, usize> = resource_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();

        let num_targets = target_names.len();
        let num_units = unit_names.len();
        let num_resources = resource_names.len();

        let mut target_capacity = vec![vec![0.0; num_resources]; num_targets];
        let mut target_scopes = Vec::with_capacity(num_targets);
        for (t_idx, t_name) in target_names.iter().enumerate() {
            let spec = &problem.targets[t_name];
            for (r_name, &cap) in &spec.capacity {
                if !cap.is_finite() || cap < 0.0 {
                    return Err(CompileError::InvalidCapacity {
                        target: t_name.clone(),
                        resource: r_name.clone(),
                        value: cap,
                    });
                }
                let r_idx = resource_index[r_name];
                target_capacity[t_idx][r_idx] = cap;
            }
            target_scopes.push(spec.scopes.clone());
        }

        let mut unit_demand = vec![vec![0.0; num_resources]; num_units];
        let mut initial_assignment = vec![None; num_units];
        let mut pinned = vec![false; num_units];
        let mut cooldown = vec![false; num_units];
        let mut stickiness = vec![0.0; num_units];
        let mut unit_groups = Vec::with_capacity(num_units);
        let mut unit_affinity = vec![vec![0.0; num_targets]; num_units];

        for (u_idx, u_name) in unit_names.iter().enumerate() {
            let spec = &problem.units[u_name];
            for (r_name, &dem) in &spec.demand {
                if !dem.is_finite() || dem < 0.0 {
                    return Err(CompileError::InvalidDemand {
                        unit: u_name.clone(),
                        resource: r_name.clone(),
                        value: dem,
                    });
                }
                let r_idx = resource_index[r_name];
                unit_demand[u_idx][r_idx] = dem;
            }
            if let Some(ref assigned_name) = spec.assigned {
                let Some(&t_idx) = target_index.get(assigned_name) else {
                    return Err(CompileError::UnknownAssignedTarget {
                        unit: u_name.clone(),
                        target: assigned_name.clone(),
                    });
                };
                initial_assignment[u_idx] = Some(t_idx);
            }
            if !spec.stickiness.is_finite() || spec.stickiness < 0.0 {
                return Err(CompileError::InvalidGoal {
                    detail: format!(
                        "unit '{u_name}' stickiness must be finite and >= 0, got {}",
                        spec.stickiness
                    ),
                });
            }
            pinned[u_idx] = spec.pinned;
            cooldown[u_idx] = spec.cooldown;
            stickiness[u_idx] = spec.stickiness;
            unit_groups.push(spec.groups.clone());

            for expr in &spec.require {
                if expr.op != LabelOp::Exists && expr.value.is_none() {
                    return Err(CompileError::InvalidPredicate {
                        unit: u_name.clone(),
                        predicate: expr.to_string(),
                    });
                }
            }

            for pref in &spec.prefer {
                if !pref.score.is_finite() {
                    return Err(CompileError::InvalidPreference {
                        unit: u_name.clone(),
                    });
                }
                match (&pref.target, &pref.scope, &pref.scope_value) {
                    (Some(t_name), None, None) => {
                        if let Some(&t_idx) = target_index.get(t_name) {
                            unit_affinity[u_idx][t_idx] += pref.score;
                        }
                    }
                    (None, Some(s_key), Some(s_val)) => {
                        for (t_idx, scopes) in target_scopes.iter().enumerate() {
                            if scopes.get(s_key).is_some_and(|v| v == s_val) {
                                unit_affinity[u_idx][t_idx] += pref.score;
                            }
                        }
                    }
                    _ => {
                        return Err(CompileError::InvalidPreference {
                            unit: u_name.clone(),
                        });
                    }
                }
            }
        }

        // Compile constraints and collect drained targets.
        let mut drained = vec![false; num_targets];
        // Effective target `require` predicates per unit (unit's own `require` + matching rule-level `Require`).
        let mut effective_requires: Vec<Vec<crate::model::LabelExpr>> = unit_names
            .iter()
            .map(|n| problem.units[n].require.clone())
            .collect();

        // Helper closure to compute per-unit bucket from optional `group` + `where_unit` filter.
        let build_unit_buckets =
            |group: &Option<String>, where_unit: &[crate::model::UnitExpr]| -> Vec<Option<String>> {
                unit_names
                    .iter()
                    .map(|u_name| {
                        let u_spec = &problem.units[u_name];
                        if !where_unit.iter().all(|expr| expr.matches(u_name, u_spec)) {
                            return None;
                        }
                        match group {
                            Some(g_key) => u_spec.groups.get(g_key).cloned(),
                            None => Some("*".to_string()),
                        }
                    })
                    .collect()
            };

        // Helper closure to compute per-target location from `scope` or `on_target_label`.
        let build_target_locations =
            |scope: &Option<String>,
             on_target_label: &Option<String>|
             -> (Option<String>, Vec<Option<String>>) {
                if let Some(lbl) = on_target_label {
                    let locs = target_names
                        .iter()
                        .map(|t_name| {
                            problem.targets[t_name]
                                .labels
                                .get(lbl)
                                .map(ToString::to_string)
                        })
                        .collect();
                    (Some(format!("label.{lbl}")), locs)
                } else if let Some(s_key) = scope {
                    let locs = target_names
                        .iter()
                        .map(|t_name| problem.targets[t_name].scopes.get(s_key).cloned())
                        .collect();
                    (Some(format!("scope.{s_key}")), locs)
                } else {
                    (None, Vec::new())
                }
            };

        let mut constraints = Vec::with_capacity(problem.constraints.len());
        for c in &problem.constraints {
            match c {
                ConstraintSpec::Capacity {
                    resource,
                    max_utilization,
                    max_absolute,
                    scope,
                } => {
                    let max_util = match (*max_utilization, *max_absolute) {
                        (Some(u), _) => {
                            if !u.is_finite() || u <= 0.0 {
                                return Err(CompileError::InvalidConstraint {
                                    kind: "capacity",
                                    detail: format!("max_utilization must be > 0, got {u}"),
                                });
                            }
                            Some(u)
                        }
                        (None, None) => Some(1.0),
                        (None, Some(_)) => None,
                    };
                    if let Some(abs) = max_absolute
                        && (!abs.is_finite() || *abs < 0.0)
                    {
                        return Err(CompileError::InvalidConstraint {
                            kind: "capacity",
                            detail: format!("max_absolute must be >= 0, got {abs}"),
                        });
                    }
                    constraints.push(CompiledConstraint::Capacity {
                        resource_idx: resource_index[resource],
                        resource_name: resource.clone(),
                        max_utilization: max_util,
                        max_absolute: *max_absolute,
                        scope_key: scope.clone(),
                    });
                }
                ConstraintSpec::Require {
                    where_unit,
                    require_target,
                } => {
                    for expr in where_unit {
                        if expr.op != LabelOp::Exists && expr.value.is_none() {
                            return Err(CompileError::InvalidConstraint {
                                kind: "require",
                                detail: format!("where_unit predicate '{expr}' is missing a value"),
                            });
                        }
                    }
                    for expr in require_target {
                        if expr.op != LabelOp::Exists && expr.value.is_none() {
                            return Err(CompileError::InvalidConstraint {
                                kind: "require",
                                detail: format!(
                                    "require_target predicate '{expr}' is missing a value"
                                ),
                            });
                        }
                    }
                    for (u_idx, u_name) in unit_names.iter().enumerate() {
                        let u_spec = &problem.units[u_name];
                        if where_unit.iter().all(|expr| expr.matches(u_name, u_spec)) {
                            effective_requires[u_idx].extend(require_target.iter().cloned());
                        }
                    }
                }
                ConstraintSpec::Spread {
                    group,
                    where_unit,
                    max_per_target,
                    scope,
                    on_target_label,
                    max_per_scope,
                } => {
                    if max_per_target.is_none() && max_per_scope.is_none() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "spread",
                            detail: "specify max_per_target and/or max_per_scope".to_string(),
                        });
                    }
                    if group.is_none() && where_unit.is_empty() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "spread",
                            detail: "specify `group` and/or `where_unit`".to_string(),
                        });
                    }
                    let unit_bucket = build_unit_buckets(group, where_unit);
                    let (location_key, target_location) =
                        build_target_locations(scope, on_target_label);
                    let label = group
                        .clone()
                        .unwrap_or_else(|| "where_unit".to_string());
                    constraints.push(CompiledConstraint::Spread {
                        label,
                        unit_bucket,
                        max_per_target: *max_per_target,
                        location_key,
                        target_location,
                        max_per_scope: *max_per_scope,
                    });
                }
                ConstraintSpec::Colocate {
                    group,
                    where_unit,
                    scope,
                    on_target_label,
                } => {
                    if group.is_none() && where_unit.is_empty() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "colocate",
                            detail: "specify `group` and/or `where_unit`".to_string(),
                        });
                    }
                    let unit_bucket = build_unit_buckets(group, where_unit);
                    let (location_key, target_location) =
                        build_target_locations(scope, on_target_label);
                    let label = group
                        .clone()
                        .unwrap_or_else(|| "where_unit".to_string());
                    constraints.push(CompiledConstraint::Colocate {
                        label,
                        unit_bucket,
                        location_key,
                        target_location,
                    });
                }
                ConstraintSpec::Drain { targets } => {
                    let mut mask = vec![false; num_targets];
                    for t_name in targets {
                        let Some(&t_idx) = target_index.get(t_name) else {
                            return Err(CompileError::UnknownDrainTarget {
                                target: t_name.clone(),
                            });
                        };
                        mask[t_idx] = true;
                        drained[t_idx] = true;
                    }
                    constraints.push(CompiledConstraint::Drain { target_mask: mask });
                }
                ConstraintSpec::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                } => {
                    if max_total_moves.is_none() && max_moves_per_target.is_none() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "max_churn",
                            detail: "specify max_total_moves and/or max_moves_per_target"
                                .to_string(),
                        });
                    }
                    constraints.push(CompiledConstraint::MaxChurn {
                        max_total_moves: *max_total_moves,
                        max_moves_per_target: *max_moves_per_target,
                    });
                }
            }
        }

        // Precompute static eligibility (unit + rule Require + Drain).
        let mut static_rejections = vec![vec![Vec::new(); num_targets]; num_units];
        let mut eligible_targets = vec![Vec::new(); num_units];
        for u_idx in 0..num_units {
            for (t_idx, t_name) in target_names.iter().enumerate() {
                let t_spec = &problem.targets[t_name];
                if drained[t_idx] {
                    static_rejections[u_idx][t_idx].push("target is draining".to_string());
                }
                for expr in &effective_requires[u_idx] {
                    if !expr.matches(&t_spec.labels) {
                        static_rejections[u_idx][t_idx]
                            .push(format!("require failed: {expr}"));
                    }
                }
                if static_rejections[u_idx][t_idx].is_empty() {
                    eligible_targets[u_idx].push(t_idx);
                }
            }
        }

        // Compile goals.
        let mut goals = Vec::with_capacity(problem.goals.len() + 1);
        for g in &problem.goals {
            if !g.weight.is_finite() || g.weight < 0.0 {
                return Err(CompileError::InvalidGoal {
                    detail: format!("weight must be finite and >= 0, got {}", g.weight),
                });
            }
            let kind = match &g.kind {
                GoalKind::LastResort {
                    secondary_penalty,
                    last_resort_penalty,
                } => {
                    if !secondary_penalty.is_finite()
                        || *secondary_penalty < 0.0
                        || !last_resort_penalty.is_finite()
                        || *last_resort_penalty < 0.0
                    {
                        return Err(CompileError::InvalidGoal {
                            detail: "last_resort penalties must be finite and >= 0".to_string(),
                        });
                    }
                    let target_penalties = target_names
                        .iter()
                        .map(|n| match problem.targets[n].tier {
                            TargetTier::Primary => 0.0,
                            TargetTier::Secondary => *secondary_penalty,
                            TargetTier::LastResort => *last_resort_penalty,
                        })
                        .collect();
                    CompiledGoalKind::LastResort { target_penalties }
                }
                GoalKind::ReserveSpecialized {
                    label,
                    value,
                    penalty,
                } => {
                    if !penalty.is_finite() || *penalty < 0.0 {
                        return Err(CompileError::InvalidGoal {
                            detail: format!("reserve_specialized penalty must be >= 0, got {penalty}"),
                        });
                    }
                    let target_has_cap: Vec<bool> = target_names
                        .iter()
                        .map(|n| {
                            problem.targets[n]
                                .labels
                                .get(label)
                                .is_some_and(|v| values_equal(v, value))
                        })
                        .collect();
                    let mut unit_target_penalty = vec![vec![0.0; num_targets]; num_units];
                    for u_idx in 0..num_units {
                        let unit_needs_it = effective_requires[u_idx]
                            .iter()
                            .any(|expr| expr.requires_capability(label, value));
                        if !unit_needs_it {
                            for t_idx in 0..num_targets {
                                if target_has_cap[t_idx] {
                                    unit_target_penalty[u_idx][t_idx] = *penalty;
                                }
                            }
                        }
                    }
                    CompiledGoalKind::ReserveSpecialized {
                        label: label.clone(),
                        value: value.clone(),
                        unit_target_penalty,
                    }
                }
                GoalKind::ConsistentHash { key_field } => {
                    let mut unit_target_rank_cost = vec![vec![0.0; num_targets]; num_units];
                    for (u_idx, u_name) in unit_names.iter().enumerate() {
                        let u_spec = &problem.units[u_name];
                        let key = resolve_hash_key(key_field, u_name, u_spec);
                        let mut ranked: Vec<(u64, usize)> = target_names
                            .iter()
                            .enumerate()
                            .map(|(t_idx, t_name)| (hrw_hash(&key, t_name), t_idx))
                            .collect();
                        // Highest hash wins (rank 0 = cost 0.0, rank 1 = cost 1.0, ...).
                        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                        for (rank, &(_, t_idx)) in ranked.iter().enumerate() {
                            unit_target_rank_cost[u_idx][t_idx] = rank as f64;
                        }
                    }
                    CompiledGoalKind::ConsistentHash {
                        unit_target_rank_cost,
                    }
                }
                GoalKind::Affinity => CompiledGoalKind::Affinity,
                GoalKind::Balance { resource, formula } => CompiledGoalKind::Balance {
                    resource_idx: resource_index[resource],
                    formula: *formula,
                },
                GoalKind::Pack => CompiledGoalKind::Pack,
                GoalKind::MinimizeMovement => CompiledGoalKind::MinimizeMovement,
            };
            goals.push(CompiledGoal {
                priority: g.priority,
                weight: g.weight,
                kind,
            });
        }

        // Compile optional anti-oscillation damping policy.
        let mut damping_min_improvement = 0.0;
        if let Some(ref damping) = problem.damping {
            if !damping.move_penalty.is_finite() || damping.move_penalty < 0.0 {
                return Err(CompileError::InvalidGoal {
                    detail: format!(
                        "damping.move_penalty must be finite and >= 0, got {}",
                        damping.move_penalty
                    ),
                });
            }
            if !damping.min_improvement.is_finite() || damping.min_improvement < 0.0 {
                return Err(CompileError::InvalidGoal {
                    detail: format!(
                        "damping.min_improvement must be finite and >= 0, got {}",
                        damping.min_improvement
                    ),
                });
            }
            damping_min_improvement = damping.min_improvement;
            let any_stickiness = stickiness.iter().any(|&s| s > 0.0);
            if damping.move_penalty > 0.0 || any_stickiness {
                let priority = damping
                    .penalty_priority
                    .unwrap_or_else(|| goals.iter().map(|g| g.priority).max().unwrap_or(0));
                goals.push(CompiledGoal {
                    priority,
                    weight: 1.0,
                    kind: CompiledGoalKind::DampingMoveCost {
                        base_penalty: damping.move_penalty,
                    },
                });
            }
        }

        let mode = problem.mode;
        Ok(Self {
            problem,
            mode,
            target_names,
            target_index,
            unit_names,
            unit_index,
            resource_names,
            resource_index,
            target_capacity,
            unit_demand,
            initial_assignment,
            pinned,
            cooldown,
            stickiness,
            drained,
            target_scopes,
            unit_groups,
            unit_affinity,
            static_rejections,
            eligible_targets,
            constraints,
            goals,
            damping_min_improvement,
        })
    }

    pub fn num_targets(&self) -> usize {
        self.target_names.len()
    }

    pub fn num_units(&self) -> usize {
        self.unit_names.len()
    }

    pub fn num_resources(&self) -> usize {
        self.resource_names.len()
    }

    /// Returns the list of unit indices the solver is responsible for placing/moving.
    pub fn units_to_place(&self) -> Vec<usize> {
        (0..self.num_units())
            .filter(|&u| match self.mode {
                SolveMode::PlacePending => match self.initial_assignment[u] {
                    None => true,
                    Some(t) => !self.pinned[u] && self.drained[t],
                },
                SolveMode::Rebalance => {
                    if self.pinned[u] {
                        return false;
                    }
                    // Units on cooldown resist voluntary rebalancing, but still evacuate drained targets.
                    if self.cooldown[u]
                        && let Some(t) = self.initial_assignment[u]
                        && !self.drained[t]
                    {
                        return false;
                    }
                    true
                }
            })
            .collect()
    }

    /// Creates an initial [`AssignmentState`] with fixed/kept units placed and units-to-place unassigned.
    pub fn initial_state_for_solving(&self) -> AssignmentState {
        let mut state = AssignmentState::new(self.num_units(), self.num_targets(), self.num_resources());
        let to_place: Vec<bool> = {
            let mut m = vec![false; self.num_units()];
            for u in self.units_to_place() {
                m[u] = true;
            }
            m
        };
        for u in 0..self.num_units() {
            if !to_place[u]
                && let Some(t) = self.initial_assignment[u] {
                    state.place(self, u, t);
                }
        }
        state
    }
}

/// Mutable assignment state tracking per-target resource usage and counts for fast evaluation.
#[derive(Clone, Debug)]
pub struct AssignmentState {
    pub unit_to_target: Vec<Option<usize>>,
    /// used[t][r]
    pub target_used: Vec<Vec<f64>>,
    pub target_unit_count: Vec<usize>,
}

impl AssignmentState {
    pub fn new(num_units: usize, num_targets: usize, num_resources: usize) -> Self {
        Self {
            unit_to_target: vec![None; num_units],
            target_used: vec![vec![0.0; num_resources]; num_targets],
            target_unit_count: vec![0; num_targets],
        }
    }

    pub fn place(&mut self, model: &CompiledModel, u: usize, t: usize) {
        debug_assert!(self.unit_to_target[u].is_none());
        self.unit_to_target[u] = Some(t);
        self.target_unit_count[t] += 1;
        for r in 0..model.num_resources() {
            self.target_used[t][r] += model.unit_demand[u][r];
        }
    }

    pub fn unplace(&mut self, model: &CompiledModel, u: usize) -> Option<usize> {
        let t = self.unit_to_target[u].take()?;
        self.target_unit_count[t] -= 1;
        for r in 0..model.num_resources() {
            self.target_used[t][r] -= model.unit_demand[u][r];
        }
        Some(t)
    }

    /// Checks all hard constraints if `u` were placed onto `t`. Returns empty vec if feasible,
    /// otherwise human-readable rejection reasons.
    pub fn check_place(&self, model: &CompiledModel, u: usize, t: usize) -> Vec<String> {
        let mut reasons = model.static_rejections[u][t].clone();

        for c in &model.constraints {
            match c {
                CompiledConstraint::Capacity {
                    resource_idx,
                    resource_name,
                    max_utilization,
                    max_absolute,
                    scope_key,
                } => {
                    let dem = model.unit_demand[u][*resource_idx];
                    if dem <= 0.0 {
                        continue;
                    }
                    if let Some(s_key) = scope_key {
                        if let Some(s_val) = model.target_scopes[t].get(s_key) {
                            let mut scope_used = dem;
                            let mut scope_cap = 0.0;
                            for other_t in 0..model.num_targets() {
                                if model.target_scopes[other_t].get(s_key) == Some(s_val) {
                                    scope_used += self.target_used[other_t][*resource_idx];
                                    scope_cap += model.target_capacity[other_t][*resource_idx];
                                }
                            }
                            if let Some(max_u) = max_utilization {
                                let limit = scope_cap * max_u;
                                if scope_used > limit + EPSILON {
                                    reasons.push(format!(
                                        "scope capacity exceeded ({s_key}={s_val}, {resource_name}): {scope_used:.2} > {limit:.2}"
                                    ));
                                }
                            }
                            if let Some(max_a) = max_absolute
                                && scope_used > *max_a + EPSILON {
                                    reasons.push(format!(
                                        "scope absolute capacity exceeded ({s_key}={s_val}, {resource_name}): {scope_used:.2} > {max_a:.2}"
                                    ));
                                }
                        }
                    } else {
                        let new_used = self.target_used[t][*resource_idx] + dem;
                        let cap = model.target_capacity[t][*resource_idx];
                        if let Some(max_u) = max_utilization {
                            let limit = cap * max_u;
                            if new_used > limit + EPSILON {
                                reasons.push(format!(
                                    "capacity exceeded ({resource_name}): {new_used:.2} > {limit:.2} ({:.0}% of {cap:.2})",
                                    max_u * 100.0
                                ));
                            }
                        }
                        if let Some(max_a) = max_absolute
                            && new_used > *max_a + EPSILON {
                                reasons.push(format!(
                                    "capacity exceeded ({resource_name}): {new_used:.2} > {max_a:.2}"
                                ));
                            }
                    }
                }
                CompiledConstraint::Spread {
                    label,
                    unit_bucket,
                    max_per_target,
                    location_key,
                    target_location,
                    max_per_scope,
                } => {
                    let Some(ref bucket) = unit_bucket[u] else {
                        continue;
                    };
                    if let Some(max_t) = max_per_target {
                        let existing = self
                            .unit_to_target
                            .iter()
                            .enumerate()
                            .filter(|&(other_u, assigned)| {
                                *assigned == Some(t)
                                    && unit_bucket[other_u].as_deref() == Some(bucket.as_str())
                            })
                            .count();
                        if existing + 1 > *max_t {
                            reasons.push(format!(
                                "spread exceeded ({label}={bucket}): {} > max_per_target {max_t}",
                                existing + 1
                            ));
                        }
                    }
                    if let (Some(loc_key), Some(max_s)) = (location_key, max_per_scope)
                        && let Some(ref loc_val) = target_location[t]
                    {
                        let existing = self
                            .unit_to_target
                            .iter()
                            .enumerate()
                            .filter(|&(other_u, assigned)| {
                                assigned.is_some_and(|ot| {
                                    target_location[ot].as_deref() == Some(loc_val.as_str())
                                }) && unit_bucket[other_u].as_deref() == Some(bucket.as_str())
                            })
                            .count();
                        if existing + 1 > *max_s {
                            reasons.push(format!(
                                "scope spread exceeded ({label}={bucket} in {loc_key}={loc_val}): {} > max_per_scope {max_s}",
                                existing + 1
                            ));
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    label,
                    unit_bucket,
                    location_key,
                    target_location,
                } => {
                    let Some(ref bucket) = unit_bucket[u] else {
                        continue;
                    };
                    if let Some(loc_key) = location_key
                        && target_location[t].is_none()
                    {
                        reasons.push(format!(
                            "colocate violated ({label}={bucket} requires target to define {loc_key})"
                        ));
                        continue;
                    }
                    for (other_u, assigned) in self.unit_to_target.iter().enumerate() {
                        let Some(other_t) = *assigned else {
                            continue;
                        };
                        if unit_bucket[other_u].as_deref() != Some(bucket.as_str()) {
                            continue;
                        }
                        if let Some(loc_key) = location_key {
                            if target_location[t] != target_location[other_t] {
                                reasons.push(format!(
                                    "colocate violated ({label}={bucket} must share {loc_key} {:?} with '{}')",
                                    target_location[other_t], model.unit_names[other_u]
                                ));
                                break;
                            }
                        } else if other_t != t {
                            reasons.push(format!(
                                "colocate violated ({label}={bucket} must share target '{}' with '{}')",
                                model.target_names[other_t], model.unit_names[other_u]
                            ));
                            break;
                        }
                    }
                }
                CompiledConstraint::Drain { .. } => {
                    // Already captured in static_rejections.
                }
                CompiledConstraint::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                } => {
                    let is_move = model.initial_assignment[u].is_some_and(|init_t| init_t != t);
                    if !is_move {
                        continue;
                    }
                    if let Some(max_total) = max_total_moves {
                        let existing_moves = (0..model.num_units())
                            .filter(|&other_u| {
                                model.initial_assignment[other_u].is_some()
                                    && self.unit_to_target[other_u].is_some()
                                    && model.initial_assignment[other_u]
                                        != self.unit_to_target[other_u]
                            })
                            .count();
                        if existing_moves + 1 > *max_total {
                            reasons.push(format!(
                                "max_churn exceeded: {} > max_total_moves {max_total}",
                                existing_moves + 1
                            ));
                        }
                    }
                    if let Some(max_per_t) = max_moves_per_target {
                        let init_t = model.initial_assignment[u].unwrap();
                        let outgoing = (0..model.num_units())
                            .filter(|&other_u| {
                                model.initial_assignment[other_u] == Some(init_t)
                                    && self.unit_to_target[other_u].is_some_and(|ct| ct != init_t)
                            })
                            .count();
                        if outgoing + 1 > *max_per_t {
                            reasons.push(format!(
                                "max_churn exceeded on '{}': {} > max_moves_per_target {max_per_t}",
                                model.target_names[init_t],
                                outgoing + 1
                            ));
                        }
                        let incoming = (0..model.num_units())
                            .filter(|&other_u| {
                                self.unit_to_target[other_u] == Some(t)
                                    && model.initial_assignment[other_u]
                                        .is_some_and(|it| it != t)
                            })
                            .count();
                        if incoming + 1 > *max_per_t {
                            reasons.push(format!(
                                "max_churn exceeded on '{}': {} > max_moves_per_target {max_per_t}",
                                model.target_names[t],
                                incoming + 1
                            ));
                        }
                    }
                }
            }
        }

        reasons
    }

    /// Evaluates the full [`TieredScore`] of the current assignment state.
    pub fn evaluate_score(&self, model: &CompiledModel) -> TieredScore {
        let mut score = TieredScore::default();

        for g in &model.goals {
            let raw = match &g.kind {
                CompiledGoalKind::LastResort { target_penalties } => {
                    let mut sum = 0.0;
                    for (t, &count) in self.target_unit_count.iter().enumerate() {
                        if count > 0 {
                            // Penalize both activating and loading fallback targets.
                            sum += target_penalties[t] * (count as f64);
                        }
                    }
                    sum
                }
                CompiledGoalKind::ReserveSpecialized {
                    unit_target_penalty,
                    ..
                } => {
                    let mut sum = 0.0;
                    for (u, assigned) in self.unit_to_target.iter().enumerate() {
                        if let Some(t) = *assigned {
                            sum += unit_target_penalty[u][t];
                        }
                    }
                    sum
                }
                CompiledGoalKind::ConsistentHash {
                    unit_target_rank_cost,
                } => {
                    let mut sum = 0.0;
                    for (u, assigned) in self.unit_to_target.iter().enumerate() {
                        if let Some(t) = *assigned {
                            sum += unit_target_rank_cost[u][t];
                        }
                    }
                    sum
                }
                CompiledGoalKind::Affinity => {
                    let mut sum = 0.0;
                    for (u, assigned) in self.unit_to_target.iter().enumerate() {
                        if let Some(t) = *assigned {
                            // Minimize negative affinity so higher preference score is better.
                            sum -= model.unit_affinity[u][t];
                        }
                    }
                    sum
                }
                CompiledGoalKind::Balance {
                    resource_idx,
                    formula,
                } => {
                    let mut utils = Vec::with_capacity(model.num_targets());
                    for t in 0..model.num_targets() {
                        if model.drained[t] {
                            continue;
                        }
                        let cap = model.target_capacity[t][*resource_idx];
                        if cap > 0.0 {
                            utils.push(self.target_used[t][*resource_idx] / cap);
                        }
                    }
                    if utils.is_empty() {
                        0.0
                    } else {
                        match formula {
                            BalanceFormula::Squares => utils.iter().map(|u| u * u).sum(),
                            BalanceFormula::Max => {
                                utils.iter().copied().fold(0.0_f64, f64::max)
                            }
                            BalanceFormula::Linear => {
                                let mean = utils.iter().sum::<f64>() / (utils.len() as f64);
                                utils.iter().map(|u| (u - mean).abs()).sum()
                            }
                        }
                    }
                }
                CompiledGoalKind::Pack => self
                    .target_unit_count
                    .iter()
                    .filter(|&&c| c > 0)
                    .count() as f64,
                CompiledGoalKind::MinimizeMovement => {
                    let mut moved = 0.0;
                    for u in 0..model.num_units() {
                        if let (Some(init_t), Some(cur_t)) =
                            (model.initial_assignment[u], self.unit_to_target[u])
                            && init_t != cur_t
                        {
                            moved += 1.0 + model.stickiness[u];
                        }
                    }
                    moved
                }
                CompiledGoalKind::DampingMoveCost { base_penalty } => {
                    let mut cost = 0.0;
                    for u in 0..model.num_units() {
                        if let (Some(init_t), Some(cur_t)) =
                            (model.initial_assignment[u], self.unit_to_target[u])
                            && init_t != cur_t
                        {
                            cost += *base_penalty + model.stickiness[u];
                        }
                    }
                    cost
                }
            };

            score.add(g.priority, raw * g.weight);
        }

        score
    }
}

fn resolve_hash_key(key_field: &str, unit_name: &str, unit: &crate::model::UnitSpec) -> String {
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

/// Deterministic 64-bit Rendezvous (Highest Random Weight) hash of `(key, target_name)`.
/// Uses FNV-1a followed by a SplitMix64 finalizer for uniform avalanche across platforms.
fn hrw_hash(key: &str, target_name: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in key
        .as_bytes()
        .iter()
        .chain(std::iter::once(&0xff_u8))
        .chain(target_name.as_bytes())
    {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}
