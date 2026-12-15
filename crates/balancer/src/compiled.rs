use crate::model::{
    values_equal, BalanceFormula, ConstraintSpec, GoalKind, LabelExpr, LabelOp, LabelValue,
    Problem, SolveMode, TargetTier,
};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use thiserror::Error;

pub const EPSILON: f64 = 1e-9;

/// Candidate split placement `(parts, tier_deltas)` returned by `AssignmentState::find_best_split`.
pub type SplitCandidate = (Vec<(usize, f64)>, Vec<f64>);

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

    /// Strictly transitive total-order lexicographical comparison (safe for `slice::sort_by`).
    pub fn cmp_lex_total(&self, other: &Self) -> Ordering {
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
            let ord = a.total_cmp(&b);
            if ord != Ordering::Equal {
                return ord;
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

/// Compare two dense tier-score slices lexicographically with `EPSILON` tolerance
/// (for pairwise improvement checks only; not transitive for `sort_by`).
#[inline]
pub fn cmp_dense_lex(a: &[f64], b: &[f64]) -> Ordering {
    for (&x, &y) in a.iter().zip(b.iter()) {
        if (x - y).abs() > EPSILON {
            return x.partial_cmp(&y).unwrap_or(Ordering::Equal);
        }
    }
    Ordering::Equal
}

/// Strictly transitive total-order lexicographical comparison of dense tier-score slices
/// (safe for `slice::sort_by`).
#[inline]
pub fn cmp_dense_lex_total(a: &[f64], b: &[f64]) -> Ordering {
    for (&x, &y) in a.iter().zip(b.iter()) {
        let ord = x.total_cmp(&y);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Lexicographical comparison of dense tier-score slices using per-state realized rounding-error
/// bounds `err_a` and `err_b`.
///
/// Uses `tol = err_a[k] + err_b[k]` (computed strictly from the realized terms in each state,
/// never from unchosen/dominated options) so IEEE-754 cancellation noise around `0.0` (e.g.
/// `(-0.1) + (-0.2) + 0.3`) is treated as a tie while exact binary64 scores (e.g. `1e13` vs
/// `1e13 + 1.0`) and small-scale objectives (e.g. `Balance::Squares` with `cap = 100_000`) are
/// cleanly distinguished.
#[inline]
pub(crate) fn cmp_dense_lex_with_err(
    a: &[f64],
    err_a: &[f64],
    b: &[f64],
    err_b: &[f64],
) -> Ordering {
    for k in 0..a.len().min(b.len()) {
        let x = a[k];
        let y = b[k];
        if !x.is_finite() || !y.is_finite() {
            let ord = x.total_cmp(&y);
            if ord != Ordering::Equal {
                return ord;
            }
            continue;
        }
        let tol = err_a.get(k).copied().unwrap_or(0.0) + err_b.get(k).copied().unwrap_or(0.0);
        if (x - y).abs() > tol {
            return x.total_cmp(&y);
        }
    }
    Ordering::Equal
}

/// Cap dense `[bucket * num_targets]` `Spread` occupancy tables to 4 MiB (`1_000_000 * 4 B`).
const MAX_SPREAD_TARGET_SLOTS: usize = 1_000_000;
/// Cap dense `[bucket * num_locs]` `Spread` scope occupancy tables to 4 MiB (`1_000_000 * 4 B`).
const MAX_SPREAD_SCOPE_SLOTS: usize = 1_000_000;
/// Buckets with `<= 16` units scan inline when dense target tables are disabled.
const SPREAD_TINY_BUCKET_LEN: usize = 16;

#[inline]
fn spread_sparse_key(bid: usize, t: usize) -> u64 {
    ((bid as u64) << 32) | (t as u64 & 0xFFFF_FFFF)
}

#[derive(Clone, Debug)]
pub enum CompiledConstraint {
    Capacity {
        resource_idx: usize,
        resource_name: String,
        max_utilization: Option<f64>,
        max_absolute: Option<f64>,
        scope_key: Option<String>,
        transient: bool,
        /// Precomputed per-target hard limit when `scope_key.is_none()`.
        target_limits: Vec<f64>,
        /// Index into `AssignmentState::scoped_cap_used` when `scope_key.is_some()`.
        scoped_cap_idx: Option<usize>,
        /// Per-target dense scope ID when `scope_key.is_some()`.
        target_scope_id: Vec<Option<usize>>,
        /// Per-unit initial scope ID (`initial_assignment[u]`'s scope) when `scope_key.is_some() && transient`.
        unit_init_scope_id: Vec<Option<usize>>,
        /// Total capacity per dense scope ID when `scope_key.is_some()`.
        scope_caps: Vec<f64>,
        /// Precomputed hard limit per dense scope ID when `scope_key.is_some()`.
        scope_limits: Vec<f64>,
        /// Initial usage per dense scope ID when `scope_key.is_some() && transient`.
        scope_transient_base: Vec<f64>,
    },
    Spread {
        label: String,
        unit_bucket: Vec<Option<String>>,
        unit_bucket_id: Vec<Option<usize>>,
        bucket_units: Vec<Vec<usize>>,
        max_per_target: Option<usize>,
        location_key: Option<String>,
        target_location: Vec<Option<String>>,
        target_location_id: Vec<Option<usize>>,
        max_per_scope: Option<usize>,
        min_scopes: Option<usize>,
        /// Tier-1 dense `[bid * num_targets + t]` occupancy index when `num_buckets * num_targets <= 1M`.
        target_dense_idx: Option<usize>,
        /// Tier-2 pre-reserved sparse `HashMap<(bid, t), u32>` index for buckets with `len > 16`
        /// when `target_dense_idx.is_none()`.
        target_sparse_idx: Option<usize>,
        /// Dense `[bid * num_locs + loc_id]` scope occupancy index when `num_buckets * num_locs <= 1M`.
        scope_dense_idx: Option<usize>,
        /// Number of distinct target location IDs (`0` if no target has the location key).
        num_locs: usize,
    },
    Colocate {
        colocate_idx: Option<usize>,
        label: String,
        unit_bucket: Vec<Option<String>>,
        unit_bucket_id: Vec<Option<usize>>,
        bucket_units: Vec<Vec<usize>>,
        location_key: Option<String>,
        target_location: Vec<Option<String>>,
        /// Unified agreed-on location ID (`Some(t)` for target-level Colocate, or dense `B` ID).
        target_agreed_id: Vec<Option<usize>>,
        within_key: Option<String>,
        target_within: Vec<Option<String>>,
        /// Partition ID (`Some(0)` for global Colocate, or dense `A` ID; `None` if target lacks `A`).
        target_within_id: Vec<Option<usize>>,
        num_within: usize,
    },
    Depend {
        depend_idx: usize,
        group_key: String,
        scope_key: String,
        unit_group_id: Vec<Option<usize>>,
        target_scope_id: Vec<Option<usize>>,
        num_scopes: usize,
        deps_of: Vec<Vec<usize>>,
        rev_deps_of: Vec<Vec<usize>>,
        /// True for every group on the LHS of any dependency (including self-dependencies
        /// `("A", "A")`), requiring targets to carry `scope_key`.
        is_dep_holder: Vec<bool>,
    },
    Drain {
        target_mask: Vec<bool>,
    },
    MaxChurn {
        max_total_moves: Option<usize>,
        max_moves_per_target: Option<usize>,
        /// `(resource_idx, resource_name, max_absolute)`
        max_moved_resource: Option<(usize, String, f64)>,
    },
    Quota {
        quota_idx: usize,
        label: String,
        unit_mask: Vec<bool>,
        target_mask: Vec<bool>,
        /// `None` means unit count (`resource == "units"`).
        resource_idx: Option<usize>,
        limit: f64,
        soft: bool,
    },
    /// O(1) incremental cap on distinct unit group values per target/scope/label.
    MaxDistinctGroups {
        distinct_idx: usize,
        group_key: String,
        loc_name: String,
        /// Per-unit dense group ID (`None` if unit doesn't match `where_unit` or lacks `group`).
        unit_group_id: Vec<Option<usize>>,
        /// Per-target dense location/scope ID (`None` if target lacks `scope`/`on_target_label`).
        target_loc_id: Vec<Option<usize>>,
        num_groups: usize,
        num_locs: usize,
        max_distinct: usize,
    },
}

/// Compiled splitting rules for a `splittable` unit.
#[derive(Clone, Debug)]
pub struct CompiledSplitSpec {
    pub max_parts: Option<usize>,
    /// Minimum fraction lower bound per part (incorporates constant `min_amount / demand` when no
    /// `target_demand` is present; callers with a target index should use [`Self::min_frac_on`]).
    pub min_fraction: f64,
    /// Explicit `split.min_fraction` (`0.0` if unset).
    pub raw_min_fraction: f64,
    /// Positive `(resource_idx, min_amount)` requirements evaluated against `model.demand_on(u, t, r)`.
    pub min_amount: Vec<(usize, f64)>,
    pub same_label: Option<String>,
    pub quantum_denominator: Option<u32>,
}

impl CompiledSplitSpec {
    /// Computes the exact minimum feasible split fraction for unit `u` on target `t`, combining
    /// `raw_min_fraction` and target-specific `min_amount[r] / demand_on(u, t, r)`.
    /// Returns `f64::INFINITY` if `min_amount[r] > 0` while `demand_on(u, t, r) <= 0`.
    #[inline]
    pub fn min_frac_on(&self, model: &CompiledModel, u: usize, t: usize) -> f64 {
        let mut mf = self.raw_min_fraction;
        for &(ri, amt) in &self.min_amount {
            if amt > 0.0 {
                let dem = model.demand_on(u, t, ri);
                if dem <= 0.0 {
                    return f64::INFINITY;
                }
                let req = amt / dem;
                if req > mf {
                    mf = req;
                }
            }
        }
        mf
    }
}

/// Collision-free structured key for deduplicating static `LabelExpr` eligibility groups.
#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum CanonicalLabelValue {
    Bool(bool),
    Int(i64),
    FloatBits(u64),
    String(String),
    List(Vec<CanonicalLabelValue>),
}

impl CanonicalLabelValue {
    fn from_value(v: &LabelValue) -> Self {
        match v {
            LabelValue::Bool(b) => Self::Bool(*b),
            LabelValue::Int(i) => Self::Int(*i),
            LabelValue::Float(f) => {
                let bits = if f.is_nan() {
                    f64::NAN.to_bits()
                } else if *f == 0.0 {
                    0.0_f64.to_bits()
                } else {
                    f.to_bits()
                };
                Self::FloatBits(bits)
            }
            LabelValue::String(s) => Self::String(s.clone()),
            LabelValue::List(items) => Self::List(items.iter().map(Self::from_value).collect()),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
enum CanonicalLabelOp {
    Eq,
    Ne,
    Gte,
    Lte,
    In,
    Exists,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
struct CanonicalLabelExpr {
    label: String,
    op: CanonicalLabelOp,
    value: Option<CanonicalLabelValue>,
}

impl CanonicalLabelExpr {
    fn from_expr(expr: &LabelExpr) -> Self {
        let op = match expr.op {
            LabelOp::Eq => CanonicalLabelOp::Eq,
            LabelOp::Ne => CanonicalLabelOp::Ne,
            LabelOp::Gte => CanonicalLabelOp::Gte,
            LabelOp::Lte => CanonicalLabelOp::Lte,
            LabelOp::In => CanonicalLabelOp::In,
            LabelOp::Exists => CanonicalLabelOp::Exists,
        };
        Self {
            label: expr.label.clone(),
            op,
            value: expr.value.as_ref().map(CanonicalLabelValue::from_value),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CompiledGoal {
    pub priority: u32,
    pub tier_idx: usize,
    pub weight: f64,
    pub kind: CompiledGoalKind,
}

#[derive(Clone, Debug)]
pub enum CompiledGoalKind {
    LastResort {
        target_penalties: Vec<f64>,
    },
    /// Factored O(N + M) representation (zero N x M allocation).
    ReserveSpecialized {
        label: String,
        value: LabelValue,
        unit_exempt: Vec<bool>,
        target_has_cap: Vec<bool>,
        penalty: f64,
    },
    /// Deduplicated Rendezvous (HRW) consistent hashing.
    ConsistentHash {
        unit_key_id: Vec<usize>,
        /// Either precomputed `[unique_key][target]` rank (when `unique_keys <= 2048`),
        /// or on-the-fly normalized hash score when every unit has a unique key.
        key_ranks: Option<Vec<Vec<u32>>>,
        unique_keys: Vec<String>,
    },
    Affinity,
    Balance {
        resource_idx: usize,
        formula: BalanceFormula,
    },
    SoftCapacity {
        resource_idx: usize,
    },
    QuotaOverage,
    PeakQuotaUtilization,
    ResourceRatio {
        resource_a: usize,
        resource_b: usize,
        target_ratio: f64,
    },
    Pack,
    FixedCost,
    MinimizeMovement,
    MovedResource {
        resource_idx: usize,
    },
    DampingMoveCost {
        base_penalty: f64,
    },
}

/// Indexed, validated, zero-$N\times M$-matrix representation of a [`Problem`] shared by all
/// solver engines.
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

    /// Flat `[t * num_resources + r]` capacity slab.
    pub target_capacity: Vec<f64>,
    /// Flat `[t * num_resources + r]` soft-headroom slab (defaults to `target_capacity`).
    pub target_soft_capacity: Vec<f64>,
    /// Flat `[t * num_resources + r]` precomputed `1.0 / (cap * cap)` (0.0 if cap == 0).
    pub target_cap_inv_sq: Vec<f64>,
    /// Flat `[t * num_resources + r]` initial usage slab for transient migration capacity.
    pub target_transient_base: Vec<f64>,
    /// Per-target fixed opening/activation cost (`TargetSpec::fixed_cost`).
    pub target_fixed_cost: Vec<f64>,
    /// Flat `[u * num_resources + r]` demand slab.
    pub unit_demand: Vec<f64>,
    /// Optional flat `[(u * num_targets + t) * num_resources + r]` target-specific demand overrides
    /// (`None` when no unit sets `target_demand`, preserving zero-$N\times M$ memory).
    pub unit_target_demand: Option<Vec<f64>>,
    /// Precomputed representative total demand per unit (O(1) lookup for Greedy/LNS sorting).
    pub unit_sort_demand: Vec<f64>,
    /// Precomputed peak single-resource demand per unit (O(1) lookup for LNS sorting).
    pub unit_peak_demand: Vec<f64>,
    pub initial_assignment: Vec<Option<usize>>,
    pub pinned: Vec<bool>,
    pub cooldown: Vec<bool>,
    pub stickiness: Vec<f64>,
    pub splittable: Vec<bool>,
    pub has_splittable_units: bool,
    pub unit_split: Vec<Option<CompiledSplitSpec>>,
    pub unit_priority: Vec<i32>,
    pub drained: Vec<bool>,
    pub has_drained_targets: bool,
    pub target_labels: Vec<BTreeMap<String, LabelValue>>,
    pub target_scopes: Vec<BTreeMap<String, String>>,
    pub unit_groups: Vec<BTreeMap<String, String>>,
    /// Sparse per-unit explicit target affinity entries `[(target_idx, score)]` (zero N x M matrix).
    pub unit_affinity_sparse: Vec<Vec<(usize, f64)>>,
    /// Number of distinct scope keys referenced by unit `prefer_scope` rules (0 when unused).
    pub scope_pref_key_count: usize,
    /// Map from scope key name to compact key id `[0..scope_pref_key_count)` (empty when unused).
    pub scope_pref_key_index: HashMap<String, usize>,
    /// Per scope key, map from scope value string to compact `u32` value id (empty when unused).
    pub scope_pref_val_index: Vec<HashMap<String, u32>>,
    /// Flat `[t * scope_pref_key_count + key_id] -> val_id` (`u32::MAX` if target lacks key; empty when unused).
    pub target_scope_pref_val: Vec<u32>,
    /// Inverted index `[key_id][val_id] -> Vec<target_idx>` (empty when unused).
    pub scope_pref_targets: Vec<Vec<Vec<usize>>>,
    /// Per-unit aggregated `(key_id, val_id, score)` scope preferences (empty when unused).
    pub unit_scope_prefs: Vec<Vec<(u32, u32, f64)>>,

    /// Deduplicated static eligibility groups: each signature stores its eligible targets once.
    pub elig_groups: Vec<Vec<usize>>,
    pub unit_elig_group: Vec<usize>,
    /// Effective target predicates per eligibility group (for lazy explanation strings).
    pub elig_group_requires: Vec<Vec<LabelExpr>>,

    pub constraints: Vec<CompiledConstraint>,
    pub num_quotas: usize,
    /// Precomputed `1.0 / limit` for each quota (`0.0` if non-positive or non-finite).
    pub quota_inv_limit: Vec<f64>,
    pub has_hard_quotas: bool,
    pub has_scoped_capacity: bool,
    /// `(num_scopes, transient)` for each scoped `Capacity` constraint.
    pub scoped_cap_table_sizes: Vec<(usize, bool)>,
    /// Indices into `constraints` of all scoped `Capacity` constraints.
    pub scoped_cap_constraints: Vec<usize>,
    /// Indices into `constraints` of all hard (`!soft`) `Quota` constraints.
    pub hard_quota_constraints: Vec<usize>,
    /// Inverted index: `quotas_by_target[t]` holds indices into `constraints` for every `Quota`
    /// whose `target_mask[t]` is true.
    pub quotas_by_target: Vec<Vec<usize>>,
    /// Inverted index: `quotas_by_unit[u]` holds indices into `constraints` for every `Quota`
    /// whose `unit_mask[u]` is true (populated when total entries <= 8M for bounded memory).
    pub quotas_by_unit: Vec<Vec<usize>>,
    pub has_quotas_by_unit: bool,
    /// Indices into `constraints` of all non-`Quota` constraints (avoids scanning thousands of
    /// quotas when checking Capacity/Spread/Colocate/MaxChurn/Depend).
    pub non_quota_constraints: Vec<usize>,
    /// Indices into `constraints` of all `MaxChurn` constraints.
    pub churn_constraints: Vec<usize>,
    /// Table lengths `num_groups * num_scopes` for each compiled `Depend` constraint.
    pub depend_table_sizes: Vec<usize>,
    /// `(num_locs, num_groups)` for each compiled `MaxDistinctGroups` constraint.
    pub distinct_group_table_sizes: Vec<(usize, usize)>,
    /// Table lengths `num_buckets * num_within` for each `Colocate` using O(1) `ColocateSlot`s.
    pub colocate_table_sizes: Vec<usize>,
    /// Table lengths `num_buckets * num_targets` for dense `Spread.max_per_target` tables.
    pub spread_target_table_sizes: Vec<usize>,
    /// Pre-reserved `HashMap` capacities for sparse `Spread.max_per_target` tables (`len > 16` buckets).
    pub spread_target_sparse_caps: Vec<usize>,
    /// `(num_buckets, num_locs)` for dense `Spread` scope occupancy tables.
    pub spread_scope_table_sizes: Vec<(usize, usize)>,
    /// True iff any `Spread` constraint uses a dense or sparse occupancy table.
    pub has_spread_occupancy_tables: bool,
    pub has_non_separable_goals: bool,
    pub has_peak_quota_goal: bool,
    pub has_pack_goal: bool,
    pub has_fixed_cost_goal: bool,
    /// True only when every compiled goal is guaranteed to produce non-negative tier scores.
    pub all_goals_non_negative: bool,
    pub tier_priorities: Vec<u32>,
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

        let num_targets = problem.targets.len();
        let num_units = problem.units.len();

        let mut target_names = Vec::with_capacity(num_targets);
        let mut target_specs = Vec::with_capacity(num_targets);
        let mut target_index = HashMap::with_capacity(num_targets);
        for (i, (name, spec)) in problem.targets.iter().enumerate() {
            target_names.push(name.clone());
            target_specs.push(spec);
            target_index.insert(name.clone(), i);
        }

        let mut unit_names = Vec::with_capacity(num_units);
        let mut unit_specs = Vec::with_capacity(num_units);
        let mut unit_index = HashMap::with_capacity(num_units);
        for (i, (name, spec)) in problem.units.iter().enumerate() {
            unit_names.push(name.clone());
            unit_specs.push(spec);
            unit_index.insert(name.clone(), i);
        }

        let mut resource_set = BTreeSet::new();
        for t in &target_specs {
            for r in t.capacity.keys() {
                if !resource_set.contains(r) {
                    resource_set.insert(r.clone());
                }
            }
        }
        for u in &unit_specs {
            for r in u.demand.keys() {
                if !resource_set.contains(r) {
                    resource_set.insert(r.clone());
                }
            }
            for res_map in u.target_demand.values() {
                for r in res_map.keys() {
                    if !resource_set.contains(r) {
                        resource_set.insert(r.clone());
                    }
                }
            }
            if let Some(ref sp) = u.split
                && let Some(ref min_amt) = sp.min_amount
            {
                for r in min_amt.keys() {
                    if !resource_set.contains(r) {
                        resource_set.insert(r.clone());
                    }
                }
            }
        }
        for c in &problem.constraints {
            match c {
                ConstraintSpec::Capacity { resource, .. } => {
                    if !resource_set.contains(resource) {
                        resource_set.insert(resource.clone());
                    }
                }
                ConstraintSpec::Quota { resource, .. }
                    if resource != "units" && !resource_set.contains(resource) =>
                {
                    resource_set.insert(resource.clone());
                }
                ConstraintSpec::MaxChurn {
                    max_moved_resource: Some(lim),
                    ..
                } if !resource_set.contains(&lim.resource) => {
                    resource_set.insert(lim.resource.clone());
                }
                _ => {}
            }
        }
        for g in &problem.goals {
            match &g.kind {
                GoalKind::Balance { resource, .. }
                | GoalKind::SoftCapacity { resource }
                | GoalKind::MovedResource { resource }
                    if !resource_set.contains(resource) =>
                {
                    resource_set.insert(resource.clone());
                }
                GoalKind::ResourceRatio {
                    resource_a,
                    resource_b,
                    ..
                } => {
                    if !resource_set.contains(resource_a) {
                        resource_set.insert(resource_a.clone());
                    }
                    if !resource_set.contains(resource_b) {
                        resource_set.insert(resource_b.clone());
                    }
                }
                _ => {}
            }
        }

        let resource_names: Vec<String> = resource_set.into_iter().collect();
        let resource_index: HashMap<String, usize> = resource_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i))
            .collect();

        let num_resources = resource_names.len();

        let mut target_capacity = vec![0.0; num_targets * num_resources];
        let mut target_soft_capacity = vec![0.0; num_targets * num_resources];
        let mut target_cap_inv_sq = vec![0.0; num_targets * num_resources];
        let mut target_fixed_cost = Vec::with_capacity(num_targets);
        let mut target_labels = Vec::with_capacity(num_targets);
        let mut target_scopes = Vec::with_capacity(num_targets);
        for (t_idx, spec) in target_specs.iter().enumerate() {
            if !spec.fixed_cost.is_finite() {
                return Err(CompileError::InvalidGoal {
                    detail: format!(
                        "target '{}' has non-finite fixed_cost: {}",
                        target_names[t_idx], spec.fixed_cost
                    ),
                });
            }
            target_fixed_cost.push(spec.fixed_cost);
            for (r_name, &cap) in &spec.capacity {
                if !cap.is_finite() || cap < 0.0 {
                    return Err(CompileError::InvalidCapacity {
                        target: target_names[t_idx].clone(),
                        resource: r_name.clone(),
                        value: cap,
                    });
                }
                let r_idx = resource_index[r_name];
                let slot = t_idx * num_resources + r_idx;
                target_capacity[slot] = cap;
                target_soft_capacity[slot] = cap;
                if cap > 0.0 {
                    let inv_sq = 1.0 / (cap * cap);
                    if inv_sq.is_finite() && inv_sq > 0.0 {
                        target_cap_inv_sq[slot] = inv_sq;
                    }
                }
            }
            for (r_name, &soft) in &spec.soft_capacity {
                if !soft.is_finite() || soft < 0.0 {
                    return Err(CompileError::InvalidCapacity {
                        target: target_names[t_idx].clone(),
                        resource: r_name.clone(),
                        value: soft,
                    });
                }
                if let Some(&r_idx) = resource_index.get(r_name) {
                    target_soft_capacity[t_idx * num_resources + r_idx] = soft;
                }
            }
            target_labels.push(spec.labels.clone());
            target_scopes.push(spec.scopes.clone());
        }

        let mut unit_demand = vec![0.0; num_units * num_resources];
        let any_target_demand = unit_specs.iter().any(|u| !u.target_demand.is_empty());
        let mut unit_target_demand: Option<Vec<f64>> = if any_target_demand {
            Some(vec![0.0; num_units * num_targets * num_resources])
        } else {
            None
        };
        let mut initial_assignment = vec![None; num_units];
        let mut pinned = vec![false; num_units];
        let mut cooldown = vec![false; num_units];
        let mut stickiness = vec![0.0; num_units];
        let mut splittable = vec![false; num_units];
        let mut has_splittable_units = false;
        let mut unit_split: Vec<Option<CompiledSplitSpec>> = vec![None; num_units];
        let mut unit_priority = vec![0; num_units];
        let mut unit_groups = Vec::with_capacity(num_units);
        let mut unit_affinity_sparse: Vec<Vec<(usize, f64)>> = Vec::with_capacity(num_units);

        // Pre-scan whether any unit uses `prefer_scope` so problems without scope preferences
        // pay zero memory and zero CPU overhead.
        let mut scope_pref_key_index: HashMap<String, usize> = HashMap::new();
        for spec in &unit_specs {
            for pref in &spec.prefer {
                if let (None, Some(s_key), Some(_)) = (&pref.target, &pref.scope, &pref.scope_value)
                    && !scope_pref_key_index.contains_key(s_key)
                {
                    let kid = scope_pref_key_index.len();
                    scope_pref_key_index.insert(s_key.clone(), kid);
                }
            }
        }
        let scope_pref_key_count = scope_pref_key_index.len();
        let mut scope_pref_val_index: Vec<HashMap<String, u32>> = if scope_pref_key_count > 0 {
            vec![HashMap::new(); scope_pref_key_count]
        } else {
            Vec::new()
        };
        let mut target_scope_pref_val: Vec<u32> = if scope_pref_key_count > 0 {
            vec![u32::MAX; num_targets * scope_pref_key_count]
        } else {
            Vec::new()
        };
        let mut scope_pref_targets: Vec<Vec<Vec<usize>>> = if scope_pref_key_count > 0 {
            vec![Vec::new(); scope_pref_key_count]
        } else {
            Vec::new()
        };
        if scope_pref_key_count > 0 {
            // Deterministic key list for cache-friendly O(M * K) target indexing.
            let mut key_names = vec![String::new(); scope_pref_key_count];
            for (k, &kid) in &scope_pref_key_index {
                key_names[kid] = k.clone();
            }
            for (t_idx, scopes) in target_scopes.iter().enumerate() {
                let row = t_idx * scope_pref_key_count;
                for (kid, k_name) in key_names.iter().enumerate() {
                    if let Some(s_val) = scopes.get(k_name) {
                        let vmap = &mut scope_pref_val_index[kid];
                        let vid = if let Some(&existing) = vmap.get(s_val) {
                            existing
                        } else {
                            let next = vmap.len() as u32;
                            vmap.insert(s_val.clone(), next);
                            scope_pref_targets[kid].push(Vec::new());
                            next
                        };
                        target_scope_pref_val[row + kid] = vid;
                        scope_pref_targets[kid][vid as usize].push(t_idx);
                    }
                }
            }
        }
        let mut unit_scope_prefs: Vec<Vec<(u32, u32, f64)>> = if scope_pref_key_count > 0 {
            Vec::with_capacity(num_units)
        } else {
            Vec::new()
        };

        for (u_idx, spec) in unit_specs.iter().enumerate() {
            let u_name = &unit_names[u_idx];
            for (r_name, &dem) in &spec.demand {
                if !dem.is_finite() || dem < 0.0 {
                    return Err(CompileError::InvalidDemand {
                        unit: u_name.clone(),
                        resource: r_name.clone(),
                        value: dem,
                    });
                }
                let r_idx = resource_index[r_name];
                unit_demand[u_idx * num_resources + r_idx] = dem;
                if let Some(ref mut utd) = unit_target_demand {
                    for t_idx in 0..num_targets {
                        utd[(u_idx * num_targets + t_idx) * num_resources + r_idx] = dem;
                    }
                }
            }
            for (t_name, res_map) in &spec.target_demand {
                for (r_name, &dem) in res_map {
                    if !dem.is_finite() || dem < 0.0 {
                        return Err(CompileError::InvalidDemand {
                            unit: u_name.clone(),
                            resource: r_name.clone(),
                            value: dem,
                        });
                    }
                }
                if let Some(ref mut utd) = unit_target_demand
                    && let Some(&t_idx) = target_index.get(t_name)
                {
                    for (r_name, &dem) in res_map {
                        if let Some(&r_idx) = resource_index.get(r_name) {
                            utd[(u_idx * num_targets + t_idx) * num_resources + r_idx] = dem;
                        }
                    }
                }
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
            let is_split = spec.splittable || spec.split.is_some();
            splittable[u_idx] = is_split;
            if is_split {
                has_splittable_units = true;
                let sp = spec.split.as_ref();
                let max_parts = sp.and_then(|s| s.max_parts);
                if let Some(mp) = max_parts
                    && mp == 0
                {
                    return Err(CompileError::InvalidConstraint {
                        kind: "split",
                        detail: format!("unit '{u_name}' split.max_parts must be >= 1"),
                    });
                }
                let mut raw_min_frac = 0.0_f64;
                if let Some(mf) = sp.and_then(|s| s.min_fraction) {
                    if !mf.is_finite() || mf <= 0.0 || mf > 1.0 {
                        return Err(CompileError::InvalidConstraint {
                            kind: "split",
                            detail: format!(
                                "unit '{u_name}' split.min_fraction must be in (0.0, 1.0], got {mf}"
                            ),
                        });
                    }
                    raw_min_frac = mf;
                }
                let mut min_eff_frac = raw_min_frac;
                let mut compiled_min_amount: Vec<(usize, f64)> = Vec::new();
                if let Some(min_amts) = sp.and_then(|s| s.min_amount.as_ref()) {
                    for (r_name, &amt) in min_amts {
                        if !amt.is_finite() || amt < 0.0 {
                            return Err(CompileError::InvalidConstraint {
                                kind: "split",
                                detail: format!(
                                    "unit '{u_name}' split.min_amount[{r_name}] must be >= 0, got {amt}"
                                ),
                            });
                        }
                        if amt > 0.0 {
                            let ri = resource_index[r_name];
                            compiled_min_amount.push((ri, amt));
                            if unit_target_demand.is_none() {
                                let dem = unit_demand[u_idx * num_resources + ri];
                                if dem <= 0.0 {
                                    min_eff_frac = 1.0;
                                } else {
                                    min_eff_frac = min_eff_frac.max((amt / dem).min(1.0));
                                }
                            }
                        }
                    }
                }
                let quantum_denominator = sp.and_then(|s| s.quantum_denominator);
                if let Some(q) = quantum_denominator
                    && q < 2
                {
                    return Err(CompileError::InvalidConstraint {
                        kind: "split",
                        detail: format!(
                            "unit '{u_name}' split.quantum_denominator must be >= 2, got {q}"
                        ),
                    });
                }
                unit_split[u_idx] = Some(CompiledSplitSpec {
                    max_parts,
                    min_fraction: min_eff_frac,
                    raw_min_fraction: raw_min_frac,
                    min_amount: compiled_min_amount,
                    same_label: sp.and_then(|s| s.same_label.clone()),
                    quantum_denominator,
                });
            }
            unit_priority[u_idx] = spec.priority;
            unit_groups.push(spec.groups.clone());

            for expr in &spec.require {
                if expr.op != LabelOp::Exists && expr.value.is_none() {
                    return Err(CompileError::InvalidPredicate {
                        unit: u_name.clone(),
                        predicate: expr.to_string(),
                    });
                }
            }

            let mut aff_map: BTreeMap<usize, f64> = BTreeMap::new();
            let mut scope_map: BTreeMap<(u32, u32), f64> = BTreeMap::new();
            for pref in &spec.prefer {
                if !pref.score.is_finite() {
                    return Err(CompileError::InvalidPreference {
                        unit: u_name.clone(),
                    });
                }
                match (&pref.target, &pref.scope, &pref.scope_value) {
                    (Some(t_name), None, None) => {
                        if let Some(&t_idx) = target_index.get(t_name) {
                            let entry = aff_map.entry(t_idx).or_insert(0.0);
                            *entry += pref.score;
                            if !entry.is_finite() {
                                return Err(CompileError::InvalidPreference {
                                    unit: u_name.clone(),
                                });
                            }
                        }
                    }
                    (None, Some(s_key), Some(s_val)) => {
                        if let Some(&kid) = scope_pref_key_index.get(s_key)
                            && let Some(&vid) = scope_pref_val_index[kid].get(s_val)
                        {
                            let entry = scope_map.entry((kid as u32, vid)).or_insert(0.0);
                            *entry += pref.score;
                            if !entry.is_finite() {
                                return Err(CompileError::InvalidPreference {
                                    unit: u_name.clone(),
                                });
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
            if scope_pref_key_count > 0 {
                let sprefs: Vec<(u32, u32, f64)> = scope_map
                    .into_iter()
                    .filter(|&(_, s)| s != 0.0)
                    .map(|((kid, vid), s)| (kid, vid, s))
                    .collect();
                // Fast guard against additive overflow across explicit + multiple scope prefs:
                // only inspect individual targets when the worst-case sum could overflow f64.
                if !sprefs.is_empty() {
                    let mut sum_pos = 0.0_f64;
                    let mut sum_neg = 0.0_f64;
                    for &(_, _, s) in &sprefs {
                        if s > 0.0 {
                            sum_pos += s;
                        } else {
                            sum_neg += s;
                        }
                    }
                    let multi_scope_risk =
                        sprefs.len() > 1 && (!sum_pos.is_finite() || !sum_neg.is_finite());
                    if multi_scope_risk {
                        for t_idx in 0..num_targets {
                            let mut total = aff_map.get(&t_idx).copied().unwrap_or(0.0);
                            let base = t_idx * scope_pref_key_count;
                            for &(kid, vid, s) in &sprefs {
                                if target_scope_pref_val[base + kid as usize] == vid {
                                    total += s;
                                }
                            }
                            if !total.is_finite() {
                                return Err(CompileError::InvalidPreference {
                                    unit: u_name.clone(),
                                });
                            }
                        }
                    } else if !aff_map.is_empty() {
                        for (&t_idx, &ts) in &aff_map {
                            if !(ts + sum_pos).is_finite() || !(ts + sum_neg).is_finite() {
                                let mut total = ts;
                                let base = t_idx * scope_pref_key_count;
                                for &(kid, vid, s) in &sprefs {
                                    if target_scope_pref_val[base + kid as usize] == vid {
                                        total += s;
                                    }
                                }
                                if !total.is_finite() {
                                    return Err(CompileError::InvalidPreference {
                                        unit: u_name.clone(),
                                    });
                                }
                            }
                        }
                    }
                }
                unit_scope_prefs.push(sprefs);
            }
            unit_affinity_sparse.push(aff_map.into_iter().collect());
        }

        // Compile constraints and collect drained targets + rule-level requires.
        let mut drained = vec![false; num_targets];
        let mut effective_requires: Vec<Vec<LabelExpr>> = unit_names
            .iter()
            .map(|n| problem.units[n].require.clone())
            .collect();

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

        // Normalize `unit_sort_demand` by fleet mean target capacity per resource so unit ordering
        // is scale-invariant across heterogeneous units (e.g. CPU cores vs RAM GB/MB) and places
        // dominant-resource-heavy units before smaller balanced units (DRF / Tetris principle).
        let mut res_inv_mean_cap = vec![1.0_f64; num_resources];
        if num_targets > 0 {
            let nt_f = num_targets as f64;
            for r in 0..num_resources {
                let total_cap: f64 = (0..num_targets)
                    .map(|t| target_capacity[t * num_resources + r])
                    .sum();
                let mean_cap = total_cap / nt_f;
                if mean_cap > EPSILON {
                    res_inv_mean_cap[r] = 1.0 / mean_cap;
                }
            }
        }

        let mut unit_sort_demand = vec![0.0; num_units];
        let mut unit_peak_demand = vec![0.0; num_units];
        for u_idx in 0..num_units {
            if let Some(ref utd) = unit_target_demand {
                let mut sum_norm = 0.0;
                let mut max_norm = 0.0_f64;
                let mut peak = 0.0_f64;
                let inv_nt = 1.0 / (num_targets.max(1) as f64);
                for r in 0..num_resources {
                    let mut r_sum = 0.0;
                    for t_idx in 0..num_targets {
                        let d = utd[(u_idx * num_targets + t_idx) * num_resources + r];
                        r_sum += d;
                        peak = peak.max(d);
                    }
                    let norm = (r_sum * inv_nt) * res_inv_mean_cap[r];
                    sum_norm += norm;
                    max_norm = max_norm.max(norm);
                }
                unit_sort_demand[u_idx] = max_norm + 0.01 * sum_norm;
                unit_peak_demand[u_idx] = peak;
            } else {
                let mut sum_norm = 0.0;
                let mut max_norm = 0.0_f64;
                let mut peak = 0.0_f64;
                for r in 0..num_resources {
                    let d = unit_demand[u_idx * num_resources + r];
                    let norm = d * res_inv_mean_cap[r];
                    sum_norm += norm;
                    max_norm = max_norm.max(norm);
                    peak = peak.max(d);
                }
                unit_sort_demand[u_idx] = max_norm + 0.01 * sum_norm;
                unit_peak_demand[u_idx] = peak;
            }
        }

        // Pre-scan Drain constraints before compiling Quota { max_share } so constraint order
        // never causes CompiledModel to disagree with verify_independent (P0 #3).
        for c in &problem.constraints {
            if let ConstraintSpec::Drain { targets } = c {
                for t_name in targets {
                    let Some(&t_idx) = target_index.get(t_name) else {
                        return Err(CompileError::UnknownDrainTarget {
                            target: t_name.clone(),
                        });
                    };
                    drained[t_idx] = true;
                }
            }
        }

        let mut target_transient_base = vec![0.0; num_targets * num_resources];
        for (u_idx, &init_opt) in initial_assignment.iter().enumerate() {
            if let Some(t_idx) = init_opt {
                for r in 0..num_resources {
                    let dem = if let Some(ref utd) = unit_target_demand {
                        utd[(u_idx * num_targets + t_idx) * num_resources + r]
                    } else {
                        unit_demand[u_idx * num_resources + r]
                    };
                    target_transient_base[t_idx * num_resources + r] += dem;
                }
            }
        }

        let mut constraints = Vec::with_capacity(problem.constraints.len());
        let mut num_quotas = 0usize;
        let mut quota_unit_mask_cache: HashMap<String, Vec<bool>> = HashMap::new();
        let mut quota_target_mask_cache: HashMap<String, Vec<bool>> = HashMap::new();
        let mut depend_table_sizes: Vec<usize> = Vec::new();
        let mut distinct_group_table_sizes: Vec<(usize, usize)> = Vec::new();
        let mut colocate_table_sizes: Vec<usize> = Vec::new();
        let mut spread_target_table_sizes: Vec<usize> = Vec::new();
        let mut spread_target_sparse_caps: Vec<usize> = Vec::new();
        let mut spread_scope_table_sizes: Vec<(usize, usize)> = Vec::new();
        let mut scoped_cap_table_sizes: Vec<(usize, bool)> = Vec::new();
        for c in &problem.constraints {
            match c {
                ConstraintSpec::Capacity {
                    resource,
                    max_utilization,
                    max_absolute,
                    scope,
                    transient,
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
                    let r_idx = resource_index[resource];
                    let (
                        target_limits,
                        scoped_cap_idx,
                        target_scope_id,
                        unit_init_scope_id,
                        scope_caps,
                        scope_limits,
                        scope_transient_base,
                    ) = if let Some(s_key) = scope {
                        let mut scope_map: HashMap<String, usize> = HashMap::new();
                        let mut t_scope_id: Vec<Option<usize>> = vec![None; num_targets];
                        let mut s_caps: Vec<f64> = Vec::new();
                        for (t_idx, ts) in target_scopes.iter().enumerate() {
                            if let Some(s_val) = ts.get(s_key) {
                                let sid = *scope_map.entry(s_val.clone()).or_insert_with(|| {
                                    let id = s_caps.len();
                                    s_caps.push(0.0);
                                    id
                                });
                                t_scope_id[t_idx] = Some(sid);
                                s_caps[sid] += target_capacity[t_idx * num_resources + r_idx];
                            }
                        }
                        let num_scopes = s_caps.len();
                        let s_limits: Vec<f64> = s_caps
                            .iter()
                            .map(|&cap| {
                                let mut lim = f64::INFINITY;
                                if let Some(u) = max_util {
                                    lim = lim.min(cap * u);
                                }
                                if let Some(a) = max_absolute {
                                    lim = lim.min(*a);
                                }
                                lim
                            })
                            .collect();
                        let (u_init_scope, s_tr_base) = if *transient {
                            let mut u_init_s: Vec<Option<usize>> = vec![None; num_units];
                            let mut base = vec![0.0_f64; num_scopes];
                            for (u_idx, &init_opt) in initial_assignment.iter().enumerate() {
                                if let Some(init_t) = init_opt
                                    && let Some(sid) = t_scope_id[init_t]
                                {
                                    u_init_s[u_idx] = Some(sid);
                                    let dem = if let Some(ref utd) = unit_target_demand {
                                        utd[(u_idx * num_targets + init_t) * num_resources + r_idx]
                                    } else {
                                        unit_demand[u_idx * num_resources + r_idx]
                                    };
                                    base[sid] += dem;
                                }
                            }
                            (u_init_s, base)
                        } else {
                            (Vec::new(), Vec::new())
                        };
                        let sc_idx = scoped_cap_table_sizes.len();
                        scoped_cap_table_sizes.push((num_scopes, *transient));
                        (
                            Vec::new(),
                            Some(sc_idx),
                            t_scope_id,
                            u_init_scope,
                            s_caps,
                            s_limits,
                            s_tr_base,
                        )
                    } else {
                        let t_lims = (0..num_targets)
                            .map(|t| {
                                let cap = target_capacity[t * num_resources + r_idx];
                                let mut lim = f64::INFINITY;
                                if let Some(u) = max_util {
                                    lim = lim.min(cap * u);
                                }
                                if let Some(a) = max_absolute {
                                    lim = lim.min(*a);
                                }
                                lim
                            })
                            .collect();
                        (
                            t_lims,
                            None,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                        )
                    };
                    constraints.push(CompiledConstraint::Capacity {
                        resource_idx: r_idx,
                        resource_name: resource.clone(),
                        max_utilization: max_util,
                        max_absolute: *max_absolute,
                        scope_key: scope.clone(),
                        transient: *transient,
                        target_limits,
                        scoped_cap_idx,
                        target_scope_id,
                        unit_init_scope_id,
                        scope_caps,
                        scope_limits,
                        scope_transient_base,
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
                    min_scopes,
                } => {
                    if max_per_target.is_none()
                        && max_per_scope.is_none()
                        && min_scopes.is_none()
                    {
                        return Err(CompileError::InvalidConstraint {
                            kind: "spread",
                            detail: "specify max_per_target, max_per_scope, and/or min_scopes"
                                .to_string(),
                        });
                    }
                    if let Some(min_s) = min_scopes
                        && *min_s >= 1
                        && scope.is_none()
                        && on_target_label.is_none()
                    {
                        return Err(CompileError::InvalidConstraint {
                            kind: "spread",
                            detail: "min_scopes >= 1 requires `scope` or `on_target_label`"
                                .to_string(),
                        });
                    }
                    if group.is_none() && where_unit.is_empty() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "spread",
                            detail: "specify `group` and/or `where_unit`".to_string(),
                        });
                    }
                    let unit_bucket = build_unit_buckets(group, where_unit);
                    let mut bucket_map: HashMap<String, usize> = HashMap::new();
                    let mut bucket_units: Vec<Vec<usize>> = Vec::new();
                    let mut unit_bucket_id: Vec<Option<usize>> = vec![None; num_units];
                    for (u_idx, b_opt) in unit_bucket.iter().enumerate() {
                        if let Some(b_name) = b_opt {
                            let bid = *bucket_map.entry(b_name.clone()).or_insert_with(|| {
                                let id = bucket_units.len();
                                bucket_units.push(Vec::new());
                                id
                            });
                            bucket_units[bid].push(u_idx);
                            unit_bucket_id[u_idx] = Some(bid);
                        }
                    }

                    let (location_key, target_location) =
                        build_target_locations(scope, on_target_label);
                    let mut loc_map: HashMap<String, usize> = HashMap::new();
                    let mut target_location_id: Vec<Option<usize>> = vec![None; num_targets];
                    for (t_idx, l_opt) in target_location.iter().enumerate() {
                        if let Some(l_name) = l_opt {
                            let next_id = loc_map.len();
                            let lid = *loc_map.entry(l_name.clone()).or_insert(next_id);
                            target_location_id[t_idx] = Some(lid);
                        }
                    }

                    let num_buckets = bucket_units.len();
                    let num_locs = loc_map.len();
                    let mut target_dense_idx = None;
                    let mut target_sparse_idx = None;
                    if max_per_target.is_some() && num_buckets > 0 && num_targets > 0 {
                        if let Some(slots) = num_buckets.checked_mul(num_targets)
                            && slots <= MAX_SPREAD_TARGET_SLOTS
                        {
                            let idx = spread_target_table_sizes.len();
                            spread_target_table_sizes.push(slots);
                            target_dense_idx = Some(idx);
                        } else if num_buckets <= u32::MAX as usize
                            && num_targets <= u32::MAX as usize
                        {
                            let large_cap: usize = bucket_units
                                .iter()
                                .filter(|b| b.len() > SPREAD_TINY_BUCKET_LEN)
                                .map(Vec::len)
                                .sum();
                            if large_cap > 0 {
                                let idx = spread_target_sparse_caps.len();
                                spread_target_sparse_caps.push(large_cap);
                                target_sparse_idx = Some(idx);
                            }
                        }
                    }
                    let mut scope_dense_idx = None;
                    if (max_per_scope.is_some() || min_scopes.is_some())
                        && num_buckets > 0
                        && num_locs > 0
                        && let Some(slots) = num_buckets.checked_mul(num_locs)
                        && slots <= MAX_SPREAD_SCOPE_SLOTS
                    {
                        let idx = spread_scope_table_sizes.len();
                        spread_scope_table_sizes.push((num_buckets, num_locs));
                        scope_dense_idx = Some(idx);
                    }

                    let label = group.clone().unwrap_or_else(|| "where_unit".to_string());
                    constraints.push(CompiledConstraint::Spread {
                        label,
                        unit_bucket,
                        unit_bucket_id,
                        bucket_units,
                        max_per_target: *max_per_target,
                        location_key,
                        target_location,
                        target_location_id,
                        max_per_scope: *max_per_scope,
                        min_scopes: *min_scopes,
                        target_dense_idx,
                        target_sparse_idx,
                        scope_dense_idx,
                        num_locs,
                    });
                }
                ConstraintSpec::Colocate {
                    group,
                    where_unit,
                    scope,
                    on_target_label,
                    within_scope,
                    within_target_label,
                } => {
                    if group.is_none() && where_unit.is_empty() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "colocate",
                            detail: "specify `group` and/or `where_unit`".to_string(),
                        });
                    }
                    if within_scope.is_some() && within_target_label.is_some() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "colocate",
                            detail: "specify at most one of `within_scope` or `within_target_label`"
                                .to_string(),
                        });
                    }
                    let unit_bucket = build_unit_buckets(group, where_unit);
                    let mut bucket_map: HashMap<String, usize> = HashMap::new();
                    let mut bucket_units: Vec<Vec<usize>> = Vec::new();
                    let mut unit_bucket_id: Vec<Option<usize>> = vec![None; num_units];
                    for (u_idx, b_opt) in unit_bucket.iter().enumerate() {
                        if let Some(b_name) = b_opt {
                            let bid = *bucket_map.entry(b_name.clone()).or_insert_with(|| {
                                let id = bucket_units.len();
                                bucket_units.push(Vec::new());
                                id
                            });
                            bucket_units[bid].push(u_idx);
                            unit_bucket_id[u_idx] = Some(bid);
                        }
                    }
                    let (location_key, target_location) =
                        build_target_locations(scope, on_target_label);
                    let target_agreed_id: Vec<Option<usize>> = if location_key.is_some() {
                        let mut loc_map: HashMap<String, usize> = HashMap::new();
                        let mut ids: Vec<Option<usize>> = vec![None; num_targets];
                        for (t_idx, l_opt) in target_location.iter().enumerate() {
                            if let Some(l_name) = l_opt {
                                let next_id = loc_map.len();
                                let lid = *loc_map.entry(l_name.clone()).or_insert(next_id);
                                ids[t_idx] = Some(lid);
                            }
                        }
                        ids
                    } else {
                        (0..num_targets).map(Some).collect()
                    };

                    let (within_key, target_within) =
                        build_target_locations(within_scope, within_target_label);
                    let (target_within_id, num_within): (Vec<Option<usize>>, usize) =
                        if within_key.is_some() {
                            let mut w_map: HashMap<String, usize> = HashMap::new();
                            let mut ids: Vec<Option<usize>> = vec![None; num_targets];
                            for (t_idx, w_opt) in target_within.iter().enumerate() {
                                if let Some(w_name) = w_opt {
                                    let next_id = w_map.len();
                                    let wid = *w_map.entry(w_name.clone()).or_insert(next_id);
                                    ids[t_idx] = Some(wid);
                                }
                            }
                            let n_w = w_map.len();
                            (ids, n_w)
                        } else {
                            (vec![Some(0); num_targets], 1)
                        };

                    const MAX_COLOCATE_SLOTS: usize = 250_000;
                    let table_len = bucket_units.len().saturating_mul(num_within);
                    let colocate_idx = if table_len > 0 && table_len <= MAX_COLOCATE_SLOTS {
                        let idx = colocate_table_sizes.len();
                        colocate_table_sizes.push(table_len);
                        Some(idx)
                    } else {
                        None
                    };

                    let label = group.clone().unwrap_or_else(|| "where_unit".to_string());
                    constraints.push(CompiledConstraint::Colocate {
                        colocate_idx,
                        label,
                        unit_bucket,
                        unit_bucket_id,
                        bucket_units,
                        location_key,
                        target_location,
                        target_agreed_id,
                        within_key,
                        target_within,
                        target_within_id,
                        num_within,
                    });
                }
                ConstraintSpec::Depend {
                    group,
                    scope,
                    dependencies,
                } => {
                    let mut group_map: HashMap<String, usize> = HashMap::new();
                    let mut unit_group_id = vec![None; num_units];
                    for (u_idx, ug) in unit_groups.iter().enumerate() {
                        if let Some(gv) = ug.get(group) {
                            let next_id = group_map.len();
                            let gid = *group_map.entry(gv.clone()).or_insert(next_id);
                            unit_group_id[u_idx] = Some(gid);
                        }
                    }
                    for (dep_a, dep_b) in dependencies {
                        let next_a = group_map.len();
                        group_map.entry(dep_a.clone()).or_insert(next_a);
                        let next_b = group_map.len();
                        group_map.entry(dep_b.clone()).or_insert(next_b);
                    }
                    let num_groups = group_map.len();
                    let mut scope_map: HashMap<String, usize> = HashMap::new();
                    let mut target_scope_id = vec![None; num_targets];
                    for (t_idx, ts) in target_scopes.iter().enumerate() {
                        if let Some(sv) = ts.get(scope) {
                            let next_id = scope_map.len();
                            let sid = *scope_map.entry(sv.clone()).or_insert(next_id);
                            target_scope_id[t_idx] = Some(sid);
                        }
                    }
                    let num_scopes = scope_map.len();
                    let mut deps_of = vec![Vec::new(); num_groups];
                    let mut rev_deps_of = vec![Vec::new(); num_groups];
                    let mut is_dep_holder = vec![false; num_groups];
                    for (dep_a, dep_b) in dependencies {
                        let ga = group_map[dep_a];
                        let gb = group_map[dep_b];
                        is_dep_holder[ga] = true;
                        if ga != gb {
                            if !deps_of[ga].contains(&gb) {
                                deps_of[ga].push(gb);
                            }
                            if !rev_deps_of[gb].contains(&ga) {
                                rev_deps_of[gb].push(ga);
                            }
                        }
                    }
                    let depend_idx = depend_table_sizes.len();
                    depend_table_sizes.push(num_groups * num_scopes);
                    constraints.push(CompiledConstraint::Depend {
                        depend_idx,
                        group_key: group.clone(),
                        scope_key: scope.clone(),
                        unit_group_id,
                        target_scope_id,
                        num_scopes,
                        deps_of,
                        rev_deps_of,
                        is_dep_holder,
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
                    max_moved_resource,
                } => {
                    if max_total_moves.is_none()
                        && max_moves_per_target.is_none()
                        && max_moved_resource.is_none()
                    {
                        return Err(CompileError::InvalidConstraint {
                            kind: "max_churn",
                            detail: "specify max_total_moves, max_moves_per_target, and/or max_moved_resource"
                                .to_string(),
                        });
                    }
                    let compiled_res = if let Some(lim) = max_moved_resource {
                        if !lim.max_absolute.is_finite() || lim.max_absolute < 0.0 {
                            return Err(CompileError::InvalidConstraint {
                                kind: "max_churn",
                                detail: format!(
                                    "max_moved_resource.max_absolute must be finite and >= 0, got {}",
                                    lim.max_absolute
                                ),
                            });
                        }
                        Some((
                            resource_index[&lim.resource],
                            lim.resource.clone(),
                            lim.max_absolute,
                        ))
                    } else {
                        None
                    };
                    constraints.push(CompiledConstraint::MaxChurn {
                        max_total_moves: *max_total_moves,
                        max_moves_per_target: *max_moves_per_target,
                        max_moved_resource: compiled_res,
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
                    if max_absolute.is_none() && max_share.is_none() {
                        return Err(CompileError::InvalidConstraint {
                            kind: "quota",
                            detail: "specify max_absolute and/or max_share".to_string(),
                        });
                    }
                    if let Some(a) = max_absolute
                        && (!a.is_finite() || *a < 0.0)
                    {
                        return Err(CompileError::InvalidConstraint {
                            kind: "quota",
                            detail: format!("max_absolute must be >= 0, got {a}"),
                        });
                    }
                    if let Some(s) = max_share
                        && (!s.is_finite() || *s < 0.0 || *s > 1.0)
                    {
                        return Err(CompileError::InvalidConstraint {
                            kind: "quota",
                            detail: format!("max_share must be in 0.0..=1.0, got {s}"),
                        });
                    }
                    let unit_mask_key = format!("{where_unit:?}");
                    let unit_mask: Vec<bool> =
                        if let Some(cached) = quota_unit_mask_cache.get(&unit_mask_key) {
                            cached.clone()
                        } else {
                            let mask: Vec<bool> = unit_names
                                .iter()
                                .zip(unit_specs.iter())
                                .map(|(u_name, u_spec)| {
                                    where_unit.iter().all(|e| e.matches(u_name, u_spec))
                                })
                                .collect();
                            quota_unit_mask_cache.insert(unit_mask_key, mask.clone());
                            mask
                        };
                    let target_mask_key = format!("{where_target:?}");
                    let target_mask: Vec<bool> =
                        if let Some(cached) = quota_target_mask_cache.get(&target_mask_key) {
                            cached.clone()
                        } else {
                            let mask: Vec<bool> = target_specs
                                .iter()
                                .map(|t_spec| {
                                    where_target.iter().all(|e| e.matches(&t_spec.labels))
                                })
                                .collect();
                            quota_target_mask_cache.insert(target_mask_key, mask.clone());
                            mask
                        };
                    let r_idx = if resource == "units" {
                        None
                    } else {
                        Some(resource_index[resource])
                    };
                    let mut limit = f64::INFINITY;
                    if let Some(a) = max_absolute {
                        limit = limit.min(*a);
                    }
                    if let Some(s) = max_share {
                        let pool_total: f64 = match r_idx {
                            Some(ri) => (0..num_targets)
                                .filter(|&t| target_mask[t] && !drained[t])
                                .map(|t| target_capacity[t * num_resources + ri])
                                .sum(),
                            None => target_mask
                                .iter()
                                .enumerate()
                                .filter(|&(t, &m)| m && !drained[t])
                                .count() as f64,
                        };
                        limit = limit.min(pool_total * s);
                    }
                    let quota_idx = num_quotas;
                    num_quotas += 1;
                    constraints.push(CompiledConstraint::Quota {
                        quota_idx,
                        label: format!("quota({resource})"),
                        unit_mask,
                        target_mask,
                        resource_idx: r_idx,
                        limit,
                        soft: *soft,
                    });
                }
                ConstraintSpec::MaxDistinctGroups {
                    group,
                    where_unit,
                    scope,
                    on_target_label,
                    max_distinct,
                } => {
                    if *max_distinct == 0 {
                        return Err(CompileError::InvalidConstraint {
                            kind: "max_distinct_groups",
                            detail: "max_distinct must be >= 1".to_string(),
                        });
                    }
                    let mut group_to_id: HashMap<String, usize> = HashMap::new();
                    let mut unit_group_id: Vec<Option<usize>> = Vec::with_capacity(num_units);
                    for (u_name, u_spec) in unit_names.iter().zip(unit_specs.iter()) {
                        if !where_unit.iter().all(|e| e.matches(u_name, u_spec)) {
                            unit_group_id.push(None);
                            continue;
                        }
                        let g_val = u_spec
                            .groups
                            .get(group)
                            .cloned()
                            .or_else(|| u_spec.labels.get(group).map(ToString::to_string));
                        match g_val {
                            Some(val) => {
                                let next_id = group_to_id.len();
                                let id = *group_to_id.entry(val).or_insert(next_id);
                                unit_group_id.push(Some(id));
                            }
                            None => unit_group_id.push(None),
                        }
                    }
                    let num_groups = group_to_id.len();

                    let (loc_name, target_loc_id, num_locs) = if on_target_label.is_some()
                        || scope.is_some()
                    {
                        let (loc_key, locs) = build_target_locations(scope, on_target_label);
                        let mut loc_to_id: HashMap<String, usize> = HashMap::new();
                        let mut ids: Vec<Option<usize>> = Vec::with_capacity(num_targets);
                        for loc_opt in locs {
                            match loc_opt {
                                Some(val) => {
                                    let next_id = loc_to_id.len();
                                    let id = *loc_to_id.entry(val).or_insert(next_id);
                                    ids.push(Some(id));
                                }
                                None => ids.push(None),
                            }
                        }
                        let n_locs = loc_to_id.len();
                        (
                            loc_key.unwrap_or_else(|| "scope".to_string()),
                            ids,
                            n_locs,
                        )
                    } else {
                        // Per-target distinct-group cap: each target is its own location.
                        (
                            "target".to_string(),
                            (0..num_targets).map(Some).collect(),
                            num_targets,
                        )
                    };

                    let distinct_idx = distinct_group_table_sizes.len();
                    distinct_group_table_sizes.push((num_locs, num_groups));
                    constraints.push(CompiledConstraint::MaxDistinctGroups {
                        distinct_idx,
                        group_key: group.clone(),
                        loc_name,
                        unit_group_id,
                        target_loc_id,
                        num_groups,
                        num_locs,
                        max_distinct: *max_distinct,
                    });
                }
            }
        }

        // Deduplicate static eligibility signatures (eliminates N x M String/Vec explosion).
        // Lazily build an inverted index for exact String/Bool `LabelOp::Eq` predicates so
        // per-unit unique predicates (e.g. flow-specific candidate pools) resolve in O(pool)
        // instead of O(U * T), while preserving ascending `t_idx` order and exact `LabelExpr::matches`
        // semantics for numeric/list values.
        let mut sig_to_group: HashMap<Vec<CanonicalLabelExpr>, usize> = HashMap::new();
        let mut elig_groups: Vec<Vec<usize>> = Vec::new();
        let mut elig_group_requires: Vec<Vec<LabelExpr>> = Vec::new();
        let mut unit_elig_group = Vec::with_capacity(num_units);
        let mut empty_group_idx: Option<usize> = None;
        let mut str_eq_index: Option<HashMap<(&str, &str), Vec<usize>>> = None;
        let mut bool_eq_index: Option<HashMap<(&str, bool), Vec<usize>>> = None;

        for reqs in &effective_requires {
            if reqs.is_empty() {
                let g_idx = *empty_group_idx.get_or_insert_with(|| {
                    let idx = elig_groups.len();
                    let elig: Vec<usize> = (0..num_targets).filter(|&t| !drained[t]).collect();
                    elig_groups.push(elig);
                    elig_group_requires.push(Vec::new());
                    idx
                });
                unit_elig_group.push(g_idx);
                continue;
            }
            let mut sig: Vec<CanonicalLabelExpr> =
                reqs.iter().map(CanonicalLabelExpr::from_expr).collect();
            sig.sort();
            sig.dedup();
            let g_idx = if let Some(&existing) = sig_to_group.get(&sig) {
                existing
            } else {
                let idx = elig_groups.len();
                for expr in reqs {
                    if expr.op != LabelOp::Eq {
                        continue;
                    }
                    match expr.value.as_ref() {
                        Some(LabelValue::String(_)) if str_eq_index.is_none() => {
                            let mut m: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
                            for (t_idx, t_spec) in target_specs.iter().enumerate() {
                                if drained[t_idx] {
                                    continue;
                                }
                                for (k, v) in &t_spec.labels {
                                    if let LabelValue::String(vs) = v {
                                        m.entry((k.as_str(), vs.as_str())).or_default().push(t_idx);
                                    }
                                }
                            }
                            str_eq_index = Some(m);
                        }
                        Some(LabelValue::Bool(_)) if bool_eq_index.is_none() => {
                            let mut m: HashMap<(&str, bool), Vec<usize>> = HashMap::new();
                            for (t_idx, t_spec) in target_specs.iter().enumerate() {
                                if drained[t_idx] {
                                    continue;
                                }
                                for (k, v) in &t_spec.labels {
                                    if let LabelValue::Bool(vb) = v {
                                        m.entry((k.as_str(), *vb)).or_default().push(t_idx);
                                    }
                                }
                            }
                            bool_eq_index = Some(m);
                        }
                        _ => {}
                    }
                }
                let mut shortest_posting: Option<&[usize]> = None;
                let mut empty_hit = false;
                for expr in reqs {
                    if expr.op != LabelOp::Eq {
                        continue;
                    }
                    match expr.value.as_ref() {
                        Some(LabelValue::String(s)) => {
                            let idx_map = str_eq_index.as_ref().unwrap();
                            match idx_map.get(&(expr.label.as_str(), s.as_str())) {
                                Some(list) => {
                                    if shortest_posting.is_none_or(|cur| list.len() < cur.len()) {
                                        shortest_posting = Some(list.as_slice());
                                    }
                                }
                                None => {
                                    empty_hit = true;
                                    break;
                                }
                            }
                        }
                        Some(LabelValue::Bool(b)) => {
                            let idx_map = bool_eq_index.as_ref().unwrap();
                            match idx_map.get(&(expr.label.as_str(), *b)) {
                                Some(list) => {
                                    if shortest_posting.is_none_or(|cur| list.len() < cur.len()) {
                                        shortest_posting = Some(list.as_slice());
                                    }
                                }
                                None => {
                                    empty_hit = true;
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                let mut elig = Vec::new();
                if !empty_hit {
                    if let Some(posting) = shortest_posting {
                        for &t_idx in posting {
                            if reqs.iter().all(|expr| expr.matches(&target_specs[t_idx].labels)) {
                                elig.push(t_idx);
                            }
                        }
                    } else {
                        for (t_idx, t_spec) in target_specs.iter().enumerate() {
                            if drained[t_idx] {
                                continue;
                            }
                            if reqs.iter().all(|expr| expr.matches(&t_spec.labels)) {
                                elig.push(t_idx);
                            }
                        }
                    }
                }
                elig_groups.push(elig);
                elig_group_requires.push(reqs.clone());
                sig_to_group.insert(sig, idx);
                idx
            };
            unit_elig_group.push(g_idx);
        }

        // Collect dense priority tiers (including optional damping tier).
        let mut tier_set: BTreeSet<u32> = problem.goals.iter().map(|g| g.priority).collect();
        let mut damping_min_improvement = 0.0;
        let mut damping_goal_spec: Option<(u32, f64)> = None;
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
                let p = damping
                    .penalty_priority
                    .unwrap_or_else(|| tier_set.iter().next_back().copied().unwrap_or(0));
                tier_set.insert(p);
                damping_goal_spec = Some((p, damping.move_penalty));
            }
        }
        let tier_priorities: Vec<u32> = tier_set.into_iter().collect();
        let priority_to_tier: HashMap<u32, usize> = tier_priorities
            .iter()
            .enumerate()
            .map(|(idx, &p)| (p, idx))
            .collect();

        // Compile goals using O(N + M) factored representations.
        let mut has_non_separable_goals = false;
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
                            detail: format!(
                                "reserve_specialized penalty must be >= 0, got {penalty}"
                            ),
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
                    let unit_exempt: Vec<bool> = effective_requires
                        .iter()
                        .map(|reqs| reqs.iter().any(|expr| expr.requires_capability(label, value)))
                        .collect();
                    CompiledGoalKind::ReserveSpecialized {
                        label: label.clone(),
                        value: value.clone(),
                        unit_exempt,
                        target_has_cap,
                        penalty: *penalty,
                    }
                }
                GoalKind::ConsistentHash { key_field } => {
                    let mut key_to_id: HashMap<String, usize> = HashMap::new();
                    let mut unique_keys: Vec<String> = Vec::new();
                    let mut unit_key_id = Vec::with_capacity(num_units);
                    for u_name in &unit_names {
                        let u_spec = &problem.units[u_name];
                        let key = resolve_hash_key(key_field, u_name, u_spec);
                        let id = if let Some(&existing) = key_to_id.get(&key) {
                            existing
                        } else {
                            let new_id = unique_keys.len();
                            unique_keys.push(key.clone());
                            key_to_id.insert(key, new_id);
                            new_id
                        };
                        unit_key_id.push(id);
                    }
                    // Precompute exact integer ranks when unique keys are small; otherwise compute
                    // normalized HRW score on-the-fly in O(1) with zero matrix memory.
                    let key_ranks = if unique_keys.len() * num_targets <= 2_000_000 {
                        let mut ranks = Vec::with_capacity(unique_keys.len());
                        for key in &unique_keys {
                            let mut ranked: Vec<(u64, usize)> = target_names
                                .iter()
                                .enumerate()
                                .map(|(t_idx, t_name)| (hrw_hash(key, t_name), t_idx))
                                .collect();
                            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                            let mut row = vec![0u32; num_targets];
                            for (rank, &(_, t_idx)) in ranked.iter().enumerate() {
                                row[t_idx] = rank as u32;
                            }
                            ranks.push(row);
                        }
                        Some(ranks)
                    } else {
                        None
                    };
                    CompiledGoalKind::ConsistentHash {
                        unit_key_id,
                        key_ranks,
                        unique_keys,
                    }
                }
                GoalKind::Affinity => CompiledGoalKind::Affinity,
                GoalKind::Balance { resource, formula } => {
                    if !matches!(formula, BalanceFormula::Squares | BalanceFormula::Concentrate) {
                        has_non_separable_goals = true;
                    }
                    CompiledGoalKind::Balance {
                        resource_idx: resource_index[resource],
                        formula: *formula,
                    }
                }
                GoalKind::SoftCapacity { resource } => CompiledGoalKind::SoftCapacity {
                    resource_idx: resource_index[resource],
                },
                GoalKind::QuotaOverage => CompiledGoalKind::QuotaOverage,
                GoalKind::PeakQuotaUtilization => {
                    has_non_separable_goals = true;
                    CompiledGoalKind::PeakQuotaUtilization
                }
                GoalKind::ResourceRatio {
                    resource_a,
                    resource_b,
                    target_ratio,
                } => {
                    if !target_ratio.is_finite() || *target_ratio < 0.0 {
                        return Err(CompileError::InvalidGoal {
                            detail: format!(
                                "resource_ratio target_ratio must be finite and >= 0, got {target_ratio}"
                            ),
                        });
                    }
                    CompiledGoalKind::ResourceRatio {
                        resource_a: resource_index[resource_a],
                        resource_b: resource_index[resource_b],
                        target_ratio: *target_ratio,
                    }
                }
                GoalKind::Pack => CompiledGoalKind::Pack,
                GoalKind::FixedCost => CompiledGoalKind::FixedCost,
                GoalKind::MinimizeMovement => CompiledGoalKind::MinimizeMovement,
                GoalKind::MovedResource { resource } => CompiledGoalKind::MovedResource {
                    resource_idx: resource_index[resource],
                },
            };
            goals.push(CompiledGoal {
                priority: g.priority,
                tier_idx: priority_to_tier[&g.priority],
                weight: g.weight,
                kind,
            });
        }

        if let Some((priority, base_penalty)) = damping_goal_spec {
            goals.push(CompiledGoal {
                priority,
                tier_idx: priority_to_tier[&priority],
                weight: 1.0,
                kind: CompiledGoalKind::DampingMoveCost { base_penalty },
            });
        }

        let has_peak_quota_goal = goals
            .iter()
            .any(|g| matches!(g.kind, CompiledGoalKind::PeakQuotaUtilization) && g.weight > 0.0);
        let has_pack_goal = goals
            .iter()
            .any(|g| matches!(g.kind, CompiledGoalKind::Pack));
        let has_fixed_cost_goal = goals
            .iter()
            .any(|g| matches!(g.kind, CompiledGoalKind::FixedCost));
        let all_goals_non_negative = goals.iter().all(|g| match g.kind {
            CompiledGoalKind::Affinity => false,
            CompiledGoalKind::Balance {
                formula: BalanceFormula::Concentrate,
                ..
            } => false,
            CompiledGoalKind::FixedCost => target_fixed_cost.iter().all(|&c| c >= 0.0),
            _ => true,
        });
        let has_drained_targets = drained.iter().any(|&d| d);

        let mode = problem.mode;
        // Build inverted indices for O(min(|Q_u|, |Q_t|)) quota lookup and O(1) non-quota scans.
        let mut quotas_by_target: Vec<Vec<usize>> = if num_quotas > 0 {
            vec![Vec::new(); num_targets]
        } else {
            Vec::new()
        };
        let mut quota_inv_limit: Vec<f64> = vec![0.0; num_quotas];
        let mut non_quota_constraints: Vec<usize> = Vec::new();
        let mut churn_constraints: Vec<usize> = Vec::new();
        let mut hard_quota_constraints: Vec<usize> = Vec::new();
        let mut scoped_cap_constraints: Vec<usize> = Vec::new();
        let mut total_unit_quota_entries: usize = 0;
        let mut has_hard_quotas = false;
        let mut has_scoped_capacity = false;

        for (ci, c) in constraints.iter().enumerate() {
            match c {
                CompiledConstraint::Quota {
                    quota_idx,
                    unit_mask,
                    target_mask,
                    limit,
                    soft,
                    ..
                } => {
                    if limit.is_finite() && *limit > 0.0 {
                        let inv = 1.0 / *limit;
                        if inv.is_finite() && inv > 0.0 {
                            quota_inv_limit[*quota_idx] = inv;
                        }
                    }
                    if !*soft {
                        has_hard_quotas = true;
                        hard_quota_constraints.push(ci);
                    }
                    for (t, &hit) in target_mask.iter().enumerate() {
                        if hit {
                            quotas_by_target[t].push(ci);
                        }
                    }
                    total_unit_quota_entries += unit_mask.iter().filter(|&&b| b).count();
                }
                CompiledConstraint::Capacity { scope_key, .. } => {
                    if scope_key.is_some() {
                        has_scoped_capacity = true;
                        scoped_cap_constraints.push(ci);
                    }
                    non_quota_constraints.push(ci);
                }
                CompiledConstraint::MaxChurn { .. } => {
                    non_quota_constraints.push(ci);
                    churn_constraints.push(ci);
                }
                _ => {
                    non_quota_constraints.push(ci);
                }
            }
        }

        const MAX_UNIT_QUOTA_INDEX_ENTRIES: usize = 8_000_000;
        let has_quotas_by_unit =
            num_quotas > 0 && total_unit_quota_entries <= MAX_UNIT_QUOTA_INDEX_ENTRIES;
        let mut quotas_by_unit: Vec<Vec<usize>> = if has_quotas_by_unit {
            vec![Vec::new(); num_units]
        } else {
            Vec::new()
        };
        if has_quotas_by_unit {
            for (ci, c) in constraints.iter().enumerate() {
                if let CompiledConstraint::Quota { unit_mask, .. } = c {
                    for (u, &hit) in unit_mask.iter().enumerate() {
                        if hit {
                            quotas_by_unit[u].push(ci);
                        }
                    }
                }
            }
        }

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
            target_soft_capacity,
            target_cap_inv_sq,
            target_transient_base,
            target_fixed_cost,
            unit_demand,
            unit_target_demand,
            unit_sort_demand,
            unit_peak_demand,
            initial_assignment,
            pinned,
            cooldown,
            stickiness,
            splittable,
            has_splittable_units,
            unit_split,
            unit_priority,
            drained,
            has_drained_targets,
            target_labels,
            target_scopes,
            unit_groups,
            unit_affinity_sparse,
            scope_pref_key_count,
            scope_pref_key_index,
            scope_pref_val_index,
            target_scope_pref_val,
            scope_pref_targets,
            unit_scope_prefs,
            elig_groups,
            unit_elig_group,
            elig_group_requires,
            constraints,
            num_quotas,
            quota_inv_limit,
            has_hard_quotas,
            has_scoped_capacity,
            scoped_cap_table_sizes,
            scoped_cap_constraints,
            hard_quota_constraints,
            quotas_by_target,
            quotas_by_unit,
            has_quotas_by_unit,
            non_quota_constraints,
            churn_constraints,
            depend_table_sizes,
            distinct_group_table_sizes,
            colocate_table_sizes,
            has_spread_occupancy_tables: !spread_target_table_sizes.is_empty()
                || !spread_target_sparse_caps.is_empty()
                || !spread_scope_table_sizes.is_empty(),
            spread_target_table_sizes,
            spread_target_sparse_caps,
            spread_scope_table_sizes,
            has_non_separable_goals,
            has_peak_quota_goal,
            has_pack_goal,
            has_fixed_cost_goal,
            all_goals_non_negative,
            tier_priorities,
            goals,
            damping_min_improvement,
        })
    }

    /// Visits every `Quota` constraint containing both unit `u` and target `t` in
    /// `O(min(|Q_u|, |Q_t|))` time (or `O(|Q_t|)` if the unit index exceeded the 8M cap).
    /// Passes `(quota_idx, resource_idx, limit, soft)`.
    #[inline]
    pub fn for_each_matching_quota(
        &self,
        u: usize,
        t: usize,
        mut f: impl FnMut(usize, Option<usize>, f64, bool),
    ) {
        if self.num_quotas == 0 {
            return;
        }
        if self.has_quotas_by_unit && self.quotas_by_unit[u].len() <= self.quotas_by_target[t].len()
        {
            for &ci in &self.quotas_by_unit[u] {
                if let CompiledConstraint::Quota {
                    quota_idx,
                    target_mask,
                    resource_idx,
                    limit,
                    soft,
                    ..
                } = &self.constraints[ci]
                    && target_mask[t]
                {
                    f(*quota_idx, *resource_idx, *limit, *soft);
                }
            }
        } else {
            for &ci in &self.quotas_by_target[t] {
                if let CompiledConstraint::Quota {
                    quota_idx,
                    unit_mask,
                    resource_idx,
                    limit,
                    soft,
                    ..
                } = &self.constraints[ci]
                    && unit_mask[u]
                {
                    f(*quota_idx, *resource_idx, *limit, *soft);
                }
            }
        }
    }

    /// Short-circuiting variant of [`Self::for_each_matching_quota`]: stops and returns `false`
    /// as soon as `f` returns `false`.
    #[inline]
    pub fn for_each_matching_quota_while(
        &self,
        u: usize,
        t: usize,
        mut f: impl FnMut(usize, Option<usize>, f64, bool) -> bool,
    ) -> bool {
        if self.num_quotas == 0 {
            return true;
        }
        if self.has_quotas_by_unit && self.quotas_by_unit[u].len() <= self.quotas_by_target[t].len()
        {
            for &ci in &self.quotas_by_unit[u] {
                if let CompiledConstraint::Quota {
                    quota_idx,
                    target_mask,
                    resource_idx,
                    limit,
                    soft,
                    ..
                } = &self.constraints[ci]
                    && target_mask[t]
                    && !f(*quota_idx, *resource_idx, *limit, *soft)
                {
                    return false;
                }
            }
        } else {
            for &ci in &self.quotas_by_target[t] {
                if let CompiledConstraint::Quota {
                    quota_idx,
                    unit_mask,
                    resource_idx,
                    limit,
                    soft,
                    ..
                } = &self.constraints[ci]
                    && unit_mask[u]
                    && !f(*quota_idx, *resource_idx, *limit, *soft)
                {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    pub fn num_targets(&self) -> usize {
        self.target_names.len()
    }

    #[inline]
    pub fn num_units(&self) -> usize {
        self.unit_names.len()
    }

    #[inline]
    pub fn num_resources(&self) -> usize {
        self.resource_names.len()
    }

    #[inline]
    pub fn num_tiers(&self) -> usize {
        self.tier_priorities.len()
    }

    #[inline]
    pub fn capacity(&self, t: usize, r: usize) -> f64 {
        self.target_capacity[t * self.num_resources() + r]
    }

    #[inline]
    pub fn cap_inv_sq(&self, t: usize, r: usize) -> f64 {
        self.target_cap_inv_sq[t * self.num_resources() + r]
    }

    #[inline]
    pub fn demand(&self, u: usize, r: usize) -> f64 {
        self.unit_demand[u * self.num_resources() + r]
    }

    #[inline]
    pub fn demand_on(&self, u: usize, t: usize, r: usize) -> f64 {
        let nr = self.num_resources();
        if let Some(ref utd) = self.unit_target_demand {
            utd[(u * self.num_targets() + t) * nr + r]
        } else {
            self.unit_demand[u * nr + r]
        }
    }

    /// Precomputed representative total demand for $O(1)$ unit ordering in Greedy/LNS.
    #[inline]
    pub fn sort_demand(&self, u: usize) -> f64 {
        self.unit_sort_demand[u]
    }

    /// Precomputed peak single-resource demand for $O(1)$ unit ordering in LNS.
    #[inline]
    pub fn peak_demand(&self, u: usize) -> f64 {
        self.unit_peak_demand[u]
    }

    #[inline]
    pub fn eligible_targets_for(&self, u: usize) -> &[usize] {
        &self.elig_groups[self.unit_elig_group[u]]
    }

    #[inline]
    pub fn affinity_for(&self, u: usize, t: usize) -> f64 {
        let sparse = &self.unit_affinity_sparse[u];
        let mut total = if sparse.is_empty() {
            0.0
        } else {
            match sparse.binary_search_by_key(&t, |&(tid, _)| tid) {
                Ok(idx) => sparse[idx].1,
                Err(_) => 0.0,
            }
        };
        if self.scope_pref_key_count > 0 {
            let sprefs = &self.unit_scope_prefs[u];
            if !sprefs.is_empty() {
                let base = t * self.scope_pref_key_count;
                for &(kid, vid, score) in sprefs {
                    if self.target_scope_pref_val[base + kid as usize] == vid {
                        total += score;
                    }
                }
            }
        }
        total
    }

    /// Visits explicit target preferences (`unit_affinity_sparse[u]`) and up to `cap_per_scope`
    /// strided targets from `scope_pref_targets[kid][vid]` for positive-score `unit_scope_prefs[u]`.
    /// Stops early and returns `false` if `f(t)` returns `false`; returns `true` if all candidates
    /// were visited.
    #[inline]
    pub fn for_each_preferred_target(
        &self,
        u: usize,
        cap_per_scope: usize,
        offset: usize,
        stride: usize,
        mut f: impl FnMut(usize) -> bool,
    ) -> bool {
        for &(aff_t, _) in &self.unit_affinity_sparse[u] {
            if !f(aff_t) {
                return false;
            }
        }
        if self.scope_pref_key_count > 0 && cap_per_scope > 0 {
            let step = stride.max(1);
            for &(kid, vid, score) in &self.unit_scope_prefs[u] {
                if score <= 0.0 {
                    continue;
                }
                let targets = &self.scope_pref_targets[kid as usize][vid as usize];
                let len = targets.len();
                if len == 0 {
                    continue;
                }
                let k_lim = len.min(cap_per_scope);
                let start = offset % len;
                let eff_step = if k_lim == len { 1 } else { step };
                for k in 0..k_lim {
                    let t = targets[(start + k.wrapping_mul(eff_step)) % len];
                    if !f(t) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Lazily computes static rejection reasons (`Drain` / `Require`) for `(u, t)`.
    pub fn static_rejection_reasons(&self, u: usize, t: usize) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.drained[t] {
            reasons.push("target is draining".to_string());
        }
        let t_spec = &self.problem.targets[&self.target_names[t]];
        for expr in &self.elig_group_requires[self.unit_elig_group[u]] {
            if !expr.matches(&t_spec.labels) {
                reasons.push(format!("require failed: {expr}"));
            }
        }
        reasons
    }

    #[inline]
    pub fn is_statically_eligible(&self, u: usize, t: usize) -> bool {
        self.eligible_targets_for(u).binary_search(&t).is_ok()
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
                    if self.pinned[u] && self.initial_assignment[u].is_some() {
                        return false;
                    }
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
        let mut state = AssignmentState::new(self);
        let mut to_place = vec![false; self.num_units()];
        for u in self.units_to_place() {
            to_place[u] = true;
        }
        for (u, &in_place) in to_place.iter().enumerate() {
            if !in_place
                && let Some(t) = self.initial_assignment[u]
            {
                state.place(self, u, t);
            }
        }
        state
    }

    /// Converts a dense tier-score slice back into a [`TieredScore`] map.
    pub fn dense_to_tiered(&self, dense: &[f64]) -> TieredScore {
        let mut score = TieredScore::default();
        for (&p, &v) in self.tier_priorities.iter().zip(dense.iter()) {
            score.tiers.insert(p, v);
        }
        score
    }
}

/// Compact O(1) incremental slot tracking active agreed-on `B` locations for a single
/// `(bucket, within_partition)` pair of a `Colocate` constraint.
/// Zero heap allocations in every feasible state (`Empty` or `Single`).
#[derive(Clone, Debug, Default)]
pub enum ColocateSlot {
    #[default]
    Empty,
    Single {
        loc: u32,
        count: u32,
    },
    /// Only allocated when an infeasible initial state places >= 2 distinct `B` values in one slot.
    Multi(Box<Vec<(u32, u32)>>),
}

impl ColocateSlot {
    #[inline]
    pub fn allows(&self, cand_loc: usize) -> bool {
        match self {
            Self::Empty => true,
            Self::Single { loc, .. } => (*loc as usize) == cand_loc,
            Self::Multi(_) => false,
        }
    }

    #[inline]
    pub fn add(&mut self, loc: usize) {
        let loc_u32 = loc as u32;
        match self {
            Self::Empty => {
                *self = Self::Single {
                    loc: loc_u32,
                    count: 1,
                };
            }
            Self::Single { loc: l, count } if *l == loc_u32 => {
                *count += 1;
            }
            Self::Single { loc: l, count } => {
                let prev = (*l, *count);
                *self = Self::Multi(Box::new(vec![prev, (loc_u32, 1)]));
            }
            Self::Multi(v) => {
                if let Some(entry) = v.iter_mut().find(|e| e.0 == loc_u32) {
                    entry.1 += 1;
                } else {
                    v.push((loc_u32, 1));
                }
            }
        }
    }

    #[inline]
    pub fn remove(&mut self, loc: usize) {
        let loc_u32 = loc as u32;
        match self {
            Self::Empty => {}
            Self::Single { loc: l, count } if *l == loc_u32 => {
                if *count <= 1 {
                    *self = Self::Empty;
                } else {
                    *count -= 1;
                }
            }
            Self::Single { .. } => {}
            Self::Multi(v) => {
                if let Some(pos) = v.iter().position(|e| e.0 == loc_u32) {
                    if v[pos].1 <= 1 {
                        v.swap_remove(pos);
                    } else {
                        v[pos].1 -= 1;
                    }
                }
                if v.is_empty() {
                    *self = Self::Empty;
                } else if v.len() == 1 {
                    let (only_loc, only_cnt) = v[0];
                    *self = Self::Single {
                        loc: only_loc,
                        count: only_cnt,
                    };
                }
            }
        }
    }

    /// Number of minority-location occupancies (`total - max_count`), giving a smooth, strictly
    /// decreasing gradient for LocalSearch Phase A feasibility repair even when multiple `B`
    /// values have >= 2 units.
    #[inline]
    pub fn minority_units(&self) -> usize {
        match self {
            Self::Empty | Self::Single { .. } => 0,
            Self::Multi(v) => {
                let mut total = 0usize;
                let mut max_c = 0usize;
                for &(_, c) in v.iter() {
                    let cu = c as usize;
                    total += cu;
                    max_c = max_c.max(cu);
                }
                total.saturating_sub(max_c)
            }
        }
    }
}

/// Mutable assignment state tracking flat per-target resource usage, quota usage, churn counts,
/// and incremental separable tier scores for $O(D)$ zero-allocation evaluation.
#[derive(Clone, Debug)]
pub struct AssignmentState {
    pub unit_to_target: Vec<Option<usize>>,
    /// Sparse weighted assignments for split units (`unit_idx -> [(target_idx, fraction)]`).
    pub unit_splits: BTreeMap<usize, Vec<(usize, f64)>>,
    /// Flat `[t * num_resources + r]` resource usage slab.
    pub target_used: Vec<f64>,
    /// Flat `[t * num_resources + r]` incoming demand from units moved onto `t` (`init != t`).
    pub target_transient_incoming: Vec<f64>,
    pub target_unit_count: Vec<usize>,
    pub quota_used: Vec<f64>,
    /// Per `Depend` constraint: flat `[group_id * num_scopes + scope_id]` active unit counts.
    pub depend_counts: Vec<Vec<u32>>,
    /// Running O(1) count of placed dependent-holder occupancies on targets missing `Depend.scope`.
    pub depend_missing_scope: usize,
    /// Per scoped `Capacity` constraint: `[scope_id]` steady-state resource usage.
    pub scoped_cap_used: Vec<Vec<f64>>,
    /// Per scoped transient `Capacity` constraint: `[scope_id]` incoming demand from outside scope.
    pub scoped_cap_transient_incoming: Vec<Vec<f64>>,
    /// Per `MaxDistinctGroups` constraint: flat `[loc_id * num_groups + group_id]` occupancy counts.
    pub distinct_group_counts: Vec<Vec<u32>>,
    /// Per `MaxDistinctGroups` constraint: `[loc_id]` count of distinct active groups.
    pub distinct_groups_in_scope: Vec<Vec<usize>>,
    /// Per `Colocate` constraint (when `colocate_idx.is_some()`): flat `[bid * num_within + wid]`.
    pub colocate_slots: Vec<Vec<ColocateSlot>>,
    /// Running O(1) sum of `slot.minority_units()` across all `colocate_slots`.
    pub colocate_violation_units: usize,
    /// Running O(1) count of placed occupancies violating a `Colocate` missing-`B` requirement.
    pub colocate_missing_agreed: usize,
    /// Per dense `Spread.max_per_target` constraint: flat `[bid * num_targets + t]` occupancy counts.
    pub spread_target_counts: Vec<Vec<u32>>,
    /// Per sparse `Spread.max_per_target` constraint (buckets with `len > 16`): `(bid << 32) | t -> count`.
    pub spread_target_sparse: Vec<HashMap<u64, u32>>,
    /// Per dense `Spread` scope constraint: flat `[bid * num_locs + loc_id]` occupancy counts.
    pub spread_scope_counts: Vec<Vec<u32>>,
    /// Per dense `Spread` scope constraint: `[bid]` count of distinct occupied scopes.
    pub spread_distinct_scopes: Vec<Vec<usize>>,
    /// Per dense `Spread` scope constraint: `[bid]` total placed unit occupancies (atomic + split parts).
    pub spread_placed_parts: Vec<Vec<usize>>,
    pub total_moves: usize,
    pub outgoing_moves: Vec<usize>,
    pub incoming_moves: Vec<usize>,
    /// Total moved resource amount per resource index (`sum_{u moved} demand[u, init_t, r]`).
    pub moved_resource: Vec<f64>,
    /// Running dense tier scores for all separable goals.
    pub separable_scores: Vec<f64>,
}

#[inline]
fn clamp_tiny_neg(v: &mut f64) {
    if *v < 0.0 && *v > -1e-9 {
        *v = 0.0;
    }
}

#[inline]
fn unplaced_member_max_scopes(model: &CompiledModel, other_u: usize, min_s: usize) -> usize {
    if model.splittable[other_u] {
        model.unit_split[other_u]
            .as_ref()
            .and_then(|s| s.max_parts)
            .unwrap_or(model.num_targets())
            .min(min_s)
    } else {
        1
    }
}

impl AssignmentState {
    pub fn new(model: &CompiledModel) -> Self {
        let nr = model.num_resources();
        let mut separable_scores = vec![0.0; model.num_tiers()];
        for g in &model.goals {
            if let CompiledGoalKind::ResourceRatio {
                resource_a,
                resource_b,
                target_ratio,
            } = &g.kind
            {
                let mut base = 0.0_f64;
                for t in 0..model.num_targets() {
                    if model.drained[t] {
                        continue;
                    }
                    let cap_a = model.target_capacity[t * nr + *resource_a];
                    let cap_b = model.target_capacity[t * nr + *resource_b];
                    base += (*target_ratio * cap_a - cap_b).max(0.0);
                }
                separable_scores[g.tier_idx] += base * g.weight;
            }
        }
        Self {
            unit_to_target: vec![None; model.num_units()],
            unit_splits: BTreeMap::new(),
            target_used: vec![0.0; model.num_targets() * nr],
            target_transient_incoming: vec![0.0; model.num_targets() * nr],
            target_unit_count: vec![0; model.num_targets()],
            quota_used: vec![0.0; model.num_quotas],
            depend_counts: model
                .depend_table_sizes
                .iter()
                .map(|&sz| vec![0u32; sz])
                .collect(),
            depend_missing_scope: 0,
            scoped_cap_used: model
                .scoped_cap_table_sizes
                .iter()
                .map(|&(ns, _)| vec![0.0; ns])
                .collect(),
            scoped_cap_transient_incoming: model
                .scoped_cap_table_sizes
                .iter()
                .map(|&(ns, tr)| if tr { vec![0.0; ns] } else { Vec::new() })
                .collect(),
            distinct_group_counts: model
                .distinct_group_table_sizes
                .iter()
                .map(|&(nl, ng)| vec![0u32; nl * ng])
                .collect(),
            distinct_groups_in_scope: model
                .distinct_group_table_sizes
                .iter()
                .map(|&(nl, _)| vec![0usize; nl])
                .collect(),
            colocate_slots: model
                .colocate_table_sizes
                .iter()
                .map(|&sz| vec![ColocateSlot::Empty; sz])
                .collect(),
            colocate_violation_units: 0,
            colocate_missing_agreed: 0,
            spread_target_counts: model
                .spread_target_table_sizes
                .iter()
                .map(|&sz| vec![0u32; sz])
                .collect(),
            spread_target_sparse: model
                .spread_target_sparse_caps
                .iter()
                .map(|&cap| HashMap::with_capacity(cap))
                .collect(),
            spread_scope_counts: model
                .spread_scope_table_sizes
                .iter()
                .map(|&(nb, nl)| vec![0u32; nb * nl])
                .collect(),
            spread_distinct_scopes: model
                .spread_scope_table_sizes
                .iter()
                .map(|&(nb, _)| vec![0usize; nb])
                .collect(),
            spread_placed_parts: model
                .spread_scope_table_sizes
                .iter()
                .map(|&(nb, _)| vec![0usize; nb])
                .collect(),
            total_moves: 0,
            outgoing_moves: vec![0; model.num_targets()],
            incoming_moves: vec![0; model.num_targets()],
            moved_resource: vec![0.0; nr],
            separable_scores,
        }
    }

    /// Visits every target currently occupied by unit `u` (atomic placement or split parts).
    /// Zero overhead when no units are split (`self.unit_splits.is_empty()`).
    #[inline]
    pub fn for_each_unit_target(&self, u: usize, mut f: impl FnMut(usize)) {
        if let Some(t) = self.unit_to_target[u] {
            f(t);
        } else if !self.unit_splits.is_empty()
            && let Some(parts) = self.unit_splits.get(&u)
        {
            for &(t, _) in parts {
                f(t);
            }
        }
    }

    #[inline]
    pub(crate) fn is_unit_placed(&self, u: usize) -> bool {
        self.unit_to_target[u].is_some()
            || (!self.unit_splits.is_empty() && self.unit_splits.contains_key(&u))
    }

    #[inline]
    pub fn used(&self, model: &CompiledModel, t: usize, r: usize) -> f64 {
        self.target_used[t * model.num_resources() + r]
    }

    /// Computes exact separable tier deltas for placing fraction `frac` of `u` onto `t`.
    #[inline]
    pub fn delta_place_part_separable(
        &self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
        out: &mut [f64],
    ) {
        self.delta_place_part_separable_inner(model, u, t, frac, true, out);
    }

    #[inline]
    fn delta_place_part_separable_inner(
        &self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
        include_quota_overage: bool,
        out: &mut [f64],
    ) {
        out.fill(0.0);
        let nr = model.num_resources();
        for g in &model.goals {
            let delta = match &g.kind {
                CompiledGoalKind::LastResort { target_penalties } => target_penalties[t] * frac,
                CompiledGoalKind::ReserveSpecialized {
                    unit_exempt,
                    target_has_cap,
                    penalty,
                    ..
                } => {
                    if !unit_exempt[u] && target_has_cap[t] {
                        *penalty * frac
                    } else {
                        0.0
                    }
                }
                CompiledGoalKind::ConsistentHash {
                    unit_key_id,
                    key_ranks,
                    unique_keys,
                } => {
                    let kid = unit_key_id[u];
                    let base = if let Some(ranks) = key_ranks {
                        ranks[kid][t] as f64
                    } else {
                        let h = hrw_hash(&unique_keys[kid], &model.target_names[t]);
                        1.0 - (h as f64) / (u64::MAX as f64)
                    };
                    base * frac
                }
                CompiledGoalKind::Affinity => -model.affinity_for(u, t) * frac,
                CompiledGoalKind::Balance {
                    resource_idx,
                    formula: BalanceFormula::Squares | BalanceFormula::Concentrate,
                } => {
                    if model.drained[t] {
                        0.0
                    } else {
                        let slot = t * nr + *resource_idx;
                        let inv_sq = model.target_cap_inv_sq[slot];
                        let sq = if inv_sq > 0.0 {
                            let d = model.demand_on(u, t, *resource_idx) * frac;
                            let cur = self.target_used[slot];
                            d * (d + 2.0 * cur) * inv_sq
                        } else {
                            let cap = model.target_capacity[slot];
                            if cap > 0.0 {
                                let d = model.demand_on(u, t, *resource_idx) * frac;
                                let cur = self.target_used[slot];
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
                }
                CompiledGoalKind::Balance { .. } => 0.0,
                CompiledGoalKind::SoftCapacity { resource_idx } => {
                    if model.drained[t] {
                        0.0
                    } else {
                        let slot = t * nr + *resource_idx;
                        let soft = model.target_soft_capacity[slot];
                        let d = model.demand_on(u, t, *resource_idx) * frac;
                        let cur = self.target_used[slot];
                        (cur + d - soft).max(0.0) - (cur - soft).max(0.0)
                    }
                }
                CompiledGoalKind::QuotaOverage => {
                    if !include_quota_overage {
                        0.0
                    } else {
                        let mut ov_delta = 0.0;
                        model.for_each_matching_quota(
                            u,
                            t,
                            |quota_idx, resource_idx, limit, soft| {
                                if soft {
                                    let inc = match resource_idx {
                                        Some(ri) => model.demand_on(u, t, ri) * frac,
                                        None => frac,
                                    };
                                    let cur = self.quota_used[quota_idx];
                                    ov_delta +=
                                        (cur + inc - limit).max(0.0) - (cur - limit).max(0.0);
                                }
                            },
                        );
                        ov_delta
                    }
                }
                CompiledGoalKind::PeakQuotaUtilization => 0.0,
                CompiledGoalKind::ResourceRatio {
                    resource_a,
                    resource_b,
                    target_ratio,
                } => {
                    if model.drained[t] {
                        0.0
                    } else {
                        let slot_a = t * nr + *resource_a;
                        let slot_b = t * nr + *resource_b;
                        let cap_a = model.target_capacity[slot_a];
                        let cap_b = model.target_capacity[slot_b];
                        let used_a = self.target_used[slot_a];
                        let used_b = self.target_used[slot_b];
                        let d_a = model.demand_on(u, t, *resource_a) * frac;
                        let d_b = model.demand_on(u, t, *resource_b) * frac;
                        let before = (*target_ratio * (cap_a - used_a) - (cap_b - used_b)).max(0.0);
                        let after = (*target_ratio * (cap_a - (used_a + d_a))
                            - (cap_b - (used_b + d_b)))
                            .max(0.0);
                        after - before
                    }
                }
                CompiledGoalKind::Pack => {
                    if self.target_unit_count[t] == 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
                CompiledGoalKind::FixedCost => {
                    if self.target_unit_count[t] == 0 {
                        model.target_fixed_cost[t]
                    } else {
                        0.0
                    }
                }
                CompiledGoalKind::MinimizeMovement => {
                    if model.initial_assignment[u].is_some_and(|init_t| init_t != t) {
                        (1.0 + model.stickiness[u]) * frac
                    } else {
                        0.0
                    }
                }
                CompiledGoalKind::MovedResource { resource_idx } => {
                    if let Some(init_t) = model.initial_assignment[u]
                        && init_t != t
                    {
                        model.demand_on(u, init_t, *resource_idx) * frac
                    } else {
                        0.0
                    }
                }
                CompiledGoalKind::DampingMoveCost { base_penalty } => {
                    if model.initial_assignment[u].is_some_and(|init_t| init_t != t) {
                        (*base_penalty + model.stickiness[u]) * frac
                    } else {
                        0.0
                    }
                }
            };
            out[g.tier_idx] += delta * g.weight;
        }
    }

    /// Computes exact joint separable tier deltas for placing splittable unit `u` across distinct
    /// `parts = [(t, frac)]`, accumulating shared soft `QuotaOverage` increments across all parts
    /// together so hinge overage matches sequential [`Self::place_split`] exactly.
    fn delta_place_split_separable(
        &self,
        model: &CompiledModel,
        u: usize,
        parts: &[(usize, f64)],
        out: &mut [f64],
    ) {
        out.fill(0.0);
        let nt = model.num_tiers();
        let has_quota_overage = model.num_quotas > 0
            && model
                .goals
                .iter()
                .any(|g| matches!(g.kind, CompiledGoalKind::QuotaOverage) && g.weight > 0.0);
        let mut part_delta = vec![0.0; nt];
        for &(t, frac) in parts {
            self.delta_place_part_separable_inner(
                model,
                u,
                t,
                frac,
                !has_quota_overage,
                &mut part_delta,
            );
            for (acc, &v) in out.iter_mut().zip(part_delta.iter()) {
                *acc += v;
            }
        }
        if has_quota_overage {
            let mut soft_adds: Vec<(usize, f64, f64)> = Vec::new();
            for &(t, frac) in parts {
                model.for_each_matching_quota(u, t, |quota_idx, resource_idx, limit, soft| {
                    if soft {
                        let inc = match resource_idx {
                            Some(ri) => model.demand_on(u, t, ri) * frac,
                            None => frac,
                        };
                        if inc > 0.0 {
                            if let Some(entry) = soft_adds.iter_mut().find(|e| e.0 == quota_idx) {
                                entry.1 += inc;
                            } else {
                                soft_adds.push((quota_idx, inc, limit));
                            }
                        }
                    }
                });
            }
            if !soft_adds.is_empty() {
                let mut ov_delta = 0.0;
                for (quota_idx, sum_inc, limit) in soft_adds {
                    let cur = self.quota_used[quota_idx];
                    ov_delta += (cur + sum_inc - limit).max(0.0) - (cur - limit).max(0.0);
                }
                for g in &model.goals {
                    if matches!(g.kind, CompiledGoalKind::QuotaOverage) {
                        out[g.tier_idx] += ov_delta * g.weight;
                    }
                }
            }
        }
    }

    /// Computes exact separable tier deltas for placing unassigned `u` onto `t` in $O(D + |G|)$.
    #[inline]
    pub fn delta_place_separable(&self, model: &CompiledModel, u: usize, t: usize, out: &mut [f64]) {
        self.delta_place_part_separable(model, u, t, 1.0, out);
    }

    #[inline]
    fn add_separable_deltas(&mut self, model: &CompiledModel, u: usize, t: usize, sign: f64) {
        self.add_separable_part_deltas(model, u, t, 1.0, sign);
    }

    #[inline]
    fn add_separable_part_deltas(
        &mut self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
        sign: f64,
    ) {
        let nt = model.num_tiers();
        if nt <= 8 {
            let mut stack = [0.0_f64; 8];
            self.delta_place_part_separable(model, u, t, frac, &mut stack[..nt]);
            for (s, &d) in self.separable_scores.iter_mut().zip(stack[..nt].iter()) {
                *s += sign * d;
            }
        } else {
            let mut heap = vec![0.0_f64; nt];
            self.delta_place_part_separable(model, u, t, frac, &mut heap);
            for (s, &d) in self.separable_scores.iter_mut().zip(heap.iter()) {
                *s += sign * d;
            }
        }
    }

    #[inline]
    fn update_scoped_capacity(
        &mut self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
        add: bool,
    ) {
        for &ci in &model.scoped_cap_constraints {
            if let CompiledConstraint::Capacity {
                resource_idx,
                transient,
                scoped_cap_idx: Some(sc_idx),
                target_scope_id,
                unit_init_scope_id,
                ..
            } = &model.constraints[ci]
                && let Some(s_id) = target_scope_id[t]
            {
                let d = model.demand_on(u, t, *resource_idx) * frac;
                if d == 0.0 {
                    continue;
                }
                let used_slot = &mut self.scoped_cap_used[*sc_idx][s_id];
                if add {
                    *used_slot += d;
                } else {
                    *used_slot -= d;
                    clamp_tiny_neg(used_slot);
                }
                if *transient && unit_init_scope_id[u] != Some(s_id) {
                    let tr_slot = &mut self.scoped_cap_transient_incoming[*sc_idx][s_id];
                    if add {
                        *tr_slot += d;
                    } else {
                        *tr_slot -= d;
                        clamp_tiny_neg(tr_slot);
                    }
                }
            }
        }
    }

    pub fn place(&mut self, model: &CompiledModel, u: usize, t: usize) {
        debug_assert!(self.unit_to_target[u].is_none());
        self.add_separable_deltas(model, u, t, 1.0);

        self.unit_to_target[u] = Some(t);
        self.target_unit_count[t] += 1;
        let nr = model.num_resources();
        let moved_in = model.initial_assignment[u] != Some(t);
        for r in 0..nr {
            let d = model.demand_on(u, t, r);
            self.target_used[t * nr + r] += d;
            if moved_in {
                self.target_transient_incoming[t * nr + r] += d;
            }
        }
        if model.has_scoped_capacity {
            self.update_scoped_capacity(model, u, t, 1.0, true);
        }

        if let Some(init_t) = model.initial_assignment[u]
            && init_t != t
        {
            self.total_moves += 1;
            self.outgoing_moves[init_t] += 1;
            self.incoming_moves[t] += 1;
            for (r, slot) in self.moved_resource.iter_mut().enumerate().take(nr) {
                *slot += model.demand_on(u, init_t, r);
            }
        }

        if model.num_quotas > 0 {
            model.for_each_matching_quota(u, t, |quota_idx, resource_idx, _, _| {
                let inc = match resource_idx {
                    Some(ri) => model.demand_on(u, t, ri),
                    None => 1.0,
                };
                self.quota_used[quota_idx] += inc;
            });
        }
        if !model.depend_table_sizes.is_empty()
            || !model.distinct_group_table_sizes.is_empty()
            || !model.colocate_table_sizes.is_empty()
            || model.has_spread_occupancy_tables
        {
            self.update_occupancy_tables(model, u, t, true);
        }
    }

    #[inline]
    fn spread_target_count(
        &self,
        num_targets: usize,
        target_dense_idx: Option<usize>,
        target_sparse_idx: Option<usize>,
        bucket_units: &[Vec<usize>],
        bid: usize,
        t: usize,
    ) -> usize {
        if let Some(td_idx) = target_dense_idx {
            return self.spread_target_counts[td_idx][bid * num_targets + t] as usize;
        }
        let members = &bucket_units[bid];
        if let Some(ts_idx) = target_sparse_idx
            && members.len() > SPREAD_TINY_BUCKET_LEN
        {
            return self.spread_target_sparse[ts_idx]
                .get(&spread_sparse_key(bid, t))
                .copied()
                .unwrap_or(0) as usize;
        }
        let mut existing = 0usize;
        for &other_u in members {
            self.for_each_unit_target(other_u, |ot| {
                if ot == t {
                    existing += 1;
                }
            });
        }
        existing
    }

    #[inline]
    fn spread_scope_count(
        &self,
        scope_dense_idx: Option<usize>,
        num_locs: usize,
        bucket_units: &[Vec<usize>],
        target_location_id: &[Option<usize>],
        bid: usize,
        loc_id: usize,
    ) -> usize {
        if let Some(sd_idx) = scope_dense_idx {
            return self.spread_scope_counts[sd_idx][bid * num_locs + loc_id] as usize;
        }
        let mut existing = 0usize;
        for &other_u in &bucket_units[bid] {
            self.for_each_unit_target(other_u, |ot| {
                if target_location_id[ot] == Some(loc_id) {
                    existing += 1;
                }
            });
        }
        existing
    }

    #[inline]
    fn update_occupancy_tables(
        &mut self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        add: bool,
    ) {
        let num_targets = model.num_targets();
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Depend {
                    depend_idx,
                    unit_group_id,
                    target_scope_id,
                    num_scopes,
                    is_dep_holder,
                    ..
                } => {
                    if let Some(g) = unit_group_id[u] {
                        if let Some(s) = target_scope_id[t] {
                            let slot = &mut self.depend_counts[*depend_idx][g * *num_scopes + s];
                            if add {
                                *slot += 1;
                            } else {
                                *slot -= 1;
                            }
                        } else if is_dep_holder[g] {
                            if add {
                                self.depend_missing_scope += 1;
                            } else {
                                self.depend_missing_scope =
                                    self.depend_missing_scope.saturating_sub(1);
                            }
                        }
                    }
                }
                CompiledConstraint::MaxDistinctGroups {
                    distinct_idx,
                    unit_group_id,
                    target_loc_id,
                    num_groups,
                    ..
                } => {
                    if let (Some(g), Some(loc)) = (unit_group_id[u], target_loc_id[t]) {
                        let slot = &mut self.distinct_group_counts[*distinct_idx]
                            [loc * *num_groups + g];
                        if add {
                            if *slot == 0 {
                                self.distinct_groups_in_scope[*distinct_idx][loc] += 1;
                            }
                            *slot += 1;
                        } else {
                            *slot -= 1;
                            if *slot == 0 {
                                self.distinct_groups_in_scope[*distinct_idx][loc] -= 1;
                            }
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    colocate_idx: Some(c_idx),
                    unit_bucket_id,
                    target_agreed_id,
                    target_within_id,
                    num_within,
                    ..
                } => {
                    if let (Some(bid), Some(wid)) = (unit_bucket_id[u], target_within_id[t]) {
                        if let Some(agreed) = target_agreed_id[t] {
                            let slot = &mut self.colocate_slots[*c_idx][bid * *num_within + wid];
                            let before = slot.minority_units();
                            if add {
                                slot.add(agreed);
                            } else {
                                slot.remove(agreed);
                            }
                            let after = slot.minority_units();
                            self.colocate_violation_units =
                                self.colocate_violation_units + after - before;
                        } else if add {
                            self.colocate_missing_agreed += 1;
                        } else {
                            self.colocate_missing_agreed =
                                self.colocate_missing_agreed.saturating_sub(1);
                        }
                    }
                }
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    bucket_units,
                    target_location_id,
                    target_dense_idx,
                    target_sparse_idx,
                    scope_dense_idx,
                    num_locs,
                    ..
                } => {
                    if let Some(bid) = unit_bucket_id[u] {
                        if let Some(td_idx) = target_dense_idx {
                            let slot =
                                &mut self.spread_target_counts[*td_idx][bid * num_targets + t];
                            if add {
                                *slot += 1;
                            } else {
                                *slot -= 1;
                            }
                        } else if let Some(ts_idx) = target_sparse_idx
                            && bucket_units[bid].len() > SPREAD_TINY_BUCKET_LEN
                        {
                            let key = spread_sparse_key(bid, t);
                            let map = &mut self.spread_target_sparse[*ts_idx];
                            if add {
                                *map.entry(key).or_insert(0) += 1;
                            } else if let Some(cnt) = map.get_mut(&key) {
                                if *cnt <= 1 {
                                    map.remove(&key);
                                } else {
                                    *cnt -= 1;
                                }
                            }
                        }
                        if let Some(sd_idx) = scope_dense_idx {
                            if add {
                                self.spread_placed_parts[*sd_idx][bid] += 1;
                            } else {
                                self.spread_placed_parts[*sd_idx][bid] -= 1;
                            }
                            if let Some(loc_id) = target_location_id[t] {
                                let slot =
                                    &mut self.spread_scope_counts[*sd_idx][bid * *num_locs + loc_id];
                                if add {
                                    if *slot == 0 {
                                        self.spread_distinct_scopes[*sd_idx][bid] += 1;
                                    }
                                    *slot += 1;
                                } else {
                                    *slot -= 1;
                                    if *slot == 0 {
                                        self.spread_distinct_scopes[*sd_idx][bid] -= 1;
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Places a splittable unit `u` across `parts = [(target_idx, fraction)]` (summing to 1.0).
    pub fn place_split(&mut self, model: &CompiledModel, u: usize, parts: Vec<(usize, f64)>) {
        debug_assert!(self.unit_to_target[u].is_none() && !self.unit_splits.contains_key(&u));
        let nr = model.num_resources();
        let init_t_opt = model.initial_assignment[u];
        let mut moved_frac = 0.0_f64;

        for &(t, frac) in &parts {
            self.add_separable_part_deltas(model, u, t, frac, 1.0);
            self.target_unit_count[t] += 1;
            let moved_in = init_t_opt != Some(t);
            if init_t_opt.is_some() && moved_in && frac > 0.0 {
                moved_frac += frac;
            }
            for r in 0..nr {
                let d = model.demand_on(u, t, r) * frac;
                self.target_used[t * nr + r] += d;
                if moved_in {
                    self.target_transient_incoming[t * nr + r] += d;
                }
            }
            if model.has_scoped_capacity {
                self.update_scoped_capacity(model, u, t, frac, true);
            }
            if model.num_quotas > 0 {
                model.for_each_matching_quota(u, t, |quota_idx, resource_idx, _, _| {
                    let inc = match resource_idx {
                        Some(ri) => model.demand_on(u, t, ri) * frac,
                        None => frac,
                    };
                    self.quota_used[quota_idx] += inc;
                });
            }
            if !model.depend_table_sizes.is_empty()
                || !model.distinct_group_table_sizes.is_empty()
                || !model.colocate_table_sizes.is_empty()
                || model.has_spread_occupancy_tables
            {
                self.update_occupancy_tables(model, u, t, true);
            }
        }

        if let Some(init_t) = init_t_opt {
            let mut moved_any = false;
            for &(t, frac) in &parts {
                if t != init_t && frac > 0.0 {
                    moved_any = true;
                    self.incoming_moves[t] += 1;
                }
            }
            if moved_any {
                self.total_moves += 1;
                self.outgoing_moves[init_t] += 1;
                for (r, slot) in self.moved_resource.iter_mut().enumerate().take(nr) {
                    *slot += model.demand_on(u, init_t, r) * moved_frac;
                }
            }
        }

        self.unit_splits.insert(u, parts);
    }

    /// Exact algebraic inverse of [`Self::place_split`]: removes a currently-split unit `u`,
    /// restoring resource usage, transient incoming usage, quotas, churn counters, incremental
    /// constraint tables (`Depend`, `MaxDistinctGroups`, `Colocate`, `Spread`), and separable
    /// scores in reverse part order. Returns `Some(parts)` if `u` was split.
    pub fn unplace_split(
        &mut self,
        model: &CompiledModel,
        u: usize,
    ) -> Option<Vec<(usize, f64)>> {
        let parts = self.unit_splits.remove(&u)?;
        let nr = model.num_resources();
        let init_t_opt = model.initial_assignment[u];

        if let Some(init_t) = init_t_opt {
            let mut moved_frac = 0.0_f64;
            let mut moved_any = false;
            for &(t, frac) in &parts {
                if t != init_t && frac > 0.0 {
                    moved_any = true;
                    moved_frac += frac;
                    self.incoming_moves[t] -= 1;
                }
            }
            if moved_any {
                self.total_moves -= 1;
                self.outgoing_moves[init_t] -= 1;
                if self.total_moves == 0 {
                    self.moved_resource.fill(0.0);
                } else {
                    for (r, slot) in self.moved_resource.iter_mut().enumerate().take(nr) {
                        *slot -= model.demand_on(u, init_t, r) * moved_frac;
                        clamp_tiny_neg(slot);
                    }
                }
            }
        }

        // Undo parts in reverse order so nonlinear separable deltas (e.g. shared soft QuotaOverage)
        // are evaluated at the exact same intermediate state as `place_split`.
        for &(t, frac) in parts.iter().rev() {
            self.target_unit_count[t] -= 1;
            let moved_in = init_t_opt != Some(t);
            let target_empty = self.target_unit_count[t] == 0;
            for r in 0..nr {
                let slot = t * nr + r;
                if target_empty {
                    self.target_used[slot] = 0.0;
                    self.target_transient_incoming[slot] = 0.0;
                } else {
                    let d = model.demand_on(u, t, r) * frac;
                    self.target_used[slot] -= d;
                    clamp_tiny_neg(&mut self.target_used[slot]);
                    if moved_in {
                        self.target_transient_incoming[slot] -= d;
                        clamp_tiny_neg(&mut self.target_transient_incoming[slot]);
                    }
                }
            }
            if model.has_scoped_capacity {
                self.update_scoped_capacity(model, u, t, frac, false);
            }
            if model.num_quotas > 0 {
                model.for_each_matching_quota(u, t, |quota_idx, resource_idx, _, _| {
                    let dec = match resource_idx {
                        Some(ri) => model.demand_on(u, t, ri) * frac,
                        None => frac,
                    };
                    self.quota_used[quota_idx] -= dec;
                    clamp_tiny_neg(&mut self.quota_used[quota_idx]);
                });
            }
            if !model.depend_table_sizes.is_empty()
                || !model.distinct_group_table_sizes.is_empty()
                || !model.colocate_table_sizes.is_empty()
                || model.has_spread_occupancy_tables
            {
                self.update_occupancy_tables(model, u, t, false);
            }
            self.add_separable_part_deltas(model, u, t, frac, -1.0);
        }

        Some(parts)
    }

    /// Computes the maximum feasible fraction in `[0.0, 1.0]` of splittable unit `u` that target
    /// `t` can absorb under all hard `Capacity` (unscoped, scoped, and transient) and hard
    /// (non-soft) `Quota` constraints.
    pub fn max_feasible_fraction(&self, model: &CompiledModel, u: usize, t: usize) -> f64 {
        let nr = model.num_resources();
        let mut max_f = 1.0_f64;
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Capacity {
                resource_idx,
                transient,
                target_limits,
                scoped_cap_idx,
                target_scope_id,
                unit_init_scope_id,
                scope_limits,
                scope_transient_base,
                ..
            } = &model.constraints[ci]
            {
                let dem = model.demand_on(u, t, *resource_idx);
                if dem <= 0.0 {
                    continue;
                }
                if let Some(sc_idx) = scoped_cap_idx {
                    if let Some(sid) = target_scope_id[t] {
                        let lim = scope_limits[sid];
                        let rem = (lim - self.scoped_cap_used[*sc_idx][sid]).max(0.0);
                        max_f = max_f.min(rem / dem);
                        if *transient && unit_init_scope_id[u] != Some(sid) {
                            let tr_rem = (lim
                                - scope_transient_base[sid]
                                - self.scoped_cap_transient_incoming[*sc_idx][sid])
                                .max(0.0);
                            max_f = max_f.min(tr_rem / dem);
                        }
                    }
                } else {
                    let slot = t * nr + *resource_idx;
                    let rem = (target_limits[t] - self.target_used[slot]).max(0.0);
                    max_f = max_f.min(rem / dem);
                    if *transient && model.initial_assignment[u] != Some(t) {
                        let tr_rem = (target_limits[t]
                            - model.target_transient_base[slot]
                            - self.target_transient_incoming[slot])
                            .max(0.0);
                        max_f = max_f.min(tr_rem / dem);
                    }
                }
            }
        }
        if model.has_hard_quotas {
            model.for_each_matching_quota(u, t, |quota_idx, resource_idx, limit, soft| {
                if !soft {
                    let inc = match resource_idx {
                        Some(ri) => model.demand_on(u, t, ri),
                        None => 1.0,
                    };
                    if inc > 0.0 {
                        let rem = (limit - self.quota_used[quota_idx]).max(0.0);
                        max_f = max_f.min(rem / inc);
                    }
                }
            });
        }
        max_f.clamp(0.0, 1.0)
    }

    /// Exact resource-space check that a single split part `(t, frac)` of unplaced unit `u`
    /// respects every hard `Capacity` (unscoped, scoped, transient) and hard `Quota` constraint.
    #[inline]
    fn single_part_satisfies_hard_resources(
        &self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
    ) -> bool {
        let nr = model.num_resources();
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Capacity {
                resource_idx,
                transient,
                target_limits,
                scoped_cap_idx,
                target_scope_id,
                unit_init_scope_id,
                scope_limits,
                scope_transient_base,
                ..
            } = &model.constraints[ci]
            {
                let add = model.demand_on(u, t, *resource_idx) * frac;
                if add <= 0.0 {
                    continue;
                }
                if let Some(sc_idx) = scoped_cap_idx {
                    if let Some(sid) = target_scope_id[t] {
                        let lim = scope_limits[sid];
                        if self.scoped_cap_used[*sc_idx][sid] + add > lim + EPSILON {
                            return false;
                        }
                        if *transient
                            && unit_init_scope_id[u] != Some(sid)
                            && scope_transient_base[sid]
                                + self.scoped_cap_transient_incoming[*sc_idx][sid]
                                + add
                                > lim + EPSILON
                        {
                            return false;
                        }
                    }
                } else {
                    let slot = t * nr + *resource_idx;
                    let lim = target_limits[t];
                    if self.target_used[slot] + add > lim + EPSILON {
                        return false;
                    }
                    if *transient
                        && model.initial_assignment[u] != Some(t)
                        && model.target_transient_base[slot]
                            + self.target_transient_incoming[slot]
                            + add
                            > lim + EPSILON
                    {
                        return false;
                    }
                }
            }
        }
        !model.has_hard_quotas
            || model.for_each_matching_quota_while(u, t, |q, resource_idx, limit, soft| {
                if !soft {
                    let inc = match resource_idx {
                        Some(ri) => model.demand_on(u, t, ri) * frac,
                        None => frac,
                    };
                    if inc > 0.0 && self.quota_used[q] + inc > limit + EPSILON {
                        return false;
                    }
                }
                true
            })
    }

    /// Exact resource-space check that a single split part `(t, frac)` satisfies `raw_min_fraction`,
    /// per-target `min_amount`, and (when `pin_init` and `t == init_t`) `max_moved_resource`.
    #[inline]
    fn single_part_satisfies_min_bounds(
        &self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
        pin_init: bool,
    ) -> bool {
        if let Some(sp) = model.unit_split[u].as_ref() {
            if sp.raw_min_fraction > 0.0 && frac + EPSILON < sp.raw_min_fraction {
                return false;
            }
            for &(ri, amt) in &sp.min_amount {
                if amt > 0.0 {
                    let dem = model.demand_on(u, t, ri);
                    if dem <= 0.0 || dem * frac + EPSILON < amt {
                        return false;
                    }
                }
            }
        }
        if pin_init && model.initial_assignment[u] == Some(t) {
            let moved_frac = (1.0 - frac).max(0.0);
            for &ci in &model.churn_constraints {
                if let CompiledConstraint::MaxChurn {
                    max_moved_resource: Some((ri, _, max_abs)),
                    ..
                } = &model.constraints[ci]
                    && self.moved_resource[*ri] + model.demand_on(u, t, *ri) * moved_frac
                        > *max_abs + EPSILON
                {
                    return false;
                }
            }
        }
        true
    }

    /// Exact resource-space verification across all `parts` of splittable unit `u`:
    /// checks per-part `raw_min_fraction` & `min_amount`, unscoped/scoped/transient `Capacity`,
    /// coupled hard `Quota`, and `MaxChurn.max_moved_resource`.
    fn parts_satisfy_hard_resources(
        &self,
        model: &CompiledModel,
        u: usize,
        parts: &[(usize, f64)],
    ) -> bool {
        if let Some(sp) = model.unit_split[u].as_ref() {
            for &(t, f) in parts {
                if sp.raw_min_fraction > 0.0 && f + EPSILON < sp.raw_min_fraction {
                    return false;
                }
                for &(ri, amt) in &sp.min_amount {
                    if amt > 0.0 {
                        let dem = model.demand_on(u, t, ri);
                        if dem <= 0.0 || dem * f + EPSILON < amt {
                            return false;
                        }
                    }
                }
            }
        }

        let nr = model.num_resources();
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Capacity {
                resource_idx,
                transient,
                target_limits,
                scoped_cap_idx,
                target_scope_id,
                unit_init_scope_id,
                scope_limits,
                scope_transient_base,
                ..
            } = &model.constraints[ci]
            {
                if let Some(sc_idx) = scoped_cap_idx {
                    for (i, &(t, _)) in parts.iter().enumerate() {
                        let Some(sid) = target_scope_id[t] else {
                            continue;
                        };
                        if parts[..i]
                            .iter()
                            .any(|&(pt, _)| target_scope_id[pt] == Some(sid))
                        {
                            continue;
                        }
                        let mut add = 0.0_f64;
                        for &(pt, pf) in parts {
                            if target_scope_id[pt] == Some(sid) {
                                add += model.demand_on(u, pt, *resource_idx) * pf;
                            }
                        }
                        if add <= 0.0 {
                            continue;
                        }
                        let lim = scope_limits[sid];
                        if self.scoped_cap_used[*sc_idx][sid] + add > lim + EPSILON {
                            return false;
                        }
                        if *transient
                            && unit_init_scope_id[u] != Some(sid)
                            && scope_transient_base[sid]
                                + self.scoped_cap_transient_incoming[*sc_idx][sid]
                                + add
                                > lim + EPSILON
                        {
                            return false;
                        }
                    }
                } else {
                    for &(t, f) in parts {
                        let add = model.demand_on(u, t, *resource_idx) * f;
                        if add <= 0.0 {
                            continue;
                        }
                        let slot = t * nr + *resource_idx;
                        let lim = target_limits[t];
                        if self.target_used[slot] + add > lim + EPSILON {
                            return false;
                        }
                        if *transient
                            && model.initial_assignment[u] != Some(t)
                            && model.target_transient_base[slot]
                                + self.target_transient_incoming[slot]
                                + add
                                > lim + EPSILON
                        {
                            return false;
                        }
                    }
                }
            }
        }

        if let Some(init_t) = model.initial_assignment[u] {
            let moved_frac: f64 = parts
                .iter()
                .filter(|&&(t, _)| t != init_t)
                .map(|&(_, f)| f)
                .sum();
            for &ci in &model.churn_constraints {
                if let CompiledConstraint::MaxChurn {
                    max_moved_resource: Some((ri, _, max_abs)),
                    ..
                } = &model.constraints[ci]
                    && self.moved_resource[*ri] + model.demand_on(u, init_t, *ri) * moved_frac
                        > *max_abs + EPSILON
                {
                    return false;
                }
            }
        }

        if model.has_hard_quotas {
            let mut hard_adds: Vec<(usize, f64, f64)> = Vec::new();
            for &(t, f) in parts {
                model.for_each_matching_quota(u, t, |q, resource_idx, limit, soft| {
                    if !soft {
                        let inc = match resource_idx {
                            Some(ri) => model.demand_on(u, t, ri) * f,
                            None => f,
                        };
                        if inc > 0.0 {
                            if let Some(entry) = hard_adds.iter_mut().find(|e| e.0 == q) {
                                entry.1 += inc;
                            } else {
                                hard_adds.push((q, inc, limit));
                            }
                        }
                    }
                });
            }
            for (q, add, limit) in hard_adds {
                if self.quota_used[q] + add > limit + EPSILON {
                    return false;
                }
            }
        }

        true
    }

    /// Checks whether a single fractional part of splittable unit `u` on target `t` respects all
    /// hard placement constraints (`Spread`, `Colocate`, `Depend`, `MaxDistinctGroups`) against
    /// currently placed (atomic + split) units.
    #[inline]
    fn fast_can_place_split_part(&self, model: &CompiledModel, u: usize, t: usize) -> bool {
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    bucket_units,
                    max_per_target,
                    location_key,
                    target_location_id,
                    max_per_scope,
                    target_dense_idx,
                    target_sparse_idx,
                    scope_dense_idx,
                    num_locs,
                    ..
                } => {
                    let Some(bid) = unit_bucket_id[u] else {
                        continue;
                    };
                    if let Some(max_t) = max_per_target {
                        let existing = self.spread_target_count(
                            model.num_targets(),
                            *target_dense_idx,
                            *target_sparse_idx,
                            bucket_units,
                            bid,
                            t,
                        );
                        if existing + 1 > *max_t {
                            return false;
                        }
                    }
                    if let (Some(_), Some(max_s)) = (location_key, max_per_scope)
                        && let Some(loc_id) = target_location_id[t]
                    {
                        let existing = self.spread_scope_count(
                            *scope_dense_idx,
                            *num_locs,
                            bucket_units,
                            target_location_id,
                            bid,
                            loc_id,
                        );
                        if existing + 1 > *max_s {
                            return false;
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    colocate_idx,
                    unit_bucket_id,
                    bucket_units,
                    location_key,
                    target_agreed_id,
                    within_key,
                    target_within_id,
                    num_within,
                    ..
                } => {
                    let Some(bid) = unit_bucket_id[u] else {
                        continue;
                    };
                    // Global target-level colocate requires all parts on a single target, so
                    // splitting across >= 2 distinct targets is always illegal. When `within_key`
                    // is set, splitting across DIFFERENT `A` partitions is allowed.
                    if location_key.is_none() && within_key.is_none() {
                        return false;
                    }
                    let Some(wid) = target_within_id[t] else {
                        continue;
                    };
                    let Some(agreed) = target_agreed_id[t] else {
                        return false;
                    };
                    if let Some(c_idx) = colocate_idx {
                        if !self.colocate_slots[*c_idx][bid * *num_within + wid].allows(agreed) {
                            return false;
                        }
                    } else {
                        let mut ok = true;
                        for &other_u in &bucket_units[bid] {
                            self.for_each_unit_target(other_u, |other_t| {
                                if target_within_id[other_t] == Some(wid)
                                    && target_agreed_id[other_t].is_some_and(|oa| oa != agreed)
                                {
                                    ok = false;
                                }
                            });
                            if !ok {
                                return false;
                            }
                        }
                    }
                }
                CompiledConstraint::Depend {
                    depend_idx,
                    unit_group_id,
                    target_scope_id,
                    num_scopes,
                    deps_of,
                    is_dep_holder,
                    ..
                } => {
                    if let Some(g) = unit_group_id[u]
                        && is_dep_holder[g]
                    {
                        let Some(s) = target_scope_id[t] else {
                            return false;
                        };
                        if !deps_of[g].is_empty() {
                            let counts = &self.depend_counts[*depend_idx];
                            for &dep_g in &deps_of[g] {
                                if counts[dep_g * *num_scopes + s] == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }
                CompiledConstraint::MaxDistinctGroups {
                    distinct_idx,
                    unit_group_id,
                    target_loc_id,
                    num_groups,
                    max_distinct,
                    ..
                } => {
                    if let (Some(g), Some(loc)) = (unit_group_id[u], target_loc_id[t])
                        && self.distinct_group_counts[*distinct_idx][loc * *num_groups + g] == 0
                        && self.distinct_groups_in_scope[*distinct_idx][loc] + 1 > *max_distinct
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// Checks whether adding `cand_t` to `picked_targets` for the same splittable unit `u`
    /// remains mutually compatible under `Spread.max_per_scope` and (partitioned) `Colocate`.
    /// (Assumes each target already passed [`Self::fast_can_place_split_part`].)
    #[inline]
    fn split_target_compatible_with_picked(
        &self,
        model: &CompiledModel,
        u: usize,
        cand_t: usize,
        picked_targets: &[usize],
    ) -> bool {
        if picked_targets.is_empty() {
            return true;
        }
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Colocate {
                    unit_bucket_id,
                    target_agreed_id,
                    target_within_id,
                    ..
                } => {
                    if unit_bucket_id[u].is_some()
                        && let Some(cand_wid) = target_within_id[cand_t]
                    {
                        let cand_agreed = target_agreed_id[cand_t];
                        for &pt in picked_targets {
                            if target_within_id[pt] == Some(cand_wid)
                                && target_agreed_id[pt] != cand_agreed
                            {
                                return false;
                            }
                        }
                    }
                }
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    bucket_units,
                    location_key,
                    target_location_id,
                    max_per_scope,
                    scope_dense_idx,
                    num_locs,
                    ..
                } => {
                    if let (Some(bid), Some(_), Some(max_s)) =
                        (unit_bucket_id[u], location_key, max_per_scope)
                        && let Some(loc_id) = target_location_id[cand_t]
                    {
                        let picked_in_loc = picked_targets
                            .iter()
                            .filter(|&&pt| target_location_id[pt] == Some(loc_id))
                            .count();
                        if picked_in_loc > 0 {
                            let existing = self.spread_scope_count(
                                *scope_dense_idx,
                                *num_locs,
                                bucket_units,
                                target_location_id,
                                bid,
                                loc_id,
                            );
                            if existing + picked_in_loc + 1 > *max_s {
                                return false;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// Checks `Spread.min_scopes` for a complete candidate split target set `picked_targets` of `u`.
    fn split_set_satisfies_min_scopes(
        &self,
        model: &CompiledModel,
        u: usize,
        picked_targets: &[usize],
    ) -> bool {
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Spread {
                unit_bucket_id,
                bucket_units,
                target_location_id,
                min_scopes: Some(min_s),
                ..
            } = &model.constraints[ci]
                && *min_s >= 1
                && let Some(bid) = unit_bucket_id[u]
            {
                let mut seen_locs: [usize; 16] = [usize::MAX; 16];
                let mut distinct = 0usize;
                let mut extra_locs: Vec<usize> = Vec::new();
                let mut push_loc = |lid: usize| {
                    let already = if distinct <= 16 {
                        seen_locs[..distinct].contains(&lid)
                    } else {
                        seen_locs.contains(&lid) || extra_locs.contains(&lid)
                    };
                    if !already {
                        if distinct < 16 {
                            seen_locs[distinct] = lid;
                        } else {
                            extra_locs.push(lid);
                        }
                        distinct += 1;
                    }
                };
                for &pt in picked_targets {
                    if let Some(lid) = target_location_id[pt] {
                        push_loc(lid);
                    }
                }
                let mut remaining_unplaced = 0usize;
                for &other_u in &bucket_units[bid] {
                    if other_u == u {
                        continue;
                    }
                    if self.is_unit_placed(other_u) {
                        self.for_each_unit_target(other_u, |ot| {
                            if let Some(lid) = target_location_id[ot] {
                                push_loc(lid);
                            }
                        });
                    } else {
                        remaining_unplaced = remaining_unplaced
                            .saturating_add(unplaced_member_max_scopes(model, other_u, *min_s));
                    }
                }
                if distinct.saturating_add(remaining_unplaced) < *min_s {
                    return false;
                }
            }
        }
        true
    }

    /// Checks whether placing unplaced splittable unit `u` with fractional `parts` (len >= 2)
    /// satisfies all `SplitSpec` rules and all hard constraints (`Drain`, `Require`, `Capacity`,
    /// scoped/transient `Capacity`, hard `Quota`, `Spread`, `Colocate`, `MaxDistinctGroups`,
    /// `MaxChurn`).
    /// Caller should also verify `self.depend_all_ok(model)` after `place_split` if
    /// `!model.depend_table_sizes.is_empty()`.
    pub fn can_place_split_parts(
        &self,
        model: &CompiledModel,
        u: usize,
        parts: &[(usize, f64)],
    ) -> bool {
        if !model.splittable[u] || parts.len() < 2 {
            return false;
        }
        let sp = model.unit_split[u].as_ref();
        if let Some(mp) = sp.and_then(|s| s.max_parts)
            && parts.len() > mp
        {
            return false;
        }
        let q_den = sp.and_then(|s| s.quantum_denominator);
        let same_label = sp.and_then(|s| s.same_label.as_deref());

        let mut sum_f = 0.0_f64;
        let mut first_lbl: Option<String> = None;
        let mut picked_targets: Vec<usize> = Vec::with_capacity(parts.len());

        for (i, &(t, f)) in parts.iter().enumerate() {
            if !f.is_finite() || f <= EPSILON || f > 1.0 + EPSILON {
                return false;
            }
            if let Some(q) = q_den {
                if q < 2 {
                    return false;
                }
                let qf = q as f64;
                let scaled = f * qf;
                let ticks = scaled.round();
                let q_tol = (qf * 64.0 * f64::EPSILON).clamp(1e-6, 1e-4);
                if !scaled.is_finite()
                    || ticks < 1.0
                    || ticks >= qf
                    || (scaled - ticks).abs() > q_tol
                {
                    return false;
                }
            }
            if model.drained[t] || !model.is_statically_eligible(u, t) {
                return false;
            }
            for &(prev_t, _) in &parts[..i] {
                if prev_t == t {
                    return false;
                }
            }
            if let Some(lbl) = same_label {
                let Some(cur) = model.target_labels[t].get(lbl).map(ToString::to_string) else {
                    return false;
                };
                match &first_lbl {
                    None => first_lbl = Some(cur),
                    Some(exp) if exp != &cur => return false,
                    _ => {}
                }
            }
            if !self.fast_can_place_split_part(model, u, t) {
                return false;
            }
            sum_f += f;
            picked_targets.push(t);
        }
        if (sum_f - 1.0).abs() > 1e-6 {
            return false;
        }
        if !self.split_set_satisfies_min_scopes(model, u, &picked_targets) {
            return false;
        }

        // Intra-split coupled checks: Spread.max_per_scope, Colocate, MaxChurn move counts.
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    bucket_units,
                    location_key: Some(_),
                    target_location_id,
                    max_per_scope: Some(max_s),
                    scope_dense_idx,
                    num_locs,
                    ..
                } => {
                    if let Some(bid) = unit_bucket_id[u] {
                        for (i, &(t, _)) in parts.iter().enumerate() {
                            let Some(loc_id) = target_location_id[t] else {
                                continue;
                            };
                            if parts[..i]
                                .iter()
                                .any(|&(pt, _)| target_location_id[pt] == Some(loc_id))
                            {
                                continue;
                            }
                            let added = parts
                                .iter()
                                .filter(|&&(pt, _)| target_location_id[pt] == Some(loc_id))
                                .count();
                            let existing = self.spread_scope_count(
                                *scope_dense_idx,
                                *num_locs,
                                bucket_units,
                                target_location_id,
                                bid,
                                loc_id,
                            );
                            if existing + added > *max_s {
                                return false;
                            }
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    unit_bucket_id,
                    target_agreed_id,
                    target_within_id,
                    ..
                } => {
                    if unit_bucket_id[u].is_some() {
                        for (i, &(t1, _)) in parts.iter().enumerate() {
                            let Some(w1) = target_within_id[t1] else {
                                continue;
                            };
                            let Some(a1) = target_agreed_id[t1] else {
                                return false;
                            };
                            for &(t2, _) in &parts[i + 1..] {
                                if target_within_id[t2] == Some(w1)
                                    && target_agreed_id[t2] != Some(a1)
                                {
                                    return false;
                                }
                            }
                        }
                    }
                }
                CompiledConstraint::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                    ..
                } => {
                    if let Some(init_t) = model.initial_assignment[u] {
                        if let Some(max_total) = max_total_moves
                            && self.total_moves + 1 > *max_total
                        {
                            return false;
                        }
                        if let Some(max_per_t) = max_moves_per_target {
                            if self.outgoing_moves[init_t] + 1 > *max_per_t {
                                return false;
                            }
                            for &(t, _) in parts {
                                if t != init_t && self.incoming_moves[t] + 1 > *max_per_t {
                                    return false;
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Exact resource-space checks: min_fraction, min_amount, unscoped/scoped/transient
        // Capacity, MaxChurn.max_moved_resource, and coupled hard Quotas.
        self.parts_satisfy_hard_resources(model, u, parts)
    }

    /// Finds the best feasible split of splittable unit `u` across `2..=max_parts` targets
    /// using balanced water-filling (or integer-tick water-filling when `quantum_denominator`
    /// is set) without mutating state. Respects `max_moved_resource` churn floors upfront by
    /// pinning the unit's initial target with `min_stay_frac` when needed, enforces all
    /// placement constraints (`Spread`, `Colocate`, `Depend`, `MaxDistinctGroups`), and
    /// searches non-prefix compatible subsets without cloning candidate score vectors.
    /// Returns `Some((parts, tier_deltas))`.
    pub fn find_best_split(&self, model: &CompiledModel, u: usize) -> Option<SplitCandidate> {
        if !model.splittable[u] {
            return None;
        }
        let sp = model.unit_split[u].as_ref();
        let max_parts = sp.and_then(|s| s.max_parts).unwrap_or(usize::MAX);
        let quantum_denom = sp.and_then(|s| s.quantum_denominator);
        if max_parts < 2 {
            return None;
        }
        if let Some(q) = quantum_denom
            && q < 2
        {
            return None;
        }
        let same_label = sp.and_then(|s| s.same_label.as_deref());

        // Check whether `u` participates in any constraint that can create pairwise conflicts
        // between its own split parts (`Spread` with `max_per_scope`/`min_scopes` or `Colocate`).
        let mut has_part_conflicts = false;
        let mut has_min_scopes = false;
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    max_per_scope,
                    min_scopes,
                    ..
                } if unit_bucket_id[u].is_some() => {
                    if max_per_scope.is_some() {
                        has_part_conflicts = true;
                    }
                    if min_scopes.is_some_and(|m| m >= 1) {
                        has_min_scopes = true;
                    }
                }
                CompiledConstraint::Colocate {
                    unit_bucket_id,
                    location_key,
                    within_key,
                    ..
                } if unit_bucket_id[u].is_some() => {
                    if location_key.is_none() && within_key.is_none() {
                        // Global target-level Colocate forbids splitting across >= 2 distinct targets.
                        return None;
                    }
                    has_part_conflicts = true;
                }
                _ => {}
            }
        }

        // Check move-count limits and compute the minimum fraction that must remain on `init_t`
        // to satisfy every `max_moved_resource` churn budget.
        let init_target = model.initial_assignment[u];
        let mut min_stay_frac = 0.0_f64;
        let mut pin_init = false;
        if let Some(init_t) = init_target {
            let mut max_moved_frac = 1.0_f64;
            for &ci in &model.churn_constraints {
                if let CompiledConstraint::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                    max_moved_resource,
                    ..
                } = &model.constraints[ci]
                {
                    if let Some(mt) = max_total_moves
                        && self.total_moves + 1 > *mt
                    {
                        return None;
                    }
                    if let Some(mpt) = max_moves_per_target
                        && self.outgoing_moves[init_t] + 1 > *mpt
                    {
                        return None;
                    }
                    if let Some((ri, _, max_abs)) = max_moved_resource {
                        let dem = model.demand_on(u, init_t, *ri);
                        if dem > EPSILON {
                            let rem = (*max_abs - self.moved_resource[*ri]).max(0.0);
                            if rem + EPSILON < dem {
                                pin_init = true;
                                max_moved_frac = max_moved_frac.min((rem / dem).clamp(0.0, 1.0));
                            }
                        }
                    }
                }
            }
            min_stay_frac = (1.0 - max_moved_frac).max(0.0);
            if min_stay_frac >= 1.0 - EPSILON {
                return None;
            }
        }

        // Partition eligible targets by `same_label` value (or a single cohort if `None`).
        let mut cohorts: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for &t in model.eligible_targets_for(u) {
            let key = match same_label {
                Some(lk) => match model.target_labels[t].get(lk) {
                    Some(v) => v.to_string(),
                    None => continue,
                },
                None => String::new(),
            };
            cohorts.entry(key).or_default().push(t);
        }

        let nt = model.num_tiers();
        let mut best_parts: Option<Vec<(usize, f64)>> = None;
        let mut best_score: Option<Vec<f64>> = None;

        for targets in cohorts.values() {
            // Compute per-target `(t, cap_frac, floor_frac, per_frac_score)` using exact
            // `min_frac_on` and exact resource-space tick bounds when quantized.
            let mut cands: Vec<(usize, f64, f64, Vec<f64>)> = Vec::new();
            for &t in targets {
                if let Some(init_t) = init_target
                    && t != init_t
                    && model.churn_constraints.iter().any(|&ci| {
                        matches!(
                            &model.constraints[ci],
                            CompiledConstraint::MaxChurn {
                                max_moves_per_target: Some(mpt),
                                ..
                            } if self.incoming_moves[t] + 1 > *mpt
                        )
                    })
                {
                    continue;
                }
                let mut mf = self.max_feasible_fraction(model, u, t);
                if mf <= EPSILON {
                    continue;
                }
                let mut t_floor = sp.map_or(0.0, |s| s.min_frac_on(model, u, t));
                if pin_init && init_target == Some(t) {
                    t_floor = t_floor.max(min_stay_frac);
                }
                if !t_floor.is_finite() || t_floor >= 1.0 - EPSILON {
                    continue;
                }
                if let Some(q) = quantum_denom {
                    let qf = q as f64;
                    let q_u64 = q as u64;
                    let tick_eps = (qf * 64.0 * f64::EPSILON).clamp(EPSILON, 1e-4);
                    let mut hi_t = ((mf * qf + tick_eps).floor().max(0.0) as u64).min(q_u64 - 1);
                    while hi_t > 0
                        && !self.single_part_satisfies_hard_resources(
                            model,
                            u,
                            t,
                            (hi_t as f64) / qf,
                        )
                    {
                        hi_t -= 1;
                    }
                    let mut lo_t = (t_floor * qf - tick_eps).ceil().max(1.0) as u64;
                    while lo_t <= hi_t
                        && !self.single_part_satisfies_min_bounds(
                            model,
                            u,
                            t,
                            (lo_t as f64) / qf,
                            pin_init,
                        )
                    {
                        lo_t += 1;
                    }
                    if lo_t > hi_t || lo_t >= q_u64 {
                        continue;
                    }
                    mf = (hi_t as f64) / qf;
                    t_floor = (lo_t as f64) / qf;
                } else if mf + 1e-12 < t_floor.max(1e-9) {
                    continue;
                }
                if !self.fast_can_place_split_part(model, u, t) {
                    continue;
                }
                let mut d = vec![0.0; nt];
                self.delta_place_part_separable(model, u, t, mf.min(0.5), &mut d);
                let scale = mf.clamp(1e-9, 0.5);
                for v in &mut d {
                    *v /= scale;
                }
                cands.push((t, mf, t_floor, d));
            }
            if cands.len() < 2 {
                continue;
            }

            // If churn requires keeping `min_stay_frac` on `init_t`, pin `init_t` at index 0.
            if pin_init {
                let init_t = init_target.unwrap();
                let Some(pos) = cands.iter().position(|c| c.0 == init_t) else {
                    continue;
                };
                cands.swap(0, pos);
                cands[1..].sort_by(|a, b| {
                    cmp_dense_lex_total(&a.3, &b.3)
                        .then_with(|| b.1.total_cmp(&a.1))
                        .then_with(|| a.0.cmp(&b.0))
                });
            } else {
                // Strictly transitive sort: best per-fraction tier score, then larger capacity, then id.
                cands.sort_by(|a, b| {
                    cmp_dense_lex_total(&a.3, &b.3)
                        .then_with(|| b.1.total_cmp(&a.1))
                        .then_with(|| a.0.cmp(&b.0))
                });
            }

            let max_k = cands.len().min(max_parts);
            let min_other_floor = if pin_init {
                cands[1..]
                    .iter()
                    .map(|c| c.2)
                    .fold(f64::INFINITY, f64::min)
            } else {
                cands.iter().map(|c| c.2).fold(f64::INFINITY, f64::min)
            };
            let max_k_by_min = if min_other_floor > EPSILON {
                if pin_init {
                    1 + ((1.0 - cands[0].2 + EPSILON).max(0.0) / min_other_floor).floor() as usize
                } else {
                    ((1.0 + EPSILON) / min_other_floor).floor() as usize
                }
            } else {
                max_k
            };
            let max_k_by_quantum = quantum_denom.map_or(usize::MAX, |q| q as usize);
            let upper_k = max_k.min(max_k_by_min).min(max_k_by_quantum);
            if upper_k < 2 {
                continue;
            }

            let may_have_coupled = model.has_hard_quotas || model.has_scoped_capacity;
            let has_hetero_floors = cands
                .windows(2)
                .any(|w| (w[0].2 - w[1].2).abs() > EPSILON);

            // Zero-clone index-based allocator: picks compatible candidate indices without
            // copying `cands` or its score vectors.
            let try_allocate = |cands: &[(usize, f64, f64, Vec<f64>)],
                                upper_k: usize|
             -> Option<Vec<(usize, f64)>> {
                let mut picked_idx: Vec<usize> = Vec::with_capacity(upper_k);
                let mut picked_targets: Vec<usize> = Vec::with_capacity(upper_k);
                let mut caps: Vec<f64> = Vec::with_capacity(upper_k);
                let mut floors: Vec<f64> = Vec::with_capacity(upper_k);
                let mut rows_a: Vec<f64> = Vec::new();
                let mut rows_b: Vec<f64> = Vec::new();
                let mut pruned_targets: Vec<usize> = Vec::new();

                let mut try_from_indices = |indices: &[usize],
                                            targets_buf: &[usize],
                                            caps: &mut Vec<f64>,
                                            floors: &mut Vec<f64>|
                 -> Option<Vec<(usize, f64)>> {
                    let lim = indices.len().min(upper_k);
                    for k in 2..=lim {
                        if has_min_scopes
                            && !self.split_set_satisfies_min_scopes(model, u, &targets_buf[..k])
                        {
                            continue;
                        }
                        caps.clear();
                        floors.clear();
                        for &ci in &indices[..k] {
                            caps.push(cands[ci].1);
                            floors.push(cands[ci].2);
                        }
                        let fracs_opt = if may_have_coupled {
                            self.collect_coupled_rows(
                                model,
                                u,
                                &targets_buf[..k],
                                &mut rows_a,
                                &mut rows_b,
                            );
                            if rows_b.is_empty() {
                                allocate_split_fractions(caps, floors, quantum_denom)
                            } else {
                                allocate_split_fractions_coupled(
                                    caps,
                                    floors,
                                    &rows_a,
                                    &rows_b,
                                    quantum_denom,
                                )
                            }
                        } else {
                            allocate_split_fractions(caps, floors, quantum_denom)
                        };
                        if let Some(fracs) = fracs_opt {
                            let mut parts: Vec<(usize, f64)> = Vec::with_capacity(k);
                            let mut sum_kept = 0.0;
                            for (pos, &ci) in indices[..k].iter().enumerate() {
                                let f = fracs[pos];
                                if f > EPSILON {
                                    parts.push((cands[ci].0, f));
                                    sum_kept += f;
                                }
                            }
                            if parts.len() < 2 || (sum_kept - 1.0).abs() > 1e-6 {
                                continue;
                            }
                            if parts.len() < k && has_min_scopes {
                                pruned_targets.clear();
                                pruned_targets.extend(parts.iter().map(|&(t, _)| t));
                                if !self.split_set_satisfies_min_scopes(model, u, &pruned_targets) {
                                    continue;
                                }
                            }
                            if !self.parts_satisfy_hard_resources(model, u, &parts) {
                                continue;
                            }
                            return Some(parts);
                        }
                    }
                    None
                };

                if !has_part_conflicts && !has_min_scopes {
                    // Fast path: no pairwise part conflicts or min_scopes; pure index range 0..upper_k.
                    for (i, cand) in cands.iter().enumerate().take(upper_k) {
                        picked_idx.push(i);
                        picked_targets.push(cand.0);
                    }
                    if let Some(parts) =
                        try_from_indices(&picked_idx, &picked_targets, &mut caps, &mut floors)
                    {
                        return Some(parts);
                    }
                    if !may_have_coupled && !has_hetero_floors {
                        return None;
                    }
                    // Coupled / heterogeneous-floor fallback: probe non-prefix pairs when early
                    // targets share a tight hard quota, scoped capacity, or have incompatible floors.
                    if pin_init {
                        let second_limit = cands.len().min(32);
                        for second in 1..second_limit {
                            picked_idx.clear();
                            picked_targets.clear();
                            picked_idx.push(0);
                            picked_targets.push(cands[0].0);
                            picked_idx.push(second);
                            picked_targets.push(cands[second].0);
                            for idx in (second + 1..cands.len()).chain(1..second) {
                                if picked_idx.len() >= upper_k {
                                    break;
                                }
                                picked_idx.push(idx);
                                picked_targets.push(cands[idx].0);
                            }
                            if let Some(parts) = try_from_indices(
                                &picked_idx,
                                &picked_targets,
                                &mut caps,
                                &mut floors,
                            ) {
                                return Some(parts);
                            }
                        }
                    } else {
                        let pair_limit = cands.len().min(16);
                        for i in 0..pair_limit {
                            for j in (i + 1)..pair_limit {
                                if i == 0 && j == 1 {
                                    continue;
                                }
                                picked_idx.clear();
                                picked_targets.clear();
                                picked_idx.push(i);
                                picked_targets.push(cands[i].0);
                                picked_idx.push(j);
                                picked_targets.push(cands[j].0);
                                for (idx, cand) in cands.iter().enumerate() {
                                    if picked_idx.len() >= upper_k {
                                        break;
                                    }
                                    if idx != i && idx != j {
                                        picked_idx.push(idx);
                                        picked_targets.push(cand.0);
                                    }
                                }
                                if let Some(parts) = try_from_indices(
                                    &picked_idx,
                                    &picked_targets,
                                    &mut caps,
                                    &mut floors,
                                ) {
                                    return Some(parts);
                                }
                            }
                        }
                    }
                    return None;
                }

                // General path: greedily assemble mutually compatible non-prefix index subsets,
                // wrapping around `0..start` so earlier compatible partitions are never missed.
                // When `has_min_scopes` is active and the first pass finds no feasible subset,
                // run a scope-diversified pass prioritizing candidates in unseen `Spread` scopes.
                let adds_new_min_scope = |cand_t: usize, picked: &[usize]| -> bool {
                    for &ci in &model.non_quota_constraints {
                        if let CompiledConstraint::Spread {
                            unit_bucket_id,
                            target_location_id,
                            min_scopes: Some(min_s),
                            ..
                        } = &model.constraints[ci]
                            && *min_s >= 1
                            && unit_bucket_id[u].is_some()
                            && let Some(cand_loc) = target_location_id[cand_t]
                            && !picked
                                .iter()
                                .any(|&pt| target_location_id[pt] == Some(cand_loc))
                        {
                            return true;
                        }
                    }
                    false
                };

                let passes: &[bool] = if has_min_scopes {
                    &[false, true]
                } else {
                    &[false]
                };

                for &diversify in passes {
                    if pin_init {
                        let second_limit = cands.len().min(32);
                        for second in 1..second_limit {
                            picked_idx.clear();
                            picked_targets.clear();
                            picked_idx.push(0);
                            picked_targets.push(cands[0].0);
                            if !self.split_target_compatible_with_picked(
                                model,
                                u,
                                cands[second].0,
                                &picked_targets,
                            ) {
                                continue;
                            }
                            picked_idx.push(second);
                            picked_targets.push(cands[second].0);
                            if diversify {
                                for idx in (second + 1..cands.len()).chain(1..second) {
                                    if picked_idx.len() >= upper_k {
                                        break;
                                    }
                                    let cand_t = cands[idx].0;
                                    if adds_new_min_scope(cand_t, &picked_targets)
                                        && self.split_target_compatible_with_picked(
                                            model,
                                            u,
                                            cand_t,
                                            &picked_targets,
                                        )
                                    {
                                        picked_idx.push(idx);
                                        picked_targets.push(cand_t);
                                    }
                                }
                            }
                            for idx in (second + 1..cands.len()).chain(1..second) {
                                if picked_idx.len() >= upper_k {
                                    break;
                                }
                                if diversify && picked_idx.contains(&idx) {
                                    continue;
                                }
                                let cand_t = cands[idx].0;
                                if self.split_target_compatible_with_picked(
                                    model,
                                    u,
                                    cand_t,
                                    &picked_targets,
                                ) {
                                    picked_idx.push(idx);
                                    picked_targets.push(cand_t);
                                }
                            }
                            if picked_idx.len() >= 2
                                && let Some(parts) = try_from_indices(
                                    &picked_idx,
                                    &picked_targets,
                                    &mut caps,
                                    &mut floors,
                                )
                            {
                                return Some(parts);
                            }
                        }
                    } else {
                        let start_limit = cands.len().min(32);
                        for start in 0..start_limit {
                            picked_idx.clear();
                            picked_targets.clear();
                            picked_idx.push(start);
                            picked_targets.push(cands[start].0);
                            if diversify {
                                for idx in (start + 1..cands.len()).chain(0..start) {
                                    if picked_idx.len() >= upper_k {
                                        break;
                                    }
                                    let cand_t = cands[idx].0;
                                    if adds_new_min_scope(cand_t, &picked_targets)
                                        && self.split_target_compatible_with_picked(
                                            model,
                                            u,
                                            cand_t,
                                            &picked_targets,
                                        )
                                    {
                                        picked_idx.push(idx);
                                        picked_targets.push(cand_t);
                                    }
                                }
                            }
                            for idx in (start + 1..cands.len()).chain(0..start) {
                                if picked_idx.len() >= upper_k {
                                    break;
                                }
                                if diversify && picked_idx.contains(&idx) {
                                    continue;
                                }
                                let cand_t = cands[idx].0;
                                if self.split_target_compatible_with_picked(
                                    model,
                                    u,
                                    cand_t,
                                    &picked_targets,
                                ) {
                                    picked_idx.push(idx);
                                    picked_targets.push(cand_t);
                                }
                            }
                            if picked_idx.len() >= 2
                                && let Some(parts) = try_from_indices(
                                    &picked_idx,
                                    &picked_targets,
                                    &mut caps,
                                    &mut floors,
                                )
                            {
                                return Some(parts);
                            }
                        }
                    }
                }
                None
            };

            let mut chosen = try_allocate(&cands, upper_k);

            // Fallback: if score-sorted order didn't yield a feasible subset, sort by descending
            // `mf` (keeping `init_t` pinned at index 0 when required by churn).
            if chosen.is_none() {
                if pin_init {
                    cands[1..].sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                } else {
                    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                }
                chosen = try_allocate(&cands, upper_k);
            }
            if chosen.is_none() && has_hetero_floors {
                if pin_init {
                    cands[1..].sort_by(|a, b| {
                        a.2.total_cmp(&b.2)
                            .then_with(|| b.1.total_cmp(&a.1))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                } else {
                    cands.sort_by(|a, b| {
                        a.2.total_cmp(&b.2)
                            .then_with(|| b.1.total_cmp(&a.1))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                }
                chosen = try_allocate(&cands, upper_k);
            }

            if let Some(parts) = chosen {
                // Evaluate exact joint incremental score of this cohort's split (accumulating
                // shared soft `QuotaOverage` across all parts together).
                let mut total_delta = vec![0.0; nt];
                self.delta_place_split_separable(model, u, &parts, &mut total_delta);
                let is_better = match &best_score {
                    None => true,
                    Some(bs) => cmp_dense_lex(&total_delta, bs) == Ordering::Less,
                };
                if is_better {
                    best_score = Some(total_delta);
                    best_parts = Some(parts);
                }
            }
        }

        best_parts.zip(best_score)
    }

    /// Attempts to place splittable unit `u` across `2..=max_parts` targets using balanced
    /// water-filling, respecting `min_fraction`, `min_amount`, `same_label`, hard capacities,
    /// hard quotas, and churn limits. Returns `Some(parts)` if placed.
    pub fn try_place_splittable(
        &mut self,
        model: &CompiledModel,
        u: usize,
    ) -> Option<Vec<(usize, f64)>> {
        let (parts, _) = self.find_best_split(model, u)?;
        self.place_split(model, u, parts.clone());
        Some(parts)
    }

    pub fn unplace(&mut self, model: &CompiledModel, u: usize) -> Option<usize> {
        let t = self.unit_to_target[u].take()?;
        self.target_unit_count[t] -= 1;
        let nr = model.num_resources();
        let moved_in = model.initial_assignment[u] != Some(t);
        let target_empty = self.target_unit_count[t] == 0;
        for r in 0..nr {
            let slot = t * nr + r;
            if target_empty {
                self.target_used[slot] = 0.0;
                self.target_transient_incoming[slot] = 0.0;
            } else {
                let d = model.demand_on(u, t, r);
                self.target_used[slot] -= d;
                clamp_tiny_neg(&mut self.target_used[slot]);
                if moved_in {
                    self.target_transient_incoming[slot] -= d;
                    clamp_tiny_neg(&mut self.target_transient_incoming[slot]);
                }
            }
        }
        if model.has_scoped_capacity {
            self.update_scoped_capacity(model, u, t, 1.0, false);
        }

        if let Some(init_t) = model.initial_assignment[u]
            && init_t != t
        {
            self.total_moves -= 1;
            self.outgoing_moves[init_t] -= 1;
            self.incoming_moves[t] -= 1;
            if self.total_moves == 0 {
                self.moved_resource.fill(0.0);
            } else {
                for (r, slot) in self.moved_resource.iter_mut().enumerate().take(nr) {
                    *slot -= model.demand_on(u, init_t, r);
                    clamp_tiny_neg(slot);
                }
            }
        }

        if model.num_quotas > 0 {
            model.for_each_matching_quota(u, t, |quota_idx, resource_idx, _, _| {
                let dec = match resource_idx {
                    Some(ri) => model.demand_on(u, t, ri),
                    None => 1.0,
                };
                self.quota_used[quota_idx] -= dec;
                clamp_tiny_neg(&mut self.quota_used[quota_idx]);
            });
        }
        if !model.depend_table_sizes.is_empty()
            || !model.distinct_group_table_sizes.is_empty()
            || !model.colocate_table_sizes.is_empty()
            || model.has_spread_occupancy_tables
        {
            self.update_occupancy_tables(model, u, t, false);
        }

        self.add_separable_deltas(model, u, t, -1.0);
        Some(t)
    }

    /// Zero-allocation fast feasibility check for placing unassigned `u` onto `t`
    /// (assumes `t` is already statically eligible via `model.eligible_targets_for(u)`).
    pub fn fast_can_place(&self, model: &CompiledModel, u: usize, t: usize) -> bool {
        self.fast_can_place_inner(model, u, t, true)
    }

    /// Like [`Self::fast_can_place`], but defers `Depend` provider-presence checks to a final
    /// [`Self::depend_all_ok`] check once all units are placed (needed by exact DFS search).
    pub fn fast_can_place_defer_depend(&self, model: &CompiledModel, u: usize, t: usize) -> bool {
        self.fast_can_place_inner(model, u, t, false)
    }

    #[inline]
    fn fast_can_place_inner(
        &self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        check_depend: bool,
    ) -> bool {
        let nr = model.num_resources();
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Capacity {
                    resource_idx,
                    transient,
                    target_limits,
                    scoped_cap_idx,
                    target_scope_id,
                    unit_init_scope_id,
                    scope_limits,
                    scope_transient_base,
                    ..
                } => {
                    let dem = model.demand_on(u, t, *resource_idx);
                    if dem <= 0.0 {
                        continue;
                    }
                    if let Some(sc_idx) = scoped_cap_idx {
                        if let Some(sid) = target_scope_id[t] {
                            let lim = scope_limits[sid];
                            if self.scoped_cap_used[*sc_idx][sid] + dem > lim + EPSILON {
                                return false;
                            }
                            if *transient
                                && unit_init_scope_id[u] != Some(sid)
                                && scope_transient_base[sid]
                                    + self.scoped_cap_transient_incoming[*sc_idx][sid]
                                    + dem
                                    > lim + EPSILON
                            {
                                return false;
                            }
                        }
                    } else {
                        let slot = t * nr + *resource_idx;
                        if self.target_used[slot] + dem > target_limits[t] + EPSILON {
                            return false;
                        }
                        if *transient
                            && model.initial_assignment[u] != Some(t)
                            && model.target_transient_base[slot]
                                + self.target_transient_incoming[slot]
                                + dem
                                > target_limits[t] + EPSILON
                        {
                            return false;
                        }
                    }
                }
                CompiledConstraint::Quota { .. } => {}
                CompiledConstraint::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                    max_moved_resource,
                } => {
                    if let Some(init_t) = model.initial_assignment[u]
                        && init_t != t
                    {
                        if let Some(max_total) = max_total_moves
                            && self.total_moves + 1 > *max_total
                        {
                            return false;
                        }
                        if let Some(max_per_t) = max_moves_per_target
                            && (self.outgoing_moves[init_t] + 1 > *max_per_t
                                || self.incoming_moves[t] + 1 > *max_per_t)
                        {
                            return false;
                        }
                        if let Some((ri, _, max_abs)) = max_moved_resource
                            && self.moved_resource[*ri] + model.demand_on(u, init_t, *ri)
                                > *max_abs + EPSILON
                        {
                            return false;
                        }
                    }
                }
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    bucket_units,
                    max_per_target,
                    location_key,
                    target_location_id,
                    max_per_scope,
                    min_scopes,
                    target_dense_idx,
                    target_sparse_idx,
                    scope_dense_idx,
                    num_locs,
                    ..
                } => {
                    let Some(bid) = unit_bucket_id[u] else {
                        continue;
                    };
                    let members = &bucket_units[bid];
                    if let Some(max_t) = max_per_target {
                        let existing = self.spread_target_count(
                            model.num_targets(),
                            *target_dense_idx,
                            *target_sparse_idx,
                            bucket_units,
                            bid,
                            t,
                        );
                        if existing + 1 > *max_t {
                            return false;
                        }
                    }
                    if let (Some(_), Some(max_s)) = (location_key, max_per_scope)
                        && let Some(loc_id) = target_location_id[t]
                    {
                        let existing = self.spread_scope_count(
                            *scope_dense_idx,
                            *num_locs,
                            bucket_units,
                            target_location_id,
                            bid,
                            loc_id,
                        );
                        if existing + 1 > *max_s {
                            return false;
                        }
                    }
                    if let Some(min_s) = min_scopes
                        && *min_s >= 1
                    {
                        if let Some(sd_idx) = scope_dense_idx
                            && !model.has_splittable_units
                        {
                            let adds_new = target_location_id[t].is_some_and(|loc_id| {
                                self.spread_scope_counts[*sd_idx][bid * *num_locs + loc_id] == 0
                            });
                            let distinct =
                                self.spread_distinct_scopes[*sd_idx][bid] + usize::from(adds_new);
                            let placed_others = self.spread_placed_parts[*sd_idx][bid];
                            let remaining_unplaced =
                                members.len().saturating_sub(placed_others + 1);
                            if distinct.saturating_add(remaining_unplaced) < *min_s {
                                return false;
                            }
                        } else {
                            let mut seen_locs: [usize; 16] = [usize::MAX; 16];
                            let mut distinct = 0usize;
                            if let Some(cand_loc) = target_location_id[t] {
                                seen_locs[0] = cand_loc;
                                distinct = 1;
                            }
                            let mut extra_locs: Vec<usize> = Vec::new();
                            let mut remaining_unplaced = 0usize;
                            for &other_u in members {
                                if other_u == u {
                                    continue;
                                }
                                if self.is_unit_placed(other_u) {
                                    self.for_each_unit_target(other_u, |ot| {
                                        if let Some(lid) = target_location_id[ot] {
                                            let already = if distinct <= 16 {
                                                seen_locs[..distinct].contains(&lid)
                                            } else {
                                                seen_locs.contains(&lid)
                                                    || extra_locs.contains(&lid)
                                            };
                                            if !already {
                                                if distinct < 16 {
                                                    seen_locs[distinct] = lid;
                                                } else {
                                                    extra_locs.push(lid);
                                                }
                                                distinct += 1;
                                            }
                                        }
                                    });
                                } else {
                                    remaining_unplaced = remaining_unplaced.saturating_add(
                                        unplaced_member_max_scopes(model, other_u, *min_s),
                                    );
                                }
                            }
                            if distinct.saturating_add(remaining_unplaced) < *min_s {
                                return false;
                            }
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    colocate_idx,
                    unit_bucket_id,
                    bucket_units,
                    target_agreed_id,
                    target_within_id,
                    num_within,
                    ..
                } => {
                    let Some(bid) = unit_bucket_id[u] else {
                        continue;
                    };
                    let Some(wid) = target_within_id[t] else {
                        continue;
                    };
                    let Some(agreed) = target_agreed_id[t] else {
                        return false;
                    };
                    if let Some(c_idx) = colocate_idx {
                        if !self.colocate_slots[*c_idx][bid * *num_within + wid].allows(agreed) {
                            return false;
                        }
                    } else {
                        let mut ok = true;
                        for &other_u in &bucket_units[bid] {
                            self.for_each_unit_target(other_u, |other_t| {
                                if target_within_id[other_t] == Some(wid)
                                    && target_agreed_id[other_t].is_some_and(|oa| oa != agreed)
                                {
                                    ok = false;
                                }
                            });
                            if !ok {
                                return false;
                            }
                        }
                    }
                }
                CompiledConstraint::Depend {
                    depend_idx,
                    unit_group_id,
                    target_scope_id,
                    num_scopes,
                    deps_of,
                    is_dep_holder,
                    ..
                } => {
                    if let Some(g) = unit_group_id[u]
                        && is_dep_holder[g]
                    {
                        let Some(s) = target_scope_id[t] else {
                            return false;
                        };
                        if check_depend && !deps_of[g].is_empty() {
                            let counts = &self.depend_counts[*depend_idx];
                            for &dep_g in &deps_of[g] {
                                if counts[dep_g * *num_scopes + s] == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }
                CompiledConstraint::MaxDistinctGroups {
                    distinct_idx,
                    unit_group_id,
                    target_loc_id,
                    num_groups,
                    max_distinct,
                    ..
                } => {
                    if let (Some(g), Some(loc)) = (unit_group_id[u], target_loc_id[t])
                        && self.distinct_group_counts[*distinct_idx][loc * *num_groups + g] == 0
                        && self.distinct_groups_in_scope[*distinct_idx][loc] + 1 > *max_distinct
                    {
                        return false;
                    }
                }
                CompiledConstraint::Drain { .. } => {}
            }
        }
        !model.has_hard_quotas
            || model.for_each_matching_quota_while(u, t, |quota_idx, resource_idx, limit, soft| {
                if !soft {
                    let inc = match resource_idx {
                        Some(ri) => model.demand_on(u, t, ri),
                        None => 1.0,
                    };
                    if self.quota_used[quota_idx] + inc > limit + EPSILON {
                        return false;
                    }
                }
                true
            })
    }

    /// Checks whether moving already-unplaced `u` out of `from_t` to `to_t` would leave any
    /// dependent group without its required provider in `from_t`'s scope.
    pub fn can_leave_scope(
        &self,
        model: &CompiledModel,
        u: usize,
        from_t: usize,
        to_t: usize,
    ) -> bool {
        debug_assert!(
            !self.is_unit_placed(u),
            "can_leave_scope must be called after unplacing unit {u}"
        );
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
                && let Some(from_s) = target_scope_id[from_t]
                && target_scope_id[to_t] != Some(from_s)
            {
                let counts = &self.depend_counts[*depend_idx];
                if counts[g * *num_scopes + from_s] == 0 {
                    for &dep_holder in &rev_deps_of[g] {
                        if counts[dep_holder * *num_scopes + from_s] > 0 {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Returns true if all `Depend` constraints are currently satisfied across all scopes.
    pub fn depend_all_ok(&self, model: &CompiledModel) -> bool {
        if self.depend_missing_scope > 0 {
            return false;
        }
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Depend {
                depend_idx,
                num_scopes,
                deps_of,
                ..
            } = &model.constraints[ci]
            {
                let counts = &self.depend_counts[*depend_idx];
                for (g, deps) in deps_of.iter().enumerate() {
                    if deps.is_empty() {
                        continue;
                    }
                    for s in 0..*num_scopes {
                        if counts[g * *num_scopes + s] > 0 {
                            for &dep_g in deps {
                                if counts[dep_g * *num_scopes + s] == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Read-only check of whether placing unplaced `u` onto `t` leaves all `Depend` constraints
    /// satisfied across every scope (both `u`'s outgoing dependencies and any already-placed
    /// dependent groups that require `u` as a provider).
    pub(crate) fn depend_ok_if_placed(&self, model: &CompiledModel, u: usize, t: usize) -> bool {
        debug_assert!(
            !self.is_unit_placed(u),
            "depend_ok_if_placed must be called while unit {u} is unplaced"
        );
        if self.depend_missing_scope > 0 {
            return false;
        }
        for &ci in &model.non_quota_constraints {
            if let CompiledConstraint::Depend {
                depend_idx,
                unit_group_id,
                target_scope_id,
                num_scopes,
                deps_of,
                is_dep_holder,
                ..
            } = &model.constraints[ci]
            {
                let u_g = unit_group_id[u];
                let t_s = target_scope_id[t];
                if let Some(ug) = u_g
                    && is_dep_holder[ug]
                    && t_s.is_none()
                {
                    return false;
                }
                let counts = &self.depend_counts[*depend_idx];
                let eff = |g: usize, s: usize| -> u32 {
                    counts[g * *num_scopes + s]
                        + u32::from(u_g == Some(g) && t_s == Some(s))
                };
                for (g, deps) in deps_of.iter().enumerate() {
                    if deps.is_empty() {
                        continue;
                    }
                    for s in 0..*num_scopes {
                        if eff(g, s) > 0 {
                            for &dep_g in deps {
                                if eff(dep_g, s) == 0 {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Detailed rejection reasons for placing `u` onto `t` (called only when building explanations).
    pub fn check_place(&self, model: &CompiledModel, u: usize, t: usize) -> Vec<String> {
        let mut reasons = model.static_rejection_reasons(u, t);
        let nr = model.num_resources();

        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Capacity {
                    resource_idx,
                    resource_name,
                    max_utilization,
                    max_absolute,
                    scope_key,
                    transient,
                    target_limits,
                    scoped_cap_idx,
                    target_scope_id,
                    unit_init_scope_id,
                    scope_caps,
                    scope_limits,
                    scope_transient_base,
                } => {
                    let dem = model.demand_on(u, t, *resource_idx);
                    if dem <= 0.0 {
                        continue;
                    }
                    if let (Some(s_key), Some(sc_idx)) = (scope_key, scoped_cap_idx) {
                        if let Some(sid) = target_scope_id[t] {
                            let s_val = model.target_scopes[t]
                                .get(s_key)
                                .map(String::as_str)
                                .unwrap_or("");
                            let scope_used = self.scoped_cap_used[*sc_idx][sid] + dem;
                            let scope_cap = scope_caps[sid];
                            if let Some(max_u) = max_utilization {
                                let limit = scope_cap * max_u;
                                if scope_used > limit + EPSILON {
                                    reasons.push(format!(
                                        "scope capacity exceeded ({s_key}={s_val}, {resource_name}): {scope_used:.2} > {limit:.2}"
                                    ));
                                }
                            }
                            if let Some(max_a) = max_absolute
                                && scope_used > *max_a + EPSILON
                            {
                                reasons.push(format!(
                                    "scope absolute capacity exceeded ({s_key}={s_val}, {resource_name}): {scope_used:.2} > {max_a:.2}"
                                ));
                            }
                            if *transient && unit_init_scope_id[u] != Some(sid) {
                                let tr_used = scope_transient_base[sid]
                                    + self.scoped_cap_transient_incoming[*sc_idx][sid]
                                    + dem;
                                if tr_used > scope_limits[sid] + EPSILON {
                                    reasons.push(format!(
                                        "scope transient capacity exceeded ({s_key}={s_val}, {resource_name}): {tr_used:.2} > {:.2}",
                                        scope_limits[sid]
                                    ));
                                }
                            }
                        }
                    } else {
                        let slot = t * nr + *resource_idx;
                        let new_used = self.target_used[slot] + dem;
                        let cap = model.target_capacity[slot];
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
                            && new_used > *max_a + EPSILON
                        {
                            reasons.push(format!(
                                "capacity exceeded ({resource_name}): {new_used:.2} > {max_a:.2}"
                            ));
                        }
                        if *transient && model.initial_assignment[u] != Some(t) {
                            let tr_used = model.target_transient_base[slot]
                                + self.target_transient_incoming[slot]
                                + dem;
                            if tr_used > target_limits[t] + EPSILON {
                                reasons.push(format!(
                                    "transient capacity exceeded ({resource_name}): {tr_used:.2} > {:.2}",
                                    target_limits[t]
                                ));
                            }
                        }
                    }
                }
                CompiledConstraint::Quota { .. } => {}
                CompiledConstraint::Spread {
                    label,
                    unit_bucket,
                    unit_bucket_id,
                    bucket_units,
                    max_per_target,
                    location_key,
                    target_location,
                    target_location_id,
                    max_per_scope,
                    min_scopes,
                    target_dense_idx,
                    target_sparse_idx,
                    scope_dense_idx,
                    num_locs,
                } => {
                    let Some(ref bucket) = unit_bucket[u] else {
                        continue;
                    };
                    let Some(bid) = unit_bucket_id[u] else {
                        continue;
                    };
                    let members = &bucket_units[bid];
                    if let Some(max_t) = max_per_target {
                        let existing = self.spread_target_count(
                            model.num_targets(),
                            *target_dense_idx,
                            *target_sparse_idx,
                            bucket_units,
                            bid,
                            t,
                        );
                        if existing + 1 > *max_t {
                            reasons.push(format!(
                                "spread exceeded ({label}={bucket}): {} > max_per_target {max_t}",
                                existing + 1
                            ));
                        }
                    }
                    if let (Some(loc_key), Some(max_s)) = (location_key, max_per_scope)
                        && let Some(ref loc_val) = target_location[t]
                        && let Some(loc_id) = target_location_id[t]
                    {
                        let existing = self.spread_scope_count(
                            *scope_dense_idx,
                            *num_locs,
                            bucket_units,
                            target_location_id,
                            bid,
                            loc_id,
                        );
                        if existing + 1 > *max_s {
                            reasons.push(format!(
                                "scope spread exceeded ({label}={bucket} in {loc_key}={loc_val}): {} > max_per_scope {max_s}",
                                existing + 1
                            ));
                        }
                    }
                    if let Some(min_s) = min_scopes
                        && *min_s >= 1
                    {
                        let max_possible = if let Some(sd_idx) = scope_dense_idx
                            && !model.has_splittable_units
                        {
                            let adds_new = target_location_id[t].is_some_and(|loc_id| {
                                self.spread_scope_counts[*sd_idx][bid * *num_locs + loc_id] == 0
                            });
                            let distinct =
                                self.spread_distinct_scopes[*sd_idx][bid] + usize::from(adds_new);
                            let placed_others = self.spread_placed_parts[*sd_idx][bid];
                            let remaining_unplaced =
                                members.len().saturating_sub(placed_others + 1);
                            distinct.saturating_add(remaining_unplaced)
                        } else {
                            let mut seen = std::collections::HashSet::new();
                            if let Some(cand_loc) = target_location_id[t] {
                                seen.insert(cand_loc);
                            }
                            let mut remaining_unplaced = 0usize;
                            for &other_u in members {
                                if other_u == u {
                                    continue;
                                }
                                if self.is_unit_placed(other_u) {
                                    self.for_each_unit_target(other_u, |ot| {
                                        if let Some(lid) = target_location_id[ot] {
                                            seen.insert(lid);
                                        }
                                    });
                                } else {
                                    remaining_unplaced = remaining_unplaced.saturating_add(
                                        unplaced_member_max_scopes(model, other_u, *min_s),
                                    );
                                }
                            }
                            seen.len().saturating_add(remaining_unplaced)
                        };
                        if max_possible < *min_s {
                            if target_location_id[t].is_none() {
                                reasons.push(format!(
                                    "min_scopes violated ({label}={bucket}): target '{}' missing location ({max_possible} distinct scopes < min {min_s})",
                                    model.target_names[t]
                                ));
                            } else {
                                reasons.push(format!(
                                    "min_scopes violated ({label}={bucket}): {max_possible} distinct scopes < min {min_s}"
                                ));
                            }
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    label,
                    unit_bucket,
                    unit_bucket_id,
                    bucket_units,
                    location_key,
                    target_location,
                    within_key,
                    target_within,
                    target_within_id,
                    ..
                } => {
                    let Some(ref bucket) = unit_bucket[u] else {
                        continue;
                    };
                    let Some(bid) = unit_bucket_id[u] else {
                        continue;
                    };
                    let Some(wid) = target_within_id[t] else {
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
                    let within_suffix = match (within_key, target_within.get(t).and_then(|o| o.as_deref())) {
                        (Some(wk), Some(wv)) => format!(" within {wk}={wv}"),
                        _ => String::new(),
                    };
                    let mut violated = false;
                    for &other_u in &bucket_units[bid] {
                        self.for_each_unit_target(other_u, |other_t| {
                            if violated || target_within_id[other_t] != Some(wid) {
                                return;
                            }
                            if let Some(loc_key) = location_key {
                                if target_location[other_t].as_deref().is_some_and(|other_loc| {
                                    Some(other_loc) != target_location[t].as_deref()
                                }) {
                                    reasons.push(format!(
                                        "colocate violated ({label}={bucket}{within_suffix} must share {loc_key} {:?} with '{}')",
                                        target_location[other_t], model.unit_names[other_u]
                                    ));
                                    violated = true;
                                }
                            } else if other_t != t {
                                reasons.push(format!(
                                    "colocate violated ({label}={bucket}{within_suffix} must share target '{}' with '{}')",
                                    model.target_names[other_t], model.unit_names[other_u]
                                ));
                                violated = true;
                            }
                        });
                        if violated {
                            break;
                        }
                    }
                }
                CompiledConstraint::Depend {
                    depend_idx,
                    group_key,
                    scope_key,
                    unit_group_id,
                    target_scope_id,
                    num_scopes,
                    deps_of,
                    is_dep_holder,
                    ..
                } => {
                    if let Some(g) = unit_group_id[u]
                        && is_dep_holder[g]
                    {
                        match target_scope_id[t] {
                            None => reasons.push(format!(
                                "depend violated ({group_key}): target '{}' missing scope '{scope_key}'",
                                model.target_names[t]
                            )),
                            Some(s) => {
                                let counts = &self.depend_counts[*depend_idx];
                                for &dep_g in &deps_of[g] {
                                    if counts[dep_g * *num_scopes + s] == 0 {
                                        reasons.push(format!(
                                            "depend violated ({group_key} in {scope_key}): required dependency not present"
                                        ));
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                CompiledConstraint::MaxDistinctGroups {
                    distinct_idx,
                    group_key,
                    loc_name,
                    unit_group_id,
                    target_loc_id,
                    num_groups,
                    max_distinct,
                    ..
                } => {
                    if let (Some(g), Some(loc)) = (unit_group_id[u], target_loc_id[t])
                        && self.distinct_group_counts[*distinct_idx][loc * *num_groups + g] == 0
                    {
                        let new_distinct = self.distinct_groups_in_scope[*distinct_idx][loc] + 1;
                        if new_distinct > *max_distinct {
                            reasons.push(format!(
                                "max_distinct_groups exceeded ({group_key} in {loc_name}): {new_distinct} > max_distinct {max_distinct}"
                            ));
                        }
                    }
                }
                CompiledConstraint::Drain { .. } => {}
                CompiledConstraint::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                    max_moved_resource,
                } => {
                    if let Some(init_t) = model.initial_assignment[u]
                        && init_t != t
                    {
                        if let Some(max_total) = max_total_moves
                            && self.total_moves + 1 > *max_total
                        {
                            reasons.push(format!(
                                "max_churn exceeded: {} > max_total_moves {max_total}",
                                self.total_moves + 1
                            ));
                        }
                        if let Some(max_per_t) = max_moves_per_target {
                            if self.outgoing_moves[init_t] + 1 > *max_per_t {
                                reasons.push(format!(
                                    "max_churn exceeded on '{}': {} > max_moves_per_target {max_per_t}",
                                    model.target_names[init_t],
                                    self.outgoing_moves[init_t] + 1
                                ));
                            }
                            if self.incoming_moves[t] + 1 > *max_per_t {
                                reasons.push(format!(
                                    "max_churn exceeded on '{}': {} > max_moves_per_target {max_per_t}",
                                    model.target_names[t],
                                    self.incoming_moves[t] + 1
                                ));
                            }
                        }
                        if let Some((ri, r_name, max_abs)) = max_moved_resource {
                            let new_moved =
                                self.moved_resource[*ri] + model.demand_on(u, init_t, *ri);
                            if new_moved > *max_abs + EPSILON {
                                reasons.push(format!(
                                    "max_churn exceeded ({r_name}): {new_moved:.2} > max_moved_resource {max_abs:.2}"
                                ));
                            }
                        }
                    }
                }
            }
        }

        if model.num_quotas > 0 {
            let candidates = if model.has_quotas_by_unit
                && model.quotas_by_unit[u].len() <= model.quotas_by_target[t].len()
            {
                &model.quotas_by_unit[u]
            } else {
                &model.quotas_by_target[t]
            };
            for &ci in candidates {
                if let CompiledConstraint::Quota {
                    quota_idx,
                    label,
                    unit_mask,
                    target_mask,
                    resource_idx,
                    limit,
                    soft: false,
                } = &model.constraints[ci]
                    && unit_mask[u]
                    && target_mask[t]
                {
                    let inc = match resource_idx {
                        Some(ri) => model.demand_on(u, t, *ri),
                        None => 1.0,
                    };
                    let new_q = self.quota_used[*quota_idx] + inc;
                    if new_q > *limit + EPSILON {
                        reasons.push(format!("{label} exceeded: {new_q:.2} > {limit:.2}"));
                    }
                }
            }
        }

        reasons
    }

    /// Evaluates the exact dense tier score into `out` (length `model.num_tiers()`).
    /// Runs in $O(1)$ when all goals are separable, and $O(M)$ only for `Balance::Linear`/`Max`.
    pub fn evaluate_dense(&self, model: &CompiledModel, out: &mut [f64]) {
        out.copy_from_slice(&self.separable_scores);
        if !model.has_non_separable_goals {
            return;
        }
        let nr = model.num_resources();
        for g in &model.goals {
            match &g.kind {
                CompiledGoalKind::PeakQuotaUtilization => {
                    out[g.tier_idx] += self.peak_quota_utilization(model) * g.weight;
                }
                CompiledGoalKind::Balance {
                    resource_idx,
                    formula,
                } => {
                    let raw = match formula {
                        BalanceFormula::Squares | BalanceFormula::Concentrate => continue,
                        BalanceFormula::Max => {
                            let mut mx = 0.0_f64;
                            for t in 0..model.num_targets() {
                                if model.drained[t] {
                                    continue;
                                }
                                let cap = model.target_capacity[t * nr + *resource_idx];
                                if cap > 0.0 {
                                    mx = mx.max(self.target_used[t * nr + *resource_idx] / cap);
                                }
                            }
                            mx
                        }
                        BalanceFormula::Linear => {
                            let mut sum = 0.0_f64;
                            let mut cnt = 0usize;
                            for t in 0..model.num_targets() {
                                if model.drained[t] {
                                    continue;
                                }
                                let cap = model.target_capacity[t * nr + *resource_idx];
                                if cap > 0.0 {
                                    sum += self.target_used[t * nr + *resource_idx] / cap;
                                    cnt += 1;
                                }
                            }
                            if cnt == 0 {
                                0.0
                            } else {
                                let mean = sum / (cnt as f64);
                                let mut dev = 0.0_f64;
                                for t in 0..model.num_targets() {
                                    if model.drained[t] {
                                        continue;
                                    }
                                    let cap = model.target_capacity[t * nr + *resource_idx];
                                    if cap > 0.0 {
                                        dev += (self.target_used[t * nr + *resource_idx] / cap
                                            - mean)
                                            .abs();
                                    }
                                }
                                dev
                            }
                        }
                    };
                    out[g.tier_idx] += raw * g.weight;
                }
                _ => {}
            }
        }
    }

    /// Computes a tight per-tier floating-point rounding-error bound for `self` using ONLY the
    /// terms actually realized in the current assignment state (never unchosen/dominated options).
    ///
    /// Single-term exact goals with `weight == 1.0` (e.g. a single unit's `Affinity` or
    /// `FixedCost`) have `0.0` error bound so large exact binary64 scores (such as `1e13` vs
    /// `1e13 + 1.0`) are compared without artificial tolerance loss, while multi-term sums
    /// (such as `(-0.1) + (-0.2) + 0.3`) receive a tight `O(n * f64::EPSILON * sum_abs)` bound.
    pub fn evaluate_dense_err_bound(&self, model: &CompiledModel, err_out: &mut [f64]) {
        err_out.fill(0.0);
        let nr = model.num_resources();
        let nt = model.num_targets();
        let nu = model.num_units();

        // Track how many active goals contribute non-zero terms to each tier.
        let num_tiers = err_out.len();
        let mut tier_goal_hits = [0usize; 16];
        let mut tier_sum_abs = [0.0_f64; 16];
        let mut extra_hits: Vec<usize> = if num_tiers > 16 {
            vec![0; num_tiers]
        } else {
            Vec::new()
        };
        let mut extra_sum_abs: Vec<f64> = if num_tiers > 16 {
            vec![0.0; num_tiers]
        } else {
            Vec::new()
        };

        for g in &model.goals {
            if g.weight <= 0.0 || g.tier_idx >= num_tiers {
                continue;
            }
            let w = g.weight;
            let mut sum_abs = 0.0_f64;
            let mut n_terms: usize = 0;
            let mut has_inexact_op = (w - 1.0).abs() > 0.0;

            match &g.kind {
                CompiledGoalKind::Affinity => {
                    let has_scope_prefs = model.scope_pref_key_count > 0;
                    for u in 0..nu {
                        if let Some(t) = self.unit_to_target[u] {
                            let a = model.affinity_for(u, t);
                            if a != 0.0 {
                                sum_abs += (a * w).abs();
                                n_terms += 1;
                            }
                            if has_scope_prefs && !model.unit_scope_prefs[u].is_empty() {
                                let base = t * model.scope_pref_key_count;
                                let mut parts_abs = 0.0_f64;
                                let mut hits = 0usize;
                                let sparse = &model.unit_affinity_sparse[u];
                                if let Ok(idx) = sparse.binary_search_by_key(&t, |&(tid, _)| tid) {
                                    parts_abs += (sparse[idx].1 * w).abs();
                                    hits += 1;
                                }
                                for &(kid, vid, score) in &model.unit_scope_prefs[u] {
                                    if model.target_scope_pref_val[base + kid as usize] == vid {
                                        parts_abs += (score * w).abs();
                                        hits += 1;
                                    }
                                }
                                if hits > 1 {
                                    sum_abs += parts_abs;
                                    n_terms += hits;
                                    has_inexact_op = true;
                                }
                            }
                        } else if let Some(parts) = self.unit_splits.get(&u) {
                            for &(t, frac) in parts {
                                let a = model.affinity_for(u, t);
                                if a != 0.0 && frac != 0.0 {
                                    sum_abs += (a * frac * w).abs();
                                    n_terms += 1;
                                    has_inexact_op = true;
                                }
                                if has_scope_prefs
                                    && frac != 0.0
                                    && !model.unit_scope_prefs[u].is_empty()
                                {
                                    let base = t * model.scope_pref_key_count;
                                    let mut parts_abs = 0.0_f64;
                                    let mut hits = 0usize;
                                    let sparse = &model.unit_affinity_sparse[u];
                                    if let Ok(idx) =
                                        sparse.binary_search_by_key(&t, |&(tid, _)| tid)
                                    {
                                        parts_abs += (sparse[idx].1 * frac * w).abs();
                                        hits += 1;
                                    }
                                    for &(kid, vid, score) in &model.unit_scope_prefs[u] {
                                        if model.target_scope_pref_val[base + kid as usize] == vid {
                                            parts_abs += (score * frac * w).abs();
                                            hits += 1;
                                        }
                                    }
                                    if hits > 1 {
                                        sum_abs += parts_abs;
                                        n_terms += hits;
                                        has_inexact_op = true;
                                    }
                                }
                            }
                        }
                    }
                }
                CompiledGoalKind::LastResort { target_penalties } => {
                    for u in 0..nu {
                        if let Some(t) = self.unit_to_target[u] {
                            let p = target_penalties[t];
                            if p != 0.0 {
                                sum_abs += (p * w).abs();
                                n_terms += 1;
                            }
                        } else if let Some(parts) = self.unit_splits.get(&u) {
                            for &(t, frac) in parts {
                                let p = target_penalties[t];
                                if p != 0.0 && frac != 0.0 {
                                    sum_abs += (p * frac * w).abs();
                                    n_terms += 1;
                                    has_inexact_op = true;
                                }
                            }
                        }
                    }
                }
                CompiledGoalKind::ReserveSpecialized {
                    unit_exempt,
                    target_has_cap,
                    penalty,
                    ..
                } => {
                    for (u, &exempt) in unit_exempt[..nu].iter().enumerate() {
                        if exempt {
                            continue;
                        }
                        if let Some(t) = self.unit_to_target[u] {
                            if target_has_cap[t] && *penalty != 0.0 {
                                sum_abs += (penalty * w).abs();
                                n_terms += 1;
                            }
                        } else if let Some(parts) = self.unit_splits.get(&u) {
                            for &(t, frac) in parts {
                                if target_has_cap[t] && *penalty != 0.0 && frac != 0.0 {
                                    sum_abs += (penalty * frac * w).abs();
                                    n_terms += 1;
                                    has_inexact_op = true;
                                }
                            }
                        }
                    }
                }
                CompiledGoalKind::ConsistentHash {
                    unit_key_id,
                    key_ranks,
                    unique_keys,
                } => {
                    if key_ranks.is_none() {
                        has_inexact_op = true;
                    }
                    for (u, &kid) in unit_key_id[..nu].iter().enumerate() {
                        let eval_base = |t: usize| -> f64 {
                            if let Some(ranks) = key_ranks {
                                ranks[kid][t] as f64
                            } else {
                                let h = hrw_hash(&unique_keys[kid], &model.target_names[t]);
                                1.0 - (h as f64) / (u64::MAX as f64)
                            }
                        };
                        if let Some(t) = self.unit_to_target[u] {
                            let v = eval_base(t);
                            if v != 0.0 {
                                sum_abs += (v * w).abs();
                                n_terms += 1;
                            }
                        } else if let Some(parts) = self.unit_splits.get(&u) {
                            for &(t, frac) in parts {
                                let v = eval_base(t);
                                if v != 0.0 && frac != 0.0 {
                                    sum_abs += (v * frac * w).abs();
                                    n_terms += 1;
                                    has_inexact_op = true;
                                }
                            }
                        }
                    }
                }
                CompiledGoalKind::FixedCost => {
                    for t in 0..nt {
                        if self.target_unit_count[t] > 0 {
                            let fc = model.target_fixed_cost[t];
                            if fc != 0.0 {
                                sum_abs += (fc * w).abs();
                                n_terms += 1;
                            }
                        }
                    }
                }
                CompiledGoalKind::Pack => {
                    for &cnt in &self.target_unit_count {
                        if cnt > 0 {
                            sum_abs += w;
                            n_terms += 1;
                        }
                    }
                }
                CompiledGoalKind::Balance {
                    resource_idx,
                    formula,
                } => {
                    has_inexact_op = true;
                    let ri = *resource_idx;
                    match formula {
                        BalanceFormula::Squares | BalanceFormula::Concentrate => {
                            for t in 0..nt {
                                if model.drained[t] {
                                    continue;
                                }
                                let cap = model.target_capacity[t * nr + ri];
                                if cap > 0.0 {
                                    let used = self.target_used[t * nr + ri];
                                    if used != 0.0 {
                                        let u = used / cap;
                                        sum_abs += (u * u * w).abs();
                                        n_terms += 1;
                                    }
                                }
                            }
                        }
                        BalanceFormula::Max => {
                            let mut mx = 0.0_f64;
                            for t in 0..nt {
                                if model.drained[t] {
                                    continue;
                                }
                                let cap = model.target_capacity[t * nr + ri];
                                if cap > 0.0 {
                                    mx = mx.max(self.target_used[t * nr + ri] / cap);
                                }
                            }
                            if mx > 0.0 {
                                sum_abs = (mx * w).abs();
                                n_terms = 4;
                            }
                        }
                        BalanceFormula::Linear => {
                            let mut sum_u = 0.0_f64;
                            let mut cnt = 0usize;
                            for t in 0..nt {
                                if model.drained[t] {
                                    continue;
                                }
                                let cap = model.target_capacity[t * nr + ri];
                                if cap > 0.0 {
                                    sum_u += (self.target_used[t * nr + ri] / cap).abs();
                                    cnt += 1;
                                }
                            }
                            if cnt > 0 && sum_u > 0.0 {
                                sum_abs = sum_u * w;
                                n_terms = cnt + 4;
                            }
                        }
                    }
                }
                CompiledGoalKind::SoftCapacity { resource_idx } => {
                    has_inexact_op = true;
                    let ri = *resource_idx;
                    for t in 0..nt {
                        if model.drained[t] {
                            continue;
                        }
                        let used = self.target_used[t * nr + ri];
                        let soft = model.target_soft_capacity[t * nr + ri];
                        if used > soft {
                            sum_abs += ((used - soft) * w).abs();
                            n_terms += 1;
                        }
                    }
                }
                CompiledGoalKind::QuotaOverage => {
                    has_inexact_op = true;
                    for c in &model.constraints {
                        if let CompiledConstraint::Quota {
                            quota_idx,
                            soft: true,
                            limit,
                            ..
                        } = c
                        {
                            let used = self.quota_used[*quota_idx];
                            if used > *limit {
                                sum_abs += ((used - *limit) * w).abs();
                                n_terms += 1;
                            }
                        }
                    }
                }
                CompiledGoalKind::PeakQuotaUtilization => {
                    has_inexact_op = true;
                    let peak = self.peak_quota_utilization(model);
                    if peak > 0.0 {
                        sum_abs = (peak * w).abs();
                        n_terms = 4;
                    }
                }
                CompiledGoalKind::ResourceRatio {
                    resource_a,
                    resource_b,
                    target_ratio,
                } => {
                    has_inexact_op = true;
                    for t in 0..nt {
                        if model.drained[t] {
                            continue;
                        }
                        let ua = self.target_used[t * nr + *resource_a];
                        let ub = self.target_used[t * nr + *resource_b];
                        if ua != 0.0 || ub != 0.0 {
                            sum_abs += ((target_ratio * ua).abs() + ub.abs()) * w;
                            n_terms += 1;
                        }
                    }
                }
                CompiledGoalKind::MinimizeMovement => {
                    for u in 0..nu {
                        if let Some(init_t) = model.initial_assignment[u] {
                            let s = 1.0 + model.stickiness[u];
                            if let Some(t) = self.unit_to_target[u] {
                                if t != init_t {
                                    sum_abs += (s * w).abs();
                                    n_terms += 1;
                                }
                            } else if let Some(parts) = self.unit_splits.get(&u) {
                                for &(t, frac) in parts {
                                    if t != init_t && frac != 0.0 {
                                        sum_abs += (s * frac * w).abs();
                                        n_terms += 1;
                                        has_inexact_op = true;
                                    }
                                }
                            }
                        }
                    }
                }
                CompiledGoalKind::MovedResource { resource_idx } => {
                    let ri = *resource_idx;
                    for u in 0..nu {
                        if let Some(init_t) = model.initial_assignment[u] {
                            if let Some(t) = self.unit_to_target[u] {
                                if t != init_t {
                                    let d = model.demand_on(u, t, ri);
                                    if d != 0.0 {
                                        sum_abs += (d * w).abs();
                                        n_terms += 1;
                                    }
                                }
                            } else if let Some(parts) = self.unit_splits.get(&u) {
                                for &(t, frac) in parts {
                                    if t != init_t && frac != 0.0 {
                                        let d = model.demand_on(u, t, ri) * frac;
                                        if d != 0.0 {
                                            sum_abs += (d * w).abs();
                                            n_terms += 1;
                                            has_inexact_op = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                CompiledGoalKind::DampingMoveCost { base_penalty } => {
                    for u in 0..nu {
                        if let Some(init_t) = model.initial_assignment[u] {
                            let p = *base_penalty + model.stickiness[u];
                            if let Some(t) = self.unit_to_target[u] {
                                if t != init_t && p != 0.0 {
                                    sum_abs += (p * w).abs();
                                    n_terms += 1;
                                }
                            } else if let Some(parts) = self.unit_splits.get(&u) {
                                for &(t, frac) in parts {
                                    if t != init_t && p != 0.0 && frac != 0.0 {
                                        sum_abs += (p * frac * w).abs();
                                        n_terms += 1;
                                        has_inexact_op = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            if n_terms > 0 && sum_abs > 0.0 {
                if num_tiers <= 16 {
                    tier_goal_hits[g.tier_idx] += 1;
                    tier_sum_abs[g.tier_idx] += sum_abs;
                } else {
                    extra_hits[g.tier_idx] += 1;
                    extra_sum_abs[g.tier_idx] += sum_abs;
                }
                if n_terms > 1 || has_inexact_op {
                    let mult = if has_inexact_op {
                        (n_terms + 4) as f64
                    } else {
                        n_terms as f64
                    };
                    err_out[g.tier_idx] += mult * f64::EPSILON * sum_abs;
                }
            }
        }

        // If multiple goals contributed non-zero terms to the same tier, account for their sum.
        for (k, err) in err_out.iter_mut().enumerate() {
            let (hits, s_abs) = if num_tiers <= 16 {
                (tier_goal_hits[k], tier_sum_abs[k])
            } else {
                (extra_hits[k], extra_sum_abs[k])
            };
            if hits > 1 {
                *err += (hits as f64) * f64::EPSILON * s_abs;
            }
        }
    }

    /// Exact peak utilization `max_q (quota_used[q] / limit[q])` across all quotas with a positive
    /// finite limit. Returns `0.0` if there are no such quotas.
    #[inline]
    pub fn peak_quota_utilization(&self, model: &CompiledModel) -> f64 {
        let mut mx = 0.0_f64;
        for (&used, &inv_lim) in self.quota_used.iter().zip(model.quota_inv_limit.iter()) {
            if inv_lim > 0.0 {
                let u = used * inv_lim;
                if u > mx {
                    mx = u;
                }
            }
        }
        mx
    }

    /// Exact $O(|Q(u, t)|)$ delta of the shifted Log-Sum-Exp potential
    /// $S_\beta(x) = \sum_{q: L_q > 0} \exp(\operatorname{clamp}(\beta_{\text{eff}} (\rho_q(x) - \rho_{\text{ref}}), -60, 60))$
    /// when adding fraction `frac` (positive or negative) of unit `u` onto target `t`.
    #[inline]
    pub fn delta_quota_lse(
        &self,
        model: &CompiledModel,
        u: usize,
        t: usize,
        frac: f64,
        beta_eff: f64,
        rho_ref: f64,
    ) -> f64 {
        let mut delta = 0.0_f64;
        model.for_each_matching_quota(u, t, |q, resource_idx, _limit, _soft| {
            let inv_lim = model.quota_inv_limit[q];
            if inv_lim > 0.0 {
                let inc = match resource_idx {
                    Some(ri) => model.demand_on(u, t, ri) * frac,
                    None => frac,
                };
                if inc.abs() > 0.0 {
                    let cur = self.quota_used[q];
                    let rho_old = cur * inv_lim;
                    let rho_new = (cur + inc).max(0.0) * inv_lim;
                    let e_old = (beta_eff * (rho_old - rho_ref)).clamp(-60.0, 60.0).exp();
                    let e_new = (beta_eff * (rho_new - rho_ref)).clamp(-60.0, 60.0).exp();
                    delta += e_new - e_old;
                }
            }
        });
        delta
    }

    /// Exact $O(|Q(u, t_{\text{from}})| + |Q(u, t_{\text{to}})|)$ delta of the shifted Log-Sum-Exp
    /// potential when transferring fraction `df` of unit `u` from `t_from` to `t_to`, accurately
    /// cancelling/combining quotas shared by both targets.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn delta_quota_lse_transfer(
        &self,
        model: &CompiledModel,
        u: usize,
        t_from: usize,
        t_to: usize,
        df: f64,
        beta_eff: f64,
        rho_ref: f64,
        scratch: &mut Vec<(usize, f64)>,
    ) -> f64 {
        if df.abs() <= EPSILON || t_from == t_to {
            return 0.0;
        }
        scratch.clear();
        model.for_each_matching_quota(u, t_from, |q, resource_idx, _limit, _soft| {
            let inv_lim = model.quota_inv_limit[q];
            if inv_lim > 0.0 {
                let dec = match resource_idx {
                    Some(ri) => model.demand_on(u, t_from, ri) * df,
                    None => df,
                };
                if dec.abs() > 0.0 {
                    scratch.push((q, -dec));
                }
            }
        });
        model.for_each_matching_quota(u, t_to, |q, resource_idx, _limit, _soft| {
            let inv_lim = model.quota_inv_limit[q];
            if inv_lim > 0.0 {
                let inc = match resource_idx {
                    Some(ri) => model.demand_on(u, t_to, ri) * df,
                    None => df,
                };
                if inc.abs() > 0.0 {
                    if let Some(entry) = scratch.iter_mut().find(|(eq, _)| *eq == q) {
                        entry.1 += inc;
                    } else {
                        scratch.push((q, inc));
                    }
                }
            }
        });
        let mut delta = 0.0_f64;
        for &(q, net_inc) in scratch.iter() {
            if net_inc.abs() <= EPSILON {
                continue;
            }
            let inv_lim = model.quota_inv_limit[q];
            let cur = self.quota_used[q];
            let rho_old = cur * inv_lim;
            let rho_new = (cur + net_inc).max(0.0) * inv_lim;
            let e_old = (beta_eff * (rho_old - rho_ref)).clamp(-60.0, 60.0).exp();
            let e_new = (beta_eff * (rho_new - rho_ref)).clamp(-60.0, 60.0).exp();
            delta += e_new - e_old;
        }
        delta
    }

    /// Evaluates the full [`TieredScore`] of the current assignment state.
    pub fn evaluate_score(&self, model: &CompiledModel) -> TieredScore {
        let mut dense = vec![0.0; model.num_tiers()];
        self.evaluate_dense(model, &mut dense);
        model.dense_to_tiered(&dense)
    }

    /// Computes total hard-constraint violation magnitude (Tier `-1`) for local-search repair
    /// of infeasible initial states (capacity excess + drain occupancy + quota excess).
    pub fn violation_score(&self, model: &CompiledModel) -> f64 {
        let mut v = 0.0;
        let nr = model.num_resources();
        // Static eligibility (`require` / `forbid` / `drain` rules): a pre-assigned unit in
        // Rebalance mode may start on a drained or statically ineligible target. Since
        // `eligible_targets_for(u)` already excludes drained targets, count once per occupancy to
        // avoid double-counting drained targets.
        for u in 0..model.num_units() {
            self.for_each_unit_target(u, |t| {
                if (model.has_drained_targets && model.drained[t])
                    || !model.is_statically_eligible(u, t)
                {
                    v += 100.0;
                }
            });
        }
        if self.colocate_violation_units > 0 || self.colocate_missing_agreed > 0 {
            v += ((self.colocate_violation_units + self.colocate_missing_agreed) as f64) * 100.0;
        }
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Capacity {
                    resource_idx,
                    transient,
                    target_limits,
                    scoped_cap_idx,
                    scope_limits,
                    scope_transient_base,
                    ..
                } => {
                    if let Some(sc_idx) = scoped_cap_idx {
                        let used_slice = &self.scoped_cap_used[*sc_idx];
                        for (sid, &lim) in scope_limits.iter().enumerate() {
                            let used = used_slice[sid];
                            if used > lim + EPSILON {
                                v += used - lim;
                            }
                            if *transient {
                                let tr = scope_transient_base[sid]
                                    + self.scoped_cap_transient_incoming[*sc_idx][sid];
                                if tr > lim + EPSILON {
                                    v += tr - lim;
                                }
                            }
                        }
                    } else {
                        for (t, &lim) in target_limits.iter().enumerate() {
                            let slot = t * nr + *resource_idx;
                            let used = self.target_used[slot];
                            if used > lim + EPSILON {
                                v += used - lim;
                            }
                            if *transient {
                                let tr = model.target_transient_base[slot]
                                    + self.target_transient_incoming[slot];
                                if tr > lim + EPSILON {
                                    v += tr - lim;
                                }
                            }
                        }
                    }
                }
                CompiledConstraint::Spread {
                    bucket_units,
                    max_per_target,
                    target_location_id,
                    max_per_scope,
                    min_scopes,
                    target_dense_idx,
                    target_sparse_idx,
                    scope_dense_idx,
                    ..
                } => {
                    if let Some(mpt) = max_per_target {
                        if let Some(td_idx) = target_dense_idx {
                            for &cnt in &self.spread_target_counts[*td_idx] {
                                let c = cnt as usize;
                                if c > *mpt {
                                    v += ((c - *mpt) as f64) * 100.0;
                                }
                            }
                        } else {
                            if let Some(ts_idx) = target_sparse_idx {
                                for &cnt in self.spread_target_sparse[*ts_idx].values() {
                                    let c = cnt as usize;
                                    if c > *mpt {
                                        v += ((c - *mpt) as f64) * 100.0;
                                    }
                                }
                            }
                            let mut tiny_overflow: Vec<(usize, usize)> = Vec::new();
                            for members in bucket_units {
                                if target_sparse_idx.is_some()
                                    && members.len() > SPREAD_TINY_BUCKET_LEN
                                {
                                    continue;
                                }
                                let mut stack = [(0usize, 0usize); SPREAD_TINY_BUCKET_LEN];
                                let mut len = 0usize;
                                tiny_overflow.clear();
                                for &u in members {
                                    self.for_each_unit_target(u, |t| {
                                        if let Some(entry) =
                                            stack[..len].iter_mut().find(|e| e.0 == t)
                                        {
                                            entry.1 += 1;
                                        } else if len < SPREAD_TINY_BUCKET_LEN {
                                            stack[len] = (t, 1);
                                            len += 1;
                                        } else if let Some(entry) =
                                            tiny_overflow.iter_mut().find(|e| e.0 == t)
                                        {
                                            entry.1 += 1;
                                        } else {
                                            tiny_overflow.push((t, 1));
                                        }
                                    });
                                }
                                for &(_, cnt) in &stack[..len] {
                                    if cnt > *mpt {
                                        v += ((cnt - *mpt) as f64) * 100.0;
                                    }
                                }
                                for &(_, cnt) in &tiny_overflow {
                                    if cnt > *mpt {
                                        v += ((cnt - *mpt) as f64) * 100.0;
                                    }
                                }
                            }
                        }
                    }
                    if max_per_scope.is_some() || min_scopes.is_some() {
                        if let Some(sd_idx) = scope_dense_idx {
                            if let Some(mps) = max_per_scope {
                                for &cnt in &self.spread_scope_counts[*sd_idx] {
                                    let c = cnt as usize;
                                    if c > *mps {
                                        v += ((c - *mps) as f64) * 100.0;
                                    }
                                }
                            }
                            if let Some(ms) = min_scopes {
                                for bid in 0..bucket_units.len() {
                                    if self.spread_placed_parts[*sd_idx][bid] > 0 {
                                        let distinct = self.spread_distinct_scopes[*sd_idx][bid];
                                        if distinct < *ms {
                                            v += ((*ms - distinct) as f64) * 100.0;
                                        }
                                    }
                                }
                            }
                        } else {
                            let mut s_counts: HashMap<usize, usize> = HashMap::new();
                            for members in bucket_units {
                                s_counts.clear();
                                let mut placed_any = false;
                                for &u in members {
                                    self.for_each_unit_target(u, |t| {
                                        placed_any = true;
                                        if let Some(loc) = target_location_id[t] {
                                            *s_counts.entry(loc).or_insert(0) += 1;
                                        }
                                    });
                                }
                                if let Some(mps) = max_per_scope {
                                    for cnt in s_counts.values() {
                                        if *cnt > *mps {
                                            v += ((*cnt - *mps) as f64) * 100.0;
                                        }
                                    }
                                }
                                if let Some(ms) = min_scopes
                                    && placed_any
                                    && s_counts.len() < *ms
                                {
                                    v += ((*ms - s_counts.len()) as f64) * 100.0;
                                }
                            }
                        }
                    }
                }
                CompiledConstraint::Depend {
                    depend_idx,
                    unit_group_id,
                    target_scope_id,
                    deps_of,
                    num_scopes,
                    is_dep_holder,
                    ..
                } => {
                    let counts = &self.depend_counts[*depend_idx];
                    for (u, grp) in unit_group_id.iter().enumerate() {
                        let Some(g) = *grp else {
                            continue;
                        };
                        if !is_dep_holder[g] {
                            continue;
                        }
                        self.for_each_unit_target(u, |t| {
                            if let Some(s) = target_scope_id[t] {
                                for &dep_g in &deps_of[g] {
                                    if counts[dep_g * *num_scopes + s] == 0 {
                                        v += 100.0;
                                    }
                                }
                            } else {
                                v += 100.0;
                            }
                        });
                    }
                }
                CompiledConstraint::MaxDistinctGroups {
                    distinct_idx,
                    max_distinct,
                    ..
                } => {
                    for &cnt in &self.distinct_groups_in_scope[*distinct_idx] {
                        if cnt > *max_distinct {
                            v += ((cnt - *max_distinct) as f64) * 100.0;
                        }
                    }
                }
                CompiledConstraint::Colocate {
                    colocate_idx: None,
                    bucket_units,
                    target_agreed_id,
                    target_within_id,
                    ..
                } => {
                    let mut slots: HashMap<(usize, usize), ColocateSlot> = HashMap::new();
                    let mut missing = 0usize;
                    for (bid, members) in bucket_units.iter().enumerate() {
                        for &u in members {
                            self.for_each_unit_target(u, |t| {
                                if let Some(wid) = target_within_id[t] {
                                    if let Some(agreed) = target_agreed_id[t] {
                                        slots.entry((bid, wid)).or_default().add(agreed);
                                    } else {
                                        missing += 1;
                                    }
                                }
                            });
                        }
                    }
                    let minority: usize = slots.values().map(ColocateSlot::minority_units).sum();
                    if minority + missing > 0 {
                        v += ((minority + missing) as f64) * 100.0;
                    }
                }
                _ => {}
            }
        }
        for &ci in &model.churn_constraints {
            if let CompiledConstraint::MaxChurn {
                max_total_moves,
                max_moves_per_target,
                max_moved_resource,
            } = &model.constraints[ci]
            {
                if let Some(max_total) = max_total_moves
                    && self.total_moves > *max_total
                {
                    v += ((self.total_moves - *max_total) as f64) * 100.0;
                }
                if let Some(max_per) = max_moves_per_target {
                    for &cnt in &self.outgoing_moves {
                        if cnt > *max_per {
                            v += ((cnt - *max_per) as f64) * 100.0;
                        }
                    }
                    for &cnt in &self.incoming_moves {
                        if cnt > *max_per {
                            v += ((cnt - *max_per) as f64) * 100.0;
                        }
                    }
                }
                if let Some((ri, _, max_abs)) = max_moved_resource
                    && self.moved_resource[*ri] > *max_abs + EPSILON
                {
                    v += (self.moved_resource[*ri] - *max_abs) * 100.0;
                }
            }
        }
        for &ci in &model.hard_quota_constraints {
            if let CompiledConstraint::Quota {
                quota_idx, limit, ..
            } = &model.constraints[ci]
                && self.quota_used[*quota_idx] > *limit + EPSILON
            {
                v += self.quota_used[*quota_idx] - *limit;
            }
        }
        v
    }

    /// Exact incremental change in [`Self::violation_score`] from placing currently-unplaced unit
    /// `u` atomically on target `t`, valid when all constraints are `Capacity` (unscoped or
    /// scoped), `Quota`, `Require`, `Drain`, `Spread`, `MaxChurn`, or `MaxDistinctGroups` (i.e.
    /// no `Colocate` or `Depend`). Runs in `O(nr + |Q(u, t)| + |bucket(u)|)`.
    #[inline]
    pub fn delta_violation_place(&self, model: &CompiledModel, u: usize, t: usize) -> f64 {
        debug_assert!(!self.is_unit_placed(u));
        let mut dv = 0.0;
        let nr = model.num_resources();
        if (model.has_drained_targets && model.drained[t]) || !model.is_statically_eligible(u, t) {
            dv += 100.0;
        }
        for &ci in &model.non_quota_constraints {
            match &model.constraints[ci] {
                CompiledConstraint::Capacity {
                    resource_idx,
                    transient,
                    target_limits,
                    scoped_cap_idx,
                    target_scope_id,
                    unit_init_scope_id,
                    scope_limits,
                    scope_transient_base,
                    ..
                } => {
                    let dem = model.demand_on(u, t, *resource_idx);
                    if dem > 0.0 {
                        if let Some(sc_idx) = scoped_cap_idx {
                            if let Some(sid) = target_scope_id[t] {
                                let lim = scope_limits[sid];
                                let old_u = self.scoped_cap_used[*sc_idx][sid];
                                let new_u = old_u + dem;
                                let old_ex = if old_u > lim + EPSILON {
                                    old_u - lim
                                } else {
                                    0.0
                                };
                                let new_ex = if new_u > lim + EPSILON {
                                    new_u - lim
                                } else {
                                    0.0
                                };
                                dv += new_ex - old_ex;
                                if *transient && unit_init_scope_id[u] != Some(sid) {
                                    let old_tr = scope_transient_base[sid]
                                        + self.scoped_cap_transient_incoming[*sc_idx][sid];
                                    let new_tr = old_tr + dem;
                                    let old_tr_ex = if old_tr > lim + EPSILON {
                                        old_tr - lim
                                    } else {
                                        0.0
                                    };
                                    let new_tr_ex = if new_tr > lim + EPSILON {
                                        new_tr - lim
                                    } else {
                                        0.0
                                    };
                                    dv += new_tr_ex - old_tr_ex;
                                }
                            }
                        } else {
                            let slot = t * nr + *resource_idx;
                            let lim = target_limits[t];
                            let old_u = self.target_used[slot];
                            let new_u = old_u + dem;
                            let old_ex = if old_u > lim + EPSILON {
                                old_u - lim
                            } else {
                                0.0
                            };
                            let new_ex = if new_u > lim + EPSILON {
                                new_u - lim
                            } else {
                                0.0
                            };
                            dv += new_ex - old_ex;
                            if *transient && model.initial_assignment[u] != Some(t) {
                                let old_tr = model.target_transient_base[slot]
                                    + self.target_transient_incoming[slot];
                                let new_tr = old_tr + dem;
                                let old_tr_ex = if old_tr > lim + EPSILON {
                                    old_tr - lim
                                } else {
                                    0.0
                                };
                                let new_tr_ex = if new_tr > lim + EPSILON {
                                    new_tr - lim
                                } else {
                                    0.0
                                };
                                dv += new_tr_ex - old_tr_ex;
                            }
                        }
                    }
                }
                CompiledConstraint::Spread {
                    unit_bucket_id,
                    bucket_units,
                    max_per_target,
                    target_location_id,
                    max_per_scope,
                    min_scopes,
                    target_dense_idx,
                    target_sparse_idx,
                    scope_dense_idx,
                    num_locs,
                    ..
                } => {
                    if let Some(bid) = unit_bucket_id[u] {
                        let members = &bucket_units[bid];
                        if let Some(mpt) = max_per_target {
                            let cnt = self.spread_target_count(
                                model.num_targets(),
                                *target_dense_idx,
                                *target_sparse_idx,
                                bucket_units,
                                bid,
                                t,
                            );
                            if cnt >= *mpt {
                                dv += 100.0;
                            }
                        }
                        if let Some(mps) = max_per_scope
                            && let Some(loc) = target_location_id[t]
                        {
                            let cnt = self.spread_scope_count(
                                *scope_dense_idx,
                                *num_locs,
                                bucket_units,
                                target_location_id,
                                bid,
                                loc,
                            );
                            if cnt >= *mps {
                                dv += 100.0;
                            }
                        }
                        if let Some(ms) = min_scopes {
                            let t_loc = target_location_id[t];
                            let (other_placed_any, distinct, t_loc_seen) =
                                if let Some(sd_idx) = scope_dense_idx {
                                    let other_placed = self.spread_placed_parts[*sd_idx][bid] > 0;
                                    let dist = self.spread_distinct_scopes[*sd_idx][bid];
                                    let seen = t_loc.is_some_and(|loc| {
                                        self.spread_scope_counts[*sd_idx][bid * *num_locs + loc] > 0
                                    });
                                    (other_placed, dist, seen)
                                } else {
                                    let mut seen_locs = [usize::MAX; 16];
                                    let mut distinct = 0usize;
                                    let mut extra_locs: Vec<usize> = Vec::new();
                                    let mut other_placed_any = false;
                                    let mut t_loc_seen = false;
                                    for &other_u in members {
                                        self.for_each_unit_target(other_u, |ot| {
                                            other_placed_any = true;
                                            if let Some(lid) = target_location_id[ot] {
                                                if Some(lid) == t_loc {
                                                    t_loc_seen = true;
                                                }
                                                let already = if distinct <= 16 {
                                                    seen_locs[..distinct].contains(&lid)
                                                } else {
                                                    seen_locs.contains(&lid)
                                                        || extra_locs.contains(&lid)
                                                };
                                                if !already {
                                                    if distinct < 16 {
                                                        seen_locs[distinct] = lid;
                                                    } else {
                                                        extra_locs.push(lid);
                                                    }
                                                    distinct += 1;
                                                }
                                            }
                                        });
                                    }
                                    (other_placed_any, distinct, t_loc_seen)
                                };
                            let before_v = if other_placed_any && distinct < *ms {
                                ((*ms - distinct) as f64) * 100.0
                            } else {
                                0.0
                            };
                            let after_distinct =
                                distinct + usize::from(t_loc.is_some() && !t_loc_seen);
                            let after_v = if after_distinct < *ms {
                                ((*ms - after_distinct) as f64) * 100.0
                            } else {
                                0.0
                            };
                            dv += after_v - before_v;
                        }
                    }
                }
                CompiledConstraint::MaxDistinctGroups {
                    distinct_idx,
                    unit_group_id,
                    target_loc_id,
                    num_groups,
                    max_distinct,
                    ..
                } => {
                    if let (Some(g), Some(loc)) = (unit_group_id[u], target_loc_id[t])
                        && self.distinct_group_counts[*distinct_idx][loc * *num_groups + g] == 0
                        && self.distinct_groups_in_scope[*distinct_idx][loc] >= *max_distinct
                    {
                        dv += 100.0;
                    }
                }
                _ => {}
            }
        }
        if !model.churn_constraints.is_empty()
            && let Some(init_t) = model.initial_assignment[u]
            && init_t != t
        {
            for &ci in &model.churn_constraints {
                if let CompiledConstraint::MaxChurn {
                    max_total_moves,
                    max_moves_per_target,
                    max_moved_resource,
                } = &model.constraints[ci]
                {
                    if let Some(max_total) = max_total_moves
                        && self.total_moves >= *max_total
                    {
                        dv += 100.0;
                    }
                    if let Some(max_per) = max_moves_per_target {
                        if self.outgoing_moves[init_t] >= *max_per {
                            dv += 100.0;
                        }
                        if self.incoming_moves[t] >= *max_per {
                            dv += 100.0;
                        }
                    }
                    if let Some((ri, _, max_abs)) = max_moved_resource {
                        let dem = model.demand_on(u, init_t, *ri);
                        if dem > 0.0 {
                            let old_m = self.moved_resource[*ri];
                            let new_m = old_m + dem;
                            let old_ex = if old_m > *max_abs + EPSILON {
                                old_m - *max_abs
                            } else {
                                0.0
                            };
                            let new_ex = if new_m > *max_abs + EPSILON {
                                new_m - *max_abs
                            } else {
                                0.0
                            };
                            dv += (new_ex - old_ex) * 100.0;
                        }
                    }
                }
            }
        }
        if model.has_hard_quotas {
            model.for_each_matching_quota(u, t, |quota_idx, resource_idx, limit, soft| {
                if !soft {
                    let inc = match resource_idx {
                        Some(ri) => model.demand_on(u, t, ri),
                        None => 1.0,
                    };
                    if inc > 0.0 {
                        let old_q = self.quota_used[quota_idx];
                        let new_q = old_q + inc;
                        let old_ex = if old_q > limit + EPSILON {
                            old_q - limit
                        } else {
                            0.0
                        };
                        let new_ex = if new_q > limit + EPSILON {
                            new_q - limit
                        } else {
                            0.0
                        };
                        dv += new_ex - old_ex;
                    }
                }
            });
        }
        dv
    }

    /// Collects linear coupling rows `sum_j a_{m,j} * f_j <= b_m` for hard `Quota` and scoped
    /// `Capacity` (including scoped transient capacity) constraints that touch at least 2 targets
    /// in `targets`. Single-target rows are skipped because they are already folded into
    /// `max_feasible_fraction`.
    fn collect_coupled_rows(
        &self,
        model: &CompiledModel,
        u: usize,
        targets: &[usize],
        rows_a: &mut Vec<f64>,
        rows_b: &mut Vec<f64>,
    ) {
        rows_a.clear();
        rows_b.clear();
        let k = targets.len();
        if k < 2 {
            return;
        }
        if model.has_hard_quotas {
            let mut hits: Vec<(usize, f64, usize, f64)> = Vec::new();
            for (j, &t) in targets.iter().enumerate() {
                model.for_each_matching_quota(u, t, |quota_idx, resource_idx, limit, soft| {
                    if !soft {
                        let inc = match resource_idx {
                            Some(ri) => model.demand_on(u, t, ri),
                            None => 1.0,
                        };
                        if inc > 0.0 {
                            hits.push((quota_idx, limit, j, inc));
                        }
                    }
                });
            }
            if hits.len() >= 2 {
                hits.sort_unstable_by_key(|h| h.0);
                let mut i = 0;
                while i < hits.len() {
                    let qid = hits[i].0;
                    let lim = hits[i].1;
                    let mut end = i + 1;
                    while end < hits.len() && hits[end].0 == qid {
                        end += 1;
                    }
                    if end - i >= 2 && lim.is_finite() {
                        let start = rows_a.len();
                        rows_a.resize(start + k, 0.0);
                        for &(_, _, j, inc) in &hits[i..end] {
                            rows_a[start + j] += inc;
                        }
                        rows_b.push((lim - self.quota_used[qid]).max(0.0));
                    }
                    i = end;
                }
            }
        }
        if model.has_scoped_capacity {
            for &ci in &model.scoped_cap_constraints {
                if let CompiledConstraint::Capacity {
                    resource_idx,
                    transient,
                    scoped_cap_idx: Some(sc_idx),
                    target_scope_id,
                    unit_init_scope_id,
                    scope_limits,
                    scope_transient_base,
                    ..
                } = &model.constraints[ci]
                {
                    let mut sh: Vec<(usize, usize, f64)> = Vec::new();
                    for (j, &t) in targets.iter().enumerate() {
                        if let Some(sid) = target_scope_id[t] {
                            let dem = model.demand_on(u, t, *resource_idx);
                            if dem > 0.0 {
                                sh.push((sid, j, dem));
                            }
                        }
                    }
                    if sh.len() < 2 {
                        continue;
                    }
                    sh.sort_unstable_by_key(|x| x.0);
                    let mut i = 0;
                    while i < sh.len() {
                        let sid = sh[i].0;
                        let mut end = i + 1;
                        while end < sh.len() && sh[end].0 == sid {
                            end += 1;
                        }
                        if end - i >= 2 {
                            let lim = scope_limits[sid];
                            if lim.is_finite() {
                                let mut rem =
                                    (lim - self.scoped_cap_used[*sc_idx][sid]).max(0.0);
                                if *transient && unit_init_scope_id[u] != Some(sid) {
                                    let tr_rem = (lim
                                        - scope_transient_base[sid]
                                        - self.scoped_cap_transient_incoming[*sc_idx][sid])
                                        .max(0.0);
                                    rem = rem.min(tr_rem);
                                }
                                let start = rows_a.len();
                                rows_a.resize(start + k, 0.0);
                                for &(_, j, dem) in &sh[i..end] {
                                    rows_a[start + j] += dem;
                                }
                                rows_b.push(rem);
                            }
                        }
                        i = end;
                    }
                }
            }
        }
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
pub(crate) fn hrw_hash(key: &str, target_name: &str) -> u64 {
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

/// Allocates split fractions summing to `1.0` across `k` targets subject to per-target
/// `floors[i] <= frac[i] <= caps[i]`. When `quantum_denominator == Some(q)`, performs exact
/// integer-tick water-filling so every part is an exact multiple `ticks[i] / q` with
/// `sum(ticks) == q` and `1 <= ticks[i] <= floor(caps[i] * q)`.
fn allocate_split_fractions(
    caps: &[f64],
    floors: &[f64],
    quantum_denominator: Option<u32>,
) -> Option<Vec<f64>> {
    let k = caps.len();
    if k < 2 || floors.len() != k {
        return None;
    }

    if let Some(q) = quantum_denominator {
        if q < 2 {
            return None;
        }
        let qf = q as f64;
        let q_u64 = q as u64;
        let tick_eps = (qf * 64.0 * f64::EPSILON).clamp(1e-12, 1e-4);
        let mut lo = vec![0u64; k];
        let mut hi = vec![0u64; k];
        for i in 0..k {
            lo[i] = (floors[i] * qf - tick_eps).ceil().max(1.0) as u64;
            hi[i] = (caps[i] * qf + tick_eps).floor().max(0.0) as u64;
            if lo[i] > hi[i] {
                return None;
            }
        }
        let sum_lo: u64 = lo.iter().sum();
        let sum_hi: u64 = hi.iter().sum();
        if sum_lo > q_u64 || sum_hi < q_u64 {
            return None;
        }

        let mut ticks = lo;
        let mut rem = q_u64 - sum_lo;
        while rem > 0 {
            let total_slack: u64 = (0..k).map(|i| hi[i] - ticks[i]).sum();
            if total_slack == 0 {
                return None;
            }
            let mut remainders: Vec<(f64, usize)> = Vec::with_capacity(k);
            let mut added_total = 0u64;
            for i in 0..k {
                let slack = hi[i] - ticks[i];
                if slack == 0 {
                    continue;
                }
                let exact = (rem as f64) * (slack as f64 / total_slack as f64);
                let add = (exact.floor() as u64).min(slack);
                ticks[i] += add;
                added_total += add;
                if ticks[i] < hi[i] {
                    remainders.push((exact - (add as f64), i));
                }
            }
            rem -= added_total;
            if rem > 0 && added_total == 0 {
                // Largest-remainder (Hamilton) distribution of the remaining ticks.
                remainders.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for &(_, i) in &remainders {
                    if rem == 0 {
                        break;
                    }
                    if ticks[i] < hi[i] {
                        ticks[i] += 1;
                        rem -= 1;
                    }
                }
            }
        }
        return Some(ticks.into_iter().map(|t| (t as f64) / qf).collect());
    }

    // Continuous water-filling path.
    let mut sum_floor = 0.0;
    let mut sum_cap = 0.0;
    for i in 0..k {
        if floors[i] > caps[i] + 1e-12 {
            return None;
        }
        sum_floor += floors[i];
        sum_cap += caps[i];
    }
    if sum_floor > 1.0 + 1e-12 || sum_cap + 1e-12 < 1.0 {
        return None;
    }

    let mut fracs: Vec<f64> = floors
        .iter()
        .zip(caps.iter())
        .map(|(&fl, &cp)| fl.min(cp))
        .collect();
    let init_sum: f64 = fracs.iter().sum();
    let mut rem = (1.0 - init_sum).max(0.0);
    let mut active: Vec<usize> = (0..k).collect();
    while rem > 1e-12 && !active.is_empty() {
        let total_slack: f64 = active.iter().map(|&i| (caps[i] - fracs[i]).max(0.0)).sum();
        if total_slack <= 1e-12 {
            break;
        }
        let mut next_active = Vec::with_capacity(active.len());
        let mut distributed = 0.0;
        for &i in &active {
            let slack = (caps[i] - fracs[i]).max(0.0);
            let add = (rem * (slack / total_slack)).min(slack);
            let next_v = (fracs[i] + add).min(caps[i]);
            distributed += next_v - fracs[i];
            fracs[i] = next_v;
            if caps[i] - fracs[i] > 1e-12 {
                next_active.push(i);
            }
        }
        rem -= distributed;
        active = next_active;
        if distributed <= 1e-15 {
            break;
        }
    }

    // Absorb residual rounding error strictly inside remaining `[floors[i], caps[i]]` slack so
    // renormalization never pushes a capped target above `caps[i]` or below `floors[i]`.
    let mut sum_f: f64 = fracs.iter().sum();
    if sum_f < 1.0 - 1e-15 {
        let mut need = 1.0 - sum_f;
        for (f, &cap) in fracs.iter_mut().zip(caps.iter()) {
            if need <= 1e-15 {
                break;
            }
            let slack = (cap - *f).max(0.0);
            let add = need.min(slack);
            *f += add;
            need -= add;
        }
        sum_f = fracs.iter().sum();
    } else if sum_f > 1.0 + 1e-15 {
        let mut excess = sum_f - 1.0;
        for (f, &floor) in fracs.iter_mut().zip(floors.iter()) {
            if excess <= 1e-15 {
                break;
            }
            let slack = (*f - floor).max(0.0);
            let sub = excess.min(slack);
            *f -= sub;
            excess -= sub;
        }
        sum_f = fracs.iter().sum();
    }

    if (sum_f - 1.0).abs() > 1e-9
        || fracs.iter().any(|&f| f <= EPSILON)
        || fracs
            .iter()
            .enumerate()
            .any(|(i, &f)| f + 1e-12 < floors[i] || f > caps[i] + 1e-12)
    {
        return None;
    }
    Some(fracs)
}

/// Allocates split fractions summing to `1.0` across `k` targets subject to both per-target
/// `floors[i] <= frac[i] <= caps[i]` and coupled linear constraints `sum_j a_{m,j} frac[j] <= b_m`
/// (stored as flat `rows_a` of length `M * k` and `rows_b` of length `M`, with `a_{m,j} >= 0`).
/// Supports both continuous fractions (`quantum_denominator == None`) and exact integer-tick
/// fractions `ticks[i] / Q` (`quantum_denominator == Some(Q)`).
fn allocate_split_fractions_coupled(
    caps: &[f64],
    floors: &[f64],
    rows_a: &[f64],
    rows_b: &[f64],
    quantum_denominator: Option<u32>,
) -> Option<Vec<f64>> {
    let k = caps.len();
    let num_rows = rows_b.len();
    if k < 2 || floors.len() != k || rows_a.len() != num_rows * k {
        return None;
    }

    // Exact O(M) 1D polytope solver for k == 2 (continuous and discrete Q).
    if k == 2 {
        let mut lo_f = floors[0].max(1.0 - caps[1]).max(0.0);
        let mut hi_f = caps[0].min(1.0 - floors[1]).min(1.0);
        for m in 0..num_rows {
            let a0 = rows_a[m * 2];
            let a1 = rows_a[m * 2 + 1];
            let b = rows_b[m];
            let diff = a0 - a1;
            if diff > EPSILON {
                hi_f = hi_f.min((b - a1) / diff);
            } else if diff < -EPSILON {
                lo_f = lo_f.max((a1 - b) / (-diff));
            } else if a0 > b + EPSILON {
                return None;
            }
        }
        if lo_f > hi_f + 1e-12 {
            return None;
        }
        if let Some(q) = quantum_denominator {
            if q < 2 {
                return None;
            }
            let qf = q as f64;
            let q_u64 = q as u64;
            let tick_eps = (qf * 64.0 * f64::EPSILON).clamp(1e-12, 1e-4);
            let lo0 = (floors[0] * qf - tick_eps).ceil().max(1.0) as u64;
            let hi0 = (caps[0] * qf + tick_eps).floor().max(0.0) as u64;
            let lo1 = (floors[1] * qf - tick_eps).ceil().max(1.0) as u64;
            let hi1 = (caps[1] * qf + tick_eps).floor().max(0.0) as u64;
            if lo0 > hi0 || lo1 > hi1 {
                return None;
            }
            let l_q = ((lo_f * qf - tick_eps).ceil().max(1.0) as u64)
                .max(lo0)
                .max(q_u64.saturating_sub(hi1));
            let u_q = ((hi_f * qf + tick_eps).floor().max(0.0) as u64)
                .min(q_u64 - 1)
                .min(hi0)
                .min(q_u64.saturating_sub(lo1));
            if l_q > u_q {
                return None;
            }
            let check_ticks = |n0: u64| -> bool {
                let n1 = q_u64 - n0;
                if n0 < lo0 || n0 > hi0 || n1 < lo1 || n1 > hi1 {
                    return false;
                }
                let f0 = (n0 as f64) / qf;
                let f1 = (n1 as f64) / qf;
                (0..num_rows).all(|m| rows_a[m * 2] * f0 + rows_a[m * 2 + 1] * f1 <= rows_b[m] + EPSILON)
            };
            let target = (q_u64 / 2).clamp(l_q, u_q);
            let chosen_n0 = if check_ticks(target) {
                Some(target)
            } else if target > l_q && check_ticks(target - 1) {
                Some(target - 1)
            } else if target < u_q && check_ticks(target + 1) {
                Some(target + 1)
            } else {
                None
            }?;
            let n1 = q_u64 - chosen_n0;
            return Some(vec![(chosen_n0 as f64) / qf, (n1 as f64) / qf]);
        }

        let f0 = if lo_f > hi_f {
            ((lo_f + hi_f) * 0.5).clamp(0.0, 1.0)
        } else {
            0.5_f64.clamp(lo_f, hi_f)
        };
        let f1 = 1.0 - f0;
        if f0 <= EPSILON || f1 <= EPSILON {
            return None;
        }
        if f0 + 1e-12 < floors[0]
            || f0 > caps[0] + 1e-12
            || f1 + 1e-12 < floors[1]
            || f1 > caps[1] + 1e-12
        {
            return None;
        }
        for m in 0..num_rows {
            if rows_a[m * 2] * f0 + rows_a[m * 2 + 1] * f1 > rows_b[m] + EPSILON {
                return None;
            }
        }
        return Some(vec![f0, f1]);
    }

    if let Some(q) = quantum_denominator {
        allocate_split_fractions_coupled_discrete(caps, floors, rows_a, rows_b, q)
    } else {
        allocate_split_fractions_coupled_continuous(caps, floors, rows_a, rows_b)
    }
}

/// Continuous coupled-quota split allocator for `k >= 3`: coupled water-filling followed by an
/// exact small primal simplex fallback (Bland's rule, bounded dimensions) blended with the
/// water-filled point for interior balance.
fn allocate_split_fractions_coupled_continuous(
    caps: &[f64],
    floors: &[f64],
    rows_a: &[f64],
    rows_b: &[f64],
) -> Option<Vec<f64>> {
    let k = caps.len();
    let num_rows = rows_b.len();

    let mut sum_floor = 0.0;
    let mut sum_cap = 0.0;
    let mut u_box = vec![0.0; k];
    for j in 0..k {
        if floors[j] > caps[j] + 1e-12 {
            return None;
        }
        u_box[j] = (caps[j] - floors[j]).max(0.0);
        sum_floor += floors[j];
        sum_cap += caps[j];
    }
    if sum_floor > 1.0 + 1e-12 || sum_cap + 1e-12 < 1.0 {
        return None;
    }
    let r_total = (1.0 - sum_floor).max(0.0);

    let mut r_rhs = vec![0.0; num_rows];
    for m in 0..num_rows {
        let mut base = 0.0;
        for j in 0..k {
            base += rows_a[m * k + j] * floors[j];
        }
        if base > rows_b[m] + EPSILON {
            return None;
        }
        r_rhs[m] = (rows_b[m] - base).max(0.0);
    }

    // Stage 2a: Coupled water-filling.
    let mut y = vec![0.0; k];
    let mut rem_b = r_rhs.clone();
    let mut delta = r_total;
    let mut active: Vec<usize> = (0..k).collect();
    let mut slacks = vec![0.0; k];

    for _ in 0..(k + num_rows + 4) {
        if delta <= 1e-12 || active.is_empty() {
            break;
        }
        // Compute effective slack and drop saturated indices BEFORE step calculation (prevents 0/0).
        let mut next_active = Vec::with_capacity(active.len());
        let mut sum_d = 0.0;
        for &j in &active {
            let mut s = (u_box[j] - y[j]).max(0.0);
            for m in 0..num_rows {
                let a = rows_a[m * k + j];
                if a > EPSILON {
                    s = s.min(rem_b[m].max(0.0) / a);
                }
            }
            if s > EPSILON {
                slacks[j] = s;
                sum_d += s;
                next_active.push(j);
            } else {
                slacks[j] = 0.0;
            }
        }
        active = next_active;
        if active.is_empty() || sum_d <= EPSILON {
            break;
        }

        let mut theta = delta / sum_d;
        for &j in &active {
            theta = theta.min((u_box[j] - y[j]).max(0.0) / slacks[j]);
        }
        for m in 0..num_rows {
            let mut ad = 0.0;
            for &j in &active {
                ad += rows_a[m * k + j] * slacks[j];
            }
            if ad > EPSILON {
                theta = theta.min(rem_b[m].max(0.0) / ad);
            }
        }
        if theta <= 1e-15 {
            break;
        }
        for &j in &active {
            y[j] += theta * slacks[j];
        }
        delta = (delta - theta * sum_d).max(0.0);
        for m in 0..num_rows {
            let mut ad = 0.0;
            for &j in &active {
                ad += rows_a[m * k + j] * slacks[j];
            }
            rem_b[m] = (rem_b[m] - theta * ad).max(0.0);
        }
    }

    // Stage 2b: Exact small primal simplex fallback if coupled water-filling left a deficit.
    if delta > 1e-12 {
        if k > 32 || num_rows > 64 {
            return None;
        }
        let y_star = simplex_max_sum(k, rows_a, &r_rhs, &u_box)?;
        let z_star: f64 = y_star.iter().sum();
        if z_star + 1e-12 < r_total {
            return None;
        }
        let sum_wf: f64 = y.iter().sum();
        let denom = z_star - sum_wf;
        if denom > 1e-15 {
            let lambda = ((r_total - sum_wf) / denom).clamp(0.0, 1.0);
            for j in 0..k {
                y[j] = (1.0 - lambda) * y[j] + lambda * y_star[j];
            }
        } else {
            y = y_star;
        }
    }

    let mut fracs = vec![0.0; k];
    let mut sum_f = 0.0;
    for j in 0..k {
        let f = floors[j] + y[j];
        if f + 1e-12 < floors[j] || f > caps[j] + 1e-12 {
            return None;
        }
        fracs[j] = if f <= EPSILON { 0.0 } else { f };
        sum_f += fracs[j];
    }
    if (sum_f - 1.0).abs() > 1e-9 {
        return None;
    }
    for m in 0..num_rows {
        let mut lhs = 0.0;
        for j in 0..k {
            lhs += rows_a[m * k + j] * fracs[j];
        }
        if lhs > rows_b[m] + EPSILON {
            return None;
        }
    }
    Some(fracs)
}

/// Exact small primal simplex solver (Bland's rule, zero Phase-I since `y = 0` is primal feasible)
/// for `max sum_{j=0}^{k-1} y_j` subject to `A y <= r`, `0 <= y <= u`.
fn simplex_max_sum(k: usize, rows_a: &[f64], r_rhs: &[f64], u_box: &[f64]) -> Option<Vec<f64>> {
    let m = r_rhs.len();
    let p = m + k;
    let mut tab = vec![0.0_f64; p * k];
    let mut rhs = vec![0.0_f64; p];
    let mut obj = vec![1.0_f64; k];
    let mut basis: Vec<usize> = (k..(k + p)).collect();
    let mut nonbasis: Vec<usize> = (0..k).collect();

    for i in 0..m {
        for j in 0..k {
            tab[i * k + j] = rows_a[i * k + j];
        }
        rhs[i] = r_rhs[i].max(0.0);
    }
    for j in 0..k {
        tab[(m + j) * k + j] = 1.0;
        rhs[m + j] = u_box[j].max(0.0);
    }

    let max_pivots = 4 * (m + k).max(1);
    for _ in 0..max_pivots {
        // Bland's rule: entering column with obj[c] > 1e-11 and smallest variable index.
        let mut enter_col: Option<usize> = None;
        let mut enter_var = usize::MAX;
        for c in 0..k {
            if obj[c] > 1e-11 && nonbasis[c] < enter_var {
                enter_var = nonbasis[c];
                enter_col = Some(c);
            }
        }
        let Some(q) = enter_col else {
            break;
        };

        // Bland's rule: leaving row minimizing rhs[i] / tab[i, q], ties broken by basis[i].
        let mut leave_row: Option<usize> = None;
        let mut best_ratio = f64::INFINITY;
        let mut leave_var = usize::MAX;
        for i in 0..p {
            let a = tab[i * k + q];
            if a > 1e-11 {
                let ratio = rhs[i].max(0.0) / a;
                if ratio < best_ratio - 1e-12
                    || ((ratio - best_ratio).abs() <= 1e-12 && basis[i] < leave_var)
                {
                    best_ratio = ratio;
                    leave_var = basis[i];
                    leave_row = Some(i);
                }
            }
        }
        let piv_row = leave_row?;

        // Dictionary pivot on (piv_row, q).
        let inv_piv = 1.0 / tab[piv_row * k + q];
        rhs[piv_row] *= inv_piv;
        for c in 0..k {
            if c == q {
                tab[piv_row * k + c] = inv_piv;
            } else {
                tab[piv_row * k + c] *= inv_piv;
            }
        }
        for i in 0..p {
            if i == piv_row {
                continue;
            }
            let factor = tab[i * k + q];
            if factor.abs() <= 1e-15 {
                continue;
            }
            rhs[i] -= factor * rhs[piv_row];
            for c in 0..k {
                if c == q {
                    tab[i * k + c] = -factor * inv_piv;
                } else {
                    tab[i * k + c] -= factor * tab[piv_row * k + c];
                }
            }
        }
        let obj_factor = obj[q];
        if obj_factor.abs() > 1e-15 {
            for c in 0..k {
                if c == q {
                    obj[c] = -obj_factor * inv_piv;
                } else {
                    obj[c] -= obj_factor * tab[piv_row * k + c];
                }
            }
        }
        std::mem::swap(&mut basis[piv_row], &mut nonbasis[q]);
    }

    let mut y_star = vec![0.0; k];
    for i in 0..p {
        if basis[i] < k {
            y_star[basis[i]] = rhs[i].max(0.0);
        }
    }
    Some(y_star)
}

/// Discrete integer-tick (`quantum_denominator = Some(q)`) coupled-quota allocator for `k >= 3`.
fn allocate_split_fractions_coupled_discrete(
    caps: &[f64],
    floors: &[f64],
    rows_a: &[f64],
    rows_b: &[f64],
    q: u32,
) -> Option<Vec<f64>> {
    if q < 2 {
        return None;
    }
    let k = caps.len();
    let num_rows = rows_b.len();
    let qf = q as f64;
    let q_u64 = q as u64;
    let tick_eps = (qf * 64.0 * f64::EPSILON).clamp(1e-12, 1e-4);

    let mut lo = vec![0u64; k];
    let mut hi = vec![0u64; k];
    for j in 0..k {
        lo[j] = (floors[j] * qf - tick_eps).ceil().max(1.0) as u64;
        hi[j] = (caps[j] * qf + tick_eps).floor().max(0.0) as u64;
        if lo[j] > hi[j] {
            return None;
        }
    }
    let sum_lo: u64 = lo.iter().sum();
    let sum_hi: u64 = hi.iter().sum();
    if sum_lo > q_u64 || sum_hi < q_u64 {
        return None;
    }

    let mut rem_b = vec![0.0; num_rows];
    for m in 0..num_rows {
        let mut base = 0.0;
        for j in 0..k {
            base += rows_a[m * k + j] * ((lo[j] as f64) / qf);
        }
        if base > rows_b[m] + EPSILON {
            return None;
        }
        rem_b[m] = (rows_b[m] - base).max(0.0);
    }

    let can_add_one = |ticks: &[u64], j: usize, rem_b: &[f64]| -> bool {
        if ticks[j] >= hi[j] {
            return false;
        }
        (0..num_rows).all(|m| rows_a[m * k + j] / qf <= rem_b[m] + EPSILON)
    };

    // Stage 3a: Integer-tick coupled water-filling.
    let mut ticks = lo.clone();
    let mut rem = q_u64 - sum_lo;
    let mut eff_slack = vec![0u64; k];
    let mut add_vec = vec![0u64; k];
    let mut remainders: Vec<(f64, usize)> = Vec::with_capacity(k);

    while rem > 0 {
        let mut total_s: u64 = 0;
        for j in 0..k {
            let mut s = hi[j] - ticks[j];
            if s > 0 {
                for m in 0..num_rows {
                    let a = rows_a[m * k + j];
                    if a > EPSILON {
                        let max_t = ((rem_b[m].max(0.0) + EPSILON) * qf / a).floor().max(0.0) as u64;
                        s = s.min(max_t);
                    }
                }
            }
            eff_slack[j] = s;
            total_s += s;
        }
        if total_s == 0 {
            break;
        }

        remainders.clear();
        let mut added_total = 0u64;
        for j in 0..k {
            if eff_slack[j] == 0 {
                add_vec[j] = 0;
                continue;
            }
            let exact = (rem as f64) * (eff_slack[j] as f64 / total_s as f64);
            let add = (exact.floor() as u64).min(eff_slack[j]);
            add_vec[j] = add;
            added_total += add;
            remainders.push((exact - (add as f64), j));
        }

        // Scale batch step down if coupled rows would overshoot.
        if added_total > 0 {
            let mut scale = 1.0_f64;
            for m in 0..num_rows {
                let mut lhs = 0.0;
                for j in 0..k {
                    lhs += rows_a[m * k + j] * ((add_vec[j] as f64) / qf);
                }
                if lhs > rem_b[m] + EPSILON {
                    scale = scale.min(rem_b[m].max(0.0) / lhs);
                }
            }
            if scale < 1.0 {
                added_total = 0;
                for add in &mut add_vec {
                    *add = ((*add as f64) * scale).floor().max(0.0) as u64;
                    added_total += *add;
                }
            }
        }

        if added_total > 0 {
            for j in 0..k {
                ticks[j] += add_vec[j];
            }
            for m in 0..num_rows {
                let mut used = 0.0;
                for j in 0..k {
                    used += rows_a[m * k + j] * ((ticks[j] as f64) / qf);
                }
                rem_b[m] = (rows_b[m] - used).max(0.0);
            }
            rem -= added_total;
        } else {
            // Largest-remainder single-tick greedy step respecting coupled rows.
            remainders.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let mut placed_any = false;
            for &(_, j) in &remainders {
                if rem == 0 {
                    break;
                }
                if can_add_one(&ticks, j, &rem_b) {
                    ticks[j] += 1;
                    for m in 0..num_rows {
                        rem_b[m] = (rem_b[m] - rows_a[m * k + j] / qf).max(0.0);
                    }
                    rem -= 1;
                    placed_any = true;
                }
            }
            if !placed_any {
                break;
            }
        }
    }

    // Stage 3b: Continuous LP + safe integer rounding fallback if Stage 3a left a deficit.
    if rem > 0 {
        let floors_q: Vec<f64> = lo.iter().map(|&v| (v as f64) / qf).collect();
        let caps_q: Vec<f64> = hi.iter().map(|&v| (v as f64) / qf).collect();
        let f_star = allocate_split_fractions_coupled_continuous(&caps_q, &floors_q, rows_a, rows_b)?;

        let mut rounded = vec![0u64; k];
        for j in 0..k {
            rounded[j] = ((f_star[j] * qf).floor().max(0.0) as u64).clamp(lo[j], hi[j]);
        }
        let mut sum_r: u64 = rounded.iter().sum();
        while sum_r > q_u64 {
            let mut dec_j: Option<usize> = None;
            let mut min_frac = f64::INFINITY;
            for j in 0..k {
                if rounded[j] > lo[j] {
                    let frac = f_star[j] * qf - (rounded[j] as f64);
                    if frac < min_frac {
                        min_frac = frac;
                        dec_j = Some(j);
                    }
                }
            }
            let j = dec_j?;
            rounded[j] -= 1;
            sum_r -= 1;
        }

        // Recompute exact remaining budgets for rounded ticks.
        let mut rb = vec![0.0; num_rows];
        for m in 0..num_rows {
            let mut used = 0.0;
            for j in 0..k {
                used += rows_a[m * k + j] * ((rounded[j] as f64) / qf);
            }
            if used > rows_b[m] + EPSILON {
                return None;
            }
            rb[m] = rows_b[m] - used;
        }

        let mut deficit = q_u64 - sum_r;
        if deficit > 0 {
            let mut order: Vec<(f64, usize)> = (0..k)
                .map(|j| (f_star[j] * qf - (rounded[j] as f64), j))
                .collect();
            order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            while deficit > 0 {
                let mut progressed = false;
                for &(_, j) in &order {
                    if deficit == 0 {
                        break;
                    }
                    if can_add_one(&rounded, j, &rb) {
                        rounded[j] += 1;
                        for m in 0..num_rows {
                            rb[m] -= rows_a[m * k + j] / qf;
                        }
                        deficit -= 1;
                        progressed = true;
                    }
                }
                if !progressed {
                    break;
                }
            }
        }

        // Bounded 1-for-2 tick exchange (+e_i + e_j - e_p) if deficit still remains.
        if deficit > 0 && k <= 16 {
            'exchange: while deficit > 0 {
                for p in 0..k {
                    if rounded[p] <= lo[p] {
                        continue;
                    }
                    for i in 0..k {
                        if i == p || rounded[i] >= hi[i] {
                            continue;
                        }
                        for j in i..k {
                            if j == p {
                                continue;
                            }
                            let need_j = if i == j { 2 } else { 1 };
                            if rounded[j] + need_j > hi[j] {
                                continue;
                            }
                            let ok = (0..num_rows).all(|m| {
                                let delta = (rows_a[m * k + i] + rows_a[m * k + j]
                                    - rows_a[m * k + p])
                                    / qf;
                                delta <= rb[m] + EPSILON
                            });
                            if ok {
                                rounded[p] -= 1;
                                rounded[i] += 1;
                                rounded[j] += 1;
                                for m in 0..num_rows {
                                    let delta = (rows_a[m * k + i] + rows_a[m * k + j]
                                        - rows_a[m * k + p])
                                        / qf;
                                    rb[m] -= delta;
                                }
                                deficit -= 1;
                                continue 'exchange;
                            }
                        }
                    }
                }
                break;
            }
        }

        if deficit > 0 {
            return None;
        }
        ticks = rounded;
    }

    // Final exact verification of tick sum, box bounds, and coupled rows.
    let final_sum: u64 = ticks.iter().sum();
    if final_sum != q_u64 {
        return None;
    }
    for j in 0..k {
        if ticks[j] < lo[j] || ticks[j] > hi[j] {
            return None;
        }
    }
    for m in 0..num_rows {
        let mut used = 0.0;
        for j in 0..k {
            used += rows_a[m * k + j] * ((ticks[j] as f64) / qf);
        }
        if used > rows_b[m] + EPSILON {
            return None;
        }
    }
    Some(ticks.into_iter().map(|t| (t as f64) / qf).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{GoalSpec, SplitSpec};
    use crate::verifier::{verify_independent_full, SplitPart};

    #[test]
    fn compile_rejects_invalid_target_demand_on_unknown_target() {
        let mut p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .done()
            .build();
        let mut bad_map = BTreeMap::new();
        bad_map.insert("cpu".to_string(), -5.0);
        p.units
            .get_mut("u0")
            .unwrap()
            .target_demand
            .insert("unknown_target".to_string(), bad_map);
        assert!(matches!(
            CompiledModel::compile(p.clone()),
            Err(CompileError::InvalidDemand { .. })
        ));

        p.units
            .get_mut("u0")
            .unwrap()
            .target_demand
            .get_mut("unknown_target")
            .unwrap()
            .insert("cpu".to_string(), f64::NAN);
        assert!(matches!(
            CompiledModel::compile(p),
            Err(CompileError::InvalidDemand { .. })
        ));
    }

    #[test]
    fn discrete_quantum_large_denominators_survive_ulp_roundtrip() {
        for q in [65_774_u32, 100_000, 1_000_000, u32::MAX] {
            let qf = q as f64;
            let k0 = (q / 2) as u64;
            let k1 = (q as u64) - k0;
            // Tight equality caps == floors: exercises exact ULP round-trip of `(k / q) * q`.
            let f0 = (k0 as f64) / qf;
            let f1 = (k1 as f64) / qf;
            let alloc = allocate_split_fractions(&[f0, f1], &[f0, f1], Some(q));
            assert!(alloc.is_some(), "uncoupled q={q} failed ULP round-trip");

            let alloc_c2 = allocate_split_fractions_coupled(
                &[f0, f1],
                &[f0, f1],
                &[1.0, 1.0],
                &[1.0],
                Some(q),
            );
            assert!(alloc_c2.is_some(), "coupled k=2 q={q} failed ULP round-trip");

            let a = (q / 3) as u64;
            let b = (q / 3) as u64;
            let c = (q as u64) - a - b;
            let fa = (a as f64) / qf;
            let fb = (b as f64) / qf;
            let fc = (c as f64) / qf;
            let alloc_c3 = allocate_split_fractions_coupled(
                &[fa, fb, fc],
                &[fa, fb, fc],
                &[1.0, 1.0, 1.0],
                &[1.0],
                Some(q),
            );
            assert!(alloc_c3.is_some(), "coupled k=3 q={q} failed ULP round-trip");

            // End-to-end find_best_split + independent verifier check.
            let mut p = Problem::builder()
                .target("t0")
                .capacity([("cpu", (k0 as f64) / qf * 100.0)])
                .done()
                .target("t1")
                .capacity([("cpu", (k1 as f64) / qf * 100.0)])
                .done()
                .unit("u0")
                .demand([("cpu", 100.0)])
                .done()
                .capacity_limit("cpu", 1.0)
                .build();
            p.units.get_mut("u0").unwrap().split = Some(SplitSpec {
                quantum_denominator: Some(q),
                min_fraction: Some(f0.min(f1)),
                ..Default::default()
            });
            let model = CompiledModel::compile(p.clone()).unwrap();
            let state = model.initial_state_for_solving();
            let (parts, _) = state
                .find_best_split(&model, 0)
                .unwrap_or_else(|| panic!("find_best_split failed for q={q}"));
            let mut split_map = BTreeMap::new();
            split_map.insert(
                "u0".to_string(),
                parts
                    .iter()
                    .map(|&(t, fraction)| SplitPart {
                        target: model.target_names[t].clone(),
                        fraction,
                    })
                    .collect(),
            );
            let viols = verify_independent_full(&p, &BTreeMap::new(), &split_map);
            assert!(viols.is_empty(), "q={q} produced violations: {viols:?}");
        }
    }

    #[test]
    fn find_best_split_probes_non_prefix_heterogeneous_floors() {
        // t0 and t1 have better affinity but demand=10 -> min_amount=6 gives floor 0.6 each
        // (0.6 + 0.6 = 1.2 > 1.0, infeasible prefix!). t2 has demand=15 -> floor 6/15 = 0.4.
        // Valid non-prefix split: [(t0, 0.6), (t2, 0.4)].
        let mut p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 6.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 6.0)])
            .done()
            .target("t2")
            .capacity([("cpu", 7.5)])
            .done()
            .unit("u0")
            .demand([("cpu", 10.0)])
            .prefer_target("t0", 10.0)
            .prefer_target("t1", 9.0)
            .prefer_target("t2", 1.0)
            .done()
            .capacity_limit("cpu", 1.0)
            .goal(GoalSpec::affinity().priority(0))
            .build();
        let u0_spec = p.units.get_mut("u0").unwrap();
        u0_spec.split = Some(SplitSpec {
            max_parts: Some(2),
            min_amount: Some(BTreeMap::from([("cpu".to_string(), 6.0)])),
            ..Default::default()
        });
        u0_spec
            .target_demand
            .insert("t2".to_string(), BTreeMap::from([("cpu".to_string(), 15.0)]));

        let model = CompiledModel::compile(p.clone()).unwrap();
        let state = model.initial_state_for_solving();
        let (parts, _) = state
            .find_best_split(&model, 0)
            .expect("must find non-prefix [(t0, 0.6), (t2, 0.4)] split");
        assert_eq!(parts.len(), 2);
        let mut split_map = BTreeMap::new();
        split_map.insert(
            "u0".to_string(),
            parts
                .iter()
                .map(|&(t, fraction)| SplitPart {
                    target: model.target_names[t].clone(),
                    fraction,
                })
                .collect(),
        );
        let viols = verify_independent_full(&p, &BTreeMap::new(), &split_map);
        assert!(viols.is_empty(), "unexpected violations: {viols:?}");
    }

    #[test]
    fn place_and_unplace_split_counts_sub_epsilon_churn_with_exact_parity() {
        let p = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("mem", 1e13)])
            .done()
            .target("t1")
            .capacity([("mem", 1e13)])
            .done()
            .unit("u0")
            .demand([("mem", 1e12)])
            .assigned("t0")
            .splittable(true)
            .done()
            .build();
        let model = CompiledModel::compile(p).unwrap();
        let mut state = AssignmentState::new(&model);
        let t0 = model.target_index["t0"];
        let t1 = model.target_index["t1"];
        state.place_split(&model, 0, vec![(t0, 1.0 - 5e-10), (t1, 5e-10)]);
        assert_eq!(state.total_moves, 1);
        assert_eq!(state.outgoing_moves[t0], 1);
        assert_eq!(state.incoming_moves[t1], 1);
        assert!((state.moved_resource[0] - 500.0).abs() < 1e-6);

        state.unplace_split(&model, 0);
        assert_eq!(state.total_moves, 0);
        assert_eq!(state.outgoing_moves[t0], 0);
        assert_eq!(state.incoming_moves[t1], 0);
        assert_eq!(state.moved_resource[0], 0.0);
    }

    #[test]
    fn delta_violation_place_matches_violation_score_across_all_fast_constraints() {
        use crate::model::ResourceChurnLimit;

        // Combine unscoped & scoped transient Capacity, hard Quota, Drain, Spread
        // (max_per_target + max_per_scope + min_scopes), MaxChurn (total + per-target +
        // moved_resource), and MaxDistinctGroups, and verify exact delta parity for every
        // `(unit, target)` transition.
        let p = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r0")
            .label("tier", "a")
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r0")
            .label("tier", "a")
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r1")
            .label("tier", "b")
            .done()
            .target("t3")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r1")
            .label("tier", "b")
            .done()
            .unit("u0")
            .demand([("cpu", 6.0)])
            .group("svc", "s0")
            .group("tenant", "g0")
            .assigned("t0")
            .done()
            .unit("u1")
            .demand([("cpu", 6.0)])
            .group("svc", "s0")
            .group("tenant", "g1")
            .assigned("t0")
            .done()
            .unit("u2")
            .demand([("cpu", 5.0)])
            .group("svc", "s0")
            .group("tenant", "g2")
            .assigned("t1")
            .done()
            .unit("u3")
            .demand([("cpu", 4.0)])
            .group("svc", "s1")
            .group("tenant", "g3")
            .assigned("t3")
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: true,
            })
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(0.8),
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: true,
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("tier", "a")],
                resource: "cpu".to_string(),
                max_absolute: Some(12.0),
                max_share: None,
                soft: false,
            })
            .constraint(ConstraintSpec::Drain {
                targets: vec!["t3".to_string()],
            })
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                max_per_target: Some(1),
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: Some(2),
                min_scopes: Some(2),
                where_unit: vec![],
            })
            .constraint(ConstraintSpec::MaxDistinctGroups {
                group: "tenant".to_string(),
                scope: Some("rack".to_string()),
                on_target_label: None,
                where_unit: vec![],
                max_distinct: 2,
            })
            .constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(1),
                max_moves_per_target: Some(1),
                max_moved_resource: Some(ResourceChurnLimit {
                    resource: "cpu".to_string(),
                    max_absolute: 5.0,
                }),
            })
            .build();

        let model = CompiledModel::compile(p).unwrap();
        let mut state = AssignmentState::new(&model);
        for u in 0..model.num_units() {
            if let Some(t) = model.initial_assignment[u] {
                state.place(&model, u, t);
            }
        }

        // Check removing and re-placing each unit onto every target (including empty, partial,
        // overloaded, and moved configurations).
        for step in 0..2 {
            if step == 1 {
                // Create a moved state so MaxChurn counters are non-zero.
                state.unplace(&model, 0);
                state.place(&model, 0, 2);
            }
            for u in 0..model.num_units() {
                let orig = state.unit_to_target[u].unwrap();
                state.unplace(&model, u);
                let v_before = state.violation_score(&model);
                for t in 0..model.num_targets() {
                    let dv = state.delta_violation_place(&model, u, t);
                    state.place(&model, u, t);
                    let v_after = state.violation_score(&model);
                    state.unplace(&model, u);
                    let exact_dv = v_after - v_before;
                    assert!(
                        (dv - exact_dv).abs() <= 1e-8,
                        "step={step} u={u} t={t}: delta_violation_place={dv} != exact={exact_dv}"
                    );
                }
                state.place(&model, u, orig);
            }
        }
    }

    #[test]
    fn factored_scope_preferences_additive_overlap_and_verifier_parity() {
        use crate::model::{GoalSpec, PreferenceSpec};
        use crate::solver::{Budget, GreedyEngine, LocalSearchEngine, Solver};
        use crate::verifier::verify_independent_full;

        let p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .scope("zone", "us-east")
            .scope("rack", "r0")
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .scope("zone", "us-east")
            .scope("rack", "r1")
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .scope("zone", "us-west")
            .scope("rack", "r0")
            .done()
            .target("t3")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 2.0)])
            .prefer_target("t0", 3.0)
            .prefer_scope("zone", "us-east", 5.0)
            .prefer_scope("rack", "r0", -2.0)
            .prefer_scope("zone", "us-east", 1.5) // duplicate scope pref adds
            .done()
            .unit("u1")
            .demand([("cpu", 2.0)])
            .prefer_scope("zone", "us-west", 4.0)
            .prefer_scope("rack", "r0", 7.0)
            .prefer_target("t2", -1.0)
            .done()
            .goal(GoalSpec::affinity().priority(0))
            .build();

        let model = CompiledModel::compile(p.clone()).expect("compile");
        assert_eq!(model.scope_pref_key_count, 2);
        // Explicit target preferences stay strictly in unit_affinity_sparse.
        assert_eq!(model.unit_affinity_sparse[0].len(), 1);
        assert_eq!(model.unit_affinity_sparse[1].len(), 1);

        let t0 = model.target_index["t0"];
        let t1 = model.target_index["t1"];
        let t2 = model.target_index["t2"];
        let t3 = model.target_index["t3"];
        let u0 = model.unit_index["u0"];
        let u1 = model.unit_index["u1"];

        // u0: t0 = 3 + (5 + 1.5) - 2 = 7.5; t1 = 6.5; t2 = -2.0; t3 = 0.0.
        assert!((model.affinity_for(u0, t0) - 7.5).abs() < 1e-12);
        assert!((model.affinity_for(u0, t1) - 6.5).abs() < 1e-12);
        assert!((model.affinity_for(u0, t2) - (-2.0)).abs() < 1e-12);
        assert!((model.affinity_for(u0, t3) - 0.0).abs() < 1e-12);

        // u1: t0 = 7.0; t1 = 0.0; t2 = 4 + 7 - 1 = 10.0; t3 = 0.0.
        assert!((model.affinity_for(u1, t0) - 7.0).abs() < 1e-12);
        assert!((model.affinity_for(u1, t1) - 0.0).abs() < 1e-12);
        assert!((model.affinity_for(u1, t2) - 10.0).abs() < 1e-12);
        assert!((model.affinity_for(u1, t3) - 0.0).abs() < 1e-12);

        let sol_g = GreedyEngine
            .solve(&p, Budget::default())
            .expect("greedy solve");
        let sol_ls = LocalSearchEngine
            .solve(&p, Budget::default())
            .expect("ls solve");
        for sol in [&sol_g, &sol_ls] {
            assert_eq!(sol.assignments.get("u0").map(String::as_str), Some("t0"));
            assert_eq!(sol.assignments.get("u1").map(String::as_str), Some("t2"));
            let violations = verify_independent_full(&p, &sol.assignments, &sol.split_assignments);
            assert!(violations.is_empty(), "violations: {:?}", violations);
            assert!((sol.objective.tiers[&0] - (-17.5)).abs() < 1e-9);
        }

        // Non-finite overflow across duplicate scope preferences is rejected.
        let mut p_ovf = p.clone();
        let u0_ovf = p_ovf.units.get_mut("u0").unwrap();
        u0_ovf.prefer.push(PreferenceSpec {
            target: None,
            scope: Some("zone".to_string()),
            scope_value: Some("us-east".to_string()),
            score: f64::MAX,
        });
        u0_ovf.prefer.push(PreferenceSpec {
            target: None,
            scope: Some("zone".to_string()),
            scope_value: Some("us-east".to_string()),
            score: f64::MAX,
        });
        assert!(matches!(
            CompiledModel::compile(p_ovf),
            Err(CompileError::InvalidPreference { .. })
        ));

        // Non-finite overflow across explicit target + scope preference is rejected.
        let mut p_ovf2 = p.clone();
        let u0_spec = p_ovf2.units.get_mut("u0").unwrap();
        u0_spec.prefer = vec![
            PreferenceSpec {
                target: Some("t0".to_string()),
                scope: None,
                scope_value: None,
                score: f64::MAX * 0.75,
            },
            PreferenceSpec {
                target: None,
                scope: Some("zone".to_string()),
                scope_value: Some("us-east".to_string()),
                score: f64::MAX * 0.75,
            },
        ];
        assert!(matches!(
            CompiledModel::compile(p_ovf2),
            Err(CompileError::InvalidPreference { .. })
        ));

        // Zero-overhead check: problem without scope preferences allocates empty tables.
        let p_no_scope = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .prefer_target("t0", 2.0)
            .done()
            .goal(GoalSpec::affinity().priority(0))
            .build();
        let m_no_scope = CompiledModel::compile(p_no_scope).expect("compile");
        assert_eq!(m_no_scope.scope_pref_key_count, 0);
        assert!(m_no_scope.scope_pref_key_index.is_empty());
        assert!(m_no_scope.scope_pref_val_index.is_empty());
        assert!(m_no_scope.target_scope_pref_val.is_empty());
        assert!(m_no_scope.scope_pref_targets.is_empty());
        assert!(m_no_scope.unit_scope_prefs.is_empty());
    }

    #[test]
    fn spread_hybrid_occupancy_dense_atomic_and_splittable_parity() {
        let p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r0")
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r0")
            .done()
            .target("t2")
            .capacity([("cpu", 10.0)])
            .scope("rack", "r1")
            .done()
            .target("t3")
            .capacity([("cpu", 10.0)])
            .done() // missing rack scope
            .unit("u0")
            .demand([("cpu", 1.0)])
            .group("svc", "api")
            .done()
            .unit("u1")
            .demand([("cpu", 1.0)])
            .group("svc", "api")
            .done()
            .unit("u2")
            .demand([("cpu", 2.0)])
            .group("svc", "api")
            .splittable(true)
            .done()
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                max_per_target: Some(1),
                scope: Some("rack".to_string()),
                on_target_label: None,
                max_per_scope: Some(2),
                min_scopes: Some(2),
                where_unit: vec![],
            })
            .build();

        let model = CompiledModel::compile(p).expect("compile");
        assert!(model.has_spread_occupancy_tables);
        assert_eq!(model.spread_target_table_sizes, vec![4]);
        assert_eq!(model.spread_scope_table_sizes, vec![(1, 2)]);
        assert!(model.spread_target_sparse_caps.is_empty());

        let mut state = AssignmentState::new(&model);
        // Place u0 atomically on t0 (r0), and u2 split across t1 (r0) and t2 (r1).
        state.place(&model, 0, 0);
        state.place_split(&model, 2, vec![(1, 0.5), (2, 0.5)]);

        // Now r0 has 2 parts (t0, t1) -> max_per_scope=2 hit; r1 has 1 part (t2).
        assert!(!state.fast_can_place(&model, 1, 0)); // max_per_target & max_per_scope
        assert!(!state.fast_can_place(&model, 1, 1)); // max_per_target & max_per_scope
        assert!(!state.fast_can_place(&model, 1, 2)); // max_per_target
        assert!(state.fast_can_place(&model, 1, 3)); // t3 has no rack, distinct=2 >= min_scopes=2

        // Exact Phase A delta_violation_place parity for u1 on every target (including missing scope).
        let v_before = state.violation_score(&model);
        for t in 0..model.num_targets() {
            let dv = state.delta_violation_place(&model, 1, t);
            state.place(&model, 1, t);
            let v_after = state.violation_score(&model);
            state.unplace(&model, 1);
            assert!(
                (dv - (v_after - v_before)).abs() < 1e-9,
                "t={t}: dv={dv} != exact={}",
                v_after - v_before
            );
        }

        // Unplace split unit u2 and verify all counters return cleanly to u0-only state.
        state.unplace_split(&model, 2);
        assert_eq!(state.spread_placed_parts[0][0], 1);
        assert_eq!(state.spread_distinct_scopes[0][0], 1);
        assert_eq!(state.spread_target_counts[0][0], 1);
        assert_eq!(state.spread_target_counts[0][1], 0);
        assert_eq!(state.spread_target_counts[0][2], 0);

        // Unplace u0 -> all counters zero.
        state.unplace(&model, 0);
        assert_eq!(state.spread_placed_parts[0][0], 0);
        assert_eq!(state.spread_distinct_scopes[0][0], 0);
        assert!(state.spread_target_counts[0].iter().all(|&c| c == 0));
    }

    #[test]
    fn spread_hybrid_occupancy_sparse_and_tiny_buckets_parity() {
        // 1,001 buckets x 1,000 targets = 1,001,000 > MAX_SPREAD_TARGET_SLOTS (1,000,000),
        // triggering Tier-2 sparse map for large buckets (> 16 units) and Tier-3 inline scan
        // for tiny buckets (<= 16 units).
        let mut b = Problem::builder();
        for t in 0..1000 {
            b = b
                .target(format!("t{t:04}"))
                .capacity([("cpu", 100.0)])
                .done();
        }
        // Large bucket "big" with 20 units (> 16).
        for i in 0..20 {
            b = b
                .unit(format!("big_{i:02}"))
                .demand([("cpu", 1.0)])
                .group("svc", "big")
                .done();
        }
        // Tiny bucket "tiny" with 4 units (<= 16).
        for i in 0..4 {
            b = b
                .unit(format!("tiny_{i:02}"))
                .demand([("cpu", 1.0)])
                .group("svc", "tiny")
                .done();
        }
        // 999 singleton buckets to push num_buckets to 1,001.
        for i in 0..999 {
            b = b
                .unit(format!("solo_{i:04}"))
                .demand([("cpu", 1.0)])
                .group("svc", format!("s{i:04}"))
                .done();
        }
        let p = b
            .constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                max_per_target: Some(1),
                scope: None,
                on_target_label: None,
                max_per_scope: None,
                min_scopes: None,
                where_unit: vec![],
            })
            .build();

        let model = CompiledModel::compile(p).expect("compile");
        assert!(model.has_spread_occupancy_tables);
        assert!(model.spread_target_table_sizes.is_empty());
        assert_eq!(model.spread_target_sparse_caps, vec![20]);
        assert!(matches!(
            &model.constraints[0],
            CompiledConstraint::Spread {
                target_dense_idx: None,
                target_sparse_idx: Some(0),
                ..
            }
        ));

        let mut state = AssignmentState::new(&model);
        let big0 = model.unit_index["big_00"];
        let big1 = model.unit_index["big_01"];
        let tiny0 = model.unit_index["tiny_00"];
        let tiny1 = model.unit_index["tiny_01"];

        // Place big0 on t0 and tiny0 on t0.
        state.place(&model, big0, 0);
        state.place(&model, tiny0, 0);
        assert_eq!(state.spread_target_sparse[0].len(), 1); // only "big" uses sparse map!

        // Both big1 and tiny1 must be rejected on t0 and allowed on t1.
        assert!(!state.fast_can_place(&model, big1, 0));
        assert!(state.fast_can_place(&model, big1, 1));
        assert!(!state.fast_can_place(&model, tiny1, 0));
        assert!(state.fast_can_place(&model, tiny1, 1));
        assert!(!state.check_place(&model, big1, 0).is_empty());
        assert!(!state.check_place(&model, tiny1, 0).is_empty());

        // Exact Phase A delta_violation_place parity on both sparse (big1) and tiny (tiny1).
        for u in [big1, tiny1] {
            let v_before = state.violation_score(&model);
            for t in [0usize, 1usize] {
                let dv = state.delta_violation_place(&model, u, t);
                state.place(&model, u, t);
                let v_after = state.violation_score(&model);
                state.unplace(&model, u);
                assert!(
                    (dv - (v_after - v_before)).abs() < 1e-9,
                    "u={u} t={t}: dv={dv} != exact={}",
                    v_after - v_before
                );
            }
        }

        // Unplacing big0 must prune its zero-count key from spread_target_sparse.
        state.unplace(&model, big0);
        assert!(state.spread_target_sparse[0].is_empty());
    }

    #[test]
    fn sort_demand_is_scale_invariant_across_resource_units() {
        let p_gb = Problem::builder()
            .target("n0")
            .capacity([("cpu", 10.0), ("ram", 100.0)])
            .done()
            .unit("cpu_heavy")
            .demand([("cpu", 8.0), ("ram", 10.0)])
            .done()
            .unit("ram_heavy")
            .demand([("cpu", 1.0), ("ram", 50.0)])
            .done()
            .build();
        let p_mb = Problem::builder()
            .target("n0")
            .capacity([("cpu", 10.0), ("ram", 100_000.0)])
            .done()
            .unit("cpu_heavy")
            .demand([("cpu", 8.0), ("ram", 10_000.0)])
            .done()
            .unit("ram_heavy")
            .demand([("cpu", 1.0), ("ram", 50_000.0)])
            .done()
            .build();
        let m_gb = CompiledModel::compile(p_gb).expect("compile gb");
        let m_mb = CompiledModel::compile(p_mb).expect("compile mb");
        let c_gb = m_gb.sort_demand(m_gb.unit_index["cpu_heavy"]);
        let r_gb = m_gb.sort_demand(m_gb.unit_index["ram_heavy"]);
        let c_mb = m_mb.sort_demand(m_mb.unit_index["cpu_heavy"]);
        let r_mb = m_mb.sort_demand(m_mb.unit_index["ram_heavy"]);
        // Dominant share of cpu_heavy is 0.8 vs ram_heavy 0.5 regardless of GB vs MB scale.
        assert!(c_gb > r_gb, "cpu_heavy ({c_gb}) should outrank ram_heavy ({r_gb})");
        assert!((c_gb - c_mb).abs() < 1e-12);
        assert!((r_gb - r_mb).abs() < 1e-12);
    }
}



