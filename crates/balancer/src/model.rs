use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// Canonical declarative specification of an assignment/placement problem.
///
/// Can be authored in YAML/JSON or constructed programmatically via [`crate::ProblemBuilder`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Problem {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub mode: SolveMode,
    pub targets: BTreeMap<String, TargetSpec>,
    pub units: BTreeMap<String, UnitSpec>,
    #[serde(default)]
    pub constraints: Vec<ConstraintSpec>,
    #[serde(default)]
    pub goals: Vec<GoalSpec>,
    #[serde(default)]
    pub damping: Option<DampingSpec>,
}

/// Anti-oscillation and placement-stability policy.
///
/// Prevents thrashing/ping-ponging when load fluctuates slightly:
/// - `move_penalty`: switching cost added per moved unit (on top of each unit's `stickiness`),
///   evaluated in `penalty_priority` (defaults to the highest-numbered goal tier so it trades off
///   directly against load balancing, or can be set explicitly).
/// - `min_improvement`: hysteresis deadband — if the initial assignment is already feasible and
///   the candidate solution improves the leading changed tier by less than `min_improvement`, the
///   solver keeps the initial assignment (0 moves).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DampingSpec {
    #[serde(default)]
    pub move_penalty: f64,
    #[serde(default)]
    pub min_improvement: f64,
    #[serde(default)]
    pub penalty_priority: Option<u32>,
}

fn default_version() -> u32 {
    1
}

impl Problem {
    /// Parses a [`Problem`] from a YAML string, rejecting unknown fields.
    pub fn from_yaml(yaml: &str) -> Result<Self, serde_yaml::Error> {
        serde_yaml::from_str(yaml)
    }

    /// Serializes this [`Problem`] to a human-readable YAML string.
    pub fn to_yaml(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }

    /// Parses a [`Problem`] from a JSON string, rejecting unknown fields.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }

    /// Returns the JSON Schema for [`Problem`] so agents and editors can validate specs.
    pub fn json_schema() -> schemars::schema::RootSchema {
        schemars::schema_for!(Problem)
    }
}

/// Controls which units the solver is allowed to place or move.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SolveMode {
    /// Place unassigned units (and evacuate unpinned units on drained targets), leaving other
    /// already-assigned units in place.
    #[default]
    PlacePending,
    /// Re-optimize placement of all unpinned units (both unassigned and already assigned).
    Rebalance,
}

/// Priority tier of a target, used by [`GoalKind::LastResort`] to keep fallback/overflow targets
/// idle until preferred targets cannot absorb the workload.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum TargetTier {
    #[default]
    Primary,
    Secondary,
    LastResort,
}

/// A container/bin/device capable of hosting units.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TargetSpec {
    #[serde(default)]
    pub capacity: BTreeMap<String, f64>,
    /// Optional soft headroom threshold per resource used by [`GoalKind::SoftCapacity`].
    /// Usage above `soft_capacity` is still feasible (up to `capacity`), but penalized linearly.
    #[serde(default)]
    pub soft_capacity: BTreeMap<String, f64>,
    #[serde(default)]
    pub labels: BTreeMap<String, LabelValue>,
    #[serde(default)]
    pub scopes: BTreeMap<String, String>,
    #[serde(default)]
    pub tier: TargetTier,
    /// Fixed activation/opening cost incurred whenever this target hosts at least one unit
    /// (used by [`GoalKind::FixedCost`], e.g. warehouse opening or cloud node spin-up cost).
    #[serde(default)]
    pub fixed_cost: f64,
}

/// Configuration governing how a `splittable` unit may be split across multiple targets.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SplitSpec {
    /// Maximum number of targets this unit may be split across (`>= 1`).
    #[serde(default)]
    pub max_parts: Option<usize>,
    /// Minimum allowed fraction per part in `(0.0, 1.0]` (e.g. `0.1` = at least 10% per part).
    #[serde(default)]
    pub min_fraction: Option<f64>,
    /// Optional minimum absolute resource amount per part (`resource -> min_amount`).
    #[serde(default)]
    pub min_amount: Option<BTreeMap<String, f64>>,
    /// Optional target label key: all parts of this unit must land on targets sharing the same
    /// value for this label (e.g. `"peer"`).
    #[serde(default)]
    pub same_label: Option<String>,
    /// Optional discrete denominator `Q >= 2`: every split part's fraction must be an exact
    /// multiple `k / Q` with integer `1 <= k < Q` (e.g. `64` or `100` for hardware weight tables).
    #[serde(default)]
    pub quantum_denominator: Option<u32>,
}

/// An object/task/thread to be placed onto a target.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitSpec {
    #[serde(default)]
    pub demand: BTreeMap<String, f64>,
    /// Optional per-target resource demand overrides (`target_name -> resource -> amount`).
    /// Falls back to `demand[resource]` when a target is not overridden (models heterogeneous
    /// hardware efficiency and Generalized Assignment Problems).
    #[serde(default)]
    pub target_demand: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default)]
    pub labels: BTreeMap<String, LabelValue>,
    #[serde(default)]
    pub groups: BTreeMap<String, String>,
    /// Admission priority when scarce targets are overloaded (higher value is placed first).
    #[serde(default)]
    pub priority: i32,
    #[serde(default)]
    pub assigned: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    /// Temporary anti-oscillation lock: prevents voluntary rebalancing moves (e.g. for a thread
    /// that just moved), while still allowing emergency evacuation if its target is `Drain`ed.
    #[serde(default)]
    pub cooldown: bool,
    /// Extra per-unit resistance to moving away from `assigned` (added to `damping.move_penalty`
    /// and `MinimizeMovement`).
    #[serde(default)]
    pub stickiness: f64,
    /// When true, this unit may be split across `2..=N` targets with solver-chosen fractions
    /// summing to `1.0` (optionally bounded by [`UnitSpec::split`]).
    #[serde(default)]
    pub splittable: bool,
    /// Optional constraints on how this splittable unit may be partitioned across targets.
    #[serde(default)]
    pub split: Option<SplitSpec>,
    #[serde(default)]
    pub require: Vec<LabelExpr>,
    #[serde(default)]
    pub prefer: Vec<PreferenceSpec>,
}

/// Typed label value attached to targets and referenced in [`LabelExpr`] predicates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum LabelValue {
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    List(Vec<LabelValue>),
}

impl LabelValue {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Int(v) => Some(*v as f64),
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }
}

impl From<bool> for LabelValue {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}

impl From<i64> for LabelValue {
    fn from(v: i64) -> Self {
        Self::Int(v)
    }
}

impl From<f64> for LabelValue {
    fn from(v: f64) -> Self {
        Self::Float(v)
    }
}

impl From<&str> for LabelValue {
    fn from(v: &str) -> Self {
        Self::String(v.to_string())
    }
}

impl From<String> for LabelValue {
    fn from(v: String) -> Self {
        Self::String(v)
    }
}

impl fmt::Display for LabelValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(b) => write!(f, "{b}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Float(v) => write!(f, "{v}"),
            Self::String(s) => write!(f, "\"{s}\""),
            Self::List(items) => {
                write!(f, "[")?;
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{item}")?;
                }
                write!(f, "]")
            }
        }
    }
}

/// Comparison operator for [`LabelExpr`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LabelOp {
    Eq,
    Ne,
    Gte,
    Lte,
    In,
    Exists,
}

/// Hard capability predicate evaluated against a target's `labels`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LabelExpr {
    pub label: String,
    pub op: LabelOp,
    #[serde(default)]
    pub value: Option<LabelValue>,
}

impl LabelExpr {
    pub fn eq(label: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        Self {
            label: label.into(),
            op: LabelOp::Eq,
            value: Some(value.into()),
        }
    }

    pub fn ne(label: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        Self {
            label: label.into(),
            op: LabelOp::Ne,
            value: Some(value.into()),
        }
    }

    pub fn gte(label: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        Self {
            label: label.into(),
            op: LabelOp::Gte,
            value: Some(value.into()),
        }
    }

    pub fn lte(label: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        Self {
            label: label.into(),
            op: LabelOp::Lte,
            value: Some(value.into()),
        }
    }

    pub fn one_of(label: impl Into<String>, values: Vec<LabelValue>) -> Self {
        Self {
            label: label.into(),
            op: LabelOp::In,
            value: Some(LabelValue::List(values)),
        }
    }

    pub fn exists(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            op: LabelOp::Exists,
            value: None,
        }
    }

    /// Evaluates whether a target's labels satisfy this predicate.
    pub fn matches(&self, labels: &BTreeMap<String, LabelValue>) -> bool {
        let actual = labels.get(&self.label);
        match self.op {
            LabelOp::Exists => actual.is_some(),
            LabelOp::Eq => match (actual, &self.value) {
                (Some(a), Some(expected)) => values_equal(a, expected),
                _ => false,
            },
            LabelOp::Ne => match (actual, &self.value) {
                (Some(a), Some(expected)) => !values_equal(a, expected),
                (None, Some(_)) => true,
                _ => false,
            },
            LabelOp::Gte => match (actual.and_then(LabelValue::as_f64), self.value.as_ref().and_then(LabelValue::as_f64)) {
                (Some(a), Some(expected)) => a >= expected,
                _ => false,
            },
            LabelOp::Lte => match (actual.and_then(LabelValue::as_f64), self.value.as_ref().and_then(LabelValue::as_f64)) {
                (Some(a), Some(expected)) => a <= expected,
                _ => false,
            },
            LabelOp::In => match (actual, &self.value) {
                (Some(a), Some(LabelValue::List(candidates))) => {
                    candidates.iter().any(|c| values_equal(a, c))
                }
                _ => false,
            },
        }
    }

    /// Returns true if this predicate explicitly requires `label == value` (or `label in [value]`).
    /// Used by [`GoalKind::ReserveSpecialized`] to recognize units that genuinely need a scarce
    /// capability vs. units that are agnostic to it.
    pub fn requires_capability(&self, label: &str, value: &LabelValue) -> bool {
        if self.label != label {
            return false;
        }
        match self.op {
            LabelOp::Eq => self
                .value
                .as_ref()
                .is_some_and(|expected| values_equal(expected, value)),
            LabelOp::In => match &self.value {
                Some(LabelValue::List(items)) => {
                    items.len() == 1 && values_equal(&items[0], value)
                }
                _ => false,
            },
            _ => false,
        }
    }
}

pub(crate) fn values_equal(a: &LabelValue, b: &LabelValue) -> bool {
    if a == b {
        return true;
    }
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => (x - y).abs() <= 1e-9,
        _ => false,
    }
}

impl fmt::Display for LabelExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.op, &self.value) {
            (LabelOp::Exists, _) => write!(f, "exists({})", self.label),
            (LabelOp::Eq, Some(v)) => write!(f, "{} == {v}", self.label),
            (LabelOp::Ne, Some(v)) => write!(f, "{} != {v}", self.label),
            (LabelOp::Gte, Some(v)) => write!(f, "{} >= {v}", self.label),
            (LabelOp::Lte, Some(v)) => write!(f, "{} <= {v}", self.label),
            (LabelOp::In, Some(v)) => write!(f, "{} in {v}", self.label),
            (op, None) => write!(f, "{} {:?}", self.label, op),
        }
    }
}

/// Predicate evaluated against a unit's own properties (`label.<k>`, `demand.<r>`, `group.<k>`,
/// `name`, or bare `<k>` which looks up `unit.labels[<k>]`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UnitExpr {
    pub field: String,
    pub op: LabelOp,
    #[serde(default)]
    pub value: Option<LabelValue>,
}

impl UnitExpr {
    pub fn label_eq(label: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        Self {
            field: format!("label.{}", label.into()),
            op: LabelOp::Eq,
            value: Some(value.into()),
        }
    }

    pub fn label_in(label: impl Into<String>, values: Vec<LabelValue>) -> Self {
        Self {
            field: format!("label.{}", label.into()),
            op: LabelOp::In,
            value: Some(LabelValue::List(values)),
        }
    }

    pub fn demand_gte(resource: impl Into<String>, value: f64) -> Self {
        Self {
            field: format!("demand.{}", resource.into()),
            op: LabelOp::Gte,
            value: Some(LabelValue::Float(value)),
        }
    }

    pub fn demand_lte(resource: impl Into<String>, value: f64) -> Self {
        Self {
            field: format!("demand.{}", resource.into()),
            op: LabelOp::Lte,
            value: Some(LabelValue::Float(value)),
        }
    }

    pub fn matches(&self, unit_name: &str, unit: &UnitSpec) -> bool {
        let resolved: Option<LabelValue> = if let Some(k) = self.field.strip_prefix("label.") {
            unit.labels.get(k).cloned()
        } else if let Some(r) = self.field.strip_prefix("demand.") {
            unit.demand.get(r).copied().map(LabelValue::Float)
        } else if let Some(g) = self.field.strip_prefix("group.") {
            unit.groups.get(g).cloned().map(LabelValue::String)
        } else if self.field == "name" {
            Some(LabelValue::String(unit_name.to_string()))
        } else {
            unit.labels.get(&self.field).cloned()
        };

        let actual = resolved.as_ref();
        match self.op {
            LabelOp::Exists => actual.is_some(),
            LabelOp::Eq => match (actual, &self.value) {
                (Some(a), Some(expected)) => values_equal(a, expected),
                _ => false,
            },
            LabelOp::Ne => match (actual, &self.value) {
                (Some(a), Some(expected)) => !values_equal(a, expected),
                (None, Some(_)) => true,
                _ => false,
            },
            LabelOp::Gte => match (
                actual.and_then(LabelValue::as_f64),
                self.value.as_ref().and_then(LabelValue::as_f64),
            ) {
                (Some(a), Some(expected)) => a >= expected,
                _ => false,
            },
            LabelOp::Lte => match (
                actual.and_then(LabelValue::as_f64),
                self.value.as_ref().and_then(LabelValue::as_f64),
            ) {
                (Some(a), Some(expected)) => a <= expected,
                _ => false,
            },
            LabelOp::In => match (actual, &self.value) {
                (Some(a), Some(LabelValue::List(candidates))) => {
                    candidates.iter().any(|c| values_equal(a, c))
                }
                _ => false,
            },
        }
    }
}

impl fmt::Display for UnitExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.op, &self.value) {
            (LabelOp::Exists, _) => write!(f, "exists({})", self.field),
            (LabelOp::Eq, Some(v)) => write!(f, "{} == {v}", self.field),
            (LabelOp::Ne, Some(v)) => write!(f, "{} != {v}", self.field),
            (LabelOp::Gte, Some(v)) => write!(f, "{} >= {v}", self.field),
            (LabelOp::Lte, Some(v)) => write!(f, "{} <= {v}", self.field),
            (LabelOp::In, Some(v)) => write!(f, "{} in {v}", self.field),
            (op, None) => write!(f, "{} {:?}", self.field, op),
        }
    }
}

/// Unit affinity toward a specific target or scope item.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PreferenceSpec {
    #[serde(default)]
    pub target: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub scope_value: Option<String>,
    pub score: f64,
}

/// Hard placement constraints that every feasible solution must satisfy.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ConstraintSpec {
    /// Limits resource usage on each target (or aggregated over a scope).
    /// When `transient` is true, moving a unit off its initial target still consumes that resource
    /// on the initial target during migration (`init_usage + incoming_usage <= capacity`).
    Capacity {
        resource: String,
        #[serde(default)]
        max_utilization: Option<f64>,
        #[serde(default)]
        max_absolute: Option<f64>,
        #[serde(default)]
        scope: Option<String>,
        #[serde(default)]
        transient: bool,
    },
    /// Applies target label predicates to every unit matching `where_unit`
    /// (or all units if `where_unit` is empty).
    Require {
        #[serde(default)]
        where_unit: Vec<UnitExpr>,
        require_target: Vec<LabelExpr>,
    },
    /// Limits how many matching units (optionally partitioned by `group`) may land on one target,
    /// scope item, or target label value, and optionally enforces a minimum number of distinct
    /// scope values (`min_scopes`) per group.
    Spread {
        #[serde(default)]
        group: Option<String>,
        #[serde(default)]
        where_unit: Vec<UnitExpr>,
        #[serde(default)]
        max_per_target: Option<usize>,
        #[serde(default)]
        scope: Option<String>,
        #[serde(default)]
        on_target_label: Option<String>,
        #[serde(default)]
        max_per_scope: Option<usize>,
        #[serde(default)]
        min_scopes: Option<usize>,
    },
    /// Requires matching units (all together if `group` is omitted, or per `group` value) to agree
    /// on the same target, scope item (`scope`), or target label value (`on_target_label`, e.g.
    /// `machine_type`).
    ///
    /// When `within_scope` or `within_target_label` is specified, agreement is enforced
    /// independently within each target partition `A`: for each `(group, A)` pair, all placements
    /// on targets with partition value `A` must agree on `B` (target / `scope` / `on_target_label`),
    /// while placements in different `A` partitions may use different `B` values. Global `Colocate`
    /// is the special case where `within_scope` and `within_target_label` are `None`.
    Colocate {
        #[serde(default)]
        group: Option<String>,
        #[serde(default)]
        where_unit: Vec<UnitExpr>,
        #[serde(default)]
        scope: Option<String>,
        #[serde(default)]
        on_target_label: Option<String>,
        #[serde(default)]
        within_scope: Option<String>,
        #[serde(default)]
        within_target_label: Option<String>,
    },
    /// Scope-level dependency between unit groups: for every `(dependent, dependency)` pair, each
    /// unit in `group == dependent` must be placed in a `scope` that hosts at least one unit in
    /// `group == dependency`.
    Depend {
        group: String,
        scope: String,
        dependencies: Vec<(String, String)>,
    },
    /// Evacuates and forbids placing any unit onto the listed targets.
    Drain { targets: Vec<String> },
    /// Caps churn during a single solve by move count and/or moved resource volume
    /// (prevents thundering-herd churn during rebalancing).
    MaxChurn {
        #[serde(default)]
        max_total_moves: Option<usize>,
        #[serde(default)]
        max_moves_per_target: Option<usize>,
        /// Optional cap on total moved resource amount (`sum_{u moved} demand[u][resource]`).
        #[serde(default)]
        max_moved_resource: Option<ResourceChurnLimit>,
    },
    /// Limits the aggregate resource (or `"units"` count) that units matching `where_unit`
    /// may consume on targets matching `where_target` (all targets if `where_target` is empty).
    /// When `soft` is true, exceeding the quota is feasible and penalized by [`GoalKind::QuotaOverage`].
    Quota {
        #[serde(default)]
        where_unit: Vec<UnitExpr>,
        #[serde(default)]
        where_target: Vec<LabelExpr>,
        resource: String,
        #[serde(default)]
        max_absolute: Option<f64>,
        #[serde(default)]
        max_share: Option<f64>,
        #[serde(default)]
        soft: bool,
    },
    /// Caps the number of distinct unit `group` values (e.g. tenants, services) that may share
    /// a single target, scope item, or target label value. Unlike `Capacity` or `Quota`, a second
    /// unit of a group already present in the scope costs 0 distinct groups.
    MaxDistinctGroups {
        /// Unit group key (`groups[key]`, or `labels[key]` if absent from `groups`).
        group: String,
        #[serde(default)]
        where_unit: Vec<UnitExpr>,
        /// Optional target scope key (e.g. `"rack"`). If both `scope` and `on_target_label`
        /// are omitted, the cap applies per individual target.
        #[serde(default)]
        scope: Option<String>,
        /// Optional target label key (e.g. `"zone"`).
        #[serde(default)]
        on_target_label: Option<String>,
        /// Maximum distinct group values allowed per target/scope (`>= 1`).
        max_distinct: usize,
    },
}

/// Cap on total resource demand moved across already-assigned units in a single solve.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ResourceChurnLimit {
    pub resource: String,
    pub max_absolute: f64,
}

/// Formula used by [`GoalKind::Balance`] to measure utilization imbalance across targets.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BalanceFormula {
    /// Sum of absolute deviations from mean utilization.
    Linear,
    /// Sum of squared utilizations (penalizes hot spots more strongly).
    #[default]
    Squares,
    /// Negative sum of squared utilizations (`-sum_t (used/cap)^2`): exact mathematical dual of
    /// `Squares` that concentrates load into fuller targets (Best-Fit-Decreasing + bin-emptying
    /// gradient when paired under [`GoalKind::Pack`]).
    Concentrate,
    /// Peak utilization across all targets.
    ///
    /// Note: `Max` is non-separable (requiring $O(M)$ re-evaluation per candidate move, ~3x–9x
    /// slower than `Squares`) and provides no gradient to greedy placement below the current peak.
    /// To cap or minimize peak utilization in practice, prefer [`GoalKind::SoftCapacity`] (or a
    /// binary search over `soft_capacity` thresholds) paired with `Squares`.
    Max,
}

/// Tiered optimization objective. Lower `priority` tiers always win strictly lexicographically:
/// a goal in a lower-priority tier only breaks ties in higher-priority tiers, so tuning its
/// `weight` has zero effect whenever a higher-priority tier differs. To trade off two goals
/// continuously, place them in the same priority tier with relative `weight`s.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GoalSpec {
    #[serde(default)]
    pub priority: u32,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(flatten)]
    pub kind: GoalKind,
}

fn default_weight() -> f64 {
    1.0
}

fn default_secondary_penalty() -> f64 {
    10.0
}

fn default_last_resort_penalty() -> f64 {
    1000.0
}

fn default_reserve_penalty() -> f64 {
    10.0
}

fn default_hash_key_field() -> String {
    "name".to_string()
}

/// Built-in optimization goal kinds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum GoalKind {
    /// Penalizes placing units onto `secondary` or `last_resort` targets so fallback devices stay
    /// idle unless preferred targets cannot satisfy constraints.
    LastResort {
        #[serde(default = "default_secondary_penalty")]
        secondary_penalty: f64,
        #[serde(default = "default_last_resort_penalty")]
        last_resort_penalty: f64,
    },
    /// Penalizes placing a unit onto a target carrying a scarce capability (`label == value`) when
    /// the unit does NOT explicitly require that capability (e.g. keeping Windows or GPU boxes free
    /// from OS-agnostic/CPU-only tasks).
    ReserveSpecialized {
        label: String,
        value: LabelValue,
        #[serde(default = "default_reserve_penalty")]
        penalty: f64,
    },
    /// Rendezvous (Highest Random Weight) consistent hashing over a unit property (`label.<k>`,
    /// `group.<k>`, or `name`). Deterministically maps all units sharing the same key (e.g.
    /// `label.project`) to the same preferred home target — and the same deterministic fallback
    /// target if capacity fills up (Bounded-Load Consistent Hashing).
    ConsistentHash {
        #[serde(default = "default_hash_key_field")]
        key_field: String,
    },
    /// Rewards matching unit `prefer` target/scope affinities (minimizes `-affinity_sum`).
    Affinity,
    /// Minimizes utilization imbalance for `resource` across targets.
    Balance {
        resource: String,
        #[serde(default)]
        formula: BalanceFormula,
    },
    /// Penalizes usage exceeding each target's `soft_capacity[resource]` (`max(0, used - soft)`).
    /// Useful for keeping devices within a comfortable safety headroom before spilling over.
    SoftCapacity { resource: String },
    /// Penalizes total resource/unit overage across all soft `Quota` constraints
    /// (`sum_{q soft} max(0, quota_usage[q] - q.limit)`).
    QuotaOverage,
    /// Minimizes the peak normalized utilization across all `Quota` constraints with finite
    /// positive limits (`max_{q: 0 < limit < inf} quota_usage[q] / q.limit`).
    ///
    /// Unlike `BalanceFormula::Max` (which has a flat gradient), `LocalSearchEngine` optimizes
    /// `PeakQuotaUtilization` via a scale-invariant Shifted Log-Sum-Exp (Entropic Potential)
    /// homotopy with exact `O(|Q(u, t)|)` incremental deltas and pairwise split-fraction transfers.
    PeakQuotaUtilization,
    /// Penalizes stranded residual resource imbalance across targets:
    /// `sum_t max(0, target_ratio * avail(t, resource_a) - avail(t, resource_b))`
    /// where `avail(t, r) = capacity(t, r) - used(t, r)`.
    /// Prevents leaving unusable RAM when CPU is exhausted (or vice versa).
    ResourceRatio {
        resource_a: String,
        resource_b: String,
        target_ratio: f64,
    },
    /// Minimizes the number of active targets hosting at least one unit.
    Pack,
    /// Minimizes the sum of `fixed_cost` over all active targets hosting at least one unit.
    FixedCost,
    /// Minimizes weighted movement of already-assigned units (`1.0 + unit.stickiness` per move).
    MinimizeMovement,
    /// Minimizes total resource demand moved across already-assigned units
    /// (`sum_{u moved} demand[u][resource]`).
    MovedResource { resource: String },
}
