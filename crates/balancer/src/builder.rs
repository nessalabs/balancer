use crate::model::{
    BalanceFormula, ConstraintSpec, DampingSpec, GoalKind, GoalSpec, LabelExpr, LabelValue,
    PreferenceSpec, Problem, ResourceChurnLimit, SolveMode, SplitSpec, TargetSpec, TargetTier,
    UnitExpr, UnitSpec,
};
use std::collections::BTreeMap;

impl Problem {
    /// Starts building a [`Problem`] using the ergonomic Rust builder API.
    pub fn builder() -> ProblemBuilder {
        ProblemBuilder::default()
    }
}

impl DampingSpec {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn move_penalty(mut self, penalty: f64) -> Self {
        self.move_penalty = penalty;
        self
    }

    pub fn min_improvement(mut self, threshold: f64) -> Self {
        self.min_improvement = threshold;
        self
    }

    pub fn penalty_priority(mut self, priority: u32) -> Self {
        self.penalty_priority = Some(priority);
        self
    }
}

impl GoalSpec {
    /// Penalizes using `secondary` or `last_resort` targets so fallback devices stay idle until needed.
    pub fn last_resort() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::LastResort {
                secondary_penalty: 10.0,
                last_resort_penalty: 1000.0,
            },
        }
    }

    /// Protects targets with a scarce capability (`label == value`) from units that do not require it.
    pub fn reserve_specialized(
        label: impl Into<String>,
        value: impl Into<LabelValue>,
        penalty: f64,
    ) -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::ReserveSpecialized {
                label: label.into(),
                value: value.into(),
                penalty,
            },
        }
    }

    /// Rendezvous (HRW) consistent hashing over a unit property (e.g. `"label.project"` or `"name"`).
    pub fn consistent_hash(key_field: impl Into<String>) -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::ConsistentHash {
                key_field: key_field.into(),
            },
        }
    }

    /// Rewards matching unit `prefer` target/scope affinities.
    pub fn affinity() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::Affinity,
        }
    }

    /// Minimizes utilization imbalance for `resource` across targets.
    pub fn balance(resource: impl Into<String>, formula: BalanceFormula) -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::Balance {
                resource: resource.into(),
                formula,
            },
        }
    }

    /// Minimizes the number of active targets hosting at least one unit.
    pub fn pack() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::Pack,
        }
    }

    /// Minimizes the sum of `fixed_cost` over all active targets hosting at least one unit.
    pub fn fixed_cost() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::FixedCost,
        }
    }

    /// Minimizes weighted movement of already-assigned units (`1.0 + unit.stickiness` per move).
    pub fn minimize_movement() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::MinimizeMovement,
        }
    }

    /// Minimizes total resource demand moved across already-assigned units.
    pub fn moved_resource(resource: impl Into<String>) -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::MovedResource {
                resource: resource.into(),
            },
        }
    }

    /// Penalizes total overage across all soft `Quota` constraints.
    pub fn quota_overage() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::QuotaOverage,
        }
    }

    pub fn peak_quota_utilization() -> Self {
        Self {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::PeakQuotaUtilization,
        }
    }

    /// Sets the lexicographical priority tier (lower number = higher priority; tier 0 always beats tier 1).
    pub fn priority(mut self, priority: u32) -> Self {
        self.priority = priority;
        self
    }

    /// Sets the relative weight within this goal's priority tier.
    pub fn weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}

/// Fluent Rust builder for constructing a [`Problem`].
#[derive(Clone, Debug, Default)]
pub struct ProblemBuilder {
    mode: SolveMode,
    targets: BTreeMap<String, TargetSpec>,
    units: BTreeMap<String, UnitSpec>,
    constraints: Vec<ConstraintSpec>,
    goals: Vec<GoalSpec>,
    damping: Option<DampingSpec>,
}

impl ProblemBuilder {
    pub fn mode(mut self, mode: SolveMode) -> Self {
        self.mode = mode;
        self
    }

    /// Begins defining a target (device/PC/bin). Call `.done()` to return to [`ProblemBuilder`].
    pub fn target(self, name: impl Into<String>) -> TargetBuilder {
        TargetBuilder {
            parent: self,
            name: name.into(),
            spec: TargetSpec::default(),
        }
    }

    /// Begins defining a unit (thread/task/object). Call `.done()` to return to [`ProblemBuilder`].
    pub fn unit(self, name: impl Into<String>) -> UnitBuilder {
        UnitBuilder {
            parent: self,
            name: name.into(),
            spec: UnitSpec::default(),
        }
    }

    pub fn constraint(mut self, constraint: ConstraintSpec) -> Self {
        self.constraints.push(constraint);
        self
    }

    pub fn capacity_limit(self, resource: impl Into<String>, max_utilization: f64) -> Self {
        self.constraint(ConstraintSpec::Capacity {
            resource: resource.into(),
            max_utilization: Some(max_utilization),
            max_absolute: None,
            scope: None,
            transient: false,
        })
    }

    /// Rule-level requirement: every unit matching `where_unit` must satisfy `require_target`.
    pub fn require_when(
        self,
        where_unit: impl IntoIterator<Item = UnitExpr>,
        require_target: impl IntoIterator<Item = LabelExpr>,
    ) -> Self {
        self.constraint(ConstraintSpec::Require {
            where_unit: where_unit.into_iter().collect(),
            require_target: require_target.into_iter().collect(),
        })
    }

    /// Colocates all units matching `where_unit` onto targets sharing the same `target_label`
    /// (e.g., `machine_type`).
    pub fn colocate_where_on_label(
        self,
        where_unit: impl IntoIterator<Item = UnitExpr>,
        target_label: impl Into<String>,
    ) -> Self {
        self.constraint(ConstraintSpec::Colocate {
            group: None,
            where_unit: where_unit.into_iter().collect(),
            scope: None,
            on_target_label: Some(target_label.into()),
            within_scope: None,
            within_target_label: None,
        })
    }

    /// Partitioned label agreement: for each `(group, within_target_label)` pair, all units
    /// placed on targets sharing `within_target_label` must agree on `agree_on_target_label`.
    pub fn colocate_within_target_label(
        self,
        group: impl Into<String>,
        within_target_label: impl Into<String>,
        agree_on_target_label: impl Into<String>,
    ) -> Self {
        self.constraint(ConstraintSpec::Colocate {
            group: Some(group.into()),
            where_unit: Vec::new(),
            scope: None,
            on_target_label: Some(agree_on_target_label.into()),
            within_scope: None,
            within_target_label: Some(within_target_label.into()),
        })
    }

    /// Partitioned label agreement within a target scope: for each `(group, within_scope)` pair,
    /// all units placed in `within_scope` must agree on `agree_on_target_label`.
    pub fn colocate_within_scope(
        self,
        group: impl Into<String>,
        within_scope: impl Into<String>,
        agree_on_target_label: impl Into<String>,
    ) -> Self {
        self.constraint(ConstraintSpec::Colocate {
            group: Some(group.into()),
            where_unit: Vec::new(),
            scope: None,
            on_target_label: Some(agree_on_target_label.into()),
            within_scope: Some(within_scope.into()),
            within_target_label: None,
        })
    }

    pub fn spread_per_target(self, group: impl Into<String>, max_per_target: usize) -> Self {
        self.constraint(ConstraintSpec::Spread {
            group: Some(group.into()),
            where_unit: Vec::new(),
            max_per_target: Some(max_per_target),
            scope: None,
            on_target_label: None,
            max_per_scope: None,
            min_scopes: None,
        })
    }

    pub fn max_distinct_groups_per_target(
        self,
        group: impl Into<String>,
        max_distinct: usize,
    ) -> Self {
        self.constraint(ConstraintSpec::MaxDistinctGroups {
            group: group.into(),
            where_unit: Vec::new(),
            scope: None,
            on_target_label: None,
            max_distinct,
        })
    }

    pub fn max_distinct_groups_per_scope(
        self,
        group: impl Into<String>,
        scope: impl Into<String>,
        max_distinct: usize,
    ) -> Self {
        self.constraint(ConstraintSpec::MaxDistinctGroups {
            group: group.into(),
            where_unit: Vec::new(),
            scope: Some(scope.into()),
            on_target_label: None,
            max_distinct,
        })
    }

    pub fn drain(self, targets: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.constraint(ConstraintSpec::Drain {
            targets: targets.into_iter().map(Into::into).collect(),
        })
    }

    /// Caps the number of already-assigned units allowed to move in a single solve.
    pub fn max_churn(
        self,
        max_total_moves: Option<usize>,
        max_moves_per_target: Option<usize>,
    ) -> Self {
        self.constraint(ConstraintSpec::MaxChurn {
            max_total_moves,
            max_moves_per_target,
            max_moved_resource: None,
        })
    }

    /// Caps total resource demand moved across already-assigned units in a single solve.
    pub fn max_churn_resource(self, resource: impl Into<String>, max_absolute: f64) -> Self {
        self.constraint(ConstraintSpec::MaxChurn {
            max_total_moves: None,
            max_moves_per_target: None,
            max_moved_resource: Some(ResourceChurnLimit {
                resource: resource.into(),
                max_absolute,
            }),
        })
    }

    /// Caps the share (`0.0..=1.0`) of a target pool's `resource` that units matching `where_unit`
    /// may consume (e.g., cap project-beta to 40% of `os == macos` CPU).
    pub fn quota_share(
        self,
        where_unit: impl IntoIterator<Item = UnitExpr>,
        where_target: impl IntoIterator<Item = LabelExpr>,
        resource: impl Into<String>,
        max_share: f64,
    ) -> Self {
        self.constraint(ConstraintSpec::Quota {
            where_unit: where_unit.into_iter().collect(),
            where_target: where_target.into_iter().collect(),
            resource: resource.into(),
            max_absolute: None,
            max_share: Some(max_share),
            soft: false,
        })
    }

    /// Adds a soft quota share constraint penalized by [`GoalKind::QuotaOverage`].
    pub fn soft_quota_share(
        self,
        where_unit: impl IntoIterator<Item = UnitExpr>,
        where_target: impl IntoIterator<Item = LabelExpr>,
        resource: impl Into<String>,
        max_share: f64,
    ) -> Self {
        self.constraint(ConstraintSpec::Quota {
            where_unit: where_unit.into_iter().collect(),
            where_target: where_target.into_iter().collect(),
            resource: resource.into(),
            max_absolute: None,
            max_share: Some(max_share),
            soft: true,
        })
    }

    /// Adds a soft absolute quota constraint penalized by [`GoalKind::QuotaOverage`].
    pub fn soft_quota_absolute(
        self,
        where_unit: impl IntoIterator<Item = UnitExpr>,
        where_target: impl IntoIterator<Item = LabelExpr>,
        resource: impl Into<String>,
        max_absolute: f64,
    ) -> Self {
        self.constraint(ConstraintSpec::Quota {
            where_unit: where_unit.into_iter().collect(),
            where_target: where_target.into_iter().collect(),
            resource: resource.into(),
            max_absolute: Some(max_absolute),
            max_share: None,
            soft: true,
        })
    }

    /// Adds a named goal with explicit `.priority(...)` and `.weight(...)`.
    pub fn goal(mut self, goal: GoalSpec) -> Self {
        self.goals.push(goal);
        self
    }

    /// Configures anti-oscillation damping (move penalty + hysteresis `min_improvement` deadband).
    pub fn damping(mut self, damping: DampingSpec) -> Self {
        self.damping = Some(damping);
        self
    }

    pub fn build(self) -> Problem {
        Problem {
            version: 1,
            mode: self.mode,
            targets: self.targets,
            units: self.units,
            constraints: self.constraints,
            goals: self.goals,
            damping: self.damping,
        }
    }
}

pub struct TargetBuilder {
    parent: ProblemBuilder,
    name: String,
    spec: TargetSpec,
}

impl TargetBuilder {
    pub fn capacity(
        mut self,
        entries: impl IntoIterator<Item = (impl Into<String>, f64)>,
    ) -> Self {
        for (k, v) in entries {
            self.spec.capacity.insert(k.into(), v);
        }
        self
    }

    pub fn label(mut self, key: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        self.spec.labels.insert(key.into(), value.into());
        self
    }

    pub fn scope(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.spec.scopes.insert(key.into(), value.into());
        self
    }

    pub fn tier(mut self, tier: TargetTier) -> Self {
        self.spec.tier = tier;
        self
    }

    pub fn last_resort(self) -> Self {
        self.tier(TargetTier::LastResort)
    }

    pub fn secondary(self) -> Self {
        self.tier(TargetTier::Secondary)
    }

    pub fn fixed_cost(mut self, cost: f64) -> Self {
        self.spec.fixed_cost = cost;
        self
    }

    pub fn done(mut self) -> ProblemBuilder {
        self.parent.targets.insert(self.name, self.spec);
        self.parent
    }
}

pub struct UnitBuilder {
    parent: ProblemBuilder,
    name: String,
    spec: UnitSpec,
}

impl UnitBuilder {
    pub fn demand(mut self, entries: impl IntoIterator<Item = (impl Into<String>, f64)>) -> Self {
        for (k, v) in entries {
            self.spec.demand.insert(k.into(), v);
        }
        self
    }

    pub fn label(mut self, key: impl Into<String>, value: impl Into<LabelValue>) -> Self {
        self.spec.labels.insert(key.into(), value.into());
        self
    }

    pub fn group(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.spec.groups.insert(key.into(), value.into());
        self
    }

    /// Sets admission priority (higher values are placed first when scarce pools are overloaded).
    pub fn priority(mut self, priority: i32) -> Self {
        self.spec.priority = priority;
        self
    }

    pub fn assigned(mut self, target: impl Into<String>) -> Self {
        self.spec.assigned = Some(target.into());
        self
    }

    pub fn pinned(mut self, pinned: bool) -> Self {
        self.spec.pinned = pinned;
        self
    }

    pub fn cooldown(mut self, cooldown: bool) -> Self {
        self.spec.cooldown = cooldown;
        self
    }

    pub fn stickiness(mut self, stickiness: f64) -> Self {
        self.spec.stickiness = stickiness;
        self
    }

    pub fn splittable(mut self, splittable: bool) -> Self {
        self.spec.splittable = splittable;
        self
    }

    pub fn split_max_parts(mut self, max_parts: usize) -> Self {
        self.spec.splittable = true;
        self.spec.split.get_or_insert_with(SplitSpec::default).max_parts = Some(max_parts);
        self
    }

    pub fn split_min_fraction(mut self, min_fraction: f64) -> Self {
        self.spec.splittable = true;
        self.spec.split.get_or_insert_with(SplitSpec::default).min_fraction = Some(min_fraction);
        self
    }

    pub fn split_min_amount(mut self, resource: impl Into<String>, min_amount: f64) -> Self {
        self.spec.splittable = true;
        self.spec
            .split
            .get_or_insert_with(SplitSpec::default)
            .min_amount
            .get_or_insert_with(BTreeMap::new)
            .insert(resource.into(), min_amount);
        self
    }

    pub fn split_same_label(mut self, label: impl Into<String>) -> Self {
        self.spec.splittable = true;
        self.spec.split.get_or_insert_with(SplitSpec::default).same_label = Some(label.into());
        self
    }

    pub fn split_quantum_denominator(mut self, denom: u32) -> Self {
        self.spec.splittable = true;
        self.spec
            .split
            .get_or_insert_with(SplitSpec::default)
            .quantum_denominator = Some(denom);
        self
    }

    pub fn require(mut self, expr: LabelExpr) -> Self {
        self.spec.require.push(expr);
        self
    }

    pub fn prefer_target(mut self, target: impl Into<String>, score: f64) -> Self {
        self.spec.prefer.push(PreferenceSpec {
            target: Some(target.into()),
            scope: None,
            scope_value: None,
            score,
        });
        self
    }

    pub fn prefer_scope(
        mut self,
        scope: impl Into<String>,
        scope_value: impl Into<String>,
        score: f64,
    ) -> Self {
        self.spec.prefer.push(PreferenceSpec {
            target: None,
            scope: Some(scope.into()),
            scope_value: Some(scope_value.into()),
            score,
        });
        self
    }

    pub fn done(mut self) -> ProblemBuilder {
        self.parent.units.insert(self.name, self.spec);
        self.parent
    }
}
