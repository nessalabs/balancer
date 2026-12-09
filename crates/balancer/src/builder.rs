use crate::model::{
    BalanceFormula, ConstraintSpec, GoalKind, GoalSpec, LabelExpr, LabelValue, PreferenceSpec,
    Problem, SolveMode, TargetSpec, TargetTier, UnitExpr, UnitSpec,
};
use std::collections::BTreeMap;

impl Problem {
    /// Starts building a [`Problem`] using the ergonomic Rust builder API.
    pub fn builder() -> ProblemBuilder {
        ProblemBuilder::default()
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
        })
    }

    pub fn drain(self, targets: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.constraint(ConstraintSpec::Drain {
            targets: targets.into_iter().map(Into::into).collect(),
        })
    }

    pub fn goal(mut self, priority: u32, weight: f64, kind: GoalKind) -> Self {
        self.goals.push(GoalSpec {
            priority,
            weight,
            kind,
        });
        self
    }

    pub fn avoid_last_resort(self, priority: u32) -> Self {
        self.goal(
            priority,
            1.0,
            GoalKind::LastResort {
                secondary_penalty: 10.0,
                last_resort_penalty: 1000.0,
            },
        )
    }

    pub fn reserve_specialized(
        self,
        priority: u32,
        label: impl Into<String>,
        value: impl Into<LabelValue>,
        penalty: f64,
    ) -> Self {
        self.goal(
            priority,
            1.0,
            GoalKind::ReserveSpecialized {
                label: label.into(),
                value: value.into(),
                penalty,
            },
        )
    }

    pub fn prefer_affinity(self, priority: u32, weight: f64) -> Self {
        self.goal(priority, weight, GoalKind::Affinity)
    }

    pub fn balance(
        self,
        priority: u32,
        weight: f64,
        resource: impl Into<String>,
        formula: BalanceFormula,
    ) -> Self {
        self.goal(
            priority,
            weight,
            GoalKind::Balance {
                resource: resource.into(),
                formula,
            },
        )
    }

    pub fn pack(self, priority: u32, weight: f64) -> Self {
        self.goal(priority, weight, GoalKind::Pack)
    }

    pub fn minimize_movement(self, priority: u32, weight: f64) -> Self {
        self.goal(priority, weight, GoalKind::MinimizeMovement)
    }

    pub fn build(self) -> Problem {
        Problem {
            version: 1,
            mode: self.mode,
            targets: self.targets,
            units: self.units,
            constraints: self.constraints,
            goals: self.goals,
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

    pub fn assigned(mut self, target: impl Into<String>) -> Self {
        self.spec.assigned = Some(target.into());
        self
    }

    pub fn pinned(mut self, pinned: bool) -> Self {
        self.spec.pinned = pinned;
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
