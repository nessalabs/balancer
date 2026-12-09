use crate::compiled::{AssignmentState, CompiledModel, TieredScore, EPSILON};
use crate::model::{ConstraintSpec, Problem};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Honest, independently verified status of a solver run.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveStatus {
    /// All units placed, zero hard constraint violations, and engine proved optimality.
    Optimal,
    /// All units placed and zero hard constraint violations (heuristic or budgeted engine).
    Feasible,
    /// Some units could not be placed or some hard constraints remain violated.
    Partial,
    /// No feasible placement exists for the required units.
    Infeasible,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Move {
    pub unit: String,
    pub from: Option<String>,
    pub to: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConstraintViolation {
    pub kind: String,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateReport {
    pub target: String,
    pub feasible: bool,
    pub score: Option<TieredScore>,
    pub rejection_reasons: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnitDecision {
    pub unit: String,
    pub chosen: Option<String>,
    pub candidates: Vec<CandidateReport>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Explanation {
    pub decisions: Vec<UnitDecision>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveStats {
    pub engine: String,
    pub elapsed_micros: u128,
    pub evaluations: u64,
}

/// Complete, independently verified result of solving a [`Problem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Solution {
    pub status: SolveStatus,
    pub assignments: BTreeMap<String, String>,
    pub unassigned: Vec<String>,
    pub moves: Vec<Move>,
    pub objective: TieredScore,
    pub violations: Vec<ConstraintViolation>,
    pub explanation: Explanation,
    pub stats: SolveStats,
}

/// Independently verifies an assignment map directly against the original [`Problem`]
/// (never trusting solver-internal counters or flags) and assembles the final [`Solution`].
pub fn verify_and_build_solution(
    model: &CompiledModel,
    assignments: BTreeMap<String, String>,
    proved_optimal: bool,
    explanation: Explanation,
    stats: SolveStats,
) -> Solution {
    let problem = &model.problem;
    let mut violations = verify_independent(problem, &assignments);

    let mut unassigned = Vec::new();
    for u_name in problem.units.keys() {
        if !assignments.contains_key(u_name) {
            unassigned.push(u_name.clone());
        }
    }

    // Compute moves diff against initial assignments.
    let mut moves = Vec::new();
    for (u_name, u_spec) in &problem.units {
        if let Some(new_t) = assignments.get(u_name)
            && u_spec.assigned.as_deref() != Some(new_t.as_str()) {
                moves.push(Move {
                    unit: u_name.clone(),
                    from: u_spec.assigned.clone(),
                    to: new_t.clone(),
                });
            }
    }

    // Reconstruct state to compute exact TieredScore.
    let mut state = AssignmentState::new(
        model.num_units(),
        model.num_targets(),
        model.num_resources(),
    );
    for (u_name, t_name) in &assignments {
        match (model.unit_index.get(u_name), model.target_index.get(t_name)) {
            (Some(&u_idx), Some(&t_idx)) => state.place(model, u_idx, t_idx),
            _ => violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("assignment references unknown unit '{u_name}' or target '{t_name}'"),
            }),
        }
    }
    let objective = state.evaluate_score(model);

    let status = if violations.is_empty() && unassigned.is_empty() {
        if proved_optimal {
            SolveStatus::Optimal
        } else {
            SolveStatus::Feasible
        }
    } else if assignments.is_empty() && !unassigned.is_empty() {
        SolveStatus::Infeasible
    } else {
        SolveStatus::Partial
    };

    Solution {
        status,
        assignments,
        unassigned,
        moves,
        objective,
        violations,
        explanation,
        stats,
    }
}

/// Checks every hard constraint directly from the original [`Problem`] and `assignments`.
pub fn verify_independent(
    problem: &Problem,
    assignments: &BTreeMap<String, String>,
) -> Vec<ConstraintViolation> {
    let mut violations = Vec::new();

    // 1. Pinned units & unit `require` predicates.
    for (u_name, u_spec) in &problem.units {
        if u_spec.pinned
            && let Some(ref init_t) = u_spec.assigned
                && assignments.get(u_name) != Some(init_t) {
                    violations.push(ConstraintViolation {
                        kind: "pinned".to_string(),
                        detail: format!(
                            "pinned unit '{u_name}' must stay on '{init_t}', found {:?}",
                            assignments.get(u_name)
                        ),
                    });
                }
        if let Some(t_name) = assignments.get(u_name)
            && let Some(t_spec) = problem.targets.get(t_name) {
                for expr in &u_spec.require {
                    if !expr.matches(&t_spec.labels) {
                        violations.push(ConstraintViolation {
                            kind: "require".to_string(),
                            detail: format!(
                                "unit '{u_name}' on target '{t_name}' violates require: {expr}"
                            ),
                        });
                    }
                }
            }
    }

    // 2. Problem-level constraints.
    for constraint in &problem.constraints {
        match constraint {
            ConstraintSpec::Capacity {
                resource,
                max_utilization,
                max_absolute,
                scope,
            } => {
                let effective_util = match (max_utilization, max_absolute) {
                    (Some(u), _) => Some(*u),
                    (None, None) => Some(1.0),
                    (None, Some(_)) => None,
                };
                if let Some(s_key) = scope {
                    let mut scope_used: BTreeMap<String, f64> = BTreeMap::new();
                    let mut scope_cap: BTreeMap<String, f64> = BTreeMap::new();
                    for t_spec in problem.targets.values() {
                        if let Some(s_val) = t_spec.scopes.get(s_key) {
                            *scope_cap.entry(s_val.clone()).or_insert(0.0) +=
                                t_spec.capacity.get(resource).copied().unwrap_or(0.0);
                        }
                    }
                    for (u_name, t_name) in assignments {
                        if let (Some(u_spec), Some(t_spec)) =
                            (problem.units.get(u_name), problem.targets.get(t_name))
                            && let Some(s_val) = t_spec.scopes.get(s_key) {
                                *scope_used.entry(s_val.clone()).or_insert(0.0) +=
                                    u_spec.demand.get(resource).copied().unwrap_or(0.0);
                            }
                    }
                    for (s_val, used) in scope_used {
                        let cap = scope_cap.get(&s_val).copied().unwrap_or(0.0);
                        if let Some(max_u) = effective_util {
                            let limit = cap * max_u;
                            if used > limit + EPSILON {
                                violations.push(ConstraintViolation {
                                    kind: "capacity".to_string(),
                                    detail: format!(
                                        "scope {s_key}={s_val} exceeded {resource}: {used:.2} > {limit:.2}"
                                    ),
                                });
                            }
                        }
                        if let Some(max_a) = max_absolute
                            && used > *max_a + EPSILON {
                                violations.push(ConstraintViolation {
                                    kind: "capacity".to_string(),
                                    detail: format!(
                                        "scope {s_key}={s_val} exceeded absolute {resource}: {used:.2} > {max_a:.2}"
                                    ),
                                });
                            }
                    }
                } else {
                    let mut target_used: BTreeMap<&str, f64> = BTreeMap::new();
                    for (u_name, t_name) in assignments {
                        if let Some(u_spec) = problem.units.get(u_name) {
                            *target_used.entry(t_name.as_str()).or_insert(0.0) +=
                                u_spec.demand.get(resource).copied().unwrap_or(0.0);
                        }
                    }
                    for (t_name, used) in target_used {
                        let cap = problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.capacity.get(resource))
                            .copied()
                            .unwrap_or(0.0);
                        if let Some(max_u) = effective_util {
                            let limit = cap * max_u;
                            if used > limit + EPSILON {
                                violations.push(ConstraintViolation {
                                    kind: "capacity".to_string(),
                                    detail: format!(
                                        "target '{t_name}' exceeded {resource}: {used:.2} > {limit:.2}"
                                    ),
                                });
                            }
                        }
                        if let Some(max_a) = max_absolute
                            && used > *max_a + EPSILON {
                                violations.push(ConstraintViolation {
                                    kind: "capacity".to_string(),
                                    detail: format!(
                                        "target '{t_name}' exceeded absolute {resource}: {used:.2} > {max_a:.2}"
                                    ),
                                });
                            }
                    }
                }
            }
            ConstraintSpec::Spread {
                group,
                max_per_target,
                scope,
                max_per_scope,
            } => {
                if let Some(max_t) = max_per_target {
                    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
                    for (u_name, t_name) in assignments {
                        if let Some(g_val) =
                            problem.units.get(u_name).and_then(|u| u.groups.get(group))
                        {
                            *counts.entry((t_name.as_str(), g_val.as_str())).or_insert(0) += 1;
                        }
                    }
                    for ((t_name, g_val), count) in counts {
                        if count > *max_t {
                            violations.push(ConstraintViolation {
                                kind: "spread".to_string(),
                                detail: format!(
                                    "target '{t_name}' has {count} units of {group}={g_val} (max {max_t})"
                                ),
                            });
                        }
                    }
                }
                if let (Some(s_key), Some(max_s)) = (scope, max_per_scope) {
                    let mut counts: BTreeMap<(&str, &str), usize> = BTreeMap::new();
                    for (u_name, t_name) in assignments {
                        if let (Some(g_val), Some(s_val)) = (
                            problem.units.get(u_name).and_then(|u| u.groups.get(group)),
                            problem
                                .targets
                                .get(t_name)
                                .and_then(|t| t.scopes.get(s_key)),
                        ) {
                            *counts.entry((s_val.as_str(), g_val.as_str())).or_insert(0) += 1;
                        }
                    }
                    for ((s_val, g_val), count) in counts {
                        if count > *max_s {
                            violations.push(ConstraintViolation {
                                kind: "spread".to_string(),
                                detail: format!(
                                    "scope {s_key}={s_val} has {count} units of {group}={g_val} (max {max_s})"
                                ),
                            });
                        }
                    }
                }
            }
            ConstraintSpec::Colocate { group, scope } => {
                let mut group_locations: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
                for (u_name, t_name) in assignments {
                    let Some(g_val) = problem.units.get(u_name).and_then(|u| u.groups.get(group))
                    else {
                        continue;
                    };
                    let loc = if let Some(s_key) = scope {
                        problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.scopes.get(s_key))
                            .map(String::as_str)
                            .unwrap_or("")
                    } else {
                        t_name.as_str()
                    };
                    group_locations.entry(g_val.as_str()).or_default().insert(loc);
                }
                for (g_val, locs) in group_locations {
                    if locs.len() > 1 {
                        violations.push(ConstraintViolation {
                            kind: "colocate".to_string(),
                            detail: format!(
                                "group {group}={g_val} spread across {} locations: {:?}",
                                locs.len(),
                                locs
                            ),
                        });
                    }
                }
            }
            ConstraintSpec::Drain { targets } => {
                let drained_set: BTreeSet<&str> = targets.iter().map(String::as_str).collect();
                for (u_name, t_name) in assignments {
                    if drained_set.contains(t_name.as_str()) {
                        violations.push(ConstraintViolation {
                            kind: "drain".to_string(),
                            detail: format!(
                                "unit '{u_name}' remains on drained target '{t_name}'"
                            ),
                        });
                    }
                }
            }
        }
    }

    violations
}
