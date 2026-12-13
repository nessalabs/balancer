use crate::compiled::{AssignmentState, CompiledConstraint, CompiledModel, TieredScore, EPSILON};
use crate::model::{ConstraintSpec, GoalKind, LabelOp, LabelValue, Problem, SolveMode};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub damping_note: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SolveStats {
    pub engine: String,
    pub elapsed_micros: u128,
    pub evaluations: u64,
}

/// Scope of a mathematical bound reported on [`Solution::bounds`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundScope {
    /// Bound applies to the full lexicographic objective vector.
    FullLexicographic,
    /// Bound applies to tier 0 of the objective.
    Tier0,
    /// Bound certifies a ceiling on the number of feasibly placeable units.
    PlacementCountOnly,
}

/// First-class mathematical bound summary attached to a [`Solution`] when available.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoundsReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placement_ceiling: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objective_lower_bound: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proof_scope: Option<BoundScope>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub method: Option<String>,
}

/// Root-cause classification for an unassigned unit in a partial/infeasible [`Solution`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OmissionReason {
    /// Unit has zero statically eligible targets (failed `require` predicates or all drained).
    NoEligibleTarget,
    /// Unit's demand exceeds the empty capacity limit of every statically eligible target.
    ExceedsTargetCapacity,
    /// Unit fits on at least one empty eligible target, but was blocked at the final snapshot.
    BlockedAtSnapshot,
}

/// Structured diagnostic for a single unassigned unit in [`Solution::omissions`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmissionReport {
    pub unit: String,
    pub priority: i32,
    pub reason: OmissionReason,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_eligible_target: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub resource_shortfall: BTreeMap<String, f64>,
}

/// One weighted slice of a splittable unit placed onto a target.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SplitPart {
    pub target: String,
    pub fraction: f64,
}

/// Complete, independently verified result of solving a [`Problem`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Solution {
    pub status: SolveStatus,
    pub assignments: BTreeMap<String, String>,
    /// Weighted placements for units split across multiple targets (`unit -> [(target, fraction)]`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub split_assignments: BTreeMap<String, Vec<SplitPart>>,
    pub unassigned: Vec<String>,
    pub moves: Vec<Move>,
    pub objective: TieredScore,
    pub violations: Vec<ConstraintViolation>,
    pub explanation: Explanation,
    /// Sound mathematical bounds (e.g. aggregate capacity placement ceiling on partial solves).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounds: Option<BoundsReport>,
    /// Per-unit diagnostics for every unit in `unassigned` (empty when all units are placed).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omissions: Vec<OmissionReport>,
    pub stats: SolveStats,
}

impl Solution {
    /// Returns the weighted `(target, fraction)` parts for `unit`, covering both atomic
    /// placements (`[(target, 1.0)]`) and split placements.
    pub fn unit_parts(&self, unit: &str) -> Vec<SplitPart> {
        if let Some(parts) = self.split_assignments.get(unit) {
            parts.clone()
        } else if let Some(target) = self.assignments.get(unit) {
            vec![SplitPart {
                target: target.clone(),
                fraction: 1.0,
            }]
        } else {
            Vec::new()
        }
    }
}

fn score_for_assignments(
    model: &CompiledModel,
    assignments: &BTreeMap<String, String>,
    split_assignments: &BTreeMap<String, Vec<SplitPart>>,
    violations: &mut Vec<ConstraintViolation>,
) -> (TieredScore, AssignmentState) {
    let mut state = AssignmentState::new(model);
    for (u_name, t_name) in assignments {
        match (model.unit_index.get(u_name), model.target_index.get(t_name)) {
            (Some(&u_idx), Some(&t_idx)) => state.place(model, u_idx, t_idx),
            _ => violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!(
                    "assignment references unknown unit '{u_name}' or target '{t_name}'"
                ),
            }),
        }
    }
    for (u_name, parts) in split_assignments {
        let Some(&u_idx) = model.unit_index.get(u_name) else {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("split assignment references unknown unit '{u_name}'"),
            });
            continue;
        };
        let mut idx_parts = Vec::with_capacity(parts.len());
        let mut ok = true;
        for part in parts {
            if !part.fraction.is_finite() || part.fraction <= 0.0 {
                ok = false;
                continue;
            }
            if let Some(&t_idx) = model.target_index.get(&part.target) {
                idx_parts.push((t_idx, part.fraction));
            } else {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "split assignment for '{u_name}' references unknown target '{}'",
                        part.target
                    ),
                });
                ok = false;
            }
        }
        if ok
            && !idx_parts.is_empty()
            && state.unit_to_target[u_idx].is_none()
            && !state.unit_splits.contains_key(&u_idx)
        {
            state.place_split(model, u_idx, idx_parts);
        }
    }
    let score = state.evaluate_score(model);
    (score, state)
}

/// Computes tightest unscoped `Capacity` limits `[t * nr + r]` and per-resource constrained flags.
fn unscoped_capacity_limits(model: &CompiledModel) -> (Vec<f64>, Vec<bool>) {
    let num_t = model.num_targets();
    let nr = model.num_resources();
    let mut eff_lim = vec![f64::INFINITY; num_t * nr];
    let mut res_constrained = vec![false; nr];
    for c in &model.constraints {
        if let CompiledConstraint::Capacity {
            resource_idx,
            scope_key: None,
            target_limits,
            ..
        } = c
        {
            let r = *resource_idx;
            res_constrained[r] = true;
            for (t, &lim) in target_limits.iter().enumerate() {
                if lim.is_finite() {
                    let slot = t * nr + r;
                    eff_lim[slot] = eff_lim[slot].min(lim.max(0.0));
                }
            }
        }
    }
    (eff_lim, res_constrained)
}

/// Classifies every unassigned unit using the verified `AssignmentState` snapshot.
fn build_omission_reports(
    model: &CompiledModel,
    state: &AssignmentState,
    unassigned: &[String],
    eff_lim: &[f64],
    res_constrained: &[bool],
) -> Vec<OmissionReport> {
    let nr = model.num_resources();
    let mut omissions = Vec::with_capacity(unassigned.len());

    for u_name in unassigned {
        let Some(&u_idx) = model.unit_index.get(u_name) else {
            continue;
        };
        let priority = model.unit_priority[u_idx];
        let elig = model.eligible_targets_for(u_idx);
        if elig.is_empty() {
            omissions.push(OmissionReport {
                unit: u_name.clone(),
                priority,
                reason: OmissionReason::NoEligibleTarget,
                closest_eligible_target: None,
                resource_shortfall: BTreeMap::new(),
            });
            continue;
        }

        // Check whether `u_idx` fits on at least one eligible target when empty.
        let mut any_fits_empty = false;
        for &t in elig {
            let mut fits = true;
            for r in 0..nr {
                if !res_constrained[r] {
                    continue;
                }
                let lim = eff_lim[t * nr + r];
                if !lim.is_finite() {
                    continue;
                }
                if model.demand_on(u_idx, t, r) > lim + EPSILON {
                    fits = false;
                    break;
                }
            }
            if fits {
                any_fits_empty = true;
                break;
            }
        }

        let reason = if any_fits_empty {
            OmissionReason::BlockedAtSnapshot
        } else {
            OmissionReason::ExceedsTargetCapacity
        };

        // Pick the closest eligible target minimizing (worst relative shortfall, total absolute
        // shortfall, target index), with an explicit `cap == 0` guard to prevent NaN / div-by-zero.
        // For huge partial solves (`|unassigned| * |elig| > 2_000_000`), stride-sample up to 32
        // eligible targets so post-solve reporting stays bounded in milliseconds.
        let mut best_t: Option<(usize, f64, f64)> = None;
        let sample_stride = if unassigned.len().saturating_mul(elig.len()) > 2_000_000
            && elig.len() > 32
        {
            (elig.len() / 32).max(1)
        } else {
            1
        };
        let mut idx = 0usize;
        while idx < elig.len() {
            let t = elig[idx];
            idx += sample_stride;
            let mut max_rel = 0.0_f64;
            let mut sum_short = 0.0_f64;
            for r in 0..nr {
                if !res_constrained[r] {
                    continue;
                }
                let lim = eff_lim[t * nr + r];
                if !lim.is_finite() {
                    continue;
                }
                let base_used = if reason == OmissionReason::BlockedAtSnapshot {
                    state.target_used[t * nr + r]
                } else {
                    0.0
                };
                let short = (base_used + model.demand_on(u_idx, t, r) - lim).max(0.0);
                let rel = if short <= EPSILON {
                    0.0
                } else if lim > EPSILON {
                    short / lim
                } else {
                    f64::INFINITY
                };
                if rel > max_rel {
                    max_rel = rel;
                }
                if short > EPSILON {
                    sum_short += short;
                }
            }
            let better = match best_t {
                None => true,
                Some((bt, b_rel, b_sum)) => {
                    max_rel
                        .total_cmp(&b_rel)
                        .then_with(|| sum_short.total_cmp(&b_sum))
                        .then_with(|| t.cmp(&bt))
                        == std::cmp::Ordering::Less
                }
            };
            if better {
                best_t = Some((t, max_rel, sum_short));
                if max_rel == 0.0 && sum_short == 0.0 {
                    // `elig` is sorted by target index, so no later target can improve on (0, 0, t).
                    break;
                }
            }
        }

        let closest_t = best_t.map(|(t, _, _)| t);
        let mut resource_shortfall = BTreeMap::new();
        if let Some(t) = closest_t {
            for r in 0..nr {
                if !res_constrained[r] {
                    continue;
                }
                let lim = eff_lim[t * nr + r];
                if !lim.is_finite() {
                    continue;
                }
                let base_used = if reason == OmissionReason::BlockedAtSnapshot {
                    state.target_used[t * nr + r]
                } else {
                    0.0
                };
                let short = (base_used + model.demand_on(u_idx, t, r) - lim).max(0.0);
                if short > EPSILON {
                    resource_shortfall.insert(model.resource_names[r].clone(), short);
                }
            }
        }

        omissions.push(OmissionReport {
            unit: u_name.clone(),
            priority,
            reason,
            closest_eligible_target: closest_t.map(|t| model.target_names[t].clone()),
            resource_shortfall,
        });
    }

    omissions
}

/// Computes a mathematically sound upper bound on the number of atomic units that can be feasibly
/// placed simultaneously: `min(placeable_units, min_r aggregate_capacity_prefix_count_r)`.
fn compute_aggregate_placement_ceiling(
    model: &CompiledModel,
    eff_lim: &[f64],
    res_constrained: &[bool],
) -> usize {
    let num_t = model.num_targets();
    let num_u = model.num_units();
    let nr = model.num_resources();

    let mut target_has_fixed = vec![false; num_t];
    let mut unit_is_fixed = vec![false; num_u];
    let mut unit_placeable = vec![false; num_u];
    let mut placeable_units = 0usize;

    for u in 0..num_u {
        let fixed = if let Some(init_t) = model.initial_assignment[u] {
            model.pinned[u]
                || model.problem.mode == SolveMode::PlacePending
                || (model.cooldown[u] && !model.drained[init_t])
        } else {
            false
        };
        unit_is_fixed[u] = fixed;
        if fixed && let Some(init_t) = model.initial_assignment[u] {
            target_has_fixed[init_t] = true;
        }
        if fixed || !model.eligible_targets_for(u).is_empty() {
            unit_placeable[u] = true;
            placeable_units += 1;
        }
    }

    let mut ceiling = placeable_units;
    if ceiling == 0 {
        return 0;
    }

    let mut min_demands: Vec<f64> = Vec::with_capacity(placeable_units);
    for (r, &constrained) in res_constrained.iter().enumerate().take(nr) {
        if !constrained {
            continue;
        }
        let mut total_cap = 0.0_f64;
        let mut usable_targets = 0usize;
        for t in 0..num_t {
            if !model.drained[t] || target_has_fixed[t] {
                total_cap += eff_lim[t * nr + r];
                usable_targets += 1;
            }
        }
        if !total_cap.is_finite() {
            continue;
        }
        min_demands.clear();
        for u in 0..num_u {
            if !unit_placeable[u] {
                continue;
            }
            let min_d = if unit_is_fixed[u] {
                let init_t = model.initial_assignment[u].unwrap();
                model.demand_on(u, init_t, r)
            } else {
                let mut md = f64::INFINITY;
                for &t in model.eligible_targets_for(u) {
                    let d = model.demand_on(u, t, r);
                    if d < md {
                        md = d;
                    }
                }
                if md.is_finite() { md } else { 0.0 }
            };
            min_demands.push(min_d.max(0.0));
        }
        min_demands.sort_by(|a, b| a.total_cmp(b));
        let cap_tol = total_cap + EPSILON * (usable_targets.max(1) as f64);
        let mut acc = 0.0_f64;
        let mut count = 0usize;
        for &d in &min_demands {
            if acc + d <= cap_tol {
                acc += d;
                count += 1;
            } else {
                break;
            }
        }
        ceiling = ceiling.min(count);
    }

    ceiling
}

/// Independently verifies an atomic assignment map directly against the original [`Problem`]
/// (never trusting solver-internal counters or flags), applies hysteresis damping if configured,
/// and assembles the final [`Solution`].
pub fn verify_and_build_solution(
    model: &CompiledModel,
    assignments: BTreeMap<String, String>,
    proved_optimal: bool,
    explanation: Explanation,
    stats: SolveStats,
) -> Solution {
    verify_and_build_solution_with_splits(
        model,
        assignments,
        BTreeMap::new(),
        proved_optimal,
        explanation,
        stats,
    )
}

/// Independently verifies both atomic `assignments` and weighted `split_assignments` directly
/// against the original [`Problem`] and assembles the final [`Solution`].
pub fn verify_and_build_solution_with_splits(
    model: &CompiledModel,
    mut assignments: BTreeMap<String, String>,
    mut split_assignments: BTreeMap<String, Vec<SplitPart>>,
    mut proved_optimal: bool,
    mut explanation: Explanation,
    stats: SolveStats,
) -> Solution {
    let problem = &model.problem;
    let mut violations = verify_independent_full(problem, &assignments, &split_assignments);
    let mut score_viols = Vec::new();
    let (mut objective, verified_state) =
        score_for_assignments(model, &assignments, &split_assignments, &mut score_viols);
    if !score_viols.is_empty() && !violations.iter().any(|v| v.kind == "integrity") {
        violations.extend(score_viols);
    }

    let mut unassigned = Vec::new();
    for u_name in problem.units.keys() {
        if !assignments.contains_key(u_name) && !split_assignments.contains_key(u_name) {
            unassigned.push(u_name.clone());
        }
    }

    // Apply hysteresis deadband (`damping.min_improvement`): only compare complete, feasible
    // solutions against a complete, feasible initial assignment (never a partial fleet), and
    // downgrade `proved_optimal` on rollback since the kept initial assignment is not optimal.
    if model.damping_min_improvement > 0.0 && violations.is_empty() && unassigned.is_empty() {
        let initial_map: BTreeMap<String, String> = problem
            .units
            .iter()
            .filter_map(|(u, spec)| spec.assigned.as_ref().map(|t| (u.clone(), t.clone())))
            .collect();
        let initial_complete = initial_map.len() == problem.units.len();
        if initial_complete
            && (initial_map != assignments || !split_assignments.is_empty())
            && verify_independent(problem, &initial_map).is_empty()
        {
            let mut init_viols = Vec::new();
            let empty_splits = BTreeMap::new();
            let (init_score, _) =
                score_for_assignments(model, &initial_map, &empty_splits, &mut init_viols);
            if init_viols.is_empty() {
                let keep_initial = match objective.improvement_over(&init_score) {
                    None => true,
                    Some((_, delta)) => delta < model.damping_min_improvement - EPSILON,
                };
                if keep_initial {
                    let note = match objective.improvement_over(&init_score) {
                        Some((tier, delta)) => format!(
                            "hysteresis kept initial assignment: tier {tier} improvement {delta:.4} < min_improvement {:.4}",
                            model.damping_min_improvement
                        ),
                        None => "hysteresis kept initial assignment: no objective improvement"
                            .to_string(),
                    };
                    assignments = initial_map;
                    split_assignments.clear();
                    objective = init_score;
                    explanation.damping_note = Some(note);
                    proved_optimal = false;
                }
            }
        }
    }

    // Zero overhead when every unit is placed: only compute omissions & placement ceiling
    // when `!unassigned.is_empty()`.
    let (bounds, omissions) = if unassigned.is_empty() {
        (None, Vec::new())
    } else {
        let (eff_lim, res_constrained) = unscoped_capacity_limits(model);
        let omissions =
            build_omission_reports(model, &verified_state, &unassigned, &eff_lim, &res_constrained);
        let bounds = if !model.has_splittable_units {
            let ceiling = compute_aggregate_placement_ceiling(model, &eff_lim, &res_constrained);
            Some(BoundsReport {
                placement_ceiling: Some(ceiling),
                objective_lower_bound: None,
                proof_scope: Some(BoundScope::PlacementCountOnly),
                method: Some("aggregate_capacity_ceiling".to_string()),
            })
        } else {
            None
        };
        (bounds, omissions)
    };

    // Compute moves diff against initial assignments.
    let mut moves = Vec::new();
    for (u_name, u_spec) in &problem.units {
        if let Some(new_t) = assignments.get(u_name) {
            if u_spec.assigned.as_deref() != Some(new_t.as_str()) {
                moves.push(Move {
                    unit: u_name.clone(),
                    from: u_spec.assigned.clone(),
                    to: new_t.clone(),
                });
            }
        } else if let Some(parts) = split_assignments.get(u_name) {
            for part in parts {
                if u_spec.assigned.as_deref() != Some(part.target.as_str()) {
                    moves.push(Move {
                        unit: u_name.clone(),
                        from: u_spec.assigned.clone(),
                        to: part.target.clone(),
                    });
                }
            }
        }
    }

    // Only report `Infeasible` when mathematically proved: either exact search exhausted the full
    // space with no feasible solution (`proved_optimal`), or at least one unit has zero statically
    // eligible targets. Heuristic failures and budgeted timeouts return `Partial`.
    // Never certify `Optimal` if any objective tier score is non-finite.
    let objective_finite = objective.tiers.values().all(|v| v.is_finite());
    let statically_infeasible =
        (0..model.num_units()).any(|u| model.eligible_targets_for(u).is_empty());
    let status = if violations.is_empty() && unassigned.is_empty() {
        if proved_optimal && objective_finite {
            SolveStatus::Optimal
        } else {
            SolveStatus::Feasible
        }
    } else if proved_optimal || statically_infeasible {
        SolveStatus::Infeasible
    } else {
        SolveStatus::Partial
    };

    Solution {
        status,
        assignments,
        split_assignments,
        unassigned,
        moves,
        objective,
        violations,
        explanation,
        bounds,
        omissions,
        stats,
    }
}

/// Checks every hard constraint directly from the original [`Problem`] and atomic `assignments`.
pub fn verify_independent(
    problem: &Problem,
    assignments: &BTreeMap<String, String>,
) -> Vec<ConstraintViolation> {
    verify_independent_full(problem, assignments, &BTreeMap::new())
}

/// Checks every hard constraint directly from the original [`Problem`], atomic `assignments`,
/// and weighted `split_assignments`.
pub fn verify_independent_full(
    problem: &Problem,
    assignments: &BTreeMap<String, String>,
    split_assignments: &BTreeMap<String, Vec<SplitPart>>,
) -> Vec<ConstraintViolation> {
    let mut violations = Vec::new();

    // 0. Referential & numeric integrity: reject unknown units/targets and non-finite/negative
    // capacities or demands before evaluating constraints so NaN comparisons never pass silently.
    for (u_name, t_name) in assignments {
        if !problem.units.contains_key(u_name) {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("assignment references unknown unit '{u_name}'"),
            });
        }
        if !problem.targets.contains_key(t_name) {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("assignment for '{u_name}' references unknown target '{t_name}'"),
            });
        }
    }
    for (u_name, parts) in split_assignments {
        if !problem.units.contains_key(u_name) {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("split assignment references unknown unit '{u_name}'"),
            });
        }
        for part in parts {
            if !problem.targets.contains_key(&part.target) {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "split assignment for '{u_name}' references unknown target '{}'",
                        part.target
                    ),
                });
            }
        }
    }
    for (t_name, t_spec) in &problem.targets {
        if !t_spec.fixed_cost.is_finite() {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!(
                    "target '{t_name}' has non-finite fixed_cost {}",
                    t_spec.fixed_cost
                ),
            });
        }
        for (r_name, &cap) in &t_spec.capacity {
            if !cap.is_finite() || cap < 0.0 {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "target '{t_name}' has invalid capacity {cap} for resource '{r_name}'"
                    ),
                });
            }
        }
        for (r_name, &soft) in &t_spec.soft_capacity {
            if !soft.is_finite() || soft < 0.0 {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "target '{t_name}' has invalid soft_capacity {soft} for resource '{r_name}'"
                    ),
                });
            }
        }
    }
    for (u_name, u_spec) in &problem.units {
        if !u_spec.stickiness.is_finite() || u_spec.stickiness < 0.0 {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!(
                    "unit '{u_name}' has invalid stickiness {}",
                    u_spec.stickiness
                ),
            });
        }
        if let Some(ref init_t) = u_spec.assigned
            && !problem.targets.contains_key(init_t)
        {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("unit '{u_name}' references unknown assigned target '{init_t}'"),
            });
        }
        for pref in &u_spec.prefer {
            if !pref.score.is_finite() {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "unit '{u_name}' has non-finite preference score {}",
                        pref.score
                    ),
                });
            }
        }
        if let Some(ref sp) = u_spec.split {
            if sp.max_parts == Some(0) {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!("unit '{u_name}' split.max_parts must be >= 1"),
                });
            }
            if let Some(mf) = sp.min_fraction
                && (!mf.is_finite() || mf <= 0.0 || mf > 1.0)
            {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!(
                        "unit '{u_name}' has invalid split.min_fraction {mf} (must be in (0, 1])"
                    ),
                });
            }
            if let Some(q) = sp.quantum_denominator
                && q < 2
            {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!(
                        "unit '{u_name}' has invalid split.quantum_denominator {q} (must be >= 2)"
                    ),
                });
            }
            if let Some(ref min_amts) = sp.min_amount {
                for (r_name, &min_a) in min_amts {
                    if !min_a.is_finite() || min_a < 0.0 {
                        violations.push(ConstraintViolation {
                            kind: "split".to_string(),
                            detail: format!(
                                "unit '{u_name}' has invalid split.min_amount[{r_name}] = {min_a}"
                            ),
                        });
                    }
                }
            }
        }
        for (r_name, &dem) in &u_spec.demand {
            if !dem.is_finite() || dem < 0.0 {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "unit '{u_name}' has invalid demand {dem} for resource '{r_name}'"
                    ),
                });
            }
        }
        for (t_name, res_map) in &u_spec.target_demand {
            for (r_name, &dem) in res_map {
                if !dem.is_finite() || dem < 0.0 {
                    violations.push(ConstraintViolation {
                        kind: "integrity".to_string(),
                        detail: format!(
                            "unit '{u_name}' has invalid target_demand {dem} on '{t_name}' for resource '{r_name}'"
                        ),
                    });
                }
            }
        }
    }
    for goal in &problem.goals {
        if !goal.weight.is_finite() || goal.weight < 0.0 {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!("goal has invalid weight {}", goal.weight),
            });
        }
        match &goal.kind {
            GoalKind::LastResort {
                secondary_penalty,
                last_resort_penalty,
            } if !secondary_penalty.is_finite()
                || *secondary_penalty < 0.0
                || !last_resort_penalty.is_finite()
                || *last_resort_penalty < 0.0 =>
            {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!(
                        "last_resort goal has invalid penalties ({secondary_penalty}, {last_resort_penalty})"
                    ),
                });
            }
            GoalKind::ReserveSpecialized { penalty, .. }
                if !penalty.is_finite() || *penalty < 0.0 =>
            {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!("reserve_specialized goal has invalid penalty {penalty}"),
                });
            }
            GoalKind::ResourceRatio { target_ratio, .. }
                if !target_ratio.is_finite() || *target_ratio < 0.0 =>
            {
                violations.push(ConstraintViolation {
                    kind: "integrity".to_string(),
                    detail: format!("resource_ratio goal has invalid target_ratio {target_ratio}"),
                });
            }
            _ => {}
        }
    }
    if let Some(ref damping) = problem.damping {
        if !damping.move_penalty.is_finite() || damping.move_penalty < 0.0 {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!(
                    "damping.move_penalty must be finite and >= 0, got {}",
                    damping.move_penalty
                ),
            });
        }
        if !damping.min_improvement.is_finite() || damping.min_improvement < 0.0 {
            violations.push(ConstraintViolation {
                kind: "integrity".to_string(),
                detail: format!(
                    "damping.min_improvement must be finite and >= 0, got {}",
                    damping.min_improvement
                ),
            });
        }
    }

    let drained_targets: BTreeSet<&str> = problem
        .constraints
        .iter()
        .filter_map(|c| match c {
            ConstraintSpec::Drain { targets } => Some(targets.iter().map(String::as_str)),
            _ => None,
        })
        .flatten()
        .collect();

    // 1. Pinned units, cooldown units & unit `require` predicates.
    for (u_name, u_spec) in &problem.units {
        if u_spec.pinned
            && let Some(ref init_t) = u_spec.assigned
            && assignments.get(u_name) != Some(init_t)
        {
            violations.push(ConstraintViolation {
                kind: "pinned".to_string(),
                detail: format!(
                    "pinned unit '{u_name}' must stay on '{init_t}', found {:?}",
                    assignments.get(u_name)
                ),
            });
        }
        if u_spec.cooldown
            && let Some(ref init_t) = u_spec.assigned
            && !drained_targets.contains(init_t.as_str())
            && assignments.get(u_name) != Some(init_t)
        {
            violations.push(ConstraintViolation {
                kind: "cooldown".to_string(),
                detail: format!(
                    "cooldown unit '{u_name}' must stay on '{init_t}', found {:?}",
                    assignments.get(u_name)
                ),
            });
        }
        if problem.mode == crate::model::SolveMode::PlacePending
            && let Some(ref init_t) = u_spec.assigned
            && !drained_targets.contains(init_t.as_str())
            && assignments.get(u_name) != Some(init_t)
        {
            violations.push(ConstraintViolation {
                kind: "place_pending".to_string(),
                detail: format!(
                    "unit '{u_name}' on healthy target '{init_t}' cannot move in place_pending mode, found {:?}",
                    assignments.get(u_name)
                ),
            });
        }
        if let Some(t_name) = assignments.get(u_name)
            && let Some(t_spec) = problem.targets.get(t_name)
        {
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
        if let Some(parts) = split_assignments.get(u_name) {
            if assignments.contains_key(u_name) {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!(
                        "unit '{u_name}' appears in both assignments and split_assignments"
                    ),
                });
            }
            if !u_spec.splittable && u_spec.split.is_none() {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!("non-splittable unit '{u_name}' was split across targets"),
                });
            }
            let mut sum_f = 0.0_f64;
            let mut seen_targets = BTreeSet::new();
            let mut label_val: Option<Option<String>> = None;
            let sp = u_spec.split.as_ref();
            if parts.len() < 2 {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!(
                        "unit '{u_name}' split_assignments must have at least 2 parts, got {}",
                        parts.len()
                    ),
                });
            }
            if let Some(mp) = sp.and_then(|s| s.max_parts)
                && parts.len() > mp
            {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!(
                        "unit '{u_name}' split into {} parts > max_parts {mp}",
                        parts.len()
                    ),
                });
            }
            for part in parts {
                if !part.fraction.is_finite()
                    || part.fraction <= EPSILON
                    || part.fraction > 1.0 + 1e-6
                {
                    violations.push(ConstraintViolation {
                        kind: "split".to_string(),
                        detail: format!(
                            "unit '{u_name}' has invalid split fraction {}",
                            part.fraction
                        ),
                    });
                }
                sum_f += part.fraction;
                if !seen_targets.insert(part.target.as_str()) {
                    violations.push(ConstraintViolation {
                        kind: "split".to_string(),
                        detail: format!(
                            "unit '{u_name}' has duplicate target '{}' in split_assignments",
                            part.target
                        ),
                    });
                }
                if let Some(mf) = sp.and_then(|s| s.min_fraction)
                    && mf.is_finite()
                    && mf > 0.0
                    && mf <= 1.0
                    && (!part.fraction.is_finite() || part.fraction + 1e-6 < mf)
                {
                    violations.push(ConstraintViolation {
                        kind: "split".to_string(),
                        detail: format!(
                            "unit '{u_name}' part on '{}' has fraction {:.4} < min_fraction {mf:.4}",
                            part.target, part.fraction
                        ),
                    });
                }
                if let Some(q) = sp.and_then(|s| s.quantum_denominator)
                    && q >= 2
                {
                    let qf = q as f64;
                    let scaled = part.fraction * qf;
                    let rounded = scaled.round();
                    let q_tol = (qf * 64.0 * f64::EPSILON).clamp(1e-6, 1e-4);
                    if !scaled.is_finite()
                        || rounded < 1.0
                        || rounded >= qf
                        || (scaled - rounded).abs() > q_tol
                    {
                        violations.push(ConstraintViolation {
                            kind: "split".to_string(),
                            detail: format!(
                                "unit '{u_name}' part on '{}' has fraction {:.6} which is not an exact multiple k/{q} with 1 <= k < {q}",
                                part.target, part.fraction
                            ),
                        });
                    }
                }
                if let Some(min_amts) = sp.and_then(|s| s.min_amount.as_ref()) {
                    for (r_name, &min_a) in min_amts {
                        if !min_a.is_finite() || min_a < 0.0 {
                            continue;
                        }
                        let dem = u_spec
                            .target_demand
                            .get(&part.target)
                            .and_then(|m| m.get(r_name))
                            .or_else(|| u_spec.demand.get(r_name))
                            .copied()
                            .unwrap_or(0.0);
                        let amt = dem * part.fraction;
                        if !dem.is_finite() || !amt.is_finite() || amt + 1e-6 < min_a {
                            violations.push(ConstraintViolation {
                                kind: "split".to_string(),
                                detail: format!(
                                    "unit '{u_name}' part on '{}' has {r_name} {:.4} < min_amount {min_a:.4}",
                                    part.target,
                                    dem * part.fraction
                                ),
                            });
                        }
                    }
                }
                if let Some(t_spec) = problem.targets.get(&part.target) {
                    if drained_targets.contains(part.target.as_str()) {
                        violations.push(ConstraintViolation {
                            kind: "drain".to_string(),
                            detail: format!(
                                "split unit '{u_name}' placed on drained target '{}'",
                                part.target
                            ),
                        });
                    }
                    for expr in &u_spec.require {
                        if !expr.matches(&t_spec.labels) {
                            violations.push(ConstraintViolation {
                                kind: "require".to_string(),
                                detail: format!(
                                    "split unit '{u_name}' on target '{}' violates require: {expr}",
                                    part.target
                                ),
                            });
                        }
                    }
                    if let Some(lk) = sp.and_then(|s| s.same_label.as_deref()) {
                        let cur_v = t_spec.labels.get(lk).map(ToString::to_string);
                        if cur_v.is_none() {
                            violations.push(ConstraintViolation {
                                kind: "split".to_string(),
                                detail: format!(
                                    "split unit '{u_name}' target '{}' missing required same_label '{lk}'",
                                    part.target
                                ),
                            });
                        } else if let Some(ref expected) = label_val {
                            if expected != &cur_v {
                                violations.push(ConstraintViolation {
                                    kind: "split".to_string(),
                                    detail: format!(
                                        "split unit '{u_name}' violates same_label '{lk}': {:?} != {:?}",
                                        cur_v, expected
                                    ),
                                });
                            }
                        } else {
                            label_val = Some(cur_v);
                        }
                    }
                }
            }
            if !sum_f.is_finite() || (sum_f - 1.0).abs() > 1e-5 {
                violations.push(ConstraintViolation {
                    kind: "split".to_string(),
                    detail: format!(
                        "split unit '{u_name}' fractions sum to {sum_f:.6}, expected 1.0"
                    ),
                });
            }
        }
    }

    // 2. Problem-level constraints.
    // Unified occupancy view covering both atomic assignments and split parts so placement
    // constraints (Require, Spread, Colocate, Depend, MaxDistinctGroups) never miss split units.
    let mut occupancies: Vec<(&str, &str)> = Vec::with_capacity(
        assignments.len() + split_assignments.values().map(Vec::len).sum::<usize>(),
    );
    for (u_name, t_name) in assignments {
        occupancies.push((u_name.as_str(), t_name.as_str()));
    }
    for (u_name, parts) in split_assignments {
        for part in parts {
            occupancies.push((u_name.as_str(), part.target.as_str()));
        }
    }

    struct HardQuotaRef<'a> {
        where_unit: &'a [crate::model::UnitExpr],
        where_target: &'a [crate::model::LabelExpr],
        resource: &'a str,
        max_absolute: Option<f64>,
        max_share: Option<f64>,
    }
    let mut hard_quotas: Vec<HardQuotaRef<'_>> = Vec::new();

    for constraint in &problem.constraints {
        match constraint {
            ConstraintSpec::Capacity {
                resource,
                max_utilization,
                max_absolute,
                scope,
                transient,
            } => {
                if let Some(u) = max_utilization
                    && (!u.is_finite() || *u <= 0.0)
                {
                    violations.push(ConstraintViolation {
                        kind: "capacity".to_string(),
                        detail: format!(
                            "capacity({resource}) has invalid max_utilization {u}"
                        ),
                    });
                }
                if let Some(a) = max_absolute
                    && (!a.is_finite() || *a < 0.0)
                {
                    violations.push(ConstraintViolation {
                        kind: "capacity".to_string(),
                        detail: format!(
                            "capacity({resource}) has invalid max_absolute {a}"
                        ),
                    });
                }
                let effective_util = match (max_utilization, max_absolute) {
                    (Some(u), _) if u.is_finite() && *u > 0.0 => Some(*u),
                    (Some(_), _) => None,
                    (None, None) => Some(1.0),
                    (None, Some(_)) => None,
                };
                let valid_max_abs = max_absolute.filter(|a| a.is_finite() && *a >= 0.0);
                let unit_demand_on = |u_spec: &crate::model::UnitSpec, t_name: &str| -> f64 {
                    u_spec
                        .target_demand
                        .get(t_name)
                        .and_then(|m| m.get(resource))
                        .or_else(|| u_spec.demand.get(resource))
                        .copied()
                        .unwrap_or(0.0)
                };
                if let Some(s_key) = scope {
                    let mut scope_used: BTreeMap<String, f64> = BTreeMap::new();
                    let mut scope_transient: BTreeMap<String, f64> = BTreeMap::new();
                    let mut scope_cap: BTreeMap<String, f64> = BTreeMap::new();
                    for t_spec in problem.targets.values() {
                        if let Some(s_val) = t_spec.scopes.get(s_key) {
                            *scope_cap.entry(s_val.clone()).or_insert(0.0) +=
                                t_spec.capacity.get(resource).copied().unwrap_or(0.0);
                        }
                    }
                    if *transient {
                        for u_spec in problem.units.values() {
                            if let Some(ref init_t) = u_spec.assigned
                                && let Some(init_t_spec) = problem.targets.get(init_t)
                                && let Some(init_s) = init_t_spec.scopes.get(s_key)
                            {
                                let dem = unit_demand_on(u_spec, init_t);
                                *scope_transient.entry(init_s.clone()).or_insert(0.0) += dem;
                            }
                        }
                    }
                    for (u_name, t_name) in assignments {
                        if let (Some(u_spec), Some(t_spec)) =
                            (problem.units.get(u_name), problem.targets.get(t_name))
                            && let Some(s_val) = t_spec.scopes.get(s_key)
                        {
                            let dem = unit_demand_on(u_spec, t_name);
                            *scope_used.entry(s_val.clone()).or_insert(0.0) += dem;
                            if *transient {
                                let init_s = u_spec
                                    .assigned
                                    .as_deref()
                                    .and_then(|it| problem.targets.get(it))
                                    .and_then(|ts| ts.scopes.get(s_key));
                                if init_s != Some(s_val) {
                                    *scope_transient.entry(s_val.clone()).or_insert(0.0) += dem;
                                }
                            }
                        }
                    }
                    for (u_name, parts) in split_assignments {
                        if let Some(u_spec) = problem.units.get(u_name) {
                            let init_s = if *transient {
                                u_spec
                                    .assigned
                                    .as_deref()
                                    .and_then(|it| problem.targets.get(it))
                                    .and_then(|ts| ts.scopes.get(s_key))
                            } else {
                                None
                            };
                            for part in parts {
                                if let Some(t_spec) = problem.targets.get(&part.target)
                                    && let Some(s_val) = t_spec.scopes.get(s_key)
                                {
                                    let dem =
                                        unit_demand_on(u_spec, &part.target) * part.fraction;
                                    *scope_used.entry(s_val.clone()).or_insert(0.0) += dem;
                                    if *transient && init_s != Some(s_val) {
                                        *scope_transient.entry(s_val.clone()).or_insert(0.0) += dem;
                                    }
                                }
                            }
                        }
                    }
                    for (s_val, &cap) in &scope_cap {
                        let used = scope_used.get(s_val).copied().unwrap_or(0.0);
                        let tr = scope_transient.get(s_val).copied().unwrap_or(0.0);
                        let effective_used = if *transient {
                            if !used.is_finite() || !tr.is_finite() {
                                f64::NAN
                            } else {
                                used.max(tr)
                            }
                        } else {
                            used
                        };
                        if effective_used.is_finite() && effective_used <= 0.0 {
                            continue;
                        }
                        if let Some(max_u) = effective_util {
                            let limit = cap * max_u;
                            if !effective_used.is_finite()
                                || limit.is_nan()
                                || effective_used > limit + EPSILON
                            {
                                violations.push(ConstraintViolation {
                                    kind: "capacity".to_string(),
                                    detail: format!(
                                        "scope {s_key}={s_val} exceeded {resource}: {effective_used:.2} > {limit:.2}"
                                    ),
                                });
                            }
                        }
                        if let Some(max_a) = valid_max_abs
                            && (!effective_used.is_finite() || effective_used > max_a + EPSILON)
                        {
                            violations.push(ConstraintViolation {
                                kind: "capacity".to_string(),
                                detail: format!(
                                    "scope {s_key}={s_val} exceeded absolute {resource}: {effective_used:.2} > {max_a:.2}"
                                ),
                            });
                        }
                    }
                } else {
                    let mut target_used: std::collections::HashMap<&str, f64> =
                        std::collections::HashMap::with_capacity(problem.targets.len());
                    let mut target_transient: std::collections::HashMap<&str, f64> = if *transient {
                        std::collections::HashMap::with_capacity(problem.targets.len())
                    } else {
                        std::collections::HashMap::new()
                    };
                    if *transient {
                        for u_spec in problem.units.values() {
                            if let Some(ref init_t) = u_spec.assigned {
                                let dem = unit_demand_on(u_spec, init_t);
                                *target_transient.entry(init_t.as_str()).or_insert(0.0) += dem;
                            }
                        }
                    }
                    for (u_name, t_name) in assignments {
                        if let Some(u_spec) = problem.units.get(u_name) {
                            let dem = unit_demand_on(u_spec, t_name);
                            *target_used.entry(t_name.as_str()).or_insert(0.0) += dem;
                            if *transient && u_spec.assigned.as_deref() != Some(t_name.as_str()) {
                                *target_transient.entry(t_name.as_str()).or_insert(0.0) += dem;
                            }
                        }
                    }
                    for (u_name, parts) in split_assignments {
                        if let Some(u_spec) = problem.units.get(u_name) {
                            for part in parts {
                                let dem = unit_demand_on(u_spec, &part.target) * part.fraction;
                                *target_used.entry(part.target.as_str()).or_insert(0.0) += dem;
                                if *transient
                                    && u_spec.assigned.as_deref() != Some(part.target.as_str())
                                {
                                    *target_transient.entry(part.target.as_str()).or_insert(0.0) +=
                                        dem;
                                }
                            }
                        }
                    }
                    for (t_name, t_spec) in &problem.targets {
                        let used = target_used.get(t_name.as_str()).copied().unwrap_or(0.0);
                        let tr = target_transient
                            .get(t_name.as_str())
                            .copied()
                            .unwrap_or(0.0);
                        let effective_used = if *transient {
                            if !used.is_finite() || !tr.is_finite() {
                                f64::NAN
                            } else {
                                used.max(tr)
                            }
                        } else {
                            used
                        };
                        if effective_used.is_finite() && effective_used <= 0.0 {
                            continue;
                        }
                        let cap = t_spec.capacity.get(resource).copied().unwrap_or(0.0);
                        if let Some(max_u) = effective_util {
                            let limit = cap * max_u;
                            if !effective_used.is_finite()
                                || limit.is_nan()
                                || effective_used > limit + EPSILON
                            {
                                violations.push(ConstraintViolation {
                                    kind: "capacity".to_string(),
                                    detail: format!(
                                        "target '{t_name}' exceeded {resource}: {effective_used:.2} > {limit:.2}"
                                    ),
                                });
                            }
                        }
                        if let Some(max_a) = valid_max_abs
                            && (!effective_used.is_finite() || effective_used > max_a + EPSILON)
                        {
                            violations.push(ConstraintViolation {
                                kind: "capacity".to_string(),
                                detail: format!(
                                    "target '{t_name}' exceeded absolute {resource}: {effective_used:.2} > {max_a:.2}"
                                ),
                            });
                        }
                    }
                }
            }
            ConstraintSpec::Require {
                where_unit,
                require_target,
            } => {
                for &(u_name, t_name) in &occupancies {
                    if let (Some(u_spec), Some(t_spec)) =
                        (problem.units.get(u_name), problem.targets.get(t_name))
                        && where_unit.iter().all(|expr| expr.matches(u_name, u_spec))
                    {
                        for expr in require_target {
                            if !expr.matches(&t_spec.labels) {
                                violations.push(ConstraintViolation {
                                    kind: "require".to_string(),
                                    detail: format!(
                                        "unit '{u_name}' on target '{t_name}' violates rule require: {expr}"
                                    ),
                                });
                            }
                        }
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
                let bucket_for = |u_name: &str| -> Option<String> {
                    let u_spec = problem.units.get(u_name)?;
                    if !where_unit.iter().all(|expr| expr.matches(u_name, u_spec)) {
                        return None;
                    }
                    match group {
                        Some(g_key) => u_spec.groups.get(g_key).cloned(),
                        None => Some("*".to_string()),
                    }
                };
                let rule_label = group.as_deref().unwrap_or("where_unit");

                if let Some(max_t) = max_per_target {
                    let mut counts: BTreeMap<(&str, String), usize> = BTreeMap::new();
                    for &(u_name, t_name) in &occupancies {
                        if let Some(bucket) = bucket_for(u_name) {
                            *counts.entry((t_name, bucket)).or_insert(0) += 1;
                        }
                    }
                    for ((t_name, bucket), count) in counts {
                        if count > *max_t {
                            violations.push(ConstraintViolation {
                                kind: "spread".to_string(),
                                detail: format!(
                                    "target '{t_name}' has {count} units of {rule_label}={bucket} (max {max_t})"
                                ),
                            });
                        }
                    }
                }
                if let Some(max_s) = max_per_scope
                    && (on_target_label.is_some() || scope.is_some())
                {
                    let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
                    for &(u_name, t_name) in &occupancies {
                        let Some(bucket) = bucket_for(u_name) else {
                            continue;
                        };
                        let loc = problem.targets.get(t_name).and_then(|t| {
                            if let Some(lbl) = on_target_label {
                                t.labels.get(lbl).map(ToString::to_string)
                            } else if let Some(s_key) = scope {
                                t.scopes.get(s_key).cloned()
                            } else {
                                None
                            }
                        });
                        if let Some(loc_val) = loc {
                            *counts.entry((loc_val, bucket)).or_insert(0) += 1;
                        }
                    }
                    let loc_name = on_target_label
                        .as_deref()
                        .or(scope.as_deref())
                        .unwrap_or("scope");
                    for ((loc_val, bucket), count) in counts {
                        if count > *max_s {
                            violations.push(ConstraintViolation {
                                kind: "spread".to_string(),
                                detail: format!(
                                    "{loc_name}={loc_val} has {count} units of {rule_label}={bucket} (max {max_s})"
                                ),
                            });
                        }
                    }
                }
                if let Some(min_s) = min_scopes
                    && *min_s >= 1
                    && (on_target_label.is_some() || scope.is_some())
                {
                    let mut bucket_locs: BTreeMap<String, std::collections::BTreeSet<String>> =
                        BTreeMap::new();
                    for &(u_name, t_name) in &occupancies {
                        let Some(bucket) = bucket_for(u_name) else {
                            continue;
                        };
                        let loc = problem.targets.get(t_name).and_then(|t| {
                            if let Some(lbl) = on_target_label {
                                t.labels.get(lbl).map(ToString::to_string)
                            } else if let Some(s_key) = scope {
                                t.scopes.get(s_key).cloned()
                            } else {
                                None
                            }
                        });
                        let entry = bucket_locs.entry(bucket).or_default();
                        if let Some(loc_val) = loc {
                            entry.insert(loc_val);
                        }
                    }
                    for (bucket, locs) in bucket_locs {
                        if locs.len() < *min_s {
                            violations.push(ConstraintViolation {
                                kind: "spread".to_string(),
                                detail: format!(
                                    "{rule_label}={bucket} spans {} distinct scopes (min {min_s})",
                                    locs.len()
                                ),
                            });
                        }
                    }
                }
            }
            ConstraintSpec::Depend {
                group,
                scope,
                dependencies,
            } => {
                let dep_holders: std::collections::BTreeSet<&str> =
                    dependencies.iter().map(|(a, _)| a.as_str()).collect();
                let mut group_scopes: BTreeMap<&str, std::collections::BTreeSet<&str>> =
                    BTreeMap::new();
                for &(u_name, t_name) in &occupancies {
                    if let (Some(u_spec), Some(t_spec)) =
                        (problem.units.get(u_name), problem.targets.get(t_name))
                        && let Some(g_val) = u_spec.groups.get(group)
                    {
                        if let Some(s_val) = t_spec.scopes.get(scope) {
                            group_scopes
                                .entry(g_val.as_str())
                                .or_default()
                                .insert(s_val.as_str());
                        } else if dep_holders.contains(g_val.as_str()) {
                            violations.push(ConstraintViolation {
                                kind: "depend".to_string(),
                                detail: format!(
                                    "{group}={g_val} on target '{t_name}' is missing required scope '{scope}'"
                                ),
                            });
                        }
                    }
                }
                for (dep_a, dep_b) in dependencies {
                    if let Some(a_scopes) = group_scopes.get(dep_a.as_str()) {
                        let b_scopes = group_scopes.get(dep_b.as_str());
                        for &s_val in a_scopes {
                            if !b_scopes.is_some_and(|bs| bs.contains(s_val)) {
                                violations.push(ConstraintViolation {
                                    kind: "depend".to_string(),
                                    detail: format!(
                                        "{group}={dep_a} in {scope}={s_val} requires {group}={dep_b}"
                                    ),
                                });
                            }
                        }
                    }
                }
            }
            ConstraintSpec::Colocate {
                group,
                where_unit,
                scope,
                on_target_label,
                within_scope,
                within_target_label,
            } => {
                if within_scope.is_some() && within_target_label.is_some() {
                    violations.push(ConstraintViolation {
                        kind: "colocate".to_string(),
                        detail: "colocate cannot specify both `within_scope` and `within_target_label`"
                            .to_string(),
                    });
                    continue;
                }
                let rule_label = group.as_deref().unwrap_or("where_unit");
                let partitioned = within_target_label.is_some() || within_scope.is_some();
                let within_name = within_target_label
                    .as_deref()
                    .or(within_scope.as_deref())
                    .unwrap_or("");
                let mut bucket_locations: BTreeMap<(String, String), BTreeSet<String>> =
                    BTreeMap::new();
                for &(u_name, t_name) in &occupancies {
                    let Some(u_spec) = problem.units.get(u_name) else {
                        continue;
                    };
                    if !where_unit.iter().all(|expr| expr.matches(u_name, u_spec)) {
                        continue;
                    }
                    let Some(bucket) = (match group {
                        Some(g_key) => u_spec.groups.get(g_key).cloned(),
                        None => Some("*".to_string()),
                    }) else {
                        continue;
                    };

                    let within_val = if let Some(w_lbl) = within_target_label {
                        let Some(v) = problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.labels.get(w_lbl))
                            .map(ToString::to_string)
                        else {
                            continue;
                        };
                        v
                    } else if let Some(w_scope) = within_scope {
                        let Some(v) = problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.scopes.get(w_scope))
                            .cloned()
                        else {
                            continue;
                        };
                        v
                    } else {
                        String::new()
                    };

                    let loc = if let Some(lbl) = on_target_label {
                        match problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.labels.get(lbl))
                            .map(ToString::to_string)
                        {
                            Some(v) => v,
                            None => {
                                violations.push(ConstraintViolation {
                                    kind: "colocate".to_string(),
                                    detail: format!(
                                        "unit '{u_name}' on target '{t_name}' is missing required target label '{lbl}'"
                                    ),
                                });
                                continue;
                            }
                        }
                    } else if let Some(s_key) = scope {
                        match problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.scopes.get(s_key))
                            .cloned()
                        {
                            Some(v) => v,
                            None => {
                                violations.push(ConstraintViolation {
                                    kind: "colocate".to_string(),
                                    detail: format!(
                                        "unit '{u_name}' on target '{t_name}' is missing required target scope '{s_key}'"
                                    ),
                                });
                                continue;
                            }
                        }
                    } else {
                        t_name.to_string()
                    };
                    bucket_locations
                        .entry((bucket, within_val))
                        .or_default()
                        .insert(loc);
                }
                for ((bucket, within_val), locs) in bucket_locations {
                    if locs.len() > 1 {
                        let detail = if partitioned {
                            format!(
                                "{rule_label}={bucket} within {within_name}={within_val} spread across {} locations: {:?}",
                                locs.len(),
                                locs
                            )
                        } else {
                            format!(
                                "{rule_label}={bucket} spread across {} locations: {:?}",
                                locs.len(),
                                locs
                            )
                        };
                        violations.push(ConstraintViolation {
                            kind: "colocate".to_string(),
                            detail,
                        });
                    }
                }
            }
            ConstraintSpec::Drain { targets } => {
                let drained_set: BTreeSet<&str> = targets.iter().map(String::as_str).collect();
                for &(u_name, t_name) in &occupancies {
                    if drained_set.contains(t_name) {
                        violations.push(ConstraintViolation {
                            kind: "drain".to_string(),
                            detail: format!(
                                "unit '{u_name}' remains on drained target '{t_name}'"
                            ),
                        });
                    }
                }
            }
            ConstraintSpec::MaxChurn {
                max_total_moves,
                max_moves_per_target,
                max_moved_resource,
            } => {
                let mut total_moves = 0usize;
                let mut outgoing: BTreeMap<&str, usize> = BTreeMap::new();
                let mut incoming: BTreeMap<&str, usize> = BTreeMap::new();
                let mut moved_res = 0.0_f64;
                for (u_name, u_spec) in &problem.units {
                    if let Some(init_t) = u_spec.assigned.as_deref() {
                        if let Some(cur_t) = assignments.get(u_name).map(String::as_str) {
                            if init_t != cur_t {
                                total_moves += 1;
                                *outgoing.entry(init_t).or_insert(0) += 1;
                                *incoming.entry(cur_t).or_insert(0) += 1;
                                if let Some(lim) = max_moved_resource {
                                    let d = u_spec
                                        .target_demand
                                        .get(init_t)
                                        .and_then(|m| m.get(&lim.resource))
                                        .or_else(|| u_spec.demand.get(&lim.resource))
                                        .copied()
                                        .unwrap_or(0.0);
                                    moved_res += d;
                                }
                            }
                        } else if let Some(parts) = split_assignments.get(u_name) {
                            let mut moved_frac = 0.0_f64;
                            let mut moved_any = false;
                            for p in parts {
                                if p.target.as_str() != init_t
                                    && (!p.fraction.is_finite() || p.fraction > 0.0)
                                {
                                    moved_any = true;
                                    moved_frac += p.fraction;
                                    *incoming.entry(p.target.as_str()).or_insert(0) += 1;
                                }
                            }
                            if moved_any {
                                total_moves += 1;
                                *outgoing.entry(init_t).or_insert(0) += 1;
                                if let Some(lim) = max_moved_resource {
                                    let d = u_spec
                                        .target_demand
                                        .get(init_t)
                                        .and_then(|m| m.get(&lim.resource))
                                        .or_else(|| u_spec.demand.get(&lim.resource))
                                        .copied()
                                        .unwrap_or(0.0);
                                    moved_res += d * moved_frac;
                                }
                            }
                        }
                    }
                }
                if let Some(max_total) = max_total_moves
                    && total_moves > *max_total
                {
                    violations.push(ConstraintViolation {
                        kind: "max_churn".to_string(),
                        detail: format!("total moves {total_moves} > max_total_moves {max_total}"),
                    });
                }
                if let Some(max_per_t) = max_moves_per_target {
                    for (t_name, count) in outgoing {
                        if count > *max_per_t {
                            violations.push(ConstraintViolation {
                                kind: "max_churn".to_string(),
                                detail: format!(
                                    "target '{t_name}' outgoing moves {count} > max_moves_per_target {max_per_t}"
                                ),
                            });
                        }
                    }
                    for (t_name, count) in incoming {
                        if count > *max_per_t {
                            violations.push(ConstraintViolation {
                                kind: "max_churn".to_string(),
                                detail: format!(
                                    "target '{t_name}' incoming moves {count} > max_moves_per_target {max_per_t}"
                                ),
                            });
                        }
                    }
                }
                if let Some(lim) = max_moved_resource {
                    if !lim.max_absolute.is_finite() || lim.max_absolute < 0.0 {
                        violations.push(ConstraintViolation {
                            kind: "max_churn".to_string(),
                            detail: format!(
                                "max_moved_resource({}) has invalid limit {}",
                                lim.resource, lim.max_absolute
                            ),
                        });
                    } else if !moved_res.is_finite() || moved_res > lim.max_absolute + EPSILON {
                        violations.push(ConstraintViolation {
                            kind: "max_churn".to_string(),
                            detail: format!(
                                "moved {} {:.2} > max_moved_resource {:.2}",
                                lim.resource, moved_res, lim.max_absolute
                            ),
                        });
                    }
                }
            }
            ConstraintSpec::Quota {
                where_unit,
                where_target,
                resource,
                max_absolute,
                max_share,
                soft,
            } => {
                if let Some(a) = max_absolute
                    && (!a.is_finite() || *a < 0.0)
                {
                    violations.push(ConstraintViolation {
                        kind: "quota".to_string(),
                        detail: format!("quota({resource}) has invalid max_absolute {a}"),
                    });
                }
                if let Some(s) = max_share
                    && (!s.is_finite() || *s < 0.0 || *s > 1.0)
                {
                    violations.push(ConstraintViolation {
                        kind: "quota".to_string(),
                        detail: format!("quota({resource}) has invalid max_share {s}"),
                    });
                }
                if !*soft {
                    hard_quotas.push(HardQuotaRef {
                        where_unit: where_unit.as_slice(),
                        where_target: where_target.as_slice(),
                        resource: resource.as_str(),
                        max_absolute: *max_absolute,
                        max_share: *max_share,
                    });
                }
            }
            ConstraintSpec::MaxDistinctGroups {
                group,
                where_unit,
                scope,
                on_target_label,
                max_distinct,
            } => {
                let mut loc_groups: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
                for &(u_name, t_name) in &occupancies {
                    let Some(u_spec) = problem.units.get(u_name) else {
                        continue;
                    };
                    if !where_unit.iter().all(|expr| expr.matches(u_name, u_spec)) {
                        continue;
                    }
                    let Some(g_val) = u_spec
                        .groups
                        .get(group)
                        .cloned()
                        .or_else(|| u_spec.labels.get(group).map(ToString::to_string))
                    else {
                        continue;
                    };
                    let loc = if let Some(lbl) = on_target_label {
                        problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.labels.get(lbl))
                            .map(ToString::to_string)
                    } else if let Some(s_key) = scope {
                        problem
                            .targets
                            .get(t_name)
                            .and_then(|t| t.scopes.get(s_key))
                            .cloned()
                    } else {
                        Some(t_name.to_string())
                    };
                    if let Some(loc_val) = loc {
                        loc_groups.entry(loc_val).or_default().insert(g_val);
                    }
                }
                let loc_name = on_target_label
                    .as_deref()
                    .or(scope.as_deref())
                    .unwrap_or("target");
                for (loc_val, groups_present) in loc_groups {
                    if groups_present.len() > *max_distinct {
                        violations.push(ConstraintViolation {
                            kind: "max_distinct_groups".to_string(),
                            detail: format!(
                                "{loc_name}={loc_val} has {} distinct '{group}' values (max {max_distinct})",
                                groups_present.len()
                            ),
                        });
                    }
                }
            }
        }
    }

    if !hard_quotas.is_empty() {
        // Invert hard-quota accumulation: register each quota under at most one exact String/Bool
        // `LabelOp::Eq` target predicate (if present) so each placed assignment visits only its
        // matching quotas instead of scanning O(Q * U) BTreeMap lookups.
        let mut str_q_idx: HashMap<(&str, &str), Vec<usize>> = HashMap::new();
        let mut bool_q_idx: HashMap<(&str, bool), Vec<usize>> = HashMap::new();
        let mut unindexed_q: Vec<usize> = Vec::new();
        for (qi, hq) in hard_quotas.iter().enumerate() {
            let mut indexed = false;
            for expr in hq.where_target {
                if expr.op != LabelOp::Eq {
                    continue;
                }
                match expr.value.as_ref() {
                    Some(LabelValue::String(s)) => {
                        str_q_idx
                            .entry((expr.label.as_str(), s.as_str()))
                            .or_default()
                            .push(qi);
                        indexed = true;
                        break;
                    }
                    Some(LabelValue::Bool(b)) => {
                        bool_q_idx
                            .entry((expr.label.as_str(), *b))
                            .or_default()
                            .push(qi);
                        indexed = true;
                        break;
                    }
                    _ => {}
                }
            }
            if !indexed {
                unindexed_q.push(qi);
            }
        }

        let mut quota_used = vec![0.0_f64; hard_quotas.len()];
        let mut apply_entry = |u_name: &str,
                               u_spec: &crate::model::UnitSpec,
                               t_name: &str,
                               t_spec: &crate::model::TargetSpec,
                               frac: f64| {
            let mut check_qi = |qi: usize| {
                let hq = &hard_quotas[qi];
                if hq.where_unit.iter().all(|e| e.matches(u_name, u_spec))
                    && hq.where_target.iter().all(|e| e.matches(&t_spec.labels))
                {
                    let inc = if hq.resource == "units" {
                        frac
                    } else {
                        u_spec
                            .target_demand
                            .get(t_name)
                            .and_then(|m| m.get(hq.resource))
                            .or_else(|| u_spec.demand.get(hq.resource))
                            .copied()
                            .unwrap_or(0.0)
                            * frac
                    };
                    quota_used[qi] += inc;
                }
            };
            for &qi in &unindexed_q {
                check_qi(qi);
            }
            if !str_q_idx.is_empty() || !bool_q_idx.is_empty() {
                for (k, v) in &t_spec.labels {
                    match v {
                        LabelValue::String(s) => {
                            if let Some(list) = str_q_idx.get(&(k.as_str(), s.as_str())) {
                                for &qi in list {
                                    check_qi(qi);
                                }
                            }
                        }
                        LabelValue::Bool(b) => {
                            if let Some(list) = bool_q_idx.get(&(k.as_str(), *b)) {
                                for &qi in list {
                                    check_qi(qi);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        };

        for (u_name, t_name) in assignments {
            if let (Some(u_spec), Some(t_spec)) =
                (problem.units.get(u_name), problem.targets.get(t_name))
            {
                apply_entry(u_name.as_str(), u_spec, t_name.as_str(), t_spec, 1.0);
            }
        }
        for (u_name, parts) in split_assignments {
            if let Some(u_spec) = problem.units.get(u_name) {
                for part in parts {
                    if let Some(t_spec) = problem.targets.get(&part.target) {
                        apply_entry(
                            u_name.as_str(),
                            u_spec,
                            part.target.as_str(),
                            t_spec,
                            part.fraction,
                        );
                    }
                }
            }
        }

        for (qi, hq) in hard_quotas.iter().enumerate() {
            let mut limit = f64::INFINITY;
            if let Some(a) = hq.max_absolute
                && a.is_finite()
                && a >= 0.0
            {
                limit = limit.min(a);
            }
            if let Some(s) = hq.max_share
                && s.is_finite()
                && (0.0..=1.0).contains(&s)
            {
                let pool_total: f64 = problem
                    .targets
                    .iter()
                    .filter(|(t_name, t_spec)| {
                        !drained_targets.contains(t_name.as_str())
                            && hq.where_target.iter().all(|e| e.matches(&t_spec.labels))
                    })
                    .map(|(_, t_spec)| {
                        if hq.resource == "units" {
                            1.0
                        } else {
                            t_spec.capacity.get(hq.resource).copied().unwrap_or(0.0)
                        }
                    })
                    .sum();
                if !pool_total.is_finite() {
                    limit = f64::NAN;
                } else {
                    limit = limit.min(pool_total * s);
                }
            }
            let used = quota_used[qi];
            if !used.is_finite() || limit.is_nan() || used > limit + EPSILON {
                violations.push(ConstraintViolation {
                    kind: "quota".to_string(),
                    detail: format!("quota({}) exceeded: {used:.2} > {limit:.2}", hq.resource),
                });
            }
        }
    }

    violations
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        DampingSpec, GoalSpec, PreferenceSpec, ResourceChurnLimit, SolveMode, SplitSpec,
    };

    #[test]
    fn sub_epsilon_split_rejected_and_counted_by_max_churn() {
        let problem = Problem::builder()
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
            .constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(0),
                max_moves_per_target: None,
                max_moved_resource: Some(ResourceChurnLimit {
                    resource: "mem".to_string(),
                    max_absolute: 100.0,
                }),
            })
            .build();

        let mut splits = BTreeMap::new();
        splits.insert(
            "u0".to_string(),
            vec![
                SplitPart {
                    target: "t0".to_string(),
                    fraction: 1.0 - 5e-10,
                },
                SplitPart {
                    target: "t1".to_string(),
                    fraction: 5e-10,
                },
            ],
        );
        let viols = verify_independent_full(&problem, &BTreeMap::new(), &splits);
        assert!(
            viols.iter().any(|v| v.kind == "split"),
            "sub-EPSILON split part must be rejected: {viols:?}"
        );
        assert!(
            viols
                .iter()
                .any(|v| v.kind == "max_churn" && v.detail.contains("total moves 1")),
            "sub-EPSILON off-home part must count as a move: {viols:?}"
        );
        assert!(
            viols
                .iter()
                .any(|v| v.kind == "max_churn" && v.detail.contains("moved mem 500.00")),
            "5e-10 * 1e12 = 500 must trip max_moved_resource: {viols:?}"
        );
    }

    #[test]
    fn split_single_part_and_quantum_bounds_rejected() {
        let mut p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .done()
            .build();
        p.units.get_mut("u0").unwrap().split = Some(SplitSpec {
            quantum_denominator: Some(4),
            ..Default::default()
        });

        let mut one_part = BTreeMap::new();
        one_part.insert(
            "u0".to_string(),
            vec![SplitPart {
                target: "t0".to_string(),
                fraction: 1.0,
            }],
        );
        let viols = verify_independent_full(&p, &BTreeMap::new(), &one_part);
        assert!(
            viols
                .iter()
                .any(|v| v.kind == "split" && v.detail.contains("at least 2 parts")),
            "1-part split must be rejected: {viols:?}"
        );
        assert!(
            viols
                .iter()
                .any(|v| v.kind == "split" && v.detail.contains("1 <= k < 4")),
            "k == Q (fraction 1.0) must be rejected: {viols:?}"
        );

        // quantum_denominator < 2 must be rejected even on atomic assignment.
        p.units.get_mut("u0").unwrap().split.as_mut().unwrap().quantum_denominator = Some(1);
        let mut atomic = BTreeMap::new();
        atomic.insert("u0".to_string(), "t0".to_string());
        let q_viols = verify_independent(&p, &atomic);
        assert!(
            q_viols
                .iter()
                .any(|v| v.kind == "split" && v.detail.contains("quantum_denominator")),
            "quantum_denominator < 2 must be rejected: {q_viols:?}"
        );
    }

    #[test]
    fn hysteresis_skips_partial_fleet_and_downgrades_optimal_on_rollback() {
        let problem = Problem::builder()
            .mode(SolveMode::Rebalance)
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .target("t1")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .assigned("t0")
            .prefer_target("t1", 0.05)
            .done()
            .unit("u1")
            .demand([("cpu", 1.0)])
            .assigned("t0")
            .done()
            .goal(GoalSpec::affinity().priority(0))
            .damping(DampingSpec {
                move_penalty: 0.0,
                min_improvement: 0.1,
                penalty_priority: Some(0),
            })
            .build();
        let model = CompiledModel::compile(problem).unwrap();

        // 1. Complete optimal solution with delta 0.05 < 0.1 rolls back to initial -> Feasible (not Optimal).
        let mut better = BTreeMap::new();
        better.insert("u0".to_string(), "t1".to_string());
        better.insert("u1".to_string(), "t0".to_string());
        let sol = verify_and_build_solution(
            &model,
            better,
            true,
            Explanation::default(),
            SolveStats {
                engine: "test".to_string(),
                elapsed_micros: 0,
                evaluations: 1,
            },
        );
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert_eq!(sol.assignments["u0"], "t0");
        assert!(sol.explanation.damping_note.is_some());

        // 2. Partial solution (u1 missing) must NOT roll back via hysteresis.
        let mut partial = BTreeMap::new();
        partial.insert("u0".to_string(), "t1".to_string());
        let sol_partial = verify_and_build_solution(
            &model,
            partial,
            false,
            Explanation::default(),
            SolveStats {
                engine: "test".to_string(),
                elapsed_micros: 0,
                evaluations: 1,
            },
        );
        assert_eq!(sol_partial.status, SolveStatus::Partial);
        assert_eq!(sol_partial.unassigned, vec!["u1".to_string()]);
        assert!(sol_partial.explanation.damping_note.is_none());
    }

    #[test]
    fn integrity_and_colocate_validation_matches_compiler() {
        let mut p = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .scope("zone", "z0")
            .label("rack", "r0")
            .done()
            .unit("u0")
            .demand([("cpu", 1.0)])
            .group("svc", "a")
            .done()
            .build();
        let mut asgn = BTreeMap::new();
        asgn.insert("u0".to_string(), "t0".to_string());

        p.targets.get_mut("t0").unwrap().fixed_cost = f64::NAN;
        p.units.get_mut("u0").unwrap().stickiness = -1.0;
        p.units.get_mut("u0").unwrap().assigned = Some("missing_target".to_string());
        p.units.get_mut("u0").unwrap().prefer.push(PreferenceSpec {
            target: Some("t0".to_string()),
            scope: None,
            scope_value: None,
            score: f64::INFINITY,
        });
        p.goals.push(GoalSpec {
            priority: 0,
            weight: -2.0,
            kind: GoalKind::ResourceRatio {
                resource_a: "cpu".to_string(),
                resource_b: "cpu".to_string(),
                target_ratio: f64::NAN,
            },
        });
        p.damping = Some(DampingSpec {
            move_penalty: -0.5,
            min_improvement: f64::NAN,
            penalty_priority: None,
        });
        p.constraints.push(ConstraintSpec::Colocate {
            group: Some("svc".to_string()),
            where_unit: Vec::new(),
            scope: None,
            on_target_label: None,
            within_scope: Some("zone".to_string()),
            within_target_label: Some("rack".to_string()),
        });

        let viols = verify_independent(&p, &asgn);
        assert!(viols.iter().any(|v| v.detail.contains("fixed_cost")));
        assert!(viols.iter().any(|v| v.detail.contains("stickiness")));
        assert!(viols.iter().any(|v| v.detail.contains("unknown assigned target")));
        assert!(viols.iter().any(|v| v.detail.contains("preference score")));
        assert!(viols.iter().any(|v| v.detail.contains("invalid weight")));
        assert!(viols.iter().any(|v| v.detail.contains("target_ratio")));
        assert!(viols.iter().any(|v| v.detail.contains("move_penalty")));
        assert!(viols.iter().any(|v| v.detail.contains("min_improvement")));
        assert!(viols.iter().any(|v| v.kind == "colocate" && v.detail.contains("within_scope")));
    }

    #[test]
    fn omission_reports_and_placement_ceiling_and_roundtrip() {
        use crate::model::LabelExpr;
        use crate::solver::{Budget, GreedyEngine, Solver};

        // 1. Positive test: covers all 3 OmissionReasons (including cap == 0 non-GPU host)
        //    plus sound aggregate placement_ceiling.
        let p = Problem::builder()
            .target("t_cpu")
            .capacity([("cpu", 10.0), ("gpu", 0.0)])
            .label("tier", "standard")
            .done()
            .unit("u_ok")
            .priority(10)
            .demand([("cpu", 8.0), ("gpu", 0.0)])
            .done()
            .unit("u_blocked")
            .priority(5)
            .demand([("cpu", 5.0), ("gpu", 0.0)])
            .done()
            .unit("u_needs_gpu")
            .priority(2)
            .demand([("cpu", 2.0), ("gpu", 1.0)])
            .done()
            .unit("u_no_elig")
            .priority(1)
            .demand([("cpu", 1.0), ("gpu", 0.0)])
            .require(LabelExpr::eq("tier", "fpga"))
            .done()
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            })
            .constraint(ConstraintSpec::Capacity {
                resource: "gpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            })
            .build();

        // YAML roundtrip of the problem itself.
        let yaml = p.to_yaml().expect("problem to_yaml");
        let p_rt = Problem::from_yaml(&yaml).expect("problem from_yaml");
        assert_eq!(p, p_rt);

        let sol = GreedyEngine
            .solve(&p_rt, Budget::default())
            .expect("greedy solve");
        assert!(sol.violations.is_empty(), "viols={:?}", sol.violations);
        assert_eq!(sol.assignments.get("u_ok").map(String::as_str), Some("t_cpu"));
        assert_eq!(sol.omissions.len(), 3);

        let by_unit: BTreeMap<&str, &OmissionReport> = sol
            .omissions
            .iter()
            .map(|o| (o.unit.as_str(), o))
            .collect();

        // BlockedAtSnapshot: u_blocked fits empty t_cpu (5 <= 10), blocked by u_ok (8 + 5 - 10 = 3).
        let rep_blocked = by_unit["u_blocked"];
        assert_eq!(rep_blocked.priority, 5);
        assert_eq!(rep_blocked.reason, OmissionReason::BlockedAtSnapshot);
        assert_eq!(rep_blocked.closest_eligible_target.as_deref(), Some("t_cpu"));
        assert!((rep_blocked.resource_shortfall["cpu"] - 3.0).abs() < 1e-9);
        assert!(!rep_blocked.resource_shortfall.contains_key("gpu"));

        // ExceedsTargetCapacity with cap == 0 non-GPU host: no NaN / div-by-zero!
        let rep_gpu = by_unit["u_needs_gpu"];
        assert_eq!(rep_gpu.priority, 2);
        assert_eq!(rep_gpu.reason, OmissionReason::ExceedsTargetCapacity);
        assert_eq!(rep_gpu.closest_eligible_target.as_deref(), Some("t_cpu"));
        assert!((rep_gpu.resource_shortfall["gpu"] - 1.0).abs() < 1e-9);
        assert!(rep_gpu.resource_shortfall["gpu"].is_finite());
        assert!(!rep_gpu.resource_shortfall.contains_key("cpu"));

        // NoEligibleTarget: u_no_elig requires tier == fpga.
        let rep_no_elig = by_unit["u_no_elig"];
        assert_eq!(rep_no_elig.priority, 1);
        assert_eq!(rep_no_elig.reason, OmissionReason::NoEligibleTarget);
        assert_eq!(rep_no_elig.closest_eligible_target, None);
        assert!(rep_no_elig.resource_shortfall.is_empty());

        // Sound placement_ceiling:
        // Placeable units = {u_ok (8,0), u_blocked (5,0), u_needs_gpu (2,1)} (3 units).
        // CPU aggregate cap = 10 -> prefix sum of [2, 5, 8] fits 2 units (2+5=7 <= 10, 2+5+8=15 > 10).
        // GPU aggregate cap = 0 -> prefix sum of [0, 0, 1] fits 2 units (0+0 <= 0, +1 > 0).
        // Ceiling = min(3, 2, 2) = 2 >= sol.assignments.len() (1).
        let bounds = sol.bounds.as_ref().expect("bounds must be populated");
        assert_eq!(bounds.placement_ceiling, Some(2));
        assert!(sol.assignments.len() <= bounds.placement_ceiling.unwrap());
        assert_eq!(bounds.proof_scope, Some(BoundScope::PlacementCountOnly));
        assert_eq!(bounds.method.as_deref(), Some("aggregate_capacity_ceiling"));

        // JSON and YAML roundtrip of Solution with bounds & omissions.
        let sol_json = serde_json::to_string(&sol).expect("solution to_json");
        let sol_from_json: Solution = serde_json::from_str(&sol_json).expect("solution from_json");
        assert_eq!(sol, sol_from_json);
        let sol_yaml = serde_yaml::to_string(&sol).expect("solution to_yaml");
        let sol_from_yaml: Solution = serde_yaml::from_str(&sol_yaml).expect("solution from_yaml");
        assert_eq!(sol, sol_from_yaml);

        // 2. Negative test: forcing u_blocked onto t_cpu violates cpu capacity.
        let mut illegal = sol.assignments.clone();
        illegal.insert("u_blocked".to_string(), "t_cpu".to_string());
        let bad_viols = verify_independent(&p_rt, &illegal);
        assert!(
            bad_viols.iter().any(|v| v.kind == "capacity"),
            "expected capacity violation, got {:?}",
            bad_viols
        );

        // 3. Zero-overhead & skip_serializing_if check when all units are placed.
        let p_full = Problem::builder()
            .target("t0")
            .capacity([("cpu", 10.0)])
            .done()
            .unit("u0")
            .demand([("cpu", 4.0)])
            .done()
            .build();
        let sol_full = GreedyEngine
            .solve(&p_full, Budget::default())
            .expect("full solve");
        assert!(sol_full.unassigned.is_empty());
        assert!(sol_full.bounds.is_none());
        assert!(sol_full.omissions.is_empty());
        let full_json = serde_json::to_string(&sol_full).expect("full to_json");
        assert!(!full_json.contains("\"bounds\""));
        assert!(!full_json.contains("\"omissions\""));
    }
}
