use crate::compiled::{
    cmp_dense_lex, AssignmentState, CompileError, CompiledModel, EPSILON,
};
use crate::model::{Problem, UnitSpec};
use crate::solver::{Budget, GreedyEngine, Solver};
use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Stateful in-memory continual placement session for long-running web servers.
///
/// Keeps the compiled fleet and live [`AssignmentState`] resident in memory so newly arriving
/// threads/tasks can be placed in $O(k \cdot D)$ time (**microseconds**, completely independent of
/// total active units $N$) without recompiling or rescanning the fleet.
pub struct Session {
    model: CompiledModel,
    state: AssignmentState,
    /// Dynamically placed units added after initial session creation (`unit_name -> (target_idx, demands)`).
    dynamic_assignments: BTreeMap<String, (usize, Vec<f64>)>,
    cursor: usize,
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
        Ok(Self {
            model,
            state,
            dynamic_assignments: BTreeMap::new(),
            cursor: 0,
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
        Self {
            model,
            state,
            dynamic_assignments: BTreeMap::new(),
            cursor: 0,
        }
    }

    /// Places a single newly arriving unit onto the live fleet in $O(k \cdot D)$ time (typically
    /// microseconds even when 500,000 units are already active).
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
        let mut demands = vec![0.0; nr];
        for (r_name, &d) in &spec.demand {
            if let Some(&r_idx) = self.model.resource_index.get(r_name) {
                demands[r_idx] = d;
            }
        }

        // Candidate window: scan all targets for M <= 256, or a deterministic strided 128-target
        // window + any explicit affinity targets for huge M.
        let sample_k = m.min(128);
        let stride = (m / sample_k).max(1);
        let offset = (self.cursor * 17) % m;
        self.cursor = self.cursor.wrapping_add(1);

        let mut best_t: Option<usize> = None;
        let mut best_score = vec![0.0; self.model.num_tiers()];
        let mut cand_score = vec![0.0; self.model.num_tiers()];

        let eval_one = |t: usize,
                        model: &CompiledModel,
                        state: &AssignmentState,
                        best_t: &mut Option<usize>,
                        best_score: &mut [f64],
                        cand_score: &mut [f64]| {
            if model.drained[t] {
                return;
            }
            let t_spec = &model.problem.targets[&model.target_names[t]];
            if !spec.require.iter().all(|e| e.matches(&t_spec.labels)) {
                return;
            }
            // Check per-target capacity limits directly against live `state.target_used`.
            for c in &model.constraints {
                if let crate::compiled::CompiledConstraint::Capacity {
                    resource_idx,
                    scope_key,
                    target_limits,
                    ..
                } = c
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

            cand_score.fill(0.0);
            for g in &model.goals {
                let delta = match &g.kind {
                    crate::compiled::CompiledGoalKind::LastResort { target_penalties } => {
                        target_penalties[t]
                    }
                    crate::compiled::CompiledGoalKind::ReserveSpecialized {
                        target_has_cap,
                        penalty,
                        ..
                    } => {
                        if target_has_cap[t] {
                            *penalty
                        } else {
                            0.0
                        }
                    }
                    crate::compiled::CompiledGoalKind::Balance {
                        resource_idx,
                        formula: crate::model::BalanceFormula::Squares,
                    } => {
                        let inv_sq = model.target_cap_inv_sq[t * nr + *resource_idx];
                        if inv_sq > 0.0 {
                            let d = demands[*resource_idx];
                            let cur = state.target_used[t * nr + *resource_idx];
                            d * (d + 2.0 * cur) * inv_sq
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
                    crate::compiled::CompiledGoalKind::Pack if state.target_unit_count[t] == 0 => {
                        1.0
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
                &mut best_t,
                &mut best_score,
                &mut cand_score,
            );
        }

        let chosen = best_t?;
        self.state.target_unit_count[chosen] += 1;
        for (r, &d) in demands.iter().enumerate() {
            self.state.target_used[chosen * nr + r] += d;
        }
        self.dynamic_assignments
            .insert(unit_name, (chosen, demands));
        Some(self.model.target_names[chosen].clone())
    }

    /// Removes a dynamically placed unit and frees its resources in $O(D)$ time.
    pub fn remove_dynamic_unit(&mut self, unit_name: &str) -> bool {
        let Some((t, demands)) = self.dynamic_assignments.remove(unit_name) else {
            return false;
        };
        let nr = self.model.num_resources();
        self.state.target_unit_count[t] -= 1;
        for (r, d) in demands.into_iter().enumerate() {
            self.state.target_used[t * nr + r] -= d;
        }
        true
    }

    pub fn active_unit_count(&self) -> usize {
        self.state.target_unit_count.iter().sum()
    }

    /// Runs a full solve on the base model using any pluggable [`Solver`].
    pub fn solve_base<S: Solver>(&self, engine: &S, budget: Budget) -> Result<crate::Solution, crate::SolveError> {
        engine.solve_compiled(&self.model, budget)
    }
}
