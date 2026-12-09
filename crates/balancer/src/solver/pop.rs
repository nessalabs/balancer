use crate::compiled::CompiledModel;
use crate::model::{ConstraintSpec, Problem};
use crate::solver::local_search::LocalSearchEngine;
use crate::solver::{Budget, SolveError, Solver};
use crate::verifier::{verify_and_build_solution, Explanation, Solution, SolveStats};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Multi-core Partitioned Optimization Problems (POP) engine (Narayanan et al., SOSP '21).
///
/// Partitions large problems ($N$ units × $M$ targets) into $k$ capability-stratified shards,
/// solves all shards in parallel using `rayon`, merges the assignments, and independently verifies
/// the global solution against the full original [`Problem`].
///
/// Falls back directly to [`LocalSearchEngine`] on small problems (`targets < shards * 4`).
#[derive(Clone, Debug)]
pub struct PopEngine {
    pub shards: usize,
}

impl Default for PopEngine {
    fn default() -> Self {
        Self { shards: 8 }
    }
}

impl PopEngine {
    pub fn with_shards(shards: usize) -> Self {
        Self {
            shards: shards.max(1),
        }
    }
}

impl Solver for PopEngine {
    fn name(&self) -> &'static str {
        "pop"
    }

    fn solve_compiled(&self, model: &CompiledModel, budget: Budget) -> Result<Solution, SolveError> {
        let start = Instant::now();
        let k = self.shards;
        if k <= 1 || model.num_targets() < k * 4 || model.num_units() < k * 4 {
            return LocalSearchEngine.solve_compiled(model, budget);
        }

        let problem = &model.problem;

        // 1. Stratify targets by capability signature (labels + tier) and round-robin across k shards
        // so every shard receives a proportional share of macos/windows/linux/gpu/last_resort hosts.
        let mut target_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (t_idx, t_name) in model.target_names.iter().enumerate() {
            let t_spec = &problem.targets[t_name];
            let sig = format!("{:?}|{:?}", t_spec.tier, t_spec.labels);
            target_groups.entry(sig).or_default().push(t_idx);
        }

        let mut shard_targets: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut target_to_shard = vec![0usize; model.num_targets()];
        let mut rr = 0usize;
        for group in target_groups.values() {
            for &t_idx in group {
                let s = rr % k;
                shard_targets[s].push(t_idx);
                target_to_shard[t_idx] = s;
                rr += 1;
            }
        }

        // 2. Partition units across shards:
        // - Already-assigned units stay in the shard owning their assigned target.
        // - Unassigned units are stratified by (priority, elig_group) and round-robined.
        let mut shard_units: Vec<Vec<usize>> = vec![Vec::new(); k];
        let mut unassigned_groups: BTreeMap<(i32, usize), Vec<usize>> = BTreeMap::new();
        for u_idx in 0..model.num_units() {
            if let Some(t_idx) = model.initial_assignment[u_idx] {
                shard_units[target_to_shard[t_idx]].push(u_idx);
            } else {
                unassigned_groups
                    .entry((model.unit_priority[u_idx], model.unit_elig_group[u_idx]))
                    .or_default()
                    .push(u_idx);
            }
        }
        let mut urr = 0usize;
        for group in unassigned_groups.values() {
            for &u_idx in group {
                shard_units[urr % k].push(u_idx);
                urr += 1;
            }
        }

        type ShardOutput = (BTreeMap<String, String>, u64);
        // 3. Build and solve each shard in parallel via rayon.
        let shard_results: Result<Vec<ShardOutput>, SolveError> = (0..k)
            .into_par_iter()
            .map(|s| {
                let mut sub_targets = BTreeMap::new();
                let mut sub_target_names: HashMap<&str, ()> =
                    HashMap::with_capacity(shard_targets[s].len());
                for &t_idx in &shard_targets[s] {
                    let name = &model.target_names[t_idx];
                    sub_targets.insert(name.clone(), problem.targets[name].clone());
                    sub_target_names.insert(name.as_str(), ());
                }

                let mut sub_units = BTreeMap::new();
                for &u_idx in &shard_units[s] {
                    let name = &model.unit_names[u_idx];
                    sub_units.insert(name.clone(), problem.units[name].clone());
                }

                // Adapt global constraints cleanly to the shard.
                let mut sub_constraints = Vec::with_capacity(problem.constraints.len());
                for c in &problem.constraints {
                    match c {
                        ConstraintSpec::Drain { targets } => {
                            let local: Vec<String> = targets
                                .iter()
                                .filter(|t| sub_target_names.contains_key(t.as_str()))
                                .cloned()
                                .collect();
                            if !local.is_empty() {
                                sub_constraints.push(ConstraintSpec::Drain { targets: local });
                            }
                        }
                        ConstraintSpec::MaxChurn {
                            max_total_moves,
                            max_moves_per_target,
                        } => {
                            sub_constraints.push(ConstraintSpec::MaxChurn {
                                max_total_moves: max_total_moves.map(|m| (m / k).max(1)),
                                max_moves_per_target: *max_moves_per_target,
                            });
                        }
                        ConstraintSpec::Quota {
                            where_unit,
                            where_target,
                            resource,
                            max_absolute,
                            max_share,
                        } => {
                            sub_constraints.push(ConstraintSpec::Quota {
                                where_unit: where_unit.clone(),
                                where_target: where_target.clone(),
                                resource: resource.clone(),
                                max_absolute: max_absolute.map(|a| a / (k as f64)),
                                max_share: *max_share,
                            });
                        }
                        other => sub_constraints.push(other.clone()),
                    }
                }

                let sub_problem = Problem {
                    version: problem.version,
                    mode: problem.mode,
                    targets: sub_targets,
                    units: sub_units,
                    constraints: sub_constraints,
                    goals: problem.goals.clone(),
                    damping: problem.damping.clone(),
                };

                let mut sub_budget = budget.clone();
                sub_budget.collect_explanations = Some(false);
                sub_budget.seed = budget.seed.wrapping_add(s as u64);

                let sol = LocalSearchEngine.solve(&sub_problem, sub_budget)?;
                Ok((sol.assignments, sol.stats.evaluations))
            })
            .collect();

        let shard_results = shard_results?;
        let mut merged = BTreeMap::new();
        let mut total_evals: u64 = 0;
        for (part, evals) in shard_results {
            total_evals += evals;
            merged.extend(part);
        }

        let stats = SolveStats {
            engine: self.name().to_string(),
            elapsed_micros: start.elapsed().as_micros(),
            evaluations: total_evals,
        };

        Ok(verify_and_build_solution(
            model,
            merged,
            false,
            Explanation::default(),
            stats,
        ))
    }
}
