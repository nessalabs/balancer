use crate::model::{
    ConstraintSpec, GoalKind, GoalSpec, Problem, SolveMode, TargetSpec, UnitSpec,
};
use crate::verifier::Solution;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

/// A single OR-Library Falkenauer Bin Packing (BPP) instance (`u120`–`u1000`, `t60`–`t501`).
#[derive(Clone, Debug)]
pub struct BinPackInstance {
    pub name: String,
    pub capacity: f64,
    pub items: Vec<f64>,
    /// Published exact optimal (or best-known) bin count from the OR-Library header.
    pub best_known_bins: usize,
}

/// Computes a fast First-Fit-Decreasing (FFD) upper bound on the number of bins needed,
/// using only `items` and `capacity` (never leaking `best_known_bins` into the solver problem).
pub fn ffd_upper_bound(items: &[f64], capacity: f64) -> usize {
    let mut sorted = items.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let mut bins: Vec<f64> = Vec::new();
    for item in sorted {
        let mut placed = false;
        for used in &mut bins {
            if *used + item <= capacity + 1e-9 {
                *used += item;
                placed = true;
                break;
            }
        }
        if !placed {
            bins.push(item);
        }
    }
    bins.len().max(1)
}

/// Parses an OR-Library Falkenauer Bin Packing file (`binpack1.txt` .. `binpack8.txt`).
pub fn parse_orlib_binpack_file(path: &Path) -> Result<Vec<BinPackInstance>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read binpack file {}: {e}", path.display()))?;
    let mut it = raw.split_whitespace();
    let next_str = |it: &mut dyn Iterator<Item = &str>, field: &str| -> Result<String, String> {
        it.next()
            .map(str::to_string)
            .ok_or_else(|| format!("unexpected EOF reading {field} in {}", path.display()))
    };
    let next_usize = |it: &mut dyn Iterator<Item = &str>, field: &str| -> Result<usize, String> {
        let tok = next_str(it, field)?;
        let v = tok
            .parse::<usize>()
            .map_err(|e| format!("invalid usize '{tok}' for {field}: {e}"))?;
        if v > 1_000_000 {
            return Err(format!("value {v} exceeds bound for {field}"));
        }
        Ok(v)
    };
    let next_f64 = |it: &mut dyn Iterator<Item = &str>, field: &str| -> Result<f64, String> {
        let tok = next_str(it, field)?;
        let v = tok
            .parse::<f64>()
            .map_err(|e| format!("invalid f64 '{tok}' for {field}: {e}"))?;
        if !v.is_finite() || v < 0.0 {
            return Err(format!("invalid non-negative float {v} for {field}"));
        }
        Ok(v)
    };

    let num_instances = next_usize(&mut it, "num_instances")?;
    let mut out = Vec::with_capacity(num_instances);
    for _ in 0..num_instances {
        let name = next_str(&mut it, "instance_name")?;
        let capacity = next_f64(&mut it, "capacity")?;
        let num_items = next_usize(&mut it, "num_items")?;
        let best_known_bins = next_usize(&mut it, "best_known_bins")?;
        let mut items = Vec::with_capacity(num_items);
        for _ in 0..num_items {
            items.push(next_f64(&mut it, "item_size")?);
        }
        out.push(BinPackInstance {
            name,
            capacity,
            items,
            best_known_bins,
        });
    }
    Ok(out)
}

impl BinPackInstance {
    /// Translates this 1D Bin Packing instance into a pure generic [`Problem`] using
    /// `GoalKind::Pack` (minimize active bins) and a hard capacity constraint.
    pub fn to_balancer_problem(&self) -> Problem {
        let num_bins = ffd_upper_bound(&self.items, self.capacity);
        let mut targets = BTreeMap::new();
        for b in 0..num_bins {
            let mut capacity = BTreeMap::new();
            capacity.insert("size".to_string(), self.capacity);
            targets.insert(
                format!("b{b:04}"),
                TargetSpec {
                    capacity,
                    ..TargetSpec::default()
                },
            );
        }

        let mut units = BTreeMap::new();
        for (i, &sz) in self.items.iter().enumerate() {
            let mut demand = BTreeMap::new();
            demand.insert("size".to_string(), sz);
            units.insert(
                format!("i{i:04}"),
                UnitSpec {
                    demand,
                    ..UnitSpec::default()
                },
            );
        }

        Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "size".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Pack,
                },
                GoalSpec {
                    priority: 1,
                    weight: 1.0,
                    kind: GoalKind::Balance {
                        resource: "size".to_string(),
                        formula: crate::model::BalanceFormula::Concentrate,
                    },
                },
            ],
            damping: None,
        }
    }

    /// Independently verifies feasibility and returns `(feasible, bins_used)`.
    pub fn evaluate_solution(&self, sol: &Solution) -> (bool, usize) {
        if !sol.violations.is_empty() || !sol.unassigned.is_empty() {
            return (false, 0);
        }
        let mut used_by_bin: BTreeMap<&str, f64> = BTreeMap::new();
        let mut active_bins: BTreeSet<&str> = BTreeSet::new();
        for (i, &sz) in self.items.iter().enumerate() {
            let u_name = format!("i{i:04}");
            let Some(bin) = sol.assignments.get(&u_name) else {
                return (false, 0);
            };
            active_bins.insert(bin.as_str());
            *used_by_bin.entry(bin.as_str()).or_insert(0.0) += sz;
        }
        for used in used_by_bin.values() {
            if *used > self.capacity + 1e-6 {
                return (false, active_bins.len());
            }
        }
        (true, active_bins.len())
    }
}
