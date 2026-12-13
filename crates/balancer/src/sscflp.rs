use crate::model::{
    ConstraintSpec, GoalKind, GoalSpec, PreferenceSpec, Problem, SolveMode, TargetSpec, UnitSpec,
};
use crate::verifier::Solution;
use std::collections::BTreeMap;
use std::path::Path;

/// A Single-Source Capacitated Facility Location Problem (SSCFLP) instance
/// (Holmberg–Rönnqvist–Yuan 1999, Yang et al. 2012 TB3, Gadegaard–Klose–Nielsen 2018 TB4).
#[derive(Clone, Debug)]
pub struct SscflpInstance {
    pub name: String,
    pub num_facilities: usize,
    pub num_customers: usize,
    /// Capacity `s[i]` for facility `i`.
    pub capacities: Vec<f64>,
    /// Fixed opening cost `f[i]` for facility `i`.
    pub fixed_costs: Vec<f64>,
    /// Demand `d[j]` for customer `j`.
    pub demands: Vec<f64>,
    /// Assignment cost `costs[i][j]` for serving customer `j` from facility `i`.
    pub costs: Vec<Vec<f64>>,
}

const MAX_SSCFLP_COST_CELLS: usize = 50_000_000;

/// Parses an SSCFLP instance in Holmberg / Yang (TB3) / Gadegaard (TB4) format:
/// `n m`, then `n` pairs `(s_i, f_i)`, then `m` demands `d_j`, then `n x m` costs `c_ij`.
pub fn parse_sscflp_file(path: &Path) -> Result<SscflpInstance, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("sscflp")
        .to_string();
    parse_sscflp_str_with_source(name, &raw, &path.display().to_string())
}

/// Parses an SSCFLP instance from an in-memory text buffer.
pub fn parse_sscflp_str(name: impl Into<String>, raw: &str) -> Result<SscflpInstance, String> {
    let name = name.into();
    let src = name.clone();
    parse_sscflp_str_with_source(name, raw, &src)
}

fn parse_sscflp_str_with_source(
    name: String,
    raw: &str,
    source: &str,
) -> Result<SscflpInstance, String> {
    let max_possible_tokens = raw.len().div_ceil(2);
    let mut toks = raw.split_whitespace();
    let mut next_f64 = |label: &str| -> Result<f64, String> {
        let tok = toks
            .next()
            .ok_or_else(|| format!("unexpected EOF reading {label} in {source}"))?;
        let val = tok
            .parse::<f64>()
            .map_err(|e| format!("invalid float '{tok}' for {label} in {source}: {e}"))?;
        if !val.is_finite() {
            return Err(format!("non-finite float '{tok}' for {label} in {source}"));
        }
        Ok(val)
    };
    let parse_dim = |raw_val: f64, label: &str| -> Result<usize, String> {
        if raw_val < 0.0 || raw_val.fract() != 0.0 || raw_val > 1_000_000.0 {
            return Err(format!("invalid dimension {raw_val} for {label} in {source}"));
        }
        Ok(raw_val as usize)
    };
    let num_facilities = parse_dim(next_f64("num_facilities")?, "num_facilities")?;
    let num_customers = parse_dim(next_f64("num_customers")?, "num_customers")?;
    let cost_cells = num_facilities.saturating_mul(num_customers);
    if cost_cells > MAX_SSCFLP_COST_CELLS {
        return Err(format!(
            "SSCFLP matrix size {num_facilities}x{num_customers} exceeds bound {MAX_SSCFLP_COST_CELLS} in {source}"
        ));
    }
    let needed_total_tokens = 2usize
        .saturating_add(num_facilities.saturating_mul(2))
        .saturating_add(num_customers)
        .saturating_add(cost_cells);
    if needed_total_tokens > max_possible_tokens {
        return Err(format!(
            "truncated SSCFLP input in {source}: need {needed_total_tokens} numeric tokens, input can hold at most {max_possible_tokens}"
        ));
    }

    let mut capacities = Vec::with_capacity(num_facilities);
    let mut fixed_costs = Vec::with_capacity(num_facilities);
    for i in 0..num_facilities {
        let cap = next_f64(&format!("capacity[{i}]"))?;
        if cap < 0.0 {
            return Err(format!("negative capacity {cap} at facility {i} in {source}"));
        }
        capacities.push(cap);
        fixed_costs.push(next_f64(&format!("fixed_cost[{i}]"))?);
    }

    let mut demands = Vec::with_capacity(num_customers);
    for j in 0..num_customers {
        let dem = next_f64(&format!("demand[{j}]"))?;
        if dem < 0.0 {
            return Err(format!("negative demand {dem} at customer {j} in {source}"));
        }
        demands.push(dem);
    }

    let mut costs = vec![vec![0.0; num_customers]; num_facilities];
    for (i, row) in costs.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = next_f64(&format!("cost[{i}][{j}]"))?;
        }
    }

    Ok(SscflpInstance {
        name,
        num_facilities,
        num_customers,
        capacities,
        fixed_costs,
        demands,
        costs,
    })
}

impl SscflpInstance {
    /// Translates this SSCFLP instance into a pure generic [`Problem`] using
    /// `TargetSpec::fixed_cost`, `GoalKind::FixedCost`, `GoalKind::Affinity`,
    /// and a hard `ConstraintSpec::Capacity` constraint.
    pub fn to_problem(&self) -> Problem {
        let mut targets = BTreeMap::new();
        for i in 0..self.num_facilities {
            let mut capacity = BTreeMap::new();
            capacity.insert("demand".to_string(), self.capacities[i]);
            targets.insert(
                format!("f{i:03}"),
                TargetSpec {
                    capacity,
                    fixed_cost: self.fixed_costs[i],
                    ..Default::default()
                },
            );
        }

        let mut units = BTreeMap::new();
        for j in 0..self.num_customers {
            let mut demand = BTreeMap::new();
            demand.insert("demand".to_string(), self.demands[j]);
            let mut prefer = Vec::with_capacity(self.num_facilities);
            for (i, cost_row) in self.costs.iter().enumerate() {
                prefer.push(PreferenceSpec {
                    target: Some(format!("f{i:03}")),
                    scope: None,
                    scope_value: None,
                    score: -cost_row[j],
                });
            }
            units.insert(
                format!("c{j:04}"),
                UnitSpec {
                    demand,
                    prefer,
                    ..Default::default()
                },
            );
        }

        Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints: vec![ConstraintSpec::Capacity {
                resource: "demand".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::FixedCost,
                },
                GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::Affinity,
                },
            ],
            damping: None,
        }
    }

    /// Independent strict verifier: checks every customer is assigned to a valid canonical facility,
    /// rejects unknown assignment keys / split assignments / non-finite values, verifies every
    /// facility respects its capacity, and recomputes the exact SSCFLP total cost
    /// `sum_{i open} f_i + sum_j c_{a(j), j}` directly from raw instance arrays.
    pub fn verify_and_cost(&self, sol: &Solution) -> Result<(f64, usize), String> {
        if !sol.violations.is_empty() || !sol.unassigned.is_empty() {
            return Err(format!(
                "infeasible solution: {} violations, {} unassigned",
                sol.violations.len(),
                sol.unassigned.len()
            ));
        }
        if !sol.split_assignments.is_empty() {
            return Err(format!(
                "SSCFLP requires single-source assignments, found {} split assignments",
                sol.split_assignments.len()
            ));
        }
        if self.capacities.len() != self.num_facilities
            || self.fixed_costs.len() != self.num_facilities
            || self.demands.len() != self.num_customers
            || self.costs.len() != self.num_facilities
            || self.costs.iter().any(|row| row.len() != self.num_customers)
        {
            return Err("malformed SSCFLP instance dimensions".to_string());
        }
        if sol.assignments.len() != self.num_customers {
            return Err(format!(
                "assignment count {} does not match num_customers {}",
                sol.assignments.len(),
                self.num_customers
            ));
        }

        let mut used = vec![0.0_f64; self.num_facilities];
        let mut open = vec![false; self.num_facilities];
        let mut assign_cost = 0.0_f64;

        for j in 0..self.num_customers {
            let u_name = format!("c{j:04}");
            let t_name = sol
                .assignments
                .get(&u_name)
                .ok_or_else(|| format!("missing assignment for customer {u_name}"))?;
            let stripped = t_name
                .strip_prefix('f')
                .ok_or_else(|| format!("invalid facility name '{t_name}'"))?;
            if stripped.is_empty() || !stripped.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!("invalid facility name '{t_name}'"));
            }
            let i: usize = stripped
                .parse()
                .map_err(|_| format!("invalid facility name '{t_name}'"))?;
            if i >= self.num_facilities {
                return Err(format!("facility index {i} out of bounds"));
            }
            let canonical = format!("f{i:03}");
            if t_name != &canonical {
                return Err(format!(
                    "non-canonical facility name '{t_name}', expected '{canonical}'"
                ));
            }
            let dem = self.demands[j];
            if !dem.is_finite() || dem < 0.0 {
                return Err(format!("invalid demand {dem} for customer {u_name}"));
            }
            let cost = self.costs[i][j];
            if !cost.is_finite() {
                return Err(format!(
                    "non-finite assignment cost {cost} for ({t_name}, {u_name})"
                ));
            }
            used[i] += dem;
            open[i] = true;
            assign_cost += cost;
        }

        let mut fixed_sum = 0.0_f64;
        let mut open_count = 0usize;
        for i in 0..self.num_facilities {
            let cap = self.capacities[i];
            if !cap.is_finite() || cap < 0.0 {
                return Err(format!("invalid capacity {cap} for facility f{i:03}"));
            }
            if !used[i].is_finite() || used[i] > cap + 1e-6 {
                return Err(format!(
                    "facility f{i:03} capacity exceeded: used {} > cap {}",
                    used[i], cap
                ));
            }
            if open[i] {
                let fc = self.fixed_costs[i];
                if !fc.is_finite() {
                    return Err(format!("non-finite fixed_cost {fc} for facility f{i:03}"));
                }
                fixed_sum += fc;
                open_count += 1;
            }
        }
        let total = fixed_sum + assign_cost;
        if !total.is_finite() {
            return Err(format!("non-finite total SSCFLP cost: {total}"));
        }
        Ok((total, open_count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verifier::{Explanation, SolveStats, SolveStatus};

    fn make_sol(assignments: BTreeMap<String, String>) -> Solution {
        Solution {
            status: SolveStatus::Feasible,
            assignments,
            split_assignments: BTreeMap::new(),
            unassigned: Vec::new(),
            moves: Vec::new(),
            objective: Default::default(),
            violations: Vec::new(),
            explanation: Explanation::default(),
            bounds: None,
            omissions: Vec::new(),
            stats: SolveStats {
                engine: "test".to_string(),
                elapsed_micros: 0,
                evaluations: 0,
            },
        }
    }

    #[test]
    fn parser_bounds_matrix_size_and_token_count_before_allocating() {
        // 10_000 x 10_000 = 100_000_000 > 50_000_000 bound.
        assert!(parse_sscflp_str("huge", "10000 10000").is_err());
        // Within 50_000_000 bound, but truncated input must fail before allocating 400 MB.
        assert!(parse_sscflp_str("trunc", "5000 5000").is_err());

        // Minimal valid 1x1 instance succeeds.
        let inst = parse_sscflp_str("ok", "1 1\n10 5\n3\n2").unwrap();
        assert_eq!(inst.num_facilities, 1);
        assert_eq!(inst.num_customers, 1);
    }

    #[test]
    fn verify_and_cost_rejects_nan_overflow_unknown_keys_and_non_canonical_names() {
        let base = SscflpInstance {
            name: "test".to_string(),
            num_facilities: 1,
            num_customers: 1,
            capacities: vec![10.0],
            fixed_costs: vec![5.0],
            demands: vec![3.0],
            costs: vec![vec![2.0]],
        };

        // Valid canonical name passes.
        let ok_sol = make_sol(BTreeMap::from([("c0000".to_string(), "f000".to_string())]));
        assert_eq!(base.verify_and_cost(&ok_sol).unwrap(), (7.0, 1));

        // Non-canonical facility names rejected.
        for bad in ["f+0", "f0000", "f0", "f-0"] {
            let sol = make_sol(BTreeMap::from([("c0000".to_string(), bad.to_string())]));
            assert!(
                base.verify_and_cost(&sol).is_err(),
                "non-canonical facility '{bad}' must be rejected"
            );
        }

        // Extra unknown assignment key rejected.
        let extra_sol = make_sol(BTreeMap::from([
            ("c0000".to_string(), "f000".to_string()),
            ("bogus".to_string(), "f000".to_string()),
        ]));
        assert!(base.verify_and_cost(&extra_sol).is_err());

        // NaN capacity / demand rejected.
        let mut nan_cap = base.clone();
        nan_cap.capacities[0] = f64::NAN;
        assert!(nan_cap.verify_and_cost(&ok_sol).is_err());

        let mut nan_dem = base.clone();
        nan_dem.demands[0] = f64::NAN;
        assert!(nan_dem.verify_and_cost(&ok_sol).is_err());

        // Overflowing total cost (Inf) rejected.
        let mut inf_total = base;
        inf_total.fixed_costs[0] = f64::MAX;
        inf_total.costs[0][0] = f64::MAX;
        assert!(inf_total.verify_and_cost(&ok_sol).is_err());
    }
}
