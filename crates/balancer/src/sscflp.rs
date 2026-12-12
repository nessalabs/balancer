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

const MAX_ITEMS: usize = 1_000_000;
const MAX_MATRIX_CELLS: usize = 100_000_000;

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
    parse_sscflp_str(&raw, name, &path.display().to_string())
}

fn parse_sscflp_str(raw: &str, name: String, source: &str) -> Result<SscflpInstance, String> {
    let mut toks = raw.split_whitespace();
    let next_usize =
        |toks: &mut std::str::SplitWhitespace<'_>, label: &str| -> Result<usize, String> {
            let tok = toks
                .next()
                .ok_or_else(|| format!("unexpected EOF reading {label} in {source}"))?;
            let val = if let Ok(u) = tok.parse::<usize>() {
                u
            } else {
                let f = tok
                    .parse::<f64>()
                    .map_err(|e| format!("invalid count '{tok}' for {label} in {source}: {e}"))?;
                if !f.is_finite() || f < 0.0 || f.fract() != 0.0 || f > MAX_ITEMS as f64 {
                    return Err(format!(
                        "invalid count '{tok}' for {label} in {source}: expected integer in 0..={MAX_ITEMS}"
                    ));
                }
                f as usize
            };
            if val > MAX_ITEMS {
                return Err(format!(
                    "count {val} for {label} exceeds upper bound {MAX_ITEMS} in {source}"
                ));
            }
            Ok(val)
        };
    let next_nonneg_f64 =
        |toks: &mut std::str::SplitWhitespace<'_>, label: &str| -> Result<f64, String> {
            let tok = toks
                .next()
                .ok_or_else(|| format!("unexpected EOF reading {label} in {source}"))?;
            let v = tok
                .parse::<f64>()
                .map_err(|e| format!("invalid float '{tok}' for {label} in {source}: {e}"))?;
            if !v.is_finite() || v < 0.0 {
                return Err(format!(
                    "invalid non-negative finite float {v} for {label} in {source}"
                ));
            }
            Ok(v)
        };

    let num_facilities = next_usize(&mut toks, "num_facilities")?;
    let num_customers = next_usize(&mut toks, "num_customers")?;
    if num_facilities
        .checked_mul(num_customers)
        .is_none_or(|cells| cells > MAX_MATRIX_CELLS)
    {
        return Err(format!(
            "cost matrix size {num_facilities}x{num_customers} exceeds upper bound {MAX_MATRIX_CELLS} in {source}"
        ));
    }

    let mut capacities = Vec::with_capacity(num_facilities);
    let mut fixed_costs = Vec::with_capacity(num_facilities);
    for i in 0..num_facilities {
        capacities.push(next_nonneg_f64(&mut toks, &format!("capacity[{i}]"))?);
        fixed_costs.push(next_nonneg_f64(&mut toks, &format!("fixed_cost[{i}]"))?);
    }

    let mut demands = Vec::with_capacity(num_customers);
    for j in 0..num_customers {
        demands.push(next_nonneg_f64(&mut toks, &format!("demand[{j}]"))?);
    }

    let mut costs = vec![vec![0.0; num_customers]; num_facilities];
    for (i, row) in costs.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = next_nonneg_f64(&mut toks, &format!("cost[{i}][{j}]"))?;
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

    /// Independent strict verifier: checks every customer is assigned to a valid facility,
    /// every facility respects its capacity, and recomputes the exact SSCFLP total cost
    /// `sum_{i open} f_i + sum_j c_{a(j), j}` directly from raw instance arrays.
    pub fn verify_and_cost(&self, sol: &Solution) -> Result<(f64, usize), String> {
        if !sol.violations.is_empty() || !sol.unassigned.is_empty() {
            return Err(format!(
                "infeasible solution: {} violations, {} unassigned",
                sol.violations.len(),
                sol.unassigned.len()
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
            let i: usize = t_name
                .strip_prefix('f')
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| format!("invalid facility name '{t_name}'"))?;
            if i >= self.num_facilities {
                return Err(format!("facility index {i} out of bounds"));
            }
            used[i] += self.demands[j];
            open[i] = true;
            assign_cost += self.costs[i][j];
        }

        let mut fixed_sum = 0.0_f64;
        let mut open_count = 0usize;
        for i in 0..self.num_facilities {
            if used[i] > self.capacities[i] + 1e-6 {
                return Err(format!(
                    "facility f{i:03} capacity exceeded: used {} > cap {}",
                    used[i], self.capacities[i]
                ));
            }
            if open[i] {
                fixed_sum += self.fixed_costs[i];
                open_count += 1;
            }
        }
        Ok((fixed_sum + assign_cost, open_count))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_sscflp_and_rejects_invalid_values() {
        let valid = "2 2\n10 50\n12 60\n4 5\n1 2\n3 4\n";
        let inst = parse_sscflp_str(valid, "tiny".to_string(), "test").unwrap();
        assert_eq!(inst.num_facilities, 2);
        assert_eq!(inst.num_customers, 2);
        assert_eq!(inst.capacities, vec![10.0, 12.0]);
        assert_eq!(inst.fixed_costs, vec![50.0, 60.0]);
        assert_eq!(inst.demands, vec![4.0, 5.0]);
        assert_eq!(inst.costs, vec![vec![1.0, 2.0], vec![3.0, 4.0]]);

        // Negative, fractional, NaN, Inf, and oversized dimensions must fail cleanly.
        assert!(parse_sscflp_str("-1 2\n", "bad".to_string(), "test").is_err());
        assert!(parse_sscflp_str("1.5 2\n", "bad".to_string(), "test").is_err());
        assert!(parse_sscflp_str("NaN 2\n", "bad".to_string(), "test").is_err());
        assert!(parse_sscflp_str("1000001 2\n", "bad".to_string(), "test").is_err());
        assert!(parse_sscflp_str("20000 20000\n", "bad".to_string(), "test").is_err());
        // Negative capacity / fixed cost / demand / cost must fail.
        assert!(
            parse_sscflp_str("1 1\n-10 5\n4\n1\n", "bad".to_string(), "test").is_err()
        );
        assert!(
            parse_sscflp_str("1 1\n10 -5\n4\n1\n", "bad".to_string(), "test").is_err()
        );
        assert!(
            parse_sscflp_str("1 1\n10 5\nNaN\n1\n", "bad".to_string(), "test").is_err()
        );
        assert!(
            parse_sscflp_str("1 1\n10 5\n4\ninf\n", "bad".to_string(), "test").is_err()
        );
    }
}
