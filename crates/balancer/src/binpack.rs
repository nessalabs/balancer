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

const MAX_BINPACK_ITEMS: usize = 1_000_000;

/// Parses a Bin Packing file in either:
/// - **OR-Library Falkenauer multi-instance format** (`binpack1.txt` .. `binpack8.txt`):
///   `P`, followed by `P` blocks of `name capacity N best_known_bins w_1..w_N`, OR
/// - **BPPLIB single-instance format** (Scholl, Hard28, Schwerin, Wäscher, etc.):
///   `N`, `capacity`, followed by `N` item weights `w_1..w_N` (`best_known_bins = 0`).
pub fn parse_binpack_file(path: &Path) -> Result<Vec<BinPackInstance>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read binpack file {}: {e}", path.display()))?;
    let default_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("bpplib");
    parse_binpack_str(&raw, default_name, &path.display().to_string())
}

/// Parses an OR-Library Falkenauer (`binpack1.txt` .. `binpack8.txt`) or single-instance BPPLIB
/// Bin Packing file. Alias for [`parse_binpack_file`] kept for backward compatibility.
pub fn parse_orlib_binpack_file(path: &Path) -> Result<Vec<BinPackInstance>, String> {
    parse_binpack_file(path)
}

fn parse_binpack_str(
    raw: &str,
    default_name: &str,
    source: &str,
) -> Result<Vec<BinPackInstance>, String> {
    let toks: Vec<&str> = raw.split_whitespace().collect();
    if toks.is_empty() {
        return Err(format!("unexpected EOF reading binpack file {source}"));
    }

    // Disjoint format detection:
    // - BPPLIB single-instance format has exact token count `2 + N` (for `N >= 1`), with
    //   `toks[0] = N`, `toks[1] = C > 0`, and `N` item weights.
    // - OR-Library multi-instance format has `P` instances each with >= 4 header tokens, so
    //   total tokens >= 1 + 4*P > 2 + P for all P >= 1.
    if toks.len() >= 3
        && let Ok(n) = toks[0].parse::<usize>()
        && (1..=MAX_BINPACK_ITEMS).contains(&n)
        && toks.len() == 2 + n
        && let Ok(capacity) = toks[1].parse::<f64>()
        && capacity.is_finite()
        && capacity > 0.0
    {
        let mut items = Vec::with_capacity(n);
        for (idx, &tok) in toks[2..].iter().enumerate() {
            let w = tok
                .parse::<f64>()
                .map_err(|e| format!("invalid f64 '{tok}' for item_size[{idx}] in {source}: {e}"))?;
            if !w.is_finite() || w < 0.0 {
                return Err(format!(
                    "invalid non-negative float {w} for item_size[{idx}] in {source}"
                ));
            }
            items.push(w);
        }
        return Ok(vec![BinPackInstance {
            name: default_name.to_string(),
            capacity,
            items,
            best_known_bins: 0,
        }]);
    }

    let mut it = toks.into_iter();
    let next_str = |it: &mut dyn Iterator<Item = &str>, field: &str| -> Result<String, String> {
        it.next()
            .map(str::to_string)
            .ok_or_else(|| format!("unexpected EOF reading {field} in {source}"))
    };
    let next_usize = |it: &mut dyn Iterator<Item = &str>, field: &str| -> Result<usize, String> {
        let tok = next_str(it, field)?;
        let v = tok
            .parse::<usize>()
            .map_err(|e| format!("invalid usize '{tok}' for {field}: {e}"))?;
        if v > MAX_BINPACK_ITEMS {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_orlib_multi_instance_and_bpplib_single_instance() {
        let orlib = "\
2
u120_00
150 3 2
70
80
60
u120_01
100 2 1
40
60
";
        let insts = parse_binpack_str(orlib, "binpack1", "binpack1.txt").unwrap();
        assert_eq!(insts.len(), 2);
        assert_eq!(insts[0].name, "u120_00");
        assert_eq!(insts[0].capacity, 150.0);
        assert_eq!(insts[0].best_known_bins, 2);
        assert_eq!(insts[0].items, vec![70.0, 80.0, 60.0]);
        assert_eq!(insts[1].name, "u120_01");
        assert_eq!(insts[1].best_known_bins, 1);

        let bpplib = "4\n100\n60\n40\n55\n45\n";
        let single = parse_binpack_str(bpplib, "hard28_01", "hard28_01.txt").unwrap();
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].name, "hard28_01");
        assert_eq!(single[0].capacity, 100.0);
        assert_eq!(single[0].best_known_bins, 0);
        assert_eq!(single[0].items, vec![60.0, 40.0, 55.0, 45.0]);
    }
}
