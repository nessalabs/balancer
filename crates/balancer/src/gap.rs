use crate::model::{
    ConstraintSpec, GoalKind, GoalSpec, PreferenceSpec, Problem, SolveMode, TargetSpec, UnitSpec,
};
use crate::verifier::Solution;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// A single OR-Library Generalized Assignment Problem (GAP) instance.
#[derive(Clone, Debug)]
pub struct GapInstance {
    pub name: String,
    pub num_agents: usize,
    pub num_jobs: usize,
    /// `costs[agent][job]`: profit (if `maximize == true`, `gap1`–`gap12`) or cost (`gapa`–`gapd`).
    pub costs: Vec<Vec<i64>>,
    /// `demands[agent][job]`: resource consumed when job `j` is assigned to agent `i`.
    pub demands: Vec<Vec<i64>>,
    /// `capacities[agent]`: hard resource capacity of agent `i`.
    pub capacities: Vec<i64>,
    pub maximize: bool,
    pub exact_optimum: Option<i64>,
}

/// Official published exact mathematical optima for OR-Library `gap1`–`gap12` (maximization),
/// and published exact optima for Chu–Beasley `gapa`–`gapd` (minimization; Posta et al. 2012 /
/// Pigatti et al. 2005).
pub fn orlib_exact_optima(file_stem: &str) -> Option<&'static [i64]> {
    match file_stem {
        "gap1" => Some(&[336, 327, 339, 341, 326]),
        "gap2" => Some(&[434, 436, 420, 419, 428]),
        "gap3" => Some(&[580, 564, 573, 570, 564]),
        "gap4" => Some(&[656, 644, 673, 647, 664]),
        "gap5" => Some(&[563, 558, 564, 568, 559]),
        "gap6" => Some(&[761, 759, 758, 752, 747]),
        "gap7" => Some(&[942, 949, 968, 945, 951]),
        "gap8" => Some(&[1133, 1134, 1141, 1117, 1127]),
        "gap9" => Some(&[709, 717, 712, 723, 706]),
        "gap10" => Some(&[958, 963, 960, 947, 947]),
        "gap11" => Some(&[1139, 1178, 1195, 1171, 1171]),
        "gap12" => Some(&[1451, 1449, 1433, 1447, 1446]),
        "gapa" => Some(&[1698, 3235, 1360, 2623, 1158, 2339]),
        "gapb" => Some(&[1843, 3552, 1407, 2827, 1166, 2339]),
        "gapc" => Some(&[1931, 3456, 1402, 2806, 1243, 2391]),
        "gapd" => Some(&[6353, 12742, 6347, 12430, 6185, 12230]),
        _ => None,
    }
}

/// Parses an OR-Library GAP file (which contains `P` problem sets) into `Vec<GapInstance>`.
pub fn parse_orlib_file(path: &Path, maximize: bool) -> Result<Vec<GapInstance>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read GAP file {}: {e}", path.display()))?;
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("gap");
    let optima = orlib_exact_optima(stem);

    let mut it = raw
        .split_whitespace()
        .map(|tok| tok.parse::<i64>().map_err(|e| format!("invalid int '{tok}': {e}")));
    let next_usize = |it: &mut dyn Iterator<Item = Result<i64, String>>,
                      field: &str|
     -> Result<usize, String> {
        let v = it
            .next()
            .ok_or_else(|| format!("unexpected EOF reading {field} in {}", path.display()))??;
        if v < 0 {
            return Err(format!("negative value {v} for {field} in {}", path.display()));
        }
        let u = usize::try_from(v).map_err(|_| format!("value {v} overflows usize for {field}"))?;
        if u > 1_000_000 {
            return Err(format!("value {u} exceeds bound for {field} in {}", path.display()));
        }
        Ok(u)
    };
    let next_i64 = |it: &mut dyn Iterator<Item = Result<i64, String>>| -> Result<i64, String> {
        it.next()
            .ok_or_else(|| format!("unexpected EOF in {}", path.display()))?
    };

    let num_sets = next_usize(&mut it, "num_sets")?;
    let mut out = Vec::with_capacity(num_sets);
    for p_idx in 0..num_sets {
        let m = next_usize(&mut it, "num_agents")?;
        let n = next_usize(&mut it, "num_jobs")?;
        let mut costs = vec![vec![0i64; n]; m];
        for row in &mut costs {
            for cell in row.iter_mut() {
                *cell = next_i64(&mut it)?;
            }
        }
        let mut demands = vec![vec![0i64; n]; m];
        for row in &mut demands {
            for cell in row.iter_mut() {
                *cell = next_i64(&mut it)?;
            }
        }
        let mut capacities = Vec::with_capacity(m);
        for _ in 0..m {
            capacities.push(next_i64(&mut it)?);
        }
        let exact_optimum = optima.and_then(|arr| arr.get(p_idx).copied());
        out.push(GapInstance {
            name: format!("{stem}-{}", p_idx + 1),
            num_agents: m,
            num_jobs: n,
            costs,
            demands,
            capacities,
            maximize,
            exact_optimum,
        });
    }
    Ok(out)
}

impl GapInstance {
    /// Translates this GAP instance into a pure generic [`Problem`].
    pub fn to_balancer_problem(&self) -> Problem {
        let mut targets = BTreeMap::new();
        for (i, &cap) in self.capacities.iter().enumerate() {
            let mut capacity = BTreeMap::new();
            capacity.insert("cap".to_string(), cap as f64);
            targets.insert(
                format!("a{i:02}"),
                TargetSpec {
                    capacity,
                    ..TargetSpec::default()
                },
            );
        }

        let mut units = BTreeMap::new();
        for j in 0..self.num_jobs {
            let mut target_demand = BTreeMap::new();
            let mut prefer = Vec::with_capacity(self.num_agents);
            for i in 0..self.num_agents {
                let mut r_map = BTreeMap::new();
                r_map.insert("cap".to_string(), self.demands[i][j] as f64);
                target_demand.insert(format!("a{i:02}"), r_map);

                let score = if self.maximize {
                    self.costs[i][j] as f64
                } else {
                    -(self.costs[i][j] as f64)
                };
                prefer.push(PreferenceSpec {
                    target: Some(format!("a{i:02}")),
                    scope: None,
                    scope_value: None,
                    score,
                });
            }
            units.insert(
                format!("j{j:03}"),
                UnitSpec {
                    target_demand,
                    prefer,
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
                resource: "cap".to_string(),
                max_utilization: None,
                max_absolute: None,
                scope: None,
                transient: false,
            }],
            goals: vec![GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            }],
            damping: None,
        }
    }

    /// Independently checks feasibility (all jobs assigned & every agent within capacity)
    /// and returns `(feasible, placed_jobs, total_objective)`.
    pub fn evaluate_solution(&self, sol: &Solution) -> (bool, usize, i64) {
        let mut used = vec![0i64; self.num_agents];
        let mut obj = 0i64;
        let mut placed = 0usize;
        for j in 0..self.num_jobs {
            let key = format!("j{j:03}");
            if let Some(t_name) = sol.assignments.get(&key)
                && let Some(stripped) = t_name.strip_prefix('a')
                && let Ok(i) = stripped.parse::<usize>()
                && i < self.num_agents
            {
                used[i] += self.demands[i][j];
                obj += self.costs[i][j];
                placed += 1;
            }
        }
        let cap_ok = used
            .iter()
            .zip(self.capacities.iter())
            .all(|(&u, &c)| u <= c);
        (cap_ok && placed == self.num_jobs, placed, obj)
    }
}
