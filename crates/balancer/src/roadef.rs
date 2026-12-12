use crate::model::{
    ConstraintSpec, DampingSpec, GoalKind, GoalSpec, LabelValue, PreferenceSpec, Problem,
    SolveMode, TargetSpec, UnitExpr, UnitSpec,
};
use crate::verifier::Solution;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Parsed resource definition from a ROADEF/EURO Challenge 2012 instance.
#[derive(Clone, Debug)]
pub struct RoadefResource {
    pub is_transient: bool,
    pub load_cost_weight: i64,
}

/// Parsed machine definition from a ROADEF/EURO Challenge 2012 instance.
#[derive(Clone, Debug)]
pub struct RoadefMachine {
    pub neighborhood: usize,
    pub location: usize,
    pub capacities: Vec<i64>,
    pub safety_capacities: Vec<i64>,
    pub move_costs: Vec<i64>,
}

/// Parsed service definition from a ROADEF/EURO Challenge 2012 instance.
#[derive(Clone, Debug)]
pub struct RoadefService {
    pub spread_min: usize,
    pub dependencies: Vec<usize>,
    pub processes: Vec<usize>,
}

/// Parsed process definition from a ROADEF/EURO Challenge 2012 instance.
#[derive(Clone, Debug)]
pub struct RoadefProcess {
    pub service: usize,
    pub requirements: Vec<i64>,
    pub move_cost: i64,
}

/// Parsed balance cost triple `(r1, r2, target, weight)` from ROADEF 2012.
#[derive(Clone, Debug)]
pub struct RoadefBalanceCost {
    pub r1: usize,
    pub r2: usize,
    pub target: i64,
    pub weight: i64,
}

/// Complete ROADEF/EURO Challenge 2012 Machine Reassignment instance.
#[derive(Clone, Debug)]
pub struct RoadefInstance {
    pub resources: Vec<RoadefResource>,
    pub machines: Vec<RoadefMachine>,
    pub services: Vec<RoadefService>,
    pub processes: Vec<RoadefProcess>,
    pub balance_costs: Vec<RoadefBalanceCost>,
    pub process_move_cost_weight: i64,
    pub service_move_cost_weight: i64,
    pub machine_move_cost_weight: i64,
    pub initial_assignment: Vec<usize>,
}

/// Exact ROADEF 2012 evaluation result matching Google's official `solution_checker.cc`.
#[derive(Clone, Debug, Default)]
pub struct RoadefEval {
    pub capacity_ok: bool,
    pub transient_ok: bool,
    pub conflict_ok: bool,
    pub spread_ok: bool,
    pub dependency_ok: bool,
    pub load_cost: i64,
    pub balance_cost: i64,
    pub process_move_cost: i64,
    pub service_move_cost: i64,
    pub machine_move_cost: i64,
    pub total_cost: i64,
    pub moved_processes: usize,
}

impl RoadefEval {
    pub fn is_valid(&self) -> bool {
        self.capacity_ok
            && self.transient_ok
            && self.conflict_ok
            && self.spread_ok
            && self.dependency_ok
    }
}

impl RoadefInstance {
    /// Parses a ROADEF 2012 `(model_*.txt, assignment_*.txt)` pair from disk.
    pub fn from_files(model_path: &Path, init_path: &Path) -> Result<Self, String> {
        let model_raw = fs::read_to_string(model_path)
            .map_err(|e| format!("failed to read model {}: {e}", model_path.display()))?;
        let init_raw = fs::read_to_string(init_path)
            .map_err(|e| format!("failed to read assignment {}: {e}", init_path.display()))?;
        Self::parse(&model_raw, &init_raw)
    }

    /// Parses ROADEF 2012 model and initial assignment text buffers.
    pub fn parse(model_raw: &str, init_raw: &str) -> Result<Self, String> {
        let mut it = model_raw
            .split_whitespace()
            .map(|tok| tok.parse::<i64>().map_err(|e| format!("invalid int '{tok}': {e}")));
        let next_usize = |it: &mut dyn Iterator<Item = Result<i64, String>>,
                          field: &str,
                          max_inclusive: usize|
         -> Result<usize, String> {
            let v = it
                .next()
                .ok_or_else(|| format!("unexpected EOF reading {field} in ROADEF model"))??;
            if v < 0 {
                return Err(format!("negative value {v} for {field} in ROADEF model"));
            }
            let u = usize::try_from(v)
                .map_err(|_| format!("value {v} overflows usize for {field}"))?;
            if u > max_inclusive {
                return Err(format!(
                    "value {u} exceeds bound {max_inclusive} for {field} in ROADEF model"
                ));
            }
            Ok(u)
        };
        let next_i64 = |it: &mut dyn Iterator<Item = Result<i64, String>>,
                        field: &str|
         -> Result<i64, String> {
            it.next()
                .ok_or_else(|| format!("unexpected EOF reading {field} in ROADEF model"))?
        };

        const MAX_ITEMS: usize = 10_000_000;
        let num_resources = next_usize(&mut it, "num_resources", MAX_ITEMS)?;
        let mut resources = Vec::with_capacity(num_resources);
        for _ in 0..num_resources {
            let is_transient = next_i64(&mut it, "is_transient")? != 0;
            let load_cost_weight = next_i64(&mut it, "load_cost_weight")?;
            resources.push(RoadefResource {
                is_transient,
                load_cost_weight,
            });
        }

        let num_machines = next_usize(&mut it, "num_machines", MAX_ITEMS)?;
        let mut machines = Vec::with_capacity(num_machines);
        for _ in 0..num_machines {
            let neighborhood = next_usize(&mut it, "neighborhood", MAX_ITEMS)?;
            let location = next_usize(&mut it, "location", MAX_ITEMS)?;
            let mut capacities = Vec::with_capacity(num_resources);
            for _ in 0..num_resources {
                capacities.push(next_i64(&mut it, "capacity")?);
            }
            let mut safety_capacities = Vec::with_capacity(num_resources);
            for _ in 0..num_resources {
                safety_capacities.push(next_i64(&mut it, "safety_capacity")?);
            }
            let mut move_costs = Vec::with_capacity(num_machines);
            for _ in 0..num_machines {
                move_costs.push(next_i64(&mut it, "move_cost")?);
            }
            machines.push(RoadefMachine {
                neighborhood,
                location,
                capacities,
                safety_capacities,
                move_costs,
            });
        }

        let num_services = next_usize(&mut it, "num_services", MAX_ITEMS)?;
        let mut services = Vec::with_capacity(num_services);
        for _ in 0..num_services {
            let spread_min = next_usize(&mut it, "spread_min", MAX_ITEMS)?;
            let num_deps = next_usize(&mut it, "num_deps", num_services)?;
            let mut dependencies = Vec::with_capacity(num_deps);
            for _ in 0..num_deps {
                let dep = next_usize(&mut it, "dependency", num_services.saturating_sub(1))?;
                if dep >= num_services {
                    return Err(format!("invalid service dependency {dep} >= {num_services}"));
                }
                dependencies.push(dep);
            }
            services.push(RoadefService {
                spread_min,
                dependencies,
                processes: Vec::new(),
            });
        }

        let num_processes = next_usize(&mut it, "num_processes", MAX_ITEMS)?;
        let mut processes = Vec::with_capacity(num_processes);
        for pid in 0..num_processes {
            let service = next_usize(&mut it, "process.service", num_services.saturating_sub(1))?;
            if service >= num_services {
                return Err(format!("process {pid} references invalid service {service}"));
            }
            let mut requirements = Vec::with_capacity(num_resources);
            for _ in 0..num_resources {
                requirements.push(next_i64(&mut it, "requirement")?);
            }
            let move_cost = next_i64(&mut it, "process.move_cost")?;
            services[service].processes.push(pid);
            processes.push(RoadefProcess {
                service,
                requirements,
                move_cost,
            });
        }

        let num_balance_costs = next_usize(&mut it, "num_balance_costs", MAX_ITEMS)?;
        let mut balance_costs = Vec::with_capacity(num_balance_costs);
        for _ in 0..num_balance_costs {
            let r1 = next_usize(&mut it, "balance.r1", num_resources.saturating_sub(1))?;
            let r2 = next_usize(&mut it, "balance.r2", num_resources.saturating_sub(1))?;
            if r1 >= num_resources || r2 >= num_resources {
                return Err(format!(
                    "balance cost references invalid resource ({r1}, {r2}) >= {num_resources}"
                ));
            }
            let target = next_i64(&mut it, "balance.target")?;
            let weight = next_i64(&mut it, "balance.weight")?;
            balance_costs.push(RoadefBalanceCost {
                r1,
                r2,
                target,
                weight,
            });
        }

        let process_move_cost_weight = next_i64(&mut it, "process_move_cost_weight")?;
        let service_move_cost_weight = next_i64(&mut it, "service_move_cost_weight")?;
        let machine_move_cost_weight = next_i64(&mut it, "machine_move_cost_weight")?;

        let initial_assignment: Vec<usize> = init_raw
            .split_whitespace()
            .map(|tok| {
                tok.parse::<usize>()
                    .map_err(|e| format!("invalid assignment int '{tok}': {e}"))
            })
            .collect::<Result<_, _>>()?;
        if initial_assignment.len() != num_processes {
            return Err(format!(
                "assignment length {} != num_processes {num_processes}",
                initial_assignment.len()
            ));
        }
        for (pid, &m) in initial_assignment.iter().enumerate() {
            if m >= num_machines {
                return Err(format!(
                    "initial_assignment[{pid}] = {m} >= num_machines {num_machines}"
                ));
            }
        }

        Ok(Self {
            resources,
            machines,
            services,
            processes,
            balance_costs,
            process_move_cost_weight,
            service_move_cost_weight,
            machine_move_cost_weight,
            initial_assignment,
        })
    }

    /// Evaluates a candidate assignment using exact `i64` ROADEF 2012 rules.
    pub fn evaluate(&self, assignment: &[usize]) -> RoadefEval {
        let m_count = self.machines.len();
        let r_count = self.resources.len();

        let mut usage = vec![vec![0i64; r_count]; m_count];
        let mut transient_usage = vec![vec![0i64; r_count]; m_count];

        for (p, proc_spec) in self.processes.iter().enumerate() {
            let m0 = self.initial_assignment[p];
            let m1 = assignment[p];
            for r in 0..r_count {
                let d = proc_spec.requirements[r];
                usage[m1][r] += d;
                transient_usage[m1][r] += d;
                if m1 != m0 && self.resources[r].is_transient {
                    transient_usage[m0][r] += d;
                }
            }
        }

        let mut capacity_ok = true;
        let mut transient_ok = true;
        let mut load_cost = 0i64;
        let mut balance_cost = 0i64;

        for (m, mach) in self.machines.iter().enumerate() {
            for r in 0..r_count {
                if usage[m][r] > mach.capacities[r] {
                    capacity_ok = false;
                }
                if transient_usage[m][r] > mach.capacities[r] {
                    transient_ok = false;
                }
                let over = (usage[m][r] - mach.safety_capacities[r]).max(0);
                load_cost += self.resources[r].load_cost_weight * over;
            }
            for bc in &self.balance_costs {
                let rem1 = mach.capacities[bc.r1] - usage[m][bc.r1];
                let rem2 = mach.capacities[bc.r2] - usage[m][bc.r2];
                balance_cost += bc.weight * (bc.target * rem1 - rem2).max(0);
            }
        }

        let mut conflict_ok = true;
        let mut spread_ok = true;
        let mut max_service_moves = 0i64;
        let mut service_neighborhoods: Vec<Vec<bool>> = Vec::with_capacity(self.services.len());
        let max_nbh = self
            .machines
            .iter()
            .map(|m| m.neighborhood)
            .max()
            .unwrap_or(0)
            + 1;
        let max_loc = self
            .machines
            .iter()
            .map(|m| m.location)
            .max()
            .unwrap_or(0)
            + 1;

        for svc in &self.services {
            let mut used_m = vec![false; m_count];
            let mut used_loc = vec![false; max_loc];
            let mut used_nbh = vec![false; max_nbh];
            let mut distinct_locs = 0usize;
            let mut svc_moves = 0i64;

            for &p in &svc.processes {
                let m1 = assignment[p];
                if used_m[m1] {
                    conflict_ok = false;
                }
                used_m[m1] = true;
                let loc = self.machines[m1].location;
                if !used_loc[loc] {
                    used_loc[loc] = true;
                    distinct_locs += 1;
                }
                used_nbh[self.machines[m1].neighborhood] = true;
                if m1 != self.initial_assignment[p] {
                    svc_moves += 1;
                }
            }
            if distinct_locs < svc.spread_min {
                spread_ok = false;
            }
            max_service_moves = max_service_moves.max(svc_moves);
            service_neighborhoods.push(used_nbh);
        }

        let mut dependency_ok = true;
        for svc in &self.services {
            for &dep_s in &svc.dependencies {
                for &p in &svc.processes {
                    let nbh = self.machines[assignment[p]].neighborhood;
                    if !service_neighborhoods[dep_s][nbh] {
                        dependency_ok = false;
                    }
                }
            }
        }

        let mut pmc_sum = 0i64;
        let mut mmc_sum = 0i64;
        let mut moved_processes = 0usize;
        for (p, proc_spec) in self.processes.iter().enumerate() {
            let m0 = self.initial_assignment[p];
            let m1 = assignment[p];
            if m1 != m0 {
                moved_processes += 1;
                pmc_sum += proc_spec.move_cost;
            }
            mmc_sum += self.machines[m0].move_costs[m1];
        }

        let process_move_cost = self.process_move_cost_weight * pmc_sum;
        let service_move_cost = self.service_move_cost_weight * max_service_moves;
        let machine_move_cost = self.machine_move_cost_weight * mmc_sum;
        let total_cost =
            load_cost + balance_cost + process_move_cost + service_move_cost + machine_move_cost;

        RoadefEval {
            capacity_ok,
            transient_ok,
            conflict_ok,
            spread_ok,
            dependency_ok,
            load_cost,
            balance_cost,
            process_move_cost,
            service_move_cost,
            machine_move_cost,
            total_cost,
            moved_processes,
        }
    }

    /// Translates this ROADEF 2012 instance into a generic [`Problem`] using `balancer`'s
    /// existing constraints and goals (without any ROADEF-specific solver hooks).
    ///
    /// Note: ROADEF's `service_move_cost` term (minimax per-service move count:
    /// `service_move_cost_weight * max_s moves(s)`) is not modeled as a `balancer` goal.
    /// Always use [`RoadefInstance::evaluate`] to obtain the true ROADEF 2012 objective
    /// including `service_move_cost`.
    pub fn to_balancer_problem(&self) -> Problem {
        let r_count = self.resources.len();
        let m_count = self.machines.len();

        let mut targets = BTreeMap::new();
        for (m, mach) in self.machines.iter().enumerate() {
            let mut capacity = BTreeMap::new();
            let mut soft_capacity = BTreeMap::new();
            for (r, &cap) in mach.capacities.iter().enumerate() {
                capacity.insert(format!("r{r}"), cap as f64);
                soft_capacity.insert(format!("r{r}"), mach.safety_capacities[r] as f64);
            }
            let mut scopes = BTreeMap::new();
            scopes.insert("location".to_string(), format!("loc{}", mach.location));
            scopes.insert(
                "neighborhood".to_string(),
                format!("nbh{}", mach.neighborhood),
            );
            targets.insert(
                format!("m{m:04}"),
                TargetSpec {
                    capacity,
                    soft_capacity,
                    scopes,
                    ..TargetSpec::default()
                },
            );
        }

        let mut units = BTreeMap::new();
        let mut has_mmc = false;
        for (p, proc_spec) in self.processes.iter().enumerate() {
            let m0 = self.initial_assignment[p];
            let mut demand = BTreeMap::new();
            for (r, &req) in proc_spec.requirements.iter().enumerate() {
                if req > 0 {
                    demand.insert(format!("r{r}"), req as f64);
                }
            }
            let mut labels = BTreeMap::new();
            let svc_spread = self.services[proc_spec.service].spread_min;
            if svc_spread > 1 {
                labels.insert(
                    "spread_min".to_string(),
                    LabelValue::Int(svc_spread as i64),
                );
            }
            let mut groups = BTreeMap::new();
            groups.insert("service".to_string(), format!("s{}", proc_spec.service));

            let mut prefer = Vec::new();
            if self.machine_move_cost_weight > 0 {
                for m1 in 0..m_count {
                    let c = self.machines[m0].move_costs[m1];
                    if c > 0 {
                        has_mmc = true;
                        prefer.push(PreferenceSpec {
                            target: Some(format!("m{m1:04}")),
                            scope: None,
                            scope_value: None,
                            score: -((self.machine_move_cost_weight * c) as f64),
                        });
                    }
                }
            }

            let stickiness = (self.process_move_cost_weight * proc_spec.move_cost) as f64;
            units.insert(
                format!("p{p:05}"),
                UnitSpec {
                    demand,
                    labels,
                    groups,
                    assigned: Some(format!("m{m0:04}")),
                    stickiness,
                    prefer,
                    ..UnitSpec::default()
                },
            );
        }

        let mut constraints = Vec::with_capacity(r_count + 4);
        for (r, res) in self.resources.iter().enumerate() {
            constraints.push(ConstraintSpec::Capacity {
                resource: format!("r{r}"),
                max_utilization: None,
                max_absolute: None,
                scope: None,
                transient: res.is_transient,
            });
        }
        // ROADEF conflict constraint: at most 1 process per service on any single machine.
        constraints.push(ConstraintSpec::Spread {
            group: Some("service".to_string()),
            where_unit: Vec::new(),
            max_per_target: Some(1),
            scope: None,
            on_target_label: None,
            max_per_scope: None,
            min_scopes: None,
        });
        // ROADEF spread constraint: services with spread_min > 1 must span >= spread_min locations.
        let mut distinct_spread_mins: Vec<usize> = self
            .services
            .iter()
            .map(|s| s.spread_min)
            .filter(|&k| k > 1)
            .collect();
        distinct_spread_mins.sort_unstable();
        distinct_spread_mins.dedup();
        for min_k in distinct_spread_mins {
            constraints.push(ConstraintSpec::Spread {
                group: Some("service".to_string()),
                where_unit: vec![UnitExpr::label_eq("spread_min", min_k as i64)],
                max_per_target: None,
                scope: Some("location".to_string()),
                on_target_label: None,
                max_per_scope: None,
                min_scopes: Some(min_k),
            });
        }
        // ROADEF dependency constraint: dependent service must share neighborhood with dependency.
        let mut deps = Vec::new();
        for (s_idx, svc) in self.services.iter().enumerate() {
            for &dep_s in &svc.dependencies {
                deps.push((format!("s{s_idx}"), format!("s{dep_s}")));
            }
        }
        if !deps.is_empty() {
            constraints.push(ConstraintSpec::Depend {
                group: "service".to_string(),
                scope: "neighborhood".to_string(),
                dependencies: deps,
            });
        }

        let mut goals = Vec::new();
        for (r, res) in self.resources.iter().enumerate() {
            if res.load_cost_weight > 0 {
                goals.push(GoalSpec {
                    priority: 0,
                    weight: res.load_cost_weight as f64,
                    kind: GoalKind::SoftCapacity {
                        resource: format!("r{r}"),
                    },
                });
            }
        }
        for bc in &self.balance_costs {
            if bc.weight > 0 {
                goals.push(GoalSpec {
                    priority: 0,
                    weight: bc.weight as f64,
                    kind: GoalKind::ResourceRatio {
                        resource_a: format!("r{}", bc.r1),
                        resource_b: format!("r{}", bc.r2),
                        target_ratio: bc.target as f64,
                    },
                });
            }
        }
        if has_mmc {
            goals.push(GoalSpec {
                priority: 0,
                weight: 1.0,
                kind: GoalKind::Affinity,
            });
        }

        Problem {
            version: 1,
            mode: SolveMode::Rebalance,
            targets,
            units,
            constraints,
            goals,
            damping: Some(DampingSpec {
                move_penalty: 0.0,
                min_improvement: 0.0,
                penalty_priority: Some(0),
            }),
        }
    }

    /// Extracts a ROADEF machine-index vector from a `balancer` [`Solution`], falling back to the
    /// initial machine for any unplaced unit.
    pub fn extract_assignment(&self, solution: &Solution) -> Vec<usize> {
        let mut out = self.initial_assignment.clone();
        for (p, slot) in out.iter_mut().enumerate() {
            let key = format!("p{p:05}");
            if let Some(target_name) = solution.assignments.get(&key)
                && let Some(stripped) = target_name.strip_prefix('m')
                && let Ok(m_idx) = stripped.parse::<usize>()
            {
                *slot = m_idx;
            }
        }
        out
    }

    /// Formats a ROADEF assignment vector as space-separated machine IDs for Google's checker.
    pub fn format_assignment(assignment: &[usize]) -> String {
        assignment
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    }
}
