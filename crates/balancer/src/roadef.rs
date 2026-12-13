use crate::model::{
    ConstraintSpec, DampingSpec, GoalKind, GoalSpec, LabelValue, PreferenceSpec, Problem,
    SolveMode, TargetSpec, UnitExpr, UnitSpec,
};
use crate::verifier::Solution;
use std::collections::{BTreeMap, HashMap};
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
        let max_tokens = model_raw.len().div_ceil(2);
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
        let next_nonneg_i64 = |it: &mut dyn Iterator<Item = Result<i64, String>>,
                               field: &str|
         -> Result<i64, String> {
            let v = it
                .next()
                .ok_or_else(|| format!("unexpected EOF reading {field} in ROADEF model"))??;
            if v < 0 {
                return Err(format!("negative value {v} for {field} in ROADEF model"));
            }
            Ok(v)
        };

        const MAX_ITEMS: usize = 10_000_000;
        let num_resources = next_usize(&mut it, "num_resources", MAX_ITEMS)?;
        if num_resources.saturating_mul(2) > max_tokens {
            return Err(format!(
                "truncated ROADEF model: num_resources {num_resources} exceeds input size"
            ));
        }
        let mut resources = Vec::with_capacity(num_resources);
        for _ in 0..num_resources {
            let raw_tr = next_nonneg_i64(&mut it, "is_transient")?;
            if raw_tr > 1 {
                return Err(format!(
                    "invalid is_transient flag {raw_tr} (expected 0 or 1) in ROADEF model"
                ));
            }
            let is_transient = raw_tr != 0;
            let load_cost_weight = next_nonneg_i64(&mut it, "load_cost_weight")?;
            resources.push(RoadefResource {
                is_transient,
                load_cost_weight,
            });
        }

        let num_machines = next_usize(&mut it, "num_machines", MAX_ITEMS)?;
        let per_machine_tokens = 2usize
            .saturating_add(num_resources.saturating_mul(2))
            .saturating_add(num_machines);
        if num_machines.saturating_mul(per_machine_tokens) > max_tokens {
            return Err(format!(
                "truncated ROADEF model: num_machines {num_machines} exceeds input size"
            ));
        }
        let mut machines = Vec::with_capacity(num_machines);
        for _ in 0..num_machines {
            let neighborhood = next_usize(&mut it, "neighborhood", MAX_ITEMS)?;
            let location = next_usize(&mut it, "location", MAX_ITEMS)?;
            let mut capacities = Vec::with_capacity(num_resources);
            for _ in 0..num_resources {
                capacities.push(next_nonneg_i64(&mut it, "capacity")?);
            }
            let mut safety_capacities = Vec::with_capacity(num_resources);
            for _ in 0..num_resources {
                safety_capacities.push(next_nonneg_i64(&mut it, "safety_capacity")?);
            }
            let mut move_costs = Vec::with_capacity(num_machines);
            for _ in 0..num_machines {
                move_costs.push(next_nonneg_i64(&mut it, "move_cost")?);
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
        if num_services.saturating_mul(2) > max_tokens {
            return Err(format!(
                "truncated ROADEF model: num_services {num_services} exceeds input size"
            ));
        }
        let mut services = Vec::with_capacity(num_services);
        for _ in 0..num_services {
            let spread_min = next_usize(&mut it, "spread_min", MAX_ITEMS)?;
            let num_deps = next_usize(&mut it, "num_deps", num_services)?;
            if num_deps > max_tokens {
                return Err(format!(
                    "truncated ROADEF model: num_deps {num_deps} exceeds input size"
                ));
            }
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
        let per_proc_tokens = 2usize.saturating_add(num_resources);
        if num_processes.saturating_mul(per_proc_tokens) > max_tokens {
            return Err(format!(
                "truncated ROADEF model: num_processes {num_processes} exceeds input size"
            ));
        }
        let mut processes = Vec::with_capacity(num_processes);
        for pid in 0..num_processes {
            let service = next_usize(&mut it, "process.service", num_services.saturating_sub(1))?;
            if service >= num_services {
                return Err(format!("process {pid} references invalid service {service}"));
            }
            let mut requirements = Vec::with_capacity(num_resources);
            for _ in 0..num_resources {
                requirements.push(next_nonneg_i64(&mut it, "requirement")?);
            }
            let move_cost = next_nonneg_i64(&mut it, "process.move_cost")?;
            services[service].processes.push(pid);
            processes.push(RoadefProcess {
                service,
                requirements,
                move_cost,
            });
        }

        let num_balance_costs = next_usize(&mut it, "num_balance_costs", MAX_ITEMS)?;
        if num_balance_costs.saturating_mul(4) > max_tokens {
            return Err(format!(
                "truncated ROADEF model: num_balance_costs {num_balance_costs} exceeds input size"
            ));
        }
        let mut balance_costs = Vec::with_capacity(num_balance_costs);
        for _ in 0..num_balance_costs {
            let r1 = next_usize(&mut it, "balance.r1", num_resources.saturating_sub(1))?;
            let r2 = next_usize(&mut it, "balance.r2", num_resources.saturating_sub(1))?;
            if r1 >= num_resources || r2 >= num_resources {
                return Err(format!(
                    "balance cost references invalid resource ({r1}, {r2}) >= {num_resources}"
                ));
            }
            let target = next_nonneg_i64(&mut it, "balance.target")?;
            let weight = next_nonneg_i64(&mut it, "balance.weight")?;
            balance_costs.push(RoadefBalanceCost {
                r1,
                r2,
                target,
                weight,
            });
        }

        let process_move_cost_weight = next_nonneg_i64(&mut it, "process_move_cost_weight")?;
        let service_move_cost_weight = next_nonneg_i64(&mut it, "service_move_cost_weight")?;
        let machine_move_cost_weight = next_nonneg_i64(&mut it, "machine_move_cost_weight")?;

        if num_processes > init_raw.len().div_ceil(2) {
            return Err(format!(
                "truncated ROADEF assignment: need {num_processes} machine IDs"
            ));
        }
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

    /// Evaluates a candidate assignment using exact `i128` saturating ROADEF 2012 rules.
    /// Returns an invalid [`RoadefEval`] (all `*_ok == false`) instead of panicking on malformed
    /// or out-of-bounds assignments.
    pub fn evaluate(&self, assignment: &[usize]) -> RoadefEval {
        let m_count = self.machines.len();
        let r_count = self.resources.len();
        let p_count = self.processes.len();
        let s_count = self.services.len();

        if assignment.len() != p_count
            || self.initial_assignment.len() != p_count
            || assignment.iter().any(|&m| m >= m_count)
            || self.initial_assignment.iter().any(|&m| m >= m_count)
            || self.machines.iter().any(|mach| {
                mach.capacities.len() != r_count
                    || mach.safety_capacities.len() != r_count
                    || mach.move_costs.len() != m_count
            })
            || self
                .processes
                .iter()
                .any(|p| p.requirements.len() != r_count || p.service >= s_count)
            || self
                .balance_costs
                .iter()
                .any(|bc| bc.r1 >= r_count || bc.r2 >= r_count)
            || self.services.iter().any(|svc| {
                svc.processes.iter().any(|&p| p >= p_count)
                    || svc.dependencies.iter().any(|&d| d >= s_count)
            })
        {
            return RoadefEval::default();
        }

        let mut usage = vec![vec![0i128; r_count]; m_count];
        let mut transient_usage = vec![vec![0i128; r_count]; m_count];

        for (p, proc_spec) in self.processes.iter().enumerate() {
            let m0 = self.initial_assignment[p];
            let m1 = assignment[p];
            for r in 0..r_count {
                let d = i128::from(proc_spec.requirements[r]);
                usage[m1][r] = usage[m1][r].saturating_add(d);
                transient_usage[m1][r] = transient_usage[m1][r].saturating_add(d);
                if m1 != m0 && self.resources[r].is_transient {
                    transient_usage[m0][r] = transient_usage[m0][r].saturating_add(d);
                }
            }
        }

        let mut capacity_ok = true;
        let mut transient_ok = true;
        let mut load_cost_128 = 0i128;
        let mut balance_cost_128 = 0i128;

        for (m, mach) in self.machines.iter().enumerate() {
            for r in 0..r_count {
                let cap = i128::from(mach.capacities[r]);
                if usage[m][r] > cap {
                    capacity_ok = false;
                }
                if transient_usage[m][r] > cap {
                    transient_ok = false;
                }
                let over = usage[m][r]
                    .saturating_sub(i128::from(mach.safety_capacities[r]))
                    .max(0);
                load_cost_128 = load_cost_128
                    .saturating_add(i128::from(self.resources[r].load_cost_weight).saturating_mul(over));
            }
            for bc in &self.balance_costs {
                let rem1 = i128::from(mach.capacities[bc.r1]).saturating_sub(usage[m][bc.r1]);
                let rem2 = i128::from(mach.capacities[bc.r2]).saturating_sub(usage[m][bc.r2]);
                let term = i128::from(bc.target)
                    .saturating_mul(rem1)
                    .saturating_sub(rem2)
                    .max(0);
                balance_cost_128 =
                    balance_cost_128.saturating_add(i128::from(bc.weight).saturating_mul(term));
            }
        }

        // Compress neighborhood and location IDs densely so sparse IDs up to MAX_ITEMS never
        // allocate O(S * max_id) memory.
        let mut nbh_map: HashMap<usize, usize> = HashMap::with_capacity(m_count);
        let mut mach_nbh: Vec<usize> = Vec::with_capacity(m_count);
        let mut loc_map: HashMap<usize, usize> = HashMap::with_capacity(m_count);
        let mut mach_loc: Vec<usize> = Vec::with_capacity(m_count);
        for mach in &self.machines {
            let next_n = nbh_map.len();
            let nid = *nbh_map.entry(mach.neighborhood).or_insert(next_n);
            mach_nbh.push(nid);
            let next_l = loc_map.len();
            let lid = *loc_map.entry(mach.location).or_insert(next_l);
            mach_loc.push(lid);
        }
        let num_nbh = nbh_map.len();
        let num_loc = loc_map.len();

        let mut conflict_ok = true;
        let mut spread_ok = true;
        let mut max_service_moves = 0i128;
        let mut service_neighborhoods: Vec<Vec<bool>> = Vec::with_capacity(s_count);
        let mut used_m = vec![false; m_count];
        let mut used_loc = vec![false; num_loc];

        for svc in &self.services {
            used_m.fill(false);
            used_loc.fill(false);
            let mut used_nbh = vec![false; num_nbh];
            let mut distinct_locs = 0usize;
            let mut svc_moves = 0i128;

            for &p in &svc.processes {
                let m1 = assignment[p];
                if used_m[m1] {
                    conflict_ok = false;
                }
                used_m[m1] = true;
                let loc = mach_loc[m1];
                if !used_loc[loc] {
                    used_loc[loc] = true;
                    distinct_locs += 1;
                }
                used_nbh[mach_nbh[m1]] = true;
                if m1 != self.initial_assignment[p] {
                    svc_moves += 1;
                }
            }
            if !svc.processes.is_empty() && distinct_locs < svc.spread_min {
                spread_ok = false;
            }
            max_service_moves = max_service_moves.max(svc_moves);
            service_neighborhoods.push(used_nbh);
        }

        let mut dependency_ok = true;
        for svc in &self.services {
            for &dep_s in &svc.dependencies {
                for &p in &svc.processes {
                    let nbh = mach_nbh[assignment[p]];
                    if !service_neighborhoods[dep_s][nbh] {
                        dependency_ok = false;
                    }
                }
            }
        }

        let mut pmc_sum = 0i128;
        let mut mmc_sum = 0i128;
        let mut moved_processes = 0usize;
        for (p, proc_spec) in self.processes.iter().enumerate() {
            let m0 = self.initial_assignment[p];
            let m1 = assignment[p];
            if m1 != m0 {
                moved_processes += 1;
                pmc_sum = pmc_sum.saturating_add(i128::from(proc_spec.move_cost));
            }
            mmc_sum = mmc_sum.saturating_add(i128::from(self.machines[m0].move_costs[m1]));
        }

        let process_move_cost_128 =
            i128::from(self.process_move_cost_weight).saturating_mul(pmc_sum);
        let service_move_cost_128 =
            i128::from(self.service_move_cost_weight).saturating_mul(max_service_moves);
        let machine_move_cost_128 =
            i128::from(self.machine_move_cost_weight).saturating_mul(mmc_sum);
        let total_cost_128 = load_cost_128
            .saturating_add(balance_cost_128)
            .saturating_add(process_move_cost_128)
            .saturating_add(service_move_cost_128)
            .saturating_add(machine_move_cost_128);

        let clamp_i64 = |v: i128| -> i64 { v.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64 };

        RoadefEval {
            capacity_ok,
            transient_ok,
            conflict_ok,
            spread_ok,
            dependency_ok,
            load_cost: clamp_i64(load_cost_128),
            balance_cost: clamp_i64(balance_cost_128),
            process_move_cost: clamp_i64(process_move_cost_128),
            service_move_cost: clamp_i64(service_move_cost_128),
            machine_move_cost: clamp_i64(machine_move_cost_128),
            total_cost: clamp_i64(total_cost_128),
            moved_processes,
        }
    }

    /// Translates this ROADEF 2012 instance into a generic [`Problem`] using `balancer`'s
    /// existing constraints and goals (without any ROADEF-specific solver hooks).
    ///
    /// Note: ROADEF's `service_move_cost` (`service_move_cost_weight * max_service_moves`) is a
    /// non-separable per-service minimax term not represented in `Problem`'s generic goal set;
    /// [`RoadefInstance::evaluate`] still computes and includes it in the verified total cost.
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
            if self.machine_move_cost_weight > 0 && m0 < m_count {
                for m1 in 0..m_count {
                    let c = self.machines[m0].move_costs[m1];
                    if c > 0 {
                        has_mmc = true;
                        let mmc =
                            i128::from(self.machine_move_cost_weight).saturating_mul(i128::from(c));
                        prefer.push(PreferenceSpec {
                            target: Some(format!("m{m1:04}")),
                            scope: None,
                            scope_value: None,
                            score: -(mmc as f64),
                        });
                    }
                }
            }

            let stickiness = i128::from(self.process_move_cost_weight)
                .saturating_mul(i128::from(proc_spec.move_cost))
                .max(0) as f64;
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
    /// initial machine for any unplaced or out-of-bounds unit.
    pub fn extract_assignment(&self, solution: &Solution) -> Vec<usize> {
        let mut out = self.initial_assignment.clone();
        let m_count = self.machines.len();
        for (p, slot) in out.iter_mut().enumerate() {
            let key = format!("p{p:05}");
            if let Some(target_name) = solution.assignments.get(&key)
                && let Some(stripped) = target_name.strip_prefix('m')
                && stripped.bytes().all(|b| b.is_ascii_digit())
                && let Ok(m_idx) = stripped.parse::<usize>()
                && m_idx < m_count
                && target_name.as_str() == format!("m{m_idx:04}")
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{Budget, GreedyEngine, Solver};
    use crate::verifier::{Explanation, SolveStats, SolveStatus};

    #[test]
    fn parse_rejects_negatives_and_truncated_oom_headers() {
        // Negative weight rejected.
        let neg_model = "1 0 -5 1 0 0 10 5 0 1 0 0 0 0 0 0 0";
        assert!(RoadefInstance::parse(neg_model, "").is_err());

        // Truncated huge-count header must fail before allocating.
        let oom_resources = "10000000";
        assert!(RoadefInstance::parse(oom_resources, "").is_err());
        let oom_machines = "1 0 1 5000000";
        assert!(RoadefInstance::parse(oom_machines, "").is_err());
    }

    #[test]
    fn evaluate_and_extract_handle_malformed_bounds_and_overflow_without_panicking() {
        // 1 resource, 2 machines with huge sparse neighborhood/location IDs, 1 service, 1 process.
        let inst = RoadefInstance {
            resources: vec![RoadefResource {
                is_transient: false,
                load_cost_weight: i64::MAX / 2,
            }],
            machines: vec![
                RoadefMachine {
                    neighborhood: 10_000_000,
                    location: 9_999_999,
                    capacities: vec![10],
                    safety_capacities: vec![0],
                    move_costs: vec![0, i64::MAX / 2],
                },
                RoadefMachine {
                    neighborhood: 10_000_000,
                    location: 9_999_998,
                    capacities: vec![10],
                    safety_capacities: vec![0],
                    move_costs: vec![i64::MAX / 2, 0],
                },
            ],
            services: vec![RoadefService {
                spread_min: 1,
                dependencies: vec![],
                processes: vec![0],
            }],
            processes: vec![RoadefProcess {
                service: 0,
                requirements: vec![5],
                move_cost: i64::MAX / 2,
            }],
            balance_costs: vec![],
            process_move_cost_weight: i64::MAX / 2,
            service_move_cost_weight: i64::MAX / 2,
            machine_move_cost_weight: i64::MAX / 2,
            initial_assignment: vec![0],
        };

        // Malformed assignment lengths and out-of-bounds machine indices return invalid eval (no panic).
        assert!(!inst.evaluate(&[]).is_valid());
        assert!(!inst.evaluate(&[0, 1]).is_valid());
        assert!(!inst.evaluate(&[999]).is_valid());

        // Huge weights saturate cleanly without i64 overflow panic in evaluate() and to_balancer_problem().
        let ev = inst.evaluate(&[1]);
        assert!(ev.is_valid());
        assert_eq!(ev.total_cost, i64::MAX);
        let prob = inst.to_balancer_problem();
        assert!(prob.units["p00000"].stickiness.is_finite());

        // Out-of-bounds or non-canonical machine names fall back safely in extract_assignment.
        let bad_sol = Solution {
            status: SolveStatus::Feasible,
            assignments: BTreeMap::from([("p00000".to_string(), "m9999".to_string())]),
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
        };
        assert_eq!(inst.extract_assignment(&bad_sol), vec![0]);
    }

    #[test]
    fn empty_service_spread_min_one_has_eval_and_problem_parity() {
        // 1 machine, 1 empty service with spread_min == 1, 0 processes.
        let inst = RoadefInstance {
            resources: vec![RoadefResource {
                is_transient: false,
                load_cost_weight: 1,
            }],
            machines: vec![RoadefMachine {
                neighborhood: 0,
                location: 0,
                capacities: vec![10],
                safety_capacities: vec![10],
                move_costs: vec![0],
            }],
            services: vec![RoadefService {
                spread_min: 1,
                dependencies: vec![],
                processes: vec![],
            }],
            processes: vec![],
            balance_costs: vec![],
            process_move_cost_weight: 1,
            service_move_cost_weight: 1,
            machine_move_cost_weight: 1,
            initial_assignment: vec![],
        };
        let prob = inst.to_balancer_problem();
        let sol = GreedyEngine.solve(&prob, Budget::default()).unwrap();
        assert!(sol.violations.is_empty());
        let extracted = inst.extract_assignment(&sol);
        let ev = inst.evaluate(&extracted);
        assert!(ev.is_valid(), "empty service spread_min=1 must match to_balancer_problem");
    }
}
