use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const EPS: f64 = 1e-6;

/// Asymmetric Vehicle Routing Problem with Time Windows (VRPTW) instance
/// (supports ORTEC EURO-NeurIPS 2022 FULL_MATRIX format).
#[derive(Clone, Debug)]
pub struct VrptwInstance {
    pub name: String,
    pub num_nodes: usize,
    pub capacity: i32,
    /// Flat `num_nodes * num_nodes` asymmetric travel time / distance matrix `travel[u * n + v]`.
    pub travel: Vec<i32>,
    pub coords: Vec<(f64, f64)>,
    pub demands: Vec<i32>,
    pub service_time: Vec<i32>,
    pub ready_time: Vec<i32>,
    pub due_time: Vec<i32>,
    /// Spatiotemporal correlated neighbors per customer (Vidal et al. 2013).
    pub correlated: Vec<Vec<usize>>,
    pub polar_angle: Vec<f64>,
    pub total_demand: i64,
}

impl VrptwInstance {
    #[inline]
    pub fn num_customers(&self) -> usize {
        self.num_nodes - 1
    }

    #[inline]
    pub fn t(&self, u: usize, v: usize) -> i32 {
        self.travel[u * self.num_nodes + v]
    }

    /// Parses an ORTEC / EURO-NeurIPS 2022 asymmetric VRPTW instance file.
    pub fn from_ortec_file(path: &Path, granularity: usize) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;

        let mut name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("vrptw")
            .to_string();
        let mut dimension: usize = 0;
        let mut capacity: i32 = 0;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Sec {
            Header,
            Weights,
            Coords,
            Demands,
            Depot,
            Service,
            TimeWindows,
        }
        let mut sec = Sec::Header;
        let mut travel: Vec<i32> = Vec::new();
        let mut coords: Vec<(f64, f64)> = Vec::new();
        let mut demands: Vec<i32> = Vec::new();
        let mut service_time: Vec<i32> = Vec::new();
        let mut ready_time: Vec<i32> = Vec::new();
        let mut due_time: Vec<i32> = Vec::new();

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed == "EOF" {
                continue;
            }
            if trimmed.starts_with("EDGE_WEIGHT_SECTION") {
                if dimension == 0 {
                    return Err("DIMENSION missing before EDGE_WEIGHT_SECTION".to_string());
                }
                travel.reserve(dimension * dimension);
                coords = vec![(0.0, 0.0); dimension];
                demands = vec![0; dimension];
                service_time = vec![0; dimension];
                ready_time = vec![0; dimension];
                due_time = vec![i32::MAX / 4; dimension];
                sec = Sec::Weights;
                continue;
            }
            if trimmed.starts_with("NODE_COORD_SECTION") {
                sec = Sec::Coords;
                continue;
            }
            if trimmed.starts_with("DEMAND_SECTION") {
                sec = Sec::Demands;
                continue;
            }
            if trimmed.starts_with("DEPOT_SECTION") {
                sec = Sec::Depot;
                continue;
            }
            if trimmed.starts_with("SERVICE_TIME_SECTION") {
                sec = Sec::Service;
                continue;
            }
            if trimmed.starts_with("TIME_WINDOW_SECTION") {
                sec = Sec::TimeWindows;
                continue;
            }

            match sec {
                Sec::Header => {
                    if let Some((k, v)) = trimmed.split_once(':') {
                        match k.trim() {
                            "NAME" => name = v.trim().to_string(),
                            "DIMENSION" => {
                                dimension = v
                                    .trim()
                                    .parse()
                                    .map_err(|e| format!("bad DIMENSION: {e}"))?;
                            }
                            "CAPACITY" => {
                                capacity = v
                                    .trim()
                                    .parse()
                                    .map_err(|e| format!("bad CAPACITY: {e}"))?;
                            }
                            _ => {}
                        }
                    }
                }
                Sec::Weights => {
                    for tok in trimmed.split_whitespace() {
                        let w: i32 = tok.parse().map_err(|e| format!("bad weight '{tok}': {e}"))?;
                        travel.push(w);
                    }
                }
                Sec::Coords => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p.next().ok_or("missing coord id")?.parse().map_err(|e| format!("{e}"))?;
                    let x: f64 = p.next().ok_or("missing x")?.parse().map_err(|e| format!("{e}"))?;
                    let y: f64 = p.next().ok_or("missing y")?.parse().map_err(|e| format!("{e}"))?;
                    coords[id - 1] = (x, y);
                }
                Sec::Demands => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p.next().ok_or("missing demand id")?.parse().map_err(|e| format!("{e}"))?;
                    let d: i32 = p.next().ok_or("missing demand")?.parse().map_err(|e| format!("{e}"))?;
                    demands[id - 1] = d;
                }
                Sec::Depot => {}
                Sec::Service => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p.next().ok_or("missing service id")?.parse().map_err(|e| format!("{e}"))?;
                    let s: i32 = p.next().ok_or("missing service")?.parse().map_err(|e| format!("{e}"))?;
                    service_time[id - 1] = s;
                }
                Sec::TimeWindows => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p.next().ok_or("missing tw id")?.parse().map_err(|e| format!("{e}"))?;
                    let e_t: i32 = p.next().ok_or("missing ready")?.parse().map_err(|e| format!("{e}"))?;
                    let l_t: i32 = p.next().ok_or("missing due")?.parse().map_err(|e| format!("{e}"))?;
                    ready_time[id - 1] = e_t;
                    due_time[id - 1] = l_t;
                }
            }
        }

        if dimension < 2 || travel.len() != dimension * dimension {
            return Err(format!(
                "invalid VRPTW matrix: dim={dimension}, weights={}",
                travel.len()
            ));
        }

        let n = dimension;
        let (dx0, dy0) = coords[0];
        let mut polar_angle = vec![0.0_f64; n];
        for i in 1..n {
            polar_angle[i] = (coords[i].1 - dy0).atan2(coords[i].0 - dx0);
        }

        // Spatiotemporal granular neighbor list (Vidal et al. 2013):
        // proximity(i, j) = t(i, j) + 0.2 * wait(i -> j) + 2.0 * tw_violation(i -> j).
        let g = granularity.min(n.saturating_sub(2));
        let mut correlated = vec![Vec::new(); n];
        let mut buf: Vec<(i64, usize)> = Vec::with_capacity(n);
        for i in 1..n {
            buf.clear();
            for j in 1..n {
                if i == j {
                    continue;
                }
                let tij = travel[i * n + j] as i64;
                let tji = travel[j * n + i] as i64;
                let wait_ij = (ready_time[j] as i64 - due_time[i] as i64 - service_time[i] as i64 - tij).max(0);
                let late_ij = (ready_time[i] as i64 + service_time[i] as i64 + tij - due_time[j] as i64).max(0);
                let wait_ji = (ready_time[i] as i64 - due_time[j] as i64 - service_time[j] as i64 - tji).max(0);
                let late_ji = (ready_time[j] as i64 + service_time[j] as i64 + tji - due_time[i] as i64).max(0);
                let prox_ij = tij + wait_ij / 5 + 2 * late_ij;
                let prox_ji = tji + wait_ji / 5 + 2 * late_ji;
                buf.push((prox_ij.min(prox_ji), j));
            }
            buf.sort_unstable_by_key(|&(c, j)| (c, j));
            correlated[i] = buf.iter().take(g).map(|&(_, j)| j).collect();
        }

        let total_demand: i64 = demands[1..].iter().map(|&d| d as i64).sum();

        Ok(Self {
            name,
            num_nodes: n,
            capacity,
            travel,
            coords,
            demands,
            service_time,
            ready_time,
            due_time,
            correlated,
            polar_angle,
            total_demand,
        })
    }

    /// Independent strict VRPTW verifier: checks every customer `1..num_nodes` is visited
    /// exactly once, every route obeys `load <= capacity`, and every arrival time satisfies
    /// `ready_time[u] <= start_service[u] <= due_time[u]` plus depot return `<= due_time[0]`.
    pub fn verify_routes(&self, routes: &[Vec<usize>]) -> Result<i64, String> {
        let n = self.num_nodes;
        let mut seen = vec![false; n];
        let mut total_dist: i64 = 0;

        for (r_idx, route) in routes.iter().enumerate() {
            if route.is_empty() {
                continue;
            }
            let mut load = 0i32;
            let mut time = self.ready_time[0] as i64;
            let mut prev = 0usize;
            for &u in route {
                if u == 0 || u >= n {
                    return Err(format!("route #{r_idx} has invalid node {u}"));
                }
                if seen[u] {
                    return Err(format!("customer {u} visited twice"));
                }
                seen[u] = true;
                load += self.demands[u];
                let tr = self.t(prev, u) as i64;
                total_dist += tr;
                time = (time + tr).max(self.ready_time[u] as i64);
                if time > self.due_time[u] as i64 {
                    return Err(format!(
                        "route #{r_idx} late at node {u}: arrival {time} > due {}",
                        self.due_time[u]
                    ));
                }
                time += self.service_time[u] as i64;
                prev = u;
            }
            if load > self.capacity {
                return Err(format!(
                    "route #{r_idx} exceeds capacity: {load} > {}",
                    self.capacity
                ));
            }
            let back = self.t(prev, 0) as i64;
            total_dist += back;
            time += back;
            if time > self.due_time[0] as i64 {
                return Err(format!(
                    "route #{r_idx} returns late to depot: {time} > {}",
                    self.due_time[0]
                ));
            }
        }

        for (u, &was_seen) in seen.iter().enumerate().skip(1) {
            if !was_seen {
                return Err(format!("customer {u} not visited"));
            }
        }
        Ok(total_dist)
    }
}

/// Exact $O(1)$ Time-Warp Subsequence Summary (Vidal, Crainic, Gendreau & Prins 2013).
#[derive(Clone, Copy, Debug, Default)]
pub struct TimeWarpSeq {
    pub first: usize,
    pub last: usize,
    pub dist: i64,
    pub dur: i64,
    pub tw: i64,
    pub e: i64,
    pub l: i64,
    pub load: i32,
}

impl TimeWarpSeq {
    #[inline]
    pub fn single(inst: &VrptwInstance, u: usize) -> Self {
        Self {
            first: u,
            last: u,
            dist: 0,
            dur: inst.service_time[u] as i64,
            tw: 0,
            e: inst.ready_time[u] as i64,
            l: inst.due_time[u] as i64,
            load: inst.demands[u],
        }
    }

    #[inline]
    pub fn concat(inst: &VrptwInstance, a: Self, b: Self) -> Self {
        let tr = inst.t(a.last, b.first) as i64;
        let delta = a.dur - a.tw + tr;
        let delta_wt = (b.e - delta - a.l).max(0);
        let delta_tw = (a.e + delta - b.l).max(0);
        Self {
            first: a.first,
            last: b.last,
            dist: a.dist + b.dist + tr,
            dur: a.dur + b.dur + tr + delta_wt,
            tw: a.tw + b.tw + delta_tw,
            e: (b.e - delta).max(a.e) - delta_wt,
            l: (b.l - delta).min(a.l) + delta_tw,
            load: a.load + b.load,
        }
    }

    #[inline]
    pub fn penalized_cost(self, cap: i32, pen_cap: f64, pen_tw: f64) -> f64 {
        let over = (self.load - cap).max(0) as f64;
        (self.dist as f64) + pen_cap * over + pen_tw * (self.tw as f64)
    }
}

/// Evaluates a full route `0 -> r[0..k] -> 0` using `TimeWarpSeq`.
#[inline]
fn eval_route_seq(inst: &VrptwInstance, route: &[usize]) -> TimeWarpSeq {
    let mut s = TimeWarpSeq::single(inst, 0);
    for &u in route {
        s = TimeWarpSeq::concat(inst, s, TimeWarpSeq::single(inst, u));
    }
    TimeWarpSeq::concat(inst, s, TimeWarpSeq::single(inst, 0))
}

#[derive(Clone, Debug)]
pub struct VrptwConfig {
    pub time_limit: Duration,
    pub seed: u64,
    pub mu: usize,
    pub lambda: usize,
    pub nb_elite: usize,
    pub nb_close: usize,
    pub target_feasible: f64,
    pub threads: usize,
}

impl Default for VrptwConfig {
    fn default() -> Self {
        Self {
            time_limit: Duration::from_secs(2),
            seed: 1,
            mu: 25,
            lambda: 40,
            nb_elite: 4,
            nb_close: 5,
            target_feasible: 0.20,
            threads: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VrptwSolution {
    pub routes: Vec<Vec<usize>>,
    pub cost: i64,
    pub iterations: usize,
    pub elapsed_ms: f64,
}

/// Reusable O(1) time-warp local search workspace for asymmetric VRPTW.
struct VrptwLocalSearch {
    route_of: Vec<usize>,
    pos_of: Vec<usize>,
    /// `pref[r][k]` = summary of `[0, r[0], ..., r[k-1]]` (`k = 0..=len`).
    pref: Vec<Vec<TimeWarpSeq>>,
    /// `suff[r][k]` = summary of `[r[k], ..., r[len-1], 0]` (`k = 0..=len`).
    suff: Vec<Vec<TimeWarpSeq>>,
    route_summary: Vec<TimeWarpSeq>,
    route_mod: Vec<u64>,
    node_tested: Vec<u64>,
    order: Vec<usize>,
    clock: u64,
}

impl VrptwLocalSearch {
    fn new(num_nodes: usize) -> Self {
        Self {
            route_of: vec![0; num_nodes],
            pos_of: vec![0; num_nodes],
            pref: Vec::new(),
            suff: Vec::new(),
            route_summary: Vec::new(),
            route_mod: Vec::new(),
            node_tested: vec![0; num_nodes],
            order: (1..num_nodes).collect(),
            clock: 1,
        }
    }

    fn sync_route(&mut self, inst: &VrptwInstance, routes: &[Vec<usize>], r: usize) {
        let len = routes[r].len();
        let dep = TimeWarpSeq::single(inst, 0);

        self.pref[r].clear();
        self.pref[r].reserve(len + 1);
        let mut acc = dep;
        self.pref[r].push(acc);
        for (pos, &u) in routes[r].iter().enumerate() {
            self.route_of[u] = r;
            self.pos_of[u] = pos;
            acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, u));
            self.pref[r].push(acc);
        }

        self.suff[r].resize(len + 1, dep);
        let mut bacc = dep;
        self.suff[r][len] = bacc;
        for pos in (0..len).rev() {
            bacc = TimeWarpSeq::concat(inst, TimeWarpSeq::single(inst, routes[r][pos]), bacc);
            self.suff[r][pos] = bacc;
        }

        self.route_summary[r] = if len == 0 {
            TimeWarpSeq::default()
        } else {
            TimeWarpSeq::concat(inst, self.pref[r][len], dep)
        };
        self.clock += 1;
        self.route_mod[r] = self.clock;
    }

    fn run(
        &mut self,
        inst: &VrptwInstance,
        routes: &mut Vec<Vec<usize>>,
        pen_cap: f64,
        pen_tw: f64,
        rng: &mut u64,
    ) {
        routes.retain(|r| !r.is_empty());
        routes.push(Vec::new());
        let nr = routes.len();
        self.pref.resize_with(nr, Vec::new);
        self.suff.resize_with(nr, Vec::new);
        self.route_summary.resize(nr, TimeWarpSeq::default());
        self.route_mod.resize(nr, 0);
        self.node_tested.fill(0);
        self.clock = 1;
        for r in 0..nr {
            self.sync_route(inst, routes, r);
        }

        let m = self.order.len();
        for i in (1..m).rev() {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((*rng >> 33) as usize) % (i + 1);
            self.order.swap(i, j);
        }

        let mut last_ss_clock: u64 = 0;
        for loop_id in 0..48 {
            let mut moved = false;
            for oi in 0..m {
                let u = self.order[oi];
                let last_test = self.node_tested[u];
                let ru = self.route_of[u];
                let ru_mod = self.route_mod[ru];

                let mut u_moved = false;
                for ci in 0..inst.correlated[u].len() {
                    let v = inst.correlated[u][ci];
                    let rv = self.route_of[v];
                    if loop_id > 0 && ru_mod < last_test && self.route_mod[rv] < last_test {
                        continue;
                    }
                    if self.try_pair(inst, routes, u, v, pen_cap, pen_tw) {
                        u_moved = true;
                        moved = true;
                        break;
                    }
                }
                if !u_moved && self.try_move_to_empty(inst, routes, u, pen_cap, pen_tw) {
                    u_moved = true;
                    moved = true;
                }
                if !u_moved {
                    self.clock += 1;
                    self.node_tested[u] = self.clock;
                }
            }
            if !moved {
                let prev_ss = last_ss_clock;
                last_ss_clock = self.clock;
                if self.try_swap_star_vrptw(inst, routes, pen_cap, pen_tw, prev_ss) {
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }

        routes.retain(|r| !r.is_empty());
    }

    fn try_move_to_empty(
        &mut self,
        inst: &VrptwInstance,
        routes: &mut Vec<Vec<usize>>,
        u: usize,
        pen_cap: f64,
        pen_tw: f64,
    ) -> bool {
        let ru = self.route_of[u];
        let pu = self.pos_of[u];
        if routes[ru].len() <= 1 {
            return false;
        }
        let sum_u = self.route_summary[ru];
        if sum_u.load <= inst.capacity && sum_u.tw == 0 {
            return false;
        }
        if let Some(re) = (0..routes.len()).find(|&r| routes[r].is_empty()) {
            let cap = inst.capacity;
            let old_cost = sum_u.penalized_cost(cap, pen_cap, pen_tw);
            let rem_ru = TimeWarpSeq::concat(inst, self.pref[ru][pu], self.suff[ru][pu + 1]);
            let dep = TimeWarpSeq::single(inst, 0);
            let new_re = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, dep, TimeWarpSeq::single(inst, u)),
                dep,
            );
            let new_cost = rem_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_re.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                routes[ru].remove(pu);
                routes[re].push(u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, re);
                routes.push(Vec::new());
                self.pref.push(Vec::new());
                self.suff.push(Vec::new());
                self.route_summary.push(TimeWarpSeq::default());
                self.route_mod.push(self.clock);
                return true;
            }
        }
        false
    }

    /// Evaluates O(1) time-warp moves (Relocate 1-0, 2-0, Swap 1-1, 2-1, 2-opt*) for `(u, v)`.
    fn try_pair(
        &mut self,
        inst: &VrptwInstance,
        routes: &mut [Vec<usize>],
        u: usize,
        v: usize,
        pen_cap: f64,
        pen_tw: f64,
    ) -> bool {
        let ru = self.route_of[u];
        let rv = self.route_of[v];
        let pu = self.pos_of[u];
        let pv = self.pos_of[v];
        let cap = inst.capacity;

        if ru == rv {
            return self.try_intra(inst, routes, ru, pu, pv, pen_cap, pen_tw);
        }

        let old_cost = self.route_summary[ru].penalized_cost(cap, pen_cap, pen_tw)
            + self.route_summary[rv].penalized_cost(cap, pen_cap, pen_tw);
        let su = TimeWarpSeq::single(inst, u);
        let sv = TimeWarpSeq::single(inst, v);

        // M1: Relocate u after v (O(1)).
        {
            let rem_ru = if routes[ru].len() == 1 {
                TimeWarpSeq::default()
            } else {
                TimeWarpSeq::concat(inst, self.pref[ru][pu], self.suff[ru][pu + 1])
            };
            let new_rv = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv + 1], su),
                self.suff[rv][pv + 1],
            );
            let new_cost = rem_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_rv.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                routes[ru].remove(pu);
                routes[rv].insert(pv + 1, u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M1b: Relocate u before v (essential for asymmetric travel times where t(u, v) << t(v, u)).
        {
            let rem_ru = if routes[ru].len() == 1 {
                TimeWarpSeq::default()
            } else {
                TimeWarpSeq::concat(inst, self.pref[ru][pu], self.suff[ru][pu + 1])
            };
            let new_rv = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv], su),
                self.suff[rv][pv],
            );
            let new_cost = rem_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_rv.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                routes[ru].remove(pu);
                routes[rv].insert(pv, u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M2: Relocate (u, x) after v (O(1)).
        if pu + 1 < routes[ru].len() {
            let x = routes[ru][pu + 1];
            let sux = TimeWarpSeq::concat(inst, su, TimeWarpSeq::single(inst, x));
            let rem_ru = if routes[ru].len() == 2 {
                TimeWarpSeq::default()
            } else {
                TimeWarpSeq::concat(inst, self.pref[ru][pu], self.suff[ru][pu + 2])
            };
            let new_rv = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv + 1], sux),
                self.suff[rv][pv + 1],
            );
            let new_cost = rem_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_rv.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                routes[ru].drain(pu..=pu + 1);
                routes[rv].splice((pv + 1)..(pv + 1), [u, x]);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M4: Swap u and v (1-1 inter-route, O(1)).
        {
            let new_ru = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[ru][pu], sv),
                self.suff[ru][pu + 1],
            );
            let new_rv = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv], su),
                self.suff[rv][pv + 1],
            );
            let new_cost = new_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_rv.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                routes[ru][pu] = v;
                routes[rv][pv] = u;
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M5: Swap (u, x) and v (2-1 inter-route, O(1)).
        if pu + 1 < routes[ru].len() {
            let x = routes[ru][pu + 1];
            let sux = TimeWarpSeq::concat(inst, su, TimeWarpSeq::single(inst, x));
            let new_ru = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[ru][pu], sv),
                self.suff[ru][pu + 2],
            );
            let new_rv = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv], sux),
                self.suff[rv][pv + 1],
            );
            let new_cost = new_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_rv.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                routes[ru].splice(pu..=pu + 1, [v]);
                routes[rv].splice(pv..=pv, [u, x]);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M8: Inter-route 2-opt* (swap tails after u and after v, O(1) — preserves direction for asymmetric!).
        {
            let new_ru = TimeWarpSeq::concat(inst, self.pref[ru][pu + 1], self.suff[rv][pv + 1]);
            let new_rv = TimeWarpSeq::concat(inst, self.pref[rv][pv + 1], self.suff[ru][pu + 1]);
            let new_cost = new_ru.penalized_cost(cap, pen_cap, pen_tw)
                + new_rv.penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                let mut t_u: Vec<usize> = routes[ru].drain((pu + 1)..).collect();
                let mut t_v: Vec<usize> = routes[rv].drain((pv + 1)..).collect();
                routes[ru].append(&mut t_v);
                routes[rv].append(&mut t_u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        false
    }

    /// Intra-route relocate 1-0 and swap 1-1 evaluated with exact TimeWarpSeq.
    #[allow(clippy::too_many_arguments)]
    fn try_intra(
        &mut self,
        inst: &VrptwInstance,
        routes: &mut [Vec<usize>],
        r: usize,
        pu: usize,
        pv: usize,
        pen_cap: f64,
        pen_tw: f64,
    ) -> bool {
        let len = routes[r].len();
        if len < 2 || pu == pv {
            return false;
        }
        let cap = inst.capacity;
        let old_cost = self.route_summary[r].penalized_cost(cap, pen_cap, pen_tw);

        // Intra-route relocate u after v.
        if pu != pv + 1 {
            let u = routes[r].remove(pu);
            let ins = if pu < pv { pv } else { pv + 1 };
            routes[r].insert(ins, u);
            let new_cost = eval_route_seq(inst, &routes[r]).penalized_cost(cap, pen_cap, pen_tw);
            if new_cost + EPS < old_cost {
                self.sync_route(inst, routes, r);
                return true;
            }
            routes[r].remove(ins);
            routes[r].insert(pu, u);
        }

        // Intra-route swap u and v.
        routes[r].swap(pu, pv);
        let new_cost = eval_route_seq(inst, &routes[r]).penalized_cost(cap, pen_cap, pen_tw);
        if new_cost + EPS < old_cost {
            self.sync_route(inst, routes, r);
            return true;
        }
        routes[r].swap(pu, pv);
        false
    }

    /// VRPTW SWAP*: uses O(1) `TimeWarpSeq` prefix/suffix top-3 insertion caches as a fast
    /// filter per route pair `(r1, r2)`, then verifies exact `eval_route_seq` before committing.
    fn try_swap_star_vrptw(
        &mut self,
        inst: &VrptwInstance,
        routes: &mut [Vec<usize>],
        pen_cap: f64,
        pen_tw: f64,
        prev_ss_clock: u64,
    ) -> bool {
        let nr = routes.len();
        let cap = inst.capacity;
        let active: Vec<usize> = (0..nr).filter(|&r| !routes[r].is_empty()).collect();
        if active.len() < 2 {
            return false;
        }

        let use_sectors = active.len() > 18;
        let mut sectors = vec![(0.0_f64, 0.0_f64); nr];
        if use_sectors {
            for &r in &active {
                let mut min_a = f64::INFINITY;
                let mut max_a = f64::NEG_INFINITY;
                for &u in &routes[r] {
                    let a = inst.polar_angle[u];
                    if a < min_a {
                        min_a = a;
                    }
                    if a > max_a {
                        max_a = a;
                    }
                }
                sectors[r] = (min_a, max_a);
            }
        }

        let mut best_u_r2: Vec<[(f64, usize); 3]> = Vec::new();
        let mut best_v_r1: Vec<[(f64, usize); 3]> = Vec::new();
        let mut rem_r1: Vec<f64> = Vec::new();
        let mut rem_r2: Vec<f64> = Vec::new();

        for (i, &r1) in active.iter().enumerate() {
            let m1 = self.route_mod[r1];
            for &r2 in active.iter().skip(i + 1) {
                if prev_ss_clock > 0 && m1 <= prev_ss_clock && self.route_mod[r2] <= prev_ss_clock {
                    continue;
                }
                if use_sectors {
                    let (a1, b1) = sectors[r1];
                    let (a2, b2) = sectors[r2];
                    if b1 < a2 - 0.25 || b2 < a1 - 0.25 {
                        continue;
                    }
                }
                let len1 = routes[r1].len();
                let len2 = routes[r2].len();
                let c1_orig = self.route_summary[r1].penalized_cost(cap, pen_cap, pen_tw);
                let c2_orig = self.route_summary[r2].penalized_cost(cap, pen_cap, pen_tw);
                let orig_sum = c1_orig + c2_orig;

                rem_r1.clear();
                for p in 0..len1 {
                    let seq = if len1 == 1 {
                        TimeWarpSeq::default()
                    } else {
                        TimeWarpSeq::concat(inst, self.pref[r1][p], self.suff[r1][p + 1])
                    };
                    rem_r1.push(seq.penalized_cost(cap, pen_cap, pen_tw) - c1_orig);
                }
                rem_r2.clear();
                for p in 0..len2 {
                    let seq = if len2 == 1 {
                        TimeWarpSeq::default()
                    } else {
                        TimeWarpSeq::concat(inst, self.pref[r2][p], self.suff[r2][p + 1])
                    };
                    rem_r2.push(seq.penalized_cost(cap, pen_cap, pen_tw) - c2_orig);
                }

                // Top-3 insertion deltas of each u in r1 into r2 (ignoring capacity/tw interaction with removed v).
                best_u_r2.clear();
                best_u_r2.resize(len1, [(f64::INFINITY, 0); 3]);
                for (pu, &u) in routes[r1].iter().enumerate() {
                    let su = TimeWarpSeq::single(inst, u);
                    let top = &mut best_u_r2[pu];
                    for k in 0..=len2 {
                        let cand = TimeWarpSeq::concat(
                            inst,
                            TimeWarpSeq::concat(inst, self.pref[r2][k], su),
                            self.suff[r2][k],
                        );
                        let delta = cand.penalized_cost(cap, pen_cap, pen_tw) - c2_orig;
                        if delta < top[0].0 {
                            top[2] = top[1];
                            top[1] = top[0];
                            top[0] = (delta, k);
                        } else if delta < top[1].0 {
                            top[2] = top[1];
                            top[1] = (delta, k);
                        } else if delta < top[2].0 {
                            top[2] = (delta, k);
                        }
                    }
                }

                best_v_r1.clear();
                best_v_r1.resize(len2, [(f64::INFINITY, 0); 3]);
                for (pv, &v) in routes[r2].iter().enumerate() {
                    let sv = TimeWarpSeq::single(inst, v);
                    let top = &mut best_v_r1[pv];
                    for k in 0..=len1 {
                        let cand = TimeWarpSeq::concat(
                            inst,
                            TimeWarpSeq::concat(inst, self.pref[r1][k], sv),
                            self.suff[r1][k],
                        );
                        let delta = cand.penalized_cost(cap, pen_cap, pen_tw) - c1_orig;
                        if delta < top[0].0 {
                            top[2] = top[1];
                            top[1] = top[0];
                            top[0] = (delta, k);
                        } else if delta < top[1].0 {
                            top[2] = top[1];
                            top[1] = (delta, k);
                        } else if delta < top[2].0 {
                            top[2] = (delta, k);
                        }
                    }
                }

                let mut best_est = -EPS;
                let mut best_cand: Option<(usize, usize, usize, usize)> = None;
                for pu in 0..len1 {
                    for pv in 0..len2 {
                        let mut ins_u = (f64::INFINITY, pv);
                        for &(dc, k) in &best_u_r2[pu] {
                            if k != pv && k != pv + 1 {
                                ins_u = (dc, k);
                                break;
                            }
                        }
                        let mut ins_v = (f64::INFINITY, pu);
                        for &(dc, k) in &best_v_r1[pv] {
                            if k != pu && k != pu + 1 {
                                ins_v = (dc, k);
                                break;
                            }
                        }
                        let est = rem_r1[pu] + rem_r2[pv] + ins_u.0 + ins_v.0;
                        if est < best_est {
                            best_est = est;
                            best_cand = Some((pu, pv, ins_u.1, ins_v.1));
                        }
                    }
                }

                if let Some((pu, pv, ins_u_pos, ins_v_pos)) = best_cand {
                    let u = routes[r1][pu];
                    let v = routes[r2][pv];
                    let mut nr1 = routes[r1].clone();
                    let mut nr2 = routes[r2].clone();
                    nr1.remove(pu);
                    let adj_v = if ins_v_pos > pu { ins_v_pos - 1 } else { ins_v_pos };
                    nr1.insert(adj_v, v);
                    nr2.remove(pv);
                    let adj_u = if ins_u_pos > pv { ins_u_pos - 1 } else { ins_u_pos };
                    nr2.insert(adj_u, u);
                    let exact_new = eval_route_seq(inst, &nr1).penalized_cost(cap, pen_cap, pen_tw)
                        + eval_route_seq(inst, &nr2).penalized_cost(cap, pen_cap, pen_tw);
                    if exact_new + EPS < orig_sum {
                        routes[r1] = nr1;
                        routes[r2] = nr2;
                        self.sync_route(inst, routes, r1);
                        self.sync_route(inst, routes, r2);
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// Time-window-aware Bellman Split on a giant tour.
fn split_vrptw_tour(
    inst: &VrptwInstance,
    tour: &[usize],
    pen_cap: f64,
    pen_tw: f64,
    allow_infeasible: bool,
) -> Vec<Vec<usize>> {
    let n = tour.len();
    if n == 0 {
        return Vec::new();
    }
    let cap = inst.capacity;
    let max_load = if allow_infeasible { cap * 2 } else { cap };
    let dep = TimeWarpSeq::single(inst, 0);

    let mut pot = vec![f64::INFINITY; n + 1];
    let mut pred = vec![0usize; n + 1];
    pot[0] = 0.0;

    for i in 0..n {
        let base = pot[i];
        if !base.is_finite() {
            continue;
        }
        let mut seq = dep;
        for j in i..n {
            let u = tour[j];
            seq = TimeWarpSeq::concat(inst, seq, TimeWarpSeq::single(inst, u));
            if j > i && seq.load > max_load {
                break;
            }
            let closed = TimeWarpSeq::concat(inst, seq, dep);
            if !allow_infeasible && j > i && closed.tw > 0 {
                break;
            }
            let cand = base + closed.penalized_cost(cap, pen_cap, pen_tw);
            if cand < pot[j + 1] {
                pot[j + 1] = cand;
                pred[j + 1] = i;
            }
            if closed.tw > 20_000 && j > i {
                break;
            }
        }
    }

    let mut routes = Vec::new();
    let mut cur = n;
    while cur > 0 {
        let start = pred[cur];
        routes.push(tour[start..cur].to_vec());
        cur = start;
    }
    routes.reverse();
    routes
}

#[derive(Clone)]
struct VrptwIndiv {
    tour: Vec<usize>,
    routes: Vec<Vec<usize>>,
    pred: Vec<usize>,
    succ: Vec<usize>,
    distance: i64,
    excess_cap: i64,
    total_tw: i64,
    penalized_cost: f64,
    is_feasible: bool,
    biased_fitness: f64,
}

impl VrptwIndiv {
    fn from_routes(
        inst: &VrptwInstance,
        mut routes: Vec<Vec<usize>>,
        pen_cap: f64,
        pen_tw: f64,
    ) -> Self {
        routes.retain(|r| !r.is_empty());
        // Sort routes by earliest customer ready time / polar angle for OX locality.
        routes.sort_by_key(|r| inst.ready_time[r[0]]);

        let n = inst.num_nodes;
        let mut tour = Vec::with_capacity(n - 1);
        let mut pred = vec![0usize; n];
        let mut succ = vec![0usize; n];
        let mut distance = 0i64;
        let mut excess_cap = 0i64;
        let mut total_tw = 0i64;

        for r in &routes {
            for (idx, &u) in r.iter().enumerate() {
                tour.push(u);
                pred[u] = if idx == 0 { 0 } else { r[idx - 1] };
                succ[u] = if idx + 1 < r.len() { r[idx + 1] } else { 0 };
            }
            let seq = eval_route_seq(inst, r);
            distance += seq.dist;
            excess_cap += (seq.load - inst.capacity).max(0) as i64;
            total_tw += seq.tw;
        }
        let penalized_cost =
            (distance as f64) + pen_cap * (excess_cap as f64) + pen_tw * (total_tw as f64);
        Self {
            tour,
            routes,
            pred,
            succ,
            distance,
            excess_cap,
            total_tw,
            penalized_cost,
            is_feasible: excess_cap == 0 && total_tw == 0,
            biased_fitness: 0.0,
        }
    }

    #[inline]
    fn broken_pairs(&self, other: &Self) -> f64 {
        let m = self.tour.len();
        if m == 0 {
            return 0.0;
        }
        let mut diff = 0usize;
        for u in 1..self.pred.len() {
            if self.succ[u] != other.succ[u] {
                diff += 1;
            }
            if self.pred[u] == 0 && other.pred[u] != 0 {
                diff += 1;
            }
        }
        (diff as f64) / (2.0 * m as f64)
    }
}

#[inline]
fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state
}

#[inline]
fn rand_usize(state: &mut u64, bound: usize) -> usize {
    ((next_u64(state) >> 33) as usize) % bound
}

fn crossover_ox(p1: &[usize], p2: &[usize], rng: &mut u64, out: &mut Vec<usize>, seen: &mut [bool]) {
    let m = p1.len();
    out.clear();
    out.resize(m, 0);
    seen.fill(false);
    let a = rand_usize(rng, m);
    let mut b = rand_usize(rng, m);
    while b == a && m > 1 {
        b = rand_usize(rng, m);
    }
    let mut pos = a;
    loop {
        let u = p1[pos];
        out[pos] = u;
        seen[u] = true;
        if pos == b {
            break;
        }
        pos = (pos + 1) % m;
    }
    let mut wp = (b + 1) % m;
    let mut rp = (b + 1) % m;
    for _ in 0..m {
        let u = p2[rp];
        if !seen[u] {
            out[wp] = u;
            seen[u] = true;
            wp = (wp + 1) % m;
        }
        rp = (rp + 1) % m;
    }
}

/// SISRs ruin-and-recreate adapted for asymmetric VRPTW with exact TimeWarpSeq insertion.
fn sisrs_vrptw(
    inst: &VrptwInstance,
    base_routes: &[Vec<usize>],
    pen_cap: f64,
    pen_tw: f64,
    rng: &mut u64,
) -> Vec<Vec<usize>> {
    let mut routes = base_routes.to_vec();
    let nr = routes.len();
    if nr == 0 {
        return routes;
    }
    let n = inst.num_nodes;
    let mut route_of = vec![usize::MAX; n];
    let mut pos_of = vec![0usize; n];
    for (r_idx, r) in routes.iter().enumerate() {
        for (p, &u) in r.iter().enumerate() {
            route_of[u] = r_idx;
            pos_of[u] = p;
        }
    }

    let seed_c = 1 + rand_usize(rng, n - 1);
    let max_strings = (2 + rand_usize(rng, 3)).min(nr);
    let mut ruined = vec![false; nr];
    let mut removed = Vec::new();
    let mut cands = Vec::with_capacity(1 + inst.correlated[seed_c].len());
    cands.push(seed_c);
    cands.extend_from_slice(&inst.correlated[seed_c]);

    let mut done = 0usize;
    for &c in &cands {
        if done >= max_strings {
            break;
        }
        let r = route_of[c];
        if r >= nr || ruined[r] || routes[r].is_empty() {
            continue;
        }
        ruined[r] = true;
        done += 1;
        let len = routes[r].len();
        let slen = (1 + rand_usize(rng, 5)).min(len);
        let p = pos_of[c];
        let start = if p + slen <= len {
            p.saturating_sub(rand_usize(rng, slen.min(p + 1)))
        } else {
            len.saturating_sub(slen)
        };
        removed.extend(routes[r].drain(start..(start + slen).min(len)));
    }
    routes.retain(|r| !r.is_empty());

    // Sort removed by earliest due time or random.
    if rand_usize(rng, 2) == 0 {
        removed.sort_by_key(|&u| inst.due_time[u] - inst.ready_time[u]);
    } else {
        for i in (1..removed.len()).rev() {
            let j = rand_usize(rng, i + 1);
            removed.swap(i, j);
        }
    }

    let cap = inst.capacity;
    let dep = TimeWarpSeq::single(inst, 0);
    for &u in &removed {
        let su = TimeWarpSeq::single(inst, u);
        let solo = TimeWarpSeq::concat(inst, TimeWarpSeq::concat(inst, dep, su), dep);
        let mut best_delta = solo.penalized_cost(cap, pen_cap, pen_tw);
        let mut best_pos: Option<(usize, usize)> = None;

        for (r_idx, r) in routes.iter().enumerate() {
            let old_c = eval_route_seq(inst, r).penalized_cost(cap, pen_cap, pen_tw);
            // Build prefix/suffix for O(1) insertion eval on this route.
            let len = r.len();
            let mut pref = Vec::with_capacity(len + 1);
            let mut acc = dep;
            pref.push(acc);
            for &x in r {
                acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, x));
                pref.push(acc);
            }
            let mut suff = vec![dep; len + 1];
            let mut bacc = dep;
            for k in (0..len).rev() {
                bacc = TimeWarpSeq::concat(inst, TimeWarpSeq::single(inst, r[k]), bacc);
                suff[k] = bacc;
            }
            for k in 0..=len {
                if rand_usize(rng, 100) == 0 {
                    continue;
                }
                let cand = TimeWarpSeq::concat(inst, TimeWarpSeq::concat(inst, pref[k], su), suff[k]);
                let delta = cand.penalized_cost(cap, pen_cap, pen_tw) - old_c;
                if delta < best_delta {
                    best_delta = delta;
                    best_pos = Some((r_idx, k));
                }
            }
        }
        if let Some((r_idx, k)) = best_pos {
            routes[r_idx].insert(k, u);
        } else {
            routes.push(vec![u]);
        }
    }
    routes
}

fn update_bf(pop: &mut [VrptwIndiv], nb_elite: usize, nb_close: usize) {
    let k = pop.len();
    if k == 0 {
        return;
    }
    pop.sort_by(|a, b| {
        a.penalized_cost
            .partial_cmp(&b.penalized_cost)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut avg_div = vec![0.0_f64; k];
    let mut dists = Vec::with_capacity(k);
    for i in 0..k {
        dists.clear();
        for j in 0..k {
            if i != j {
                dists.push(pop[i].broken_pairs(&pop[j]));
            }
        }
        dists.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let take = nb_close.min(dists.len());
        avg_div[i] = if take > 0 {
            dists[..take].iter().sum::<f64>() / (take as f64)
        } else {
            1.0
        };
    }
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| avg_div[b].partial_cmp(&avg_div[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut div_rank = vec![0usize; k];
    for (rank, &idx) in order.iter().enumerate() {
        div_rank[idx] = rank;
    }
    let w = 1.0 - (nb_elite as f64) / (k.max(1) as f64);
    for i in 0..k {
        pop[i].biased_fitness = (i as f64) + w * (div_rank[i] as f64);
    }
}

fn trim_pop(pop: &mut Vec<VrptwIndiv>, mu: usize, nb_elite: usize, nb_close: usize) {
    if pop.len() <= mu {
        return;
    }
    update_bf(pop, nb_elite, nb_close);
    let k = pop.len();
    let mut clone = vec![false; k];
    for i in 1..k {
        for j in (0..i).rev() {
            if (pop[i].penalized_cost - pop[j].penalized_cost).abs() > 1e-6 {
                break;
            }
            if pop[i].broken_pairs(&pop[j]) < 1e-6 {
                clone[i] = true;
                break;
            }
        }
    }
    for (i, ind) in pop.iter_mut().enumerate() {
        if clone[i] {
            ind.biased_fitness += 1e6;
        }
    }
    pop.sort_by(|a, b| {
        a.biased_fitness
            .partial_cmp(&b.biased_fitness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    pop.truncate(mu);
}

fn pick_parent<'a>(f: &'a [VrptwIndiv], inf: &'a [VrptwIndiv], rng: &mut u64) -> &'a VrptwIndiv {
    let tot = f.len() + inf.len();
    let get = |idx: usize| -> &'a VrptwIndiv {
        if idx < f.len() { &f[idx] } else { &inf[idx - f.len()] }
    };
    let a = get(rand_usize(rng, tot));
    let b = get(rand_usize(rng, tot));
    if a.biased_fitness <= b.biased_fitness { a } else { b }
}

/// Greedy cheapest feasible insertion constructor for VRPTW (using O(1) TimeWarpSeq prefix/suffix).
fn construct_greedy_vrptw(
    inst: &VrptwInstance,
    order: &[usize],
    pen_cap: f64,
    pen_tw: f64,
) -> Vec<Vec<usize>> {
    let mut routes: Vec<Vec<usize>> = Vec::new();
    let cap = inst.capacity;
    let dep = TimeWarpSeq::single(inst, 0);

    for &u in order {
        let su = TimeWarpSeq::single(inst, u);
        let solo = TimeWarpSeq::concat(inst, TimeWarpSeq::concat(inst, dep, su), dep);
        let mut best_delta = solo.penalized_cost(cap, pen_cap, pen_tw);
        let mut best_pos: Option<(usize, usize)> = None;

        for (r_idx, r) in routes.iter().enumerate() {
            let old_seq = eval_route_seq(inst, r);
            if old_seq.load + inst.demands[u] > cap {
                continue;
            }
            let old_c = old_seq.penalized_cost(cap, pen_cap, pen_tw);
            let len = r.len();
            let mut pref = Vec::with_capacity(len + 1);
            let mut acc = dep;
            pref.push(acc);
            for &x in r {
                acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, x));
                pref.push(acc);
            }
            let mut suff = vec![dep; len + 1];
            let mut bacc = dep;
            for k in (0..len).rev() {
                bacc = TimeWarpSeq::concat(inst, TimeWarpSeq::single(inst, r[k]), bacc);
                suff[k] = bacc;
            }
            for k in 0..=len {
                let cand = TimeWarpSeq::concat(inst, TimeWarpSeq::concat(inst, pref[k], su), suff[k]);
                if cand.tw > 0 {
                    continue;
                }
                let delta = cand.penalized_cost(cap, pen_cap, pen_tw) - old_c;
                if delta < best_delta {
                    best_delta = delta;
                    best_pos = Some((r_idx, k));
                }
            }
        }
        if let Some((r_idx, k)) = best_pos {
            routes[r_idx].insert(k, u);
        } else {
            routes.push(vec![u]);
        }
    }
    routes
}

type SharedVrptwBest = Arc<Mutex<(i64, Vec<Vec<usize>>)>>;

fn solve_vrptw_island(
    inst: &VrptwInstance,
    cfg: &VrptwConfig,
    seed: u64,
    shared_best: Option<&SharedVrptwBest>,
) -> VrptwSolution {
    let start = Instant::now();
    let n = inst.num_nodes;
    let m = inst.num_customers();
    let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);

    // Scale initial penalties to the instance's travel-time magnitude.
    let avg_edge: f64 = if m > 0 {
        (1..n).map(|u| inst.t(0, u) as f64).sum::<f64>() / (m as f64)
    } else {
        1.0
    };
    let avg_dem = (inst.total_demand as f64 / (m.max(1) as f64)).max(1.0);
    let mut pen_cap = (avg_edge / avg_dem).clamp(10.0, 2000.0);
    let mut pen_tw = 1.5_f64;

    let mut ls = VrptwLocalSearch::new(n);
    let mut feas_pop: Vec<VrptwIndiv> = Vec::with_capacity(cfg.mu + cfg.lambda + 2);
    let mut infeas_pop: Vec<VrptwIndiv> = Vec::with_capacity(cfg.mu + cfg.lambda + 2);
    let mut best_cost = i64::MAX;
    let mut best_routes: Vec<Vec<usize>> = Vec::new();

    // 1. Seed initial population: 12 greedy cheapest-insertion seeds (Furthest, Due, Ready, Sweep,
    //    Random) + Split-based random seeds for diversity.
    let mut base_tour: Vec<usize> = (1..n).collect();
    let init_count = (cfg.mu * 2).max(24);
    for k in 0..init_count {
        if start.elapsed() >= cfg.time_limit && !best_routes.is_empty() {
            break;
        }
        match k {
            0 => base_tour.sort_by_key(|&u| std::cmp::Reverse(inst.t(0, u) + inst.t(u, 0))),
            1 => base_tour.sort_by_key(|&u| inst.due_time[u]),
            2 => base_tour.sort_by_key(|&u| inst.ready_time[u]),
            3 => base_tour.sort_by_key(|&u| inst.due_time[u] - inst.ready_time[u]),
            4 => base_tour.sort_by(|&a, &b| {
                inst.polar_angle[a]
                    .partial_cmp(&inst.polar_angle[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            }),
            _ => {
                for i in (1..m).rev() {
                    let j = rand_usize(&mut rng, i + 1);
                    base_tour.swap(i, j);
                }
            }
        }
        let mut routes = if k < 12 {
            construct_greedy_vrptw(inst, &base_tour, pen_cap, pen_tw)
        } else {
            split_vrptw_tour(inst, &base_tour, pen_cap, pen_tw, true)
        };
        ls.run(inst, &mut routes, pen_cap, pen_tw, &mut rng);
        let ind = VrptwIndiv::from_routes(inst, routes, pen_cap, pen_tw);
        if ind.is_feasible {
            if ind.distance < best_cost {
                best_cost = ind.distance;
                best_routes = ind.routes.clone();
            }
            feas_pop.push(ind);
        } else {
            let mut rep = ind.routes.clone();
            infeas_pop.push(ind);
            if k % 2 == 0 {
                ls.run(inst, &mut rep, pen_cap * 10.0, pen_tw * 10.0, &mut rng);
                let rind = VrptwIndiv::from_routes(inst, rep, pen_cap, pen_tw);
                if rind.is_feasible {
                    if rind.distance < best_cost {
                        best_cost = rind.distance;
                        best_routes = rind.routes.clone();
                    }
                    feas_pop.push(rind);
                }
            }
        }
    }

    // Strict feasible fallback (1 customer per route is always feasible for valid VRPTW).
    if best_routes.is_empty() {
        base_tour.sort_by_key(|&u| inst.due_time[u]);
        let mut routes = split_vrptw_tour(inst, &base_tour, 1e6, 1e6, false);
        ls.run(inst, &mut routes, 1e6, 1e6, &mut rng);
        let ind = VrptwIndiv::from_routes(inst, routes, pen_cap, pen_tw);
        if ind.is_feasible {
            best_cost = ind.distance;
            best_routes = ind.routes.clone();
            feas_pop.push(ind);
        }
    }

    trim_pop(&mut feas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
    trim_pop(&mut infeas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
    update_bf(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
    update_bf(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);

    // 2. Main HGS-VRPTW + SISRs loop.
    let mut child_tour = Vec::with_capacity(m);
    let mut seen_buf = vec![false; n];
    let mut iterations = 0usize;
    let mut rec_cap_feas = 0usize;
    let mut rec_tw_feas = 0usize;
    let mut rec_tot = 0usize;

    while start.elapsed() < cfg.time_limit {
        iterations += 1;
        if feas_pop.is_empty() && infeas_pop.is_empty() {
            break;
        }
        let mut routes = if iterations.is_multiple_of(4) && !feas_pop.is_empty() {
            let span = feas_pop.len().min(cfg.nb_elite.max(2));
            let parent = &feas_pop[rand_usize(&mut rng, span)];
            sisrs_vrptw(inst, &parent.routes, pen_cap, pen_tw, &mut rng)
        } else {
            let p1 = pick_parent(&feas_pop, &infeas_pop, &mut rng);
            let p2 = pick_parent(&feas_pop, &infeas_pop, &mut rng);
            crossover_ox(&p1.tour, &p2.tour, &mut rng, &mut child_tour, &mut seen_buf);
            split_vrptw_tour(inst, &child_tour, pen_cap, pen_tw, true)
        };

        ls.run(inst, &mut routes, pen_cap, pen_tw, &mut rng);
        let ind = VrptwIndiv::from_routes(inst, routes, pen_cap, pen_tw);

        rec_tot += 1;
        if ind.excess_cap == 0 {
            rec_cap_feas += 1;
        }
        if ind.total_tw == 0 {
            rec_tw_feas += 1;
        }

        if ind.is_feasible {
            if ind.distance < best_cost {
                best_cost = ind.distance;
                best_routes = ind.routes.clone();
            }
            feas_pop.push(ind);
            if feas_pop.len() >= cfg.mu + cfg.lambda {
                trim_pop(&mut feas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
                update_bf(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
            } else if iterations.is_multiple_of(5) {
                update_bf(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
            }
        } else {
            let mut rep = ind.routes.clone();
            infeas_pop.push(ind);
            if infeas_pop.len() >= cfg.mu + cfg.lambda {
                trim_pop(&mut infeas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
                update_bf(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);
            } else if iterations.is_multiple_of(5) {
                update_bf(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);
            }

            if rand_usize(&mut rng, 2) == 0 {
                ls.run(inst, &mut rep, pen_cap * 10.0, pen_tw * 10.0, &mut rng);
                let rind = VrptwIndiv::from_routes(inst, rep, pen_cap, pen_tw);
                if rind.is_feasible {
                    if rind.distance < best_cost {
                        best_cost = rind.distance;
                        best_routes = rind.routes.clone();
                    }
                    feas_pop.push(rind);
                    if feas_pop.len() >= cfg.mu + cfg.lambda {
                        trim_pop(&mut feas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
                        update_bf(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
                    }
                }
            }
        }

        if let Some(sh) = shared_best
            && iterations.is_multiple_of(50)
            && let Ok(mut guard) = sh.lock()
        {
            if best_cost < guard.0 {
                guard.0 = best_cost;
                guard.1 = best_routes.clone();
            } else if guard.0 < best_cost && !guard.1.is_empty() {
                best_cost = guard.0;
                best_routes = guard.1.clone();
                feas_pop.push(VrptwIndiv::from_routes(
                    inst,
                    best_routes.clone(),
                    pen_cap,
                    pen_tw,
                ));
            }
        }

        if rec_tot >= 80 {
            let fc = (rec_cap_feas as f64) / (rec_tot as f64);
            let ft = (rec_tw_feas as f64) / (rec_tot as f64);
            if fc < cfg.target_feasible - 0.05 {
                pen_cap = (pen_cap * 1.25).min(100_000.0);
            } else if fc > cfg.target_feasible + 0.05 {
                pen_cap = (pen_cap * 0.85).max(0.5);
            }
            if ft < cfg.target_feasible - 0.05 {
                pen_tw = (pen_tw * 1.25).min(10_000.0);
            } else if ft > cfg.target_feasible + 0.05 {
                pen_tw = (pen_tw * 0.85).max(0.05);
            }
            for ind in &mut infeas_pop {
                ind.penalized_cost = (ind.distance as f64)
                    + pen_cap * (ind.excess_cap as f64)
                    + pen_tw * (ind.total_tw as f64);
            }
            update_bf(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);
            rec_cap_feas = 0;
            rec_tw_feas = 0;
            rec_tot = 0;
        }
    }

    VrptwSolution {
        routes: best_routes,
        cost: best_cost,
        iterations,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Solves an asymmetric VRPTW instance using HGS + O(1) Time-Warp LS + SWAP* + SISRs
/// (single-core when `cfg.threads <= 1`, or cooperative parallel islands when `cfg.threads > 1`).
pub fn solve_vrptw(inst: &VrptwInstance, cfg: &VrptwConfig) -> VrptwSolution {
    let threads = cfg.threads.max(1);
    if threads == 1 {
        return solve_vrptw_island(inst, cfg, cfg.seed, None);
    }

    let start = Instant::now();
    let shared_best = Arc::new(Mutex::new((i64::MAX, Vec::<Vec<usize>>::new())));
    let mut total_iters = 0usize;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let sh = Arc::clone(&shared_best);
            let island_seed = cfg.seed.wrapping_add((tid as u64).wrapping_mul(1009));
            handles.push(s.spawn(move || solve_vrptw_island(inst, cfg, island_seed, Some(&sh))));
        }
        for h in handles {
            if let Ok(sol) = h.join() {
                total_iters += sol.iterations;
                if let Ok(mut guard) = shared_best.lock()
                    && sol.cost < guard.0
                {
                    guard.0 = sol.cost;
                    guard.1 = sol.routes;
                }
            }
        }
    });

    let guard = shared_best.lock().unwrap();
    VrptwSolution {
        routes: guard.1.clone(),
        cost: guard.0,
        iterations: total_iters,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}
