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
        let default_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("vrptw");
        Self::from_ortec_str(default_name, &raw, granularity)
    }

    /// Parses an ORTEC / EURO-NeurIPS 2022 asymmetric VRPTW instance string.
    pub fn from_ortec_str(
        default_name: &str,
        raw: &str,
        granularity: usize,
    ) -> Result<Self, String> {
        let mut name = default_name.to_string();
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
            None,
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
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "EOF" {
                break;
            }
            if trimmed.starts_with("EDGE_WEIGHT_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before EDGE_WEIGHT_SECTION".to_string());
                }
                sec = Sec::Weights;
                continue;
            }
            if trimmed.starts_with("NODE_COORD_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before NODE_COORD_SECTION".to_string());
                }
                sec = Sec::Coords;
                continue;
            }
            if trimmed.starts_with("DEMAND_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before DEMAND_SECTION".to_string());
                }
                sec = Sec::Demands;
                continue;
            }
            if trimmed.starts_with("DEPOT_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before DEPOT_SECTION".to_string());
                }
                sec = Sec::Depot;
                continue;
            }
            if trimmed.starts_with("SERVICE_TIME_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before SERVICE_TIME_SECTION".to_string());
                }
                sec = Sec::Service;
                continue;
            }
            if trimmed.starts_with("TIME_WINDOW_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before TIME_WINDOW_SECTION".to_string());
                }
                sec = Sec::TimeWindows;
                continue;
            }
            if trimmed.ends_with("_SECTION") {
                sec = Sec::None;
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
                                if dimension < 2 {
                                    return Err(format!("invalid DIMENSION: {dimension}"));
                                }
                                travel.reserve(dimension * dimension);
                                coords = vec![(0.0, 0.0); dimension];
                                demands = vec![0; dimension];
                                service_time = vec![0; dimension];
                                ready_time = vec![0; dimension];
                                due_time = vec![i32::MAX / 4; dimension];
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
                    let id: usize = p
                        .next()
                        .ok_or("missing coord id")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    let x: f64 = p
                        .next()
                        .ok_or("missing x")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    let y: f64 = p
                        .next()
                        .ok_or("missing y")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    if id == 0 || id > dimension {
                        return Err(format!("coord node id {id} out of 1..={dimension}"));
                    }
                    coords[id - 1] = (x, y);
                }
                Sec::Demands => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p
                        .next()
                        .ok_or("missing demand id")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    let d: i32 = p
                        .next()
                        .ok_or("missing demand")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    if id == 0 || id > dimension {
                        return Err(format!("demand node id {id} out of 1..={dimension}"));
                    }
                    demands[id - 1] = d;
                }
                Sec::Depot => {
                    for tok in trimmed.split_whitespace() {
                        let id: i64 = tok.parse().map_err(|e| format!("bad depot id: {e}"))?;
                        if id == -1 {
                            sec = Sec::None;
                            break;
                        }
                    }
                }
                Sec::Service => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p
                        .next()
                        .ok_or("missing service id")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    let s: i32 = p
                        .next()
                        .ok_or("missing service")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    if id == 0 || id > dimension {
                        return Err(format!("service node id {id} out of 1..={dimension}"));
                    }
                    service_time[id - 1] = s;
                }
                Sec::TimeWindows => {
                    let mut p = trimmed.split_whitespace();
                    let id: usize = p
                        .next()
                        .ok_or("missing tw id")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    let e_t: i32 = p
                        .next()
                        .ok_or("missing ready")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    let l_t: i32 = p
                        .next()
                        .ok_or("missing due")?
                        .parse()
                        .map_err(|e| format!("{e}"))?;
                    if id == 0 || id > dimension {
                        return Err(format!("time-window node id {id} out of 1..={dimension}"));
                    }
                    ready_time[id - 1] = e_t;
                    due_time[id - 1] = l_t;
                }
                Sec::None => {}
            }
        }

        if dimension < 2 || capacity <= 0 || travel.len() != dimension * dimension {
            return Err(format!(
                "invalid VRPTW instance: dim={dimension}, capacity={capacity}, weights={}",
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
            let mut time = self.ready_time[0] as i64 + self.service_time[0] as i64;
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

#[inline]
fn cap_pen(load: i32, cap: i32, pen_cap: f64) -> f64 {
    let over = load - cap;
    if over > 0 {
        (over as f64) * pen_cap
    } else {
        0.0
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
    pub fn dist_tw_cost(self, pen_tw: f64) -> f64 {
        (self.dist as f64) + pen_tw * (self.tw as f64)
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
    if route.is_empty() {
        return TimeWarpSeq::default();
    }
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

/// Minimum circular arc `(start, span)` in `[0, 2π)` covering a route's customers around the depot.
#[derive(Clone, Copy, Debug, Default)]
struct CircularSector {
    start: f64,
    span: f64,
}

impl CircularSector {
    #[inline]
    fn overlaps(self, other: Self, tol: f64) -> bool {
        let tau = std::f64::consts::TAU;
        (other.start - self.start).rem_euclid(tau) <= self.span + tol
            || (self.start - other.start).rem_euclid(tau) <= other.span + tol
    }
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
    // Reusable SWAP* scratch buffers (zero heap allocation per call).
    ss_active: Vec<usize>,
    ss_sectors: Vec<CircularSector>,
    ss_angles: Vec<f64>,
    ss_best_u_r2: Vec<[(f64, usize); 3]>,
    ss_best_v_r1: Vec<[(f64, usize); 3]>,
    ss_rem_r1: Vec<f64>,
    ss_rem_r2: Vec<f64>,
    ss_nr1: Vec<usize>,
    ss_nr2: Vec<usize>,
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
            ss_active: Vec::new(),
            ss_sectors: Vec::new(),
            ss_angles: Vec::new(),
            ss_best_u_r2: Vec::new(),
            ss_best_v_r1: Vec::new(),
            ss_rem_r1: Vec::new(),
            ss_rem_r2: Vec::new(),
            ss_nr1: Vec::new(),
            ss_nr2: Vec::new(),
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
        self.run_selective(inst, routes, pen_cap, pen_tw, None, rng);
    }

    /// Runs Granular VRPTW Local Search + SWAP*, optionally restricting pass 0 to routes
    /// marked `true` in `touched_routes` (and their correlated neighbors).
    fn run_selective(
        &mut self,
        inst: &VrptwInstance,
        routes: &mut Vec<Vec<usize>>,
        pen_cap: f64,
        pen_tw: f64,
        touched_routes: Option<&[bool]>,
        rng: &mut u64,
    ) {
        let mut kept_touched: Vec<bool> = Vec::new();
        if let Some(tr) = touched_routes {
            kept_touched.reserve(routes.len() + 1);
            let mut write = 0usize;
            for read in 0..routes.len() {
                if !routes[read].is_empty() {
                    if write != read {
                        routes.swap(write, read);
                    }
                    kept_touched.push(tr.get(read).copied().unwrap_or(true));
                    write += 1;
                }
            }
            routes.truncate(write);
            routes.push(Vec::new());
            kept_touched.push(true);
        } else {
            routes.retain(|r| !r.is_empty());
            routes.push(Vec::new());
        }

        let nr = routes.len();
        self.pref.resize_with(nr, Vec::new);
        self.suff.resize_with(nr, Vec::new);
        self.route_summary.resize(nr, TimeWarpSeq::default());
        self.route_mod.resize(nr, 0);
        self.node_tested.fill(0);
        self.clock = 3;
        for r in 0..nr {
            self.sync_route(inst, routes, r);
        }

        let mut last_ss_clock: u64 = 0;
        if !kept_touched.is_empty() {
            for r in 0..nr {
                if kept_touched[r] {
                    self.route_mod[r] = 3;
                    for &u in &routes[r] {
                        self.node_tested[u] = 0;
                    }
                } else {
                    self.route_mod[r] = 1;
                    for &u in &routes[r] {
                        self.node_tested[u] = 2;
                    }
                }
            }
            self.clock = 4;
            last_ss_clock = 2;
        }

        let m = self.order.len();
        for i in (1..m).rev() {
            *rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((*rng >> 33) as usize) % (i + 1);
            self.order.swap(i, j);
        }

        for _loop_id in 0..48 {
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
                    if ru_mod < last_test && self.route_mod[rv] < last_test {
                        continue;
                    }
                    if self.try_pair(inst, routes, u, v, pen_cap, pen_tw) {
                        u_moved = true;
                        moved = true;
                        break;
                    }
                }
                if !u_moved
                    && ru_mod >= last_test
                    && self.try_move_to_empty(inst, routes, u, pen_cap, pen_tw)
                {
                    u_moved = true;
                    moved = true;
                }
                if !u_moved {
                    self.clock += 1;
                    self.node_tested[u] = self.clock;
                }
            }
            if !moved {
                if self.try_swap_star_vrptw(inst, routes, pen_cap, pen_tw, last_ss_clock) {
                    moved = true;
                } else {
                    last_ss_clock = self.clock;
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

    /// Evaluates O(1) time-warp moves (Relocate 1-0, 2-0, Swap 1-1, 2-1, 2-2, 2-opt*) for `(u, v)`.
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

        // M2 / M2b: Relocate (u, x) after v or before v (O(1)).
        if pu + 1 < routes[ru].len() {
            let x = routes[ru][pu + 1];
            let sux = TimeWarpSeq::concat(inst, su, TimeWarpSeq::single(inst, x));
            let rem_ru = if routes[ru].len() == 2 {
                TimeWarpSeq::default()
            } else {
                TimeWarpSeq::concat(inst, self.pref[ru][pu], self.suff[ru][pu + 2])
            };
            let rem_cost = rem_ru.penalized_cost(cap, pen_cap, pen_tw);

            let new_rv_after = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv + 1], sux),
                self.suff[rv][pv + 1],
            );
            if rem_cost + new_rv_after.penalized_cost(cap, pen_cap, pen_tw) + EPS < old_cost {
                routes[ru].drain(pu..=pu + 1);
                routes[rv].splice((pv + 1)..(pv + 1), [u, x]);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }

            let new_rv_before = TimeWarpSeq::concat(
                inst,
                TimeWarpSeq::concat(inst, self.pref[rv][pv], sux),
                self.suff[rv][pv],
            );
            if rem_cost + new_rv_before.penalized_cost(cap, pen_cap, pen_tw) + EPS < old_cost {
                routes[ru].drain(pu..=pu + 1);
                routes[rv].splice(pv..pv, [u, x]);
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

            // M6: Swap (u, x) and (v, y) (2-2 inter-route, O(1)).
            if pv + 1 < routes[rv].len() {
                let y = routes[rv][pv + 1];
                let svy = TimeWarpSeq::concat(inst, sv, TimeWarpSeq::single(inst, y));
                let new_ru2 = TimeWarpSeq::concat(
                    inst,
                    TimeWarpSeq::concat(inst, self.pref[ru][pu], svy),
                    self.suff[ru][pu + 2],
                );
                let new_rv2 = TimeWarpSeq::concat(
                    inst,
                    TimeWarpSeq::concat(inst, self.pref[rv][pv], sux),
                    self.suff[rv][pv + 2],
                );
                let new_cost2 = new_ru2.penalized_cost(cap, pen_cap, pen_tw)
                    + new_rv2.penalized_cost(cap, pen_cap, pen_tw);
                if new_cost2 + EPS < old_cost {
                    routes[ru][pu] = v;
                    routes[ru][pu + 1] = y;
                    routes[rv][pv] = u;
                    routes[rv][pv + 1] = x;
                    self.sync_route(inst, routes, ru);
                    self.sync_route(inst, routes, rv);
                    return true;
                }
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

    /// Shift-free intra-route relocate 1-0 and swap 1-1 evaluated via prefix/suffix `TimeWarpSeq`
    /// without mutating `routes[r]` unless an improving move is found.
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
        let route = &routes[r];
        let u = route[pu];
        let su = TimeWarpSeq::single(inst, u);

        // Intra-route relocate u after v (shift-free evaluation using pref/suff).
        if pu != pv + 1 {
            let seq = if pu < pv {
                // [0..pu] + [pu+1..=pv] + [u] + [pv+1..len]
                let mut acc = self.pref[r][pu];
                for &w in &route[(pu + 1)..=pv] {
                    acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, w));
                }
                acc = TimeWarpSeq::concat(inst, acc, su);
                TimeWarpSeq::concat(inst, acc, self.suff[r][pv + 1])
            } else {
                // pv < pu: [0..=pv] + [u] + [pv+1..pu] + [pu+1..len]
                let mut acc = TimeWarpSeq::concat(inst, self.pref[r][pv + 1], su);
                for &w in &route[(pv + 1)..pu] {
                    acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, w));
                }
                TimeWarpSeq::concat(inst, acc, self.suff[r][pu + 1])
            };
            if seq.penalized_cost(cap, pen_cap, pen_tw) + EPS < old_cost {
                let u_val = routes[r].remove(pu);
                let ins = if pu < pv { pv } else { pv + 1 };
                routes[r].insert(ins, u_val);
                self.sync_route(inst, routes, r);
                return true;
            }
        }

        // Intra-route relocate u before v (handles relocating u to index 0 when pv == 0,
        // and asymmetric direct predecessors).
        if pu + 1 != pv {
            let seq = if pv < pu {
                // [0..pv] + [u] + [pv..pu] + [pu+1..len]
                let mut acc = TimeWarpSeq::concat(inst, self.pref[r][pv], su);
                for &w in &route[pv..pu] {
                    acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, w));
                }
                TimeWarpSeq::concat(inst, acc, self.suff[r][pu + 1])
            } else {
                // pu + 1 < pv: [0..pu] + [pu+1..pv] + [u] + [pv..len]
                let mut acc = self.pref[r][pu];
                for &w in &route[(pu + 1)..pv] {
                    acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, w));
                }
                acc = TimeWarpSeq::concat(inst, acc, su);
                TimeWarpSeq::concat(inst, acc, self.suff[r][pv])
            };
            if seq.penalized_cost(cap, pen_cap, pen_tw) + EPS < old_cost {
                let u_val = routes[r].remove(pu);
                let ins = if pv < pu { pv } else { pv - 1 };
                routes[r].insert(ins, u_val);
                self.sync_route(inst, routes, r);
                return true;
            }
        }

        // Intra-route swap u and v (shift-free evaluation).
        let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
        let mut acc = TimeWarpSeq::concat(
            inst,
            self.pref[r][lo],
            TimeWarpSeq::single(inst, route[hi]),
        );
        for &w in &route[(lo + 1)..hi] {
            acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, w));
        }
        acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, route[lo]));
        let seq = TimeWarpSeq::concat(inst, acc, self.suff[r][hi + 1]);
        if seq.penalized_cost(cap, pen_cap, pen_tw) + EPS < old_cost {
            routes[r].swap(pu, pv);
            self.sync_route(inst, routes, r);
            return true;
        }
        false
    }

    /// VRPTW SWAP*: uses exact circular polar sectors, zero-alloc workspace buffers, and O(1)
    /// `TimeWarpSeq` prefix/suffix top-3 insertion caches per route pair `(r1, r2)`.
    /// Top-3 insertion tables score travel + time-warp deltas WITHOUT capacity penalty so
    /// tight feasible routes never double-count `pen_cap * (d_u + d_v)`; exact post-swap
    /// capacity penalty and in-place substitution (including 1-customer routes) are evaluated
    /// per `(pu, pv)` pair.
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
        let tau = std::f64::consts::TAU;

        self.ss_active.clear();
        for (r, route) in routes.iter().enumerate() {
            if !route.is_empty() {
                self.ss_active.push(r);
            }
        }
        let n_active = self.ss_active.len();
        if n_active < 2 {
            return false;
        }

        let use_sectors = n_active > 10;
        if use_sectors {
            self.ss_sectors.resize(nr, CircularSector::default());
            for idx in 0..n_active {
                let r = self.ss_active[idx];
                self.ss_angles.clear();
                for &u in &routes[r] {
                    let a = inst.polar_angle[u];
                    self.ss_angles.push(if a < 0.0 { a + tau } else { a });
                }
                self.ss_angles
                    .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let k = self.ss_angles.len();
                if k == 1 {
                    self.ss_sectors[r] = CircularSector {
                        start: self.ss_angles[0],
                        span: 0.0,
                    };
                } else {
                    let mut max_gap = (self.ss_angles[0] + tau) - self.ss_angles[k - 1];
                    let mut start = self.ss_angles[0];
                    for j in 0..k - 1 {
                        let gap = self.ss_angles[j + 1] - self.ss_angles[j];
                        if gap > max_gap {
                            max_gap = gap;
                            start = self.ss_angles[j + 1];
                        }
                    }
                    self.ss_sectors[r] = CircularSector {
                        start,
                        span: (tau - max_gap).max(0.0),
                    };
                }
            }
        }

        for i in 0..n_active {
            let r1 = self.ss_active[i];
            let m1 = self.route_mod[r1];
            for j in (i + 1)..n_active {
                let r2 = self.ss_active[j];
                if prev_ss_clock > 0 && m1 <= prev_ss_clock && self.route_mod[r2] <= prev_ss_clock {
                    continue;
                }
                if use_sectors && !self.ss_sectors[r1].overlaps(self.ss_sectors[r2], 0.20) {
                    continue;
                }
                let len1 = routes[r1].len();
                let len2 = routes[r2].len();
                let load1 = self.route_summary[r1].load;
                let load2 = self.route_summary[r2].load;
                let base_cap_pen = cap_pen(load1, cap, pen_cap) + cap_pen(load2, cap, pen_cap);
                let dt1_orig = self.route_summary[r1].dist_tw_cost(pen_tw);
                let dt2_orig = self.route_summary[r2].dist_tw_cost(pen_tw);
                let orig_sum = dt1_orig + dt2_orig + base_cap_pen;

                self.ss_rem_r1.clear();
                for p in 0..len1 {
                    let seq = if len1 == 1 {
                        TimeWarpSeq::default()
                    } else {
                        TimeWarpSeq::concat(inst, self.pref[r1][p], self.suff[r1][p + 1])
                    };
                    self.ss_rem_r1.push(seq.dist_tw_cost(pen_tw) - dt1_orig);
                }
                self.ss_rem_r2.clear();
                for p in 0..len2 {
                    let seq = if len2 == 1 {
                        TimeWarpSeq::default()
                    } else {
                        TimeWarpSeq::concat(inst, self.pref[r2][p], self.suff[r2][p + 1])
                    };
                    self.ss_rem_r2.push(seq.dist_tw_cost(pen_tw) - dt2_orig);
                }

                // Top-3 insertion positions of each u in r1 into r2 (distance + TW delta only, no cap penalty).
                self.ss_best_u_r2.clear();
                self.ss_best_u_r2.resize(len1, [(f64::INFINITY, 0); 3]);
                for (pu, &u) in routes[r1].iter().enumerate() {
                    let su = TimeWarpSeq::single(inst, u);
                    let top = &mut self.ss_best_u_r2[pu];
                    for k in 0..=len2 {
                        let cand = TimeWarpSeq::concat(
                            inst,
                            TimeWarpSeq::concat(inst, self.pref[r2][k], su),
                            self.suff[r2][k],
                        );
                        let delta = cand.dist_tw_cost(pen_tw) - dt2_orig;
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

                // Top-3 insertion positions of each v in r2 into r1 (distance + TW delta only, no cap penalty).
                self.ss_best_v_r1.clear();
                self.ss_best_v_r1.resize(len2, [(f64::INFINITY, 0); 3]);
                for (pv, &v) in routes[r2].iter().enumerate() {
                    let sv = TimeWarpSeq::single(inst, v);
                    let top = &mut self.ss_best_v_r1[pv];
                    for k in 0..=len1 {
                        let cand = TimeWarpSeq::concat(
                            inst,
                            TimeWarpSeq::concat(inst, self.pref[r1][k], sv),
                            self.suff[r1][k],
                        );
                        let delta = cand.dist_tw_cost(pen_tw) - dt1_orig;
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
                    let u = routes[r1][pu];
                    let du = inst.demands[u];
                    let su = TimeWarpSeq::single(inst, u);
                    let rem_u = self.ss_rem_r1[pu];
                    for pv in 0..len2 {
                        let v = routes[r2][pv];
                        let dv = inst.demands[v];
                        let sv = TimeWarpSeq::single(inst, v);
                        let rem_v = self.ss_rem_r2[pv];

                        // Exact post-swap capacity penalty delta on both routes.
                        let d_cap = cap_pen(load1 - du + dv, cap, pen_cap)
                            + cap_pen(load2 - dv + du, cap, pen_cap)
                            - base_cap_pen;

                        // Best insertion of u into r2 \ {v}: in-place at pv (exact, handles len2==1)
                        // vs best non-adjacent top-3 slot.
                        let in_place_u = TimeWarpSeq::concat(
                            inst,
                            TimeWarpSeq::concat(inst, self.pref[r2][pv], su),
                            self.suff[r2][pv + 1],
                        );
                        let mut best_r2_dt = in_place_u.dist_tw_cost(pen_tw) - dt2_orig;
                        let mut ins_u_pos = pv;
                        for &(dc, k) in &self.ss_best_u_r2[pu] {
                            if k != pv && k != pv + 1 {
                                let est_r2 = rem_v + dc;
                                if est_r2 < best_r2_dt {
                                    best_r2_dt = est_r2;
                                    ins_u_pos = k;
                                }
                                break;
                            }
                        }

                        // Best insertion of v into r1 \ {u}: in-place at pu (exact, handles len1==1)
                        // vs best non-adjacent top-3 slot.
                        let in_place_v = TimeWarpSeq::concat(
                            inst,
                            TimeWarpSeq::concat(inst, self.pref[r1][pu], sv),
                            self.suff[r1][pu + 1],
                        );
                        let mut best_r1_dt = in_place_v.dist_tw_cost(pen_tw) - dt1_orig;
                        let mut ins_v_pos = pu;
                        for &(dc, k) in &self.ss_best_v_r1[pv] {
                            if k != pu && k != pu + 1 {
                                let est_r1 = rem_u + dc;
                                if est_r1 < best_r1_dt {
                                    best_r1_dt = est_r1;
                                    ins_v_pos = k;
                                }
                                break;
                            }
                        }

                        let est = best_r1_dt + best_r2_dt + d_cap;
                        if est < best_est {
                            best_est = est;
                            best_cand = Some((pu, pv, ins_u_pos, ins_v_pos));
                        }
                    }
                }

                if let Some((pu, pv, ins_u_pos, ins_v_pos)) = best_cand {
                    let u = routes[r1][pu];
                    let v = routes[r2][pv];
                    self.ss_nr1.clear();
                    self.ss_nr1.extend_from_slice(&routes[r1]);
                    self.ss_nr1.remove(pu);
                    let adj_v = if ins_v_pos > pu {
                        ins_v_pos - 1
                    } else {
                        ins_v_pos
                    };
                    self.ss_nr1.insert(adj_v, v);

                    self.ss_nr2.clear();
                    self.ss_nr2.extend_from_slice(&routes[r2]);
                    self.ss_nr2.remove(pv);
                    let adj_u = if ins_u_pos > pv {
                        ins_u_pos - 1
                    } else {
                        ins_u_pos
                    };
                    self.ss_nr2.insert(adj_u, u);

                    let exact_new =
                        eval_route_seq(inst, &self.ss_nr1).penalized_cost(cap, pen_cap, pen_tw)
                            + eval_route_seq(inst, &self.ss_nr2)
                                .penalized_cost(cap, pen_cap, pen_tw);
                    if exact_new + EPS < orig_sum {
                        routes[r1].clear();
                        routes[r1].extend_from_slice(&self.ss_nr1);
                        routes[r2].clear();
                        routes[r2].extend_from_slice(&self.ss_nr2);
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
            if (self.pred[u] == 0) != (other.pred[u] == 0) {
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

/// Builds `(pref, suff, load, penalized_cost)` for a single VRPTW route.
fn build_route_cache(
    inst: &VrptwInstance,
    route: &[usize],
    pen_cap: f64,
    pen_tw: f64,
) -> (Vec<TimeWarpSeq>, Vec<TimeWarpSeq>, i32, f64) {
    let dep = TimeWarpSeq::single(inst, 0);
    let len = route.len();
    let mut pref = Vec::with_capacity(len + 1);
    let mut acc = dep;
    pref.push(acc);
    for &x in route {
        acc = TimeWarpSeq::concat(inst, acc, TimeWarpSeq::single(inst, x));
        pref.push(acc);
    }
    let mut suff = vec![dep; len + 1];
    let mut bacc = dep;
    for k in (0..len).rev() {
        bacc = TimeWarpSeq::concat(inst, TimeWarpSeq::single(inst, route[k]), bacc);
        suff[k] = bacc;
    }
    let summary = if len == 0 {
        TimeWarpSeq::default()
    } else {
        TimeWarpSeq::concat(inst, pref[len], dep)
    };
    let cost = summary.penalized_cost(inst.capacity, pen_cap, pen_tw);
    (pref, suff, summary.load, cost)
}

/// Inserts `unassigned` customers into `routes` via cheapest `TimeWarpSeq` insertion,
/// maintaining per-route `(pref, suff, load, cost)` caches and updating ONLY the single route
/// modified by each insertion. Marks modified/new routes in `touched`.
#[allow(clippy::too_many_arguments)]
fn insert_customers_cached(
    inst: &VrptwInstance,
    routes: &mut Vec<Vec<usize>>,
    touched: &mut Vec<bool>,
    unassigned: &[usize],
    pen_cap: f64,
    pen_tw: f64,
    strict_feasible: bool,
    blink_pct: usize,
    rng: &mut u64,
) {
    let cap = inst.capacity;
    let dep = TimeWarpSeq::single(inst, 0);
    let nr = routes.len();
    let mut prefs: Vec<Vec<TimeWarpSeq>> = Vec::with_capacity(nr + 4);
    let mut suffs: Vec<Vec<TimeWarpSeq>> = Vec::with_capacity(nr + 4);
    let mut loads: Vec<i32> = Vec::with_capacity(nr + 4);
    let mut costs: Vec<f64> = Vec::with_capacity(nr + 4);

    for r in routes.iter() {
        let (p, s, l, c) = build_route_cache(inst, r, pen_cap, pen_tw);
        prefs.push(p);
        suffs.push(s);
        loads.push(l);
        costs.push(c);
    }

    for &u in unassigned {
        let su = TimeWarpSeq::single(inst, u);
        let du = inst.demands[u];
        let solo = TimeWarpSeq::concat(inst, TimeWarpSeq::concat(inst, dep, su), dep);
        let mut best_delta = solo.penalized_cost(cap, pen_cap, pen_tw);
        let mut best_pos: Option<(usize, usize)> = None;

        for r_idx in 0..routes.len() {
            if strict_feasible && loads[r_idx] + du > cap {
                continue;
            }
            if !strict_feasible && loads[r_idx] + du > cap * 2 {
                continue;
            }
            let old_c = costs[r_idx];
            let len = routes[r_idx].len();
            let pref = &prefs[r_idx];
            let suff = &suffs[r_idx];
            for k in 0..=len {
                if blink_pct > 0 && rand_usize(rng, 100) < blink_pct {
                    continue;
                }
                let cand = TimeWarpSeq::concat(inst, TimeWarpSeq::concat(inst, pref[k], su), suff[k]);
                if strict_feasible && cand.tw > 0 {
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
            let (p, s, l, c) = build_route_cache(inst, &routes[r_idx], pen_cap, pen_tw);
            prefs[r_idx] = p;
            suffs[r_idx] = s;
            loads[r_idx] = l;
            costs[r_idx] = c;
            touched[r_idx] = true;
        } else {
            routes.push(vec![u]);
            let (p, s, l, c) = build_route_cache(inst, routes.last().unwrap(), pen_cap, pen_tw);
            prefs.push(p);
            suffs.push(s);
            loads.push(l);
            costs.push(c);
            touched.push(true);
        }
    }
}

/// Selective Route Exchange Crossover (SREX, Nagata & Bräysy 2009 / Kool et al. 2022):
/// Exchanges a maximally overlapping subset of `k` routes between `p1` and `p2`, preserving
/// intact time-window-feasible routes outside the exchanged region, then repairs missing
/// customers with cached `TimeWarpSeq` insertion and returns `(child_routes, touched_routes)`.
fn srex_crossover(
    inst: &VrptwInstance,
    p1_routes: &[Vec<usize>],
    p2_routes: &[Vec<usize>],
    pen_cap: f64,
    pen_tw: f64,
    rng: &mut u64,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let nr1 = p1_routes.len();
    let nr2 = p2_routes.len();
    if nr1 == 0 || nr2 == 0 {
        let mut r = p1_routes.to_vec();
        let t = vec![true; r.len()];
        if r.is_empty() {
            r = p2_routes.to_vec();
        }
        return (r, t);
    }

    let n = inst.num_nodes;
    let max_k = nr1.min(nr2).clamp(1, 10);
    let k_exchange = 1 + rand_usize(rng, max_k);

    let mut in_a_route = vec![false; nr1];
    let mut in_b_route = vec![false; nr2];
    let mut in_a_cust = vec![false; n];
    let mut in_b_cust = vec![false; n];

    // Seed set A with a random route from p1.
    let seed_r1 = rand_usize(rng, nr1);
    in_a_route[seed_r1] = true;
    for &u in &p1_routes[seed_r1] {
        in_a_cust[u] = true;
    }

    // Grow overlapping route subsets A (from p1) and B (from p2) up to size `k_exchange`.
    for step in 0..k_exchange {
        // Pick route in p2 \ B with maximum overlap with V(A).
        let mut best_r2 = None;
        let mut best_ov = 0usize;
        for (r2, route) in p2_routes.iter().enumerate() {
            if in_b_route[r2] {
                continue;
            }
            let ov = route.iter().filter(|&&u| in_a_cust[u]).count();
            if best_r2.is_none() || ov > best_ov {
                best_ov = ov;
                best_r2 = Some(r2);
            }
        }
        if let Some(r2) = best_r2 {
            in_b_route[r2] = true;
            for &u in &p2_routes[r2] {
                in_b_cust[u] = true;
            }
        }
        if step + 1 >= k_exchange {
            break;
        }
        // Pick route in p1 \ A with maximum overlap with V(B).
        let mut best_r1 = None;
        let mut best_ov1 = 0usize;
        for (r1, route) in p1_routes.iter().enumerate() {
            if in_a_route[r1] {
                continue;
            }
            let ov = route.iter().filter(|&&u| in_b_cust[u]).count();
            if best_r1.is_none() || ov > best_ov1 {
                best_ov1 = ov;
                best_r1 = Some(r1);
            }
        }
        if let Some(r1) = best_r1 {
            in_a_route[r1] = true;
            for &u in &p1_routes[r1] {
                in_a_cust[u] = true;
            }
        }
    }

    // Child keeps untouched routes from p1 \ A (stripping duplicates in V(B)) + routes from B.
    let mut child: Vec<Vec<usize>> = Vec::with_capacity(nr1 + k_exchange);
    let mut touched: Vec<bool> = Vec::with_capacity(nr1 + k_exchange);
    let mut present = vec![false; n];

    for (r2, route) in p2_routes.iter().enumerate() {
        if in_b_route[r2] && !route.is_empty() {
            for &u in route {
                present[u] = true;
            }
            child.push(route.clone());
            touched.push(true);
        }
    }

    for (r1, route) in p1_routes.iter().enumerate() {
        if in_a_route[r1] {
            continue;
        }
        let mut modified = false;
        let mut kept = Vec::with_capacity(route.len());
        for &u in route {
            if !present[u] {
                present[u] = true;
                kept.push(u);
            } else {
                modified = true;
            }
        }
        if !kept.is_empty() {
            child.push(kept);
            touched.push(modified);
        }
    }

    // Collect missing customers (those in V(A) \ V(B)) and reinsert via cached TimeWarpSeq.
    let mut missing: Vec<usize> = Vec::new();
    for (u, &is_present) in present.iter().enumerate().skip(1) {
        if !is_present {
            missing.push(u);
        }
    }
    if rand_usize(rng, 2) == 0 {
        missing.sort_by_key(|&u| inst.due_time[u] - inst.ready_time[u]);
    } else {
        for i in (1..missing.len()).rev() {
            let j = rand_usize(rng, i + 1);
            missing.swap(i, j);
        }
    }

    insert_customers_cached(
        inst,
        &mut child,
        &mut touched,
        &missing,
        pen_cap,
        pen_tw,
        false,
        1,
        rng,
    );
    (child, touched)
}

/// Adaptive SISRs ruin-and-recreate for asymmetric VRPTW with cached `TimeWarpSeq` insertion
/// and modified-route tracking for selective local search.
fn sisrs_vrptw(
    inst: &VrptwInstance,
    base_routes: &[Vec<usize>],
    pen_cap: f64,
    pen_tw: f64,
    rng: &mut u64,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let mut routes = base_routes.to_vec();
    let nr = routes.len();
    if nr == 0 {
        return (routes, Vec::new());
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
    let extra_strings = (nr / 10).min(3);
    let max_strings = (2 + rand_usize(rng, 3 + extra_strings)).min(nr);
    let avg_len = ((n - 1) / nr.max(1)).max(1);
    let max_slen = (5 + (avg_len / 5).min(4)).max(2);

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
        let slen = (1 + rand_usize(rng, max_slen)).min(len);
        let p = pos_of[c];
        let start = if p + slen <= len {
            p.saturating_sub(rand_usize(rng, slen.min(p + 1)))
        } else {
            len.saturating_sub(slen)
        };
        removed.extend(routes[r].drain(start..(start + slen).min(len)));
    }

    let mut touched = Vec::with_capacity(nr + 2);
    let mut write = 0usize;
    for read in 0..routes.len() {
        if !routes[read].is_empty() {
            if write != read {
                routes.swap(write, read);
            }
            touched.push(ruined[read]);
            write += 1;
        }
    }
    routes.truncate(write);

    if rand_usize(rng, 2) == 0 {
        removed.sort_by_key(|&u| inst.due_time[u] - inst.ready_time[u]);
    } else {
        for i in (1..removed.len()).rev() {
            let j = rand_usize(rng, i + 1);
            removed.swap(i, j);
        }
    }

    insert_customers_cached(
        inst,
        &mut routes,
        &mut touched,
        &removed,
        pen_cap,
        pen_tw,
        false,
        1,
        rng,
    );
    (routes, touched)
}

/// Sub-population with an incremental symmetric broken-pairs proximity matrix (`O(k·n)` push).
struct VrptwSubPopulation {
    inds: Vec<VrptwIndiv>,
    cap: usize,
    dist_mat: Vec<f64>,
    avg_div: Vec<f64>,
    dists_buf: Vec<f64>,
    order_buf: Vec<usize>,
    div_rank_buf: Vec<usize>,
    is_clone_buf: Vec<bool>,
}

impl VrptwSubPopulation {
    fn new(max_size: usize) -> Self {
        let cap = max_size.max(8);
        Self {
            inds: Vec::with_capacity(cap),
            cap,
            dist_mat: vec![0.0; cap * cap],
            avg_div: Vec::with_capacity(cap),
            dists_buf: Vec::with_capacity(cap),
            order_buf: Vec::with_capacity(cap),
            div_rank_buf: Vec::with_capacity(cap),
            is_clone_buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.inds.len()
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.inds.is_empty()
    }

    fn ensure_cap(&mut self, needed: usize) {
        if needed <= self.cap {
            return;
        }
        let new_cap = (needed * 2).max(16);
        let mut new_mat = vec![0.0; new_cap * new_cap];
        let k = self.inds.len();
        for i in 0..k {
            for j in 0..k {
                new_mat[i * new_cap + j] = self.dist_mat[i * self.cap + j];
            }
        }
        self.cap = new_cap;
        self.dist_mat = new_mat;
    }

    fn push(&mut self, ind: VrptwIndiv) {
        let idx = self.inds.len();
        self.ensure_cap(idx + 1);
        let cap = self.cap;
        for j in 0..idx {
            let d = ind.broken_pairs(&self.inds[j]);
            self.dist_mat[idx * cap + j] = d;
            self.dist_mat[j * cap + idx] = d;
        }
        self.dist_mat[idx * cap + idx] = 0.0;
        let cost = ind.penalized_cost;
        self.inds.push(ind);
        let pos = self
            .order_buf
            .partition_point(|&i| self.inds[i].penalized_cost < cost);
        self.order_buf.insert(pos, idx);
    }

    #[inline]
    fn elite(&self, rank: usize) -> &VrptwIndiv {
        &self.inds[self.order_buf[rank]]
    }

    fn update_bf(&mut self, nb_elite: usize, nb_close: usize) {
        let k = self.inds.len();
        if k == 0 {
            return;
        }
        let cap = self.cap;
        self.order_buf.clear();
        self.order_buf.extend(0..k);
        self.order_buf.sort_by(|&a, &b| {
            self.inds[a]
                .penalized_cost
                .partial_cmp(&self.inds[b].penalized_cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        self.avg_div.clear();
        self.avg_div.resize(k, 1.0);
        for i in 0..k {
            self.dists_buf.clear();
            let row = i * cap;
            for j in 0..k {
                if i != j {
                    self.dists_buf.push(self.dist_mat[row + j]);
                }
            }
            self.dists_buf
                .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let take = nb_close.min(self.dists_buf.len());
            self.avg_div[i] = if take > 0 {
                self.dists_buf[..take].iter().sum::<f64>() / (take as f64)
            } else {
                1.0
            };
        }

        let mut div_order: Vec<usize> = (0..k).collect();
        div_order.sort_by(|&a, &b| {
            self.avg_div[b]
                .partial_cmp(&self.avg_div[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.div_rank_buf.clear();
        self.div_rank_buf.resize(k, 0);
        for (rank, &idx) in div_order.iter().enumerate() {
            self.div_rank_buf[idx] = rank;
        }

        let w = 1.0 - (nb_elite as f64) / (k.max(1) as f64);
        for (cost_rank, &idx) in self.order_buf.iter().enumerate() {
            self.inds[idx].biased_fitness =
                (cost_rank as f64) + w * (self.div_rank_buf[idx] as f64);
        }
    }

    fn compact_by_indices(&mut self, keep_order: &[usize]) {
        let new_k = keep_order.len();
        let cap = self.cap;
        let mut new_mat = vec![0.0; cap * cap];
        for (ni, &oi) in keep_order.iter().enumerate() {
            for (nj, &oj) in keep_order.iter().enumerate() {
                new_mat[ni * cap + nj] = self.dist_mat[oi * cap + oj];
            }
        }
        let mut old_inds: Vec<Option<VrptwIndiv>> = self.inds.drain(..).map(Some).collect();
        for &oi in keep_order {
            if let Some(ind) = old_inds[oi].take() {
                self.inds.push(ind);
            }
        }
        self.dist_mat = new_mat;
        self.order_buf.clear();
        self.order_buf.extend(0..new_k);
        self.order_buf.sort_by(|&a, &b| {
            self.inds[a]
                .penalized_cost
                .partial_cmp(&self.inds[b].penalized_cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    }

    fn trim_pop(&mut self, mu: usize, nb_elite: usize, nb_close: usize) {
        if self.inds.len() <= mu {
            self.update_bf(nb_elite, nb_close);
            return;
        }
        self.update_bf(nb_elite, nb_close);
        let k = self.inds.len();
        let cap = self.cap;
        self.is_clone_buf.clear();
        self.is_clone_buf.resize(k, false);
        for pos in 1..k {
            let i = self.order_buf[pos];
            for prev in (0..pos).rev() {
                let j = self.order_buf[prev];
                if (self.inds[i].penalized_cost - self.inds[j].penalized_cost).abs() > 1e-6 {
                    break;
                }
                if self.dist_mat[i * cap + j] < 1e-6 {
                    self.is_clone_buf[i] = true;
                    break;
                }
            }
        }
        for i in 0..k {
            if self.is_clone_buf[i] {
                self.inds[i].biased_fitness += 1e6;
            }
        }
        let mut surv: Vec<usize> = (0..k).collect();
        surv.sort_by(|&a, &b| {
            self.inds[a]
                .biased_fitness
                .partial_cmp(&self.inds[b].biased_fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        surv.truncate(mu);
        surv.sort_by(|&a, &b| {
            self.inds[a]
                .penalized_cost
                .partial_cmp(&self.inds[b].penalized_cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.compact_by_indices(&surv);
        self.update_bf(nb_elite, nb_close);
    }

    fn keep_best(&mut self, keep: usize, nb_elite: usize, nb_close: usize) {
        if self.inds.len() <= keep {
            return;
        }
        let mut order: Vec<usize> = (0..self.inds.len()).collect();
        order.sort_by(|&a, &b| {
            self.inds[a]
                .penalized_cost
                .partial_cmp(&self.inds[b].penalized_cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        order.truncate(keep);
        self.compact_by_indices(&order);
        self.update_bf(nb_elite, nb_close);
    }

    fn update_penalties(&mut self, pen_cap: f64, pen_tw: f64, nb_elite: usize, nb_close: usize) {
        for ind in &mut self.inds {
            ind.penalized_cost = (ind.distance as f64)
                + pen_cap * (ind.excess_cap as f64)
                + pen_tw * (ind.total_tw as f64);
        }
        self.update_bf(nb_elite, nb_close);
    }
}

fn pick_parent<'a>(
    f: &'a VrptwSubPopulation,
    inf: &'a VrptwSubPopulation,
    rng: &mut u64,
) -> &'a VrptwIndiv {
    let tot = f.len() + inf.len();
    let get = |idx: usize| -> &'a VrptwIndiv {
        if idx < f.len() {
            &f.inds[idx]
        } else {
            &inf.inds[idx - f.len()]
        }
    };
    let a = get(rand_usize(rng, tot));
    let b = get(rand_usize(rng, tot));
    if a.biased_fitness <= b.biased_fitness {
        a
    } else {
        b
    }
}

/// Fast greedy cheapest feasible insertion constructor for VRPTW using cached route summaries.
fn construct_greedy_vrptw(
    inst: &VrptwInstance,
    order: &[usize],
    pen_cap: f64,
    pen_tw: f64,
    rng: &mut u64,
) -> Vec<Vec<usize>> {
    let mut routes: Vec<Vec<usize>> = Vec::new();
    let mut touched: Vec<bool> = Vec::new();
    insert_customers_cached(
        inst,
        &mut routes,
        &mut touched,
        order,
        pen_cap,
        pen_tw,
        true,
        0,
        rng,
    );
    routes
}

type SharedVrptwBest = Arc<Mutex<(i64, Vec<Vec<usize>>)>>;

#[allow(clippy::too_many_arguments)]
fn generate_initial_vrptw(
    inst: &VrptwInstance,
    cfg: &VrptwConfig,
    count: usize,
    greedy_count: usize,
    pen_cap: f64,
    pen_tw: f64,
    start: Instant,
    ls: &mut VrptwLocalSearch,
    feas_pop: &mut VrptwSubPopulation,
    infeas_pop: &mut VrptwSubPopulation,
    best_cost: &mut i64,
    best_routes: &mut Vec<Vec<usize>>,
    shared_best: Option<&SharedVrptwBest>,
    rng: &mut u64,
) {
    let n = inst.num_nodes;
    let m = inst.num_customers();
    let mut base_tour: Vec<usize> = (1..n).collect();
    let angle_offset =
        ((next_u64(rng) >> 11) as f64) * (std::f64::consts::TAU / ((1u64 << 53) as f64));

    for k in 0..count {
        if start.elapsed() >= cfg.time_limit && !best_routes.is_empty() {
            break;
        }
        match k {
            0 => base_tour.sort_by_key(|&u| std::cmp::Reverse(inst.t(0, u) + inst.t(u, 0))),
            1 => base_tour.sort_by_key(|&u| inst.due_time[u]),
            2 => base_tour.sort_by_key(|&u| inst.ready_time[u]),
            3 => base_tour.sort_by_key(|&u| inst.due_time[u] - inst.ready_time[u]),
            4 => base_tour.sort_by(|&a, &b| {
                let aa = (inst.polar_angle[a] + angle_offset).rem_euclid(std::f64::consts::TAU);
                let bb = (inst.polar_angle[b] + angle_offset).rem_euclid(std::f64::consts::TAU);
                aa.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            }),
            _ => {
                for i in (1..m).rev() {
                    let j = rand_usize(rng, i + 1);
                    base_tour.swap(i, j);
                }
            }
        }
        let mut routes = if k < greedy_count {
            construct_greedy_vrptw(inst, &base_tour, pen_cap, pen_tw, rng)
        } else {
            split_vrptw_tour(inst, &base_tour, pen_cap, pen_tw, true)
        };
        ls.run(inst, &mut routes, pen_cap, pen_tw, rng);
        let ind = VrptwIndiv::from_routes(inst, routes, pen_cap, pen_tw);
        if ind.is_feasible {
            if ind.distance < *best_cost {
                *best_cost = ind.distance;
                *best_routes = ind.routes.clone();
                if let Some(sh) = shared_best
                    && let Ok(mut guard) = sh.lock()
                    && *best_cost < guard.0
                {
                    guard.0 = *best_cost;
                    guard.1 = best_routes.clone();
                }
            }
            feas_pop.push(ind);
        } else {
            let mut rep = ind.routes.clone();
            infeas_pop.push(ind);
            if k % 2 == 0 {
                ls.run(inst, &mut rep, pen_cap * 10.0, pen_tw * 10.0, rng);
                let rind = VrptwIndiv::from_routes(inst, rep, pen_cap, pen_tw);
                if rind.is_feasible {
                    if rind.distance < *best_cost {
                        *best_cost = rind.distance;
                        *best_routes = rind.routes.clone();
                        if let Some(sh) = shared_best
                            && let Ok(mut guard) = sh.lock()
                            && *best_cost < guard.0
                        {
                            guard.0 = *best_cost;
                            guard.1 = best_routes.clone();
                        }
                    }
                    feas_pop.push(rind);
                }
            }
        }
    }
}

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

    let avg_edge: f64 = if m > 0 {
        (1..n).map(|u| inst.t(0, u) as f64).sum::<f64>() / (m as f64)
    } else {
        1.0
    };
    let avg_dem = (inst.total_demand as f64 / (m.max(1) as f64)).max(1.0);
    let mut pen_cap = (avg_edge / avg_dem).clamp(10.0, 2000.0);
    let mut pen_tw = 1.5_f64;

    let mut ls = VrptwLocalSearch::new(n);
    let max_pop = cfg.mu + cfg.lambda + 4;
    let mut feas_pop = VrptwSubPopulation::new(max_pop);
    let mut infeas_pop = VrptwSubPopulation::new(max_pop);
    let mut best_cost = i64::MAX;
    let mut best_routes: Vec<Vec<usize>> = Vec::new();

    // 1. Fast initial population (8 cached greedy seeds + Split seeds).
    let init_count = cfg.mu.max(20);
    generate_initial_vrptw(
        inst,
        cfg,
        init_count,
        8,
        pen_cap,
        pen_tw,
        start,
        &mut ls,
        &mut feas_pop,
        &mut infeas_pop,
        &mut best_cost,
        &mut best_routes,
        shared_best,
        &mut rng,
    );

    if best_routes.is_empty() {
        let mut base_tour: Vec<usize> = (1..n).collect();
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

    feas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);
    infeas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);

    // 2. Main HGS-VRPTW loop: 65% SREX + selective LS, 25% SISRs + selective LS, 10% OX + Split.
    let mut child_tour = Vec::with_capacity(m);
    let mut seen_buf = vec![false; n];
    let mut iterations = 0usize;
    let mut iters_since_best = 0usize;
    let mut rec_cap_feas = 0usize;
    let mut rec_tw_feas = 0usize;
    let mut rec_tot = 0usize;
    let diversify_limit = 600usize;

    while start.elapsed() < cfg.time_limit {
        iterations += 1;
        iters_since_best += 1;
        if feas_pop.is_empty() && infeas_pop.is_empty() {
            break;
        }

        let op = iterations % 20;
        let mut routes = if op.is_multiple_of(4) && !feas_pop.is_empty() {
            // 25%: Adaptive SISRs 2D/TW ruin-and-recreate + selective-route LS.
            let span = feas_pop.len().min(cfg.nb_elite.max(2));
            let parent = feas_pop.elite(rand_usize(&mut rng, span));
            let (mut r, touched) = sisrs_vrptw(inst, &parent.routes, pen_cap, pen_tw, &mut rng);
            ls.run_selective(inst, &mut r, pen_cap, pen_tw, Some(&touched), &mut rng);
            r
        } else if op == 1 || op == 11 {
            // 10%: OX giant-tour crossover + Bellman Split + full LS (structural diversity).
            let p1 = pick_parent(&feas_pop, &infeas_pop, &mut rng);
            let p2 = pick_parent(&feas_pop, &infeas_pop, &mut rng);
            crossover_ox(&p1.tour, &p2.tour, &mut rng, &mut child_tour, &mut seen_buf);
            let mut r = split_vrptw_tour(inst, &child_tour, pen_cap, pen_tw, true);
            ls.run(inst, &mut r, pen_cap, pen_tw, &mut rng);
            r
        } else {
            // 65%: SREX Selective Route Exchange + selective-route LS (preserves intact TW routes).
            let p1 = pick_parent(&feas_pop, &infeas_pop, &mut rng);
            let p2 = pick_parent(&feas_pop, &infeas_pop, &mut rng);
            let (mut r, touched) =
                srex_crossover(inst, &p1.routes, &p2.routes, pen_cap, pen_tw, &mut rng);
            ls.run_selective(inst, &mut r, pen_cap, pen_tw, Some(&touched), &mut rng);
            r
        };

        let ind = VrptwIndiv::from_routes(inst, std::mem::take(&mut routes), pen_cap, pen_tw);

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
                iters_since_best = 0;
                if let Some(sh) = shared_best
                    && let Ok(mut guard) = sh.lock()
                    && best_cost < guard.0
                {
                    guard.0 = best_cost;
                    guard.1 = best_routes.clone();
                }
            }
            feas_pop.push(ind);
            if feas_pop.len() >= cfg.mu + cfg.lambda {
                feas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);
            } else if iterations.is_multiple_of(5) {
                feas_pop.update_bf(cfg.nb_elite, cfg.nb_close);
            }
        } else {
            let mut rep = ind.routes.clone();
            infeas_pop.push(ind);
            if infeas_pop.len() >= cfg.mu + cfg.lambda {
                infeas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);
            } else if iterations.is_multiple_of(5) {
                infeas_pop.update_bf(cfg.nb_elite, cfg.nb_close);
            }

            if rand_usize(&mut rng, 2) == 0 {
                ls.run(inst, &mut rep, pen_cap * 10.0, pen_tw * 10.0, &mut rng);
                let rind = VrptwIndiv::from_routes(inst, rep, pen_cap, pen_tw);
                if rind.is_feasible {
                    if rind.distance < best_cost {
                        best_cost = rind.distance;
                        best_routes = rind.routes.clone();
                        iters_since_best = 0;
                        if let Some(sh) = shared_best
                            && let Ok(mut guard) = sh.lock()
                            && best_cost < guard.0
                        {
                            guard.0 = best_cost;
                            guard.1 = best_routes.clone();
                        }
                    }
                    feas_pop.push(rind);
                    if feas_pop.len() >= cfg.mu + cfg.lambda {
                        feas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);
                    }
                }
            }
        }

        if let Some(sh) = shared_best
            && iterations.is_multiple_of(50)
            && let Ok(guard) = sh.lock()
            && guard.0 < best_cost
            && !guard.1.is_empty()
        {
            best_cost = guard.0;
            best_routes = guard.1.clone();
            iters_since_best = 0;
            feas_pop.push(VrptwIndiv::from_routes(
                inst,
                best_routes.clone(),
                pen_cap,
                pen_tw,
            ));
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
            infeas_pop.update_penalties(pen_cap, pen_tw, cfg.nb_elite, cfg.nb_close);
            rec_cap_feas = 0;
            rec_tw_feas = 0;
            rec_tot = 0;
        }

        if iters_since_best >= diversify_limit && start.elapsed() < cfg.time_limit {
            let keep = (cfg.mu / 3).max(4);
            feas_pop.keep_best(keep, cfg.nb_elite, cfg.nb_close);
            infeas_pop.keep_best(keep, cfg.nb_elite, cfg.nb_close);
            generate_initial_vrptw(
                inst,
                cfg,
                (cfg.mu / 2).max(10),
                4,
                pen_cap,
                pen_tw,
                start,
                &mut ls,
                &mut feas_pop,
                &mut infeas_pop,
                &mut best_cost,
                &mut best_routes,
                shared_best,
                &mut rng,
            );
            feas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);
            infeas_pop.trim_pop(cfg.mu, cfg.nb_elite, cfg.nb_close);
            iters_since_best = 0;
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_euclid_vrptw(
        coords: Vec<(f64, f64)>,
        demands: Vec<i32>,
        capacity: i32,
        service_time: Vec<i32>,
        ready_time: Vec<i32>,
        due_time: Vec<i32>,
    ) -> VrptwInstance {
        let n = coords.len();
        let mut travel = vec![0i32; n * n];
        for i in 0..n {
            for j in 0..n {
                let dx = coords[i].0 - coords[j].0;
                let dy = coords[i].1 - coords[j].1;
                travel[i * n + j] = (dx * dx + dy * dy).sqrt().round() as i32;
            }
        }
        let mut correlated = vec![Vec::new(); n];
        for (i, slot) in correlated.iter_mut().enumerate().skip(1) {
            *slot = (1..n).filter(|&j| j != i).collect();
        }
        let polar_angle = coords
            .iter()
            .map(|&(x, y)| (y - coords[0].1).atan2(x - coords[0].0))
            .collect();
        let total_demand = demands[1..].iter().map(|&d| d as i64).sum();
        VrptwInstance {
            name: "test-vrptw".to_string(),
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
        }
    }

    #[test]
    fn swap_star_vrptw_finds_capacity_neutral_swap_on_tight_routes() {
        // Two routes, both 100% full (load == cap == 10):
        // East cluster: nodes 1=(10,0), 2=(11,0), 3=(12,0) (demand 5 each? Wait: 2 nodes per route!)
        // Wait: 3 nodes per route so non-adjacent SWAP* insertion is distinct from in-place!
        // East: 1=(10,0), 2=(12,0), 3=(14,0); West: 4=(-10,0), 5=(-12,0), 6=(-14,0).
        // Initial routes: r1 = [1, 5, 3] (Wait: 5 is in West), r2 = [4, 6, 2] (2 is in East, at END!).
        // Optimal swap: 5 -> between 4 and 6 (or before 4/after 6) in r2, 2 -> between 1 and 3 in r1.
        // Every node has demand 5, capacity = 15 (both routes are 100% full: load == 15 == cap!).
        // With huge pen_cap = 10_000.0, double-counting capacity penalty used to add +100_000 and block SWAP*!
        let coords = vec![
            (0.0, 0.0),
            (10.0, 0.0),
            (12.0, 0.0),
            (14.0, 0.0),
            (-10.0, 0.0),
            (-12.0, 0.0),
            (-14.0, 0.0),
        ];
        let demands = vec![0, 5, 5, 5, 5, 5, 5];
        let inst = make_euclid_vrptw(
            coords,
            demands,
            15,
            vec![0; 7],
            vec![0; 7],
            vec![1000; 7],
        );
        let mut routes = vec![vec![1, 5, 3], vec![4, 6, 2]];
        let orig_cost = inst.verify_routes(&routes).expect("feasible before");

        let mut ls = VrptwLocalSearch::new(inst.num_nodes);
        ls.pref.resize_with(routes.len(), Vec::new);
        ls.suff.resize_with(routes.len(), Vec::new);
        ls.route_summary.resize(routes.len(), TimeWarpSeq::default());
        ls.route_mod.resize(routes.len(), 0);
        for r in 0..routes.len() {
            ls.sync_route(&inst, &routes, r);
        }

        let improved = ls.try_swap_star_vrptw(&inst, &mut routes, 10_000.0, 100.0, 0);
        assert!(
            improved,
            "try_swap_star_vrptw must find capacity-neutral improving swap on tight full routes"
        );
        let new_cost = inst.verify_routes(&routes).expect("feasible after");
        assert!(
            new_cost < orig_cost,
            "expected cost improvement: {new_cost} < {orig_cost}"
        );
    }

    #[test]
    fn swap_star_vrptw_supports_singleton_route_in_place_swap() {
        // Route 1: [1, 3] (1 at (10,0), 3 at (-10,0) - mismatched!)
        // Route 2 (singleton!): [2] (2 at (12,0) - belongs in East with 1!)
        // Swapping 3 <-> 2 yields r1 = [1, 2] (East, cost 24) and r2 = [3] (West, cost 20), total 44
        // vs initial r1 = [1, 3] (cost 10+20+10=40) and r2 = [2] (cost 24), total 64.
        let coords = vec![(0.0, 0.0), (10.0, 0.0), (12.0, 0.0), (-10.0, 0.0)];
        let demands = vec![0, 5, 5, 5];
        let inst = make_euclid_vrptw(
            coords,
            demands,
            10,
            vec![0; 4],
            vec![0; 4],
            vec![1000; 4],
        );
        let mut routes = vec![vec![1, 3], vec![2]];
        let orig_cost = inst.verify_routes(&routes).expect("feasible before");
        assert_eq!(orig_cost, 64);

        let mut ls = VrptwLocalSearch::new(inst.num_nodes);
        ls.pref.resize_with(routes.len(), Vec::new);
        ls.suff.resize_with(routes.len(), Vec::new);
        ls.route_summary.resize(routes.len(), TimeWarpSeq::default());
        ls.route_mod.resize(routes.len(), 0);
        for r in 0..routes.len() {
            ls.sync_route(&inst, &routes, r);
        }

        let improved = ls.try_swap_star_vrptw(&inst, &mut routes, 1000.0, 100.0, 0);
        assert!(
            improved,
            "try_swap_star_vrptw must allow 1-customer singleton routes to participate"
        );
        let new_cost = inst.verify_routes(&routes).expect("feasible after");
        assert_eq!(new_cost, 44);
    }

    #[test]
    fn vrptw_broken_pairs_is_symmetric() {
        let coords = vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0)];
        let inst = make_euclid_vrptw(
            coords,
            vec![0, 2, 2, 2],
            10,
            vec![0; 4],
            vec![0; 4],
            vec![1000; 4],
        );
        let a = VrptwIndiv::from_routes(&inst, vec![vec![1, 2, 3]], 10.0, 10.0);
        let b = VrptwIndiv::from_routes(&inst, vec![vec![1], vec![2, 3]], 10.0, 10.0);
        let c = VrptwIndiv::from_routes(&inst, vec![vec![1], vec![2], vec![3]], 10.0, 10.0);
        for (x, y) in [(&a, &b), (&a, &c), (&b, &c)] {
            let dxy = x.broken_pairs(y);
            let dyx = y.broken_pairs(x);
            assert!(
                (dxy - dyx).abs() < 1e-12,
                "VRPTW broken_pairs asymmetric: {dxy} vs {dyx}"
            );
            assert!(dxy > 0.0);
        }
    }

    #[test]
    fn try_intra_relocates_customer_to_index_zero() {
        // Asymmetric travel: 0->1->2->3->0 costs 1 per edge (total 4), all other edges cost 20.
        // Starting at [2, 3, 1] (cost 20+1+20+20 = 61):
        // - Relocating 1 after 2 gives [2, 1, 3] (cost 20+20+20+1 = 61, not improving).
        // - Swapping 1 and 2 gives [1, 3, 2] (cost 1+20+20+20 = 61, not improving).
        // - ONLY relocating 1 to index 0 (before 2) gives [1, 2, 3] (cost 4)!
        let n = 4;
        let mut travel = vec![20i32; n * n];
        for i in 0..n {
            travel[i * n + i] = 0;
        }
        travel[1] = 1;
        travel[n + 2] = 1;
        travel[2 * n + 3] = 1;
        travel[3 * n] = 1;
        let inst = VrptwInstance {
            name: "intra-idx0".to_string(),
            num_nodes: n,
            capacity: 10,
            travel,
            coords: vec![(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)],
            demands: vec![0, 1, 1, 1],
            service_time: vec![0; n],
            ready_time: vec![0; n],
            due_time: vec![1000; n],
            correlated: vec![vec![], vec![2, 3], vec![1, 3], vec![1, 2]],
            polar_angle: vec![0.0; n],
            total_demand: 3,
        };
        let mut routes = vec![vec![2, 3, 1]];
        let mut ls = VrptwLocalSearch::new(inst.num_nodes);
        ls.pref.resize_with(1, Vec::new);
        ls.suff.resize_with(1, Vec::new);
        ls.route_summary.resize(1, TimeWarpSeq::default());
        ls.route_mod.resize(1, 0);
        ls.sync_route(&inst, &routes, 0);

        // pu = 2 (node 1), pv = 0 (node 2): must relocate node 1 to index 0!
        let moved = ls.try_intra(&inst, &mut routes, 0, 2, 0, 10.0, 100.0);
        assert!(moved);
        assert_eq!(routes[0], vec![1, 2, 3]);
        assert_eq!(inst.verify_routes(&routes).unwrap(), 4);
    }

    #[test]
    fn eval_route_seq_matches_verify_routes_with_depot_service_time() {
        // Depot has service_time[0] = 10, ready_time[0] = 0, due_time[0] = 100.
        // Customer 1 is at distance 5 from depot; earliest arrival is 10 + 5 = 15.
        let coords = vec![(0.0, 0.0), (5.0, 0.0)];
        let inst_late = make_euclid_vrptw(
            coords.clone(),
            vec![0, 1],
            10,
            vec![10, 0],
            vec![0, 0],
            vec![100, 14], // due=14 < 15 -> late by 1
        );
        let seq_late = eval_route_seq(&inst_late, &[1]);
        assert_eq!(seq_late.tw, 1);
        assert!(inst_late.verify_routes(&[vec![1]]).is_err());

        let inst_ok = make_euclid_vrptw(
            coords,
            vec![0, 1],
            10,
            vec![10, 0],
            vec![0, 0],
            vec![100, 15], // due=15 == 15 -> feasible
        );
        let seq_ok = eval_route_seq(&inst_ok, &[1]);
        assert_eq!(seq_ok.tw, 0);
        assert_eq!(inst_ok.verify_routes(&[vec![1]]).unwrap(), 10);
    }

    #[test]
    fn ortec_parser_handles_section_order_and_validates_bounds_and_capacity() {
        // DEMAND_SECTION appears BEFORE EDGE_WEIGHT_SECTION.
        let raw = "\
NAME : reordered-vrptw
DIMENSION : 3
CAPACITY : 10
DEMAND_SECTION
1 0
2 4
3 5
NODE_COORD_SECTION
1 0 0
2 3 0
3 0 4
SERVICE_TIME_SECTION
1 0
2 1
3 1
TIME_WINDOW_SECTION
1 0 100
2 0 50
3 0 50
EDGE_WEIGHT_SECTION
0 3 4
3 0 5
4 5 0
DEPOT_SECTION
1
-1
EOF
";
        let inst = VrptwInstance::from_ortec_str("reordered", raw, 10).expect("must parse");
        assert_eq!(inst.demands, vec![0, 4, 5]);
        assert_eq!(inst.t(1, 2), 5);

        let bad_cap = raw.replace("CAPACITY : 10", "CAPACITY : 0");
        assert!(VrptwInstance::from_ortec_str("bad-cap", &bad_cap, 10).is_err());

        let bad_id = raw.replace("3 5\nNODE_COORD", "99 5\nNODE_COORD");
        assert!(VrptwInstance::from_ortec_str("bad-id", &bad_id, 10).is_err());
    }

    #[test]
    fn vrptw_subpopulation_elite_updates_immediately_on_push() {
        let coords = vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)];
        let inst = make_euclid_vrptw(
            coords,
            vec![0, 2, 2],
            10,
            vec![0; 3],
            vec![0; 3],
            vec![1000; 3],
        );
        let mut pop = VrptwSubPopulation::new(16);
        let slow = VrptwIndiv::from_routes(&inst, vec![vec![1], vec![2]], 10.0, 10.0);
        let fast = VrptwIndiv::from_routes(&inst, vec![vec![1, 2]], 10.0, 10.0);
        assert!(fast.distance < slow.distance);
        pop.push(slow);
        pop.push(fast.clone());
        assert_eq!(pop.elite(0).distance, fast.distance);
    }
}
