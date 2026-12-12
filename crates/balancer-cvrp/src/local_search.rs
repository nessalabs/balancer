use crate::instance::CvrpInstance;

const EPS: f64 = 1e-6;

#[inline]
fn cap_pen(load: i64, cap: i64, pen_cap: f64) -> f64 {
    let over = load - cap;
    if over > 0 {
        (over as f64) * pen_cap
    } else {
        0.0
    }
}

#[inline]
fn prev_node(route: &[usize], pos: usize) -> usize {
    if pos == 0 { 0 } else { route[pos - 1] }
}

#[inline]
fn next_node(route: &[usize], pos: usize) -> usize {
    if pos + 1 >= route.len() { 0 } else { route[pos + 1] }
}

/// Top-3 cheapest insertion positions `(cost, insert_idx)` of a customer into a target route.
#[derive(Clone, Copy, Debug)]
struct Top3Insert {
    cost: [i64; 3],
    idx: [usize; 3],
}

impl Default for Top3Insert {
    fn default() -> Self {
        Self {
            cost: [i64::MAX / 4; 3],
            idx: [0; 3],
        }
    }
}

impl Top3Insert {
    #[inline]
    fn push(&mut self, c: i64, idx: usize) {
        if c < self.cost[0] {
            self.cost[2] = self.cost[1];
            self.idx[2] = self.idx[1];
            self.cost[1] = self.cost[0];
            self.idx[1] = self.idx[0];
            self.cost[0] = c;
            self.idx[0] = idx;
        } else if c < self.cost[1] {
            self.cost[2] = self.cost[1];
            self.idx[2] = self.idx[1];
            self.cost[1] = c;
            self.idx[1] = idx;
        } else if c < self.cost[2] {
            self.cost[2] = c;
            self.idx[2] = idx;
        }
    }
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

/// Reusable workspace for Granular Local Search + SWAP* (Vidal 2022).
pub struct LocalSearch {
    route_of: Vec<usize>,
    pos_of: Vec<usize>,
    route_load: Vec<i64>,
    route_prefix_load: Vec<Vec<i64>>,
    route_mod: Vec<u64>,
    node_tested: Vec<u64>,
    order: Vec<usize>,
    clock: u64,
    // Reusable SWAP* scratch buffers (zero heap allocation per call).
    ss_active: Vec<usize>,
    ss_sectors: Vec<CircularSector>,
    ss_angles: Vec<f64>,
    ss_best_u_in_r2: Vec<Top3Insert>,
    ss_best_v_in_r1: Vec<Top3Insert>,
    ss_rem_r1: Vec<i64>,
    ss_rem_r2: Vec<i64>,
}

impl LocalSearch {
    pub fn new(num_nodes: usize) -> Self {
        Self {
            route_of: vec![0; num_nodes],
            pos_of: vec![0; num_nodes],
            route_load: Vec::new(),
            route_prefix_load: Vec::new(),
            route_mod: Vec::new(),
            node_tested: vec![0; num_nodes],
            order: (1..num_nodes).collect(),
            clock: 1,
            ss_active: Vec::new(),
            ss_sectors: Vec::new(),
            ss_angles: Vec::new(),
            ss_best_u_in_r2: Vec::new(),
            ss_best_v_in_r1: Vec::new(),
            ss_rem_r1: Vec::new(),
            ss_rem_r2: Vec::new(),
        }
    }

    fn sync_route(&mut self, inst: &CvrpInstance, routes: &[Vec<usize>], r: usize) {
        let mut load = 0i64;
        self.route_prefix_load[r].clear();
        self.route_prefix_load[r].reserve(routes[r].len() + 1);
        self.route_prefix_load[r].push(0);
        for (pos, &u) in routes[r].iter().enumerate() {
            self.route_of[u] = r;
            self.pos_of[u] = pos;
            load += inst.demands[u] as i64;
            self.route_prefix_load[r].push(load);
        }
        self.route_load[r] = load;
        self.clock += 1;
        self.route_mod[r] = self.clock;
    }

    /// Runs Granular Local Search (M1..M9) + SWAP* to a local minimum under `pen_cap`.
    pub fn run(
        &mut self,
        inst: &CvrpInstance,
        routes: &mut Vec<Vec<usize>>,
        pen_cap: f64,
        use_swap_star: bool,
        rng_state: &mut u64,
    ) {
        self.run_selective(inst, routes, pen_cap, use_swap_star, None, rng_state);
    }

    /// Runs Granular Local Search + SWAP*, optionally restricting the initial pass to routes
    /// marked `true` in `touched_routes` (and their correlated neighbors). Any route modified
    /// during search is automatically woken up for subsequent passes.
    pub fn run_selective(
        &mut self,
        inst: &CvrpInstance,
        routes: &mut Vec<Vec<usize>>,
        pen_cap: f64,
        use_swap_star: bool,
        touched_routes: Option<&[bool]>,
        rng_state: &mut u64,
    ) {
        // Filter empty routes while preserving alignment with `touched_routes` if provided.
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
        self.route_load.resize(nr, 0);
        self.route_prefix_load.resize_with(nr, Vec::new);
        self.route_mod.resize(nr, 0);
        self.node_tested.fill(0);
        self.clock = 3;
        for r in 0..nr {
            self.sync_route(inst, routes, r);
        }

        let mut last_swap_star_clock: u64 = 0;
        if !kept_touched.is_empty() {
            // Untouched routes get `route_mod = 1`, touched routes get `route_mod = 3`;
            // customers on untouched routes start with `node_tested = 2` so untouched-vs-untouched
            // pairs are skipped on pass 0, while touched routes wake up all neighbors.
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
            last_swap_star_clock = 2;
        }

        // Fisher-Yates shuffle of customer scan order.
        let m = self.order.len();
        for i in (1..m).rev() {
            *rng_state = rng_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let j = ((*rng_state >> 33) as usize) % (i + 1);
            self.order.swap(i, j);
        }

        let mut loop_id = 0usize;
        loop {
            let mut moved = false;
            for oi in 0..m {
                let u = self.order[oi];
                let last_test = self.node_tested[u];
                let ru = self.route_of[u];
                let ru_mod = self.route_mod[ru];

                // Granular neighborhood scan over correlated neighbors `v` of `u`.
                let mut u_moved = false;
                let corr_len = inst.correlated[u].len();
                for ci in 0..corr_len {
                    let v = inst.correlated[u][ci];
                    let rv = self.route_of[v];
                    if ru_mod < last_test && self.route_mod[rv] < last_test {
                        continue;
                    }
                    if self.try_granular_pair(inst, routes, u, v, pen_cap) {
                        u_moved = true;
                        moved = true;
                        break;
                    }
                }
                if !u_moved && ru_mod >= last_test {
                    // Also try relocating `u` to an empty route when `ru` is overloaded.
                    if self.try_relocate_to_empty_or_start(inst, routes, u, pen_cap) {
                        u_moved = true;
                        moved = true;
                    }
                }
                if !u_moved {
                    self.clock += 1;
                    self.node_tested[u] = self.clock;
                }
            }

            if !moved && use_swap_star {
                let prev_ss = last_swap_star_clock;
                last_swap_star_clock = self.clock;
                if self.try_swap_star(inst, routes, pen_cap, prev_ss) {
                    moved = true;
                }
            }

            if !moved {
                break;
            }
            loop_id += 1;
            if loop_id > 64 {
                break;
            }
        }

        routes.retain(|r| !r.is_empty());
    }

    fn try_relocate_to_empty_or_start(
        &mut self,
        inst: &CvrpInstance,
        routes: &mut Vec<Vec<usize>>,
        u: usize,
        pen_cap: f64,
    ) -> bool {
        let ru = self.route_of[u];
        let pu = self.pos_of[u];
        if routes[ru].len() <= 1 {
            return false;
        }
        let cap = inst.capacity as i64;
        let du = inst.demands[u] as i64;
        let prev_u = prev_node(&routes[ru], pu);
        let next_u = next_node(&routes[ru], pu);
        let rem_cost =
            inst.d(prev_u, next_u) as i64 - inst.d(prev_u, u) as i64 - inst.d(u, next_u) as i64;

        // Try empty route (useful when `ru` is overloaded).
        if self.route_load[ru] > cap
            && let Some(re) = (0..routes.len()).find(|&r| routes[r].is_empty())
        {
            let add_cost = inst.d(0, u) as i64 + inst.d(u, 0) as i64;
            let delta = (rem_cost + add_cost) as f64
                + cap_pen(self.route_load[ru] - du, cap, pen_cap)
                + cap_pen(du, cap, pen_cap)
                - cap_pen(self.route_load[ru], cap, pen_cap);
            if delta < -EPS {
                routes[ru].remove(pu);
                routes[re].push(u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, re);
                // Ensure an empty spare route remains available.
                routes.push(Vec::new());
                let nr = routes.len();
                self.route_load.push(0);
                self.route_prefix_load.push(vec![0]);
                self.route_mod.push(self.clock);
                debug_assert_eq!(nr, self.route_load.len());
                return true;
            }
        }
        false
    }

    /// Evaluates moves M1..M9 for customer pair `(u, v)` and applies the first improving move.
    fn try_granular_pair(
        &mut self,
        inst: &CvrpInstance,
        routes: &mut [Vec<usize>],
        u: usize,
        v: usize,
        pen_cap: f64,
    ) -> bool {
        let ru = self.route_of[u];
        let rv = self.route_of[v];
        let pu = self.pos_of[u];
        let pv = self.pos_of[v];
        let cap = inst.capacity as i64;

        if ru == rv {
            return self.try_intra_route(inst, routes, ru, pu, pv);
        }

        let load_u = self.route_load[ru];
        let load_v = self.route_load[rv];
        let base_pen = cap_pen(load_u, cap, pen_cap) + cap_pen(load_v, cap, pen_cap);

        let du = inst.demands[u] as i64;
        let dv = inst.demands[v] as i64;
        let pre_u = prev_node(&routes[ru], pu);
        let nxt_u = next_node(&routes[ru], pu);
        let pre_v = prev_node(&routes[rv], pv);
        let nxt_v = next_node(&routes[rv], pv);

        // M1: Relocate u after v (inter-route).
        {
            let d_dist = (inst.d(pre_u, nxt_u) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(u, nxt_u) as i64)
                + (inst.d(v, u) as i64 + inst.d(u, nxt_v) as i64 - inst.d(v, nxt_v) as i64);
            let d_pen = cap_pen(load_u - du, cap, pen_cap)
                + cap_pen(load_v + du, cap, pen_cap)
                - base_pen;
            if (d_dist as f64) + d_pen < -EPS {
                routes[ru].remove(pu);
                routes[rv].insert(pv + 1, u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M1b: Relocate u before v (handles depot -> u -> v when pv == 0).
        if pv == 0 {
            let d_dist = (inst.d(pre_u, nxt_u) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(u, nxt_u) as i64)
                + (inst.d(0, u) as i64 + inst.d(u, v) as i64 - inst.d(0, v) as i64);
            let d_pen = cap_pen(load_u - du, cap, pen_cap)
                + cap_pen(load_v + du, cap, pen_cap)
                - base_pen;
            if (d_dist as f64) + d_pen < -EPS {
                routes[ru].remove(pu);
                routes[rv].insert(0, u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M2 & M3: Relocate (u, x) or (x, u) after v.
        if pu + 1 < routes[ru].len() {
            let x = routes[ru][pu + 1];
            let dx = inst.demands[x] as i64;
            let nxt_x = next_node(&routes[ru], pu + 1);
            let rem =
                inst.d(pre_u, nxt_x) as i64 - inst.d(pre_u, u) as i64 - inst.d(x, nxt_x) as i64;
            let d_pen = cap_pen(load_u - du - dx, cap, pen_cap)
                + cap_pen(load_v + du + dx, cap, pen_cap)
                - base_pen;
            // M2: (u, x) after v
            let d2 = rem + inst.d(v, u) as i64 + inst.d(x, nxt_v) as i64 - inst.d(v, nxt_v) as i64;
            if (d2 as f64) + d_pen < -EPS {
                routes[ru].drain(pu..=pu + 1);
                routes[rv].splice((pv + 1)..(pv + 1), [u, x]);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
            // M3: (x, u) after v
            let d3 = rem + inst.d(v, x) as i64 + inst.d(u, nxt_v) as i64 - inst.d(v, nxt_v) as i64;
            if (d3 as f64) + d_pen < -EPS {
                routes[ru].drain(pu..=pu + 1);
                routes[rv].splice((pv + 1)..(pv + 1), [x, u]);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M4: Swap u and v (1-1 inter-route).
        {
            let d_dist = (inst.d(pre_u, v) as i64
                + inst.d(v, nxt_u) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(u, nxt_u) as i64)
                + (inst.d(pre_v, u) as i64
                    + inst.d(u, nxt_v) as i64
                    - inst.d(pre_v, v) as i64
                    - inst.d(v, nxt_v) as i64);
            let d_pen = cap_pen(load_u - du + dv, cap, pen_cap)
                + cap_pen(load_v - dv + du, cap, pen_cap)
                - base_pen;
            if (d_dist as f64) + d_pen < -EPS {
                routes[ru][pu] = v;
                routes[rv][pv] = u;
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M5: Swap (u, x) and v (2-1 inter-route).
        if pu + 1 < routes[ru].len() {
            let x = routes[ru][pu + 1];
            let dx = inst.demands[x] as i64;
            let nxt_x = next_node(&routes[ru], pu + 1);
            let d_pen = cap_pen(load_u - du - dx + dv, cap, pen_cap)
                + cap_pen(load_v - dv + du + dx, cap, pen_cap)
                - base_pen;
            let d_dist = (inst.d(pre_u, v) as i64 + inst.d(v, nxt_x) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(x, nxt_x) as i64)
                + (inst.d(pre_v, u) as i64
                    + inst.d(x, nxt_v) as i64
                    - inst.d(pre_v, v) as i64
                    - inst.d(v, nxt_v) as i64);
            if (d_dist as f64) + d_pen < -EPS {
                routes[ru].splice(pu..=pu + 1, [v]);
                routes[rv].splice(pv..=pv, [u, x]);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M6: Swap (u, x) and (v, y) (2-2 inter-route).
        if pu + 1 < routes[ru].len() && pv + 1 < routes[rv].len() {
            let x = routes[ru][pu + 1];
            let y = routes[rv][pv + 1];
            let dx = inst.demands[x] as i64;
            let dy = inst.demands[y] as i64;
            let nxt_x = next_node(&routes[ru], pu + 1);
            let nxt_y = next_node(&routes[rv], pv + 1);
            let d_pen = cap_pen(load_u - du - dx + dv + dy, cap, pen_cap)
                + cap_pen(load_v - dv - dy + du + dx, cap, pen_cap)
                - base_pen;
            let d_dist = (inst.d(pre_u, v) as i64
                + inst.d(y, nxt_x) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(x, nxt_x) as i64)
                + (inst.d(pre_v, u) as i64
                    + inst.d(x, nxt_y) as i64
                    - inst.d(pre_v, v) as i64
                    - inst.d(y, nxt_y) as i64);
            if (d_dist as f64) + d_pen < -EPS {
                routes[ru][pu] = v;
                routes[ru][pu + 1] = y;
                routes[rv][pv] = u;
                routes[rv][pv + 1] = x;
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M8: Inter-route 2-opt* (swap tails after u and after v).
        {
            let pref_u = self.route_prefix_load[ru][pu + 1];
            let pref_v = self.route_prefix_load[rv][pv + 1];
            let tail_u = load_u - pref_u;
            let tail_v = load_v - pref_v;
            let d_dist = inst.d(u, nxt_v) as i64 + inst.d(v, nxt_u) as i64
                - inst.d(u, nxt_u) as i64
                - inst.d(v, nxt_v) as i64;
            let d_pen = cap_pen(pref_u + tail_v, cap, pen_cap)
                + cap_pen(pref_v + tail_u, cap, pen_cap)
                - base_pen;
            if (d_dist as f64) + d_pen < -EPS {
                let mut t_u: Vec<usize> = routes[ru].drain((pu + 1)..).collect();
                let mut t_v: Vec<usize> = routes[rv].drain((pv + 1)..).collect();
                routes[ru].append(&mut t_v);
                routes[rv].append(&mut t_u);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        // M9: Inter-route 2-opt* reversed (prefix_u + rev(prefix_v) and rev(tail_u) + tail_v).
        {
            let pref_u = self.route_prefix_load[ru][pu + 1];
            let pref_v = self.route_prefix_load[rv][pv + 1];
            let tail_u = load_u - pref_u;
            let tail_v = load_v - pref_v;
            let d_dist = inst.d(u, v) as i64 + inst.d(nxt_u, nxt_v) as i64
                - inst.d(u, nxt_u) as i64
                - inst.d(v, nxt_v) as i64;
            let d_pen = cap_pen(pref_u + pref_v, cap, pen_cap)
                + cap_pen(tail_u + tail_v, cap, pen_cap)
                - base_pen;
            if (d_dist as f64) + d_pen < -EPS {
                let mut t_u: Vec<usize> = routes[ru].drain((pu + 1)..).collect();
                let mut p_v: Vec<usize> = routes[rv].drain(..=pv).collect();
                p_v.reverse();
                routes[ru].append(&mut p_v);
                t_u.reverse();
                let rest_v = std::mem::take(&mut routes[rv]);
                routes[rv] = t_u;
                routes[rv].extend(rest_v);
                self.sync_route(inst, routes, ru);
                self.sync_route(inst, routes, rv);
                return true;
            }
        }

        false
    }

    /// Intra-route moves: M7 (2-opt), M1 (relocate u after v), M4 (swap u and v).
    fn try_intra_route(
        &mut self,
        inst: &CvrpInstance,
        routes: &mut [Vec<usize>],
        r: usize,
        pu: usize,
        pv: usize,
    ) -> bool {
        let len = routes[r].len();
        if len < 2 || pu == pv {
            return false;
        }
        let u = routes[r][pu];
        let v = routes[r][pv];

        // M7: Intra-route 2-opt (if pu < pv, reverse (pu+1..=pv)).
        if pu < pv {
            let nxt_u = routes[r][pu + 1];
            let nxt_v = next_node(&routes[r], pv);
            let delta = inst.d(u, v) as i64 + inst.d(nxt_u, nxt_v) as i64
                - inst.d(u, nxt_u) as i64
                - inst.d(v, nxt_v) as i64;
            if delta < 0 {
                routes[r][(pu + 1)..=pv].reverse();
                self.sync_route(inst, routes, r);
                return true;
            }
        }

        // M1: Intra-route relocate u after v (skip if already right after v).
        if pu != pv + 1 {
            let pre_u = prev_node(&routes[r], pu);
            let nxt_u = next_node(&routes[r], pu);
            let nxt_v = next_node(&routes[r], pv);
            let delta = (inst.d(pre_u, nxt_u) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(u, nxt_u) as i64)
                + (inst.d(v, u) as i64 + inst.d(u, nxt_v) as i64 - inst.d(v, nxt_v) as i64);
            if delta < 0 {
                routes[r].remove(pu);
                let ins = if pu < pv { pv } else { pv + 1 };
                routes[r].insert(ins, u);
                self.sync_route(inst, routes, r);
                return true;
            }
        }

        // M4: Intra-route swap u and v (non-adjacent; adjacent is covered by 2-opt/relocate).
        if pu.abs_diff(pv) > 1 {
            let pre_u = prev_node(&routes[r], pu);
            let nxt_u = next_node(&routes[r], pu);
            let pre_v = prev_node(&routes[r], pv);
            let nxt_v = next_node(&routes[r], pv);
            let delta = (inst.d(pre_u, v) as i64
                + inst.d(v, nxt_u) as i64
                - inst.d(pre_u, u) as i64
                - inst.d(u, nxt_u) as i64)
                + (inst.d(pre_v, u) as i64
                    + inst.d(u, nxt_v) as i64
                    - inst.d(pre_v, v) as i64
                    - inst.d(v, nxt_v) as i64);
            if delta < 0 {
                routes[r].swap(pu, pv);
                self.sync_route(inst, routes, r);
                return true;
            }
        }

        // M2/M3: Intra-route Or-opt-2 — relocate segment (u, x) or (x, u) after v.
        if pu + 1 < len && pv != pu && pv != pu + 1 && pu != pv + 1 {
            let x = routes[r][pu + 1];
            let pre_u = prev_node(&routes[r], pu);
            let nxt_x = next_node(&routes[r], pu + 1);
            let nxt_v = next_node(&routes[r], pv);
            let rem =
                inst.d(pre_u, nxt_x) as i64 - inst.d(pre_u, u) as i64 - inst.d(x, nxt_x) as i64;
            let d2 = rem + inst.d(v, u) as i64 + inst.d(x, nxt_v) as i64 - inst.d(v, nxt_v) as i64;
            if d2 < 0 {
                routes[r].drain(pu..=pu + 1);
                let ins = if pu < pv { pv - 1 } else { pv + 1 };
                routes[r].splice(ins..ins, [u, x]);
                self.sync_route(inst, routes, r);
                return true;
            }
            let d3 = rem + inst.d(v, x) as i64 + inst.d(u, nxt_v) as i64 - inst.d(v, nxt_v) as i64;
            if d3 < 0 {
                routes[r].drain(pu..=pu + 1);
                let ins = if pu < pv { pv - 1 } else { pv + 1 };
                routes[r].splice(ins..ins, [x, u]);
                self.sync_route(inst, routes, r);
                return true;
            }
        }

        false
    }

    /// SWAP* neighborhood (Vidal 2022): for every pair of non-empty routes `(r1, r2)`,
    /// precomputes top-3 insertion positions of each `u in r1` into `r2` and each `v in r2` into
    /// `r1`, then evaluates all `(u, v)` best-insertion swaps in O(1) each.
    fn try_swap_star(
        &mut self,
        inst: &CvrpInstance,
        routes: &mut [Vec<usize>],
        pen_cap: f64,
        prev_ss_clock: u64,
    ) -> bool {
        let nr = routes.len();
        let cap = inst.capacity as i64;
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

        // Exact minimum circular arc per route (handles ±π wrap-around cleanly).
        let use_sectors = n_active > 12;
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
                if use_sectors && !self.ss_sectors[r1].overlaps(self.ss_sectors[r2], 0.15) {
                    continue;
                }
                let len1 = routes[r1].len();
                let len2 = routes[r2].len();
                let load1 = self.route_load[r1];
                let load2 = self.route_load[r2];
                let base_pen = cap_pen(load1, cap, pen_cap) + cap_pen(load2, cap, pen_cap);

                self.ss_rem_r1.clear();
                for p in 0..len1 {
                    let u = routes[r1][p];
                    let pre = prev_node(&routes[r1], p);
                    let nxt = next_node(&routes[r1], p);
                    self.ss_rem_r1.push(
                        inst.d(pre, nxt) as i64 - inst.d(pre, u) as i64 - inst.d(u, nxt) as i64,
                    );
                }
                self.ss_rem_r2.clear();
                for p in 0..len2 {
                    let v = routes[r2][p];
                    let pre = prev_node(&routes[r2], p);
                    let nxt = next_node(&routes[r2], p);
                    self.ss_rem_r2.push(
                        inst.d(pre, nxt) as i64 - inst.d(pre, v) as i64 - inst.d(v, nxt) as i64,
                    );
                }

                // Top-3 insertion positions of each u in r1 into r2.
                self.ss_best_u_in_r2.clear();
                self.ss_best_u_in_r2.resize(len1, Top3Insert::default());
                for (pu, &u) in routes[r1].iter().enumerate() {
                    for k in 0..=len2 {
                        let a = if k == 0 { 0 } else { routes[r2][k - 1] };
                        let b = if k == len2 { 0 } else { routes[r2][k] };
                        let c = inst.d(a, u) as i64 + inst.d(u, b) as i64 - inst.d(a, b) as i64;
                        self.ss_best_u_in_r2[pu].push(c, k);
                    }
                }

                self.ss_best_v_in_r1.clear();
                self.ss_best_v_in_r1.resize(len2, Top3Insert::default());
                for (pv, &v) in routes[r2].iter().enumerate() {
                    for k in 0..=len1 {
                        let a = if k == 0 { 0 } else { routes[r1][k - 1] };
                        let b = if k == len1 { 0 } else { routes[r1][k] };
                        let c = inst.d(a, v) as i64 + inst.d(v, b) as i64 - inst.d(a, b) as i64;
                        self.ss_best_v_in_r1[pv].push(c, k);
                    }
                }

                // Find best improving (pu, pv) SWAP* pair.
                let mut best_delta = -EPS;
                let mut best_move: Option<(usize, usize, usize, usize)> = None;

                for pu in 0..len1 {
                    let u = routes[r1][pu];
                    let du = inst.demands[u] as i64;
                    let pre_u = prev_node(&routes[r1], pu);
                    let nxt_u = next_node(&routes[r1], pu);
                    let t3_u = self.ss_best_u_in_r2[pu];
                    let rem_u = self.ss_rem_r1[pu];

                    for pv in 0..len2 {
                        let v = routes[r2][pv];
                        let dv = inst.demands[v] as i64;
                        let d_pen = cap_pen(load1 - du + dv, cap, pen_cap)
                            + cap_pen(load2 - dv + du, cap, pen_cap)
                            - base_pen;

                        // Best insertion of u into r2 \ {v}.
                        let pre_v = prev_node(&routes[r2], pv);
                        let nxt_v = next_node(&routes[r2], pv);
                        let mut ins_u_cost = inst.d(pre_v, u) as i64
                            + inst.d(u, nxt_v) as i64
                            - inst.d(pre_v, nxt_v) as i64;
                        let mut ins_u_pos = pv;
                        for s in 0..3 {
                            let k = t3_u.idx[s];
                            if k != pv && k != pv + 1 {
                                if t3_u.cost[s] < ins_u_cost {
                                    ins_u_cost = t3_u.cost[s];
                                    ins_u_pos = k;
                                }
                                break;
                            }
                        }

                        // Best insertion of v into r1 \ {u}.
                        let t3_v = self.ss_best_v_in_r1[pv];
                        let mut ins_v_cost = inst.d(pre_u, v) as i64
                            + inst.d(v, nxt_u) as i64
                            - inst.d(pre_u, nxt_u) as i64;
                        let mut ins_v_pos = pu;
                        for s in 0..3 {
                            let k = t3_v.idx[s];
                            if k != pu && k != pu + 1 {
                                if t3_v.cost[s] < ins_v_cost {
                                    ins_v_cost = t3_v.cost[s];
                                    ins_v_pos = k;
                                }
                                break;
                            }
                        }

                        let delta =
                            (rem_u + self.ss_rem_r2[pv] + ins_u_cost + ins_v_cost) as f64 + d_pen;
                        if delta < best_delta {
                            best_delta = delta;
                            best_move = Some((pu, pv, ins_u_pos, ins_v_pos));
                        }
                    }
                }

                if let Some((pu, pv, ins_u_pos, ins_v_pos)) = best_move {
                    let u = routes[r1][pu];
                    let v = routes[r2][pv];
                    routes[r1].remove(pu);
                    let adj_v = if ins_v_pos > pu {
                        ins_v_pos - 1
                    } else {
                        ins_v_pos
                    };
                    routes[r1].insert(adj_v, v);
                    routes[r2].remove(pv);
                    let adj_u = if ins_u_pos > pv {
                        ins_u_pos - 1
                    } else {
                        ins_u_pos
                    };
                    routes[r2].insert(adj_u, u);
                    self.sync_route(inst, routes, r1);
                    self.sync_route(inst, routes, r2);
                    return true;
                }
            }
        }
        false
    }
}
