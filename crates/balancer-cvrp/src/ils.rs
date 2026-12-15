use crate::hgs::{CvrpSolution, HgsConfig};
use crate::instance::CvrpInstance;
use std::collections::HashMap;
use std::time::Instant;

/// Fast xorshift64* PRNG (deterministic, zero-dependency).
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1) ^ 0x9E37_79B9_7F4A_7C15)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn gen_range(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
    #[inline]
    fn gen_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Precomputed sparse neighbor distances `corr_dist[u][i] == inst.d_i64(u, inst.correlated[u][i])`,
/// depot distances `d_depot[u] == inst.d_i64(0, u)`, and minimum customer-neighbor distance
/// `min_cust_dist[u]` (since `inst.correlated[u]` is alpha-ordered, not Euclidean-ordered).
struct SparseCache {
    d_depot: Vec<i64>,
    corr_dist: Vec<Vec<i64>>,
    min_cust_dist: Vec<i64>,
}

impl SparseCache {
    fn build(inst: &CvrpInstance) -> Self {
        let n = inst.num_nodes;
        let mut d_depot = vec![0i64; n];
        let mut corr_dist = vec![Vec::new(); n];
        let mut min_cust_dist = vec![1i64; n];
        for u in 1..n {
            d_depot[u] = inst.d_i64(0, u);
            let cd: Vec<i64> = inst
                .correlated[u]
                .iter()
                .map(|&v| inst.d_i64(u, v))
                .collect();
            min_cust_dist[u] = cd.iter().copied().min().unwrap_or(1).max(1);
            corr_dist[u] = cd;
        }
        Self {
            d_depot,
            corr_dist,
            min_cust_dist,
        }
    }

    #[inline]
    fn dist(&self, inst: &CvrpInstance, u: usize, v: usize) -> i64 {
        if u == 0 {
            self.d_depot[v]
        } else if v == 0 {
            self.d_depot[u]
        } else {
            inst.d_i64(u, v)
        }
    }
}

#[inline]
fn route_overload(load: i64, cap: i64) -> i64 {
    (load - cap).max(0)
}

/// Compact flat doubly-linked CVRP state with:
/// - cached consecutive edge distances (`d_prev`, `d_next`) in `i64` to avoid repeated `sqrt` and overflow
/// - `cum_load` in `i64` for O(1) inter-route 2-opt* feasibility checks
/// - `pos` for O(1) intra-route ordering checks
/// - exact `total_overload` and `active_routes` maintained in O(1)
/// - O(|touched routes|) zero-allocation delta-snapshot rollback
#[derive(Clone)]
struct IlsState {
    prev: Vec<usize>,
    next: Vec<usize>,
    d_prev: Vec<i64>,
    d_next: Vec<i64>,
    route_of: Vec<usize>,
    cum_load: Vec<i64>,
    pos: Vec<u32>,
    r_head: Vec<usize>,
    r_tail: Vec<usize>,
    r_load: Vec<i64>,
    r_len: Vec<usize>,
    r_cost: Vec<i64>,
    free_routes: Vec<usize>,
    total_cost: i64,
    total_overload: i64,
    active_routes: usize,
}

/// Zero-allocation flat undo log storing only routes modified during the current iteration.
struct UndoLog {
    saved_stamp: Vec<u32>,
    stamp: u32,
    /// `(route_id, node_slice_start, node_slice_len, load, cost)`
    saved_meta: Vec<(usize, usize, usize, i64, i64)>,
    saved_nodes: Vec<usize>,
    orig_total_cost: i64,
    orig_total_overload: i64,
    orig_active_routes: usize,
    orig_num_routes: usize,
    orig_free: Vec<usize>,
    active: bool,
}

impl UndoLog {
    fn new(cap_routes: usize) -> Self {
        Self {
            saved_stamp: vec![0; cap_routes],
            stamp: 0,
            saved_meta: Vec::with_capacity(64),
            saved_nodes: Vec::with_capacity(512),
            orig_total_cost: 0,
            orig_total_overload: 0,
            orig_active_routes: 0,
            orig_num_routes: 0,
            orig_free: Vec::with_capacity(64),
            active: false,
        }
    }

    #[inline]
    fn begin(&mut self, st: &IlsState) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.saved_stamp.fill(0);
            self.stamp = 1;
        }
        if self.saved_stamp.len() < st.r_head.len() {
            self.saved_stamp.resize(st.r_head.len(), 0);
        }
        self.saved_meta.clear();
        self.saved_nodes.clear();
        self.orig_total_cost = st.total_cost;
        self.orig_total_overload = st.total_overload;
        self.orig_active_routes = st.active_routes;
        self.orig_num_routes = st.r_head.len();
        self.orig_free.clear();
        self.orig_free.extend_from_slice(&st.free_routes);
        self.active = true;
    }

    #[inline]
    fn touch(&mut self, st: &IlsState, r: usize) {
        if !self.active || r >= self.orig_num_routes {
            return;
        }
        if self.saved_stamp[r] == self.stamp {
            return;
        }
        self.saved_stamp[r] = self.stamp;
        let start = self.saved_nodes.len();
        let mut cur = st.r_head[r];
        while cur != 0 {
            self.saved_nodes.push(cur);
            cur = st.next[cur];
        }
        let len = self.saved_nodes.len() - start;
        self.saved_meta
            .push((r, start, len, st.r_load[r], st.r_cost[r]));
    }

    fn rollback(&mut self, inst: &CvrpInstance, cache: &SparseCache, st: &mut IlsState) {
        self.active = false;
        st.r_head.truncate(self.orig_num_routes);
        st.r_tail.truncate(self.orig_num_routes);
        st.r_load.truncate(self.orig_num_routes);
        st.r_len.truncate(self.orig_num_routes);
        st.r_cost.truncate(self.orig_num_routes);

        for &(r, start, len, load, cost) in &self.saved_meta {
            st.r_load[r] = load;
            st.r_cost[r] = cost;
            st.r_len[r] = len;
            if len == 0 {
                st.r_head[r] = 0;
                st.r_tail[r] = 0;
            } else {
                let nodes = &self.saved_nodes[start..start + len];
                st.r_head[r] = nodes[0];
                st.r_tail[r] = nodes[len - 1];
                let mut cum = 0i64;
                for i in 0..len {
                    let u = nodes[i];
                    let p = if i == 0 { 0 } else { nodes[i - 1] };
                    let nx = if i + 1 == len { 0 } else { nodes[i + 1] };
                    cum += inst.demands[u] as i64;
                    st.route_of[u] = r;
                    st.cum_load[u] = cum;
                    st.pos[u] = i as u32;
                    st.prev[u] = p;
                    st.next[u] = nx;
                    st.d_prev[u] = cache.dist(inst, p, u);
                    st.d_next[u] = cache.dist(inst, u, nx);
                }
            }
        }
        st.total_cost = self.orig_total_cost;
        st.total_overload = self.orig_total_overload;
        st.active_routes = self.orig_active_routes;
        st.free_routes.clear();
        st.free_routes.extend_from_slice(&self.orig_free);
    }

    #[inline]
    fn commit(&mut self) {
        self.active = false;
    }
}

impl IlsState {
    fn new_singletons(inst: &CvrpInstance, cache: &SparseCache) -> Self {
        let n = inst.num_nodes;
        let m = n.saturating_sub(1);
        let cap = inst.capacity as i64;
        let mut prev = vec![0; n];
        let mut next = vec![0; n];
        let mut d_prev = vec![0i64; n];
        let mut d_next = vec![0i64; n];
        let mut route_of = vec![0; n];
        let mut cum_load = vec![0i64; n];
        let pos = vec![0u32; n];
        let mut r_head = Vec::with_capacity(m);
        let mut r_tail = Vec::with_capacity(m);
        let mut r_load = Vec::with_capacity(m);
        let mut r_len = Vec::with_capacity(m);
        let mut r_cost = Vec::with_capacity(m);
        let mut total_cost = 0i64;
        let mut total_overload = 0i64;

        for u in 1..n {
            let r = u - 1;
            let d0 = cache.d_depot[u];
            let dem = inst.demands[u] as i64;
            prev[u] = 0;
            next[u] = 0;
            d_prev[u] = d0;
            d_next[u] = d0;
            route_of[u] = r;
            cum_load[u] = dem;
            r_head.push(u);
            r_tail.push(u);
            r_load.push(dem);
            r_len.push(1);
            let c = 2 * d0;
            r_cost.push(c);
            total_cost += c;
            total_overload += route_overload(dem, cap);
        }

        Self {
            prev,
            next,
            d_prev,
            d_next,
            route_of,
            cum_load,
            pos,
            r_head,
            r_tail,
            r_load,
            r_len,
            r_cost,
            free_routes: Vec::new(),
            total_cost,
            total_overload,
            active_routes: m,
        }
    }

    #[inline]
    fn recompute_route_meta(&mut self, inst: &CvrpInstance, cache: &SparseCache, r: usize) {
        let mut cur = self.r_head[r];
        let mut prev_n = 0usize;
        let mut cum = 0i64;
        let mut idx = 0u32;
        let mut cost = 0i64;
        while cur != 0 {
            let dp = cache.dist(inst, prev_n, cur);
            self.d_prev[cur] = dp;
            if prev_n != 0 {
                self.d_next[prev_n] = dp;
            }
            cost += dp;
            cum += inst.demands[cur] as i64;
            self.cum_load[cur] = cum;
            self.pos[cur] = idx;
            self.route_of[cur] = r;
            idx = idx.saturating_add(1);
            prev_n = cur;
            cur = self.next[cur];
        }
        if prev_n != 0 {
            let d_end = cache.d_depot[prev_n];
            self.d_next[prev_n] = d_end;
            cost += d_end;
        }
        self.r_tail[r] = prev_n;
        self.r_load[r] = cum;
        self.r_len[r] = idx as usize;
        self.r_cost[r] = cost;
    }

    fn alloc_route(&mut self, undo: &mut UndoLog) -> usize {
        while let Some(r) = self.free_routes.pop() {
            if r < self.r_head.len() && self.r_len[r] == 0 {
                undo.touch(self, r);
                return r;
            }
        }
        let r = self.r_head.len();
        self.r_head.push(0);
        self.r_tail.push(0);
        self.r_load.push(0);
        self.r_len.push(0);
        self.r_cost.push(0);
        r
    }

    /// Removes customer `u` from its current route and returns `(old_prev, old_next, old_route)`.
    #[inline]
    fn remove_node(
        &mut self,
        inst: &CvrpInstance,
        cache: &SparseCache,
        u: usize,
        undo: &mut UndoLog,
    ) -> (usize, usize, usize) {
        let r = self.route_of[u];
        undo.touch(self, r);
        let p = self.prev[u];
        let nx = self.next[u];
        let d_pnx = if p == 0 && nx == 0 {
            0
        } else {
            cache.dist(inst, p, nx)
        };
        let delta = d_pnx - self.d_prev[u] - self.d_next[u];

        if p == 0 {
            self.r_head[r] = nx;
        } else {
            self.next[p] = nx;
            self.d_next[p] = d_pnx;
        }
        if nx == 0 {
            self.r_tail[r] = p;
        } else {
            self.prev[nx] = p;
            self.d_prev[nx] = d_pnx;
        }
        self.prev[u] = 0;
        self.next[u] = 0;
        let cap = inst.capacity as i64;
        let dem_u = inst.demands[u] as i64;
        let old_ov = route_overload(self.r_load[r], cap);
        self.r_load[r] -= dem_u;
        let new_ov = route_overload(self.r_load[r], cap);
        self.total_overload += new_ov - old_ov;
        self.r_len[r] -= 1;
        self.r_cost[r] += delta;
        self.total_cost += delta;
        if self.r_len[r] == 0 {
            self.r_cost[r] = 0;
            self.active_routes -= 1;
            self.free_routes.push(r);
        } else {
            let mut cur = nx;
            while cur != 0 {
                self.cum_load[cur] -= dem_u;
                self.pos[cur] = self.pos[cur].saturating_sub(1);
                cur = self.next[cur];
            }
        }
        (p, nx, r)
    }

    /// Inserts customer `u` into route `r` immediately after `after` (`after == 0` inserts at head).
    #[inline]
    fn insert_after(
        &mut self,
        inst: &CvrpInstance,
        cache: &SparseCache,
        u: usize,
        r: usize,
        after: usize,
        undo: &mut UndoLog,
    ) {
        undo.touch(self, r);
        let nx = if after == 0 {
            self.r_head[r]
        } else {
            self.next[after]
        };
        let d_au = cache.dist(inst, after, u);
        let d_unx = cache.dist(inst, u, nx);
        let d_anx = if after == 0 && nx == 0 {
            0
        } else if after == 0 {
            self.d_prev[nx]
        } else {
            self.d_next[after]
        };
        let delta = d_au + d_unx - d_anx;

        self.prev[u] = after;
        self.next[u] = nx;
        self.d_prev[u] = d_au;
        self.d_next[u] = d_unx;
        self.route_of[u] = r;
        if after == 0 {
            self.r_head[r] = u;
        } else {
            self.next[after] = u;
            self.d_next[after] = d_au;
        }
        if nx == 0 {
            self.r_tail[r] = u;
        } else {
            self.prev[nx] = u;
            self.d_prev[nx] = d_unx;
        }
        let cap = inst.capacity as i64;
        let dem_u = inst.demands[u] as i64;
        let old_ov = route_overload(self.r_load[r], cap);
        self.r_load[r] += dem_u;
        let new_ov = route_overload(self.r_load[r], cap);
        self.total_overload += new_ov - old_ov;
        if self.r_len[r] == 0 {
            self.active_routes += 1;
        }
        self.r_len[r] += 1;
        self.r_cost[r] += delta;
        self.total_cost += delta;

        let (base_load, base_pos) = if after == 0 {
            (0i64, 0u32)
        } else {
            (self.cum_load[after], self.pos[after].saturating_add(1))
        };
        self.cum_load[u] = base_load + dem_u;
        self.pos[u] = base_pos;
        let mut cur = nx;
        let mut p_idx = base_pos.saturating_add(1);
        while cur != 0 {
            self.cum_load[cur] += dem_u;
            self.pos[cur] = p_idx;
            p_idx = p_idx.saturating_add(1);
            cur = self.next[cur];
        }
    }

    fn reverse_route(
        &mut self,
        inst: &CvrpInstance,
        cache: &SparseCache,
        r: usize,
        undo: &mut UndoLog,
    ) {
        undo.touch(self, r);
        let mut cur = self.r_head[r];
        let old_head = cur;
        let old_tail = self.r_tail[r];
        while cur != 0 {
            let nx = self.next[cur];
            std::mem::swap(&mut self.next[cur], &mut self.prev[cur]);
            std::mem::swap(&mut self.d_next[cur], &mut self.d_prev[cur]);
            cur = nx;
        }
        self.r_head[r] = old_tail;
        self.r_tail[r] = old_head;
        self.recompute_route_meta(inst, cache, r);
    }

    /// Fast O(N log N) parallel Clarke-Wright savings using sparse KD-tree neighbors.
    fn init_clarke_wright(inst: &CvrpInstance, cache: &SparseCache, lambda: f64) -> Self {
        let mut st = Self::new_singletons(inst, cache);
        let mut dummy_undo = UndoLog::new(0);
        let n = inst.num_nodes;
        let cap = inst.capacity as i64;
        let mut savings: Vec<(i64, usize, usize, i64)> = Vec::with_capacity(n * 24);

        for u in 1..n {
            let du0 = cache.d_depot[u];
            let corr = &inst.correlated[u];
            let cdist = &cache.corr_dist[u];
            for idx in 0..corr.len() {
                let v = corr[idx];
                if u < v {
                    let duv = cdist[idx];
                    let s = du0 + cache.d_depot[v] - ((lambda * duv as f64).round() as i64);
                    if s > 0 {
                        savings.push((s, u, v, duv));
                    }
                }
            }
        }
        savings.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));

        for &(_, u, v, duv) in &savings {
            let ru = st.route_of[u];
            let rv = st.route_of[v];
            if ru == rv || st.r_load[ru] + st.r_load[rv] > cap {
                continue;
            }
            let u_is_head = st.r_head[ru] == u;
            let u_is_tail = st.r_tail[ru] == u;
            let v_is_head = st.r_head[rv] == v;
            let v_is_tail = st.r_tail[rv] == v;
            if (!u_is_head && !u_is_tail) || (!v_is_head && !v_is_tail) {
                continue;
            }
            if u_is_head && !u_is_tail {
                st.reverse_route(inst, cache, ru, &mut dummy_undo);
            }
            if v_is_tail && !v_is_head {
                st.reverse_route(inst, cache, rv, &mut dummy_undo);
            }
            let delta = duv - cache.d_depot[u] - cache.d_depot[v];
            st.next[u] = v;
            st.d_next[u] = duv;
            st.prev[v] = u;
            st.d_prev[v] = duv;
            let base_load = st.r_load[ru];
            let mut p_idx = st.r_len[ru] as u32;
            let mut cur = v;
            while cur != 0 {
                st.route_of[cur] = ru;
                st.cum_load[cur] += base_load;
                st.pos[cur] = p_idx;
                p_idx = p_idx.saturating_add(1);
                cur = st.next[cur];
            }
            st.r_tail[ru] = st.r_tail[rv];
            st.r_load[ru] += st.r_load[rv];
            st.r_len[ru] += st.r_len[rv];
            st.r_cost[ru] += st.r_cost[rv] + delta;
            st.total_cost += delta;

            st.r_head[rv] = 0;
            st.r_tail[rv] = 0;
            st.r_load[rv] = 0;
            st.r_len[rv] = 0;
            st.r_cost[rv] = 0;
            st.active_routes -= 1;
            st.free_routes.push(rv);
        }
        st.compact_routes();
        st
    }

    /// Compacts route arrays so `r_head.len() == active_routes` and `free_routes` is empty.
    /// Eliminates O(N) `free_routes` memcpy in `UndoLog::begin/rollback` and halves `IlsState::clone()`.
    fn compact_routes(&mut self) {
        let mut new_r = 0usize;
        let old_len = self.r_head.len();
        for r in 0..old_len {
            if self.r_len[r] == 0 {
                continue;
            }
            if new_r != r {
                self.r_head[new_r] = self.r_head[r];
                self.r_tail[new_r] = self.r_tail[r];
                self.r_load[new_r] = self.r_load[r];
                self.r_len[new_r] = self.r_len[r];
                self.r_cost[new_r] = self.r_cost[r];
                let mut cur = self.r_head[new_r];
                while cur != 0 {
                    self.route_of[cur] = new_r;
                    cur = self.next[cur];
                }
            }
            new_r += 1;
        }
        self.r_head.truncate(new_r);
        self.r_tail.truncate(new_r);
        self.r_load.truncate(new_r);
        self.r_len.truncate(new_r);
        self.r_cost.truncate(new_r);
        self.free_routes.clear();
        self.active_routes = new_r;
    }

    fn to_routes(&self) -> Vec<Vec<usize>> {
        let mut out = Vec::new();
        for r in 0..self.r_head.len() {
            if self.r_len[r] == 0 {
                continue;
            }
            let mut route = Vec::with_capacity(self.r_len[r]);
            let mut cur = self.r_head[r];
            while cur != 0 {
                route.push(cur);
                cur = self.next[cur];
            }
            out.push(route);
        }
        out
    }
}

/// Dirty-frontier queue with O(1) generation-stamped reset (zero O(N) clears).
struct DirtyFrontier {
    stamp_arr: Vec<u32>,
    stamp: u32,
    queue: Vec<usize>,
    head: usize,
}

impl DirtyFrontier {
    fn new(n: usize) -> Self {
        Self {
            stamp_arr: vec![0; n],
            stamp: 0,
            queue: Vec::with_capacity(256),
            head: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.stamp_arr.fill(0);
            self.stamp = 1;
        }
        self.queue.clear();
        self.head = 0;
    }

    #[inline]
    fn push(&mut self, u: usize) {
        if u != 0 && self.stamp_arr[u] != self.stamp {
            self.stamp_arr[u] = self.stamp;
            self.queue.push(u);
        }
    }

    #[inline]
    fn mark_neighborhood(&mut self, st: &IlsState, u: usize) {
        if u == 0 {
            return;
        }
        self.push(u);
        self.push(st.prev[u]);
        self.push(st.next[u]);
    }

    #[inline]
    fn pop(&mut self) -> Option<usize> {
        if self.head < self.queue.len() {
            let u = self.queue[self.head];
            self.head += 1;
            self.stamp_arr[u] = 0;
            Some(u)
        } else {
            None
        }
    }
}

/// Executes intra-route 2-opt reversing segment `[a..=b]` where `pos[a] < pos[b]`.
#[allow(clippy::too_many_arguments)]
fn apply_intra_2opt(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    a: usize,
    b: usize,
    delta: i64,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
) {
    let r = st.route_of[a];
    undo.touch(st, r);
    let pa = st.prev[a];
    let nb = st.next[b];

    let mut cur = a;
    let mut prev_new = nb;
    while cur != nb {
        let nx = st.next[cur];
        st.next[cur] = prev_new;
        st.prev[cur] = nx;
        prev_new = cur;
        cur = nx;
    }
    st.prev[b] = pa;
    if pa == 0 {
        st.r_head[r] = b;
    } else {
        st.next[pa] = b;
    }
    st.next[a] = nb;
    if nb == 0 {
        st.r_tail[r] = a;
    } else {
        st.prev[nb] = a;
    }

    st.total_cost += delta;
    st.recompute_route_meta(inst, cache, r);
    frontier.mark_neighborhood(st, a);
    frontier.mark_neighborhood(st, b);
}

/// Executes inter-route 2-opt* (straight tail swap):
/// `ru`: `[..=u] + [next[v]..]`, `rv`: `[..=v] + [next[u]..]`.
fn apply_inter_2opt_star_straight(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    u: usize,
    v: usize,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
) {
    let ru = st.route_of[u];
    let rv = st.route_of[v];
    undo.touch(st, ru);
    undo.touch(st, rv);

    let nu = st.next[u];
    let nv = st.next[v];

    st.next[u] = nv;
    if nv != 0 {
        st.prev[nv] = u;
    }
    st.next[v] = nu;
    if nu != 0 {
        st.prev[nu] = v;
    }

    let cap = inst.capacity as i64;
    let old_sum = st.r_cost[ru] + st.r_cost[rv];
    let old_ov = route_overload(st.r_load[ru], cap) + route_overload(st.r_load[rv], cap);
    st.recompute_route_meta(inst, cache, ru);
    st.recompute_route_meta(inst, cache, rv);
    let new_ov = route_overload(st.r_load[ru], cap) + route_overload(st.r_load[rv], cap);
    st.total_overload += new_ov - old_ov;
    st.total_cost += (st.r_cost[ru] + st.r_cost[rv]) - old_sum;
    frontier.mark_neighborhood(st, u);
    frontier.mark_neighborhood(st, v);
    frontier.mark_neighborhood(st, nu);
    frontier.mark_neighborhood(st, nv);
}

/// Executes inter-route 2-opt* (reversed orientation):
/// `ru`: `[..=u] + rev([..=v])`, `rv`: `rev([next[u]..]) + [next[v]..]`.
fn apply_inter_2opt_star_reversed(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    u: usize,
    v: usize,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
) {
    let ru = st.route_of[u];
    let rv = st.route_of[v];
    undo.touch(st, ru);
    undo.touch(st, rv);

    let nu = st.next[u];
    let nv = st.next[v];
    let old_tail_u = st.r_tail[ru];

    // Reverse [head_v..=v]: v becomes first, head_v becomes last (attaches after u)
    let mut cur = v;
    let mut prev_new = u;
    while cur != 0 {
        let p = st.prev[cur];
        st.prev[cur] = prev_new;
        st.next[cur] = p;
        prev_new = cur;
        cur = p;
    }
    st.next[u] = v;

    // Reverse [nu..=old_tail_u]: old_tail_u becomes new head of rv, nu attaches before nv
    if nu == 0 {
        st.r_head[rv] = nv;
        if nv != 0 {
            st.prev[nv] = 0;
        }
    } else {
        let mut cur = nu;
        let mut next_new = nv;
        while cur != 0 {
            let nx = st.next[cur];
            st.next[cur] = next_new;
            st.prev[cur] = nx;
            next_new = cur;
            cur = nx;
        }
        st.r_head[rv] = old_tail_u;
        st.prev[old_tail_u] = 0;
        if nv != 0 {
            st.prev[nv] = nu;
        }
    }

    let cap = inst.capacity as i64;
    let old_sum = st.r_cost[ru] + st.r_cost[rv];
    let old_ov = route_overload(st.r_load[ru], cap) + route_overload(st.r_load[rv], cap);
    let old_rv_len = st.r_len[rv];
    st.recompute_route_meta(inst, cache, ru);
    st.recompute_route_meta(inst, cache, rv);
    let new_ov = route_overload(st.r_load[ru], cap) + route_overload(st.r_load[rv], cap);
    st.total_overload += new_ov - old_ov;
    if st.r_len[rv] == 0 {
        st.r_head[rv] = 0;
        st.r_tail[rv] = 0;
        st.r_cost[rv] = 0;
        if old_rv_len > 0 {
            st.active_routes -= 1;
        }
        st.free_routes.push(rv);
    }
    st.total_cost += (st.r_cost[ru] + st.r_cost[rv]) - old_sum;
    frontier.mark_neighborhood(st, u);
    frontier.mark_neighborhood(st, v);
    frontier.mark_neighborhood(st, nu);
    frontier.mark_neighborhood(st, nv);
}

#[inline]
fn obj_delta<const PENALIZED: bool>(dc: i64, dv: i64, pen: i64) -> i64 {
    if PENALIZED {
        256i64
            .saturating_mul(dc)
            .saturating_add(pen.saturating_mul(dv))
    } else {
        dc
    }
}

/// Dirty-frontier localized granular local search with zero-`sqrt` cached edge distances,
/// both 2-opt* orientations, and 2-step ejection chains (on the feasible fast path).
/// Monomorphized over `PENALIZED`: when `false`, LLVM compiles the exact strictly-feasible
/// fast path with zero overhead; when `true`, relaxes `<= cap` guards using exact `i64`
/// Lagrangian potential `256 * dC + pen * dV`.
#[allow(clippy::too_many_arguments)]
fn local_search_dirty<const PENALIZED: bool>(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    frontier: &mut DirtyFrontier,
    undo: &mut UndoLog,
    ls_gran: usize,
    pen: i64,
    max_moves: usize,
) {
    let cap = inst.capacity as i64;
    let mut moves_guard = 0usize;

    while let Some(u) = frontier.pop() {
        if moves_guard >= max_moves {
            break;
        }
        let corr = &inst.correlated[u];
        let cdist = &cache.corr_dist[u];
        let g = ls_gran.min(corr.len());

        // Hoist u's invariants outside the neighbor loop!
        let ru = st.route_of[u];
        let load_ru = st.r_load[ru];
        let ov_ru = if PENALIZED {
            route_overload(load_ru, cap)
        } else {
            0
        };
        let pu = st.prev[u];
        let nu = st.next[u];
        let du = inst.demands[u] as i64;
        let d_pu_u = st.d_prev[u];
        let d_u_nu = st.d_next[u];
        let d_pu_nu = if pu == 0 && nu == 0 {
            0
        } else {
            cache.dist(inst, pu, nu)
        };
        let rem_u = d_pu_nu - d_pu_u - d_u_nu;

        let (d_pair, nnu, rem_pair) = if nu != 0 {
            let nnu_v = st.next[nu];
            let d_pu_nnu = if pu == 0 && nnu_v == 0 {
                0
            } else {
                cache.dist(inst, pu, nnu_v)
            };
            (
                du + inst.demands[nu] as i64,
                nnu_v,
                d_pu_nnu - d_pu_u - st.d_next[nu],
            )
        } else {
            (0i64, 0, 0i64)
        };

        for idx in 0..g {
            let v = corr[idx];
            let duv = cdist[idx];
            let rv = st.route_of[v];
            let load_rv = st.r_load[rv];
            let ov_rv = if PENALIZED {
                route_overload(load_rv, cap)
            } else {
                0
            };
            let pv = st.prev[v];
            let nv = st.next[v];
            let dv = inst.demands[v] as i64;
            let d_pv_v = st.d_prev[v];
            let d_v_nv = st.d_next[v];

            // 1. Relocate u after v (exact bound skips sqrt when impossible)
            let reloc_dv = if PENALIZED && ru != rv {
                route_overload(load_ru - du, cap) + route_overload(load_rv + du, cap)
                    - ov_ru
                    - ov_rv
            } else {
                0
            };
            if nv != u && obj_delta::<PENALIZED>(rem_u + duv - d_v_nv, reloc_dv, pen) < 0 {
                let add_after_v = duv + cache.dist(inst, u, nv) - d_v_nv;
                let dc = rem_u + add_after_v;
                if obj_delta::<PENALIZED>(dc, reloc_dv, pen) < 0 {
                    if PENALIZED || ru == rv || load_rv + du <= cap {
                        let (op, on, _) = st.remove_node(inst, cache, u, undo);
                        st.insert_after(inst, cache, u, rv, v, undo);
                        frontier.mark_neighborhood(st, op);
                        frontier.mark_neighborhood(st, on);
                        frontier.mark_neighborhood(st, u);
                        frontier.mark_neighborhood(st, v);
                        moves_guard += 1;
                        break;
                    } else {
                        // 2-Step Ejection Chain (feasible fast path only): u wants to move ru -> rv
                        // (dc < 0), blocked only by capacity on rv. Try ejecting w from rv -> rz.
                        // Exclude w == v and w == nv: removing nv would share edge (v, nv) with
                        // inserting u after v and double-subtract d(v, nv).
                        let need = load_rv + du - cap;
                        let mut best_ej: Option<(usize, usize, usize, i64)> = None;
                        let mut w = st.r_head[rv];
                        while w != 0 {
                            let dw = inst.demands[w] as i64;
                            if dw >= need && w != v && w != nv {
                                let pw = st.prev[w];
                                let nw = st.next[w];
                                let rem_w = cache.dist(inst, pw, nw) - st.d_prev[w] - st.d_next[w];
                                let w_corr = &inst.correlated[w];
                                let w_cdist = &cache.corr_dist[w];
                                let wg = 8.min(w_corr.len());
                                for wi in 0..wg {
                                    let z = w_corr[wi];
                                    let rz = st.route_of[z];
                                    if rz == rv || z == u {
                                        continue;
                                    }
                                    let rz_load = if rz == ru {
                                        load_ru - du
                                    } else {
                                        st.r_load[rz]
                                    };
                                    if rz_load + dw <= cap {
                                        let nz = if rz == ru && st.next[z] == u {
                                            nu
                                        } else {
                                            st.next[z]
                                        };
                                        let d_z_nz = if rz == ru && st.next[z] == u {
                                            cache.dist(inst, z, nz)
                                        } else {
                                            st.d_next[z]
                                        };
                                        let lb = dc + rem_w + w_cdist[wi] - d_z_nz;
                                        if lb >= 0 {
                                            continue;
                                        }
                                        let add_w = w_cdist[wi] + cache.dist(inst, w, nz) - d_z_nz;
                                        let total_d = dc + rem_w + add_w;
                                        if total_d < 0
                                            && best_ej.is_none_or(|(_, _, _, bd)| total_d < bd)
                                        {
                                            best_ej = Some((w, rz, z, total_d));
                                        }
                                    }
                                }
                            }
                            w = st.next[w];
                        }
                        if let Some((w, rz, z, _)) = best_ej {
                            let (op_u, on_u, _) = st.remove_node(inst, cache, u, undo);
                            let (op_w, on_w, _) = st.remove_node(inst, cache, w, undo);
                            st.insert_after(inst, cache, u, rv, v, undo);
                            st.insert_after(inst, cache, w, rz, z, undo);
                            frontier.mark_neighborhood(st, op_u);
                            frontier.mark_neighborhood(st, on_u);
                            frontier.mark_neighborhood(st, op_w);
                            frontier.mark_neighborhood(st, on_w);
                            frontier.mark_neighborhood(st, u);
                            frontier.mark_neighborhood(st, w);
                            moves_guard += 1;
                            break;
                        }
                    }
                }
            }
            // Relocate u at head of rv (0 new sqrt calls!)
            if pv == 0 && (PENALIZED || ru == rv || load_rv + du <= cap) {
                let add_head = cache.d_depot[u] + duv - d_pv_v;
                if obj_delta::<PENALIZED>(rem_u + add_head, reloc_dv, pen) < 0 {
                    let (op, on, _) = st.remove_node(inst, cache, u, undo);
                    st.insert_after(inst, cache, u, rv, 0, undo);
                    frontier.mark_neighborhood(st, op);
                    frontier.mark_neighborhood(st, on);
                    frontier.mark_neighborhood(st, u);
                    frontier.mark_neighborhood(st, v);
                    moves_guard += 1;
                    break;
                }
            }

            // 2. Swap u and v (with exact incremental lower-bound exits to skip unnecessary sqrts)
            if PENALIZED || ru == rv || (load_ru - du + dv <= cap && load_rv - dv + du <= cap) {
                let swap_dv = if PENALIZED && ru != rv {
                    route_overload(load_ru - du + dv, cap) + route_overload(load_rv - dv + du, cap)
                        - ov_ru
                        - ov_rv
                } else {
                    0
                };
                let improved = if nu == v {
                    // Intra-route adjacent: swap_dv == 0
                    let budget = d_pu_u + d_v_nv;
                    let d1 = cache.dist(inst, pu, v);
                    d1 < budget && d1 + cache.dist(inst, u, nv) < budget
                } else if nv == u {
                    // Intra-route adjacent: swap_dv == 0
                    let budget = d_pv_v + d_u_nu;
                    let d1 = cache.dist(inst, pv, u);
                    d1 < budget && d1 + cache.dist(inst, v, nu) < budget
                } else {
                    let budget = d_pu_u + d_u_nu + d_pv_v + d_v_nv;
                    let d1 = cache.dist(inst, pu, v);
                    if obj_delta::<PENALIZED>(d1 - budget, swap_dv, pen) >= 0 {
                        false
                    } else {
                        let d12 = d1 + cache.dist(inst, pv, u);
                        if obj_delta::<PENALIZED>(d12 - budget, swap_dv, pen) >= 0 {
                            false
                        } else {
                            let d123 = d12 + cache.dist(inst, v, nu);
                            if obj_delta::<PENALIZED>(d123 - budget, swap_dv, pen) >= 0 {
                                false
                            } else {
                                let dc = d123 + cache.dist(inst, u, nv) - budget;
                                obj_delta::<PENALIZED>(dc, swap_dv, pen) < 0
                            }
                        }
                    }
                };
                if improved {
                    if nu == v {
                        st.remove_node(inst, cache, u, undo);
                        st.insert_after(inst, cache, u, ru, v, undo);
                    } else if nv == u {
                        st.remove_node(inst, cache, v, undo);
                        st.insert_after(inst, cache, v, ru, u, undo);
                    } else {
                        st.remove_node(inst, cache, u, undo);
                        st.remove_node(inst, cache, v, undo);
                        st.insert_after(inst, cache, v, ru, pu, undo);
                        st.insert_after(inst, cache, u, rv, pv, undo);
                    }
                    frontier.mark_neighborhood(st, u);
                    frontier.mark_neighborhood(st, v);
                    frontier.mark_neighborhood(st, pu);
                    frontier.mark_neighborhood(st, pv);
                    moves_guard += 1;
                    break;
                }
            }

            // 3. Or-opt-2: relocate pair (u, nu) after v (exact bound skips sqrt on impossible moves)
            if nu != 0
                && v != nu
                && nv != u
                && (PENALIZED || ru == rv || load_rv + d_pair <= cap)
            {
                let or2_dv = if PENALIZED && ru != rv {
                    route_overload(load_ru - d_pair, cap) + route_overload(load_rv + d_pair, cap)
                        - ov_ru
                        - ov_rv
                } else {
                    0
                };
                let fwd_obj =
                    if obj_delta::<PENALIZED>(rem_pair + duv - d_v_nv, or2_dv, pen) < 0 {
                        let dc = rem_pair + duv + cache.dist(inst, nu, nv) - d_v_nv;
                        obj_delta::<PENALIZED>(dc, or2_dv, pen)
                    } else {
                        0
                    };
                let rev_obj = if obj_delta::<PENALIZED>(rem_pair - d_v_nv, or2_dv, pen) < 0 {
                    let d_v_nu = cache.dist(inst, v, nu);
                    if obj_delta::<PENALIZED>(rem_pair + d_v_nu - d_v_nv, or2_dv, pen) < 0 {
                        let dc = rem_pair + d_v_nu + cache.dist(inst, u, nv) - d_v_nv;
                        obj_delta::<PENALIZED>(dc, or2_dv, pen)
                    } else {
                        0
                    }
                } else {
                    0
                };
                if fwd_obj < 0 || rev_obj < 0 {
                    let rev = rev_obj < fwd_obj;
                    let (op, _, _) = st.remove_node(inst, cache, u, undo);
                    let (_, on2, _) = st.remove_node(inst, cache, nu, undo);
                    if rev {
                        st.insert_after(inst, cache, nu, rv, v, undo);
                        st.insert_after(inst, cache, u, rv, nu, undo);
                    } else {
                        st.insert_after(inst, cache, u, rv, v, undo);
                        st.insert_after(inst, cache, nu, rv, u, undo);
                    }
                    frontier.mark_neighborhood(st, op);
                    frontier.mark_neighborhood(st, on2);
                    frontier.mark_neighborhood(st, u);
                    frontier.mark_neighborhood(st, nu);
                    frontier.mark_neighborhood(st, v);
                    moves_guard += 1;
                    break;
                }
            }

            // 4. Swap-2-1: swap (u, nu) with v (inter-route, checked on top-12 neighbors with early exit)
            if idx < 12
                && ru != rv
                && nu != 0
                && (PENALIZED || (load_ru - d_pair + dv <= cap && load_rv - dv + d_pair <= cap))
            {
                let s21_dv = if PENALIZED {
                    route_overload(load_ru - d_pair + dv, cap)
                        + route_overload(load_rv - dv + d_pair, cap)
                        - ov_ru
                        - ov_rv
                } else {
                    0
                };
                let budget = d_pu_u + st.d_next[nu] + d_pv_v + d_v_nv;
                let d_a = cache.dist(inst, pu, v);
                if obj_delta::<PENALIZED>(d_a - budget, s21_dv, pen) < 0 {
                    let d_ab = d_a + cache.dist(inst, v, nnu);
                    if obj_delta::<PENALIZED>(d_ab - budget, s21_dv, pen) < 0 {
                        let base = d_ab - budget;
                        let fwd_obj = obj_delta::<PENALIZED>(
                            base + cache.dist(inst, pv, u) + cache.dist(inst, nu, nv),
                            s21_dv,
                            pen,
                        );
                        let rev_obj = obj_delta::<PENALIZED>(
                            base + cache.dist(inst, pv, nu) + cache.dist(inst, u, nv),
                            s21_dv,
                            pen,
                        );
                        if fwd_obj < 0 || rev_obj < 0 {
                            let rev = rev_obj < fwd_obj;
                            st.remove_node(inst, cache, u, undo);
                            st.remove_node(inst, cache, nu, undo);
                            st.remove_node(inst, cache, v, undo);
                            st.insert_after(inst, cache, v, ru, pu, undo);
                            if rev {
                                st.insert_after(inst, cache, nu, rv, pv, undo);
                                st.insert_after(inst, cache, u, rv, nu, undo);
                            } else {
                                st.insert_after(inst, cache, u, rv, pv, undo);
                                st.insert_after(inst, cache, nu, rv, u, undo);
                            }
                            frontier.mark_neighborhood(st, u);
                            frontier.mark_neighborhood(st, nu);
                            frontier.mark_neighborhood(st, v);
                            moves_guard += 1;
                            break;
                        }
                    }
                }
            }

            // 5. Swap-2-2: swap (u, nu) with (v, nv) (inter-route, top-12 neighbors with early exit)
            if idx < 12 && ru != rv && nu != 0 && nv != 0 {
                let d_v2 = dv + inst.demands[nv] as i64;
                if PENALIZED || (load_ru - d_pair + d_v2 <= cap && load_rv - d_v2 + d_pair <= cap) {
                    let s22_dv = if PENALIZED {
                        route_overload(load_ru - d_pair + d_v2, cap)
                            + route_overload(load_rv - d_v2 + d_pair, cap)
                            - ov_ru
                            - ov_rv
                    } else {
                        0
                    };
                    let budget = d_pu_u + st.d_next[nu] + d_pv_v + st.d_next[nv];
                    let d1 = cache.dist(inst, pu, v);
                    if obj_delta::<PENALIZED>(d1 - budget, s22_dv, pen) < 0 {
                        let d12 = d1 + cache.dist(inst, pv, u);
                        if obj_delta::<PENALIZED>(d12 - budget, s22_dv, pen) < 0 {
                            let d123 = d12 + cache.dist(inst, nv, nnu);
                            if obj_delta::<PENALIZED>(d123 - budget, s22_dv, pen) < 0 {
                                let nnv = st.next[nv];
                                let dc = d123 + cache.dist(inst, nu, nnv) - budget;
                                if obj_delta::<PENALIZED>(dc, s22_dv, pen) < 0 {
                                    st.remove_node(inst, cache, u, undo);
                                    st.remove_node(inst, cache, nu, undo);
                                    st.remove_node(inst, cache, v, undo);
                                    st.remove_node(inst, cache, nv, undo);
                                    st.insert_after(inst, cache, v, ru, pu, undo);
                                    st.insert_after(inst, cache, nv, ru, v, undo);
                                    st.insert_after(inst, cache, u, rv, pv, undo);
                                    st.insert_after(inst, cache, nu, rv, u, undo);
                                    frontier.mark_neighborhood(st, u);
                                    frontier.mark_neighborhood(st, nu);
                                    frontier.mark_neighborhood(st, v);
                                    frontier.mark_neighborhood(st, nv);
                                    moves_guard += 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // 6. Intra-route 2-opt (exact bound: skip sqrt if duv >= d_u_nu + d_v_nv!)
            if ru == rv && nu != 0 && nu != v && st.pos[v] > st.pos[u] && duv < d_u_nu + d_v_nv {
                let delta = duv + cache.dist(inst, nu, nv) - d_u_nu - d_v_nv;
                if delta < 0 {
                    apply_intra_2opt(inst, cache, st, nu, v, delta, undo, frontier);
                    moves_guard += 1;
                    break;
                }
            }

            // 7. Inter-route 2-opt* (BOTH orientations with exact sqrt-skipping bounds!)
            if ru != rv {
                let load_u_head = st.cum_load[u];
                let load_u_tail = load_ru - load_u_head;
                let load_v_head = st.cum_load[v];
                let load_v_tail = load_rv - load_v_head;
                let edge_budget = d_u_nu + d_v_nv;

                // 7a. Straight cross: [..=u]+[nv..] and [..=v]+[nu..]
                if PENALIZED
                    || (load_u_head + load_v_tail <= cap && load_v_head + load_u_tail <= cap)
                {
                    let dv_s = if PENALIZED {
                        route_overload(load_u_head + load_v_tail, cap)
                            + route_overload(load_v_head + load_u_tail, cap)
                            - ov_ru
                            - ov_rv
                    } else {
                        0
                    };
                    let d1 = cache.dist(inst, u, nv);
                    if obj_delta::<PENALIZED>(d1 - edge_budget, dv_s, pen) < 0 {
                        let dc = d1 + cache.dist(inst, v, nu) - edge_budget;
                        if obj_delta::<PENALIZED>(dc, dv_s, pen) < 0 {
                            apply_inter_2opt_star_straight(inst, cache, st, u, v, undo, frontier);
                            moves_guard += 1;
                            break;
                        }
                    }
                }
                // 7b. Reversed cross: [..=u]+rev([..=v]) and rev([nu..])+[nv..]
                if PENALIZED
                    || (load_u_head + load_v_head <= cap && load_u_tail + load_v_tail <= cap)
                {
                    let dv_r = if PENALIZED {
                        route_overload(load_u_head + load_v_head, cap)
                            + route_overload(load_u_tail + load_v_tail, cap)
                            - ov_ru
                            - ov_rv
                    } else {
                        0
                    };
                    if obj_delta::<PENALIZED>(duv - edge_budget, dv_r, pen) < 0 {
                        let dc = duv + cache.dist(inst, nu, nv) - edge_budget;
                        if obj_delta::<PENALIZED>(dc, dv_r, pen) < 0 {
                            apply_inter_2opt_star_reversed(inst, cache, st, u, v, undo, frontier);
                            moves_guard += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Attempts to eliminate the smallest routes (by emptying all their customers into neighboring
/// routes) when doing so strictly reduces total cost.
/// Each planned insertion claims a distinct edge `(rn, after)` so edge deltas are disjoint and exact.
fn try_eliminate_small_routes(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
) {
    let cap = inst.capacity as i64;
    let num_r = st.r_head.len();
    for r in 0..num_r {
        if st.r_len[r] == 0 || st.r_len[r] > 3 {
            continue;
        }
        // Collect nodes in this small route
        let mut nodes = [0usize; 3];
        let mut k = 0usize;
        let mut cur = st.r_head[r];
        while cur != 0 && k < 3 {
            nodes[k] = cur;
            k += 1;
            cur = st.next[cur];
        }
        // Check if every node has a feasible insertion on a pairwise-disjoint edge `(rn, after)`
        // so `total_add` equals the exact post-insertion cost delta with no double-subtracted edges.
        let mut plan: [(usize, usize, usize); 3] = [(0, 0, 0); 3];
        let mut extra_load: [(usize, i64); 3] = [(0, 0); 3];
        let mut extra_len = 0usize;
        let mut total_add = 0i64;
        let mut all_ok = true;

        for &u in &nodes[..k] {
            let du = inst.demands[u] as i64;
            let mut best_d = i64::MAX;
            let mut best_p = (0usize, 0usize);
            let corr = &inst.correlated[u];
            let cdist = &cache.corr_dist[u];
            for idx in 0..corr.len() {
                let nb = corr[idx];
                let rn = st.route_of[nb];
                if rn == r || st.r_len[rn] == 0 {
                    continue;
                }
                let mut added = 0i64;
                for &(rr, l) in &extra_load[..extra_len] {
                    if rr == rn {
                        added += l;
                    }
                }
                if st.r_load[rn] + added + du > cap {
                    continue;
                }
                // Candidate 1: insert after `nb` (splits edge `(nb, next[nb])`).
                let after_used = plan[..extra_len]
                    .iter()
                    .any(|&(_, pr, pa)| pr == rn && pa == nb);
                if !after_used {
                    let nx = st.next[nb];
                    let d_after = cdist[idx] + cache.dist(inst, u, nx) - st.d_next[nb];
                    if d_after < best_d {
                        best_d = d_after;
                        best_p = (rn, nb);
                    }
                }
                // Candidate 2: insert before `nb` (splits edge `(prev[nb], nb)`).
                let p = st.prev[nb];
                let before_used = plan[..extra_len]
                    .iter()
                    .any(|&(_, pr, pa)| pr == rn && pa == p);
                if !before_used {
                    let d_before = cache.dist(inst, p, u) + cdist[idx] - st.d_prev[nb];
                    if d_before < best_d {
                        best_d = d_before;
                        best_p = (rn, p);
                    }
                }
            }
            if best_d == i64::MAX {
                all_ok = false;
                break;
            }
            total_add += best_d;
            extra_load[extra_len] = (best_p.0, du);
            plan[extra_len] = (u, best_p.0, best_p.1);
            extra_len += 1;
        }

        let old_r_cost = st.r_cost[r];
        if all_ok && total_add < old_r_cost {
            let old_total_cost = st.total_cost;
            for &(u, _, _) in &plan[..k] {
                st.remove_node(inst, cache, u, undo);
            }
            for &(u, rn, after) in &plan[..k] {
                st.insert_after(inst, cache, u, rn, after, undo);
                frontier.mark_neighborhood(st, u);
            }
            debug_assert_eq!(st.total_cost, old_total_cost + total_add - old_r_cost);
            debug_assert!(st.total_cost < old_total_cost);
        }
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Bounded deduplicated route pool and smooth set-partitioning dual solver (`L_tau(pi)`)
/// via warm-started Barzilai-Borwein gradient ascent.
/// Estimates customer dual prices `pi` and per-route reduced costs
/// `rc_r(pi) = c_r - sum_{u in r} pi_u` in O(nnz) to bias ruin seeding toward high-RC routes.
struct DualRoutePool {
    n: usize,
    max_routes: usize,
    max_nnz: usize,
    total_nnz: usize,
    routes: Vec<Vec<usize>>,
    costs: Vec<i64>,
    hashes: Vec<u64>,
    hash_to_idx: HashMap<u64, usize>,
    pi: Vec<f64>,
    pi_prev: Vec<f64>,
    pi_anchor: Vec<f64>,
    g: Vec<f64>,
    g_prev: Vec<f64>,
    has_duals: bool,
    hot_rc_custs: Vec<usize>,
    rc_scratch: Vec<(f64, usize)>,
    evict_cursor: usize,
}

impl DualRoutePool {
    fn new(n: usize, max_routes: usize, max_nnz: usize) -> Self {
        Self {
            n,
            max_routes,
            max_nnz,
            total_nnz: 0,
            routes: Vec::with_capacity(max_routes.min(1024)),
            costs: Vec::with_capacity(max_routes.min(1024)),
            hashes: Vec::with_capacity(max_routes.min(1024)),
            hash_to_idx: HashMap::with_capacity(max_routes.min(1024)),
            pi: vec![0.0; n],
            pi_prev: vec![0.0; n],
            pi_anchor: vec![0.0; n],
            g: vec![0.0; n],
            g_prev: vec![0.0; n],
            has_duals: false,
            hot_rc_custs: Vec::with_capacity(32),
            rc_scratch: Vec::with_capacity(256),
            evict_cursor: 0,
        }
    }

    fn warm_start_from_state(&mut self, st: &IlsState) {
        self.pi.fill(0.0);
        for (r, &len) in st.r_len.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let share = st.r_cost[r] as f64 / (len as f64);
            let mut cur = st.r_head[r];
            while cur != 0 {
                self.pi[cur] = share;
                cur = st.next[cur];
            }
        }
    }

    fn record_state(&mut self, st: &IlsState) {
        for (r, &len) in st.r_len.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let mut h_xor = 0u64;
            let mut h_sum = 0u64;
            let mut cur = st.r_head[r];
            while cur != 0 {
                let m = mix64(cur as u64);
                h_xor ^= m;
                h_sum = h_sum.wrapping_add(m.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                cur = st.next[cur];
            }
            let h = h_xor ^ h_sum.rotate_left(29);
            let r_cost = st.r_cost[r];

            if let Some(&idx) = self.hash_to_idx.get(&h) {
                if r_cost < self.costs[idx] {
                    self.costs[idx] = r_cost;
                    self.total_nnz = self.total_nnz.saturating_sub(self.routes[idx].len()) + len;
                    self.routes[idx].clear();
                    self.routes[idx].reserve(len);
                    let mut c = st.r_head[r];
                    while c != 0 {
                        self.routes[idx].push(c);
                        c = st.next[c];
                    }
                }
            } else if self.routes.len() < self.max_routes && self.total_nnz + len <= self.max_nnz {
                let mut nodes = Vec::with_capacity(len);
                let mut c = st.r_head[r];
                while c != 0 {
                    nodes.push(c);
                    c = st.next[c];
                }
                let idx = self.routes.len();
                self.routes.push(nodes);
                self.costs.push(r_cost);
                self.hashes.push(h);
                self.hash_to_idx.insert(h, idx);
                self.total_nnz += len;
            } else if !self.routes.is_empty() {
                // Bounded eviction: sample 4 slots and replace the highest-RC (worst) route
                // if the incoming route is strictly better under current duals (or round-robin before duals).
                let m = self.routes.len();
                let mut worst_idx = self.evict_cursor % m;
                self.evict_cursor = self.evict_cursor.wrapping_add(1);
                let mut worst_score = f64::NEG_INFINITY;
                let samples = m.min(4);
                for s in 0..samples {
                    let cand_idx = (worst_idx + s * 7) % m;
                    let sc = if self.has_duals {
                        let mut sp = 0.0;
                        for &u in &self.routes[cand_idx] {
                            sp += self.pi[u];
                        }
                        self.costs[cand_idx] as f64 - sp
                    } else {
                        self.costs[cand_idx] as f64
                    };
                    if sc > worst_score {
                        worst_score = sc;
                        worst_idx = cand_idx;
                    }
                }
                let new_score = if self.has_duals {
                    let mut sp = 0.0;
                    let mut c = st.r_head[r];
                    while c != 0 {
                        sp += self.pi[c];
                        c = st.next[c];
                    }
                    r_cost as f64 - sp
                } else {
                    worst_score - 1.0
                };
                if new_score < worst_score
                    && self.total_nnz.saturating_sub(self.routes[worst_idx].len()) + len
                        <= self.max_nnz
                {
                    let old_h = self.hashes[worst_idx];
                    self.hash_to_idx.remove(&old_h);
                    self.total_nnz =
                        self.total_nnz.saturating_sub(self.routes[worst_idx].len()) + len;
                    self.routes[worst_idx].clear();
                    let mut c = st.r_head[r];
                    while c != 0 {
                        self.routes[worst_idx].push(c);
                        c = st.next[c];
                    }
                    self.costs[worst_idx] = r_cost;
                    self.hashes[worst_idx] = h;
                    self.hash_to_idx.insert(h, worst_idx);
                }
            }
        }
    }

    fn eval_grad(&mut self, tau: f64, inv_mu: f64) {
        let n = self.n;
        self.g.fill(1.0);
        self.g[0] = 0.0;
        if inv_mu > 0.0 {
            for u in 1..n {
                self.g[u] -= inv_mu * (self.pi[u] - self.pi_anchor[u]);
            }
        }
        let inv_tau = 1.0 / tau;
        for (nodes, &cost) in self.routes.iter().zip(self.costs.iter()) {
            let mut sp = 0.0;
            for &u in nodes {
                sp += self.pi[u];
            }
            let z = -(cost as f64 - sp) * inv_tau;
            let sig = if !z.is_finite() {
                if z.is_sign_positive() { 1.0 } else { 0.0 }
            } else if z > 0.0 {
                1.0 / (1.0 + (-z).exp())
            } else {
                let ez = z.exp();
                ez / (1.0 + ez)
            };
            for &u in nodes {
                self.g[u] -= sig;
            }
        }
    }

    /// Solve the smooth set-partitioning dual `L_tau(pi)` over pooled routes via
    /// warm-started alternating Barzilai-Borwein with temperature continuation.
    fn solve_entropic_bb(&mut self, avg_edge: f64) -> f64 {
        let m = self.routes.len();
        let n = self.n;
        if m < 16 || n <= 2 || !avg_edge.is_finite() {
            return 0.0;
        }
        self.pi_anchor.copy_from_slice(&self.pi);

        let scale = avg_edge.max(1.0);
        let steps: usize = if self.has_duals { 25 } else { 45 };
        let tau_start = if self.has_duals {
            (scale * 0.10).max(0.5)
        } else {
            (scale * 0.30).max(1.0)
        };
        let tau_end = (scale * 0.01).max(0.25);
        let decay = (tau_end / tau_start).powf(1.0 / (steps - 1).max(1) as f64);
        let inv_mu = if self.has_duals {
            1.0 / (25.0 * scale)
        } else {
            0.0
        };
        let max_step = scale.max(50.0);

        let mut tau = tau_start;
        let mut step_sz = 1.0f64;
        self.eval_grad(tau, inv_mu);

        for it in 0..steps {
            if it > 0 {
                let mut s_ty = 0.0;
                let mut s_ts = 0.0;
                let mut y_ty = 0.0;
                for u in 1..n {
                    let si = self.pi[u] - self.pi_prev[u];
                    let yi = self.g_prev[u] - self.g[u];
                    s_ty += si * yi;
                    s_ts += si * si;
                    y_ty += yi * yi;
                }
                if s_ty.is_finite() && s_ts.is_finite() && y_ty.is_finite() && s_ty > 1e-12 {
                    let raw_step = if it % 2 == 0 {
                        s_ts / s_ty
                    } else {
                        s_ty / y_ty.max(1e-12)
                    };
                    step_sz = if raw_step.is_finite() {
                        raw_step.clamp(0.05, max_step)
                    } else {
                        (step_sz * 0.5).max(0.05)
                    };
                } else {
                    step_sz = (step_sz * 0.5).max(0.05);
                }
            }
            self.pi_prev.copy_from_slice(&self.pi);
            self.g_prev.copy_from_slice(&self.g);
            let mut all_finite = true;
            for u in 1..n {
                let next_pi = self.pi[u] + step_sz * self.g[u];
                if !next_pi.is_finite() {
                    all_finite = false;
                    break;
                }
                self.pi[u] = next_pi;
            }
            if !all_finite {
                self.pi.copy_from_slice(&self.pi_prev);
                break;
            }
            tau *= decay;
            if !tau.is_finite() || tau <= 0.0 {
                break;
            }
            self.eval_grad(tau, inv_mu);
        }

        if !self.pi[1..n].iter().all(|v| v.is_finite()) {
            self.pi.copy_from_slice(&self.pi_anchor);
            if !self.pi[1..n].iter().all(|v| v.is_finite()) {
                self.pi.fill(0.0);
                self.has_duals = false;
            }
            return 0.0;
        }
        self.has_duals = true;

        // Restricted-master Lagrangian lower bound LB(pi) over pooled routes.
        let mut lb: f64 = self.pi[1..n].iter().sum();
        for (nodes, &cost) in self.routes.iter().zip(self.costs.iter()) {
            let mut sp = 0.0;
            for &u in nodes {
                sp += self.pi[u];
            }
            let rc = cost as f64 - sp;
            if rc < 0.0 {
                lb += rc;
            }
        }
        if lb.is_finite() { lb } else { 0.0 }
    }

    #[inline]
    fn route_reduced_cost(&self, st: &IlsState, r: usize) -> f64 {
        let mut sp = 0.0;
        let mut cur = st.r_head[r];
        while cur != 0 {
            sp += self.pi[cur];
            cur = st.next[cur];
        }
        st.r_cost[r] as f64 - sp
    }

    /// Refresh the small set of customers belonging to the top-8 highest-reduced-cost
    /// routes in `st` under the current smooth dual estimates.
    fn refresh_hot_rc(&mut self, st: &IlsState, rng: &mut Rng) {
        if !self.has_duals {
            return;
        }
        self.rc_scratch.clear();
        self.hot_rc_custs.clear();
        for (r, &len) in st.r_len.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let rc = self.route_reduced_cost(st, r);
            if rc > 0.0 {
                self.rc_scratch.push((rc, r));
            }
        }
        if self.rc_scratch.is_empty() {
            return;
        }
        let top_k = self.rc_scratch.len().min(8);
        if top_k < self.rc_scratch.len() {
            self.rc_scratch
                .select_nth_unstable_by(top_k - 1, |a, b| b.0.total_cmp(&a.0));
        }
        for &(_, r) in self.rc_scratch.iter().take(top_k) {
            let len = st.r_len[r];
            if len == 0 {
                continue;
            }
            let picks = len.min(2);
            for _ in 0..picks {
                let offset = rng.gen_range(len);
                let mut cur = st.r_head[r];
                for _ in 0..offset {
                    cur = st.next[cur];
                }
                if cur != 0 {
                    self.hot_rc_custs.push(cur);
                }
            }
        }
    }
}

/// O(1) Elite Edge-Disagreement + Interior Customer-Edge Slack + Dual Reduced-Cost Tournament Seeding:
/// With prob 0.50 picks a uniform customer (ergodicity); otherwise draws `k = 3` candidates
/// (seeding candidate 0 from the highest-reduced-cost routes with prob 0.40 when duals are active)
/// and picks the one maximizing `(1 - elite_agreement(u)) + 0.5 * interior_slack(u) + rc_bonus(u)`.
fn select_ruin_seed(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &IlsState,
    elite: &[IlsState],
    dual_pool: &DualRoutePool,
    avg_edge: f64,
    rng: &mut Rng,
) -> usize {
    let n = inst.num_nodes;
    if n <= 1 {
        return 0;
    }
    if n <= 2 || rng.gen_f64() < 0.50 {
        return 1 + rng.gen_range(n - 1);
    }
    let use_elite = elite.len() > 1;
    let inv_2e = if use_elite {
        1.0 / (2 * elite.len()) as f64
    } else {
        0.0
    };
    let mut best_u =
        if dual_pool.has_duals && !dual_pool.hot_rc_custs.is_empty() && rng.gen_f64() < 0.40 {
            dual_pool.hot_rc_custs[rng.gen_range(dual_pool.hot_rc_custs.len())]
        } else {
            1 + rng.gen_range(n - 1)
        };
    let mut best_score = -1.0f64;

    for t in 0..3 {
        let u = if t == 0 {
            best_u
        } else {
            1 + rng.gen_range(n - 1)
        };
        let pu = st.prev[u];
        let nu = st.next[u];
        let disagreement = if use_elite {
            let mut matches = 0usize;
            for e in elite {
                let ep = e.prev[u];
                let en = e.next[u];
                if (pu == ep && nu == en) || (pu == en && nu == ep) {
                    matches += 2;
                } else if pu == ep || pu == en || nu == ep || nu == en {
                    matches += 1;
                }
            }
            1.0 - (matches as f64) * inv_2e
        } else {
            0.0
        };
        // Measure slack only on customer-to-customer edges against u's nearest customer distance.
        let c0 = cache.min_cust_dist[u];
        let slack_p = if pu != 0 { (st.d_prev[u] - c0).max(0) } else { 0 };
        let slack_n = if nu != 0 { (st.d_next[u] - c0).max(0) } else { 0 };
        let regret = 0.5 * (((slack_p + slack_n) as f64) / ((2 * c0) as f64)).min(2.0);
        let rc_bonus = if dual_pool.has_duals {
            let r = st.route_of[u];
            let rc = dual_pool.route_reduced_cost(st, r);
            let denom = (st.r_len[r].max(1) as f64) * avg_edge.max(1.0);
            let ratio = rc / denom;
            if ratio.is_finite() {
                0.35 * ratio.clamp(-0.5, 1.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        let score = disagreement + regret + rc_bonus;
        if score.is_finite() && score > best_score {
            best_score = score;
            best_u = u;
        }
    }
    best_u
}

/// Localized string-removal ruin + granular blink best-insertion recreate.
#[allow(clippy::too_many_arguments)]
fn ruin_and_recreate(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    elite: &[IlsState],
    dual_pool: &DualRoutePool,
    avg_edge: f64,
    omega: usize,
    rng: &mut Rng,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    removed: &mut Vec<usize>,
    removed_flag: &mut [u32],
    rem_stamp: &mut u32,
    route_seen: &mut Vec<u32>,
    route_stamp: &mut u32,
) {
    let n = inst.num_nodes;
    let m = n.saturating_sub(1);
    if m == 0 {
        return;
    }
    let cap = inst.capacity as i64;
    *rem_stamp = rem_stamp.wrapping_add(1);
    if *rem_stamp == 0 {
        removed_flag.fill(0);
        *rem_stamp = 1;
    }
    let rs = *rem_stamp;
    removed.clear();

    let seed = select_ruin_seed(inst, cache, st, elite, dual_pool, avg_edge, rng);
    let min_rem = 2.min(m);
    let target_rem = omega.clamp(min_rem, m);

    if rng.gen_f64() < 0.70 {
        let max_str = ((target_rem as f64).sqrt().ceil() as usize).clamp(2, 10);
        let mut route_touched: Vec<usize> = Vec::with_capacity(16);

        let mut try_ruin_around = |center: usize,
                                   st: &mut IlsState,
                                   removed: &mut Vec<usize>,
                                   route_touched: &mut Vec<usize>,
                                   rng: &mut Rng| {
            if removed_flag[center] == rs || removed.len() >= target_rem {
                return;
            }
            let r = st.route_of[center];
            if route_touched.contains(&r) || st.r_len[r] == 0 {
                return;
            }
            route_touched.push(r);
            let str_len = (1 + rng.gen_range(max_str))
                .min(st.r_len[r])
                .min(target_rem.saturating_sub(removed.len()));
            if str_len == 0 {
                return;
            }
            let back = rng.gen_range(str_len);
            let mut cur = center;
            for _ in 0..back {
                if st.prev[cur] != 0 {
                    cur = st.prev[cur];
                } else {
                    break;
                }
            }
            let mut to_del = [0usize; 12];
            let mut td_len = 0usize;
            for _ in 0..str_len {
                if cur == 0 || td_len >= 12 {
                    break;
                }
                to_del[td_len] = cur;
                td_len += 1;
                cur = st.next[cur];
            }
            for &u in &to_del[..td_len] {
                if removed_flag[u] != rs {
                    removed_flag[u] = rs;
                    let (op, on, _) = st.remove_node(inst, cache, u, undo);
                    frontier.mark_neighborhood(st, op);
                    frontier.mark_neighborhood(st, on);
                    removed.push(u);
                }
            }
        };

        try_ruin_around(seed, st, removed, &mut route_touched, rng);
        for &nb in &inst.correlated[seed] {
            if removed.len() >= target_rem {
                break;
            }
            try_ruin_around(nb, st, removed, &mut route_touched, rng);
        }
        let mut idx = 0;
        while removed.len() < target_rem && idx < removed.len() {
            let c = removed[idx];
            idx += 1;
            for &nb in &inst.correlated[c] {
                if removed.len() >= target_rem {
                    break;
                }
                try_ruin_around(nb, st, removed, &mut route_touched, rng);
            }
        }
    } else {
        removed_flag[seed] = rs;
        let (op, on, _) = st.remove_node(inst, cache, seed, undo);
        frontier.mark_neighborhood(st, op);
        frontier.mark_neighborhood(st, on);
        removed.push(seed);
        let mut idx = 0;
        while removed.len() < target_rem && idx < removed.len() {
            let c = removed[idx];
            idx += 1;
            for &nb in &inst.correlated[c] {
                if removed.len() >= target_rem {
                    break;
                }
                if removed_flag[nb] != rs {
                    removed_flag[nb] = rs;
                    let (op, on, _) = st.remove_node(inst, cache, nb, undo);
                    frontier.mark_neighborhood(st, op);
                    frontier.mark_neighborhood(st, on);
                    removed.push(nb);
                }
            }
        }
    }

    match rng.gen_range(4) {
        0 => {
            for i in (1..removed.len()).rev() {
                let j = rng.gen_range(i + 1);
                removed.swap(i, j);
            }
        }
        1 => removed.sort_unstable_by_key(|&a| std::cmp::Reverse(cache.d_depot[a])),
        2 => removed.sort_unstable_by_key(|&a| std::cmp::Reverse(inst.demands[a])),
        _ => removed.sort_unstable_by_key(|&a| cache.d_depot[a]),
    }

    // Granular blink best-insertion: only check positions adjacent to u's granular neighbors
    // (O(g) per node instead of scanning entire routes!).
    let blink_prob = 0.01;
    for &u in removed.iter() {
        let du = inst.demands[u] as i64;
        *route_stamp = route_stamp.wrapping_add(1);
        if *route_stamp == 0 {
            route_seen.fill(0);
            *route_stamp = 1;
        }
        let rts = *route_stamp;

        let mut best_cost = 2 * cache.d_depot[u];
        let mut best_pos: Option<(usize, usize)> = None;

        let corr = &inst.correlated[u];
        let cdist = &cache.corr_dist[u];
        for idx in 0..corr.len() {
            let nb = corr[idx];
            if removed_flag[nb] == rs {
                continue;
            }
            let r = st.route_of[nb];
            if st.r_len[r] == 0 || st.r_load[r] + du > cap {
                continue;
            }
            let d_unb = cdist[idx];
            // Position immediately after nb
            let nx = st.next[nb];
            let d_after = d_unb + cache.dist(inst, u, nx) - st.d_next[nb];
            if d_after < best_cost && rng.gen_f64() >= blink_prob {
                best_cost = d_after;
                best_pos = Some((r, nb));
            }
            // Position immediately before nb
            let p = st.prev[nb];
            let d_before = cache.dist(inst, p, u) + d_unb - st.d_prev[nb];
            if d_before < best_cost && rng.gen_f64() >= blink_prob {
                best_cost = d_before;
                best_pos = Some((r, p));
            }
            // Also check route head once per route
            if r < route_seen.len() && route_seen[r] != rts {
                route_seen[r] = rts;
                let h = st.r_head[r];
                if h != nb {
                    let d_head = cache.d_depot[u] + cache.dist(inst, u, h) - st.d_prev[h];
                    if d_head < best_cost && rng.gen_f64() >= blink_prob {
                        best_cost = d_head;
                        best_pos = Some((r, 0));
                    }
                }
            }
        }

        if best_pos.is_none() {
            // Rare fallback: check existing feasible routes' endpoints before opening a new route
            // (prevents spurious extra depot trips on tight-capacity instances).
            for r in 0..st.r_head.len() {
                if st.r_len[r] == 0 || st.r_load[r] + du > cap {
                    continue;
                }
                let h = st.r_head[r];
                let d_h = cache.d_depot[u] + cache.dist(inst, u, h) - st.d_prev[h];
                if d_h < best_cost {
                    best_cost = d_h;
                    best_pos = Some((r, 0));
                }
                let t = st.r_tail[r];
                let d_t = cache.dist(inst, t, u) + cache.d_depot[u] - st.d_next[t];
                if d_t < best_cost {
                    best_cost = d_t;
                    best_pos = Some((r, t));
                }
            }
        }

        if let Some((r, after)) = best_pos {
            st.insert_after(inst, cache, u, r, after, undo);
        } else {
            let r = st.alloc_route(undo);
            if r >= route_seen.len() {
                route_seen.resize(r + 64, 0);
            }
            st.insert_after(inst, cache, u, r, 0, undo);
        }
        removed_flag[u] = 0;
        frontier.mark_neighborhood(st, u);
    }
}

/// Repairs a capacity-infeasible state inside an active `UndoLog` transaction by running
/// escalating rounds of penalized `local_search_dirty::<true>` + optional `swap_star_touched::<true>`.
/// Returns `true` ONLY when `total_overload == 0` AND every touched/allocated route passes
/// `r_load[r] <= capacity`, after feasible polish.
#[allow(clippy::too_many_arguments)]
fn repair_infeasible_state(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    touched_routes: &mut Vec<usize>,
    route_seen: &mut Vec<u32>,
    route_stamp: &mut u32,
    swap_star_scratch: &mut SwapStarScratch,
    ls_gran: usize,
    use_swap_star: bool,
    pen_start: i64,
    pen_max: i64,
    max_rounds: usize,
    max_ls_moves: usize,
) -> bool {
    let cap = inst.capacity as i64;
    let mut pen = pen_start.max(1);

    for round in 0..max_rounds {
        if round > 0 {
            // Re-seed frontier with all nodes of currently overloaded routes + top-4 neighbors
            // so doubling `pen` actively explores overload-reducing moves.
            frontier.clear();
            for r in 0..st.r_head.len() {
                if st.r_len[r] > 0 && st.r_load[r] > cap {
                    let mut cur = st.r_head[r];
                    while cur != 0 {
                        frontier.push(cur);
                        for &nb in inst.correlated[cur].iter().take(4) {
                            frontier.push(nb);
                        }
                        cur = st.next[cur];
                    }
                }
            }
        }

        local_search_dirty::<true>(inst, cache, st, frontier, undo, ls_gran, pen, max_ls_moves);
        if st.total_overload == 0 {
            break;
        }

        if use_swap_star {
            // Collect overloaded routes first, then other touched/new routes (capped at 32)
            // for penalized SWAP*.
            touched_routes.clear();
            for r in 0..st.r_head.len() {
                if st.r_len[r] > 0 && st.r_load[r] > cap {
                    touched_routes.push(r);
                    if touched_routes.len() >= 32 {
                        break;
                    }
                }
            }
            if touched_routes.len() < 32 {
                for &(r, _, _, _, _) in &undo.saved_meta {
                    if r < st.r_len.len()
                        && st.r_len[r] > 0
                        && st.r_load[r] <= cap
                        && !touched_routes.contains(&r)
                    {
                        touched_routes.push(r);
                        if touched_routes.len() >= 32 {
                            break;
                        }
                    }
                }
                for r in undo.orig_num_routes..st.r_len.len() {
                    if touched_routes.len() >= 32 {
                        break;
                    }
                    if st.r_len[r] > 0 && st.r_load[r] <= cap && !touched_routes.contains(&r) {
                        touched_routes.push(r);
                    }
                }
            }

            if swap_star_touched::<true>(
                inst,
                cache,
                st,
                touched_routes,
                undo,
                frontier,
                route_seen,
                route_stamp,
                swap_star_scratch,
                pen,
            ) {
                local_search_dirty::<true>(
                    inst,
                    cache,
                    st,
                    frontier,
                    undo,
                    ls_gran,
                    pen,
                    max_ls_moves,
                );
            }
        }
        if st.total_overload == 0 {
            break;
        }
        pen = pen.saturating_mul(2).min(pen_max);
    }

    if st.total_overload > 0 {
        repair_via_augmenting_chains(inst, cache, st, undo, frontier, 32);
    }

    if st.total_overload != 0 {
        return false;
    }
    // Strict feasibility check: verify every touched or newly allocated route is <= cap.
    for &(r, _, _, _, _) in &undo.saved_meta {
        if r < st.r_len.len() && st.r_load[r] > cap {
            return false;
        }
    }
    for &load in st.r_load.iter().skip(undo.orig_num_routes) {
        if load > cap {
            return false;
        }
    }

    // Polish feasible repaired state on touched + newly allocated routes with strictly-feasible LS.
    frontier.clear();
    touched_routes.clear();
    for &(r, _, _, _, _) in &undo.saved_meta {
        if r < st.r_len.len() && st.r_len[r] > 0 {
            touched_routes.push(r);
            let mut cur = st.r_head[r];
            while cur != 0 {
                frontier.push(cur);
                cur = st.next[cur];
            }
        }
    }
    for r in undo.orig_num_routes..st.r_len.len() {
        if st.r_len[r] > 0 {
            touched_routes.push(r);
            let mut cur = st.r_head[r];
            while cur != 0 {
                frontier.push(cur);
                cur = st.next[cur];
            }
        }
    }
    local_search_dirty::<false>(inst, cache, st, frontier, undo, ls_gran, 0, max_ls_moves);
    if use_swap_star
        && !touched_routes.is_empty()
        && touched_routes.len() <= 32
        && swap_star_touched::<false>(
            inst,
            cache,
            st,
            touched_routes,
            undo,
            frontier,
            route_seen,
            route_stamp,
            swap_star_scratch,
            0,
        )
    {
        local_search_dirty::<false>(inst, cache, st, frontier, undo, ls_gran, 0, max_ls_moves);
    }
    true
}

/// Multi-hop route-graph augmenting-chain capacity repair.
/// Finds bounded shortest simple chains (`H_max = 8`) of Relocate and Demand-Difference Swap
/// arcs on the active route adjacency graph from the most overloaded route `r0` to any route
/// with spare capacity. Each executed chain strictly reduces `total_overload` by `>= 1` while
/// preserving `r_load <= cap` on all intermediate and sink routes.
fn repair_via_augmenting_chains(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    max_chains: usize,
) {
    #[derive(Clone, Copy)]
    struct ChainStep {
        r: usize,
        cost: i64,
        depth: u8,
        in_delta: i64,
        parent_idx: usize,
        u: usize,
        swap_v: usize,
        anchor: usize,
    }

    const MAX_DEPTH: u8 = 8;
    const MAX_POPS: usize = 256;
    const MAX_SCAN_NODES: usize = 64;

    let cap = inst.capacity as i64;
    let mut pool: Vec<ChainStep> = Vec::with_capacity(512);
    let mut best_r_cost: Vec<i64> = Vec::new();
    let mut best_r_delta: Vec<i64> = Vec::new();
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(i64, usize)>> =
        std::collections::BinaryHeap::with_capacity(512);
    let mut path_steps: Vec<usize> = Vec::with_capacity(16);

    for _chain in 0..max_chains {
        if st.total_overload <= 0 {
            break;
        }
        // Pick the most overloaded route r0.
        let mut r0 = usize::MAX;
        let mut max_ov = 0i64;
        for (r, &len) in st.r_len.iter().enumerate() {
            if len > 0 && st.r_load[r] > cap {
                let ov = st.r_load[r] - cap;
                if ov > max_ov {
                    max_ov = ov;
                    r0 = r;
                }
            }
        }
        if r0 == usize::MAX {
            break;
        }

        let num_r = st.r_head.len();
        best_r_cost.clear();
        best_r_cost.resize(num_r, i64::MAX);
        best_r_delta.clear();
        best_r_delta.resize(num_r, i64::MAX);
        pool.clear();
        heap.clear();

        pool.push(ChainStep {
            r: r0,
            cost: 0,
            depth: 0,
            in_delta: 0,
            parent_idx: usize::MAX,
            u: 0,
            swap_v: 0,
            anchor: 0,
        });
        best_r_cost[r0] = 0;
        best_r_delta[r0] = 0;
        heap.push(std::cmp::Reverse((0, 0)));

        let mut sink_idx = usize::MAX;
        let mut pops = 0usize;

        while let Some(std::cmp::Reverse((c, si))) = heap.pop() {
            let step = pool[si];
            let ov_a = st.r_load[step.r] + step.in_delta - cap;
            if step.r != r0 && ov_a <= 0 {
                sink_idx = si;
                break;
            }
            if c > best_r_cost[step.r] && step.in_delta > best_r_delta[step.r] {
                continue;
            }
            pops += 1;
            if pops > MAX_POPS || step.depth >= MAX_DEPTH {
                continue;
            }

            let need_delta = if step.r == r0 { 1 } else { ov_a };
            let mut cur = st.r_head[step.r];
            let mut scanned = 0usize;
            while cur != 0 && scanned < MAX_SCAN_NODES {
                let u = cur;
                cur = st.next[cur];
                scanned += 1;

                // Forbid colliding with nodes modified by the incoming hop into step.r.
                if u == step.u || u == step.swap_v {
                    continue;
                }
                let du = inst.demands[u] as i64;
                let pu = st.prev[u];
                let nu = st.next[u];
                let d_pu_nu = if pu == 0 && nu == 0 {
                    0
                } else {
                    cache.dist(inst, pu, nu)
                };
                let rem_u = d_pu_nu - st.d_prev[u] - st.d_next[u];

                let corr = &inst.correlated[u];
                let cdist = &cache.corr_dist[u];
                let g = 12.min(corr.len());
                for idx in 0..g {
                    let nb = corr[idx];
                    let rb = st.route_of[nb];
                    if rb == step.r || st.r_len[rb] == 0 {
                        continue;
                    }
                    // Route-disjoint simple-path check (<= 8 hops).
                    let mut on_path = false;
                    let mut anc = si;
                    while anc != usize::MAX {
                        if pool[anc].r == rb {
                            on_path = true;
                            break;
                        }
                        anc = pool[anc].parent_idx;
                    }
                    if on_path {
                        continue;
                    }

                    // Arc Type 1: Relocate u (step.r -> rb), transfers delta = du.
                    if du >= need_delta {
                        let nx = st.next[nb];
                        let dc = rem_u + cdist[idx] + cache.dist(inst, u, nx) - st.d_next[nb];
                        let new_cost = step.cost + dc;
                        let is_sink = st.r_load[rb] + du <= cap;
                        if new_cost < best_r_cost[rb]
                            || du < best_r_delta[rb]
                            || (is_sink && new_cost < i64::MAX / 2)
                        {
                            if new_cost < best_r_cost[rb] {
                                best_r_cost[rb] = new_cost;
                            }
                            if du < best_r_delta[rb] {
                                best_r_delta[rb] = du;
                            }
                            let child_idx = pool.len();
                            pool.push(ChainStep {
                                r: rb,
                                cost: new_cost,
                                depth: step.depth + 1,
                                in_delta: du,
                                parent_idx: si,
                                u,
                                swap_v: 0,
                                anchor: nb,
                            });
                            heap.push(std::cmp::Reverse((new_cost, child_idx)));
                        }
                    }

                    // Arc Type 2: Demand-Difference Swap (u in step.r <-> nb in rb),
                    // transfers fine-grained quantum delta = du - dv > 0.
                    let dv = inst.demands[nb] as i64;
                    if du > dv && (du - dv) >= need_delta {
                        let delta_d = du - dv;
                        let pv = st.prev[nb];
                        let nv = st.next[nb];
                        let dc = cache.dist(inst, pu, nb) + cache.dist(inst, nb, nu)
                            - st.d_prev[u]
                            - st.d_next[u]
                            + cache.dist(inst, pv, u)
                            + cache.dist(inst, u, nv)
                            - st.d_prev[nb]
                            - st.d_next[nb];
                        let new_cost = step.cost + dc;
                        let is_sink = st.r_load[rb] + delta_d <= cap;
                        if new_cost < best_r_cost[rb]
                            || delta_d < best_r_delta[rb]
                            || (is_sink && new_cost < i64::MAX / 2)
                        {
                            if new_cost < best_r_cost[rb] {
                                best_r_cost[rb] = new_cost;
                            }
                            if delta_d < best_r_delta[rb] {
                                best_r_delta[rb] = delta_d;
                            }
                            let child_idx = pool.len();
                            pool.push(ChainStep {
                                r: rb,
                                cost: new_cost,
                                depth: step.depth + 1,
                                in_delta: delta_d,
                                parent_idx: si,
                                u,
                                swap_v: nb,
                                anchor: 0,
                            });
                            heap.push(std::cmp::Reverse((new_cost, child_idx)));
                        }
                    }
                }
            }
        }

        if sink_idx == usize::MAX {
            break;
        }

        // Reconstruct chain hops in forward order (r0 -> ... -> sink) and execute using LIVE pointers.
        path_steps.clear();
        let mut cur_idx = sink_idx;
        while cur_idx != usize::MAX && pool[cur_idx].parent_idx != usize::MAX {
            path_steps.push(cur_idx);
            cur_idx = pool[cur_idx].parent_idx;
        }
        path_steps.reverse();

        let prev_ov = st.total_overload;
        for &idx in &path_steps {
            let hop = pool[idx];
            let r_src = pool[hop.parent_idx].r;
            let r_dst = hop.r;
            if hop.swap_v == 0 {
                if st.route_of[hop.u] != r_src {
                    continue;
                }
                let (op, on, _) = st.remove_node(inst, cache, hop.u, undo);
                // Pick live cheapest insertion position around anchor (if still in r_dst) or head.
                let mut best_after = 0usize;
                let h = st.r_head[r_dst];
                let mut best_d = if h == 0 {
                    2 * cache.d_depot[hop.u]
                } else {
                    cache.d_depot[hop.u] + cache.dist(inst, hop.u, h) - st.d_prev[h]
                };
                if hop.anchor != 0 && st.route_of[hop.anchor] == r_dst {
                    let nx = st.next[hop.anchor];
                    let d_after = cache.dist(inst, hop.anchor, hop.u)
                        + cache.dist(inst, hop.u, nx)
                        - st.d_next[hop.anchor];
                    if d_after < best_d {
                        best_d = d_after;
                        best_after = hop.anchor;
                    }
                    let p = st.prev[hop.anchor];
                    let d_before = cache.dist(inst, p, hop.u)
                        + cache.dist(inst, hop.u, hop.anchor)
                        - st.d_prev[hop.anchor];
                    if d_before < best_d {
                        best_after = p;
                    }
                }
                st.insert_after(inst, cache, hop.u, r_dst, best_after, undo);
                frontier.mark_neighborhood(st, op);
                frontier.mark_neighborhood(st, on);
                frontier.mark_neighborhood(st, hop.u);
            } else {
                if st.route_of[hop.u] != r_src || st.route_of[hop.swap_v] != r_dst {
                    continue;
                }
                let pu = st.prev[hop.u];
                let pv = st.prev[hop.swap_v];
                st.remove_node(inst, cache, hop.u, undo);
                st.remove_node(inst, cache, hop.swap_v, undo);
                st.insert_after(inst, cache, hop.swap_v, r_src, pu, undo);
                st.insert_after(inst, cache, hop.u, r_dst, pv, undo);
                frontier.mark_neighborhood(st, hop.u);
                frontier.mark_neighborhood(st, hop.swap_v);
                frontier.mark_neighborhood(st, pu);
                frontier.mark_neighborhood(st, pv);
            }
        }
        if st.total_overload >= prev_ov {
            break;
        }
    }
}

/// Capacitated Power-Diagram / Balanced Clustering `K_min` Initializer.
/// Runs once at startup ONLY when Clarke-Wright ends with `K > K_min = ceil(D / Q)`.
/// Balances `K_min` weighted power-diagram cells via subgradient updates on scalar additive
/// biases `psi[0..K]`, sequences each cell, repairs residual integer overload via augmenting
/// chains + penalized LS, and returns `Some(state)` ONLY if strictly feasible
/// (`total_overload == 0` and all `r_load <= cap`).
#[allow(clippy::too_many_arguments)]
fn init_power_diagram_clusters(
    inst: &CvrpInstance,
    cache: &SparseCache,
    k_target: usize,
    rng: &mut Rng,
    ls_gran: usize,
    use_swap_star: bool,
    pen_0: i64,
    pen_max: i64,
    deadline: Instant,
) -> Option<IlsState> {
    let n = inst.num_nodes;
    let m = n.saturating_sub(1);
    let cap = inst.capacity as i64;
    // Scale-invariant O(N * K) work budget guard so 20k-node instances keep sub-second startup.
    if k_target == 0 || k_target >= m || m < 4 || n.saturating_mul(k_target) > 2_500_000 {
        return None;
    }

    // 1. Deterministic D^2 k-means++ seeding of k_target centroids.
    let mut cent: Vec<(f64, f64)> = Vec::with_capacity(k_target);
    let first = 1 + rng.gen_range(m);
    cent.push(inst.coords[first]);
    let mut min_d2 = vec![f64::INFINITY; n];
    for (u, distance) in min_d2.iter_mut().enumerate().skip(1) {
        let dx = inst.coords[u].0 - cent[0].0;
        let dy = inst.coords[u].1 - cent[0].1;
        *distance = dx * dx + dy * dy;
    }
    for _ in 1..k_target {
        let sum_d2: f64 = min_d2[1..n].iter().sum();
        let chosen = if sum_d2 <= 1e-12 || !sum_d2.is_finite() {
            1 + rng.gen_range(m)
        } else {
            let mut target = rng.gen_f64() * sum_d2;
            let mut pick = n - 1;
            for (u, &d2) in min_d2.iter().enumerate().take(n).skip(1) {
                target -= d2;
                if target <= 0.0 {
                    pick = u;
                    break;
                }
            }
            pick
        };
        let (cx, cy) = inst.coords[chosen];
        cent.push((cx, cy));
        for (u, md) in min_d2.iter_mut().enumerate().take(n).skip(1) {
            let dx = inst.coords[u].0 - cx;
            let dy = inst.coords[u].1 - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < *md {
                *md = d2;
            }
        }
    }

    // 2. Subgradient balancing on power-diagram biases psi[0..k_target] with synchronized
    //    candidate-distance refresh whenever centroids recenter.
    let k_cand = 16.min(k_target);
    let mut psi = vec![0.0_f64; k_target];
    let mut assign = vec![0usize; n];
    let mut loads = vec![0i64; k_target];
    let mut sx = vec![0.0_f64; k_target];
    let mut sy = vec![0.0_f64; k_target];
    let mut top_cands: Vec<Vec<(usize, f64)>> = vec![Vec::with_capacity(k_cand); n];
    let mut buf: Vec<(f64, usize)> = Vec::with_capacity(k_target);

    let refresh_cands = |cent: &[(f64, f64)],
                         top_cands: &mut [Vec<(usize, f64)>],
                         buf: &mut Vec<(f64, usize)>| {
        for (u, slot) in top_cands.iter_mut().enumerate().take(n).skip(1) {
            let (ux, uy) = inst.coords[u];
            buf.clear();
            for (r, &(cx, cy)) in cent.iter().enumerate() {
                let dx = ux - cx;
                let dy = uy - cy;
                buf.push((dx * dx + dy * dy, r));
            }
            if k_cand < buf.len() {
                buf.select_nth_unstable_by(k_cand, |a, b| a.0.total_cmp(&b.0));
                buf.truncate(k_cand);
            }
            slot.clear();
            for &(d2, r) in buf.iter() {
                slot.push((r, d2));
            }
        }
    };

    refresh_cands(&cent, &mut top_cands, &mut buf);

    for t in 0..40i32 {
        if Instant::now() >= deadline {
            return None;
        }
        loads.fill(0);
        let mut sum_d2 = 0.0_f64;
        for u in 1..n {
            let mut best_r = 0usize;
            let mut best_val = f64::INFINITY;
            let mut best_d2 = 0.0_f64;
            for &(r, d2) in &top_cands[u] {
                let val = d2 - psi[r];
                if val < best_val {
                    best_val = val;
                    best_r = r;
                    best_d2 = d2;
                }
            }
            assign[u] = best_r;
            loads[best_r] += inst.demands[u] as i64;
            sum_d2 += best_d2;
        }
        if loads.iter().all(|&l| l <= cap) {
            break;
        }
        let mean_d2 = (sum_d2 / m as f64).max(1.0);
        let eta = (mean_d2 / cap as f64) * 0.92_f64.powi(t);
        if !eta.is_finite() {
            break;
        }
        let mut mean_psi = 0.0_f64;
        for r in 0..k_target {
            psi[r] += eta * (cap - loads[r]) as f64;
            mean_psi += psi[r];
        }
        mean_psi /= k_target as f64;
        for p in &mut psi {
            *p -= mean_psi;
        }
        // Recenter non-empty cells every 5 steps during first 25 iterations and immediately
        // refresh `top_cands` so cached squared distances never go stale.
        if t < 25 && t % 5 == 4 {
            sx.fill(0.0);
            sy.fill(0.0);
            for (u, &r) in assign.iter().enumerate().skip(1) {
                let w = inst.demands[u] as f64;
                sx[r] += w * inst.coords[u].0;
                sy[r] += w * inst.coords[u].1;
            }
            for r in 0..k_target {
                if loads[r] > 0 {
                    let inv = 1.0 / loads[r] as f64;
                    cent[r] = (sx[r] * inv, sy[r] * inv);
                }
            }
            refresh_cands(&cent, &mut top_cands, &mut buf);
        }
    }

    if Instant::now() >= deadline {
        return None;
    }

    // 3. Build IlsState from power-diagram cells (ordered by depot polar angle, then exact meta recompute).
    let mut cells: Vec<Vec<usize>> = vec![Vec::new(); k_target];
    for u in 1..n {
        cells[assign[u]].push(u);
    }
    let mut st = IlsState {
        prev: vec![0; n],
        next: vec![0; n],
        d_prev: vec![0; n],
        d_next: vec![0; n],
        route_of: vec![0; n],
        cum_load: vec![0; n],
        pos: vec![0u32; n],
        r_head: vec![0; k_target],
        r_tail: vec![0; k_target],
        r_load: vec![0; k_target],
        r_len: vec![0; k_target],
        r_cost: vec![0; k_target],
        free_routes: Vec::new(),
        total_cost: 0,
        total_overload: 0,
        active_routes: 0,
    };
    for (r, cell) in cells.iter_mut().enumerate() {
        if cell.is_empty() {
            continue;
        }
        cell.sort_unstable_by(|&a, &b| inst.polar_angle[a].total_cmp(&inst.polar_angle[b]));
        st.r_head[r] = cell[0];
        for i in 0..cell.len() {
            let u = cell[i];
            st.prev[u] = if i == 0 { 0 } else { cell[i - 1] };
            st.next[u] = if i + 1 == cell.len() { 0 } else { cell[i + 1] };
        }
        st.recompute_route_meta(inst, cache, r);
        st.total_cost += st.r_cost[r];
        st.total_overload += route_overload(st.r_load[r], cap);
        st.active_routes += 1;
    }
    st.compact_routes();

    // 4. Repair residual integer overload via augmenting chains + penalized LS/SWAP*.
    let mut undo = UndoLog::new(st.r_head.len() + 64);
    let mut frontier = DirtyFrontier::new(n);
    let mut touched_routes = Vec::with_capacity(64);
    let mut route_seen = vec![0u32; st.r_head.len() + 64];
    let mut route_stamp = 0u32;
    let mut swap_star_scratch = SwapStarScratch::new();

    if st.total_overload > 0 {
        repair_via_augmenting_chains(inst, cache, &mut st, &mut undo, &mut frontier, 256);
    }
    if st.total_overload > 0 {
        // Begin an active undo transaction so `repair_infeasible_state` tracks all touched routes
        // for both its strict feasibility barrier and its feasible polish pass.
        undo.begin(&st);
        frontier.clear();
        for r in 0..st.r_head.len() {
            if st.r_len[r] > 0 && st.r_load[r] > cap {
                let mut cur = st.r_head[r];
                while cur != 0 {
                    frontier.push(cur);
                    cur = st.next[cur];
                }
            }
        }
        let ok = repair_infeasible_state(
            inst,
            cache,
            &mut st,
            &mut undo,
            &mut frontier,
            &mut touched_routes,
            &mut route_seen,
            &mut route_stamp,
            &mut swap_star_scratch,
            ls_gran,
            use_swap_star,
            (pen_0 / 2).max(1),
            pen_max,
            8,
            4 * n,
        );
        undo.commit();
        if !ok {
            return None;
        }
    }

    // Hard feasibility barrier: unconditionally discard if ANY route violates capacity.
    if st.total_overload != 0 || st.r_load.iter().any(|&l| l > cap) {
        return None;
    }

    // Full strictly-feasible polish + optional SWAP*.
    frontier.clear();
    for u in 1..n {
        frontier.push(u);
    }
    local_search_dirty::<false>(
        inst,
        cache,
        &mut st,
        &mut frontier,
        &mut undo,
        ls_gran,
        0,
        10 * n,
    );
    if use_swap_star {
        touched_routes.clear();
        for (r, &len) in st.r_len.iter().enumerate() {
            if len > 0 {
                touched_routes.push(r);
            }
        }
        if swap_star_touched::<false>(
            inst,
            cache,
            &mut st,
            &touched_routes,
            &mut undo,
            &mut frontier,
            &mut route_seen,
            &mut route_stamp,
            &mut swap_star_scratch,
            0,
        ) {
            local_search_dirty::<false>(
                inst,
                cache,
                &mut st,
                &mut frontier,
                &mut undo,
                ls_gran,
                0,
                10 * n,
            );
        }
    }
    st.compact_routes();
    Some(st)
}

/// Exact O(m^3) Linear Assignment Problem (potential-based shortest augmenting path / Hungarian)
/// over an `m x m` row-major `i64` cost matrix. Returns `row_to_col[i] = j`.
/// Only invoked on small/windowed subproblems (`m <= 250`, `< 1.5 ms` in release).
fn solve_lap_i64(m: usize, cost: &[i64]) -> Vec<usize> {
    if m == 0 {
        return Vec::new();
    }
    const INF: i64 = i64::MAX / 4;
    // Ensure potentials and edge weights stay strictly below INF without i64 overflow.
    let safe_limit: i64 = (INF / ((m as i64).max(1) * 4)).max(1);
    let max_abs = cost
        .iter()
        .fold(0i64, |acc, &c| acc.max(c.saturating_abs()));
    let scaled_buf: Vec<i64>;
    let cost_ref: &[i64] = if max_abs > safe_limit {
        let scale = (safe_limit as f64) / (max_abs as f64);
        scaled_buf = cost
            .iter()
            .map(|&c| {
                ((c as f64) * scale)
                    .round()
                    .clamp(-(safe_limit as f64), safe_limit as f64) as i64
            })
            .collect();
        &scaled_buf
    } else {
        cost
    };
    let mut u = vec![0i64; m + 1];
    let mut v = vec![0i64; m + 1];
    let mut p = vec![0usize; m + 1];
    let mut way = vec![0usize; m + 1];
    let mut minv = vec![0i64; m + 1];
    let mut used = vec![false; m + 1];

    for i in 1..=m {
        p[0] = i;
        let mut j0 = 0usize;
        minv.fill(INF);
        used.fill(false);
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let row_off = (i0 - 1) * m;
            let mut delta = INF;
            let mut j1 = 0usize;
            for j in 1..=m {
                if !used[j] {
                    let cur = cost_ref[row_off + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }
    let mut row_to_col = vec![0usize; m];
    for j in 1..=m {
        if p[j] > 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

fn exact_fit_pack_inner(
    vals: &[i32],
    counts: &[usize],
    cap: i32,
    k_target: usize,
    stratified: bool,
    deadline: Option<Instant>,
) -> Option<Vec<Vec<usize>>> {
    let num_d = vals.len();
    let mut rem = counts.to_vec();

    // Phase 1: Optionally deal floor(count[v] / k_target) copies of each demand class to every bin.
    let mut bins_d: Vec<Vec<usize>> = vec![Vec::new(); k_target];
    let mut bin_load: Vec<i32> = vec![0; k_target];
    if stratified {
        for idx in 0..num_d {
            let q = rem[idx] / k_target;
            if q > 0 {
                let v = vals[idx];
                for k in 0..k_target {
                    for _ in 0..q {
                        bins_d[k].push(idx);
                    }
                    bin_load[k] += (q as i32) * v;
                }
                rem[idx] -= q * k_target;
            }
        }
    }

    // Phase 2: Fill residual bin capacity via bounded subset-sum DP (exact cap first).
    let mut parent: Vec<i32> = Vec::with_capacity((cap as usize) + 1);
    let mut order: Vec<usize> = (0..num_d).collect();
    for k in 0..k_target {
        if deadline.is_some_and(|dl| Instant::now() >= dl) {
            return None;
        }
        let need = cap - bin_load[k];
        let tot_rem: i64 = (0..num_d).map(|i| (vals[i] as i64) * (rem[i] as i64)).sum();
        if tot_rem == 0 || need <= 0 {
            continue;
        }
        let tot_cap_left: i64 = bin_load[k..k_target]
            .iter()
            .map(|&l| (cap - l) as i64)
            .sum();
        let slack_left = (tot_cap_left - tot_rem).max(0);
        let max_sl = (need as i64).min(slack_left) as usize;
        let need_u = need as usize;

        order.sort_unstable_by(|&a, &b| rem[b].cmp(&rem[a]).then_with(|| vals[b].cmp(&vals[a])));

        parent.clear();
        parent.resize(need_u + 1, -1);
        parent[0] = -2;
        for &idx in &order {
            if deadline.is_some_and(|dl| Instant::now() >= dl) {
                return None;
            }
            if rem[idx] == 0 {
                continue;
            }
            let v = vals[idx] as usize;
            if v > need_u {
                continue;
            }
            let copies = rem[idx].min(need_u / v);
            for _ in 0..copies {
                for s in (0..=(need_u - v)).rev() {
                    if parent[s] != -1 && parent[s + v] == -1 {
                        parent[s + v] = idx as i32;
                    }
                }
                if parent[need_u] != -1 {
                    break;
                }
            }
            if parent[need_u] != -1 {
                break;
            }
        }

        let mut chosen_t: Option<usize> = None;
        for sl in 0..=max_sl {
            let t = need_u - sl;
            if parent[t] != -1 {
                chosen_t = Some(t);
                break;
            }
        }
        if let Some(mut cur) = chosen_t {
            while cur > 0 {
                let idx = parent[cur] as usize;
                bins_d[k].push(idx);
                rem[idx] -= 1;
                bin_load[k] += vals[idx];
                cur -= vals[idx] as usize;
            }
        } else {
            // Greedy fallback for bin k
            for idx in 0..num_d {
                let v = vals[idx];
                while rem[idx] > 0 && bin_load[k] + v <= cap {
                    bins_d[k].push(idx);
                    rem[idx] -= 1;
                    bin_load[k] += v;
                }
            }
        }
    }

    if rem.iter().any(|&c| c > 0) || bin_load.iter().any(|&l| l > cap) {
        return None;
    }
    Some(bins_d)
}

/// Stratified Exact-Fit 1D Packer for discrete demands with `|D| <= 32`.
/// Deals `floor(count[v] / k_target)` copies of each demand value `v` to every bin
/// (preventing monoculture bins), then fills residual bin capacity via exact-fit bounded
/// subset-sum DP (falling back to unstratified exact-fit if needed). Returns `Some((vals, bins_d))`
/// of length `k_target` with 0 unplaced items and 0 capacity violations, or `None`.
fn stratified_exact_fit_pack(
    demands: &[i32],
    cap: i32,
    k_target: usize,
    deadline: Option<Instant>,
) -> Option<(Vec<i32>, Vec<Vec<usize>>)> {
    if cap <= 0 || cap > 4096 || k_target < 2 || demands.len() <= 2 {
        return None;
    }
    let mut counts: Vec<(i32, usize)> = Vec::new();
    for &d in &demands[1..] {
        if d <= 0 || d > cap {
            return None;
        }
        if let Some(entry) = counts.iter_mut().find(|(v, _)| *v == d) {
            entry.1 += 1;
        } else {
            if counts.len() >= 32 {
                return None;
            }
            counts.push((d, 1));
        }
    }
    counts.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
    let vals: Vec<i32> = counts.iter().map(|&(v, _)| v).collect();
    let cnts: Vec<usize> = counts.iter().map(|&(_, c)| c).collect();

    if let Some(bins_d) = exact_fit_pack_inner(&vals, &cnts, cap, k_target, true, deadline) {
        return Some((vals, bins_d));
    }
    if deadline.is_some_and(|dl| Instant::now() >= dl) {
        return None;
    }
    let bins_d = exact_fit_pack_inner(&vals, &cnts, cap, k_target, false, deadline)?;
    Some((vals, bins_d))
}

/// Order a route's customers by cheapest insertion + intra-route 2-opt.
fn cheapest_insertion_order(inst: &CvrpInstance, custs: &[usize]) -> Vec<usize> {
    if custs.len() <= 2 {
        return custs.to_vec();
    }
    let mut route: Vec<usize> = Vec::with_capacity(custs.len());
    // Start with the customer farthest from the depot.
    let mut first_idx = 0usize;
    let mut best_d0 = -1i64;
    for (i, &u) in custs.iter().enumerate() {
        let d0 = inst.d_i64(0, u);
        if d0 > best_d0 {
            best_d0 = d0;
            first_idx = i;
        }
    }
    route.push(custs[first_idx]);
    for (i, &u) in custs.iter().enumerate() {
        if i == first_idx {
            continue;
        }
        let mut best_pos = 0usize;
        let mut best_delta = inst.d_i64(0, u) + inst.d_i64(u, route[0]) - inst.d_i64(0, route[0]);
        for p in 0..route.len().saturating_sub(1) {
            let a = route[p];
            let b = route[p + 1];
            let delta = inst.d_i64(a, u) + inst.d_i64(u, b) - inst.d_i64(a, b);
            if delta < best_delta {
                best_delta = delta;
                best_pos = p + 1;
            }
        }
        let last = *route.last().unwrap();
        let end_delta = inst.d_i64(last, u) + inst.d_i64(u, 0) - inst.d_i64(last, 0);
        if end_delta < best_delta {
            best_pos = route.len();
        }
        route.insert(best_pos, u);
    }
    // Quick intra-route 2-opt polish.
    let m = route.len();
    if m >= 3 {
        let mut improved = true;
        while improved {
            improved = false;
            for i in 0..m - 1 {
                let a = if i == 0 { 0 } else { route[i - 1] };
                let b = route[i];
                for j in (i + 1)..m {
                    let c = route[j];
                    let e = if j + 1 == m { 0 } else { route[j + 1] };
                    if inst.d_i64(a, c) + inst.d_i64(b, e) < inst.d_i64(a, b) + inst.d_i64(c, e) {
                        route[i..=j].reverse();
                        improved = true;
                        break;
                    }
                }
                if improved {
                    break;
                }
            }
        }
    }
    route
}

#[inline]
fn cheapest_ins_delta_slice(inst: &CvrpInstance, u: usize, route: &[usize]) -> i64 {
    if route.is_empty() {
        return inst.d_i64(0, u) + inst.d_i64(u, 0);
    }
    let mut best = inst.d_i64(0, u) + inst.d_i64(u, route[0]) - inst.d_i64(0, route[0]);
    for w in route.windows(2) {
        let delta = inst.d_i64(w[0], u) + inst.d_i64(u, w[1]) - inst.d_i64(w[0], w[1]);
        if delta < best {
            best = delta;
        }
    }
    let last = *route.last().unwrap();
    let end_d = inst.d_i64(last, u) + inst.d_i64(u, 0) - inst.d_i64(last, 0);
    if end_d < best {
        best = end_d;
    }
    best
}

/// Stratified Exact-Fit 1D Packer + Windowed Demand-Class LAP (`|V_v| <= 250`) `K = K_min` Seeder.
/// Strictly guarded to 1D discrete demands (`|D| <= 32`, `cap <= 4096`) and respects `deadline`.
/// Guarantees 0 capacity violations (`recompute_route_meta` + `compact_routes()`, unconditionally
/// discarded if any route overflows), polishes with `local_search_dirty` + optional `SWAP*`.
#[allow(clippy::too_many_arguments)]
fn init_stratified_dc_lap(
    inst: &CvrpInstance,
    cache: &SparseCache,
    k_target: usize,
    rng: &mut Rng,
    ls_gran: usize,
    use_swap_star: bool,
    deadline: Instant,
) -> Option<IlsState> {
    let n = inst.num_nodes;
    let m = n.saturating_sub(1);
    let cap = inst.capacity;
    if k_target < 2
        || k_target >= m
        || m < 4
        || n > 2_000
        || (m / k_target) > 10
        || n.saturating_mul(k_target) > 2_500_000
        || Instant::now() >= deadline
    {
        return None;
    }

    let (vals, bins_d) = stratified_exact_fit_pack(&inst.demands, cap, k_target, Some(deadline))?;
    let num_d = vals.len();
    let mut by_val: Vec<Vec<usize>> = vec![Vec::new(); num_d];
    for (u, &d) in inst.demands.iter().enumerate().take(n).skip(1) {
        let idx = vals.iter().position(|&v| v == d)?;
        by_val[idx].push(u);
    }

    // 1. Deterministic D^2 k-means++ seeding of k_target centroids + 6 Lloyd steps.
    let mut cent: Vec<(f64, f64)> = Vec::with_capacity(k_target);
    let first = 1 + rng.gen_range(m);
    cent.push(inst.coords[first]);
    let mut min_d2 = vec![f64::INFINITY; n];
    for (u, distance) in min_d2.iter_mut().enumerate().skip(1) {
        let dx = inst.coords[u].0 - cent[0].0;
        let dy = inst.coords[u].1 - cent[0].1;
        *distance = dx * dx + dy * dy;
    }
    for _ in 1..k_target {
        let sum_d2: f64 = min_d2[1..n].iter().sum();
        let chosen = if sum_d2 <= 1e-12 {
            1 + rng.gen_range(m)
        } else {
            let mut target = rng.gen_f64() * sum_d2;
            let mut pick = n - 1;
            for (u, &d2) in min_d2.iter().enumerate().take(n).skip(1) {
                target -= d2;
                if target <= 0.0 {
                    pick = u;
                    break;
                }
            }
            pick
        };
        let (cx, cy) = inst.coords[chosen];
        cent.push((cx, cy));
        for (u, md) in min_d2.iter_mut().enumerate().take(n).skip(1) {
            let dx = inst.coords[u].0 - cx;
            let dy = inst.coords[u].1 - cy;
            let d2 = dx * dx + dy * dy;
            if d2 < *md {
                *md = d2;
            }
        }
    }
    let mut sx = vec![0.0f64; k_target];
    let mut sy = vec![0.0f64; k_target];
    let mut cnt = vec![0usize; k_target];
    for _ in 0..6 {
        sx.fill(0.0);
        sy.fill(0.0);
        cnt.fill(0);
        for &(ux, uy) in inst.coords.iter().take(n).skip(1) {
            let mut best_k = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (k, &(cx, cy)) in cent.iter().enumerate() {
                let d2 = (ux - cx) * (ux - cx) + (uy - cy) * (uy - cy);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            sx[best_k] += ux;
            sy[best_k] += uy;
            cnt[best_k] += 1;
        }
        for k in 0..k_target {
            if cnt[k] > 0 {
                cent[k] = (sx[k] / cnt[k] as f64, sy[k] / cnt[k] as f64);
            }
        }
    }

    // Precompute per-demand-class slot lists (which bin k needs demand class idx).
    let mut class_slots: Vec<Vec<usize>> = vec![Vec::new(); num_d];
    for (k, bd) in bins_d.iter().enumerate() {
        for &d_idx in bd {
            class_slots[d_idx].push(k);
        }
    }

    // 2. 3 Barycenter Windowed Demand-Class LAP iterations (|V_v| <= 250 per LAP).
    const MAX_WIN: usize = 200;
    const LAP_INF: i64 = i64::MAX / 4;
    const LAP_WEIGHT_CAP: f64 = (LAP_INF / 1024) as f64;
    // Centroids lie inside the customer bounding box, so bounding-box diagonal upper-bounds every
    // customer-to-centroid distance and lets us normalize LAP weights strictly below INF / 4.
    let (mut min_x, mut max_x) = (inst.coords[1].0, inst.coords[1].0);
    let (mut min_y, mut max_y) = (inst.coords[1].1, inst.coords[1].1);
    for &(x, y) in inst.coords.iter().take(n).skip(2) {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let max_dist = (max_x - min_x).hypot(max_y - min_y);
    let lap_scale = if max_dist.is_finite() && max_dist * 16.0 > LAP_WEIGHT_CAP {
        LAP_WEIGHT_CAP / max_dist
    } else {
        16.0
    };
    let (dep_x, dep_y) = inst.coords[0];
    let mut bins: Vec<Vec<usize>> = vec![Vec::new(); k_target];
    let mut cost_mat: Vec<i64> = Vec::new();
    let mut cust_ord: Vec<usize> = Vec::new();
    let mut slot_ord: Vec<usize> = Vec::new();

    for b_it in 0..3 {
        if Instant::now() >= deadline {
            return None;
        }
        let angle_shift = (b_it as f64) * (std::f64::consts::TAU / 3.0);
        for b in &mut bins {
            b.clear();
        }
        let cent_angles: Vec<f64> = cent
            .iter()
            .map(|&(cx, cy)| ((cy - dep_y).atan2(cx - dep_x) + angle_shift).rem_euclid(std::f64::consts::TAU))
            .collect();

        for d_idx in 0..num_d {
            if Instant::now() >= deadline {
                return None;
            }
            let custs = &by_val[d_idx];
            let slots = &class_slots[d_idx];
            let mv = custs.len();
            if mv == 0 || mv != slots.len() {
                continue;
            }
            if mv <= 250 {
                cost_mat.clear();
                cost_mat.reserve(mv * mv);
                for &u in custs {
                    let (ux, uy) = inst.coords[u];
                    for &k in slots {
                        let (cx, cy) = cent[k];
                        let dist = ((ux - cx).hypot(uy - cy) * lap_scale)
                            .round()
                            .clamp(0.0, LAP_WEIGHT_CAP) as i64;
                        cost_mat.push(dist);
                    }
                }
                let perm = solve_lap_i64(mv, &cost_mat);
                for (i, &j) in perm.iter().enumerate() {
                    bins[slots[j]].push(custs[i]);
                }
            } else {
                // Spatial windowing: sort customers and slots by shifted depot polar angle
                // and solve independent exact LAPs of size <= 250.
                cust_ord.clear();
                cust_ord.extend_from_slice(custs);
                cust_ord.sort_unstable_by(|&a, &b| {
                    let aa = (inst.polar_angle[a] + angle_shift).rem_euclid(std::f64::consts::TAU);
                    let bb = (inst.polar_angle[b] + angle_shift).rem_euclid(std::f64::consts::TAU);
                    aa.total_cmp(&bb)
                });
                slot_ord.clear();
                slot_ord.extend_from_slice(slots);
                slot_ord.sort_unstable_by(|&a, &b| cent_angles[a].total_cmp(&cent_angles[b]));

                let mut start_i = 0usize;
                while start_i < mv {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    let rem_len = mv - start_i;
                    let w = if rem_len <= 250 { rem_len } else { MAX_WIN };
                    let c_slice = &cust_ord[start_i..start_i + w];
                    let s_slice = &slot_ord[start_i..start_i + w];
                    cost_mat.clear();
                    cost_mat.reserve(w * w);
                    for &u in c_slice {
                        let (ux, uy) = inst.coords[u];
                        for &k in s_slice {
                            let (cx, cy) = cent[k];
                            let dist = ((ux - cx).hypot(uy - cy) * lap_scale)
                                .round()
                                .clamp(0.0, LAP_WEIGHT_CAP) as i64;
                            cost_mat.push(dist);
                        }
                    }
                    let perm = solve_lap_i64(w, &cost_mat);
                    for (i, &j) in perm.iter().enumerate() {
                        bins[s_slice[j]].push(c_slice[i]);
                    }
                    start_i += w;
                }
            }
        }
        // Update barycenters from current bins.
        for k in 0..k_target {
            if !bins[k].is_empty() {
                let mut bx = 0.0;
                let mut by = 0.0;
                for &u in &bins[k] {
                    bx += inst.coords[u].0;
                    by += inst.coords[u].1;
                }
                let inv = 1.0 / (bins[k].len() as f64);
                cent[k] = (bx * inv, by * inv);
            }
        }
    }

    // 3. Build routes via cheapest insertion + 4 rounds of Route-Sequence Windowed DC-LAP + PC-LAP.
    let mut routes: Vec<Vec<usize>> = bins
        .iter()
        .map(|b| cheapest_insertion_order(inst, b))
        .collect();

    let route_slice_cost = |r: &[usize]| -> i64 {
        if r.is_empty() {
            return 0;
        }
        let mut c = inst.d_i64(0, r[0]);
        for w in r.windows(2) {
            c += inst.d_i64(w[0], w[1]);
        }
        c += inst.d_i64(*r.last().unwrap(), 0);
        c
    };

    let cheapest_pair_delta = |u: usize, w: usize, r: &[usize]| -> i64 {
        let duw = inst.d_i64(u, w);
        if r.is_empty() {
            let c1 = inst.d_i64(0, u) + duw + inst.d_i64(w, 0);
            let c2 = inst.d_i64(0, w) + duw + inst.d_i64(u, 0);
            return c1.min(c2);
        }
        // Adjacent insertion (u->w or w->u) into any single edge
        let mut best = (inst.d_i64(0, u) + duw + inst.d_i64(w, r[0]) - inst.d_i64(0, r[0]))
            .min(inst.d_i64(0, w) + duw + inst.d_i64(u, r[0]) - inst.d_i64(0, r[0]));
        for win in r.windows(2) {
            let dab = inst.d_i64(win[0], win[1]);
            let v1 = inst.d_i64(win[0], u) + duw + inst.d_i64(w, win[1]) - dab;
            let v2 = inst.d_i64(win[0], w) + duw + inst.d_i64(u, win[1]) - dab;
            best = best.min(v1).min(v2);
        }
        let last = *r.last().unwrap();
        let da0 = inst.d_i64(last, 0);
        let e1 = inst.d_i64(last, u) + duw + inst.d_i64(w, 0) - da0;
        let e2 = inst.d_i64(last, w) + duw + inst.d_i64(u, 0) - da0;
        best = best.min(e1).min(e2);
        // Independent insertion approximation: best single delta for u + best single delta for w
        let sep = cheapest_ins_delta_slice(inst, u, r) + cheapest_ins_delta_slice(inst, w, r);
        best.min(sep)
    };

    for rd in 0..4 {
        if Instant::now() >= deadline {
            break;
        }
        let angle_shift = (rd as f64) * std::f64::consts::FRAC_PI_2;
        // 3a. Route-Sequence Windowed DC-LAP (1 slot per route per demand class v).
        for (d_idx, &v) in vals.iter().enumerate() {
            if Instant::now() >= deadline {
                break;
            }
            let mut entries: Vec<(usize, usize, usize)> = Vec::new();
            for (k, r) in routes.iter().enumerate() {
                let mut match_count = 0usize;
                let mut chosen: Option<(usize, usize)> = None;
                for (pos, &u) in r.iter().enumerate() {
                    if inst.demands[u] == v {
                        if match_count == (rd + d_idx) % (match_count + 1) {
                            chosen = Some((pos, u));
                        }
                        match_count += 1;
                    }
                }
                if let Some((pos, u)) = chosen {
                    entries.push((k, pos, u));
                }
            }
            let mv = entries.len();
            if mv < 2 {
                continue;
            }
            if mv > 250 {
                entries.sort_unstable_by(|a, b| {
                    let aa =
                        (inst.polar_angle[a.2] + angle_shift).rem_euclid(std::f64::consts::TAU);
                    let bb =
                        (inst.polar_angle[b.2] + angle_shift).rem_euclid(std::f64::consts::TAU);
                    aa.total_cmp(&bb)
                });
            }
            let mut start_i = 0usize;
            while start_i < mv {
                if Instant::now() >= deadline {
                    break;
                }
                let rem_len = mv - start_i;
                let w = if rem_len <= 250 { rem_len } else { MAX_WIN };
                let slice = &entries[start_i..start_i + w];

                let mut reduced: Vec<Vec<usize>> = Vec::with_capacity(w);
                for &(k, pos, _) in slice {
                    let mut rr = routes[k].clone();
                    rr.remove(pos);
                    reduced.push(rr);
                }
                cost_mat.clear();
                cost_mat.reserve(w * w);
                let mut orig_cost = 0i64;
                for (i, &(_, _, u)) in slice.iter().enumerate() {
                    for (j, rr) in reduced.iter().enumerate() {
                        let d_ins = cheapest_ins_delta_slice(inst, u, rr);
                        if i == j {
                            orig_cost += d_ins;
                        }
                        cost_mat.push(d_ins);
                    }
                }
                let perm = solve_lap_i64(w, &cost_mat);
                let new_cost: i64 = perm
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| cost_mat[i * w + j])
                    .sum();
                if new_cost < orig_cost {
                    // Verify true post-resequence route costs strictly beat the original routes
                    // before committing (since heuristic resequencing can occasionally regress).
                    let mut old_tot = 0i64;
                    let mut new_tot = 0i64;
                    let mut cands: Vec<(usize, Vec<usize>)> = Vec::with_capacity(w);
                    for (i, &j) in perm.iter().enumerate() {
                        if i == j {
                            continue;
                        }
                        let u = slice[i].2;
                        let target_k = slice[j].0;
                        old_tot += route_slice_cost(&routes[target_k]);

                        let mut direct = reduced[j].clone();
                        let mut best_pos = 0usize;
                        if !direct.is_empty() {
                            let mut best_d = inst.d_i64(0, u) + inst.d_i64(u, direct[0])
                                - inst.d_i64(0, direct[0]);
                            for p in 0..direct.len().saturating_sub(1) {
                                let delta = inst.d_i64(direct[p], u)
                                    + inst.d_i64(u, direct[p + 1])
                                    - inst.d_i64(direct[p], direct[p + 1]);
                                if delta < best_d {
                                    best_d = delta;
                                    best_pos = p + 1;
                                }
                            }
                            let last = *direct.last().unwrap();
                            let end_d =
                                inst.d_i64(last, u) + inst.d_i64(u, 0) - inst.d_i64(last, 0);
                            if end_d < best_d {
                                best_pos = direct.len();
                            }
                        }
                        direct.insert(best_pos, u);
                        let direct_c = route_slice_cost(&direct);

                        let mut rr = reduced[j].clone();
                        rr.push(u);
                        let rebuilt = cheapest_insertion_order(inst, &rr);
                        let rebuilt_c = route_slice_cost(&rebuilt);

                        if rebuilt_c < direct_c {
                            new_tot += rebuilt_c;
                            cands.push((target_k, rebuilt));
                        } else {
                            new_tot += direct_c;
                            cands.push((target_k, direct));
                        }
                    }
                    if new_tot < old_tot {
                        for (target_k, cand) in cands {
                            routes[target_k] = cand;
                        }
                    }
                }
                start_i += w;
            }
        }

        // 3b. Sum-Preserving Pair-Class Windowed LAP (PC-LAP): adapts route demand histograms
        // via arbitrary-length global cyclic 2-for-2 exchanges with 0 capacity violation.
        let mut pair_sums: Vec<i32> = Vec::new();
        for &v1 in &vals {
            for &v2 in &vals {
                if v1 <= v2 {
                    let s = v1 + v2;
                    if !pair_sums.contains(&s) {
                        pair_sums.push(s);
                    }
                }
            }
        }
        // Deterministic shuffle of pair sums per round.
        for i in (1..pair_sums.len()).rev() {
            let j = rng.gen_range(i + 1);
            pair_sums.swap(i, j);
        }
        for &sum_s in &pair_sums {
            if Instant::now() >= deadline {
                break;
            }
            let mut entries: Vec<(usize, usize, usize)> = Vec::new(); // (route_k, u, w)
            for (k, r) in routes.iter().enumerate() {
                if r.len() < 2 {
                    continue;
                }
                let mut chosen: Option<(usize, usize)> = None;
                let mut found = 0usize;
                for i in 0..r.len() {
                    for j in (i + 1)..r.len() {
                        if inst.demands[r[i]] + inst.demands[r[j]] == sum_s {
                            found += 1;
                            if rng.gen_range(found) == 0 {
                                chosen = Some((r[i], r[j]));
                            }
                        }
                    }
                }
                if let Some((u, w_node)) = chosen {
                    entries.push((k, u, w_node));
                }
            }
            let mv = entries.len();
            if mv < 3 {
                continue;
            }
            if mv > 250 {
                entries.sort_unstable_by(|a, b| {
                    let aa =
                        (inst.polar_angle[a.1] + angle_shift).rem_euclid(std::f64::consts::TAU);
                    let bb =
                        (inst.polar_angle[b.1] + angle_shift).rem_euclid(std::f64::consts::TAU);
                    aa.total_cmp(&bb)
                });
            }
            let mut start_i = 0usize;
            while start_i < mv {
                if Instant::now() >= deadline {
                    break;
                }
                let rem_len = mv - start_i;
                let w = if rem_len <= 250 { rem_len } else { MAX_WIN };
                let slice = &entries[start_i..start_i + w];

                let mut reduced: Vec<Vec<usize>> = Vec::with_capacity(w);
                for &(k, u, w_node) in slice {
                    let rr: Vec<usize> = routes[k]
                        .iter()
                        .copied()
                        .filter(|&x| x != u && x != w_node)
                        .collect();
                    reduced.push(rr);
                }
                cost_mat.clear();
                cost_mat.reserve(w * w);
                let mut orig_approx = 0i64;
                for (i, &(_, u, w_node)) in slice.iter().enumerate() {
                    for (j, rr) in reduced.iter().enumerate() {
                        let d_ins = cheapest_pair_delta(u, w_node, rr);
                        if i == j {
                            orig_approx += d_ins;
                        }
                        cost_mat.push(d_ins);
                    }
                }
                let perm = solve_lap_i64(w, &cost_mat);
                let new_approx: i64 = perm
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| cost_mat[i * w + j])
                    .sum();
                if new_approx < orig_approx {
                    let mut old_tot = 0i64;
                    let mut new_tot = 0i64;
                    let mut cands: Vec<(usize, Vec<usize>)> = Vec::with_capacity(w);
                    for (i, &j) in perm.iter().enumerate() {
                        if i == j {
                            continue;
                        }
                        let target_k = slice[j].0;
                        old_tot += route_slice_cost(&routes[target_k]);
                        let mut rr = reduced[j].clone();
                        rr.push(slice[i].1);
                        rr.push(slice[i].2);
                        let cand = cheapest_insertion_order(inst, &rr);
                        new_tot += route_slice_cost(&cand);
                        cands.push((target_k, cand));
                    }
                    if new_tot < old_tot {
                        for (target_k, cand) in cands {
                            routes[target_k] = cand;
                        }
                    }
                }
                start_i += w;
            }
        }
    }

    // 4. Construct IlsState, verify strict feasibility, polish with local_search_dirty + optional SWAP*.
    let cap_i64 = cap as i64;
    let mut st = IlsState {
        prev: vec![0; n],
        next: vec![0; n],
        d_prev: vec![0; n],
        d_next: vec![0; n],
        route_of: vec![0; n],
        cum_load: vec![0; n],
        pos: vec![0u32; n],
        r_head: vec![0; k_target],
        r_tail: vec![0; k_target],
        r_load: vec![0; k_target],
        r_len: vec![0; k_target],
        r_cost: vec![0; k_target],
        free_routes: Vec::new(),
        total_cost: 0,
        total_overload: 0,
        active_routes: 0,
    };
    let mut seen_count = 0usize;
    for (r, route) in routes.iter().enumerate() {
        if route.is_empty() {
            continue;
        }
        st.r_head[r] = route[0];
        for i in 0..route.len() {
            let u = route[i];
            st.prev[u] = if i == 0 { 0 } else { route[i - 1] };
            st.next[u] = if i + 1 == route.len() { 0 } else { route[i + 1] };
            seen_count += 1;
        }
        st.recompute_route_meta(inst, cache, r);
        st.total_cost += st.r_cost[r];
        st.total_overload += route_overload(st.r_load[r], cap_i64);
        st.active_routes += 1;
    }
    st.compact_routes();

    // Unconditional hard feasibility barrier.
    if seen_count != m || st.total_overload != 0 || st.r_load.iter().any(|&l| l > cap_i64) {
        return None;
    }

    let mut undo = UndoLog::new(st.r_head.len() + 64);
    let mut frontier = DirtyFrontier::new(n);
    let mut touched_routes = Vec::with_capacity(k_target);
    let mut route_seen = vec![0u32; st.r_head.len() + 64];
    let mut route_stamp = 0u32;
    let mut swap_star_scratch = SwapStarScratch::new();

    for u in 1..n {
        frontier.push(u);
    }
    local_search_dirty::<false>(
        inst,
        cache,
        &mut st,
        &mut frontier,
        &mut undo,
        ls_gran,
        0,
        10 * n,
    );
    if use_swap_star {
        touched_routes.clear();
        for (r, &len) in st.r_len.iter().enumerate() {
            if len > 0 {
                touched_routes.push(r);
            }
        }
        if swap_star_touched::<false>(
            inst,
            cache,
            &mut st,
            &touched_routes,
            &mut undo,
            &mut frontier,
            &mut route_seen,
            &mut route_stamp,
            &mut swap_star_scratch,
            0,
        ) {
            local_search_dirty::<false>(
                inst,
                cache,
                &mut st,
                &mut frontier,
                &mut undo,
                ls_gran,
                0,
                10 * n,
            );
        }
    }
    st.compact_routes();
    if st.total_overload != 0 || st.r_load.iter().any(|&l| l > cap_i64) {
        return None;
    }
    Some(st)
}

/// Fleet-compression route dissolution: dissolves one route from the lightest decile by
/// load into neighboring routes under Lagrangian penalty `pen_start` (never opening a new route),
/// then repairs capacity feasibility via `repair_infeasible_state`.
#[allow(clippy::too_many_arguments)]
fn try_fleet_compression_tunnel(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    rng: &mut Rng,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    removed: &mut Vec<usize>,
    touched_routes: &mut Vec<usize>,
    route_seen: &mut Vec<u32>,
    route_stamp: &mut u32,
    swap_star_scratch: &mut SwapStarScratch,
    ls_gran: usize,
    use_swap_star: bool,
    pen_start: i64,
    pen_max: i64,
    max_ls_moves: usize,
) -> bool {
    let cap = inst.capacity as i64;
    // Collect active routes and pick uniformly from the lightest decile (min-overload barrier).
    touched_routes.clear();
    for (r, &len) in st.r_len.iter().enumerate() {
        if len > 0 {
            touched_routes.push(r);
        }
    }
    if touched_routes.len() <= 1 {
        return false;
    }
    let q_len = (touched_routes.len() / 10).clamp(1, 16).min(touched_routes.len());
    touched_routes.select_nth_unstable_by_key(q_len - 1, |&r| st.r_load[r]);
    let r_star = touched_routes[rng.gen_range(q_len)];

    removed.clear();
    let mut cur = st.r_head[r_star];
    while cur != 0 {
        removed.push(cur);
        cur = st.next[cur];
    }
    for &u in removed.iter() {
        st.remove_node(inst, cache, u, undo);
    }
    // Insert heaviest customers first so they claim available slack cleanly.
    removed.sort_unstable_by_key(|&u| std::cmp::Reverse(inst.demands[u]));

    for &u in removed.iter() {
        let du = inst.demands[u] as i64;
        let mut best_score = i64::MAX;
        let mut best_pos: Option<(usize, usize)> = None;

        let corr = &inst.correlated[u];
        let cdist = &cache.corr_dist[u];
        for idx in 0..corr.len() {
            let nb = corr[idx];
            let rn = st.route_of[nb];
            if rn == r_star || st.r_len[rn] == 0 {
                continue;
            }
            let r_load = st.r_load[rn];
            let ov_pen = pen_start
                .saturating_mul(route_overload(r_load + du, cap) - route_overload(r_load, cap));
            let d_unb = cdist[idx];

            let nx = st.next[nb];
            let d_after = d_unb + cache.dist(inst, u, nx) - st.d_next[nb];
            let s_after = 256i64.saturating_mul(d_after).saturating_add(ov_pen);
            if s_after < best_score {
                best_score = s_after;
                best_pos = Some((rn, nb));
            }

            let p = st.prev[nb];
            let d_before = cache.dist(inst, p, u) + d_unb - st.d_prev[nb];
            let s_before = 256i64.saturating_mul(d_before).saturating_add(ov_pen);
            if s_before < best_score {
                best_score = s_before;
                best_pos = Some((rn, p));
            }
        }

        // Fallback if all correlated neighbors belonged to r_star: scan all active routes != r_star.
        if best_pos.is_none() {
            for rn in 0..st.r_head.len() {
                if rn == r_star || st.r_len[rn] == 0 {
                    continue;
                }
                let r_load = st.r_load[rn];
                let ov_pen = pen_start
                    .saturating_mul(route_overload(r_load + du, cap) - route_overload(r_load, cap));
                let h = st.r_head[rn];
                let d_h = cache.d_depot[u] + cache.dist(inst, u, h) - st.d_prev[h];
                let s_h = 256i64.saturating_mul(d_h).saturating_add(ov_pen);
                if s_h < best_score {
                    best_score = s_h;
                    best_pos = Some((rn, 0));
                }
                let t = st.r_tail[rn];
                let d_t = cache.dist(inst, t, u) + cache.d_depot[u] - st.d_next[t];
                let s_t = 256i64.saturating_mul(d_t).saturating_add(ov_pen);
                if s_t < best_score {
                    best_score = s_t;
                    best_pos = Some((rn, t));
                }
            }
        }

        let Some((rn, after)) = best_pos else {
            return false;
        };
        st.insert_after(inst, cache, u, rn, after, undo);
        frontier.mark_neighborhood(st, u);
    }

    repair_infeasible_state(
        inst,
        cache,
        st,
        undo,
        frontier,
        touched_routes,
        route_seen,
        route_stamp,
        swap_star_scratch,
        ls_gran,
        use_swap_star,
        (pen_start / 2).max(1),
        pen_max,
        8,
        max_ls_moves,
    )
}

/// Solves a CVRP instance using Localized Adaptive ILS (O(1) dirty-frontier granular LS,
/// cached `i64` edge distances, both 2-opt* orientations, 2-step ejection chains, optional SWAP*,
/// and O(|touched routes|) delta-snapshot rollback).
///
/// Returns `cost = 0` with empty routes if `num_nodes <= 1`, or `cost = i64::MAX` with empty
/// routes if `capacity <= 0` or any customer demand is negative or exceeds `capacity`.
pub fn solve_cvrp_ils(inst: &CvrpInstance, cfg: &HgsConfig) -> CvrpSolution {
    if inst.num_nodes <= 1 {
        return CvrpSolution {
            routes: Vec::new(),
            cost: 0,
            iterations: 0,
            elapsed_ms: 0.0,
        };
    }
    let n = inst.num_nodes;
    if inst.capacity <= 0
        || inst.demands.len() < n
        || inst.coords.len() < n
        || inst.demands[1..n]
            .iter()
            .any(|&d| d < 0 || d > inst.capacity)
    {
        return CvrpSolution {
            routes: Vec::new(),
            cost: i64::MAX,
            iterations: 0,
            elapsed_ms: 0.0,
        };
    }
    let (mut min_x, mut max_x) = (inst.coords[0].0, inst.coords[0].0);
    let (mut min_y, mut max_y) = (inst.coords[0].1, inst.coords[0].1);
    for &(x, y) in &inst.coords[1..n] {
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
    }
    let max_span = (max_x - min_x).hypot(max_y - min_y).round();
    let max_allowed_span = ((i64::MAX / 64) as f64) / (n.max(1) as f64);
    if !max_span.is_finite() || max_span > max_allowed_span {
        return CvrpSolution {
            routes: Vec::new(),
            cost: i64::MAX,
            iterations: 0,
            elapsed_ms: 0.0,
        };
    }
    let threads = cfg.threads.max(1);
    if threads == 1 {
        return solve_ils_single(inst, cfg, cfg.seed);
    }

    let mut handles = Vec::with_capacity(threads);
    for t in 0..threads {
        let inst_c = inst.clone();
        let cfg_c = cfg.clone();
        let seed = cfg.seed.wrapping_add((t as u64 + 1) * 1_000_003);
        handles.push(std::thread::spawn(move || {
            solve_ils_single(&inst_c, &cfg_c, seed)
        }));
    }
    let mut best: Option<CvrpSolution> = None;
    for h in handles {
        let sol = h.join().expect("ILS thread panicked");
        if best.as_ref().is_none_or(|b| sol.cost < b.cost) {
            best = Some(sol);
        }
    }
    best.unwrap()
}

fn solve_ils_single(inst: &CvrpInstance, cfg: &HgsConfig, seed: u64) -> CvrpSolution {
    let start = Instant::now();
    let n = inst.num_nodes;
    let cap_i64 = inst.capacity as i64;
    let mut rng = Rng::new(seed);
    let cache = SparseCache::build(inst);

    // 1. Fast O(N log N) Clarke-Wright initial solution (pick best of 3 lambda values)
    let mut state = IlsState::init_clarke_wright(inst, &cache, 1.0);
    for &lam in &[0.8, 1.2] {
        let cand = IlsState::init_clarke_wright(inst, &cache, lam);
        if cand.total_cost < state.total_cost {
            state = cand;
        }
    }

    let mut undo = UndoLog::new(state.r_head.len() + 64);
    let mut frontier = DirtyFrontier::new(n);
    let ls_gran = 25usize;
    let init_max_moves = 10 * n;

    // Initial full dirty-frontier LS + small-route elimination (uncapped for large N)
    frontier.clear();
    for u in 1..n {
        frontier.push(u);
    }
    local_search_dirty::<false>(
        inst,
        &cache,
        &mut state,
        &mut frontier,
        &mut undo,
        ls_gran,
        0,
        init_max_moves,
    );
    try_eliminate_small_routes(inst, &cache, &mut state, &mut undo, &mut frontier);
    local_search_dirty::<false>(
        inst,
        &cache,
        &mut state,
        &mut frontier,
        &mut undo,
        ls_gran,
        0,
        init_max_moves,
    );
    state.compact_routes();

    let mut best_state = state.clone();
    let mut best_cost = state.total_cost;
    let mut best_gen: u64 = 1;
    let mut cur_cost = state.total_cost;

    // Diverse Elite Pool (K = 8) for Bipartite Connected-Component Route Recombination
    // and stagnation restarts.
    let mut elite: Vec<IlsState> = Vec::with_capacity(8);
    let mut elite_hashes: Vec<u64> = Vec::with_capacity(8);
    let mut elite_tested_best_gen: Vec<u64> = Vec::with_capacity(8);
    if best_state.total_overload == 0 {
        elite_hashes.push(state_edge_hash(&best_state));
        elite.push(best_state.clone());
        elite_tested_best_gen.push(0);
    }

    let m_f = (n - 1) as f64;
    let avg_route_len = (m_f / state.active_routes.max(1) as f64).max(2.0);
    let omega_max = (avg_route_len * 3.5)
        .round()
        .clamp(28.0, 72.0)
        .min((m_f * 0.5).max(1.0));
    let omega_min = (avg_route_len * 0.75)
        .round()
        .clamp(8.0, 20.0)
        .min(omega_max)
        .max(1.0);
    let mut omega_f = (omega_min + omega_max) * 0.5;
    let omega_mid = ((omega_min + omega_max) * 0.5).round().max(1.0) as usize;

    let total_secs = cfg.time_limit.as_secs_f64().max(0.05);
    let avg_edge = (best_cost as f64 / (n as f64).max(1.0)).max(1.0);
    let avg_dem = (inst.total_demand as f64 / (n - 1).max(1) as f64).max(1.0);
    let t_init = avg_edge * 0.12;
    let t_final = avg_edge * 0.005;

    // Scale-invariant Lagrangian penalty units: 256 * (2 * avg_edge / avg_dem) [distance/demand].
    let pen_0 = ((256.0 * 2.0 * avg_edge / avg_dem).round() as i64).max(1);
    let pen_max = pen_0.saturating_mul(256).max(256);
    let k_min = (inst
        .total_demand
        .saturating_add(cap_i64 - 1)
        / cap_i64)
        .max(1) as usize;
    let comp_base = (2 * n / omega_mid).max(64);
    let mut comp_interval = comp_base;
    let mut next_comp_iter = comp_base;

    let elite_throttle = (n / (8 * omega_mid)).max(16);
    let rec_cadence = (n / 16).clamp(64, 256);
    let mut last_elite_insert_iter: usize = 0;

    let mut removed: Vec<usize> = Vec::with_capacity(128);
    let mut removed_flag: Vec<u32> = vec![0; n];
    let mut rem_stamp: u32 = 0;
    let mut route_seen: Vec<u32> = vec![0; state.r_head.len() + 128];
    let mut route_stamp: u32 = 0;
    let mut touched_routes: Vec<usize> = Vec::with_capacity(64);
    let mut swap_star_scratch = SwapStarScratch::new();
    let mut rec_scratch = RecombineScratch::new();
    let mut winner_changed: Vec<usize> = Vec::new();

    // Initial SWAP* pass across all active routes (when enabled in config).
    if cfg.use_swap_star {
        touched_routes.clear();
        for (r, &len) in state.r_len.iter().enumerate() {
            if len > 0 {
                touched_routes.push(r);
            }
        }
        if swap_star_touched::<false>(
            inst,
            &cache,
            &mut state,
            &touched_routes,
            &mut undo,
            &mut frontier,
            &mut route_seen,
            &mut route_stamp,
            &mut swap_star_scratch,
            0,
        ) {
            local_search_dirty::<false>(
                inst,
                &cache,
                &mut state,
                &mut frontier,
                &mut undo,
                ls_gran,
                0,
                init_max_moves,
            );
            state.compact_routes();
            if state.total_cost < best_cost && state.total_overload == 0 {
                best_cost = state.total_cost;
                best_state = state.clone();
                best_gen += 1;
                cur_cost = best_cost;
                insert_elite(
                    &mut elite,
                    &mut elite_hashes,
                    &mut elite_tested_best_gen,
                    &best_state,
                    8,
                );
            }
        }
    }

    // Initial fleet-compression attempts if Clarke-Wright started with K > K_min
    // (capped at 20% of time budget so very large instances never stall at startup).
    let startup_cap = cfg.time_limit / 5;
    let startup_deadline = start + startup_cap;
    for _ in 0..2 {
        if state.active_routes <= k_min || Instant::now() >= startup_deadline {
            break;
        }
        let old_k = state.active_routes;
        undo.begin(&state);
        frontier.clear();
        let repaired = try_fleet_compression_tunnel(
            inst,
            &cache,
            &mut state,
            &mut rng,
            &mut undo,
            &mut frontier,
            &mut removed,
            &mut touched_routes,
            &mut route_seen,
            &mut route_stamp,
            &mut swap_star_scratch,
            ls_gran,
            cfg.use_swap_star,
            pen_0,
            pen_max,
            (16 * omega_mid).max(2_000),
        );
        if repaired
            && state.total_overload == 0
            && state.active_routes < old_k
            && (state.total_cost as f64) <= (best_cost as f64) * 1.03
        {
            cur_cost = state.total_cost;
            undo.commit();
            state.compact_routes();
            if cur_cost < best_cost {
                best_cost = cur_cost;
                best_state = state.clone();
                best_gen += 1;
                insert_elite(
                    &mut elite,
                    &mut elite_hashes,
                    &mut elite_tested_best_gen,
                    &best_state,
                    8,
                );
            }
        } else {
            undo.rollback(inst, &cache, &mut state);
        }
    }

    // Capacitated Power-Diagram / Balanced Clustering K_min initializer when CW + startup
    // compression still has K > K_min (zero overhead when already at K_min).
    if state.active_routes > k_min
        && Instant::now() < startup_deadline
        && let Some(pd_state) = init_power_diagram_clusters(
            inst,
            &cache,
            k_min,
            &mut rng,
            ls_gran,
            cfg.use_swap_star,
            pen_0,
            pen_max,
            startup_deadline,
        )
    {
        if pd_state.total_cost < best_cost {
            best_cost = pd_state.total_cost;
            best_state = pd_state.clone();
            best_gen += 1;
            insert_elite(
                &mut elite,
                &mut elite_hashes,
                &mut elite_tested_best_gen,
                &best_state,
                8,
            );
            state = pd_state;
            cur_cost = best_cost;
        } else if pd_state.active_routes < state.active_routes {
            insert_elite(
                &mut elite,
                &mut elite_hashes,
                &mut elite_tested_best_gen,
                &pd_state,
                8,
            );
            if (pd_state.total_cost as f64) <= (best_cost as f64) * 1.04 {
                state = pd_state;
                cur_cost = state.total_cost;
            }
        }
    }

    // Stratified Exact-Fit 1D Packer + Windowed Demand-Class LAP K = K_min seeder
    // (strictly guarded to discrete 1D demands |D| <= 32, active_routes > k_min, |V_v| <= 250).
    if state.active_routes > k_min
        && Instant::now() < startup_deadline
        && let Some(dc_state) = init_stratified_dc_lap(
            inst,
            &cache,
            k_min,
            &mut rng,
            ls_gran,
            cfg.use_swap_star,
            startup_deadline,
        )
    {
        if dc_state.total_cost < best_cost {
            best_cost = dc_state.total_cost;
            best_state = dc_state.clone();
            best_gen += 1;
            insert_elite(
                &mut elite,
                &mut elite_hashes,
                &mut elite_tested_best_gen,
                &best_state,
                8,
            );
            state = dc_state;
            cur_cost = best_cost;
        } else if dc_state.active_routes < state.active_routes {
            insert_elite(
                &mut elite,
                &mut elite_hashes,
                &mut elite_tested_best_gen,
                &dc_state,
                8,
            );
            if (dc_state.total_cost as f64) <= (best_cost as f64) * 1.05 {
                state = dc_state;
                cur_cost = state.total_cost;
            }
        }
    }

    // Smooth set-partitioning dual-guided ruin seeding (`L_tau(pi)`).
    // Gated to n <= 2500 so the bounded pool (4000 routes / 60k nnz) stays dense enough
    // for useful dual estimates while larger maps (N > 2500) incur zero overhead.
    let use_dual = n <= 2_500;
    let mut dual_pool = if use_dual {
        DualRoutePool::new(n, 4_000, 60_000)
    } else {
        DualRoutePool::new(0, 0, 0)
    };
    if use_dual {
        dual_pool.warm_start_from_state(&best_state);
        for e in &elite {
            dual_pool.record_state(e);
        }
        dual_pool.record_state(&state);
    }

    let mut iterations: usize = 0;
    let mut no_improve: usize = 0;
    let mut frac: f64 = 0.0;

    loop {
        if (iterations & 31) == 0 {
            let elapsed = start.elapsed();
            if elapsed >= cfg.time_limit {
                break;
            }
            frac = (elapsed.as_secs_f64() / total_secs).clamp(0.0, 1.0);
        }
        iterations += 1;

        // Periodically solve smooth set-partitioning dual over pooled routes
        // and refresh top high-reduced-cost routes for dual-guided ruin seeding.
        if use_dual {
            if iterations == 150 || iterations.is_multiple_of(500) {
                dual_pool.record_state(&state);
                dual_pool.record_state(&best_state);
                if dual_pool.routes.len() >= 64 {
                    dual_pool.solve_entropic_bb(avg_edge);
                    dual_pool.refresh_hot_rc(&state, &mut rng);
                }
            } else if dual_pool.has_duals && (iterations & 15) == 0 {
                dual_pool.refresh_hot_rc(&state, &mut rng);
            }
            if (iterations & 63) == 0 {
                dual_pool.record_state(&state);
            }
        }

        let omega = (omega_f.round() as usize).clamp(1, n - 1);
        let iter_max_moves = (16 * omega).max(2_000);
        let temp = t_init * (t_final / t_init).powf(frac);

        // Fleet-compression route dissolution when K > K_min.
        if state.active_routes > k_min && iterations >= next_comp_iter {
            let old_k = state.active_routes;
            undo.begin(&state);
            frontier.clear();
            let repaired = try_fleet_compression_tunnel(
                inst,
                &cache,
                &mut state,
                &mut rng,
                &mut undo,
                &mut frontier,
                &mut removed,
                &mut touched_routes,
                &mut route_seen,
                &mut route_stamp,
                &mut swap_star_scratch,
                ls_gran,
                cfg.use_swap_star,
                pen_0,
                pen_max,
                iter_max_moves,
            );
            if repaired && state.total_overload == 0 {
                let new_cost = state.total_cost;
                if new_cost < best_cost {
                    best_cost = new_cost;
                    best_state = state.clone();
                    best_gen += 1;
                    cur_cost = new_cost;
                    undo.commit();
                    no_improve = 0;
                    comp_interval = comp_base;
                    insert_elite(
                        &mut elite,
                        &mut elite_hashes,
                        &mut elite_tested_best_gen,
                        &best_state,
                        8,
                    );
                } else if state.active_routes < old_k
                    && (new_cost as f64) <= (best_cost as f64) * 1.02
                {
                    cur_cost = new_cost;
                    undo.commit();
                    comp_interval = comp_base;
                } else {
                    undo.rollback(inst, &cache, &mut state);
                    comp_interval = (comp_interval * 2).min(comp_base * 8);
                }
            } else {
                undo.rollback(inst, &cache, &mut state);
                comp_interval = (comp_interval * 2).min(comp_base * 8);
            }
            next_comp_iter = iterations + comp_interval;
        }

        undo.begin(&state);
        frontier.clear();

        ruin_and_recreate(
            inst,
            &cache,
            &mut state,
            &elite,
            &dual_pool,
            avg_edge,
            omega,
            &mut rng,
            &mut undo,
            &mut frontier,
            &mut removed,
            &mut removed_flag,
            &mut rem_stamp,
            &mut route_seen,
            &mut route_stamp,
        );

        local_search_dirty::<false>(
            inst,
            &cache,
            &mut state,
            &mut frontier,
            &mut undo,
            ls_gran,
            0,
            iter_max_moves,
        );

        // Localized SWAP* on touched + newly allocated routes from this iteration (Vidal 2022).
        if cfg.use_swap_star {
            touched_routes.clear();
            for &(r, _, _, _, _) in &undo.saved_meta {
                if r < state.r_len.len() && state.r_len[r] > 0 {
                    touched_routes.push(r);
                }
            }
            for (r, &len) in state.r_len.iter().enumerate().skip(undo.orig_num_routes) {
                if len > 0 {
                    touched_routes.push(r);
                }
            }
            if !touched_routes.is_empty()
                && touched_routes.len() <= 24
                && swap_star_touched::<false>(
                    inst,
                    &cache,
                    &mut state,
                    &touched_routes,
                    &mut undo,
                    &mut frontier,
                    &mut route_seen,
                    &mut route_stamp,
                    &mut swap_star_scratch,
                    0,
                )
            {
                local_search_dirty::<false>(
                    inst,
                    &cache,
                    &mut state,
                    &mut frontier,
                    &mut undo,
                    ls_gran,
                    0,
                    iter_max_moves,
                );
            }
        }

        let new_cost = state.total_cost;
        let delta = new_cost - cur_cost;

        if new_cost < best_cost && state.total_overload == 0 {
            best_cost = new_cost;
            best_state = state.clone();
            best_gen += 1;
            cur_cost = new_cost;
            undo.commit();
            no_improve = 0;
            comp_interval = comp_base;
            omega_f = (omega_f * 0.98).max(omega_min);
            insert_elite(
                &mut elite,
                &mut elite_hashes,
                &mut elite_tested_best_gen,
                &best_state,
                8,
            );
            if use_dual {
                dual_pool.record_state(&best_state);
            }
        } else if state.total_overload == 0
            && (delta <= 0 || (delta as f64) < -temp * rng.gen_f64().max(1e-12).ln())
        {
            cur_cost = new_cost;
            undo.commit();
            no_improve += 1;
            if delta == 0 {
                omega_f = (omega_f * 1.02).min(omega_max);
            }
            if iterations - last_elite_insert_iter >= elite_throttle
                && (new_cost - best_cost) as f64 <= (best_cost as f64) * 0.008
            {
                last_elite_insert_iter = iterations;
                insert_elite(
                    &mut elite,
                    &mut elite_hashes,
                    &mut elite_tested_best_gen,
                    &state,
                    8,
                );
                if use_dual {
                    dual_pool.record_state(&state);
                }
            }
        } else {
            undo.rollback(inst, &cache, &mut state);
            no_improve += 1;
            if no_improve.is_multiple_of(50) {
                omega_f = (omega_f * 1.05).min(omega_max);
            }
        }

        // Prevent unbounded growth of `free_routes` between periodic compactions.
        if state.free_routes.len() > 64 {
            state.compact_routes();
        }

        // Bipartite Connected-Component Route Recombination across elite pool and incumbent.
        if iterations.is_multiple_of(rec_cadence) {
            let mut stitched_best: Option<IlsState> = None;
            let mut stitched_cost = best_cost;
            winner_changed.clear();

            if let Some(recombined) =
                recombine_bipartite(inst, &best_state, &state, &mut rec_scratch)
                && recombined.total_cost < stitched_cost
            {
                stitched_cost = recombined.total_cost;
                stitched_best = Some(recombined);
                winner_changed.clear();
                winner_changed.extend_from_slice(&rec_scratch.changed_nodes);
            }
            for ei in 0..elite.len() {
                if elite_tested_best_gen[ei] != best_gen {
                    elite_tested_best_gen[ei] = best_gen;
                    if let Some(recombined) =
                        recombine_bipartite(inst, &best_state, &elite[ei], &mut rec_scratch)
                        && recombined.total_cost < stitched_cost
                    {
                        stitched_cost = recombined.total_cost;
                        stitched_best = Some(recombined);
                        winner_changed.clear();
                        winner_changed.extend_from_slice(&rec_scratch.changed_nodes);
                    }
                }
                if let Some(recombined) =
                    recombine_bipartite(inst, &elite[ei], &state, &mut rec_scratch)
                    && recombined.total_cost < stitched_cost
                {
                    stitched_cost = recombined.total_cost;
                    stitched_best = Some(recombined);
                    winner_changed.clear();
                    winner_changed.extend_from_slice(&rec_scratch.changed_nodes);
                }
            }
            if let Some(mut winner) = stitched_best {
                frontier.clear();
                for &u in &winner_changed {
                    frontier.push(u);
                    for &nb in inst.correlated[u].iter().take(8) {
                        frontier.push(nb);
                    }
                }
                local_search_dirty::<false>(
                    inst,
                    &cache,
                    &mut winner,
                    &mut frontier,
                    &mut undo,
                    ls_gran,
                    0,
                    iter_max_moves,
                );
                winner.compact_routes();
                if winner.total_cost < best_cost && winner.total_overload == 0 {
                    best_cost = winner.total_cost;
                    best_state = winner;
                    best_gen += 1;
                    insert_elite(
                        &mut elite,
                        &mut elite_hashes,
                        &mut elite_tested_best_gen,
                        &best_state,
                        8,
                    );
                    no_improve = 0;
                    comp_interval = comp_base;
                }
            }
        }

        if iterations.is_multiple_of(512) {
            frontier.clear();
            try_eliminate_small_routes(inst, &cache, &mut state, &mut undo, &mut frontier);
            local_search_dirty::<false>(
                inst,
                &cache,
                &mut state,
                &mut frontier,
                &mut undo,
                ls_gran,
                0,
                iter_max_moves,
            );
            state.compact_routes();
            cur_cost = state.total_cost;
            if cur_cost < best_cost && state.total_overload == 0 {
                best_cost = cur_cost;
                best_state = state.clone();
                best_gen += 1;
                insert_elite(
                    &mut elite,
                    &mut elite_hashes,
                    &mut elite_tested_best_gen,
                    &best_state,
                    8,
                );
                no_improve = 0;
                comp_interval = comp_base;
            }
        }

        if no_improve >= 1800 {
            // Stagnation restart from a diverse elite member (or global best).
            let pick = if elite.len() > 1 && rng.gen_range(3) != 0 {
                &elite[rng.gen_range(elite.len())]
            } else {
                &best_state
            };
            state = pick.clone();
            cur_cost = state.total_cost;
            no_improve = 0;
            omega_f = (omega_min + omega_max) * 0.5;
        }
    }

    if best_state.total_overload > 0 || best_state.r_load.iter().any(|&l| l > cap_i64) {
        return CvrpSolution {
            routes: Vec::new(),
            cost: i64::MAX,
            iterations,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        };
    }

    CvrpSolution {
        routes: best_state.to_routes(),
        cost: best_cost,
        iterations,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Reusable scratch buffers for zero-allocation `recombine_bipartite` when no improvement exists.
struct RecombineScratch {
    a_id: Vec<usize>,
    b_id: Vec<usize>,
    a_routes: Vec<usize>,
    b_routes: Vec<usize>,
    parent: Vec<usize>,
    cost_a: Vec<i64>,
    cost_b: Vec<i64>,
    changed_nodes: Vec<usize>,
}

impl RecombineScratch {
    fn new() -> Self {
        Self {
            a_id: Vec::new(),
            b_id: Vec::new(),
            a_routes: Vec::new(),
            b_routes: Vec::new(),
            parent: Vec::new(),
            cost_a: Vec::new(),
            cost_b: Vec::new(),
            changed_nodes: Vec::new(),
        }
    }
}

/// Bipartite Connected-Component Route Recombination in O(N * alpha(N)) time:
/// builds the overlap graph between routes of feasible states `a` and `b` (edge whenever a
/// customer belongs to route `r_a` in `a` and `r_b` in `b`). Each connected component partitions
/// the exact same customer subset in both `a` and `b`, so choosing `min(cost_a(C), cost_b(C))`
/// independently per component preserves feasibility and strictly improves `a` whenever `b` is
/// better in any disjoint region. Returns `Some(new_state)` iff strictly better than `a` (and
/// records nodes from routes taken from `b` in `sc.changed_nodes` for localized frontier polish).
fn recombine_bipartite(
    inst: &CvrpInstance,
    a: &IlsState,
    b: &IlsState,
    sc: &mut RecombineScratch,
) -> Option<IlsState> {
    if a.total_overload != 0 || b.total_overload != 0 {
        return None;
    }
    let n = inst.num_nodes;
    let cap = inst.capacity as i64;
    // Map active route indices to dense 0..ra and 0..rb
    sc.a_id.clear();
    sc.a_id.resize(a.r_head.len(), usize::MAX);
    sc.a_routes.clear();
    for r in 0..a.r_head.len() {
        if a.r_len[r] > 0 {
            sc.a_id[r] = sc.a_routes.len();
            sc.a_routes.push(r);
        }
    }
    sc.b_id.clear();
    sc.b_id.resize(b.r_head.len(), usize::MAX);
    sc.b_routes.clear();
    for r in 0..b.r_head.len() {
        if b.r_len[r] > 0 {
            sc.b_id[r] = sc.b_routes.len();
            sc.b_routes.push(r);
        }
    }
    let ra = sc.a_routes.len();
    let rb = sc.b_routes.len();
    let total_v = ra + rb;
    if total_v == 0 {
        return None;
    }

    // Disjoint-set union over 0..ra (routes of a) and ra..ra+rb (routes of b)
    sc.parent.clear();
    sc.parent.extend(0..total_v);
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for u in 1..n {
        let va = sc.a_id[a.route_of[u]];
        let vb = ra + sc.b_id[b.route_of[u]];
        let pa = find(&mut sc.parent, va);
        let pb = find(&mut sc.parent, vb);
        if pa != pb {
            sc.parent[pb] = pa;
        }
    }

    // Accumulate route costs per component for a and b
    sc.cost_a.clear();
    sc.cost_a.resize(total_v, 0);
    sc.cost_b.clear();
    sc.cost_b.resize(total_v, 0);
    for (idx, &r) in sc.a_routes.iter().enumerate() {
        let root = find(&mut sc.parent, idx);
        sc.cost_a[root] += a.r_cost[r];
    }
    for (idx, &r) in sc.b_routes.iter().enumerate() {
        let root = find(&mut sc.parent, ra + idx);
        sc.cost_b[root] += b.r_cost[r];
    }

    // Check if b strictly beats a on at least one component
    let mut savings: i64 = 0;
    for root in 0..total_v {
        if sc.parent[root] == root && sc.cost_b[root] < sc.cost_a[root] {
            savings += sc.cost_a[root] - sc.cost_b[root];
        }
    }
    if savings <= 0 {
        return None;
    }

    // Assemble the strictly better combined IlsState
    let mut prev = vec![0usize; n];
    let mut next = vec![0usize; n];
    let mut d_prev = vec![0i64; n];
    let mut d_next = vec![0i64; n];
    let mut route_of = vec![0usize; n];
    let mut cum_load = vec![0i64; n];
    let mut pos = vec![0u32; n];
    let mut r_head = Vec::with_capacity(ra.max(rb));
    let mut r_tail = Vec::with_capacity(ra.max(rb));
    let mut r_load = Vec::with_capacity(ra.max(rb));
    let mut r_len = Vec::with_capacity(ra.max(rb));
    let mut r_cost = Vec::with_capacity(ra.max(rb));
    let mut total_cost = 0i64;
    let mut total_overload = 0i64;
    sc.changed_nodes.clear();

    let mut copy_route =
        |src: &IlsState, src_r: usize, record_changed: bool, changed: &mut Vec<usize>| {
            let new_r = r_head.len();
            r_head.push(src.r_head[src_r]);
            r_tail.push(src.r_tail[src_r]);
            r_load.push(src.r_load[src_r]);
            r_len.push(src.r_len[src_r]);
            r_cost.push(src.r_cost[src_r]);
            total_cost += src.r_cost[src_r];
            total_overload += route_overload(src.r_load[src_r], cap);
            let mut cur = src.r_head[src_r];
            while cur != 0 {
                prev[cur] = src.prev[cur];
                next[cur] = src.next[cur];
                d_prev[cur] = src.d_prev[cur];
                d_next[cur] = src.d_next[cur];
                route_of[cur] = new_r;
                cum_load[cur] = src.cum_load[cur];
                pos[cur] = src.pos[cur];
                if record_changed {
                    changed.push(cur);
                }
                cur = src.next[cur];
            }
        };

    for idx in 0..ra {
        let r = sc.a_routes[idx];
        let root = find(&mut sc.parent, idx);
        if sc.cost_a[root] <= sc.cost_b[root] {
            copy_route(a, r, false, &mut sc.changed_nodes);
        }
    }
    for idx in 0..rb {
        let r = sc.b_routes[idx];
        let root = find(&mut sc.parent, ra + idx);
        if sc.cost_b[root] < sc.cost_a[root] {
            copy_route(b, r, true, &mut sc.changed_nodes);
        }
    }

    debug_assert_eq!(total_overload, 0);
    if total_overload != 0 {
        return None;
    }

    let active_routes = r_head.len();
    Some(IlsState {
        prev,
        next,
        d_prev,
        d_next,
        route_of,
        cum_load,
        pos,
        r_head,
        r_tail,
        r_load,
        r_len,
        r_cost,
        free_routes: Vec::new(),
        total_cost,
        total_overload: 0,
        active_routes,
    })
}

/// Canonical route-order- and route-reversal-invariant edge-set hash of an `IlsState`.
#[inline]
fn state_edge_hash(st: &IlsState) -> u64 {
    let mut h_xor = 0u64;
    let mut h_sum = 0u64;
    for u in 1..st.prev.len() {
        let p = st.prev[u];
        let nx = st.next[u];
        let (a, b) = if p <= nx { (p, nx) } else { (nx, p) };
        let key = ((u as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((a as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
            ^ (b as u64);
        let m = mix64(key);
        h_xor ^= m;
        h_sum = h_sum.wrapping_add(m.wrapping_mul(0x94D0_49BB_1331_11EB));
    }
    h_xor ^ h_sum.rotate_left(29)
}

/// Inserts feasible `cand` into the diverse elite pool (max size `cap`), deduplicating
/// structurally by undirected edge hash (and capping equal-cost basins at 2) so elite members
/// stay diverse for Bipartite Connected-Component Route Recombination.
fn insert_elite(
    elite: &mut Vec<IlsState>,
    elite_hashes: &mut Vec<u64>,
    elite_tested_best_gen: &mut Vec<u64>,
    cand: &IlsState,
    cap: usize,
) {
    if cand.total_overload != 0 {
        return;
    }
    let h = state_edge_hash(cand);
    if elite_hashes.contains(&h) {
        return;
    }
    let same_cost = elite.iter().filter(|e| e.total_cost == cand.total_cost).count();
    if same_cost >= 2 {
        return;
    }
    if elite.len() < cap {
        elite.push(cand.clone());
        elite_hashes.push(h);
        elite_tested_best_gen.push(0);
        return;
    }
    let mut worst_idx = 0usize;
    for i in 1..elite.len() {
        if elite[i].total_cost > elite[worst_idx].total_cost {
            worst_idx = i;
        }
    }
    if cand.total_cost < elite[worst_idx].total_cost {
        elite[worst_idx] = cand.clone();
        elite_hashes[worst_idx] = h;
        elite_tested_best_gen[worst_idx] = 0;
    }
}

/// Reusable scratch buffers for zero-allocation localized SWAP* (Vidal 2022) with exact 1x
/// pairwise distance matrix `d_mat` (eliminating 8x redundant `sqrt` calls for `N > 2048`).
struct SwapStarScratch {
    r1_nodes: Vec<usize>,
    r2_nodes: Vec<usize>,
    r1_rem: Vec<i64>,
    r2_rem: Vec<i64>,
    /// Flat `n1 * n2` distance matrix `d_mat[i * n2 + j] = dist(r1_nodes[i], r2_nodes[j])`.
    d_mat: Vec<i64>,
    /// Top-3 cheapest insertion slots `(delta, after_node, next_node)` of each `u` in `r1` into `r2`.
    ins_u_in_r2: Vec<[(i64, usize, usize); 3]>,
    /// Top-3 cheapest insertion slots `(delta, after_node, next_node)` of each `v` in `r2` into `r1`.
    ins_v_in_r1: Vec<[(i64, usize, usize); 3]>,
    nbr_routes: Vec<usize>,
    /// Open-addressed generation-stamped table of unordered route pairs already tested in this pass.
    tested_pairs: Vec<(u64, u32)>,
    pair_stamp: u32,
}

impl SwapStarScratch {
    fn new() -> Self {
        Self {
            r1_nodes: Vec::with_capacity(64),
            r2_nodes: Vec::with_capacity(64),
            r1_rem: Vec::with_capacity(64),
            r2_rem: Vec::with_capacity(64),
            d_mat: Vec::with_capacity(64 * 64),
            ins_u_in_r2: Vec::with_capacity(64),
            ins_v_in_r1: Vec::with_capacity(64),
            nbr_routes: Vec::with_capacity(64),
            tested_pairs: vec![(0, 0); 512],
            pair_stamp: 0,
        }
    }

    #[inline]
    fn reset_pairs(&mut self, max_pairs: usize) {
        let need = (max_pairs.saturating_mul(2).saturating_add(16))
            .max(512)
            .next_power_of_two();
        if self.tested_pairs.len() < need {
            self.tested_pairs.resize(need, (0, 0));
        }
        self.pair_stamp = self.pair_stamp.wrapping_add(1);
        if self.pair_stamp == 0 {
            for slot in &mut self.tested_pairs {
                slot.1 = 0;
            }
            self.pair_stamp = 1;
        }
    }

    #[inline]
    fn pair_key(r1: usize, r2: usize) -> u64 {
        let (a, b) = if r1 < r2 { (r1, r2) } else { (r2, r1) };
        ((a as u64) << 32) | (b as u64)
    }

    #[inline]
    fn was_pair_tested(&self, r1: usize, r2: usize) -> bool {
        let mask = self.tested_pairs.len() - 1;
        let key = Self::pair_key(r1, r2);
        let stamp = self.pair_stamp;
        let mut idx = (mix64(key) as usize) & mask;
        loop {
            let (k, s) = self.tested_pairs[idx];
            if s != stamp {
                return false;
            }
            if k == key {
                return true;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn mark_pair_tested(&mut self, r1: usize, r2: usize) -> bool {
        let mask = self.tested_pairs.len() - 1;
        let key = Self::pair_key(r1, r2);
        let stamp = self.pair_stamp;
        let mut idx = (mix64(key) as usize) & mask;
        loop {
            let (k, s) = self.tested_pairs[idx];
            if s != stamp {
                self.tested_pairs[idx] = (key, stamp);
                return true;
            }
            if k == key {
                return false;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// Localized SWAP* (Vidal 2022) on `touched_routes`:
/// Precomputes `d_mat[i][j]` once per `(r1, r2)` pair (`1x |r1||r2|` distance calls),
/// deduplicates only unordered pairs that were actually evaluated (symmetric with respect to
/// directed neighbor lists and the per-route neighbor cap), and evaluates all `(u, v)`
/// best-position swaps in O(1). Monomorphized over `PENALIZED`.
#[allow(clippy::too_many_arguments)]
fn swap_star_touched<const PENALIZED: bool>(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    touched_routes: &[usize],
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    route_seen: &mut Vec<u32>,
    route_stamp: &mut u32,
    sc: &mut SwapStarScratch,
    pen: i64,
) -> bool {
    const MAX_SWAP_STAR_LEN: usize = 64;
    const MAX_NBR_ROUTES: usize = 10;
    let cap = inst.capacity as i64;
    let mut any_improved = false;

    sc.reset_pairs(touched_routes.len().saturating_mul(MAX_NBR_ROUTES));

    for &r1 in touched_routes {
        if r1 >= st.r_len.len() || st.r_len[r1] == 0 || st.r_len[r1] > MAX_SWAP_STAR_LEN {
            continue;
        }
        // Discover spatially neighboring routes via correlated neighbors of nodes in `r1`.
        if route_seen.len() < st.r_len.len() {
            route_seen.resize(st.r_len.len(), 0);
        }
        *route_stamp = route_stamp.wrapping_add(1);
        if *route_stamp == 0 {
            route_seen.fill(0);
            *route_stamp = 1;
        }
        let stamp = *route_stamp;
        route_seen[r1] = stamp;
        sc.nbr_routes.clear();

        let mut cur = st.r_head[r1];
        while cur != 0 {
            for &nb in inst.correlated[cur].iter().take(12) {
                let r2 = st.route_of[nb];
                if r2 < st.r_len.len()
                    && st.r_len[r2] > 0
                    && st.r_len[r2] <= MAX_SWAP_STAR_LEN
                    && route_seen[r2] != stamp
                {
                    route_seen[r2] = stamp;
                    if !sc.was_pair_tested(r1, r2) {
                        sc.nbr_routes.push(r2);
                    }
                }
            }
            cur = st.next[cur];
        }

        let num_nbrs = sc.nbr_routes.len().min(MAX_NBR_ROUTES);
        for ni in 0..num_nbrs {
            if st.r_len[r1] == 0 || st.r_len[r1] > MAX_SWAP_STAR_LEN {
                break;
            }
            let r2 = sc.nbr_routes[ni];
            if st.r_len[r2] == 0 || st.r_len[r2] > MAX_SWAP_STAR_LEN {
                continue;
            }
            if !sc.mark_pair_tested(r1, r2) {
                continue;
            }
            if try_swap_star_pair::<PENALIZED>(
                inst, cache, st, r1, r2, cap, pen, undo, frontier, sc,
            ) {
                any_improved = true;
            }
        }
    }

    any_improved
}

#[allow(clippy::too_many_arguments)]
fn try_swap_star_pair<const PENALIZED: bool>(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    r1: usize,
    r2: usize,
    cap: i64,
    pen: i64,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    sc: &mut SwapStarScratch,
) -> bool {
    const INF: i64 = i64::MAX / 4;

    sc.r1_nodes.clear();
    sc.r1_rem.clear();
    let mut cur = st.r_head[r1];
    while cur != 0 {
        let pu = st.prev[cur];
        let nu = st.next[cur];
        let rem = cache.dist(inst, pu, nu) - st.d_prev[cur] - st.d_next[cur];
        sc.r1_nodes.push(cur);
        sc.r1_rem.push(rem);
        cur = nu;
    }

    sc.r2_nodes.clear();
    sc.r2_rem.clear();
    cur = st.r_head[r2];
    while cur != 0 {
        let pv = st.prev[cur];
        let nv = st.next[cur];
        let rem = cache.dist(inst, pv, nv) - st.d_prev[cur] - st.d_next[cur];
        sc.r2_nodes.push(cur);
        sc.r2_rem.push(rem);
        cur = nv;
    }

    let n1 = sc.r1_nodes.len();
    let n2 = sc.r2_nodes.len();
    if n1 == 0 || n2 == 0 {
        return false;
    }

    // Precompute pairwise distance matrix ONCE (1x |r1|*|r2| distance calls instead of 8x).
    sc.d_mat.clear();
    sc.d_mat.reserve(n1 * n2);
    for i in 0..n1 {
        let u = sc.r1_nodes[i];
        for j in 0..n2 {
            let v = sc.r2_nodes[j];
            sc.d_mat.push(cache.dist(inst, u, v));
        }
    }

    let push_top3 = |slots: &mut [(i64, usize, usize); 3], delta: i64, a: usize, b: usize| {
        if delta < slots[0].0 {
            slots[2] = slots[1];
            slots[1] = slots[0];
            slots[0] = (delta, a, b);
        } else if delta < slots[1].0 {
            slots[2] = slots[1];
            slots[1] = (delta, a, b);
        } else if delta < slots[2].0 {
            slots[2] = (delta, a, b);
        }
    };

    // Precompute top-3 insertion slots of every u in r1 into r2 using cached d_mat (0 new sqrts).
    sc.ins_u_in_r2.clear();
    sc.ins_u_in_r2.resize(n1, [(INF, 0, 0); 3]);
    let h2 = sc.r2_nodes[0];
    let d_prev_h2 = st.d_prev[h2];
    let t2 = sc.r2_nodes[n2 - 1];
    let d_next_t2 = st.d_next[t2];
    for i in 0..n1 {
        let u = sc.r1_nodes[i];
        let d0_u = cache.d_depot[u];
        let row = &sc.d_mat[i * n2..(i + 1) * n2];
        let slots = &mut sc.ins_u_in_r2[i];
        push_top3(slots, d0_u + row[0] - d_prev_h2, 0, h2);
        for k in 0..n2 - 1 {
            let a = sc.r2_nodes[k];
            let b = sc.r2_nodes[k + 1];
            let d = row[k] + row[k + 1] - st.d_next[a];
            push_top3(slots, d, a, b);
        }
        push_top3(slots, row[n2 - 1] + d0_u - d_next_t2, t2, 0);
    }

    // Precompute top-3 insertion slots of every v in r2 into r1 using cached d_mat (0 new sqrts).
    sc.ins_v_in_r1.clear();
    sc.ins_v_in_r1.resize(n2, [(INF, 0, 0); 3]);
    let h1 = sc.r1_nodes[0];
    let d_prev_h1 = st.d_prev[h1];
    let t1 = sc.r1_nodes[n1 - 1];
    let d_next_t1 = st.d_next[t1];
    for j in 0..n2 {
        let v = sc.r2_nodes[j];
        let d0_v = cache.d_depot[v];
        let slots = &mut sc.ins_v_in_r1[j];
        push_top3(slots, d0_v + sc.d_mat[j] - d_prev_h1, 0, h1);
        for k in 0..n1 - 1 {
            let a = sc.r1_nodes[k];
            let b = sc.r1_nodes[k + 1];
            let d = sc.d_mat[k * n2 + j] + sc.d_mat[(k + 1) * n2 + j] - st.d_next[a];
            push_top3(slots, d, a, b);
        }
        push_top3(slots, sc.d_mat[(n1 - 1) * n2 + j] + d0_v - d_next_t1, t1, 0);
    }

    let load1 = st.r_load[r1];
    let load2 = st.r_load[r2];
    let old_ov = if PENALIZED {
        route_overload(load1, cap) + route_overload(load2, cap)
    } else {
        0
    };

    let mut best_obj = 0i64;
    let mut best_move: Option<(usize, usize, usize, usize)> = None;

    for i in 0..n1 {
        let u = sc.r1_nodes[i];
        let du = inst.demands[u] as i64;
        let rem_u = sc.r1_rem[i];
        let pu = st.prev[u];
        let d_pu_nu = rem_u + st.d_prev[u] + st.d_next[u];
        let d0_u = cache.d_depot[u];
        let row = &sc.d_mat[i * n2..(i + 1) * n2];

        for j in 0..n2 {
            let v = sc.r2_nodes[j];
            let dv = inst.demands[v] as i64;
            if !PENALIZED && (load1 - du + dv > cap || load2 - dv + du > cap) {
                continue;
            }
            let rem_v = sc.r2_rem[j];
            let pv = st.prev[v];
            let d_pv_nv = rem_v + st.d_prev[v] + st.d_next[v];
            let d0_v = cache.d_depot[v];

            // Best insertion of u into r2 \ {v}: either non-adjacent top-3 slot or in-place of v.
            let d_pv_u = if j == 0 { d0_u } else { row[j - 1] };
            let d_u_nv = if j + 1 == n2 { d0_u } else { row[j + 1] };
            let mut best_u_cost = d_pv_u + d_u_nv - d_pv_nv;
            let mut best_u_after = pv;
            for &(c, a, b) in &sc.ins_u_in_r2[i] {
                if a != v && b != v {
                    if c < best_u_cost {
                        best_u_cost = c;
                        best_u_after = a;
                    }
                    break;
                }
            }

            // Best insertion of v into r1 \ {u}: either non-adjacent top-3 slot or in-place of u.
            let d_pu_v = if i == 0 {
                d0_v
            } else {
                sc.d_mat[(i - 1) * n2 + j]
            };
            let d_v_nu = if i + 1 == n1 {
                d0_v
            } else {
                sc.d_mat[(i + 1) * n2 + j]
            };
            let mut best_v_cost = d_pu_v + d_v_nu - d_pu_nu;
            let mut best_v_after = pu;
            for &(c, a, b) in &sc.ins_v_in_r1[j] {
                if a != u && b != u {
                    if c < best_v_cost {
                        best_v_cost = c;
                        best_v_after = a;
                    }
                    break;
                }
            }

            let total_dc = rem_u + rem_v + best_u_cost + best_v_cost;
            let obj = if PENALIZED {
                let delta_ov =
                    route_overload(load1 - du + dv, cap) + route_overload(load2 - dv + du, cap)
                        - old_ov;
                256i64
                    .saturating_mul(total_dc)
                    .saturating_add(pen.saturating_mul(delta_ov))
            } else {
                total_dc
            };
            if obj < best_obj {
                best_obj = obj;
                best_move = Some((u, v, best_u_after, best_v_after));
            }
        }
    }

    if let Some((u, v, after_u_in_r2, after_v_in_r1)) = best_move {
        let (op_u, on_u, _) = st.remove_node(inst, cache, u, undo);
        let (op_v, on_v, _) = st.remove_node(inst, cache, v, undo);
        if op_u != 0 {
            frontier.push(op_u);
        }
        if on_u != 0 {
            frontier.push(on_u);
        }
        if op_v != 0 {
            frontier.push(op_v);
        }
        if on_v != 0 {
            frontier.push(on_v);
        }
        st.insert_after(inst, cache, u, r2, after_u_in_r2, undo);
        st.insert_after(inst, cache, v, r1, after_v_in_r1, undo);
        frontier.mark_neighborhood(st, u);
        frontier.mark_neighborhood(st, v);
        return true;
    }

    false
}

#[cfg(test)]
pub(crate) fn run_ils_local_search_once(
    inst: &CvrpInstance,
    routes: &[Vec<usize>],
    seed_nodes: &[usize],
) -> (i64, Vec<Vec<usize>>) {
    let n = inst.num_nodes;
    let cap = inst.capacity as i64;
    let cache = SparseCache::build(inst);
    let mut st = IlsState {
        prev: vec![0; n],
        next: vec![0; n],
        d_prev: vec![0; n],
        d_next: vec![0; n],
        route_of: vec![0; n],
        cum_load: vec![0; n],
        pos: vec![0u32; n],
        r_head: vec![0; routes.len()],
        r_tail: vec![0; routes.len()],
        r_load: vec![0; routes.len()],
        r_len: vec![0; routes.len()],
        r_cost: vec![0; routes.len()],
        free_routes: Vec::new(),
        total_cost: 0,
        total_overload: 0,
        active_routes: 0,
    };
    for (r, route) in routes.iter().enumerate() {
        if route.is_empty() {
            continue;
        }
        st.r_head[r] = route[0];
        for (i, &u) in route.iter().enumerate() {
            st.prev[u] = if i == 0 { 0 } else { route[i - 1] };
            st.next[u] = if i + 1 == route.len() { 0 } else { route[i + 1] };
        }
        st.recompute_route_meta(inst, &cache, r);
        st.total_cost += st.r_cost[r];
        st.total_overload += route_overload(st.r_load[r], cap);
        st.active_routes += 1;
    }
    let mut undo = UndoLog::new(routes.len() + 8);
    let mut frontier = DirtyFrontier::new(n);
    for &u in seed_nodes {
        frontier.push(u);
    }
    local_search_dirty::<false>(inst, &cache, &mut st, &mut frontier, &mut undo, 25, 0, 1000);
    (st.total_cost, st.to_routes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lap_i64_finds_exact_minimum_assignment() {
        // 3x3 matrix with unique optimal assignment (0->1, 1->2, 2->0) = 2 + 1 + 3 = 6
        let cost = [10, 2, 9, 8, 7, 1, 3, 6, 5];
        let perm = solve_lap_i64(3, &cost);
        assert_eq!(perm, vec![1, 2, 0]);
        let total: i64 = perm.iter().enumerate().map(|(i, &j)| cost[i * 3 + j]).sum();
        assert_eq!(total, 6);
    }

    #[test]
    fn stratified_packer_packs_tight_discrete_demands_exactly() {
        // 9 customers with demands {5,6,7,8,9,10} totaling 66 into K=2 bins of cap=33 (100% full)
        let demands = vec![0, 10, 10, 9, 8, 7, 6, 6, 5, 5];
        let (vals, bins) = stratified_exact_fit_pack(&demands, 33, 2, None).expect("must pack");
        assert_eq!(bins.len(), 2);
        let mut total_items = 0usize;
        for b in &bins {
            let load: i32 = b.iter().map(|&idx| vals[idx]).sum();
            assert!(load <= 33);
            total_items += b.len();
        }
        assert_eq!(total_items, demands.len() - 1);
    }

    #[test]
    fn entropic_bb_dual_produces_valid_lower_bound() {
        let mut pool = DualRoutePool::new(5, 64, 512);
        // 4 customers (1..=4), 2 disjoint optimal routes {1,2} cost 10 and {3,4} cost 12 -> opt = 22
        // plus overlapping suboptimal routes {1,3} cost 15 and {2,4} cost 15.
        let routes = [
            (vec![1, 2], 10i64),
            (vec![3, 4], 12i64),
            (vec![1, 3], 15i64),
            (vec![2, 4], 15i64),
        ];
        for (i, (nodes, cost)) in routes.iter().enumerate() {
            pool.routes.push(nodes.clone());
            pool.costs.push(*cost);
            pool.hashes.push(i as u64);
            pool.hash_to_idx.insert(i as u64, i);
            pool.total_nnz += nodes.len();
        }
        // Pad to >= 16 routes with expensive duplicates so solve_entropic_bb runs.
        for i in 4..16 {
            let nodes = vec![1 + (i % 4)];
            pool.routes.push(nodes);
            pool.costs.push(50);
            pool.hashes.push(i as u64);
            pool.hash_to_idx.insert(i as u64, i);
            pool.total_nnz += 1;
        }
        pool.pi = vec![0.0, 5.0, 5.0, 6.0, 6.0];
        let lb = pool.solve_entropic_bb(5.0);
        assert!(pool.has_duals);
        // Restricted-master Lagrangian lower bound must never exceed optimal cost 22.
        assert!(lb <= 22.0 + 1e-6, "LB {lb} exceeded opt 22");
        assert!(lb >= 20.0, "LB {lb} too loose");

        // Non-finite avg_edge must return 0.0 and leave duals finite.
        assert_eq!(pool.solve_entropic_bb(f64::NAN), 0.0);
        assert_eq!(pool.solve_entropic_bb(f64::INFINITY), 0.0);
        assert!(pool.pi.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn eliminate_small_routes_avoids_anchor_collision_and_preserves_exact_cost() {
        // Route 0 = [1] (single anchor node), Route 1 = [2, 3] (small route to eliminate).
        // Both 2 and 3 have only neighbor 1; disjoint edges (0, 1) and (1, 0) must be claimed so
        // no edge is double-subtracted and total_cost matches verify_routes exactly.
        let coords = vec![
            (0.0, 0.0),
            (10.0, 0.0),
            (5.0, 1.0),
            (15.0, 1.0),
        ];
        let demands = vec![0, 3, 3, 3];
        let inst = CvrpInstance {
            name: "elim-anchor".to_string(),
            num_nodes: 4,
            capacity: 10,
            coords,
            demands,
            dist: Vec::new(),
            correlated: vec![vec![], vec![2, 3], vec![1], vec![1]],
            polar_angle: vec![0.0, 0.0, 0.2, 0.1],
            total_demand: 9,
        };
        let cache = SparseCache::build(&inst);
        let init_routes = [vec![1], vec![2, 3]];
        let mut st = IlsState {
            prev: vec![0; 4],
            next: vec![0; 4],
            d_prev: vec![0; 4],
            d_next: vec![0; 4],
            route_of: vec![0; 4],
            cum_load: vec![0; 4],
            pos: vec![0; 4],
            r_head: vec![1, 2],
            r_tail: vec![1, 3],
            r_load: vec![0; 2],
            r_len: vec![0; 2],
            r_cost: vec![0; 2],
            free_routes: Vec::new(),
            total_cost: 0,
            total_overload: 0,
            active_routes: 2,
        };
        st.next[2] = 3;
        st.prev[3] = 2;
        for r in 0..2 {
            st.recompute_route_meta(&inst, &cache, r);
            st.total_cost += st.r_cost[r];
        }
        let before = inst.verify_routes(&init_routes).unwrap();
        assert_eq!(st.total_cost, before);

        let mut undo = UndoLog::new(8);
        let mut frontier = DirtyFrontier::new(4);
        try_eliminate_small_routes(&inst, &cache, &mut st, &mut undo, &mut frontier);

        let after_routes = st.to_routes();
        let verified = inst.verify_routes(&after_routes).expect("valid after elimination");
        assert_eq!(st.total_cost, verified);
        assert!(st.total_cost <= before);
    }

    #[test]
    fn insert_elite_deduplicates_structurally_and_recombine_rejects_overload() {
        let coords = vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        let demands = vec![0, 5, 5, 5];
        let inst = CvrpInstance {
            name: "elite-dedup".to_string(),
            num_nodes: 4,
            capacity: 15,
            coords,
            demands,
            dist: Vec::new(),
            correlated: vec![vec![], vec![2, 3], vec![1, 3], vec![2, 1]],
            polar_angle: vec![0.0, 0.0, 0.78, 1.57],
            total_demand: 15,
        };
        let cache = SparseCache::build(&inst);
        let build_state = |routes: &[Vec<usize>]| -> IlsState {
            let cap = inst.capacity as i64;
            let mut st = IlsState {
                prev: vec![0; 4],
                next: vec![0; 4],
                d_prev: vec![0; 4],
                d_next: vec![0; 4],
                route_of: vec![0; 4],
                cum_load: vec![0; 4],
                pos: vec![0; 4],
                r_head: vec![0; routes.len()],
                r_tail: vec![0; routes.len()],
                r_load: vec![0; routes.len()],
                r_len: vec![0; routes.len()],
                r_cost: vec![0; routes.len()],
                free_routes: Vec::new(),
                total_cost: 0,
                total_overload: 0,
                active_routes: 0,
            };
            for (r, route) in routes.iter().enumerate() {
                st.r_head[r] = route[0];
                for (i, &u) in route.iter().enumerate() {
                    st.prev[u] = if i == 0 { 0 } else { route[i - 1] };
                    st.next[u] = if i + 1 == route.len() { 0 } else { route[i + 1] };
                }
                st.recompute_route_meta(&inst, &cache, r);
                st.total_cost += st.r_cost[r];
                st.total_overload += route_overload(st.r_load[r], cap);
                st.active_routes += 1;
            }
            st
        };

        let s_fwd = build_state(&[vec![1, 2, 3]]);
        let s_rev = build_state(&[vec![3, 2, 1]]);
        let s_alt = build_state(&[vec![1, 3, 2]]);
        assert_eq!(state_edge_hash(&s_fwd), state_edge_hash(&s_rev));
        assert_ne!(state_edge_hash(&s_fwd), state_edge_hash(&s_alt));

        let mut elite = Vec::new();
        let mut hashes = Vec::new();
        let mut gens = Vec::new();
        insert_elite(&mut elite, &mut hashes, &mut gens, &s_fwd, 8);
        insert_elite(&mut elite, &mut hashes, &mut gens, &s_rev, 8);
        assert_eq!(elite.len(), 1, "reversed duplicate must be deduplicated");
        insert_elite(&mut elite, &mut hashes, &mut gens, &s_alt, 8);
        assert_eq!(elite.len(), 2, "structurally distinct route must be accepted");

        // Bipartite recombination must reject any overloaded input state.
        let mut overloaded = s_fwd.clone();
        overloaded.total_overload = 5;
        let mut sc = RecombineScratch::new();
        assert!(recombine_bipartite(&inst, &s_alt, &overloaded, &mut sc).is_none());
    }
}

