use crate::hgs::{CvrpSolution, HgsConfig};
use crate::instance::CvrpInstance;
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

/// Precomputed sparse neighbor distances `corr_dist[u][i] == inst.d(u, inst.correlated[u][i])`,
/// depot distances `d_depot[u] == inst.d(0, u)`, and minimum customer-neighbor distance
/// `min_cust_dist[u]` (since `inst.correlated[u]` is alpha-ordered, not Euclidean-ordered).
struct SparseCache {
    d_depot: Vec<i32>,
    corr_dist: Vec<Vec<i32>>,
    min_cust_dist: Vec<i32>,
}

impl SparseCache {
    fn build(inst: &CvrpInstance) -> Self {
        let n = inst.num_nodes;
        let mut d_depot = vec![0i32; n];
        let mut corr_dist = vec![Vec::new(); n];
        let mut min_cust_dist = vec![1i32; n];
        for u in 1..n {
            d_depot[u] = inst.d(0, u);
            let cd: Vec<i32> = inst.correlated[u].iter().map(|&v| inst.d(u, v)).collect();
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
    fn dist(&self, inst: &CvrpInstance, u: usize, v: usize) -> i32 {
        if u == 0 {
            self.d_depot[v]
        } else if v == 0 {
            self.d_depot[u]
        } else {
            inst.d(u, v)
        }
    }
}

#[inline]
fn route_overload(load: i32, cap: i32) -> i64 {
    (load - cap).max(0) as i64
}

/// Compact flat doubly-linked CVRP state with:
/// - cached consecutive edge distances (`d_prev`, `d_next`) to avoid repeated `sqrt`
/// - `cum_load` for O(1) inter-route 2-opt* feasibility checks
/// - `pos` for O(1) intra-route ordering checks
/// - exact `total_overload` and `active_routes` maintained in O(1)
/// - O(|touched routes|) zero-allocation delta-snapshot rollback
#[derive(Clone)]
struct IlsState {
    prev: Vec<usize>,
    next: Vec<usize>,
    d_prev: Vec<i32>,
    d_next: Vec<i32>,
    route_of: Vec<usize>,
    cum_load: Vec<i32>,
    pos: Vec<u16>,
    r_head: Vec<usize>,
    r_tail: Vec<usize>,
    r_load: Vec<i32>,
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
    saved_meta: Vec<(usize, usize, usize, i32, i64)>,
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
                let mut cum = 0;
                for i in 0..len {
                    let u = nodes[i];
                    let p = if i == 0 { 0 } else { nodes[i - 1] };
                    let nx = if i + 1 == len { 0 } else { nodes[i + 1] };
                    cum += inst.demands[u];
                    st.route_of[u] = r;
                    st.cum_load[u] = cum;
                    st.pos[u] = i as u16;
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
        let m = n - 1;
        let mut prev = vec![0; n];
        let mut next = vec![0; n];
        let mut d_prev = vec![0; n];
        let mut d_next = vec![0; n];
        let mut route_of = vec![0; n];
        let mut cum_load = vec![0; n];
        let pos = vec![0u16; n];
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
            prev[u] = 0;
            next[u] = 0;
            d_prev[u] = d0;
            d_next[u] = d0;
            route_of[u] = r;
            cum_load[u] = inst.demands[u];
            r_head.push(u);
            r_tail.push(u);
            r_load.push(inst.demands[u]);
            r_len.push(1);
            let c = 2 * d0 as i64;
            r_cost.push(c);
            total_cost += c;
            total_overload += route_overload(inst.demands[u], inst.capacity);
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
        let mut cum = 0i32;
        let mut idx = 0u16;
        let mut cost = 0i64;
        while cur != 0 {
            let dp = cache.dist(inst, prev_n, cur);
            self.d_prev[cur] = dp;
            if prev_n != 0 {
                self.d_next[prev_n] = dp;
            }
            cost += dp as i64;
            cum += inst.demands[cur];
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
            cost += d_end as i64;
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
        let delta = d_pnx as i64 - self.d_prev[u] as i64 - self.d_next[u] as i64;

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
        let old_ov = route_overload(self.r_load[r], inst.capacity);
        self.r_load[r] -= inst.demands[u];
        let new_ov = route_overload(self.r_load[r], inst.capacity);
        self.total_overload += new_ov - old_ov;
        self.r_len[r] -= 1;
        self.r_cost[r] += delta;
        self.total_cost += delta;
        if self.r_len[r] == 0 {
            self.r_cost[r] = 0;
            self.active_routes -= 1;
            self.free_routes.push(r);
        } else {
            let dem_u = inst.demands[u];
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
        let delta = d_au as i64 + d_unx as i64 - d_anx as i64;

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
        let old_ov = route_overload(self.r_load[r], inst.capacity);
        self.r_load[r] += inst.demands[u];
        let new_ov = route_overload(self.r_load[r], inst.capacity);
        self.total_overload += new_ov - old_ov;
        if self.r_len[r] == 0 {
            self.active_routes += 1;
        }
        self.r_len[r] += 1;
        self.r_cost[r] += delta;
        self.total_cost += delta;

        let dem_u = inst.demands[u];
        let (base_load, base_pos) = if after == 0 {
            (0, 0u16)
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
        let mut savings: Vec<(i32, usize, usize, i32)> = Vec::with_capacity(n * 24);

        for u in 1..n {
            let du0 = cache.d_depot[u];
            let corr = &inst.correlated[u];
            let cdist = &cache.corr_dist[u];
            for idx in 0..corr.len() {
                let v = corr[idx];
                if u < v {
                    let duv = cdist[idx];
                    let s = du0 + cache.d_depot[v] - ((lambda * duv as f64).round() as i32);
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
            if ru == rv || st.r_load[ru] + st.r_load[rv] > inst.capacity {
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
            let delta = duv as i64 - cache.d_depot[u] as i64 - cache.d_depot[v] as i64;
            st.next[u] = v;
            st.d_next[u] = duv;
            st.prev[v] = u;
            st.d_prev[v] = duv;
            let base_load = st.r_load[ru];
            let mut p_idx = st.r_len[ru] as u16;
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

    let old_sum = st.r_cost[ru] + st.r_cost[rv];
    let old_ov =
        route_overload(st.r_load[ru], inst.capacity) + route_overload(st.r_load[rv], inst.capacity);
    st.recompute_route_meta(inst, cache, ru);
    st.recompute_route_meta(inst, cache, rv);
    let new_ov =
        route_overload(st.r_load[ru], inst.capacity) + route_overload(st.r_load[rv], inst.capacity);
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

    let old_sum = st.r_cost[ru] + st.r_cost[rv];
    let old_ov =
        route_overload(st.r_load[ru], inst.capacity) + route_overload(st.r_load[rv], inst.capacity);
    let old_rv_len = st.r_len[rv];
    st.recompute_route_meta(inst, cache, ru);
    st.recompute_route_meta(inst, cache, rv);
    let new_ov =
        route_overload(st.r_load[ru], inst.capacity) + route_overload(st.r_load[rv], inst.capacity);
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
    let cap = inst.capacity;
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
        let du = inst.demands[u];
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
                du + inst.demands[nu],
                nnu_v,
                d_pu_nnu - d_pu_u - st.d_next[nu],
            )
        } else {
            (0, 0, 0)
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
            let dv = inst.demands[v];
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
            if nv != u && obj_delta::<PENALIZED>((rem_u + duv - d_v_nv) as i64, reloc_dv, pen) < 0 {
                let add_after_v = duv + cache.dist(inst, u, nv) - d_v_nv;
                let dc = (rem_u + add_after_v) as i64;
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
                        let need = load_rv + du - cap;
                        let mut best_ej: Option<(usize, usize, usize, i64)> = None;
                        let mut w = st.r_head[rv];
                        while w != 0 {
                            let dw = inst.demands[w];
                            if dw >= need && w != v {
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
                                        let lb = dc + (rem_w + w_cdist[wi] - d_z_nz) as i64;
                                        if lb >= 0 {
                                            continue;
                                        }
                                        let add_w = w_cdist[wi] + cache.dist(inst, w, nz) - d_z_nz;
                                        let total_d = dc + (rem_w + add_w) as i64;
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
                if obj_delta::<PENALIZED>((rem_u + add_head) as i64, reloc_dv, pen) < 0 {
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
                    let budget = (d_pu_u + d_u_nu + d_pv_v + d_v_nv) as i64;
                    let d1 = cache.dist(inst, pu, v) as i64;
                    if obj_delta::<PENALIZED>(d1 - budget, swap_dv, pen) >= 0 {
                        false
                    } else {
                        let d12 = d1 + cache.dist(inst, pv, u) as i64;
                        if obj_delta::<PENALIZED>(d12 - budget, swap_dv, pen) >= 0 {
                            false
                        } else {
                            let d123 = d12 + cache.dist(inst, v, nu) as i64;
                            if obj_delta::<PENALIZED>(d123 - budget, swap_dv, pen) >= 0 {
                                false
                            } else {
                                let dc = d123 + cache.dist(inst, u, nv) as i64 - budget;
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
                let fwd_obj = if obj_delta::<PENALIZED>(
                    (rem_pair + duv - d_v_nv) as i64,
                    or2_dv,
                    pen,
                ) < 0
                {
                    let dc = (rem_pair + duv + cache.dist(inst, nu, nv) - d_v_nv) as i64;
                    obj_delta::<PENALIZED>(dc, or2_dv, pen)
                } else {
                    0
                };
                let rev_obj =
                    if obj_delta::<PENALIZED>((rem_pair - d_v_nv) as i64, or2_dv, pen) < 0 {
                        let d_v_nu = cache.dist(inst, v, nu);
                        if obj_delta::<PENALIZED>(
                            (rem_pair + d_v_nu - d_v_nv) as i64,
                            or2_dv,
                            pen,
                        ) < 0
                        {
                            let dc = (rem_pair + d_v_nu + cache.dist(inst, u, nv) - d_v_nv) as i64;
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
                let budget = (d_pu_u + st.d_next[nu] + d_pv_v + d_v_nv) as i64;
                let d_a = cache.dist(inst, pu, v) as i64;
                if obj_delta::<PENALIZED>(d_a - budget, s21_dv, pen) < 0 {
                    let d_ab = d_a + cache.dist(inst, v, nnu) as i64;
                    if obj_delta::<PENALIZED>(d_ab - budget, s21_dv, pen) < 0 {
                        let base = d_ab - budget;
                        let fwd_obj = obj_delta::<PENALIZED>(
                            base + cache.dist(inst, pv, u) as i64 + cache.dist(inst, nu, nv) as i64,
                            s21_dv,
                            pen,
                        );
                        let rev_obj = obj_delta::<PENALIZED>(
                            base + cache.dist(inst, pv, nu) as i64 + cache.dist(inst, u, nv) as i64,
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
                let d_v2 = dv + inst.demands[nv];
                if PENALIZED || (load_ru - d_pair + d_v2 <= cap && load_rv - d_v2 + d_pair <= cap) {
                    let s22_dv = if PENALIZED {
                        route_overload(load_ru - d_pair + d_v2, cap)
                            + route_overload(load_rv - d_v2 + d_pair, cap)
                            - ov_ru
                            - ov_rv
                    } else {
                        0
                    };
                    let budget = (d_pu_u + st.d_next[nu] + d_pv_v + st.d_next[nv]) as i64;
                    let d1 = cache.dist(inst, pu, v) as i64;
                    if obj_delta::<PENALIZED>(d1 - budget, s22_dv, pen) < 0 {
                        let d12 = d1 + cache.dist(inst, pv, u) as i64;
                        if obj_delta::<PENALIZED>(d12 - budget, s22_dv, pen) < 0 {
                            let d123 = d12 + cache.dist(inst, nv, nnu) as i64;
                            if obj_delta::<PENALIZED>(d123 - budget, s22_dv, pen) < 0 {
                                let nnv = st.next[nv];
                                let dc = d123 + cache.dist(inst, nu, nnv) as i64 - budget;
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
                let delta = (duv + cache.dist(inst, nu, nv) - d_u_nu - d_v_nv) as i64;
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
                let edge_budget = (d_u_nu + d_v_nv) as i64;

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
                    let d1 = cache.dist(inst, u, nv) as i64;
                    if obj_delta::<PENALIZED>(d1 - edge_budget, dv_s, pen) < 0 {
                        let dc = d1 + cache.dist(inst, v, nu) as i64 - edge_budget;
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
                    if obj_delta::<PENALIZED>(duv as i64 - edge_budget, dv_r, pen) < 0 {
                        let dc = duv as i64 + cache.dist(inst, nu, nv) as i64 - edge_budget;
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
/// routes) when doing so strictly reduces total cost or fleet size.
fn try_eliminate_small_routes(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
) {
    let cap = inst.capacity;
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
        // Check if every node has a feasible insertion in a neighboring route
        let mut plan: [(usize, usize, usize); 3] = [(0, 0, 0); 3];
        let mut extra_load: [(usize, i32); 3] = [(0, 0); 3];
        let mut extra_len = 0usize;
        let mut total_add = 0i64;
        let mut all_ok = true;

        for &u in &nodes[..k] {
            let du = inst.demands[u];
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
                let mut added = 0i32;
                for &(rr, l) in &extra_load[..extra_len] {
                    if rr == rn {
                        added += l;
                    }
                }
                if st.r_load[rn] + added + du > cap {
                    continue;
                }
                let nx = st.next[nb];
                let d_after = (cdist[idx] + cache.dist(inst, u, nx) - st.d_next[nb]) as i64;
                if d_after < best_d {
                    best_d = d_after;
                    best_p = (rn, nb);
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

        if all_ok && total_add < st.r_cost[r] {
            for &(u, _, _) in &plan[..k] {
                st.remove_node(inst, cache, u, undo);
            }
            for &(u, rn, after) in &plan[..k] {
                st.insert_after(inst, cache, u, rn, after, undo);
                frontier.mark_neighborhood(st, u);
            }
        }
    }
}

/// O(1) Elite Edge-Disagreement + Interior Customer-Edge Slack Tournament Seeding:
/// With prob 0.50 picks a uniform customer (ergodicity); otherwise draws `k = 3` uniform
/// candidates and picks the one maximizing `(1 - elite_agreement(u)) + 0.5 * interior_slack(u)`.
/// Depot-incident stems are excluded from slack so route endpoints are not artificially over-sampled.
fn select_ruin_seed(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &IlsState,
    elite: &[IlsState],
    rng: &mut Rng,
) -> usize {
    let n = inst.num_nodes;
    if n <= 2 || rng.gen_f64() < 0.50 {
        return 1 + rng.gen_range(n - 1);
    }
    let use_elite = elite.len() > 1;
    let inv_2e = if use_elite {
        1.0 / (2 * elite.len()) as f64
    } else {
        0.0
    };
    let mut best_u = 1 + rng.gen_range(n - 1);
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
        let score = disagreement + regret;
        if score > best_score {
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
    let cap = inst.capacity;
    *rem_stamp = rem_stamp.wrapping_add(1);
    if *rem_stamp == 0 {
        removed_flag.fill(0);
        *rem_stamp = 1;
    }
    let rs = *rem_stamp;
    removed.clear();

    let seed = select_ruin_seed(inst, cache, st, elite, rng);
    let target_rem = omega.min(n - 1).max(2);

    if rng.gen_f64() < 0.70 {
        let max_str = ((target_rem as f64).sqrt().ceil() as usize).clamp(2, 10);
        let mut route_touched: Vec<usize> = Vec::with_capacity(16);

        let mut try_ruin_around = |center: usize,
                                   st: &mut IlsState,
                                   removed: &mut Vec<usize>,
                                   route_touched: &mut Vec<usize>,
                                   rng: &mut Rng| {
            if removed_flag[center] == rs {
                return;
            }
            let r = st.route_of[center];
            if route_touched.contains(&r) || st.r_len[r] == 0 {
                return;
            }
            route_touched.push(r);
            let str_len = (1 + rng.gen_range(max_str))
                .min(st.r_len[r])
                .min(target_rem - removed.len());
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
        let du = inst.demands[u];
        *route_stamp = route_stamp.wrapping_add(1);
        if *route_stamp == 0 {
            route_seen.fill(0);
            *route_stamp = 1;
        }
        let rts = *route_stamp;

        let mut best_cost = (2 * cache.d_depot[u]) as i64;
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
            let d_after = (d_unb + cache.dist(inst, u, nx) - st.d_next[nb]) as i64;
            if d_after < best_cost && rng.gen_f64() >= blink_prob {
                best_cost = d_after;
                best_pos = Some((r, nb));
            }
            // Position immediately before nb
            let p = st.prev[nb];
            let d_before = (cache.dist(inst, p, u) + d_unb - st.d_prev[nb]) as i64;
            if d_before < best_cost && rng.gen_f64() >= blink_prob {
                best_cost = d_before;
                best_pos = Some((r, p));
            }
            // Also check route head once per route
            if r < route_seen.len() && route_seen[r] != rts {
                route_seen[r] = rts;
                let h = st.r_head[r];
                if h != nb {
                    let d_head =
                        (cache.d_depot[u] + cache.dist(inst, u, h) - st.d_prev[h]) as i64;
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
                let d_h = (cache.d_depot[u] + cache.dist(inst, u, h) - st.d_prev[h]) as i64;
                if d_h < best_cost {
                    best_cost = d_h;
                    best_pos = Some((r, 0));
                }
                let t = st.r_tail[r];
                let d_t = (cache.dist(inst, t, u) + cache.d_depot[u] - st.d_next[t]) as i64;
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
/// escalating rounds of penalized `local_search_dirty::<true>` + `swap_star_touched::<true>`.
/// Returns `true` ONLY when `total_overload == 0` AND every touched/allocated route passes
/// `r_load[r] <= capacity` (hard feasibility invariant), after feasible polish.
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
    pen_start: i64,
    pen_max: i64,
    max_rounds: usize,
    max_ls_moves: usize,
) -> bool {
    let cap = inst.capacity;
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

        // Collect overloaded routes first, then other touched routes (capped at 32) for penalized SWAP*.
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
            local_search_dirty::<true>(inst, cache, st, frontier, undo, ls_gran, pen, max_ls_moves);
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
    // Ironclad feasibility barrier: verify every touched or newly allocated route is <= cap.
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

    // Polish feasible repaired state on touched routes with strictly-feasible LS + SWAP*.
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
    local_search_dirty::<false>(inst, cache, st, frontier, undo, ls_gran, 0, max_ls_moves);
    if !touched_routes.is_empty()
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

/// Design 2A: Multi-Hop Route-Graph Augmenting-Chain Capacity Repair.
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
        in_delta: i32,
        parent_idx: usize,
        u: usize,
        swap_v: usize,
        anchor: usize,
    }

    const MAX_DEPTH: u8 = 8;
    const MAX_POPS: usize = 256;
    const MAX_SCAN_NODES: usize = 64;

    let cap = inst.capacity;
    let mut pool: Vec<ChainStep> = Vec::with_capacity(512);
    let mut best_r_cost: Vec<i64> = Vec::new();
    let mut best_r_delta: Vec<i32> = Vec::new();
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(i64, usize)>> =
        std::collections::BinaryHeap::with_capacity(512);
    let mut path_steps: Vec<usize> = Vec::with_capacity(16);

    for _chain in 0..max_chains {
        if st.total_overload <= 0 {
            break;
        }
        // Pick the most overloaded route r0.
        let mut r0 = usize::MAX;
        let mut max_ov = 0i32;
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
        best_r_delta.resize(num_r, i32::MAX);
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
                let du = inst.demands[u];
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
                        let dc = (rem_u + cdist[idx] + cache.dist(inst, u, nx) - st.d_next[nb])
                            as i64;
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
                    let dv = inst.demands[nb];
                    if du > dv && (du - dv) >= need_delta {
                        let delta_d = du - dv;
                        let pv = st.prev[nb];
                        let nv = st.next[nb];
                        let dc = (cache.dist(inst, pu, nb) + cache.dist(inst, nb, nu)
                            - st.d_prev[u]
                            - st.d_next[u]
                            + cache.dist(inst, pv, u)
                            + cache.dist(inst, u, nv)
                            - st.d_prev[nb]
                            - st.d_next[nb]) as i64;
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

/// Design 2B: Semi-Discrete Optimal Transport (Laguerre-Voronoi Power Diagram) K_min Initializer.
/// Runs once at startup ONLY when Clarke-Wright ends with `K > K_min = ceil(D / Q)`.
/// Balances all `K_min` territories simultaneously via Kantorovich dual ascent on scalar weights
/// `psi[0..K]`, sequences each cell, repairs residual integer overload via augmenting chains,
/// and returns `Some(state)` ONLY if strictly feasible (`total_overload == 0` and all `r_load <= cap`).
#[allow(clippy::too_many_arguments)]
fn init_laguerre_ot(
    inst: &CvrpInstance,
    cache: &SparseCache,
    k_target: usize,
    rng: &mut Rng,
    ls_gran: usize,
    pen_0: i64,
    pen_max: i64,
) -> Option<IlsState> {
    let n = inst.num_nodes;
    let m = n - 1;
    let cap = inst.capacity;
    // Scale-invariant O(N * K) work budget guard so 20k-node instances keep sub-second startup.
    if k_target == 0 || k_target >= m || m < 4 || n.saturating_mul(k_target) > 2_500_000 {
        return None;
    }

    // 1. Deterministic D^2 k-means++ seeding of k_target centroids.
    let mut cent: Vec<(f64, f64)> = Vec::with_capacity(k_target);
    let first = 1 + rng.gen_range(m);
    cent.push(inst.coords[first]);
    let mut min_d2 = vec![f64::INFINITY; n];
    for u in 1..n {
        let dx = inst.coords[u].0 - cent[0].0;
        let dy = inst.coords[u].1 - cent[0].1;
        min_d2[u] = dx * dx + dy * dy;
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

    // 2. Kantorovich dual ascent on Laguerre-Voronoi potentials psi[0..k_target].
    let k_cand = 16.min(k_target);
    let mut psi = vec![0.0_f64; k_target];
    let mut assign = vec![0usize; n];
    let mut loads = vec![0i32; k_target];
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

    for t in 0..40i32 {
        if t % 10 == 0 {
            refresh_cands(&cent, &mut top_cands, &mut buf);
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
            loads[best_r] += inst.demands[u];
            sum_d2 += best_d2;
        }
        if loads.iter().all(|&l| l <= cap) {
            break;
        }
        let mean_d2 = (sum_d2 / m as f64).max(1.0);
        let eta = (mean_d2 / cap as f64) * 0.92_f64.powi(t);
        let mut mean_psi = 0.0_f64;
        for r in 0..k_target {
            psi[r] += eta * (cap - loads[r]) as f64;
            mean_psi += psi[r];
        }
        mean_psi /= k_target as f64;
        for p in &mut psi {
            *p -= mean_psi;
        }
        // Recenter non-empty cells every 5 steps during first 25 iterations (guarded for L_r > 0).
        if t < 25 && t % 5 == 4 {
            let mut sx = vec![0.0_f64; k_target];
            let mut sy = vec![0.0_f64; k_target];
            for u in 1..n {
                let r = assign[u];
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
        }
    }

    // 3. Build IlsState from Laguerre cells (ordered by depot polar angle, then exact meta recompute).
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
        pos: vec![0u16; n],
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
            (pen_0 / 2).max(1),
            pen_max,
            8,
            4 * n,
        );
        if !ok {
            return None;
        }
    }

    // Hard feasibility barrier: unconditionally discard if ANY route violates capacity.
    if st.total_overload != 0 || st.r_load.iter().any(|&l| l > cap) {
        return None;
    }

    // Full strictly-feasible polish + SWAP*.
    frontier.clear();
    for u in 1..n {
        frontier.push(u);
    }
    local_search_dirty::<false>(inst, cache, &mut st, &mut frontier, &mut undo, ls_gran, 0, 10 * n);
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
        local_search_dirty::<false>(inst, cache, &mut st, &mut frontier, &mut undo, ls_gran, 0, 10 * n);
    }
    st.compact_routes();
    Some(st)
}

/// Mechanism A.1 (Fleet-Compression Tunnel): dissolves one route from the lightest decile by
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
    pen_start: i64,
    pen_max: i64,
    max_ls_moves: usize,
) -> bool {
    let cap = inst.capacity;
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
        let du = inst.demands[u];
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
            let d_after = (d_unb + cache.dist(inst, u, nx) - st.d_next[nb]) as i64;
            let s_after = 256i64.saturating_mul(d_after).saturating_add(ov_pen);
            if s_after < best_score {
                best_score = s_after;
                best_pos = Some((rn, nb));
            }

            let p = st.prev[nb];
            let d_before = (cache.dist(inst, p, u) + d_unb - st.d_prev[nb]) as i64;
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
                let d_h = (cache.d_depot[u] + cache.dist(inst, u, h) - st.d_prev[h]) as i64;
                let s_h = 256i64.saturating_mul(d_h).saturating_add(ov_pen);
                if s_h < best_score {
                    best_score = s_h;
                    best_pos = Some((rn, 0));
                }
                let t = st.r_tail[rn];
                let d_t = (cache.dist(inst, t, u) + cache.d_depot[u] - st.d_next[t]) as i64;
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
        (pen_start / 2).max(1),
        pen_max,
        8,
        max_ls_moves,
    )
}

/// Solves a CVRP instance using Localized Adaptive ILS (O(1) dirty-frontier granular LS,
/// zero-`sqrt` cached edge distances, both 2-opt* orientations, 2-step ejection chains,
/// and O(|touched routes|) delta-snapshot rollback).
pub fn solve_cvrp_ils(inst: &CvrpInstance, cfg: &HgsConfig) -> CvrpSolution {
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

    // Diverse Elite Pool (K = 8) for Exact Bipartite-Component Pareto Sewing and Phase-2 restarts.
    let mut elite: Vec<IlsState> = Vec::with_capacity(8);
    let mut elite_tested_best_gen: Vec<u64> = Vec::with_capacity(8);
    elite.push(best_state.clone());
    elite_tested_best_gen.push(0);

    let avg_route_len = ((n - 1) as f64 / state.active_routes.max(1) as f64).max(2.0);
    let omega_min = (avg_route_len * 0.75).round().clamp(8.0, 20.0);
    let omega_max = (avg_route_len * 3.5)
        .round()
        .clamp(28.0, 72.0)
        .min((n - 1) as f64 * 0.5);
    let mut omega_f = (omega_min + omega_max) * 0.4;
    let omega_mid = ((omega_min + omega_max) * 0.5).round().max(1.0) as usize;

    let total_secs = cfg.time_limit.as_secs_f64().max(0.05);
    let avg_edge = (best_cost as f64 / (n as f64).max(1.0)).max(1.0);
    let avg_dem = (inst.total_demand as f64 / (n - 1).max(1) as f64).max(1.0);
    let t_init = avg_edge * 0.12;
    let t_final = avg_edge * 0.005;

    // Scale-invariant Lagrangian penalty units: 256 * (2 * avg_edge / avg_dem) [distance/demand].
    let pen_0 = ((256.0 * 2.0 * avg_edge / avg_dem).round() as i64).max(1);
    let pen_max = pen_0.saturating_mul(256).max(256);
    let k_min = ((inst.total_demand + inst.capacity as i64 - 1) / inst.capacity as i64).max(1)
        as usize;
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

    // Initial SWAP* pass across all active routes.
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
        if state.total_cost < best_cost {
            best_cost = state.total_cost;
            best_state = state.clone();
            best_gen += 1;
            cur_cost = best_cost;
            elite[0] = best_state.clone();
            elite_tested_best_gen[0] = 0;
        }
    }

    // Initial Fleet-Compression attempts if Clarke-Wright started with K > K_min
    // (capped at 20% of time budget so very large instances never stall at startup).
    let startup_cap = cfg.time_limit / 5;
    for _ in 0..2 {
        if state.active_routes <= k_min || start.elapsed() >= startup_cap {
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
            if cur_cost < best_cost {
                best_cost = cur_cost;
                best_state = state.clone();
                best_gen += 1;
                elite[0] = best_state.clone();
                elite_tested_best_gen[0] = 0;
            }
        } else {
            undo.rollback(inst, &cache, &mut state);
        }
    }

    // Design 2B: Semi-Discrete Optimal Transport (Laguerre-Voronoi) K_min initializer
    // when CW + startup compression still has K > K_min (0ms overhead when already at K_min).
    if state.active_routes > k_min
        && start.elapsed() < startup_cap
        && let Some(ot_state) = init_laguerre_ot(
            inst,
            &cache,
            k_min,
            &mut rng,
            ls_gran,
            pen_0,
            pen_max,
        )
    {
        if ot_state.total_cost < best_cost {
            best_cost = ot_state.total_cost;
            best_state = ot_state.clone();
            best_gen += 1;
            insert_elite(&mut elite, &mut elite_tested_best_gen, &best_state, 8);
            state = ot_state;
            cur_cost = best_cost;
        } else if ot_state.active_routes < state.active_routes {
            insert_elite(&mut elite, &mut elite_tested_best_gen, &ot_state, 8);
            if (ot_state.total_cost as f64) <= (best_cost as f64) * 1.04 {
                state = ot_state;
                cur_cost = state.total_cost;
            }
        }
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

        let omega = (omega_f.round() as usize).max(2);
        let iter_max_moves = (16 * omega).max(2_000);
        let temp = t_init * (t_final / t_init).powf(frac);

        // Mechanism A.1: Fleet-Compression Tunnel when K > K_min.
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
                    insert_elite(&mut elite, &mut elite_tested_best_gen, &best_state, 8);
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

        // Localized SWAP* on the small set of routes modified in this iteration (Vidal 2022).
        if !undo.saved_meta.is_empty() && undo.saved_meta.len() <= 24 {
            touched_routes.clear();
            for &(r, _, _, _, _) in &undo.saved_meta {
                if r < state.r_len.len() && state.r_len[r] > 0 {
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
                    iter_max_moves,
                );
            }
        }

        let new_cost = state.total_cost;
        let delta = new_cost - cur_cost;

        if new_cost < best_cost {
            best_cost = new_cost;
            best_state = state.clone();
            best_gen += 1;
            cur_cost = new_cost;
            undo.commit();
            no_improve = 0;
            comp_interval = comp_base;
            omega_f = (omega_f * 0.98).max(omega_min);
            insert_elite(&mut elite, &mut elite_tested_best_gen, &best_state, 8);
        } else if delta <= 0 || (delta as f64) < -temp * rng.gen_f64().max(1e-12).ln() {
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
                insert_elite(&mut elite, &mut elite_tested_best_gen, &state, 8);
            }
        } else {
            undo.rollback(inst, &cache, &mut state);
            no_improve += 1;
            if no_improve.is_multiple_of(50) {
                omega_f = (omega_f * 1.05).min(omega_max);
            }
        }

        // Mechanism C.2: Scale-invariant amortized Exact Bipartite-Component Pareto Sewing.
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
                if winner.total_cost < best_cost {
                    best_cost = winner.total_cost;
                    best_state = winner;
                    best_gen += 1;
                    insert_elite(&mut elite, &mut elite_tested_best_gen, &best_state, 8);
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
            cur_cost = state.total_cost;
            if cur_cost < best_cost {
                best_cost = cur_cost;
                best_state = state.clone();
                best_gen += 1;
                insert_elite(&mut elite, &mut elite_tested_best_gen, &best_state, 8);
                no_improve = 0;
                comp_interval = comp_base;
            }
        }

        if no_improve >= 1800 {
            // AILS-II-style Phase-2 restart from a diverse elite member (or global best).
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

/// Exact Bipartite-Component Route Recombination in O(N * alpha(N)) time:
/// builds the overlap graph between routes of `a` and `b` (edge whenever a customer belongs to
/// route `r_a` in `a` and `r_b` in `b`). Each connected component partitions the exact same
/// customer subset in both `a` and `b`, so choosing `min(cost_a(C), cost_b(C))` independently
/// per component is 100% feasible and strictly improves `a` whenever `b` is better in any
/// disjoint region. Returns `Some(new_state)` iff strictly better than `a` (and records nodes
/// from routes taken from `b` in `sc.changed_nodes` for localized frontier polishing).
fn recombine_bipartite(
    inst: &CvrpInstance,
    a: &IlsState,
    b: &IlsState,
    sc: &mut RecombineScratch,
) -> Option<IlsState> {
    let n = inst.num_nodes;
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
    let mut d_prev = vec![0i32; n];
    let mut d_next = vec![0i32; n];
    let mut route_of = vec![0usize; n];
    let mut cum_load = vec![0i32; n];
    let mut pos = vec![0u16; n];
    let mut r_head = Vec::with_capacity(ra.max(rb));
    let mut r_tail = Vec::with_capacity(ra.max(rb));
    let mut r_load = Vec::with_capacity(ra.max(rb));
    let mut r_len = Vec::with_capacity(ra.max(rb));
    let mut r_cost = Vec::with_capacity(ra.max(rb));
    let mut total_cost = 0i64;
    sc.changed_nodes.clear();

    let mut copy_route = |src: &IlsState, src_r: usize, record_changed: bool, changed: &mut Vec<usize>| {
        let new_r = r_head.len();
        r_head.push(src.r_head[src_r]);
        r_tail.push(src.r_tail[src_r]);
        r_load.push(src.r_load[src_r]);
        r_len.push(src.r_len[src_r]);
        r_cost.push(src.r_cost[src_r]);
        total_cost += src.r_cost[src_r];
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

/// Inserts `cand` into the diverse elite pool (max size `cap`), deduplicating by cost so every
/// elite solution represents a distinct basin for Bipartite-Component Pareto Sewing.
fn insert_elite(
    elite: &mut Vec<IlsState>,
    elite_tested_best_gen: &mut Vec<u64>,
    cand: &IlsState,
    cap: usize,
) {
    if elite.iter().any(|e| e.total_cost == cand.total_cost) {
        return;
    }
    if elite.len() < cap {
        elite.push(cand.clone());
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
        elite_tested_best_gen[worst_idx] = 0;
    }
}

/// Reusable scratch buffers for zero-allocation localized SWAP* (Vidal 2022) with exact 1x
/// pairwise distance matrix `d_mat` (eliminating 8x redundant `sqrt` calls for `N > 2048`).
struct SwapStarScratch {
    r1_nodes: Vec<usize>,
    r2_nodes: Vec<usize>,
    r1_rem: Vec<i32>,
    r2_rem: Vec<i32>,
    /// Flat `n1 * n2` distance matrix `d_mat[i * n2 + j] = dist(r1_nodes[i], r2_nodes[j])`.
    d_mat: Vec<i32>,
    /// Top-3 cheapest insertion slots `(delta, after_node, next_node)` of each `u` in `r1` into `r2`.
    ins_u_in_r2: Vec<[(i32, usize, usize); 3]>,
    /// Top-3 cheapest insertion slots `(delta, after_node, next_node)` of each `v` in `r2` into `r1`.
    ins_v_in_r1: Vec<[(i32, usize, usize); 3]>,
    nbr_routes: Vec<usize>,
    touched_stamp: Vec<u32>,
    t_stamp: u32,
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
            touched_stamp: Vec::new(),
            t_stamp: 0,
        }
    }
}

/// Localized SWAP* (Vidal 2022) on `touched_routes`:
/// Precomputes `d_mat[i][j]` once per `(r1, r2)` pair (`1x |r1||r2|` distance calls),
/// deduplicates unordered touched pairs, and evaluates all `(u, v)` best-position swaps in O(1).
/// Monomorphized over `PENALIZED` for zero-overhead feasible fast path and exact `i64` penalized repair.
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
    let cap = inst.capacity;
    let mut any_improved = false;

    if sc.touched_stamp.len() < st.r_len.len() {
        sc.touched_stamp.resize(st.r_len.len(), 0);
    }
    sc.t_stamp = sc.t_stamp.wrapping_add(1);
    if sc.t_stamp == 0 {
        sc.touched_stamp.fill(0);
        sc.t_stamp = 1;
    }
    let ts = sc.t_stamp;
    for &r in touched_routes {
        if r < sc.touched_stamp.len() {
            sc.touched_stamp[r] = ts;
        }
    }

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
                    // Deduplicate unordered pairs when both r1 and r2 are in touched_routes.
                    if r2 < r1 && r2 < sc.touched_stamp.len() && sc.touched_stamp[r2] == ts {
                        continue;
                    }
                    sc.nbr_routes.push(r2);
                }
            }
            cur = st.next[cur];
        }

        let num_nbrs = sc.nbr_routes.len().min(10);
        for ni in 0..num_nbrs {
            if st.r_len[r1] == 0 || st.r_len[r1] > MAX_SWAP_STAR_LEN {
                break;
            }
            let r2 = sc.nbr_routes[ni];
            if st.r_len[r2] == 0 || st.r_len[r2] > MAX_SWAP_STAR_LEN {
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
    cap: i32,
    pen: i64,
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    sc: &mut SwapStarScratch,
) -> bool {
    const INF: i32 = i32::MAX / 4;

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

    let push_top3 = |slots: &mut [(i32, usize, usize); 3], delta: i32, a: usize, b: usize| {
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
        let du = inst.demands[u];
        let rem_u = sc.r1_rem[i];
        let pu = st.prev[u];
        let d_pu_nu = rem_u + st.d_prev[u] + st.d_next[u];
        let d0_u = cache.d_depot[u];
        let row = &sc.d_mat[i * n2..(i + 1) * n2];

        for j in 0..n2 {
            let v = sc.r2_nodes[j];
            let dv = inst.demands[v];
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

            let total_dc = (rem_u + rem_v + best_u_cost + best_v_cost) as i64;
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

