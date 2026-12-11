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

/// Precomputed sparse neighbor distances `corr_dist[u][i] == inst.d(u, inst.correlated[u][i])`
/// and depot distances `d_depot[u] == inst.d(0, u)` so hot loops avoid repeated `sqrt` calls
/// on large instances (`N > 2048`).
struct SparseCache {
    d_depot: Vec<i32>,
    corr_dist: Vec<Vec<i32>>,
}

impl SparseCache {
    fn build(inst: &CvrpInstance) -> Self {
        let n = inst.num_nodes;
        let mut d_depot = vec![0i32; n];
        let mut corr_dist = vec![Vec::new(); n];
        for u in 1..n {
            d_depot[u] = inst.d(0, u);
            corr_dist[u] = inst.correlated[u].iter().map(|&v| inst.d(u, v)).collect();
        }
        Self { d_depot, corr_dist }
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

/// Compact flat doubly-linked CVRP state with:
/// - cached consecutive edge distances (`d_prev`, `d_next`) to avoid repeated `sqrt`
/// - `cum_load` for O(1) inter-route 2-opt* feasibility checks
/// - `pos` for O(1) intra-route ordering checks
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
}

/// Zero-allocation flat undo log storing only routes modified during the current iteration.
struct UndoLog {
    saved_stamp: Vec<u32>,
    stamp: u32,
    /// `(route_id, node_slice_start, node_slice_len, load, cost)`
    saved_meta: Vec<(usize, usize, usize, i32, i64)>,
    saved_nodes: Vec<usize>,
    orig_total_cost: i64,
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
        self.r_load[r] -= inst.demands[u];
        self.r_len[r] -= 1;
        self.r_cost[r] += delta;
        self.total_cost += delta;
        if self.r_len[r] == 0 {
            self.r_cost[r] = 0;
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
        self.r_load[r] += inst.demands[u];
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
            st.free_routes.push(rv);
        }
        st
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
    st.recompute_route_meta(inst, cache, ru);
    st.recompute_route_meta(inst, cache, rv);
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
    st.recompute_route_meta(inst, cache, ru);
    st.recompute_route_meta(inst, cache, rv);
    if st.r_len[rv] == 0 {
        st.r_head[rv] = 0;
        st.r_tail[rv] = 0;
        st.r_cost[rv] = 0;
        st.free_routes.push(rv);
    }
    st.total_cost += (st.r_cost[ru] + st.r_cost[rv]) - old_sum;
    frontier.mark_neighborhood(st, u);
    frontier.mark_neighborhood(st, v);
    frontier.mark_neighborhood(st, nu);
    frontier.mark_neighborhood(st, nv);
}

/// Dirty-frontier localized granular local search with zero-`sqrt` cached edge distances,
/// both 2-opt* orientations, and 2-step ejection chains for capacity-blocked moves.
fn local_search_dirty(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    frontier: &mut DirtyFrontier,
    undo: &mut UndoLog,
    ls_gran: usize,
) {
    let cap = inst.capacity;
    let mut moves_guard = 0usize;
    let max_moves = 5_000;

    while let Some(u) = frontier.pop() {
        if moves_guard >= max_moves {
            break;
        }
        let corr = &inst.correlated[u];
        let cdist = &cache.corr_dist[u];
        let g = ls_gran.min(corr.len());

        // Hoist u's invariants outside the neighbor loop!
        let ru = st.route_of[u];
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
            let pv = st.prev[v];
            let nv = st.next[v];
            let dv = inst.demands[v];
            let d_pv_v = st.d_prev[v];
            let d_v_nv = st.d_next[v];

            // 1. Relocate u after v (exact bound: d(u, nv) >= 0 => skip sqrt if rem_u + duv - d_v_nv >= 0)
            if nv != u && rem_u + duv - d_v_nv < 0 {
                let add_after_v = duv + cache.dist(inst, u, nv) - d_v_nv;
                let delta = (rem_u + add_after_v) as i64;
                if delta < 0 {
                    if ru == rv || st.r_load[rv] + du <= cap {
                        let (op, on, _) = st.remove_node(inst, cache, u, undo);
                        st.insert_after(inst, cache, u, rv, v, undo);
                        frontier.mark_neighborhood(st, op);
                        frontier.mark_neighborhood(st, on);
                        frontier.mark_neighborhood(st, u);
                        frontier.mark_neighborhood(st, v);
                        moves_guard += 1;
                        break;
                    } else {
                        // 2-Step Ejection Chain: u wants to move ru -> rv (delta < 0),
                        // blocked only by capacity on rv. Try ejecting one node w from rv -> rz.
                        let need = st.r_load[rv] + du - cap;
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
                                        st.r_load[ru] - du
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
                                        let lb = delta + (rem_w + w_cdist[wi] - d_z_nz) as i64;
                                        if lb >= 0 {
                                            continue;
                                        }
                                        let add_w = w_cdist[wi] + cache.dist(inst, w, nz) - d_z_nz;
                                        let total_d = delta + (rem_w + add_w) as i64;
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
            if pv == 0 && (ru == rv || st.r_load[rv] + du <= cap) {
                let add_head = cache.d_depot[u] + duv - d_pv_v;
                if rem_u + add_head < 0 {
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
            if ru == rv || (st.r_load[ru] - du + dv <= cap && st.r_load[rv] - dv + du <= cap) {
                let delta: i64 = if nu == v {
                    let budget = d_pu_u + d_v_nv;
                    let d1 = cache.dist(inst, pu, v);
                    if d1 >= budget {
                        0
                    } else {
                        (d1 + cache.dist(inst, u, nv) - budget) as i64
                    }
                } else if nv == u {
                    let budget = d_pv_v + d_u_nu;
                    let d1 = cache.dist(inst, pv, u);
                    if d1 >= budget {
                        0
                    } else {
                        (d1 + cache.dist(inst, v, nu) - budget) as i64
                    }
                } else {
                    let budget = d_pu_u + d_u_nu + d_pv_v + d_v_nv;
                    let d1 = cache.dist(inst, pu, v);
                    if d1 >= budget {
                        0
                    } else {
                        let d12 = d1 + cache.dist(inst, pv, u);
                        if d12 >= budget {
                            0
                        } else {
                            let d123 = d12 + cache.dist(inst, v, nu);
                            if d123 >= budget {
                                0
                            } else {
                                (d123 + cache.dist(inst, u, nv) - budget) as i64
                            }
                        }
                    }
                };
                if delta < 0 {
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
            if nu != 0 && v != nu && nv != u && (ru == rv || st.r_load[rv] + d_pair <= cap) {
                let fwd_d = if rem_pair + duv - d_v_nv < 0 {
                    rem_pair + duv + cache.dist(inst, nu, nv) - d_v_nv
                } else {
                    0
                };
                let rev_d = if rem_pair - d_v_nv < 0 {
                    let d_v_nu = cache.dist(inst, v, nu);
                    if rem_pair + d_v_nu - d_v_nv < 0 {
                        rem_pair + d_v_nu + cache.dist(inst, u, nv) - d_v_nv
                    } else {
                        0
                    }
                } else {
                    0
                };
                if fwd_d < 0 || rev_d < 0 {
                    let rev = rev_d < fwd_d;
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
                && st.r_load[ru] - d_pair + dv <= cap
                && st.r_load[rv] - dv + d_pair <= cap
            {
                let budget = d_pu_u + st.d_next[nu] + d_pv_v + d_v_nv;
                let d_a = cache.dist(inst, pu, v);
                if d_a < budget {
                    let d_ab = d_a + cache.dist(inst, v, nnu);
                    if d_ab < budget {
                        let base = d_ab - budget;
                        let delta_fwd =
                            (base + cache.dist(inst, pv, u) + cache.dist(inst, nu, nv)) as i64;
                        let delta_rev =
                            (base + cache.dist(inst, pv, nu) + cache.dist(inst, u, nv)) as i64;
                        if delta_fwd < 0 || delta_rev < 0 {
                            let rev = delta_rev < delta_fwd;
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
                if st.r_load[ru] - d_pair + d_v2 <= cap && st.r_load[rv] - d_v2 + d_pair <= cap {
                    let budget = d_pu_u + st.d_next[nu] + d_pv_v + st.d_next[nv];
                    let d1 = cache.dist(inst, pu, v);
                    if d1 < budget {
                        let d12 = d1 + cache.dist(inst, pv, u);
                        if d12 < budget {
                            let d123 = d12 + cache.dist(inst, nv, nnu);
                            if d123 < budget {
                                let nnv = st.next[nv];
                                let delta = (d123 + cache.dist(inst, nu, nnv) - budget) as i64;
                                if delta < 0 {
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
                let load_u_tail = st.r_load[ru] - load_u_head;
                let load_v_head = st.cum_load[v];
                let load_v_tail = st.r_load[rv] - load_v_head;
                let edge_budget = d_u_nu + d_v_nv;

                // 7a. Straight cross: [..=u]+[nv..] and [..=v]+[nu..]
                if load_u_head + load_v_tail <= cap && load_v_head + load_u_tail <= cap {
                    let d1 = cache.dist(inst, u, nv);
                    if d1 < edge_budget {
                        let delta = (d1 + cache.dist(inst, v, nu) - edge_budget) as i64;
                        if delta < 0 {
                            apply_inter_2opt_star_straight(inst, cache, st, u, v, undo, frontier);
                            moves_guard += 1;
                            break;
                        }
                    }
                }
                // 7b. Reversed cross: [..=u]+rev([..=v]) and rev([nu..])+[nv..]
                if duv < edge_budget
                    && load_u_head + load_v_head <= cap
                    && load_u_tail + load_v_tail <= cap
                {
                    let delta = (duv + cache.dist(inst, nu, nv) - edge_budget) as i64;
                    if delta < 0 {
                        apply_inter_2opt_star_reversed(inst, cache, st, u, v, undo, frontier);
                        moves_guard += 1;
                        break;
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
        let mut extra_load: Vec<(usize, i32)> = Vec::with_capacity(3);
        let mut total_add = 0i64;
        let mut all_ok = true;

        for &u in &nodes[..k] {
            let du = inst.demands[u];
            let mut best_d = i64::MAX;
            let mut best_p = (0usize, 0usize);
            for &nb in &inst.correlated[u] {
                let rn = st.route_of[nb];
                if rn == r || st.r_len[rn] == 0 {
                    continue;
                }
                let added: i32 = extra_load
                    .iter()
                    .filter(|&&(rr, _)| rr == rn)
                    .map(|&(_, l)| l)
                    .sum();
                if st.r_load[rn] + added + du > cap {
                    continue;
                }
                let nx = st.next[nb];
                let d_after = (cache.dist(inst, nb, u) + cache.dist(inst, u, nx)
                    - st.d_next[nb]) as i64;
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
            extra_load.push((best_p.0, du));
            plan[extra_load.len() - 1] = (u, best_p.0, best_p.1);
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

/// Localized string-removal ruin + granular blink best-insertion recreate.
#[allow(clippy::too_many_arguments)]
fn ruin_and_recreate(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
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

    let seed = 1 + rng.gen_range(n - 1);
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
            // Position immediately before nb (only if not already checked as after prev[nb])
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

    // Initial full dirty-frontier LS + small-route elimination
    frontier.clear();
    for u in 1..n {
        frontier.push(u);
    }
    local_search_dirty(inst, &cache, &mut state, &mut frontier, &mut undo, ls_gran);
    try_eliminate_small_routes(inst, &cache, &mut state, &mut undo, &mut frontier);
    local_search_dirty(inst, &cache, &mut state, &mut frontier, &mut undo, ls_gran);

    let mut best_state = state.clone();
    let mut best_cost = state.total_cost;
    let mut cur_cost = state.total_cost;

    // Diverse Elite Pool (K = 8) for Exact Bipartite-Component Pareto Sewing and Phase-2 restarts.
    let mut elite: Vec<IlsState> = Vec::with_capacity(8);
    elite.push(best_state.clone());

    let avg_route_len = ((n - 1) as f64
        / state.r_len.iter().filter(|&&l| l > 0).count().max(1) as f64)
        .max(2.0);
    let omega_min = (avg_route_len * 0.75).round().clamp(8.0, 20.0);
    let omega_max = (avg_route_len * 3.5)
        .round()
        .clamp(28.0, 72.0)
        .min((n - 1) as f64 * 0.5);
    let mut omega_f = (omega_min + omega_max) * 0.4;

    let total_secs = cfg.time_limit.as_secs_f64().max(0.05);
    let avg_edge = (best_cost as f64 / (n as f64).max(1.0)).max(1.0);
    let t_init = avg_edge * 0.12;
    let t_final = avg_edge * 0.005;

    let mut removed: Vec<usize> = Vec::with_capacity(128);
    let mut removed_flag: Vec<u32> = vec![0; n];
    let mut rem_stamp: u32 = 0;
    let mut route_seen: Vec<u32> = vec![0; state.r_head.len() + 128];
    let mut route_stamp: u32 = 0;
    let mut touched_routes: Vec<usize> = Vec::with_capacity(64);
    let mut swap_star_scratch = SwapStarScratch::new();

    // Initial SWAP* pass across all active routes.
    touched_routes.clear();
    for (r, &len) in state.r_len.iter().enumerate() {
        if len > 0 {
            touched_routes.push(r);
        }
    }
    if swap_star_touched(
        inst,
        &cache,
        &mut state,
        &touched_routes,
        &mut undo,
        &mut frontier,
        &mut route_seen,
        &mut route_stamp,
        &mut swap_star_scratch,
    ) {
        local_search_dirty(inst, &cache, &mut state, &mut frontier, &mut undo, ls_gran);
        if state.total_cost < best_cost {
            best_cost = state.total_cost;
            best_state = state.clone();
            cur_cost = best_cost;
            elite[0] = best_state.clone();
        }
    }

    let mut iterations: usize = 0;
    let mut no_improve: usize = 0;

    loop {
        if (iterations & 31) == 0 && start.elapsed() >= cfg.time_limit {
            break;
        }
        iterations += 1;

        let frac = (start.elapsed().as_secs_f64() / total_secs).clamp(0.0, 1.0);
        let temp = t_init * (t_final / t_init).powf(frac);

        undo.begin(&state);
        frontier.clear();

        let omega = omega_f.round() as usize;
        ruin_and_recreate(
            inst,
            &cache,
            &mut state,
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

        local_search_dirty(inst, &cache, &mut state, &mut frontier, &mut undo, ls_gran);

        // Localized SWAP* on the small set of routes modified in this iteration (Vidal 2022).
        if !undo.saved_meta.is_empty() && undo.saved_meta.len() <= 24 {
            touched_routes.clear();
            for &(r, _, _, _, _) in &undo.saved_meta {
                if r < state.r_len.len() && state.r_len[r] > 0 {
                    touched_routes.push(r);
                }
            }
            if swap_star_touched(
                inst,
                &cache,
                &mut state,
                &touched_routes,
                &mut undo,
                &mut frontier,
                &mut route_seen,
                &mut route_stamp,
                &mut swap_star_scratch,
            ) {
                local_search_dirty(inst, &cache, &mut state, &mut frontier, &mut undo, ls_gran);
            }
        }

        let new_cost = state.total_cost;
        let delta = new_cost - cur_cost;

        if new_cost < best_cost {
            best_cost = new_cost;
            best_state = state.clone();
            cur_cost = new_cost;
            undo.commit();
            no_improve = 0;
            omega_f = (omega_f * 0.98).max(omega_min);
            insert_elite(&mut elite, &best_state, 8);
        } else if delta <= 0 || (delta as f64) < -temp * rng.gen_f64().max(1e-12).ln() {
            cur_cost = new_cost;
            undo.commit();
            no_improve += 1;
            if delta == 0 {
                omega_f = (omega_f * 1.02).min(omega_max);
            }
            if (new_cost - best_cost) as f64 <= (best_cost as f64) * 0.008 {
                insert_elite(&mut elite, &state, 8);
            }
        } else {
            undo.rollback(inst, &cache, &mut state);
            no_improve += 1;
            if no_improve.is_multiple_of(50) {
                omega_f = (omega_f * 1.05).min(omega_max);
            }
        }

        // Periodic Exact Bipartite-Component Pareto Sewing across the Elite Pool:
        // stitches the best disjoint spatial route clusters from `state` and every elite member
        // in O(N * alpha(N)) time, then polishes with dirty LS.
        if iterations.is_multiple_of(64) {
            let mut stitched_best: Option<IlsState> = None;
            let mut stitched_cost = best_cost;
            if let Some(recombined) = recombine_bipartite(inst, &cache, &best_state, &state)
                && recombined.total_cost < stitched_cost
            {
                stitched_cost = recombined.total_cost;
                stitched_best = Some(recombined);
            }
            for e in &elite {
                if let Some(recombined) = recombine_bipartite(inst, &cache, &best_state, e)
                    && recombined.total_cost < stitched_cost
                {
                    stitched_cost = recombined.total_cost;
                    stitched_best = Some(recombined);
                }
                if let Some(recombined) = recombine_bipartite(inst, &cache, e, &state)
                    && recombined.total_cost < stitched_cost
                {
                    stitched_cost = recombined.total_cost;
                    stitched_best = Some(recombined);
                }
            }
            if let Some(mut winner) = stitched_best {
                frontier.clear();
                for u in 1..n {
                    frontier.push(u);
                }
                local_search_dirty(inst, &cache, &mut winner, &mut frontier, &mut undo, ls_gran);
                if winner.total_cost < best_cost {
                    best_cost = winner.total_cost;
                    best_state = winner;
                    insert_elite(&mut elite, &best_state, 8);
                    no_improve = 0;
                }
            }
        }

        if iterations.is_multiple_of(512) {
            frontier.clear();
            try_eliminate_small_routes(inst, &cache, &mut state, &mut undo, &mut frontier);
            local_search_dirty(inst, &cache, &mut state, &mut frontier, &mut undo, ls_gran);
            cur_cost = state.total_cost;
            if cur_cost < best_cost {
                best_cost = cur_cost;
                best_state = state.clone();
                insert_elite(&mut elite, &best_state, 8);
                no_improve = 0;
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

/// Exact Bipartite-Component Route Recombination in O(N * alpha(N)) time:
/// builds the overlap graph between routes of `a` and `b` (edge whenever a customer belongs to
/// route `r_a` in `a` and `r_b` in `b`). Each connected component partitions the exact same
/// customer subset in both `a` and `b`, so choosing `min(cost_a(C), cost_b(C))` independently
/// per component is 100% feasible and strictly improves `a` whenever `b` is better in any
/// disjoint region. Returns `Some(new_state)` iff strictly better than `a`.
fn recombine_bipartite(
    inst: &CvrpInstance,
    cache: &SparseCache,
    a: &IlsState,
    b: &IlsState,
) -> Option<IlsState> {
    let n = inst.num_nodes;
    // Map active route indices to dense 0..ra and 0..rb
    let mut a_id = vec![usize::MAX; a.r_head.len()];
    let mut a_routes = Vec::new();
    for r in 0..a.r_head.len() {
        if a.r_len[r] > 0 {
            a_id[r] = a_routes.len();
            a_routes.push(r);
        }
    }
    let mut b_id = vec![usize::MAX; b.r_head.len()];
    let mut b_routes = Vec::new();
    for r in 0..b.r_head.len() {
        if b.r_len[r] > 0 {
            b_id[r] = b_routes.len();
            b_routes.push(r);
        }
    }
    let ra = a_routes.len();
    let rb = b_routes.len();
    let total_v = ra + rb;
    if total_v == 0 {
        return None;
    }

    // Disjoint-set union over 0..ra (routes of a) and ra..ra+rb (routes of b)
    let mut parent: Vec<usize> = (0..total_v).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for u in 1..n {
        let va = a_id[a.route_of[u]];
        let vb = ra + b_id[b.route_of[u]];
        let pa = find(&mut parent, va);
        let pb = find(&mut parent, vb);
        if pa != pb {
            parent[pb] = pa;
        }
    }

    // Accumulate route costs per component for a and b
    let mut cost_a = vec![0i64; total_v];
    let mut cost_b = vec![0i64; total_v];
    for (idx, &r) in a_routes.iter().enumerate() {
        let root = find(&mut parent, idx);
        cost_a[root] += a.r_cost[r];
    }
    for (idx, &r) in b_routes.iter().enumerate() {
        let root = find(&mut parent, ra + idx);
        cost_b[root] += b.r_cost[r];
    }

    // Check if b strictly beats a on at least one component
    let mut savings: i64 = 0;
    for root in 0..total_v {
        if parent[root] == root && cost_b[root] < cost_a[root] {
            savings += cost_a[root] - cost_b[root];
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

    let mut copy_route = |src: &IlsState, src_r: usize| {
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
            cur = src.next[cur];
        }
    };

    for (idx, &r) in a_routes.iter().enumerate() {
        let root = find(&mut parent, idx);
        if cost_a[root] <= cost_b[root] {
            copy_route(a, r);
        }
    }
    for (idx, &r) in b_routes.iter().enumerate() {
        let root = find(&mut parent, ra + idx);
        if cost_b[root] < cost_a[root] {
            copy_route(b, r);
        }
    }
    let _ = cache;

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
    })
}

/// Inserts `cand` into the diverse elite pool (max size `cap`), deduplicating by cost so every
/// elite solution represents a distinct basin for Bipartite-Component Pareto Sewing.
fn insert_elite(elite: &mut Vec<IlsState>, cand: &IlsState, cap: usize) {
    if elite.iter().any(|e| e.total_cost == cand.total_cost) {
        return;
    }
    if elite.len() < cap {
        elite.push(cand.clone());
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
    }
}

/// Reusable scratch buffers for zero-allocation localized SWAP* (Vidal 2022).
struct SwapStarScratch {
    r1_nodes: Vec<usize>,
    r2_nodes: Vec<usize>,
    r1_rem: Vec<i32>,
    r2_rem: Vec<i32>,
    /// Top-3 cheapest insertion slots `(delta, after_node, next_node)` of each `u` in `r1` into `r2`.
    ins_u_in_r2: Vec<[(i32, usize, usize); 3]>,
    /// Top-3 cheapest insertion slots `(delta, after_node, next_node)` of each `v` in `r2` into `r1`.
    ins_v_in_r1: Vec<[(i32, usize, usize); 3]>,
    nbr_routes: Vec<usize>,
}

impl SwapStarScratch {
    fn new() -> Self {
        Self {
            r1_nodes: Vec::with_capacity(64),
            r2_nodes: Vec::with_capacity(64),
            r1_rem: Vec::with_capacity(64),
            r2_rem: Vec::with_capacity(64),
            ins_u_in_r2: Vec::with_capacity(64),
            ins_v_in_r1: Vec::with_capacity(64),
            nbr_routes: Vec::with_capacity(64),
        }
    }
}

/// Localized SWAP* (Vidal 2022) on `touched_routes`:
/// For each touched route `r1` and each spatially adjacent route `r2`, precomputes the top-3
/// cheapest insertion slots of every `u in r1` into `r2` and every `v in r2` into `r1` in
/// $O(|r_1| \cdot |r_2|)$ distance evaluations (exact, zero-allocation), then evaluates all
/// capacity-feasible `(u, v)` best-position swaps in $O(1)$ per pair!
#[allow(clippy::too_many_arguments)]
fn swap_star_touched(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    touched_routes: &[usize],
    undo: &mut UndoLog,
    frontier: &mut DirtyFrontier,
    route_seen: &mut Vec<u32>,
    route_stamp: &mut u32,
    sc: &mut SwapStarScratch,
) -> bool {
    let cap = inst.capacity;
    let mut any_improved = false;

    for &r1 in touched_routes {
        if r1 >= st.r_len.len() || st.r_len[r1] == 0 || st.r_len[r1] > 48 {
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
                    && st.r_len[r2] <= 48
                    && route_seen[r2] != stamp
                {
                    route_seen[r2] = stamp;
                    sc.nbr_routes.push(r2);
                }
            }
            cur = st.next[cur];
        }

        let num_nbrs = sc.nbr_routes.len().min(10);
        for ni in 0..num_nbrs {
            if st.r_len[r1] == 0 {
                break;
            }
            let r2 = sc.nbr_routes[ni];
            if st.r_len[r2] == 0 {
                continue;
            }
            if try_swap_star_pair(inst, cache, st, r1, r2, cap, undo, frontier, sc) {
                any_improved = true;
            }
        }
    }

    any_improved
}

#[allow(clippy::too_many_arguments)]
fn try_swap_star_pair(
    inst: &CvrpInstance,
    cache: &SparseCache,
    st: &mut IlsState,
    r1: usize,
    r2: usize,
    cap: i32,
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

    // Precompute top-3 insertion slots of every u in r1 into r2.
    sc.ins_u_in_r2.clear();
    sc.ins_u_in_r2.resize(n1, [(INF, 0, 0); 3]);
    for i in 0..n1 {
        let u = sc.r1_nodes[i];
        let slots = &mut sc.ins_u_in_r2[i];
        let h2 = sc.r2_nodes[0];
        let d0 = cache.dist(inst, 0, u) + cache.dist(inst, u, h2) - st.d_prev[h2];
        push_top3(slots, d0, 0, h2);
        for &a in &sc.r2_nodes {
            let b = st.next[a];
            let d = cache.dist(inst, a, u) + cache.dist(inst, u, b) - st.d_next[a];
            push_top3(slots, d, a, b);
        }
    }

    // Precompute top-3 insertion slots of every v in r2 into r1.
    sc.ins_v_in_r1.clear();
    sc.ins_v_in_r1.resize(n2, [(INF, 0, 0); 3]);
    for j in 0..n2 {
        let v = sc.r2_nodes[j];
        let slots = &mut sc.ins_v_in_r1[j];
        let h1 = sc.r1_nodes[0];
        let d0 = cache.dist(inst, 0, v) + cache.dist(inst, v, h1) - st.d_prev[h1];
        push_top3(slots, d0, 0, h1);
        for &a in &sc.r1_nodes {
            let b = st.next[a];
            let d = cache.dist(inst, a, v) + cache.dist(inst, v, b) - st.d_next[a];
            push_top3(slots, d, a, b);
        }
    }

    let load1 = st.r_load[r1];
    let load2 = st.r_load[r2];

    let mut best_delta = 0i32;
    let mut best_move: Option<(usize, usize, usize, usize)> = None;

    for i in 0..n1 {
        let u = sc.r1_nodes[i];
        let du = inst.demands[u];
        let rem_u = sc.r1_rem[i];
        let pu = st.prev[u];
        let nu = st.next[u];
        let d_pu_nu = cache.dist(inst, pu, nu);

        for j in 0..n2 {
            let v = sc.r2_nodes[j];
            let dv = inst.demands[v];
            if load1 - du + dv > cap || load2 - dv + du > cap {
                continue;
            }
            let rem_v = sc.r2_rem[j];

            // Best insertion of u into r2 \ {v}: either non-adjacent top-3 slot or in-place of v.
            let pv = st.prev[v];
            let nv = st.next[v];
            let d_pv_nv = cache.dist(inst, pv, nv);
            let mut best_u_cost = cache.dist(inst, pv, u) + cache.dist(inst, u, nv) - d_pv_nv;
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
            let mut best_v_cost = cache.dist(inst, pu, v) + cache.dist(inst, v, nu) - d_pu_nu;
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

            let total_delta = rem_u + rem_v + best_u_cost + best_v_cost;
            if total_delta < best_delta {
                best_delta = total_delta;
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

