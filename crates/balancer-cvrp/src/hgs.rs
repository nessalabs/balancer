use crate::instance::CvrpInstance;
use crate::local_search::LocalSearch;
use crate::split::SplitWorkspace;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct HgsConfig {
    pub time_limit: Duration,
    pub seed: u64,
    pub mu: usize,
    pub lambda: usize,
    pub nb_elite: usize,
    pub nb_close: usize,
    pub target_feasible: f64,
    pub use_swap_star: bool,
    /// Number of parallel cooperative islands (1 = single-core, apples-to-apples with C++ HGS).
    pub threads: usize,
}

impl Default for HgsConfig {
    fn default() -> Self {
        Self {
            time_limit: Duration::from_secs(1),
            seed: 1,
            mu: 25,
            lambda: 40,
            nb_elite: 4,
            nb_close: 5,
            target_feasible: 0.20,
            use_swap_star: true,
            threads: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct CvrpSolution {
    pub routes: Vec<Vec<usize>>,
    pub cost: i64,
    pub iterations: usize,
    pub elapsed_ms: f64,
}

#[derive(Clone)]
struct Individual {
    tour: Vec<usize>,
    routes: Vec<Vec<usize>>,
    /// Predecessor and successor in routes (0 = depot) for O(n) broken-pairs distance.
    pred: Vec<usize>,
    succ: Vec<usize>,
    distance: i64,
    excess: i64,
    penalized_cost: f64,
    is_feasible: bool,
    biased_fitness: f64,
}

/// Symmetric undirected broken-pairs distance in `[0, 1]` from `(pred, succ)` arrays
/// (`0` = depot). Compares the 2-element incident neighbor multiset `{pred[u], succ[u]}`
/// for every customer `u in 1..n`, so distance is symmetric, `0.0` iff identical up to route
/// reversal, and strictly positive for distinct partitions such as `[[1, 2]]` vs `[[1], [2]]`.
#[inline]
pub(crate) fn broken_pairs_undirected(
    pred_a: &[usize],
    succ_a: &[usize],
    pred_b: &[usize],
    succ_b: &[usize],
) -> f64 {
    let n = pred_a.len();
    let m = n.saturating_sub(1);
    if m == 0 {
        return 0.0;
    }
    let mut diff = 0usize;
    for u in 1..n {
        let (a1, a2) = if pred_a[u] <= succ_a[u] {
            (pred_a[u], succ_a[u])
        } else {
            (succ_a[u], pred_a[u])
        };
        let (b1, b2) = if pred_b[u] <= succ_b[u] {
            (pred_b[u], succ_b[u])
        } else {
            (succ_b[u], pred_b[u])
        };
        if a1 == b1 && a2 == b2 {
            // Both incident edges match.
        } else if a1 == b1 || a1 == b2 || a2 == b1 || a2 == b2 {
            diff += 1;
        } else {
            diff += 2;
        }
    }
    (diff as f64) / (2.0 * m as f64)
}

#[cfg(test)]
pub(crate) fn cvrp_broken_pairs_routes(
    num_nodes: usize,
    routes_a: &[Vec<usize>],
    routes_b: &[Vec<usize>],
) -> f64 {
    let build = |routes: &[Vec<usize>]| -> (Vec<usize>, Vec<usize>) {
        let mut pred = vec![0usize; num_nodes];
        let mut succ = vec![0usize; num_nodes];
        for r in routes {
            for (idx, &u) in r.iter().enumerate() {
                pred[u] = if idx == 0 { 0 } else { r[idx - 1] };
                succ[u] = if idx + 1 < r.len() { r[idx + 1] } else { 0 };
            }
        }
        (pred, succ)
    };
    let (pa, sa) = build(routes_a);
    let (pb, sb) = build(routes_b);
    broken_pairs_undirected(&pa, &sa, &pb, &sb)
}

impl Individual {
    fn from_routes(inst: &CvrpInstance, mut routes: Vec<Vec<usize>>, pen_cap: f64) -> Self {
        routes.retain(|r| !r.is_empty());
        let n = inst.num_nodes;
        if n <= 1 {
            return Self {
                tour: Vec::new(),
                routes: Vec::new(),
                pred: vec![0; n],
                succ: vec![0; n],
                distance: 0,
                excess: 0,
                penalized_cost: 0.0,
                is_feasible: true,
                biased_fitness: f64::INFINITY,
            };
        }

        // Sort routes by polar angle of their barycenter around the depot so OX crossover
        // preserves spatially contiguous route clusters (Vidal et al. 2012).
        let (dx0, dy0) = inst.coords[0];
        routes.sort_by(|a, b| {
            let ang = |r: &[usize]| -> f64 {
                let (mut sx, mut sy) = (0.0, 0.0);
                for &u in r {
                    sx += inst.coords[u].0;
                    sy += inst.coords[u].1;
                }
                let inv = 1.0 / (r.len() as f64);
                (sy * inv - dy0).atan2(sx * inv - dx0)
            };
            ang(a)
                .partial_cmp(&ang(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let cap = inst.capacity as i64;
        let mut tour = Vec::with_capacity(n.saturating_sub(1));
        let mut pred = vec![0usize; n];
        let mut succ = vec![0usize; n];
        let mut distance: i64 = 0;
        let mut excess: i64 = 0;

        for r in &routes {
            let mut load: i64 = 0;
            let mut prev = 0usize;
            for (idx, &u) in r.iter().enumerate() {
                tour.push(u);
                pred[u] = prev;
                succ[u] = if idx + 1 < r.len() { r[idx + 1] } else { 0 };
                distance += inst.d_i64(prev, u);
                load += inst.demands[u] as i64;
                prev = u;
            }
            distance += inst.d_i64(prev, 0);
            if load > cap {
                excess += load - cap;
            }
        }

        let penalized_cost = (distance as f64) + pen_cap * (excess as f64);
        Self {
            tour,
            routes,
            pred,
            succ,
            distance,
            excess,
            penalized_cost,
            is_feasible: excess == 0,
            biased_fitness: f64::INFINITY,
        }
    }

    /// Symmetric broken-pairs distance in `[0, 1]` (Vidal et al. 2012): fraction of customer
    /// incident edges not shared between two undirected route sets.
    #[inline]
    fn broken_pairs(&self, other: &Self) -> f64 {
        broken_pairs_undirected(&self.pred, &self.succ, &other.pred, &other.succ)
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
    if bound <= 1 {
        return 0;
    }
    ((next_u64(state) >> 33) as usize) % bound
}

/// Order Crossover (OX) on two giant tours of length `m`.
fn crossover_ox(p1: &[usize], p2: &[usize], rng: &mut u64, out: &mut Vec<usize>, seen: &mut [bool]) {
    let m = p1.len();
    out.clear();
    if m == 0 {
        return;
    }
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

    let mut write_pos = (b + 1) % m;
    let mut read_pos = (b + 1) % m;
    for _ in 0..m {
        let u = p2[read_pos];
        if !seen[u] {
            out[write_pos] = u;
            seen[u] = true;
            write_pos = (write_pos + 1) % m;
        }
        read_pos = (read_pos + 1) % m;
    }
}

/// Reusable workspace for SISRs Ruin-and-Recreate (Christiaens & Vanden Berghe 2020).
struct SisrsWorkspace {
    route_of: Vec<usize>,
    pos_of: Vec<usize>,
    ruined_routes: Vec<bool>,
    removed: Vec<usize>,
    cands: Vec<usize>,
    loads: Vec<i64>,
    touched_routes: Vec<bool>,
}

impl SisrsWorkspace {
    fn new(num_nodes: usize) -> Self {
        Self {
            route_of: vec![usize::MAX; num_nodes],
            pos_of: vec![0; num_nodes],
            ruined_routes: Vec::new(),
            removed: Vec::new(),
            cands: Vec::new(),
            loads: Vec::new(),
            touched_routes: Vec::new(),
        }
    }

    /// Removes spatially adjacent strings of customers around a random seed across distinct
    /// routes, reinserts them via blink greedy insertion (`beta = 0.01`), and records which
    /// output routes were modified in `self.touched_routes`.
    fn ruin_and_recreate(
        &mut self,
        inst: &CvrpInstance,
        base_routes: &[Vec<usize>],
        pen_cap: f64,
        rng: &mut u64,
        out_routes: &mut Vec<Vec<usize>>,
    ) {
        out_routes.clear();
        out_routes.extend(base_routes.iter().cloned());
        let nr = out_routes.len();
        self.touched_routes.clear();
        let n = inst.num_nodes;
        if nr == 0 || n <= 1 {
            return;
        }
        self.route_of.fill(usize::MAX);
        for (r_idx, r) in out_routes.iter().enumerate() {
            for (p, &u) in r.iter().enumerate() {
                self.route_of[u] = r_idx;
                self.pos_of[u] = p;
            }
        }

        let seed_c = 1 + rand_usize(rng, n - 1);
        // Scale string count & length gently with instance size so 500–1,000 customer instances
        // can restructure larger regional neighborhoods while small instances stay compact.
        let extra_strings = (nr / 10).min(3);
        let max_strings = (2 + rand_usize(rng, 3 + extra_strings)).min(nr);
        let avg_len = ((n - 1) / nr.max(1)).max(1);
        let max_str_len = (6 + (avg_len / 5).min(4)).max(2);

        self.ruined_routes.clear();
        self.ruined_routes.resize(nr, false);
        self.removed.clear();

        self.cands.clear();
        self.cands.push(seed_c);
        self.cands.extend_from_slice(&inst.correlated[seed_c]);

        let mut strings_done = 0usize;
        for &c in &self.cands {
            if strings_done >= max_strings {
                break;
            }
            let r = self.route_of[c];
            if r >= nr || self.ruined_routes[r] || out_routes[r].is_empty() {
                continue;
            }
            self.ruined_routes[r] = true;
            strings_done += 1;

            let len = out_routes[r].len();
            let str_len = (1 + rand_usize(rng, max_str_len)).min(len);
            let p = self.pos_of[c];
            let start = if p + str_len <= len {
                p.saturating_sub(rand_usize(rng, str_len.min(p + 1)))
            } else {
                len.saturating_sub(str_len)
            };
            let end = (start + str_len).min(len);
            self.removed.extend(out_routes[r].drain(start..end));
        }

        // Compact out emptied routes while keeping `touched_routes` aligned.
        let mut write = 0usize;
        for read in 0..out_routes.len() {
            if !out_routes[read].is_empty() {
                if write != read {
                    out_routes.swap(write, read);
                }
                self.touched_routes.push(self.ruined_routes[read]);
                write += 1;
            }
        }
        out_routes.truncate(write);

        // Order removed customers: random (0), farthest-from-depot (1), or largest-demand (2).
        match rand_usize(rng, 3) {
            0 => {
                for i in (1..self.removed.len()).rev() {
                    let j = rand_usize(rng, i + 1);
                    self.removed.swap(i, j);
                }
            }
            1 => {
                self.removed
                    .sort_by_key(|&u| std::cmp::Reverse(inst.d_i64(0, u)));
            }
            _ => {
                self.removed
                    .sort_by_key(|&u| std::cmp::Reverse(inst.demands[u]));
            }
        }

        self.loads.clear();
        for r in out_routes.iter() {
            self.loads
                .push(r.iter().map(|&u| inst.demands[u] as i64).sum());
        }
        let cap = inst.capacity as i64;
        let max_load = cap.saturating_mul(2);

        for idx in 0..self.removed.len() {
            let u = self.removed[idx];
            let du = inst.demands[u] as i64;
            let mut best_cost = (inst.d_i64(0, u) + inst.d_i64(u, 0)) as f64;
            let mut best_pos: Option<(usize, usize)> = None;

            for (r_idx, r) in out_routes.iter().enumerate() {
                let new_load = self.loads[r_idx] + du;
                if new_load > max_load {
                    continue;
                }
                let pen_delta = if new_load > cap {
                    let old_over = (self.loads[r_idx] - cap).max(0);
                    ((new_load - cap - old_over) as f64) * pen_cap
                } else {
                    0.0
                };
                for k in 0..=r.len() {
                    if rand_usize(rng, 100) == 0 {
                        continue;
                    }
                    let a = if k == 0 { 0 } else { r[k - 1] };
                    let b = if k == r.len() { 0 } else { r[k] };
                    let delta =
                        (inst.d_i64(a, u) + inst.d_i64(u, b) - inst.d_i64(a, b)) as f64 + pen_delta;
                    if delta < best_cost {
                        best_cost = delta;
                        best_pos = Some((r_idx, k));
                    }
                }
            }

            if let Some((r_idx, k)) = best_pos {
                out_routes[r_idx].insert(k, u);
                self.loads[r_idx] += du;
                self.touched_routes[r_idx] = true;
            } else {
                out_routes.push(vec![u]);
                self.loads.push(du);
                self.touched_routes.push(true);
            }
        }
    }
}

/// Sub-population with an incremental symmetric broken-pairs proximity matrix.
/// Adding an individual computes `broken_pairs` in O(k·n) instead of recomputing all O(k²·n) pairs.
struct SubPopulation {
    inds: Vec<Individual>,
    /// Flat `cap × cap` symmetric matrix of broken-pairs distances.
    cap: usize,
    dist_mat: Vec<f64>,
    // Reusable scratch for biased fitness computation.
    avg_div: Vec<f64>,
    dists_buf: Vec<f64>,
    order_buf: Vec<usize>,
    div_order_buf: Vec<usize>,
    div_rank_buf: Vec<usize>,
    is_clone_buf: Vec<bool>,
}

impl SubPopulation {
    fn new(max_size: usize) -> Self {
        let cap = max_size.max(8);
        Self {
            inds: Vec::with_capacity(cap),
            cap,
            dist_mat: vec![0.0; cap * cap],
            avg_div: Vec::with_capacity(cap),
            dists_buf: Vec::with_capacity(cap),
            order_buf: Vec::with_capacity(cap),
            div_order_buf: Vec::with_capacity(cap),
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

    /// Returns the `rank`-th best individual by `penalized_cost` (requires
    /// `update_biased_fitness` to have been called after the last mutation).
    #[inline]
    fn elite_at(&self, rank: usize) -> &Individual {
        if rank < self.order_buf.len() {
            &self.inds[self.order_buf[rank]]
        } else {
            &self.inds[rank]
        }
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

    fn push(&mut self, ind: Individual) {
        let idx = self.inds.len();
        self.ensure_cap(idx + 1);
        let cap = self.cap;
        for j in 0..idx {
            let d = ind.broken_pairs(&self.inds[j]);
            self.dist_mat[idx * cap + j] = d;
            self.dist_mat[j * cap + idx] = d;
        }
        self.dist_mat[idx * cap + idx] = 0.0;
        self.inds.push(ind);
    }

    /// Recomputes normalized `biased_fitness` in `(0, 1)` (mean `0.5`, comparable across
    /// different subpopulation sizes) using the cached proximity matrix.
    fn update_biased_fitness(&mut self, nb_elite: usize, nb_close: usize) {
        let k = self.inds.len();
        self.order_buf.clear();
        if k == 0 {
            return;
        }
        let cap = self.cap;

        // Cost rank order (ascending `penalized_cost`).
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

        // Diversity rank order (descending `avg_div`).
        self.div_order_buf.clear();
        self.div_order_buf.extend(0..k);
        self.div_order_buf.sort_by(|&a, &b| {
            self.avg_div[b]
                .partial_cmp(&self.avg_div[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.div_rank_buf.clear();
        self.div_rank_buf.resize(k, 0);
        for (rank, &idx) in self.div_order_buf.iter().enumerate() {
            self.div_rank_buf[idx] = rank;
        }

        let kf = k as f64;
        let div_weight = (1.0 - (nb_elite as f64) / kf).max(0.0);
        let denom = kf * (1.0 + div_weight);
        for (cost_rank, &idx) in self.order_buf.iter().enumerate() {
            self.inds[idx].biased_fitness =
                ((cost_rank as f64 + 0.5) + div_weight * (self.div_rank_buf[idx] as f64 + 0.5))
                    / denom;
        }
    }

    /// Reorders `self.inds` and `self.dist_mat` to keep only `keep_order` indices.
    fn compact_by_indices(&mut self, keep_order: &[usize]) {
        let new_k = keep_order.len();
        let cap = self.cap;
        let mut new_mat = vec![0.0; cap * cap];
        for (ni, &oi) in keep_order.iter().enumerate() {
            for (nj, &oj) in keep_order.iter().enumerate() {
                new_mat[ni * cap + nj] = self.dist_mat[oi * cap + oj];
            }
        }
        let mut old_inds: Vec<Option<Individual>> = self.inds.drain(..).map(Some).collect();
        for &oi in keep_order {
            if let Some(ind) = old_inds[oi].take() {
                self.inds.push(ind);
            }
        }
        debug_assert_eq!(self.inds.len(), new_k);
        self.dist_mat = new_mat;
    }

    /// Selects the top `mu` survivors using cached broken-pairs distances (penalizing clones),
    /// compacts the population in cost-sorted order, and refreshes `biased_fitness`.
    fn select_survivors(&mut self, mu: usize, nb_elite: usize, nb_close: usize) {
        if self.inds.len() <= mu {
            self.update_biased_fitness(nb_elite, nb_close);
            return;
        }
        self.update_biased_fitness(nb_elite, nb_close);
        let k = self.inds.len();
        let cap = self.cap;

        // `self.order_buf` holds indices sorted by ascending `penalized_cost`.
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
        // Keep elites at front (sorted by ascending penalized_cost) so `feas_pop.inds[..nb_elite]`
        // are always the best individuals.
        surv.sort_by(|&a, &b| {
            self.inds[a]
                .penalized_cost
                .partial_cmp(&self.inds[b].penalized_cost)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.compact_by_indices(&surv);
        self.update_biased_fitness(nb_elite, nb_close);
    }

    /// Keeps only the best `keep` individuals by `penalized_cost` (for diversification restart).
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
        self.update_biased_fitness(nb_elite, nb_close);
    }

    fn update_penalties(&mut self, pen_cap: f64, nb_elite: usize, nb_close: usize) {
        for ind in &mut self.inds {
            ind.penalized_cost = (ind.distance as f64) + pen_cap * (ind.excess as f64);
        }
        self.update_biased_fitness(nb_elite, nb_close);
    }
}

fn select_parent<'a>(
    feas: &'a SubPopulation,
    infeas: &'a SubPopulation,
    rng: &mut u64,
) -> &'a Individual {
    let total = feas.len() + infeas.len();
    let pick = |idx: usize| -> &'a Individual {
        if idx < feas.len() {
            &feas.inds[idx]
        } else {
            &infeas.inds[idx - feas.len()]
        }
    };
    let a = pick(rand_usize(rng, total));
    let b = pick(rand_usize(rng, total));
    if a.biased_fitness <= b.biased_fitness {
        a
    } else {
        b
    }
}

type SharedBest = Arc<Mutex<(i64, Vec<Vec<usize>>)>>;

#[allow(clippy::too_many_arguments)]
fn generate_initial_individuals(
    inst: &CvrpInstance,
    cfg: &HgsConfig,
    count: usize,
    pen_cap: f64,
    start: Instant,
    split_ws: &mut SplitWorkspace,
    routes_buf: &mut Vec<Vec<usize>>,
    ls: &mut LocalSearch,
    feas_pop: &mut SubPopulation,
    infeas_pop: &mut SubPopulation,
    best_cost: &mut i64,
    best_routes: &mut Vec<Vec<usize>>,
    shared_best: Option<&SharedBest>,
    rng: &mut u64,
) {
    let n = inst.num_nodes;
    let m = inst.num_customers();
    let mut base_tour: Vec<usize> = (1..n).collect();
    let angle_offset = ((next_u64(rng) >> 11) as f64) * (std::f64::consts::TAU / ((1u64 << 53) as f64));

    for k in 0..count {
        if start.elapsed() >= cfg.time_limit && !best_routes.is_empty() {
            break;
        }
        if k == 0 {
            base_tour.sort_by(|&a, &b| {
                let aa = (inst.polar_angle[a] + angle_offset).rem_euclid(std::f64::consts::TAU);
                let bb = (inst.polar_angle[b] + angle_offset).rem_euclid(std::f64::consts::TAU);
                aa.partial_cmp(&bb).unwrap_or(std::cmp::Ordering::Equal)
            });
        } else {
            for i in (1..m).rev() {
                let j = rand_usize(rng, i + 1);
                base_tour.swap(i, j);
            }
        }
        split_ws.split_into(inst, &base_tour, pen_cap, true, routes_buf);
        ls.run(inst, routes_buf, pen_cap, cfg.use_swap_star, rng);
        let ind = Individual::from_routes(inst, std::mem::take(routes_buf), pen_cap);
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
            let mut rep_routes = ind.routes.clone();
            infeas_pop.push(ind);
            if k % 2 == 0 {
                ls.run(inst, &mut rep_routes, pen_cap * 10.0, cfg.use_swap_star, rng);
                let rep = Individual::from_routes(inst, rep_routes, pen_cap);
                if rep.is_feasible {
                    if rep.distance < *best_cost {
                        *best_cost = rep.distance;
                        *best_routes = rep.routes.clone();
                        if let Some(sh) = shared_best
                            && let Ok(mut guard) = sh.lock()
                            && *best_cost < guard.0
                        {
                            guard.0 = *best_cost;
                            guard.1 = best_routes.clone();
                        }
                    }
                    feas_pop.push(rep);
                }
            }
        }
    }
}

fn solve_island(
    inst: &CvrpInstance,
    cfg: &HgsConfig,
    seed: u64,
    shared_best: Option<&SharedBest>,
) -> CvrpSolution {
    let start = Instant::now();
    let n = inst.num_nodes;
    if n <= 1 {
        return CvrpSolution {
            routes: Vec::new(),
            cost: 0,
            iterations: 0,
            elapsed_ms: 0.0,
        };
    }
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

    let m = inst.num_customers();
    let mut rng = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);

    let avg_edge: f64 = if m > 0 {
        (1..n).map(|u| inst.d_i64(0, u) as f64).sum::<f64>() / (m as f64)
    } else {
        1.0
    };
    let avg_dem = (inst.total_demand as f64 / (m.max(1) as f64)).max(1.0);
    let max_d0: f64 = (1..n)
        .map(|u| (inst.d_i64(0, u) + inst.d_i64(u, 0)) as f64)
        .fold(0.0_f64, f64::max);
    let min_pos_dem: f64 = inst.demands[1..n]
        .iter()
        .copied()
        .filter(|&d| d > 0)
        .min()
        .unwrap_or(1) as f64;
    let max_d0_per_dem = (max_d0 / min_pos_dem.max(1.0)).max(1.0);
    let pen_cap_max = (20.0 * max_d0_per_dem).max(10_000.0);
    let mut pen_cap = (avg_edge / avg_dem).clamp(1.0, (2.0 * max_d0_per_dem).max(200.0));

    let mut split_ws = SplitWorkspace::new(m);
    let mut sisrs_ws = SisrsWorkspace::new(n);
    let mut routes_buf: Vec<Vec<usize>> = Vec::new();
    let mut ls = LocalSearch::new(n);
    let max_pop = cfg.mu + cfg.lambda + 4;
    let mut feas_pop = SubPopulation::new(max_pop);
    let mut infeas_pop = SubPopulation::new(max_pop);

    let mut best_cost = i64::MAX;
    let mut best_routes: Vec<Vec<usize>> = Vec::new();

    // 1. Initial population (polar sweep + random permutations -> Split -> LS).
    let init_count = (cfg.mu * 2).max(20);
    generate_initial_individuals(
        inst,
        cfg,
        init_count,
        pen_cap,
        start,
        &mut split_ws,
        &mut routes_buf,
        &mut ls,
        &mut feas_pop,
        &mut infeas_pop,
        &mut best_cost,
        &mut best_routes,
        shared_best,
        &mut rng,
    );

    if best_routes.is_empty() {
        let base_tour: Vec<usize> = (1..n).collect();
        split_ws.split_into(inst, &base_tour, pen_cap_max, false, &mut routes_buf);
        // Record the strictly feasible Split baseline BEFORE penalized LS so LS can never
        // discard feasibility on high-cost-scale instances.
        let split_ind = Individual::from_routes(inst, routes_buf.clone(), pen_cap);
        if split_ind.is_feasible {
            best_cost = split_ind.distance;
            best_routes = split_ind.routes.clone();
            if let Some(sh) = shared_best
                && let Ok(mut guard) = sh.lock()
                && best_cost < guard.0
            {
                guard.0 = best_cost;
                guard.1 = best_routes.clone();
            }
            feas_pop.push(split_ind);
        }
        ls.run(inst, &mut routes_buf, pen_cap_max, cfg.use_swap_star, &mut rng);
        let ind = Individual::from_routes(inst, std::mem::take(&mut routes_buf), pen_cap);
        if ind.is_feasible {
            if ind.distance < best_cost {
                best_cost = ind.distance;
                best_routes = ind.routes.clone();
                if let Some(sh) = shared_best
                    && let Ok(mut guard) = sh.lock()
                    && best_cost < guard.0
                {
                    guard.0 = best_cost;
                    guard.1 = best_routes.clone();
                }
            }
            feas_pop.push(ind);
        }
    }

    feas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
    infeas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);

    // 2. Main HGS + SISRs evolutionary loop with incremental proximity & diversification restart.
    let mut child_tour = Vec::with_capacity(m);
    let mut seen_buf = vec![false; n];
    let mut iterations = 0usize;
    let mut iters_since_best = 0usize;
    let mut recent_feas = 0usize;
    let mut recent_total = 0usize;
    let diversify_limit = 800usize;

    while start.elapsed() < cfg.time_limit {
        iterations += 1;
        iters_since_best += 1;
        if feas_pop.is_empty() && infeas_pop.is_empty() {
            break;
        }

        // 25% of iterations use SISRs 2D spatial ruin-and-recreate + selective-route LS;
        // 75% use Order Crossover (OX) + Bellman Split + full LS.
        if iterations.is_multiple_of(4) && !feas_pop.is_empty() {
            let elite_span = feas_pop.len().min(cfg.nb_elite.max(2));
            let parent = feas_pop.elite_at(rand_usize(&mut rng, elite_span));
            sisrs_ws.ruin_and_recreate(inst, &parent.routes, pen_cap, &mut rng, &mut routes_buf);
            ls.run_selective(
                inst,
                &mut routes_buf,
                pen_cap,
                cfg.use_swap_star,
                Some(&sisrs_ws.touched_routes),
                &mut rng,
            );
        } else {
            let p1 = select_parent(&feas_pop, &infeas_pop, &mut rng);
            let p2 = select_parent(&feas_pop, &infeas_pop, &mut rng);
            crossover_ox(&p1.tour, &p2.tour, &mut rng, &mut child_tour, &mut seen_buf);
            split_ws.split_into(inst, &child_tour, pen_cap, true, &mut routes_buf);
            ls.run(inst, &mut routes_buf, pen_cap, cfg.use_swap_star, &mut rng);
        }

        let ind = Individual::from_routes(inst, std::mem::take(&mut routes_buf), pen_cap);

        recent_total += 1;
        if ind.is_feasible {
            recent_feas += 1;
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
                feas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
            } else {
                feas_pop.update_biased_fitness(cfg.nb_elite, cfg.nb_close);
            }
        } else {
            let mut rep_routes = ind.routes.clone();
            infeas_pop.push(ind);
            if infeas_pop.len() >= cfg.mu + cfg.lambda {
                infeas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
            } else {
                infeas_pop.update_biased_fitness(cfg.nb_elite, cfg.nb_close);
            }

            if rand_usize(&mut rng, 2) == 0 {
                ls.run(inst, &mut rep_routes, pen_cap * 10.0, cfg.use_swap_star, &mut rng);
                let rep = Individual::from_routes(inst, rep_routes, pen_cap);
                if rep.is_feasible {
                    if rep.distance < best_cost {
                        best_cost = rep.distance;
                        best_routes = rep.routes.clone();
                        iters_since_best = 0;
                        if let Some(sh) = shared_best
                            && let Ok(mut guard) = sh.lock()
                            && best_cost < guard.0
                        {
                            guard.0 = best_cost;
                            guard.1 = best_routes.clone();
                        }
                    }
                    feas_pop.push(rep);
                    if feas_pop.len() >= cfg.mu + cfg.lambda {
                        feas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
                    } else {
                        feas_pop.update_biased_fitness(cfg.nb_elite, cfg.nb_close);
                    }
                }
            }
        }

        // Periodic elite migration between cooperative islands.
        if let Some(sh) = shared_best
            && iterations.is_multiple_of(60)
            && let Ok(guard) = sh.lock()
            && guard.0 < best_cost
            && !guard.1.is_empty()
        {
            best_cost = guard.0;
            best_routes = guard.1.clone();
            iters_since_best = 0;
            let migrant = Individual::from_routes(inst, best_routes.clone(), pen_cap);
            feas_pop.push(migrant);
            if feas_pop.len() >= cfg.mu + cfg.lambda {
                feas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
            } else {
                feas_pop.update_biased_fitness(cfg.nb_elite, cfg.nb_close);
            }
        }

        if recent_total >= 100 {
            let frac = (recent_feas as f64) / (recent_total as f64);
            if frac < cfg.target_feasible - 0.05 {
                pen_cap = (pen_cap * 1.2).min(pen_cap_max);
            } else if frac > cfg.target_feasible + 0.05 {
                pen_cap = (pen_cap * 0.85).max(0.1);
            }
            infeas_pop.update_penalties(pen_cap, cfg.nb_elite, cfg.nb_close);
            recent_feas = 0;
            recent_total = 0;
        }

        // Population diversification restart on stagnation (Vidal 2022).
        if iters_since_best >= diversify_limit && start.elapsed() < cfg.time_limit {
            let keep = (cfg.mu / 3).max(4);
            feas_pop.keep_best(keep, cfg.nb_elite, cfg.nb_close);
            infeas_pop.keep_best(keep, cfg.nb_elite, cfg.nb_close);
            generate_initial_individuals(
                inst,
                cfg,
                cfg.mu,
                pen_cap,
                start,
                &mut split_ws,
                &mut routes_buf,
                &mut ls,
                &mut feas_pop,
                &mut infeas_pop,
                &mut best_cost,
                &mut best_routes,
                shared_best,
                &mut rng,
            );
            feas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
            infeas_pop.select_survivors(cfg.mu, cfg.nb_elite, cfg.nb_close);
            iters_since_best = 0;
        }
    }

    CvrpSolution {
        routes: best_routes,
        cost: best_cost,
        iterations,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

/// Solves a CVRP instance:
/// - For `num_customers() < 300` with `i32`-safe distances, runs Hybrid Genetic Search + SISRs
///   Ruin-and-Recreate (`cfg.mu`, `cfg.lambda`, `cfg.nb_elite`, `cfg.nb_close`,
///   `cfg.target_feasible`, `cfg.use_swap_star`, `cfg.threads`).
/// - For `num_customers() >= 300` or large coordinate spans requiring `i64` distances, dispatches
///   to [`crate::ils::solve_cvrp_ils`] (Localized Adaptive ILS, which honors `time_limit`, `seed`,
///   `threads`, and `use_swap_star`).
///
/// Returns `cost = 0` with empty routes if `num_nodes <= 1`, or `cost = i64::MAX` with empty
/// routes if `capacity <= 0` or any customer demand is negative or exceeds `capacity`.
pub fn solve_cvrp(inst: &CvrpInstance, cfg: &HgsConfig) -> CvrpSolution {
    if inst.num_nodes <= 1 {
        return CvrpSolution {
            routes: Vec::new(),
            cost: 0,
            iterations: 0,
            elapsed_ms: 0.0,
        };
    }
    if inst.capacity <= 0
        || inst.demands.len() < inst.num_nodes
        || inst.coords.len() < inst.num_nodes
        || inst.demands[1..inst.num_nodes]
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
    if inst.num_customers() >= 300 || inst.has_large_distances() {
        return crate::ils::solve_cvrp_ils(inst, cfg);
    }
    let threads = cfg.threads.max(1);
    if threads == 1 {
        return solve_island(inst, cfg, cfg.seed, None);
    }

    let start = Instant::now();
    let shared_best = Arc::new(Mutex::new((i64::MAX, Vec::<Vec<usize>>::new())));
    let mut total_iters = 0usize;

    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let sh = Arc::clone(&shared_best);
            let island_seed = cfg.seed.wrapping_add((tid as u64).wrapping_mul(1009));
            handles.push(s.spawn(move || solve_island(inst, cfg, island_seed, Some(&sh))));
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
    CvrpSolution {
        routes: guard.1.clone(),
        cost: guard.0,
        iterations: total_iters,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}
