use crate::instance::CvrpInstance;
use crate::local_search::LocalSearch;
use crate::split::split_giant_tour;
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

impl Individual {
    fn from_routes(inst: &CvrpInstance, mut routes: Vec<Vec<usize>>, pen_cap: f64) -> Self {
        routes.retain(|r| !r.is_empty());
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
            ang(a).partial_cmp(&ang(b)).unwrap_or(std::cmp::Ordering::Equal)
        });

        let n = inst.num_nodes;
        let mut tour = Vec::with_capacity(n - 1);
        let mut pred = vec![0usize; n];
        let mut succ = vec![0usize; n];
        let mut distance: i64 = 0;
        let mut excess: i64 = 0;

        for r in &routes {
            let mut load: i32 = 0;
            let mut prev = 0usize;
            for (idx, &u) in r.iter().enumerate() {
                tour.push(u);
                pred[u] = prev;
                succ[u] = if idx + 1 < r.len() { r[idx + 1] } else { 0 };
                distance += inst.d(prev, u) as i64;
                load += inst.demands[u];
                prev = u;
            }
            distance += inst.d(prev, 0) as i64;
            if load > inst.capacity {
                excess += (load - inst.capacity) as i64;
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
            biased_fitness: 0.0,
        }
    }

    /// Broken-pairs distance in `[0, 1]` (Vidal et al. 2012): fraction of customer edges not shared.
    #[inline]
    fn broken_pairs(&self, other: &Self) -> f64 {
        let m = self.tour.len();
        if m == 0 {
            return 0.0;
        }
        let mut diff = 0usize;
        for u in 1..self.pred.len() {
            if self.succ[u] != other.succ[u] && self.succ[u] != other.pred[u] {
                diff += 1;
            }
            if self.pred[u] == 0 && other.pred[u] != 0 && other.succ[u] != 0 {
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

/// Order Crossover (OX) on two giant tours of length `m`.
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

fn update_biased_fitness(pop: &mut [Individual], nb_elite: usize, nb_close: usize) {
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

    let mut div_order: Vec<usize> = (0..k).collect();
    div_order.sort_by(|&a, &b| {
        avg_div[b]
            .partial_cmp(&avg_div[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut div_rank = vec![0usize; k];
    for (rank, &idx) in div_order.iter().enumerate() {
        div_rank[idx] = rank;
    }

    let div_weight = 1.0 - (nb_elite as f64) / (k.max(1) as f64);
    for i in 0..k {
        pop[i].biased_fitness = (i as f64) + div_weight * (div_rank[i] as f64);
    }
}

fn select_survivors(pop: &mut Vec<Individual>, mu: usize, nb_elite: usize, nb_close: usize) {
    if pop.len() <= mu {
        return;
    }
    update_biased_fitness(pop, nb_elite, nb_close);
    let k = pop.len();
    let mut is_clone = vec![false; k];
    for i in 1..k {
        for j in (0..i).rev() {
            if (pop[i].penalized_cost - pop[j].penalized_cost).abs() > 1e-6 {
                break;
            }
            if pop[i].broken_pairs(&pop[j]) < 1e-6 {
                is_clone[i] = true;
                break;
            }
        }
    }
    for (i, ind) in pop.iter_mut().enumerate() {
        if is_clone[i] {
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

fn select_parent<'a>(
    feas: &'a [Individual],
    infeas: &'a [Individual],
    rng: &mut u64,
) -> &'a Individual {
    let total = feas.len() + infeas.len();
    let pick = |idx: usize| -> &'a Individual {
        if idx < feas.len() {
            &feas[idx]
        } else {
            &infeas[idx - feas.len()]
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

/// Solves a CVRP instance using Hybrid Genetic Search (HGS-CVRP, Vidal 2022).
pub fn solve_cvrp(inst: &CvrpInstance, cfg: &HgsConfig) -> CvrpSolution {
    let start = Instant::now();
    let n = inst.num_nodes;
    let m = inst.num_customers();
    let mut rng = cfg.seed.wrapping_add(0x9e37_79b9_7f4a_7c15);

    // Initial capacity penalty scaled to average edge length / average demand.
    let avg_edge: f64 = if m > 0 {
        (1..n).map(|u| inst.d(0, u) as f64).sum::<f64>() / (m as f64)
    } else {
        1.0
    };
    let avg_dem = (inst.total_demand as f64 / (m.max(1) as f64)).max(1.0);
    let mut pen_cap = (avg_edge / avg_dem).clamp(1.0, 200.0);

    let mut ls = LocalSearch::new(n);
    let mut feas_pop: Vec<Individual> = Vec::with_capacity(cfg.mu + cfg.lambda + 2);
    let mut infeas_pop: Vec<Individual> = Vec::with_capacity(cfg.mu + cfg.lambda + 2);

    let mut best_cost = i64::MAX;
    let mut best_routes: Vec<Vec<usize>> = Vec::new();

    // 1. Build initial population (4 * mu random permutations + polar sweep seed -> Split -> LS).
    let init_count = (cfg.mu * 2).max(20);
    let mut base_tour: Vec<usize> = (1..n).collect();

    for k in 0..init_count {
        if start.elapsed() >= cfg.time_limit && !best_routes.is_empty() {
            break;
        }
        if k == 0 {
            // Polar-angle sweep seed.
            base_tour.sort_by(|&a, &b| {
                inst.polar_angle[a]
                    .partial_cmp(&inst.polar_angle[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        } else {
            for i in (1..m).rev() {
                let j = rand_usize(&mut rng, i + 1);
                base_tour.swap(i, j);
            }
        }
        let mut routes = split_giant_tour(inst, &base_tour, pen_cap, true);
        ls.run(inst, &mut routes, pen_cap, cfg.use_swap_star, &mut rng);
        let ind = Individual::from_routes(inst, routes, pen_cap);
        if ind.is_feasible {
            if ind.distance < best_cost {
                best_cost = ind.distance;
                best_routes = ind.routes.clone();
            }
            feas_pop.push(ind);
        } else {
            // Try immediate repair with 10x penalty on half of infeasible initial individuals.
            let mut rep_routes = ind.routes.clone();
            infeas_pop.push(ind);
            if k % 2 == 0 {
                ls.run(inst, &mut rep_routes, pen_cap * 10.0, cfg.use_swap_star, &mut rng);
                let rep = Individual::from_routes(inst, rep_routes, pen_cap);
                if rep.is_feasible {
                    if rep.distance < best_cost {
                        best_cost = rep.distance;
                        best_routes = rep.routes.clone();
                    }
                    feas_pop.push(rep);
                }
            }
        }
    }

    // Fallback: guarantee at least one feasible solution via strict feasible Split.
    if best_routes.is_empty() {
        let mut routes = split_giant_tour(inst, &base_tour, pen_cap * 100.0, false);
        ls.run(inst, &mut routes, pen_cap * 100.0, cfg.use_swap_star, &mut rng);
        let ind = Individual::from_routes(inst, routes, pen_cap);
        if ind.is_feasible {
            best_cost = ind.distance;
            best_routes = ind.routes.clone();
            feas_pop.push(ind);
        }
    }

    select_survivors(&mut feas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
    select_survivors(&mut infeas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
    update_biased_fitness(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
    update_biased_fitness(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);

    // 2. Main HGS evolutionary loop.
    let mut child_tour = Vec::with_capacity(m);
    let mut seen_buf = vec![false; n];
    let mut iterations = 0usize;
    let mut recent_feas = 0usize;
    let mut recent_total = 0usize;

    while start.elapsed() < cfg.time_limit {
        iterations += 1;
        if feas_pop.is_empty() && infeas_pop.is_empty() {
            break;
        }
        let p1 = select_parent(&feas_pop, &infeas_pop, &mut rng);
        let p2 = select_parent(&feas_pop, &infeas_pop, &mut rng);
        crossover_ox(&p1.tour, &p2.tour, &mut rng, &mut child_tour, &mut seen_buf);

        let mut routes = split_giant_tour(inst, &child_tour, pen_cap, true);
        ls.run(inst, &mut routes, pen_cap, cfg.use_swap_star, &mut rng);
        let ind = Individual::from_routes(inst, routes, pen_cap);

        recent_total += 1;
        if ind.is_feasible {
            recent_feas += 1;
            if ind.distance < best_cost {
                best_cost = ind.distance;
                best_routes = ind.routes.clone();
            }
            feas_pop.push(ind);
            if feas_pop.len() >= cfg.mu + cfg.lambda {
                select_survivors(&mut feas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
                update_biased_fitness(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
            } else if iterations.is_multiple_of(5) {
                update_biased_fitness(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
            }
        } else {
            let mut rep_routes = ind.routes.clone();
            infeas_pop.push(ind);
            if infeas_pop.len() >= cfg.mu + cfg.lambda {
                select_survivors(&mut infeas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
                update_biased_fitness(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);
            } else if iterations.is_multiple_of(5) {
                update_biased_fitness(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);
            }

            // Repair 50% of infeasible offspring with 10x capacity penalty.
            if rand_usize(&mut rng, 2) == 0 {
                ls.run(inst, &mut rep_routes, pen_cap * 10.0, cfg.use_swap_star, &mut rng);
                let rep = Individual::from_routes(inst, rep_routes, pen_cap);
                if rep.is_feasible {
                    if rep.distance < best_cost {
                        best_cost = rep.distance;
                        best_routes = rep.routes.clone();
                    }
                    feas_pop.push(rep);
                    if feas_pop.len() >= cfg.mu + cfg.lambda {
                        select_survivors(&mut feas_pop, cfg.mu, cfg.nb_elite, cfg.nb_close);
                        update_biased_fitness(&mut feas_pop, cfg.nb_elite, cfg.nb_close);
                    }
                }
            }
        }

        // Adapt capacity penalty every 100 iterations (Vidal et al. 2012).
        if recent_total >= 100 {
            let frac = (recent_feas as f64) / (recent_total as f64);
            if frac < cfg.target_feasible - 0.05 {
                pen_cap = (pen_cap * 1.2).min(10_000.0);
            } else if frac > cfg.target_feasible + 0.05 {
                pen_cap = (pen_cap * 0.85).max(0.1);
            }
            for ind in &mut infeas_pop {
                ind.penalized_cost = (ind.distance as f64) + pen_cap * (ind.excess as f64);
            }
            update_biased_fitness(&mut infeas_pop, cfg.nb_elite, cfg.nb_close);
            recent_feas = 0;
            recent_total = 0;
        }
    }

    CvrpSolution {
        routes: best_routes,
        cost: best_cost,
        iterations,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}
