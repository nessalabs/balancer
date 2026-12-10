use crate::instance::CvrpInstance;

/// Splits a giant tour permutation (`tour` of length `num_customers`, values in `1..num_nodes`)
/// into capacity-penalized routes via exact Bellman shortest path (Prins 2004 / Vidal 2016),
/// allowing temporary overload up to `2 * Q` when `pen_cap` is finite so local search can
/// repair and explore infeasible basins.
pub fn split_giant_tour(
    inst: &CvrpInstance,
    tour: &[usize],
    pen_cap: f64,
    allow_overload: bool,
) -> Vec<Vec<usize>> {
    let n = tour.len();
    if n == 0 {
        return Vec::new();
    }
    let cap = inst.capacity;
    let max_load = if allow_overload { cap * 2 } else { cap };

    let mut pot = vec![f64::INFINITY; n + 1];
    let mut pred = vec![0usize; n + 1];
    pot[0] = 0.0;

    for i in 0..n {
        let base = pot[i];
        if !base.is_finite() {
            continue;
        }
        let mut load = 0i32;
        let mut dist_acc = 0i32;
        let mut prev_node = 0usize;
        for j in i..n {
            let u = tour[j];
            load += inst.demands[u];
            if j > i && load > max_load {
                break;
            }
            if j == i {
                dist_acc = inst.d(0, u);
            } else {
                dist_acc += inst.d(prev_node, u);
            }
            prev_node = u;
            let route_dist = (dist_acc + inst.d(u, 0)) as f64;
            let excess = (load - cap).max(0) as f64;
            let cand = base + route_dist + pen_cap * excess;
            if cand < pot[j + 1] {
                pot[j + 1] = cand;
                pred[j + 1] = i;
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
