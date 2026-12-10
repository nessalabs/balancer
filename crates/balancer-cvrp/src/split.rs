use crate::instance::CvrpInstance;

/// Reusable zero-allocation workspace for exact Bellman Split (Prins 2004 / Vidal 2016).
pub struct SplitWorkspace {
    pot: Vec<f64>,
    pred: Vec<usize>,
}

impl SplitWorkspace {
    pub fn new(num_customers: usize) -> Self {
        Self {
            pot: vec![0.0; num_customers + 1],
            pred: vec![0; num_customers + 1],
        }
    }

    /// Splits a giant tour permutation (`tour` of length `num_customers`, values in `1..num_nodes`)
    /// into capacity-penalized routes, writing into `out_routes` without reallocating workspace.
    pub fn split_into(
        &mut self,
        inst: &CvrpInstance,
        tour: &[usize],
        pen_cap: f64,
        allow_overload: bool,
        out_routes: &mut Vec<Vec<usize>>,
    ) {
        out_routes.clear();
        let n = tour.len();
        if n == 0 {
            return;
        }
        let cap = inst.capacity;
        let max_load = if allow_overload { cap * 2 } else { cap };

        if self.pot.len() < n + 1 {
            self.pot.resize(n + 1, f64::INFINITY);
            self.pred.resize(n + 1, 0);
        }
        self.pot[..=n].fill(f64::INFINITY);
        self.pred[..=n].fill(0);
        self.pot[0] = 0.0;

        for i in 0..n {
            let base = self.pot[i];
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
                if cand < self.pot[j + 1] {
                    self.pot[j + 1] = cand;
                    self.pred[j + 1] = i;
                }
            }
        }

        let mut cur = n;
        while cur > 0 {
            let start = self.pred[cur];
            out_routes.push(tour[start..cur].to_vec());
            cur = start;
        }
        out_routes.reverse();
    }
}

/// Convenience wrapper for one-off calls.
pub fn split_giant_tour(
    inst: &CvrpInstance,
    tour: &[usize],
    pen_cap: f64,
    allow_overload: bool,
) -> Vec<Vec<usize>> {
    let mut ws = SplitWorkspace::new(tour.len());
    let mut routes = Vec::new();
    ws.split_into(inst, tour, pen_cap, allow_overload, &mut routes);
    routes
}
