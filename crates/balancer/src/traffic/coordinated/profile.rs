//! Least-squares seeding. A server's target is a heuristic, never a hard
//! constraint. Center the profiles so that the absolute mean of a large key
//! does not swamp the correlation of its forecast with a server's residual.
use super::{Model, Queue, State};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Source {
    Capacity,
    Service,
}

struct Projection {
    // Inner products between key forecasts, shared across all servers when
    // there is one common set of slots. Otherwise one matrix per server.
    gram: Vec<Vec<f64>>,
    // Inner products of each server's current residual with each key.
    residual: Vec<Vec<f64>>,
}

impl State {
    pub(super) fn balance(
        &mut self,
        model: &Model,
        queues: &[Queue],
        source: Source,
        rounds: usize,
    ) {
        let n = self.owner.len();
        let m = queues.len();
        let t = model.keys[0].len();
        let matrices = if source == Source::Capacity { 1 } else { m };
        // Bound the Gram tables by 8 MiB and their construction by the
        // number of scalar products. Skip a costly seed without pruning.
        let cells = n * n * matrices;
        if cells > 1 << 20 || cells * t > 1 << 25 {
            return;
        }
        let mut projection = Projection::new(model, queues, source);
        let mut best = self.owner.clone();
        let mut best_charge = self.charge;
        let mut cost = 0.;
        let mut best_cost = 0.;
        // One full scan tries n*m moves and at most n*(n-1)/2 exchanges.
        let limit = rounds
            .min(3 * n + 10)
            .min((1 << 23) / (n * (m + n.div_ceil(2))));
        let mut last = 0;
        for step in 0..limit {
            if step - last > n / 2 + 10 {
                break;
            }
            let mut choice = None;
            let mut score = f64::INFINITY;
            for (i, &a) in self.owner.iter().enumerate() {
                if self.locked(model.p, i, step) {
                    continue;
                }
                for b in 0..m {
                    if a == b {
                        continue;
                    }
                    let delta = projection.delta(i, a, b);
                    if delta < score {
                        score = delta;
                        choice = Some((i, b, None));
                    }
                }
                let ga = projection.matrix(a);
                for (j, &b) in self.owner[..i].iter().enumerate() {
                    if a == b || self.locked(model.p, j, step) {
                        continue;
                    }
                    // The two relocations interact on both servers.
                    let delta = projection.delta(i, a, b) + projection.delta(j, b, a)
                        - ga[i * n + j]
                        - projection.matrix(b)[i * n + j];
                    if delta < score {
                        score = delta;
                        choice = Some((i, b, Some(j)));
                    }
                }
            }
            let Some((i, b, j)) = choice else { continue };
            let a = self.owner[i];
            let until = step + 2 + step % 5;
            projection.apply(i, a, b);
            self.shift(model.p, i, b, until);
            if let Some(j) = j {
                projection.apply(j, b, a);
                self.shift(model.p, j, a, until);
            }
            cost += score;
            if (cost, self.charge) < (best_cost, best_charge) {
                last = step;
                best_cost = cost;
                best.copy_from_slice(&self.owner);
                best_charge = self.charge;
            }
        }
        self.owner = best;
        self.charge = best_charge;
        self.blocked.fill(0);
    }
}

impl Projection {
    fn new(model: &Model, queues: &[Queue], source: Source) -> Self {
        let p = model.p;
        let n = p.keys.len();
        let t = model.keys[0].len();
        let mut total = vec![0.; t];
        let mut variance = vec![0.; t];
        for row in &model.keys[..n] {
            let mean = row.iter().map(|v| v.work as f64).sum::<f64>() / t as f64;
            for ((sum, var), v) in total.iter_mut().zip(&mut variance).zip(row) {
                *sum += v.work as f64;
                *var += (v.work as f64 - mean).powi(2);
            }
        }
        let mut enabled = vec![true; t];
        let mut x = vec![vec![0.; t]; n];
        let mut row = vec![0.; t];
        let mut gram = Vec::new();
        let mut residual = Vec::with_capacity(queues.len());
        let shares = match source {
            Source::Capacity => p.capacity.iter().fold(vec![0.; t], |mut sums, cap| {
                for (v, &c) in sums.iter_mut().zip(cap) {
                    *v += c as f64;
                }
                sums
            }),
            Source::Service => service_shares(model, queues, &total),
        };
        for (a, q) in queues.iter().enumerate() {
            for (j, r) in row.iter_mut().enumerate() {
                *r = match source {
                    Source::Capacity => -total[j] / shares[j].max(1.) * p.capacity[a][j] as f64,
                    Source::Service => {
                        let room = q.service[j] as f64
                            - model.rows[a][j].inlet.min(model.requested) as f64;
                        // A server can receive much less than the full inlet.
                        // Ignore a target more than one estimated standard
                        // deviation below its proportional load.
                        enabled[j] =
                            room >= total[j] * shares[a] - (variance[j] * shares[a]).sqrt();
                        -room
                    }
                };
            }
            for k in &p.keys {
                if k.owner == a {
                    for (r, &w) in row.iter_mut().zip(&k.work) {
                        *r += f64::from(w);
                    }
                }
            }
            let count = enabled.iter().filter(|&&use_slot| use_slot).count().max(1) as f64;
            let center = |r: &mut [f64]| {
                let mean = r
                    .iter()
                    .zip(&enabled)
                    .filter(|&(_, &active)| active)
                    .map(|(&v, _)| v)
                    .sum::<f64>()
                    / count;
                for (v, &active) in r.iter_mut().zip(&enabled) {
                    // Retain a small weight on mean utilization.
                    *v = if active { *v - 0.95 * mean } else { 0. };
                }
            };
            let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(&x, &y)| x * y).sum::<f64>();
            if a == 0 || source == Source::Service {
                for (key, profile) in p.keys.iter().zip(&mut x) {
                    for (&work, v) in key.work.iter().zip(profile.iter_mut()) {
                        *v = f64::from(work);
                    }
                    center(profile);
                }
                let mut matrix = vec![0.; n * n];
                for (i, u) in x.iter().enumerate() {
                    for (j, v) in x[..=i].iter().enumerate() {
                        let product = dot(u, v);
                        matrix[i * n + j] = product;
                        matrix[j * n + i] = product;
                    }
                }
                gram.push(matrix);
            }
            center(&mut row);
            residual.push(x.iter().map(|u| dot(u, &row)).collect());
        }
        Self { gram, residual }
    }

    fn matrix(&self, a: usize) -> &[f64] {
        &self.gram[if self.gram.len() == 1 { 0 } else { a }]
    }

    // Delta of half the sum of squared residuals. Only the linear term
    // changes after an exchange. Refresh it in O(n) per moved key.
    fn delta(&self, i: usize, a: usize, b: usize) -> f64 {
        let idx = i * (self.residual[a].len() + 1);
        self.residual[b][i] - self.residual[a][i]
            + 0.5 * (self.matrix(a)[idx] + self.matrix(b)[idx])
    }

    fn apply(&mut self, i: usize, a: usize, b: usize) {
        let n = self.residual[a].len();
        for j in 0..n {
            self.residual[a][j] -= self.matrix(a)[i * n + j];
            self.residual[b][j] += self.matrix(b)[i * n + j];
        }
    }
}

// Estimate each server's relative nominal workload from service remaining
// after reserving the full inlet. Give less influence to slots where this
// reservation would leave too little aggregate room for the nominal work.
fn service_shares(model: &Model, queues: &[Queue], total: &[f64]) -> Vec<f64> {
    let mut shares = vec![0.; queues.len()];
    for (j, &work) in total.iter().enumerate() {
        let inlet = model.rows[0][j].inlet.min(model.requested) as f64;
        let available = queues.iter().map(|q| q.service[j] as f64).sum::<f64>();
        let gap = (work + inlet * queues.len() as f64 - available).max(0.);
        let confidence = 1. / (1. + (10. * gap / work.max(1.)).powi(2));
        for (share, q) in shares.iter_mut().zip(queues) {
            *share += confidence * (q.service[j] as f64 - inlet).max(0.);
        }
    }
    let sum = shares.iter().sum::<f64>();
    if sum > 0. {
        for share in &mut shares {
            *share /= sum;
        }
    }
    shares
}
