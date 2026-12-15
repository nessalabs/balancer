//! Candidate generation for bounded robust search. Balance full forecast
//! profiles, then repair queue pressure with relocations and exchanges.
//! Intermediate assignments can violate all but the fixed-key constraints.
//! Only the caller's independent raw verification can accept a proposal.
use super::{Burst, Error, Plan, Queue, Snapshot};
mod profile;
use profile::Source;

pub(super) fn propose(
    p: &Snapshot,
    bursts: &[Burst],
    inlet: &[u64],
    queues: &[Queue],
    requested: u64,
    rounds: usize,
) -> Result<Option<Plan>, Error> {
    let n = p.keys.len();
    let m = queues.len();
    if !(2..=1024).contains(&n) || !(2..=128).contains(&m) || rounds == 0 {
        return Ok(None);
    }
    let Some(model) = Model::new(p, bursts, inlet, queues, requested) else {
        return Ok(None);
    };
    if !model.pooled_fits() {
        return Ok(None);
    }
    for source in [Source::Capacity, Source::Service] {
        let mut state = State {
            owner: p.keys.iter().map(|k| k.owner).collect(),
            blocked: vec![0; n],
            charge: 0,
        };
        state.balance(&model, queues, source, rounds);
        if state.repair(&model, rounds) {
            let moved = p.verify(&state.owner)?;
            return Ok(Some(Plan {
                owners: state.owner,
                moved,
            }));
        }
    }
    Ok(None)
}

struct State {
    owner: Vec<usize>,
    blocked: Vec<usize>,
    charge: u64,
}

impl State {
    fn locked(&self, p: &Snapshot, i: usize, step: usize) -> bool {
        self.blocked[i] > step || p.keys[i].pinned || u64::from(p.keys[i].weight) > p.budget
    }

    fn updated(&self, p: &Snapshot, i: usize, to: usize, mut charge: u64) -> u64 {
        let k = &p.keys[i];
        if k.owner != self.owner[i] {
            charge -= u64::from(k.weight);
        }
        if k.owner != to {
            charge += u64::from(k.weight);
        }
        charge
    }

    fn shift(&mut self, p: &Snapshot, i: usize, to: usize, until: usize) {
        self.charge = self.updated(p, i, to, self.charge);
        self.owner[i] = to;
        self.blocked[i] = until;
    }

    fn repair(&mut self, model: &Model, rounds: usize) -> bool {
        let p = model.p;
        let n = p.keys.len();
        let t = model.keys[0].len();
        let m = model.rows.len();
        let mut load = vec![vec![Cell::default(); t]; m];
        for (i, &a) in self.owner.iter().enumerate() {
            model.add(&mut load[a], i, true);
        }
        let mut penalty: Vec<_> = load
            .iter()
            .enumerate()
            .map(|(a, row)| model.score(a, row, None, None, f64::INFINITY))
            .collect();
        let mut best = f64::INFINITY;
        let mut last = 0;
        let price = model.price();
        // Bound full row scans even for enormous round budgets or horizons.
        let mut remaining = (1 << 25) / t;
        for step in 0..=rounds {
            let mut high = penalty.iter().sum::<f64>();
            if high == 0. && self.charge <= p.budget {
                return true;
            }
            high += price * self.charge.saturating_sub(p.budget) as f64;
            if high < best {
                best = high;
                last = step;
            }
            if step == rounds || step - last > n + 100 {
                break;
            }
            let mut choice = None;
            let mut score = f64::INFINITY;
            let mut charge = u64::MAX;
            let src = (0..m)
                .max_by(|&a, &b| penalty[a].total_cmp(&penalty[b]))
                .unwrap();
            for (i, &a) in self.owner.iter().enumerate() {
                if self.locked(p, i, step) {
                    continue;
                }
                // Fix the worst queue first. If movement is over budget,
                // also consider exchanges that return a moved key home.
                if (a != src || penalty[a] == 0.)
                    && (self.charge <= p.budget || p.keys[i].owner == a)
                {
                    continue;
                }
                let scans = 1 + m + 2 * n;
                if remaining < scans {
                    return false;
                }
                remaining -= scans;
                let leaving = model.score(a, &load[a], Some(i), None, f64::INFINITY) - penalty[a];
                for b in 0..m {
                    if a == b {
                        continue;
                    }
                    let c = self.updated(p, i, b, self.charge);
                    let delta = leaving
                        + model.score(b, &load[b], None, Some(i), score - leaving + penalty[b])
                        - penalty[b]
                        + price * c.saturating_sub(p.budget) as f64;
                    if (delta, c) < (score, charge) {
                        score = delta;
                        charge = c;
                        choice = Some((i, b, None));
                    }
                }
                for (j, &b) in self.owner.iter().enumerate() {
                    if a == b || self.locked(p, j, step) {
                        continue;
                    }
                    let c = self.updated(p, j, a, self.updated(p, i, b, self.charge));
                    let base = price * c.saturating_sub(p.budget) as f64 - penalty[a] - penalty[b];
                    if base > score {
                        continue;
                    }
                    let left = model.score(a, &load[a], Some(i), Some(j), score - base);
                    if base + left > score {
                        continue;
                    }
                    let delta = base
                        + left
                        + model.score(b, &load[b], Some(j), Some(i), score - base - left);
                    if (delta, c) < (score, charge) {
                        score = delta;
                        charge = c;
                        choice = Some((i, b, Some(j)));
                    }
                }
            }
            let Some((i, b, j)) = choice else { continue };
            let a = self.owner[i];
            let until = step.saturating_add(2 + step % 7);
            model.add(&mut load[a], i, false);
            model.add(&mut load[b], i, true);
            self.shift(p, i, b, until);
            if let Some(j) = j {
                model.add(&mut load[b], j, false);
                model.add(&mut load[a], j, true);
                self.shift(p, j, a, until);
            }
            penalty[a] = model.score(a, &load[a], None, None, f64::INFINITY);
            penalty[b] = model.score(b, &load[b], None, None, f64::INFINITY);
        }
        false
    }
}
#[derive(Clone, Copy, Default)]
struct Cell {
    work: i64,
    peak: i64,
}
struct Slot {
    cap: i64,
    inlet: i64,
    service: i64,
}
struct Model<'a> {
    p: &'a Snapshot,
    keys: Vec<Vec<Cell>>,
    rows: Vec<Vec<Slot>>,
    limits: Vec<i64>,
    requested: i64,
}
impl<'a> Model<'a> {
    fn new(
        p: &'a Snapshot,
        bursts: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
    ) -> Option<Self> {
        // Work relative to the backlog limit, folding initial work into
        // the first service. Compute it in i128 before any clipping.
        if queues
            .iter()
            .any(|q| u128::from(q.initial) > u128::from(q.limit) + u128::from(q.service[0]))
        {
            return None;
        }
        // No placement can receive more than bound over the horizon.
        // Clipping larger reserves cannot introduce a violation. With
        // n<=1024, t<=512, bound<2^52 and even t*bound fits in i64.
        let bound = (p.keys.len() * inlet.len() * 2) as i64 * i64::from(u32::MAX);
        let clip = |x: u64| x.min(bound as u64) as i64;
        let mut keys: Vec<Vec<Cell>> = p
            .keys
            .iter()
            .zip(bursts)
            .map(|(k, b)| {
                k.work
                    .iter()
                    .zip(&b.peaks)
                    .map(|(&w, &p)| Cell {
                        work: i64::from(w),
                        peak: i64::from(p.min(b.total)),
                    })
                    .collect()
            })
            .collect();
        keys.push(vec![Cell::default(); inlet.len()]);
        let rows = queues
            .iter()
            .zip(&p.capacity)
            .map(|(q, c)| {
                q.service
                    .iter()
                    .enumerate()
                    .map(|(t, &s)| {
                        let service = if t == 0 {
                            (i128::from(s) + i128::from(q.limit) - i128::from(q.initial))
                                .min(i128::from(bound)) as i64
                        } else {
                            clip(s)
                        };
                        Slot {
                            cap: clip(c[t]),
                            inlet: clip(inlet[t]),
                            service,
                        }
                    })
                    .collect()
            })
            .collect();
        let limits = queues.iter().map(|q| clip(q.limit)).collect();
        Some(Self {
            p,
            keys,
            rows,
            limits,
            requested: clip(requested),
        })
    }
    // Relax the conservative scoring model by pooling servers. Relative
    // backlog starts at zero because the first slot folds in initial work
    // and headroom. Both pooled trajectories lower-bound the sums of their
    // site counterparts. For the burst trajectory, if any site's request
    // cap binds, the sum is at least total nominal backlog plus R. Otherwise
    // use sum(max(x,y)) >= max(sum(x),sum(y)) and subadditivity of inlet
    // clipping. This may ONLY skip this proposal: the true queue model
    // also tracks row budgets and may fit when the pooled score fails.
    fn pooled_fits(&self) -> bool {
        let limit = self.limits.iter().map(|&v| i128::from(v)).sum::<i128>();
        let mut nominal = 0;
        let mut backlog = 0;
        for t in 0..self.rows[0].len() {
            let mut work = 0i128;
            let mut peak = 0i128;
            for key in &self.keys {
                work += i128::from(key[t].work);
                peak += i128::from(key[t].peak);
            }
            let mut capacity = 0i128;
            let mut delta = work;
            for row in &self.rows {
                capacity += i128::from(row[t].cap);
                delta -= i128::from(row[t].service);
            }
            nominal = (nominal + delta).max(-limit);
            let extra = peak.min(i128::from(self.rows[0][t].inlet));
            backlog = (backlog + delta + extra)
                .max(-limit)
                .min(nominal + i128::from(self.requested));
            if work > capacity || backlog > 0 {
                return false;
            }
        }
        true
    }

    fn price(&self) -> f64 {
        let w = self
            .p
            .keys
            .iter()
            .flat_map(|k| &k.work)
            .map(|&x| x as f64)
            .sum::<f64>();
        let c = self
            .p
            .keys
            .iter()
            .map(|k| k.weight as f64)
            .sum::<f64>()
            .max(1.);
        w / c
    }
    fn add(&self, load: &mut [Cell], i: usize, inc: bool) {
        let factor = if inc { 1 } else { -1 };
        for (v, k) in load.iter_mut().zip(&self.keys[i]) {
            v.work += factor * k.work;
            v.peak += factor * k.peak;
        }
    }
    // Upper-bound each queue by allowing every single-slot burst at
    // once. Also, over any interval the total burst is at most requested.
    // Thus nominal backlog plus requested is another upper bound. Taking
    // the minimum preserves the induction. Positive penalties can be
    // false alarms and can never justify pruning the outer search.
    #[inline]
    fn score(
        &self,
        a: usize,
        load: &[Cell],
        sub: Option<usize>,
        add: Option<usize>,
        bound: f64,
    ) -> f64 {
        let zero = self.keys.len() - 1;
        let mut nominal = 0;
        let mut backlog = 0;
        let mut pen = 0i64;
        let limit = self.limits[a];
        let sub = &self.keys[sub.unwrap_or(zero)];
        let add = &self.keys[add.unwrap_or(zero)];
        let bound = bound as i64;
        for (((v, x), y), s) in load.iter().zip(sub).zip(add).zip(&self.rows[a]) {
            let w = v.work - x.work + y.work;
            let extra = (v.peak - x.peak + y.peak).min(s.inlet);
            let delta = w - s.service;
            nominal = (nominal + delta).max(-limit);
            backlog = (backlog + delta + extra)
                .max(-limit)
                .min(nominal + self.requested);
            pen += backlog.max(0) + (w - s.cap).max(0);
            if pen > bound {
                break;
            }
        }
        pen as f64
    }
}

#[cfg(test)]
mod tests;
