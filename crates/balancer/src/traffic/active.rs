//! Price simultaneous moves against queue intervals discovered by separation.
//! Each stored cut of the key-to-slot network gives an affine upper bound
//! on burst work on that interval, valid for any resident set. The least
//! of the stored cut values and the global cap is exact when a minimizing
//! cut is present, before clamping remote score magnitudes. Missing cuts
//! can overstate a penalty. Missing intervals
//! can understate it. Only verified placements leave the outer search.
use super::{Burst, BurstIndex, Error, Plan, Queue, Safety, Snapshot, index::Flow};

struct Data<'a> {
    p: &'a Snapshot,
    b: &'a [Burst],
    g: &'a [u64],
    q: &'a [Queue],
    r: u64,
}
struct Face {
    load: i64,
    cost: Vec<i64>,
}
impl Face {
    fn at(&self, remove: usize, add: usize) -> i64 {
        self.load + self.cost[add] - self.cost[remove]
    }
    fn shift(&mut self, remove: usize, add: usize) {
        self.load = self.at(remove, add);
    }
}
struct Rule {
    left: usize,
    right: usize,
    planes: Vec<Face>,
}
impl Rule {
    fn at(&self, remove: usize, add: usize) -> i64 {
        self.planes
            .iter()
            .map(|f| f.at(remove, add))
            .min()
            .unwrap()
            .max(0)
    }
    // For sink-side slots D the cut pays inlet outside D and each
    // resident key contributes min(total, peaks on D). Include nominal
    // work in every plane, so a swap changes just two coefficients.
    fn learn(&mut self, d: &Data, s: usize, owner: &[usize], rows: &[Burst]) {
        let l = self.left;
        let r = self.right;
        let mut f = Flow::new(rows, d.g.len(), l);
        f.extend(rows, d.g, r);
        let q = &d.q[s];
        let rhs = q.service[l..=r]
            .iter()
            .map(|&a| i128::from(a))
            .sum::<i128>()
            + i128::from(q.limit)
            - if l == 0 { i128::from(q.initial) } else { 0 };
        // At most 384 keys with <=128 u32 cells each. The absolute
        // contribution of all keys stays below 2^49. Clamp remote
        // constants outside that range in i128 before scoring in i64.
        let add_plane = |side: &[usize], constant: i128| {
            let mut load = constant - rhs;
            let mut cost = Vec::with_capacity(owner.len() + 1);
            for (i, k) in d.p.keys.iter().enumerate() {
                let x = k.work[l..=r].iter().map(|&x| i64::from(x)).sum::<i64>()
                    + side
                        .iter()
                        .map(|&t| i64::from(d.b[i].peaks[t]))
                        .sum::<i64>()
                        .min(i64::from(d.b[i].total));
                if owner[i] == s {
                    load += i128::from(x);
                }
                cost.push(x);
            }
            cost.push(0);
            Face {
                load: load.clamp(-(1i128 << 58), 1i128 << 58) as i64,
                cost,
            }
        };
        if self.planes.is_empty() {
            self.planes.push(add_plane(&[], i128::from(d.r)));
        }
        let side: Vec<_> = (l..=r)
            .filter(|&t| f.rank_side(rows.len(), t, d.g))
            .collect();
        let constant = (l..=r)
            .filter(|&t| !f.rank_side(rows.len(), t, d.g))
            .map(|t| i128::from(d.g[t]))
            .sum();
        let new = add_plane(&side, constant);
        if new.load < self.planes.iter().map(|x| x.load).min().unwrap() {
            if self.planes.len() >= 4 {
                self.planes.swap_remove(1);
            }
            self.planes.push(new);
        }
    }
}
struct Site {
    excess: Vec<i64>,
    rules: Vec<Rule>,
    mask: [u64; 6],
    safe: Vec<[u64; 6]>,
    penalty: i64,
}
impl Site {
    #[inline]
    fn at(&self, keys: &[Vec<i64>], remove: usize, add: usize) -> i64 {
        let mut value = 0;
        for ((x, y), z) in self.excess.iter().zip(&keys[remove]).zip(&keys[add]) {
            value += (x - y + z).max(0);
        }
        for row in &self.rules {
            value += row.at(remove, add)
        }
        value
    }
    fn shift(&mut self, keys: &[Vec<i64>], remove: usize, add: usize) {
        for i in [remove, add] {
            if i + 1 < keys.len() {
                self.mask[i / 64] ^= 1 << (i % 64);
            }
        }
        for ((x, y), z) in self.excess.iter_mut().zip(&keys[remove]).zip(&keys[add]) {
            *x += z - y;
        }
        for row in &mut self.rules {
            for f in &mut row.planes {
                f.shift(remove, add);
            }
        }
    }
    fn refresh(&mut self, d: &Data, s: usize, owner: &[usize]) -> Result<(), Error> {
        let n = owner.len();
        self.penalty = self.excess.iter().map(|x| (*x).max(0)).sum();
        if self.penalty > 0 {
            self.penalty += self.rules.iter().map(|a| a.at(n, n)).sum::<i64>();
            return Ok(());
        }
        // Full membership bits are a collision-free cache key for a site
        // while its forecasts and queue envelope remain unchanged.
        let trusted = self.safe.contains(&self.mask);
        if trusted {
            return Ok(());
        }
        let mut rows = Vec::new();
        for rule in &mut self.rules {
            let mut value = rule.at(n, n);
            if value > 0 {
                if rows.is_empty() {
                    rows.extend(
                        owner
                            .iter()
                            .enumerate()
                            .filter(|&(_, &a)| s == a)
                            .map(|(i, _)| d.b[i].clone()),
                    );
                }
                rule.learn(d, s, owner, &rows);
                value = rule.at(n, n);
            }
            self.penalty += value;
        }
        if self.penalty > 0 {
            return Ok(());
        }
        let mut base = vec![0u64; d.g.len()];
        rows.clear();
        for (i, &a) in owner.iter().enumerate() {
            if a == s {
                for (v, &x) in base.iter_mut().zip(&d.p.keys[i].work) {
                    *v += u64::from(x);
                }
                rows.push(d.b[i].clone());
            }
        }
        let index = BurstIndex::new(d.g.len(), rows.clone())?;
        let (safety, interval) = index.limiting(d.g, &base, &d.q[s], d.r)?;
        if safety != Safety::Through(d.r) {
            let (left, right) = interval.unwrap();
            let mut row = Rule {
                left,
                right,
                planes: Vec::new(),
            };
            row.learn(d, s, owner, &rows);
            self.penalty = row.at(n, n);
            if self.rules.len() == 10 {
                self.rules.remove(0);
            }
            self.rules.push(row);
        } else {
            if self.safe.len() >= 64 {
                self.safe.swap_remove(0);
            }
            self.safe.push(self.mask);
        }
        Ok(())
    }
}
pub(super) fn propose(
    p: &Snapshot,
    b: &[Burst],
    g: &[u64],
    q: &[Queue],
    r: u64,
    rounds: usize,
) -> Result<Option<Plan>, Error> {
    let d = Data { p, b, g, q, r };
    let n = p.keys.len();
    let m = q.len();
    if !(2..=384).contains(&n) || !(2..=32).contains(&m) || g.len() > 128 || rounds == 0 {
        return Ok(None);
    }
    let mut keys: Vec<Vec<_>> = p
        .keys
        .iter()
        .map(|k| k.work.iter().map(|&x| i64::from(x)).collect())
        .collect();
    keys.push(vec![0; g.len()]);
    let mut owner: Vec<_> = p.keys.iter().map(|k| k.owner).collect();
    let mut locked = vec![0; n];
    let mut sites: Vec<_> = p
        .capacity
        .iter()
        .map(|v| Site {
            excess: v.iter().map(|&x| -(x.min(1 << 58) as i64)).collect(),
            rules: Vec::new(),
            mask: [0; 6],
            safe: Vec::new(),
            penalty: 0,
        })
        .collect();
    for (i, &a) in owner.iter().enumerate() {
        sites[a].shift(&keys, n, i);
    }
    for (a, site) in sites.iter_mut().enumerate() {
        site.refresh(&d, a, &owner)?;
    }
    let mean = keys.iter().flatten().sum::<i64>() as f64 / (g.len() as f64);
    let mass = p.keys.iter().map(|k| f64::from(k.weight)).sum::<f64>();
    let mut price = mean.max(1.) / mass.max(1.);
    let mut charge = 0i64;
    let mut budget = p.budget.min(1 << 58) as i64;
    let mut best = None;
    let mut since = 0;
    // Count worst-case slot visits for the trial scores in a sweep.
    // Exact separation and the last sweep can add work above this.
    let mut fuel = 1usize << 25;
    // Even all-pinned or wholly blocked states must have a finite work cap.
    let rounds = rounds.min(8192);
    let mut restart = 0;
    for step in 0..=rounds {
        if since >= 2 * n + 10 {
            restart += 1;
            for (i, x) in owner.iter_mut().enumerate() {
                sites[*x].shift(&keys, i, n);
                *x = p.keys[i].owner;
                sites[*x].shift(&keys, n, i);
            }
            for (a, site) in sites.iter_mut().enumerate() {
                site.refresh(&d, a, &owner)?;
            }
            charge = 0;
            locked.fill(0);
            since = 0;
            price = mean.max(1.) / mass.max(1.) * [1., 4., 0.25, 16., 0.0625][restart % 5];
        }
        let a = sites
            .iter()
            .enumerate()
            .max_by_key(|(_, s)| s.penalty)
            .unwrap()
            .0;
        if sites[a].penalty == 0 && charge <= budget {
            let moved = p.verify(&owner)?;
            best = Some(Plan {
                owners: owner.clone(),
                moved,
            });
            if moved == 0 {
                break;
            }
            budget = charge - 1;
            since = 0;
        }
        since += 1;
        if fuel == 0 || step == rounds || (best.is_some() && since >= n) {
            break;
        }
        let mut choice = None;
        let mut score = f64::INFINITY;
        let mut best_cost = i64::MAX;
        let allowed = |i: usize| {
            locked[i] <= step && !p.keys[i].pinned && u64::from(p.keys[i].weight) <= p.budget
        };
        let change = |i: usize, b: usize| {
            let k = &p.keys[i];
            i64::from(k.weight) * (i64::from(b != k.owner) - i64::from(owner[i] != k.owner))
        };
        let pressure = sites[a].penalty > 0;
        for (i, &src) in owner.iter().enumerate() {
            if !allowed(i)
                || ((!pressure || a != src) && (charge <= budget || src == p.keys[i].owner))
            {
                continue;
            }
            fuel = fuel.saturating_sub((2 * n + m) * g.len());
            let mut consider = |j: usize, to: usize, c: i64, delta: i64| {
                let gain = delta as f64 + (c - budget).max(0) as f64 * price;
                if (gain, c) < (score, best_cost) {
                    best_cost = c;
                    score = gain;
                    choice = Some((i, j, src, to));
                }
            };
            let relief = sites[src].at(&keys, i, n) - sites[src].penalty;
            for (to, s) in sites.iter().enumerate() {
                if to != src {
                    consider(
                        n,
                        to,
                        charge + change(i, to),
                        relief + s.at(&keys, n, i) - s.penalty,
                    )
                }
            }
            for (j, &to) in owner.iter().enumerate() {
                if to != src && allowed(j) {
                    let cost = charge + change(i, to) + change(j, src);
                    let delta = sites[src].at(&keys, i, j) - sites[src].penalty
                        + sites[to].at(&keys, j, i)
                        - sites[to].penalty;
                    consider(j, to, cost, delta)
                }
            }
        }
        let Some((i, j, src, to)) = choice else {
            if locked.iter().all(|&x| x <= step) {
                break;
            }
            continue;
        };
        charge = best_cost;
        owner[i] = to;
        locked[i] = step + 2 + step % 7;
        if j != n {
            owner[j] = src;
            locked[j] = step + 2 + step % 7;
        }
        sites[src].shift(&keys, i, j);
        sites[to].shift(&keys, j, i);
        sites[src].refresh(&d, src, &owner)?;
        sites[to].refresh(&d, to, &owner)?;
    }
    Ok(best)
}
