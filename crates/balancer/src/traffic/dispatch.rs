//! Direct departures to initially safe sites. A new arrival cannot make
//! another arrival easier, so screen every key in isolation. Restricting
//! intake is heuristic. The lower bound also accounts for excluded keys.
use super::{Burst, BurstIndex, Error, Plan, Queue, Safety, Snapshot};
use std::cmp::Reverse;
use std::collections::BinaryHeap;

mod exact;
mod exchange;
struct Packing<'a> {
    p: &'a Snapshot,
    b: &'a [Burst],
    g: &'a [u64],
    q: &'a [Queue],
    r: u64,
    owners: Vec<usize>,
    room: Vec<u32>,
    fuel: usize,
    base: Vec<u64>,
    extra: Vec<u64>,
}

impl Packing<'_> {
    fn fits(&mut self, s: usize, ids: &[usize]) -> Result<bool, Error> {
        if self.fuel == 0 {
            return Ok(false);
        }
        self.fuel -= 1;
        self.base.fill(0);
        self.extra.fill(0);
        for &i in ids {
            for (x, w) in self.base.iter_mut().zip(&self.p.keys[i].work) {
                *x += u64::from(*w);
            }
        }
        if self
            .base
            .iter()
            .zip(&self.p.capacity[s])
            .any(|(x, y)| x > y)
        {
            return Ok(false);
        }
        for &i in ids {
            let b = &self.b[i];
            for (x, y) in self.extra.iter_mut().zip(&b.peaks) {
                *x += u64::from((*y).min(b.total));
            }
        }
        let q = &self.q[s];
        let mut h = u128::from(q.initial);
        let mut low = h;
        let limit = u128::from(q.limit);
        let mut possible = true;
        for (t, &x) in self.base.iter().enumerate() {
            let v = u128::from(x);
            let peak = u128::from(self.r.min(self.g[t]).min(self.extra[t]));
            let service = u128::from(q.service[t]);
            if low + v + peak > service + limit {
                return Ok(false);
            }
            low = (low + v).saturating_sub(service);
            h = (h + v + peak)
                .saturating_sub(service)
                .min(low + u128::from(self.r));
            possible &= h <= limit;
        }
        if possible {
            return Ok(true);
        }
        self.fuel = self.fuel.saturating_sub(8);
        let rows = ids.iter().map(|&i| self.b[i].clone()).collect();
        Ok(
            BurstIndex::new(self.g.len(), rows)?.safe_through(self.g, &self.base, q, self.r)?
                == Safety::Through(self.r),
        )
    }

    // Booking all departures at once decouples the reduced donor sets
    // from the receiver subproblem. Backtrack over compatible receivers.
    fn pack(&mut self, left: &[usize], sites: &mut [Vec<usize>]) -> Result<bool, Error> {
        let Some((&i, rest)) = left.split_first() else {
            return Ok(true);
        };
        let mut bits = self.room[i];
        while bits != 0 && self.fuel > 0 {
            let s = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            sites[s].push(i);
            if self.fits(s, &sites[s])? && self.pack(rest, sites)? {
                self.owners[i] = s;
                sites[s].pop();
                return Ok(true);
            }
            sites[s].pop();
        }
        Ok(false)
    }
}

pub(super) fn propose(
    p: &Snapshot,
    b: &[Burst],
    g: &[u64],
    q: &[Queue],
    r: u64,
    rounds: usize,
) -> Result<(Option<Plan>, u64), Error> {
    let m = q.len();
    let n = p.keys.len();
    if !(2..=256).contains(&n) || !(2..=32).contains(&m) || g.len() > 128 || rounds == 0 {
        return Ok((None, 0));
    }
    let mut z = Packing {
        p,
        b,
        g,
        q,
        r,
        owners: p.keys.iter().map(|k| k.owner).collect(),
        room: vec![0; n],
        fuel: rounds.saturating_mul(16).min((1 << 20) / g.len()),
        base: vec![0; g.len()],
        extra: vec![0; g.len()],
    };
    let mut sites: Vec<Vec<usize>> = vec![vec![]; m];
    for (i, k) in p.keys.iter().enumerate() {
        sites[k.owner].push(i);
    }
    let fuel = z.fuel;
    z.fuel = rounds.saturating_mul(12).min((1 << 18) / g.len());
    let (candidate, lower) = exact::solve(&mut z, &sites, rounds)?;
    if candidate.is_some() {
        return Ok((candidate, lower));
    }
    z.fuel = fuel;
    let mut donors = Vec::new();
    let mut receivers = Vec::new();
    for (s, ids) in sites.iter().enumerate() {
        if z.fits(s, ids)? {
            receivers.push(s);
        } else {
            donors.push(s);
        }
    }
    if donors.is_empty() {
        return Ok((
            Some(Plan {
                owners: z.owners,
                moved: 0,
            }),
            0,
        ));
    }
    if receivers.is_empty() || donors.len() > 8 || z.fuel == 0 {
        return Ok((None, 0));
    }
    // For each unsafe site, any safe placement must remove a subset
    // of its original keys whose deletion alone leaves that site safe.
    // Any outside arrival only consumes additional capacity.
    let mut menus = Vec::new();
    let mut lower = 0;
    for s in donors {
        let mut eligible: Vec<usize> = sites[s]
            .iter()
            .copied()
            .filter(|&i| !p.keys[i].pinned && u64::from(p.keys[i].weight) <= p.budget)
            .collect();
        if eligible.len() > 63 || eligible.is_empty() {
            return Ok((None, 0));
        }
        eligible.sort_by_key(|&i| p.keys[i].weight);
        for &i in &eligible {
            for &d in &receivers {
                sites[d].push(i);
                if z.fits(d, &sites[d])? {
                    z.room[i] |= 1 << d;
                }
                sites[d].pop();
            }
        }
        let mut menu = Vec::new();
        // A solution using an omitted key must pay at least its weight.
        // Otherwise the first locally feasible subset in cost order is
        // a lower bound. Each departure is paid at exactly one origin.
        let mut bound = eligible
            .iter()
            .filter(|&&i| z.room[i] == 0)
            .map(|&i| u64::from(p.keys[i].weight))
            .min()
            .unwrap_or(u64::MAX);
        eligible.retain(|&i| z.room[i] != 0);
        if eligible.is_empty() {
            return Ok((None, 0));
        }
        let mut mask = vec![0; n];
        for (j, &i) in eligible.iter().enumerate() {
            mask[i] = 1 << j;
        }
        let mut heap = BinaryHeap::new();
        let weight = |j: usize| u64::from(p.keys[eligible[j]].weight);
        heap.push(Reverse((weight(0), 1u64)));
        let mut keep = Vec::new();
        let mut tries = 0;
        while let Some(Reverse((cost, bits))) = heap.pop() {
            if cost > p.budget || z.fuel == 0 || tries >= rounds.min(2048) {
                break;
            }
            tries += 1;
            if !menu.iter().any(|&(_, a)| bits & a == a) {
                keep.clear();
                keep.extend(sites[s].iter().copied().filter(|&i| bits & mask[i] == 0));
                if z.fits(s, &keep)? {
                    bound = bound.min(cost);
                    menu.push((cost, bits));
                    if menu.len() >= 24 {
                        break;
                    }
                }
            }
            // Sorted nonnegative weights: append the next item or
            // replace the largest index by it. Every nonempty subset
            // has one parent, and neither edge reduces cost.
            let j = bits.ilog2() as usize;
            if j + 1 < eligible.len() {
                let next = 1u64 << (j + 1);
                heap.push(Reverse((cost + weight(j + 1), bits + next)));
                heap.push(Reverse((
                    cost + weight(j + 1) - weight(j),
                    bits + next - (1 << j),
                )));
            }
        }
        if menu.is_empty() || z.fuel == 0 {
            return Ok((None, 0));
        }
        lower += bound;
        menus.push((eligible, menu));
    }
    let mut heap = BinaryHeap::new();
    let sum = menus.iter().map(|(_, v)| v[0].0).sum::<u64>();
    heap.push(Reverse((sum, [0usize; 8])));
    let mut pending = Vec::with_capacity(n);
    for _ in 0..rounds.min(256) {
        let Some(Reverse((cost, choice))) = heap.pop() else {
            break;
        };
        if cost > p.budget || z.fuel == 0 {
            break;
        }
        pending.clear();
        for (j, (ids, menu)) in menus.iter().enumerate() {
            let bits = menu[choice[j]].1;
            pending.extend(
                ids.iter()
                    .enumerate()
                    .filter_map(|(h, &i)| (bits & (1 << h) != 0).then_some(i)),
            );
        }
        pending.sort_unstable_by_key(|&i| {
            (
                z.room[i].count_ones(),
                Reverse(p.keys[i].work.iter().copied().max()),
            )
        });
        if pending.len() <= 48 && z.pack(&pending, &mut sites)? {
            let moved = p.verify(&z.owners)?;
            return Ok((
                Some(Plan {
                    owners: z.owners,
                    moved,
                }),
                lower,
            ));
        }
        for (j, (_, menu)) in menus.iter().enumerate() {
            let x = choice[j];
            if x + 1 < menu.len() {
                let mut next = choice;
                next[j] += 1;
                heap.push(Reverse((cost + menu[x + 1].0 - menu[x].0, next)));
            }
            if x > 0 {
                break;
            }
        }
    }
    Ok((None, lower))
}

#[cfg(test)]
mod tests;
