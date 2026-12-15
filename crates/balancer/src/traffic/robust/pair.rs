//! Bounded repacking on a pair of servers. The others keep exactly their
//! current memberships. Each branch fixes a key once. Any partial violation
//! of a nominal or one-slot limit survives adding the remaining keys.
use super::{BurstIndex, Error, Plan, Safety, Search};
struct Pair<'a> {
    problem: &'a Search<'a>,
    servers: [usize; 2],
    ids: Vec<usize>,
    side: Vec<usize>,
    winner: Vec<usize>,
    load: [Vec<u64>; 2],
    peaks: [Vec<u64>; 2],
    best: u64,
    left: usize,
}
impl Search<'_> {
    pub(super) fn repack(&self, plan: &mut Plan, rounds: usize) -> Result<(), Error> {
        let p = self.snapshot;
        if plan.moved == 0 || p.keys.len() > 1024 || self.queues.len() > 128 {
            return Ok(());
        }
        let mut pairs = vec![0u64; self.queues.len() * self.queues.len()];
        for (k, &s) in p.keys.iter().zip(&plan.owners) {
            if k.owner != s {
                pairs[s.min(k.owner) * self.queues.len() + s.max(k.owner)] += u64::from(k.weight);
            }
        }
        let mut order: Vec<_> = pairs
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0)
            .map(|(i, &price)| (price, i))
            .collect();
        order.sort_unstable_by(|a, b| b.cmp(a));
        // Cap total slot visits in the branching part. Front-load pairs
        // that can account for a large part of the movement charge.
        let n = self.inlet.len();
        let mut remaining = rounds.saturating_mul(256) / n;
        let mut mass = plan.moved;
        for (price, i) in order {
            if remaining == 0 {
                break;
            }
            let quota = (remaining as u128 * u128::from(price)).div_ceil(u128::from(mass)) as usize;
            mass -= price;
            let servers = [i / self.queues.len(), i % self.queues.len()];
            let mut ids: Vec<_> = plan
                .owners
                .iter()
                .enumerate()
                .filter_map(|(id, &s)| servers.contains(&s).then_some(id))
                .collect();
            if ids.len() > 64 || ids.len() > quota {
                continue;
            }
            ids.sort_unstable_by_key(|&j| {
                let k = &p.keys[j];
                std::cmp::Reverse((
                    k.pinned,
                    servers.contains(&k.owner),
                    k.weight,
                    k.work.iter().copied().max(),
                ))
            });
            let side: Vec<_> = ids
                .iter()
                .map(|&id| usize::from(plan.owners[id] == servers[1]))
                .collect();
            let best = ids
                .iter()
                .map(|&id| {
                    let k = &p.keys[id];
                    if k.owner != plan.owners[id] {
                        u64::from(k.weight)
                    } else {
                        0
                    }
                })
                .sum();
            if best == 0 {
                continue;
            }
            let mut sub = Pair {
                problem: self,
                servers,
                ids,
                winner: side.clone(),
                side,
                load: [vec![0; n], vec![0; n]],
                peaks: [vec![0; n], vec![0; n]],
                best,
                left: quota,
            };
            sub.visit(0, 0)?;
            remaining -= quota - sub.left;
            if sub.best < best {
                for (&id, &s) in sub.ids.iter().zip(&sub.winner) {
                    plan.owners[id] = servers[s];
                }
                plan.moved -= best - sub.best;
            }
        }
        Ok(())
    }
}

impl Pair<'_> {
    fn visit(&mut self, at: usize, cost: u64) -> Result<(), Error> {
        if self.left == 0 || cost >= self.best {
            return Ok(());
        }
        self.left -= 1;
        let Some(&id) = self.ids.get(at) else {
            if self.safe(0)? && self.safe(1)? {
                self.best = cost;
                self.winner.copy_from_slice(&self.side);
            }
            return Ok(());
        };
        let k = &self.problem.snapshot.keys[id];
        let b = &self.problem.bursts[id];
        let initial = self.side[at];
        let preferred = self
            .servers
            .iter()
            .position(|&s| s == k.owner)
            .unwrap_or(initial);
        for j in [preferred, 1 - preferred] {
            let s = self.servers[j];
            let moved = k.owner != s;
            let price = cost + if moved { u64::from(k.weight) } else { 0 };
            if (moved && k.pinned) || price >= self.best || self.left == 0 {
                continue;
            }
            let q = &self.problem.queues[s];
            let mut filled = 0;
            for (t, &w) in k.work.iter().enumerate() {
                let base = self.load[j][t] + u64::from(w);
                let peak = self.peaks[j][t] + u64::from(b.total.min(b.peaks[t]));
                let initial = if t == 0 { q.initial } else { 0 };
                if base > self.problem.snapshot.capacity[s][t]
                    || u128::from(initial)
                        + u128::from(base)
                        + u128::from(peak.min(self.problem.inlet[t]).min(self.problem.requested))
                        > u128::from(q.service[t]) + u128::from(q.limit)
                {
                    break;
                }
                self.load[j][t] = base;
                self.peaks[j][t] = peak;
                filled += 1;
            }
            if filled == k.work.len() {
                self.side[at] = j;
                self.visit(at + 1, price)?;
            }
            for t in 0..filled {
                self.load[j][t] -= u64::from(k.work[t]);
                self.peaks[j][t] -= u64::from(b.total.min(b.peaks[t]));
            }
        }
        self.side[at] = initial;
        Ok(())
    }
    fn safe(&self, j: usize) -> Result<bool, Error> {
        let p = self.problem;
        let q = &p.queues[self.servers[j]];
        let mut high = u128::from(q.initial);
        for (t, &v) in self.load[j].iter().enumerate() {
            high = (high
                + u128::from(v)
                + u128::from(self.peaks[j][t].min(p.inlet[t]).min(p.requested)))
            .saturating_sub(u128::from(q.service[t]));
            if high > u128::from(q.limit) {
                let keys = self
                    .ids
                    .iter()
                    .zip(&self.side)
                    .filter(|&(_, &s)| s == j)
                    .map(|(&i, _)| p.bursts[i].clone())
                    .collect();
                return Ok(BurstIndex::new(p.inlet.len(), keys)?.safe_through(
                    p.inlet,
                    &self.load[j],
                    q,
                    p.requested,
                )? == Safety::Through(p.requested));
            }
        }
        Ok(true)
    }
}
