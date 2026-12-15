//! Polishing by simple paths and cycles of transfers. Every intermediate
//! server receives exactly one key and releases one. Its final membership
//! can therefore be checked locally, before the rest of the path is known.
use super::{Burst, BurstIndex, Error, Plan, Safety, Search};

struct Chain<'a> {
    search: &'a Search<'a>,
    plan: &'a mut Plan,
    order: Vec<usize>,
    visited: Vec<bool>,
    source: usize,
    anchor: usize,
    left: usize,
}

impl Search<'_> {
    pub(super) fn polish(&self, plan: &mut Plan, rounds: usize) -> Result<(), Error> {
        if plan.moved == 0 || rounds == 0 {
            return Ok(());
        }
        let keys = &self.snapshot.keys;
        let mut order: Vec<_> = (0..keys.len()).filter(|&i| !keys[i].pinned).collect();
        order.sort_unstable_by_key(|&i| (keys[i].weight, i));
        let mut remaining = rounds;
        let mut anchors = order
            .iter()
            .filter(|&&i| keys[i].weight > 0 && plan.owners[i] != keys[i].owner)
            .count();
        let mut chain = Chain {
            search: self,
            plan,
            order,
            visited: vec![false; self.queues.len()],
            source: 0,
            anchor: 0,
            left: 0,
        };
        for pos in (0..chain.order.len()).rev() {
            if remaining == 0 || chain.plan.moved == 0 {
                break;
            }
            let id = chain.order[pos];
            let source = chain.plan.owners[id];
            if source == keys[id].owner || keys[id].weight == 0 {
                continue;
            }
            let share = remaining.div_ceil(anchors.max(1));
            chain.left = share;
            chain.anchor = id;
            chain.source = source;
            chain.extend(id, 0, 0)?;
            remaining -= share - chain.left;
            anchors = anchors.saturating_sub(1);
        }
        let moved = self.snapshot.verify(&chain.plan.owners)?;
        debug_assert!(moved <= chain.plan.moved);
        chain.plan.moved = moved;
        Ok(())
    }
}

impl Chain<'_> {
    // Every server is tested in its final state. Only the source loses
    // its original key without a corresponding receiver check on an open
    // path. Deleting work preserves both nominal and queue feasibility.
    fn fits(&mut self, incoming: usize, s: usize, outgoing: Option<usize>) -> Result<bool, Error> {
        self.left -= 1;
        let data = self.search;
        let keys = &data.snapshot.keys;
        let q = &data.queues[s];
        let n = data.inlet.len();
        let mut load = [0u64; 512];
        let mut potential = [0u64; 512];
        let member = |i: usize| i == incoming || (self.plan.owners[i] == s && Some(i) != outgoing);
        for (i, k) in keys.iter().enumerate().filter(|(i, _)| member(*i)) {
            let b = &data.bursts[i];
            for (t, &w) in k.work.iter().enumerate() {
                load[t] += u64::from(w);
                if load[t] > data.snapshot.capacity[s][t] {
                    return Ok(false);
                }
                potential[t] += u64::from(b.total.min(b.peaks[t]));
            }
        }
        let mut worst = u128::from(q.initial);
        let mut certain = true;
        for t in 0..n {
            let high = u128::from(load[t])
                + u128::from(potential[t].min(data.inlet[t]).min(data.requested));
            let initial = if t == 0 { u128::from(q.initial) } else { 0 };
            // A single slot can realize its entire potential. The sum of
            // such maxima across slots is only a sufficient safety check.
            if high + initial > u128::from(q.limit) + u128::from(q.service[t]) {
                return Ok(false);
            }
            worst = (worst + high).saturating_sub(u128::from(q.service[t]));
            certain &= worst <= u128::from(q.limit);
        }
        if certain {
            return Ok(true);
        }
        let rows: Vec<Burst> = data
            .bursts
            .iter()
            .enumerate()
            .filter(|(i, _)| member(*i))
            .map(|(_, b)| b.clone())
            .collect();
        Ok(
            BurstIndex::new(n, rows)?.safe_through(data.inlet, &load[..n], q, data.requested)?
                == Safety::Through(data.requested),
        )
    }

    fn extend(&mut self, id: usize, credit: u64, depth: usize) -> Result<bool, Error> {
        let m = self.visited.len();
        let k = &self.search.snapshot.keys[id];
        let prev = self.plan.owners[id];
        let available = credit
            + if prev != k.owner {
                u64::from(k.weight)
            } else {
                0
            };
        // Try terminating the path before adding another ejection.
        for eject in [false, true] {
            if eject && depth >= 7 {
                break;
            }
            for offset in 0..if depth == 0 { 1 } else { m } {
                if self.left == 0 {
                    return Ok(false);
                }
                let s = (k.owner + offset) % m;
                if s == prev || self.visited[s] {
                    continue;
                }
                let cost = if s != k.owner { u64::from(k.weight) } else { 0 };
                if cost >= available {
                    continue;
                }
                if !eject {
                    let remove = (s == self.source).then_some(self.anchor);
                    if self.fits(id, s, remove)? {
                        self.plan.owners[id] = s;
                        return Ok(true);
                    }
                } else if s != self.source {
                    for j in 0..self.order.len() {
                        if self.left == 0 {
                            return Ok(false);
                        }
                        let out = self.order[j];
                        if self.plan.owners[out] != s || !self.fits(id, s, Some(out))? {
                            continue;
                        }
                        self.visited[s] = true;
                        let success = self.extend(out, available - cost, depth + 1)?;
                        self.visited[s] = false;
                        if success {
                            self.plan.owners[id] = s;
                            return Ok(true);
                        }
                    }
                }
            }
        }
        Ok(false)
    }
}
