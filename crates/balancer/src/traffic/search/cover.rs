//! Dropping the constraints on destinations separates the movement problem
//! into one multidimensional knapsack per source. Solve the smaller ones to
//! seed a low-cost assignment and obtain a lower bound when all complete.
use super::{Snapshot, State};

struct Cover<'a> {
    p: &'a Snapshot,
    ids: Vec<usize>,
    space: Vec<u64>,
    best: u64,
    moved: u128,
    left: usize,
}

impl Cover<'_> {
    fn visit(&mut self, at: usize, charge: u64, moved: u128) {
        if charge >= self.best || self.left == 0 {
            return;
        }
        self.left -= 1;
        let Some(&i) = self.ids.get(at) else {
            self.best = charge;
            self.moved = moved;
            return;
        };
        let key = &self.p.keys[i];
        if self
            .space
            .iter()
            .zip(&key.work)
            .all(|(&c, &v)| c >= u64::from(v))
        {
            for (c, &v) in self.space.iter_mut().zip(&key.work) {
                *c -= u64::from(v);
            }
            self.visit(at + 1, charge, moved);
            for (c, &v) in self.space.iter_mut().zip(&key.work) {
                *c += u64::from(v);
            }
        }
        self.visit(at + 1, charge + u64::from(key.weight), moved | (1 << at));
    }
}

impl State<'_> {
    pub(super) fn seed(&mut self, rounds: usize) -> u64 {
        let mut pool = Vec::new();
        let mut lower = 0;
        let mut task = Cover {
            p: self.p,
            ids: Vec::new(),
            space: Vec::new(),
            left: rounds.saturating_mul(512),
            best: u64::MAX,
            moved: 0,
        };
        for (s, cap) in self.p.capacity.iter().enumerate() {
            if self.excess[s] == 0 || task.left == 0 {
                continue;
            }
            task.ids.clear();
            task.space.clone_from(cap);
            for (id, key) in self.p.keys.iter().enumerate().filter(|(_, k)| k.owner == s) {
                if key.pinned {
                    for (c, &v) in task.space.iter_mut().zip(&key.work) {
                        *c = c.saturating_sub(u64::from(v));
                    }
                } else {
                    task.ids.push(id);
                }
            }
            if task.ids.len() > u128::BITS as usize || task.ids.len() >= task.left {
                continue;
            }
            task.ids
                .sort_unstable_by_key(|&id| std::cmp::Reverse(self.p.keys[id].weight));
            task.best = u64::MAX;
            task.visit(0, 0, 0);
            if task.left > 0 {
                lower += task.best;
            }
            for (pos, &id) in task.ids.iter().enumerate() {
                if task.moved & (1 << pos) == 0 {
                    continue;
                }
                let key = &self.p.keys[id];
                let mut total = 0;
                for (l, &v) in self.load[s].iter_mut().zip(&key.work) {
                    *l -= u64::from(v);
                    total += u64::from(v);
                }
                self.charge += u64::from(key.weight);
                pool.push((total, id));
            }
        }
        // Pack the largest displaced keys first, allowing temporary overflow.
        pool.sort_unstable();
        for (_, id) in pool.into_iter().rev() {
            let key = &self.p.keys[id];
            let s = (0..self.load.len())
                .filter(|&s| s != key.owner)
                .min_by_key(|&s| {
                    let mut excess = 0;
                    let mut peak = 0;
                    for (t, &v) in key.work.iter().enumerate() {
                        let cap = self.p.capacity[s][t];
                        let new = self.load[s][t] + u64::from(v);
                        excess += u64::from(v).min(new.saturating_sub(cap));
                        peak = peak.max((u128::from(new.min(cap)) << 32) / u128::from(cap.max(1)));
                    }
                    (excess, peak)
                })
                .unwrap();
            for (l, &v) in self.load[s].iter_mut().zip(&key.work) {
                *l += u64::from(v);
            }
            self.owner[id] = s;
        }
        for s in 0..self.load.len() {
            self.refresh(s);
        }
        lower
    }
}
