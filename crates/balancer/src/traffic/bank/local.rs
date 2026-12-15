//! Factor the cut rank by the last slot added. The state is the last
//! d membership bits of the cut, independent of the number of keys.
use super::{Burst, Row};

const MAX_DISTANCE: usize = super::CORE;
const STATES: usize = 1 << MAX_DISTANCE;

pub(super) struct Local {
    pub(super) distance: usize,
    earliest: Box<[usize]>,
    cost: Box<[u64]>,
    wide: [usize; MAX_DISTANCE],
    count: usize,
    untracked: usize,
}

impl Local {
    // earliest[t] is the earliest possible predecessor in a query
    // containing t. Peaks that never coexist in a query do not interact.
    fn width(key: &Burst, earliest: &[usize]) -> usize {
        if key.total == 0 || key.peaks.iter().map(|&x| x as u64).sum::<u64>() <= key.total as u64 {
            return 0;
        }
        let mut first = 0;
        let mut distance = 0;
        for (t, &p) in key.peaks.iter().enumerate() {
            if p != 0 {
                first = first.max(earliest[t]);
                while key.peaks[first] == 0 {
                    first += 1;
                }
                distance = distance.max(t - first);
            }
        }
        distance
    }

    pub(super) fn build(
        keys: &[Burst],
        slots: usize,
        ranges: &[(usize, usize)],
        budget: usize,
    ) -> Option<Box<Self>> {
        if budget == 0 || ranges.is_empty() {
            return None;
        }
        let mut earliest: Box<[_]> = (0..slots).collect();
        for &(l, r) in ranges {
            for a in &mut earliest[l..=r] {
                *a = (*a).min(l);
            }
        }
        // Pay a bit either for an earlier slot or for choosing a
        // long-range key's side of the cut. Prefer fewer exceptions on ties.
        let mut counts = [0usize; MAX_DISTANCE + 1];
        for k in keys {
            let width = Self::width(k, &earliest);
            for c in counts.iter_mut().take(width) {
                *c += 1;
            }
            if counts[MAX_DISTANCE] > MAX_DISTANCE {
                return None;
            }
        }
        let distance = (0..=MAX_DISTANCE)
            .filter(|&d| {
                d + counts[d] <= MAX_DISTANCE && Self::bytes_for(slots, slots << d) <= budget
            })
            .min_by_key(|&d| (d + counts[d], counts[d]))?;
        let mut index = Box::new(Self {
            distance,
            earliest,
            cost: vec![0; slots << distance].into_boxed_slice(),
            wide: [0; MAX_DISTANCE],
            count: 0,
            untracked: 0,
        });
        for (i, k) in keys.iter().enumerate() {
            index.insert(i, k);
        }
        Some(index)
    }
    fn bytes_for(slots: usize, len: usize) -> usize {
        size_of::<Self>() + slots * size_of::<usize>() + len * size_of::<u64>()
    }
    pub(super) fn bytes(&self) -> usize {
        Self::bytes_for(self.earliest.len(), self.cost.len())
    }
    fn insert(&mut self, i: usize, k: &Burst) {
        if Self::width(k, &self.earliest) <= self.distance {
            self.adjust::<true>(k);
        } else if self.count < self.wide.len() {
            self.wide[self.count] = i;
            self.count += 1;
        } else {
            self.untracked += 1;
        }
    }
    // Keep all ordinary contributions current even during temporary
    // overflow. Unknown IDs are wide exactly when their old width
    // exceeds the table distance. Never query an incomplete table.
    pub(super) fn replace(&mut self, id: usize, old: &Burst, new: &Burst) {
        if let Some(pos) = self.wide[..self.count].iter().position(|&i| i == id) {
            self.count -= 1;
            self.wide[pos] = self.wide[self.count];
        } else if self.untracked > 0 && Self::width(old, &self.earliest) > self.distance {
            self.untracked -= 1;
        } else {
            self.adjust::<false>(old);
        }
        self.insert(id, new);
    }
    pub(super) fn ready(&self) -> bool {
        self.untracked == 0 && self.distance + self.count <= MAX_DISTANCE
    }
    fn adjust<const ADD: bool>(&mut self, k: &Burst) {
        let n = 1 << self.distance;
        let mut left = [0; STATES];
        for (t, &p) in k.peaks.iter().enumerate() {
            if p == 0 {
                continue;
            }
            left[0] = k.total;
            for (m, c) in self.cost[t * n..(t + 1) * n].iter_mut().enumerate() {
                if m > 0 {
                    let i = m.trailing_zeros() as usize;
                    let peak = if i < t { k.peaks[t - 1 - i] } else { 0 };
                    left[m] = left[m & (m - 1)].saturating_sub(peak);
                }
                let v = u64::from(left[m].min(p));
                if ADD {
                    *c += v;
                } else {
                    *c -= v;
                }
            }
        }
    }

    pub(super) fn solve(
        &self,
        rows: &[Row],
        keys: &[Burst],
        g: &[u64],
        singleton: &[u64],
        answers: &mut [u64],
    ) {
        debug_assert!(self.ready());
        // With no binding inlet the all-included cut is attained. Its
        // table entry uses all predecessors since the interval start.
        if g.iter().zip(singleton).all(|(c, z)| c >= z) {
            let n = 1 << self.distance;
            for (row, value) in rows.iter().zip(answers.iter_mut()) {
                let mut rank = 0;
                for t in row.start..=row.end {
                    let mask = (1 << self.distance.min(t - row.start)) - 1;
                    rank += self.cost[t * n + mask];
                }
                for &id in &self.wide[..self.count] {
                    let key = &keys[id];
                    let peaks: u64 = key.peaks[row.start..=row.end]
                        .iter()
                        .map(|&p| u64::from(p))
                        .sum();
                    rank += peaks.min(u64::from(key.total));
                }
                *value = rank;
            }
            return;
        }
        answers.fill(u64::MAX);
        // For each wide key, min(total, peaks in D) is the minimum
        // of two modular functions. Minima over D and these bits commute.
        for mask in 0..(1 << self.count) {
            let mut base = 0;
            let mut extra = [0u64; 512];
            for (j, &id) in self.wide[..self.count].iter().enumerate() {
                if mask & (1 << j) == 0 {
                    base += u64::from(keys[id].total);
                } else {
                    for (v, &p) in extra.iter_mut().zip(&keys[id].peaks) {
                        *v += u64::from(p);
                    }
                }
            }
            self.sweep(rows, g, answers, base, &extra);
        }
    }
    fn sweep(&self, rows: &[Row], g: &[u64], answers: &mut [u64], base: u64, extra: &[u64; 512]) {
        let n = 1 << self.distance;
        for (r, v) in rows.iter().zip(answers) {
            let mut a = [u64::MAX; STATES];
            a[0] = base;
            for (t, &cap) in g.iter().enumerate().take(r.end + 1).skip(r.start) {
                let c = &self.cost[t * n..(t + 1) * n];
                let mut next = [u64::MAX; STATES];
                for m in 0..n {
                    let j = (m << 1) & (n - 1);
                    next[j] = next[j].min(a[m].saturating_add(cap));
                    let k = (j + 1) & (n - 1);
                    next[k] = next[k].min(a[m].saturating_add(c[m] + extra[t]));
                }
                a = next;
            }
            *v = (*v).min(*a[..n].iter().min().unwrap());
        }
    }
}
