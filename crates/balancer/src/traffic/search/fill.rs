//! When aggregate slack is low an underloaded server may be forced to
//! accept incoming work. Try to satisfy those lower bounds directly from
//! overloaded servers, leaving the remaining conflicts to tabu search.
use super::State;

impl State<'_> {
    pub(super) fn fill(&mut self, rounds: usize, slack: &[u128]) {
        let mut nodes = rounds.saturating_mul(128);
        let mut pool = Vec::new();
        let mut space = Vec::new();
        for (s, cap) in self.p.capacity.iter().enumerate() {
            if self.excess[s] > 0 || nodes == 0 {
                continue;
            }
            space.clear();
            space.extend(cap.iter().zip(&self.load[s]).map(|(&c, &l)| c - l));
            if space.iter().zip(slack).all(|(&a, &b)| u128::from(a) <= b) {
                continue;
            }
            pool.clear();
            for (i, k) in self.p.keys.iter().enumerate() {
                if !k.pinned
                    && self.owner[i] == k.owner
                    && self.excess[k.owner] > 0
                    && space.iter().zip(&k.work).all(|(&c, &w)| c >= u64::from(w))
                {
                    pool.push(i);
                }
            }
            if pool.len() <= 128 {
                self.pack(s, &pool, &mut space, slack, &mut nodes);
            }
        }
        for s in 0..self.load.len() {
            self.refresh(s);
        }
    }

    fn pack(
        &mut self,
        s: usize,
        pool: &[usize],
        space: &mut [u64],
        slack: &[u128],
        nodes: &mut usize,
    ) -> bool {
        if space.iter().zip(slack).all(|(&a, &b)| u128::from(a) <= b) {
            return true;
        }
        for (j, &i) in pool.iter().enumerate() {
            if *nodes == 0 {
                return false;
            }
            *nodes -= 1;
            let key = &self.p.keys[i];
            if key
                .work
                .iter()
                .zip(space.iter())
                .any(|(&v, &left)| u64::from(v) > left)
            {
                continue;
            }
            for (left, &v) in space.iter_mut().zip(&key.work) {
                *left -= u64::from(v);
            }
            if self.pack(s, &pool[j + 1..], space, slack, nodes) {
                self.transfer(i, s, 0);
                self.charge += u64::from(key.weight);
                return true;
            }
            for (left, &v) in space.iter_mut().zip(&key.work) {
                *left += u64::from(v);
            }
        }
        false
    }
}
