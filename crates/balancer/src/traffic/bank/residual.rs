//! A full-budget allocation, before inlet clipping. Only promoted rows
//! pay for per-cell storage. All slot indices below are interval-local.
use super::{Burst, Row};

const MAX: usize = 512;

pub(super) struct Residual {
    start: usize,
    width: usize,
    words: usize,
    x: Box<[u32]>,
    give: Box<[u64]>,
    take: Box<[u64]>,
    cursor: Box<[usize]>,
    possible: Box<[u64]>,
    load: Box<[u64]>,
    // A tight set D: load(D) = rank(D). A replacement spends on D
    // first, which preserves this identity, even if slot signs change.
    inside: Box<[bool]>,
}

impl Residual {
    pub(super) fn bytes(n: usize, w: usize) -> Option<usize> {
        let cells = n.checked_mul(w)?.checked_mul(size_of::<u32>())?;
        let bits = n
            .div_ceil(64)
            .checked_mul(w)?
            .checked_mul(2 * size_of::<u64>())?;
        cells.checked_add(bits)?.checked_add(
            size_of::<Self>()
                + w * (size_of::<u64>() + size_of::<bool>())
                + w * w.div_ceil(64) * size_of::<u64>()
                + w * w * size_of::<usize>(),
        )
    }
    pub(super) fn new(row: &Row, keys: &[Burst]) -> Self {
        let w = row.end - row.start + 1;
        let n = keys.len();
        let words = n.div_ceil(64);
        let mut s = Self {
            start: row.start,
            width: w,
            words,
            x: vec![0; n * w].into_boxed_slice(),
            give: vec![0; w * words].into_boxed_slice(),
            take: vec![0; w * words].into_boxed_slice(),
            cursor: vec![0; w * w].into_boxed_slice(),
            possible: vec![u64::MAX; w * w.div_ceil(64)].into_boxed_slice(),
            load: vec![0; w].into_boxed_slice(),
            inside: vec![false; w].into_boxed_slice(),
        };
        let a = row.active.len();
        for &t in row.free.iter().chain(&row.active[..row.prefix]) {
            s.inside[t as usize - row.start] = true;
        }
        for (i, key) in keys.iter().enumerate() {
            let offset = (i / super::BLOCK) * a;
            let mut left = key.total;
            for &slot in row.free.iter().chain(&row.order[offset..offset + a]) {
                let t = slot as usize;
                let v = left.min(key.peaks[t]);
                s.set(i, t - row.start, v, key.peaks[t]);
                left -= v;
            }
        }
        s
    }
    #[inline]
    fn set(&mut self, k: usize, t: usize, v: u32, p: u32) {
        let a = &mut self.x[k * self.width + t];
        self.load[t] = self.load[t] - u64::from(*a) + u64::from(v);
        *a = v;
        let offset = t * self.words + k / 64;
        let bit = 1u64 << (k % 64);
        self.give[offset] = (self.give[offset] & !bit) | if v > 0 { bit } else { 0 };
        self.take[offset] = (self.take[offset] & !bit) | if v < p { bit } else { 0 };
    }
    // Only a changed key can create an arc previously proved absent.
    // Its new arcs are contained in donors times receivers.
    fn expose(&mut self, k: usize, p: &[u32]) {
        let w = self.width;
        let blocks = w.div_ceil(64);
        let x = &self.x[k * w..(k + 1) * w];
        let mut mask = [0u64; MAX / 64];
        for (t, &v) in x.iter().enumerate() {
            if v < p[t] {
                mask[t / 64] |= 1 << (t % 64);
            }
        }
        for (t, &v) in x.iter().enumerate() {
            if v != 0 {
                for (b, &bits) in mask[..blocks].iter().enumerate() {
                    self.possible[t * blocks + b] |= bits;
                }
            }
        }
    }
    pub(super) fn replace(&mut self, id: usize, key: &Burst, g: &[u64]) {
        let mut left = key.total;
        let p = &key.peaks[self.start..self.start + self.width];
        // Within each side of D, consume available headroom first.
        let mut x = [0u32; MAX];
        for side in [true, false] {
            for t in 0..self.width {
                if self.inside[t] == side {
                    let base = self.load[t] - u64::from(self.x[id * self.width + t]);
                    let room = g[self.start + t].saturating_sub(base);
                    x[t] = u64::from(p[t].min(left)).min(room) as u32;
                    left -= x[t];
                }
            }
            if left != 0 {
                for t in 0..self.width {
                    if self.inside[t] == side {
                        let more = left.min(p[t] - x[t]);
                        x[t] += more;
                        left -= more;
                    }
                }
            }
        }
        for t in 0..self.width {
            self.set(id, t, x[t], p[t]);
        }
        self.expose(id, p);
    }
    pub(super) fn certified(&self, g: &[u64]) -> Option<u64> {
        let mut value = 0;
        for (t, &z) in self.load.iter().enumerate() {
            let cap = g[self.start + t];
            if (self.inside[t] && z > cap) || (!self.inside[t] && z < cap) {
                return None;
            }
            value += z.min(cap);
        }
        Some(value)
    }
    // Intersection of two transposed bit columns gives every witness
    // key for this directed exchange. A cursor is a hint, never a proof.
    fn witness(&mut self, u: usize, v: usize) -> Option<usize> {
        let word = u * self.width.div_ceil(64) + v / 64;
        let bit = 1u64 << (v % 64);
        if self.possible[word] & bit == 0 {
            return None;
        }
        let c = &mut self.cursor[u * self.width + v];
        let i = u * self.words;
        let j = v * self.words;
        for b in (*c..self.words).chain(0..*c) {
            let mask = self.give[i + b] & self.take[j + b];
            if mask != 0 {
                *c = b;
                return Some(b * 64 + mask.trailing_zeros() as usize);
            }
        }
        self.possible[word] &= !bit;
        None
    }

    /// None requires discarding this state. No partial value escapes.
    pub(super) fn repair(
        &mut self,
        keys: &[Burst],
        g: &[u64],
        paths: &mut usize,
        mut remaining: usize,
    ) -> Option<u64> {
        let g = &g[self.start..self.start + self.width];
        let mut parent = [usize::MAX; MAX];
        let mut via = [0; MAX];
        let mut queue = [0; MAX];
        let mut tight = true;
        loop {
            let mut len = 0;
            let mut missing_outside = false;
            let mut extra_inside = false;
            for (t, &cap) in g.iter().enumerate() {
                missing_outside |= !self.inside[t] && self.load[t] < cap;
                extra_inside |= self.inside[t] && self.load[t] > cap;
            }
            if tight && !extra_inside && !missing_outside {
                break;
            }
            if remaining == 0 {
                return None;
            }
            remaining -= 1;
            parent[..self.width].fill(usize::MAX);
            // No exchange can enter a tight set. If all deficits are
            // inside it, excess outside is irrelevant. Symmetrically,
            // skip inside deficits when all excess is outside.
            for (t, &cap) in g.iter().enumerate() {
                if self.load[t] > cap && (!tight || missing_outside || self.inside[t]) {
                    queue[len] = t;
                    len += 1;
                    parent[t] = t;
                }
            }
            let mut head = 0;
            let mut end = None;
            'search: while head < len {
                let u = queue[head];
                head += 1;
                for v in 0..self.width {
                    if parent[v] != usize::MAX || (tight && !self.inside[u] && self.inside[v]) {
                        continue;
                    }
                    if let Some(k) = self.witness(u, v) {
                        parent[v] = u;
                        via[v] = k;
                        if self.load[v] < g[v] {
                            end = Some(v);
                            break 'search;
                        }
                        queue[len] = v;
                        len += 1;
                    }
                }
            }
            let Some(mut v) = end else {
                // Unreachable nodes are a new tight set. Omitted outside
                // sources can be included in the reachable side together
                // with ALL outside slots since none is underfull.
                for (i, &p) in parent.iter().enumerate().take(self.width) {
                    self.inside[i] =
                        p == usize::MAX && (!tight || missing_outside || self.inside[i]);
                }
                break;
            };
            let mut d = g[v] - self.load[v];
            let mut a = v;
            while parent[a] != a {
                let u = parent[a];
                let k = via[a];
                d = d.min(u64::from(self.x[k * self.width + u])).min(u64::from(
                    keys[k].peaks[self.start + a] - self.x[k * self.width + a],
                ));
                a = u;
            }
            let d = d.min(self.load[a] - g[a]) as u32;
            debug_assert!(d > 0);
            // A shortest path never uses one key twice: its first donor
            // could have reached that key's last recipient directly.
            while parent[v] != v {
                let u = parent[v];
                let k = via[v];
                tight &= self.inside[u] == self.inside[v];
                self.set(
                    k,
                    u,
                    self.x[k * self.width + u] - d,
                    keys[k].peaks[self.start + u],
                );
                self.set(
                    k,
                    v,
                    self.x[k * self.width + v] + d,
                    keys[k].peaks[self.start + v],
                );
                self.expose(k, &keys[k].peaks[self.start..self.start + self.width]);
                v = u;
            }
            *paths += 1;
        }
        Some(self.load.iter().zip(g).map(|(x, c)| *x.min(c)).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // A feasible clipped primal and an equal cut from raw input certify
    // optimality without replaying the augmentation algorithm.
    fn audit(s: &Residual, keys: &[Burst], g: &[u64], answer: u64) {
        let mut z = vec![0u64; s.width];
        let mut rank = 0;
        for (i, k) in keys.iter().enumerate() {
            let mut assigned = 0;
            let mut inside = 0;
            let mut available = 0;
            for (t, load) in z.iter_mut().enumerate() {
                let x = s.x[i * s.width + t];
                let p = k.peaks[s.start + t];
                assert!(x <= p);
                *load += u64::from(x);
                available += u64::from(p);
                assigned += u64::from(x);
                if s.inside[t] {
                    inside += u64::from(p);
                }
                let word = t * s.words + i / 64;
                let bit = 1u64 << (i % 64);
                assert_eq!(s.give[word] & bit != 0, x > 0);
                assert_eq!(s.take[word] & bit != 0, x < p);
            }
            assert_eq!(assigned, u64::from(k.total).min(available));
            rank += u64::from(k.total).min(inside);
        }
        assert_eq!(&z[..], &*s.load);
        let mut primal = 0;
        for (t, &x) in z.iter().enumerate() {
            let cap = g[t + s.start];
            primal += x.min(cap);
            if !s.inside[t] {
                rank += cap;
            }
        }
        assert_eq!(primal, answer);
        assert_eq!(rank, answer);
        assert_eq!(s.certified(g), Some(answer));
    }
    #[test]
    fn primal_cut_and_edit_bound() {
        let mut seed = 735491u32;
        let mut draw = |n: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed % n
        };
        for (n, w) in [
            (1, 1),
            (63, 32),
            (64, 63),
            (65, 64),
            (129, 65),
            (35, 96),
            (5, 512),
        ] {
            let mut sample = || Burst {
                total: draw(100),
                peaks: (0..w + 2).map(|_| draw(12)).collect(),
            };
            let mut keys: Vec<_> = (0..n).map(|_| sample()).collect();
            let mut row = Row::new(1, w, w + 2);
            let mut g = vec![0; w + 2];
            row.configure(&g, &vec![u64::MAX; w + 2]);
            row.build(&keys, &g);
            let mut s = Residual::new(&row, &keys);
            for h in 0..16 {
                for (t, c) in g.iter_mut().enumerate() {
                    *c = if (t + h) % 7 == 0 {
                        u64::MAX
                    } else {
                        ((t * 31 + h * 73) % (1 + n * 90 / w)) as u64
                    };
                }
                for i in 0..4 {
                    let k = (h * 43 + i * 11) % n;
                    keys[k] = sample();
                    s.replace(k, &keys[k], &g);
                }
                // Sum of the two signed violations against the old cut.
                let mut gap = 0u128;
                let mut before = 0;
                for (t, &x) in s.load.iter().enumerate() {
                    let c = g[t + 1];
                    before += c.min(x);
                    gap += u128::from(if s.inside[t] {
                        x.saturating_sub(c)
                    } else {
                        c.saturating_sub(x)
                    });
                }
                let mut paths = 0;
                let result = s.repair(&keys, &g, &mut paths, usize::MAX).unwrap();
                assert!(paths as u64 <= result - before);
                assert!(u128::from(result - before) <= gap);
                audit(&s, &keys, &g, result);
            }
        }
    }
    #[test]
    fn deletion_can_expose_a_new_arc() {
        // Previously absent 0 -> 2 appears via a replacement. Repair
        // first uses two distinct keys on 0 -> 1 -> 2.
        let mut keys = vec![
            Burst {
                total: 3,
                peaks: vec![3, 3, 0],
            },
            Burst {
                total: 3,
                peaks: vec![0, 3, 3],
            },
        ];
        let mut row = Row::new(0, 2, 3);
        row.active = vec![0, 1, 2];
        row.order = vec![0, 1, 2];
        let mut s = Residual::new(&row, &keys);
        assert!(s.witness(0, 2).is_none());
        let g = [0, 3, 3];
        let mut paths = 0;
        let answer = s.repair(&keys, &g, &mut paths, usize::MAX).unwrap();
        assert_eq!(paths, 1);
        audit(&s, &keys, &g, answer);
        keys[0].peaks = vec![3, 0, 3];
        let g = [5, 0, 0];
        s.replace(0, &keys[0], &g);
        assert_eq!(s.witness(0, 2), Some(0));
        let answer = s.repair(&keys, &g, &mut paths, usize::MAX).unwrap();
        audit(&s, &keys, &g, answer);
    }
}
