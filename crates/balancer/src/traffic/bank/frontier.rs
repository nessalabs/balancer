//! Materialize only blocks that cross a residual cut in the smaller problem.
//! The compact row and its greedy load are kept intact for exact fallback.
use super::{BLOCK, Burst, Row, absorb};

const MAX: usize = 512;
const MAX_BLOCKS: usize = 64;
const MAX_MOVES: usize = 2048;

struct Frame {
    first: usize,
    x: Box<[u32]>,
    give: Box<[u64]>,
    take: Box<[u64]>,
}

impl Frame {
    fn set(&mut self, i: usize, t: usize, x: u32, cap: u32) {
        self.x[i * self.give.len() + t] = x;
        let bit = 1u64 << i;
        self.give[t] = self.give[t] & !bit | if x > 0 { bit } else { 0 };
        self.take[t] = self.take[t] & !bit | if x < cap { bit } else { 0 };
    }
}

pub(super) struct Frontier {
    // Full horizon indexing for compatibility with Row::load.
    load: Box<[u64]>,
    inside: Box<[bool]>,
    tight: bool,
    frames: Vec<Frame>,
    cursor: usize,
    width: usize,
}

impl Frontier {
    pub(super) fn new(r: &Row, n: usize, limit: usize) -> Option<Box<Self>> {
        // If every block fits in this small search, the dense bitmaps
        // already cover the whole interval with no block discovery.
        if n.div_ceil(BLOCK) <= MAX_BLOCKS
            && super::Residual::bytes(n, r.end - r.start + 1).is_some_and(|b| b <= limit)
        {
            return None;
        }
        let mut state = Box::new(Self {
            load: r.load.clone().into_boxed_slice(),
            inside: vec![false; r.load.len()].into_boxed_slice(),
            tight: true,
            frames: Vec::with_capacity(MAX_BLOCKS.min(n.div_ceil(BLOCK))),
            cursor: 0,
            width: r.end - r.start + 1,
        });
        for &t in &r.active[..r.prefix] {
            state.inside[t as usize] = true;
        }
        if state.bytes() > limit {
            return None;
        }
        Some(state)
    }

    fn frame_payload(&self) -> usize {
        self.width * (BLOCK * size_of::<u32>() + 2 * size_of::<u64>())
    }

    pub(super) fn bytes(&self) -> usize {
        size_of::<Self>()
            + self.load.len() * (size_of::<u64>() + size_of::<bool>())
            + self.frames.capacity() * size_of::<Frame>()
            + self.frames.len() * self.frame_payload()
    }

    // Replace also replays the compact row separately. If its greedy order
    // fails to saturate a newly discovered cut, withdraw the fast proof.
    pub(super) fn replace(&mut self, r: &Row, id: usize, old: &Burst, new: &Burst) {
        let b = id / BLOCK;
        let i = id % BLOCK;
        let w = r.active.len();
        let mut frame = self.frames.iter_mut().find(|f| f.first == b * BLOCK);
        let mut left = old.total - absorb(old, &r.free);
        let mut right = new.total - absorb(new, &r.free);
        let mut outside = false;
        for &t in &r.order[b * w..(b + 1) * w] {
            let t = t as usize;
            let slot = t - r.start;
            let x = if let Some(f) = frame.as_ref() {
                f.x[i * self.width + slot]
            } else {
                let x = left.min(old.peaks[t]);
                left -= x;
                x
            };
            let p = new.peaks[t];
            let y = right.min(p);
            right -= y;
            self.load[t] = self.load[t] - u64::from(x) + u64::from(y);
            if let Some(f) = frame.as_mut() {
                f.set(i, slot, y, p);
            }
            if self.inside[t] && outside && y < p {
                self.tight = false;
            }
            outside |= !self.inside[t] && y > 0;
        }
    }

    pub(super) fn certified(&self, r: &Row, g: &[u64]) -> Option<u64> {
        if !self.tight {
            return None;
        }
        let mut v = r.rank;
        for &t in &r.active {
            let t = t as usize;
            let (x, c) = (self.load[t], g[t]);
            if if self.inside[t] { x > c } else { x < c } {
                return None;
            }
            v += x.min(c);
        }
        Some(v)
    }

    fn active_witness(&self, u: usize, v: usize) -> Option<(usize, usize)> {
        for (j, f) in self.frames.iter().enumerate() {
            let mask = f.give[u] & f.take[v];
            if mask != 0 {
                return Some((j, mask.trailing_zeros() as usize));
            }
        }
        None
    }

    // If and only if some unmaterialized key has a positive assigned peak
    // in R followed by a receiving cell in D, this cut is not tight.
    fn crossing(
        &mut self,
        r: &Row,
        keys: &[Burst],
        reached: &[bool],
        probes: &mut usize,
    ) -> Result<Option<usize>, ()> {
        let w = r.active.len();
        let count = keys.len().div_ceil(BLOCK);
        for _ in 0..count {
            let b = self.cursor;
            self.cursor = (self.cursor + 1) % count;
            let order = &r.order[b * w..(b + 1) * w];
            let mut seen = false;
            let mut inverted = false;
            for &slot in order {
                let hit = reached[slot as usize];
                inverted |= seen && !hit;
                seen |= hit;
            }
            if !inverted || self.frames.iter().any(|f| f.first == b * BLOCK) {
                continue;
            }
            for key in &keys[b * BLOCK..((b + 1) * BLOCK).min(keys.len())] {
                *probes += 1;
                if *probes > keys.len() {
                    return Err(());
                }
                let mut left = key.total - absorb(key, &r.free);
                if left == 0 {
                    continue;
                }
                let mut donor = false;
                for &slot in order {
                    let t = slot as usize;
                    let p = key.peaks[t];
                    let a = p.min(left);
                    left -= a;
                    if reached[t] {
                        donor |= a > 0;
                    } else if donor && a < p {
                        return Ok(Some(b));
                    }
                    if left == 0 && !donor {
                        break;
                    }
                }
            }
        }
        Ok(None)
    }

    fn open(&mut self, r: &Row, keys: &[Burst], b: usize, limit: usize) -> Option<()> {
        if self.frames.len() >= self.frames.capacity()
            || self.bytes() + self.frame_payload() > limit
        {
            return None;
        }
        let w = r.active.len();
        let mut f = Frame {
            first: b * BLOCK,
            x: vec![0; BLOCK * self.width].into_boxed_slice(),
            give: vec![0; self.width].into_boxed_slice(),
            take: vec![0; self.width].into_boxed_slice(),
        };
        for (i, k) in keys[b * BLOCK..((b + 1) * BLOCK).min(keys.len())]
            .iter()
            .enumerate()
        {
            let mut left = k.total - absorb(k, &r.free);
            for &slot in &r.order[b * w..(b + 1) * w] {
                let t = slot as usize;
                let x = k.peaks[t].min(left);
                left -= x;
                f.set(i, t - r.start, x, k.peaks[t]);
            }
        }
        self.frames.push(f);
        Some(())
    }

    // None is inconclusive. The untouched Row can be used immediately.
    pub(super) fn repair(
        &mut self,
        r: &Row,
        keys: &[Burst],
        g: &[u64],
        limit: usize,
        paths: &mut usize,
    ) -> Option<u64> {
        let mut parent = [0usize; MAX];
        let mut via = [(0usize, 0usize); MAX];
        let mut queue = [0usize; MAX];
        let mut reached = [false; MAX];
        let mut moves = 0;
        let mut probes = 0;
        loop {
            if let Some(v) = self.certified(r, g) {
                return Some(v);
            }
            let mut len = 0;
            let mut any_deficit = false;
            let mut value = r.rank;
            for &t in &r.active {
                let t = t as usize;
                value += self.load[t].min(g[t]);
                any_deficit |= self.load[t] < g[t];
                reached[t] = self.load[t] > g[t];
                if reached[t] {
                    parent[t] = t;
                    queue[len] = t;
                    len += 1;
                }
            }
            if len == 0 || !any_deficit {
                self.inside.fill(len == 0);
                self.tight = true;
                return Some(value);
            }
            let mut head = 0;
            let mut end = None;
            'bfs: while head < len {
                let u = queue[head];
                head += 1;
                for &v in &r.active {
                    let v = v as usize;
                    if reached[v] || (self.tight && !self.inside[u] && self.inside[v]) {
                        continue;
                    }
                    if let Some(hit) = self.active_witness(u - r.start, v - r.start) {
                        reached[v] = true;
                        parent[v] = u;
                        via[v] = hit;
                        if self.load[v] < g[v] {
                            end = Some(v);
                            break 'bfs;
                        }
                        queue[len] = v;
                        len += 1;
                    }
                }
            }
            let Some(mut t) = end else {
                if let Some(b) = self.crossing(r, keys, &reached, &mut probes).ok()? {
                    self.open(r, keys, b, limit)?;
                    continue;
                }
                for &s in &r.active {
                    self.inside[s as usize] = !reached[s as usize];
                }
                self.tight = true;
                return Some(value);
            };
            if moves >= MAX_MOVES {
                return None;
            }
            let mut d = g[t] - self.load[t];
            let mut v = t;
            while parent[v] != v {
                let u = parent[v];
                let (j, i) = via[v];
                let f = &self.frames[j];
                let x = &f.x[i * self.width..];
                d = d
                    .min(u64::from(x[u - r.start]))
                    .min(u64::from(keys[f.first + i].peaks[v] - x[v - r.start]));
                v = u;
            }
            d = d.min(self.load[v] - g[v]);
            debug_assert!(d != 0);
            self.load[v] -= d;
            self.load[t] += d;
            while parent[t] != t {
                let u = parent[t];
                self.tight &= self.inside[u] == self.inside[t];
                let (j, i) = via[t];
                let f = &mut self.frames[j];
                let p = &keys[f.first + i].peaks;
                let (a, b) = (u - r.start, t - r.start);
                f.set(i, a, f.x[i * self.width + a] - d as u32, p[u]);
                f.set(i, b, f.x[i * self.width + b] + d as u32, p[t]);
                t = u;
            }
            moves += 1;
            *paths += 1;
        }
    }
}
