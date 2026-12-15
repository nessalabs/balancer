//! Exact, incremental certificates for a caller-selected family of intervals.
use super::{Burst, Error, index::Flow};
mod frontier;
mod local;
use frontier::Frontier;
mod residual;
use residual::Residual;

/// Counts from the last completed solve. Full flow is only needed if the
/// implicit greedy allocations cannot certify a row.
#[derive(Default, Clone, Copy, Debug)]
pub struct RepairStats {
    pub rebuilt: usize,
    pub flows: usize,
    pub refreshed_blocks: usize,
    pub promotions: usize,
    pub residual_paths: usize,
    pub retirements: usize,
}

/// Retains compact block orders by default. A separate caller-specified
/// budget enables a shared table for short dependencies or full
/// pre-inlet allocations on difficult intervals.
/// All updates own their input. Keys are aligned by index.
pub struct IntervalBank {
    keys: Vec<Burst>,
    inlet: Vec<u64>,
    singleton: Vec<u64>,
    rows: Vec<Row>,
    answers: Vec<u64>,
    stats: RepairStats,
    dirty: bool,
    budget: usize,
    used: usize,
    local: Option<Box<local::Local>>,
}

const BLOCK: usize = 64;
// A fixed workspace bound, independent of the active horizon.
const CORE: usize = 4;
const SUBSETS: usize = 1 << CORE;
struct Row {
    start: usize,
    end: usize,
    // Free slots can absorb every key's peak. The sum of their per-key
    // capped peaks is a sufficient statistic, independent of order.
    free: Vec<u16>,
    active: Vec<u16>,
    rank: u64,
    load: Vec<u64>,
    order: Vec<u16>,
    prefix: usize,
    middle: usize,
    ranks: Vec<u64>,
    cursor: usize,
    failed: bool,
    changed: bool,
    residual: Option<Box<Residual>>,
    frontier: Option<Box<Frontier>>,
}

impl Row {
    fn new(start: usize, end: usize, n: usize) -> Self {
        Self {
            start,
            end,
            free: vec![],
            active: vec![],
            rank: 0,
            load: vec![0; n],
            order: vec![],
            prefix: 0,
            middle: 0,
            ranks: Vec::new(),
            cursor: 0,
            failed: false,
            changed: false,
            residual: None,
            frontier: None,
        }
    }
    fn promote(
        &mut self,
        keys: &[Burst],
        g: &[u64],
        budget: usize,
        used: &mut usize,
        stats: &mut RepairStats,
    ) -> Option<u64> {
        // Search the implicit block allocation before reserving a dense flow.
        if let Some(mut state) = Frontier::new(self, keys.len(), budget - *used)
            && let Some(value) =
                state.repair(self, keys, g, budget - *used, &mut stats.residual_paths)
        {
            *used += state.bytes();
            self.frontier = Some(state);
            stats.promotions += 1;
            return Some(value);
        }
        self.promote_dense(keys, g, budget, used, stats)
    }
    fn promote_dense(
        &mut self,
        keys: &[Burst],
        g: &[u64],
        budget: usize,
        used: &mut usize,
        stats: &mut RepairStats,
    ) -> Option<u64> {
        let bytes = Residual::bytes(keys.len(), self.end - self.start + 1)?;
        if bytes > budget - *used {
            return None;
        }
        // The middle of a compressed certificate can use any order.
        // For a full residual, first distribute that work across slots.
        if self.middle != 0 {
            self.middle = 0;
            self.prefix = 0;
            self.build(keys, g);
            stats.rebuilt += 1;
        }
        let mut state = Box::new(Residual::new(self, keys));
        let value = state
            .repair(keys, g, &mut stats.residual_paths, usize::MAX)
            .expect("unlimited repair");
        *used += bytes;
        stats.promotions += 1;
        self.residual = Some(state);
        Some(value)
    }
    fn configure(&mut self, inlet: &[u64], singleton: &[u64]) {
        self.free.clear();
        self.active.clear();
        for t in self.start..=self.end {
            if inlet[t] >= singleton[t] {
                self.free.push(t as u16);
            } else {
                self.active.push(t as u16);
            }
        }
        self.prefix = 0;
        self.middle = 0;
    }
    // After loss of the singleton guard, treat the slot explicitly
    // for this bank's lifetime. This avoids repeated rebuilds at a tie.
    fn demote(&mut self, g: &[u64], singleton: &[u64]) {
        self.free.retain(|&t| {
            if g[t as usize] >= singleton[t as usize] {
                true
            } else {
                self.active.push(t);
                false
            }
        });
        self.prefix = 0;
        self.middle = 0;
    }
    fn valid_free(&self, g: &[u64], singleton: &[u64]) -> bool {
        self.free
            .iter()
            .all(|&t| g[t as usize] >= singleton[t as usize])
    }
    // Each prefix of an order realizes the rank of that prefix. Thus if
    // a shared prefix fits and the suffix saturates, the cut is tight.
    fn certified(&self, g: &[u64]) -> Option<u64> {
        self.check(&self.load, g)
    }
    fn check(&self, loads: &[u64], g: &[u64]) -> Option<u64> {
        let mut fits = true;
        let mut fills = true;
        let mut split = true;
        let mut value = self.rank;
        let mut outer = self.rank;
        for (i, &t) in self.active.iter().enumerate() {
            let t = t as usize;
            let (x, y) = (loads[t], g[t]);
            fits &= x <= y;
            fills &= x >= y;
            if i < self.prefix {
                split &= x <= y;
                outer += x;
            } else if i >= self.prefix + self.middle {
                split &= x >= y;
                outer += x.min(y);
            }
            value += x.min(y);
        }
        if fits || fills {
            return Some(value);
        }
        if !split {
            return None;
        }
        if self.middle == 0 {
            return Some(value);
        }
        // Enumerate only the central cut. All key budgets available to
        // this part are measured after the common prefix.
        let mut best = self.ranks[(1 << self.middle) - 1];
        for (mask, &rank) in self.ranks.iter().enumerate() {
            let mut cost = rank;
            for (bit, &t) in self.active[self.prefix..self.prefix + self.middle]
                .iter()
                .enumerate()
            {
                if mask & (1 << bit) == 0 {
                    cost = cost.saturating_add(g[t as usize]);
                }
            }
            best = best.min(cost);
        }
        Some(outer + best)
    }
    fn replay<const ADD: bool>(&mut self, id: usize, key: &Burst) {
        let width = self.active.len();
        let offset = (id / BLOCK) * width;
        let absorbed = absorb(key, &self.free);
        if ADD {
            self.rank += absorbed as u64;
        } else {
            self.rank -= absorbed as u64;
        }
        if self.middle > 0 {
            core_ranks::<ADD>(
                &mut self.ranks,
                &self.active,
                self.prefix,
                self.middle,
                key,
                key.total - absorbed,
            );
        }
        allocate::<ADD>(
            &mut self.load,
            &self.order[offset..offset + width],
            key,
            key.total - absorbed,
        );
    }
    // Temporary exchanges within a prefix or suffix preserve its cut rank.
    // Visit each key at most once so its flow need not be retained. The
    // persistent allocation stays unchanged on both success and failure.
    fn transfer_proof(&self, keys: &[Burst], g: &[u64]) -> Option<u64> {
        let w = self.active.len();
        if w == 0 {
            return None;
        }
        let mut load = [0u64; 512];
        load[..g.len()].copy_from_slice(&self.load);
        let mut give = [(0usize, 0u32); 512];
        let mut take = [(0usize, 0u32); 512];
        for (block, order) in keys.chunks(BLOCK).zip(self.order.chunks(w)).take(16) {
            for key in block {
                let mut left = key.total - absorb(key, &self.free);
                if left == 0 {
                    continue;
                }
                let (a, rest) = order.split_at(self.prefix);
                let (p, b) = rest.split_at(self.middle);
                for group in [a, p, b] {
                    if left == 0 {
                        break;
                    }
                    let (mut ng, mut nt) = (0, 0);
                    for &t in group {
                        let t = t as usize;
                        let cap = key.peaks[t];
                        let x = left.min(cap);
                        left -= x;
                        if x != 0 && load[t] > g[t] {
                            give[ng] = (t, (x as u64).min(load[t] - g[t]) as u32);
                            ng += 1;
                        } else if x < cap && load[t] < g[t] {
                            take[nt] = (t, ((cap - x) as u64).min(g[t] - load[t]) as u32);
                            nt += 1;
                        }
                    }
                    while ng > 0 && nt > 0 {
                        let (u, x) = &mut give[ng - 1];
                        let (v, y) = &mut take[nt - 1];
                        let d = (*x).min(*y);
                        load[*u] -= d as u64;
                        load[*v] += d as u64;
                        *x -= d;
                        *y -= d;
                        if *x == 0 {
                            ng -= 1;
                        }
                        if *y == 0 {
                            nt -= 1;
                        }
                    }
                }
            }
            if let Some(v) = self.check(&load, g) {
                return Some(v);
            }
        }
        None
    }
    // Choose the slots closest to their limits as a small residual
    // problem. This affects only speed. Both outer sides are checked.
    fn isolate(&mut self, g: &[u64]) {
        self.middle = CORE.min(self.active.len());
        self.active
            .sort_unstable_by_key(|&t| self.load[t as usize].abs_diff(g[t as usize]));
        let (mid, rest) = self.active.split_at_mut(self.middle);
        rest.sort_unstable_by_key(|&t| self.load[t as usize] >= g[t as usize]);
        self.prefix = rest
            .iter()
            .take_while(|&&t| self.load[t as usize] < g[t as usize])
            .count();
        let n = mid.len() + self.prefix;
        self.active[..n].rotate_left(self.middle);
    }
    fn build(&mut self, keys: &[Burst], g: &[u64]) {
        self.rank = 0;
        self.load.fill(0);
        self.order.clear();
        self.ranks.clear();
        if self.middle > 0 {
            self.ranks.resize(1 << self.middle, 0);
        }
        let w = self.active.len();
        self.order.reserve(w * keys.len().div_ceil(BLOCK));
        for (i, block) in keys.chunks(BLOCK).enumerate() {
            let begin = self.order.len();
            self.order.extend_from_slice(&self.active);
            let order = &mut self.order[begin..];
            prioritize(
                order,
                self.prefix,
                self.middle,
                &self.load,
                g,
                ((i + 1) * BLOCK).min(keys.len()),
                keys.len(),
            );
            for k in block {
                let absorbed = absorb(k, &self.free);
                self.rank += absorbed as u64;
                if self.middle > 0 {
                    core_ranks::<true>(
                        &mut self.ranks,
                        &self.active,
                        self.prefix,
                        self.middle,
                        k,
                        k.total - absorbed,
                    );
                }
                allocate::<true>(&mut self.load, order, k, k.total - absorbed);
            }
        }
    }
    // Reorder a few blocks to transfer work from surplus to deficit. The
    // old allocation of every unchanged block is still exactly reproducible.
    fn refresh(&mut self, keys: &[Burst], g: &[u64]) {
        let b = self.cursor % keys.len().div_ceil(BLOCK);
        self.cursor = b + 1;
        let start = b * BLOCK;
        let end = keys.len().min(start + BLOCK);
        let w = self.active.len();
        let mut residual = [0u32; BLOCK];
        let order = &mut self.order[b * w..(b + 1) * w];
        for (k, left) in keys[start..end].iter().zip(&mut residual) {
            *left = k.total - absorb(k, &self.free);
            allocate::<false>(&mut self.load, order, k, *left);
        }
        prioritize(order, self.prefix, self.middle, &self.load, g, 1, 1);
        for (k, &left) in keys[start..end].iter().zip(&residual) {
            allocate::<true>(&mut self.load, order, k, left);
        }
    }
}

/// One scratch row for queue decisions. Keep its workspace, but rebuild
/// the allocation from the borrowed keys on every interval.
pub(super) struct ScratchRow(Row);

impl ScratchRow {
    pub(super) fn new(n: usize) -> Self {
        Self(Row::new(0, 0, n))
    }

    pub(super) fn maximum(
        &mut self,
        keys: &[Burst],
        inlet: &[u64],
        singleton: &[u64],
        start: usize,
        end: usize,
    ) -> Option<u64> {
        let row = &mut self.0;
        row.start = start;
        row.end = end;
        row.configure(inlet, singleton);
        row.build(keys, inlet);
        row.certified(inlet)
            .or_else(|| row.transfer_proof(keys, inlet))
    }
}

fn core_ranks<const ADD: bool>(
    ranks: &mut [u64],
    active: &[u16],
    prefix: usize,
    middle: usize,
    k: &Burst,
    left: u32,
) {
    let room = left.saturating_sub(absorb(k, &active[..prefix]));
    if room == 0 {
        return;
    }
    let mut contributions = [0u32; SUBSETS];
    for (mask, r) in ranks.iter_mut().enumerate().take(1 << middle).skip(1) {
        let t = active[prefix + mask.trailing_zeros() as usize] as usize;
        let amount = contributions[mask & (mask - 1)]
            .saturating_add(k.peaks[t])
            .min(room);
        contributions[mask] = amount;
        if ADD {
            *r += u64::from(amount);
        } else {
            *r -= u64::from(amount);
        }
    }
}
fn prioritize(
    order: &mut [u16],
    prefix: usize,
    middle: usize,
    load: &[u64],
    g: &[u64],
    done: usize,
    count: usize,
) {
    let score = |&t: &u16| {
        let i = t as usize;
        load[i] as i128 * count as i128 - g[i] as i128 * done as i128
    };
    let (a, b) = order.split_at_mut(prefix);
    a.sort_unstable_by_key(score);
    b[middle..].sort_unstable_by_key(score);
}
#[inline]
fn absorb(key: &Burst, free: &[u16]) -> u32 {
    let total: u64 = free.iter().map(|&t| key.peaks[t as usize] as u64).sum();
    total.min(key.total as u64) as u32
}
#[inline]
fn allocate<const ADD: bool>(load: &mut [u64], order: &[u16], k: &Burst, mut left: u32) {
    for &slot in order {
        if left == 0 {
            break;
        }
        let t = slot as usize;
        let a = left.min(k.peaks[t]);
        if ADD {
            load[t] += a as u64;
        } else {
            load[t] -= a as u64;
        }
        left -= a;
    }
}

impl IntervalBank {
    /// Compact mode. A row retains one slot permutation per 64 keys. Space beyond
    /// the input is O(rows * slots * (1 + keys/64)). Replacements take
    /// O(rows * slots) time. Worst-case solve can run a flow per row.
    /// Inclusive ranges. Call solve after constructing or changing the bank.
    pub fn new(
        keys: Vec<Burst>,
        inlet: Vec<u64>,
        ranges: &[(usize, usize)],
    ) -> Result<Self, Error> {
        Self::with_residual_budget(keys, inlet, ranges, 0)
    }
    /// Keep exact residual state for difficult intervals, within a caller
    /// supplied byte budget for additional retained payload. Zero disables
    /// promotion. This does not bound transient memory or solve time.
    /// A shared cut table may instead cover all queries with up to four
    /// bits for recent slots and exceptional keys combined. A wider edit
    /// can require a new table or a rebuild of all rows during solve. In compact
    /// mode promotion is attempted before an exact graph rebuild or on a
    /// second failed local repair at fixed limits, in input order.
    pub fn with_residual_budget(
        keys: Vec<Burst>,
        inlet: Vec<u64>,
        ranges: &[(usize, usize)],
        bytes: usize,
    ) -> Result<Self, Error> {
        let n = inlet.len();
        if !(1..=512).contains(&n)
            || keys.len() > i32::MAX as usize
            || keys.iter().any(|k| k.peaks.len() != n)
            || ranges.iter().any(|&(i, j)| i > j || j >= n)
        {
            return Err(Error::Shape);
        }
        let mut singleton = vec![0; n];
        for k in &keys {
            for (x, &p) in singleton.iter_mut().zip(&k.peaks) {
                *x += p.min(k.total) as u64;
            }
        }
        let local = local::Local::build(&keys, n, ranges, bytes);
        let mut rows = Vec::with_capacity(ranges.len());
        for &(i, j) in ranges {
            let mut row = Row::new(i, j, n);
            if local.is_none() {
                row.configure(&inlet, &singleton);
                row.build(&keys, &inlet);
            }
            rows.push(row);
        }
        Ok(Self {
            keys,
            inlet,
            singleton,
            rows,
            answers: vec![0; ranges.len()],
            stats: RepairStats::default(),
            dirty: true,
            budget: bytes,
            used: local.as_ref().map_or(0, |l| l.bytes()),
            local,
        })
    }
    /// Update this key's contribution. Leaving shared local mode requires
    /// a one-time rebuild from the raw keys.
    pub fn replace(&mut self, id: usize, key: Burst) -> Result<(), Error> {
        if id >= self.keys.len() || key.peaks.len() != self.inlet.len() {
            return Err(Error::Shape);
        }
        let old = &self.keys[id];
        for (t, x) in self.singleton.iter_mut().enumerate() {
            *x -= old.total.min(old.peaks[t]) as u64;
            *x += key.total.min(key.peaks[t]) as u64;
        }
        if let Some(local) = &mut self.local {
            local.replace(id, old, &key);
            self.keys[id] = key;
            self.dirty = true;
            return Ok(());
        }
        for row in &mut self.rows {
            if let Some(state) = &mut row.residual {
                state.replace(id, &key, &self.inlet);
                continue;
            }
            if let Some(mut frontier) = row.frontier.take() {
                frontier.replace(row, id, old, &key);
                row.frontier = Some(frontier);
            }
            row.replay::<false>(id, old);
            row.replay::<true>(id, &key);
        }
        self.keys[id] = key;
        self.dirty = true;
        Ok(())
    }
    /// Replace all slot limits without changing any keys.
    pub fn set_inlet(&mut self, g: &[u64]) -> Result<(), Error> {
        if g.len() != self.inlet.len() {
            return Err(Error::Shape);
        }
        // Repeated failures under different limits need not indicate a
        // fragile cut at fixed limits. Don't count them toward promotion.
        if self.budget > 0 {
            for r in &mut self.rows {
                let slots = r.start..=r.end;
                if self.inlet[slots.clone()] != g[slots] {
                    r.failed = false;
                    r.changed = r.residual.is_some();
                }
            }
        }
        self.inlet.copy_from_slice(g);
        self.dirty = true;
        Ok(())
    }
    /// Counts for the last evaluation of a dirty bank.
    pub fn stats(&self) -> RepairStats {
        self.stats
    }
    /// Retained bytes beyond input keys, excluding allocator overhead.
    pub fn table_bytes(&self) -> usize {
        self.used
            + size_of::<Self>()
            + self.rows.capacity() * size_of::<Row>()
            + (self.answers.capacity() + self.inlet.capacity() + self.singleton.capacity())
                * size_of::<u64>()
            + self
                .rows
                .iter()
                .map(|r| {
                    (r.load.capacity() + r.ranks.capacity()) * size_of::<u64>()
                        + (r.active.capacity() + r.free.capacity() + r.order.capacity())
                            * size_of::<u16>()
                })
                .sum::<usize>()
    }
    /// Number of cut membership bits in the shared local table, when in use.
    pub fn local_width(&self) -> Option<usize> {
        self.local
            .as_ref()
            .filter(|l| l.ready())
            .map(|l| l.distance)
    }
    /// Additional bytes reserved by the shared table or promoted intervals.
    pub fn residual_bytes(&self) -> usize {
        self.used
    }

    /// Recheck cached witnesses without a full rescan or flow. None
    /// means inconclusive. Never use stale maxima after an edit.
    pub fn try_solve(&mut self) -> Option<&[u64]> {
        if self.dirty {
            if let Some(local) = &self.local {
                if !local.ready() {
                    return None;
                }
                return Some(self.solve());
            }
            for (r, v) in self.rows.iter_mut().zip(&mut self.answers) {
                if let Some(state) = &r.residual {
                    *v = state.certified(&self.inlet)?;
                    r.changed = false;
                    continue;
                }
                if !r.valid_free(&self.inlet, &self.singleton) {
                    return None;
                }
                *v = match &r.frontier {
                    Some(state) => state.certified(r, &self.inlet)?,
                    None => r.certified(&self.inlet)?,
                };
            }
            self.stats = RepairStats::default();
            self.dirty = false;
        }
        Some(&self.answers)
    }
    /// Return exact interval maxima in input order. May invoke a full flow.
    pub fn solve(&mut self) -> &[u64] {
        if !self.dirty {
            return &self.answers;
        }
        self.stats = RepairStats::default();
        let g = &self.inlet;
        if self.local.as_ref().is_some_and(|l| !l.ready()) {
            // Only the state at a query boundary needs a feasible width.
            // A larger distance can cost fewer bits than separate keys.
            self.local = None;
            let ranges: Vec<_> = self.rows.iter().map(|r| (r.start, r.end)).collect();
            self.local = local::Local::build(&self.keys, g.len(), &ranges, self.budget);
            self.used = self.local.as_ref().map_or(0, |l| l.bytes());
            if self.local.is_none() {
                for r in &mut self.rows {
                    r.configure(g, &self.singleton);
                    r.build(&self.keys, g);
                    self.stats.rebuilt += 1;
                }
            }
        }
        if let Some(local) = &self.local {
            local.solve(
                &self.rows,
                &self.keys,
                g,
                &self.singleton,
                &mut self.answers,
            );
            self.dirty = false;
            return &self.answers;
        }
        for (r, value) in self.rows.iter_mut().zip(&mut self.answers) {
            if let Some(state) = &mut r.residual {
                let limit = if r.changed {
                    self.keys.len()
                } else {
                    usize::MAX
                };
                r.changed = false;
                if let Some(v) = state.repair(&self.keys, g, &mut self.stats.residual_paths, limit)
                {
                    *value = v;
                    continue;
                }
                // The partly repaired state cannot be reused. Rebuild the
                // compact allocation from current raw keys and limits.
                self.used -= Residual::bytes(self.keys.len(), r.end - r.start + 1).unwrap();
                r.residual = None;
                self.stats.retirements += 1;
                r.configure(g, &self.singleton);
                r.build(&self.keys, g);
                self.stats.rebuilt += 1;
            }
            if let Some(mut state) = r.frontier.take() {
                self.used -= state.bytes();
                if r.valid_free(g, &self.singleton)
                    && let Some(v) = state.repair(
                        r,
                        &self.keys,
                        g,
                        self.budget - self.used,
                        &mut self.stats.residual_paths,
                    )
                {
                    self.used += state.bytes();
                    r.frontier = Some(state);
                    *value = v;
                    continue;
                }
                self.stats.retirements += 1;
                // A failed sparse search should not repeatedly start
                // over when there is room for a full allocation.
                if r.valid_free(g, &self.singleton)
                    && let Some(v) =
                        r.promote_dense(&self.keys, g, self.budget, &mut self.used, &mut self.stats)
                {
                    *value = v;
                    continue;
                }
            }
            if !r.valid_free(g, &self.singleton) {
                r.demote(g, &self.singleton);
                r.build(&self.keys, g);
                self.stats.rebuilt += 1;
            }
            if let Some(v) = r.certified(g) {
                *value = v;
                continue;
            }
            for _ in 0..self.keys.len().div_ceil(BLOCK).min(8) {
                r.refresh(&self.keys, g);
                self.stats.refreshed_blocks += 1;
                if r.certified(g).is_some() {
                    break;
                }
            }
            if let Some(v) = r.certified(g) {
                *value = v;
                continue;
            }
            if let Some(v) = r.transfer_proof(&self.keys, g) {
                *value = v;
                continue;
            }
            if r.failed
                && self.budget > self.used
                && let Some(v) =
                    r.promote(&self.keys, g, self.budget, &mut self.used, &mut self.stats)
            {
                *value = v;
                continue;
            }
            r.failed = true;
            // A proposed new cut is only a hint. Rebuild both sides and
            // check feasibility of its witness before trusting it.
            r.middle = 0;
            r.active
                .sort_unstable_by_key(|&t| r.load[t as usize] >= g[t as usize]);
            r.prefix = r
                .active
                .iter()
                .take_while(|&&t| r.load[t as usize] < g[t as usize])
                .count();
            r.build(&self.keys, g);
            self.stats.rebuilt += 1;
            if let Some(v) = r.certified(g) {
                *value = v;
                continue;
            }
            if let Some(v) = r.transfer_proof(&self.keys, g) {
                *value = v;
                continue;
            }
            // An inlet shock can invalidate the entire old ordering. A
            // single group can adapt across the old cut in that case.
            if r.prefix > 0 && r.prefix < r.active.len() {
                r.prefix = 0;
                r.build(&self.keys, g);
                self.stats.rebuilt += 1;
                if let Some(v) = r.certified(g).or_else(|| r.transfer_proof(&self.keys, g)) {
                    *value = v;
                    continue;
                }
            }
            r.isolate(g);
            r.build(&self.keys, g);
            self.stats.rebuilt += 1;
            if let Some(v) = r.certified(g).or_else(|| r.transfer_proof(&self.keys, g)) {
                *value = v;
                continue;
            }
            if self.budget > self.used
                && let Some(v) =
                    r.promote(&self.keys, g, self.budget, &mut self.used, &mut self.stats)
            {
                *value = v;
                continue;
            }
            self.stats.flows += 1;
            let mut flow = Flow::new(&self.keys, g.len(), r.start);
            *value = flow.extend(&self.keys, g, r.end);
            let side = |t: u16| flow.rank_side(self.keys.len(), t as usize, g);
            r.middle = 0;
            r.active.sort_unstable_by_key(|&t| !side(t));
            r.prefix = r.active.iter().take_while(|&&t| side(t)).count();
            r.build(&self.keys, g);
            self.stats.rebuilt += 1;
        }
        self.dirty = false;
        &self.answers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unfinished_repair_restarts_from_raw_inputs() {
        let keys = vec![
            Burst {
                total: 3,
                peaks: vec![3, 1, 1, 1]
            };
            64
        ];
        let mut bank = IntervalBank::new(keys, vec![192, 64, 64, 64], &[(0, 3)]).unwrap();
        bank.budget = 1 << 20;
        assert_eq!(
            bank.rows[0].promote_dense(
                &bank.keys,
                &bank.inlet,
                bank.budget,
                &mut bank.used,
                &mut bank.stats
            ),
            Some(192)
        );
        // Every key starts with three units on the first slot. Each
        // path can move only one unit, so 64 paths cannot complete.
        bank.set_inlet(&[0, 64, 64, 64]).unwrap();
        assert_eq!(bank.solve(), &[192]);
        assert_eq!(bank.stats().residual_paths, 64);
        assert_eq!(bank.stats().retirements, 1);
        assert_eq!(bank.residual_bytes(), 0);
        bank.replace(
            0,
            Burst {
                total: 1,
                peaks: vec![1; 4],
            },
        )
        .unwrap();
        assert_eq!(bank.solve(), &[190]);
    }

    #[test]
    fn sparse_to_dense_retains_the_exact_value() {
        let keys = vec![
            Burst {
                total: 1,
                peaks: vec![1, 1]
            };
            4609
        ];
        let mut bank = IntervalBank::new(keys, vec![3900, 500], &[(0, 1)]).unwrap();
        bank.budget = 1 << 20;
        let r = &mut bank.rows[0];
        // Choose a valid initial order with all work in the first slot.
        for order in r.order.as_chunks_mut::<2>().0 {
            order.copy_from_slice(&[0, 1]);
        }
        r.load.copy_from_slice(&[4609, 0]);
        assert_eq!(
            r.promote(
                &bank.keys,
                &bank.inlet,
                bank.budget,
                &mut bank.used,
                &mut bank.stats
            ),
            Some(4400)
        );
        assert!(r.frontier.is_some());
        assert_eq!(bank.solve(), &[4400]);
        bank.replace(
            1,
            Burst {
                total: 0,
                peaks: vec![0, 0],
            },
        )
        .unwrap();
        bank.set_inlet(&[100, 4600]).unwrap();
        assert_eq!(bank.solve(), &[4608]);
        assert!(bank.rows[0].residual.is_some());
        assert!(bank.residual_bytes() <= bank.budget);
        bank.set_inlet(&[4608, 0]).unwrap();
        assert_eq!(bank.solve(), &[4608]);
    }
}
