//! One channel, e.g. a server or changed keys. Zero peaks mask excluded cells.
//! The inlet is global. Each interval is tested against its own worst trace.
use super::{Error, Queue, Safety};
mod decision;

#[derive(Clone, Copy, PartialEq)]
enum Query {
    Exact,
    Bounded,
    Queue,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Burst {
    pub total: u32,
    pub peaks: Vec<u32>,
}

/// Per-channel data. No flow is retained between batches of edits.
pub struct BurstIndex {
    keys: Vec<Burst>,
    n: usize,
    diff: Vec<i64>,
    spread: Vec<i128>,
}

#[derive(Debug)]
pub struct Certificates {
    n: usize,
    values: Vec<u64>,
    /// Number of intervals requiring flow search.
    pub searches: usize,
    /// Number of distinct starts requiring flow search.
    pub graphs: usize,
}

impl Certificates {
    /// Exact maximum extra work in an inclusive interval. A separate horizon
    /// budget R clips this value to min(R, maximum).
    pub fn maximum(&self, start: usize, end: usize) -> Option<u64> {
        (start <= end && end < self.n).then(|| self.values[start * self.n + end])
    }

    /// Largest safe budget through 'requested' for end-of-slot backlog.
    /// None means that even zero extra work violates the queue limit.
    pub fn safe_through(
        &self,
        base: &[u64],
        service: &[u64],
        initial: u64,
        limit: u64,
        requested: u64,
    ) -> Result<Option<u64>, Error> {
        if base.len() != self.n || service.len() != self.n {
            return Err(Error::Shape);
        }
        let mut safe = requested;
        for i in 0..self.n {
            let mut slack = i128::from(limit) - if i == 0 { i128::from(initial) } else { 0 };
            for j in i..self.n {
                slack += i128::from(service[j]) - i128::from(base[j]);
                if slack < 0 {
                    return Ok(None);
                }
                if i128::from(self.values[i * self.n + j]) > slack {
                    safe = safe.min(slack as u64);
                }
            }
        }
        Ok(Some(safe))
    }
    pub fn table_bytes(&self) -> usize {
        self.values.capacity() * size_of::<u64>()
    }
}

impl BurstIndex {
    /// At most 512 slots and 2^31-1 keys. This bounds sums and residual path depth.
    pub fn new(n: usize, keys: Vec<Burst>) -> Result<Self, Error> {
        if !(1..=512).contains(&n)
            || keys.len() > i32::MAX as usize
            || keys.iter().any(|x| x.peaks.len() != n)
        {
            return Err(Error::Shape);
        }
        let mut diff = vec![0; n * n];
        let mut spread = vec![0; n];
        for key in &keys {
            add(&mut diff, &mut spread, key, 1);
        }
        Ok(Self {
            keys,
            n,
            diff,
            spread,
        })
    }
    /// Retained index beyond the input keys. Excludes results and temporary workspace.
    pub fn table_bytes(&self) -> usize {
        self.diff.capacity() * size_of::<i64>() + self.spread.capacity() * size_of::<i128>()
    }

    /// Update a single key in linear time in the number of slots.
    pub fn replace(&mut self, id: usize, key: Burst) -> Result<(), Error> {
        if id >= self.keys.len() || key.peaks.len() != self.n {
            return Err(Error::Shape);
        }
        add(&mut self.diff, &mut self.spread, &self.keys[id], -1);
        add(&mut self.diff, &mut self.spread, &key, 1);
        self.keys[id] = key;
        Ok(())
    }

    /// Maximum-flow witness by key on an inclusive interval. Source arcs
    /// only exist for nonzero allowances, so use their destination IDs.
    pub(super) fn allocation(&self, inlet: &[u64], start: usize, end: usize) -> Vec<u32> {
        let mut flow = Flow::new(&self.keys, self.n, start);
        flow.extend(&self.keys, inlet, end);
        let mut allocated = vec![0; self.keys.len()];
        for &e in &flow.adj[0] {
            let k = flow.edges[e].to - 2;
            allocated[k] = self.keys[k].total - flow.edges[e].cap as u32;
        }
        allocated
    }

    /// Certify all nonempty intervals. Work in the fast path is quadratic in
    /// slots regardless of the number of keys. Unresolved rows use exact flow.
    pub fn certify(&self, inlet: &[u64]) -> Result<Certificates, Error> {
        self.solve(inlet, Query::Exact, |_, _, _, _, _| {})
            .map(|v| v.expect("unlimited exact search"))
    }

    /// Bounded alternative taking O(slots²) time and workspace. None means
    /// an interval requires additional work. Never treat it as approval.
    pub fn try_certify(&self, inlet: &[u64]) -> Result<Option<Certificates>, Error> {
        self.solve(inlet, Query::Bounded, |_, _, _, _, _| {})
    }

    /// Compute just the queue budget in O(slots²) after edits. Interval
    /// bounds may disagree if both produce the same limiting budget.
    pub fn try_safe_through(
        &self,
        inlet: &[u64],
        base: &[u64],
        q: &Queue,
        requested: u64,
    ) -> Result<Safety, Error> {
        Ok(match self.safe_bounds(inlet, base, q, requested)? {
            None => Safety::NominalViolation,
            Some((low, high)) if low == high => Safety::Through(low),
            Some(_) => Safety::Unresolved,
        })
    }

    // Bounds on the safe budget, not on the maximum extra work.
    // A negative nominal slack rules out even a zero request.
    pub(super) fn safe_bounds(
        &self,
        inlet: &[u64],
        base: &[u64],
        q: &Queue,
        requested: u64,
    ) -> Result<Option<(u64, u64)>, Error> {
        if base.len() != self.n || q.service.len() != self.n {
            return Err(Error::Shape);
        }
        let (mut safe, mut possible) = (requested, requested);
        let mut nominal = true;
        let mut slack = 0i128;
        self.solve(inlet, Query::Queue, |i, j, lower, upper, _| {
            if i == j {
                slack = i128::from(q.limit) - if i == 0 { i128::from(q.initial) } else { 0 };
            }
            slack += i128::from(q.service[j]) - i128::from(base[j]);
            if slack < 0 {
                nominal = false;
                return;
            }
            if i128::from(upper) > slack {
                safe = safe.min(slack as u64);
            }
            if i128::from(lower) > slack {
                possible = possible.min(slack as u64);
            }
        })?;
        Ok(nominal.then_some((safe, possible)))
    }

    fn solve(
        &self,
        inlet: &[u64],
        query: Query,
        mut bounds: impl FnMut(usize, usize, u64, u64, u64),
    ) -> Result<Option<Certificates>, Error> {
        let n = self.n;
        if inlet.len() != n {
            return Err(Error::Shape);
        }
        let mut rank = vec![0u64; n * n];
        let mut column = vec![0i64; n];
        for i in 0..n {
            let mut sum = 0;
            for (j, x) in column.iter_mut().enumerate().skip(i) {
                *x += self.diff[i * n + j];
                sum += *x as u64;
                rank[i * n + j] = sum;
            }
        }
        // Each marginal sequence is an attainable allocation before inlet clipping.
        // Clip the inlet itself by the singleton rank without changing any answer.
        let cap: Vec<_> = (0..n).map(|j| inlet[j].min(rank[j * n + j])).collect();
        let mut values = vec![0u64; n * n];
        let mut lows = if query == Query::Queue {
            vec![0u64; n * n]
        } else {
            Vec::new()
        };
        // Restrict a single feasible fractional allocation to any interval.
        // Integral flow capacities allow rounding its total UP.
        let spread: Vec<_> = self
            .spread
            .iter()
            .zip(&cap)
            .map(|(&x, &g)| x.min(i128::from(g) << 32))
            .collect();

        let mut reverse = vec![0; n];
        let mut searches = 0;
        let mut graphs = 0;
        for i in (0..n).rev() {
            let mut forward = 0;
            let mut witness = 0i128;
            let mut flow = None;
            for j in i..n {
                let a = i * n + j;
                let r = rank[a];
                let mut upper = if i == j { cap[i] } else { r };
                let mut lo = 0;
                if j > i {
                    // Flow into a set of sinks is submodular. Adjacent
                    // intervals overlap except when the middle is empty
                    // (stored as zero below the diagonal).
                    let lower_table = if query == Query::Queue {
                        &lows
                    } else {
                        &values
                    };
                    // The intersection is subtracted, so only a LOWER bound is valid here.
                    upper = upper
                        .min(values[a - 1] + values[a + n] - lower_table[a + n - 1])
                        .min(values[a - 1] + cap[j])
                        .min(values[a + n] + cap[i]);
                    lo = lower_table[a - 1].max(lower_table[a + n]);
                }
                forward += cap[j].min(r - if j == i { 0 } else { rank[a - 1] });
                reverse[j] += cap[i].min(r - if j == i { 0 } else { rank[a + n] });
                witness += spread[j];
                let attainable = ((witness + ((1i128 << 32) - 1)) >> 32) as u64;
                let lower = lo.max(forward).max(reverse[j]).max(attainable);
                values[a] = upper;
                debug_assert!(lower <= upper);
                if query == Query::Queue {
                    lows[a] = lower;
                    bounds(i, j, lower, upper, r);
                    continue;
                }
                // Reuse one residual graph for this start, appending skipped slots lazily.
                if lower < upper {
                    if query == Query::Bounded {
                        return Ok(None);
                    }
                    searches += 1;
                    let f = flow.get_or_insert_with(|| {
                        graphs += 1;
                        Flow::new(&self.keys, n, i)
                    });
                    values[a] = f.extend(&self.keys, &cap, j);
                    debug_assert!(values[a] >= lower && values[a] <= upper);
                }
            }
        }
        if query == Query::Queue {
            return Ok(None);
        }
        Ok(Some(Certificates {
            n,
            values,
            searches,
            graphs,
        }))
    }
}

// Column t holds differences (along starts i) of the last-slot marginal.
// Each start exhausts its allowance once. Remaining starts receive the full
// peak, so one suffix addition suffices for all of them.
fn add(diff: &mut [i64], spread: &mut [i128], key: &Burst, sign: i64) {
    let b = i64::from(key.total);
    if b == 0 {
        return;
    }
    let n = key.peaks.len();
    // Fixed-point scale rounds down, so this allocation never exceeds a key budget.
    let total: u64 = key.peaks.iter().map(|&p| u64::from(p)).sum();
    let factor = ((b as u64) << 32) / total.max(b as u64);
    let (mut left, mut sum) = (0, 0);
    for (t, &peak) in key.peaks.iter().enumerate() {
        let p = i64::from(peak);
        spread[t] += i128::from(sign) * i128::from(factor * u64::from(peak));
        sum += p;
        while sum >= b {
            let v = sign * (b - (sum - p));
            diff[left * n + t] += v;
            if left < t {
                diff[(left + 1) * n + t] -= v;
            }
            sum -= i64::from(key.peaks[left]);
            left += 1;
        }
        if left <= t {
            diff[left * n + t] += sign * p;
        }
    }
}

// Dinic with a reusable residual graph for one left endpoint.
struct Edge {
    to: usize,
    cap: u64,
}
pub(super) struct Flow {
    edges: Vec<Edge>,
    adj: Vec<Vec<usize>>,
    level: Vec<usize>,
    cursor: Vec<usize>,
    queue: Vec<usize>,
    next: usize,
    value: u64,
}
impl Flow {
    pub(super) fn new(keys: &[Burst], n: usize, start: usize) -> Self {
        let count = keys.len() + n + 2;
        let mut f = Self {
            edges: Vec::new(),
            adj: vec![vec![]; count],
            level: vec![0; count],
            cursor: vec![0; count],
            queue: Vec::with_capacity(count),
            next: start,
            value: 0,
        };
        for (k, x) in keys.iter().enumerate() {
            f.link(0, k + 2, x.total.into());
        }
        f
    }
    fn link(&mut self, u: usize, v: usize, c: u64) {
        if c == 0 {
            return;
        }
        self.adj[u].push(self.edges.len());
        self.edges.push(Edge { to: v, cap: c });
        self.adj[v].push(self.edges.len());
        self.edges.push(Edge { to: u, cap: 0 });
    }
    fn levels(&mut self) -> bool {
        self.queue.clear();
        self.level.fill(usize::MAX);
        self.level[0] = 0;
        self.queue.push(0);
        let mut i = 0;
        while i < self.queue.len() {
            let u = self.queue[i];
            i += 1;
            for &e in &self.adj[u] {
                let Edge { to, cap } = self.edges[e];
                if cap > 0 && self.level[to] == usize::MAX {
                    self.level[to] = self.level[u] + 1;
                    self.queue.push(to);
                }
            }
        }
        self.level[1] != usize::MAX
    }
    fn push(&mut self, u: usize, w: u64) -> u64 {
        if u == 1 {
            return w;
        }
        while self.cursor[u] < self.adj[u].len() {
            let e = self.adj[u][self.cursor[u]];
            let Edge { to, cap } = self.edges[e];
            if cap > 0 && self.level[to] == self.level[u] + 1 {
                let d = self.push(to, w.min(cap));
                if d > 0 {
                    self.edges[e].cap -= d;
                    self.edges[e ^ 1].cap += d;
                    return d;
                }
            }
            self.cursor[u] += 1;
        }
        0
    }
    // Zero-capacity slots had all incoming arcs omitted in extend.
    // Put them on the source side at zero cost in the original graph.
    pub(super) fn rank_side(&self, nkeys: usize, t: usize, cap: &[u64]) -> bool {
        cap[t] > 0 && self.level[nkeys + 2 + t] == usize::MAX
    }
    pub(super) fn extend(&mut self, keys: &[Burst], cap: &[u64], end: usize) -> u64 {
        while self.next <= end {
            let t = self.next;
            let v = keys.len() + 2 + t;
            self.link(v, 1, cap[t]);
            if cap[t] > 0 {
                for (k, x) in keys.iter().enumerate() {
                    if x.total > 0 {
                        self.link(k + 2, v, x.peaks[t].into());
                    }
                }
            }
            self.next += 1;
        }
        while self.levels() {
            self.cursor.fill(0);
            loop {
                let d = self.push(0, u64::MAX);
                if d == 0 {
                    break;
                }
                self.value += d;
            }
        }
        self.value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn omitted_slot_has_zero_cut_price() {
        let keys = [Burst {
            total: 5,
            peaks: vec![5, 5],
        }];
        let g = [0, 1];
        let mut f = Flow::new(&keys, g.len(), 0);
        assert_eq!(f.extend(&keys, &g, 1), 1);
        let cost: u64 = (0..2)
            .map(|t| if f.rank_side(1, t, &g) { 5 } else { g[t] })
            .sum();
        assert_eq!(cost, 1);
    }
}
