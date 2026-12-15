//! Join small outgoing and incoming sets by conservation of work.
//! One column is a server's final membership. A disjoint cover coordinates
//! simultaneous moves without any requirement on intermediate placements.
use super::{Burst, Error, Packing, Plan, Queue, Safety, Snapshot};
use crate::traffic::SearchOutcome;

impl Snapshot {
    /// Run the ordinary planner first. Only an unresolved positive-round
    /// search tries a second, bounded exchange neighborhood. Each site
    /// may send and receive up to three keys, from any origins. A miss
    /// remains unresolved. This opt-in call can add work and memory.
    pub fn search_safe_with_exchanges(
        &self,
        b: &[Burst],
        g: &[u64],
        q: &[Queue],
        r: u64,
        rounds: usize,
    ) -> Result<SearchOutcome, Error> {
        let result = self.search_safe_outcome(b, g, q, r, rounds)?;
        if rounds == 0 || result != SearchOutcome::Unresolved {
            return Ok(result);
        }
        if !(2..=32).contains(&q.len()) || g.len() > 128 {
            return Ok(result);
        }
        // Idle keys cannot change any queue or capacity. Leave them at
        // home. Order live keys by their profiles before imposing limits.
        let mut ids = Vec::new();
        for (i, (key, burst)) in self.keys.iter().zip(b).enumerate() {
            let peak = crate::traffic::reduction::activity(key, burst, g, r);
            if peak > 0 {
                ids.push((peak, i));
                if ids.len() > 128 {
                    return Ok(result);
                }
            }
        }
        ids.sort_by_key(|&(peak, i)| {
            let k = &self.keys[i];
            std::cmp::Reverse((
                peak,
                &k.work,
                &b[i].peaks,
                b[i].total,
                k.weight,
                k.pinned,
                k.owner,
            ))
        });
        let (active, rows) = self.subset(b, &ids);
        if let Some(candidate) = propose(&active, &rows, g, q, r, rounds)? {
            let plan = self.restore(candidate, &ids);
            if self.verify(&plan.owners)? != plan.moved
                || self.certify_map(&plan.owners, b, g, q, r, true)? != Safety::Through(r)
            {
                return Err(Error::InvalidMap);
            }
            return Ok(SearchOutcome::Feasible(plan));
        }
        Ok(result)
    }
}

// Mix all bits before reducing the index. Low bits alone collapse
// on byte counts expressed in large, aligned units. Collisions only
// add candidates since we check actual work before accepting a row.
fn bucket(q: u64) -> u16 {
    (q.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 48) as u16
}

// Sparse sets are padded with a sentinel. At most 128 keys means that
// even the three-key index fits in 6 MiB at 16 bytes per sorted entry.
type Group = [u8; 3];
const END: u8 = u8::MAX;
fn members(group: Group) -> impl Iterator<Item = usize> {
    group.into_iter().take_while(|&i| i != END).map(usize::from)
}

fn groups(ids: &[u8], depth: usize, mut emit: impl FnMut(Group)) {
    emit([END; 3]);
    for (i, &a) in ids.iter().enumerate() {
        emit([a, END, END]);
        for (j, &b) in ids[..i].iter().enumerate() {
            emit([a, b, END]);
            if depth == 3 {
                for &c in &ids[..j] {
                    emit([a, b, c]);
                }
            }
        }
    }
}

struct Window {
    upper: Vec<Vec<u64>>,
    slack: Vec<u64>,
    axes: Vec<usize>,
    checks: Vec<usize>,
}

impl Window {
    fn new(z: &Packing, depth: usize) -> Option<Self> {
        let mut upper = z.p.capacity.clone();
        let mut slack = vec![0; z.g.len()];
        for (t, gap) in slack.iter_mut().enumerate() {
            let total: u64 = z.p.keys.iter().map(|k| u64::from(k.work[t])).sum();
            for (s, row) in upper.iter_mut().enumerate() {
                // Even if the d largest movable peaks depart, the other
                // residents can still burst in this slot. Charging that
                // trace is necessary within this neighborhood only.
                let mut sum = 0u64;
                let mut top = [0; 3];
                for (k, b) in z.p.keys.iter().zip(z.b).filter(|(k, _)| k.owner == s) {
                    let mut x = u64::from(b.total.min(b.peaks[t]));
                    sum += x;
                    if !k.pinned && u64::from(k.weight) <= z.p.budget {
                        for v in &mut top[..depth] {
                            if x > *v {
                                std::mem::swap(v, &mut x);
                            }
                        }
                    }
                }
                let extra = (sum - top.iter().sum::<u64>()).min(z.r).min(z.g[t]);
                let q = &z.q[s];
                let available = u128::from(q.service[t]) + u128::from(q.limit);
                let debt = if t == 0 { q.initial } else { 0 };
                let cap = available.checked_sub(u128::from(debt) + u128::from(extra))?;
                row[t] = row[t].min(cap.min(u128::from(total)) as u64);
                *gap += row[t];
            }
            *gap = gap.checked_sub(total)?;
        }
        // Pivoted Gram-Schmidt favors tight slots with distinct demand
        // profiles. Rounding here affects only which axes we index.
        let mut vectors: Vec<Vec<_>> = slack
            .iter()
            .enumerate()
            .map(|(t, &s)| {
                z.p.keys
                    .iter()
                    .map(|k| f64::from(k.work[t]) / (s + 1) as f64)
                    .collect()
            })
            .collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let mut axes = Vec::new();
        for _ in 0..4 {
            let (j, norm) = vectors
                .iter()
                .enumerate()
                .map(|(i, v)| (i, dot(v, v)))
                .max_by(|a, b| a.1.total_cmp(&b.1))?;
            if norm <= f64::EPSILON {
                break;
            }
            axes.push(j);
            let v = std::mem::take(&mut vectors[j]);
            for w in &mut vectors {
                let ratio = dot(&v, w) / norm;
                for (x, y) in w.iter_mut().zip(&v) {
                    *x -= ratio * y;
                }
            }
        }
        // A repeated high-volume slot can be a poor discriminator.
        // Probe diverse slots first, including those outside the index.
        let mut checks: Vec<_> = (0..slack.len()).collect();
        checks.sort_by_cached_key(|&t| {
            let mut values: Vec<_> = z.p.keys.iter().map(|k| k.work[t]).collect();
            values.sort_unstable();
            values.dedup();
            std::cmp::Reverse(values.len())
        });
        Some(Self {
            upper,
            slack,
            axes,
            checks,
        })
    }
}

#[derive(Clone, Copy)]
struct Column {
    cost: u64,
    residents: u128,
}

struct Menu {
    site: usize,
    entries: Vec<Column>,
    suffix: u128,
    lower: u64,
}

struct Cover {
    last: usize,
    home: u128,
    depth: u32,
    scratch: Vec<usize>,
    remaining: usize,
    cutoff: u64,
    winner: Vec<u128>,
}

impl Cover {
    fn visit(
        &mut self,
        z: &mut Packing,
        menus: &[Menu],
        missing: u128,
        paid: u64,
        chosen: &mut [u128],
    ) -> Result<(), Error> {
        let mut leaving = self.home & !missing;
        let forced = missing & !self.home & !menus.first().map_or(0, |m| m.suffix);
        if leaving.count_ones() > self.depth || forced.count_ones() > self.depth {
            return Ok(());
        }
        // Only free keys can occur as arrivals elsewhere, so pinned
        // members of the omitted site cannot have left.
        let mut bound = paid;
        while leaving != 0 {
            bound += u64::from(z.p.keys[leaving.trailing_zeros() as usize].weight);
            leaving &= leaving - 1;
        }
        if bound >= self.cutoff {
            return Ok(());
        }
        let Some((menu, rest)) = menus.split_first() else {
            self.scratch.clear();
            let mut mask = missing;
            while mask != 0 {
                self.scratch.push(mask.trailing_zeros() as usize);
                mask &= mask - 1;
            }
            if z.fits(self.last, &self.scratch)? {
                chosen[self.last] = missing;
                self.winner.copy_from_slice(chosen);
                self.cutoff = bound;
            }
            return Ok(());
        };
        for row in &menu.entries {
            if self.remaining == 0 || z.fuel == 0 || bound + row.cost + menu.lower >= self.cutoff {
                break;
            }
            self.remaining -= 1;
            if row.residents & missing == row.residents {
                chosen[menu.site] = row.residents;
                self.visit(z, rest, missing ^ row.residents, paid + row.cost, chosen)?;
            }
        }
        Ok(())
    }
}

fn propose(
    p: &Snapshot,
    b: &[Burst],
    g: &[u64],
    q: &[Queue],
    r: u64,
    rounds: usize,
) -> Result<Option<Plan>, Error> {
    let n = p.keys.len();
    if !(2..=128).contains(&n) || !(2..=32).contains(&q.len()) || g.len() > 128 || rounds == 0 {
        return Ok(None);
    }
    let free: Vec<u8> = p
        .keys
        .iter()
        .enumerate()
        .filter_map(|(i, k)| (!k.pinned && u64::from(k.weight) <= p.budget).then_some(i as u8))
        .collect();
    let mut z = Packing {
        p,
        b,
        g,
        q,
        r,
        owners: Vec::new(),
        room: Vec::new(),
        fuel: rounds.saturating_mul(16).min((1 << 20) / g.len()),
        base: vec![0; g.len()],
        extra: vec![0; g.len()],
    };
    let allowance = z.fuel;
    for depth in [2, 3] {
        // Keep work available for triples if pairs are inconclusive.
        z.fuel = if depth == 2 {
            allowance.div_ceil(2)
        } else {
            z.fuel + allowance / 2
        };
        let f = free.len();
        let pairs = f * f.saturating_sub(1) / 2;
        let count = 1
            + f
            + pairs
            + if depth == 3 {
                pairs * f.saturating_sub(2) / 3
            } else {
                0
            };
        if count > rounds.saturating_mul(256) || z.fuel == 0 {
            break;
        }
        if let Some(window) = Window::new(&z, depth)
            && let Some(plan) = window.join(&mut z, &free, depth, count, rounds)?
        {
            return Ok(Some(plan));
        }
    }
    Ok(None)
}

impl Window {
    fn join(
        &self,
        z: &mut Packing,
        free: &[u8],
        depth: usize,
        count: usize,
        rounds: usize,
    ) -> Result<Option<Plan>, Error> {
        let p = z.p;
        let mut pool = Vec::with_capacity(count);
        let work = |a: Group, t: usize| {
            members(a)
                .map(|i| u64::from(p.keys[i].work[t]))
                .sum::<u64>()
        };
        groups(free, depth, |a| {
            let mut code = [0u16; 4];
            for (&t, x) in self.axes.iter().zip(&mut code) {
                *x = bucket(work(a, t) / (self.slack[t] + 1));
            }
            pool.push((code, a));
        });
        pool.sort_unstable();
        let mut menus = Vec::new();
        let mut probes = rounds.saturating_mul(1024).min(1 << 22);
        let mut scratch = Vec::with_capacity(p.keys.len());
        let mut base = vec![0; z.g.len()];
        let mut out = Vec::new();
        // The last membership is the complement of all the others.
        // Eliminate the largest outgoing subset enumeration entirely.
        let mut counts = vec![0; z.q.len()];
        for &i in free {
            counts[p.keys[i as usize].owner] += 1;
        }
        let last = (0..counts.len()).max_by_key(|&s| counts[s]).unwrap();
        let mut home = 0;
        let mut room = vec![0; z.g.len()];
        for (s, cap) in self.upper.iter().enumerate() {
            let mut origin = 0u128;
            base.fill(0);
            for (i, k) in p.keys.iter().enumerate().filter(|(_, k)| k.owner == s) {
                origin |= 1 << i;
                for (v, &x) in base.iter_mut().zip(&k.work) {
                    *v += u64::from(x);
                }
            }
            if s == last {
                home = origin;
                continue;
            }
            let ids: Vec<_> = free
                .iter()
                .copied()
                .filter(|&i| p.keys[i as usize].owner == s)
                .collect();
            out.clear();
            groups(&ids, depth, |a| out.push(a));
            // Share remaining checks across remaining menus, including
            // the implicit last site which must still be verified.
            let left = z.q.len() - menus.len();
            let reserve = z.fuel - z.fuel.div_ceil(left);
            let mut entries = Vec::new();
            'departure: for &a in &out {
                if probes == 0 || z.fuel <= reserve || entries.len() >= 4096 {
                    break;
                }
                probes -= 1;
                let mut kept = origin;
                let mut cost = 0;
                for i in members(a) {
                    kept ^= 1 << i;
                    cost += u64::from(p.keys[i].weight);
                }
                if cost > p.budget {
                    continue;
                }
                // Conservation forces 0 <= cap - (kept + arrivals) <=
                // slack. An integer interval of this width intersects at
                // most two buckets of size slack+1, even at zero slack.
                let mut codes = [[0u16; 4]; 16];
                let mut len = 1;
                for (axis, &t) in self.axes.iter().enumerate() {
                    let Some(high) = cap[t].checked_sub(base[t] - work(a, t)) else {
                        continue 'departure;
                    };
                    let d = self.slack[t] + 1;
                    let low = high.saturating_sub(self.slack[t]) / d;
                    let high = high / d;
                    for j in 0..len {
                        codes[j][axis] = bucket(low);
                        if high != low {
                            codes[j + len] = codes[j];
                            codes[j + len][axis] = bucket(high);
                        }
                    }
                    if high != low {
                        len *= 2;
                    }
                }
                for &t in &self.checks {
                    let Some(high) = cap[t].checked_sub(base[t] - work(a, t)) else {
                        continue 'departure;
                    };
                    room[t] = high;
                }
                for &code in &codes[..len] {
                    let start = pool.partition_point(|x| x.0 < code);
                    for &(bucket, incoming) in &pool[start..] {
                        if bucket != code {
                            break;
                        }
                        if probes == 0 || z.fuel <= reserve || entries.len() >= 4096 {
                            break 'departure;
                        }
                        probes -= 1;
                        let arrivals = members(incoming).fold(0u128, |mask, i| mask | (1 << i));
                        if arrivals & origin != 0 {
                            continue;
                        }
                        if self.checks.iter().any(|&t| {
                            let x = work(incoming, t);
                            x > room[t] || room[t] - x > self.slack[t]
                        }) {
                            continue;
                        }
                        let residents = arrivals | kept;
                        scratch.clear();
                        let mut mask = residents;
                        while mask != 0 {
                            scratch.push(mask.trailing_zeros() as usize);
                            mask &= mask - 1;
                        }
                        if z.fits(s, &scratch)? {
                            entries.push(Column { cost, residents });
                        }
                    }
                }
            }
            if entries.is_empty() {
                return Ok(None);
            }
            entries.sort_unstable_by_key(|c| (c.cost, c.residents));
            menus.push(Menu {
                site: s,
                entries,
                suffix: 0,
                lower: 0,
            });
        }
        menus.sort_unstable_by_key(|m| m.entries.len());
        let (mut suffix, mut lower) = (0, 0);
        for menu in menus.iter_mut().rev() {
            for c in &menu.entries {
                suffix |= c.residents;
            }
            menu.suffix = suffix;
            menu.lower = lower;
            lower += menu.entries[0].cost;
        }
        let mut search = Cover {
            last,
            home,
            depth: depth as u32,
            scratch,
            remaining: rounds.saturating_mul(256).min(1 << 20),
            cutoff: p.budget.saturating_add(1),
            winner: vec![0; z.q.len()],
        };
        let all = u128::MAX >> (128 - p.keys.len());
        search.visit(z, &menus, all, 0, &mut vec![0; z.q.len()])?;
        if search.cutoff == p.budget.saturating_add(1) {
            return Ok(None);
        }
        let mut owners = vec![0; p.keys.len()];
        for (s, &row) in search.winner.iter().enumerate() {
            let mut mask = row;
            while mask != 0 {
                owners[mask.trailing_zeros() as usize] = s;
                mask &= mask - 1;
            }
        }
        Ok(Some(Plan {
            owners,
            moved: search.cutoff,
        }))
    }
}

#[cfg(test)]
mod tests;
