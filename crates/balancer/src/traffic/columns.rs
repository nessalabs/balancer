//! Short horizons. A column lists departures from one server, with no arrivals
//! yet. After some destinations are fixed, each server chooses its cheapest
//! remaining column that can also take its fixed arrivals. Their costs add to a
//! lower bound within these menus, since every moved key has just one origin.
//! Branch on a selected departure with no destination yet, including staying.
//! A restricted menu or interrupted tree can miss a solution.
use super::{Burst, Error, Plan, Queue, Snapshot};

const SLOTS: usize = 6;
const SERVERS: usize = 16;
const KEYS: usize = 128;
const WIDTH: usize = SLOTS + (1 << SLOTS);

// First T entries are nominal loads. Entry T+F sums, over resident keys,
// min(total, sum of peaks in slot mask F). Even 128 full u32 values fit.
#[derive(Clone, Copy)]
struct Load([u64; WIDTH]);

impl Load {
    fn add(&mut self, other: &Self, width: usize) {
        for (v, w) in self.0[..width].iter_mut().zip(&other.0) {
            *v += w;
        }
    }

    fn remove(&mut self, other: &Self, width: usize) {
        for (v, w) in self.0[..width].iter_mut().zip(&other.0) {
            *v -= w;
        }
    }
}

struct Model<'a> {
    p: &'a Snapshot,
    queues: &'a [Queue],
    request: u64,
    inlet: [u64; 1 << SLOTS],
    slots: usize,
    width: usize,
    load: Vec<Load>,
    impact: Vec<u64>,
}

impl Model<'_> {
    // On interval I the maximum burst is the minimum of the request and
    // rank(F) + inlet(I minus F), over all subsets F of I. This is the
    // key-to-slot flow min cut after choosing the cheaper side for each
    // key. Saturating the inlet sum is exact after clipping by request.
    fn fits(&self, server: usize, load: &Load) -> bool {
        let q = &self.queues[server];
        let (base, rank) = load.0.split_at(self.slots);
        for (t, &work) in base.iter().enumerate() {
            let peak = rank[1 << t].min(self.inlet[1 << t]).min(self.request);
            let initial = if t == 0 { q.initial } else { 0 };
            if work > self.p.capacity[server][t]
                || u128::from(work + peak) + u128::from(initial)
                    > u128::from(q.limit) + u128::from(q.service[t])
            {
                return false;
            }
        }
        for (l, &work) in base.iter().enumerate() {
            let initial = if l == 0 { q.initial } else { 0 };
            let mut spare = i128::from(q.limit) - i128::from(initial) + i128::from(q.service[l])
                - i128::from(work);
            let mut mask = 1 << l;
            for (r, &next) in base.iter().enumerate().skip(l + 1) {
                spare += i128::from(q.service[r]) - i128::from(next);
                mask |= 1 << r;
                if spare < 0 {
                    return false;
                }
                if spare >= i128::from(self.request.min(self.inlet[mask]).min(rank[mask])) {
                    continue;
                }
                // Empty and full subsets were already tested.
                let mut f = (mask - 1) & mask;
                while f != 0 && rank[f].saturating_add(self.inlet[mask ^ f]) > spare as u64 {
                    f = (f - 1) & mask;
                }
                if f == 0 {
                    return false;
                }
            }
        }
        true
    }
}

#[derive(Clone, Copy)]
struct Column {
    moved: u64,
    cost: u64,
}

#[derive(Clone, Copy, Default)]
struct Fixed {
    moved: u64,
    stay: u64,
    first: usize,
}

struct Server {
    ids: Vec<usize>,
    columns: Vec<Column>,
    original: Load,
    arrivals: Load,
    fixed: Fixed,
}

impl Server {
    fn price(&self) -> u64 {
        self.columns[self.fixed.first].cost
    }

    fn build(model: &Model<'_>, s: usize, free: usize, sparse: bool) -> Option<Self> {
        let mut server = Self {
            ids: Vec::new(),
            columns: Vec::new(),
            original: Load([0; WIDTH]),
            arrivals: Load([0; WIDTH]),
            fixed: Fixed::default(),
        };
        for (i, k) in model
            .p
            .keys
            .iter()
            .enumerate()
            .filter(|(_, k)| k.owner == s)
        {
            server.original.add(&model.load[i], model.width);
            if !k.pinned && u64::from(k.weight) <= model.p.budget && model.impact[i] > 0 {
                server.ids.push(i);
            }
        }
        // When the full menu is too large, vary a window around the first
        // feasible prefix of departures in decreasing work/charge order.
        server.ids.sort_unstable_by(|&i, &j| {
            let a = u128::from(model.impact[i]) * u128::from(model.p.keys[j].weight);
            let b = u128::from(model.impact[j]) * u128::from(model.p.keys[i].weight);
            b.cmp(&a).then_with(|| i.cmp(&j))
        });
        // A full menu on a narrow prefix can exclude an affordable
        // exchange. The sparse pass admits any one or two departures.
        if sparse {
            if server.ids.len() > 64 {
                return None;
            }
            let mut rest = server.original;
            for i in 0..=server.ids.len() {
                let mut moved = 0;
                let mut cost = 0;
                if i > 0 {
                    let key = server.ids[i - 1];
                    moved |= 1 << (i - 1);
                    cost += u64::from(model.p.keys[key].weight);
                    rest.remove(&model.load[key], model.width);
                }
                if model.fits(s, &rest) {
                    server.columns.push(Column { moved, cost });
                }
                for j in 1..i {
                    let key = server.ids[j - 1];
                    rest.remove(&model.load[key], model.width);
                    if model.fits(s, &rest) {
                        server.columns.push(Column {
                            moved: moved | (1 << (j - 1)),
                            cost: cost + u64::from(model.p.keys[key].weight),
                        });
                    }
                    rest.add(&model.load[key], model.width);
                }
                if i > 0 {
                    rest.add(&model.load[server.ids[i - 1]], model.width);
                }
            }
            server.columns.sort_unstable_by_key(|c| (c.cost, c.moved));
            return (!server.columns.is_empty()).then_some(server);
        }
        let mut start = 0usize;
        if server.ids.len() > free {
            let mut rest = server.original;
            for &id in &server.ids {
                if model.fits(s, &rest) {
                    break;
                }
                rest.remove(&model.load[id], model.width);
                start += 1;
            }
            start = start.saturating_sub(free / 2).min(server.ids.len() - free);
            if start + free > u64::BITS as usize {
                return None;
            }
            server.ids.truncate(start + free);
        }
        let mut rest = server.original;
        let mut first = Column { moved: 0, cost: 0 };
        for (pos, &i) in server.ids.iter().enumerate() {
            rest.remove(&model.load[i], model.width);
            if pos < start {
                first.moved |= 1 << pos;
                first.cost += u64::from(model.p.keys[i].weight);
            }
        }
        server
            .columns
            .reserve_exact(1 << (server.ids.len() - start));
        server.enumerate(model, s, start, first, &mut rest);
        server.columns.sort_unstable_by_key(|c| (c.cost, c.moved));
        (!server.columns.is_empty()).then_some(server)
    }

    fn enumerate(
        &mut self,
        model: &Model<'_>,
        s: usize,
        pos: usize,
        column: Column,
        rest: &mut Load,
    ) {
        // All descendants retain at least these keys. More work cannot
        // repair either a nominal or a worst-case queue violation.
        if column.cost > model.p.budget || !model.fits(s, rest) {
            return;
        }
        if pos == self.ids.len() {
            self.columns.push(column);
            return;
        }
        let i = self.ids[pos];
        rest.add(&model.load[i], model.width);
        self.enumerate(model, s, pos + 1, column, rest);
        rest.remove(&model.load[i], model.width);
        let departure = Column {
            moved: column.moved | (1 << pos),
            cost: column.cost + u64::from(model.p.keys[i].weight),
        };
        self.enumerate(model, s, pos + 1, departure, rest);
    }

    fn find(
        &self,
        model: &Model<'_>,
        s: usize,
        fixed: Fixed,
        cutoff: u64,
        left: &mut usize,
    ) -> Option<usize> {
        // Fixing a destination only removes available columns.
        for j in fixed.first..self.columns.len() {
            if *left == 0 || self.columns[j].cost >= cutoff {
                break;
            }
            *left -= 1;
            let mut mask = self.columns[j].moved;
            if mask & fixed.moved != fixed.moved || mask & fixed.stay != 0 {
                continue;
            }
            let mut load = self.original;
            load.add(&self.arrivals, model.width);
            while mask != 0 {
                let i = self.ids[mask.trailing_zeros() as usize];
                load.remove(&model.load[i], model.width);
                mask &= mask - 1;
            }
            if model.fits(s, &load) {
                return Some(j);
            }
        }
        None
    }
}

#[derive(Clone, Copy, Default)]
struct Child {
    dest: usize,
    first: usize,
    lower: u64,
}

struct Search<'a> {
    model: Model<'a>,
    servers: Vec<Server>,
    assignment: Vec<usize>,
    best: Plan,
    left: usize,
}

impl Search<'_> {
    fn pending(&self) -> Option<(usize, u64)> {
        let mut pick = None;
        let mut impact = 0;
        for server in &self.servers {
            let mut mask = server.columns[server.fixed.first].moved & !server.fixed.moved;
            while mask != 0 {
                let pos = mask.trailing_zeros();
                let bit = 1 << pos;
                let i = server.ids[pos as usize];
                if self.model.impact[i] > impact {
                    impact = self.model.impact[i];
                    pick = Some((i, bit));
                }
                mask ^= bit;
            }
        }
        pick
    }

    fn visit(&mut self, lower: u64) {
        if lower >= self.best.moved || self.left == 0 {
            return;
        }
        self.left -= 1;
        let Some((i, bit)) = self.pending() else {
            self.best.moved = lower;
            self.best.owners.copy_from_slice(&self.assignment);
            return;
        };
        let src = self.model.p.keys[i].owner;
        let width = self.model.width;
        let mut children = [Child::default(); SERVERS];
        let mut count = 0;
        for (dest, server) in self.servers.iter_mut().enumerate() {
            // Moving i preserves the current cheapest source column,
            // which already drops i. Staying only changes the source.
            let mut fixed = server.fixed;
            if dest == src {
                fixed.stay |= bit;
            } else {
                server.arrivals.add(&self.model.load[i], width);
            }
            let others = lower - server.price();
            let cutoff = self.best.moved - others;
            if let Some(first) = server.find(&self.model, dest, fixed, cutoff, &mut self.left) {
                children[count] = Child {
                    dest,
                    first,
                    lower: others + server.columns[first].cost,
                };
                count += 1;
            }
            if dest != src {
                server.arrivals.remove(&self.model.load[i], width);
            }
        }
        children[..count].sort_unstable_by_key(|c| (c.lower, c.dest == src));
        let source = self.servers[src].fixed;
        for &Child { dest, first, lower } in &children[..count] {
            if self.left == 0 || lower >= self.best.moved {
                break;
            }
            let old = self.servers[dest].fixed;
            self.servers[dest].fixed.first = first;
            if dest == src {
                self.servers[src].fixed.stay |= bit;
            } else {
                self.servers[src].fixed.moved |= bit;
                self.servers[dest].arrivals.add(&self.model.load[i], width);
                self.assignment[i] = dest;
            }
            self.visit(lower);
            if dest != src {
                self.assignment[i] = src;
                self.servers[dest]
                    .arrivals
                    .remove(&self.model.load[i], width);
            }
            self.servers[dest].fixed = old;
            self.servers[src].fixed = source;
        }
    }
}

pub(super) fn propose(
    p: &Snapshot,
    bursts: &[Burst],
    inlet: &[u64],
    queues: &[Queue],
    requested: u64,
    rounds: usize,
) -> Result<Option<Plan>, Error> {
    run(p, bursts, inlet, queues, requested, rounds, false)
}
pub(super) fn sparse(
    p: &Snapshot,
    bursts: &[Burst],
    inlet: &[u64],
    queues: &[Queue],
    requested: u64,
    rounds: usize,
) -> Result<Option<Plan>, Error> {
    run(p, bursts, inlet, queues, requested, rounds, true)
}
fn run(
    p: &Snapshot,
    bursts: &[Burst],
    inlet: &[u64],
    queues: &[Queue],
    requested: u64,
    rounds: usize,
    sparse: bool,
) -> Result<Option<Plan>, Error> {
    let slots = inlet.len();
    let n = p.keys.len();
    let m = queues.len();
    if slots > SLOTS || !(2..=SERVERS).contains(&m) || !(1..=KEYS).contains(&n) || rounds < n {
        return Ok(None);
    }
    let width = slots + (1 << slots);
    let mut model = Model {
        p,
        queues,
        slots,
        width,
        request: requested,
        inlet: [0; 1 << SLOTS],
        load: Vec::with_capacity(n),
        impact: Vec::with_capacity(n),
    };
    for mask in 1usize..1 << slots {
        let t = mask.trailing_zeros() as usize;
        model.inlet[mask] = model.inlet[mask & (mask - 1)].saturating_add(inlet[t]);
    }
    let mut total = 0;
    for (k, b) in p.keys.iter().zip(bursts) {
        let mut data = Load([0; WIDTH]);
        for (v, &work) in data.0.iter_mut().zip(&k.work) {
            *v = u64::from(work);
        }
        for mask in 1usize..1 << slots {
            let t = mask.trailing_zeros() as usize;
            let rest = data.0[slots + (mask & (mask - 1))];
            data.0[slots + mask] = (rest + u64::from(b.peaks[t])).min(u64::from(b.total));
        }
        model
            .impact
            .push(data.0[..slots].iter().sum::<u64>() + data.0[width - 1]);
        model.load.push(data);
        total += u64::from(k.weight);
    }
    // At most 2^18 columns (4 MiB) across all servers, with at most
    // 16 free decisions per menu. Every search branch fixes one key.
    let per_server = rounds.saturating_mul(64).min(1 << 18) / m;
    let free = (per_server.ilog2() as usize).min(16);
    let mut servers = Vec::with_capacity(m);
    for s in 0..m {
        let Some(server) = Server::build(&model, s, free, sparse) else {
            return Ok(None);
        };
        servers.push(server);
    }
    let lower = servers.iter().map(Server::price).sum();
    let limit = p.budget.min(total) + 1;
    let mut search = Search {
        model,
        servers,
        assignment: p.keys.iter().map(|k| k.owner).collect(),
        best: Plan {
            owners: vec![0; n],
            moved: limit,
        },
        left: rounds.saturating_mul(128).min(1 << 22),
    };
    search.visit(lower);
    if search.best.moved == limit {
        return Ok(None);
    }
    search.best.moved = p.verify(&search.best.owners)?;
    Ok(Some(search.best))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::{Key, Safety};

    #[test]
    fn mixed_cut_with_zero_inlet_and_free_departure() {
        // The first key can consume two units across the first two slots.
        // All four units of the other pinned key are behind a zero inlet.
        // Summing singleton capacities or all key totals would overstate
        // the three-slot burst after the free departure.
        let mut p = Snapshot {
            keys: vec![
                Key {
                    work: vec![0; 3],
                    weight: 0,
                    owner: 0,
                    pinned: true
                };
                3
            ],
            capacity: vec![vec![0; 3]; 2],
            budget: 0,
        };
        p.keys[2].pinned = false;
        let bursts = [
            Burst {
                total: 2,
                peaks: vec![2, 2, 0],
            },
            Burst {
                total: 4,
                peaks: vec![0, 0, 4],
            },
            Burst {
                total: 1,
                peaks: vec![1, 1, 0],
            },
        ];
        let inlet = [2, 2, 0];
        let queues = [
            Queue {
                service: vec![0; 3],
                initial: 0,
                limit: 2,
            },
            Queue {
                service: vec![0; 3],
                initial: 0,
                limit: 1,
            },
        ];
        let plan = propose(&p, &bursts, &inlet, &queues, 4, 2000)
            .unwrap()
            .unwrap();
        assert_eq!(plan.moved, 0);
        assert_eq!(plan.owners, [0, 0, 1]);
        assert_eq!(
            p.certify_map(&plan.owners, &bursts, &inlet, &queues, 4, true),
            Ok(Safety::Through(4))
        );
        p.keys[2].pinned = true;
        assert!(
            propose(&p, &bursts, &inlet, &queues, 4, 2000)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn extreme_service_inlet_and_initial_work_use_wide_arithmetic() {
        let full = u64::from(u32::MAX);
        let mut p = Snapshot {
            keys: vec![
                Key {
                    work: vec![u32::MAX; 6],
                    weight: u32::MAX,
                    owner: 0,
                    pinned: true
                };
                3
            ],
            capacity: vec![vec![u64::MAX; 6]; 2],
            budget: u64::MAX,
        };
        p.keys[1].pinned = false;
        p.keys[2].owner = 1;
        let bursts = vec![
            Burst {
                total: u32::MAX,
                peaks: vec![u32::MAX; 6]
            };
            3
        ];
        let inlet = [u64::MAX; 6];
        let mut queues = [
            Queue {
                service: vec![2 * full; 6],
                initial: u64::MAX,
                limit: u64::MAX,
            },
            Queue {
                service: vec![u64::MAX; 6],
                initial: u64::MAX,
                limit: u64::MAX,
            },
        ];
        let plan = propose(&p, &bursts, &inlet, &queues, u64::MAX, usize::MAX)
            .unwrap()
            .unwrap();
        assert_eq!(plan.owners, [0, 1, 1]);
        assert_eq!(plan.moved, full);
        assert_eq!(
            p.certify_map(&plan.owners, &bursts, &inlet, &queues, u64::MAX, true),
            Ok(Safety::Through(u64::MAX))
        );
        queues[0].service[0] -= 1;
        assert!(
            propose(&p, &bursts, &inlet, &queues, u64::MAX, usize::MAX)
                .unwrap()
                .is_none()
        );
    }
}
