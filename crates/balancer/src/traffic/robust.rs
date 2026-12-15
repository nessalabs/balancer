//! Branch on a key in a violated inequality. Each child fixes one key to
//! its final destination (including "stay"). The tree partitions all maps.
//! A queue failure yields a reusable, necessary disjunction of two inequalities.
use super::{Burst, BurstIndex, Error, Plan, Queue, Safety, Snapshot};
mod chain;
mod pair;

/// Status for minimum weighted movement on the supplied snapshot only.
/// No status predicts feasibility of later snapshots or the rollout.
#[derive(Debug, PartialEq, Eq, serde::Serialize)]
#[serde(tag = "status", content = "plan", rename_all = "snake_case")]
pub enum SearchOutcome {
    /// A checked map attaining a lower bound, or a completed search.
    Optimal(Plan),
    /// A checked map. A cheaper map may exist.
    Feasible(Plan),
    /// A necessary condition failed or the search exhausted every possibility.
    Infeasible,
    /// No map found before stopping. Feasibility remains open.
    Unresolved,
}

impl SearchOutcome {
    pub fn into_plan(self) -> Option<Plan> {
        match self {
            Self::Optimal(p) | Self::Feasible(p) => Some(p),
            Self::Infeasible | Self::Unresolved => None,
        }
    }
}

struct Cut {
    server: usize,
    work: Vec<u64>,
    limit: u128,
    used: u128,
    extra: Vec<u32>,
    mass: u64,
}

struct Branch {
    id: usize,
    first: usize,
    next: usize,
    lower: u64,
}

struct Search<'a> {
    snapshot: &'a Snapshot,
    bursts: &'a [Burst],
    inlet: &'a [u64],
    queues: &'a [Queue],
    requested: u64,
    owner: Vec<usize>,
    fixed: Vec<bool>,
    loads: Vec<Vec<u64>>,
    peaks: Vec<Vec<u64>>,
    checked: Vec<bool>,
    cuts: std::collections::VecDeque<Cut>,
    paid: u64,
}

enum Step {
    Accept,
    Prune,
    Split(Branch),
}

impl Snapshot {
    /// Search for a sticky map that keeps every queue safe through the full
    /// requested burst budget. Zero rounds checks the applied map only.
    /// Positive rounds allow departure pricing, adaptive interval search,
    /// nominal seeding and up to that many extra conflict-tree nodes.
    /// An incomplete tree may also try a conservative projection, short
    /// menus, profile starts, chains and repacking. Stages have separate
    /// work allowances. Exact checks can be costly.
    /// A returned map is verified against the original inputs. None is
    /// inconclusive. This call does not debit the caller's movement ledger.
    pub fn search_safe(
        &self,
        bursts: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
        iterations: usize,
    ) -> Result<Option<Plan>, Error> {
        self.search_safe_outcome(bursts, inlet, queues, requested, iterations)
            .map(SearchOutcome::into_plan)
    }

    /// Like [Self::search_safe], distinguishing proofs from work cutoffs.
    /// At zero rounds an unsafe current map returns Unresolved.
    pub fn search_safe_outcome(
        &self,
        bursts: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
        iterations: usize,
    ) -> Result<SearchOutcome, Error> {
        let n = self.slots()?;
        if n != inlet.len()
            || queues.len() != self.capacity.len()
            || queues.iter().any(|q| q.service.len() != n)
            || bursts.len() != self.keys.len()
            || bursts.iter().any(|b| b.peaks.len() != n)
        {
            return Err(Error::Shape);
        }
        if iterations == 0 {
            let owners: Vec<_> = self.keys.iter().map(|k| k.owner).collect();
            return match self.certify_map(&owners, bursts, inlet, queues, requested, true) {
                Ok(Safety::Through(r)) if r == requested => {
                    Ok(SearchOutcome::Optimal(Plan { owners, moved: 0 }))
                }
                Ok(_) | Err(Error::InvalidMap) => Ok(SearchOutcome::Unresolved),
                Err(e) => Err(e),
            };
        }
        if !super::domain::pooled(self, bursts, inlet, queues, requested) {
            return Ok(SearchOutcome::Infeasible);
        }
        if let Some(result) = self.reduce(bursts, inlet, queues, requested, iterations)? {
            return Ok(result);
        }
        self.solve_active(bursts, inlet, queues, requested, iterations)
    }

    pub(super) fn solve_active(
        &self,
        bursts: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
        iterations: usize,
    ) -> Result<SearchOutcome, Error> {
        let n = inlet.len();
        let mut forced = Vec::new();
        if !super::domain::possible(self, bursts, inlet, queues, requested, &mut forced) {
            return Ok(SearchOutcome::Infeasible);
        }
        // Every listed key must leave. If one compatible destination per
        // forced key works with everyone else at home, the cost is minimal.
        if !forced.is_empty() || self.keys.is_empty() {
            let mut owners: Vec<_> = self.keys.iter().map(|k| k.owner).collect();
            for (i, dest) in forced {
                owners[i] = dest;
            }
            if let Ok(moved) = self.verify(&owners)
                && self.certify_map(&owners, bursts, inlet, queues, requested, true)?
                    == Safety::Through(requested)
            {
                return Ok(SearchOutcome::Optimal(Plan { owners, moved }));
            }
        }
        let mut loads = vec![vec![0; n]; queues.len()];
        for k in &self.keys {
            for (l, &w) in loads[k.owner].iter_mut().zip(&k.work) {
                *l += u64::from(w);
            }
        }
        let mut peaks = vec![vec![0; n]; queues.len()];
        for (k, b) in self.keys.iter().zip(bursts) {
            for (v, &x) in peaks[k.owner].iter_mut().zip(&b.peaks) {
                *v += u64::from(x.min(b.total));
            }
        }
        let mut search = Search {
            snapshot: self,
            bursts,
            inlet,
            queues,
            requested,
            owner: self.keys.iter().map(|k| k.owner).collect(),
            fixed: self
                .keys
                .iter()
                .map(|k| k.pinned || u64::from(k.weight) > self.budget)
                .collect(),
            loads,
            peaks,
            checked: vec![false; queues.len()],
            cuts: Default::default(),
            paid: 0,
        };
        let overloaded = search
            .loads
            .iter()
            .flatten()
            .zip(self.capacity.iter().flatten())
            .any(|(v, c)| v > c);
        let direct = if overloaded { self.repair()? } else { None };
        if let Some(plan) = &direct
            && plan.moved == search.nominal_bound()
            && self.certify_map(&plan.owners, bursts, inlet, queues, requested, true)?
                == Safety::Through(requested)
        {
            return Ok(SearchOutcome::Optimal(direct.unwrap()));
        }
        if let Some(plan) =
            super::matching::solve(self, bursts, inlet, queues, requested, iterations)?
            && self.verify(&plan.owners)? == plan.moved
        {
            return Ok(SearchOutcome::Optimal(plan));
        }
        if overloaded
            && let Some(plan) =
                super::partition::solve(self, bursts, inlet, queues, requested, iterations)?
        {
            return Ok(SearchOutcome::Optimal(plan));
        }
        let mut stack = Vec::new();
        let (mut best, bound) =
            super::dispatch::propose(self, bursts, inlet, queues, requested, iterations)?;
        if let Some(plan) = &best
            && plan.moved == bound
        {
            if self.verify(&plan.owners)? != plan.moved
                || self.certify_map(&plan.owners, bursts, inlet, queues, requested, true)?
                    != Safety::Through(requested)
            {
                return Err(Error::InvalidMap);
            }
            return Ok(SearchOutcome::Optimal(best.unwrap()));
        }
        if let Some(plan) =
            super::active::propose(self, bursts, inlet, queues, requested, iterations)?
            && best.as_ref().is_none_or(|old| plan.moved < old.moved)
        {
            best = Some(plan);
        }

        if let Some(plan) = &best {
            if self.verify(&plan.owners)? != plan.moved
                || self.certify_map(&plan.owners, bursts, inlet, queues, requested, true)?
                    != Safety::Through(requested)
            {
                return Err(Error::InvalidMap);
            }
            if plan.moved == 0 {
                return Ok(SearchOutcome::Optimal(best.unwrap()));
            }
        }

        let mut reserve = None;
        // Bound nominal trial work. A direct repair can improve a
        // feasible seed even when the nominal search gets zero rounds.
        if overloaded {
            let rounds = if self.keys.len() <= iterations {
                iterations
                    .min(2000000 / self.keys.len().max(1) / (self.keys.len() + queues.len()) / n)
            } else {
                0
            };
            // Nominal improvement can invalidate a burst-safe repair.
            // Preserve it only when the search can actually overwrite it.
            if rounds > 0 && best.is_none() {
                reserve = direct.as_ref().map(|p| Plan {
                    moved: p.moved,
                    owners: p.owners.clone(),
                });
            }
            let trial = self.search_from(rounds, direct)?;
            if trial.as_ref() == reserve.as_ref() {
                reserve = None;
            }
            if let Some(seed) = trial
                && best.as_ref().is_none_or(|b| b.moved > seed.moved)
                && self.certify_map(&seed.owners, bursts, inlet, queues, requested, true)?
                    == Safety::Through(requested)
            {
                if seed.moved == 0 {
                    return Ok(SearchOutcome::Optimal(seed));
                }
                best = Some(seed);
            }
        }
        let mut limit = best.as_ref().map_or(self.budget, |p| p.moved - 1);
        let mut exhausted = false;
        for visit in 0..=iterations {
            match search.step(limit, visit < iterations)? {
                Step::Accept => {
                    let moved = self.verify(&search.owner)?;
                    debug_assert_eq!(moved, search.paid);
                    best = Some(Plan {
                        owners: search.owner.clone(),
                        moved,
                    });
                    if moved == 0 {
                        break;
                    }
                    limit = moved - 1;
                }
                Step::Prune => {}
                Step::Split(b) => {
                    search.fixed[b.id] = true;
                    stack.push(b);
                }
            }
            if visit == iterations {
                break;
            }
            if !search.advance(&mut stack, limit) {
                exhausted = true;
                break;
            }
        }
        if !exhausted
            && best.is_none()
            && !search.cuts.is_empty()
            && self.keys.len() <= iterations
            && let Some(seed) = search.projected(iterations.min(300))?
        {
            best = Some(seed);
        }
        // Capped stages may explore different neighborhoods than an
        // unrestricted run. Check the final solution from raw inputs.
        if !exhausted && iterations > 0 && best.as_ref().is_none_or(|p| p.moved > 0) {
            if best.is_none() {
                best = super::columns::sparse(self, bursts, inlet, queues, requested, iterations)?;
            }
            if let Some(seed) =
                super::columns::propose(self, bursts, inlet, queues, requested, iterations)?
                && best.as_ref().is_none_or(|old| seed.moved < old.moved)
            {
                best = Some(seed);
            }
        }
        if !exhausted && self.keys.len() <= 1024 && self.capacity.len() <= 128 {
            if let Some(plan) = &mut best {
                search.polish(plan, iterations)?;
                search.repack(plan, iterations)?;
            }
            if iterations > 0
                && best.as_ref().is_none_or(|p| p.moved > 0)
                && (best.is_none() || overloaded)
                && let Some(mut plan) =
                    super::coordinated::propose(self, bursts, inlet, queues, requested, iterations)?
                && best.as_ref().is_none_or(|p| p.owners != plan.owners)
                && self.certify_map(&plan.owners, bursts, inlet, queues, requested, true)?
                    == Safety::Through(requested)
            {
                search.polish(&mut plan, iterations)?;
                search.repack(&mut plan, iterations)?;
                if best.as_ref().is_none_or(|old| plan.moved < old.moved) {
                    best = Some(plan);
                }
            }
        }
        // Leave the original search path and every successful result intact.
        if !exhausted
            && best.is_none()
            && let Some(plan) = reserve
            && self.verify(&plan.owners)? == plan.moved
            && self.certify_map(&plan.owners, bursts, inlet, queues, requested, true)?
                == Safety::Through(requested)
        {
            return Ok(SearchOutcome::Feasible(plan));
        }
        // Independent check without cached cuts or incremental loads.
        if let Some(p) = &best
            && (self.verify(&p.owners)? != p.moved
                || self.certify_map(&p.owners, bursts, inlet, queues, requested, true)?
                    != Safety::Through(requested))
        {
            return Err(Error::InvalidMap);
        }
        Ok(match best {
            Some(p) if exhausted || p.moved == bound => SearchOutcome::Optimal(p),
            Some(p) => SearchOutcome::Feasible(p),
            None if exhausted => SearchOutcome::Infeasible,
            None => SearchOutcome::Unresolved,
        })
    }
}

impl Search<'_> {
    // Each overloaded site must release at least the excess D in a
    // worst slot. Charge per unit of relief is at least the cheapest
    // price / min(work, D). Add across disjoint original memberships.
    fn nominal_bound(&self) -> u64 {
        let mut bound = 0u64;
        for (s, load) in self.loads.iter().enumerate() {
            let Some((t, d)) = load
                .iter()
                .zip(&self.snapshot.capacity[s])
                .map(|(x, c)| x.saturating_sub(*c))
                .enumerate()
                .max_by_key(|&(_, d)| d)
            else {
                continue;
            };
            if d == 0 {
                continue;
            }
            let mut lowest = u128::MAX;
            for key in &self.snapshot.keys {
                if !key.pinned && key.owner == s && key.work[t] > 0 {
                    let relief = u64::from(key.work[t]).min(d);
                    lowest = lowest
                        .min((u128::from(d) * u128::from(key.weight)).div_ceil(u128::from(relief)));
                }
            }
            bound = bound.saturating_add(lowest.min(u128::from(u64::MAX)) as u64);
        }
        bound
    }
    fn transfer(&mut self, id: usize, to: usize) {
        let from = self.owner[id];
        if from == to {
            return;
        }
        let k = &self.snapshot.keys[id];
        if from != k.owner {
            self.paid -= u64::from(k.weight);
        }
        if to != k.owner {
            self.paid += u64::from(k.weight);
        }
        for (t, &x) in k.work.iter().enumerate() {
            self.loads[from][t] -= u64::from(x);
            self.loads[to][t] += u64::from(x);
            let b = &self.bursts[id];
            let p = u64::from(b.total.min(b.peaks[t]));
            self.peaks[from][t] -= p;
            self.peaks[to][t] += p;
        }
        for c in &mut self.cuts {
            if c.server == from {
                c.used -= u128::from(c.work[id]);
                c.mass -= u64::from(c.extra[id]);
            }
            if c.server == to {
                c.used += u128::from(c.work[id]);
                c.mass += u64::from(c.extra[id]);
            }
        }
        self.owner[id] = to;
        self.checked[from] = false;
        self.checked[to] = false;
    }

    // All alternatives except staying are tried in circular order starting
    // with the least overloaded destination. Staying fixes the key too.
    fn advance(&mut self, stack: &mut Vec<Branch>, limit: u64) -> bool {
        let m = self.queues.len();
        while let Some(b) = stack.last_mut() {
            let k = &self.snapshot.keys[b.id];
            self.transfer(b.id, k.owner);
            if b.lower <= limit {
                while b.next < m {
                    let dest = (b.first + b.next) % m;
                    b.next += 1;
                    if dest != k.owner && u64::from(k.weight) <= limit - self.paid {
                        self.transfer(b.id, dest);
                        return true;
                    }
                }
                if b.next == m {
                    b.next += 1;
                    return true;
                }
            }
            self.fixed[b.id] = false;
            stack.pop();
        }
        false
    }

    fn split(&self, s: usize, excess: u128, limit: u64, work: impl Fn(usize) -> u64) -> Step {
        // At least 'excess' must leave s. Every still movable key is on its
        // original server. The best relief/charge ratio gives a lower bound on
        // additional charge even when the other servers have infinite space.
        let mut best: Option<(usize, u128, u128)> = None;
        let mut available = 0;
        for (i, k) in self.snapshot.keys.iter().enumerate() {
            if self.fixed[i] || k.owner != s || u64::from(k.weight) > limit - self.paid {
                continue;
            }
            let relief = u128::from(work(i)).min(excess);
            if relief == 0 {
                continue;
            }
            available += relief;
            let price = u128::from(k.weight);
            if best.is_none_or(|(_, a, w)| {
                relief * w > a * price || (relief * w == a * price && relief > a)
            }) {
                best = Some((i, relief, price));
            }
        }
        let Some((id, gain, price)) = best else {
            return Step::Prune;
        };
        let lower = u128::from(self.paid) + (excess * price).div_ceil(gain);
        if available < excess || lower > u128::from(limit) {
            return Step::Prune;
        }
        let k = &self.snapshot.keys[id];
        let first = (0..self.queues.len()).filter(|&d| d != s).min_by_key(|&d| {
            let mut extra = 0u128;
            let mut peak = 0u128;
            let q = &self.queues[d];
            let mut backlog = u128::from(q.initial);
            let mut pressure = 0;
            let b = &self.bursts[id];
            for (t, &x) in k.work.iter().enumerate() {
                let after = self.loads[d][t] + u64::from(x);
                // Each slot's attainable work is an upper bound on what
                // that slot receives in any one trace. Summing these may
                // spend a key's allowance twice, so only order children with
                // this pressure estimate. Never reject a child using it.
                let burst = (self.peaks[d][t] + u64::from(b.total.min(b.peaks[t])))
                    .min(self.inlet[t])
                    .min(self.requested);
                let high = u128::from(after) + u128::from(burst);
                let service = u128::from(q.service[t]);
                backlog = (backlog + high).saturating_sub(service);
                pressure += backlog.saturating_sub(u128::from(q.limit));
                peak = peak.max((high << 32) / (service + u128::from(q.limit)).max(1));
                let cap = self.snapshot.capacity[d][t];
                extra += u128::from(after.saturating_sub(cap));
                peak = peak.max((u128::from(after) << 32) / u128::from(cap.max(1)));
            }
            for c in &self.cuts {
                if c.server == d {
                    extra += (c.used
                        + u128::from(c.work[id])
                        + u128::from(self.requested.min(c.mass + u64::from(c.extra[id]))))
                    .saturating_sub(c.limit);
                }
            }
            (extra, pressure, peak)
        });
        match first {
            Some(first) => Step::Split(Branch {
                id,
                first,
                next: 0,
                lower: lower as u64,
            }),
            None => Step::Prune,
        }
    }

    // A fixed feasible flow before applying the overall budget remains
    // attainable on any subset of keys by deletion. After a map change,
    // nominal work B plus min(R, retained flow X) must fit capacity C.
    // Equivalently B+X <= C OR B+R <= C. Take the cheaper lower bound.
    // When X <= R only the first branch is needed. When R > C the second
    // is impossible. No simultaneous worst case across cuts is assumed.
    fn separate(&self, c: &Cut, limit: u64) -> Step {
        let all = self.split(
            c.server,
            c.used + u128::from(c.mass) - c.limit,
            limit,
            |i| c.work[i] + u64::from(c.extra[i]),
        );
        if c.mass <= self.requested || u128::from(self.requested) > c.limit {
            return all;
        }
        let base = self.split(
            c.server,
            c.used + u128::from(self.requested) - c.limit,
            limit,
            |i| c.work[i],
        );
        match (&base, &all) {
            (_, Step::Prune) => base,
            (Step::Split(b), Step::Split(a)) if b.lower <= a.lower => base,
            _ => all,
        }
    }

    fn step(&mut self, limit: u64, branch: bool) -> Result<Step, Error> {
        for (s, row) in self.loads.iter().enumerate() {
            for (t, (&load, &cap)) in row.iter().zip(&self.snapshot.capacity[s]).enumerate() {
                if load > cap {
                    return Ok(self.split(s, u128::from(load - cap), limit, |i| {
                        u64::from(self.snapshot.keys[i].work[t])
                    }));
                }
            }
        }
        for c in self.cuts.iter().rev() {
            if c.used + u128::from(c.mass.min(self.requested)) > c.limit {
                return Ok(self.separate(c, limit));
            }
        }
        for (s, q) in self.queues.iter().enumerate() {
            if self.checked[s] {
                continue;
            }
            let rows = self
                .bursts
                .iter()
                .zip(&self.owner)
                .filter(|&(_, &d)| d == s)
                .map(|(k, _)| k.clone())
                .collect();
            let index = BurstIndex::new(self.inlet.len(), rows)?;
            let (status, interval) =
                index.limiting(self.inlet, &self.loads[s], q, self.requested)?;
            if status == Safety::Through(self.requested) {
                self.checked[s] = true;
                continue;
            }
            if !branch
                || self.queues.len() == 1
                || !self.snapshot.keys.iter().enumerate().any(|(i, k)| {
                    k.owner == s && !self.fixed[i] && u64::from(k.weight) <= limit - self.paid
                })
            {
                return Ok(Step::Prune);
            }
            let (l, r) = interval.expect("a failed exact queue check has a witness");
            let capacity = u128::from(q.limit)
                + q.service[l..=r]
                    .iter()
                    .map(|&x| u128::from(x))
                    .sum::<u128>();
            let Some(rhs) = capacity.checked_sub(if l == 0 { u128::from(q.initial) } else { 0 })
            else {
                return Ok(Step::Prune);
            };
            let work: Vec<_> = self
                .snapshot
                .keys
                .iter()
                .map(|k| k.work[l..=r].iter().map(|&x| u64::from(x)).sum::<u64>())
                .collect();
            let used = self.loads[s][l..=r]
                .iter()
                .map(|&x| u128::from(x))
                .sum::<u128>();
            let mut extra = vec![0; work.len()];
            let mut mass = 0;
            if used <= rhs {
                // Any violating allocation suffices. Avoid a potentially
                // dense graph when a feasible greedy packing already fails.
                let mut room = self.inlet[l..=r].to_vec();
                for (i, b) in self.bursts.iter().enumerate() {
                    if self.owner[i] != s {
                        continue;
                    }
                    let mut left = b.total;
                    for (cell, &peak) in room.iter_mut().zip(&b.peaks[l..=r]) {
                        let x = u64::from(peak.min(left)).min(*cell);
                        *cell -= x;
                        left -= x as u32;
                        if left == 0 {
                            break;
                        }
                    }
                    extra[i] = b.total - left;
                    mass += u64::from(extra[i]);
                }
                if used + u128::from(mass.min(self.requested)) <= rhs {
                    mass = 0;
                    let allocation = index.allocation(self.inlet, l, r);
                    for ((x, _), amount) in extra
                        .iter_mut()
                        .zip(&self.owner)
                        .filter(|&(_, &d)| d == s)
                        .zip(allocation)
                    {
                        *x = amount;
                        mass += u64::from(amount);
                    }
                }
            }
            debug_assert!(used + u128::from(mass.min(self.requested)) > rhs);
            let row = Cut {
                server: s,
                work,
                limit: rhs,
                used,
                extra,
                mass,
            };
            let step = self.separate(&row, limit);
            // Evicting a cut only costs a future recheck. Bound additional
            // storage to sixteen rows and at most one row beyond 8 MiB.
            while !self.cuts.is_empty()
                && (self.cuts.len() >= 16
                    || (self.cuts.len() + 1) * row.work.len()
                        > (8 << 20) / (size_of::<u64>() + size_of::<u32>()))
            {
                self.cuts.pop_front();
            }
            self.cuts.push_back(row);
            return Ok(step);
        }
        Ok(Step::Accept)
    }
}

// A complementary sufficient model, used only to generate incumbents.
// Every interval admits both an assignment-independent upper bound (R or
// the sum of inlets) and an additive upper bound (sum of individual ranks).
// Use the smaller at an even split, except when a server can't reserve
// that much space. An infeasible restriction never prunes the true search.
impl Search<'_> {
    fn projected(&self, iterations: usize) -> Result<Option<Plan>, Error> {
        let n = self.inlet.len();
        let width = n + n * (n + 1) / 2;
        if width > 512 {
            return Ok(None);
        }
        let mut model = self.snapshot.clone();
        let mut rank = vec![0u64; model.keys.len()];
        let mut base = rank.clone();
        let mut room = vec![0u128; self.queues.len()];
        for l in 0..n {
            let mut inlet = 0u64;
            rank.fill(0);
            base.fill(0);
            for (v, q) in room.iter_mut().zip(self.queues) {
                *v = u128::from(q.limit);
            }
            for r in l..n {
                inlet = inlet.saturating_add(self.inlet[r]).min(self.requested);
                let mut total = 0u128;
                for (i, (key, b)) in self.snapshot.keys.iter().zip(self.bursts).enumerate() {
                    rank[i] = (rank[i] + u64::from(b.peaks[r])).min(u64::from(b.total));
                    total += u128::from(rank[i]);
                    base[i] += u64::from(key.work[r]);
                }
                for (v, q) in room.iter_mut().zip(self.queues) {
                    *v += u128::from(q.service[r]);
                    if r == 0 {
                        let Some(after) = v.checked_sub(u128::from(q.initial)) else {
                            return Ok(None);
                        };
                        *v = after;
                    }
                }
                let flat = u128::from(inlet) * (self.queues.len() as u128) < total
                    && room.iter().all(|&c| c >= u128::from(inlet));
                for (i, k) in model.keys.iter_mut().enumerate() {
                    let Ok(work) = u32::try_from(base[i] + if flat { 0 } else { rank[i] }) else {
                        return Ok(None);
                    };
                    k.work.push(work);
                }
                for (cap, &v) in model.capacity.iter_mut().zip(&room) {
                    cap.push(
                        u64::try_from(v - if flat { u128::from(inlet) } else { 0 })
                            .unwrap_or(u64::MAX),
                    );
                }
            }
        }
        model.search(iterations.saturating_mul(n) / width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::Key;

    fn fixture<'a>(
        snapshot: &'a Snapshot,
        bursts: &'a [Burst],
        queues: &'a [Queue],
        inlet: &'a [u64],
    ) -> Search<'a> {
        Search {
            snapshot,
            bursts,
            queues,
            inlet,
            requested: 1,
            owner: vec![],
            fixed: vec![],
            loads: vec![],
            peaks: vec![],
            checked: vec![],
            cuts: Default::default(),
            paid: 0,
        }
    }

    #[test]
    fn three_servers_must_rotate_together() {
        // The key charged 100 can only return if the other two rotate.
        // The last slot allows exactly one resident per server. The
        // earlier slots determine eligibility through burst safety alone.
        let mut p = Snapshot {
            keys: [(0, 100), (0, 5), (1, 7)]
                .into_iter()
                .map(|(owner, weight)| Key {
                    owner,
                    weight,
                    pinned: false,
                    work: vec![0, 0, 0, 1],
                })
                .collect(),
            capacity: vec![vec![3; 4]; 3],
            budget: 100,
        };
        let b: Vec<_> = (0..3)
            .map(|i| {
                let mut peaks = vec![0; 4];
                peaks[i] = 1;
                Burst { total: 1, peaks }
            })
            .collect();
        let q: Vec<_> = [vec![1, 1, 0, 1], vec![0, 1, 1, 1], vec![1, 0, 1, 1]]
            .into_iter()
            .map(|service| Queue {
                service,
                initial: 0,
                limit: 0,
            })
            .collect();
        let mut plan = Plan {
            owners: vec![2, 0, 1],
            moved: 100,
        };
        let g = [1; 4];
        assert_eq!(
            p.certify_map(&plan.owners, &b, &g, &q, 1, true).unwrap(),
            Safety::Through(1)
        );
        p.keys[2].pinned = true;
        fixture(&p, &b, &q, &g).polish(&mut plan, 100).unwrap();
        assert_eq!(plan.moved, 100);
        p.keys[2].pinned = false;
        fixture(&p, &b, &q, &g).polish(&mut plan, 100).unwrap();
        assert_eq!(
            plan,
            Plan {
                owners: vec![0, 1, 2],
                moved: 12
            }
        );
        assert_eq!(
            p.certify_map(&plan.owners, &b, &g, &q, 1, true).unwrap(),
            Safety::Through(1)
        );
    }

    #[test]
    fn return_requires_two_simultaneous_departures() {
        let p = Snapshot {
            keys: [(2, 100), (1, 5), (1, 7)]
                .into_iter()
                .map(|(work, weight)| Key {
                    owner: 0,
                    weight,
                    pinned: false,
                    work: vec![work],
                })
                .collect(),
            capacity: vec![vec![2]; 2],
            budget: 100,
        };
        let b = vec![
            Burst {
                total: 0,
                peaks: vec![0]
            };
            3
        ];
        let q = vec![
            Queue {
                service: vec![2],
                initial: 0,
                limit: 0
            };
            2
        ];
        let mut plan = Plan {
            owners: vec![1, 0, 0],
            moved: 100,
        };
        let search = fixture(&p, &b, &q, &[0]);
        search.polish(&mut plan, 100).unwrap();
        assert_eq!(plan.moved, 100);
        search.repack(&mut plan, 100).unwrap();
        assert_eq!(
            plan,
            Plan {
                owners: vec![0, 1, 1],
                moved: 12
            }
        );
        assert_eq!(
            p.certify_map(&plan.owners, &b, &[0], &q, 1, true).unwrap(),
            Safety::Through(1)
        );
    }
}
