//! Tabu search for constrained snapshots. Score temporary overload by total
//! excess work. Only independently verified maps may escape this module.
use super::{Error, Plan, Snapshot};
mod cover;
mod exact;
mod fill;
struct State<'a> {
    p: &'a Snapshot,
    owner: Vec<usize>,
    load: Vec<Vec<u64>>,
    tabu: Vec<usize>,
    charge: u64,
    excess: Vec<u128>,
    work: i128,
    mass: i128,
}
impl Snapshot {
    /// Try direct repair, then up to 'iterations' rounds of relocations and
    /// pair exchanges. Intended for small, tightly packed snapshots. A round
    /// can cost O(keys * (keys + servers) * slots). None is inconclusive.
    pub fn search(&self, iterations: usize) -> Result<Option<Plan>, Error> {
        self.search_from(iterations, self.repair()?)
    }

    pub(super) fn search_from(
        &self,
        iterations: usize,
        mut best: Option<Plan>,
    ) -> Result<Option<Plan>, Error> {
        if iterations == 0 || best.as_ref().is_some_and(|b| b.moved == 0) {
            return Ok(best);
        }
        if exact::solve(self, &mut best, iterations) {
            if let Some(b) = best.as_mut() {
                b.moved = self.verify(&b.owners)?;
            }
            return Ok(best);
        }
        let n = self.slots()?;
        let mut state = State {
            p: self,
            owner: self.keys.iter().map(|k| k.owner).collect(),
            load: vec![vec![0; n]; self.capacity.len()],
            tabu: vec![0; self.keys.len()],
            charge: 0,
            work: 0,
            mass: 0,
            excess: vec![0; self.capacity.len()],
        };
        // The smallest positive difference of charges is at least their gcd.
        // Use this as the strict improvement step even when weights rescale.
        let mut unit = 0;
        for k in &self.keys {
            let mut weight = u64::from(k.weight);
            while weight != 0 {
                (unit, weight) = (weight, unit % weight);
            }
            state.mass += i128::from(k.weight) * n as i128;
            for (l, &w) in state.load[k.owner].iter_mut().zip(&k.work) {
                *l += u64::from(w);
                state.work += i128::from(w);
            }
        }
        let mut slack = vec![0; n];
        for (t, available) in slack.iter_mut().enumerate() {
            let used = state.load.iter().map(|l| u128::from(l[t])).sum::<u128>();
            let total = self.capacity.iter().map(|c| u128::from(c[t])).sum::<u128>();
            let Some(left) = total.checked_sub(used) else {
                return Ok(None);
            };
            *available = left;
        }
        state.mass = state.mass.max(1);
        for s in 0..state.load.len() {
            state.refresh(s);
        }
        let lower = state.seed(iterations);
        if lower > self.budget {
            return Ok(None);
        }
        // Two starts: cheapest departures, then required arrivals from the
        // original overloads. Keep the best map across both searches.
        for step in 0..=iterations {
            if state.charge <= self.budget
                && best.as_ref().is_none_or(|b| state.charge < b.moved)
                && state.excess.iter().all(|&v| v == 0)
            {
                match &mut best {
                    Some(b) => {
                        b.owners.copy_from_slice(&state.owner);
                        b.moved = state.charge;
                    }
                    None => {
                        best = Some(Plan {
                            owners: state.owner.clone(),
                            moved: state.charge,
                        })
                    }
                }
            }
            if step == iterations || best.as_ref().is_some_and(|b| b.moved == lower) {
                break;
            }
            if step > 0 && step == iterations / 2 {
                for (i, k) in self.keys.iter().enumerate() {
                    state.transfer(i, k.owner, 0);
                }
                state.charge = 0;
                for s in 0..state.load.len() {
                    state.refresh(s);
                }
                state.fill(iterations, &slack);
                if state.excess.iter().all(|&v| v == 0) {
                    continue;
                }
            }
            let mut choice = None;
            let mut score = (i128::MAX, u64::MAX);
            let goal = best.as_ref().map_or(self.budget, |b| b.moved - unit);
            for (i, k) in self.keys.iter().enumerate() {
                let a = state.owner[i];
                if k.pinned || state.tabu[i] > step {
                    continue;
                }
                // When capacity is satisfied the only remaining conflict is movement.
                if state.excess[a] == 0 && (state.charge <= goal || a == k.owner) {
                    continue;
                }
                for b in 0..state.load.len() {
                    if a == b {
                        continue;
                    }
                    let z = state.candidate(i, b, None, goal);
                    if z < score {
                        score = z;
                        choice = Some((i, b, None));
                    }
                }
                for (j, other) in self.keys.iter().enumerate() {
                    let b = state.owner[j];
                    if a == b || other.pinned || state.tabu[j] > step {
                        continue;
                    }
                    let z = state.candidate(i, b, Some(j), goal);
                    if z < score {
                        score = z;
                        choice = Some((i, b, Some(j)));
                    }
                }
            }
            let Some((i, b, j)) = choice else {
                if !state.tabu.iter().any(|&t| t > step) {
                    break;
                }
                continue;
            };
            let a = state.owner[i];
            let until = step.saturating_add(2 + step % 7);
            state.transfer(i, b, until);
            if let Some(j) = j {
                state.transfer(j, a, until);
            }
            state.charge = score.1;
            state.refresh(a);
            state.refresh(b);
        }
        if let Some(b) = best.as_mut() {
            b.moved = self.verify(&b.owners)?;
        }
        Ok(best)
    }
}
impl State<'_> {
    fn refresh(&mut self, s: usize) {
        self.excess[s] = self.load[s]
            .iter()
            .zip(&self.p.capacity[s])
            .map(|(&x, &c)| x.saturating_sub(c))
            .map(u128::from)
            .sum();
    }
    fn transfer(&mut self, i: usize, b: usize, until: usize) {
        let a = self.owner[i];
        for (t, &w) in self.p.keys[i].work.iter().enumerate() {
            self.load[a][t] -= u64::from(w);
            self.load[b][t] += u64::from(w);
        }
        self.owner[i] = b;
        self.tabu[i] = until;
    }
    fn candidate(&self, i: usize, b: usize, j: Option<usize>, goal: u64) -> (i128, u64) {
        let a = self.owner[i];
        let mut cost = self.charge;
        let mut change = |id: usize, to: usize| {
            let k = &self.p.keys[id];
            if k.owner != self.owner[id] {
                cost -= u64::from(k.weight);
            }
            if k.owner != to {
                cost += u64::from(k.weight);
            }
        };
        change(i, b);
        if let Some(j) = j {
            change(j, a);
        }
        let mut delta = -(self.excess[a] as i128) - self.excess[b] as i128;
        for (t, &x) in self.p.keys[i].work.iter().enumerate() {
            let y = j.map_or(0, |id| u64::from(self.p.keys[id].work[t]));
            let x = u64::from(x);
            delta += i128::from((self.load[a][t] - x + y).saturating_sub(self.p.capacity[a][t]));
            delta += i128::from((self.load[b][t] - y + x).saturating_sub(self.p.capacity[b][t]));
        }
        // Compare excess / mean slot work + movement violation / mean weight.
        // Cross-multiply the changes, not absolute totals, to stay in i128.
        // Two keys affect at most 2^42 work and 2^33 charge per move.
        let penalty =
            i128::from(cost.saturating_sub(goal)) - i128::from(self.charge.saturating_sub(goal));
        (delta * self.mass + penalty * self.work, cost)
    }
}
