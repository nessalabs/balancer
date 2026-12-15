//! Deleting keys relaxes every capacity and queue constraint and never
//! increases the charge. Restoring them at home costs nothing. If the
//! lifted map is safe and attains the relaxed lower bound, it is optimal.
use super::{Burst, Error, Plan, Queue, Safety, SearchOutcome, Snapshot};

pub(super) fn activity(k: &super::Key, b: &Burst, inlet: &[u64], requested: u64) -> u64 {
    k.work
        .iter()
        .enumerate()
        .map(|(t, &w)| {
            u64::from(w)
                + requested
                    .min(inlet[t])
                    .min(u64::from(b.total.min(b.peaks[t])))
        })
        .max()
        .unwrap()
}

impl Snapshot {
    pub(super) fn reduce(
        &self,
        bursts: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
        iterations: usize,
    ) -> Result<Option<SearchOutcome>, Error> {
        let mut ids = Vec::new();
        let mut total = 0u64;
        for (i, (k, b)) in self.keys.iter().zip(bursts).enumerate() {
            let peak = activity(k, b, inlet, requested);
            if peak > 0 {
                total += peak;
                ids.push((peak, i));
            }
        }
        let idle = self.keys.len() != ids.len();
        // Try one relaxed price search when a tier of keys has less
        // combined peak work than even the smallest retained key. This
        // rule picks a trial only. The proof does not depend on a gap.
        let mut keep = ids.len();
        if (2..=32).contains(&queues.len()) && inlet.len() <= 128 && ids.len() > 2 {
            let count = ids.len().min(256);
            if count < ids.len() {
                ids.select_nth_unstable_by(count, |a, b| b.cmp(a));
            }
            ids[..count].sort_unstable_by(|a, b| b.cmp(a));
            for (j, &(peak, _)) in ids[..count].iter().enumerate() {
                total -= peak;
                if j > 0 && total < peak && ids.len() - j > queues.len() {
                    keep = j + 1;
                }
            }
        }
        if keep < ids.len()
            && !super::domain::possible(self, bursts, inlet, queues, requested, &mut Vec::new())
        {
            return Ok(Some(SearchOutcome::Infeasible));
        }
        // A zero peak means zero nominal work AND no admissible extra in
        // any slot. Dropping only such keys preserves even infeasibility.
        // A positive tier may have to move. If restoring it fails, retry
        // with all active keys and the original work allowance.
        let mut fallback: Option<Plan> = None;
        for count in [keep, ids.len()] {
            let exact = count == ids.len();
            if exact && !idle {
                if let Some(plan) = fallback {
                    return Self::compare_lift(
                        plan,
                        self.solve_active(bursts, inlet, queues, requested, iterations)?,
                    )
                    .map(Some);
                }
                break;
            }
            ids[..count].sort_unstable_by_key(|x| x.1);
            let subset = &ids[..count];
            let (mut small, rows) = self.subset(bursts, subset);
            let adjusted = if exact {
                None
            } else {
                small.round_limits(&rows, inlet, queues, requested)
            };
            let result = small.solve_active(
                &rows,
                inlet,
                adjusted.as_deref().unwrap_or(queues),
                requested,
                iterations,
            )?;
            let optimal = matches!(result, SearchOutcome::Optimal(_));
            let plan = match result {
                SearchOutcome::Optimal(p) | SearchOutcome::Feasible(p) => self.restore(p, subset),
                other if exact => {
                    return match fallback {
                        Some(plan) => Self::compare_lift(plan, other).map(Some),
                        None => Ok(Some(other)),
                    };
                }
                _ => continue,
            };
            match self.certify_map(&plan.owners, bursts, inlet, queues, requested, true) {
                Ok(Safety::Through(r)) if r == requested => {
                    if self.verify(&plan.owners)? != plan.moved {
                        return Err(Error::InvalidMap);
                    }
                    if !optimal && !exact {
                        fallback = Some(plan);
                        continue;
                    }
                    let result = if optimal {
                        SearchOutcome::Optimal(plan)
                    } else {
                        SearchOutcome::Feasible(plan)
                    };
                    return match fallback {
                        Some(plan) => Self::compare_lift(plan, result).map(Some),
                        None => Ok(Some(result)),
                    };
                }
                Ok(_) | Err(Error::InvalidMap) if !exact => {}
                Ok(_) => return Err(Error::InvalidMap),
                Err(e) => return Err(e),
            }
        }
        Ok(None)
    }

    // A feasible lift cannot displace a cheaper unreduced candidate.
    // A disagreement with an exact proof is an internal verification error.
    fn compare_lift(plan: Plan, result: SearchOutcome) -> Result<SearchOutcome, Error> {
        match &result {
            SearchOutcome::Infeasible => Err(Error::InvalidMap),
            SearchOutcome::Optimal(p) if p.moved > plan.moved => Err(Error::InvalidMap),
            SearchOutcome::Unresolved => Ok(SearchOutcome::Feasible(plan)),
            SearchOutcome::Feasible(p) if p.moved > plan.moved => Ok(SearchOutcome::Feasible(plan)),
            _ => Ok(result),
        }
    }

    // The retained workload and every cut value lie on the same integer
    // lattice. Service remainders are irrelevant only if their sum cannot
    // carry into the next unit on ANY interval, including initial debt.
    fn round_limits(
        &mut self,
        rows: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
    ) -> Option<Vec<Queue>> {
        let mut unit = requested;
        let work = self.keys.iter().flat_map(|k| k.work.iter().copied());
        let peaks = rows
            .iter()
            .flat_map(|b| b.peaks.iter().copied().chain([b.total]));
        for mut x in inlet
            .iter()
            .copied()
            .chain(work.chain(peaks).map(u64::from))
        {
            while x != 0 {
                (unit, x) = (x, unit % x);
            }
            if unit == 1 {
                return None;
            }
        }
        if unit == 0 {
            return None;
        }
        for c in self.capacity.iter_mut().flatten() {
            *c -= *c % unit;
        }
        let mut adjusted = queues.to_vec();
        for q in &mut adjusted {
            let late = q.limit % unit;
            let start = (i128::from(q.limit) - i128::from(q.initial)).rem_euclid(i128::from(unit));
            let residues = q
                .service
                .iter()
                .map(|&x| u128::from(x % unit))
                .sum::<u128>();
            if residues + u128::from(late.max(start as u64)) < u128::from(unit) {
                for x in &mut q.service {
                    *x -= *x % unit;
                }
            }
        }
        Some(adjusted)
    }

    pub(super) fn subset(&self, bursts: &[Burst], ids: &[(u64, usize)]) -> (Self, Vec<Burst>) {
        (
            Self {
                keys: ids.iter().map(|&(_, i)| self.keys[i].clone()).collect(),
                capacity: self.capacity.clone(),
                budget: self.budget,
            },
            ids.iter().map(|&(_, i)| bursts[i].clone()).collect(),
        )
    }

    pub(super) fn restore(&self, p: Plan, ids: &[(u64, usize)]) -> Plan {
        let mut owners: Vec<_> = self.keys.iter().map(|k| k.owner).collect();
        for (&(_, i), s) in ids.iter().zip(p.owners) {
            owners[i] = s;
        }
        Plan {
            owners,
            moved: p.moved,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::Key;

    #[test]
    fn service_rounding_checks_carry_and_initial_debt() {
        for unit in [2u32, 7, 100, u32::MAX] {
            let mut p = Snapshot {
                keys: vec![Key {
                    owner: 0,
                    work: vec![unit, unit],
                    weight: 1,
                    pinned: false,
                }],
                budget: 1,
                capacity: vec![vec![u64::from(unit) * 2 - 1; 2]],
            };
            let b = [Burst {
                total: unit,
                peaks: vec![unit; 2],
            }];
            let d = u64::from(unit);
            let q = |initial, service| Queue {
                initial,
                service,
                limit: 0,
            };
            let cases = [
                q(0, vec![d, 2 * d - 1]),
                q(0, vec![d + 1, 2 * d - 1]),
                q(1, vec![d + 1, d]),
            ];
            let v = p.round_limits(&b, &[d, d], &cases, d).unwrap();
            assert_eq!(p.capacity[0], [d, d]);
            assert_eq!(v[0].service, [d, d]);
            assert_eq!(v[1].service, cases[1].service);
            assert_eq!(v[2].service, cases[2].service);
        }
    }
}
