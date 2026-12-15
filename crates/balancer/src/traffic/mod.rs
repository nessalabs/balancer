//! Opt-in traffic planning. One sticky map covers all forecast slots. The
//! caller owns history, headroom and the remaining rolling movement budget.
//! See also [BurstIndex] for exact verification of a fixed map under bursts.
mod active;
mod bank;
mod columns;
mod coordinated;
mod dispatch;
mod domain;
mod history;
pub use history::{AppliedMove, MovementHistory};
mod index;
pub use bank::{IntervalBank, RepairStats};
pub use index::{Burst, BurstIndex, Certificates};
use serde::{Deserialize, Serialize};

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("invalid key, owner, horizon or dimensions")]
    Shape,
    #[error("infeasible candidate map")]
    InvalidMap,
    #[error("unexpired movement charges exceed the window budget")]
    HistoryOverBudget,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Key {
    pub owner: usize,
    pub pinned: bool,
    /// Reference mass charged once for changing this key.
    pub weight: u32,
    /// Predicted service work by slot. Use one slot for a current snapshot.
    pub work: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub keys: Vec<Key>,
    /// Available work after reservations, indexed by server then slot.
    pub capacity: Vec<Vec<u64>>,
    /// Deduct unexpired historical movement before passing this budget.
    pub budget: u64,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Plan {
    pub owners: Vec<usize>,
    /// Total charge, not a move count. Diff owners to record even free moves.
    pub moved: u64,
}

impl Snapshot {
    fn slots(&self) -> Result<usize, Error> {
        let t = self.capacity.first().map_or(0, Vec::len);
        if t == 0
            || t > 512
            || self.keys.len() > i32::MAX as usize
            || self.capacity.iter().any(|r| r.len() != t)
            || self
                .keys
                .iter()
                .any(|k| k.owner >= self.capacity.len() || k.work.len() != t)
        {
            return Err(Error::Shape);
        }
        Ok(t)
    }

    /// Independent check from raw inputs. Returns the exact movement charge.
    pub fn verify(&self, owners: &[usize]) -> Result<u64, Error> {
        self.slots()?;
        if owners.len() != self.keys.len() {
            return Err(Error::Shape);
        }
        let mut remaining = self.capacity.clone();
        let mut paid = 0;
        for (k, &to) in self.keys.iter().zip(owners) {
            let row = remaining.get_mut(to).ok_or(Error::Shape)?;
            if to != k.owner {
                if k.pinned {
                    return Err(Error::InvalidMap);
                }
                paid += u64::from(k.weight);
            }
            for (free, &w) in row.iter_mut().zip(&k.work) {
                *free = free.checked_sub(u64::from(w)).ok_or(Error::InvalidMap)?;
            }
        }
        if paid > self.budget {
            return Err(Error::InvalidMap);
        }
        Ok(paid)
    }

    /// Repair overloads without moving already settled keys. None means
    /// search failure, including when a swap would be needed. It is never an
    /// infeasibility proof. No change if the old map is feasible.
    pub fn repair(&self) -> Result<Option<Plan>, Error> {
        let n = self.slots()?;
        let mut owners: Vec<_> = self.keys.iter().map(|k| k.owner).collect();
        let mut loads = vec![vec![0u64; n]; self.capacity.len()];
        for k in &self.keys {
            for (v, &w) in loads[k.owner].iter_mut().zip(&k.work) {
                *v += u64::from(w);
            }
        }
        let mut order = Vec::new();
        for (i, k) in self.keys.iter().enumerate().filter(|(_, k)| !k.pinned) {
            let gain: u64 = (0..n)
                .map(|t| {
                    u64::from(k.work[t])
                        .min(loads[k.owner][t].saturating_sub(self.capacity[k.owner][t]))
                })
                .sum();
            if gain > 0 {
                order.push((i, gain, u64::from(k.weight)));
            }
        }
        // Sort by overload relief / reference mass, using exact cross products.
        order.sort_unstable_by(|&(i, a, w), &(j, b, v)| {
            (u128::from(b) * u128::from(w))
                .cmp(&(u128::from(a) * u128::from(v)))
                .then_with(|| b.cmp(&a))
                .then_with(|| i.cmp(&j))
        });
        let mut changes = Vec::new();
        let mut paid = 0;
        for (i, _, weight) in order {
            if weight > self.budget - paid {
                continue;
            }
            let k = &self.keys[i];
            let src = k.owner;
            if !(0..n).any(|t| k.work[t] > 0 && loads[src][t] > self.capacity[src][t]) {
                continue;
            }
            // Choose the feasible destination with least peak utilization.
            let mut best = None;
            for (s, row) in loads.iter().enumerate() {
                if s == src {
                    continue;
                }
                let mut peak = 0;
                let mut fits = true;
                for (t, &used) in row.iter().enumerate() {
                    let after = used + u64::from(k.work[t]);
                    let cap = self.capacity[s][t];
                    if after > cap {
                        fits = false;
                        break;
                    }
                    peak = peak.max((u128::from(after) << 32) / u128::from(cap.max(1)));
                }
                if fits && best.is_none_or(|(p, _)| peak < p) {
                    best = Some((peak, s));
                }
            }
            if let Some((_, dest)) = best {
                for (t, &w) in k.work.iter().enumerate() {
                    loads[src][t] -= u64::from(w);
                    loads[dest][t] += u64::from(w);
                }
                owners[i] = dest;
                paid += weight;
                changes.push(i);
            }
        }
        // Remove redundant moves before applying the budget.
        for i in changes.into_iter().rev() {
            let k = &self.keys[i];
            if (0..n).all(|t| loads[k.owner][t] + u64::from(k.work[t]) <= self.capacity[k.owner][t])
            {
                for (t, &w) in k.work.iter().enumerate() {
                    loads[owners[i]][t] -= u64::from(w);
                    loads[k.owner][t] += u64::from(w);
                }
                owners[i] = k.owner;
                paid -= u64::from(k.weight);
            }
        }
        if paid > self.budget {
            return Ok(None);
        }
        match self.verify(&owners) {
            Ok(moved) => Ok(Some(Plan { owners, moved })),
            Err(Error::InvalidMap) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

mod matching;
mod partition;
mod reduction;
mod robust;
pub use robust::SearchOutcome;
mod search;

/// End-of-slot service in the same units as key work. The forecast placement
/// limits may reserve some of this service as headroom.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Queue {
    pub service: Vec<u64>,
    pub initial: u64,
    pub limit: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Safety {
    /// Nominal traffic alone breaks at least one end-of-slot limit.
    NominalViolation,
    /// Largest safe budget up to the requested amount (possibly zero).
    Through(u64),
    /// Bounded checking stopped before proving a result.
    Unresolved,
}

impl Snapshot {
    /// Independently recheck a fixed sticky map and certify all its queues.
    /// Each burst row is aligned with the corresponding key. Only the server
    /// under test receives extra work, which is sufficient because the set of
    /// allowed bursts is closed under deleting traffic. This convenience call
    /// rebuilds indexes. Retain a BurstIndex per channel for repeated edits.
    pub fn certify_map(
        &self,
        owners: &[usize],
        bursts: &[Burst],
        inlet: &[u64],
        queues: &[Queue],
        requested: u64,
        allow_flow: bool,
    ) -> Result<Safety, Error> {
        self.verify(owners)?;
        let n = inlet.len();
        if n != self.capacity[0].len()
            || queues.len() != self.capacity.len()
            || queues.iter().any(|q| q.service.len() != n)
            || bursts.len() != owners.len()
            || bursts.iter().any(|b| b.peaks.len() != n)
        {
            return Err(Error::Shape);
        }
        let mut grouped = vec![Vec::new(); queues.len()];
        let mut load = vec![vec![0u64; n]; queues.len()];
        for ((k, &s), b) in self.keys.iter().zip(owners).zip(bursts) {
            if requested > 0
                && b.total > 0
                && b.peaks.iter().zip(inlet).any(|(&x, &g)| x > 0 && g > 0)
            {
                grouped[s].push(b.clone());
            }
            for (v, &w) in load[s].iter_mut().zip(&k.work) {
                *v += u64::from(w);
            }
        }
        // Global tolerance is the minimum over sites. A later site can
        // settle that minimum even if an earlier interval was ambiguous.
        let (mut low, mut high) = (requested, requested);
        for ((keys, base), q) in grouped.into_iter().zip(load).zip(queues) {
            if keys.is_empty() || high == 0 || !allow_flow {
                // The nominal backlog dominates the net input of every
                // interval ending here. Even spending the entire available
                // burst on that interval cannot break a larger margin.
                let extra = high.min(keys.iter().map(|b| u64::from(b.total)).sum());
                let mut backlog = u128::from(q.initial);
                let mut peak = 0;
                for (&w, &v) in base.iter().zip(&q.service) {
                    backlog = (backlog + u128::from(w)).saturating_sub(u128::from(v));
                    if backlog > u128::from(q.limit) {
                        return Ok(Safety::NominalViolation);
                    }
                    peak = peak.max(backlog);
                }
                if peak + u128::from(extra) <= u128::from(q.limit) {
                    continue;
                }
            }
            let index = BurstIndex::new(n, keys)?;
            if allow_flow {
                match index.safe_through(inlet, &base, q, high)? {
                    Safety::Through(r) => (low, high) = (r, r),
                    status => return Ok(status),
                }
            } else {
                let Some((lower, upper)) = index.safe_bounds(inlet, &base, q, high)? else {
                    return Ok(Safety::NominalViolation);
                };
                low = low.min(lower);
                high = high.min(upper);
            }
        }
        Ok(if low == high {
            Safety::Through(low)
        } else {
            Safety::Unresolved
        })
    }
}
