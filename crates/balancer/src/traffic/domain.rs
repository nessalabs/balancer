//! Necessary conditions from the traffic that cannot leave a site.
//! A movable key needs at least one compatible site even after removing
//! every other movable key. A key excluded at home must pay its charge.
use super::{Burst, Queue, Snapshot};

// A feasible key-by-slot allocation stays feasible for any ownership map.
// Pooling service can only lower total backlog. Reject only when a concrete
// trace violates even that relaxation, never on summed individual peaks.
pub(super) fn pooled(
    p: &Snapshot,
    bursts: &[Burst],
    inlet: &[u64],
    queues: &[Queue],
    requested: u64,
) -> bool {
    let mut work = vec![0u64; inlet.len()];
    let mut room = inlet.to_vec();
    let mut left = requested;
    for (key, burst) in p.keys.iter().zip(bursts) {
        let mut remaining = u64::from(burst.total).min(left);
        for (t, &w) in key.work.iter().enumerate() {
            work[t] += u64::from(w);
            let x = remaining.min(room[t]).min(u64::from(burst.peaks[t]));
            remaining -= x;
            left -= x;
            room[t] -= x;
        }
    }
    let mut backlog = queues.iter().map(|q| u128::from(q.initial)).sum::<u128>();
    let limit = queues.iter().map(|q| u128::from(q.limit)).sum::<u128>();
    for (t, w) in work.into_iter().enumerate() {
        let cap = p
            .capacity
            .iter()
            .map(|row| u128::from(row[t]))
            .sum::<u128>();
        let service = queues
            .iter()
            .map(|q| u128::from(q.service[t]))
            .sum::<u128>();
        backlog =
            (backlog + u128::from(w) + u128::from(inlet[t] - room[t])).saturating_sub(service);
        if u128::from(w) > cap || backlog > limit {
            return false;
        }
    }
    true
}

pub(super) fn possible(
    p: &Snapshot,
    bursts: &[Burst],
    inlet: &[u64],
    queues: &[Queue],
    requested: u64,
    forced: &mut Vec<(usize, usize)>,
) -> bool {
    let m = queues.len();
    let t = inlet.len();
    // Bound the optional scan independently of all search allowances.
    if p.keys.len().max(1) > (1 << 22) / m / t {
        return true;
    }
    let fixed = |i: usize| p.keys[i].pinned || u64::from(p.keys[i].weight) > p.budget;
    let mut rows = vec![vec![(0u64, 0u64); t]; m];
    for (i, k) in p.keys.iter().enumerate() {
        if fixed(i) {
            let b = &bursts[i];
            for (j, cell) in rows[k.owner].iter_mut().enumerate() {
                cell.0 += u64::from(k.work[j]);
                cell.1 += u64::from(b.total.min(b.peaks[j]));
            }
        }
    }
    let fits = |s: usize, extra: Option<usize>| {
        let q = &queues[s];
        let mut nominal = u128::from(q.initial);
        for (j, &(mut w, mut peak)) in rows[s].iter().enumerate() {
            if let Some(i) = extra {
                let b = &bursts[i];
                w += u64::from(p.keys[i].work[j]);
                peak += u64::from(b.total.min(b.peaks[j]));
            }
            if w > p.capacity[s][j] {
                return false;
            }
            let service = u128::from(q.service[j]);
            nominal += u128::from(w);
            // Use no extra work in previous slots, then realize the full
            // one-slot allowance here. This is a valid adversarial trace.
            let high = nominal + u128::from(peak.min(inlet[j]).min(requested));
            if high > service + u128::from(q.limit) {
                return false;
            }
            nominal = nominal.saturating_sub(service);
        }
        true
    };
    if (0..m).any(|s| !fits(s, None)) {
        return false;
    }
    let mut remaining = p.budget;
    for (i, k) in p.keys.iter().enumerate() {
        if fixed(i) || fits(k.owner, Some(i)) {
            continue;
        }
        let Some(left) = remaining.checked_sub(u64::from(k.weight)) else {
            return false;
        };
        if let Some(s) = (0..m).find(|&s| s != k.owner && fits(s, Some(i))) {
            forced.push((i, s));
        } else {
            return false;
        }
        remaining = left;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traffic::Key;
    #[test]
    fn mandatory_movement_uses_previous_backlog_but_only_one_burst() {
        let mut p = Snapshot {
            keys: vec![
                Key {
                    owner: 0,
                    weight: 0,
                    pinned: true,
                    work: vec![3, 0],
                },
                Key {
                    owner: 0,
                    weight: 5,
                    pinned: false,
                    work: vec![0, 1],
                },
                Key {
                    owner: 0,
                    weight: 6,
                    pinned: false,
                    work: vec![0, 1],
                },
            ],
            capacity: vec![vec![4, 4]; 2],
            budget: 10,
        };
        let b = vec![
            Burst {
                total: 1,
                peaks: vec![1, 1]
            };
            3
        ];
        let mut q = vec![
            Queue {
                service: vec![1, 1],
                limit: 3,
                initial: 0
            };
            2
        ];
        // At home the first slot leaves two nominal units. Either key
        // alone plus the pinned key can receive two extras at slot 1.
        assert!(!possible(&p, &b, &[2, 2], &q, 2, &mut Vec::new()));
        p.budget = 11;
        assert!(possible(&p, &b, &[2, 2], &q, 2, &mut Vec::new()));
        assert!(p.search_safe(&b, &[2, 2], &q, 2, 10).unwrap().is_some());
        q[1].limit = 0;
        assert!(!possible(&p, &b, &[2, 2], &q, 2, &mut Vec::new()));
        // The shared cap changes this necessary condition.
        assert!(possible(&p, &b, &[2, 2], &q, 1, &mut Vec::new()));
    }
}
