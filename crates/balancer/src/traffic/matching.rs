//! Independent minimum-cost assignments give a lower bound on movement.
//! Group each key in at most one slot where it uses more than half of
//! every site's nominal capacity. Group members need distinct sites.
//! Ignore interactions between groups and leave ungrouped keys at home.
//! If that map passes the full check, it attains the bound.
use super::{Burst, Error, Plan, Queue, Safety, Snapshot};

// Rectangular Hungarian algorithm. Rows are keys, columns are sites.
// Column zero temporarily holds the unmatched row. A missing edge cannot
// beat any legal matching (at most 32 charges, each scaled by at most 33).
const MISSING: i64 = 1 << 45;
fn assign(cost: &[Vec<i64>]) -> Option<Vec<usize>> {
    let m = cost.first()?.len();
    let mut row = vec![0; m + 1];
    let mut prev = vec![0; m + 1];
    let mut u = vec![0; cost.len() + 1];
    let mut v = vec![0; m + 1];
    for i in 1..=cost.len() {
        row[0] = i;
        let mut j = 0;
        let mut seen = vec![false; m + 1];
        let mut slack = vec![i64::MAX; m + 1];
        while row[j] != 0 {
            seen[j] = true;
            let r = row[j];
            let mut next = 0;
            for s in 1..=m {
                if seen[s] {
                    continue;
                }
                let reduced = cost[r - 1][s - 1] - u[r] - v[s];
                if reduced < slack[s] {
                    slack[s] = reduced;
                    prev[s] = j;
                }
                if slack[s] < slack[next] {
                    next = s;
                }
            }
            let delta = slack[next];
            for s in 0..=m {
                if seen[s] {
                    u[row[s]] += delta;
                    v[s] -= delta;
                } else {
                    slack[s] -= delta;
                }
            }
            j = next;
        }
        while j != 0 {
            row[j] = row[prev[j]];
            j = prev[j];
        }
    }
    let mut sites = vec![0; cost.len()];
    for (s, &i) in row[1..].iter().enumerate() {
        if i > 0 {
            if cost[i - 1][s] == MISSING {
                return None;
            }
            sites[i - 1] = s;
        }
    }
    Some(sites)
}

pub(super) fn solve(
    p: &Snapshot,
    b: &[Burst],
    g: &[u64],
    q: &[Queue],
    r: u64,
    rounds: usize,
) -> Result<Option<Plan>, Error> {
    let m = q.len();
    if rounds == 0 || !(2..=32).contains(&m) || p.keys.len() > 512 || g.len() > 128 {
        return Ok(None);
    }
    let mut max_cap = vec![0; g.len()];
    for cap in &p.capacity {
        for (largest, &x) in max_cap.iter_mut().zip(cap) {
            *largest = x.max(*largest);
        }
    }
    let mut groups = vec![Vec::new(); g.len()];
    for (i, key) in p.keys.iter().enumerate() {
        if let Some(t) = key
            .work
            .iter()
            .zip(&max_cap)
            .position(|(&w, &c)| 2 * u64::from(w) > c)
        {
            groups[t].push(i);
            if groups[t].len() > m {
                return Ok(None);
            }
        }
    }
    let mut owners: Vec<_> = p.keys.iter().map(|k| k.owner).collect();
    let mut moved = 0;
    for (t, ids) in groups.iter().enumerate().filter(|(_, ids)| !ids.is_empty()) {
        let mut cost = vec![vec![MISSING; m]; ids.len()];
        for (&i, row) in ids.iter().zip(&mut cost) {
            let k = &p.keys[i];
            let work = u64::from(k.work[t]);
            // A burst confined to this key and slot is admissible.
            let extra = r.min(g[t]).min(u64::from(b[i].total.min(b[i].peaks[t])));
            for (s, queue) in q.iter().enumerate() {
                if work > p.capacity[s][t]
                    || u128::from(work + extra)
                        > u128::from(queue.service[t]) + u128::from(queue.limit)
                {
                    continue;
                }
                if s == k.owner {
                    row[s] = 0;
                } else if !k.pinned {
                    // Prefer fewer moves at equal charge. A one-unit
                    // improvement still dominates the entire tie-break.
                    row[s] = i64::from(k.weight) * (m as i64 + 1) + 1;
                }
            }
        }
        let Some(sites) = assign(&cost) else {
            return Ok(None);
        };
        for (&i, s) in ids.iter().zip(sites) {
            owners[i] = s;
            let k = &p.keys[i];
            if s != k.owner {
                moved += u64::from(k.weight);
            }
        }
    }
    if owners.iter().zip(&p.keys).all(|(&s, k)| s == k.owner) || moved > p.budget {
        return Ok(None);
    }
    match p.certify_map(&owners, b, g, q, r, true) {
        Ok(Safety::Through(x)) if x == r => Ok(Some(Plan { owners, moved })),
        Ok(_) | Err(Error::InvalidMap) => Ok(None),
        Err(e) => Err(e),
    }
}
