//! A saturated slot forces every server to fill its residual capacity exactly.
//! Enumerate partitions for that slot alone. A cheapest partition that also
//! passes the original constraints attains a global movement lower bound.
use super::{Burst, Error, Plan, Queue, Safety, Snapshot};

struct Menu {
    site: usize,
    choices: Vec<(u64, usize)>,
}

struct Search {
    fuel: usize,
    price: u64,
    masks: Vec<usize>,
}

impl Search {
    fn visit(&mut self, menus: &[Menu], free: usize, cost: u64, path: &mut [usize]) {
        let Some((menu, rest)) = menus.split_first() else {
            if free == 0 {
                self.price = cost;
                self.masks.copy_from_slice(path);
            }
            return;
        };
        for &(charge, mask) in &menu.choices {
            if self.fuel == 0 || cost + charge >= self.price {
                break;
            }
            self.fuel -= 1;
            if free & mask == mask {
                path[menu.site] = mask;
                self.visit(rest, free ^ mask, cost + charge, path);
            }
        }
    }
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
    if rounds == 0 || !(2..=32).contains(&m) {
        return Ok(None);
    }
    let mut ids = Vec::new();
    for (i, k) in p.keys.iter().enumerate() {
        if !k.pinned && u64::from(k.weight) <= p.budget {
            ids.push(i);
            if ids.len() > 18 {
                return Ok(None);
            }
        }
    }
    let count = 1usize << ids.len();
    let fuel = rounds.saturating_mul(128).min(1 << 20);
    if ids.is_empty() || count > fuel / m {
        return Ok(None);
    }
    let Some(t) = (0..g.len()).find(|&t| {
        let cap: u128 = p.capacity.iter().map(|v| u128::from(v[t])).sum();
        cap > 0 && cap == p.keys.iter().map(|k| u128::from(k.work[t])).sum::<u128>()
    }) else {
        return Ok(None);
    };
    let mut room: Vec<_> = p.capacity.iter().map(|row| row[t]).collect();
    let mut home = vec![0usize; m];
    for (i, k) in p.keys.iter().enumerate() {
        if let Ok(j) = ids.binary_search(&i) {
            home[k.owner] |= 1 << j;
        } else if let Some(left) = room[k.owner].checked_sub(u64::from(k.work[t])) {
            room[k.owner] = left;
        } else {
            return Ok(None);
        }
    }
    let mut sums = vec![(0u64, 0u64); count];
    for mask in 1..count {
        let (work, price) = sums[mask & (mask - 1)];
        let k = &p.keys[ids[mask.trailing_zeros() as usize]];
        sums[mask] = (work + u64::from(k.work[t]), price + u64::from(k.weight));
    }
    let mut menus = Vec::new();
    for (site, target) in room.into_iter().enumerate() {
        let mut choices = Vec::new();
        for (mask, &(work, _)) in sums.iter().enumerate() {
            if work == target {
                choices.push((sums[mask & !home[site]].1, mask));
                if choices.len() > 1024 {
                    return Ok(None);
                }
            }
        }
        if choices.is_empty() {
            return Ok(None);
        }
        choices.sort_unstable();
        menus.push(Menu { site, choices });
    }
    menus.sort_unstable_by_key(|menu| menu.choices.len());
    let limit = p.budget.min(sums[count - 1].1) + 1;
    let mut search = Search {
        fuel,
        price: limit,
        masks: vec![0; m],
    };
    search.visit(&menus, count - 1, 0, &mut vec![0; m]);
    if search.fuel == 0 || search.price == limit {
        return Ok(None);
    }
    let mut owners: Vec<_> = p.keys.iter().map(|k| k.owner).collect();
    for (s, &mask) in search.masks.iter().enumerate() {
        for (j, &i) in ids.iter().enumerate() {
            if mask & (1 << j) != 0 {
                owners[i] = s;
            }
        }
    }
    let moved = search.price;
    if p.verify(&owners) != Ok(moved)
        || p.certify_map(&owners, b, g, q, r, true)? != Safety::Through(r)
    {
        return Ok(None);
    }
    Ok(Some(Plan { owners, moved }))
}
