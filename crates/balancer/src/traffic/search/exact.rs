//! Branch over all destinations when the product of domain sizes is small.
//! Pinned, unaffordable and zero-work keys need never branch.
use super::{Plan, Snapshot};

pub(super) fn solve(p: &Snapshot, best: &mut Option<Plan>, rounds: usize) -> bool {
    if p.capacity.len() == 1 {
        return true;
    }
    let mut leaves = 1;
    let limit = rounds.saturating_mul(1024).min(65_536);
    let mut free = Vec::new();
    for (id, k) in p.keys.iter().enumerate() {
        if !k.pinned && u64::from(k.weight) <= p.budget && k.work.iter().any(|&x| x > 0) {
            if leaves > limit / p.capacity.len() {
                return false;
            }
            leaves *= p.capacity.len();
            free.push(id);
        }
    }
    let mut space = p.capacity.clone();
    let mut owners: Vec<_> = p.keys.iter().map(|k| k.owner).collect();
    for (id, k) in p.keys.iter().enumerate() {
        if free.contains(&id) {
            continue;
        }
        for (v, &w) in space[k.owner].iter_mut().zip(&k.work) {
            let Some(left) = v.checked_sub(u64::from(w)) else {
                return true;
            };
            *v = left;
        }
    }
    free.sort_unstable_by_key(|&i| std::cmp::Reverse(p.keys[i].weight));
    place(p, &free, &mut space, &mut owners, 0, best);
    true
}

fn place(
    p: &Snapshot,
    remaining: &[usize],
    space: &mut [Vec<u64>],
    owners: &mut [usize],
    cost: u64,
    best: &mut Option<Plan>,
) {
    let Some((&i, rest)) = remaining.split_first() else {
        match best {
            Some(b) => {
                b.owners.copy_from_slice(owners);
                b.moved = cost;
            }
            None => {
                *best = Some(Plan {
                    owners: owners.to_vec(),
                    moved: cost,
                })
            }
        }
        return;
    };
    let key = &p.keys[i];
    for s in std::iter::once(key.owner).chain((0..space.len()).filter(|&s| s != key.owner)) {
        let moved = cost
            + if s != key.owner {
                u64::from(key.weight)
            } else {
                0
            };
        if moved > p.budget || best.as_ref().is_some_and(|b| moved >= b.moved) {
            break;
        }
        if key
            .work
            .iter()
            .zip(&space[s])
            .any(|(&v, &left)| u64::from(v) > left)
        {
            continue;
        }
        owners[i] = s;
        for (left, &w) in space[s].iter_mut().zip(&key.work) {
            *left -= u64::from(w);
        }
        place(p, rest, space, owners, moved, best);
        for (left, &w) in space[s].iter_mut().zip(&key.work) {
            *left += u64::from(w);
        }
    }
}
