//! Lazy best-first pricing at each origin. Menus are shared across search
//! branches. Every additional arrival or fixed decision can only invalidate
//! entries, so descendants can safely skip everything before the parent's
//! first compatible column.
use super::{BinaryHeap, Error, Packing, Plan, Reverse};

#[derive(Default, Clone, Copy)]
struct Fixed {
    moved: u64,
    stay: u64,
    first: usize,
}
struct Origin {
    ids: Vec<usize>,
    free: usize,
    incoming: Vec<usize>,
    queue: BinaryHeap<Reverse<(u64, u64)>>,
    menu: Vec<(u64, u64)>,
    fixed: Fixed,
}
impl Origin {
    fn price(&self) -> u64 {
        self.menu[self.fixed.first].0
    }
    fn find(
        &mut self,
        z: &mut Packing,
        s: usize,
        cutoff: u64,
        scratch: &mut Vec<usize>,
        work: &mut usize,
    ) -> Result<Option<usize>, Error> {
        let mut j = self.fixed.first;
        while z.fuel > 0 && *work > 0 {
            if j == self.menu.len() {
                let Some(&Reverse((price, mask))) = self.queue.peek() else {
                    break;
                };
                if price >= cutoff {
                    break;
                }
                self.queue.pop();
                *work -= 1;
                let k = if mask == 0 {
                    0
                } else {
                    mask.ilog2() as usize + 1
                };
                if k < self.free {
                    let cost = price + u64::from(z.p.keys[self.ids[k]].weight);
                    if cost <= z.p.budget {
                        self.queue.push(Reverse((cost, mask | (1 << k))));
                    }
                    if k > 0 {
                        let next = cost - u64::from(z.p.keys[self.ids[k - 1]].weight);
                        if next <= z.p.budget {
                            self.queue
                                .push(Reverse((next, (mask ^ (1 << (k - 1))) | (1 << k))));
                        }
                    }
                }
                scratch.clear();
                scratch.extend(
                    self.ids.iter().enumerate().filter_map(|(k, &id)| {
                        (k >= self.free || mask & (1 << k) == 0).then_some(id)
                    }),
                );
                if !z.fits(s, scratch)? {
                    continue;
                }
                self.menu.push((price, mask));
            }
            let (price, mask) = self.menu[j];
            if price >= cutoff {
                break;
            }
            *work = work.saturating_sub(1);
            if mask & self.fixed.moved == self.fixed.moved && mask & self.fixed.stay == 0 {
                if self.incoming.is_empty() {
                    return Ok(Some(j));
                }
                scratch.clear();
                scratch.extend(
                    self.ids.iter().enumerate().filter_map(|(k, &id)| {
                        (k >= self.free || mask & (1 << k) == 0).then_some(id)
                    }),
                );
                scratch.extend_from_slice(&self.incoming);
                if z.fits(s, scratch)? {
                    return Ok(Some(j));
                }
            }
            j += 1;
        }
        Ok(None)
    }
}
struct Search {
    servers: Vec<Origin>,
    limit: u64,
    best: Option<Plan>,
    scratch: Vec<usize>,
    work: usize,
    impact: Vec<u64>,
}
impl Search {
    fn visit(&mut self, z: &mut Packing, lower: u64) -> Result<(), Error> {
        if self.work == 0 || z.fuel == 0 || lower >= self.limit {
            return Ok(());
        }
        self.work -= 1;
        let mut pending = None;
        for s in &self.servers {
            let mut mask = s.menu[s.fixed.first].1 & !s.fixed.moved;
            while mask != 0 {
                let j = mask.trailing_zeros() as usize;
                let i = s.ids[j];
                pending = pending.max(Some((self.impact[i], i, 1u64 << j)));
                mask &= mask - 1;
            }
        }
        // Every selected departure already has a destination. The
        // compatible local minima give a simultaneous feasible map.
        let Some((_, id, bit)) = pending else {
            debug_assert_eq!(z.p.verify(&z.owners), Ok(lower));
            self.limit = lower;
            self.best = Some(Plan {
                owners: z.owners.clone(),
                moved: lower,
            });
            return Ok(());
        };
        let from = z.p.keys[id].owner;
        let mut branches = [(0u64, 0usize, 0usize); 32];
        let mut count = 0;
        // A move preserves the cheapest compatible column at its
        // origin, which already releases this key. Only the destination
        // needs repricing. A stay only invalidates the origin column.
        for (to, server) in self.servers.iter_mut().enumerate() {
            let other = lower - server.price();
            if from == to {
                server.fixed.stay |= bit;
            } else {
                server.incoming.push(id);
            }
            if let Some(ix) =
                server.find(z, to, self.limit - other, &mut self.scratch, &mut self.work)?
            {
                branches[count] = (other + server.menu[ix].0, to, ix);
                count += 1;
            }
            if from == to {
                server.fixed.stay ^= bit;
            } else {
                server.incoming.pop();
            }
        }
        branches[..count].sort_unstable();
        for &(bound, to, ix) in &branches[..count] {
            if bound >= self.limit || self.work == 0 || z.fuel == 0 {
                break;
            }
            let old = self.servers[to].fixed;
            self.servers[to].fixed.first = ix;
            if from == to {
                self.servers[to].fixed.stay |= bit;
            } else {
                self.servers[from].fixed.moved |= bit;
                self.servers[to].incoming.push(id);
                z.owners[id] = to;
            }
            self.visit(z, bound)?;
            self.servers[to].fixed = old;
            if from != to {
                self.servers[from].fixed.moved ^= bit;
                self.servers[to].incoming.pop();
                z.owners[id] = from;
            }
        }
        Ok(())
    }
}

pub(super) fn solve(
    z: &mut Packing,
    sites: &[Vec<usize>],
    rounds: usize,
) -> Result<(Option<Plan>, u64), Error> {
    let p = z.p;
    let n = p.keys.len();
    let mutable = |id: usize| !p.keys[id].pinned && u64::from(p.keys[id].weight) <= p.budget;
    let mut search = Search {
        servers: Vec::with_capacity(sites.len()),
        limit: p.budget.min(n as u64 * u64::from(u32::MAX)) + 1,
        best: None,
        work: rounds.saturating_mul(32).min(1 << 17),
        scratch: Vec::with_capacity(n),
        impact: p
            .keys
            .iter()
            .map(|k| k.work.iter().map(|&x| u64::from(x)).sum())
            .collect(),
    };
    let mut lower = 0;
    for (s, ids) in sites.iter().enumerate() {
        let mut ids = ids.clone();
        ids.sort_unstable_by_key(|&i| (!mutable(i), p.keys[i].weight, i));
        let free = ids.iter().take_while(|&&i| mutable(i)).count();
        if free > 64 {
            return Ok((None, 0));
        }
        let mut server = Origin {
            ids,
            free,
            incoming: Vec::with_capacity(n),
            queue: BinaryHeap::from([Reverse((0, 0))]),
            menu: Vec::new(),
            fixed: Fixed::default(),
        };
        if server
            .find(
                z,
                s,
                search.limit - lower,
                &mut search.scratch,
                &mut search.work,
            )?
            .is_none()
        {
            return Ok((None, 0));
        }
        lower += server.price();
        search.servers.push(server);
    }
    search.visit(z, lower)?;
    // Only an untruncated search has discharged every cheaper branch.
    // Leaving the original relaxation bound on a cutoff remains sound.
    if search.work > 0
        && z.fuel > 0
        && let Some(plan) = &search.best
    {
        lower = plan.moved;
    }
    Ok((search.best, lower))
}
