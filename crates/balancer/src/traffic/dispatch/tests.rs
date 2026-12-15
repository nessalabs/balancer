use super::*;
use crate::traffic::Key;

#[test]
fn a_nonminimal_departure_enables_a_cycle() {
    // x must go to B. This displaces z to A, which in turn forces y to B.
    // The minimum departure subset at A is {x}. Keeping only locally
    // minimal subsets or screening arrivals against unchanged B fails.
    let mut p = Snapshot {
        keys: vec![
            Key {
                owner: 0,
                pinned: false,
                work: vec![2, 0],
                weight: 1,
            },
            Key {
                owner: 0,
                pinned: false,
                work: vec![0, 1],
                weight: 1,
            },
            Key {
                owner: 1,
                pinned: false,
                work: vec![1, 1],
                weight: 1,
            },
        ],
        capacity: vec![vec![1, 1], vec![2, 1]],
        budget: 3,
    };
    let q = vec![
        Queue {
            service: vec![2, 1],
            initial: 0,
            limit: 0
        };
        2
    ];
    let b = vec![
        Burst {
            peaks: vec![0; 2],
            total: 0
        };
        3
    ];
    let solve = |p: &Snapshot| propose(p, &b, &[0, 0], &q, 0, 2000).unwrap();
    let (plan, bound) = solve(&p);
    let plan = plan.unwrap();
    assert_eq!((plan.owners, plan.moved, bound), (vec![1, 1, 0], 3, 3));
    p.budget = 2;
    assert!(solve(&p).0.is_none());
    p.budget = 3;
    p.keys[1].pinned = true;
    assert!(solve(&p).0.is_none());
}

#[test]
fn price_and_budget_against_exhaustive_slot_cuts() {
    let mut seed = 38491u64;
    let mut rand = |n: u64| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) % n
    };
    let mut feasible = 0;
    for _ in 0..400 {
        let n = 3 + rand(4) as usize;
        let slots = 1 + rand(4) as usize;
        let mut p = Snapshot {
            keys: vec![],
            capacity: vec![vec![40; slots]; 3],
            budget: rand(20),
        };
        let mut b = vec![];
        for _ in 0..n {
            p.keys.push(Key {
                owner: rand(3) as usize,
                weight: rand(6) as u32,
                pinned: rand(6) == 0,
                work: (0..slots).map(|_| rand(5) as u32).collect(),
            });
            b.push(Burst {
                total: rand(8) as u32,
                peaks: (0..slots).map(|_| rand(5) as u32).collect(),
            });
        }
        let g: Vec<_> = (0..slots).map(|_| rand(10)).collect();
        let r = rand(15);
        let q: Vec<_> = (0..3)
            .map(|_| Queue {
                initial: rand(4),
                limit: rand(7),
                service: (0..slots).map(|_| 3 + rand(8)).collect(),
            })
            .collect();
        for cap in p.capacity.iter_mut().flatten() {
            *cap = 4 + rand(11);
        }
        let mut optimum = None;
        'maps: for mut x in 0..3usize.pow(n as u32) {
            let owner: Vec<_> = (0..n)
                .map(|_| {
                    let a = x % 3;
                    x /= 3;
                    a
                })
                .collect();
            let Ok(cost) = p.verify(&owner) else {
                continue;
            };
            if optimum.is_some_and(|best| cost >= best) {
                continue;
            }
            for (s, queue) in q.iter().enumerate() {
                for left in 0..slots {
                    let mut supply = queue.limit;
                    let mut load = if left == 0 { queue.initial } else { 0 };
                    for right in left..slots {
                        supply += queue.service[right];
                        for (i, &a) in owner.iter().enumerate() {
                            if a == s {
                                load += u64::from(p.keys[i].work[right]);
                            }
                        }
                        let mut worst = r;
                        for mask in 0..1usize << (right - left + 1) {
                            let selected = |t: usize| mask & (1 << (t - left)) != 0;
                            let mut cut = (left..=right)
                                .filter(|&t| !selected(t))
                                .map(|t| g[t])
                                .sum::<u64>();
                            for (i, &a) in owner.iter().enumerate() {
                                if a == s {
                                    let raw = (left..=right)
                                        .filter(|&t| selected(t))
                                        .map(|t| u64::from(b[i].peaks[t]))
                                        .sum::<u64>();
                                    cut += raw.min(u64::from(b[i].total));
                                }
                            }
                            worst = worst.min(cut);
                        }
                        if load + worst > supply {
                            continue 'maps;
                        }
                    }
                }
            }
            optimum = Some(cost);
        }
        let (proposal, bound) = propose(&p, &b, &g, &q, r, 2000).unwrap();
        assert_eq!(proposal.as_ref().map(|a| a.moved), optimum);
        if let Some(plan) = proposal {
            feasible += 1;
            assert_eq!(plan.moved, bound);
            assert_eq!(
                p.certify_map(&plan.owners, &b, &g, &q, r, true),
                Ok(Safety::Through(r))
            );
        }
        let (trial, lower) = propose(&p, &b, &g, &q, r, 1).unwrap();
        if let Some(best) = optimum {
            assert!(lower <= best);
        }
        if let Some(plan) = trial {
            assert!(optimum.is_some_and(|v| v <= plan.moved));
        }
    }
    assert!(feasible > 50 && feasible < 390);
}
