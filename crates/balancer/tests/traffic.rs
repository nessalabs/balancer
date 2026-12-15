use balancer::traffic::*;

// Independent enumeration of every source/sink partition of the slot nodes.
// Given a partition, each key can choose its cheaper side independently.
fn cut(keys: &[Burst], g: &[u64], l: usize, r: usize) -> u64 {
    (0..1usize << (r - l + 1))
        .map(|mask| {
            let included = |t: &usize| mask & (1 << (t - l)) != 0;
            let a: u64 = keys
                .iter()
                .map(|k| {
                    u64::from(k.total).min(
                        (l..=r)
                            .filter(included)
                            .map(|t| u64::from(k.peaks[t]))
                            .sum(),
                    )
                })
                .sum();
            u128::from(a)
                + (l..=r)
                    .filter(|t| !included(t))
                    .map(|t| u128::from(g[t]))
                    .sum::<u128>()
        })
        .min()
        .unwrap()
        .try_into()
        .unwrap()
}
#[test]
fn arbitrary_cuts_after_edits() {
    let mut seed = 157u32;
    let mut draw = |bound| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % bound
    };
    let mut searches = 0;
    for n in 1..=8 {
        for m in 0..=9 {
            let mut keys = vec![
                Burst {
                    total: 0,
                    peaks: vec![0; n]
                };
                m
            ];
            let mut index = BurstIndex::new(n, keys.clone()).unwrap();
            for _ in 0..35 {
                if m > 0 {
                    let i = draw(m as u32) as usize;
                    keys[i] = Burst {
                        total: draw(21),
                        peaks: (0..n).map(|_| draw(13)).collect(),
                    };
                    index.replace(i, keys[i].clone()).unwrap();
                }
                let g: Vec<_> = (0..n).map(|_| u64::from(draw(1 + 6 * m as u32))).collect();
                let cert = index.certify(&g).unwrap();
                for i in 0..n {
                    for j in i..n {
                        assert_eq!(cert.maximum(i, j), Some(cut(&keys, &g, i, j)));
                    }
                }
                let bounded = index.try_certify(&g).unwrap();
                assert_eq!(bounded.is_some(), cert.searches == 0);
                let base = vec![3; n];
                let q = Queue {
                    service: (0..n).map(|i| 2 + (g[i] + i as u64) % 7).collect(),
                    limit: 10,
                    initial: 2,
                };
                let exact = cert.safe_through(&base, &q.service, 2, 10, 50).unwrap();
                match index.try_safe_through(&g, &base, &q, 50).unwrap() {
                    Safety::Through(r) => assert_eq!(exact, Some(r)),
                    Safety::NominalViolation => assert!(exact.is_none()),
                    Safety::Unresolved => assert!(cert.searches > 0),
                }
                searches += cert.searches;
            }
        }
    }
    assert!(searches > 0);
}
#[test]
fn queue_carry_and_shapes() {
    let b = Burst {
        total: 5,
        peaks: vec![3, 3],
    };
    let mut ix = BurstIndex::new(2, vec![b.clone()]).unwrap();
    assert_eq!(ix.replace(1, b), Err(Error::Shape));
    assert!(ix.certify(&[1]).is_err());
    let c = ix.certify(&[9, 9]).unwrap();
    assert_eq!(c.maximum(0, 1), Some(5));
    assert_eq!(c.maximum(1, 0), None);
    assert_eq!(c.safe_through(&[1, 1], &[2, 1], 1, 3, 99), Ok(Some(3)));
    assert_eq!(c.safe_through(&[1, 1], &[2, 1], 1, 3, 2), Ok(Some(2)));
    assert_eq!(c.safe_through(&[1, 7], &[99, 1], 0, 3, 9), Ok(None));
    assert_eq!(c.safe_through(&[0, 0], &[9, 9], 0, 3, 99), Ok(Some(99)));
    assert_eq!(c.safe_through(&[1, 0], &[1, 9], 4, 3, 0), Ok(None));
}
#[test]
fn integer_limits() {
    let k = Burst {
        total: u32::MAX,
        peaks: vec![u32::MAX; 4],
    };
    let ix = BurstIndex::new(4, vec![k; 3]).unwrap();
    let c = ix.certify(&[u64::MAX; 4]).unwrap();
    assert_eq!(c.maximum(0, 3), Some(3 * u64::from(u32::MAX)));
}
#[test]
fn weighted_movement_and_verification() {
    let mut p = Snapshot {
        keys: vec![
            Key {
                owner: 0,
                work: vec![3, 4],
                weight: 9,
                pinned: true,
            },
            Key {
                owner: 0,
                work: vec![2, 2],
                weight: 2,
                pinned: false,
            },
        ],
        capacity: vec![vec![5, 4], vec![3, 4]],
        budget: 2,
    };
    assert_eq!(p.verify(&[0, 0]), Err(Error::InvalidMap));
    assert_eq!(p.verify(&[1, 0]), Err(Error::InvalidMap));
    assert_eq!(p.verify(&[0, 2]), Err(Error::Shape));
    assert_eq!(
        p.repair().unwrap(),
        Some(Plan {
            owners: vec![0, 1],
            moved: 2
        })
    );
    p.budget = 1;
    assert_eq!(p.verify(&[0, 1]), Err(Error::InvalidMap));
    assert_eq!(p.search(100).unwrap(), None);
    p.capacity[0][1] = 6;
    assert_eq!(p.repair().unwrap().unwrap().moved, 0);
    assert_eq!(
        serde_yaml::from_str::<Snapshot>(&serde_yaml::to_string(&p).unwrap()).unwrap(),
        p
    );
    assert_eq!(
        serde_json::from_str::<Snapshot>(&serde_json::to_string(&p).unwrap()).unwrap(),
        p
    );
}
#[test]
fn exchange_required() {
    let p = Snapshot {
        keys: [4, 4, 2, 2]
            .into_iter()
            .enumerate()
            .map(|(i, w)| Key {
                owner: usize::from(i >= 2),
                weight: 1,
                work: vec![w],
                pinned: false,
            })
            .collect(),
        capacity: vec![vec![6]; 2],
        budget: 2,
    };
    assert!(p.repair().unwrap().is_none());
    let x = p.search(30).unwrap().unwrap();
    assert_eq!(x.moved, 2);
    assert_eq!(p.verify(&x.owners), Ok(2));
}

#[test]
fn saturated_inlet_needs_no_flow_search() {
    let k = Burst {
        total: 16,
        peaks: vec![2; 16],
    };
    let index = BurstIndex::new(16, vec![k; 20]).unwrap();
    let c = index.certify(&[20; 16]).unwrap();
    assert_eq!(c.maximum(3, 9), Some(140));
    assert_eq!(c.searches, 0);
}

#[test]
fn a_smaller_key_can_finish_under_budget() {
    let p = Snapshot {
        keys: (0..100)
            .map(|i| {
                let w = match i {
                    0..9 => 1025,
                    9..50 => 225,
                    _ => 369,
                };
                Key {
                    owner: usize::from(i >= 60),
                    weight: w,
                    work: vec![1660 * w],
                    pinned: false,
                }
            })
            .collect(),
        capacity: vec![vec![850 * 36900]; 2],
        budget: 3690,
    };
    let plan = p.repair().unwrap().unwrap();
    assert_eq!(plan.moved, 3444);
    assert_eq!(p.verify(&plan.owners), Ok(3444));
}

#[test]
fn verify_final_map_with_shared_inlet() {
    let p = Snapshot {
        keys: (0..2)
            .map(|i| Key {
                owner: i,
                pinned: true,
                weight: 1,
                work: vec![2, 2],
            })
            .collect(),
        capacity: vec![vec![2; 2]; 2],
        budget: 0,
    };
    let b = vec![
        Burst {
            total: 5,
            peaks: vec![3, 3]
        };
        2
    ];
    let mut q = vec![
        Queue {
            service: vec![3, 3],
            initial: 0,
            limit: 2
        };
        2
    ];
    let plan = p.search(5).unwrap().unwrap();
    // Single slots tolerate three extra units. Over two slots, five fail.
    assert_eq!(
        p.certify_map(&plan.owners, &b, &[3, 3], &q, 8, false),
        Ok(Safety::Through(4))
    );
    assert_eq!(
        p.certify_map(&plan.owners, &b, &[2, 2], &q, 8, true),
        Ok(Safety::Through(8))
    );
    q[1].initial = 4;
    assert_eq!(
        p.certify_map(&plan.owners, &b, &[3, 3], &q, 8, true),
        Ok(Safety::NominalViolation)
    );
    assert!(p.certify_map(&[1, 0], &b, &[3, 3], &q, 8, true).is_err());
}

#[test]
fn bank_after_arbitrary_batches_and_inlet_changes() {
    let mut seed = 193721u32;
    let mut draw = |bound| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % bound
    };
    let mut stats = (0, 0, 0);
    for count in [0, 1, 4, 63, 64, 65, 127, 128, 129] {
        let n = 6;
        let ranges: Vec<_> = (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).collect();
        let mut keys: Vec<_> = (0..count)
            .map(|_| Burst {
                total: draw(21),
                peaks: (0..n).map(|_| draw(10)).collect(),
            })
            .collect();
        let mut bank = IntervalBank::new(keys.clone(), vec![u64::MAX; n], &ranges).unwrap();
        for h in 0..40 {
            let g: Vec<_> = (0..n)
                .map(|t| {
                    if h % 9 == 0 {
                        u64::MAX
                    } else if h % 5 == 0 && t == 1 {
                        0
                    } else {
                        u64::from(draw(count * 5 + 1))
                    }
                })
                .collect();
            bank.set_inlet(&g).unwrap();
            if count > 0 {
                for _ in 0..7 {
                    let id = draw(count) as usize;
                    keys[id] = Burst {
                        total: draw(16),
                        peaks: (0..n).map(|_| draw(10)).collect(),
                    };
                    bank.replace(id, keys[id].clone()).unwrap();
                }
            }
            let expect: Vec<_> = ranges.iter().map(|&(i, j)| cut(&keys, &g, i, j)).collect();
            if let Some(fast) = bank.try_solve() {
                assert_eq!(fast, expect);
                stats.0 += 1;
            }
            assert_eq!(bank.solve(), expect);
            assert_eq!(bank.solve(), expect);
            stats.1 += bank.stats().flows;
            stats.2 += bank.stats().refreshed_blocks;
        }
    }
    assert!(stats.0 > 0 && stats.1 > 0 && stats.2 > 0);
}

#[test]
fn bank_validates_before_mutation_and_preserves_output_order() {
    let k = Burst {
        total: u32::MAX,
        peaks: vec![u32::MAX; 3],
    };
    assert!(IntervalBank::new(vec![k.clone()], vec![1; 3], &[(1, 0)]).is_err());
    assert!(IntervalBank::new(vec![k.clone()], vec![1; 3], &[(0, 3)]).is_err());
    assert!(IntervalBank::new(vec![k.clone()], vec![1; 4], &[]).is_err());
    let mut bank = IntervalBank::new(
        vec![k.clone(); 3],
        vec![u64::MAX; 3],
        &[(2, 2), (0, 2), (2, 2)],
    )
    .unwrap();
    assert_eq!(bank.solve(), [3 * u64::from(u32::MAX); 3]);
    assert_eq!(bank.set_inlet(&[1]), Err(Error::Shape));
    assert_eq!(bank.replace(3, k.clone()), Err(Error::Shape));
    assert_eq!(
        bank.replace(
            0,
            Burst {
                total: 12,
                peaks: vec![]
            }
        ),
        Err(Error::Shape)
    );
    bank.set_inlet(&[1, 2, 3]).unwrap();
    assert!(bank.try_solve().is_none());
    assert_eq!(bank.solve(), [3, 6, 3]);
    bank.replace(0, k).unwrap();
    bank.set_inlet(&[0; 3]).unwrap();
    assert_eq!(bank.solve(), [0, 0, 0]);
}

#[test]
fn changing_the_minimum_cut_at_fixed_total() {
    // The same total work can or cannot hit both positive inlets depending
    // on which peaks belong to the same key.
    let b = |p: [u32; 3]| Burst {
        total: 4,
        peaks: p.to_vec(),
    };
    let mut bank = IntervalBank::new(
        vec![b([4, 0, 4]), b([0, 4, 0])],
        vec![4, 0, 4],
        &[(0, 2), (0, 1)],
    )
    .unwrap();
    assert_eq!(bank.solve(), [4, 4]);
    bank.replace(1, b([0, 4, 4])).unwrap();
    assert_eq!(bank.solve(), [8, 4]);
    bank.replace(1, b([0, 4, 0])).unwrap();
    assert_eq!(bank.solve(), [4, 4]);
}

#[test]
fn bank_supports_long_horizons() {
    let mut bank = IntervalBank::new(
        vec![
            Burst {
                total: 512,
                peaks: vec![1; 512]
            };
            65
        ],
        vec![13; 512],
        &[(0, 511), (17, 501)],
    )
    .unwrap();
    assert_eq!(bank.solve(), [512 * 13, 485 * 13]);
    bank.set_inlet(&vec![0; 512]).unwrap();
    assert_eq!(bank.solve(), [0, 0]);
}

#[test]
fn retained_intervals_respect_budget_with_repeated_edits() {
    let mut seed = 0x331ace1u32;
    let mut draw = |n| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % n
    };
    let mut keys: Vec<_> = (0..81)
        .map(|_| Burst {
            total: draw(40),
            peaks: (0..8).map(|_| draw(19)).collect(),
        })
        .collect();
    let ranges = [
        (0, 7),
        (1, 6),
        (1, 7),
        (3, 7),
        (0, 6),
        (2, 6),
        (1, 5),
        (0, 7),
    ];
    let mut g = vec![100; 8];
    let mut banks: Vec<_> = [0usize, 1, 4096, 1 << 20]
        .into_iter()
        .map(|limit| {
            (
                limit,
                IntervalBank::with_residual_budget(keys.clone(), g.clone(), &ranges, limit)
                    .unwrap(),
            )
        })
        .collect();
    for h in 0..48 {
        if h % 3 == 0 {
            for t in &mut g {
                *t = u64::from(draw(560));
            }
        }
        for (_, bank) in &mut banks {
            bank.set_inlet(&g).unwrap();
        }
        for _ in 0..9 {
            let i = draw(81) as usize;
            keys[i] = Burst {
                total: draw(35),
                peaks: (0..8).map(|_| draw(17)).collect(),
            };
            for (_, bank) in &mut banks {
                bank.replace(i, keys[i].clone()).unwrap();
            }
        }
        let expected: Vec<_> = ranges.iter().map(|&(l, r)| cut(&keys, &g, l, r)).collect();
        for (limit, bank) in &mut banks {
            if let Some(fast) = bank.try_solve() {
                assert_eq!(fast, expected);
            }
            assert_eq!(bank.solve(), expected);
            assert!(bank.residual_bytes() <= *limit);
            assert_eq!(bank.try_solve().unwrap(), expected);
        }
    }
    assert!(banks[3].1.residual_bytes() > 0);
}

#[test]
fn local_factorization_and_widening_edit() {
    let mut seed = 1326954u32;
    let mut draw = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % n
    };
    for d in 0..=4 {
        let ranges: Vec<_> = (0..8).flat_map(|i| (i..8).map(move |j| (i, j))).collect();
        let mut band = || {
            let first = draw(8 - d as u32) as usize;
            let mut peaks = vec![0; 8];
            for p in &mut peaks[first..=first + d] {
                *p = 1 + draw(12);
            }
            Burst {
                total: 1 + draw(9),
                peaks,
            }
        };
        let mut keys: Vec<_> = (0..20).map(|_| band()).collect();
        keys.push(Burst {
            total: u32::MAX,
            peaks: vec![1; 8],
        });
        keys.push(Burst {
            total: 1,
            peaks: (0..8).map(|t| if t <= d { 5 } else { 0 }).collect(),
        });
        let mut g = vec![5; 8];
        let mut bank =
            IntervalBank::with_residual_budget(keys.clone(), g.clone(), &ranges, 1 << 20).unwrap();
        assert_eq!(bank.local_width(), Some(d));
        for h in 0..18 {
            g[h % 8] = if h % 3 == 1 { u64::MAX } else { h as u64 };
            bank.set_inlet(&g).unwrap();
            keys[h] = if h >= 12 {
                Burst {
                    total: 7,
                    peaks: vec![10; 8],
                }
            } else {
                band()
            };
            bank.replace(h, keys[h].clone()).unwrap();
            assert_eq!(bank.local_width(), (h < 12 + 4 - d).then_some(d));
            let expected: Vec<_> = ranges.iter().map(|&(l, r)| cut(&keys, &g, l, r)).collect();
            if h < 12 {
                assert_eq!(bank.try_solve().unwrap(), expected);
            }
            assert_eq!(bank.solve(), expected);
        }
    }
}
#[test]
fn locality_depends_on_cooccurrence_in_queries() {
    let keys = vec![Burst {
        total: 8,
        peaks: vec![5, 9, 0, 0, 0, 0, 9, 5],
    }];
    let g = vec![2, 2, 6, 6, 6, 6, 3, 2];
    let ranges = [(5, 7), (0, 5), (2, 6), (1, 3), (0, 0)];
    let mut bank =
        IntervalBank::with_residual_budget(keys.clone(), g.clone(), &ranges, 1024).unwrap();
    assert_eq!(bank.local_width(), Some(1));
    let expected: Vec<_> = ranges.iter().map(|&(l, r)| cut(&keys, &g, l, r)).collect();
    assert_eq!(bank.solve(), expected);
}

#[test]
fn transient_dependencies_and_reselected_width() {
    let small = Burst {
        total: 3,
        peaks: vec![3, 3, 0, 0, 0, 0, 0, 0],
    };
    let wide = Burst {
        total: 3,
        peaks: vec![3; 8],
    };
    let mid = Burst {
        total: 3,
        peaks: vec![3, 3, 3, 0, 0, 0, 0, 0],
    };
    let ranges = [(0, 7), (0, 2), (1, 5), (3, 6)];
    let mut keys = vec![small.clone(); 20];
    let mut g = vec![8; 8];
    let mut bank =
        IntervalBank::with_residual_budget(keys.clone(), g.clone(), &ranges, 4096).unwrap();
    let original = bank.solve().to_vec();
    assert_eq!(bank.local_width(), Some(1));
    for i in 0..16 {
        bank.replace(i, wide.clone()).unwrap();
    }
    assert!(bank.try_solve().is_none());
    for i in (0..16).rev() {
        bank.replace(i, small.clone()).unwrap();
    }
    assert_eq!(bank.try_solve().unwrap(), original);
    for (i, k) in keys.iter_mut().enumerate().take(7) {
        *k = mid.clone();
        bank.replace(i, k.clone()).unwrap();
    }
    assert!(bank.try_solve().is_none());
    assert_eq!(
        bank.solve(),
        ranges
            .iter()
            .map(|&(l, r)| cut(&keys, &g, l, r))
            .collect::<Vec<_>>()
    );
    assert_eq!(bank.local_width(), Some(2));
    keys[0] = wide.clone();
    bank.replace(0, wide).unwrap();
    g.fill(u64::MAX);
    bank.set_inlet(&g).unwrap();
    assert_eq!(
        bank.try_solve().unwrap(),
        ranges
            .iter()
            .map(|&(l, r)| cut(&keys, &g, l, r))
            .collect::<Vec<_>>()
    );
    assert!(bank.residual_bytes() <= 4096);
}
