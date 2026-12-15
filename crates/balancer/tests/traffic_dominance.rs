use balancer::traffic::{Burst, BurstIndex, Error, Queue, Safety};

// Independent of interval formulas, cuts and flow. Enumerate cell values for
// tiny inputs with peaks <= 2. Replay every admissible trace from raw inputs.
fn replay(keys: &[Burst], g: &[u64], base: &[u64], q: &Queue, request: u64) -> Safety {
    let n = g.len();
    let mut safe = request;
    let mut arrivals = vec![0; n];
    'traces: for mut trace in 0..3usize.pow((n * keys.len()) as u32) {
        arrivals.fill(0);
        for key in keys {
            let mut used = 0;
            for t in 0..n {
                let x = (trace % 3) as u32;
                trace /= 3;
                used += x;
                arrivals[t] += u64::from(x);
                if x > key.peaks[t] || used > key.total || arrivals[t] > g[t] {
                    continue 'traces;
                }
            }
        }
        let spent = arrivals.iter().sum::<u64>();
        let mut backlog = q.initial;
        for t in 0..n {
            backlog = (backlog + base[t] + arrivals[t]).saturating_sub(q.service[t]);
            if backlog > q.limit {
                if spent == 0 {
                    return Safety::NominalViolation;
                }
                safe = safe.min(spent - 1);
                break;
            }
        }
    }
    Safety::Through(safe)
}

#[test]
fn compare_with_all_arrival_traces_after_edits() {
    let mut seed = 0x125751au32;
    let mut draw = |n| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % n
    };
    for n in 1..=4 {
        let mut keys = vec![
            Burst {
                total: 0,
                peaks: vec![0; n]
            };
            2
        ];
        let mut index = BurstIndex::new(n, keys.clone()).unwrap();
        for step in 0..400 {
            let id = step % 2;
            keys[id] = Burst {
                total: draw(6),
                peaks: (0..n).map(|_| draw(3)).collect(),
            };
            index.replace(id, keys[id].clone()).unwrap();
            let g: Vec<_> = (0..n).map(|_| u64::from(draw(5))).collect();
            let base: Vec<_> = (0..n).map(|_| u64::from(draw(4))).collect();
            let service = match step % 4 {
                0 => base.clone(),
                1 => base.iter().map(|x| x + 1).collect(),
                _ => (0..n).map(|_| u64::from(draw(6))).collect(),
            };
            let q = Queue {
                service,
                initial: u64::from(draw(4)),
                limit: u64::from(draw(7)),
            };
            let request = u64::from(draw(12));
            let expect = replay(&keys, &g, &base, &q, request);
            assert_eq!(index.safe_through(&g, &base, &q, request).unwrap(), expect);
            let bounded = index.try_safe_through(&g, &base, &q, request).unwrap();
            if bounded != Safety::Unresolved {
                assert_eq!(bounded, expect);
            }
        }
    }
}

#[test]
fn ambiguous_bounds_resolve_both_ways() {
    // Flat slack leaves only the outermost interval. In the second
    // instance the zero inlet hides a key and ties the exact limit.
    for (keys, g, limit, expect) in [
        (
            vec![
                Burst {
                    total: 1,
                    peaks: vec![3, 3],
                },
                Burst {
                    total: 3,
                    peaks: vec![3, 3],
                },
            ],
            vec![3, 1],
            3,
            3,
        ),
        (
            vec![
                Burst {
                    total: 4,
                    peaks: vec![2, 3, 1],
                },
                Burst {
                    total: 1,
                    peaks: vec![3, 3, 1],
                },
                Burst {
                    total: 3,
                    peaks: vec![0, 1, 0],
                },
            ],
            vec![4, 0, 4],
            4,
            100,
        ),
    ] {
        let index = BurstIndex::new(g.len(), keys).unwrap();
        let base = vec![0; g.len()];
        let q = Queue {
            service: base.clone(),
            initial: 0,
            limit,
        };
        assert_eq!(
            index.try_safe_through(&g, &base, &q, 100),
            Ok(Safety::Unresolved)
        );
        assert_eq!(
            index.safe_through(&g, &base, &q, 100),
            Ok(Safety::Through(expect))
        );
    }
}

#[test]
fn idle_service_cannot_protect_later_slots() {
    let mut peaks = vec![0; 32];
    peaks[31] = 10;
    let index = BurstIndex::new(32, vec![Burst { total: 10, peaks }]).unwrap();
    let mut q = Queue {
        service: vec![0; 32],
        initial: 0,
        limit: 0,
    };
    q.service[16] = 10;
    assert_eq!(
        index.safe_through(&[10; 32], &[0; 32], &q, 10),
        Ok(Safety::Through(0))
    );
    q.service[31] = 10;
    assert_eq!(
        index.safe_through(&[10; 32], &[0; 32], &q, 10),
        Ok(Safety::Through(10))
    );
}

#[test]
fn wide_slack_and_validation_even_on_zero_request() {
    let max = u64::MAX;
    let index = BurstIndex::new(
        512,
        vec![Burst {
            total: u32::MAX,
            peaks: vec![u32::MAX; 512],
        }],
    )
    .unwrap();
    let mut q = Queue {
        initial: max,
        limit: 3,
        service: vec![max; 512],
    };
    assert_eq!(
        index.safe_through(&[max; 512], &[0; 512], &q, max),
        Ok(Safety::Through(3))
    );
    q.initial = 0;
    assert_eq!(
        index.safe_through(&[max; 512], &[0; 512], &q, max),
        Ok(Safety::Through(max))
    );
    q.service[511] = 0;
    assert_eq!(
        index.safe_through(&[max; 512], &[0; 512], &q, max),
        Ok(Safety::Through(3))
    );
    assert_eq!(
        index.safe_through(&[max; 512], &[max; 512], &q, 0),
        Ok(Safety::NominalViolation)
    );
    assert_eq!(index.safe_through(&[], &[0; 512], &q, 0), Err(Error::Shape));
    assert_eq!(index.safe_through(&[0; 512], &[], &q, 0), Err(Error::Shape));
    q.service.clear();
    assert_eq!(
        index.safe_through(&[0; 512], &[0; 512], &q, 0),
        Err(Error::Shape)
    );
}

#[test]
fn burst_serialization_rejects_unknown_bounds() {
    let b = Burst {
        total: u32::MAX,
        peaks: vec![1, 0, 7],
    };
    let json = serde_json::to_string(&b).unwrap();
    let yaml = serde_yaml::to_string(&b).unwrap();
    for value in [
        serde_json::from_str::<Burst>(&json).unwrap(),
        serde_yaml::from_str::<Burst>(&yaml).unwrap(),
    ] {
        assert_eq!((value.total, &value.peaks), (b.total, &b.peaks));
    }
    assert!(serde_json::from_str::<Burst>(r#"{"total":1,"peaks":[1],"minimum":1}"#).is_err());
}

#[test]
fn bounded_map_combines_evidence_from_all_queues_in_either_order() {
    use balancer::traffic::{Key, Snapshot};
    // The first group has an ambiguous two-slot burst. Its safe request
    // lies in [3,100]. A different site can settle the global answer.
    let bursts = [1, 3, 1].map(|total| Burst {
        total,
        peaks: vec![3, 3],
    });
    let snapshot = Snapshot {
        keys: [0, 0, 1]
            .map(|owner| Key {
                owner,
                work: vec![0; 2],
                weight: 0,
                pinned: false,
            })
            .to_vec(),
        capacity: vec![vec![0; 2]; 3],
        budget: 0,
    };
    for (limit, debt, expected) in [
        (100, 0, Safety::Unresolved),
        (100, 1, Safety::NominalViolation),
        (0, 0, Safety::Through(0)),
    ] {
        let mut queues = [3, limit, 0].map(|limit| Queue {
            initial: 0,
            limit,
            service: vec![0; 2],
        });
        queues[2].initial = debt;
        for owners in [[0, 0, 1], [2, 2, 1]] {
            let result = snapshot
                .certify_map(&owners, &bursts, &[3, 1], &queues, 100, false)
                .unwrap();
            assert_eq!(result, expected);
            if result != Safety::Unresolved {
                assert_eq!(
                    snapshot.certify_map(&owners, &bursts, &[3, 1], &queues, 100, true),
                    Ok(result)
                );
            }
            queues.reverse();
        }
    }
}

#[test]
fn permuting_sites_preserves_bounded_verdict_and_definite_answers_are_exact() {
    use balancer::traffic::{Key, Snapshot};
    let mut seed = 19317u32;
    let mut next = |n| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % n
    };
    for _ in 0..512 {
        let slots = 1 + next(6) as usize;
        let mut snapshot = Snapshot {
            keys: (0..9)
                .map(|i| Key {
                    owner: i % 3,
                    work: (0..slots).map(|_| next(3)).collect(),
                    pinned: false,
                    weight: 0,
                })
                .collect(),
            capacity: vec![vec![6; slots]; 3],
            budget: 0,
        };
        let bursts: Vec<_> = (0..9)
            .map(|_| Burst {
                total: next(7),
                peaks: (0..slots).map(|_| next(5)).collect(),
            })
            .collect();
        let mut queues: Vec<_> = (0..3)
            .map(|_| Queue {
                service: (0..slots).map(|_| u64::from(2 + next(6))).collect(),
                initial: u64::from(next(4)),
                limit: u64::from(next(10)),
            })
            .collect();
        let inlet: Vec<_> = (0..slots).map(|_| u64::from(next(8))).collect();
        let requested = u64::from(next(15));
        let mut owners: Vec<_> = snapshot.keys.iter().map(|k| k.owner).collect();
        let bounded = snapshot
            .certify_map(&owners, &bursts, &inlet, &queues, requested, false)
            .unwrap();
        if bounded != Safety::Unresolved {
            assert_eq!(
                snapshot
                    .certify_map(&owners, &bursts, &inlet, &queues, requested, true)
                    .unwrap(),
                bounded
            );
        }
        queues.rotate_right(1);
        snapshot.capacity.rotate_right(1);
        for x in &mut owners {
            *x = (*x + 1) % 3;
        }
        assert_eq!(
            snapshot.certify_map(&owners, &bursts, &inlet, &queues, requested, false),
            Ok(bounded)
        );
    }
}
