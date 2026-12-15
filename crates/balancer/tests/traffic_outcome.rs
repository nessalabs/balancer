use balancer::traffic::{Burst, Key, Queue, SearchOutcome, Snapshot};

fn key(owner: usize, work: u32, weight: u32) -> Key {
    Key {
        owner,
        work: vec![work],
        weight,
        pinned: false,
    }
}

#[test]
fn exhaustive_partition_ignores_outlier_prices_and_idle_residents() {
    let mut p = Snapshot {
        keys: vec![
            key(0, 912, 4),
            key(2, 134, 16),
            key(0, 923, 17),
            key(1, 705, 3),
            key(2, 952, 10),
            key(0, 657, u32::MAX),
            key(1, 577, 1),
            key(0, 870, u32::MAX),
            key(1, 407, u32::MAX),
            key(0, 819, 3),
            key(1, 907, 9),
            key(1, 429, u32::MAX),
            key(2, 277, 9),
            key(2, 704, 6),
        ],
        capacity: vec![vec![3070], vec![2977], vec![3226]],
        budget: u64::MAX,
    };
    let queues: Vec<_> = p
        .capacity
        .iter()
        .map(|c| Queue {
            initial: 0,
            limit: 0,
            service: vec![c[0] + 1],
        })
        .collect();
    let mut bursts = vec![
        Burst {
            total: 1,
            peaks: vec![1]
        };
        14
    ];
    for i in 0..300 {
        p.keys.push(key(i % 3, 0, 0));
        bursts.push(Burst {
            total: 0,
            peaks: vec![u32::MAX],
        });
    }
    let run = |rounds| {
        p.search_safe_outcome(&bursts, &[1], &queues, 1, rounds)
            .unwrap()
    };
    assert_eq!(run(0), SearchOutcome::Unresolved);
    let SearchOutcome::Optimal(plan) = run(2000) else {
        panic!("expected exact cover")
    };
    assert_eq!(p.verify(&plan.owners), Ok(78));
    assert!(
        plan.owners[14..]
            .iter()
            .enumerate()
            .all(|(i, &s)| s == i % 3)
    );
}

#[test]
fn pooled_rejection_requires_a_realizable_trace() {
    let mut p = Snapshot {
        keys: vec![key(0, 0, 1); 22],
        capacity: vec![vec![0; 512]; 2],
        budget: 22,
    };
    for k in &mut p.keys {
        k.work.resize(512, 0);
    }
    let b = vec![
        Burst {
            total: 1,
            peaks: vec![1; 512]
        };
        22
    ];
    let q = vec![
        Queue {
            service: vec![0; 512],
            initial: 0,
            limit: 10
        };
        2
    ];
    assert_eq!(
        p.search_safe_outcome(&b, &[1; 512], &q, 22, 1),
        Ok(SearchOutcome::Infeasible)
    );
    // Twenty-two singleton peaks cannot spend more than the shared request.
    assert!(matches!(
        p.search_safe_outcome(&b, &[1; 512], &q, 10, 0),
        Ok(SearchOutcome::Optimal(_))
    ));
}

#[test]
fn forced_moves_do_not_consume_one_round_per_key() {
    let p = Snapshot {
        keys: vec![key(0, 0, 1); 2001],
        capacity: vec![vec![0]; 2],
        budget: 2001,
    };
    let q = [0, 1].map(|s| Queue {
        initial: 0,
        limit: 0,
        service: vec![s],
    });
    let b = vec![
        Burst {
            total: 1,
            peaks: vec![1]
        };
        2001
    ];
    let SearchOutcome::Optimal(plan) = p.search_safe_outcome(&b, &[1], &q, 1, 1).unwrap() else {
        panic!("all keys must leave")
    };
    assert_eq!(plan.owners, vec![1; 2001]);
    assert_eq!(plan.moved, 2001);
}

#[test]
fn disjoint_heavy_groups_attain_the_minimum_together() {
    // Two slots, three keys per slot and at most one active key per site.
    // The highest burst key requires site 2. One key per slot stays home.
    let mut p = Snapshot {
        keys: vec![],
        capacity: vec![vec![10; 2]; 3],
        budget: 12,
    };
    let mut b = Vec::new();
    for t in 0..2 {
        for (j, weight) in [7, 1, 5].into_iter().enumerate() {
            let mut work = vec![0; 2];
            work[t] = 6;
            p.keys.push(Key {
                work,
                owner: 0,
                weight,
                pinned: false,
            });
            let mut peaks = vec![0; 2];
            peaks[t] = j as u32;
            b.push(Burst { peaks, total: 2 });
        }
    }
    let q = [6, 7, 8].map(|s| Queue {
        initial: 0,
        limit: 0,
        service: vec![s; 2],
    });
    let SearchOutcome::Optimal(plan) = p.search_safe_outcome(&b, &[2; 2], &q, 2, 1).unwrap() else {
        panic!("expected matching")
    };
    assert_eq!(plan.owners, [0, 1, 2, 0, 1, 2]);
    assert_eq!(plan.moved, 12);
}

#[test]
fn cheaper_nominal_swap_does_not_erase_a_safe_repair() {
    let mut p = Snapshot {
        keys: [(4, 1, 2), (4, 1, 3), (5, 0, 4)]
            .map(|(a, b, weight)| Key {
                owner: 0,
                pinned: false,
                weight,
                work: vec![a, b, 0, 0, 0],
            })
            .to_vec(),
        capacity: vec![vec![16, 2, 0, 0, 0]; 129],
        budget: 5,
    };
    p.capacity[0] = vec![8, 2, 0, 0, 0];
    p.capacity[128] = vec![40, 10, 0, 0, 0];
    let mut q = vec![
        Queue {
            service: vec![12, 1, 0, 2, 1],
            initial: 0,
            limit: 0
        };
        129
    ];
    q[0] = Queue {
        service: vec![8, 1, 0, 0, 0],
        initial: 0,
        limit: 1,
    };
    q[128] = Queue {
        service: vec![12, 2, 0, 0, 0],
        initial: 0,
        limit: 1,
    };
    let b = vec![
        Burst {
            total: 1,
            peaks: vec![0, 0, 1, 1, 1]
        };
        3
    ];
    let g = [0, 0, 1, 1, 1];
    let direct = p.repair().unwrap().unwrap();
    assert_eq!(
        (direct.owners.as_slice(), direct.moved),
        (&[128, 128, 0][..], 5)
    );
    let nominal = p.search(3).unwrap().unwrap();
    assert_eq!(nominal.moved, 4);
    assert_ne!(
        p.certify_map(&nominal.owners, &b, &g, &q, 1, true),
        Ok(balancer::traffic::Safety::Through(1))
    );
    for rounds in [1, 3, 2000] {
        assert_eq!(
            p.search_safe(&b, &g, &q, 1, rounds).unwrap().as_ref(),
            Some(&direct)
        );
    }
    q[128].limit = 0;
    assert!(p.search_safe(&b, &g, &q, 1, 3).unwrap().is_none());
}
