use super::{Burst, Cell, Model, Queue, Snapshot};
use crate::traffic::Key;

// Compare shifted signed arithmetic (including an incremental exchange)
// to the same upper bound evaluated in raw work units with u128.
#[test]
fn clipped_pressure_matches_full_width_at_extreme_limits() {
    let p = Snapshot {
        keys: vec![
            Key {
                work: vec![1, 1, 2],
                owner: 0,
                pinned: false,
                weight: 0,
            },
            Key {
                work: vec![u32::MAX, 0, u32::MAX],
                owner: 1,
                pinned: false,
                weight: 1,
            },
        ],
        capacity: vec![vec![u64::MAX, 0, 3]; 2],
        budget: 1,
    };
    let bursts = [
        Burst {
            peaks: vec![0, 1, 1],
            total: 1,
        },
        Burst {
            peaks: vec![u32::MAX, 0, u32::MAX],
            total: u32::MAX,
        },
    ];
    let inlet = [u64::MAX, 0, 9];
    for initial in [0, 4, u64::MAX] {
        for limit in [0, 2, u64::MAX - 1] {
            for service in [0, 1, u64::MAX] {
                let queues = vec![
                    Queue {
                        initial,
                        limit,
                        service: vec![service, u64::MAX, 1]
                    };
                    2
                ];
                for requested in [0, 7, u64::MAX] {
                    let model = Model::new(&p, &bursts, &inlet, &queues, requested);
                    if u128::from(initial) > u128::from(limit) + u128::from(service) {
                        assert!(model.is_none());
                        continue;
                    }
                    let model = model.unwrap();
                    let mut load = [Cell::default(); 3];
                    model.add(&mut load, 0, true);
                    let mut nominal = u128::from(initial);
                    let mut upper = nominal;
                    let mut expected = 0;
                    for (t, &avail) in inlet.iter().enumerate() {
                        let work = u128::from(p.keys[1].work[t]);
                        let peak = u128::from(avail.min(u64::from(bursts[1].peaks[t])));
                        let supply = u128::from(queues[0].service[t]);
                        nominal = (nominal + work).saturating_sub(supply);
                        upper = (upper + work + peak)
                            .saturating_sub(supply)
                            .min(nominal + u128::from(requested));
                        expected += upper.saturating_sub(u128::from(limit))
                            + work.saturating_sub(u128::from(p.capacity[0][t]));
                    }
                    assert_eq!(
                        model.score(0, &load, Some(0), Some(1), f64::INFINITY),
                        expected as f64
                    );
                }
            }
        }
    }
}

#[test]
fn pooled_failure_does_not_rule_out_exact_row_budget_repair() {
    let p = Snapshot {
        keys: vec![
            Key {
                work: vec![0; 7],
                owner: 0,
                pinned: false,
                weight: 1
            };
            2
        ],
        capacity: vec![vec![0; 7]; 2],
        budget: 1,
    };
    let bursts = vec![
        Burst {
            peaks: vec![1; 7],
            total: 1
        };
        2
    ];
    let queues = vec![
        Queue {
            initial: 0,
            limit: 1,
            service: vec![0; 7]
        };
        2
    ];
    let inlet = [2; 7];
    let model = Model::new(&p, &bursts, &inlet, &queues, 10).unwrap();
    assert!(!model.pooled_fits());
    let plan = p
        .search_safe(&bursts, &inlet, &queues, 10, 10)
        .unwrap()
        .unwrap();
    assert_eq!(plan.moved, 1);
    assert_ne!(plan.owners[0], plan.owners[1]);
    assert!(
        Model::new(&p, &bursts, &inlet, &queues, 2)
            .unwrap()
            .pooled_fits()
    );
}
