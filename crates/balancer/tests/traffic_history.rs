use balancer::traffic::{AppliedMove, Burst, Error, Key, MovementHistory, Queue, Snapshot};

fn fixture() -> Snapshot {
    Snapshot {
        capacity: vec![vec![2]; 2],
        budget: 10,
        keys: vec![
            Key {
                owner: 0,
                pinned: false,
                work: vec![1],
                weight: 1
            };
            2
        ],
    }
}

#[test]
fn committed_charges_expire_independently_of_cooldown_and_current_weights() {
    let history = MovementHistory {
        window: 5,
        cooldown: 2,
        applied: vec![
            AppliedMove {
                key: 0,
                charge: 5,
                age: 1,
            },
            AppliedMove {
                key: 0,
                charge: 4,
                age: 2,
            },
            AppliedMove {
                key: 1,
                charge: 9,
                age: 5,
            },
        ],
    };
    assert_eq!(
        serde_json::from_str::<MovementHistory>(&serde_json::to_string(&history).unwrap()).unwrap(),
        history
    );
    assert_eq!(
        serde_yaml::from_str::<MovementHistory>(&serde_yaml::to_string(&history).unwrap()).unwrap(),
        history
    );
    let p = history.prepare(fixture()).unwrap();
    assert_eq!(p.budget, 1);
    assert_eq!(p.verify(&[1, 0]), Err(Error::InvalidMap));
    let b = vec![
        Burst {
            peaks: vec![1],
            total: 1
        };
        2
    ];
    let q = vec![
        Queue {
            initial: 0,
            limit: 0,
            service: vec![2]
        };
        2
    ];
    let plan = p.search_safe(&b, &[2], &q, 2, 100).unwrap().unwrap();
    assert_eq!(plan.owners, [0, 1]);
    assert_eq!(plan.moved, 1);
    let mut next = history.clone();
    next.applied.push(AppliedMove {
        key: 1,
        charge: 1,
        age: 0,
    });
    let mut applied = fixture();
    applied.keys[1].owner = 1;
    let now = next.prepare(applied).unwrap();
    assert_eq!(now.budget, 0);
    assert_eq!(
        now.search_safe(&b, &[2], &q, 2, 100)
            .unwrap()
            .unwrap()
            .moved,
        0
    );
    next.applied[0].charge += 1;
    assert_eq!(next.prepare(fixture()), Err(Error::HistoryOverBudget));
}

#[test]
fn history_rejects_unknown_ids_and_preserves_manual_pins() {
    let mut p = fixture();
    p.keys[1].pinned = true;
    let mut h = MovementHistory {
        window: 1,
        cooldown: 4,
        applied: vec![AppliedMove {
            key: 0,
            charge: 20,
            age: 1,
        }],
    };
    let v = h.prepare(p.clone()).unwrap();
    assert_eq!(v.budget, 10);
    assert!(v.keys.iter().all(|k| k.pinned));
    h.applied[0].age = 4;
    assert!(!h.prepare(p.clone()).unwrap().keys[0].pinned);
    h.applied[0].key = 2;
    assert_eq!(h.prepare(p.clone()), Err(Error::Shape));
    h.applied.clear();
    h.window = 0;
    assert_eq!(h.prepare(p), Err(Error::Shape));
}
