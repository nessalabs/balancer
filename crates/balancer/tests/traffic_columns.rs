//! Cross-server departure and intake regressions for short queues.
use balancer::traffic::{Burst, Error, Key, Queue, Safety, Snapshot};

#[test]
fn overlapping_intervals_need_multiple_departures_and_destinations() {
    // Four-slot control independently minimized by enumerating slot-side
    // min cuts in CP-SAT. The minimum charge is 288.
    let rows = [
        (0, 80, [3, 6, 3, 3], 6, [0, 15, 15, 0]),
        (0, 37, [3, 3, 6, 3], 8, [0, 0, 3, 3]),
        (0, 19, [2, 2, 2, 4], 13, [2, 0, 0, 2]),
        (1, 24, [2, 1, 1, 1], 12, [1, 1, 0, 0]),
        (0, 3, [5, 10, 5, 5], 13, [0, 5, 5, 0]),
        (1, 14, [10, 5, 5, 5], 12, [5, 5, 0, 0]),
        (0, 12, [4, 4, 4, 8], 8, [4, 0, 0, 4]),
        (2, 170, [3, 3, 6, 3], 24, [0, 0, 15, 15]),
        (2, 6, [3, 3, 3, 6], 2, [3, 0, 0, 3]),
        (1, 25, [4, 8, 4, 4], 3, [0, 4, 4, 0]),
        (0, 4, [3, 3, 6, 3], 8, [0, 0, 3, 3]),
        (1, 26, [3, 3, 3, 6], 8, [3, 0, 0, 3]),
        (2, 5, [3, 3, 6, 3], 13, [0, 0, 3, 3]),
        (2, 10, [1, 1, 1, 2], 5, [1, 0, 0, 1]),
        (0, 180, [5, 10, 5, 5], 39, [0, 17, 17, 0]),
        (0, 28, [3, 6, 3, 3], 4, [0, 3, 3, 0]),
    ];
    let (keys, bursts): (Vec<_>, Vec<_>) = rows
        .into_iter()
        .map(|(owner, weight, work, total, peaks)| {
            (
                Key {
                    owner,
                    weight,
                    pinned: false,
                    work: work.to_vec(),
                },
                Burst {
                    total,
                    peaks: peaks.to_vec(),
                },
            )
        })
        .unzip();
    let input = Snapshot {
        keys,
        budget: 321,
        capacity: vec![vec![35, 44, 39, 39]; 3],
    };
    let mut p: Snapshot = serde_json::from_str(&serde_json::to_string(&input).unwrap()).unwrap();
    assert_eq!(p, input);
    let inlet = [7, 19, 18, 11];
    let receiver = Queue {
        service: vec![26, 37, 39, 33],
        initial: 1,
        limit: 3,
    };
    let queues = [
        Queue {
            service: vec![20, 28, 29, 25],
            initial: 0,
            limit: 3,
        },
        receiver.clone(),
        receiver,
    ];
    let plan = p
        .search_safe(&bursts, &inlet, &queues, 19, 2000)
        .unwrap()
        .unwrap();
    assert_eq!(plan.moved, 288);
    assert_eq!(p.verify(&plan.owners), Ok(288));
    assert_eq!(
        p.certify_map(&plan.owners, &bursts, &inlet, &queues, 19, true),
        Ok(Safety::Through(19))
    );
    p.budget = 287;
    assert_eq!(p.verify(&plan.owners), Err(Error::InvalidMap));
    assert!(
        p.search_safe(&bursts, &inlet, &queues, 19, 2000)
            .unwrap()
            .is_none()
    );
}
