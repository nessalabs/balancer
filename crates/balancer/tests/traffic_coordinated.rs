//! Queue pressure can force a large exchange even when nominal work alone
//! admits every map. The service schedule determines the unique safe map.
use balancer::traffic::{Burst, Error, Key, Queue, Safety, Snapshot};

#[test]
fn burst_only_exchanges_respect_zero_charges_pins_and_budget() {
    let mut p = Snapshot {
        keys: Vec::new(),
        capacity: vec![vec![100; 8]; 4],
        budget: 55,
    };
    let mut bursts = Vec::new();
    for i in 0..32 {
        let server = i % 4;
        let pinned = i < 4;
        p.keys.push(Key {
            owner: if pinned { server } else { server ^ 1 },
            pinned,
            weight: (i % 5) as u32,
            work: vec![0; 8],
        });
        // Either occurrence may realize this key's one unit of extra work.
        bursts.push(Burst {
            peaks: (0..8).map(|t| u32::from(t % 4 == server)).collect(),
            total: 1,
        });
    }
    let queues: Vec<_> = (0..4)
        .map(|s| Queue {
            service: (0..8).map(|t| if t % 4 == s { 8 } else { 0 }).collect(),
            initial: 0,
            limit: 0,
        })
        .collect();
    let inlet = [32; 8];
    let applied: Vec<_> = p.keys.iter().map(|k| k.owner).collect();
    assert_eq!(p.verify(&applied), Ok(0));
    assert_eq!(
        p.certify_map(&applied, &bursts, &inlet, &queues, 32, true),
        Ok(Safety::Through(0))
    );
    assert_eq!(p.search_safe(&bursts, &inlet, &queues, 32, 0), Ok(None));
    assert_eq!(
        serde_yaml::from_str::<Snapshot>(&serde_yaml::to_string(&p).unwrap()).unwrap(),
        p
    );
    assert_eq!(
        serde_json::from_str::<Snapshot>(&serde_json::to_string(&p).unwrap()).unwrap(),
        p
    );

    // Each of the 28 unpinned keys must leave its current server. One
    // misplaced key can put a unit into a slot with zero service.
    let plan = p
        .search_safe(&bursts, &inlet, &queues, 32, 14)
        .unwrap()
        .unwrap();
    assert_eq!(plan.owners, (0..32).map(|i| i % 4).collect::<Vec<_>>());
    assert_eq!(plan.moved, 55);
    assert_eq!(
        p.certify_map(&plan.owners, &bursts, &inlet, &queues, 32, true),
        Ok(Safety::Through(32))
    );
    let mut illegal = plan.owners.clone();
    illegal.swap(0, 1);
    assert_eq!(p.verify(&illegal), Err(Error::InvalidMap));
    p.budget -= 1;
    assert_eq!(p.verify(&plan.owners), Err(Error::InvalidMap));
    assert_eq!(p.search_safe(&bursts, &inlet, &queues, 32, 14), Ok(None));
}
