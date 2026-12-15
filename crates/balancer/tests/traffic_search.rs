use balancer::traffic::{Key, Snapshot};

// Enumerate maps and reconstruct loads directly, independently of the verifier.
fn optimum(p: &Snapshot) -> Option<u64> {
    let m = p.capacity.len();
    let mut best = None;
    'maps: for mut map in 0..m.pow(p.keys.len() as u32) {
        let mut space = p.capacity.clone();
        let mut cost = 0;
        for k in &p.keys {
            let to = map % m;
            map /= m;
            if k.owner != to {
                if k.pinned {
                    continue 'maps;
                }
                cost += u64::from(k.weight);
            }
            for (c, &v) in space[to].iter_mut().zip(&k.work) {
                if *c < u64::from(v) {
                    continue 'maps;
                }
                *c -= u64::from(v);
            }
        }
        if cost <= p.budget && best.is_none_or(|v| cost < v) {
            best = Some(cost);
        }
    }
    best
}

fn scale(p: &Snapshot, factor: u32) -> Snapshot {
    let mut larger = p.clone();
    for k in &mut larger.keys {
        for w in &mut k.work {
            *w *= factor;
        }
    }
    for c in larger.capacity.iter_mut().flatten() {
        *c *= u64::from(factor);
    }
    larger
}

#[test]
fn relaxing_budget_or_rescaling_cannot_hide_the_four_cheap_moves() {
    let mut p = Snapshot {
        keys: [(1, 2, 6), (0, 6, 2), (0, 3, 9), (1, 7, 7), (0, 5, 1)]
            .into_iter()
            .enumerate()
            .map(|(i, (owner, a, b))| Key {
                pinned: false,
                weight: if i == 0 { 1_000_000 } else { 1 },
                owner,
                work: vec![a, b],
            })
            .collect(),
        capacity: vec![vec![8, 9], vec![16, 19]],
        budget: 4,
    };
    assert_eq!(optimum(&p), Some(4));
    fn permutations(p: &mut Snapshot, start: usize) {
        if start == p.keys.len() {
            for budget in [4, 1_000_005] {
                p.budget = budget;
                let plan = p.search(1).unwrap().unwrap();
                assert_eq!(plan.moved, 4);
                assert_eq!(p.verify(&plan.owners), Ok(4));
                assert_eq!(scale(p, 1_000_000).search(1).unwrap().as_ref(), Some(&plan));
            }
        } else {
            for i in start..p.keys.len() {
                p.keys.swap(start, i);
                permutations(p, start + 1);
                p.keys.swap(start, i);
            }
        }
    }
    permutations(&mut p, 0);
}

#[test]
fn compare_small_search_to_enumeration() {
    let mut seed = 91u32;
    let mut draw = |n| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) % n
    };
    for _ in 0..256 {
        let p = Snapshot {
            keys: (0..6)
                .map(|_| Key {
                    owner: draw(3) as usize,
                    pinned: draw(4) == 0,
                    weight: draw(7),
                    work: vec![draw(6), draw(6)],
                })
                .collect(),
            capacity: (0..3)
                .map(|_| vec![u64::from(draw(16)), u64::from(draw(16))])
                .collect(),
            budget: u64::from(draw(12)),
        };
        assert_eq!(p.search(0), p.repair());
        let result = p.search(1).unwrap();
        assert_eq!(result.as_ref().map(|b| b.moved), optimum(&p));
        if let Some(b) = result {
            assert_eq!(p.verify(&b.owners), Ok(b.moved));
        }
    }
}

#[test]
fn larger_search_keeps_the_same_map_when_units_change() {
    let mut found = 0;
    for offset in 0..8 {
        let p = Snapshot {
            keys: (0..32u32)
                .map(|i| Key {
                    owner: (i as usize % 3),
                    pinned: i % 11 == 0,
                    weight: (i * 17 + offset) % 31,
                    work: vec![(i * 7 + offset) % 13, (i * 5 + offset) % 17],
                })
                .collect(),
            capacity: vec![vec![55, 72]; 4],
            budget: 80,
        };
        let plan = p.search(96).unwrap();
        assert_eq!(scale(&p, 100_000_000).search(96).unwrap(), plan);
        let mut reweighted = p.clone();
        for k in &mut reweighted.keys {
            k.weight *= 10_000;
        }
        reweighted.budget *= 10_000;
        let mut scaled = reweighted.search(96).unwrap();
        if let Some(b) = &mut scaled {
            assert_eq!(b.moved % 10_000, 0);
            b.moved /= 10_000;
        }
        assert_eq!(scaled, plan);
        if let Some(b) = plan {
            found += 1;
            assert_eq!(p.verify(&b.owners), Ok(b.moved));
        }
    }
    assert!(found > 0);
}
