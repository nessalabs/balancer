use super::*;
use crate::traffic::Key;

#[test]
fn check_neighborhood_against_enumerating_maps() {
    let mut seed = 1730421u32;
    let mut next = |n| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % n
    };
    let mut found = 0;
    for _ in 0..320 {
        let n = 2 + next(5) as usize;
        let t = 1 + next(4) as usize;
        let p = Snapshot {
            keys: (0..n)
                .map(|i| Key {
                    owner: i % 3,
                    weight: next(4),
                    pinned: next(6) == 0,
                    work: (0..t).map(|_| next(5)).collect(),
                })
                .collect(),
            capacity: (0..3)
                .map(|_| (0..t).map(|_| 3 + u64::from(next(6))).collect())
                .collect(),
            budget: u64::from(next(10)),
        };
        let b: Vec<_> = (0..n)
            .map(|_| Burst {
                total: next(7),
                peaks: (0..t).map(|_| next(5)).collect(),
            })
            .collect();
        let q: Vec<_> = (0..3)
            .map(|_| Queue {
                service: (0..t).map(|_| u64::from(2 + next(6))).collect(),
                initial: u64::from(next(3)),
                limit: u64::from(next(7)),
            })
            .collect();
        let g: Vec<_> = (0..t).map(|_| u64::from(next(7))).collect();
        let r = u64::from(next(9));
        let valid = |owners: &[usize]| {
            let mut incoming = [0; 3];
            let mut outgoing = [0; 3];
            for (k, &s) in p.keys.iter().zip(owners) {
                if s != k.owner {
                    incoming[s] += 1;
                    outgoing[k.owner] += 1;
                }
            }
            incoming.into_iter().chain(outgoing).all(|x| x <= 3)
                && p.certify_map(owners, &b, &g, &q, r, true) == Ok(Safety::Through(r))
        };
        let exists = (0..3usize.pow(n as u32)).any(|mut code| {
            let owners: Vec<_> = (0..n)
                .map(|_| {
                    let site = code % 3;
                    code /= 3;
                    site
                })
                .collect();
            valid(&owners)
        });
        // At this size the work limits cover the whole neighborhood.
        let plan = propose(&p, &b, &g, &q, r, 2000).unwrap();
        assert_eq!(exists, plan.is_some());
        if let Some(plan) = plan {
            found += 1;
            assert!(valid(&plan.owners));
            assert_eq!(p.verify(&plan.owners), Ok(plan.moved));
        }
    }
    assert!((20..300).contains(&found));
}

#[test]
fn aligned_units_and_idle_keys_do_not_hide_a_rotation() {
    for scale in [1, 65536, 65537] {
        let mut capacity = vec![vec![0; 2]; 5];
        let mut keys = Vec::new();
        for i in 0..40usize {
            let owner = i / 8;
            let dest = (owner + usize::from(i % 8 < 3)) % 5;
            let work: Vec<_> = (0..2)
                .map(|j| scale * (1 + ((i.pow(j + 2) + 7 * i + 17 * j as usize) % 101) as u32))
                .collect();
            for (c, &x) in capacity[dest].iter_mut().zip(&work) {
                *c += u64::from(x);
            }
            keys.push(Key {
                owner,
                work,
                pinned: false,
                weight: 1,
            });
        }
        keys.resize(
            140,
            Key {
                owner: 0,
                work: vec![0; 2],
                weight: 0,
                pinned: true,
            },
        );
        let queues: Vec<_> = capacity
            .iter()
            .map(|service| Queue {
                service: service.clone(),
                limit: 0,
                initial: 0,
            })
            .collect();
        let b = vec![
            Burst {
                total: 0,
                peaks: vec![0; 2]
            };
            keys.len()
        ];
        let p = Snapshot {
            keys,
            budget: 15,
            capacity,
        };
        let run = |rounds| {
            p.search_safe_with_exchanges(&b, &[0; 2], &queues, 0, rounds)
                .unwrap()
        };
        assert_eq!(run(0), SearchOutcome::Unresolved);
        let plan = run(2000).into_plan().unwrap();
        assert_eq!(p.verify(&plan.owners), Ok(plan.moved));
        assert_eq!(
            p.certify_map(&plan.owners, &b, &[0; 2], &queues, 0, true),
            Ok(Safety::Through(0))
        );
        let mut bad = plan.owners;
        bad[139] = 1;
        assert_eq!(p.verify(&bad), Err(Error::InvalidMap));
        let encoded = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<Snapshot>(&encoded).unwrap(), p);
    }
}
