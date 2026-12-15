//! Small exhaustive oracle. Enumerate global key-by-slot extras and replay each
//! queue directly, without flow, interval inequalities or planner state.
use balancer::traffic::{Burst, Error, Key, Queue, Safety, SearchOutcome, Snapshot};

#[derive(Debug)]
struct Case {
    snapshot: Snapshot,
    bursts: Vec<Burst>,
    inlet: Vec<u64>,
    queues: Vec<Queue>,
    requested: u64,
}

impl Case {
    // Exhaust the admissible integer traces, including the empty trace.
    fn traces(&self, extras: &mut [u64], cell: usize, out: &mut Vec<Vec<u64>>) {
        if cell == extras.len() {
            out.push(extras.to_vec());
            return;
        }
        let n = self.inlet.len();
        let (k, t) = (cell / n, cell % n);
        let row: u64 = extras[k * n..cell].iter().sum();
        let column: u64 = extras[..cell].iter().skip(t).step_by(n).sum();
        let max = u64::from(self.bursts[k].peaks[t])
            .min(u64::from(self.bursts[k].total) - row)
            .min(self.inlet[t] - column)
            .min(self.requested - extras[..cell].iter().sum::<u64>());
        for x in 0..=max {
            extras[cell] = x;
            self.traces(extras, cell + 1, out);
        }
    }

    fn evaluate(&self, owners: &[usize], traces: &[Vec<u64>]) -> Result<(u64, Safety), Error> {
        let p = &self.snapshot;
        let n = self.inlet.len();
        let mut base = vec![vec![0u128; n]; self.queues.len()];
        let mut moved = 0;
        for (key, &s) in p.keys.iter().zip(owners) {
            if key.owner != s {
                if key.pinned {
                    return Err(Error::InvalidMap);
                }
                moved += u64::from(key.weight);
            }
            for (t, &work) in key.work.iter().enumerate() {
                base[s][t] += u128::from(work);
                if base[s][t] > u128::from(p.capacity[s][t]) {
                    return Err(Error::InvalidMap);
                }
            }
        }
        if moved > p.budget {
            return Err(Error::InvalidMap);
        }

        let mut safe = self.requested;
        for extra in traces {
            for (s, q) in self.queues.iter().enumerate() {
                let mut backlog = u128::from(q.initial);
                for (t, &service) in q.service.iter().enumerate() {
                    backlog += base[s][t];
                    for (k, &owner) in owners.iter().enumerate() {
                        if owner == s {
                            backlog += u128::from(extra[k * n + t]);
                        }
                    }
                    backlog = backlog.saturating_sub(u128::from(service));
                    if backlog > u128::from(q.limit) {
                        let spent = extra.iter().sum::<u64>();
                        if spent == 0 {
                            return Ok((moved, Safety::NominalViolation));
                        }
                        safe = safe.min(spent - 1);
                        break;
                    }
                }
            }
        }
        Ok((moved, Safety::Through(safe)))
    }

    fn check(&self) -> Option<u64> {
        let p = &self.snapshot;
        let mut traces = Vec::new();
        self.traces(
            &mut vec![0; p.keys.len() * self.inlet.len()],
            0,
            &mut traces,
        );
        let servers = self.queues.len();
        let mut owners = vec![0; p.keys.len()];
        let mut optimum = None;
        for mut code in 0..servers.pow(p.keys.len() as u32) {
            for s in &mut owners {
                *s = code % servers;
                code /= servers;
            }
            let expected = self.evaluate(&owners, &traces);
            if let Ok((moved, Safety::Through(r))) = expected
                && r == self.requested
            {
                optimum = Some(optimum.map_or(moved, |cost: u64| cost.min(moved)));
            }
            assert_eq!(
                p.certify_map(
                    &owners,
                    &self.bursts,
                    &self.inlet,
                    &self.queues,
                    self.requested,
                    true
                ),
                expected.map(|(_, safety)| safety),
                "{self:?} owners={owners:?}"
            );
        }

        for rounds in [0, 1, 2_000] {
            let result = p
                .search_safe_outcome(
                    &self.bursts,
                    &self.inlet,
                    &self.queues,
                    self.requested,
                    rounds,
                )
                .unwrap();
            match &result {
                SearchOutcome::Optimal(p) => assert_eq!(Some(p.moved), optimum),
                SearchOutcome::Infeasible => assert_eq!(None, optimum),
                SearchOutcome::Feasible(_) | SearchOutcome::Unresolved => {}
            }
            let plan = result.into_plan();
            if let Some(plan) = &plan {
                assert_eq!(plan.owners.len(), p.keys.len());
                assert!(plan.owners.iter().all(|&s| s < servers));
                assert_eq!(
                    self.evaluate(&plan.owners, &traces),
                    Ok((plan.moved, Safety::Through(self.requested))),
                    "{self:?} rounds={rounds} plan={plan:?}"
                );
            }
            // A short run may be inconclusive. Require the independently
            // calculated optimum on these tiny fixtures with a full budget.
            if rounds == 2_000 {
                assert_eq!(plan.map(|x| x.moved), optimum, "{self:?}");
            }
        }
        optimum
    }
}

fn two_keys() -> Case {
    Case {
        snapshot: Snapshot {
            keys: vec![
                Key {
                    owner: 0,
                    pinned: false,
                    weight: 1,
                    work: vec![1]
                };
                2
            ],
            capacity: vec![vec![2]; 2],
            budget: 1,
        },
        bursts: vec![
            Burst {
                total: 1,
                peaks: vec![1]
            };
            2
        ],
        inlet: vec![2],
        queues: vec![
            Queue {
                initial: 0,
                limit: 0,
                service: vec![2]
            };
            2
        ],
        requested: 2,
    }
}

#[test]
fn nominally_free_map_requires_an_affordable_split() {
    let mut c = two_keys();
    assert_eq!(c.check(), Some(1));
    c.snapshot.budget = 0;
    assert_eq!(c.check(), None);
    c.snapshot.keys[0].weight = 0;
    assert_eq!(c.check(), Some(0));
    c.snapshot.keys[0].pinned = true;
    assert_eq!(c.check(), None);
    c.requested = 0;
    assert_eq!(c.check(), Some(0));
}

#[test]
fn a_witness_must_respect_the_requested_cap_even_with_maximum_peaks() {
    let mut c = two_keys();
    c.requested = 1;
    c.inlet[0] = u64::MAX;
    for b in &mut c.bursts {
        b.total = u32::MAX;
        b.peaks[0] = u32::MAX;
    }
    // More than one extra unit would incorrectly rule out both split maps.
    assert_eq!(c.check(), Some(1));
    c.requested = 2;
    assert_eq!(c.check(), None);
}

#[test]
fn either_base_or_burst_relief_can_be_cheaper() {
    let mut c = two_keys();
    c.snapshot.capacity = vec![vec![4]; 2];
    c.queues[0].service = vec![5];
    c.queues[1].service = vec![4];
    c.inlet[0] = 10;
    c.snapshot.keys[0].work[0] = 4;
    c.bursts[0].total = 0;
    c.snapshot.keys[1].work[0] = 0;
    c.bursts[1].total = 10;
    c.bursts[1].peaks[0] = 10;
    // Base 4 + min(2, 10) exceeds 5. Removing either key is sufficient.
    c.snapshot.budget = 4;
    for (a, b) in [(1, 3), (3, 1)] {
        c.snapshot.keys[0].weight = a;
        c.snapshot.keys[1].weight = b;
        assert_eq!(c.check(), Some(1));
    }
}

#[test]
fn robust_swap_pays_for_both_keys_once_across_the_horizon() {
    let mut c = two_keys();
    c.snapshot.keys[1].owner = 1;
    c.snapshot.budget = 2 * u64::from(u32::MAX);
    for key in &mut c.snapshot.keys {
        key.weight = u32::MAX;
        key.work = vec![1, 1];
    }
    c.snapshot.capacity = vec![vec![1, 1]; 2];
    c.bursts[0].peaks = vec![1, 0];
    c.bursts[1].peaks = vec![0, 1];
    c.inlet = vec![1, 1];
    c.queues[0].service = vec![1, 2];
    c.queues[1].service = vec![2, 1];
    c.requested = u64::MAX;
    assert_eq!(c.check(), Some(c.snapshot.budget));
    c.snapshot.budget -= 1;
    assert_eq!(c.check(), None);
}

#[test]
fn the_same_ambiguous_bounds_can_hide_a_safe_or_unsafe_map() {
    let mut c = two_keys();
    for key in &mut c.snapshot.keys {
        key.work = vec![0; 3];
    }
    c.snapshot.capacity = vec![vec![0; 3]; 2];
    c.queues = vec![
        Queue {
            initial: 0,
            limit: 1,
            service: vec![0; 3]
        };
        2
    ];
    c.inlet = vec![1, 0, 1];
    c.bursts[0].peaks = vec![0, 1, 0];
    c.bursts[1].peaks = vec![1, 0, 1];
    assert_eq!(c.check(), Some(0)); // Only key 1 can use an open slot.
    c.bursts[0].peaks = vec![0, 1, 1];
    c.bursts[1].peaks = vec![1, 1, 0];
    assert_eq!(c.check(), Some(1)); // One unit at each end, no service in between.
    c.requested = 1;
    assert_eq!(c.check(), Some(0));
}

#[test]
fn initial_backlog_and_late_bursts_survive_different_service_profiles() {
    let mut c = two_keys();
    c.snapshot.keys.truncate(1);
    c.snapshot.keys[0].work = vec![1, 0];
    c.snapshot.capacity = vec![vec![1, 0]; 3];
    c.bursts = vec![Burst {
        total: 1,
        peaks: vec![0, 1],
    }];
    c.inlet = vec![0, 1];
    c.queues = vec![
        Queue {
            initial: u64::MAX,
            limit: 0,
            service: vec![u64::MAX, 1],
        },
        Queue {
            initial: 0,
            limit: 0,
            service: vec![u64::MAX, 0],
        },
        Queue {
            initial: 0,
            limit: 0,
            service: vec![1, 1],
        },
    ];
    // Only server 2 can accept the work. Server 1 cannot bank idle service.
    assert_eq!(c.check(), Some(1));
    c.snapshot.capacity[2][0] = 0;
    assert_eq!(c.check(), None);
    c.snapshot.keys.clear();
    c.bursts.clear();
    assert_eq!(c.check(), Some(0));
    c.queues[0].service[0] -= 1;
    assert_eq!(c.check(), None); // Even an empty server can fail.
}

#[test]
fn queue_fields_round_trip_and_reject_unknown_limits() {
    let q = Queue {
        initial: 2,
        limit: 3,
        service: vec![0, 4],
    };
    let json = serde_json::to_string(&q).unwrap();
    let yaml = serde_yaml::to_string(&q).unwrap();
    for decoded in [
        serde_json::from_str::<Queue>(&json).unwrap(),
        serde_yaml::from_str::<Queue>(&yaml).unwrap(),
    ] {
        assert_eq!(
            (decoded.initial, decoded.limit, decoded.service),
            (2, 3, vec![0, 4])
        );
    }
    assert!(
        serde_json::from_str::<Queue>(r#"{"initial":2,"limit":3,"service":[0,4],"max":1}"#)
            .is_err()
    );
}

#[test]
fn malformed_inputs_fail_before_any_early_return() {
    let invalid = |mutate: fn(&mut Case)| {
        let mut c = two_keys();
        mutate(&mut c);
        assert_eq!(
            c.snapshot.search_safe(&c.bursts, &c.inlet, &c.queues, 0, 0),
            Err(Error::Shape)
        );
    };
    invalid(|c| c.snapshot.keys[0].owner = 2);
    invalid(|c| c.snapshot.keys[0].work.clear());
    invalid(|c| c.snapshot.capacity.clear());
    invalid(|c| c.snapshot.capacity[1].push(0));
    invalid(|c| c.bursts.clear());
    invalid(|c| c.bursts[1].peaks.clear());
    invalid(|c| c.inlet.push(0));
    invalid(|c| c.queues.truncate(1));
    invalid(|c| c.queues[1].service.clear());
}

#[test]
fn tiny_forecasts_match_every_map_and_admissible_trace() {
    let mut seed = 0x67d17445u32;
    let mut draw = |bound| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed % bound
    };
    for case in 0..256 {
        let servers = 2 + case % 3;
        let keys = match servers {
            2 => 2 + draw(7),
            3 => 2 + draw(4),
            _ => 2 + draw(3),
        };
        let n = 1 + draw(4) as usize;
        let mut c = Case {
            snapshot: Snapshot {
                keys: Vec::new(),
                capacity: Vec::new(),
                budget: u64::from(draw(10)),
            },
            bursts: Vec::new(),
            inlet: (0..n).map(|_| u64::from(draw(4))).collect(),
            queues: Vec::new(),
            requested: u64::from(draw(4)),
        };
        for _ in 0..keys {
            c.snapshot.keys.push(Key {
                owner: draw(servers) as usize,
                pinned: draw(6) == 0,
                weight: draw(5),
                work: (0..n).map(|_| draw(3)).collect(),
            });
            c.bursts.push(Burst {
                total: draw(4),
                peaks: (0..n).map(|_| draw(3)).collect(),
            });
        }
        for _ in 0..servers {
            c.snapshot
                .capacity
                .push((0..n).map(|_| u64::from(1 + draw(6))).collect());
            c.queues.push(Queue {
                service: (0..n).map(|_| u64::from(draw(6))).collect(),
                initial: u64::from(draw(4)),
                limit: u64::from(draw(5)),
            });
        }
        c.check();
    }
}
