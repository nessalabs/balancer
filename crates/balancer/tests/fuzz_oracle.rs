use balancer::{
    verify_independent, verify_independent_full, BalanceFormula, Budget, CompiledModel,
    ConstraintSpec, ExhaustiveEngine, GoalKind, GoalSpec, GreedyEngine, LabelExpr, LabelValue,
    LocalSearchEngine, PopEngine, PreferenceSpec, Problem, ResourceChurnLimit, Session,
    SolveError, SolveMode, SolveStatus, Solver, SolverPreset, TargetTier, UnitExpr, UnitSpec,
};
use std::collections::BTreeMap;

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        self.0 = z;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn range(&mut self, n: usize) -> usize {
        (self.next_u64() as usize) % n
    }
}

#[test]
fn local_search_and_tight_pack_solve_minimal_max_distinct_groups_repro() {
    // 2 targets, 3 units (2 of group A, 1 of group B), max_distinct_groups: 1 per target.
    // A naive greedy order can put A1 on t0 and B1 on t1, or A1 on t0 and A2 on t1 (blocking B1),
    // requiring 1 move + 1 placement to reach feasibility.
    let problem = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::MaxDistinctGroups {
            group: "tenant".to_string(),
            where_unit: vec![],
            scope: None,
            on_target_label: None,
            max_distinct: 1,
        })
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u_a1")
        .demand([("cpu", 4.0)])
        .group("tenant", "A")
        .done()
        .unit("u_a2")
        .demand([("cpu", 4.0)])
        .group("tenant", "A")
        .done()
        .unit("u_b1")
        .demand([("cpu", 4.0)])
        .group("tenant", "B")
        .done()
        .build();

    let exact = ExhaustiveEngine.solve(&problem, Budget::millis(500)).unwrap();
    assert_eq!(exact.status, SolveStatus::Optimal);
    assert!(exact.violations.is_empty());

    let ls = LocalSearchEngine.solve(&problem, Budget::millis(500)).unwrap();
    assert_eq!(ls.status, SolveStatus::Feasible, "LS missed feasible solution: {ls:?}");
    assert!(ls.unassigned.is_empty());
    assert!(ls.violations.is_empty());

    let tp = SolverPreset::TightPack.solve(&problem, Budget::millis(500)).unwrap();
    assert_eq!(tp.status, SolveStatus::Feasible, "TightPack missed feasible solution: {tp:?}");
    assert!(tp.unassigned.is_empty());
    assert!(tp.violations.is_empty());
}

#[test]
fn local_search_and_tight_pack_repair_require_violations_under_max_churn() {
    // Rebalance mode with max_churn: 2 and two `require` violations plus an imbalanced healthy
    // unit. The solver must spend the 2 moves repairing the two `require` violations instead of
    // spending a move on balance.
    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::MaxChurn {
            max_total_moves: Some(2),
            max_moves_per_target: None,
            max_moved_resource: None,
        })
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 20.0)])
        .label("zone", "a")
        .done()
        .target("t1")
        .capacity([("cpu", 20.0)])
        .label("zone", "b")
        .done()
        .unit("u_viol1")
        .demand([("cpu", 1.0)])
        .require(LabelExpr::eq("zone", "b"))
        .assigned("t0")
        .done()
        .unit("u_viol2")
        .demand([("cpu", 1.0)])
        .require(LabelExpr::eq("zone", "b"))
        .assigned("t0")
        .done()
        .unit("u_heavy1")
        .demand([("cpu", 8.0)])
        .assigned("t0")
        .done()
        .unit("u_heavy2")
        .demand([("cpu", 8.0)])
        .assigned("t0")
        .done()
        .build();

    let exact = ExhaustiveEngine.solve(&problem, Budget::millis(500)).unwrap();
    assert_eq!(exact.status, SolveStatus::Optimal);

    for (name, sol) in [
        ("greedy", GreedyEngine.solve(&problem, Budget::millis(500)).unwrap()),
        ("local_search", LocalSearchEngine.solve(&problem, Budget::millis(500)).unwrap()),
        ("tight_pack", SolverPreset::TightPack.solve(&problem, Budget::millis(500)).unwrap()),
    ] {
        assert_eq!(
            sol.status,
            SolveStatus::Feasible,
            "{name} failed to repair require violations under max_churn=2: violations={:?}",
            sol.violations
        );
        assert!(sol.violations.is_empty(), "{name} had violations: {:?}", sol.violations);
        assert!(sol.unassigned.is_empty());
    }
}

#[test]
fn session_place_unit_enforces_spread_quota_require_and_full_scan_fallback() {
    // 1. Spread + hard Quota + model-level Require rule.
    let problem = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::Require {
            where_unit: vec![UnitExpr::label_eq("tier", "prod")],
            require_target: vec![LabelExpr::eq("env", "prod")],
        })
        .constraint(ConstraintSpec::Spread {
            group: Some("service".to_string()),
            where_unit: vec![],
            max_per_target: Some(1),
            scope: None,
            on_target_label: None,
            max_per_scope: None,
            min_scopes: None,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![UnitExpr::label_eq("service", "api")],
            where_target: vec![],
            resource: "cpu".to_string(),
            max_absolute: Some(4.0),
            max_share: None,
            soft: false,
        })
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 10.0)])
        .label("env", "prod")
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .label("env", "prod")
        .done()
        .target("t2")
        .capacity([("cpu", 10.0)])
        .label("env", "dev")
        .done()
        .build();

    let mut session = Session::new(problem.clone(), Budget::millis(500)).unwrap();
    let mut full_problem = problem;
    let mut assignments = BTreeMap::new();

    for i in 0..6 {
        let mut spec = UnitSpec::default();
        spec.demand.insert("cpu".to_string(), 2.0);
        spec.labels
            .insert("tier".to_string(), "prod".into());
        spec.labels
            .insert("service".to_string(), "api".into());
        spec.groups.insert("tier".to_string(), "prod".to_string());
        spec.groups.insert("service".to_string(), "api".to_string());
        let name = format!("dyn-{i}");
        if let Some(target) = session.place_unit(name.clone(), &spec) {
            full_problem.units.insert(name.clone(), spec);
            assignments.insert(name, target);
        }
    }

    // Quota caps total `api` CPU at 4.0 (2 units of 2.0 CPU), spread caps 1 per target,
    // and Require restricts `prod` units to `t0`/`t1` (never `t2`).
    assert_eq!(assignments.len(), 2);
    for t in assignments.values() {
        assert_ne!(t, "t2", "Session violated model-level Require rule");
    }
    let violations = verify_independent(&full_problem, &assignments);
    assert!(
        violations.is_empty(),
        "Session::place_unit produced constraint violations: {violations:?}"
    );

    // 2. Full-scan fallback when M > 256 and only one target has remaining capacity.
    let mut b = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0));
    for i in 0..300 {
        let cap = if i == 299 { 4.0 } else { 0.0 };
        b = b.target(format!("node-{i:03}")).capacity([("cpu", cap)]).done();
    }
    let big_prob = b.build();
    let mut big_session = Session::new(big_prob, Budget::millis(500)).unwrap();
    let mut arrival = UnitSpec::default();
    arrival.demand.insert("cpu".to_string(), 2.0);
    let placed = big_session.place_unit("late-arrival", &arrival);
    assert_eq!(
        placed.as_deref(),
        Some("node-299"),
        "Session::place_unit failed to fall back to full scan when sampled window was full"
    );
}

#[test]
fn exhaustive_engine_rejects_splittable_units() {
    let problem = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 6.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 6.0)])
        .done()
        .unit("u_big")
        .demand([("cpu", 10.0)])
        .splittable(true)
        .done()
        .build();

    let res = ExhaustiveEngine.solve(&problem, Budget::millis(500));
    assert!(
        matches!(res, Err(SolveError::Unsupported(_))),
        "ExhaustiveEngine must reject splittable units instead of claiming Optimal/Infeasible, got: {res:?}"
    );
}

#[test]
fn differential_fuzz_local_search_and_tight_pack_against_exhaustive_1000_cases() {
    let mut rng = Rng(0x2026_1211_cafe_babe);
    let mut feasible_cases = 0usize;
    let mut infeasible_cases = 0usize;

    for case in 0..1000 {
        let n_targets = 2 + rng.range(3); // 2..=4
        let n_units = 3 + rng.range(5); // 3..=7
        let is_rebalance = rng.range(4) == 0;

        let mut b = Problem::builder().capacity_limit("cpu", 1.0);
        if is_rebalance {
            b = b.mode(SolveMode::Rebalance);
            let max_moves = 1 + rng.range(n_units);
            b = b.constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(max_moves),
                max_moves_per_target: None,
                max_moved_resource: None,
            });
        }

        // Mix constraint types across cases.
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::MaxDistinctGroups {
                group: "g".to_string(),
                where_unit: vec![],
                scope: None,
                on_target_label: None,
                max_distinct: 1 + rng.range(2),
            });
        }
        if rng.range(4) == 0 {
            b = b.constraint(ConstraintSpec::Spread {
                group: Some("g".to_string()),
                where_unit: vec![],
                max_per_target: Some(1 + rng.range(2)),
                scope: None,
                on_target_label: None,
                max_per_scope: None,
                min_scopes: None,
            });
        }
        if rng.range(5) == 0 {
            b = b.constraint(ConstraintSpec::Colocate {
                group: Some("c".to_string()),
                where_unit: vec![],
                scope: Some("rack".to_string()),
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            });
        }

        b = b
            .goal(GoalSpec::last_resort().priority(0))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1));

        let zones = ["z0", "z1"];
        for t in 0..n_targets {
            let cap = (4 + rng.range(9)) as f64;
            let zone = zones[t % zones.len()];
            let rack = if t % 2 == 0 { "r0" } else { "r1" };
            let tier = if t + 1 == n_targets && rng.range(3) == 0 {
                TargetTier::LastResort
            } else {
                TargetTier::Primary
            };
            b = b
                .target(format!("t{t}"))
                .capacity([("cpu", cap)])
                .label("zone", zone)
                .scope("rack", rack)
                .tier(tier)
                .done();
        }

        let groups = ["A", "B", "C"];
        for u in 0..n_units {
            let dem = (1 + rng.range(5)) as f64;
            let g = groups[rng.range(groups.len())];
            let mut ub = b
                .unit(format!("u{u}"))
                .demand([("cpu", dem)])
                .group("g", g);
            if rng.range(2) == 0 {
                ub = ub.group("c", if u % 2 == 0 { "c0" } else { "c1" });
            }
            if rng.range(3) == 0 {
                ub = ub.require(LabelExpr::eq("zone", zones[rng.range(zones.len())]));
            }
            if is_rebalance {
                let init_t = rng.range(n_targets);
                ub = ub.assigned(format!("t{init_t}"));
            }
            b = ub.done();
        }

        let problem = b.build();
        let exact = ExhaustiveEngine.solve(&problem, Budget::millis(300)).unwrap();

        if exact.status == SolveStatus::Optimal {
            feasible_cases += 1;
            let exact_viols =
                verify_independent_full(&problem, &exact.assignments, &exact.split_assignments);
            assert!(
                exact_viols.is_empty(),
                "case {case}: ExhaustiveEngine Optimal solution failed verify_independent_full: {exact_viols:?}"
            );

            let ls = LocalSearchEngine.solve(&problem, Budget::millis(300)).unwrap();
            assert_eq!(
                ls.status,
                SolveStatus::Feasible,
                "case {case}: LocalSearch missed feasible solution (exact=Optimal, ls={:?}, unassigned={:?}, violations={:?})",
                ls.status,
                ls.unassigned,
                ls.violations
            );
            assert!(ls.unassigned.is_empty());
            assert!(ls.violations.is_empty());
            let ls_viols =
                verify_independent_full(&problem, &ls.assignments, &ls.split_assignments);
            assert!(
                ls_viols.is_empty(),
                "case {case}: LocalSearch Feasible solution failed verify_independent_full: {ls_viols:?}"
            );
            if let Some((tier, delta)) = ls.objective.improvement_over(&exact.objective) {
                assert!(
                    delta <= 1e-5,
                    "case {case}: LocalSearch beat ExhaustiveEngine on tier {tier} by {delta}!"
                );
            }

            // Spot-check TightPack on every 4th feasible case to keep test runtime fast.
            if case % 4 == 0 {
                let tp = SolverPreset::TightPack
                    .solve(&problem, Budget::millis(300))
                    .unwrap();
                assert_eq!(
                    tp.status,
                    SolveStatus::Feasible,
                    "case {case}: TightPack missed feasible solution (exact=Optimal, tp={:?}, unassigned={:?}, violations={:?})",
                    tp.status,
                    tp.unassigned,
                    tp.violations
                );
                assert!(tp.unassigned.is_empty());
                assert!(tp.violations.is_empty());
                let tp_viols =
                    verify_independent_full(&problem, &tp.assignments, &tp.split_assignments);
                assert!(
                    tp_viols.is_empty(),
                    "case {case}: TightPack Feasible solution failed verify_independent_full: {tp_viols:?}"
                );
                if let Some((tier, delta)) = tp.objective.improvement_over(&exact.objective) {
                    assert!(
                        delta <= 1e-5,
                        "case {case}: TightPack beat ExhaustiveEngine on tier {tier} by {delta}!"
                    );
                }
            }
        } else {
            infeasible_cases += 1;
            assert_eq!(
                exact.status,
                SolveStatus::Infeasible,
                "case {case}: expected ExhaustiveEngine to prove Infeasible (not {:?})",
                exact.status
            );

            // Soundness half: neither LocalSearchEngine nor TightPack may claim Feasible/Optimal
            // on an exact-proven Infeasible instance.
            let ls = LocalSearchEngine.solve(&problem, Budget::millis(300)).unwrap();
            assert!(
                !matches!(ls.status, SolveStatus::Feasible | SolveStatus::Optimal),
                "case {case}: LocalSearch returned {:?} on exact-Infeasible instance! assignments={:?}",
                ls.status,
                ls.assignments
            );
            let tp = SolverPreset::TightPack
                .solve(&problem, Budget::millis(300))
                .unwrap();
            assert!(
                !matches!(tp.status, SolveStatus::Feasible | SolveStatus::Optimal),
                "case {case}: TightPack returned {:?} on exact-Infeasible instance! assignments={:?}",
                tp.status,
                tp.assignments
            );
        }
    }

    assert!(
        feasible_cases > 300,
        "expected >300 feasible fuzz cases, got {feasible_cases} (infeasible={infeasible_cases})"
    );
    assert!(
        infeasible_cases > 50,
        "expected >50 infeasible fuzz cases to exercise soundness checks, got {infeasible_cases}"
    );
}

#[test]
fn differential_fuzz_medium_scale_above_bt_find_200_cases() {
    // Strictly above `bt_find`'s N <= 12 && M <= 8 fallback cutoff (N in 14..=20, M in 5..=9).
    let mut rng = Rng(0x2026_abcd_1357_2468);
    let mut feasible_ls = 0usize;
    let mut feasible_pop = 0usize;

    for case in 0..200 {
        let n_targets = 5 + rng.range(5); // 5..=9
        let n_units = 14 + rng.range(7); // 14..=20
        let is_rebalance = rng.range(3) == 0;

        let mut b = Problem::builder();
        if is_rebalance {
            b = b.mode(SolveMode::Rebalance);
        }

        // 2 resources: cpu and ram.
        let cpu_util = if rng.range(4) == 0 { 0.9 } else { 1.0 };
        b = b
            .capacity_limit("cpu", cpu_util)
            .capacity_limit("ram", 1.0);

        // Occasional Drain of one target.
        let drained_idx = if rng.range(4) == 0 {
            let idx = rng.range(n_targets);
            b = b.drain([format!("t{idx}")]);
            Some(idx)
        } else {
            None
        };

        // Model-level Require rule.
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Require {
                where_unit: vec![UnitExpr::label_eq("tier", "prod")],
                require_target: vec![LabelExpr::eq("env", "prod")],
            });
        }

        // Hard and soft Quota rules.
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "alpha")],
                where_target: if rng.range(2) == 0 {
                    vec![LabelExpr::eq("zone", "z0")]
                } else {
                    vec![]
                },
                resource: if rng.range(2) == 0 { "cpu" } else { "ram" }.to_string(),
                max_absolute: Some((12 + rng.range(16)) as f64),
                max_share: None,
                soft: false,
            });
        }
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "beta")],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some((6 + rng.range(10)) as f64),
                max_share: None,
                soft: true,
            });
        }

        // Spread.
        if rng.range(2) == 0 {
            let use_scope = rng.range(2) == 0;
            b = b.constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                where_unit: vec![],
                max_per_target: Some(1 + rng.range(3)),
                scope: if use_scope {
                    Some("rack".to_string())
                } else {
                    None
                },
                on_target_label: None,
                max_per_scope: if use_scope {
                    Some(2 + rng.range(3))
                } else {
                    None
                },
                min_scopes: None,
            });
        }

        // Colocate.
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::Colocate {
                group: Some("col".to_string()),
                where_unit: vec![],
                scope: Some("rack".to_string()),
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            });
        }

        // Depend.
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::Depend {
                group: "role".to_string(),
                scope: "rack".to_string(),
                dependencies: vec![("app".to_string(), "db".to_string())],
            });
        }

        // MaxDistinctGroups.
        if rng.range(2) == 0 {
            let scoped = rng.range(3) == 0;
            b = b.constraint(ConstraintSpec::MaxDistinctGroups {
                group: "tenant".to_string(),
                where_unit: vec![],
                scope: if scoped {
                    Some("rack".to_string())
                } else {
                    None
                },
                on_target_label: None,
                max_distinct: 1 + rng.range(3),
            });
        }

        // MaxChurn (total + per-target + occasional resource limit) in Rebalance mode.
        if is_rebalance {
            b = b.constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(2 + rng.range(n_units)),
                max_moves_per_target: Some(1 + rng.range(4)),
                max_moved_resource: if rng.range(3) == 0 {
                    Some(ResourceChurnLimit {
                        resource: "cpu".to_string(),
                        max_absolute: (8 + rng.range(20)) as f64,
                    })
                } else {
                    None
                },
            });
        }

        // Diverse tiered goals.
        let mut prio = 0u32;
        if rng.range(2) == 0 {
            b = b.goal(GoalSpec::last_resort().priority(prio));
            prio += 1;
        }
        if rng.range(2) == 0 {
            b = b.goal(GoalSpec::quota_overage().priority(prio));
            prio += 1;
        }
        if rng.range(2) == 0 {
            b = b.goal(
                GoalSpec {
                    priority: prio,
                    weight: 1.0,
                    kind: GoalKind::SoftCapacity {
                        resource: "cpu".to_string(),
                    },
                },
            );
            prio += 1;
        }
        if rng.range(2) == 0 {
            b = b.goal(GoalSpec::affinity().priority(prio));
            prio += 1;
        }
        if rng.range(3) == 0 {
            b = b.goal(GoalSpec::fixed_cost().priority(prio));
            prio += 1;
        }
        let cpu_formula = if rng.range(3) == 0 {
            BalanceFormula::Max
        } else {
            BalanceFormula::Squares
        };
        b = b
            .goal(GoalSpec::balance("cpu", cpu_formula).priority(prio))
            .goal(GoalSpec::balance("ram", BalanceFormula::Squares).priority(prio + 1));

        let zones = ["z0", "z1"];
        let envs = ["prod", "dev"];
        let racks = ["r0", "r1", "r2"];
        for t in 0..n_targets {
            let cpu_cap = (12 + rng.range(16)) as f64;
            let ram_cap = (16 + rng.range(24)) as f64;
            let env = if t < n_targets.div_ceil(2) {
                envs[0]
            } else {
                envs[1]
            };
            let tier = if t + 1 == n_targets && rng.range(2) == 0 {
                TargetTier::LastResort
            } else if t + 2 == n_targets && rng.range(3) == 0 {
                TargetTier::Secondary
            } else {
                TargetTier::Primary
            };
            let mut tb = b
                .target(format!("t{t}"))
                .capacity([("cpu", cpu_cap), ("ram", ram_cap)])
                .label("zone", zones[t % zones.len()])
                .label("env", env)
                .scope("rack", racks[t % racks.len()])
                .tier(tier)
                .fixed_cost((1 + rng.range(10)) as f64);
            // Attach soft_capacity by mutating after build below if desired, or set via TargetSpec;
            // keep builder clean and inject soft_capacity on Problem after build.
            let _ = &mut tb;
            b = tb.done();
        }

        let teams = ["alpha", "beta", "gamma"];
        let svcs = ["s0", "s1", "s2", "s3"];
        let tenants = ["tn0", "tn1", "tn2", "tn3"];
        for u in 0..n_units {
            let cpu_dem = (1 + rng.range(5)) as f64;
            let ram_dem = (1 + rng.range(6)) as f64;
            let team = teams[rng.range(teams.len())];
            let tier_lbl = if rng.range(3) == 0 { "prod" } else { "dev" };
            let mut ub = b
                .unit(format!("u{u}"))
                .demand([("cpu", cpu_dem), ("ram", ram_dem)])
                .label("team", team)
                .label("tier", tier_lbl)
                .group("svc", svcs[rng.range(svcs.len())])
                .group("tenant", tenants[rng.range(tenants.len())]);

            if rng.range(3) == 0 {
                ub = ub.group("col", if u % 2 == 0 { "c0" } else { "c1" });
            }
            if u < 2 {
                ub = ub.group("role", "db");
            } else if rng.range(4) == 0 {
                ub = ub.group("role", "app");
            }
            if rng.range(4) == 0 {
                ub = ub.require(LabelExpr::eq("zone", zones[rng.range(zones.len())]));
            }
            if rng.range(3) == 0 {
                ub = ub.prefer_target(format!("t{}", rng.range(n_targets)), 2.5);
            } else if rng.range(3) == 0 {
                ub = ub.prefer_scope("rack", racks[rng.range(racks.len())], 1.5);
            }
            if is_rebalance {
                let init_t = rng.range(n_targets);
                ub = ub.assigned(format!("t{init_t}"));
                // Avoid pinning onto drained target, just normal rebalance initial assignment.
                let _ = drained_idx;
            }
            b = ub.done();
        }

        let mut problem = b.build();
        for (idx, t_spec) in problem.targets.values_mut().enumerate() {
            if let Some(&cap) = t_spec.capacity.get("cpu") {
                t_spec
                    .soft_capacity
                    .insert("cpu".to_string(), (cap * (0.6 + 0.1 * (idx % 3) as f64)).min(cap));
            }
        }

        let model = CompiledModel::compile(problem.clone()).unwrap();
        let budget = Budget::millis(6).with_explanations(false);
        let greedy = GreedyEngine.solve_compiled(&model, budget.clone()).unwrap();
        let ls = LocalSearchEngine
            .solve_compiled(&model, budget.clone())
            .unwrap();
        let tp = SolverPreset::TightPack
            .solve_compiled(&model, budget.clone())
            .unwrap();
        let pop = PopEngine::with_shards(2)
            .solve_compiled(&model, budget)
            .unwrap();

        if ls.status == SolveStatus::Feasible {
            feasible_ls += 1;
        }
        if pop.status == SolveStatus::Feasible {
            feasible_pop += 1;
        }

        for (engine_name, sol, may_claim_optimal) in [
            ("greedy", &greedy, false),
            ("local_search", &ls, false),
            ("tight_pack", &tp, false),
            ("pop_2", &pop, false),
        ] {
            let indep =
                verify_independent_full(&problem, &sol.assignments, &sol.split_assignments);
            assert_eq!(
                indep, sol.violations,
                "case {case} ({engine_name}): verify_independent_full diverged from sol.violations"
            );
            if matches!(sol.status, SolveStatus::Feasible | SolveStatus::Optimal) {
                assert!(
                    indep.is_empty() && sol.unassigned.is_empty(),
                    "case {case} ({engine_name}): status={:?} but indep={indep:?}, unassigned={:?}",
                    sol.status,
                    sol.unassigned
                );
            }
            for (&tier, &val) in &sol.objective.tiers {
                assert!(
                    val.is_finite(),
                    "case {case} ({engine_name}): non-finite objective on tier {tier}: {val}"
                );
            }
            if !may_claim_optimal {
                assert_ne!(
                    sol.status,
                    SolveStatus::Optimal,
                    "case {case} ({engine_name}): heuristic/budgeted solver illegally claimed Optimal on N={n_units}, M={n_targets}"
                );
            }
        }
    }

    assert!(
        feasible_ls > 30,
        "expected >30 feasible medium-scale cases for LocalSearch, got {feasible_ls}"
    );
    assert!(
        feasible_pop > 30,
        "expected >30 feasible medium-scale cases for PopEngine(2), got {feasible_pop}"
    );
}

#[test]
fn differential_fuzz_session_online_sequences_50_cases() {
    let mut rng = Rng(0x5e55_1000_f00d_cafe);
    let mut total_placed = 0usize;
    let mut total_removed = 0usize;
    let mut total_rejected_collisions = 0usize;
    let mut total_rejected_invalid = 0usize;

    for case in 0..50 {
        let n_targets = 3 + rng.range(5); // 3..=7
        let use_transient = rng.range(2) == 0;
        let is_rebalance_base = use_transient && rng.range(2) == 0;

        let mut b = Problem::builder();
        if is_rebalance_base {
            b = b.mode(SolveMode::Rebalance);
        }

        // Unscoped Capacity (optionally transient on cpu) + Scoped Capacity on rack.
        b = b
            .constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: use_transient,
            })
            .capacity_limit("ram", 1.0);
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(0.9),
                max_absolute: None,
                scope: Some("rack".to_string()),
                transient: false,
            });
        }

        // Optional Drain on one target when M >= 4.
        let drained_t = if n_targets >= 4 && rng.range(2) == 0 {
            let idx = n_targets - 1;
            b = b.drain([format!("t{idx}")]);
            Some(idx)
        } else {
            None
        };

        // Model-level Require.
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Require {
                where_unit: vec![UnitExpr::label_eq("tier", "prod")],
                require_target: vec![LabelExpr::eq("env", "prod")],
            });
        }

        // Hard and soft Quota.
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "alpha")],
                where_target: if rng.range(2) == 0 {
                    vec![LabelExpr::eq("env", "prod")]
                } else {
                    vec![]
                },
                resource: "cpu".to_string(),
                max_absolute: Some((8 + rng.range(10)) as f64),
                max_share: None,
                soft: false,
            });
        }
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "beta")],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some((4 + rng.range(8)) as f64),
                max_share: None,
                soft: true,
            });
        }

        // Spread (max_per_target and/or max_per_scope; no min_scopes which is batch-only).
        if rng.range(2) == 0 {
            let with_scope = rng.range(2) == 0;
            b = b.constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                where_unit: vec![],
                max_per_target: Some(1 + rng.range(2)),
                scope: if with_scope {
                    Some("rack".to_string())
                } else {
                    None
                },
                on_target_label: None,
                max_per_scope: if with_scope {
                    Some(2 + rng.range(2))
                } else {
                    None
                },
                min_scopes: None,
            });
        }

        // Colocate.
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::Colocate {
                group: Some("col".to_string()),
                where_unit: vec![],
                scope: Some("rack".to_string()),
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            });
        }

        // Depend.
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Depend {
                group: "role".to_string(),
                scope: "rack".to_string(),
                dependencies: vec![("web".to_string(), "db".to_string())],
            });
        }

        // MaxDistinctGroups.
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::MaxDistinctGroups {
                group: "tenant".to_string(),
                where_unit: vec![],
                scope: None,
                on_target_label: None,
                max_distinct: 1 + rng.range(2),
            });
        }

        // Goals: ReserveSpecialized, QuotaOverage, Affinity, ConsistentHash, Balance.
        b = b
            .goal(GoalSpec::reserve_specialized("gpu", "h100", 25.0).priority(0))
            .goal(GoalSpec::quota_overage().priority(1))
            .goal(GoalSpec::affinity().priority(2))
            .goal(GoalSpec::consistent_hash("label.project").priority(3))
            .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(4));

        let racks = ["r0", "r1"];
        for t in 0..n_targets {
            let cpu_cap = (10 + rng.range(12)) as f64;
            let ram_cap = (12 + rng.range(16)) as f64;
            let env = if t % 2 == 0 { "prod" } else { "dev" };
            let gpu = if t == 0 { "h100" } else { "none" };
            b = b
                .target(format!("t{t}"))
                .capacity([("cpu", cpu_cap), ("ram", ram_cap)])
                .label("env", env)
                .label("gpu", gpu)
                .scope("rack", racks[t % racks.len()])
                .done();
        }

        // Add 1..=2 base units so we test base-unit collisions, Depend providers, and transient moves.
        let mut base_unit_names = Vec::new();
        let n_base = 1 + rng.range(2);
        for bu in 0..n_base {
            let name = format!("base-{bu}");
            base_unit_names.push(name.clone());
            let mut ub = b
                .unit(name)
                .demand([("cpu", 2.0), ("ram", 2.0)])
                .label("tier", "prod")
                .label("team", "gamma")
                .label("project", "core")
                .group("role", "db")
                .group("tenant", "tn0");
            if is_rebalance_base {
                // Start on an odd target (env=dev) so Rebalance moves it to an even target (env=prod),
                // leaving transient base load behind on the original target!
                let init_idx = if n_targets > 1 { 1 } else { 0 };
                if drained_t != Some(init_idx) {
                    ub = ub.assigned(format!("t{init_idx}"));
                }
            }
            b = ub.done();
        }

        let mut base_problem = b.build();

        // Solve base fleet cleanly so Session starts from a verified feasible state.
        let base_sol = LocalSearchEngine
            .solve(&base_problem, Budget::millis(100))
            .unwrap();
        let (mut session, mut active_assignments) = if base_sol.violations.is_empty()
            && base_sol.unassigned.is_empty()
        {
            if is_rebalance_base {
                let model = CompiledModel::compile(base_problem.clone()).unwrap();
                let s = Session::from_compiled(model, &base_sol.assignments);
                (s, base_sol.assignments.clone())
            } else {
                // Also test `Session::new` directly when base units have valid PlacePending assignments.
                for (u_name, t_name) in &base_sol.assignments {
                    base_problem.units.get_mut(u_name).unwrap().assigned = Some(t_name.clone());
                }
                let s = Session::new(base_problem.clone(), Budget::millis(50)).unwrap();
                (s, base_sol.assignments.clone())
            }
        } else {
            // If random constraints made the base units infeasible, start from empty base units.
            base_problem.units.clear();
            base_unit_names.clear();
            let s = Session::new(base_problem.clone(), Budget::millis(50)).unwrap();
            (s, BTreeMap::new())
        };

        let mut active_dynamic_specs: BTreeMap<String, UnitSpec> = BTreeMap::new();
        let mut dyn_pool: Vec<String> = Vec::new();
        let mut next_dyn_id = 0usize;

        let make_random_unit = |rng: &mut Rng, n_targets: usize| -> UnitSpec {
            let mut spec = UnitSpec::default();
            spec.demand
                .insert("cpu".to_string(), (1 + rng.range(5)) as f64);
            spec.demand
                .insert("ram".to_string(), (1 + rng.range(5)) as f64);
            if rng.range(3) == 0 {
                let t_name = format!("t{}", rng.range(n_targets));
                spec.target_demand.insert(
                    t_name,
                    BTreeMap::from([("cpu".to_string(), (1 + rng.range(6)) as f64)]),
                );
            }
            let teams = ["alpha", "beta", "gamma"];
            let projects = ["p0", "p1", "p2"];
            let svcs = ["s0", "s1", "s2"];
            let tenants = ["tn0", "tn1", "tn2"];
            spec.labels
                .insert("team".to_string(), LabelValue::from(teams[rng.range(teams.len())]));
            spec.labels.insert(
                "project".to_string(),
                LabelValue::from(projects[rng.range(projects.len())]),
            );
            if rng.range(3) == 0 {
                spec.labels
                    .insert("tier".to_string(), LabelValue::from("prod"));
            }
            spec.groups
                .insert("svc".to_string(), svcs[rng.range(svcs.len())].to_string());
            spec.groups.insert(
                "tenant".to_string(),
                tenants[rng.range(tenants.len())].to_string(),
            );
            if rng.range(3) == 0 {
                spec.groups
                    .insert("col".to_string(), if rng.range(2) == 0 { "c0" } else { "c1" }.to_string());
            }
            match rng.range(4) {
                0 => {
                    spec.groups.insert("role".to_string(), "db".to_string());
                }
                1 => {
                    spec.groups.insert("role".to_string(), "web".to_string());
                }
                _ => {}
            }
            if rng.range(5) == 0 {
                spec.require.push(LabelExpr::eq("gpu", "h100"));
            }
            if rng.range(3) == 0 {
                spec.prefer.push(PreferenceSpec {
                    target: Some(format!("t{}", rng.range(n_targets))),
                    scope: None,
                    scope_value: None,
                    score: 5.0,
                });
            }
            spec
        };

        let n_ops = 20 + rng.range(11); // 20..=30 operations per case
        for op in 0..n_ops {
            let roll = rng.range(10);
            if roll == 0 && !base_unit_names.is_empty() {
                // Attempt colliding with a base unit name -> must be rejected!
                let base_name = base_unit_names[rng.range(base_unit_names.len())].clone();
                let spec = make_random_unit(&mut rng, n_targets);
                assert_eq!(
                    session.place_unit(&base_name, &spec),
                    None,
                    "case {case} op {op}: Session accepted dynamic placement colliding with base unit '{base_name}'"
                );
                total_rejected_collisions += 1;
            } else if roll == 1 {
                // Invalid negative demand (on either a new name or an existing dynamic unit).
                let mut bad_spec = make_random_unit(&mut rng, n_targets);
                if rng.range(2) == 0 {
                    bad_spec.demand.insert("cpu".to_string(), -1.5);
                } else {
                    bad_spec.target_demand.insert(
                        "t0".to_string(),
                        BTreeMap::from([("ram".to_string(), -0.5)]),
                    );
                }
                let name = if !dyn_pool.is_empty() && rng.range(2) == 0 {
                    dyn_pool[rng.range(dyn_pool.len())].clone()
                } else {
                    format!("bad-dyn-{op}")
                };
                assert_eq!(
                    session.place_unit(&name, &bad_spec),
                    None,
                    "case {case} op {op}: Session accepted invalid negative demand for '{name}'"
                );
                total_rejected_invalid += 1;
            } else if roll <= 3 && !dyn_pool.is_empty() {
                // Remove an existing dynamic unit (or attempt removal blocked by Depend).
                let name = dyn_pool[rng.range(dyn_pool.len())].clone();
                let removed = session.remove_dynamic_unit(&name);
                if removed {
                    assert!(
                        active_dynamic_specs.remove(&name).is_some(),
                        "case {case} op {op}: Session removed '{name}' that was not active"
                    );
                    active_assignments.remove(&name);
                    dyn_pool.retain(|x| x != &name);
                    total_removed += 1;
                }
            } else if roll == 4 && !dyn_pool.is_empty() {
                // Re-place an existing dynamic unit name with a fresh spec!
                let name = dyn_pool[rng.range(dyn_pool.len())].clone();
                let new_spec = make_random_unit(&mut rng, n_targets);
                if let Some(new_target) = session.place_unit(name.clone(), &new_spec) {
                    active_dynamic_specs.insert(name.clone(), new_spec);
                    active_assignments.insert(name, new_target);
                    total_placed += 1;
                }
                // On None, Session must have rolled back to the previous placement intact!
            } else {
                // Place a brand-new dynamic unit.
                let name = format!("dyn-{next_dyn_id}");
                next_dyn_id += 1;
                let spec = make_random_unit(&mut rng, n_targets);
                if let Some(target) = session.place_unit(name.clone(), &spec) {
                    active_dynamic_specs.insert(name.clone(), spec);
                    active_assignments.insert(name.clone(), target);
                    dyn_pool.push(name);
                    total_placed += 1;
                }
            }

            // Invariant check after EVERY mutation!
            assert_eq!(
                session.active_unit_count(),
                active_assignments.len(),
                "case {case} op {op}: active_unit_count mismatch"
            );
            let mut snapshot = base_problem.clone();
            for (d_name, d_spec) in &active_dynamic_specs {
                snapshot.units.insert(d_name.clone(), d_spec.clone());
            }
            let viols = verify_independent(&snapshot, &active_assignments);
            assert!(
                viols.is_empty(),
                "case {case} op {op}: Session snapshot failed verify_independent: {viols:?}\nassignments={active_assignments:?}"
            );
        }
    }

    assert!(
        total_placed > 200,
        "expected >200 dynamic placements across 50 Session cases, got {total_placed}"
    );
    assert!(
        total_removed > 30,
        "expected >30 dynamic removals across 50 Session cases, got {total_removed}"
    );
    assert!(
        total_rejected_collisions > 10,
        "expected >10 base-unit collision checks, got {total_rejected_collisions}"
    );
    assert!(
        total_rejected_invalid > 10,
        "expected >10 negative-demand checks, got {total_rejected_invalid}"
    );
}

