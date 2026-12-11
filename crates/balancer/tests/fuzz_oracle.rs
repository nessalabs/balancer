use balancer::{
    verify_independent, BalanceFormula, Budget, ConstraintSpec, ExhaustiveEngine, GoalSpec,
    GreedyEngine, LabelExpr, LocalSearchEngine, Problem, Session, SolveError, SolveMode,
    SolveStatus, Solver, SolverPreset, TargetTier, UnitExpr, UnitSpec,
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
            if let Some((tier, delta)) = ls.objective.improvement_over(&exact.objective) {
                assert!(
                    delta <= 0.0,
                    "case {case}: LocalSearch beat ExhaustiveEngine on tier {tier} by {delta}!"
                );
            }

            // Spot-check TightPack on every 4th feasible case to keep test runtime fast.
            if case % 4 == 0 {
                let tp = SolverPreset::TightPack.solve(&problem, Budget::millis(300)).unwrap();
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
            }
        } else {
            infeasible_cases += 1;
        }
    }

    assert!(
        feasible_cases > 300,
        "expected >300 feasible fuzz cases, got {feasible_cases} (infeasible={infeasible_cases})"
    );
}
