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

#[test]
fn verifier_catches_unknown_targets_units_nan_and_scoped_transient() {
    use balancer::{verify_independent_full, SolveMode};

    let p = Problem::builder()
        .target("t0")
        .capacity([("cpu", 4.0)])
        .done()
        .unit("u0")
        .demand([("cpu", 2.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .build();
    let mut bad = BTreeMap::new();
    bad.insert("u0".to_string(), "NONEXISTENT_TARGET".to_string());
    bad.insert("GHOST_UNIT".to_string(), "t0".to_string());
    let viols = verify_independent(&p, &bad);
    assert!(
        viols.len() >= 2,
        "verify_independent must reject unknown targets and units, got: {viols:?}"
    );

    // NaN demand must not bypass capacity check.
    let p_nan = Problem::builder()
        .target("t0")
        .capacity([("cpu", 4.0)])
        .done()
        .unit("u0")
        .demand([("cpu", f64::NAN)])
        .done()
        .capacity_limit("cpu", 1.0)
        .build();
    let mut assign_nan = BTreeMap::new();
    assign_nan.insert("u0".to_string(), "t0".to_string());
    assert!(
        !verify_independent(&p_nan, &assign_nan).is_empty(),
        "verify_independent must reject NaN demand"
    );

    // Scoped transient capacity violation must be caught by both verifier and solvers.
    let p_tr = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("cpu", 10.0)])
        .scope("rack", "r0")
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .scope("rack", "r0")
        .done()
        .target("t2")
        .capacity([("cpu", 10.0)])
        .scope("rack", "r1")
        .done()
        .unit("u0")
        .demand([("cpu", 10.0)])
        .assigned("t0")
        .done()
        .unit("u1")
        .demand([("cpu", 10.0)])
        .assigned("t1")
        .done()
        .unit("u2")
        .demand([("cpu", 5.0)])
        .assigned("t2")
        .done()
        .constraint(ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: Some(1.0),
            max_absolute: None,
            scope: Some("rack".to_string()),
            transient: true,
        })
        .build();
    let mut swap_racks = BTreeMap::new();
    swap_racks.insert("u0".to_string(), "t2".to_string());
    swap_racks.insert("u1".to_string(), "t1".to_string());
    swap_racks.insert("u2".to_string(), "t0".to_string());
    let tr_viols = verify_independent_full(&p_tr, &swap_racks, &BTreeMap::new());
    assert!(
        !tr_viols.is_empty(),
        "scoped transient rack overload (25 > 20) must be flagged by verifier"
    );
}

#[test]
fn exhaustive_and_compiler_edge_cases_regression() {
    use std::time::Duration;

    // 1. Depend on scopeless target must never be accepted by ExhaustiveEngine.
    let p_dep = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::Depend {
            group: "svc".to_string(),
            scope: "zone".to_string(),
            dependencies: vec![
                ("A".to_string(), "B".to_string()),
                ("B".to_string(), "A".to_string()),
            ],
        })
        .target("t0") // missing scope "zone"
        .capacity([("cpu", 10.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .scope("zone", "z1")
        .done()
        .unit("u_a")
        .demand([("cpu", 2.0)])
        .group("svc", "A")
        .done()
        .unit("u_b")
        .demand([("cpu", 2.0)])
        .group("svc", "B")
        .done()
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();
    let ex_dep = ExhaustiveEngine.solve(&p_dep, Budget::millis(500)).unwrap();
    assert_eq!(ex_dep.status, SolveStatus::Optimal);
    assert!(ex_dep.violations.is_empty());
    assert_eq!(ex_dep.assignments["u_a"], "t1");
    assert_eq!(ex_dep.assignments["u_b"], "t1");

    // 2. Greedy on mutual Depend must NOT falsely claim Infeasible (should be Partial or Feasible).
    let gr_dep = GreedyEngine.solve(&p_dep, Budget::millis(500)).unwrap();
    assert_ne!(
        gr_dep.status,
        SolveStatus::Infeasible,
        "heuristic must not claim Infeasible on a feasible mutual-Depend problem"
    );

    // 3. Spread.min_scopes with scopeless target matches verifier (Exhaustive finds optimal).
    let p_ms = Problem::builder()
        .target("t0")
        .capacity([("cpu", 4.0)])
        .scope("zone", "z0")
        .done()
        .target("t1")
        .capacity([("cpu", 4.0)])
        .scope("zone", "z1")
        .done()
        .target("t2")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u0")
        .demand([("cpu", 4.0)])
        .group("g", "A")
        .done()
        .unit("u1")
        .demand([("cpu", 4.0)])
        .group("g", "A")
        .done()
        .unit("u2")
        .demand([("cpu", 4.0)])
        .group("g", "A")
        .done()
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::Spread {
            group: Some("g".to_string()),
            where_unit: vec![],
            max_per_target: None,
            scope: Some("zone".to_string()),
            on_target_label: None,
            max_per_scope: None,
            min_scopes: Some(2),
        })
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();
    let ex_ms = ExhaustiveEngine.solve(&p_ms, Budget::millis(500)).unwrap();
    assert_eq!(ex_ms.status, SolveStatus::Optimal);
    assert!(ex_ms.violations.is_empty());

    // 4. Scale-aware ExhaustiveEngine finds split optimum even on 100k-capacity targets.
    let p_small = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 100_000.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 100_000.0)])
        .done()
        .unit("u0")
        .demand([("cpu", 1.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 1.0)])
        .done()
        .build();
    let ex_small = ExhaustiveEngine.solve(&p_small, Budget::millis(500)).unwrap();
    assert_eq!(ex_small.status, SolveStatus::Optimal);
    assert_ne!(
        ex_small.assignments["u0"], ex_small.assignments["u1"],
        "ExhaustiveEngine must distinguish 2e-10 vs 4e-10 on large-capacity targets"
    );

    // 5. ExhaustiveEngine budget expiry returns Partial, NOT false Infeasible.
    let mut b_bud = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0));
    for t in 0..4 {
        b_bud = b_bud.target(format!("t{t}")).capacity([("cpu", 100.0)]).done();
    }
    for u in 0..8 {
        b_bud = b_bud.unit(format!("u{u}")).demand([("cpu", 1.0)]).done();
    }
    let bud = Budget {
        max_evaluations: Some(3),
        max_duration: Some(Duration::from_secs(5)),
        ..Budget::default()
    };
    let ex_bud = ExhaustiveEngine.solve(&b_bud.build(), bud).unwrap();
    assert_eq!(ex_bud.status, SolveStatus::Partial);

    // 6. ExhaustiveEngine proved infeasible WITH a pinned unit returns Infeasible, not Partial.
    let p_pin_inf = Problem::builder()
        .target("t0")
        .capacity([("cpu", 4.0)])
        .done()
        .unit("u_pinned")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("u_too_big")
        .demand([("cpu", 10.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .build();
    let ex_pin = ExhaustiveEngine.solve(&p_pin_inf, Budget::millis(500)).unwrap();
    assert_eq!(ex_pin.status, SolveStatus::Infeasible);

    // 7. pinned: true, assigned: None in Rebalance mode is still placed.
    let p_pin_none = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u_pin_none")
        .demand([("cpu", 2.0)])
        .pinned(true)
        .done()
        .build();
    let ex_pn = ExhaustiveEngine.solve(&p_pin_none, Budget::millis(500)).unwrap();
    assert_eq!(ex_pn.status, SolveStatus::Optimal);
    let ls_pn = LocalSearchEngine.solve(&p_pin_none, Budget::millis(500)).unwrap();
    assert_eq!(ls_pn.status, SolveStatus::Feasible);

    // 8. sig_to_group Display delimiter injection does not collide.
    let p_sig = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 10.0)])
        .label("a", "1")
        .label("b", "2")
        .done()
        .unit("a_legit")
        .demand([("cpu", 2.0)])
        .require(LabelExpr::eq("a", "1"))
        .require(LabelExpr::eq("b", "2"))
        .done()
        .unit("z_impossible")
        .demand([("cpu", 2.0)])
        .require(LabelExpr::eq("a", "1\" && b == \"2"))
        .done()
        .build();
    let s_sig = GreedyEngine.solve(&p_sig, Budget::millis(500)).unwrap();
    assert!(s_sig.assignments.contains_key("a_legit"));
    assert!(!s_sig.assignments.contains_key("z_impossible"));
    assert!(s_sig.violations.is_empty());
}

#[test]
fn greedy_and_split_allocator_regressions() {
    use balancer::{GoalKind, SplitSpec, TargetSpec};

    // 1. Greedy must not falsely report Optimal on 1 unit when budget skips Phase 3.
    let p_1u = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .max_churn(Some(1), None)
        .goal(GoalSpec::last_resort().priority(0))
        .target("t0")
        .capacity([("cpu", 10.0)])
        .last_resort()
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u0")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .done()
        .build();
    let b1 = Budget {
        max_evaluations: Some(1),
        ..Budget::default()
    };
    let s1 = GreedyEngine.solve(&p_1u, b1).unwrap();
    assert_ne!(
        s1.status,
        SolveStatus::Optimal,
        "Greedy must not claim Optimal when budget cut off evaluation: {s1:?}"
    );

    // 2. Normal Greedy respects non-separable Balance::Max on split vs atomic.
    let p_bmax = Problem::builder()
        .mode(SolveMode::PlacePending)
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Max).priority(0))
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u_fixed")
        .demand([("cpu", 8.0)])
        .assigned("t1")
        .pinned(true)
        .done()
        .unit("u_split")
        .demand([("cpu", 4.0)])
        .splittable(true)
        .done()
        .build();
    let s_bmax = GreedyEngine.solve(&p_bmax, Budget::millis(500)).unwrap();
    assert_eq!(s_bmax.status, SolveStatus::Feasible);
    assert!(
        s_bmax.objective.tiers[&0] <= 0.8 + 1e-6,
        "Greedy split worsened Balance::Max above atomic 0.8: {:?}",
        s_bmax.objective
    );

    // 3. Greedy Phase 3 must not commit a worsening split on shared soft QuotaOverage.
    let p_sq = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .max_churn(Some(1), None)
        .soft_quota_absolute(
            [UnitExpr::label_eq("team", "a")],
            [LabelExpr::eq("pool", "q")],
            "cpu",
            10.0,
        )
        .goal(GoalSpec::quota_overage().priority(0))
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::LastResort {
                secondary_penalty: 0.5,
                last_resort_penalty: 0.5,
            },
        })
        .target("t0")
        .capacity([("cpu", 20.0)])
        .label("pool", "q")
        .done()
        .target("t1")
        .capacity([("cpu", 20.0)])
        .label("pool", "q")
        .done()
        .target("t2")
        .capacity([("cpu", 20.0)])
        .label("pool", "other")
        .last_resort()
        .done()
        .unit("u_pin")
        .demand([("cpu", 4.0)])
        .label("team", "a")
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("u_split")
        .demand([("cpu", 10.0)])
        .label("team", "a")
        .assigned("t2")
        .splittable(true)
        .done()
        .build();
    let s_sq = GreedyEngine.solve(&p_sq, Budget::millis(500)).unwrap();
    assert_eq!(s_sq.status, SolveStatus::Feasible);
    assert!(
        s_sq.objective.tiers[&0] <= 0.5 + 1e-6,
        "Greedy Phase 3 committed worsening split overage: {:?}",
        s_sq.objective
    );

    // 4. Full target (mf == 0.0) must not poison find_best_split into LastResort targets.
    let p_full = Problem::builder()
        .mode(SolveMode::PlacePending)
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .target("t_full")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t_prim1")
        .capacity([("cpu", 6.0)])
        .done()
        .target("t_prim2")
        .capacity([("cpu", 6.0)])
        .done()
        .target("t_lr1")
        .capacity([("cpu", 9.0)])
        .last_resort()
        .done()
        .target("t_lr2")
        .capacity([("cpu", 9.0)])
        .last_resort()
        .done()
        .unit("u_fill")
        .demand([("cpu", 10.0)])
        .assigned("t_full")
        .pinned(true)
        .done()
        .unit("u_split")
        .demand([("cpu", 10.0)])
        .splittable(true)
        .done()
        .build();
    let s_full = GreedyEngine.solve(&p_full, Budget::millis(500)).unwrap();
    assert_eq!(s_full.status, SolveStatus::Feasible);
    assert_eq!(
        s_full.objective.tiers[&0], 0.0,
        "full target poisoned split onto LastResort: {:?}",
        s_full.split_assignments
    );

    // 5. SplitSpec.min_amount + target_demand must never emit illegal split.
    let mut u_td = UnitSpec::default();
    u_td.demand.insert("cpu".to_string(), 10.0);
    u_td.target_demand
        .insert("t0".to_string(), BTreeMap::from([("cpu".to_string(), 20.0)]));
    u_td.target_demand
        .insert("t1".to_string(), BTreeMap::from([("cpu".to_string(), 2.0)]));
    u_td.splittable = true;
    u_td.split = Some(SplitSpec {
        min_amount: Some(BTreeMap::from([("cpu".to_string(), 4.0)])),
        ..Default::default()
    });
    let p_td = Problem {
        version: 1,
        mode: SolveMode::PlacePending,
        targets: BTreeMap::from([
            (
                "t0".to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                    ..Default::default()
                },
            ),
            (
                "t1".to_string(),
                TargetSpec {
                    capacity: BTreeMap::from([("cpu".to_string(), 1.5)]),
                    ..Default::default()
                },
            ),
        ]),
        units: BTreeMap::from([("u0".to_string(), u_td)]),
        constraints: vec![ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: Some(1.0),
            max_absolute: None,
            scope: None,
            transient: false,
        }],
        goals: vec![GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0)],
        damping: None,
    };
    let s_td = GreedyEngine.solve(&p_td, Budget::millis(500)).unwrap();
    assert!(
        s_td.violations.is_empty(),
        "min_amount + target_demand emitted illegal split: {:?}",
        s_td.violations
    );

    // 6. quantum_denominator=2 must not over-round and violate large-demand capacity.
    let p_q = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 499_999.999_6)])
        .done()
        .target("t1")
        .capacity([("cpu", 499_999.999_6)])
        .done()
        .unit("u_big")
        .demand([("cpu", 1_000_000.0)])
        .splittable(true)
        .split_quantum_denominator(2)
        .done()
        .build();
    let s_q = GreedyEngine.solve(&p_q, Budget::millis(500)).unwrap();
    assert!(
        s_q.violations.is_empty(),
        "quantum rounding violated capacity: {:?}",
        s_q.violations
    );

    // 7. Spread.min_scopes non-prefix split subset must be found.
    let p_sp_ms = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::Spread {
            group: Some("svc".to_string()),
            where_unit: vec![],
            max_per_target: None,
            scope: Some("zone".to_string()),
            on_target_label: None,
            max_per_scope: None,
            min_scopes: Some(2),
        })
        .goal(GoalSpec::last_resort().priority(0))
        .target("t0")
        .capacity([("cpu", 8.0)])
        .scope("zone", "a")
        .done()
        .target("t1")
        .capacity([("cpu", 8.0)])
        .scope("zone", "a")
        .done()
        .target("t2")
        .capacity([("cpu", 8.0)])
        .scope("zone", "b")
        .last_resort()
        .done()
        .unit("u_split")
        .demand([("cpu", 10.0)])
        .group("svc", "s1")
        .splittable(true)
        .split_max_parts(2)
        .done()
        .build();
    let s_sp = GreedyEngine.solve(&p_sp_ms, Budget::millis(500)).unwrap();
    assert_eq!(s_sp.status, SolveStatus::Feasible);
    assert!(s_sp.violations.is_empty());
}

#[test]
fn local_search_and_pop_regressions() {
    use balancer::PopEngine;

    // 1. LocalSearch Phase A respects MaxChurn.outgoing_moves.
    let p_out = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .max_churn(None, Some(1))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t0")
        .capacity([("cpu", 6.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 20.0)])
        .done()
        .target("t2")
        .capacity([("cpu", 20.0)])
        .done()
        .target("t3")
        .capacity([("cpu", 20.0)])
        .done()
        .unit("u_a")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .done()
        .unit("u_b")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .done()
        .unit("u_c")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .done()
        .unit("u_big")
        .demand([("cpu", 5.0)])
        .assigned("t0")
        .done()
        .build();
    let ls_out = LocalSearchEngine.solve(&p_out, Budget::millis(500)).unwrap();
    assert_eq!(ls_out.status, SolveStatus::Feasible, "viols={:?}", ls_out.violations);
    assert!(ls_out.violations.is_empty());

    // 2. LocalSearch Phase A0 globally_plausible ignores unconstrained resources.
    let mut b_gp = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0));
    for t in 0..6 {
        b_gp = b_gp.target(format!("t{t}")).capacity([("cpu", 10.0)]).done();
    }
    let sizes = [
        6.0, 6.0, 6.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0,
    ];
    for (i, &sz) in sizes.iter().enumerate() {
        b_gp = b_gp
            .unit(format!("u{i:02}"))
            .demand([("cpu", sz), ("unconstrained_metric", 1.0)])
            .done();
    }
    let ls_gp = LocalSearchEngine.solve(&b_gp.build(), Budget::millis(500)).unwrap();
    assert_eq!(ls_gp.status, SolveStatus::Feasible);

    // 3. small_churn_cap <= 8 still allows 2-swaps.
    let p_2sw = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .max_churn(Some(2), None)
        .goal(GoalSpec::affinity().priority(0))
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u0")
        .demand([("cpu", 10.0)])
        .assigned("t0")
        .prefer_target("t1", 100.0)
        .done()
        .unit("u1")
        .demand([("cpu", 10.0)])
        .assigned("t1")
        .prefer_target("t0", 100.0)
        .done()
        .build();
    let ls_2sw = SolverPreset::TightPack.solve(&p_2sw, Budget::millis(500)).unwrap();
    assert_eq!(ls_2sw.status, SolveStatus::Feasible);
    assert!(ls_2sw.objective.tiers[&0] <= -199.0);

    // 4. PeakQuotaUtilization with 0 quotas must not skip Phase D lower-tier optimization.
    let p_pk = Problem::builder()
        .mode(SolveMode::PlacePending)
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::peak_quota_utilization().priority(0))
        .goal(GoalSpec::fixed_cost().priority(1))
        .goal(GoalSpec::affinity().priority(1))
        .target("f0")
        .capacity([("cpu", 10.0)])
        .fixed_cost(100.0)
        .done()
        .target("f1")
        .capacity([("cpu", 10.0)])
        .fixed_cost(100.0)
        .done()
        .target("f2")
        .capacity([("cpu", 20.0)])
        .fixed_cost(120.0)
        .done()
        .unit("u0")
        .demand([("cpu", 10.0)])
        .prefer_target("f0", 10.0)
        .done()
        .unit("u1")
        .demand([("cpu", 10.0)])
        .prefer_target("f1", 10.0)
        .done()
        .build();
    let ls_pk = LocalSearchEngine.solve(&p_pk, Budget::millis(500)).unwrap();
    assert_eq!(ls_pk.status, SolveStatus::Feasible);
    assert!(ls_pk.objective.tiers[&1] <= 120.0 + 1e-6);

    // 5. FixedCost trivial problem must converge promptly instead of burning full budget.
    let p_fc = Problem::builder()
        .mode(SolveMode::Rebalance)
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::fixed_cost().priority(0))
        .goal(GoalSpec::affinity().priority(0))
        .target("f0")
        .capacity([("cpu", 10.0)])
        .fixed_cost(10.0)
        .done()
        .target("f1")
        .capacity([("cpu", 10.0)])
        .fixed_cost(10.0)
        .done()
        .target("f2")
        .capacity([("cpu", 10.0)])
        .fixed_cost(100.0)
        .done()
        .target("f3")
        .capacity([("cpu", 10.0)])
        .fixed_cost(100.0)
        .done()
        .unit("u0")
        .demand([("cpu", 5.0)])
        .splittable(true)
        .prefer_target("f0", -1.0)
        .done()
        .unit("u1")
        .demand([("cpu", 5.0)])
        .prefer_target("f0", -1.0)
        .done()
        .unit("u2")
        .demand([("cpu", 5.0)])
        .prefer_target("f1", -1.0)
        .done()
        .unit("u3")
        .demand([("cpu", 5.0)])
        .prefer_target("f1", -1.0)
        .done()
        .build();
    let ls_fc = LocalSearchEngine.solve(&p_fc, Budget::millis(2000)).unwrap();
    assert_eq!(ls_fc.status, SolveStatus::Feasible);
    assert!(
        ls_fc.stats.elapsed_micros < 500_000,
        "trivial 4-unit FixedCost burned {} ms (possible stale_best infinite loop)",
        ls_fc.stats.elapsed_micros / 1000
    );

    // 6. PopEngine never violates global hard Quota with imbalanced pre-assigned load.
    let mut b_pq = Problem::builder()
        .mode(SolveMode::PlacePending)
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![UnitExpr::label_eq("svc", "api")],
            where_target: vec![],
            resource: "cpu".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: false,
        })
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0));
    for t in 0..16 {
        b_pq = b_pq.target(format!("t{t:02}")).capacity([("cpu", 100.0)]).done();
    }
    for i in 0..4 {
        b_pq = b_pq
            .unit(format!("pre_{i}"))
            .demand([("cpu", 15.0)])
            .label("svc", "api")
            .assigned(format!("t{:02}", i * 4))
            .done();
    }
    for i in 0..16 {
        b_pq = b_pq
            .unit(format!("new_{i:02}"))
            .demand([("cpu", 10.0)])
            .label("svc", "api")
            .done();
    }
    let sol_pq = PopEngine::with_shards(4)
        .solve(&b_pq.build(), Budget::millis(1000))
        .unwrap();
    assert!(
        sol_pq.violations.is_empty(),
        "PopEngine violated global hard Quota: {:?}",
        sol_pq.violations
    );

    // 7. PopEngine never drops rare GPU units across shards.
    let mut b_gpu = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .target("t_gpu")
        .capacity([("cpu", 100.0)])
        .label("gpu", true)
        .done();
    for t in 1..32 {
        b_gpu = b_gpu
            .target(format!("t_cpu_{t:02}"))
            .capacity([("cpu", 100.0)])
            .label("gpu", false)
            .done();
    }
    for u in 0..4 {
        b_gpu = b_gpu
            .unit(format!("gpu_u{u}"))
            .demand([("cpu", 10.0)])
            .require(LabelExpr::eq("gpu", true))
            .done();
    }
    for u in 0..28 {
        b_gpu = b_gpu
            .unit(format!("cpu_u{u:02}"))
            .demand([("cpu", 10.0)])
            .done();
    }
    let sol_gpu = PopEngine::with_shards(4)
        .solve(&b_gpu.build(), Budget::millis(1000))
        .unwrap();
    assert_eq!(sol_gpu.status, SolveStatus::Feasible);
    assert!(sol_gpu.unassigned.is_empty());
}

#[test]
fn wide_differential_fuzz_all_constraints_and_goals_400_cases() {
    use balancer::{DampingSpec, ResourceChurnLimit};

    let mut rng = Rng(0x2026_beef_cafe_9999);
    let mut exact_feas = 0usize;
    let mut ls_feas = 0usize;

    for case in 0..400 {
        let n_targets = 2 + rng.range(3); // 2..=4
        let n_units = 3 + rng.range(4); // 3..=6
        let mode = if rng.range(2) == 0 {
            SolveMode::Rebalance
        } else {
            SolveMode::PlacePending
        };
        let mut b = Problem::builder().mode(mode);
        let transient = rng.range(3) == 0;
        b = b.constraint(ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: Some(1.0),
            max_absolute: None,
            scope: None,
            transient,
        });
        if n_targets >= 3 && rng.range(5) == 0 {
            b = b.constraint(ConstraintSpec::Drain {
                targets: vec![format!("t{}", n_targets - 1)],
            });
        }
        if rng.range(4) == 0 {
            b = b.constraint(ConstraintSpec::Require {
                where_unit: vec![UnitExpr::label_eq("team", "t0")],
                require_target: vec![LabelExpr::eq("env", "a")],
            });
        }
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("team", "t0")],
                where_target: vec![],
                resource: "cpu".to_string(),
                max_absolute: Some((4 + rng.range(8)) as f64),
                max_share: None,
                soft: rng.range(2) == 0,
            });
        }
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::Depend {
                group: "svc".to_string(),
                scope: "zone".to_string(),
                dependencies: vec![("app".to_string(), "db".to_string())],
            });
        }
        if rng.range(4) == 0 {
            b = b.constraint(ConstraintSpec::Colocate {
                group: Some("coloc".to_string()),
                where_unit: vec![],
                scope: Some("zone".to_string()),
                on_target_label: None,
                within_scope: None,
                within_target_label: None,
            });
        }
        if rng.range(3) == 0 {
            b = b.constraint(ConstraintSpec::Spread {
                group: Some("svc".to_string()),
                where_unit: vec![],
                max_per_target: None,
                scope: Some("zone".to_string()),
                on_target_label: None,
                max_per_scope: None,
                min_scopes: Some(2),
            });
        }
        if rng.range(4) == 0 {
            b = b.constraint(ConstraintSpec::MaxDistinctGroups {
                group: "svc".to_string(),
                where_unit: vec![],
                scope: None,
                on_target_label: None,
                max_distinct: 1 + rng.range(2),
            });
        }
        if mode == SolveMode::Rebalance && rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(1 + rng.range(n_units)),
                max_moves_per_target: Some(1 + rng.range(2)),
                max_moved_resource: Some(ResourceChurnLimit {
                    resource: "cpu".to_string(),
                    max_absolute: (3 + rng.range(10)) as f64,
                }),
            });
        }
        if rng.range(3) == 0 {
            b = b.damping(DampingSpec::new().move_penalty(0.5).min_improvement(0.2));
        }
        match rng.range(7) {
            0 => b = b.goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0)),
            1 => b = b.goal(GoalSpec::balance("cpu", BalanceFormula::Max).priority(0)),
            2 => b = b.goal(GoalSpec::peak_quota_utilization().priority(0)),
            3 => {
                b = b
                    .goal(GoalSpec::fixed_cost().priority(0))
                    .goal(GoalSpec::affinity().priority(0))
            }
            4 => {
                b = b
                    .goal(GoalSpec::last_resort().priority(0))
                    .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            }
            5 => {
                b = b
                    .goal(GoalSpec::consistent_hash("label.team").priority(0))
                    .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            }
            _ => {
                b = b
                    .goal(GoalSpec::quota_overage().priority(0))
                    .goal(GoalSpec::pack().priority(1))
            }
        }

        for t in 0..n_targets {
            let cap = (5 + rng.range(8)) as f64;
            let mut tb = b
                .target(format!("t{t}"))
                .capacity([("cpu", cap)])
                .fixed_cost((1 + rng.range(10)) as f64)
                .label("env", if t % 2 == 0 { "a" } else { "b" });
            if rng.range(5) != 0 {
                tb = tb.scope("zone", if t % 2 == 0 { "z0" } else { "z1" });
            }
            if t + 1 == n_targets && rng.range(4) == 0 {
                tb = tb.tier(TargetTier::LastResort);
            }
            b = tb.done();
        }
        for u in 0..n_units {
            let dem = (1 + rng.range(4)) as f64;
            let svc = if u % 2 == 0 { "app" } else { "db" };
            let mut ub = b
                .unit(format!("u{u}"))
                .demand([("cpu", dem)])
                .label("team", if u % 2 == 0 { "t0" } else { "t1" })
                .group("svc", svc)
                .stickiness((rng.range(3)) as f64 * 0.5);
            if rng.range(2) == 0 {
                ub = ub.group("coloc", if u % 2 == 0 { "c0" } else { "c1" });
            }
            if rng.range(6) == 0 {
                ub = ub.require(LabelExpr::eq("env", if rng.range(2) == 0 { "a" } else { "b" }));
            }
            if rng.range(3) == 0 {
                ub = ub.prefer_target(format!("t{}", rng.range(n_targets)), (rng.range(10)) as f64);
            }
            if rng.range(2) == 0 {
                ub = ub.assigned(format!("t{}", rng.range(n_targets)));
            }
            b = ub.done();
        }
        let prob = b.build();
        let ex = ExhaustiveEngine.solve(&prob, Budget::millis(300)).unwrap();
        let ls = LocalSearchEngine.solve(&prob, Budget::millis(300)).unwrap();
        let gr = GreedyEngine.solve(&prob, Budget::millis(300)).unwrap();

        if ex.status == SolveStatus::Optimal {
            exact_feas += 1;
            assert!(ex.violations.is_empty(), "case {case}: ex viols={:?}", ex.violations);
            if ls.status == SolveStatus::Feasible {
                ls_feas += 1;
                assert!(ls.violations.is_empty());
                assert!(
                    verify_independent(&prob, &ls.assignments).is_empty(),
                    "case {case}: LS returned Feasible with independent violations"
                );
                // Without hysteresis inversion differences, LS must never beat Exhaustive.
                if prob.damping.is_none()
                    && let Some((tier, delta)) = ls.objective.improvement_over(&ex.objective)
                {
                    assert!(
                        delta <= 1e-6,
                        "case {case}: LocalSearch beat Exhaustive on tier {tier} by {delta}!"
                    );
                }
            }
        } else {
            // Exhaustive must NEVER miss a feasible solution that LocalSearch or Greedy found!
            assert_ne!(
                ls.status,
                SolveStatus::Feasible,
                "case {case}: Exhaustive returned {:?} (viols={:?}) while LS found Feasible!",
                ex.status,
                ex.violations
            );
            assert_ne!(
                gr.status,
                SolveStatus::Feasible,
                "case {case}: Exhaustive returned {:?} (viols={:?}) while Greedy found Feasible!",
                ex.status,
                ex.violations
            );
        }
    }
    assert!(exact_feas > 120, "expected >120 feasible wide-fuzz cases, got {exact_feas}");
    assert!(
        ls_feas * 100 >= exact_feas * 90,
        "LocalSearch must find Feasible on >=90% of exact-feasible wide-fuzz cases, got {ls_feas}/{exact_feas}"
    );
}

#[test]
fn session_option_a_strict_rejection_and_supported_goals() {
    use balancer::{DampingSpec, GoalKind};

    // 1. Batch-only constraints and unsupported goals MUST return Err(SolveError::Unsupported(_)).
    let unsupported_cases: Vec<(&str, Problem)> = vec![
        (
            "splittable",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .unit("u0")
                .demand([("cpu", 4.0)])
                .splittable(true)
                .done()
                .build(),
        ),
        (
            "min_scopes",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .constraint(ConstraintSpec::Spread {
                    group: Some("svc".to_string()),
                    where_unit: vec![],
                    max_per_target: None,
                    scope: Some("zone".to_string()),
                    on_target_label: None,
                    max_per_scope: None,
                    min_scopes: Some(2),
                })
                .target("t0")
                .capacity([("cpu", 10.0)])
                .scope("zone", "z0")
                .done()
                .build(),
        ),
        (
            "max_churn",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .max_churn(Some(2), None)
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
        (
            "balance_linear",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .goal(GoalSpec::balance("cpu", BalanceFormula::Linear).priority(0))
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
        (
            "balance_max",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .goal(GoalSpec::balance("cpu", BalanceFormula::Max).priority(0))
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
        (
            "peak_quota_utilization",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .goal(GoalSpec::peak_quota_utilization().priority(0))
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
        (
            "minimize_movement",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .goal(GoalSpec::minimize_movement().priority(0))
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
        (
            "moved_resource",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .goal(GoalSpec {
                    priority: 0,
                    weight: 1.0,
                    kind: GoalKind::MovedResource {
                        resource: "cpu".to_string(),
                    },
                })
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
        (
            "damping",
            Problem::builder()
                .capacity_limit("cpu", 1.0)
                .damping(DampingSpec::new().move_penalty(0.5))
                .target("t0")
                .capacity([("cpu", 10.0)])
                .done()
                .build(),
        ),
    ];

    for (label, prob) in unsupported_cases {
        let res = Session::new(prob, Budget::millis(200));
        assert!(
            matches!(res, Err(SolveError::Unsupported(_))),
            "Session::new must reject '{label}' with SolveError::Unsupported, got: {:?}",
            res.err()
        );
    }

    // 2. Supported scoped Capacity (default 1.0), target_demand, and Affinity work strictly.
    let p_ok = Problem::builder()
        .constraint(ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: None,
            max_absolute: None,
            scope: Some("rack".to_string()),
            transient: false,
        })
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::Affinity,
        })
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .target("t0")
        .capacity([("cpu", 5.0)])
        .scope("rack", "r0")
        .done()
        .target("t1")
        .capacity([("cpu", 5.0)])
        .scope("rack", "r0")
        .done()
        .target("t2")
        .capacity([("cpu", 10.0)])
        .scope("rack", "r1")
        .done()
        .build();
    let mut sess = Session::new(p_ok.clone(), Budget::millis(200)).unwrap();

    // Dynamic splittable unit must be rejected.
    let mut u_sp = UnitSpec::default();
    u_sp.demand.insert("cpu".to_string(), 2.0);
    u_sp.splittable = true;
    assert_eq!(sess.place_unit("dyn_split", &u_sp), None);

    // target_demand exceeding t0 capacity must NOT land on t0.
    let mut u_td = UnitSpec::default();
    u_td.demand.insert("cpu".to_string(), 1.0);
    u_td.target_demand
        .insert("t0".to_string(), BTreeMap::from([("cpu".to_string(), 100.0)]));
    u_td.prefer.push(balancer::PreferenceSpec {
        target: Some("t0".to_string()),
        scope: None,
        scope_value: None,
        score: 50.0,
    });
    let chosen = sess.place_unit("dyn_td", &u_td);
    assert_ne!(chosen.as_deref(), Some("t0"));
    assert!(chosen.is_some());

    // 3. Soft Quota + QuotaOverage is supported online: steers arrivals away from overage
    // while still allowing spillover onto soft-quota targets once non-overage capacity is full.
    let p_soft_q = Problem::builder()
        .capacity_limit("cpu", 1.0)
        .soft_quota_absolute(
            [UnitExpr::label_eq("team", "a")],
            [LabelExpr::eq("pool", "q")],
            "cpu",
            4.0,
        )
        .goal(GoalSpec::quota_overage().priority(0))
        .goal(GoalSpec::last_resort().priority(1))
        .target("t_q")
        .capacity([("cpu", 10.0)])
        .label("pool", "q")
        .done()
        .target("t_other")
        .capacity([("cpu", 4.0)])
        .label("pool", "other")
        .last_resort()
        .done()
        .build();
    let mut q_sess = Session::new(p_soft_q.clone(), Budget::millis(200))
        .expect("Session::new must accept soft Quota + QuotaOverage");
    let mut q_unit = UnitSpec::default();
    q_unit.demand.insert("cpu".to_string(), 4.0);
    q_unit.labels.insert("team".to_string(), "a".into());

    // Arrival 1 fits within soft quota (4 <= 4) on primary t_q (0 overage, 0 last_resort).
    let a1 = q_sess.place_unit("sq1", &q_unit);
    assert_eq!(a1.as_deref(), Some("t_q"));
    // Arrival 2 avoids soft-quota overage on t_q (priority 0) by choosing t_other (priority 1).
    let a2 = q_sess.place_unit("sq2", &q_unit);
    assert_eq!(a2.as_deref(), Some("t_other"));
    // Arrival 3 finds t_other full and spills over onto t_q because the quota is soft.
    let a3 = q_sess.place_unit("sq3", &q_unit);
    assert_eq!(a3.as_deref(), Some("t_q"));

    let mut verify_prob = p_soft_q;
    let mut verify_assign = BTreeMap::new();
    for (uid, tgt) in [("sq1", a1), ("sq2", a2), ("sq3", a3)] {
        verify_prob.units.insert(uid.to_string(), q_unit.clone());
        verify_assign.insert(uid.to_string(), tgt.unwrap());
    }
    let viols = verify_independent(&verify_prob, &verify_assign);
    assert!(viols.is_empty(), "soft-quota Session emitted violations: {viols:?}");
}

#[test]
fn splittable_property_fuzz_150_cases() {
    use balancer::{verify_independent_full, ResourceChurnLimit};

    let mut rng = Rng(0x5117_2026_beef);
    let mut gr_feasible = 0usize;
    let mut ls_feasible = 0usize;
    let mut split_count = 0usize;

    for case in 0..150 {
        let n_t = 3 + rng.range(4); // 3..=6
        let n_u = 3 + rng.range(4); // 3..=6
        let mode = if rng.range(3) == 0 {
            SolveMode::Rebalance
        } else {
            SolveMode::PlacePending
        };
        let mut b = Problem::builder().mode(mode).capacity_limit("cpu", 1.0);
        if rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("grp", "g0")],
                where_target: vec![LabelExpr::eq("peer", "p0")],
                resource: "cpu".to_string(),
                max_absolute: Some((8 + rng.range(10)) as f64),
                max_share: None,
                soft: rng.range(2) == 0,
            });
        }
        if rng.range(4) == 0 {
            b = b.constraint(ConstraintSpec::MaxDistinctGroups {
                group: "grp".to_string(),
                where_unit: vec![],
                scope: None,
                on_target_label: None,
                max_distinct: 1 + rng.range(2),
            });
        }
        if rng.range(4) == 0 {
            b = b.constraint(ConstraintSpec::Colocate {
                group: Some("grp".to_string()),
                where_unit: vec![],
                scope: None,
                on_target_label: Some("arch".to_string()),
                within_scope: None,
                within_target_label: Some("peer".to_string()),
            });
        }
        if mode == SolveMode::Rebalance && rng.range(2) == 0 {
            b = b.constraint(ConstraintSpec::MaxChurn {
                max_total_moves: Some(2 + rng.range(n_u)),
                max_moves_per_target: Some(2 + rng.range(2)),
                max_moved_resource: Some(ResourceChurnLimit {
                    resource: "cpu".to_string(),
                    max_absolute: (8 + rng.range(12)) as f64,
                }),
            });
        }
        match rng.range(3) {
            0 => b = b.goal(GoalSpec::peak_quota_utilization().priority(0)),
            1 => {
                b = b
                    .goal(GoalSpec::quota_overage().priority(0))
                    .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
            }
            _ => b = b.goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0)),
        }
        let mut total_cap = 0.0_f64;
        for t in 0..n_t {
            let cap = (6 + rng.range(5)) as f64; // 6..=10
            total_cap += cap;
            b = b
                .target(format!("t{t}"))
                .capacity([("cpu", cap)])
                .label("peer", if t % 2 == 0 { "p0" } else { "p1" })
                .label("arch", if t % 3 == 0 { "x86" } else { "arm" })
                .done();
        }
        let mut rem_budget = (total_cap * 0.78).floor().max(6.0);
        for u in 0..n_u {
            let is_split = u == 0 || rng.range(2) == 0;
            // Make unit 0 (splittable) often exceed single-target cap (6..=10) so multi-part
            // splits are actively exercised while total demand stays comfortably feasible.
            let raw_dem = if u == 0 && rem_budget >= 11.0 {
                (11 + rng.range(3)) as f64
            } else if is_split {
                (3 + rng.range(7)) as f64
            } else {
                (1 + rng.range(4)) as f64
            };
            let min_left = (n_u - 1 - u) as f64;
            let dem = raw_dem.min((rem_budget - min_left).max(1.0));
            rem_budget = (rem_budget - dem).max(1.0);

            let mut ub = b
                .unit(format!("u{u}"))
                .demand([("cpu", dem)])
                .label("grp", if u % 2 == 0 { "g0" } else { "g1" })
                .group("grp", if u % 2 == 0 { "g0" } else { "g1" });
            if is_split {
                ub = ub.splittable(true);
                if rng.range(2) == 0 {
                    ub = ub.split_quantum_denominator([4, 8, 10, 16][rng.range(4)]);
                }
                if rng.range(3) == 0 {
                    ub = ub.split_max_parts(2 + rng.range(2));
                }
                if rng.range(3) == 0 {
                    ub = ub.split_min_fraction(0.2);
                }
                if rng.range(4) == 0 {
                    ub = ub.split_same_label("peer");
                }
            }
            if mode == SolveMode::Rebalance && !is_split && rng.range(2) == 0 {
                ub = ub.assigned(format!("t{}", rng.range(n_t)));
            }
            b = ub.done();
        }
        let p = b.build();
        let gr = GreedyEngine.solve(&p, Budget::millis(200)).unwrap();
        let ls = LocalSearchEngine.solve(&p, Budget::millis(200)).unwrap();
        if gr.status == SolveStatus::Feasible {
            gr_feasible += 1;
            assert!(
                verify_independent_full(&p, &gr.assignments, &gr.split_assignments).is_empty(),
                "case {case}: Greedy returned Feasible with violations"
            );
            split_count += gr
                .split_assignments
                .values()
                .filter(|parts| parts.len() >= 2)
                .count();
        }
        if ls.status == SolveStatus::Feasible {
            ls_feasible += 1;
            assert!(
                verify_independent_full(&p, &ls.assignments, &ls.split_assignments).is_empty(),
                "case {case}: LS returned Feasible with violations"
            );
            split_count += ls
                .split_assignments
                .values()
                .filter(|parts| parts.len() >= 2)
                .count();
        }
    }
    assert!(
        ls_feasible >= 100,
        "expected >= 100/150 feasible splittable cases for LS, got {ls_feasible} (greedy={gr_feasible}, multi_part_splits={split_count})"
    );
    assert!(
        split_count > 0,
        "expected multi-part splits to actually occur across splittable fuzz cases, got 0"
    );
}


