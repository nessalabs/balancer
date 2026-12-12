use balancer::scenarios;
use balancer::{
    BalanceFormula, Budget, ConstraintSpec, ExhaustiveEngine, GreedyEngine, LabelExpr, Problem,
    SolveStatus, Solver,
};
use std::cmp::Ordering;

#[test]
fn last_resort_stays_idle_when_local_devices_have_capacity() {
    let problem = scenarios::last_resort_fleet(false);
    let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();

    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty());
    assert!(sol.unassigned.is_empty());
    // 5th device (`cloud-overflow`) must stay completely unused.
    assert!(
        sol.assignments.values().all(|t| t != "cloud-overflow"),
        "expected cloud-overflow to stay idle, got {:?}",
        sol.assignments
    );
}

#[test]
fn last_resort_absorbs_spillover_when_local_devices_saturate() {
    let problem = scenarios::last_resort_fleet(true);
    let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();

    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty());
    assert!(sol.unassigned.is_empty());

    // Local 4 devices can hold 8 tasks (4 x 2 tasks of 4 CPU each); remaining 2 must spill over.
    let overflow_count = sol
        .assignments
        .values()
        .filter(|t| t.as_str() == "cloud-overflow")
        .count();
    assert_eq!(overflow_count, 2, "assignments: {:?}", sol.assignments);
}

#[test]
fn os_specialization_protects_windows_and_macos_from_agnostic_tasks() {
    let problem = scenarios::os_specialization();

    for engine_name in ["greedy", "exhaustive"] {
        let sol = match engine_name {
            "greedy" => GreedyEngine.solve(&problem, Budget::default()).unwrap(),
            _ => ExhaustiveEngine.solve(&problem, Budget::default()).unwrap(),
        };
        assert!(
            matches!(sol.status, SolveStatus::Feasible | SolveStatus::Optimal),
            "{engine_name}: unexpected status {:?}",
            sol.status
        );
        assert!(sol.violations.is_empty());

        // Windows-only tasks must land on win-box.
        assert_eq!(sol.assignments["win-driver-test"], "win-box");
        assert_eq!(sol.assignments["win-ui-build"], "win-box");
        // macOS-only task must land on mac-studio.
        assert_eq!(sol.assignments["xcode-archive"], "mac-studio");
        // GPU task must land on linux-gpu (not mac-studio because macOS is reserved, not cloud-fallback).
        assert_eq!(sol.assignments["local-embed-eval"], "linux-gpu");
        // OS-agnostic tasks must land on linux-a, keeping win-box / mac-studio / linux-gpu / cloud free!
        for generic in ["chat-generic-1", "chat-generic-2", "chat-generic-3"] {
            assert_eq!(
                sol.assignments[generic], "linux-a",
                "{engine_name}: generic task {generic} should not consume specialized devices: {:?}",
                sol.assignments
            );
        }
    }
}

#[test]
fn battery_and_affinity_respects_battery_threshold_and_prefers_local_repo() {
    let problem = scenarios::battery_and_affinity();
    let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();

    // Only 1 pending unit -> Greedy evaluates all targets and proves optimality.
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert_eq!(sol.assignments["thread-103"], "mac-studio");

    // Verify explanation explicitly reports why macbook-air was rejected.
    let decision = &sol.explanation.decisions[0];
    let air = decision
        .candidates
        .iter()
        .find(|c| c.target == "macbook-air")
        .unwrap();
    assert!(!air.feasible);
    assert!(air.rejection_reasons.len() >= 2);
}

#[test]
fn device_drain_evacuates_sleeping_laptop_without_moving_healthy_threads() {
    let problem = scenarios::device_drain();
    let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();

    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty());
    assert!(sol.assignments.values().all(|t| t != "laptop-sleeping"));
    assert_eq!(sol.assignments["t-stay-1"], "workstation-a");
    assert_eq!(sol.assignments["t-evac-2"], "workstation-b");
    assert_eq!(sol.moves.len(), 2);
}

#[test]
fn spread_and_colocate_constraints_are_enforced_and_verified() {
    let problem = Problem::builder()
        .target("node-1")
        .capacity([("cpu", 16.0)])
        .done()
        .target("node-2")
        .capacity([("cpu", 16.0)])
        .done()
        .unit("replica-1")
        .demand([("cpu", 2.0)])
        .group("service", "db")
        .done()
        .unit("replica-2")
        .demand([("cpu", 2.0)])
        .group("service", "db")
        .done()
        .unit("worker-1")
        .demand([("cpu", 2.0)])
        .group("pipeline", "etl")
        .done()
        .unit("worker-2")
        .demand([("cpu", 2.0)])
        .group("pipeline", "etl")
        .done()
        .spread_per_target("service", 1)
        .constraint(ConstraintSpec::Colocate {
            group: Some("pipeline".to_string()),
            where_unit: Vec::new(),
            scope: None,
            on_target_label: None,
            within_scope: None,
            within_target_label: None,
        })
        .capacity_limit("cpu", 1.0)
        .goal(balancer::GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol = ExhaustiveEngine.solve(&problem, Budget::default()).unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert!(sol.violations.is_empty());
    assert_ne!(sol.assignments["replica-1"], sol.assignments["replica-2"]);
    assert_eq!(sol.assignments["worker-1"], sol.assignments["worker-2"]);
}

#[test]
fn task_property_rules_colocate_mac_issues_on_same_machine_type() {
    use balancer::{GoalSpec, LabelValue, UnitExpr};

    let problem = Problem::builder()
        .target("mac-studio-1")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .label("os", "macos")
        .label("machine_type", "mac-studio")
        .done()
        .target("mac-studio-2")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .label("os", "macos")
        .label("machine_type", "mac-studio")
        .done()
        .target("mac-mini-1")
        .capacity([("cpu", 8.0), ("ram_gb", 24.0)])
        .label("os", "macos")
        .label("machine_type", "mac-mini")
        .done()
        .target("linux-1")
        .capacity([("cpu", 32.0), ("ram_gb", 128.0)])
        .label("os", "linux")
        .label("machine_type", "linux-box")
        .done()
        // Issue X: macOS task needing 20 GB RAM
        .unit("task-issue-x")
        .demand([("cpu", 4.0), ("ram_gb", 20.0)])
        .label("os", "macos")
        .label("issue", "issue-x")
        .done()
        // Issue Y: macOS task needing 8 GB RAM (would normally fit on mac-mini-1,
        // but must share `machine_type` with issue-x!)
        .unit("task-issue-y")
        .demand([("cpu", 2.0), ("ram_gb", 8.0)])
        .label("os", "macos")
        .label("issue", "issue-y")
        .done()
        // Unrelated macOS task (issue-z): free to use mac-mini-1
        .unit("task-issue-z")
        .demand([("cpu", 2.0), ("ram_gb", 4.0)])
        .label("os", "macos")
        .label("issue", "issue-z")
        .done()
        // Rule 1: any unit labeled os == macos must land on an os == macos target
        .require_when(
            [UnitExpr::label_eq("os", "macos")],
            [LabelExpr::eq("os", "macos")],
        )
        // Rule 2: any macOS unit needing >= 16 GB RAM requires a mac-studio
        .require_when(
            [
                UnitExpr::label_eq("os", "macos"),
                UnitExpr::demand_gte("ram_gb", 16.0),
            ],
            [LabelExpr::eq("machine_type", "mac-studio")],
        )
        // Rule 3: macOS tasks for issue-x and issue-y must land on the same machine_type
        .colocate_where_on_label(
            [
                UnitExpr::label_eq("os", "macos"),
                UnitExpr::label_in(
                    "issue",
                    vec![LabelValue::from("issue-x"), LabelValue::from("issue-y")],
                ),
            ],
            "machine_type",
        )
        .capacity_limit("cpu", 1.0)
        .capacity_limit("ram_gb", 1.0)
        .goal(GoalSpec::balance("ram_gb", BalanceFormula::Squares).priority(0))
        .build();

    for engine_name in ["greedy", "exhaustive"] {
        let sol = match engine_name {
            "greedy" => GreedyEngine.solve(&problem, Budget::default()).unwrap(),
            _ => ExhaustiveEngine.solve(&problem, Budget::default()).unwrap(),
        };
        assert!(
            matches!(sol.status, SolveStatus::Feasible | SolveStatus::Optimal),
            "{engine_name}: {:?}",
            sol
        );
        assert!(sol.violations.is_empty());

        let tx = &problem.targets[&sol.assignments["task-issue-x"]].labels["machine_type"];
        let ty = &problem.targets[&sol.assignments["task-issue-y"]].labels["machine_type"];
        assert_eq!(tx, &LabelValue::from("mac-studio"));
        assert_eq!(
            tx, ty,
            "{engine_name}: issue-x and issue-y must share machine_type, got {:?}",
            sol.assignments
        );
    }

    // YAML roundtrip preserves all unit labels and rule-level constraints.
    let yaml = problem.to_yaml().unwrap();
    let parsed = Problem::from_yaml(&yaml).unwrap();
    assert_eq!(problem, parsed);
}

#[test]
fn consistent_hash_keeps_project_threads_on_same_home_machine_with_bounded_spillover() {
    use balancer::GoalSpec;

    // 3 machines of 8 CPU each; 3 threads of `nessa-agent` (4 CPU each).
    // Capacity limit = 1.0 (8 CPU per machine), so the first 2 threads land on the exact same
    // deterministic home machine, and the 3rd spills to the deterministic 2nd-choice machine!
    let problem = Problem::builder()
        .target("dev-a")
        .capacity([("cpu", 8.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 8.0)])
        .done()
        .target("dev-c")
        .capacity([("cpu", 8.0)])
        .done()
        .unit("t1")
        .demand([("cpu", 4.0)])
        .label("project", "nessa-agent")
        .done()
        .unit("t2")
        .demand([("cpu", 4.0)])
        .label("project", "nessa-agent")
        .done()
        .unit("t3")
        .demand([("cpu", 4.0)])
        .label("project", "nessa-agent")
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::consistent_hash("label.project").priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .build();

    let sol1 = GreedyEngine.solve(&problem, Budget::default()).unwrap();
    let sol2 = GreedyEngine.solve(&problem, Budget::default()).unwrap();
    assert_eq!(sol1.assignments, sol2.assignments);
    // t1 and t2 share the exact same home machine; t3 spills over deterministically.
    assert_eq!(sol1.assignments["t1"], sol1.assignments["t2"]);
    assert_ne!(sol1.assignments["t1"], sol1.assignments["t3"]);
}

#[test]
fn damping_hysteresis_stops_oscillation_on_small_jitter_but_rebalances_large_imbalance() {
    use balancer::{DampingSpec, GoalSpec, SolveMode};

    // Small imbalance: dev-a has 5 CPU (50%), dev-b has 4 CPU (40%).
    // Rebalancing improves squared util by only 0.01 < min_improvement (0.10) -> 0 moves!
    let small_jitter = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 10.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 5.0)])
        .assigned("dev-a")
        .done()
        .unit("u2")
        .demand([("cpu", 4.0)])
        .assigned("dev-b")
        .done()
        .unit("u3")
        .demand([("cpu", 1.0)])
        .assigned("dev-a")
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .damping(DampingSpec::new().min_improvement(0.10))
        .build();

    let sol_jitter = ExhaustiveEngine
        .solve(&small_jitter, Budget::default())
        .unwrap();
    assert!(sol_jitter.violations.is_empty());
    assert!(
        sol_jitter.moves.is_empty(),
        "expected hysteresis to suppress small jitter moves, got {:?}",
        sol_jitter.moves
    );
    assert!(sol_jitter.explanation.damping_note.is_some());

    // Large imbalance: dev-a has 9 CPU (90%), dev-b has 0 CPU (0%).
    // Squared util drops from 0.81 to 0.41 (improvement 0.40 >= 0.10) -> rebalances!
    let big_imbalance = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 10.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 5.0)])
        .assigned("dev-a")
        .done()
        .unit("u2")
        .demand([("cpu", 4.0)])
        .assigned("dev-a")
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .damping(DampingSpec::new().min_improvement(0.10))
        .build();

    let sol_big = ExhaustiveEngine
        .solve(&big_imbalance, Budget::default())
        .unwrap();
    assert_eq!(sol_big.status, SolveStatus::Optimal);
    assert_eq!(sol_big.moves.len(), 1);
    assert!(sol_big.explanation.damping_note.is_none());
}

#[test]
fn max_churn_caps_moves_per_rebalance_step() {
    use balancer::{GoalSpec, SolveMode};

    // 4 units all initially on dev-a (100% CPU), dev-b empty (0% CPU).
    // Without MaxChurn, 2 units would move to reach 50/50. With max_total_moves = 1, only 1 moves.
    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 16.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 16.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 4.0)])
        .assigned("dev-a")
        .done()
        .unit("u2")
        .demand([("cpu", 4.0)])
        .assigned("dev-a")
        .done()
        .unit("u3")
        .demand([("cpu", 4.0)])
        .assigned("dev-a")
        .done()
        .unit("u4")
        .demand([("cpu", 4.0)])
        .assigned("dev-a")
        .done()
        .capacity_limit("cpu", 1.0)
        .max_churn(Some(1), None)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol = ExhaustiveEngine.solve(&problem, Budget::default()).unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert!(sol.violations.is_empty());
    assert_eq!(sol.moves.len(), 1);
}

#[test]
fn cooldown_blocks_voluntary_rebalance_but_allows_drain_evacuation() {
    use balancer::{GoalSpec, SolveMode};

    // Voluntary rebalance: u1 is on cooldown on dev-a, so it stays put even though dev-b is empty.
    let voluntary = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 10.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 5.0)])
        .assigned("dev-a")
        .cooldown(true)
        .done()
        .unit("u2")
        .demand([("cpu", 5.0)])
        .assigned("dev-a")
        .cooldown(true)
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol_vol = GreedyEngine.solve(&voluntary, Budget::default()).unwrap();
    assert!(sol_vol.violations.is_empty());
    assert!(sol_vol.moves.is_empty());

    // Emergency drain: dev-a is draining, so cooldown units MUST evacuate to dev-b.
    let emergency = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 10.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 5.0)])
        .assigned("dev-a")
        .cooldown(true)
        .done()
        .drain(["dev-a"])
        .capacity_limit("cpu", 1.0)
        .build();

    let sol_drain = GreedyEngine.solve(&emergency, Budget::default()).unwrap();
    assert!(sol_drain.violations.is_empty());
    assert_eq!(sol_drain.assignments["u1"], "dev-b");
}

#[test]
fn yaml_roundtrip_and_unknown_field_rejection() {
    let problem = scenarios::os_specialization();
    let yaml = problem.to_yaml().unwrap();
    let parsed = Problem::from_yaml(&yaml).unwrap();
    assert_eq!(problem, parsed);

    // Unknown field must fail fast (never silently ignored).
    let bad_yaml = format!("{yaml}\nunknown_typo_key: 123\n");
    assert!(Problem::from_yaml(&bad_yaml).is_err());
}

#[test]
fn infeasible_problem_is_honestly_reported_never_marked_feasible() {
    let problem = Problem::builder()
        .target("linux-only")
        .capacity([("cpu", 4.0)])
        .label("os", "linux")
        .done()
        .unit("needs-windows")
        .demand([("cpu", 2.0)])
        .require(LabelExpr::eq("os", "windows"))
        .done()
        .capacity_limit("cpu", 1.0)
        .build();

    let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();
    assert_eq!(sol.status, SolveStatus::Infeasible);
    assert_eq!(sol.unassigned, vec!["needs-windows".to_string()]);
}

#[test]
fn exhaustive_oracle_matches_or_beats_greedy_across_random_fleets() {
    for seed in 1..=15 {
        let problem = scenarios::random_fleet(seed, 4, 6);
        let greedy = GreedyEngine.solve(&problem, Budget::default()).unwrap();
        let exact = ExhaustiveEngine.solve(&problem, Budget::default()).unwrap();

        if exact.status == SolveStatus::Optimal {
            assert!(exact.violations.is_empty());
            if greedy.status == SolveStatus::Feasible {
                assert!(greedy.violations.is_empty());
                assert_ne!(
                    exact.objective.cmp_lex(&greedy.objective),
                    Ordering::Greater,
                    "seed {seed}: exact {:?} was worse than greedy {:?}",
                    exact.objective,
                    greedy.objective
                );
            }
        }
    }
}

#[test]
fn place_pending_verifier_catches_illegal_move_of_healthy_unit() {
    use balancer::{verify_independent, SolveMode};
    use std::collections::BTreeMap;

    let problem = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("dev-a")
        .capacity([("cpu", 8.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 8.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 2.0)])
        .assigned("dev-a")
        .done()
        .build();

    let mut illegal = BTreeMap::new();
    illegal.insert("u1".to_string(), "dev-b".to_string());
    let viols = verify_independent(&problem, &illegal);
    assert!(
        viols.iter().any(|v| v.kind == "place_pending"),
        "expected place_pending violation, got {viols:?}"
    );
}

#[test]
fn mac_overload_respects_project_priority_and_quota_share() {
    use balancer::{GoalSpec, UnitExpr};

    // Mac pool has 24 CPU total across 2 Macs (12 CPU each).
    // Project Alpha (priority 100) wants 12 CPU on macos (3 tasks x 4 CPU).
    // Project Beta (priority 10) wants 12 CPU on macos (3 tasks x 4 CPU), capped at 40% share (9.6 CPU)
    // on macos, so Beta gets at most 2 tasks (8 CPU) on macos and its 3rd task defers cleanly!
    let problem = Problem::builder()
        .target("mac-1")
        .capacity([("cpu", 12.0)])
        .label("os", "macos")
        .done()
        .target("mac-2")
        .capacity([("cpu", 12.0)])
        .label("os", "macos")
        .done()
        .unit("alpha-1")
        .demand([("cpu", 4.0)])
        .label("project", "alpha")
        .priority(100)
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .unit("alpha-2")
        .demand([("cpu", 4.0)])
        .label("project", "alpha")
        .priority(100)
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .unit("alpha-3")
        .demand([("cpu", 4.0)])
        .label("project", "alpha")
        .priority(100)
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .unit("beta-1")
        .demand([("cpu", 4.0)])
        .label("project", "beta")
        .priority(10)
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .unit("beta-2")
        .demand([("cpu", 4.0)])
        .label("project", "beta")
        .priority(10)
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .unit("beta-3")
        .demand([("cpu", 4.0)])
        .label("project", "beta")
        .priority(10)
        .require(LabelExpr::eq("os", "macos"))
        .done()
        .capacity_limit("cpu", 1.0)
        .quota_share(
            [UnitExpr::label_eq("project", "beta")],
            [LabelExpr::eq("os", "macos")],
            "cpu",
            0.40,
        )
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol = GreedyEngine.solve(&problem, Budget::default()).unwrap();
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    // All 3 high-priority alpha tasks must be placed on macos.
    for a in ["alpha-1", "alpha-2", "alpha-3"] {
        assert!(sol.assignments.contains_key(a), "{a} should be placed");
    }
    // At most 2 beta tasks (8 CPU = 40% of 20 CPU) may land on macos; 3rd must be deferred.
    let beta_placed = ["beta-1", "beta-2", "beta-3"]
        .iter()
        .filter(|&&b| sol.assignments.contains_key(b))
        .count();
    assert_eq!(beta_placed, 2);
    assert_eq!(sol.status, SolveStatus::Partial);
}

#[test]
fn local_search_repairs_overloaded_start_and_picks_best_max_churn_move() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode};

    // Overloaded initial start: dev-a has 12 CPU on a 10 CPU machine; dev-b is empty.
    // LocalSearchEngine must repair Tier -1 violation automatically!
    let overloaded = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 10.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 6.0)])
        .assigned("dev-a")
        .done()
        .unit("u2")
        .demand([("cpu", 6.0)])
        .assigned("dev-a")
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol_rep = LocalSearchEngine
        .solve(&overloaded, Budget::default())
        .unwrap();
    assert_eq!(sol_rep.status, SolveStatus::Feasible);
    assert!(sol_rep.violations.is_empty());
    assert_ne!(sol_rep.assignments["u1"], sol_rep.assignments["u2"]);

    // Best-improvement under MaxChurn(1): dev-a has u_small (1 CPU) and u_big (5 CPU); dev-b empty.
    // Moving u_big achieves 5/5 (squared util 0.50) vs moving u_small 9/1 (squared util 0.82).
    let churn_best = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("dev-a")
        .capacity([("cpu", 10.0)])
        .done()
        .target("dev-b")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("a_small")
        .demand([("cpu", 1.0)])
        .assigned("dev-a")
        .done()
        .unit("z_big")
        .demand([("cpu", 5.0)])
        .assigned("dev-a")
        .done()
        .unit("m_mid")
        .demand([("cpu", 4.0)])
        .assigned("dev-a")
        .done()
        .capacity_limit("cpu", 1.0)
        .max_churn(Some(1), None)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol_churn = LocalSearchEngine
        .solve(&churn_best, Budget::default())
        .unwrap();
    assert_eq!(sol_churn.status, SolveStatus::Feasible);
    assert!(sol_churn.violations.is_empty());
    assert_eq!(sol_churn.moves.len(), 1);
    assert_eq!(
        sol_churn.assignments["z_big"], "dev-b",
        "expected MaxChurn(1) to move z_big (5 CPU), got {:?}",
        sol_churn.assignments
    );
}

#[test]
fn local_search_matches_or_beats_greedy_across_random_fleets() {
    use balancer::LocalSearchEngine;

    for seed in 1..=15 {
        let problem = scenarios::random_fleet(seed, 5, 12);
        let greedy = GreedyEngine.solve(&problem, Budget::default()).unwrap();
        let ls = LocalSearchEngine
            .solve(&problem, Budget::millis(200))
            .unwrap();

        if greedy.status == SolveStatus::Feasible {
            assert!(ls.violations.is_empty());
            assert_eq!(ls.status, SolveStatus::Feasible);
            assert_ne!(
                ls.objective.cmp_lex(&greedy.objective),
                Ordering::Greater,
                "seed {seed}: local_search {:?} was worse than greedy {:?}",
                ls.objective,
                greedy.objective
            );
        }
    }
}

#[test]
fn pop_engine_solves_sharded_fleet_with_zero_violations() {
    use balancer::PopEngine;

    let problem = scenarios::random_fleet(99, 64, 200);
    let sol = PopEngine::with_shards(4)
        .solve(&problem, Budget::millis(1000))
        .unwrap();
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert_eq!(sol.assignments.len(), 200);
}

#[test]
fn session_places_and_removes_live_units_incrementally() {
    use balancer::{Session, UnitSpec};

    let problem = scenarios::last_resort_fleet(false);
    let mut session = Session::new(problem, Budget::default()).unwrap();
    assert_eq!(session.active_unit_count(), 6);

    let mut new_thread = UnitSpec::default();
    new_thread.demand.insert("cpu".to_string(), 4.0);
    new_thread.demand.insert("ram_gb".to_string(), 8.0);
    new_thread.demand.insert("threads".to_string(), 1.0);

    let chosen = session.place_unit("live-thread-7", &new_thread);
    assert!(chosen.is_some());
    // Should still avoid cloud-overflow since pc-3 and pc-4 have room!
    assert_ne!(chosen.as_deref(), Some("cloud-overflow"));
    assert_eq!(session.active_unit_count(), 7);

    assert!(session.remove_dynamic_unit("live-thread-7"));
    assert_eq!(session.active_unit_count(), 6);
}

#[test]
fn greedy_explain_respects_target_demand_transient_and_zero_units() {
    use balancer::{ConstraintSpec, GoalKind, GoalSpec, PreferenceSpec, SolveMode, TargetSpec, UnitSpec};
    use std::collections::BTreeMap;

    // 1. 0-unit problem must not panic in GreedyEngine.
    let empty = Problem::builder()
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .build();
    let sol_empty = GreedyEngine.solve(&empty, Budget::default()).unwrap();
    assert_eq!(sol_empty.status, SolveStatus::Optimal);

    // 2. target_demand with explain=true (small problem) must enforce capacity accurately.
    let mut targets = BTreeMap::new();
    let mut cap_a = BTreeMap::new();
    cap_a.insert("cpu".to_string(), 5.0);
    targets.insert(
        "a".to_string(),
        TargetSpec {
            capacity: cap_a.clone(),
            ..TargetSpec::default()
        },
    );
    targets.insert(
        "b".to_string(),
        TargetSpec {
            capacity: cap_a,
            ..TargetSpec::default()
        },
    );

    let mut units = BTreeMap::new();
    for u in ["u1", "u2"] {
        let mut td = BTreeMap::new();
        td.insert("a".to_string(), BTreeMap::from([("cpu".to_string(), 4.0)]));
        td.insert("b".to_string(), BTreeMap::from([("cpu".to_string(), 2.0)]));
        units.insert(
            u.to_string(),
            UnitSpec {
                target_demand: td,
                prefer: vec![PreferenceSpec {
                    target: Some("a".to_string()),
                    scope: None,
                    scope_value: None,
                    score: 100.0,
                }],
                ..UnitSpec::default()
            },
        );
    }
    let problem = Problem {
        version: 1,
        mode: SolveMode::Rebalance,
        targets,
        units,
        constraints: vec![ConstraintSpec::Capacity {
            resource: "cpu".to_string(),
            max_utilization: None,
            max_absolute: None,
            scope: None,
            transient: false,
        }],
        goals: vec![GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::Affinity,
        }],
        damping: None,
    };
    let sol = GreedyEngine
        .solve(&problem, Budget::default().with_explanations(true))
        .unwrap();
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert_ne!(sol.assignments["u1"], sol.assignments["u2"]);
}

#[test]
fn soft_capacity_transient_min_scopes_and_depend_verified() {
    use balancer::{
        ConstraintSpec, GoalKind, GoalSpec, LocalSearchEngine, SolveMode, TargetSpec, UnitSpec,
    };
    use std::collections::BTreeMap;

    let mut targets = BTreeMap::new();
    for (name, loc, nbh, soft) in [
        ("m0", "l0", "n0", 5.0),
        ("m1", "l1", "n0", 10.0),
        ("m2", "l1", "n1", 10.0),
    ] {
        targets.insert(
            name.to_string(),
            TargetSpec {
                capacity: BTreeMap::from([("cpu".to_string(), 10.0)]),
                soft_capacity: BTreeMap::from([("cpu".to_string(), soft)]),
                scopes: BTreeMap::from([
                    ("loc".to_string(), loc.to_string()),
                    ("nbh".to_string(), nbh.to_string()),
                ]),
                ..TargetSpec::default()
            },
        );
    }

    let mut units = BTreeMap::new();
    // Provider s_prov in n0 on m0, dependent s_dep in n0 on m0 -> moving s_dep to m1 keeps n0
    // and relieves soft_capacity on m0 while preserving transient capacity and Depend!
    units.insert(
        "p_prov".to_string(),
        UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 4.0)]),
            groups: BTreeMap::from([("svc".to_string(), "prov".to_string())]),
            assigned: Some("m0".to_string()),
            ..UnitSpec::default()
        },
    );
    units.insert(
        "p_dep".to_string(),
        UnitSpec {
            demand: BTreeMap::from([("cpu".to_string(), 4.0)]),
            groups: BTreeMap::from([("svc".to_string(), "dep".to_string())]),
            assigned: Some("m0".to_string()),
            ..UnitSpec::default()
        },
    );

    let problem = Problem {
        version: 1,
        mode: SolveMode::Rebalance,
        targets,
        units,
        constraints: vec![
            ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: None,
                max_absolute: None,
                scope: None,
                transient: true,
            },
            ConstraintSpec::Depend {
                group: "svc".to_string(),
                scope: "nbh".to_string(),
                dependencies: vec![("dep".to_string(), "prov".to_string())],
            },
        ],
        goals: vec![GoalSpec {
            priority: 0,
            weight: 10.0,
            kind: GoalKind::SoftCapacity {
                resource: "cpu".to_string(),
            },
        }],
        damping: None,
    };

    let sol = LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.status, SolveStatus::Feasible);
    // Moving p_dep to m1 eliminates the 3.0 soft-capacity overload on m0 while staying in n0!
    assert_eq!(sol.assignments["p_dep"], "m1");
}

#[test]
fn session_duplicate_unit_name_does_not_leak_capacity() {
    use balancer::{Session, UnitSpec};

    let problem = Problem::builder()
        .target("only")
        .capacity([("cpu", 10.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .build();
    let mut session = Session::new(problem, Budget::default()).unwrap();

    let mut spec = UnitSpec::default();
    spec.demand.insert("cpu".to_string(), 6.0);

    // Placing the same unit name 5 times must replace rather than accumulate 30 CPU!
    for _ in 0..5 {
        assert_eq!(session.place_unit("dup", &spec).as_deref(), Some("only"));
    }
    assert_eq!(session.active_unit_count(), 1);
}

#[test]
fn solver_presets_all_produce_valid_solutions() {
    use balancer::SolverPreset;

    let problem = scenarios::random_fleet(7, 8, 24);
    for preset in [
        SolverPreset::BalancedStable,
        SolverPreset::FastPlace,
        SolverPreset::TightPack,
        SolverPreset::DrainSafely,
    ] {
        let sol = preset.solve(&problem, Budget::millis(200)).unwrap();
        assert!(
            sol.violations.is_empty(),
            "preset {:?} had violations: {:?}",
            preset,
            sol.violations
        );
    }
}

#[test]
fn quota_max_share_ignores_drained_targets_regardless_of_constraint_order() {
    use balancer::{LabelOp, LabelValue, LocalSearchEngine, UnitExpr};

    let mut problem = Problem::builder()
        .target("m1")
        .label("pool", "mac")
        .capacity([("cpu", 10.0)])
        .done()
        .target("m2")
        .label("pool", "mac")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .label("team", "a")
        .demand([("cpu", 6.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .build();

    // Put Quota BEFORE Drain: with m2 drained, live capacity is 10.0 so 50% share = 5.0 (u1 cannot fit).
    problem.constraints.push(ConstraintSpec::Quota {
        where_unit: vec![UnitExpr {
            field: "team".to_string(),
            op: LabelOp::Eq,
            value: Some(LabelValue::String("a".to_string())),
        }],
        where_target: vec![LabelExpr {
            label: "pool".to_string(),
            op: LabelOp::Eq,
            value: Some(LabelValue::String("mac".to_string())),
        }],
        resource: "cpu".to_string(),
        max_share: Some(0.5),
        max_absolute: None,
        soft: false,
    });
    problem.constraints.push(ConstraintSpec::Drain {
        targets: vec!["m2".to_string()],
    });

    let sol = LocalSearchEngine.solve(&problem, Budget::millis(100)).unwrap();
    assert_ne!(sol.status, SolveStatus::Feasible);
    assert!(sol.assignments.is_empty());
}

#[test]
fn exhaustive_engine_solves_depend_regardless_of_unit_order() {
    use balancer::{LabelValue, SolveMode, TargetSpec, UnitSpec};
    use std::collections::BTreeMap;

    let mut targets = BTreeMap::new();
    for (name, nbh) in [("m0", "n0"), ("m1", "n1")] {
        let mut scopes = BTreeMap::new();
        scopes.insert("nbh".to_string(), nbh.to_string());
        let mut capacity = BTreeMap::new();
        capacity.insert("cpu".to_string(), 10.0);
        targets.insert(
            name.to_string(),
            TargetSpec {
                scopes,
                capacity,
                ..TargetSpec::default()
            },
        );
    }

    // Name consumer "a_consumer" lexicographically BEFORE "z_provider" so DFS visits consumer first!
    let mut units = BTreeMap::new();
    for (name, svc) in [("a_consumer", "web"), ("z_provider", "db")] {
        let mut labels = BTreeMap::new();
        labels.insert("svc".to_string(), LabelValue::String(svc.to_string()));
        let mut demand = BTreeMap::new();
        demand.insert("cpu".to_string(), 4.0);
        units.insert(
            name.to_string(),
            UnitSpec {
                labels,
                demand,
                ..UnitSpec::default()
            },
        );
    }

    let problem = Problem {
        version: 1,
        mode: SolveMode::Rebalance,
        targets,
        units,
        constraints: vec![
            ConstraintSpec::Capacity {
                resource: "cpu".to_string(),
                max_utilization: Some(1.0),
                max_absolute: None,
                scope: None,
                transient: false,
            },
            ConstraintSpec::Depend {
                group: "svc".to_string(),
                scope: "nbh".to_string(),
                dependencies: vec![("web".to_string(), "db".to_string())],
            },
        ],
        goals: vec![],
        damping: None,
    };

    let sol = ExhaustiveEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert!(sol.violations.is_empty());
    assert_eq!(sol.assignments["a_consumer"], sol.assignments["z_provider"]);
}

#[test]
fn session_respects_reserve_specialized_exemption_and_rejects_negative_demand() {
    use balancer::{GoalKind, GoalSpec, LabelOp, LabelValue, Session, UnitSpec};

    let problem = Problem::builder()
        .target("gpu-box")
        .label("gpu", "h100")
        .capacity([("cpu", 16.0)])
        .done()
        .target("cpu-box")
        .label("gpu", "none")
        .capacity([("cpu", 16.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec {
            priority: 0,
            weight: 10.0,
            kind: GoalKind::ReserveSpecialized {
                label: "gpu".to_string(),
                value: LabelValue::String("h100".to_string()),
                penalty: 10.0,
            },
        })
        .goal(GoalSpec {
            priority: 1,
            weight: 1.0,
            kind: GoalKind::Balance {
                resource: "cpu".to_string(),
                formula: BalanceFormula::Squares,
            },
        })
        .build();

    let mut session = Session::new(problem, Budget::default()).unwrap();

    // Generic unit must avoid gpu-box and land on cpu-box.
    let mut generic = UnitSpec::default();
    generic.demand.insert("cpu".to_string(), 4.0);
    assert_eq!(
        session.place_unit("generic-1", &generic).as_deref(),
        Some("cpu-box")
    );

    // Specialized unit requiring gpu=h100 is exempt and lands on gpu-box.
    let mut gpu_job = UnitSpec::default();
    gpu_job.demand.insert("cpu".to_string(), 4.0);
    gpu_job.require.push(LabelExpr {
        label: "gpu".to_string(),
        op: LabelOp::Eq,
        value: Some(LabelValue::String("h100".to_string())),
    });
    assert_eq!(
        session.place_unit("gpu-1", &gpu_job).as_deref(),
        Some("gpu-box")
    );

    // Negative and NaN demands must be rejected cleanly.
    let mut neg = UnitSpec::default();
    neg.demand.insert("cpu".to_string(), -5.0);
    assert_eq!(session.place_unit("neg-1", &neg), None);

    let mut nan = UnitSpec::default();
    nan.demand.insert("cpu".to_string(), f64::NAN);
    assert_eq!(session.place_unit("nan-1", &nan), None);
}

#[test]
fn balance_concentrate_packs_into_fewest_targets_with_exact_separable_score() {
    use balancer::{GoalKind, GoalSpec, LocalSearchEngine};

    // 4 bins of capacity 10, 6 items: [6, 5, 5, 4, 5, 5] -> exact optimum is 3 full bins (6+4, 5+5, 5+5).
    let problem = Problem::builder()
        .target("b0")
        .capacity([("size", 10.0)])
        .done()
        .target("b1")
        .capacity([("size", 10.0)])
        .done()
        .target("b2")
        .capacity([("size", 10.0)])
        .done()
        .target("b3")
        .capacity([("size", 10.0)])
        .done()
        .unit("i0")
        .demand([("size", 6.0)])
        .done()
        .unit("i1")
        .demand([("size", 5.0)])
        .done()
        .unit("i2")
        .demand([("size", 5.0)])
        .done()
        .unit("i3")
        .demand([("size", 4.0)])
        .done()
        .unit("i4")
        .demand([("size", 5.0)])
        .done()
        .unit("i5")
        .demand([("size", 5.0)])
        .done()
        .capacity_limit("size", 1.0)
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::Pack,
        })
        .goal(GoalSpec {
            priority: 1,
            weight: 1.0,
            kind: GoalKind::Balance {
                resource: "size".to_string(),
                formula: BalanceFormula::Concentrate,
            },
        })
        .build();

    let sol = LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty());
    let active_bins: std::collections::BTreeSet<&String> = sol.assignments.values().collect();
    assert_eq!(active_bins.len(), 3, "expected 3 full bins, got {:?}", sol.assignments);
}

#[test]
fn resource_ratio_eliminates_stranded_headroom_and_matches_exact_score() {
    use balancer::{GoalKind, GoalSpec};

    // Two identical hosts: 10 CPU, 20 RAM. Target ratio: avail(RAM) >= 2 * avail(CPU).
    // Unit u1 uses (4 CPU, 0 RAM), u2 uses (0 CPU, 8 RAM).
    // Putting u1 and u2 on the SAME host leaves (6 CPU, 12 RAM) -> 2*6 - 12 = 0 stranded!
    // Putting them on DIFFERENT hosts leaves (6 CPU, 20 RAM) + (10 CPU, 12 RAM) -> 0 + (20-12) = 8 stranded!
    let problem = Problem::builder()
        .target("h0")
        .capacity([("cpu", 10.0), ("ram", 20.0)])
        .done()
        .target("h1")
        .capacity([("cpu", 10.0), ("ram", 20.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 4.0), ("ram", 0.0)])
        .done()
        .unit("u2")
        .demand([("cpu", 0.0), ("ram", 8.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .capacity_limit("ram", 1.0)
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::ResourceRatio {
                resource_a: "cpu".to_string(),
                resource_b: "ram".to_string(),
                target_ratio: 2.0,
            },
        })
        .build();

    let sol = ExhaustiveEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert!(sol.violations.is_empty());
    assert_eq!(sol.assignments["u1"], sol.assignments["u2"]);
    assert!(
        sol.objective.tiers[&0].abs() < 1e-9,
        "expected 0 stranded ratio penalty, got {:?}",
        sol.objective.tiers
    );
}

#[test]
fn fixed_cost_facility_location_closes_redundant_warehouse() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode};
    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("hub-a")
        .capacity([("demand", 40.0)])
        .fixed_cost(100.0)
        .done()
        .target("hub-b")
        .capacity([("demand", 40.0)])
        .fixed_cost(20.0)
        .done()
        .unit("o1")
        .demand([("demand", 10.0)])
        .prefer_target("hub-a", -5.0)
        .prefer_target("hub-b", -10.0)
        .done()
        .unit("o2")
        .demand([("demand", 10.0)])
        .prefer_target("hub-a", -5.0)
        .prefer_target("hub-b", -10.0)
        .done()
        .unit("o3")
        .demand([("demand", 10.0)])
        .prefer_target("hub-a", -5.0)
        .prefer_target("hub-b", -10.0)
        .done()
        .capacity_limit("demand", 1.0)
        .goal(GoalSpec::fixed_cost().priority(0))
        .goal(GoalSpec::affinity().priority(0))
        .build();

    let exact = ExhaustiveEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert_eq!(exact.status, SolveStatus::Optimal);
    assert!((exact.objective.tiers[&0] - 50.0).abs() < 1e-6);

    let ls = LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert!(ls.violations.is_empty());
    assert!((ls.objective.tiers[&0] - 50.0).abs() < 1e-6);
    assert_eq!(ls.assignments["o1"], "hub-b");
    assert_eq!(ls.assignments["o2"], "hub-b");
    assert_eq!(ls.assignments["o3"], "hub-b");
}

#[test]
fn soft_quota_prefers_staying_under_limit_but_allows_overage_when_needed() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode, UnitExpr};
    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("a1")
        .label("pool", "a")
        .capacity([("gbps", 20.0)])
        .done()
        .target("b1")
        .label("pool", "b")
        .capacity([("gbps", 10.0)])
        .done()
        .unit("u1")
        .label("team", "alpha")
        .demand([("gbps", 8.0)])
        .done()
        .unit("u2")
        .label("team", "alpha")
        .demand([("gbps", 8.0)])
        .done()
        .unit("u3")
        .label("team", "alpha")
        .demand([("gbps", 8.0)])
        .done()
        .capacity_limit("gbps", 1.0)
        .soft_quota_absolute(
            [UnitExpr::label_eq("team", "alpha")],
            [LabelExpr::eq("pool", "a")],
            "gbps",
            10.0,
        )
        .goal(GoalSpec::quota_overage().priority(0))
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    let yaml = problem.to_yaml().unwrap();
    let parsed = Problem::from_yaml(&yaml).unwrap();
    assert_eq!(parsed, problem);

    for sol in [
        GreedyEngine.solve(&problem, Budget::millis(200)).unwrap(),
        LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap(),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty());
        assert!(sol.unassigned.is_empty());
        assert!((sol.objective.tiers[&0] - 6.0).abs() < 1e-6);
    }
}

#[test]
fn splittable_unit_splits_with_max_parts_min_part_and_same_label() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode};
    let problem = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("a1")
        .label("peer", "alpha")
        .capacity([("gbps", 50.0)])
        .done()
        .target("a2")
        .label("peer", "alpha")
        .capacity([("gbps", 50.0)])
        .done()
        .target("a3")
        .label("peer", "alpha")
        .capacity([("gbps", 50.0)])
        .done()
        .target("b1")
        .label("peer", "beta")
        .capacity([("gbps", 50.0)])
        .done()
        .target("b2")
        .label("peer", "beta")
        .capacity([("gbps", 50.0)])
        .done()
        .unit("big")
        .demand([("gbps", 120.0)])
        .split_max_parts(3)
        .split_min_fraction(0.20)
        .split_min_amount("gbps", 25.0)
        .split_same_label("peer")
        .done()
        .unit("small")
        .demand([("gbps", 15.0)])
        .done()
        .capacity_limit("gbps", 1.0)
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
        .build();

    let yaml = problem.to_yaml().unwrap();
    assert_eq!(Problem::from_yaml(&yaml).unwrap(), problem);

    for sol in [
        GreedyEngine.solve(&problem, Budget::millis(200)).unwrap(),
        LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap(),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert!(sol.unassigned.is_empty());

        let parts = sol.unit_parts("big");
        assert!(parts.len() >= 2 && parts.len() <= 3, "parts={parts:?}");
        let sum_f: f64 = parts.iter().map(|p| p.fraction).sum();
        assert!((sum_f - 1.0).abs() < 1e-6);
        for p in &parts {
            assert!(
                p.target.starts_with('a'),
                "expected peer=alpha target, got {}",
                p.target
            );
            assert!(p.fraction >= 0.20 - 1e-6);
            assert!(p.fraction * 120.0 >= 25.0 - 1e-6);
            assert!(p.fraction * 120.0 <= 50.0 + 1e-6);
        }
        assert!(sol.assignments.contains_key("small"));
    }

    let mut bad_splits = std::collections::BTreeMap::new();
    bad_splits.insert(
        "big".to_string(),
        vec![
            balancer::SplitPart {
                target: "a1".to_string(),
                fraction: 0.4,
            },
            balancer::SplitPart {
                target: "a2".to_string(),
                fraction: 0.3,
            },
            balancer::SplitPart {
                target: "b1".to_string(),
                fraction: 0.3,
            },
        ],
    );
    let viols = balancer::verify_independent_full(
        &problem,
        &std::collections::BTreeMap::new(),
        &bad_splits,
    );
    assert!(viols
        .iter()
        .any(|v| v.kind == "split" && v.detail.contains("same_label")));
}

#[test]
fn weighted_churn_budget_caps_moved_resource_and_goal_minimizes_it() {
    use balancer::{verify_independent, GoalSpec, LocalSearchEngine, SolveMode};
    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t1")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t2")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("big")
        .demand([("gbps", 80.0)])
        .assigned("t1")
        .done()
        .unit("s1")
        .demand([("gbps", 10.0)])
        .assigned("t1")
        .done()
        .unit("s2")
        .demand([("gbps", 10.0)])
        .assigned("t1")
        .done()
        .capacity_limit("gbps", 1.0)
        .max_churn_resource("gbps", 25.0)
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
        .goal(GoalSpec::moved_resource("gbps").priority(1))
        .build();

    let sol = LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty());
    assert_eq!(sol.assignments["big"], "t1");
    assert_eq!(sol.assignments["s1"], "t2");
    assert_eq!(sol.assignments["s2"], "t2");
    assert!((sol.objective.tiers[&1] - 20.0).abs() < 1e-6);

    let mut bad = std::collections::BTreeMap::new();
    bad.insert("big".to_string(), "t2".to_string());
    bad.insert("s1".to_string(), "t1".to_string());
    bad.insert("s2".to_string(), "t1".to_string());
    let viols = verify_independent(&problem, &bad);
    assert!(viols
        .iter()
        .any(|v| v.kind == "max_churn" && v.detail.contains("gbps")));
}

#[test]
fn local_search_infeasible_rebalance_splits_and_does_not_flood_last_resort() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode};

    // 8 primary + 2 last_resort targets (100 G each, hard cap 0.82 = 82 G).
    // One 90 G splittable unit pre-assigned to p0 (infeasible by 8 G) + 40 x 5 G units on primaries.
    let mut b = Problem::builder().mode(SolveMode::Rebalance);
    for i in 0..8 {
        b = b.target(format!("p{i}")).capacity([("gbps", 100.0)]).done();
    }
    for i in 0..2 {
        b = b
            .target(format!("lr{i}"))
            .capacity([("gbps", 100.0)])
            .last_resort()
            .done();
    }
    b = b
        .unit("big")
        .demand([("gbps", 90.0)])
        .assigned("p0")
        .splittable(true)
        .done();
    for i in 0..40 {
        b = b
            .unit(format!("u{i}"))
            .demand([("gbps", 5.0)])
            .assigned(format!("p{}", i % 8))
            .done();
    }
    let problem = b
        .capacity_limit("gbps", 0.82)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    let sol = LocalSearchEngine.solve(&problem, Budget::millis(300)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert!(sol.unassigned.is_empty());
    assert!(sol.split_assignments.contains_key("big"));
    let lr_count = sol
        .assignments
        .values()
        .filter(|t| t.starts_with("lr"))
        .count()
        + sol
            .split_assignments
            .values()
            .flatten()
            .filter(|p| p.target.starts_with("lr"))
            .count();
    assert_eq!(lr_count, 0, "must not spill onto last_resort targets");
}

#[test]
fn local_search_infeasible_atomic_rebalance_does_not_flood_last_resort() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode};

    // Same setup, but `big` (90 G) is NOT splittable — cannot fit on any 82 G target.
    let mut b = Problem::builder().mode(SolveMode::Rebalance);
    for i in 0..8 {
        b = b.target(format!("p{i}")).capacity([("gbps", 100.0)]).done();
    }
    for i in 0..2 {
        b = b
            .target(format!("lr{i}"))
            .capacity([("gbps", 100.0)])
            .last_resort()
            .done();
    }
    b = b
        .unit("big")
        .demand([("gbps", 90.0)])
        .assigned("p0")
        .done();
    for i in 0..40 {
        b = b
            .unit(format!("u{i}"))
            .demand([("gbps", 5.0)])
            .assigned(format!("p{}", i % 8))
            .done();
    }
    let problem = b
        .capacity_limit("gbps", 0.82)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    let sol = LocalSearchEngine.solve(&problem, Budget::millis(300)).unwrap();
    assert_eq!(sol.status, SolveStatus::Partial);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.unassigned, vec!["big".to_string()]);
    let lr_count = sol
        .assignments
        .values()
        .filter(|t| t.starts_with("lr"))
        .count();
    assert_eq!(lr_count, 0, "must not flood last_resort targets on infeasible start");
}

#[test]
fn splittable_unit_splits_to_eliminate_soft_capacity_overage() {
    use balancer::{GoalKind, GoalSpec, LocalSearchEngine, SolveMode};

    // Two 100 G targets with soft_capacity = 82 G, hard cap = 100 G.
    // A 90 G splittable unit fits atomically on t0 (with 8 G soft overage),
    // but splitting to t0+t1 eliminates the 8 G soft overage completely (tier 0 = 0.0).
    let mut problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("big")
        .demand([("gbps", 90.0)])
        .assigned("t0")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::SoftCapacity {
                resource: "gbps".to_string(),
            },
        })
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();
    for t in problem.targets.values_mut() {
        t.soft_capacity.insert("gbps".to_string(), 82.0);
    }

    for sol in [
        GreedyEngine.solve(&problem, Budget::millis(200)).unwrap(),
        LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap(),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty());
        assert!(sol.split_assignments.contains_key("big"));
        assert!(
            sol.objective.tiers[&0].abs() < 1e-6,
            "expected 0 soft_capacity overage after split, got {}",
            sol.objective.tiers[&0]
        );
    }
}

#[test]
fn transitive_sort_comparator_does_not_abort_on_near_equal_scores() {
    use balancer::{GoalSpec, SolveMode};

    // 50 targets with capacities stepping by tiny amounts so candidate tier scores form a
    // chain separated by ~0.4e-9 (< EPSILON between adjacent pairs, > EPSILON end-to-end).
    // With a non-transitive epsilon comparator inside `sort_by`, Rust's drift-sort panics.
    let mut b = Problem::builder().mode(SolveMode::PlacePending);
    for i in 0..50 {
        let cap = 100.0 + (i as f64) * 1e-8;
        b = b
            .target(format!("t{i:02}"))
            .capacity([("gbps", cap)])
            .done();
    }
    let problem = b
        .unit("big")
        .demand([("gbps", 150.0)])
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
        .build();

    let sol = GreedyEngine
        .solve(&problem, Budget::millis(200).with_explanations(true))
        .expect("explain + split sort must not panic on near-equal scores");
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty());
    assert!(sol.split_assignments.contains_key("big"));
}

#[test]
fn churn_aware_split_floor_finds_feasible_split_within_moved_resource_budget() {
    use balancer::{ConstraintSpec, GoalSpec, LocalSearchEngine, ResourceChurnLimit, SolveMode};

    // 90 G splittable unit pre-assigned to t0 (100 G, hard cap 82 G -> must move >= 8 G).
    // max_moved_resource = 15 G: naive 50/50 water-filling moves 45 G (> 15 G) and fails,
    // whereas churn-aware floors keep >= 75 G (<= 82 G) on t0 and move <= 15 G to t1.
    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("big")
        .demand([("gbps", 90.0)])
        .assigned("t0")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 0.82)
        .constraint(ConstraintSpec::MaxChurn {
            max_total_moves: None,
            max_moves_per_target: None,
            max_moved_resource: Some(ResourceChurnLimit {
                resource: "gbps".to_string(),
                max_absolute: 15.0,
            }),
        })
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
        .build();

    for sol in [
        GreedyEngine.solve(&problem, Budget::millis(200)).unwrap(),
        LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap(),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let parts = sol
            .split_assignments
            .get("big")
            .expect("expected feasible churn-respecting split");
        assert_eq!(parts.len(), 2);
        let moved_gbps: f64 = parts
            .iter()
            .filter(|p| p.target != "t0")
            .map(|p| p.fraction * 90.0)
            .sum();
        assert!(
            moved_gbps <= 15.0 + 1e-6,
            "moved {moved_gbps} G exceeds 15 G budget"
        );
    }
}

#[test]
fn split_quantum_denominator_enforces_exact_rational_weights_and_capacity() {
    use balancer::{CompiledModel, GoalSpec, LocalSearchEngine, SolveMode};

    // 90 G splittable unit with quantum_denominator = 16 across two 100 G targets with
    // 60 G hard cap (max 10/16 = 56.25 G per target; 10/16 + 10/16 >= 16/16).
    let problem = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("big")
        .demand([("gbps", 90.0)])
        .split_quantum_denominator(16)
        .done()
        .capacity_limit("gbps", 0.60)
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
        .build();

    for sol in [
        GreedyEngine.solve(&problem, Budget::millis(200)).unwrap(),
        LocalSearchEngine.solve(&problem, Budget::millis(200)).unwrap(),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let parts = sol
            .split_assignments
            .get("big")
            .expect("expected quantized split");
        let mut tick_sum = 0i64;
        for p in parts {
            let scaled = p.fraction * 16.0;
            let rounded = scaled.round();
            assert!(
                (scaled - rounded).abs() <= 1e-9 && rounded >= 1.0,
                "fraction {} is not an exact multiple of 1/16",
                p.fraction
            );
            tick_sum += rounded as i64;
        }
        assert_eq!(tick_sum, 16);
    }

    // quantum_denominator < 2 must be rejected at compile time.
    let bad = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("u")
        .demand([("gbps", 10.0)])
        .split_quantum_denominator(1)
        .done()
        .build();
    assert!(CompiledModel::compile(bad).is_err());
}

#[test]
fn inverted_quota_index_handles_per_target_and_global_target_quotas() {
    use balancer::{
        CompiledModel, ConstraintSpec, GoalKind, GoalSpec, LabelExpr, LabelValue, SolveMode,
        UnitExpr,
    };

    // 1. Per-target soft quotas (many targets, ~10 quotas per target) + global-target per-tenant
    // quotas (every target matched, 1 quota per unit) — exercises both sides of O(min(|Q_u|, |Q_t|)).
    let mut b = Problem::builder().mode(SolveMode::PlacePending);
    for t in 0..40 {
        b = b
            .target(format!("t{t:02}"))
            .capacity([("gbps", 100.0)])
            .label("peer", format!("p{t:02}"))
            .done();
    }
    for u in 0..400 {
        b = b
            .unit(format!("u{u:03}"))
            .demand([("gbps", 5.0)])
            .label("tenant", format!("ten{:02}", u % 20))
            .done();
    }
    b = b.capacity_limit("gbps", 1.0);
    // 40 * 10 = 400 per-target soft quotas
    for t in 0..40 {
        for g in 0..10 {
            b = b.constraint(ConstraintSpec::Quota {
                where_unit: vec![UnitExpr::label_eq("tenant", format!("ten{g:02}"))],
                where_target: vec![LabelExpr::eq(
                    "peer",
                    LabelValue::String(format!("p{t:02}")),
                )],
                resource: "gbps".to_string(),
                max_share: None,
                max_absolute: Some(15.0),
                soft: true,
            });
        }
    }
    // 20 global-target hard quotas (each covers all 40 targets, only 20 units)
    for g in 0..20 {
        b = b.constraint(ConstraintSpec::Quota {
            where_unit: vec![UnitExpr::label_eq("tenant", format!("ten{g:02}"))],
            where_target: vec![],
            resource: "gbps".to_string(),
            max_share: None,
            max_absolute: Some(100.0),
            soft: false,
        });
    }
    let problem = b
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::QuotaOverage,
        })
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    let compiled = CompiledModel::compile(problem.clone()).unwrap();
    assert!(compiled.has_quotas_by_unit);
    assert_eq!(compiled.num_quotas, 420);
    assert_eq!(compiled.non_quota_constraints.len(), 1);

    let sol = GreedyEngine.solve(&problem, Budget::millis(2000)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.assignments.len(), 400);
}

#[test]
fn split_path_enforces_spread_colocate_depend_and_verifier_catches_illegal_splits() {
    use balancer::verifier::{verify_independent_full, SplitPart};
    use balancer::{ConstraintSpec, LocalSearchEngine, SolveMode};
    use std::collections::BTreeMap;

    // 1. Spread (max_per_target=1) + splittable unit + existing atomic unit in same group:
    //    t0 already holds atomic unit `u_atom` (group=svc:A). Splittable `u_big` (group=svc:A)
    //    must NOT place a split part on t0, and must split across t1 and t2 instead.
    let spread_prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .done()
        .target("t2")
        .capacity([("gbps", 60.0)])
        .done()
        .unit("u_atom")
        .demand([("gbps", 10.0)])
        .group("svc", "A")
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("u_big")
        .demand([("gbps", 90.0)])
        .group("svc", "A")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .spread_per_target("svc", 1)
        .build();

    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&spread_prob, Budget::millis(1000)).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let parts = sol
            .split_assignments
            .get("u_big")
            .expect("u_big should be split");
        assert!(
            parts.iter().all(|p| p.target != "t0"),
            "split part illegally landed on t0: {parts:?}"
        );
    }

    // Independent verifier must catch a hand-crafted illegal split violating Spread.
    let mut bad_assign = BTreeMap::new();
    bad_assign.insert("u_atom".to_string(), "t0".to_string());
    let mut bad_splits = BTreeMap::new();
    bad_splits.insert(
        "u_big".to_string(),
        vec![
            SplitPart {
                target: "t0".to_string(),
                fraction: 0.5,
            },
            SplitPart {
                target: "t1".to_string(),
                fraction: 0.5,
            },
        ],
    );
    let spread_viols = verify_independent_full(&spread_prob, &bad_assign, &bad_splits);
    assert!(
        spread_viols.iter().any(|v| v.kind == "spread"),
        "verifier failed to catch split Spread violation: {spread_viols:?}"
    );

    // 2. Scope-level Colocate: `u_anchor` is pinned in rack r1; `u_big` must split ONLY
    //    across targets inside rack r1 (t0, t1), never spilling into rack r2 (t2).
    let colocate_prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r1")
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r1")
        .done()
        .target("t2")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r2")
        .done()
        .unit("u_anchor")
        .demand([("gbps", 10.0)])
        .group("job", "J1")
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("u_big")
        .demand([("gbps", 80.0)])
        .group("job", "J1")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Colocate {
            group: Some("job".to_string()),
            where_unit: vec![],
            scope: Some("rack".to_string()),
            on_target_label: None,
            within_scope: None,
            within_target_label: None,
        })
        .build();

    let sol = GreedyEngine
        .solve(&colocate_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let parts = sol.split_assignments.get("u_big").unwrap();
    assert!(parts.iter().all(|p| p.target == "t0" || p.target == "t1"));

    // Independent verifier must catch a split that crosses Colocate scopes.
    let mut bad_coloc_assign = BTreeMap::new();
    bad_coloc_assign.insert("u_anchor".to_string(), "t0".to_string());
    let mut bad_coloc_splits = BTreeMap::new();
    bad_coloc_splits.insert(
        "u_big".to_string(),
        vec![
            SplitPart {
                target: "t1".to_string(),
                fraction: 0.5,
            },
            SplitPart {
                target: "t2".to_string(),
                fraction: 0.5,
            },
        ],
    );
    let coloc_viols =
        verify_independent_full(&colocate_prob, &bad_coloc_assign, &bad_coloc_splits);
    assert!(
        coloc_viols.iter().any(|v| v.kind == "colocate"),
        "verifier failed to catch split Colocate violation: {coloc_viols:?}"
    );

    // 3. Depend: `app` depends on `db` in scope `zone`. `db` is pinned only in z1.
    //    Splittable `app_big` must split inside z1 (t0, t1), never in z2 (t2).
    let depend_prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .scope("zone", "z1")
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .scope("zone", "z1")
        .done()
        .target("t2")
        .capacity([("gbps", 100.0)])
        .scope("zone", "z2")
        .done()
        .unit("db1")
        .demand([("gbps", 10.0)])
        .group("role", "db")
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("app_big")
        .demand([("gbps", 80.0)])
        .group("role", "app")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Depend {
            group: "role".to_string(),
            scope: "zone".to_string(),
            dependencies: vec![("app".to_string(), "db".to_string())],
        })
        .build();

    let sol = GreedyEngine
        .solve(&depend_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let parts = sol.split_assignments.get("app_big").unwrap();
    assert!(parts.iter().all(|p| p.target == "t0" || p.target == "t1"));

    let mut bad_dep_assign = BTreeMap::new();
    bad_dep_assign.insert("db1".to_string(), "t0".to_string());
    let mut bad_dep_splits = BTreeMap::new();
    bad_dep_splits.insert(
        "app_big".to_string(),
        vec![
            SplitPart {
                target: "t1".to_string(),
                fraction: 0.5,
            },
            SplitPart {
                target: "t2".to_string(),
                fraction: 0.5,
            },
        ],
    );
    let dep_viols = verify_independent_full(&depend_prob, &bad_dep_assign, &bad_dep_splits);
    assert!(
        dep_viols.iter().any(|v| v.kind == "depend"),
        "verifier failed to catch split Depend violation: {dep_viols:?}"
    );
}

#[test]
fn atomic_placement_respects_existing_split_occupancies() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode};

    // `u_big` (priority 10, demand 90) is placed FIRST and splits across t0 and t1.
    // `u_small` (priority 1, demand 10, atomic, same group svc=A) is placed SECOND.
    // With `spread_per_target("svc", 1)`, `u_small` MUST see that `u_big` already occupies
    // both t0 and t1, so `u_small` MUST land on t2 (never t0 or t1).
    let problem = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .done()
        .target("t2")
        .capacity([("gbps", 30.0)])
        .done()
        .unit("u_big")
        .demand([("gbps", 90.0)])
        .group("svc", "A")
        .priority(10)
        .splittable(true)
        .done()
        .unit("u_small")
        .demand([("gbps", 10.0)])
        .group("svc", "A")
        .priority(1)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 90.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .spread_per_target("svc", 1)
        .goal(GoalSpec::affinity().priority(0))
        .build();

    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&problem, Budget::millis(1000)).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(
            sol.assignments.get("u_small").map(String::as_str),
            Some("t2"),
            "atomic u_small ignored split occupancy on t0/t1: {:?}",
            sol.assignments
        );
    }
}

#[test]
fn split_search_finds_non_prefix_compatible_subset() {
    use balancer::{ConstraintSpec, GoalSpec, LocalSearchEngine, SolveMode};

    // Customer repro 2.1(4):
    // t0 (rack r1, cap 60) and t1 (rack r1, cap 60) have highest affinity for `u_big`,
    // while t2 (rack r2, cap 60) has lowest affinity.
    // `Spread { scope: "rack", max_per_scope: 1 }` forbids placing 2 parts in r1, so the ranked
    // prefix `[t0, t1]` is illegal, whereas the non-prefix subset `{t0, t2}` is legal and feasible.
    let problem = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r1")
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r1")
        .done()
        .target("t2")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r2")
        .done()
        .unit("u_big")
        .demand([("gbps", 90.0)])
        .group("svc", "A")
        .splittable(true)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 90.0)
        .prefer_target("t2", 10.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Spread {
            group: Some("svc".to_string()),
            where_unit: vec![],
            max_per_target: None,
            scope: Some("rack".to_string()),
            on_target_label: None,
            max_per_scope: Some(1),
            min_scopes: None,
        })
        .goal(GoalSpec::affinity().priority(0))
        .build();

    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&problem, Budget::millis(1000)).unwrap();
        assert_eq!(
            sol.status,
            SolveStatus::Feasible,
            "feasible non-prefix split was reported {:?}",
            sol.status
        );
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let parts = sol
            .split_assignments
            .get("u_big")
            .expect("u_big must be split");
        assert_eq!(parts.len(), 2);
        let has_r1 = parts.iter().any(|p| p.target == "t0" || p.target == "t1");
        let has_r2 = parts.iter().any(|p| p.target == "t2");
        assert!(has_r1 && has_r2, "expected one part per rack: {parts:?}");
    }
}

#[test]
fn max_distinct_groups_per_target_and_per_scope_atomic_and_split() {
    use balancer::verifier::{verify_independent_full, SplitPart};
    use balancer::{CompiledModel, GoalSpec, LocalSearchEngine, SolveMode};
    use std::collections::{BTreeMap, BTreeSet};

    // 2 racks (r1 has t0, t1; r2 has t2, t3), max 2 distinct tenants per rack.
    // 3 units of tenant A + 3 units of tenant B + 2 units of tenant C + 1 splittable unit of tenant D.
    // All 3 units of A and all 3 units of B can share r1 (2nd/3rd units of an existing tenant
    // add 0 distinct groups!), while C and D share r2.
    let mut b = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r1")
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r1")
        .done()
        .target("t2")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r2")
        .done()
        .target("t3")
        .capacity([("gbps", 60.0)])
        .scope("rack", "r2")
        .done();

    for i in 0..3 {
        b = b
            .unit(format!("a{i}"))
            .demand([("gbps", 20.0)])
            .group("tenant", "A")
            .priority(10)
            .prefer_target("t0", 10.0)
            .done();
        b = b
            .unit(format!("b{i}"))
            .demand([("gbps", 20.0)])
            .group("tenant", "B")
            .priority(10)
            .prefer_target("t0", 10.0)
            .done();
    }
    for i in 0..2 {
        b = b
            .unit(format!("c{i}"))
            .demand([("gbps", 10.0)])
            .group("tenant", "C")
            .priority(5)
            .prefer_target("t0", 10.0)
            .done();
    }
    // Splittable unit of tenant D (demand 80 > cap 60 on t2/t3, so it MUST split across t2+t3
    // in r2 — it cannot use r1 because r1 already has tenants A and B).
    let problem = b
        .unit("d_big")
        .demand([("gbps", 80.0)])
        .group("tenant", "D")
        .priority(1)
        .splittable(true)
        .prefer_target("t0", 100.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .max_distinct_groups_per_scope("tenant", "rack", 2)
        .goal(GoalSpec::affinity().priority(0))
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&problem, Budget::millis(1000)).unwrap();
        assert_eq!(
            sol.status,
            SolveStatus::Feasible,
            "unassigned={:?}, violations={:?}, assignments={:?}, splits={:?}",
            sol.unassigned,
            sol.violations,
            sol.assignments,
            sol.split_assignments
        );
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert!(sol.split_assignments.contains_key("d_big"));

        // Brute-force check distinct tenants per rack across atomic + split occupancies.
        let mut by_rack: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (u, t) in &sol.assignments {
            let rack = problem.targets[t].scopes["rack"].as_str();
            let ten = problem.units[u].groups["tenant"].as_str();
            by_rack.entry(rack).or_default().insert(ten);
        }
        for (u, parts) in &sol.split_assignments {
            let ten = problem.units[u].groups["tenant"].as_str();
            for p in parts {
                let rack = problem.targets[&p.target].scopes["rack"].as_str();
                by_rack.entry(rack).or_default().insert(ten);
            }
        }
        for (rack, tenants) in &by_rack {
            assert!(
                tenants.len() <= 2,
                "rack {rack} has {} distinct tenants: {tenants:?}",
                tenants.len()
            );
        }
    }

    // Verifier must catch a hand-crafted split putting tenant D into rack r1 alongside A and B.
    let mut bad_assign = BTreeMap::new();
    bad_assign.insert("a0".to_string(), "t0".to_string());
    bad_assign.insert("b0".to_string(), "t1".to_string());
    let mut bad_splits = BTreeMap::new();
    bad_splits.insert(
        "d_big".to_string(),
        vec![
            SplitPart {
                target: "t0".to_string(),
                fraction: 0.5,
            },
            SplitPart {
                target: "t2".to_string(),
                fraction: 0.5,
            },
        ],
    );
    let mdg_viols = verify_independent_full(&problem, &bad_assign, &bad_splits);
    assert!(
        mdg_viols
            .iter()
            .any(|v| v.kind == "max_distinct_groups"),
        "verifier failed to catch split MaxDistinctGroups violation: {mdg_viols:?}"
    );

    // Compile-time validation: max_distinct = 0 must be rejected.
    let bad_zero = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("u0")
        .demand([("gbps", 10.0)])
        .group("tenant", "A")
        .done()
        .max_distinct_groups_per_target("tenant", 0)
        .build();
    assert!(CompiledModel::compile(bad_zero).is_err());
}

#[test]
fn colocate_within_partition_enforces_label_agreement_atomic_split_and_verifier() {
    use balancer::verifier::{verify_independent_full, SplitPart};
    use balancer::{CompiledModel, ConstraintSpec, GoalSpec, LocalSearchEngine, SolveMode};
    use std::collections::{BTreeMap, BTreeSet};

    // 1. Dynamic A-partition (`pop`) with agreement on B (`cluster`):
    //    pop=us has t0(c1), t1(c2), t2(c1); pop=eu has t3(c2), t4(c1).
    //    u_us1 is pinned on t0(pop=us, cluster=c1), u_eu1 is pinned on t3(pop=eu, cluster=c2).
    //    Both belong to group svc=G!
    //    - Atomic u_us2 prefers t1(pop=us, cluster=c2), but MUST NOT land on t1 (conflicts with
    //      u_us1 in pop=us); it must land on t0/t2(c1 in us) or t3(c2 in eu).
    //    - Splittable u_split (demand 80) prefers t0(c1, us, cap 50), t1(c2, us, cap 50),
    //      t2(c1, us, cap 50), t3(c2, eu, cap 50): prefix [t0, t1] conflicts in pop=us, so it
    //      must pick a non-prefix compatible subset (e.g. {t0, t2} or {t0, t3})!
    let problem = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .label("pop", "us")
        .label("cluster", "c1")
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .label("pop", "us")
        .label("cluster", "c2")
        .done()
        .target("t2")
        .capacity([("gbps", 60.0)])
        .label("pop", "us")
        .label("cluster", "c1")
        .done()
        .target("t3")
        .capacity([("gbps", 60.0)])
        .label("pop", "eu")
        .label("cluster", "c2")
        .done()
        .target("t4")
        .capacity([("gbps", 60.0)])
        .label("pop", "eu")
        .label("cluster", "c1")
        .done()
        .unit("u_us1")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("u_eu1")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .assigned("t3")
        .pinned(true)
        .done()
        .unit("u_us2")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .prefer_target("t1", 100.0)
        .prefer_target("t4", 90.0)
        .prefer_target("t2", 10.0)
        .done()
        .unit("u_split")
        .demand([("gbps", 80.0)])
        .group("svc", "G")
        .splittable(true)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 95.0)
        .prefer_target("t4", 90.0)
        .prefer_target("t2", 10.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .colocate_within_target_label("svc", "pop", "cluster")
        .goal(GoalSpec::affinity().priority(0))
        .build();

    let compiled = CompiledModel::compile(problem.clone()).unwrap();
    assert_eq!(compiled.colocate_table_sizes, vec![2]); // 1 group * 2 pops

    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&problem, Budget::millis(1000)).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        assert_eq!(sol.assignments.get("u_us2").map(String::as_str), Some("t2"));
        let parts = sol
            .split_assignments
            .get("u_split")
            .expect("u_split should be split");
        assert!(
            parts.iter().all(|p| p.target != "t1" && p.target != "t4"),
            "split part broke partitioned label agreement: {parts:?}"
        );

        // Brute-force check: within each (svc, pop), at most 1 distinct cluster.
        let mut by_pop: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for t in sol.assignments.values() {
            let pop = problem.targets[t].labels["pop"].to_string();
            let cl = problem.targets[t].labels["cluster"].to_string();
            by_pop.entry(pop).or_default().insert(cl);
        }
        for parts in sol.split_assignments.values() {
            for p in parts {
                let pop = problem.targets[&p.target].labels["pop"].to_string();
                let cl = problem.targets[&p.target].labels["cluster"].to_string();
                by_pop.entry(pop).or_default().insert(cl);
            }
        }
        assert_eq!(by_pop.len(), 2);
        for (pop, clusters) in &by_pop {
            assert_eq!(
                clusters.len(),
                1,
                "pop {pop} had multiple clusters: {clusters:?}"
            );
        }
    }

    // Independent verifier must catch a hand-crafted split that puts a part on t1(c2, us).
    let mut bad_assign = BTreeMap::new();
    bad_assign.insert("u_us1".to_string(), "t0".to_string());
    bad_assign.insert("u_eu1".to_string(), "t3".to_string());
    let mut bad_splits = BTreeMap::new();
    bad_splits.insert(
        "u_split".to_string(),
        vec![
            SplitPart {
                target: "t0".to_string(),
                fraction: 0.5,
            },
            SplitPart {
                target: "t1".to_string(),
                fraction: 0.5,
            },
        ],
    );
    let viols = verify_independent_full(&problem, &bad_assign, &bad_splits);
    assert!(
        viols.iter().any(|v| v.kind == "colocate"),
        "verifier missed partitioned Colocate split violation: {viols:?}"
    );

    // 2. Target-level Colocate within partition `pop`:
    //    All parts in the same `pop` must share the SAME target, so a splittable unit CAN split
    //    across different `pop`s (t0 in us + t2 in eu), but CANNOT split across t0 + t1 (both us).
    let target_within_prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .label("pop", "us")
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .label("pop", "us")
        .done()
        .target("t2")
        .capacity([("gbps", 60.0)])
        .label("pop", "eu")
        .done()
        .unit("u_big")
        .demand([("gbps", 90.0)])
        .group("svc", "G")
        .splittable(true)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 90.0)
        .prefer_target("t2", 10.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Colocate {
            group: Some("svc".to_string()),
            where_unit: vec![],
            scope: None,
            on_target_label: None,
            within_scope: None,
            within_target_label: Some("pop".to_string()),
        })
        .goal(GoalSpec::affinity().priority(0))
        .build();

    let sol = GreedyEngine
        .solve(&target_within_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let parts = sol.split_assignments.get("u_big").unwrap();
    assert_eq!(parts.len(), 2);
    assert!(parts.iter().any(|p| p.target == "t0"));
    assert!(parts.iter().any(|p| p.target == "t2"));
}

#[test]
fn colocate_within_partition_o1_slot_scale_eval() {
    use balancer::{CompiledModel, GoalSpec, SolveMode};

    // 2,000 units across 100 targets, 20 groups x 10 A-partitions x 5 B-values.
    let mut b = Problem::builder().mode(SolveMode::PlacePending);
    for t in 0..100 {
        b = b
            .target(format!("t{t:03}"))
            .capacity([("gbps", 500.0)])
            .label("pop", format!("p{:02}", t % 10))
            .label("cluster", format!("c{}", (t / 10) % 5))
            .done();
    }
    for u in 0..2_000 {
        b = b
            .unit(format!("u{u:04}"))
            .demand([("gbps", 10.0)])
            .group("tenant", format!("g{:02}", u % 20))
            .done();
    }
    let problem = b
        .capacity_limit("gbps", 1.0)
        .colocate_within_target_label("tenant", "pop", "cluster")
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
        .build();

    let compiled = CompiledModel::compile(problem.clone()).unwrap();
    assert_eq!(compiled.colocate_table_sizes, vec![20 * 10]);

    let sol = GreedyEngine.solve(&problem, Budget::millis(2000)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.assignments.len(), 2_000);
}

#[test]
fn colocate_within_partition_adversarial_edge_cases() {
    use balancer::{CompiledModel, ConstraintSpec, GoalSpec, LocalSearchEngine, SolveMode};

    // 1. Adversarial wrap-around split counterexample:
    //    4 targets each with cap 40 (mf = 0.4 for demand 100):
    //    t0(pop=a1, cluster=c1), t1(pop=a2, cluster=c2), t2(pop=a2, cluster=c3), t3(pop=a2, cluster=c3).
    //    Prefix from t0 locks in t1(a2, c2) -> cap 0.8 < 1.0.
    //    Only the wrap-around subset {t0, t2, t3} has cap 1.2 >= 1.0 and satisfies partitioned Colocate!
    let wrap_prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 40.0)])
        .label("pop", "a1")
        .label("cluster", "c1")
        .done()
        .target("t1")
        .capacity([("gbps", 40.0)])
        .label("pop", "a2")
        .label("cluster", "c2")
        .done()
        .target("t2")
        .capacity([("gbps", 40.0)])
        .label("pop", "a2")
        .label("cluster", "c3")
        .done()
        .target("t3")
        .capacity([("gbps", 40.0)])
        .label("pop", "a2")
        .label("cluster", "c3")
        .done()
        .unit("u_big")
        .demand([("gbps", 100.0)])
        .group("svc", "G")
        .splittable(true)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 90.0)
        .prefer_target("t2", 80.0)
        .prefer_target("t3", 70.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .colocate_within_target_label("svc", "pop", "cluster")
        .goal(GoalSpec::affinity().priority(0))
        .build();

    let sol = GreedyEngine.solve(&wrap_prob, Budget::millis(1000)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let parts = sol.split_assignments.get("u_big").unwrap();
    assert_eq!(parts.len(), 3);
    assert!(parts.iter().all(|p| p.target != "t1"));

    // 2. LocalSearch Phase A smooth minority-unit repair from Multi([(c1, 2), (c2, 2)]):
    let repair_prob = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .label("pop", "us")
        .label("cluster", "c1")
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .label("pop", "us")
        .label("cluster", "c2")
        .done()
        .unit("u1")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .assigned("t0")
        .done()
        .unit("u2")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .assigned("t0")
        .done()
        .unit("u3")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .assigned("t1")
        .done()
        .unit("u4")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .assigned("t1")
        .done()
        .capacity_limit("gbps", 1.0)
        .colocate_within_target_label("svc", "pop", "cluster")
        .goal(GoalSpec::minimize_movement().priority(0))
        .build();

    let sol = LocalSearchEngine
        .solve(&repair_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let unique_targets: std::collections::BTreeSet<&str> =
        sol.assignments.values().map(String::as_str).collect();
    assert_eq!(unique_targets.len(), 1);

    // 3. Compile-time rejection when both within_scope and within_target_label are set:
    let bad_both = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("u0")
        .demand([("gbps", 10.0)])
        .group("svc", "G")
        .done()
        .constraint(ConstraintSpec::Colocate {
            group: Some("svc".to_string()),
            where_unit: vec![],
            scope: None,
            on_target_label: Some("cluster".to_string()),
            within_scope: Some("rack".to_string()),
            within_target_label: Some("pop".to_string()),
        })
        .build();
    assert!(CompiledModel::compile(bad_both).is_err());
}

#[test]
fn local_search_unsplits_and_resplits_during_phase_c_optimization() {
    use balancer::{GoalSpec, LocalSearchEngine, SolveMode, TargetTier};

    // 1. Un-split scenario:
    //    `u_blocker` (40G) and `u_big` (80G, splittable) both start on `t0` (cap 100G -> infeasible).
    //    Phase A1 splits `u_big` across `t0` + `t1`. Then Phase C moves `u_blocker` to `t1`
    //    (its preferred target), freeing all 100G on `t0`, and Phase C un-splits `u_big` back
    //    onto `t0` atomically (maximizing `u_big`'s affinity 100 for `t0` and 0 movement).
    let unsplit_prob = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("u_blocker")
        .demand([("gbps", 40.0)])
        .assigned("t0")
        .prefer_target("t1", 50.0)
        .done()
        .unit("u_big")
        .demand([("gbps", 80.0)])
        .assigned("t0")
        .splittable(true)
        .prefer_target("t0", 100.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .goal(GoalSpec::affinity().priority(0))
        .build();

    let sol = LocalSearchEngine
        .solve(&unsplit_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert!(
        !sol.split_assignments.contains_key("u_big"),
        "u_big should have been un-split onto t0: splits={:?}, assign={:?}",
        sol.split_assignments,
        sol.assignments
    );
    assert_eq!(sol.assignments.get("u_big").map(String::as_str), Some("t0"));
    assert_eq!(
        sol.assignments.get("u_blocker").map(String::as_str),
        Some("t1")
    );

    // 2. Re-split scenario:
    //    `u_big` (90G, splittable, max_parts=2) cannot fit atomically on any single Primary target
    //    (`t0`=60G, `t1`=60G, `t3`=40G), and starts overloaded on `t0`.
    //    `u_blocker` (30G) starts on `t1` (leaving only 30G free on `t1`), so Phase A1 must split
    //    `u_big` onto `t0` + `t2` (LastResort, 100G).
    //    In Phase C, `u_blocker` moves `t1 -> t3` (preferring `t3`), freeing all 60G on `t1`,
    //    and Phase C re-splits `u_big` onto `t0 + t1`, eliminating all LastResort load!
    let resplit_prob = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .done()
        .target("t2")
        .capacity([("gbps", 100.0)])
        .tier(TargetTier::LastResort)
        .done()
        .target("t3")
        .capacity([("gbps", 40.0)])
        .done()
        .unit("u_blocker")
        .demand([("gbps", 30.0)])
        .assigned("t1")
        .prefer_target("t3", 50.0)
        .done()
        .unit("u_big")
        .demand([("gbps", 90.0)])
        .assigned("t0")
        .splittable(true)
        .split_max_parts(2)
        .done()
        .capacity_limit("gbps", 1.0)
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::affinity().priority(1))
        .build();

    let sol = LocalSearchEngine
        .solve(&resplit_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let parts = sol
        .split_assignments
        .get("u_big")
        .expect("u_big should remain split across t0 and t1");
    assert!(
        parts.iter().all(|p| p.target != "t2"),
        "u_big should have re-split off LastResort t2: {parts:?}"
    );
}

#[test]
fn unplace_split_is_exact_inverse_across_shared_soft_quotas_and_constraints() {
    use balancer::compiled::{AssignmentState, CompiledModel};
    use balancer::{ConstraintSpec, GoalKind, GoalSpec, SolveMode};

    let problem = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r1")
        .label("pop", "us")
        .label("cluster", "c1")
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r1")
        .label("pop", "us")
        .label("cluster", "c1")
        .done()
        .unit("u0")
        .demand([("gbps", 80.0)])
        .group("tenant", "A")
        .assigned("t0")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .max_distinct_groups_per_scope("tenant", "rack", 2)
        .colocate_within_target_label("tenant", "pop", "cluster")
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![],
            resource: "gbps".to_string(),
            max_absolute: Some(50.0),
            max_share: None,
            soft: true,
        })
        .goal(GoalSpec {
            priority: 0,
            weight: 1.0,
            kind: GoalKind::QuotaOverage,
        })
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    let model = CompiledModel::compile(problem).unwrap();
    let mut state = AssignmentState::new(&model);
    let orig_used = state.target_used.clone();
    let orig_quota = state.quota_used.clone();
    let orig_scores = state.separable_scores.clone();

    state.place_split(&model, 0, vec![(0, 0.5), (1, 0.5)]);
    assert!(state.separable_scores[0] > 29.9); // 80 - 50 = 30 overage across shared soft quota
    assert_eq!(state.total_moves, 1);

    let removed = state.unplace_split(&model, 0).unwrap();
    assert_eq!(removed, vec![(0, 0.5), (1, 0.5)]);
    assert!(state.unit_splits.is_empty());
    assert_eq!(state.total_moves, 0);
    assert_eq!(state.outgoing_moves, vec![0, 0]);
    assert_eq!(state.incoming_moves, vec![0, 0]);
    assert!(state.moved_resource.iter().all(|&v| v.abs() < 1e-12));
    assert_eq!(state.target_unit_count, vec![0, 0]);
    assert_eq!(state.distinct_groups_in_scope[0], vec![0]);
    assert_eq!(state.colocate_violation_units, 0);
    for (a, b) in state.target_used.iter().zip(orig_used.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in state.quota_used.iter().zip(orig_quota.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in state.separable_scores.iter().zip(orig_scores.iter()) {
        assert!((a - b).abs() < 1e-12, "score drift: {a} vs {b}");
    }
}

#[test]
fn split_path_enforces_incoming_moves_and_scoped_capacity() {
    use balancer::{ConstraintSpec, GoalSpec, LocalSearchEngine, SolveMode};

    // 1. Critical adversarial counterexample #1: MaxChurn.max_moves_per_target (`incoming_moves`).
    //    `u_mover` moves `t2 -> t1` (consuming t1's incoming move budget of 1).
    //    `u_split` (on `t0`) must NOT split onto `t1` (which would make incoming_moves[t1] = 2 > 1).
    let churn_prob = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .done()
        .target("t2")
        .capacity([("gbps", 100.0)])
        .done()
        .unit("u_mover")
        .demand([("gbps", 10.0)])
        .assigned("t2")
        .prefer_target("t1", 100.0)
        .done()
        .unit("u_split")
        .demand([("gbps", 60.0)])
        .assigned("t0")
        .splittable(true)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::MaxChurn {
            max_total_moves: None,
            max_moves_per_target: Some(1),
            max_moved_resource: None,
        })
        .goal(GoalSpec::affinity().priority(0))
        .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(1))
        .build();

    let sol = LocalSearchEngine
        .solve(&churn_prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);

    // 2. Critical adversarial counterexample #2: Scoped Capacity (`scope_key: Some("rack")`).
    //    `t0` and `t1` share rack `r1` (each 100G), with a rack-level cap of 100G total.
    //    `u_other` (60G) is pinned on `t0` -> only 40G remaining in rack `r1`.
    //    `u_split` (60G, splittable) starts on `t2` (rack `r2`) and prefers `t0`/`t1`,
    //    but MUST NOT split 60G into `r1` (which would push `r1` to 120G > 100G).
    let scoped_prob = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r1")
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r1")
        .done()
        .target("t2")
        .capacity([("gbps", 100.0)])
        .scope("rack", "r2")
        .done()
        .unit("u_other")
        .demand([("gbps", 60.0)])
        .assigned("t0")
        .pinned(true)
        .done()
        .unit("u_split")
        .demand([("gbps", 60.0)])
        .assigned("t2")
        .splittable(true)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 90.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Capacity {
            resource: "gbps".to_string(),
            max_utilization: None,
            max_absolute: Some(100.0),
            scope: Some("rack".to_string()),
            transient: false,
        })
        .goal(GoalSpec::affinity().priority(0))
        .build();

    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&scoped_prob, Budget::millis(1000)).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    }
}

#[test]
fn coupled_hard_quota_splits_continuous_and_quantum_denominator() {
    use balancer::{ConstraintSpec, GoalSpec, LabelExpr, LocalSearchEngine, SolveMode};

    // 1. 3-target overlapping hard quotas (Stage 2b simplex counterexample):
    //    Unit demand = 100. Targets t0, t1, t2 each have cap 100.
    //    Hard quota Q_a on {t0, t1}: max 60 (f0 + f1 <= 0.6).
    //    Hard quota Q_b on {t1, t2}: max 60 (f1 + f2 <= 0.6).
    //    No single target fits 100 (since t0,t1 <= 60 and t1,t2 <= 60).
    //    Independent water-filling allocates (1/3, 1/3, 1/3) -> Q_a = 66.7 > 60 (rejected).
    //    Monotone coupled water-filling stalls at (0.3, 0.3, 0.3) sum 0.9 < 1.0.
    //    Coupled simplex finds a feasible split (e.g. f0 + f1 <= 0.6, f1 + f2 <= 0.6, sum = 1.0).
    let make_coupled_3 = |quantum_denominator: Option<u32>| {
        let mut ub = Problem::builder()
            .mode(SolveMode::PlacePending)
            .target("t0")
            .capacity([("gbps", 100.0)])
            .label("qa", true)
            .done()
            .target("t1")
            .capacity([("gbps", 100.0)])
            .label("qa", true)
            .label("qb", true)
            .done()
            .target("t2")
            .capacity([("gbps", 100.0)])
            .label("qb", true)
            .done()
            .unit("u_flow")
            .demand([("gbps", 100.0)])
            .split_max_parts(3);
        if let Some(q) = quantum_denominator {
            ub = ub.split_quantum_denominator(q);
        }
        ub.done()
            .capacity_limit("gbps", 1.0)
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("qa", true)],
                resource: "gbps".to_string(),
                max_absolute: Some(60.0),
                max_share: None,
                soft: false,
            })
            .constraint(ConstraintSpec::Quota {
                where_unit: vec![],
                where_target: vec![LabelExpr::eq("qb", true)],
                resource: "gbps".to_string(),
                max_absolute: Some(60.0),
                max_share: None,
                soft: false,
            })
            .goal(GoalSpec::balance("gbps", BalanceFormula::Squares).priority(0))
            .build()
    };

    // Continuous coupled split
    let cont_prob = make_coupled_3(None);
    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&cont_prob, Budget::millis(1000)).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let parts = sol
            .split_assignments
            .get("u_flow")
            .expect("u_flow must be split");
        assert!(parts.len() >= 2);
        let sum_f: f64 = parts.iter().map(|p| p.fraction).sum();
        assert!((sum_f - 1.0).abs() < 1e-6);
    }

    // Discrete quantum_denominator = 10 coupled split (exact multiples of 1/10)
    let disc_prob = make_coupled_3(Some(10));
    for engine in [
        Box::new(GreedyEngine) as Box<dyn Solver>,
        Box::new(LocalSearchEngine),
    ] {
        let sol = engine.solve(&disc_prob, Budget::millis(1000)).unwrap();
        assert_eq!(sol.status, SolveStatus::Feasible);
        assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
        let parts = sol
            .split_assignments
            .get("u_flow")
            .expect("u_flow must be split");
        assert!(parts.len() >= 2);
        let mut ticks = 0i64;
        for p in parts {
            let scaled = p.fraction * 10.0;
            assert!(
                (scaled - scaled.round()).abs() < 1e-9,
                "fraction {} is not a multiple of 1/10",
                p.fraction
            );
            ticks += scaled.round() as i64;
        }
        assert_eq!(ticks, 10);
    }

    // 2. Non-prefix coupled pair fallback (`max_parts = 2`, `min_fraction = 0.4`):
    //    t0 and t1 have highest affinity but share hard quota `qa <= 60` (cannot sum to 100).
    //    t2 is third in score order and disjoint from `qa`, so pair (t0, t2) is feasible!
    let pair_prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 60.0)])
        .label("qa", true)
        .done()
        .target("t1")
        .capacity([("gbps", 60.0)])
        .label("qa", true)
        .done()
        .target("t2")
        .capacity([("gbps", 60.0)])
        .done()
        .unit("u_pair")
        .demand([("gbps", 100.0)])
        .split_max_parts(2)
        .split_min_fraction(0.4)
        .split_quantum_denominator(10)
        .prefer_target("t0", 100.0)
        .prefer_target("t1", 90.0)
        .prefer_target("t2", 10.0)
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("qa", true)],
            resource: "gbps".to_string(),
            max_absolute: Some(60.0),
            max_share: None,
            soft: false,
        })
        .goal(GoalSpec::affinity().priority(0))
        .build();

    let sol = GreedyEngine.solve(&pair_prob, Budget::millis(1000)).unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    let parts = sol.split_assignments.get("u_pair").unwrap();
    assert_eq!(parts.len(), 2);
    assert!(parts.iter().any(|p| p.target == "t2"));
}

#[test]
fn local_search_phase_a_unfreezes_split_units_to_reach_feasibility() {
    use balancer::{ConstraintSpec, GoalSpec, LabelExpr, LocalSearchEngine, SolveMode};

    // u1 (demand 100, splittable) is placed first by Greedy and prefers splitting 50/50 across
    // (t0, t1) to stay under the soft quota of 60 on each link (zero soft overage).
    // That leaves only 50 remaining on link0 (hard cap 100) and 50 on link1 (hard cap 100).
    // u2 (demand 90, atomic, requires link0) then fails to fit on t0 (needs 90, only 50 left)!
    // Phase A must unfreeze u1 from its split and coalesce u1 onto t1 (100 <= 100) so u2 fits
    // on t0 (90 <= 100), achieving full Feasibility with zero violations.
    let prob = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("gbps", 100.0)])
        .label("link0", true)
        .done()
        .target("t1")
        .capacity([("gbps", 100.0)])
        .label("link1", true)
        .done()
        .unit("u1")
        .demand([("gbps", 100.0)])
        .splittable(true)
        .done()
        .unit("u2")
        .demand([("gbps", 90.0)])
        .require(LabelExpr::eq("link0", true))
        .done()
        .capacity_limit("gbps", 1.0)
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("link0", true)],
            resource: "gbps".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: false,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("link1", true)],
            resource: "gbps".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: false,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("link0", true)],
            resource: "gbps".to_string(),
            max_absolute: Some(60.0),
            max_share: None,
            soft: true,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("link1", true)],
            resource: "gbps".to_string(),
            max_absolute: Some(60.0),
            max_share: None,
            soft: true,
        })
        .goal(GoalSpec::quota_overage().priority(0))
        .build();

    let sol = LocalSearchEngine
        .solve(&prob, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol.status, SolveStatus::Feasible);
    assert!(sol.violations.is_empty(), "violations: {:?}", sol.violations);
    assert_eq!(sol.assignments.get("u2").map(String::as_str), Some("t0"));
    assert_eq!(sol.assignments.get("u1").map(String::as_str), Some("t1"));
}

#[test]
fn peak_quota_utilization_homotopy_atomic_split_and_quantum() {
    use balancer::{
        ConstraintSpec, GoalSpec, LabelExpr, LocalSearchEngine, Problem, SolveMode, SolveStatus,
        TargetTier,
    };

    // 1. Atomic minimax across two overlapping quotas:
    //    4 units of demand 25 each; t0 hits q0 (cap 100), t1 hits q1 (cap 100).
    //    Optimal atomic peak utilization = 50 / 100 = 0.50.
    let mut b_atom = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("mbps", 1000.0)])
        .label("q0", true)
        .done()
        .target("t1")
        .capacity([("mbps", 1000.0)])
        .label("q1", true)
        .done();
    for i in 0..4 {
        b_atom = b_atom
            .unit(format!("u{i}"))
            .demand([("mbps", 25.0)])
            .done();
    }
    let prob_atom = b_atom
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q0", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: true,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q1", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: true,
        })
        .goal(GoalSpec::peak_quota_utilization().priority(0))
        .build();

    let sol_atom = LocalSearchEngine
        .solve(&prob_atom, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol_atom.status, SolveStatus::Feasible);
    assert!(sol_atom.violations.is_empty());
    let peak_atom = sol_atom
        .objective
        .tiers
        .get(&0)
        .copied()
        .unwrap_or(f64::INFINITY);
    assert!(
        (peak_atom - 0.5).abs() < 1e-6,
        "expected atomic peak 0.5, got {peak_atom}"
    );

    // 2. Continuous splittable minimax on asymmetric capacities:
    //    1 splittable unit of demand 100; q0 has cap 100, q1 has cap 300.
    //    Exact LP optimum: 25 on t0 (25/100 = 0.25), 75 on t1 (75/300 = 0.25) -> peak = 0.25.
    let prob_split = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .capacity([("mbps", 1000.0)])
        .label("q0", true)
        .done()
        .target("t1")
        .capacity([("mbps", 1000.0)])
        .label("q1", true)
        .done()
        .unit("u0")
        .demand([("mbps", 100.0)])
        .splittable(true)
        .done()
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q0", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: true,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q1", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(300.0),
            max_share: None,
            soft: true,
        })
        .goal(GoalSpec::peak_quota_utilization().priority(0))
        .build();

    let sol_split = LocalSearchEngine
        .solve(&prob_split, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol_split.status, SolveStatus::Feasible);
    assert!(sol_split.violations.is_empty());
    let peak_split = sol_split
        .objective
        .tiers
        .get(&0)
        .copied()
        .unwrap_or(f64::INFINITY);
    assert!(
        peak_split <= 0.255,
        "expected continuous split peak <= 0.255 (LP=0.25), got {peak_split}"
    );

    // 3. Discrete quantum_denominator=16 splittable minimax + higher-priority LastResort tier:
    //    t0 (Primary, q0 cap 100), t1 (Primary, q1 cap 300), t2 (LastResort, q2 cap 1000).
    //    Tier 0 = LastResort (must NOT use t2 even though t2 would lower peak to 0.10!),
    //    Tier 1 = PeakQuotaUtilization (exact 1/16 optimum on {t0, t1} is 4/16 on t0, 12/16 on t1 -> 0.25).
    let prob_q = Problem::builder()
        .mode(SolveMode::PlacePending)
        .target("t0")
        .tier(TargetTier::Primary)
        .capacity([("mbps", 1000.0)])
        .label("q0", true)
        .done()
        .target("t1")
        .tier(TargetTier::Primary)
        .capacity([("mbps", 1000.0)])
        .label("q1", true)
        .done()
        .target("t2")
        .tier(TargetTier::LastResort)
        .capacity([("mbps", 1000.0)])
        .label("q2", true)
        .done()
        .unit("u0")
        .demand([("mbps", 100.0)])
        .split_max_parts(2)
        .split_quantum_denominator(16)
        .done()
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q0", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(100.0),
            max_share: None,
            soft: true,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q1", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(300.0),
            max_share: None,
            soft: true,
        })
        .constraint(ConstraintSpec::Quota {
            where_unit: vec![],
            where_target: vec![LabelExpr::eq("q2", true)],
            resource: "mbps".to_string(),
            max_absolute: Some(1000.0),
            max_share: None,
            soft: true,
        })
        .goal(GoalSpec::last_resort().priority(0))
        .goal(GoalSpec::peak_quota_utilization().priority(1))
        .build();

    let sol_q = LocalSearchEngine
        .solve(&prob_q, Budget::millis(1000))
        .unwrap();
    assert_eq!(sol_q.status, SolveStatus::Feasible);
    assert!(sol_q.violations.is_empty());
    let tier0 = sol_q
        .objective
        .tiers
        .get(&0)
        .copied()
        .unwrap_or(f64::INFINITY);
    let tier1 = sol_q
        .objective
        .tiers
        .get(&1)
        .copied()
        .unwrap_or(f64::INFINITY);
    assert!(
        tier0 <= 1e-9,
        "higher-priority LastResort tier was violated: tier0={tier0}, splits={:?}",
        sol_q.split_assignments
    );
    assert!(
        (tier1 - 0.25).abs() < 1e-6,
        "expected quantized 1/16 peak 0.25, got {tier1}, splits={:?}",
        sol_q.split_assignments
    );
    let parts = sol_q.split_assignments.get("u0").expect("expected split");
    for p in parts {
        let ticks = (p.fraction * 16.0).round();
        assert!(
            (p.fraction - ticks / 16.0).abs() < 1e-6,
            "part fraction {} not on 1/16 grid",
            p.fraction
        );
    }
}

#[test]
fn verifier_rejects_unknown_target_unknown_unit_and_duplicate_atomic_split() {
    use balancer::verifier::verify_and_build_solution_with_splits;
    use balancer::{
        verify_independent, verify_independent_full, CompiledModel, Explanation, GoalSpec,
        SolveStats, SplitPart,
    };
    use std::collections::BTreeMap;

    let prob = Problem::builder()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t2")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 4.0)])
        .splittable(true)
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    // Negative 1: unknown target reference.
    let v_bad_target = verify_independent(
        &prob,
        &BTreeMap::from([("u1".to_string(), "NO_SUCH_TARGET".to_string())]),
    );
    assert!(
        v_bad_target
            .iter()
            .any(|v| v.kind == "integrity" && v.detail.contains("unknown target")),
        "expected unknown target integrity violation, got {v_bad_target:?}"
    );

    // Negative 2: unknown unit reference.
    let v_bad_unit = verify_independent(
        &prob,
        &BTreeMap::from([("NO_SUCH_UNIT".to_string(), "t1".to_string())]),
    );
    assert!(
        v_bad_unit
            .iter()
            .any(|v| v.kind == "integrity" && v.detail.contains("unknown unit")),
        "expected unknown unit integrity violation, got {v_bad_unit:?}"
    );

    let model = CompiledModel::compile(prob.clone()).unwrap();
    let dummy_stats = SolveStats {
        engine: "test".to_string(),
        elapsed_micros: 0,
        evaluations: 0,
    };

    // Negative 3: unit present in BOTH assignments and split_assignments with non-finite fractions.
    let sol_dup_nan = verify_and_build_solution_with_splits(
        &model,
        BTreeMap::from([("u1".to_string(), "t1".to_string())]),
        BTreeMap::from([(
            "u1".to_string(),
            vec![
                SplitPart {
                    target: "t1".to_string(),
                    fraction: f64::NAN,
                },
                SplitPart {
                    target: "t2".to_string(),
                    fraction: f64::INFINITY,
                },
            ],
        )]),
        false,
        Explanation::default(),
        dummy_stats.clone(),
    );
    assert_eq!(sol_dup_nan.status, SolveStatus::Partial);
    assert!(
        sol_dup_nan.violations.iter().any(|v| v.kind == "split"),
        "expected split violation for duplicate atomic+split and non-finite fractions, got {:?}",
        sol_dup_nan.violations
    );
    for (&tier, &val) in &sol_dup_nan.objective.tiers {
        assert!(
            val.is_finite(),
            "objective tier {tier} was poisoned with non-finite value {val}"
        );
    }

    // Negative 4: non-finite split alone (not in atomic assignments) must also avoid NaN/panic.
    let sol_nan_only = verify_and_build_solution_with_splits(
        &model,
        BTreeMap::new(),
        BTreeMap::from([(
            "u1".to_string(),
            vec![
                SplitPart {
                    target: "t1".to_string(),
                    fraction: f64::NEG_INFINITY,
                },
                SplitPart {
                    target: "t2".to_string(),
                    fraction: 0.5,
                },
            ],
        )]),
        false,
        Explanation::default(),
        dummy_stats.clone(),
    );
    assert_eq!(sol_nan_only.status, SolveStatus::Partial);
    assert!(sol_nan_only.violations.iter().any(|v| v.kind == "split"));
    for (&tier, &val) in &sol_nan_only.objective.tiers {
        assert!(
            val.is_finite(),
            "objective tier {tier} was non-finite: {val}"
        );
    }

    // Positive: valid split passes verify_independent_full and produces Feasible + finite objective.
    let valid_splits = BTreeMap::from([(
        "u1".to_string(),
        vec![
            SplitPart {
                target: "t1".to_string(),
                fraction: 0.5,
            },
            SplitPart {
                target: "t2".to_string(),
                fraction: 0.5,
            },
        ],
    )]);
    assert!(verify_independent_full(&prob, &BTreeMap::new(), &valid_splits).is_empty());
    let sol_ok = verify_and_build_solution_with_splits(
        &model,
        BTreeMap::new(),
        valid_splits,
        false,
        Explanation::default(),
        dummy_stats,
    );
    assert_eq!(sol_ok.status, SolveStatus::Feasible);
    assert!(sol_ok.violations.is_empty());
    assert!(sol_ok.objective.tiers.values().all(|v| v.is_finite()));
}

#[test]
fn local_search_repairs_require_violation_and_enforces_outgoing_max_churn() {
    use balancer::{
        verify_independent, DampingSpec, GoalSpec, LocalSearchEngine, SolveMode,
    };
    use std::collections::BTreeMap;

    // Part A: Rebalance starting with a hard `Require` violation under strong MinimizeMovement +
    // damping move_penalty. Phase A must repair the Require violation without moving healthy units.
    let prob_req = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("cpu", 10.0)])
        .label("zone", "a")
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .label("zone", "b")
        .done()
        .unit("u_bad")
        .demand([("cpu", 2.0)])
        .require(LabelExpr::eq("zone", "b"))
        .stickiness(10.0)
        .assigned("t0")
        .done()
        .unit("u_healthy")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::minimize_movement().priority(0))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(1))
        .damping(DampingSpec::new().move_penalty(100.0))
        .build();

    // Negative check: initial assignment violates Require.
    let init_viols = verify_independent(
        &prob_req,
        &BTreeMap::from([
            ("u_bad".to_string(), "t0".to_string()),
            ("u_healthy".to_string(), "t0".to_string()),
        ]),
    );
    assert!(
        init_viols.iter().any(|v| v.kind == "require"),
        "expected initial require violation, got {init_viols:?}"
    );

    let sol_req = LocalSearchEngine
        .solve(&prob_req, Budget::millis(500))
        .unwrap();
    assert_eq!(sol_req.status, SolveStatus::Feasible);
    assert!(sol_req.violations.is_empty());
    assert_eq!(sol_req.assignments["u_bad"], "t1");
    assert_eq!(sol_req.assignments["u_healthy"], "t0");
    assert_eq!(sol_req.moves.len(), 1);

    // Part B: Target `t0` starts overloaded with 2 units (6 + 6 = 12 > cap 10), and
    // `max_moves_per_target: 1`. Only 1 unit may leave `t0` (sufficient to satisfy cap 10).
    let prob_churn = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 20.0)])
        .done()
        .target("t2")
        .capacity([("cpu", 20.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 6.0)])
        .assigned("t0")
        .done()
        .unit("u2")
        .demand([("cpu", 6.0)])
        .assigned("t0")
        .done()
        .capacity_limit("cpu", 1.0)
        .max_churn(None, Some(1))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    // Negative check: moving both units off t0 violates outgoing max_moves_per_target = 1.
    let bad_churn_viols = verify_independent(
        &prob_churn,
        &BTreeMap::from([
            ("u1".to_string(), "t1".to_string()),
            ("u2".to_string(), "t2".to_string()),
        ]),
    );
    assert!(
        bad_churn_viols.iter().any(|v| v.kind == "max_churn"),
        "expected max_churn violation for 2 outgoing moves from t0, got {bad_churn_viols:?}"
    );

    let sol_churn = LocalSearchEngine
        .solve(&prob_churn, Budget::millis(500))
        .unwrap();
    assert_eq!(sol_churn.status, SolveStatus::Feasible);
    assert!(
        sol_churn.violations.is_empty(),
        "unexpected violations: {:?}",
        sol_churn.violations
    );
    let outgoing_from_t0 = sol_churn
        .moves
        .iter()
        .filter(|m| m.from.as_deref() == Some("t0") && m.to != "t0")
        .count();
    assert_eq!(
        outgoing_from_t0, 1,
        "must evacuate exactly 1 unit from t0 to respect max_moves_per_target=1, moves={:?}",
        sol_churn.moves
    );

    // Part C: Even when `t0` is doubly overloaded (3 units of 4 CPU on cap 4 -> needs 2 evacuations),
    // `max_moves_per_target: 1` must never be violated by outgoing churn.
    let prob_infeas_churn = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("cpu", 4.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 20.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 4.0)])
        .assigned("t0")
        .done()
        .unit("u2")
        .demand([("cpu", 4.0)])
        .assigned("t0")
        .done()
        .unit("u3")
        .demand([("cpu", 4.0)])
        .assigned("t0")
        .done()
        .capacity_limit("cpu", 1.0)
        .max_churn(None, Some(1))
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let sol_infeas = LocalSearchEngine
        .solve(&prob_infeas_churn, Budget::millis(500))
        .unwrap();
    assert!(!matches!(
        sol_infeas.status,
        SolveStatus::Feasible | SolveStatus::Optimal
    ));
    let out_t0 = sol_infeas
        .moves
        .iter()
        .filter(|m| m.from.as_deref() == Some("t0") && m.to != "t0")
        .count();
    assert!(
        out_t0 <= 1,
        "LocalSearch violated outgoing max_moves_per_target=1 on overloaded target: {out_t0} outgoing moves ({:?})",
        sol_infeas.moves
    );
}

#[test]
fn exhaustive_depend_rejects_scopeless_target_and_finds_valid_optimum() {
    use balancer::{verify_independent, GoalSpec, LocalSearchEngine};
    use std::collections::BTreeMap;

    // `t_cheap` has NO `rack` scope and is strongly preferred by `u_app`;
    // `t_scoped` has `rack=r1`, hosts `u_db`, and is pricier.
    // ExhaustiveEngine must reject `t_cheap` for `u_app` and find Optimal on `t_scoped`.
    let prob = Problem::builder()
        .target("t_cheap")
        .capacity([("cpu", 10.0)])
        .fixed_cost(1.0)
        .done()
        .target("t_scoped")
        .capacity([("cpu", 10.0)])
        .scope("rack", "r1")
        .label("db_host", true)
        .fixed_cost(100.0)
        .done()
        .unit("u_db")
        .demand([("cpu", 2.0)])
        .group("svc", "db")
        .require(LabelExpr::eq("db_host", true))
        .done()
        .unit("u_app")
        .demand([("cpu", 2.0)])
        .group("svc", "app")
        .prefer_target("t_cheap", 50.0)
        .done()
        .capacity_limit("cpu", 1.0)
        .constraint(ConstraintSpec::Depend {
            group: "svc".to_string(),
            scope: "rack".to_string(),
            dependencies: vec![("app".to_string(), "db".to_string())],
        })
        .goal(GoalSpec::affinity().priority(0))
        .goal(GoalSpec::fixed_cost().priority(1))
        .build();

    // Negative: placing `u_app` on scopeless `t_cheap` violates Depend.
    let bad_viols = verify_independent(
        &prob,
        &BTreeMap::from([
            ("u_db".to_string(), "t_scoped".to_string()),
            ("u_app".to_string(), "t_cheap".to_string()),
        ]),
    );
    assert!(
        bad_viols.iter().any(|v| v.kind == "depend"),
        "expected depend violation on scopeless target, got {bad_viols:?}"
    );

    // Positive: ExhaustiveEngine proves Optimal on `t_scoped`.
    let exact = ExhaustiveEngine.solve(&prob, Budget::millis(500)).unwrap();
    assert_eq!(exact.status, SolveStatus::Optimal, "got {exact:?}");
    assert!(exact.violations.is_empty());
    assert_eq!(exact.assignments["u_db"], "t_scoped");
    assert_eq!(exact.assignments["u_app"], "t_scoped");
    assert!(verify_independent(&prob, &exact.assignments).is_empty());

    // LocalSearch agrees on feasibility and placement.
    let ls = LocalSearchEngine.solve(&prob, Budget::millis(500)).unwrap();
    assert_eq!(ls.status, SolveStatus::Feasible);
    assert!(ls.violations.is_empty());
    assert_eq!(ls.assignments["u_app"], "t_scoped");
}

#[test]
fn spread_min_scopes_allows_scopeless_target_once_scopes_met() {
    use balancer::{verify_independent, GoalSpec};
    use std::collections::BTreeMap;

    // 3 units in `svc=api`, `Spread::min_scopes(2)` over scope `"zone"`.
    // All 3 units strongly prefer scopeless `t_free`.
    // Optimal placement puts 1 unit on `t_a` (zone=a), 1 unit on `t_b` (zone=b), and the 3rd
    // on `t_free` (score = -10.0 vs 0.0 if all 3 stayed on scoped targets).
    let prob = Problem::builder()
        .target("t_a")
        .capacity([("cpu", 10.0)])
        .scope("zone", "a")
        .done()
        .target("t_b")
        .capacity([("cpu", 10.0)])
        .scope("zone", "b")
        .done()
        .target("t_free")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 2.0)])
        .group("svc", "api")
        .prefer_target("t_free", 10.0)
        .done()
        .unit("u2")
        .demand([("cpu", 2.0)])
        .group("svc", "api")
        .prefer_target("t_free", 10.0)
        .done()
        .unit("u3")
        .demand([("cpu", 2.0)])
        .group("svc", "api")
        .prefer_target("t_free", 10.0)
        .done()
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
        .goal(GoalSpec::affinity().priority(0))
        .build();

    // Negative: only 1 zone covered (2 on t_free, 1 on t_a) violates Spread min_scopes=2.
    let bad_viols = verify_independent(
        &prob,
        &BTreeMap::from([
            ("u1".to_string(), "t_a".to_string()),
            ("u2".to_string(), "t_free".to_string()),
            ("u3".to_string(), "t_free".to_string()),
        ]),
    );
    assert!(
        bad_viols.iter().any(|v| v.kind == "spread"),
        "expected spread min_scopes violation, got {bad_viols:?}"
    );

    // Positive: ExhaustiveEngine finds the Optimal solution using `t_a`, `t_b`, and `t_free`.
    let exact = ExhaustiveEngine.solve(&prob, Budget::millis(500)).unwrap();
    assert_eq!(exact.status, SolveStatus::Optimal, "got {exact:?}");
    assert!(exact.violations.is_empty());
    assert!(verify_independent(&prob, &exact.assignments).is_empty());

    let on_a = exact.assignments.values().filter(|t| t.as_str() == "t_a").count();
    let on_b = exact.assignments.values().filter(|t| t.as_str() == "t_b").count();
    let on_free = exact
        .assignments
        .values()
        .filter(|t| t.as_str() == "t_free")
        .count();
    assert_eq!(
        (on_a, on_b, on_free),
        (1, 1, 1),
        "assignments: {:?}",
        exact.assignments
    );
    let tier0 = exact.objective.tiers[&0];
    assert!(
        (tier0 - (-10.0)).abs() < 1e-6,
        "expected affinity tier0 = -10.0, got {tier0}"
    );
}

#[test]
fn split_resource_space_capacity_and_target_demand_min_amount() {
    use balancer::{
        verify_independent_full, GoalSpec, LocalSearchEngine, SplitPart, SplitSpec, UnitSpec,
    };
    use std::collections::BTreeMap;

    // Part A: Large-demand (1e6) split right against tight non-dyadic capacity boundaries.
    // Fraction-space rounding must never overflow resource-space capacity!
    let prob_big = Problem::builder()
        .target("t0")
        .capacity([("cpu", 333_333.33)])
        .done()
        .target("t1")
        .capacity([("cpu", 333_333.34)])
        .done()
        .target("t2")
        .capacity([("cpu", 333_333.34)])
        .done()
        .unit("u_big")
        .demand([("cpu", 1_000_000.0)])
        .splittable(true)
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    for (name, sol) in [
        ("greedy", GreedyEngine.solve(&prob_big, Budget::millis(500)).unwrap()),
        (
            "local_search",
            LocalSearchEngine.solve(&prob_big, Budget::millis(500)).unwrap(),
        ),
    ] {
        assert_eq!(
            sol.status,
            SolveStatus::Feasible,
            "{name} failed large-demand boundary split: {sol:?}"
        );
        let viols = verify_independent_full(&prob_big, &sol.assignments, &sol.split_assignments);
        assert!(viols.is_empty(), "{name} had violations: {viols:?}");
        let parts = sol.split_assignments.get("u_big").expect("expected split");
        for p in parts {
            let cap = prob_big.targets[&p.target].capacity["cpu"];
            let used = 1_000_000.0 * p.fraction;
            assert!(
                used <= cap + 1e-9,
                "{name}: target {} overflowed capacity in resource space: {used} > {cap}",
                p.target
            );
        }
    }

    // Part B1: `SplitSpec::min_amount` when `demand` is omitted and only `target_demand` is set.
    let mut prob_td_only = Problem::builder()
        .target("t0")
        .capacity([("bw", 100.0)])
        .done()
        .target("t1")
        .capacity([("bw", 100.0)])
        .done()
        .capacity_limit("bw", 1.0)
        .goal(GoalSpec::balance("bw", BalanceFormula::Squares).priority(0))
        .build();
    prob_td_only.units.insert(
        "u_td_only".to_string(),
        UnitSpec {
            demand: BTreeMap::new(),
            target_demand: BTreeMap::from([
                ("t0".to_string(), BTreeMap::from([("bw".to_string(), 120.0)])),
                ("t1".to_string(), BTreeMap::from([("bw".to_string(), 120.0)])),
            ]),
            splittable: true,
            split: Some(SplitSpec {
                min_amount: Some(BTreeMap::from([("bw".to_string(), 40.0)])),
                ..SplitSpec::default()
            }),
            ..UnitSpec::default()
        },
    );

    // Negative check: 0.2 * 120 = 24 < 40 must be flagged by verify_independent_full.
    let bad_td_only = verify_independent_full(
        &prob_td_only,
        &BTreeMap::new(),
        &BTreeMap::from([(
            "u_td_only".to_string(),
            vec![
                SplitPart {
                    target: "t0".to_string(),
                    fraction: 0.2,
                },
                SplitPart {
                    target: "t1".to_string(),
                    fraction: 0.8,
                },
            ],
        )]),
    );
    assert!(
        bad_td_only.iter().any(|v| v.kind == "split"),
        "expected min_amount split violation, got {bad_td_only:?}"
    );

    for (name, sol) in [
        (
            "greedy",
            GreedyEngine.solve(&prob_td_only, Budget::millis(500)).unwrap(),
        ),
        (
            "local_search",
            LocalSearchEngine
                .solve(&prob_td_only, Budget::millis(500))
                .unwrap(),
        ),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible, "{name}: {sol:?}");
        let viols =
            verify_independent_full(&prob_td_only, &sol.assignments, &sol.split_assignments);
        assert!(viols.is_empty(), "{name} violations: {viols:?}");
        let parts = sol
            .split_assignments
            .get("u_td_only")
            .expect("expected split for u_td_only");
        for p in parts {
            assert!(
                120.0 * p.fraction + 1e-6 >= 40.0,
                "{name}: part on {} fell below min_amount 40: {}",
                p.target,
                120.0 * p.fraction
            );
        }
    }

    // Part B2: `SplitSpec::min_amount` when `target_demand < demand` on `t0`.
    // `demand["bw"] = 100` with `min_amount = 25` would naively imply min_fraction = 0.25.
    // On `t0`, `target_demand = 50` and `cap = 20`, so atomic placement fails (50 > 20), and
    // max fraction 20/50 = 0.40 exceeds naive 0.25 — yet 0.40 * 50 = 20 < min_amount 25!
    // Thus no valid split part can use `t0`; the solver must split across `t1` and `t2` (cap 60,
    // target_demand 80 -> cannot fit atomically, 0.5 * 80 = 40 >= 25 and <= 60).
    let mut prob_td_less = Problem::builder()
        .target("t0")
        .capacity([("bw", 20.0)])
        .done()
        .target("t1")
        .capacity([("bw", 60.0)])
        .done()
        .target("t2")
        .capacity([("bw", 60.0)])
        .done()
        .capacity_limit("bw", 1.0)
        .goal(GoalSpec::balance("bw", BalanceFormula::Squares).priority(0))
        .build();
    prob_td_less.units.insert(
        "u_td_less".to_string(),
        UnitSpec {
            demand: BTreeMap::from([("bw".to_string(), 100.0)]),
            target_demand: BTreeMap::from([
                ("t0".to_string(), BTreeMap::from([("bw".to_string(), 50.0)])),
                ("t1".to_string(), BTreeMap::from([("bw".to_string(), 80.0)])),
                ("t2".to_string(), BTreeMap::from([("bw".to_string(), 80.0)])),
            ]),
            splittable: true,
            split: Some(SplitSpec {
                min_amount: Some(BTreeMap::from([("bw".to_string(), 25.0)])),
                ..SplitSpec::default()
            }),
            ..UnitSpec::default()
        },
    );

    // Negative check: splitting onto `t0` at frac=0.40 (0.40 * 50 = 20 < 25) is caught as "split".
    let bad_td_less = verify_independent_full(
        &prob_td_less,
        &BTreeMap::new(),
        &BTreeMap::from([(
            "u_td_less".to_string(),
            vec![
                SplitPart {
                    target: "t0".to_string(),
                    fraction: 0.4,
                },
                SplitPart {
                    target: "t1".to_string(),
                    fraction: 0.6,
                },
            ],
        )]),
    );
    assert!(
        bad_td_less.iter().any(|v| v.kind == "split"),
        "expected split min_amount violation on t0, got {bad_td_less:?}"
    );

    for (name, sol) in [
        (
            "greedy",
            GreedyEngine.solve(&prob_td_less, Budget::millis(500)).unwrap(),
        ),
        (
            "local_search",
            LocalSearchEngine
                .solve(&prob_td_less, Budget::millis(500))
                .unwrap(),
        ),
    ] {
        assert_eq!(sol.status, SolveStatus::Feasible, "{name}: {sol:?}");
        let viols =
            verify_independent_full(&prob_td_less, &sol.assignments, &sol.split_assignments);
        assert!(viols.is_empty(), "{name} violations: {viols:?}");
        let parts = sol
            .split_assignments
            .get("u_td_less")
            .expect("expected split across t1 and t2");
        assert!(
            parts.iter().all(|p| p.target != "t0"),
            "{name}: t0 has cap 20 < min_amount 25 and must not be used, got {parts:?}"
        );
    }
}

#[test]
fn elig_groups_do_not_collide_on_escaped_label_values() {
    use balancer::{
        verify_independent, CompiledModel, GoalSpec, LabelValue, LocalSearchEngine,
    };
    use std::collections::BTreeMap;

    // Display formatting of `["a\", \"b"]` vs `["a", "b"]` would collide if elig-group keys used
    // unescaped string formatting. They must resolve to distinct eligibility groups!
    let prob = Problem::builder()
        .target("t_escaped")
        .capacity([("cpu", 10.0)])
        .label("k", "a\", \"b")
        .done()
        .target("t_a")
        .capacity([("cpu", 10.0)])
        .label("k", "a")
        .done()
        .target("t_b")
        .capacity([("cpu", 10.0)])
        .label("k", "b")
        .done()
        .unit("u_escaped")
        .demand([("cpu", 1.0)])
        .require(LabelExpr::one_of("k", vec![LabelValue::from("a\", \"b")]))
        .done()
        .unit("u_pair")
        .demand([("cpu", 1.0)])
        .require(LabelExpr::one_of(
            "k",
            vec![LabelValue::from("a"), LabelValue::from("b")],
        ))
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    let model = CompiledModel::compile(prob.clone()).unwrap();
    let u_esc = model.unit_index["u_escaped"];
    let u_pair = model.unit_index["u_pair"];
    let t_esc = model.target_index["t_escaped"];
    let t_a = model.target_index["t_a"];
    let t_b = model.target_index["t_b"];

    assert_ne!(
        model.unit_elig_group[u_esc], model.unit_elig_group[u_pair],
        "escaped label value collided into the same eligibility group!"
    );
    assert_eq!(model.eligible_targets_for(u_esc), &[t_esc]);
    let mut expected_pair = vec![t_a, t_b];
    expected_pair.sort_unstable();
    assert_eq!(model.eligible_targets_for(u_pair), expected_pair.as_slice());

    // Negative: swapping their targets violates Require for both units.
    let bad = verify_independent(
        &prob,
        &BTreeMap::from([
            ("u_escaped".to_string(), "t_a".to_string()),
            ("u_pair".to_string(), "t_escaped".to_string()),
        ]),
    );
    assert_eq!(
        bad.iter().filter(|v| v.kind == "require").count(),
        2,
        "expected 2 require violations, got {bad:?}"
    );

    // Positive: Greedy, LocalSearch, and Exhaustive all place each unit on its valid targets.
    for (name, sol) in [
        ("greedy", GreedyEngine.solve(&prob, Budget::millis(300)).unwrap()),
        (
            "local_search",
            LocalSearchEngine.solve(&prob, Budget::millis(300)).unwrap(),
        ),
        (
            "exhaustive",
            ExhaustiveEngine.solve(&prob, Budget::millis(300)).unwrap(),
        ),
    ] {
        assert!(
            matches!(sol.status, SolveStatus::Feasible | SolveStatus::Optimal),
            "{name}: {sol:?}"
        );
        assert!(sol.violations.is_empty());
        assert_eq!(sol.assignments["u_escaped"], "t_escaped");
        assert!(matches!(sol.assignments["u_pair"].as_str(), "t_a" | "t_b"));
    }
}

#[test]
fn tiny_capacity_does_not_poison_objective_with_nan() {
    use balancer::{GoalSpec, LocalSearchEngine, PopEngine, Session, UnitSpec};

    // `cap = 1e-200` causes `(1.0 / cap)^2` to overflow `f64` (`f64::INFINITY`), which would
    // produce `0.0 * inf = NaN` if not guarded properly.
    let prob = Problem::builder()
        .target("t_tiny")
        .capacity([("cpu", 1e-200)])
        .done()
        .target("t_normal")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u_zero")
        .demand([("cpu", 0.0)])
        .done()
        .unit("u_small")
        .demand([("cpu", 1e-201)])
        .done()
        .unit("u_normal")
        .demand([("cpu", 2.0)])
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .build();

    for (name, sol) in [
        ("greedy", GreedyEngine.solve(&prob, Budget::millis(300)).unwrap()),
        (
            "local_search",
            LocalSearchEngine.solve(&prob, Budget::millis(300)).unwrap(),
        ),
        (
            "exhaustive",
            ExhaustiveEngine.solve(&prob, Budget::millis(300)).unwrap(),
        ),
        (
            "pop_2",
            PopEngine::with_shards(2)
                .solve(&prob, Budget::millis(300))
                .unwrap(),
        ),
    ] {
        assert!(
            matches!(sol.status, SolveStatus::Feasible | SolveStatus::Optimal),
            "{name} failed on tiny capacity: {sol:?}"
        );
        assert!(
            sol.violations.is_empty(),
            "{name} violations: {:?}",
            sol.violations
        );
        for (&tier, &val) in &sol.objective.tiers {
            assert!(
                val.is_finite(),
                "{name}: objective tier {tier} poisoned with {val}"
            );
        }
    }

    // Session online placement must also remain finite and valid on tiny-capacity fleets.
    let mut session = Session::new(prob, Budget::millis(100)).unwrap();
    let mut dyn_u = UnitSpec::default();
    dyn_u.demand.insert("cpu".to_string(), 1.0);
    assert_eq!(
        session.place_unit("dyn-1", &dyn_u).as_deref(),
        Some("t_normal")
    );
}

#[test]
fn hysteresis_does_not_accept_incomplete_partial_over_complete_initial() {
    use balancer::verifier::verify_and_build_solution_with_splits;
    use balancer::{CompiledModel, DampingSpec, Explanation, GoalSpec, SolveMode, SolveStats};
    use std::collections::BTreeMap;

    // Initial assignment is complete and feasible: u1 (6 CPU) + u2 (2 CPU) on t0 (cap 10).
    // Initial Squares score = (8/10)^2 = 0.64.
    let prob = Problem::builder()
        .mode(SolveMode::Rebalance)
        .target("t0")
        .capacity([("cpu", 10.0)])
        .done()
        .target("t1")
        .capacity([("cpu", 10.0)])
        .done()
        .unit("u1")
        .demand([("cpu", 6.0)])
        .assigned("t0")
        .done()
        .unit("u2")
        .demand([("cpu", 2.0)])
        .assigned("t0")
        .done()
        .capacity_limit("cpu", 1.0)
        .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(0))
        .damping(DampingSpec::new().min_improvement(0.5))
        .build();

    let model = CompiledModel::compile(prob.clone()).unwrap();
    let stats = SolveStats {
        engine: "test".to_string(),
        elapsed_micros: 0,
        evaluations: 0,
    };

    // Negative 1: Incomplete partial candidate that drops `u1` (leaving only `u2` on `t1`:
    // apparent score 0.04, apparent delta 0.60 >= 0.5) must NEVER be accepted as Feasible!
    let sol_partial_big_delta = verify_and_build_solution_with_splits(
        &model,
        BTreeMap::from([("u2".to_string(), "t1".to_string())]),
        BTreeMap::new(),
        false,
        Explanation::default(),
        stats.clone(),
    );
    assert_eq!(sol_partial_big_delta.status, SolveStatus::Partial);
    assert_eq!(sol_partial_big_delta.unassigned, vec!["u1".to_string()]);
    assert!(sol_partial_big_delta.explanation.damping_note.is_none());

    // Negative 2: Incomplete partial candidate that drops `u2` (leaving only `u1` on `t0`:
    // apparent score 0.36, apparent delta 0.28 < 0.5) must ALSO stay Partial and NOT be
    // silently overwritten with initial via hysteresis!
    let sol_partial_small_delta = verify_and_build_solution_with_splits(
        &model,
        BTreeMap::from([("u1".to_string(), "t0".to_string())]),
        BTreeMap::new(),
        false,
        Explanation::default(),
        stats.clone(),
    );
    assert_eq!(sol_partial_small_delta.status, SolveStatus::Partial);
    assert_eq!(sol_partial_small_delta.unassigned, vec!["u2".to_string()]);
    assert!(sol_partial_small_delta.explanation.damping_note.is_none());

    // Positive 1: Complete feasible candidate with small improvement (0.64 -> 0.40, delta 0.24 < 0.5)
    // triggers hysteresis and keeps the initial complete feasible assignment (0 moves).
    let sol_kept = verify_and_build_solution_with_splits(
        &model,
        BTreeMap::from([
            ("u1".to_string(), "t0".to_string()),
            ("u2".to_string(), "t1".to_string()),
        ]),
        BTreeMap::new(),
        false,
        Explanation::default(),
        stats.clone(),
    );
    assert_eq!(sol_kept.status, SolveStatus::Feasible);
    assert!(sol_kept.unassigned.is_empty());
    assert!(sol_kept.moves.is_empty());
    assert!(sol_kept.explanation.damping_note.is_some());
    assert_eq!(sol_kept.assignments["u1"], "t0");
    assert_eq!(sol_kept.assignments["u2"], "t0");

    // Positive 2: Complete feasible candidate with improvement >= min_improvement is accepted.
    let mut prob_low_thresh = prob;
    prob_low_thresh.damping = Some(DampingSpec::new().min_improvement(0.1));
    let model_low = CompiledModel::compile(prob_low_thresh).unwrap();
    let sol_accepted = verify_and_build_solution_with_splits(
        &model_low,
        BTreeMap::from([
            ("u1".to_string(), "t0".to_string()),
            ("u2".to_string(), "t1".to_string()),
        ]),
        BTreeMap::new(),
        false,
        Explanation::default(),
        stats,
    );
    assert_eq!(sol_accepted.status, SolveStatus::Feasible);
    assert!(sol_accepted.explanation.damping_note.is_none());
    assert_eq!(sol_accepted.assignments["u2"], "t1");
    assert_eq!(sol_accepted.moves.len(), 1);
}









