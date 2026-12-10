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



