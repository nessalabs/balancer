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
        .balance(0, 1.0, "cpu", BalanceFormula::Squares)
        .build();

    let sol = ExhaustiveEngine.solve(&problem, Budget::default()).unwrap();
    assert_eq!(sol.status, SolveStatus::Optimal);
    assert!(sol.violations.is_empty());
    assert_ne!(sol.assignments["replica-1"], sol.assignments["replica-2"]);
    assert_eq!(sol.assignments["worker-1"], sol.assignments["worker-2"]);
}

#[test]
fn task_property_rules_colocate_mac_issues_on_same_machine_type() {
    use balancer::{LabelValue, UnitExpr};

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
        .balance(0, 1.0, "ram_gb", BalanceFormula::Squares)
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
