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
            group: "pipeline".to_string(),
            scope: None,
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
