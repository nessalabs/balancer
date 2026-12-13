pub mod hgs;
pub mod ils;
pub mod instance;
pub mod local_search;
pub mod split;
pub mod vrptw;

pub use hgs::{solve_cvrp, CvrpSolution, HgsConfig};
pub use ils::solve_cvrp_ils;
pub use instance::CvrpInstance;
pub use vrptw::{solve_vrptw, TimeWarpSeq, VrptwConfig, VrptwInstance, VrptwSolution};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn small_cvrp_solves_and_passes_strict_verifier() {
        // 1 depot at (0,0), 4 customers in two symmetric clusters:
        // Cluster A: (10,0) and (12,0), demand 6 each (cap=12 -> 1 route, cost 10+2+12=24)
        // Cluster B: (-10,0) and (-12,0), demand 6 each (cap=12 -> 1 route, cost 10+2+12=24)
        // Optimal total cost = 48.
        let coords: Vec<(f64, f64)> = vec![
            (0.0, 0.0),
            (10.0, 0.0),
            (12.0, 0.0),
            (-10.0, 0.0),
            (-12.0, 0.0),
        ];
        let demands = vec![0, 6, 6, 6, 6];
        let n = coords.len();
        let mut dist = vec![0i32; n * n];
        for i in 0..n {
            for j in 0..n {
                dist[i * n + j] = (coords[i].0 - coords[j].0)
                    .hypot(coords[i].1 - coords[j].1)
                    .round() as i32;
            }
        }
        let mut correlated = vec![Vec::new(); n];
        for (i, slot) in correlated.iter_mut().enumerate().skip(1) {
            *slot = (1..n).filter(|&j| j != i).collect();
        }
        let polar_angle = coords
            .iter()
            .map(|&(x, y)| y.atan2(x))
            .collect::<Vec<_>>();
        let inst = CvrpInstance {
            name: "tiny-2cluster".to_string(),
            num_nodes: n,
            capacity: 12,
            coords,
            demands,
            dist,
            correlated,
            polar_angle,
            total_demand: 24,
        };
        let sol = solve_cvrp(
            &inst,
            &HgsConfig {
                time_limit: Duration::from_millis(50),
                ..HgsConfig::default()
            },
        );
        let verified = inst.verify_routes(&sol.routes).expect("valid routes");
        assert_eq!(verified, 48);
        assert_eq!(sol.cost, 48);
        assert_eq!(sol.routes.len(), 2);
    }

    #[test]
    fn small_asymmetric_vrptw_solves_and_passes_strict_verifier() {
        // Depot 0 (tw 0..100), Customer 1 (tw 10..20, svc 5), Customer 2 (tw 30..45, svc 5).
        // Asymmetric travel: 0->1=10, 1->2=10, 2->0=10 (total 30), while reverse 0->2=10, 2->1=10 violates tw!
        let n = 3;
        let travel = vec![
            0, 10, 15, // from 0
            12, 0, 10, // from 1
            10, 25, 0, // from 2
        ];
        let inst = VrptwInstance {
            name: "tiny-asym-vrptw".to_string(),
            num_nodes: n,
            capacity: 20,
            travel,
            coords: vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
            demands: vec![0, 5, 5],
            service_time: vec![0, 5, 5],
            ready_time: vec![0, 10, 30],
            due_time: vec![100, 20, 45],
            correlated: vec![vec![], vec![2], vec![1]],
            polar_angle: vec![0.0, 0.0, 0.0],
            total_demand: 10,
        };
        let sol = solve_vrptw(
            &inst,
            &VrptwConfig {
                time_limit: Duration::from_millis(50),
                ..VrptwConfig::default()
            },
        );
        let verified = inst.verify_routes(&sol.routes).expect("valid VRPTW routes");
        assert_eq!(verified, 30);
        assert_eq!(sol.cost, 30);
        assert_eq!(sol.routes, vec![vec![1, 2]]);
    }

    #[test]
    fn localized_ils_solves_and_passes_strict_verifier() {
        // 40 customers in 4 spatial clusters, using empty `dist` to exercise O(N) on-the-fly sqrt.
        let mut coords = vec![(0.0, 0.0)];
        let mut demands = vec![0i32];
        let centers = [(50.0, 50.0), (-50.0, 50.0), (-50.0, -50.0), (50.0, -50.0)];
        for &(cx, cy) in &centers {
            for k in 0..10 {
                coords.push((cx + (k as f64) * 1.5, cy + ((k % 3) as f64) * 1.5));
                demands.push(5);
            }
        }
        let n = coords.len();
        let mut correlated = vec![Vec::new(); n];
        for i in 1..n {
            let mut nbrs: Vec<(i32, usize)> = (1..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let dx = coords[i].0 - coords[j].0;
                    let dy = coords[i].1 - coords[j].1;
                    ((dx * dx + dy * dy).sqrt().round() as i32, j)
                })
                .collect();
            nbrs.sort_unstable();
            correlated[i] = nbrs.into_iter().take(15).map(|(_, j)| j).collect();
        }
        let polar_angle = coords.iter().map(|&(x, y)| y.atan2(x)).collect();
        let inst = CvrpInstance {
            name: "ils-4cluster".to_string(),
            num_nodes: n,
            capacity: 50,
            coords,
            demands,
            dist: Vec::new(), // forces O(N) on-the-fly distance calculation
            correlated,
            polar_angle,
            total_demand: 200,
        };
        let sol = solve_cvrp_ils(
            &inst,
            &HgsConfig {
                time_limit: Duration::from_millis(80),
                ..HgsConfig::default()
            },
        );
        let verified = inst.verify_routes(&sol.routes).expect("valid ILS routes");
        assert_eq!(verified, sol.cost);
        assert_eq!(sol.routes.len(), 4);
    }

    fn build_cvrp_instance(
        name: &str,
        capacity: i32,
        coords: Vec<(f64, f64)>,
        demands: Vec<i32>,
    ) -> CvrpInstance {
        let n = coords.len();
        let mut correlated = vec![Vec::new(); n];
        for (i, slot) in correlated.iter_mut().enumerate().skip(1) {
            let mut nbrs: Vec<(i64, usize)> = (1..n)
                .filter(|&j| j != i)
                .map(|j| (CvrpInstance::euc_dist_i64(coords[i], coords[j]), j))
                .collect();
            nbrs.sort_unstable();
            *slot = nbrs.into_iter().map(|(_, j)| j).collect();
        }
        let polar_angle = if n > 0 {
            let (dx0, dy0) = coords[0];
            coords
                .iter()
                .map(|&(x, y)| (y - dy0).atan2(x - dx0))
                .collect()
        } else {
            Vec::new()
        };
        let total_demand: i64 = demands.iter().skip(1).map(|&d| d as i64).sum();
        CvrpInstance {
            name: name.to_string(),
            num_nodes: n,
            capacity,
            coords,
            demands,
            dist: Vec::new(),
            correlated,
            polar_angle,
            total_demand,
        }
    }

    #[test]
    fn cvrp_verify_routes_rejects_missing_and_duplicate_customers() {
        let inst = build_cvrp_instance(
            "neg-verify-cvrp",
            20,
            vec![(0.0, 0.0), (5.0, 0.0), (10.0, 0.0), (15.0, 0.0)],
            vec![0, 5, 5, 5],
        );
        assert!(inst.verify_routes(&[vec![1, 2, 3]]).is_ok());

        // Missing customer 3.
        let err_missing = inst.verify_routes(&[vec![1, 2]]).unwrap_err();
        assert!(err_missing.contains("not visited"), "got: {err_missing}");

        // Duplicate customer 2.
        let err_dup = inst.verify_routes(&[vec![1, 2], vec![2, 3]]).unwrap_err();
        assert!(err_dup.contains("more than once"), "got: {err_dup}");

        // Invalid node id 0 inside route.
        let err_depot = inst.verify_routes(&[vec![0, 1, 2, 3]]).unwrap_err();
        assert!(err_depot.contains("invalid customer"), "got: {err_depot}");
    }

    #[test]
    fn cvrp_verify_routes_rejects_capacity_overflow_and_i32_wraparound() {
        // Two customers with demand 1_500_000_000 each on a vehicle of capacity 2_000_000_000:
        // in 32-bit signed arithmetic 1_500_000_000 + 1_500_000_000 wraps negative; verifier must
        // accumulate in i64 and reject.
        let inst = build_cvrp_instance(
            "i32-wrap-cap",
            2_000_000_000,
            vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
            vec![0, 1_500_000_000, 1_500_000_000],
        );
        let err = inst.verify_routes(&[vec![1, 2]]).unwrap_err();
        assert!(err.contains("exceeds capacity"), "got: {err}");

        // Two separate routes are strictly feasible.
        let ok = inst.verify_routes(&[vec![1], vec![2]]).expect("valid split");
        assert_eq!(ok, 60);
    }

    #[test]
    fn vrptw_verify_routes_rejects_time_window_violations() {
        let inst = VrptwInstance {
            name: "neg-vrptw".to_string(),
            num_nodes: 3,
            capacity: 20,
            travel: vec![
                0, 10, 15, // from 0
                10, 0, 10, // from 1
                10, 25, 0, // from 2
            ],
            coords: vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
            demands: vec![0, 5, 5],
            service_time: vec![0, 5, 5],
            ready_time: vec![0, 10, 30],
            due_time: vec![50, 20, 45],
            correlated: vec![vec![], vec![2], vec![1]],
            polar_angle: vec![0.0, 0.0, 0.0],
            total_demand: 10,
        };
        // Feasible route [1, 2]: depart 0 -> arrive 1 at 10, depart 15 -> arrive 2 at max(25, 30)=30,
        // depart 35 -> return depot at 45 <= 50.
        assert_eq!(inst.verify_routes(&[vec![1, 2]]).unwrap(), 30);

        // Reversed order [2, 1]: arrive 2 at 30, depart 35 -> arrive 1 at 60 > due 20.
        let err_late = inst.verify_routes(&[vec![2, 1]]).unwrap_err();
        assert!(err_late.contains("late at node 1"), "got: {err_late}");

        // Tightening depot due_time to 44 makes depot return (45) infeasible.
        let mut tight_depot = inst.clone();
        tight_depot.due_time[0] = 44;
        let err_depot = tight_depot.verify_routes(&[vec![1, 2]]).unwrap_err();
        assert!(err_depot.contains("returns late to depot"), "got: {err_depot}");
    }

    #[test]
    fn vrptw_depot_service_time_parity_between_time_warp_seq_and_verifier() {
        // Non-zero depot service_time[0] = 10: departure from depot is at ready[0] + service[0] = 10.
        // Travel 0->1 = 5 -> earliest arrival at customer 1 is 15.
        let make_inst = |due1: i32| VrptwInstance {
            name: "depot-svc-parity".to_string(),
            num_nodes: 2,
            capacity: 10,
            travel: vec![0, 5, 5, 0],
            coords: vec![(0.0, 0.0), (5.0, 0.0)],
            demands: vec![0, 5],
            service_time: vec![10, 4],
            ready_time: vec![0, 0],
            due_time: vec![100, due1],
            correlated: vec![vec![], vec![]],
            polar_angle: vec![0.0, 0.0],
            total_demand: 5,
        };

        // Exact boundary due1 = 15: both TimeWarpSeq and verify_routes must report feasible (tw == 0).
        let ok_inst = make_inst(15);
        let dep = TimeWarpSeq::single(&ok_inst, 0);
        let c1 = TimeWarpSeq::single(&ok_inst, 1);
        let closed_ok = TimeWarpSeq::concat(&ok_inst, TimeWarpSeq::concat(&ok_inst, dep, c1), dep);
        assert_eq!(closed_ok.tw, 0);
        assert_eq!(ok_inst.verify_routes(&[vec![1]]).unwrap(), 10);

        // One unit too tight (due1 = 14): both TimeWarpSeq (tw == 1) and verify_routes must reject.
        let bad_inst = make_inst(14);
        let dep_b = TimeWarpSeq::single(&bad_inst, 0);
        let c1_b = TimeWarpSeq::single(&bad_inst, 1);
        let closed_bad =
            TimeWarpSeq::concat(&bad_inst, TimeWarpSeq::concat(&bad_inst, dep_b, c1_b), dep_b);
        assert_eq!(closed_bad.tw, 1);
        assert!(bad_inst.verify_routes(&[vec![1]]).is_err());
    }

    #[test]
    fn cvrp_parser_rejects_distance_and_service_time_headers() {
        let base = "\
NAME : test-unsupported
TYPE : CVRP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
";
        let tail = "\
NODE_COORD_SECTION
1 0 0
2 10 0
3 20 0
DEMAND_SECTION
1 0
2 5
3 5
DEPOT_SECTION
1
-1
EOF
";
        let with_distance = format!("{base}DISTANCE : 100\n{tail}");
        let err_dist = CvrpInstance::from_vrp_str("d", &with_distance, 10).unwrap_err();
        assert!(err_dist.contains("DISTANCE"), "got: {err_dist}");

        let with_service = format!("{base}SERVICE_TIME : 10\n{tail}");
        let err_svc = CvrpInstance::from_vrp_str("s", &with_service, 10).unwrap_err();
        assert!(err_svc.contains("SERVICE_TIME"), "got: {err_svc}");
    }

    #[test]
    fn cvrp_parser_accepts_reordered_demand_before_coords_and_rejects_bad_depot() {
        let reordered = "\
NAME : reordered-cvrp
TYPE : CVRP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 15
DEMAND_SECTION
1 0
2 7
3 8
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 8
DEPOT_SECTION
1
-1
EOF
";
        let inst = CvrpInstance::from_vrp_str("reordered", reordered, 10)
            .expect("DEMAND_SECTION before NODE_COORD_SECTION must parse cleanly");
        assert_eq!(inst.num_nodes, 3);
        assert_eq!(inst.demands, vec![0, 7, 8]);
        assert_eq!(inst.d_i64(0, 1), 5);
        assert_eq!(inst.d_i64(0, 2), 10);

        let bad_depot = "\
NAME : bad-depot
TYPE : CVRP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 15
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 8
DEMAND_SECTION
1 0
2 7
3 8
DEPOT_SECTION
99
-1
EOF
";
        let err_depot = CvrpInstance::from_vrp_str("bad-depot", bad_depot, 10).unwrap_err();
        assert!(err_depot.contains("depot id"), "got: {err_depot}");
    }

    #[test]
    fn cvrp_parser_rejects_missing_and_duplicate_nodes_in_sections() {
        // Negative 1: DIMENSION 3 with only 2 coordinate & demand rows must fail instead of
        // fabricating node 3 at (0, 0) with demand 0.
        let missing_both = "\
DIMENSION : 3
CAPACITY : 1
NODE_COORD_SECTION
1 0 0
2 1 0
DEMAND_SECTION
1 0
2 1
DEPOT_SECTION
1
-1
EOF
";
        let err = CvrpInstance::from_vrp_str("missing", missing_both, 2).unwrap_err();
        assert!(err.contains("missing node 3"), "got: {err}");

        // Negative 2: Complete coords but missing node 3 in DEMAND_SECTION.
        let missing_demand = "\
DIMENSION : 3
CAPACITY : 5
NODE_COORD_SECTION
1 0 0
2 1 0
3 2 0
DEMAND_SECTION
1 0
2 1
DEPOT_SECTION
1
-1
EOF
";
        let err_dem = CvrpInstance::from_vrp_str("missing-dem", missing_demand, 2).unwrap_err();
        assert!(err_dem.contains("DEMAND_SECTION"), "got: {err_dem}");

        // Negative 3: Duplicate node in NODE_COORD_SECTION.
        let dup_coord = "\
DIMENSION : 2
CAPACITY : 5
NODE_COORD_SECTION
1 0 0
1 1 1
2 2 0
DEMAND_SECTION
1 0
2 1
DEPOT_SECTION
1
-1
EOF
";
        let err_dup = CvrpInstance::from_vrp_str("dup-coord", dup_coord, 2).unwrap_err();
        assert!(err_dup.contains("duplicate coordinate"), "got: {err_dup}");

        // Negative 4: Duplicate node in DEMAND_SECTION.
        let dup_dem = "\
DIMENSION : 2
CAPACITY : 5
NODE_COORD_SECTION
1 0 0
2 2 0
DEMAND_SECTION
1 0
2 1
2 3
DEPOT_SECTION
1
-1
EOF
";
        let err_dup_dem = CvrpInstance::from_vrp_str("dup-dem", dup_dem, 2).unwrap_err();
        assert!(err_dup_dem.contains("duplicate demand"), "got: {err_dup_dem}");

        // Positive: Complete 3-node instance parses and verifies cleanly.
        let complete = "\
DIMENSION : 3
CAPACITY : 5
NODE_COORD_SECTION
1 0 0
2 3 4
3 6 8
DEMAND_SECTION
1 0
2 2
3 3
DEPOT_SECTION
1
-1
EOF
";
        let inst = CvrpInstance::from_vrp_str("complete", complete, 2).unwrap();
        assert_eq!(inst.num_nodes, 3);
        assert_eq!(inst.verify_routes(&[vec![1, 2]]).unwrap(), 20);
    }

    #[test]
    fn vrptw_parser_accepts_reordered_sections_and_rejects_bad_depot() {
        let reordered = "\
NAME : reordered-vrptw
DIMENSION : 2
CAPACITY : 10
DEMAND_SECTION
1 0
2 4
TIME_WINDOW_SECTION
1 0 100
2 5 50
SERVICE_TIME_SECTION
1 0
2 3
NODE_COORD_SECTION
1 0 0
2 10 0
EDGE_WEIGHT_SECTION
0 10
10 0
DEPOT_SECTION
1
-1
EOF
";
        let inst = VrptwInstance::from_ortec_str("reordered", reordered, 10)
            .expect("reordered VRPTW sections must parse cleanly");
        assert_eq!(inst.num_nodes, 2);
        assert_eq!(inst.demands, vec![0, 4]);
        assert_eq!(inst.verify_routes(&[vec![1]]).unwrap(), 20);

        let bad_depot = reordered.replace("DEPOT_SECTION\n1\n-1", "DEPOT_SECTION\n5\n-1");
        let err = VrptwInstance::from_ortec_str("bad-depot", &bad_depot, 10).unwrap_err();
        assert!(err.contains("depot id"), "got: {err}");
    }

    #[test]
    fn solvers_handle_degenerate_and_infeasible_edge_cases_without_panics() {
        let cfg = HgsConfig {
            time_limit: Duration::from_millis(20),
            ..HgsConfig::default()
        };

        // N = 0
        let n0 = build_cvrp_instance("n0", 10, Vec::new(), Vec::new());
        for sol in [solve_cvrp(&n0, &cfg), solve_cvrp_ils(&n0, &cfg)] {
            assert_eq!(sol.cost, 0);
            assert!(sol.routes.is_empty());
        }

        // N = 1 (depot only)
        let n1 = build_cvrp_instance("n1", 10, vec![(0.0, 0.0)], vec![0]);
        for sol in [solve_cvrp(&n1, &cfg), solve_cvrp_ils(&n1, &cfg)] {
            assert_eq!(sol.cost, 0);
            assert!(sol.routes.is_empty());
            assert_eq!(n1.verify_routes(&sol.routes).unwrap(), 0);
        }

        // capacity = 0
        let cap0 = build_cvrp_instance(
            "cap0",
            0,
            vec![(0.0, 0.0), (10.0, 0.0)],
            vec![0, 5],
        );
        for sol in [solve_cvrp(&cap0, &cfg), solve_cvrp_ils(&cap0, &cfg)] {
            assert_eq!(sol.cost, i64::MAX);
            assert!(sol.routes.is_empty());
        }

        // demand > capacity (infeasible)
        let over = build_cvrp_instance(
            "demand-gt-cap",
            10,
            vec![(0.0, 0.0), (10.0, 0.0), (20.0, 0.0)],
            vec![0, 5, 11],
        );
        for sol in [solve_cvrp(&over, &cfg), solve_cvrp_ils(&over, &cfg)] {
            assert_eq!(sol.cost, i64::MAX);
            assert!(sol.routes.is_empty());
        }
    }

    #[test]
    fn ils_handles_small_n_and_use_swap_star_flag() {
        // Exercises N = 2 (m = 1) and N = 5 (m = 4 < 17) where omega_min <= omega_max must hold,
        // and both use_swap_star = true and false.
        let n2 = build_cvrp_instance("n2", 10, vec![(0.0, 0.0), (7.0, 0.0)], vec![0, 5]);
        let n5 = build_cvrp_instance(
            "n5",
            12,
            vec![
                (0.0, 0.0),
                (10.0, 0.0),
                (12.0, 0.0),
                (-10.0, 0.0),
                (-12.0, 0.0),
            ],
            vec![0, 6, 6, 6, 6],
        );
        for use_ss in [true, false] {
            let cfg = HgsConfig {
                time_limit: Duration::from_millis(30),
                use_swap_star: use_ss,
                ..HgsConfig::default()
            };
            let s2 = solve_cvrp_ils(&n2, &cfg);
            assert_eq!(n2.verify_routes(&s2.routes).unwrap(), 14);
            assert_eq!(s2.cost, 14);

            let s5 = solve_cvrp_ils(&n5, &cfg);
            let v5 = n5.verify_routes(&s5.routes).expect("valid small-N ILS routes");
            assert_eq!(v5, s5.cost);
            assert_eq!(v5, 48);
        }
    }

    #[test]
    fn solvers_handle_large_1e9_coordinates_with_exact_verifier_parity() {
        // Pairwise distances reach ~2e9, requiring overflow-safe i64 distance accumulation across
        // both solve_cvrp (which routes large-distance instances to i64 ILS) and solve_cvrp_ils.
        let inst = build_cvrp_instance(
            "large-1e9-coords",
            12,
            vec![
                (0.0, 0.0),
                (1_000_000_000.0, 0.0),
                (1_000_000_100.0, 0.0),
                (-1_000_000_000.0, 0.0),
                (-1_000_000_100.0, 0.0),
            ],
            vec![0, 6, 6, 6, 6],
        );
        assert!(inst.has_large_distances());
        let cfg = HgsConfig {
            time_limit: Duration::from_millis(40),
            ..HgsConfig::default()
        };
        let expected_opt = 4_000_000_400i64;
        for sol in [solve_cvrp(&inst, &cfg), solve_cvrp_ils(&inst, &cfg)] {
            let verified = inst
                .verify_routes(&sol.routes)
                .expect("large-coord solution must verify");
            assert_eq!(sol.cost, verified);
            assert_eq!(verified, expected_opt);
        }
    }

    #[test]
    fn ils_handles_large_i32_demands_without_load_wraparound() {
        let inst = build_cvrp_instance(
            "large-i32-demands",
            2_000_000_000,
            vec![(0.0, 0.0), (10.0, 0.0), (11.0, 0.0)],
            vec![0, 1_500_000_000, 1_500_000_000],
        );
        let sol = solve_cvrp_ils(
            &inst,
            &HgsConfig {
                time_limit: Duration::from_millis(30),
                ..HgsConfig::default()
            },
        );
        let verified = inst.verify_routes(&sol.routes).expect("no i32 wraparound");
        assert_eq!(sol.cost, verified);
        assert_eq!(sol.routes.len(), 2);
    }

    #[test]
    fn broken_pairs_is_symmetric_and_distinguishes_partitions() {
        let a = vec![vec![1, 2]];
        let b = vec![vec![1], vec![2]];

        // CVRP undirected broken-pairs distance.
        let d_cvrp_ab = crate::hgs::cvrp_broken_pairs_routes(3, &a, &b);
        let d_cvrp_ba = crate::hgs::cvrp_broken_pairs_routes(3, &b, &a);
        assert!((d_cvrp_ab - d_cvrp_ba).abs() < 1e-12);
        assert!(d_cvrp_ab > 0.0, "[[1,2]] vs [[1],[2]] must have >0 distance");
        assert_eq!(crate::hgs::cvrp_broken_pairs_routes(3, &a, &a), 0.0);
        // Undirected CVRP treats route reversal as identical.
        assert_eq!(
            crate::hgs::cvrp_broken_pairs_routes(4, &[vec![1, 2, 3]], &[vec![3, 2, 1]]),
            0.0
        );

        // VRPTW directed broken-pairs distance.
        let d_tw_ab = crate::vrptw::vrptw_broken_pairs_routes(3, &a, &b);
        let d_tw_ba = crate::vrptw::vrptw_broken_pairs_routes(3, &b, &a);
        assert!((d_tw_ab - d_tw_ba).abs() < 1e-12);
        assert!(d_tw_ab > 0.0, "[[1,2]] vs [[1],[2]] must have >0 distance");
        assert_eq!(crate::vrptw::vrptw_broken_pairs_routes(3, &a, &a), 0.0);
        // Directed VRPTW distinguishes reversal symmetrically.
        let d_rev_1 =
            crate::vrptw::vrptw_broken_pairs_routes(4, &[vec![1, 2, 3]], &[vec![3, 2, 1]]);
        let d_rev_2 =
            crate::vrptw::vrptw_broken_pairs_routes(4, &[vec![3, 2, 1]], &[vec![1, 2, 3]]);
        assert!((d_rev_1 - d_rev_2).abs() < 1e-12);
        assert!(d_rev_1 > 0.0);
    }

    #[test]
    fn vrptw_swap_star_improves_two_capacity_full_routes() {
        // Two routes at exact capacity 10/10: Route 0 = [1, 2], Route 1 = [4, 3].
        // Because both routes are full, single relocates incur +pen_cap overload.
        // In-place swap [1, 3] + [4, 2] costs 130 + 240 = 370, whereas SWAP* re-inserts
        // 3 BEFORE 1 ([3, 1], cost 35) and 2 BEFORE 4 ([2, 4], cost 110) for total 145.
        let n = 5;
        let mut travel = vec![100i32; n * n];
        for i in 0..n {
            travel[i * n + i] = 0;
        }
        let mut set = |u: usize, v: usize, w: i32| {
            travel[u * n + v] = w;
        };
        // Original routes:
        // R0 = [1, 2]: 0->1 (20) + 1->2 (100) + 2->0 (100) = 220
        // R1 = [4, 3]: 0->4 (100) + 4->3 (100) + 3->0 (20) = 220 -> total 440
        set(0, 1, 20);
        set(1, 2, 100);
        set(2, 0, 100);
        set(0, 4, 100);
        set(4, 3, 100);
        set(3, 0, 20);
        // Optimal SWAP* routes:
        // [3, 1]: 0->3 (5) + 3->1 (10) + 1->0 (20) = 35
        // [2, 4]: 0->2 (50) + 2->4 (10) + 4->0 (50) = 110 -> total 145
        set(0, 3, 5);
        set(3, 1, 10);
        set(1, 0, 20);
        set(0, 2, 50);
        set(2, 4, 10);
        set(4, 0, 50);
        // Make in-place [1, 3] and [4, 2] expensive too:
        set(1, 3, 90);
        set(4, 2, 90);

        let inst = VrptwInstance {
            name: "vrptw-swap-star-full".to_string(),
            num_nodes: n,
            capacity: 10,
            travel,
            // Overlapping polar angles so sector overlap passes.
            coords: vec![
                (0.0, 0.0),
                (10.0, 1.0),
                (10.0, 2.0),
                (10.0, 3.0),
                (10.0, 4.0),
            ],
            demands: vec![0, 5, 5, 5, 5],
            service_time: vec![0, 0, 0, 0, 0],
            ready_time: vec![0, 15, 0, 0, 0],
            due_time: vec![500, 200, 500, 250, 500],
            correlated: vec![vec![], vec![2, 3, 4], vec![1, 3, 4], vec![1, 2, 4], vec![1, 2, 3]],
            polar_angle: vec![0.0, 0.1, 0.2, 0.3, 0.4],
            total_demand: 20,
        };

        let mut routes = vec![vec![1, 2], vec![4, 3]];
        let before = inst.verify_routes(&routes).expect("initial routes feasible");
        assert_eq!(before, 440);

        // Use large pen_cap = 10_000.0 to ensure full routes don't trigger phantom overload penalties.
        let improved = crate::vrptw::run_vrptw_swap_star_once(&inst, &mut routes, 10_000.0, 10_000.0);
        assert!(improved, "VRPTW SWAP* must find improving swap on full routes");
        let after = inst.verify_routes(&routes).expect("post-SWAP* routes feasible");
        assert!(after < before, "expected cost < {before}, got {after}");
        assert_eq!(after, 145);
        assert_eq!(routes, vec![vec![3, 1], vec![2, 4]]);
    }

    #[test]
    fn ils_two_step_ejection_never_worsens_cost_when_w_equals_nv() {
        // Counterexample specifically targeting the 2-step ejection chain when ejected node w == nv:
        // R0 = [1 (p), 2 (u)], R1 = [3 (v), 4 (w = nv)], R2 = [5 (z)], capacity = 10.
        // Relocating u (d=5) after v on full R1 (load=10) triggers ejection of w (d=6) -> R2 (load=4).
        // Double-subtracting d(v, w) previously computed delta = -24 while true cost rose 651 -> 803.
        let coords = vec![
            (0.0, 0.0),     // 0: depot
            (100.0, 100.0), // 1: p in R0
            (100.0, 10.0),  // 2: u in R0
            (10.0, 0.0),    // 3: v in R1
            (110.0, 0.0),   // 4: w = nv in R1
            (-50.0, 0.0),   // 5: z in R2
        ];
        let demands = vec![0, 4, 5, 4, 6, 4];
        let mut inst = build_cvrp_instance("ejection-w-eq-nv", 10, coords, demands);
        // Restrict correlated lists so ONLY the u -> after v / eject w -> after z candidate exists.
        inst.correlated = vec![
            vec![],
            vec![2],
            vec![3], // u only checks v
            vec![4],
            vec![5], // w only checks z
            vec![4],
        ];

        let init_routes = vec![vec![1, 2], vec![3, 4], vec![5]];
        let before = inst.verify_routes(&init_routes).expect("initial feasible");
        assert_eq!(before, 651);

        let (after_cost, after_routes) =
            crate::ils::run_ils_local_search_once(&inst, &init_routes, &[2]);
        let verified = inst
            .verify_routes(&after_routes)
            .expect("post-LS routes must remain strictly feasible");
        assert_eq!(after_cost, verified);
        assert!(
            after_cost <= before,
            "hill-climbing LS must never worsen cost: before={before}, after={after_cost}"
        );
    }

    #[test]
    fn from_vrp_str_alpha_nearness_and_solve_on_25_and_60_customers() {
        for &n_cust in &[25usize, 60usize] {
            let dim = n_cust + 1;
            let mut raw = format!(
                "NAME : alpha-n{n_cust}\nTYPE : CVRP\nDIMENSION : {dim}\nEDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 30\nNODE_COORD_SECTION\n1 0 0\n"
            );
            // Place customers in 5 spatial clusters to exercise EMST bridges, Held-Karp 1-tree
            // subgradient ascent, and binary-lifting LCA alpha-nearness blending.
            let centers = [
                (100.0, 100.0),
                (-100.0, 100.0),
                (-100.0, -100.0),
                (100.0, -100.0),
                (0.0, 140.0),
            ];
            for i in 0..n_cust {
                let (cx, cy) = centers[i % centers.len()];
                let k = (i / centers.len()) as f64;
                let x = cx + (k * 3.0) - 9.0;
                let y = cy + ((i % 4) as f64) * 2.5;
                raw.push_str(&format!("{} {:.1} {:.1}\n", i + 2, x, y));
            }
            raw.push_str("DEMAND_SECTION\n1 0\n");
            for i in 0..n_cust {
                raw.push_str(&format!("{} {}\n", i + 2, 3 + (i % 7)));
            }
            raw.push_str("DEPOT_SECTION\n1\n-1\nEOF\n");

            let gran = 20usize;
            let inst = CvrpInstance::from_vrp_str("alpha", &raw, gran)
                .expect("from_vrp_str must parse and build alpha-nearness cleanly");
            assert_eq!(inst.num_customers(), n_cust);
            assert_eq!(inst.correlated.len(), dim);
            for (u, nbrs) in inst.correlated.iter().enumerate().take(dim).skip(1) {
                assert_eq!(nbrs.len(), gran, "expected {gran} neighbors for node {u}");
                let mut seen = std::collections::HashSet::with_capacity(gran);
                for &v in nbrs {
                    assert!(v >= 1 && v < dim && v != u, "invalid neighbor {v} for {u}");
                    assert!(seen.insert(v), "duplicate neighbor {v} for {u}");
                }
            }

            let sol = solve_cvrp(
                &inst,
                &HgsConfig {
                    time_limit: Duration::from_millis(80),
                    ..HgsConfig::default()
                },
            );
            let verified = inst
                .verify_routes(&sol.routes)
                .expect("alpha-nearness HGS solution must verify");
            assert_eq!(sol.cost, verified);
            assert!(verified > 0);
        }
    }

    #[test]
    fn hgs_solve_cvrp_handles_large_i32_demands_without_overflow_and_guards_short_demands() {
        // N < 300 with small coords so solve_cvrp takes the HGS + LocalSearch path (not ILS).
        // Two 1_500_000_000 demands sum to 3_000_000_000 > capacity 2_000_000_000, which wraps
        // negative in i32; HGS LocalSearch must accumulate in i64 and keep them separate, while
        // pairing 1_500_000_000 + 500_000_000 = 2_000_000_000 feasibly.
        let inst = build_cvrp_instance(
            "hgs-large-i32-demands",
            2_000_000_000,
            vec![
                (0.0, 0.0),
                (10.0, 0.0),
                (11.0, 0.0),
                (12.0, 0.0),
                (-10.0, 0.0),
                (-11.0, 0.0),
            ],
            vec![
                0,
                1_500_000_000,
                1_500_000_000,
                500_000_000,
                1_500_000_000,
                500_000_000,
            ],
        );
        assert!(inst.num_customers() < 300);
        assert!(!inst.has_large_distances());
        let sol = solve_cvrp(
            &inst,
            &HgsConfig {
                time_limit: Duration::from_millis(50),
                ..HgsConfig::default()
            },
        );
        let verified = inst
            .verify_routes(&sol.routes)
            .expect("HGS must not wrap i32 route loads");
        assert_eq!(sol.cost, verified);
        assert!(sol.routes.len() >= 3);

        // Guard malformed truncated demands vector without panicking.
        let mut bad_cvrp = inst.clone();
        bad_cvrp.demands.truncate(2);
        let bad_sol = solve_cvrp(
            &bad_cvrp,
            &HgsConfig {
                time_limit: Duration::from_millis(20),
                ..HgsConfig::default()
            },
        );
        assert_eq!(bad_sol.cost, i64::MAX);
        assert!(bad_sol.routes.is_empty());

        let bad_vrptw = VrptwInstance {
            name: "short-demands".to_string(),
            num_nodes: 3,
            capacity: 10,
            travel: vec![0; 9],
            coords: vec![(0.0, 0.0); 3],
            demands: vec![0],
            service_time: vec![0; 3],
            ready_time: vec![0; 3],
            due_time: vec![100; 3],
            correlated: vec![vec![]; 3],
            polar_angle: vec![0.0; 3],
            total_demand: 0,
        };
        let bad_tw_sol = solve_vrptw(
            &bad_vrptw,
            &VrptwConfig {
                time_limit: Duration::from_millis(20),
                ..VrptwConfig::default()
            },
        );
        assert_eq!(bad_tw_sol.cost, i64::MAX);
        assert!(bad_tw_sol.routes.is_empty());
    }

    #[test]
    fn hgs_solve_cvrp_1e8_coordinate_span_with_unit_capacity_is_feasible() {
        // Max span is ~2e8 <= i32::MAX / 8 (~2.68e8), so solve_cvrp uses HGS (not ILS).
        // With capacity = 1 and huge round-trip distance ~2e8, unscaled pen_cap ceilings
        // previously destroyed feasibility and returned i64::MAX.
        let inst = build_cvrp_instance(
            "hgs-1e8-span-cap1",
            1,
            vec![
                (0.0, 0.0),
                (100_000_000.0, 0.0),
                (100_000_010.0, 0.0),
                (100_000_020.0, 0.0),
                (-100_000_000.0, 0.0),
                (-100_000_010.0, 0.0),
                (-100_000_020.0, 0.0),
            ],
            vec![0, 1, 1, 1, 1, 1, 1],
        );
        assert!(inst.num_customers() < 300);
        assert!(!inst.has_large_distances());
        let sol = solve_cvrp(
            &inst,
            &HgsConfig {
                time_limit: Duration::from_millis(50),
                ..HgsConfig::default()
            },
        );
        assert_ne!(sol.cost, i64::MAX, "HGS must return a feasible solution");
        let verified = inst
            .verify_routes(&sol.routes)
            .expect("1e8-span HGS routes must verify");
        assert_eq!(sol.cost, verified);
        assert_eq!(sol.routes.len(), 6);
        assert_eq!(verified, 1_200_000_120);
    }

    #[test]
    fn vrptw_handles_large_travel_times_and_negative_ready_times_without_i32_overflow() {
        // t(0, u) + t(u, 0) = 3_000_000_000 (> i32::MAX) and
        // due_time[u] - ready_time[u] = 3_000_000_000 (> i32::MAX).
        let n = 5;
        let mut travel = vec![1_500_000_000i32; n * n];
        for i in 0..n {
            travel[i * n + i] = 0;
        }
        // Make short inter-customer links inside pairs (1->2) and (3->4).
        travel[n + 2] = 100;
        travel[3 * n + 4] = 100;

        let inst = VrptwInstance {
            name: "vrptw-large-travel-neg-ready".to_string(),
            num_nodes: n,
            capacity: 2,
            travel,
            coords: vec![
                (0.0, 0.0),
                (10.0, 1.0),
                (11.0, 1.0),
                (-10.0, 1.0),
                (-11.0, 1.0),
            ],
            demands: vec![0, 1, 1, 1, 1],
            service_time: vec![0, 10, 10, 10, 10],
            ready_time: vec![
                -2_000_000_000,
                -1_500_000_000,
                -1_500_000_000,
                -1_500_000_000,
                -1_500_000_000,
            ],
            due_time: vec![
                2_000_000_000,
                1_500_000_000,
                1_500_000_000,
                1_500_000_000,
                1_500_000_000,
            ],
            correlated: vec![
                vec![],
                vec![2, 3, 4],
                vec![1, 3, 4],
                vec![4, 1, 2],
                vec![3, 1, 2],
            ],
            polar_angle: vec![0.0, 0.1, 0.1, 3.0, 3.0],
            total_demand: 4,
        };

        let sol = solve_vrptw(
            &inst,
            &VrptwConfig {
                time_limit: Duration::from_millis(60),
                ..VrptwConfig::default()
            },
        );
        assert_ne!(sol.cost, i64::MAX, "VRPTW must find a feasible solution");
        let verified = inst
            .verify_routes(&sol.routes)
            .expect("large-travel negative-ready VRPTW solution must verify");
        assert_eq!(sol.cost, verified);
    }

    #[test]
    fn from_vrp_str_rejects_extreme_overflow_coordinate_spans() {
        let extreme = "\
NAME : extreme-span
TYPE : CVRP
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 200000000000000000 0
3 10 0
DEMAND_SECTION
1 0
2 5
3 5
DEPOT_SECTION
1
-1
EOF
";
        let err = CvrpInstance::from_vrp_str("extreme", extreme, 10)
            .expect_err("2e17 span must be rejected to prevent i64 tour overflow");
        assert!(err.contains("coordinate span"), "got: {err}");
    }
}


