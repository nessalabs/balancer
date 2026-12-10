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
}

