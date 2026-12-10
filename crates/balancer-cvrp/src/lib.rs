pub mod hgs;
pub mod instance;
pub mod local_search;
pub mod split;

pub use hgs::{solve_cvrp, CvrpSolution, HgsConfig};
pub use instance::CvrpInstance;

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
}

