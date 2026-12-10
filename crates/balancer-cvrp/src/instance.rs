use std::path::Path;

/// A Capacitated Vehicle Routing Problem (CVRP) instance in CVRPLIB / TSPLIB format.
/// Node `0` is the depot; nodes `1..num_nodes` are customers.
#[derive(Clone, Debug)]
pub struct CvrpInstance {
    pub name: String,
    pub num_nodes: usize,
    pub capacity: i32,
    pub coords: Vec<(f64, f64)>,
    pub demands: Vec<i32>,
    /// Flat `num_nodes * num_nodes` integer Euclidean distance matrix (`round(hypot(dx, dy))`).
    pub dist: Vec<i32>,
    /// Granular neighbor lists: for each customer `u in 1..num_nodes`, up to `granularity`
    /// nearest customers sorted by increasing distance.
    pub correlated: Vec<Vec<usize>>,
    /// Polar angle of each customer around the depot (for sector-overlap pruning in SWAP*).
    pub polar_angle: Vec<f64>,
    pub total_demand: i64,
}

impl CvrpInstance {
    #[inline]
    pub fn num_customers(&self) -> usize {
        self.num_nodes - 1
    }

    #[inline]
    pub fn d(&self, u: usize, v: usize) -> i32 {
        self.dist[u * self.num_nodes + v]
    }

    /// Parses a CVRPLIB `.vrp` file (`EUC_2D` with depot at node 1 -> index 0).
    pub fn from_vrp_file(path: &Path, granularity: usize) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;

        let mut name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cvrp")
            .to_string();
        let mut dimension: usize = 0;
        let mut capacity: i32 = 0;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            Header,
            Coords,
            Demands,
            Depot,
        }
        let mut sec = Section::Header;
        let mut coords: Vec<(f64, f64)> = Vec::new();
        let mut demands: Vec<i32> = Vec::new();
        let mut depot_id: usize = 1;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed == "EOF" {
                continue;
            }
            if trimmed.starts_with("NODE_COORD_SECTION") {
                if dimension == 0 {
                    return Err("DIMENSION missing before NODE_COORD_SECTION".to_string());
                }
                coords = vec![(0.0, 0.0); dimension];
                demands = vec![0; dimension];
                sec = Section::Coords;
                continue;
            }
            if trimmed.starts_with("DEMAND_SECTION") {
                sec = Section::Demands;
                continue;
            }
            if trimmed.starts_with("DEPOT_SECTION") {
                sec = Section::Depot;
                continue;
            }

            match sec {
                Section::Header => {
                    if let Some((k, v)) = trimmed.split_once(':') {
                        let key = k.trim();
                        let val = v.trim();
                        match key {
                            "NAME" => name = val.to_string(),
                            "DIMENSION" => {
                                dimension = val
                                    .parse()
                                    .map_err(|e| format!("bad DIMENSION '{val}': {e}"))?;
                            }
                            "CAPACITY" => {
                                capacity = val
                                    .parse()
                                    .map_err(|e| format!("bad CAPACITY '{val}': {e}"))?;
                            }
                            "EDGE_WEIGHT_TYPE" if val != "EUC_2D" => {
                                return Err(format!("unsupported EDGE_WEIGHT_TYPE: {val}"));
                            }
                            _ => {}
                        }
                    }
                }
                Section::Coords => {
                    let mut parts = trimmed.split_whitespace();
                    let id: usize = parts
                        .next()
                        .ok_or("missing node id")?
                        .parse()
                        .map_err(|e| format!("bad node id: {e}"))?;
                    let x: f64 = parts
                        .next()
                        .ok_or("missing x")?
                        .parse()
                        .map_err(|e| format!("bad x: {e}"))?;
                    let y: f64 = parts
                        .next()
                        .ok_or("missing y")?
                        .parse()
                        .map_err(|e| format!("bad y: {e}"))?;
                    if id == 0 || id > dimension {
                        return Err(format!("node id {id} out of 1..={dimension}"));
                    }
                    coords[id - 1] = (x, y);
                }
                Section::Demands => {
                    let mut parts = trimmed.split_whitespace();
                    let id: usize = parts
                        .next()
                        .ok_or("missing demand node id")?
                        .parse()
                        .map_err(|e| format!("bad demand node id: {e}"))?;
                    let dem: i32 = parts
                        .next()
                        .ok_or("missing demand")?
                        .parse()
                        .map_err(|e| format!("bad demand: {e}"))?;
                    if id == 0 || id > dimension {
                        return Err(format!("demand node id {id} out of 1..={dimension}"));
                    }
                    demands[id - 1] = dem;
                }
                Section::Depot => {
                    let id: i64 = trimmed
                        .split_whitespace()
                        .next()
                        .unwrap_or("-1")
                        .parse()
                        .unwrap_or(-1);
                    if id > 0 {
                        depot_id = id as usize;
                    }
                }
            }
        }

        if dimension < 2 || capacity <= 0 {
            return Err(format!(
                "invalid instance header: dimension={dimension}, capacity={capacity}"
            ));
        }
        if depot_id != 1 {
            coords.swap(0, depot_id - 1);
            demands.swap(0, depot_id - 1);
        }

        let n = dimension;
        let mut dist = vec![0i32; n * n];
        for i in 0..n {
            let (xi, yi) = coords[i];
            for j in (i + 1)..n {
                let (xj, yj) = coords[j];
                let dij = (xi - xj).hypot(yi - yj).round() as i32;
                dist[i * n + j] = dij;
                dist[j * n + i] = dij;
            }
        }

        let (dx0, dy0) = coords[0];
        let mut polar_angle = vec![0.0_f64; n];
        for i in 1..n {
            polar_angle[i] = (coords[i].1 - dy0).atan2(coords[i].0 - dx0);
        }

        let g = granularity.min(n.saturating_sub(2));
        let mut correlated = vec![Vec::new(); n];
        let mut buf: Vec<(i32, usize)> = Vec::with_capacity(n);
        for i in 1..n {
            buf.clear();
            for j in 1..n {
                if i != j {
                    buf.push((dist[i * n + j], j));
                }
            }
            buf.sort_unstable_by_key(|&(d, j)| (d, j));
            correlated[i] = buf.iter().take(g).map(|&(_, j)| j).collect();
        }

        let total_demand: i64 = demands[1..].iter().map(|&d| d as i64).sum();

        Ok(Self {
            name,
            num_nodes: n,
            capacity,
            coords,
            demands,
            dist,
            correlated,
            polar_angle,
            total_demand,
        })
    }

    /// Independent strict CVRP verifier: checks every customer `1..num_nodes` is visited
    /// exactly once, every route's load is `<= capacity`, and recomputes exact integer
    /// EUC_2D tour length directly from raw `(x, y)` coordinates.
    pub fn verify_routes(&self, routes: &[Vec<usize>]) -> Result<i64, String> {
        let n = self.num_nodes;
        let mut seen = vec![false; n];
        let mut total_cost: i64 = 0;

        for (r_idx, route) in routes.iter().enumerate() {
            if route.is_empty() {
                continue;
            }
            let mut load: i32 = 0;
            let mut prev = 0usize;
            for &u in route {
                if u == 0 || u >= n {
                    return Err(format!("route #{r_idx} contains invalid customer {u}"));
                }
                if seen[u] {
                    return Err(format!("customer {u} visited more than once"));
                }
                seen[u] = true;
                load += self.demands[u];
                let (x1, y1) = self.coords[prev];
                let (x2, y2) = self.coords[u];
                total_cost += (x1 - x2).hypot(y1 - y2).round() as i64;
                prev = u;
            }
            if load > self.capacity {
                return Err(format!(
                    "route #{r_idx} exceeds capacity: load {load} > {}",
                    self.capacity
                ));
            }
            let (x1, y1) = self.coords[prev];
            let (x2, y2) = self.coords[0];
            total_cost += (x1 - x2).hypot(y1 - y2).round() as i64;
        }

        for (u, &was_seen) in seen.iter().enumerate().skip(1) {
            if !was_seen {
                return Err(format!("customer {u} was not visited"));
            }
        }
        Ok(total_cost)
    }
}
