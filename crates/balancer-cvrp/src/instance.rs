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
        if !self.dist.is_empty() {
            self.dist[u * self.num_nodes + v]
        } else {
            let (x1, y1) = self.coords[u];
            let (x2, y2) = self.coords[v];
            let dx = x1 - x2;
            let dy = y1 - y2;
            (dx * dx + dy * dy).sqrt().round() as i32
        }
    }

    /// Parses a CVRPLIB `.vrp` file (`EUC_2D` with depot at node 1 -> index 0).
    /// Uses lossy UTF-8 decoding so legacy Latin-1 comment headers (e.g. `Sörensen`) parse cleanly.
    pub fn from_vrp_file(path: &Path, granularity: usize) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let raw = String::from_utf8_lossy(&bytes);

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
        // Keep flat O(N^2) distance table only for small/medium instances (<= 16 MB);
        // larger instances use O(1) on-the-fly Euclidean sqrt to stay O(N) in memory.
        const DENSE_MATRIX_LIMIT: usize = 2048;
        let dist = if n <= DENSE_MATRIX_LIMIT {
            let mut m = vec![0i32; n * n];
            for i in 0..n {
                let (xi, yi) = coords[i];
                for j in (i + 1)..n {
                    let (xj, yj) = coords[j];
                    let dx = xi - xj;
                    let dy = yi - yj;
                    let dij = (dx * dx + dy * dy).sqrt().round() as i32;
                    m[i * n + j] = dij;
                    m[j * n + i] = dij;
                }
            }
            m
        } else {
            Vec::new()
        };

        let (dx0, dy0) = coords[0];
        let mut polar_angle = vec![0.0_f64; n];
        for i in 1..n {
            polar_angle[i] = (coords[i].1 - dy0).atan2(coords[i].0 - dx0);
        }

        let g = granularity.min(n.saturating_sub(2));
        let correlated = if n <= 512 {
            let mut corr = vec![Vec::new(); n];
            let mut buf: Vec<(i32, usize)> = Vec::with_capacity(n);
            for i in 1..n {
                buf.clear();
                for j in 1..n {
                    if i != j {
                        buf.push((dist[i * n + j], j));
                    }
                }
                if g > 0 && g < buf.len() {
                    buf.select_nth_unstable_by_key(g, |&(d, j)| (d, j));
                    buf.truncate(g);
                }
                buf.sort_unstable_by_key(|&(d, j)| (d, j));
                corr[i] = buf.iter().map(|&(_, j)| j).collect();
            }
            corr
        } else {
            build_knn_kdtree(&coords, g)
        };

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

/// Compact static 2D KD-tree node for O(N log N) exact k-nearest neighbor queries.
struct KdNode {
    id: usize,
    x: f64,
    y: f64,
    left: u32,
    right: u32,
    axis: u8,
}

const KD_NONE: u32 = u32::MAX;

fn build_kd_rec(pts: &mut [(usize, f64, f64)], depth: usize, nodes: &mut Vec<KdNode>) -> u32 {
    if pts.is_empty() {
        return KD_NONE;
    }
    let axis = (depth & 1) as u8;
    let mid = pts.len() / 2;
    pts.select_nth_unstable_by(mid, |a, b| {
        let va = if axis == 0 { a.1 } else { a.2 };
        let vb = if axis == 0 { b.1 } else { b.2 };
        va.total_cmp(&vb)
    });
    let (id, x, y) = pts[mid];
    let idx = nodes.len() as u32;
    nodes.push(KdNode {
        id,
        x,
        y,
        left: KD_NONE,
        right: KD_NONE,
        axis,
    });
    let left = build_kd_rec(&mut pts[..mid], depth + 1, nodes);
    let right = build_kd_rec(&mut pts[mid + 1..], depth + 1, nodes);
    nodes[idx as usize].left = left;
    nodes[idx as usize].right = right;
    idx
}

fn build_knn_kdtree(coords: &[(f64, f64)], k: usize) -> Vec<Vec<usize>> {
    let n = coords.len();
    let mut corr = vec![Vec::new(); n];
    if n <= 2 || k == 0 {
        return corr;
    }
    let mut pts: Vec<(usize, f64, f64)> = (1..n).map(|i| (i, coords[i].0, coords[i].1)).collect();
    let mut nodes: Vec<KdNode> = Vec::with_capacity(pts.len());
    let root = build_kd_rec(&mut pts, 0, &mut nodes);

    // Bounded max-heap (stored as small sorted/unsorted vec for tiny k <= 64, using BinaryHeap-like push)
    let mut heap: Vec<(f64, usize)> = Vec::with_capacity(k + 1);
    let mut stack: Vec<(u32, f64)> = Vec::with_capacity(64);

    for i in 1..n {
        let (qx, qy) = coords[i];
        heap.clear();
        let mut worst_d2 = f64::INFINITY;
        stack.clear();
        stack.push((root, 0.0));

        while let Some((ni, min_d2)) = stack.pop() {
            if ni == KD_NONE || min_d2 > worst_d2 {
                continue;
            }
            let node = &nodes[ni as usize];
            if node.id != i {
                let dx = qx - node.x;
                let dy = qy - node.y;
                let d2 = dx * dx + dy * dy;
                if heap.len() < k {
                    heap.push((d2, node.id));
                    if heap.len() == k {
                        // Find max element and move it to index 0 (simple max tracking)
                        let mut max_pos = 0;
                        for p in 1..heap.len() {
                            if heap[p].0 > heap[max_pos].0 {
                                max_pos = p;
                            }
                        }
                        heap.swap(0, max_pos);
                        worst_d2 = heap[0].0;
                    }
                } else if d2 < worst_d2 {
                    heap[0] = (d2, node.id);
                    let mut max_pos = 0;
                    for p in 1..heap.len() {
                        if heap[p].0 > heap[max_pos].0 {
                            max_pos = p;
                        }
                    }
                    heap.swap(0, max_pos);
                    worst_d2 = heap[0].0;
                }
            }

            let diff = if node.axis == 0 {
                qx - node.x
            } else {
                qy - node.y
            };
            let (near, far) = if diff <= 0.0 {
                (node.left, node.right)
            } else {
                (node.right, node.left)
            };
            let diff2 = diff * diff;
            if far != KD_NONE && diff2 <= worst_d2 {
                stack.push((far, diff2));
            }
            if near != KD_NONE {
                stack.push((near, 0.0));
            }
        }

        heap.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        corr[i] = heap.iter().map(|&(_, id)| id).collect();
    }
    corr
}

