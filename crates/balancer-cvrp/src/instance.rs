use std::path::Path;

/// Single Euclidean EUC_2D rounding formula shared by `CvrpInstance::d()`,
/// dense matrix construction, and `CvrpInstance::verify_routes()` to guarantee zero 1-ULP drift.
#[inline]
fn euc_2d(a: (f64, f64), b: (f64, f64)) -> i32 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt().round() as i32
}

/// A Capacitated Vehicle Routing Problem (CVRP) instance in CVRPLIB / TSPLIB format.
/// Node `0` is the depot; nodes `1..num_nodes` are customers.
#[derive(Clone, Debug)]
pub struct CvrpInstance {
    pub name: String,
    pub num_nodes: usize,
    pub capacity: i32,
    pub coords: Vec<(f64, f64)>,
    pub demands: Vec<i32>,
    /// Flat `num_nodes * num_nodes` integer Euclidean distance matrix (`round(sqrt(dx^2 + dy^2))`).
    pub dist: Vec<i32>,
    /// Granular neighbor lists: for each customer `u in 1..num_nodes`, up to `granularity`
    /// nearest customers blending top Euclidean neighbors with Held-Karp 1-tree alpha-nearness.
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
            euc_2d(self.coords[u], self.coords[v])
        }
    }

    /// Parses a CVRPLIB `.vrp` file (`EUC_2D` with depot at node 1 -> index 0).
    /// Uses lossy UTF-8 decoding so legacy Latin-1 comment headers (e.g. `Sörensen`) parse cleanly.
    pub fn from_vrp_file(path: &Path, granularity: usize) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        let raw = String::from_utf8_lossy(&bytes);
        let default_name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("cvrp");
        Self::from_vrp_str(default_name, &raw, granularity)
    }

    /// Parses a CVRPLIB `.vrp` string (`EUC_2D`).
    pub fn from_vrp_str(default_name: &str, raw: &str, granularity: usize) -> Result<Self, String> {
        let mut name = default_name.to_string();
        let mut dimension: usize = 0;
        let mut capacity: i32 = 0;

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Section {
            Header,
            Coords,
            Demands,
            Depot,
            None,
        }
        let mut sec = Section::Header;
        let mut coords: Vec<(f64, f64)> = Vec::new();
        let mut demands: Vec<i32> = Vec::new();
        let mut depot_id: usize = 1;

        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "EOF" {
                break;
            }
            if trimmed.starts_with("NODE_COORD_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before NODE_COORD_SECTION".to_string());
                }
                if coords.len() != dimension {
                    coords = vec![(0.0, 0.0); dimension];
                }
                if demands.len() != dimension {
                    demands = vec![0; dimension];
                }
                sec = Section::Coords;
                continue;
            }
            if trimmed.starts_with("DEMAND_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before DEMAND_SECTION".to_string());
                }
                if coords.len() != dimension {
                    coords = vec![(0.0, 0.0); dimension];
                }
                if demands.len() != dimension {
                    demands = vec![0; dimension];
                }
                sec = Section::Demands;
                continue;
            }
            if trimmed.starts_with("DEPOT_SECTION") {
                if dimension < 2 {
                    return Err("DIMENSION missing before DEPOT_SECTION".to_string());
                }
                sec = Section::Depot;
                continue;
            }
            if trimmed.ends_with("_SECTION") {
                sec = Section::None;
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
                                if dimension < 2 {
                                    return Err(format!("invalid DIMENSION: {dimension}"));
                                }
                                coords = vec![(0.0, 0.0); dimension];
                                demands = vec![0; dimension];
                            }
                            "CAPACITY" => {
                                capacity = val
                                    .parse()
                                    .map_err(|e| format!("bad CAPACITY '{val}': {e}"))?;
                            }
                            "EDGE_WEIGHT_TYPE" if val != "EUC_2D" => {
                                return Err(format!("unsupported EDGE_WEIGHT_TYPE: {val}"));
                            }
                            "DISTANCE" => {
                                return Err(format!(
                                    "unsupported route duration constraint header DISTANCE: {val}"
                                ));
                            }
                            "SERVICE_TIME" => {
                                return Err(format!(
                                    "unsupported service time header SERVICE_TIME: {val}"
                                ));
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
                    for tok in trimmed.split_whitespace() {
                        let id: i64 = tok
                            .parse()
                            .map_err(|e| format!("bad depot id '{tok}': {e}"))?;
                        if id == -1 {
                            sec = Section::None;
                            break;
                        }
                        if id <= 0 || (id as usize) > dimension {
                            return Err(format!("depot id {id} out of 1..={dimension}"));
                        }
                        depot_id = id as usize;
                    }
                }
                Section::None => {}
            }
        }

        if dimension < 2 || capacity <= 0 {
            return Err(format!(
                "invalid instance header: dimension={dimension}, capacity={capacity}"
            ));
        }
        if coords.len() != dimension || demands.len() != dimension {
            return Err(format!(
                "missing coordinate/demand sections for dimension={dimension}"
            ));
        }
        if depot_id == 0 || depot_id > dimension {
            return Err(format!("depot id {depot_id} out of 1..={dimension}"));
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
                for j in (i + 1)..n {
                    let dij = euc_2d(coords[i], coords[j]);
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
        let correlated = build_alpha_nearness(&coords, &dist, g);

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
    /// EUC_2D tour length directly from raw `(x, y)` coordinates using `euc_2d`.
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
                total_cost += euc_2d(self.coords[prev], self.coords[u]) as i64;
                prev = u;
            }
            if load > self.capacity {
                return Err(format!(
                    "route #{r_idx} exceeds capacity: load {load} > {}",
                    self.capacity
                ));
            }
            total_cost += euc_2d(self.coords[prev], self.coords[0]) as i64;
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

#[inline]
fn euc_dist(coords: &[(f64, f64)], dist: &[i32], n: usize, u: usize, v: usize) -> i32 {
    if !dist.is_empty() {
        dist[u * n + v]
    } else {
        euc_2d(coords[u], coords[v])
    }
}

#[derive(Copy, Clone, PartialEq)]
struct OrdF64(f64);
impl Eq for OrdF64 {}
impl PartialOrd for OrdF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for OrdF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Exact MST on `2..n` using dense `dist` matrix (for `n <= 512`, ensures 1-tree base graph on `2..n` is connected).
fn build_emst_dense(dist: &[i32], n: usize) -> Vec<(usize, usize)> {
    if n <= 3 {
        return Vec::new();
    }
    let mut in_tree = vec![false; n];
    let mut min_d = vec![i32::MAX; n];
    let mut parent = vec![0usize; n];
    let mut edges = Vec::with_capacity(n.saturating_sub(3));
    min_d[2] = 0;

    for _ in 2..n {
        let mut u = 0usize;
        let mut best = i32::MAX;
        for i in 2..n {
            if !in_tree[i] && min_d[i] < best {
                best = min_d[i];
                u = i;
            }
        }
        if u == 0 {
            break;
        }
        in_tree[u] = true;
        if parent[u] != 0 {
            edges.push((parent[u], u));
        }
        let row = &dist[u * n..(u + 1) * n];
        for v in 2..n {
            if !in_tree[v] && row[v] < min_d[v] {
                min_d[v] = row[v];
                parent[v] = u;
            }
        }
    }
    edges
}

/// Connects disconnected components of `kNN(k_base)` in O(N log N) via Boruvka + KD-tree with
/// bottom-up `sub_comp` subtree pruning and deterministic tie-breaking `(d2, min(u,v), max(u,v))`.
fn connect_components_kdtree(
    coords: &[(f64, f64)],
    knn: &[Vec<usize>],
) -> Vec<(usize, usize)> {
    let n = coords.len();
    if n <= 2 {
        return Vec::new();
    }

    let mut dsu: Vec<usize> = (0..n).collect();
    fn find(dsu: &mut [usize], mut x: usize) -> usize {
        while dsu[x] != x {
            dsu[x] = dsu[dsu[x]];
            x = dsu[x];
        }
        x
    }

    let mut components = n - 1;
    for (u, nbrs) in knn.iter().enumerate().take(n).skip(1) {
        for &v in nbrs {
            let pu = find(&mut dsu, u);
            let pv = find(&mut dsu, v);
            if pu != pv {
                dsu[pv] = pu;
                components -= 1;
            }
        }
    }
    if components <= 1 {
        return Vec::new();
    }

    let mut pts: Vec<(usize, f64, f64)> = (1..n).map(|i| (i, coords[i].0, coords[i].1)).collect();
    let mut nodes: Vec<KdNode> = Vec::with_capacity(pts.len());
    let root = build_kd_rec(&mut pts, 0, &mut nodes);
    let num_kd = nodes.len();

    let mut post_order: Vec<u32> = Vec::with_capacity(num_kd);
    {
        let mut st = Vec::with_capacity(num_kd);
        st.push(root);
        while let Some(ni) = st.pop() {
            if ni == KD_NONE {
                continue;
            }
            post_order.push(ni);
            let nd = &nodes[ni as usize];
            if nd.left != KD_NONE {
                st.push(nd.left);
            }
            if nd.right != KD_NONE {
                st.push(nd.right);
            }
        }
        post_order.reverse();
    }

    let mut comp = vec![0usize; n];
    let mut sub_comp = vec![0i32; num_kd];
    let mut best_edge: Vec<(f64, usize, usize)> = vec![(f64::INFINITY, usize::MAX, usize::MAX); n];
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut stack: Vec<(u32, f64)> = Vec::with_capacity(64);

    while components > 1 {
        for i in 1..n {
            comp[i] = find(&mut dsu, i);
            best_edge[i] = (f64::INFINITY, usize::MAX, usize::MAX);
        }
        for &ni in &post_order {
            let nd = &nodes[ni as usize];
            let mut sc = comp[nd.id] as i32;
            if nd.left != KD_NONE {
                let lc = sub_comp[nd.left as usize];
                if lc != sc {
                    sc = -1;
                }
            }
            if sc != -1 && nd.right != KD_NONE {
                let rc = sub_comp[nd.right as usize];
                if rc != sc {
                    sc = -1;
                }
            }
            sub_comp[ni as usize] = sc;
        }

        for u in 1..n {
            let cu = comp[u];
            let cu_i32 = cu as i32;
            let (qx, qy) = coords[u];
            let mut best_d2 = best_edge[cu].0;
            let mut best_u = best_edge[cu].1;
            let mut best_v = best_edge[cu].2;

            stack.clear();
            stack.push((root, 0.0));
            while let Some((ni, min_d2)) = stack.pop() {
                if ni == KD_NONE || min_d2 > best_d2 || sub_comp[ni as usize] == cu_i32 {
                    continue;
                }
                let nd = &nodes[ni as usize];
                if comp[nd.id] != cu {
                    let dx = qx - nd.x;
                    let dy = qy - nd.y;
                    let d2 = dx * dx + dy * dy;
                    let (a, b) = if u < nd.id { (u, nd.id) } else { (nd.id, u) };
                    if d2 < best_d2 || (d2 == best_d2 && (a, b) < (best_u, best_v)) {
                        best_d2 = d2;
                        best_u = a;
                        best_v = b;
                    }
                }
                let diff = if nd.axis == 0 { qx - nd.x } else { qy - nd.y };
                let (near, far) = if diff <= 0.0 {
                    (nd.left, nd.right)
                } else {
                    (nd.right, nd.left)
                };
                let diff2 = diff * diff;
                if far != KD_NONE && diff2 <= best_d2 && sub_comp[far as usize] != cu_i32 {
                    stack.push((far, diff2));
                }
                if near != KD_NONE && sub_comp[near as usize] != cu_i32 {
                    stack.push((near, 0.0));
                }
            }
            best_edge[cu] = (best_d2, best_u, best_v);
        }

        let mut merged_any = false;
        for &(d2, u, v) in best_edge.iter().take(n).skip(1) {
            if !d2.is_finite() || u >= n || v >= n {
                continue;
            }
            let pu = find(&mut dsu, u);
            let pv = find(&mut dsu, v);
            if pu != pv {
                dsu[pv] = pu;
                edges.push((u, v));
                components -= 1;
                merged_any = true;
            }
        }
        if !merged_any {
            break;
        }
    }
    edges
}

/// Builds Held-Karp Customer-Graph 1-tree $\alpha$-nearness candidate lists in O((N + M) log N) time:
/// 1. Connected base graph $G_{\text{base}} = \text{kNN}(k_{\text{base}}) \cup \text{bridges}$ on $V_{\text{cust}}$.
/// 2. 18-iteration Held-Karp subgradient ascent on a genuine 1-tree (special node `1` attached
///    via its 2 shortest reduced-cost edges to an MST on `2..n`), so `all_two` is reachable.
/// 3. Exact $\alpha(u, v)$ via Binary-Lifting LCA on `2..n` and 2nd-shortest edge at node `1`.
/// 4. Top-8 Euclidean neighbors in slots `0..8`, blended with the lowest-$\alpha$ Held-Karp
///    bridge candidates in slots `8..g` so `idx < 12` operators see Held-Karp edges.
fn build_alpha_nearness(coords: &[(f64, f64)], dist: &[i32], g: usize) -> Vec<Vec<usize>> {
    build_alpha_nearness_impl(coords, dist, g).0
}

fn build_alpha_nearness_impl(
    coords: &[(f64, f64)],
    dist: &[i32],
    g: usize,
) -> (Vec<Vec<usize>>, bool) {
    let n = coords.len();
    if n <= 2 || g == 0 {
        return (vec![Vec::new(); n], false);
    }
    let m_cust = n - 1;
    if m_cust <= 3 {
        let mut corr = vec![Vec::new(); n];
        for (u, slot) in corr.iter_mut().enumerate().take(n).skip(1) {
            let mut nbrs: Vec<(i32, usize)> = (1..n)
                .filter(|&v| v != u)
                .map(|v| (euc_dist(coords, dist, n, u, v), v))
                .collect();
            nbrs.sort_unstable();
            nbrs.truncate(g);
            *slot = nbrs.into_iter().map(|(_, v)| v).collect();
        }
        return (corr, m_cust == 3);
    }

    // 1. Base graph: kNN(k_base) U inter-cluster bridges
    let k_base = g.max(36).min(m_cust - 1);
    let knn = if n <= 512 {
        let mut corr = vec![Vec::new(); n];
        let mut buf: Vec<(i32, usize)> = Vec::with_capacity(n);
        for (i, slot) in corr.iter_mut().enumerate().take(n).skip(1) {
            buf.clear();
            for j in 1..n {
                if i != j {
                    buf.push((euc_dist(coords, dist, n, i, j), j));
                }
            }
            if k_base < buf.len() {
                buf.select_nth_unstable_by_key(k_base, |&(d, j)| (d, j));
                buf.truncate(k_base);
            }
            buf.sort_unstable_by_key(|&(d, j)| (d, j));
            *slot = buf.iter().map(|&(_, j)| j).collect();
        }
        corr
    } else {
        build_knn_kdtree(coords, k_base)
    };

    let bridges = if n <= 512 && !dist.is_empty() {
        build_emst_dense(dist, n)
    } else {
        connect_components_kdtree(coords, &knn)
    };

    // Symmetrize kNN U bridges into deduplicated adjacency lists.
    let mut adj_raw: Vec<Vec<(usize, i32)>> = vec![Vec::new(); n];
    let mut nn1_sum = 0.0_f64;
    for u in 1..n {
        adj_raw[u].reserve(knn[u].len() + 4);
        if let Some(&v0) = knn[u].first() {
            nn1_sum += euc_dist(coords, dist, n, u, v0) as f64;
        }
        for &v in &knn[u] {
            let d = euc_dist(coords, dist, n, u, v);
            adj_raw[u].push((v, d));
            adj_raw[v].push((u, d));
        }
    }
    for &(u, v) in &bridges {
        let d = euc_dist(coords, dist, n, u, v);
        adj_raw[u].push((v, d));
        adj_raw[v].push((u, d));
    }
    // Deduplicate and build compact CSR.
    let mut csr_head = vec![0usize; n + 1];
    let mut csr_to: Vec<usize> = Vec::new();
    let mut csr_w: Vec<i32> = Vec::new();
    for u in 1..n {
        adj_raw[u].sort_unstable_by_key(|&(v, _)| v);
        adj_raw[u].dedup_by_key(|e| e.0);
        csr_head[u] = csr_to.len();
        for &(v, d) in &adj_raw[u] {
            csr_to.push(v);
            csr_w.push(d);
        }
    }
    csr_head[n] = csr_to.len();

    // 2. Held-Karp 1-tree subgradient ascent (T = 18) on customer degree-2 duals pi[1..n].
    //    Special vertex is node `1`; MST is built on `2..n`, then node `1` attaches via its
    //    2 shortest reduced-cost edges `(1, e1)` and `(1, e2)`.
    let mut pi = vec![0.0_f64; n];
    let mut best_pi = vec![0.0_f64; n];
    let mut best_w = f64::NEG_INFINITY;
    let mut prev_subgrad = vec![0.0_f64; n];
    let mut deg = vec![0i32; n];
    let mut in_tree = vec![false; n];
    let mut key = vec![f64::INFINITY; n];
    let mut tree_parent = vec![0usize; n];
    let mut best_parent = vec![0usize; n];
    let mut best_e1 = 2usize;
    let mut best_e2 = 3usize;
    let mut best_rc2 = f64::INFINITY;
    let mut reached_all_two = false;
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(OrdF64, usize)>> =
        std::collections::BinaryHeap::with_capacity(n * 2);

    let mut step = (nn1_sum / m_cust as f64).max(1.0);
    let mut no_imp = 0usize;

    let run_1tree = |pi: &[f64],
                     in_tree: &mut [bool],
                     key: &mut [f64],
                     tree_parent: &mut [usize],
                     deg: &mut [i32],
                     heap: &mut std::collections::BinaryHeap<
        std::cmp::Reverse<(OrdF64, usize)>,
    >|
     -> (f64, usize, usize, f64) {
        in_tree.fill(false);
        key.fill(f64::INFINITY);
        tree_parent.fill(0);
        deg.fill(0);
        heap.clear();
        // Exclude special vertex 1 from the MST on `2..n`.
        in_tree[1] = true;
        key[2] = 0.0;
        heap.push(std::cmp::Reverse((OrdF64(0.0), 2)));
        let mut mst_rc = 0.0_f64;
        let mut visited = 0usize;
        let target_mst = m_cust - 1;

        loop {
            while let Some(std::cmp::Reverse((OrdF64(ku), u))) = heap.pop() {
                if in_tree[u] {
                    continue;
                }
                in_tree[u] = true;
                visited += 1;
                if tree_parent[u] != 0 {
                    mst_rc += ku;
                    deg[u] += 1;
                    deg[tree_parent[u]] += 1;
                }
                let pu = pi[u];
                for idx in csr_head[u]..csr_head[u + 1] {
                    let v = csr_to[idx];
                    if !in_tree[v] {
                        let rc = csr_w[idx] as f64 + pu + pi[v];
                        if rc < key[v] {
                            key[v] = rc;
                            tree_parent[v] = u;
                            heap.push(std::cmp::Reverse((OrdF64(rc), v)));
                        }
                    }
                }
            }
            if visited >= target_mst {
                break;
            }
            // Rare fallback if removing node 1 disconnected sparse G_base on `2..n`:
            // bridge the first unvisited node to root `2` so the MST spans all of `2..n`.
            let Some(unvis) = (2..n).find(|&v| !in_tree[v]) else {
                break;
            };
            let rc = euc_dist(coords, dist, n, 2, unvis) as f64 + pi[2] + pi[unvis];
            key[unvis] = rc;
            tree_parent[unvis] = 2;
            heap.push(std::cmp::Reverse((OrdF64(rc), unvis)));
        }

        // Attach special vertex `1` via its 2 shortest reduced-cost edges to `2..n`.
        let p1 = pi[1];
        let mut rc1 = f64::INFINITY;
        let mut e1 = 2usize;
        let mut rc2 = f64::INFINITY;
        let mut e2 = 3usize;
        for idx in csr_head[1]..csr_head[2] {
            let v = csr_to[idx];
            if v < 2 {
                continue;
            }
            let rc = csr_w[idx] as f64 + p1 + pi[v];
            if rc < rc1 {
                rc2 = rc1;
                e2 = e1;
                rc1 = rc;
                e1 = v;
            } else if rc < rc2 {
                rc2 = rc;
                e2 = v;
            }
        }
        // Fallback if node 1 somehow had < 2 CSR neighbors (cannot happen when m_cust >= 4).
        if !rc2.is_finite() {
            for (v, &pv) in pi.iter().enumerate().take(n).skip(2) {
                if v == e1 {
                    continue;
                }
                let rc = euc_dist(coords, dist, n, 1, v) as f64 + p1 + pv;
                if rc < rc1 {
                    rc2 = rc1;
                    e2 = e1;
                    rc1 = rc;
                    e1 = v;
                } else if rc < rc2 {
                    rc2 = rc;
                    e2 = v;
                }
            }
        }
        deg[1] += 2;
        deg[e1] += 1;
        deg[e2] += 1;

        let sum_pi: f64 = pi[1..n].iter().sum();
        let w = (mst_rc + rc1 + rc2) - 2.0 * sum_pi;
        (w, e1, e2, rc2)
    };

    for _iter in 0..18 {
        let (w, e1, e2, rc2) = run_1tree(
            &pi,
            &mut in_tree,
            &mut key,
            &mut tree_parent,
            &mut deg,
            &mut heap,
        );
        let mut all_two = true;
        for &d in deg.iter().take(n).skip(1) {
            if d != 2 {
                all_two = false;
                break;
            }
        }
        if w > best_w || (all_two && !reached_all_two) {
            best_w = w;
            best_pi.copy_from_slice(&pi);
            best_parent.copy_from_slice(&tree_parent);
            best_e1 = e1;
            best_e2 = e2;
            best_rc2 = rc2;
            no_imp = 0;
        } else {
            no_imp += 1;
        }

        if all_two {
            reached_all_two = true;
            break;
        }

        let mut mean_pi = 0.0_f64;
        for u in 1..n {
            let sg = (deg[u] - 2) as f64;
            pi[u] += step * (0.7 * sg + 0.3 * prev_subgrad[u]);
            prev_subgrad[u] = sg;
            mean_pi += pi[u];
        }
        mean_pi /= m_cust as f64;
        for p in pi.iter_mut().take(n).skip(1) {
            *p -= mean_pi;
        }
        if no_imp >= 4 {
            step *= 0.5;
            no_imp = 0;
        } else {
            step *= 0.85;
        }
        if step < 1e-4 {
            break;
        }
    }

    // 3. Build Binary-Lifting LCA table on best MST T(pi*) over `2..n` rooted at node 2.
    //    Initialize max_w with NEG_INFINITY because reduced costs can be negative!
    let mut children: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for u in 3..n {
        let p = best_parent[u];
        if p >= 2 {
            let d = euc_dist(coords, dist, n, p, u) as f64 + best_pi[p] + best_pi[u];
            children[p].push((u, d));
        }
    }
    let log_n = (usize::BITS - n.leading_zeros()) as usize;
    let mut up = vec![vec![0usize; n]; log_n];
    let mut max_w = vec![vec![f64::NEG_INFINITY; n]; log_n];
    let mut depth = vec![0usize; n];

    // BFS from root 2 to fill depth, up[0], max_w[0].
    let mut bfs = Vec::with_capacity(n);
    bfs.push(2usize);
    up[0][2] = 2;
    max_w[0][2] = f64::NEG_INFINITY;
    let mut head = 0usize;
    while head < bfs.len() {
        let u = bfs[head];
        head += 1;
        for &(c, w_rc) in &children[u] {
            depth[c] = depth[u] + 1;
            up[0][c] = u;
            max_w[0][c] = w_rc;
            bfs.push(c);
        }
    }
    for k in 1..log_n {
        for u in 2..n {
            let mid = up[k - 1][u];
            up[k][u] = up[k - 1][mid];
            max_w[k][u] = max_w[k - 1][u].max(max_w[k - 1][mid]);
        }
    }

    let lca_max_edge = |mut u: usize, mut v: usize| -> f64 {
        let mut ans = f64::NEG_INFINITY;
        if depth[u] < depth[v] {
            std::mem::swap(&mut u, &mut v);
        }
        let mut diff = depth[u] - depth[v];
        let mut bit = 0usize;
        while diff > 0 {
            if (diff & 1) != 0 {
                ans = ans.max(max_w[bit][u]);
                u = up[bit][u];
            }
            diff >>= 1;
            bit += 1;
        }
        if u == v {
            return ans;
        }
        for k in (0..log_n).rev() {
            if up[k][u] != up[k][v] {
                ans = ans.max(max_w[k][u]).max(max_w[k][v]);
                u = up[k][u];
                v = up[k][v];
            }
        }
        ans.max(max_w[0][u]).max(max_w[0][v])
    };

    // 4. Compute exact 1-tree alpha(u, v) for all edges in G_base.
    //    Keep top-8 Euclidean neighbors in slots `0..8` and blend the lowest-alpha Held-Karp
    //    bridge candidates into slots `8..g` so `idx < 12` operators see Held-Karp edges!
    let mut corr = vec![Vec::new(); n];
    let mut scored: Vec<(f64, i32, usize)> = Vec::with_capacity(k_base * 2 + 8);
    let euc_keep = 8.min(g);
    let mut in_keep = vec![0u32; n];
    let mut keep_stamp = 0u32;

    for u in 1..n {
        keep_stamp = keep_stamp.wrapping_add(1);
        if keep_stamp == 0 {
            in_keep.fill(0);
            keep_stamp = 1;
        }
        let mut out = Vec::with_capacity(g);
        for &v in knn[u].iter().take(euc_keep) {
            in_keep[v] = keep_stamp;
            out.push(v);
        }
        if out.len() < g {
            scored.clear();
            let pu = best_pi[u];
            for idx in csr_head[u]..csr_head[u + 1] {
                let v = csr_to[idx];
                if in_keep[v] == keep_stamp {
                    continue;
                }
                let d = csr_w[idx];
                let alpha = if u == 1 {
                    if v == best_e1 || v == best_e2 {
                        0.0
                    } else {
                        let rc = d as f64 + pu + best_pi[v];
                        (rc - best_rc2).max(0.0)
                    }
                } else if v == 1 {
                    if u == best_e1 || u == best_e2 {
                        0.0
                    } else {
                        let rc = d as f64 + pu + best_pi[1];
                        (rc - best_rc2).max(0.0)
                    }
                } else if best_parent[u] == v || best_parent[v] == u {
                    0.0
                } else {
                    let rc = d as f64 + pu + best_pi[v];
                    let beta = lca_max_edge(u, v);
                    (rc - beta).max(0.0)
                };
                scored.push((alpha, d, v));
            }
            scored.sort_unstable_by(|a, b| {
                a.0.total_cmp(&b.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            let rem = g - out.len();
            for &(_, _, v) in scored.iter().take(rem) {
                out.push(v);
            }
        }
        corr[u] = out;
    }
    (corr, reached_all_two)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parser_depot_section_not_corrupted_by_trailing_section() {
        let vrp = "\
NAME : trailing-display
TYPE : CVRP
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 10 0
3 0 10
4 10 10
DEMAND_SECTION
1 0
2 3
3 4
4 5
DEPOT_SECTION
1
-1
DISPLAY_DATA_SECTION
1 0 0
2 10 0
3 0 10
4 10 10
EOF
";
        let inst = CvrpInstance::from_vrp_str("trailing", vrp, 10).expect("must parse");
        assert_eq!(inst.coords[0], (0.0, 0.0));
        assert_eq!(inst.demands, vec![0, 3, 4, 5]);
        assert_eq!(inst.total_demand, 12);
    }

    #[test]
    fn parser_rejects_distance_and_service_time_headers() {
        let vrp_dist = "\
NAME : dur-test
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
DISTANCE : 50
NODE_COORD_SECTION
1 0 0
2 5 0
3 0 5
DEMAND_SECTION
1 0
2 2
3 2
DEPOT_SECTION
1
-1
EOF
";
        let err = CvrpInstance::from_vrp_str("dur", vrp_dist, 10).unwrap_err();
        assert!(err.contains("DISTANCE"), "unexpected error: {err}");

        let vrp_svc = vrp_dist.replace("DISTANCE : 50", "SERVICE_TIME : 5");
        let err2 = CvrpInstance::from_vrp_str("svc", &vrp_svc, 10).unwrap_err();
        assert!(err2.contains("SERVICE_TIME"), "unexpected error: {err2}");
    }

    #[test]
    fn parser_allows_demand_section_before_node_coord_section() {
        let vrp = "\
NAME : demand-first
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 20
DEMAND_SECTION
1 0
2 7
3 8
4 5
NODE_COORD_SECTION
1 0 0
2 1 0
3 2 0
4 3 0
DEPOT_SECTION
1
-1
EOF
";
        let inst = CvrpInstance::from_vrp_str("demand-first", vrp, 10).expect("must parse");
        assert_eq!(inst.demands, vec![0, 7, 8, 5]);
        assert_eq!(inst.coords[3], (3.0, 0.0));
        assert_eq!(inst.total_demand, 20);
    }

    #[test]
    fn parser_rejects_out_of_bounds_depot_id() {
        let vrp = "\
NAME : bad-depot
DIMENSION : 3
EDGE_WEIGHT_TYPE : EUC_2D
CAPACITY : 10
NODE_COORD_SECTION
1 0 0
2 1 0
3 2 0
DEMAND_SECTION
1 0
2 1
3 1
DEPOT_SECTION
99
-1
EOF
";
        let err = CvrpInstance::from_vrp_str("bad-depot", vrp, 10).unwrap_err();
        assert!(err.contains("depot id"), "unexpected error: {err}");
    }

    #[test]
    fn held_karp_one_tree_reaches_all_two_and_blends_bridges_in_top_12() {
        // 1. Simple regular 12-gon cycle of customers around depot (0, 0):
        //    A genuine 1-tree immediately has deg[u] == 2 for every customer!
        let m = 12usize;
        let mut coords = vec![(0.0, 0.0)];
        for i in 0..m {
            let ang = (i as f64) * std::f64::consts::TAU / (m as f64);
            coords.push((100.0 * ang.cos(), 100.0 * ang.sin()));
        }
        let n = coords.len();
        let mut dist = vec![0i32; n * n];
        for i in 0..n {
            for j in 0..n {
                dist[i * n + j] = euc_2d(coords[i], coords[j]);
            }
        }
        let (_corr, reached_all_two) = build_alpha_nearness_impl(&coords, &dist, 12);
        assert!(
            reached_all_two,
            "Held-Karp 1-tree must reach all_two (a real tour) on a simple geometric cycle"
        );

        // 2. Two tight clusters of 10 customers separated by a wide gap:
        //    For any cluster-A boundary node, its 9 nearest Euclidean neighbors are ALL inside
        //    cluster A, while the inter-cluster 1-tree bridge (alpha == 0) is further than the
        //    9th Euclidean neighbor. With top-8 Euclidean + Held-Karp in slots 8..g, the bridge
        //    must appear inside the first 12 neighbors (slots 8..12)!
        let mut cl_coords = vec![(0.0, 0.0)];
        // Cluster A: nodes 1..=10 tightly packed near (-200, 0), node 10 is rightmost at (-190, 0)
        for i in 0..9 {
            cl_coords.push((-200.0 - (i as f64), (i % 3) as f64));
        }
        cl_coords.push((-190.0, 0.0)); // node 10 (cluster A bridge endpoint)
        // Cluster B: nodes 11..=20 tightly packed near (+200, 0), node 11 is leftmost at (+190, 0)
        cl_coords.push((190.0, 0.0)); // node 11 (cluster B bridge endpoint)
        for i in 0..9 {
            cl_coords.push((200.0 + (i as f64), (i % 3) as f64));
        }
        let cn = cl_coords.len();
        let mut cdist = vec![0i32; cn * cn];
        for i in 0..cn {
            for j in 0..cn {
                cdist[i * cn + j] = euc_2d(cl_coords[i], cl_coords[j]);
            }
        }
        let (cl_corr, _) = build_alpha_nearness_impl(&cl_coords, &cdist, 15);
        // Node 10 has 9 closer Euclidean neighbors (1..=9), so pure kNN puts node 11 at rank >= 9.
        // With top-8 Euclidean + alpha=0 bridge in slots 8..12, at least one cluster-B node
        // (specifically node 11) must appear in cl_corr[10][8..12]!
        let top12 = &cl_corr[10][..12.min(cl_corr[10].len())];
        assert!(
            top12.iter().any(|&v| v >= 11),
            "Expected inter-cluster Held-Karp bridge in top-12 neighbors of node 10, got {top12:?}"
        );
    }
}

