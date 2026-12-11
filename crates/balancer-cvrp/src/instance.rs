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

#[inline]
fn euc_dist(coords: &[(f64, f64)], dist: &[i32], n: usize, u: usize, v: usize) -> i32 {
    if !dist.is_empty() {
        dist[u * n + v]
    } else {
        let (x1, y1) = coords[u];
        let (x2, y2) = coords[v];
        let dx = x1 - x2;
        let dy = y1 - y2;
        (dx * dx + dy * dy).sqrt().round() as i32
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

/// Exact MST on `1..n` using dense `dist` matrix (for `n <= 512`, handles non-Euclidean tests).
fn build_emst_dense(dist: &[i32], n: usize) -> Vec<(usize, usize)> {
    let mut in_tree = vec![false; n];
    let mut min_d = vec![i32::MAX; n];
    let mut parent = vec![0usize; n];
    let mut edges = Vec::with_capacity(n.saturating_sub(2));
    min_d[1] = 0;

    for _ in 1..n {
        let mut u = 0usize;
        let mut best = i32::MAX;
        for i in 1..n {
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
        for v in 1..n {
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

/// Builds Held-Karp Customer-Graph $\alpha$-nearness candidate lists in O((N + M) log N) time:
/// 1. Connected base graph $G_{\text{base}} = \text{kNN}(k_{\text{base}}) \cup \text{bridges}$ on $V_{\text{cust}}$.
/// 2. 18-iteration Held-Karp subgradient ascent on customer degree-2 duals $\pi_u$.
/// 3. Exact $\alpha(u, v) = \max(0, \tilde{c}_{uv}(\pi^*) - \beta_T(u, v))$ via Binary-Lifting LCA.
/// 4. Top-`g` neighbors per customer ordered by $(\alpha(u, v), d(u, v), v)$.
fn build_alpha_nearness(coords: &[(f64, f64)], dist: &[i32], g: usize) -> Vec<Vec<usize>> {
    let n = coords.len();
    if n <= 2 || g == 0 {
        return vec![Vec::new(); n];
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
        return corr;
    }

    // 1. Base graph: kNN(k_base) U inter-cluster bridges
    let k_base = g.max(36).min(m_cust - 1);
    let knn = if n <= 512 {
        let mut corr = vec![Vec::new(); n];
        let mut buf: Vec<(i32, usize)> = Vec::with_capacity(n);
        for i in 1..n {
            buf.clear();
            for j in 1..n {
                if i != j {
                    buf.push((dist[i * n + j], j));
                }
            }
            if k_base < buf.len() {
                buf.select_nth_unstable_by_key(k_base, |&(d, j)| (d, j));
                buf.truncate(k_base);
            }
            buf.sort_unstable_by_key(|&(d, j)| (d, j));
            corr[i] = buf.iter().map(|&(_, j)| j).collect();
        }
        corr
    } else {
        build_knn_kdtree(coords, k_base)
    };

    let bridges = if n <= 512 {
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

    // 2. Held-Karp subgradient ascent (T = 18) on customer degree-2 duals pi[1..n].
    let mut pi = vec![0.0_f64; n];
    let mut best_pi = vec![0.0_f64; n];
    let mut best_w = f64::NEG_INFINITY;
    let mut prev_subgrad = vec![0.0_f64; n];
    let mut deg = vec![0i32; n];
    let mut in_tree = vec![false; n];
    let mut key = vec![f64::INFINITY; n];
    let mut tree_parent = vec![0usize; n];
    let mut best_parent = vec![0usize; n];
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(OrdF64, usize)>> =
        std::collections::BinaryHeap::with_capacity(n * 2);

    let mut step = (nn1_sum / m_cust as f64).max(1.0);
    let mut no_imp = 0usize;

    let run_prim = |pi: &[f64],
                    in_tree: &mut [bool],
                    key: &mut [f64],
                    tree_parent: &mut [usize],
                    deg: &mut [i32],
                    heap: &mut std::collections::BinaryHeap<std::cmp::Reverse<(OrdF64, usize)>>|
     -> f64 {
        in_tree.fill(false);
        key.fill(f64::INFINITY);
        tree_parent.fill(0);
        deg.fill(0);
        heap.clear();
        key[1] = 0.0;
        heap.push(std::cmp::Reverse((OrdF64(0.0), 1)));
        let mut mst_rc = 0.0_f64;

        while let Some(std::cmp::Reverse((OrdF64(ku), u))) = heap.pop() {
            if in_tree[u] {
                continue;
            }
            in_tree[u] = true;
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
        let sum_pi: f64 = pi[1..n].iter().sum();
        mst_rc - 2.0 * sum_pi
    };

    for _iter in 0..18 {
        let w = run_prim(&pi, &mut in_tree, &mut key, &mut tree_parent, &mut deg, &mut heap);
        if w > best_w {
            best_w = w;
            best_pi.copy_from_slice(&pi);
            best_parent.copy_from_slice(&tree_parent);
            no_imp = 0;
        } else {
            no_imp += 1;
        }

        let mut all_two = true;
        let mut mean_pi = 0.0_f64;
        for u in 1..n {
            let sg = (deg[u] - 2) as f64;
            if deg[u] != 2 {
                all_two = false;
            }
            pi[u] += step * (0.7 * sg + 0.3 * prev_subgrad[u]);
            prev_subgrad[u] = sg;
            mean_pi += pi[u];
        }
        mean_pi /= m_cust as f64;
        for p in pi.iter_mut().take(n).skip(1) {
            *p -= mean_pi;
        }
        if all_two {
            break;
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

    // 3. Build Binary-Lifting LCA table on best MST T(pi*) rooted at node 1.
    //    Initialize max_w with NEG_INFINITY because reduced costs can be negative!
    let mut children: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    for u in 2..n {
        let p = best_parent[u];
        if p != 0 {
            let d = euc_dist(coords, dist, n, p, u) as f64 + best_pi[p] + best_pi[u];
            children[p].push((u, d));
        }
    }
    let log_n = (usize::BITS - n.leading_zeros()) as usize;
    let mut up = vec![vec![0usize; n]; log_n];
    let mut max_w = vec![vec![f64::NEG_INFINITY; n]; log_n];
    let mut depth = vec![0usize; n];

    // BFS from root 1 to fill depth, up[0], max_w[0].
    let mut bfs = Vec::with_capacity(n);
    bfs.push(1usize);
    up[0][1] = 1;
    max_w[0][1] = f64::NEG_INFINITY;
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
        for u in 1..n {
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

    // 4. Compute exact alpha(u, v) for all edges in G_base.
    //    Preserve top-16 Euclidean neighbors first (tight spatial locality for ruin & SWAP*),
    //    then fill remaining slots 16..g with the lowest-alpha Held-Karp bridge candidates.
    let mut corr = vec![Vec::new(); n];
    let mut scored: Vec<(f64, i32, usize)> = Vec::with_capacity(k_base * 2 + 8);
    let euc_keep = 16.min(g);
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
                let alpha = if best_parent[u] == v || best_parent[v] == u {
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
    corr
}

