# balancer

A generic, pluggable assignment and placement solver written in Rust, with a companion CVRP/VRPTW routing crate (`balancer-cvrp`).

Describe your placement problem once — in **YAML** (human-readable + JSON Schema) or via the **Rust Builder API** — and swap solver engines without changing the problem specification.

## Quickstart

```bash
# Solve an example YAML with candidate-by-candidate explanations
cargo run -p balancer-cli -- solve examples/os_specialization.yaml --explain
cargo run -p balancer-cli -- solve examples/task_property_rules.yaml --explain
cargo run -p balancer-cli -- solve examples/consistent_damped.yaml --explain
cargo run -p balancer-cli -- solve examples/mac_quota_priority.yaml --explain

# Benchmark compile + solve throughput up to 100,000 units x 2,000 targets (add --large for 500k x 5k)
cargo run --release -p balancer-cli -- bench --shards 4

# Generate and solve synthetic scenarios
cargo run -p balancer-cli -- gen os-specialization --solve --explain
cargo run -p balancer-cli -- gen consistent-damped --solve --explain
cargo run -p balancer-cli -- gen last-resort-idle --solve
cargo run -p balancer-cli -- gen last-resort-spillover --solve
cargo run -p balancer-cli -- gen device-drain --solve --explain
cargo run -p balancer-cli -- gen random --seed 7 --targets 5 --units 8 --solve --engine exhaustive

# Validate a YAML spec (fails fast on typos / unknown fields)
cargo run -p balancer-cli -- validate examples/os_specialization.yaml

# Export JSON Schema for agents and editors
cargo run -p balancer-cli -- schema
```

## Rust API Example

```rust
use balancer::{
    BalanceFormula, Budget, DampingSpec, GoalSpec, GreedyEngine, LabelExpr, Problem, Solver,
};

let problem = Problem::builder()
    .target("linux-a")
        .capacity([("cpu", 16.0), ("ram_gb", 64.0)])
        .label("os", "linux")
        .done()
    .target("win-box")
        .capacity([("cpu", 12.0), ("ram_gb", 32.0)])
        .label("os", "windows")
        .done()
    .target("cloud-fallback")
        .capacity([("cpu", 32.0), ("ram_gb", 128.0)])
        .label("os", "linux")
        .last_resort()
        .done()
    .unit("generic-thread")
        .demand([("cpu", 2.0), ("ram_gb", 4.0)])
        .label("project", "nessa-agent")
        .done()
    .unit("win-only-thread")
        .demand([("cpu", 4.0), ("ram_gb", 8.0)])
        .require(LabelExpr::eq("os", "windows"))
        .done()
    .capacity_limit("cpu", 0.90)
    .max_churn(Some(2), Some(1))
    .goal(GoalSpec::last_resort().priority(0))
    .goal(GoalSpec::reserve_specialized("os", "windows", 50.0).priority(1))
    .goal(GoalSpec::consistent_hash("label.project").priority(2).weight(10.0))
    .goal(GoalSpec::balance("cpu", BalanceFormula::Squares).priority(3).weight(1.0))
    .damping(DampingSpec::new().move_penalty(0.25).min_improvement(0.15))
    .build();

let solution = GreedyEngine.solve(&problem, Budget::default())?;
println!("status={:?} assignments={:?}", solution.status, solution.assignments);
```

## Engines, Presets & Continual Sessions

Every assignment engine in `crates/balancer` implements `balancer::Solver` (100% safe Rust, zero `unsafe`):
- **`GreedyEngine`**: Fast constructive placement with Priority-first + MRV ordering, $O(D)$ incremental scoring, budget-checked placement loops, churn-budget benefit-ranked rebalancing (`MaxChurn`), and lazy candidate-by-candidate explanations.
- **`LocalSearchEngine`**: Incremental 1-move, 2-swap, LAHC, and LNS with Phase A0/A/A1 feasibility and 1-hop ejection repair, smoothed proximal-entropic dual-field warm-starting for pure `FixedCost` / `Affinity` + unscoped `Capacity` problems, shifted-LSE homotopy + pessimistic-estimator rounding for `PeakQuotaUtilization`, and best-improvement move selection under `MaxChurn`.
- **`SolverPreset`**: Curated defaults (`BalancedStable`, `FastPlace`, `TightPack` with 3-way cycle swaps + 2-for-1 swaps, and `DrainSafely`).
- **`PopEngine`**: Multi-core capability-stratified sharding (`rayon`) for large fleets (10k–500k units), with linear-scan fallback on zero-copy shards and automatic fallback to `LocalSearchEngine` when cross-shard constraints (`Spread`, `Colocate`, `Depend`, scoped `Capacity`, scoped `MaxDistinctGroups`, pre-placed hard `Quota`, or tight `MaxChurn`) are present.
- **`ExhaustiveEngine`**: Exact depth-first enumeration solver for small atomic problems and differential-fuzzing oracle (rejects splittable units with `SolveError::Unsupported`, enforces `Depend` scope requirements, and accounts for multi-tier `damping.min_improvement`).
- **`Session`**: Stateful in-memory continual placement for live servers, enforcing online constraints (`Capacity` including scoped and `transient`, `Drain`, `Require`, hard/soft `Quota`, `Spread` per-target/per-scope, `MaxDistinctGroups`, `Colocate`, `Depend` including removal safety, `target_demand`) and scoring `LastResort`, `ReserveSpecialized`, `Balance(Squares | Concentrate)`, `SoftCapacity`, `ResourceRatio`, `Pack`, `FixedCost`, `Affinity`, `ConsistentHash`, and `QuotaOverage`, with full-scan fallback when a sampled window on `M > 256` targets finds no fit. (Batch-only features such as `splittable`, `MaxChurn`, `Spread::min_scopes`, and global `PeakQuotaUtilization` remain batch-solver features.)

`crates/balancer-cvrp` is a standalone, zero-dependency companion CVRP/VRPTW crate (HGS + SWAP* for `N < 300`, Undo-log ILS + dirty-frontier LS + Held-Karp 1-tree α-nearness for `N >= 300`, and asymmetric VRPTW with `TimeWarpSeq`) that shares the workspace for routing benchmarks and does not depend on `crates/balancer`.

## Benchmarks (Reproducible from This Repo)

All numbers in the synthetic tables below were measured in `--release` on a 2-core Intel Xeon @ 2.30 GHz Linux VM (`5.0 s` solver budget per run) using the commands listed under [Reproducing Benchmarks](#reproducing-benchmarks). Constraints are verified independently from the raw `Problem` via `verify_independent_full`; **`wall_ms` includes independent verification**, while `solver_ms` is solver-only time (excluding `compile_ms` and verification).

### Synthetic Fleet Scale, Constrained 2D & Online Streaming (`balancer-cli`)

Unconstrained fleet (`random_fleet`, collinear `ram = 2 * cpu`, ~83% CPU slack, no cross-unit constraints) plus a constrained 2D workload (`[2d]`, uncorrelated CPU/RAM demands at ~90% utilization with `Affinity`, hard `Quota`, and `Spread`):

| Scale (`N × M`) | `compile_ms` | Engine | `solver_ms` | `wall_ms` (incl. verify) | Placed / Status | Objective (`obj`) |
|---|---:|---|---:|---:|---|---|
| `500 × 64` | 1.02 ms | `greedy` | 2.20 ms | 3.05 ms | 500 / 500 `Feasible` | `t1=6870.0, t3=42.7` |
| `500 × 64` | 1.02 ms | `local_search` | 812.05 ms | 813.04 ms | 500 / 500 `Feasible` | `t1=2930.0, t3=42.0` |
| `500 × 64` | 1.02 ms | `pop` (`--shards 4`) | 1.31 ms | 2.40 ms | 500 / 500 `Feasible` | `t1=6575.0, t3=43.4` |
| `500 × 64 [2d]` | 2.20 ms | `greedy` | 4.52 ms | 6.08 ms | 462 / 500 `Partial` | `t0=-2427.0, t1=95.1` |
| `500 × 64 [2d]` | 2.20 ms | `local_search` | 2,553.72 ms | 2,555.34 ms | 500 / 500 `Feasible` | `t0=-2709.0, t1=97.3` |
| `500 × 64 [2d]` | 2.20 ms | `pop` (`--shards 4`, fallback) | 2,488.26 ms | 2,489.82 ms | 500 / 500 `Feasible` | `t0=-2709.0, t1=97.3` |
| `10,000 × 500` | 23.26 ms | `greedy` | 278.34 ms | 307.89 ms | 10,000 / 10,000 `Feasible` | `t1=136830.0, t3=407.2` |
| `10,000 × 500` | 23.26 ms | `local_search` | 5,004.86 ms | 5,033.90 ms | 10,000 / 10,000 `Feasible` | `t1=67815.0, t3=397.2` |
| `10,000 × 500` | 23.26 ms | `pop` (`--shards 4`) | 20.00 ms | 50.62 ms | 10,000 / 10,000 `Feasible` | `t1=138175.0, t3=409.4` |
| `10,000 × 500 [2d]` | 210.86 ms | `local_search` | 5,004.42 ms | 5,056.65 ms | 9,301 / 10,000 `Partial` | `t0=-50171.0, t1=775.5` |
| `100,000 × 2,000` | 232.31 ms | `greedy` | 1,396.85 ms | 1,777.31 ms | 100,000 / 100,000 `Feasible` | `t1=1382370.0, t3=1656.9` |
| `100,000 × 2,000` | 232.31 ms | `local_search` | 5,051.81 ms | 5,443.88 ms | 100,000 / 100,000 `Feasible` | `t1=1100175.0, t3=1612.2` |
| `100,000 × 2,000` | 232.31 ms | `pop` (`--shards 4`) | 469.98 ms | 887.43 ms | 100,000 / 100,000 `Feasible` | `t1=1387975.0, t3=1647.6` |
| `500,000 × 5,000` | 1,977.25 ms | `greedy` (5s cap) | 5,227.60 ms | 7,195.10 ms | 301,824 / 500,000 `Partial` | `t3=1807.1` |
| `500,000 × 5,000` | 1,977.25 ms | `local_search` (5s cap) | 5,206.59 ms | 7,230.96 ms | 302,848 / 500,000 `Partial` | `t3=1824.5` |
| `500,000 × 5,000` | 1,977.25 ms | `pop` (`--shards 4`) | 2,555.21 ms | 5,053.44 ms | 500,000 / 500,000 `Feasible` | `t1=6467565.0, t3=4066.2` |

Live `session(+100)` arrivals on populated fleets:
- Unconstrained fleets (`500×64` to `500k×5k`): `0.391 ms` (6,400 evals, 100/100 placed) to `1.197 ms` (12,800 evals, 100/100 placed, `11.97 µs/arrival`).
- Tight constrained `500 × 64 [2d]`: `0.312 ms` (6,400 evals, `48/100` placed before capacity/quota saturation).

Rolling stream benchmark (`stream --targets 500 --events 10000`, unconstrained ~50% CPU fleet, window = 1,500 active units):
- `placed = 10,000 | rejected = 0 | wall = 96.3 ms | throughput = 103,875 placements/s | p50 = 8.16 µs | p99 = 34.66 µs | max = 397.57 µs`

### Public Benchmark Snapshots (Self-Measured Post-Fix in `--release`)

Measured in `--release` on the same 2-core Intel Xeon @ 2.30 GHz VM against downloaded public benchmark suites (datasets are not checked into this repository; reproduce using the commands under [Reproducing Benchmarks](#reproducing-benchmarks)):

| Suite | Instances | Budget / Inst | Feasibility | Measured Result vs. Published BKS / Optima | Notes |
|---|---:|---:|---:|---|---|
| **OR-Library GAP** (`gap1`–`gap12`, up to 10×60) | 60 | default | **60 / 60 VALID** | **0.430%** avg gap (`14 / 60` matched BKS), total `1.44 s` | `LocalSearchEngine`, pure Rust |
| **OR-Library Hard GAP** (`gapa`–`gapd`, up to 20×200) | 24 | 2.0 s | **24 / 24 VALID** | **1.067%** avg gap (`7 / 24` matched BKS; `6/6` on `gapa`, up to `3.98%` on `gapd-6`), total `17.23 s` | `SolverPreset::TightPack` |
| **OR-Library Bin Packing** (`binpack1`–`binpack8`) | 160 | 200 ms | **160 / 160 VALID** | **0.814%** avg gap (`+173` extra bins; `37 / 160` matched BKS; `20/20` on `binpack1`, `0/20` on triplets `binpack5`–`8`), total `32.19 s` | `SolverPreset::TightPack` |
| **Yang et al. (2012) TB3 SSCFLP** (`p1`–`p20`, up to 80×400) | 20 | 1.0 s | **20 / 20 VALID** | Total `662,302` (improved from `663,026` prior; published TB3 optimal sum not bundled in CLI) | Pure-Rust `LocalSearchEngine` + dual warm-start, zero MIP |
| **CVRPLIB `X-n101-k25`** (100 custs, BKS `27,591`, `balancer-cvrp`, 1T) | 1 (seeds 1–5) | 1.0 s | **5 / 5 VALID** | Median `27,718` (**+0.46%**), range `27,656–27,936` (26 routes; official BKS also uses 26 routes) | HGS + SWAP* engine (`N < 300`) |
| **CVRPLIB `X-n502-k39`** (501 custs, BKS `69,226`, `balancer-cvrp`, 1T) | 1 (seeds 1–5) | 5.0 s | **5 / 5 VALID** | Median `69,266` (**+0.06%**), range `69,256–69,283` (39 routes) | Undo-log ILS + dirty-frontier LS + 1-tree α-nearness (`N >= 300`) |
| **CVRPLIB `X-n1001-k43`** (1,000 custs, BKS `72,355`, `balancer-cvrp`, 1T) | 1 (seeds 1–5) | 5.0 s | **5 / 5 VALID** | Median `73,781` (**+1.97%**), range `73,541–74,162` (43 routes) | Undo-log ILS + dirty-frontier LS + 1-tree α-nearness (`N >= 300`) |

### Known Limitations & Where We Trail

- **Exact global optimality on hard discrete problems:** `balancer` is a heuristic/local-search solver (plus exact DFS enumeration for tiny atomic problems). Dedicated branch-and-bound / branch-and-price MILP solvers (HiGHS, Gurobi) still prove tighter global optima on hard SSCFLP and Type-D GAP instances given seconds to minutes.
- **Tightly constrained large-scale instances (`[2d]`):** On `10,000 × 500 [2d]` (~90% utilization with uncorrelated CPU/RAM, `Affinity`, hard `Quota`, and `Spread`), `local_search` hits the 5 s budget at `9,301 / 10,000` (`Partial`), and at `100,000 × 2,000 [2d]` upfront compilation rises to ~13.2 s.
- **Verification cost at 500k scale:** Independent verification (`verify_independent_full`) runs directly against the raw `Problem` after solving; on `500,000 × 5,000` it adds ~2.5 s to `wall_ms` (reported separately from `solver_ms` above).
- **ROADEF 2012 `service_move_cost`:** `roadef.rs` models load cost, balance cost, process move cost, machine move cost, transient capacity, conflict, spread, and dependency constraints, but omits `service_move_cost` (minimax per-service move count) from `to_balancer_problem()`. `RoadefInstance::evaluate` includes the true `service_move_cost` when scoring.
- **Long-horizon / ultra-large CVRP & parser scope:** On 60 s+ budgets and 10k–100k+ customer maps, specialist CVRP solvers (`FILO2`, `AILS-II`) achieve tighter gaps than `balancer-cvrp`. `balancer-cvrp` rejects `DISTANCE` / `SERVICE_TIME` route-duration constraints rather than ignoring them, only supports `EUC_2D` for `.vrp`, and its VRPTW parser currently supports ORTEC `FULL_MATRIX` files (no Solomon `.txt` parser).
- **Verifier objective independence:** `verify_independent_full` checks all hard constraints (including unknown unit/target names and non-finite inputs) directly from the raw `Problem`, while objective scoring currently reuses `AssignmentState`'s evaluation machinery.
- **Differential fuzzing scope:** `crates/balancer/tests/fuzz_oracle.rs` runs 1,000 exact small atomic instances against `ExhaustiveEngine` (including infeasibility soundness and `TightPack` objective checks), 200 medium-scale (`N = 14..=20, M = 5..=9`, strictly above `bt_find`'s `N <= 12` fallback) multi-engine instances, and 50 randomized live `Session` place/re-place/remove sequences verified against `verify_independent`.

### Reproducing Benchmarks

```bash
# Synthetic scale + constrained 2D + 500k x 5k POP + Session benchmark
cargo run --release -p balancer-cli -- bench --large --shards 4
cargo run --release -p balancer-cli -- bench --constrained --shards 4

# Continual online streaming benchmark
cargo run --release -p balancer-cli -- stream --targets 500 --events 10000

# Public datasets (point --dir / path to downloaded OR-Library, BPPLIB, ROADEF, SSCFLP, or CVRPLIB files)
cargo run --release -p balancer-cli -- gap --dir /path/to/gaplib
cargo run --release -p balancer-cli -- gap --dir /path/to/gaplib --hard --engine tight-pack --timeout-ms 2000
cargo run --release -p balancer-cli -- binpack --dir /path/to/orlib_or_bpplib --engine tight-pack --timeout-ms 200
cargo run --release -p balancer-cli -- roadef --model model_b_2.txt --init assignment_b_2.txt --timeout-ms 10000
cargo run --release -p balancer-cli -- sscflp --dir /path/to/yang_tb3 --timeout-ms 1000
cargo run --release -p balancer-cvrp -- /path/to/X-n502-k39.vrp 5000 1 --seed 1
```
