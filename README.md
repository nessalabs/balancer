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

Every engine implements `balancer::Solver` (100% safe Rust, zero `unsafe`):
- **`GreedyEngine`**: Fast constructive placement with Priority-first + MRV ordering, $O(D)$ incremental scoring, churn-budget benefit-ranked rebalancing (`MaxChurn`), and lazy candidate-by-candidate explanations.
- **`LocalSearchEngine`**: Incremental 1-move, 2-swap, LAHC, and LNS with Phase A0/A/A1 feasibility and 1-hop ejection repair, smoothed dual-field warm-starting for `FixedCost` / capacity-constrained `Affinity` problems, and best-improvement move selection under `MaxChurn`.
- **`SolverPreset`**: Curated defaults (`BalancedStable`, `FastPlace`, `TightPack` with 3-way cycle swaps + 2-for-1 swaps, and `DrainSafely`).
- **`PopEngine`**: Multi-core capability-stratified sharding (`rayon`) for large fleets (10k–500k units).
- **`ExhaustiveEngine`**: Exact depth-first enumeration solver for small atomic problems and differential-fuzzing oracle for testing heuristic engines (rejects splittable units with `SolveError::Unsupported` rather than falsely claiming `Optimal`).
- **`Session`**: Stateful in-memory continual placement for live servers, enforcing all model constraints (`Capacity`, `Drain`, `Require`, hard `Quota`, `Spread`, `MaxDistinctGroups`, `Colocate`, `Depend`) with full-scan fallback when a sampled window on `M > 256` targets finds no fit.

## Benchmarks (Reproducible from This Repo)

All numbers below were measured in `--release` on a 2-core Linux VM using the commands listed under [Reproducing Benchmarks](#reproducing-benchmarks). Constraints are verified independently from the raw `Problem` via `verify_independent` (and `balancer-cvrp`'s standalone route verifier).

### Synthetic Fleet Scale & Online Streaming (`balancer-cli`)

Every row places **100% of units** (`Feasible`, 0 violations), and `session(+100)` places **100 / 100** live arrivals onto the populated fleet:

| Scale (`N × M`) | `compile_ms` | `greedy` | `local_search` | `pop` (`--shards 4`) | `session(+100)` (100/100 placed) |
|---|---:|---:|---:|---:|---:|
| `500 × 64` | 0.76 ms | 2.04 ms | 735.84 ms | 1.27 ms | 0.393 ms (3.93 µs/arrival) |
| `10,000 × 500` | 16.49 ms | 258.18 ms | 5,004.54 ms (5s cap) | 19.73 ms | 0.395 ms (3.95 µs/arrival) |
| `100,000 × 2,000` | 179.50 ms | 1,288.12 ms | 1,913.74 ms | 472.85 ms | 0.461 ms (4.61 µs/arrival) |
| `500,000 × 5,000` | 2,506.10 ms | 7,157.03 ms | 7,171.44 ms | 2,476.42 ms | 0.568 ms (5.68 µs/arrival) |

Rolling stream benchmark (`stream --targets 500 --events 10000`, window = 1,500 active units):
- `placed = 10,000 | rejected = 0 | wall = 80.8 ms | throughput = 123,796 placements/s | p50 = 6.83 µs | p99 = 25.03 µs`

### Public Benchmark Snapshots (Self-Measured vs. Published Optima / BKS)

| Suite | Instances | Budget / Inst | Feasibility | Result vs. Published BKS / Optima | Notes |
|---|---:|---:|---:|---:|---|
| **Yang et al. (2012) TB3 SSCFLP** (`p1`–`p20`, up to 80×400) | 20 | 1.0 s | **20 / 20 VALID** | Total `663,026` (down from `708,087` before smoothed dual warm-start) | Pure-Rust `LocalSearchEngine`, zero MIP dependency |
| **CVRPLIB `X-n101-k25`** (100 custs, BKS `27,591`, `balancer-cvrp`, 1T) | 1 (5 runs) | 1.0 s | **5 / 5 VALID** | Median `27,719` (**+0.46%**), range `27,662–27,862` (26 routes) | HGS + SWAP* engine (`N < 300`) |
| **CVRPLIB `X-n502-k39`** (501 custs, BKS `69,226`, `balancer-cvrp`, 1T) | 1 (5 runs) | 5.0 s | **5 / 5 VALID** | Median `69,286` (**+0.09%**), range `69,280–69,299` (39 routes) | Undo-log ILS + dirty-frontier LS + dual-guided ruin (`N >= 300`) |
| **CVRPLIB `X-n1001-k43`** (1,000 custs, BKS `72,355`, `balancer-cvrp`, 1T) | 1 (5 runs) | 5.0 s | **5 / 5 VALID** | Median `73,505` (**+1.59%**), range `73,433–73,640` (43 routes) | Undo-log ILS + dirty-frontier LS + dual-guided ruin |

### Known Limitations & Where We Trail

- **Exact global optimality on hard discrete problems:** `balancer` is a heuristic/local-search solver (plus exact DFS enumeration for tiny atomic problems). Dedicated branch-and-bound / branch-and-price MILP solvers (HiGHS, Gurobi) still prove tighter global optima on hard SSCFLP and Type-D GAP instances given seconds to minutes.
- **Long-horizon / ultra-large CVRP:** On 60 s+ budgets and 10k–100k+ customer maps, specialist CVRP solvers (`FILO2`, `AILS-II`) still achieve tighter gaps than `balancer-cvrp`. `balancer-cvrp` also does not yet support maximum route-duration (`DISTANCE`) constraints (`Golden_1`–`Golden_8`).
- **Verifier objective independence:** `verify_independent` checks all hard constraints directly from the raw `Problem`, while objective scoring currently reuses `AssignmentState`'s evaluation machinery.
- **Differential fuzzing:** `crates/balancer/tests/fuzz_oracle.rs` fuzzes `LocalSearchEngine` and `TightPack` against `ExhaustiveEngine` on 1,000 randomized small atomic instances (`Capacity`, `Spread`, `MaxDistinctGroups`, `Colocate`, `Require`, `MaxChurn`).

### Reproducing Benchmarks

```bash
# Synthetic scale + 500k x 5k POP + Session benchmark
cargo run --release -p balancer-cli -- bench --large --shards 4

# Continual online streaming benchmark
cargo run --release -p balancer-cli -- stream --targets 500 --events 10000

# Public datasets (point --dir / path to downloaded OR-Library, ROADEF, SSCFLP, or CVRPLIB files)
cargo run --release -p balancer-cli -- gap --dir /path/to/gaplib
cargo run --release -p balancer-cli -- gap --dir /path/to/gaplib --hard --engine tight-pack --timeout-ms 2000
cargo run --release -p balancer-cli -- binpack --dir /path/to/bpplib --engine tight-pack --timeout-ms 200
cargo run --release -p balancer-cli -- roadef --model model_b_2.txt --init assignment_b_2.txt --timeout-ms 10000
cargo run --release -p balancer-cli -- sscflp --dir /path/to/yang_tb3 --timeout-ms 1000
cargo run --release -p balancer-cvrp -- /path/to/X-n502-k39.vrp 5000 1
```
