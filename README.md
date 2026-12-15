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
- **`GreedyEngine`**: Fast constructive placement with Priority-first + MRV + topological `Depend` ordering, $O(R)$ incremental scoring, churn-budget benefit-ranked rebalancing (`MaxChurn`), strict `Budget` enforcement, and zero-observer-effect lazy candidate-by-candidate explanations.
- **`LocalSearchEngine`**: Incremental 1-move, 2-swap, LAHC, and Adaptive LNS with indexed Phase A0/A/A1 feasibility repair (incremental `delta_violation_place` across `Capacity`, `Quota`, `Drain`, `Spread`, `MaxChurn`, and `MaxDistinctGroups`; smart Greedy seeding on uncoupled infeasible `Rebalance` starts; 1-hop/2-hop ejection chains and `Colocate`/`MaxDistinctGroups` macro-moves, with no hidden small-N brute-force fallback), Shifted Log-Sum-Exp homotopy + Raghavan (1988) log-space conditional-expectation MGF rounding for `PeakQuotaUtilization`, smoothed dual warm-starting for `FixedCost` / capacity-constrained `Affinity` problems, and best-improvement move selection under `MaxChurn`.
- **`SolverPreset`**: Curated defaults (`BalancedStable`, `FastPlace`, `TightPack` with 3-way cycle swaps + 2-for-1 swaps, and `DrainSafely` running unsharded `LocalSearchEngine` so global drain and churn constraints are coordinated without sharding).
- **`PopEngine`**: Multi-core capability-stratified sharding (`rayon`) for large fleets (10k–500k units), splitting global hard-quota headroom strictly across active shards, routing rare-capability and drained-evacuee units to capable shards, and delegating inherently global constraints/goals (`Spread`, `Colocate`, `Depend`, `ConsistentHash`, `PeakQuotaUtilization`, tight `MaxChurn`) directly to `LocalSearchEngine`.
- **`ExhaustiveEngine`**: Exact depth-first enumeration solver for small atomic problems and differential-fuzzing oracle for testing heuristic engines (rejects splittable units with `SolveError::Unsupported`, and only returns `Optimal` or `Infeasible` when search exhausts the tree).
- **`Session`**: Stateful in-memory continual placement for live servers (`Session::new` / `Session::try_from_compiled` return `Result<Session, SolveError>`). Enforces unscoped & scoped `Capacity` (including `transient`), `Drain`, `Require`, `Quota` (hard & soft), `Spread.max_per_scope`, `MaxDistinctGroups`, `Colocate`, and `Depend`, and scores `LastResort`, `ReserveSpecialized`, `Affinity`, `ConsistentHash`, `Balance::{Squares, Concentrate}`, `SoftCapacity`, `QuotaOverage`, `ResourceRatio`, `Pack`, and `FixedCost`, with full-scan fallback when a sampled window on `M > 256` targets finds no fit. Batch-only rules (`Splittable`, `Spread.min_scopes`, `MaxChurn`, `Damping`, `Balance::{Linear, Max}`, `PeakQuotaUtilization`, `MinimizeMovement`, `MovedResource`) are explicitly rejected with `SolveError::Unsupported` rather than silently ignored.

## Benchmarks (Reproducible from This Repo)

Synthetic scale and streaming numbers below were freshly measured in `--release` on a 2-core Linux VM (`nproc = 2`) using the commands under [Reproducing Benchmarks](#reproducing-benchmarks). Constraints are verified independently from the raw `Problem` via `verify_independent_full` (and `balancer-cvrp`'s standalone `verify_routes`).

### Synthetic Fleet Scale & Online Streaming (`balancer-cli`, 5,000 ms budget per batch solve)

Note that `scenarios::random_fleet` is a synthetic capacity/tier/affinity/balance workload (no `Spread`, `Depend`, `Colocate`, or coupled hard quotas), intended to measure compile, incremental scoring, sharding, and streaming overhead rather than hard combinatorial packing. `session(+100)` places 100 live arrivals onto the most-complete populated fleet from that scale row:

| Scale (`N × M`) | `compile_ms` | `greedy` (`1T`, 5s cap) | `local_search` (`1T`, 5s cap) | `pop` (`--shards 4`, 2 cores) | `session(+100)` (100/100 placed) |
|---|---:|---:|---:|---:|---:|
| `500 × 64` | 0.79 ms | 2.16 ms (500/500) | 1,641.19 ms (500/500) | 1.12 ms (500/500) | 0.339 ms (3.39 µs/arrival) |
| `10,000 × 500` | 15.95 ms | 263.58 ms (10k/10k) | 5,004.35 ms (10k/10k) | 23.76 ms (10k/10k) | 0.467 ms (4.67 µs/arrival) |
| `100,000 × 2,000` | 192.95 ms | 1,362.64 ms (100k/100k) | 5,049.70 ms (100k/100k) | 512.09 ms (100k/100k) | 0.511 ms (5.11 µs/arrival) |
| `500,000 × 5,000` | 2,658.42 ms | 5,235.25 ms (`Partial`: 317,552/500k) | 5,232.36 ms (`Partial`: 311,632/500k) | 2,686.35 ms (**500k/500k `Feasible`**) | 0.586 ms (5.86 µs/arrival on 500k fleet) |

At `500,000 × 5,000`, single-threaded `greedy` and `local_search` honestly stop at the 5,000 ms solve budget (plus ~230 ms `BTreeMap` assignment materialization; independent verification runs afterward) with `SolveStatus::Partial` and 0 violations, while `pop --shards 4` places all 500,000 units in 2.69 s (`Feasible`, 0 violations).

Rolling stream benchmark (`stream --targets 500 --events 10000`, window = 1,500 active units, `1T`):
- `placed = 10,000 | rejected = 0 | wall = 91.9 ms | throughput = 108,849 placements/s | p50 = 7.91 µs | p99 = 32.15 µs`

### Public Benchmarks (Freshly Self-Measured vs. Published BKS / Baseline)

Measured in `--release` on a 2-core Linux VM (`nproc = 2`, seed `1`) on the current codebase (external datasets fetched from Gadegaard's SSCFLP archive and CVRPLIB; not bundled in this repo). Every solution passed independent verification (`verify_and_cost` / `verify_routes`):

| Suite / Instance | Budget | Feasibility | `1T` Result vs. Published BKS / Baseline | `2T` Result | Notes |
|---|---:|---:|---|---|---|
| **Yang et al. (2012) TB3 SSCFLP** (`p1`–`p20`, 30×200 to 80×400) | 1.0 s / inst | **20 / 20 VALID** | Total `663,278` (20.1 s wall; down from `708,087` before dual warm-start; gap vs. exact MILP optima not tabulated here) | — | Pure-Rust `LocalSearchEngine`, zero MIP dependency |
| **CVRPLIB `X-n101-k25`** (100 custs, BKS `27,591`) | 1.0 s | **5 / 5 VALID** | `27,634` (**+0.16%**, 26 routes) | `27,659` (+0.25%) | HGS + SWAP* (`N < 300`); improved from +0.46% |
| **CVRPLIB `M-n200-k17`** *(unseen M family, 199 custs, BKS `1,275`)* | 1.0 s | **5 / 5 VALID** | `1,298` (**+1.80%**, 17 routes) | `1,296` (+1.65%) | HGS + SWAP* (`N < 300`, unseen generalization check) |
| **CVRPLIB `X-n502-k39`** (501 custs, BKS `69,226`) | 5.0 s | **5 / 5 VALID** | Median `69,266` (**+0.06%**, range `69,259–69,287`, 39 rts) | `69,259` (**+0.05%**) | Undo-log ILS + Held-Karp 1-tree α-nearness (`N >= 300`) |
| **CVRPLIB `X-n749-k98`** *(unseen X inst, 748 custs, BKS `77,269`)* | 5.0 s | **5 / 5 VALID** | `78,238` (**+1.25%**, 99 routes) | `78,112` (+1.09%) | Undo-log ILS (`N >= 300`, high route count) |
| **CVRPLIB `X-n1001-k43`** (1,000 custs, BKS `72,355`) | 5.0 s | **5 / 5 VALID** | Median `73,650` (**+1.79%**, range `73,501–73,754`, 43 rts) | `73,605` (+1.73%) | Undo-log ILS; at **30 s (`1T`)** improves to `73,273` (**+1.27%**) |

### Head-to-Head vs. Meta `facebook/rebalancer` v1.0.4 (Same 2-Core VM, 2–5 s Budgets)

Apples-to-apples comparison on identical instances, starting assignments, objectives (`MinimizeSquares` verified identical to `BalanceFormula::Squares` up to the constant factor $1/M$; negative `Affinity` for GAP), and time limits, scored by a shared independent Python verifier (lower objective is better; `0` viols = all units placed and all hard constraints satisfied). Meta was tested with its local-search move types (`SingleFast+Swap`, `SingleGreedy`, `SingleRandomBatches`) and bundled HiGHS MIP (`OptimalSolverSpec`, `solverPackage=2`) on small/medium cases:

| Workload | Budget | `balancer` (`1T`) | `balancer` (`2T` `pop4`) | Meta `rebalancer` v1.0.4 (best config) | Notes |
|---|---:|---|---|---|---|
| **2D Balance `200 × 20`** | 2.0 s | `ls`: `7.6215` (0 viols, 772 ms) | — | `ls_swap` (`1T`): `7.6461` (0 viols, 2 s); HiGHS timed out | Exact `ls` converges early |
| **2D Balance `10k × 500`** *(broken start)* | 5.0 s | `ls`: `234.73` (0 viols; `+0.002%` vs. cont. LB `234.72`) | `235.33` (0 viols, 45 ms) | `SingleGreedy` (`1T`): `282.23` (0 viols, 5 s); `SingleFast+Swap` stayed at 299 viols | Meta's expression-graph LS reaches ~80k–230k evals/s |
| **2D Balance `100k × 2k`** *(broken start)* | 5.0 s | `ls`: `916.54` (0 viols; `+0.012%` vs. cont. LB `916.43`) | `917.64` (0 viols, 396 ms) | All tested LS configs (`1T`/`2T`) stayed infeasible (`1,147–1,163` viols, `3,448–4,298`) | With `MinimizeMovement` forcing Phase A repair, `balancer/ls` (`1T`) still hits 0 viols (`917.05`) |
| **Rack-Spread `200 × 40`** | 2.0 s | `ls`: `19.7033` (0 viols, 890 ms) | — | `ls_swap` (`1T`): `19.7174` (0 viols, 2 s); HiGHS timed out | `Spread` `max_per_scope = 1` across 10 racks |
| **Rack-Spread `4k × 200`** *(broken start)* | 5.0 s | `ls`: `96.3526` (0 viols; `+0.000%` vs. cont. LB `96.3526`) | `96.3526` (0 viols, delegated) | `SingleGreedy` (`recomp=False`, `1T`): `100.73` (0 viols, 5 s); `SingleFast+Swap` stayed at 370 viols | `balancer/greedy` (`1T`) hits `96.3596` (0 viols) in 82 ms |
| **Max-3 Host Diversity `300 × 30`** | 2.0 s | `ls`: `14.8068` (0 viols, 1.06 s) | — | `ls_swap` (`1T`): `15.2781` (0 viols, 2 s) | `MaxDistinctGroups` vs. `GroupDiversitySpec(bound=MAX)` |
| **GAP Affinity `200 × 20`** | 2.0 s | `ls`: `-18,373` (0 viols, 117 ms) | — | `ls_swap` (`1T`): `-18,351` (675 ms); **HiGHS MIP (`1T`): `-18,373` (1,766 ms, proven optimal)** | `balancer/ls` matches HiGHS exact optimum 15× faster |
| **GAP Affinity `1,000 × 50`** | 5.0 s | `ls`: `-93,961` (0 viols, 430 ms) | — | `ls_swap` (`1T`): `-93,880` (5 s); HiGHS timed out infeasible (17 viols) | 11× faster than Meta LS |
| **Feasible Skewed `10k × 500` / `100k × 2k`** | 5.0 s | — | `176.71` (30 ms) / `697.89` (409 ms) | `SingleGreedy` (`1T`/`2T`): `210.52` (5 s) / `1,120.15` (5 s), 0 viols | 0 initial violations, skewed 95%/20% fleet |
| **Rack-Spread `4k × 200`** *(66 init viols)* | 5.0 s | `ls`: `71.1185` (0 viols, 5 s) | `71.1185` (0 viols, delegated) | `SingleGreedy` (`1T`/`2T`): `75.6212` / `75.5253` (0 viols, 5 s) | Meta makes fewer moves (`1,797` vs. `3,979` uncoupled; `3,100` with `MinimizeMovement`) |

### Opt-in traffic planning

See the [mathematical derivation of forced co-location](docs/TRAFFIC_CUTS.md) and [reproducible checks](research/traffic/README.md). The derived cut test found no opportunity to prune on 6,084 measured intervals and remains a research experiment.

[Fixed-map checker](docs/TRAFFIC_CHECK.md) and [planner documentation](docs/TRAFFIC.md) cover sticky placement, rolling charges, cooldowns and queue checks. Use `Snapshot::search_safe` or the `traffic_safe` example when a placement must tolerate a requested burst. Use `search_safe_outcome` to distinguish a verified optimum, a feasible plan, a proof of infeasibility and an unresolved search. The nominal `search` does not check queues.

The optional [coordinated exchange search](docs/TRAFFIC.md#opt-in-coordinated-reassignment) runs only on unresolved requests. On 48 held-out synthetic requests with planted feasible maps, it found 48 verified placements versus 42 with the default and 23 with a custom CP-SAT transfer heuristic. All six additional placements came from one mixed-size family. All 42 existing maps stayed identical. The same exchange search left 26 of 36 additional queue-heavy requests unresolved. These were single-worker Apple M5 trials at 2,000 Rust rounds, requiring success in each of three warmed 250 ms JSON trials. The exchange search remains experimental.

On an Apple M5, one thread, the 2,000-round nominal planner found 54 of 64 archived maps versus 52 previously. Of 52 joint solutions, 16 cost less, 31 tied and 5 cost more. Changing work and capacity units by 10× and 1,000× preserved all results in this replay. On the 13 additional cases shared with archived single-worker CP-SAT, the new planner tied eight and moved more mass in five. The archive includes constructed assignments using Microsoft Azure Functions 2019 demand.

The earlier burst planner priced local departure sets as needed and learned queue cuts after transfers. At 2,000 rounds it found 72 verified plans on 72 previously studied synthetic cases, up from 39. On separate development cases it retained coverage at 30/30 skewed, 27/48 mixed-inlet and 60/60 varying forecasts, with summed movement falling from 33,509 to 30,792. Eight shared cases cost more.

In three interleaved passes under a 250 ms end-to-end deadline, that earlier planner matched all 60 exact minima on a tight-budget development set. A one-worker CP-SAT transfer model tuned on these cases also matched all 60. Median completion times were 0.40 and 2.89 ms. On a second set of 60 correlated rotations, held out from Rust development, both solved all 60. Rust spent 29,291 units of movement against 30,633 for the transfer model but took longer (median 60.43 vs 5.71 ms). The transfer model had seen these rotations during tuning. Both methods matched all 24 known minima. An earlier configuration-based CP-SAT model found just six. The previous Rust implementation found 41.

On 36 further requests constructed from Azure Functions 2019 demand and synthetic service, with each key able to fit individually, verified answers within the same deadline were 16 for Rust, 13 for prior Rust, seven for CP-SAT configurations and four for CP-SAT transfers. Each result counts only if all three passes returned a verified plan. These are local research controls measured on an Apple M5, one thread per solver, with JSON included. They do not establish a global ranking or a production tail-latency improvement.

[Mixed-inlet repair](docs/INTERVAL_REPAIR.md) is available through the opt-in IntervalBank API. On a six-seed synthetic Apple M5 replay (one thread, 100,000 keys, 32 intervals, 32 edits per batch, 80 batches), median batch latency was 25.1 µs versus 1,486 µs for the earlier persistent C++ prototype and 507 µs for a C++ control with unconstrained slots removed. Including setup the median paired ratios were 23.6× and 4.5×. These are verification times. In two of six additional near-boundary cases compact mode repeatedly rebuilt full flows and was over 40× slower than the earlier prototype.

[Persistent repair and shared interval cuts](docs/RESIDUAL_REPAIR.md) are opt-in through `IntervalBank::with_residual_budget`. In the initial dense implementation with 64 MiB available for additional retained tables, those two 100,000-key failures needed one saved allocation each (8,929,189 bytes) and zero full graph rebuilds. Over 24 batches of 32 edits on the same 32 intervals, paired update times were 18.8× and 22.7× faster than the persistent C++ control that removes unconstrained slots (12.7× and 13.6× including setup). Five of six further seeds reached 10× on updates against that control, with a low of 5.4×. Three Azure-derived cases reached only 1.7–2.6× against the original C++ prototype. All certificate timings here use one thread on an Apple M5. No parallel mode was measured.

The current opt-in implementation first tries to store only blocks that can improve a failed cut. On the prior slowest additional seed (302119, 100,000 keys, 32 intervals, 32 batches of 32 edits), median total update time over three standalone replays fell from 10.94 to 1.93 ms, with additional payload reduced from 25,511,524 to 139,968 bytes. A faster C++ control that precomputes how much each cut can tolerate under edits reduced the advantage on the two original cases to 6.61× and 9.34× for updates (22.36× and 24.29× including setup). All three comparisons use one thread on an Apple M5. These controls are local research prototypes. No general factor is guaranteed.

The default offline planner, before the optional exchange step, adds certified reductions for small background streams, conflicting large keys and exactly saturated slots. Across 426 previous requests at 2,000 rounds it changed 12 maps, with unchanged coverage and charge on every request in an uncapped replay. On 36 further synthetic requests with independently verified feasible placements it found 14 versus 10 previously and zero for the local CP-SAT transfer heuristic. The gains were all in the 12 cases with widely separated key sizes. It missed all 12 cases with the broadest background sizes. This last comparison used three interleaved passes with a 250 ms response deadline, one thread per solver and JSON included. The capacity profiles were constructed from feasible assignments.

### Known Limitations & Where We Trail

Traffic search can miss feasible swaps and can spend more movement than necessary. On 41 shared rotation cases it changed 818 keys instead of 968, but movement charge rose from 17,925 to 18,116. Search limits can change which plans are found. The API does not enforce an elapsed-time deadline. Treat a missing plan as inconclusive. Exact queue verification can be expensive on mixed bottlenecks. Exceeding the shared table’s dependency limit or running out of retained storage can trigger expensive reconstruction. Use bounded checks on latency-sensitive paths and handle unresolved results explicitly. See [traffic limitations](docs/TRAFFIC.md).

- **Exact global optimality on hard discrete problems:** `balancer` is a heuristic/local-search solver (plus exact DFS enumeration for tiny atomic problems). Dedicated branch-and-bound / branch-and-price MILP solvers (HiGHS — including via Meta `rebalancer`'s `OptimalSolverSpec` — and Gurobi) still prove global optima on linear GAP / SSCFLP instances where `balancer` cannot certify optimality.
- **Online `Session` scope:** `Session` optimizes for low-latency (~7–8 µs) single-unit arrivals (supporting hard & soft `Quota` and `QuotaOverage`) and intentionally rejects batch-only features (`Splittable`, `Spread.min_scopes`, `MaxChurn`, `Damping`, `Balance::{Linear, Max}`, `PeakQuotaUtilization`, `MinimizeMovement`, `MovedResource`) with `SolveError::Unsupported` instead of silently ignoring them. Use `GreedyEngine`, `LocalSearchEngine`, or `PopEngine` for full batch problems.
- **ROADEF 2012 `service_move_cost`:** `RoadefInstance::evaluate` computes the exact ROADEF 2012 objective including `service_move_cost` (`smc`), but `to_balancer_problem()` does not model `smc` in generic `Problem` goals (the solver only sees `load_cost`, `balance_cost`, `process_move_cost`, and `machine_move_cost`).
- **Long-horizon / ultra-large CVRP & unsupported TSPLIB headers:** `balancer-cvrp` is a standalone routing crate that shares no solver code with `crates/balancer`. On 60 s+ budgets and 10k–100k+ customer maps, specialist CVRP solvers (`FILO2`, `AILS-II`) still achieve tighter gaps. `balancer-cvrp` explicitly rejects maximum route-duration (`DISTANCE`) and global `SERVICE_TIME` CVRP headers (`Golden_1`–`Golden_8`) rather than silently dropping them.
- **Verifier objective independence:** `verify_independent_full` checks all hard constraints, `NaN`/infinity guards, unknown targets/units, and scoped `transient` capacities directly from the raw `Problem`, while objective scoring currently reuses `AssignmentState`'s evaluation machinery.
- **Test & fuzz coverage:** `crates/balancer/tests/fuzz_oracle.rs` runs 1,000 exhaustive-oracle atomic fuzz cases, 400 wide differential fuzz cases (covering `Drain`, `Require`, `Colocate`, `LastResort`, `ConsistentHash`, `Spread`, `MaxDistinctGroups`, `Depend`, `MaxChurn`, `Quota`, `Affinity`, and `Balance`), 150 splittable property fuzz cases (asserting `>= 100/150` feasible with active multi-part splits), and targeted regression suites (154 tests in `balancer` + 27 tests in `balancer-cvrp`, 181 total).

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
