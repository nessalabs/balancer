# balancer

A generic, pluggable assignment and placement solver written in Rust, inspired by Meta's Rebalancer.

Describe your placement problem once — in **YAML** (human-readable + JSON Schema for agents) or via the **Rust Builder API** — and swap solver engines without changing the problem specification.

## Quickstart

```bash
# Solve an example YAML with candidate-by-candidate explanations
cargo run -p balancer-cli -- solve examples/os_specialization.yaml --explain
cargo run -p balancer-cli -- solve examples/task_property_rules.yaml --explain
cargo run -p balancer-cli -- solve examples/consistent_damped.yaml --explain
cargo run -p balancer-cli -- solve examples/mac_quota_priority.yaml --explain

# Benchmark compile + solve throughput up to 100,000 units x 2,000 targets
cargo run --release -p balancer-cli -- bench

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
- **`GreedyEngine`**: Sub-millisecond placement with Priority-first + MRV ordering, $O(D)$ incremental scoring, and lazy candidate-by-candidate explanations.
- **`LocalSearchEngine`**: Incremental 1-move, 2-swap, LAHC, and Adaptive LNS with Phase A0 feasibility repair, `Pack` bin-emptying LNS, and best-improvement move selection under `MaxChurn`.
- **`SolverPreset`**: Curated defaults (`BalancedStable`, `FastPlace`, `TightPack` with 3-way cycle swaps + 2-for-1 swaps, and `DrainSafely`).
- **`PopEngine`**: Zero-copy multi-core capability-stratified sharding (`rayon`) for 100k–500k+ unit fleets on a single machine.
- **`ExhaustiveEngine`**: Exact branch-and-bound solver for small problems and ground-truth oracle for testing heuristic engines.
- **`Session`**: Stateful in-memory continual placement for live web servers (places newly arriving units in microseconds without recompiling).

## Benchmarks & Evaluations

All results below were measured with `--release` using the generic `balancer` solver (no benchmark-specific heuristics), verified independently by `verify_independent` and — for ROADEF 2012 — Google's official C++ `solution_checker`.

### Public NP-Hard Benchmarks

| Suite | Instances | Budget / Inst | Feasibility | Exact / BKS | Avg Gap | Notes |
|---|---:|---:|---:|---:|---:|---|
| **OR-Library GAP** (`gap1`–`gap12`, max) | 60 | 1.0 s (1.30 s total) | **60 / 60** | 14 / 60 | **0.411%** | Exact published mathematical optima |
| **OR-Library Falkenauer Bin Packing** (`binpack1`–`binpack8`) | 160 | 0.2 s (`TightPack`) | **160 / 160** | 38 / 160 | **0.791%** | **20/20 exact (0.00%)** on `binpack1` (`u120`); **16/20 exact (0.20%)** on `binpack2` (`u250`); avg `+1.0` bin on zero-slack Triplets `t60`–`t249` |
| **Chu–Beasley Hard GAP** (`gapa`–`gapd`, min, up to 20×200) | 24 | 2.0 s (`TightPack`) | **24 / 24** | 6 / 24 | **1.389%** | **6/6 exact (0.00%)** on `gapa`; 18.6 s total across all 24 instances |
| **Google ROADEF 2012 `A1`/`A2`** (100–1,000 procs) | 10 | ≤ 5.0 s | **10 / 10 VALID** | — | **4.50%** | Verified by Google's C++ `solution_checker` vs. 300 s 48-team world-best (`a1_1`: 0.0004%, `a1_3`: 0.0003%, `a1_5`: 0.000014%) |
| **Google ROADEF 2012 `dataB` finals** (`b_1`–`b_3`, 5k–20k procs) | 3 | 10.0 s | **3 / 3 VALID** | — | — | Verified by Google's C++ `solution_checker`; cuts initial cost by **48.6%** (`b_1`), **76.1%** (`b_2`), and **94.0%** (`b_3`) |
| **Yang et al. (2012) TB3 SSCFLP** (`p1`–`p20`, up to 80×400) | 20 | 1.0 s | **20 / 20 VALID** | — | **-1.39%** vs. HiGHS (15 s) | `+2.33%` on `p1`–`p15` (30×200–60×300); **-12.56%** on `p16`–`p20` (80×400, beating 15 s HiGHS on 3/5) |
| **CVRPLIB Uchoa X-instances (Medium)** (`X-n101-k25`–`X-n214-k11`, `balancer-cvrp`) | 25 | 1.0 s | **25 / 25 VALID** | — | **-0.065%** (1T) · **-0.303%** (2T) vs. C++ HGS-CVRP (1 s) | Same CPU, `seed = 1`; HGS + SWAP* + SISRs; **14/25** (1T) and **21/25** (2T) `<=` C++ HGS-CVRP; exact BKS `27,591` on `X-n101-k25` |
| **CVRPLIB Uchoa X-instances (Large, 3 s)** (`X-n303-k21`–`X-n1001-k43`, `balancer-cvrp`) | 5 | 3.0 s | **5 / 5 VALID** | — | **-0.715%** (1T) · **-0.777%** (2T) vs. C++ HGS-CVRP (3 s) | `X-n701-k44`: -1.887%; `X-n1001-k43`: -1.347%; `X-n303-k21`: -0.447% (1T) / -0.565% (2T) |
| **CVRPLIB Uchoa X-instances (Large, 10 s)** (`X-n303-k21`–`X-n1001-k43`, `balancer-cvrp`) | 5 | 10.0 s | **5 / 5 VALID** | — | **+1.971%** (1T) · **+1.924%** (2T) vs. BKS (C++ 1T: `+2.694%`) | Lower cost than C++ HGS-CVRP on 5/5 (both 1T & 2T); `X-n502-k39`: +0.46% vs. BKS; `X-n303-k21`: +0.70% (2T) |
| **CVRPLIB `Golden_9`–`Golden_20`** (255–483 custs, integer `EUC_2D`, `balancer-cvrp`) | 12 | 3.0 s | **12 / 12 VALID** | — | **-1.238%** (1T) · **-1.630%** (2T) vs. C++ HGS-CVRP (3 s) | Lower cost than C++ HGS-CVRP on 12/12 (both 1T & 2T); `Golden_1`–`Golden_8` skipped (`DISTANCE` limit unsupported) |
| **CVRPLIB `X-n1001-k43` Convergence** (1,000 custs, BKS `72,355`, `balancer-cvrp`) | 1 | 30 s / 60 s | **VALID** | — | 30 s: **+3.052%** (1T) · **+2.737%** (2T) vs. BKS<br>60 s: **+2.584%** (1T) · **+2.464%** (2T) vs. BKS | C++ 1T: `75,169` (+3.889%) at 30 s, `74,692` (+3.230%) at 60 s; Rust 1T/2T: `74,563`/`74,335` (30 s), `74,225`/`74,138` (60 s) |
| **EURO-NeurIPS 2022 ORTEC Asymmetric VRPTW (Medium)** (213–470 custs, `balancer-cvrp --vrptw`) | 10 | 2.0 s | **10 / 10 VALID** | — | **-3.027%** (1T) · **-3.516%** (2T) vs. C++ HGS-VRPTW (2 s) | SREX + SISRs + selective O(1) `TimeWarpSeq` LS; lower than C++ `genvrp` on 10/10 (1T & 2T) at 2 s (`-0.80%` to `-5.87%`) |
| **EURO-NeurIPS 2022 ORTEC Asymmetric VRPTW (Large, 5 s)** (`n503`–`n586`, `balancer-cvrp --vrptw`) | 8 | 5.0 s | **8 / 8 VALID** | — | **-3.368%** (1T) · **-3.944%** (2T) vs. C++ HGS-VRPTW (5 s) | Lower than C++ `genvrp` on 8/8 (1T & 2T) at 5 s (`-1.29%` to `-6.49%`); `n586-k32` throughput 175 -> 466 iters/5 s |
| **EURO-NeurIPS 2022 ORTEC `n586-k32` (60 s Convergence)** (586 custs, `balancer-cvrp --vrptw`) | 1 | 60.0 s | **VALID** | — | **+0.004%** (1T) · **+0.353%** (2T) vs. C++ HGS-VRPTW (60 s) | C++ `genvrp` catches up at 60 s: C++ `292,988` vs. Rust `293,001` (1T, 7,587 iters) / `294,021` (2T, 14,389 iters) |
| **Solomon Symmetric VRPTW (Unseen Family)** (12 insts across `C1`/`C2`/`R1`/`R2`/`RC1`/`RC2`, scale=10) | 12 | 2.0 s | **12 / 12 VALID** | — | **-0.023%** (1T) · **-0.054%** (2T) vs. C++ HGS-VRPTW (2 s) | `10/12` (1T) and `11/12` (2T) `<=` C++ `genvrp`; exact tie on `C101`/`C104`/`C201`/`C204`/`R101`; trails on `R104` (`+0.66%` 1T / `+0.59%` 2T) |
| **EURO-NeurIPS 2022 Dynamic Dispatch Waves** (`ORTEC-n213-k25`, 8 epochs, official `environment.py`) | 1 | 1.0 s/ep | **OFFICIAL VALID** | — | **-0.294%** vs. C++ HGS-VRPTW (`greedy`) | Rust `regret-350s`: `344,799` vs. C++ `greedy` `345,817` and C++ `lazy` `1,682,472` |

### Known Limitations & Where We Trail

To keep evaluation honest and guide future improvements, here are the areas where current solvers lag reference baselines or lack features:

- **Long-horizon Asymmetric VRPTW (`balancer-cvrp --vrptw`):** Our `-3.03%` to `-3.94%` advantage over C++ `genvrp` at 2–5 s comes from faster convergence out of initialization; at 60 s on `n586-k32`, C++ `genvrp` catches up to a virtual tie (`292,988` vs. Rust `293,001` `+0.004%` 1T / `294,021` `+0.353%` 2T), and on wide random time windows (`R104`) Rust trails by `+0.59%`–`+0.66%`.
- **Route-duration (`DISTANCE`) constraints:** `balancer-cvrp` does not yet enforce maximum route length (`Golden_1`–`Golden_8`).
- **Multi-minute / 10k+ customer CVRP:** At 60 s on `X-n1001-k43`, Rust is still `+2.46%`–`+2.58%` above published BKS (`72,355`) and our margin over C++ `HGS-CVRP` narrows slightly from `-0.806%` (30 s) to `-0.625%` (60 s). Not yet benchmarked on multi-minute budgets or against specialist 10k-customer solvers (`FILO2`).
- **Small/medium SSCFLP (`p1`–`p15`, 30×200–60×300):** Trails 15 s HiGHS MILP by **+2.33%** on average (while beating 15 s HiGHS by `-12.56%` on larger 80×400 instances `p16`–`p20`).
- **Zero-slack Bin Packing (`binpack5`–`binpack8`, Triplets `t60`–`t249`) & Hard GAP (`gapb`–`gapd`):** Averages `+1.0` extra bin on exact-sum triplet instances and `+1.389%` across `gapa`–`gapd` (exact `6/6` on `gapa`, trailing on tighter `gapb`–`gapd`).
- **ROADEF 2012 `A1`/`A2`:** Averages `+4.50%` vs. 300 s competition best-known solutions under a ≤ 5 s generic-solver budget.

### Head-to-Head vs. Meta Rebalancer 1.0.4 (C++ PyPI Wheel)

All comparisons use the exact same problem instances, objective functions, and independent verifiers on the same CPU:

| Workload | Exact Mathematical Bound | Meta Rebalancer 1.0.4 | Rust `balancer` (`LocalSearch` / `TightPack`) | Rust `balancer` (`PopEngine`) |
|---|---:|---:|---:|---:|
| **500 hosts × 5,000 tasks** (2D `Squares`, 2 s) | `301.41` (Cauchy–Schwarz LB) | `378.15` (+25.46%, `2,058 ms`) | **`301.71`** (**+0.10%**, `2,002 ms`) | **`304.13`** (**+0.90%**, **`9.8 ms`**) |
| **2,000 hosts × 25,000 tasks** (2D `Squares`, 2 s) | `1,204.42` (Cauchy–Schwarz LB) | `1,984.86` (+64.80%, `2,242 ms`) | **`1,209.64`** (**+0.43%**, **`154.8 ms`**) | **`1,212.69`** (**+0.69%**, **`119.9 ms`**) |
| **Multi-Constraint Shard Allocation** (`200` hosts / `20` racks / `2,000` shards / `100` groups, host CPU + rack net + rack spread $\le 2$, 2 s) | `88.00` (Cauchy–Schwarz LB) | `92.14` (+4.71%, `2,056 ms`, `VALID`) | **`88.02`** (**+0.02%**, `2,003 ms`, `VALID`) | — |
| **1D Bin Packing** (`5 × 120` items, `cap=150`, 1 s) | `246` total bins (exact LB) | `250` bins (`+4` extra, `+1.63%`, `1/5` exact) | **`246` bins** (**`+0` extra, `+0.00%`, `5/5` exact**) | — |

### Scale & Online Streaming Latency (2-core Linux VM)

| Workload | Fleet Size | Compile | Solve / Latency | Throughput |
|---|---|---:|---:|---:|
| **Streaming `Session`** (10,000 rolling arrivals) | 500 devices | — | p50 **5.63 µs** · p99 **22.39 µs** | **148,002 placements/s** |
| **Streaming `Session`** (10,000 rolling arrivals) | 5,000 devices | — | p50 **8.09 µs** · p99 **35.50 µs** | **109,776 placements/s** |
| **Large Batch (`PopEngine`, 4 shards)** | 100,000 units × 2,000 targets | 205 ms | **146 ms** | 87.7M evals/s |
| **Large Batch (`PopEngine`, 4 shards)** | 500,000 units × 5,000 targets | 1,738 ms | **744 ms** | 86.0M evals/s |
| **Live `Session` on 500k active fleet** (+100 arrivals) | 500,000 active × 5,000 targets | — | **1.56 µs / arrival** | 641,000 arrivals/s |

### Reproducing Benchmarks

```bash
# Synthetic scale + 500k x 5k POP + Session benchmark
cargo run --release -p balancer-cli -- bench --large --shards 4

# Continual online streaming benchmark
cargo run --release -p balancer-cli -- stream --targets 500 --events 10000
cargo run --release -p balancer-cli -- stream --targets 5000 --events 10000

# Public datasets (point --dir / --model to downloaded OR-Library, ROADEF, SSCFLP, or CVRPLIB files)
cargo run --release -p balancer-cli -- gap --dir /path/to/gaplib
cargo run --release -p balancer-cli -- gap --dir /path/to/gaplib --hard --engine tight-pack --timeout-ms 2000
cargo run --release -p balancer-cli -- binpack --dir /path/to/bpplib --engine tight-pack --timeout-ms 200
cargo run --release -p balancer-cli -- roadef --model model_b_2.txt --init assignment_b_2.txt --timeout-ms 10000
cargo run --release -p balancer-cli -- sscflp --dir /path/to/yang_tb3 --timeout-ms 1000
cargo run --release -p balancer-cvrp -- /path/to/cvrplib/CVRP 1000 25 X-
```

