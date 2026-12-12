# How `balancer` Solves Placement Problems So Fast

A high-level guide for CS majors and engineers on how `balancer` places 500,000 units across 5,000 targets in ~2.56 s of solver time (~5.05 s wall including independent verification, plus ~1.98 s compilation on a 2-core VM) — and places live streaming arrivals in ~8 µs median latency.

---

## The Short Answer

Yes — **problem representation is the single biggest reason**, followed by **$O(1)$ incremental scoring** and **divide-and-conquer sharding**. Rust helps (no garbage collector, tight memory layout, zero-cost abstractions), but the real 100×–10,000× speedups come from data structures and algorithms, not just the language.

---

## 1. Compile Once, Solve on Flat Arrays (Representation)

When a user writes a placement problem in JSON/YAML ([`model.rs`](../crates/balancer/src/model.rs)), it is full of human-friendly structures: strings (`"us-east-1"`), `HashMap`s of resource demands, and label rules (`os == macos`).

Running a search loop directly on strings and hash maps would be brutally slow: every candidate move would do hash lookups, string comparisons, and pointer chasing across the heap.

Instead, [`CompiledModel`](../crates/balancer/src/compiled.rs) compiles the problem **once** upfront into a **Structure of Arrays (SoA)** layout indexed by plain integers (`0..N` units, `0..M` targets, `0..R` resources):

```
Human spec (JSON/YAML)              CompiledModel (flat contiguous Vecs)
──────────────────────              ────────────────────────────────────
"unit-42": { cpu: 4, ram: 8 }   ──► unit_demands[42 * R + 0] = 4.0
"host-7":  { cpu: 64, ram: 128 }    unit_demands[42 * R + 1] = 8.0
require: os == "linux"              eligible_targets[42] = [0, 3, 7, 12]
```

This buys three huge wins immediately:

1. **Cache locality:** Target capacities and loads sit side-by-side in contiguous `Vec<f64>` arrays (`target * R + r`), so checking a target reads a single CPU cache line instead of chasing pointers.
2. **Pre-filtered eligibility:** Static constraints (label predicates, drained targets, target tiers) are evaluated *once* at compile time. During search, unit `u` only loops over `eligible_targets[u]` — impossible targets are never even touched.
3. **Zero heap allocations in the inner loop:** Scratch score buffers are allocated once before the loop and reused millions of times.

---

## 2. $O(1)$ Incremental Delta Evaluation (Not Full Re-Scoring)

Suppose you have 100,000 units across 2,000 machines, and the solver wants to test moving **one** unit $u$ from machine $A$ to machine $B$.

* **Naive approach:** Move $u$, then loop over all 2,000 machines and all constraints to recompute the total objective score. Cost per candidate move: **$O(N + M)$**.
* **`balancer`'s approach:** Most real-world goals are **separable** — the total score is just a sum of per-target terms (e.g., load variance $\sum_t \text{util}(t)^2$, `soft_capacity` overage, `last_resort` load, affinity cost, `quota_overage`, churn).

Moving unit $u$ from $A$ to $B$ **only changes machine $A$ and machine $B$**. Every other machine's contribution to the sum is unchanged.

[`AssignmentState`](../crates/balancer/src/compiled.rs) keeps running totals (`separable_scores`, per-target loads, group counts, quota usage) so `delta_place_separable` and `delta_move_separable` compute the exact change in score in **$O(R)$ time** (where $R$ is the number of resources, typically 1–4):

$$\Delta \text{score} = \big(f(A - u) - f(A)\big) + \big(f(B + u) - f(B)\big)$$

* **No mutation needed to test a move:** We read the delta without modifying state, and only commit the winning move.
* **Cost drops from ~100,000 ops to ~10 floating-point ops per candidate.**

---

## 3. Smarter Ordering & Staged Search (Not Brute Force)

Even with $O(1)$ move evaluation, searching blindly wastes time. Each engine is designed for a different point on the speed-vs-quality curve:

### `GreedyEngine` ([`greedy.rs`](../crates/balancer/src/solver/greedy.rs))
Places each unit once, but **order matters**. Units are sorted by:
1. **Priority (descending)** — high-priority workloads claim scarce capacity first.
2. **Minimum Remaining Values (MRV, ascending)** — units with the fewest eligible targets go first, before flexible units fragment the cluster.
3. **Demand (descending)** — big items ("rocks") go in before small items ("pebbles"), classic First-Fit Decreasing intuition.

### `LocalSearchEngine` ([`local_search.rs`](../crates/balancer/src/solver/local_search.rs))
Starts from a seed (either the current assignment in `Rebalance` mode or `GreedyEngine`) and runs staged passes:
* **Phase A (Feasibility repair):** Only runs if the starting state violates hard constraints. Repairs violations first (including splitting `splittable` units when needed) before optimizing soft goals.
* **Phase B (Local improvement):** Runs 1-unit moves and 2-unit swaps using incremental deltas.
* **Escaping local optima:** Uses **Late Acceptance Hill Climbing (LAHC)** (comparing a candidate against the score from $L$ steps ago rather than strictly the current step) and **Adaptive Large Neighborhood Search (ALNS)** (temporarily removing a small cluster of units and re-packing them) to jump out of dead ends.

### `ExhaustiveEngine` ([`exhaustive.rs`](../crates/balancer/src/solver/exhaustive.rs))
A branch-and-bound exact solver for tiny problems ($\le 12$ units). Not used in production — it exists as a **mathematical oracle** in tests to verify how close `Greedy` and `LocalSearch` get to the true global optimum.

---

## 4. Divide-and-Conquer Sharding at Scale (`POP` — [`pop.rs`](../crates/balancer/src/solver/pop.rs))

At 500,000 units $\times$ 5,000 targets, even a single-threaded sampled greedy pass exceeds a 5-second budget before placing all units.

`PopEngine` implements **POP (Partitioned Optimization Problems)**:
1. Capability-stratify and partition the $N$ units and $M$ targets into $K$ shards (e.g., $K = 4$ or $8$), routing units only to shards that contain eligible targets (and falling back to `LocalSearchEngine` when cross-shard constraints such as `Spread`, `Colocate`, `Depend`, scoped `Capacity`, or pre-placed hard `Quota` are active).
2. Each shard now has roughly $N/K$ units and $M/K$ targets.
3. Solve each shard in parallel (`rayon`), merge the assignments, and run `verify_independent_full` on the global solution.

Why this works so well:
* **Smaller per-shard working sets & parallelism:** Target load arrays fit cleanly in L1/L2 cache per shard, and shards execute concurrently across cores.
* **Statistical balance:** Because targets and units are stratified across shards, each shard resembles a miniature version of the full fleet, so solution quality stays close to single-pass greedy on unconstrained fleets.

In our `--release` benchmark on `500,000 × 5,000` (2-core VM, 5 s budget), single-threaded `Greedy` hits the 5 s cap at ~302k/500k placed, while 4-shard `POP` places all 500,000 units in **~2.56 s** solver time (**~5.05 s** wall including independent verification, plus ~1.98 s upfront compilation).

---

## 5. Persistent Hot State for Live Traffic ([`session.rs`](../crates/balancer/src/session.rs))

In real systems (scheduling jobs, routing connections), requests arrive one by one. Re-compiling the entire fleet state on every arrival would cost milliseconds.

`Session` keeps the compiled `AssignmentState` **resident in memory**. When a new unit arrives or leaves:
* It runs a single incremental placement or removal against the live arrays — no re-compilation, no full re-solve.
* Result: **~8.2 µs median latency** (~104,000 placements/sec across 500 targets on an unconstrained ~50% utilized fleet).

---

## Summary: Where the Speed Comes From

| Bottleneck in a Naive Solver | How `balancer` Eliminates It | Typical Impact |
| :--- | :--- | :--- |
| String keys & `HashMap` lookups | Flat integer-indexed SoA arrays (`CompiledModel`) | ~10×–50× |
| Full re-scoring on every move | $O(R)$ incremental deltas on separable goals | ~100×–10,000× |
| Scanning invalid targets | Compile-time `eligible_targets[u]` pre-filtering | ~2×–20× |
| $O(N \times M)$ blowup at huge scale | `POP` random sharding into $K$ subproblems | ~$K\times$–$K^2\times$ |
| Re-compiling per live event | Persistent `BalancingSession` in-memory state | ~1,000× |

---

## Honest Trade-Offs (What It Does *Not* Do)

Understanding why something is fast also means knowing its limits:

1. **No optimality proof:** Unlike an exact MIP/LP solver (e.g., Gurobi, HiGHS), `Greedy`, `LocalSearch`, and `POP` are heuristic/metaheuristic engines. They trade mathematical optimality certificates for millisecond speed.
2. **Non-separable goals are slower:** Goals that depend on a global aggregate across all targets (such as `min_max` peak utilization or global Gini balance) cannot be updated in $O(1)$ from just two targets and fall back to full evaluation (`evaluate_dense`).
3. **Sharding can miss cross-shard global constraints:** `POP` excels when constraints are mostly per-target capacity, affinity, and load balance; tight global constraints across all units are better handled by `LocalSearch` or `Greedy` directly.
