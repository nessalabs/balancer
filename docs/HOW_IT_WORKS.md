# How `balancer` Works Under the Hood

A practical guide to how `balancer` represents placement problems, scores moves incrementally, scales across large fleets, and enforces hard constraints independently.

---

## The Short Answer

Most of `balancer`'s speed comes from **problem representation**, **$O(R)$ incremental delta scoring**, **bounded candidate sampling on huge fleets**, and **parallel sharding (`PopEngine`)** — plus zero-GC flat memory layout in Rust.

---

## 1. Compile Once, Solve on Flat Arrays (Representation)

When a user writes a placement problem in JSON/YAML ([`model.rs`](../crates/balancer/src/model.rs)), it uses human-friendly maps and strings (`"us-east-1"`, `BTreeMap` demands, label predicates like `os == macos`).

Running search directly on strings and maps would spend most of its time on hash lookups and pointer chasing. Instead, [`CompiledModel`](../crates/balancer/src/compiled.rs) compiles the problem **once** upfront into a **Structure of Arrays (SoA)** layout indexed by dense integers (`0..N` units, `0..M` targets, `0..R` resources):

```text
Human spec (JSON/YAML)              CompiledModel (flat contiguous Vecs)
──────────────────────              ────────────────────────────────────
"unit-42": { cpu: 4, ram: 8 }   ──► unit_demands[42 * R + 0] = 4.0
"host-7":  { cpu: 64, ram: 128 }    unit_demands[42 * R + 1] = 8.0
require: os == "linux"              eligible_targets[42] = [0, 3, 7, 12]
```

This buys three concrete wins:

1. **Cache locality:** Target capacities and loads sit contiguously (`target * R + r`), so checking a target touches adjacent floats rather than heap-allocated maps.
2. **Pre-filtered eligibility & sparse indices:** Static label predicates and drained targets are resolved once at compile time (`eligible_targets` deduplicated by structured predicate key). Hard/soft quotas use an adaptive $O(\min(|Q_u|, |Q_t|))$ inverted index, scoped capacities use dense per-scope arrays, and colocation uses a zero-allocation `ColocateSlot` tracker in feasible states.
3. **Reusable scratch buffers:** Per-move score deltas are evaluated into preallocated scratch buffers without allocating in the hot loop.

---

## 2. $O(R)$ Incremental Delta Evaluation (Not Full Re-Scoring)

Suppose you have 100,000 units across 2,000 machines and want to evaluate moving **one** unit $u$ from machine $A$ to machine $B$.

* **Naive approach:** Move $u$, then loop over all 2,000 machines to recompute the total objective: **$O(N + M)$** per candidate move.
* **`balancer`'s approach:** Most practical goals are **separable** — the total score is a sum of per-target or per-unit terms (`Balance::Squares`, `Balance::Concentrate`, `SoftCapacity`, `LastResort`, `ReserveSpecialized`, `Affinity`, `ConsistentHash`, `ResourceRatio`, `Pack`, `FixedCost`, `MinimizeMovement`, `MovedResource`, `QuotaOverage`).

Moving unit $u$ from $A$ to $B$ only changes terms involving $A$ and $B$ (and any quotas matched by $u$). [`AssignmentState`](../crates/balancer/src/compiled.rs) keeps running totals so `delta_place_separable` and `delta_place_part_separable` evaluate the exact score change without mutating state, in **$O(R + |Q(u, t)|)$** time.

---

## 3. Pluggable Solver Engines

Every engine implements `balancer::Solver` and passes its output through [`verify_independent_full`](../crates/balancer/src/verifier.rs) against the raw `Problem`:

### `GreedyEngine` ([`greedy.rs`](../crates/balancer/src/solver/greedy.rs))
Places units in a single constructive pass ordered by:
1. **Priority (descending)** — high-priority workloads claim scarce capacity first.
2. **Minimum Remaining Values (MRV, ascending)** — constrained units go first before flexible units fragment capacity.
3. **Demand (descending)** — larger demands first (First-Fit Decreasing intuition).

Under `Rebalance` with `MaxChurn`, it switches to a 3-phase pipeline: anchor valid homes, repair drained/infeasible placements first, then execute voluntary moves ranked in a lazy max-heap so limited churn buys maximum objective improvement. On large fleets (`eligible_targets > 512`), it samples a bounded target window (with linear fallback scan so tight fleets do not drop units).

### `LocalSearchEngine` ([`local_search.rs`](../crates/balancer/src/solver/local_search.rs))
Starts from `initial_assignment` (in full `Rebalance` mode when feasible or coupled via `MaxChurn`/movement/damping/transient capacity) or a `GreedyEngine` seed (including uncoupled infeasible `Rebalance` starts) and runs staged neighborhoods:
* **Phase A / A1 (Feasibility & Ejection Repair):** Repairs overloaded/violating starts using incremental `delta_violation_place` across `Capacity`, `Quota`, `Drain`, `Spread`, `MaxChurn`, and `MaxDistinctGroups` (with budget-checked fallback that never overwrites state with a timed-out prefix), plus indexed 1-hop, 2-hop, 2-unit eviction, and `Depend` provider-pull chains for unplaced units.
* **Phase B / C (Local Improvement):** Incremental 1-moves, 2-swaps, un-split/re-split optimization, and (when `PeakQuotaUtilization` is present) shifted log-sum-exp smoothing + conditional-expectation MGF rounding + bottleneck ejection chains.
* **Phase D (Escaping Local Optima):** Late Acceptance Hill Climbing (LAHC), adaptive multi-operator LNS (roulette-wheel destroy weights updated by improvement), 3-way/2-for-1 swaps (`TightPack`), and smoothed facility-simplex dual warm-starting ([`dual_field.rs`](../crates/balancer/src/solver/dual_field.rs)) for `FixedCost` / capacity-constrained `Affinity` problems.

### `PopEngine` ([`pop.rs`](../crates/balancer/src/solver/pop.rs))
Implements capability-stratified **POP (Partitioned Optimization Problems)**:
1. Partitions targets in snake-order by capacity within each `(drained, tier, labels)` stratum across $K$ shards, and routes units only to shards that contain eligible targets.
2. Allocates remaining global hard-quota headroom (`shard_pre_used + (limit - global_pre_used) / K`) so merging shards respects global quota bounds.
3. Solves shards in parallel with `rayon` and merges results.

When constraints or goals cannot be safely decomposed across shards (`Spread`, `Colocate`, `Depend`, scoped `Capacity`, scoped `MaxDistinctGroups`, `ConsistentHash`, `PeakQuotaUtilization`, or tight global churn limits), `PopEngine` automatically delegates to `LocalSearchEngine`.

### `ExhaustiveEngine` ([`exhaustive.rs`](../crates/balancer/src/solver/exhaustive.rs))
A depth-first exact enumeration solver for small atomic problems (rejects splittable units with `SolveError::Unsupported`). Not meant for production fleets — it acts as an exact oracle in tests and differential fuzzing.

---

## 4. Persistent Hot State for Live Traffic (`Session` — [`session.rs`](../crates/balancer/src/session.rs))

For live arrival streams where tasks arrive one at a time, recompiling the cluster on every request costs milliseconds.

[`Session`](../crates/balancer/src/session.rs) keeps the compiled `AssignmentState` resident in memory and places/removes individual dynamic units incrementally in **microseconds** (with a bounded-window scan and full-scan fallback on `M > 256` targets). It supports hard & soft `Quota` (`QuotaOverage`), `Affinity`, `ConsistentHash`, unscoped & scoped `Capacity` (including `transient`), `Drain`, `Require`, `Spread.max_per_scope`, `MaxDistinctGroups`, `Colocate`, and `Depend`. To keep this contract honest, `Session::new` explicitly returns `Err(SolveError::Unsupported)` if given batch-only rules (`Splittable`, `Spread.min_scopes`, `MaxChurn`, `Damping`, or batch goals `Balance::{Linear, Max}`, `PeakQuotaUtilization`, `MinimizeMovement`, `MovedResource`) rather than silently ignoring them.

---

## Honest Trade-Offs

1. **No optimality proof on heuristics:** `Greedy`, `LocalSearch`, and `POP` are heuristic/metaheuristic engines — only `ExhaustiveEngine` (and exact 1-unit exhaustive scans) prove optimality.
2. **Non-separable goals are slower:** Goals depending on a global aggregate (`Balance::Max`, `Balance::Linear`, `PeakQuotaUtilization`) require full evaluation (`evaluate_dense`) rather than $O(R)$ two-target deltas.
3. **Sharding trades global optimality for throughput:** `PopEngine` gives near-linear parallel speedup on large separable fleets (see verified timings in [`README.md`](../README.md)), while automatically delegating cross-shard topology constraints to `LocalSearchEngine`.
