# Coding & Benchmarking Standards

This document is the single source of truth for engineering, modeling, and evaluation standards in `nessalabs/balancer`.

## 1. Correctness & Independent Verification

- **Never trust solver-internal state.** Every solution returned by any engine must be verified directly against the raw input (`verify_independent_full` in `crates/balancer/`, `verify_routes` in `crates/balancer-cvrp/`, or official external checkers such as Google's ROADEF `solution_checker` and EURO-NeurIPS `environment.py`).
- **Negative tests are mandatory.** Every new constraint, goal, or placement mode must include:
  1. A positive test verifying solver feasibility and exact objective values.
  2. A negative test proving the independent verifier catches an illegal assignment.
  3. A YAML/JSON roundtrip test (`Problem::to_yaml` -> `Problem::from_yaml`).
- **Honest status reporting.** `SolveStatus::Optimal` may only be returned when optimality is mathematically proved (`ExhaustiveEngine` or exact single-unit bounds). Heuristic and budgeted runs return `Feasible`, `Partial`, or `Infeasible`.

## 2. Rust Quality & Performance Discipline

- **Safe Rust by default.** Keep the workspace 100% safe Rust (`0` `unsafe`). Only introduce `unsafe` if profiling proves it is critical and the invariant is documented and audited.
- **Zero warnings.** Every commit must pass:
  ```bash
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  ```
- **Zero-allocation inner loops.** Hot evaluation paths must operate on flat contiguous memory (`target_used`, `dist_mat`, reusable workspaces) with $O(1)$ or $O(D)$ incremental deltas. Do not heap-allocate (`Vec::new`, `clone`, `BTreeMap`) inside per-move, per-pair, or per-iteration inner loops.
- **Zero overhead when unused.** Optional features (`target_demand`, `splittable`, `soft` quotas, `transient` capacity) must take fast paths that add zero memory or CPU overhead to problems that do not use them.
- **One current contract.** Reject unknown fields on declarative specs (`#[serde(deny_unknown_fields)]`). Do not add compatibility shims or duplicate representations without an explicit requirement.

## 3. Model & Primitive Design

- **Prefer orthogonal composition.** Before adding a new `ConstraintSpec` or `GoalKind`, verify whether it is:
  - Already expressible via existing fields (e.g. `stickiness` + `damping` for weighted move penalties),
  - A general softening of an existing hard constraint (`soft: bool` + hinge overage goal), or
  - A genuinely new decision variable or constraint class (e.g. continuous `SplitSpec`, resource-weighted `MaxChurn`).
- **Maintain exact incremental parity.** Any new goal or constraint added to `CompiledModel` must keep `AssignmentState`'s incremental deltas (`delta_place_part_separable`, `place`, `unplace`) strictly equal to full re-evaluation, and must be handled cleanly across `GreedyEngine`, `LocalSearchEngine`, `PopEngine`, and `verify_independent_full`.

## 4. Benchmarking & Evaluation Protocol

- **Apples-to-apples comparisons.** Compare against external baselines (e.g. C++ `HGS-CVRP`, C++ `HGS-VRPTW`, Meta `rebalancer`, HiGHS MILP) on the **same CPU**, **same seed**, **same time budget**, and **exact same distance/objective matrix**.
- **Separate 1T from multi-core.** Always report single-core (`1T`) results next to multi-core (`2T+`) results so algorithmic speed is never conflated with thread count.
- **Generalization check (anti-overfitting).** Never tune parameters to one benchmark suite. Validate algorithmic changes on:
  1. At least one **unseen benchmark family** with different structure/geometry (e.g. `Golden_9`–`20` for CVRP; Solomon `C`/`R`/`RC` for VRPTW), and
  2. **Multiple time horizons** (short 1–5 s real-time budgets *and* long 30–60 s convergence runs) to check whether the solver plateaus or baselines catch up.
- **Pre-commit regression gate.** Before committing changes to `crates/balancer/`, build `--release` and run the scale and streaming regression checks:
  ```bash
  cargo build --release -p balancer-cli
  ./target/release/balancer bench --large --shards 4
  ./target/release/balancer stream --targets 500 --events 10000
  ```
  Confirm no regression in compile time, solve time, throughput, or p50/p99 latency.
- **Raw, honest documentation.** In [`README.md`](README.md), report raw verified numbers (exact costs, gaps, feasibility counts, budgets, and thread counts). Maintain the **"Known Limitations & Where We Trail"** section whenever a benchmark reveals a weakness or unsupported constraint.
