# Working in `balancer`

[`CODING_STANDARDS.md`](CODING_STANDARDS.md) is the single owner of coding, modeling, and benchmarking rules for this repository. Read it before making changes. Do not duplicate rules here.

## How We Think

1. **First principles and root cause before code.**
   Before optimizing or adding machinery, measure where time or solution quality is actually lost (iteration rate, cache misses, operator blind spots, initialization overhead). Trace the symptom back to the systemic cause — for example, 1D giant-tour crossover shredding time-window chains, or $O(k^2 n)$ pairwise recomputation in population management — and fix the root cause rather than patching symptoms.

2. **Literature and baselines first.**
   Check published state-of-the-art algorithms, exact lower bounds, and best-known solutions (BKS) before designing a solver change. Most real gains in combinatorial optimization come from cleanly combining complementary, proven neighborhoods with low-overhead data structures, not from inventing ad-hoc heuristics in isolation.

3. **Composable primitives over one-off features.**
   Before adding a new constraint or goal to `crates/balancer/`, check whether the user's requirement can already be modeled with existing primitives (`where_unit`/`where_target`, `soft: bool`, `stickiness`, `damping`) or whether it genuinely requires a new decision variable or hard constraint class. Keep the core small and orthogonal.

4. **Actively try to break your own solver.**
   Our goal is not to claim we are the best; our goal is to find where the solver lags, plateaus, or lacks expressiveness and systematically improve it. Always stress-test on unseen instance families, larger scales, and longer time horizons — especially regimes where you expect a baseline to catch up.

5. **Let raw numbers talk.**
   State claims in plain sentences backed by exact verified numbers. Never use hype adjectives (`groundbreaking`, `unbeatable`, `airtight`, `sharp`, `universal`). Always report single-core (`1T`) and multi-core (`2T+`) separately, along with losses and caveats.

## Before You Commit or Push

1. Run `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace`.
2. Run the `--release` regression benchmarks required by [`CODING_STANDARDS.md#benchmarking--evaluation-protocol`](CODING_STANDARDS.md#benchmarking--evaluation-protocol).
3. Update [`README.md`](README.md) with raw verified numbers and keep **"Known Limitations & Where We Trail"** honest and current.
