# Traffic reassignment experiments

The [planner](../../docs/TRAFFIC.md#opt-in-coordinated-reassignment) uses conservation of nominal work to search for simultaneous exchanges. The [two-copy cut derivation](../../docs/TRAFFIC_CUTS.md) asks a different question. Can an interval force keys to stay together before we start searching? The test found no such pairs on these two sets, so it stays outside the solver.

## Reproduce the checks

From the repository root, build the Rust example and use Python 3.12 with OR-Tools 9.15.6755. The Python dependency is only for these experiments.

```sh
cargo build --release -p balancer --example traffic_safe
python3.12 -m venv /tmp/balancer-traffic-venv
. /tmp/balancer-traffic-venv/bin/activate
python -m pip install ortools==9.15.6755
python -B research/traffic/contraction.py
python -B research/traffic/potential.py
python -B research/traffic/replay.py target/release/examples/traffic_safe
```

* [contraction.py](contraction.py) compares a two-copy directed cut against every separating bipartition on small instances. It constructs transfer witnesses, compares the grouping algorithm against all pairs and checks the implications for every admissible three-site partition. The selected aggregate budgets are deliberately tight. The experiment uses small integers within signed 64-bit flow limits.
* [potential.py](potential.py) screens every contiguous interval using upper bounds on the cost of separation. An interval with a positive screen still needs a flow test. In the recorded run, zero intervals reached that stage.
* [banks.py](banks.py) regenerates both synthetic sets and checks their original SHA-256 digests. Only the requests go to Rust. Witnesses are feasible upper bounds on movement expense.
* [replay.py](replay.py) runs the ordinary and opt-in modes at 2,000 rounds. [verify.py](verify.py) checks each witness and returned placement against the original pins, history, charge, capacity and every queue interval using independent max flows. The replay rejects changed resolved answers and false infeasibility on these feasible inputs. It checks feasibility and accounting. It does not independently certify every optimality label.

## Results and interpretation

The original timing experiment used one Apple M5 worker per solver, persistent warmed JSON-lines processes, interleaved order and a 250 ms deadline including pipes and decoding. Success required a verified placement in each of three passes. The included replay checks the two Rust modes without a deadline. It does not recreate the timing harness or the external baseline.

| Family | Default Rust | Rust with exchanges | Cases |
|---|---:|---:|---:|
| Mixed key sizes and positive background traffic | 6 | 12 | 12 |
| Static site envelopes | 12 | 12 | 12 |
| Two displacement cycles with shared bottlenecks | 12 | 12 | 12 |
| Service dip and overlapping queue violations | 12 | 12 | 12 |
| **First set** | **42** | **48** | **48** |
| Uniform queue headroom | 0 | 0 | 12 |
| Irregular queue headroom | 1 | 1 | 12 |
| Larger queue reserves | 9 | 9 | 12 |
| **Additional queue set** | **10** | **10** | **36** |

The first set was generated independently and held out until the solver and protocol were frozen. It includes shuffled key and site labels, pins, recent charges, cooldowns and zero-cost changes. All 42 shared answers were identical, with a combined movement charge of 2,745 across 284 key changes. All six new successes came from the first family. A custom single-worker CP-SAT transfer heuristic solved 23 of 48. Aggregate charge tied at 1,284 on those 23 cases. This comparison covers that particular restricted baseline.

The second set loosens nominal capacities and displaces three keys per site. An offline prototype tried matching both incoming nominal work and incoming work plus clipped peaks near the single-slot service boundary. It solved 19 of 36, gaining nine only in the uniform case. A variant that relaxed the number of near-tight slots gained four irregular cases, lost four uniform ones and missed seven individual deadlines. Both remain outside the Rust planner. Single-slot checks alone cannot verify a multi-slot queue.

All cases have planted feasible placements. These experiments cannot measure false acceptance across arbitrary workloads, performance on infeasible inputs, production request latency or a general speedup.
