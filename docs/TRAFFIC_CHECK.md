# Checking sticky traffic placements

Use `balancer::traffic` to check a proposed map or try a direct nominal repair. This API leaves the batch solver, online Session and request routing unchanged.

The checker below tries a two-slot forecast with one key and a proposed move from server 0 to server 1. The move costs three. The current budget of four covers it. The destination has room for the two extra units in either slot.

```sh
cargo run --release -p balancer --example traffic_check <<'EOF'
{"snapshot":{"keys":[{"owner":0,"work":[2,2],"pinned":false,"weight":3}],"budget":4,"capacity":[[1,1],[2,2]]},"owners":[1],"bursts":[{"total":2,"peaks":[2,2]}],"inlet":[2,2],"requested":2,"queues":[{"service":[1,1],"limit":0,"initial":0},{"service":[4,4],"limit":0,"initial":0}]}
EOF
```

Expect `{"moved":3,"status":"safe"}`. Only `safe` permits the map under the submitted assumptions. The example uses bounded checking. On `unresolved`, leave the request unapproved or repeat the check offline with `allow_flow=true`. A shortfall gives the largest proven budget below the request. A nominal violation fails even with no extra work. Malformed or rejected input does not authorize a change.

### Combining servers

A bounded check brackets each server’s largest tolerable budget between a lower and upper bound. Take the minimum of all lower bounds and the minimum of all upper bounds. Equality proves the global value even when an individual queue remains ambiguous. Any violation at zero burst takes precedence. Checking additional servers can take longer than stopping on the first ambiguity.

An inexpensive sufficient test skips the interval table when the maximum nominal end-of-slot backlog plus the smaller of the current request cap and the sum of resident burst allowances fits the queue limit. The nominal backlog bounds the net nominal input of every interval ending there. The added amount bounds the extra input of each such interval.

## Controller responsibilities

* Supply the actual applied owners, one stable integer index per key and site, and 1–512 slots of arrivals, service and nominal capacity in common units. The same owner applies over all slots. Queue service occurs at the end of each slot. Capacity constrains nominal work only. Enforce physical site exclusions separately.
* Give `Snapshot::verify` the proposed owners. It checks dimensions, pins, nominal capacity and charge. `repair()` only tries direct moves. Failure is inconclusive. Even a successful repair needs a queue check. Require `certify_map` to return `Safety::Through(requested)`. Empty queues can still fail if the initial backlog is too high.
* With `MovementHistory::prepare`, pass a fresh snapshot with the full budget. Debit each committed event's historical charge while age is strictly below the window, apply pins while age is strictly below the cooldown, and keep manual pins. Ages and durations share one clock. Remap event indices before each call. Without history pass the remaining budget and cooldown pins. Account for retired keys externally. Never debit twice.
* Recheck the map and ledger version before applying a plan. Record every changed owner including zero-charge moves. Sum of charges and number of moved keys are different metrics. Forecast errors, temporary migration load, future feasibility and request latency remain the controller's responsibility. A cheap move can pin the wrong key for the next forecast.
* Keep a `BurstIndex` per relevant channel for incremental updates. Supply rows only for its members and maintain local IDs. On an ownership change update both channels and nominal loads. Do not reuse a result after inputs change. Bounded checking on a retained index costs quadratic time and workspace in slots after edits. The fixed-map wrapper also reads and groups the keys. Exact fallback can build a graph proportional to keys times slots and has no elapsed-time guarantee.
