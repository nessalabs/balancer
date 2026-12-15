# Incremental repair under mixed inlet limits

Use `balancer::traffic::IntervalBank` to track a fixed list of inclusive intervals on one channel. This is an opt-in complement to [BurstIndex](TRAFFIC.md). The bank owns its keys and limits. A successful check is exact for every requested interval. Missing intervals give no guarantee. To certify an entire queue, check every interval from the queue recurrence or use the existing queue API. No dispatch or routing policy changes automatically.

```rust
use balancer::traffic::{Burst, IntervalBank};
let keys = vec![Burst { total: 4, peaks: vec![4, 0, 4] },
                Burst { total: 4, peaks: vec![0, 4, 0] }];
let mut bank = IntervalBank::new(keys, vec![4, 0, 4], &[(0, 2), (0, 1)])?;
assert_eq!(bank.solve(), &[4, 4]);
bank.replace(1, Burst { total: 4, peaks: vec![0, 4, 4] })?;
assert_eq!(bank.solve(), &[8, 4]);
bank.set_inlet(&[4, 0, 2])?;
assert_eq!(bank.solve(), &[6, 4]);
# Ok::<(), balancer::traffic::Error>(())
```

Use `try_solve()` to recheck only the saved witnesses after an edit. None means inconclusive. Never interpret it as permission to use the last answer. `solve()` may rescan keys and run full flows. Inspect `stats()` after a dirty evaluation. `table_bytes()` excludes raw keys, allocation overhead and transient scratch. The caller must retain the identity of keys and update all relevant channels.

## A sufficient condition for a cut to survive

Within one interval, key k has budget b[k], peak p[k,t], inlet g[t]. Write p[k,S] for the sum over slots in S. Define r(S) as the sum over k of min(b[k], p[k,S]). Separate the interval into three disjoint groups A, C and B. For every key consider a pre-inlet allocation made by greedily spending its budget up to its peaks in any order that puts A first, C second and B last. Keys can disagree about the internal orders. Write z[t] for the resulting total at t.

If z[t] ≤ g[t] on A and z[t] ≥ g[t] on B, define the residual budget c[k] = max(0, b[k] − p[k,A]). The exact maximum extra work is

    F = r(A) + sum(g[t] for t in B)
        + min over S contained in C of
            sum_k min(c[k], p[k,S]) + sum(g[t] for t in C outside S).

No sign condition applies on C. Even when C is empty, this is useful. It compresses a primal and a cut into slot totals and replayable orders. A slot with inlet at least the singleton rank can be placed first in A without storing its per-key allocation. Check this guard again after edits. If lost, move the slot to the explicit order and rebuild the row.

**Upper bound.** For every S contained in C, at most r(A union S) can reach A union S. All other slots are bounded by their inlet. The identity r(A union S) = r(A) + sum over k of min(c[k], p[k,S]) gives the displayed bound.

**Attainability.** Keep the greedy allocation on A. In C, use a maximum flow with key capacities c and the original cell and slot capacities. The min-cut theorem gives the inner minimum. For every key it uses at most min(c[k], p[k,C]), the amount spent greedily in C. Thus at least as much budget remains for B as before. Keep the old B allocation and delete excess to meet each inlet. This is feasible and attains the bound. Zero peaks, disconnected supports, tied cuts and correlated allowed arrivals need no special assumption. Integer capacities ensure an integer optimum.

**Sensitivity.** For a fixed order, updating a key from x to x' changes z by exactly its new greedy vector minus its old one. With inlet changes Δg, the updated margin on A is (g − z) + Δg − Δz. On B it is (z − g) + Δz − Δg. Nonnegative margins and valid singleton guards suffice. Failure of this sufficient test does not prove that the old minimum cut is wrong. The middle can switch between up to 16 cuts without invalidating the outer proof. The identity holds for any middle size. The implementation limits it to four to keep work bounded, then falls back to ordinary maximum flow when necessary.

## Representation and repair

A block of up to 64 keys shares a slot permutation. Blocks agree on the groups. Construction orders slots by their deficit relative to the processed fraction of total inlet. These choices affect how often a proof succeeds. They are not assumptions in the proof. Replaying a changed key subtracts its old contribution and adds the new one. When the middle is active, update its subset ranks similarly.

If a check fails, try reordering a few blocks, then temporary transfers inside a group. A direct transfer moves work of a single key from surplus to deficit while respecting both cell caps. Each key is visited at most once in this temporary pass. Group totals for that key are unchanged. A temporary proof never mutates the retained allocations. Larger repairs try new partitions, including a middle formed from slots close to their inlet. Only the signed checks and exact ranks authorize an answer. Full-flow fallback also supplies a cut to try next time.

For K keys, Q rows, horizon T and E replacements, direct replay plus recheck costs O((E+1) Q (T + 2^c (c+1))) with c ≤ 4, plus O(ET) singleton work. Retained auxiliary memory is O(QT + sum over rows of explicit width times ceil(K/64) + Q 2^c). The block factor is a constant saving. Memory is still linear in K for a fixed block size. Asking for all intervals makes Q quadratic in T. Rebuilds can scan every key for every row and unresolved rows can still need exact flow. There is no guaranteed speed ratio.

The argument uses the max-flow/min-cut theorem, greedy optimization over capped sums and submodular contraction. It makes no claim to be the first use of these tools. The speed measurements concern fixed schedule verification only. They imply no bound on production response latency or placement optimality.
