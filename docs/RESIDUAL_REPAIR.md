# Exact repair when a compact traffic certificate fails

An interval is a set of consecutive slots on **one** channel. A key k can contribute up to b[k] units in total and up to p[k,t] per slot. The aggregate per slot cannot exceed g[t]. We want the maximum admissible work F on each requested interval I. These are separate maximizations. The maximizing bursts need not be simultaneous. The result alone says nothing about dispatch quality, churn or observed latency.

Use `IntervalBank::with_residual_budget(keys, inlet, &ranges, 64 << 20)` for an example budget of 64 MiB. The ranges are inclusive. `new` keeps the [compact algorithm](INTERVAL_REPAIR.md). Both return the same exact values. A zero budget disables the two shortcuts below. `residual_bytes()` counts additional retained payload including a shared table if used. `table_bytes()` includes the compact index too. Neither bounds input data, heap overhead, transient graphs or latency. Replacement must preserve key IDs and horizon. Shapes are checked before mutation.

## Why only the damage needs repair

Let p[k,A] denote the sum of the peaks over A and r(A) the sum over keys of min(b[k],p[k,A]). Every subset D of I gives an upper bound

    U(D) = r(D) + sum_{t outside D} g[t].

Each key contributes at most its rank on D and the other slots cannot beat their inlets. The minimum is F by max-flow/min-cut on the source → keys → slots → sink network. For fixed slot sides, each key independently takes the cheaper of cutting its total or its peaks on D.

Keep an allocation x that spends each key's entire usable budget min(b[k],p[k,I]) subject to peaks, before enforcing the inlets. Write z[t] for its total on t. Drop excess independently in each slot. The clipped value P = sum min(z[t],g[t]) is feasible, since dropping work only relaxes upper bounds.

Maintain a set D with z(D) = r(D). Each key attains its own bound there. To replace a key, subtract its old contribution and spend its new budget on D first, then on the complement. This preserves tightness even if the optimal cut changes. For each side, fill available headroom before overflowing. With the other keys fixed and the amount per side fixed, no assignment can fit more than the smaller of that amount and the sum of peak-limited headrooms. This rule attains that bound. It need not jointly optimize several edits.

Write [a]+ = max(0,a). Subtraction gives an exact identity for any such tight D.

    U(D) - P = sum_{t in D} [z[t]-g[t]]+ + sum_{t outside D} [g[t]-z[t]]+.

If the signs agree, the old proof survives. At the previous solved state each term was zero. Since positive part is 1-Lipschitz, immediately before repair

    0 <= F_new - P_new <= U_new(D) - P_new
       <= ||(z_new-g_new) - (z_old-g_old)||_1
       <= ||g_new-g_old||_1 + sum_{edited k} ||x_new[k]-x_old[k]||_1.

The last sum needs only the net changes per key. This bound applies between solved states of a retained allocation. It does not cover first construction. The gap can overestimate required work when a different cut wins. All formulas here use mathematical integers.

## How the proof changes

Use a directed edge u → v if some key has x[k,u] > 0 and x[k,v] < p[k,v]. A shortest path from any overfull slot to any underfull slot never needs one key twice. Its first donor could reach that key's last recipient directly. Push the minimum of endpoint imbalance and all edge capacities witnessed along the path. This preserves every key's budget and peaks, leaves intermediate loads unchanged and raises P by the positive integer pushed. **The number of augmentations is at most F_new − P_new before repair**, hence bounded by the edit inequality above, regardless of how many untouched keys there are.

When no path exists, take D to be all unreachable slots. They contain every deficit and no surplus. No edge enters D. A key with any allocation outside D must fill all its peaks inside D. A key entirely in D attains its rank there too. Thus D is tight and P = U(D) = F. This is an exact stopping rule.

While D stays tight, edges into D are impossible. If all deficits are inside D, skip outside sources and regard every outside slot as reachable for the final cut. This adds no deficits to the reachable side. A push crossing out of D disables the shortcut until a new cut is proved.

A residual stores a u32 per key and slot, and two bit columns per slot for positive allocations and unused peaks. Intersect the source and destination columns to find an edge witness. Once an intersection is known empty, only a changed key can make it nonempty. After changing a key, re-enable its current donor × receiver pairs. These are candidates only. A cursor changes the scan order and never truncates a search.

For n keys and interval width w, the main payload is 4nw + 16w ceil(n/64) bytes, plus O(w²) cursor and mask storage. A breadth-first search can still take O(w² ceil(n/64)) word checks. A large change in one key or the inlets can require many paths. The edit bound does not imply a constant wall-time speedup. In particular, a single shift of n units between two slots with n unit keys can require n augmentations.

Consider promotion in input order on a second local failure at fixed limits or before an explicit graph solve, only if the allocation fits the remaining budget. With no room, the ordinary exact fallback remains available. A dense row facing a changed inlet gets n search iterations. If unfinished, discard the partial state, rebuild from current keys and certify again. This is a work heuristic for that attempt. It imposes no deadline on the complete solve. There is no general eviction policy.

## Opening only the blocks that can change a cut

Before allocating a dense residual, the bank can keep each untouched 64-key block in its original greedy order. The sparse state keeps a separate load vector and exact allocations only for blocks it opens. The compact state continues to receive every edit, so an unsuccessful attempt can be discarded. Free slots are contracted as in the compact method. Loss of their guard invalidates this sparse state.

Run the surplus-to-deficit search using only open blocks. At a failed search, call the reachable slots R and their complement D. A greedy key in a closed block can move work from R into D only if some R slot precedes a D slot in the block order. Otherwise the key already spends as much as possible in D. This rules out a whole block by reading its permutation. For orders with an inversion, replay keys until finding a positive allocation in R followed by an unfilled peak in D on the same key. Open that block and restart. Exhausting all possible crossings proves D tight globally. With no path to a deficit, clipped work equals the cut cost. Restricted paths increase feasible work even if a shorter path exists through closed blocks.

Edits to a saved sparse row use the block order. If a replacement creates a crossing, the old cut is no longer trusted. Thus the earlier bound using the old tight set applies only while its rank equality holds. For an arbitrary old cut D, the exact gap is the signed-imbalance sum **plus r(D) − z(D)**. This additional term can change even if the assigned work stays fixed. A replacement can expose more capacity on D without having used it yet.

A bound still holds when free slots remain valid and the active set stays fixed. Use the contracted ranks on active slots, after each key spends its free-slot allowance. Write old and new for the solved state and edited state before repair. Let delta denote new minus old. Then

    successful pushes <= F_new - P_new <= U_new(D) - P_new
       <= sum_{edited k} [delta r_k(D)]+
        + sum_t [z_old[t] - z_new[t]]+ + ||g_new - g_old||_1.

Indeed U_old(D) = P_old. On D, a decrease in min(z,g) costs at most the loss of load plus the absolute inlet change. Off D use g − min(z,g) = [g − z]+ and the same bound. The remaining term is the change in rank on D. Free-slot work cancels from the upper and lower bounds. This proof does not require the replaced key to preserve the old cut.

The current limits are 64 open blocks, 2,048 pushes and at most n key probes per attempt. These are work heuristics. The bank discards an inconclusive search and can still use its dense or ordinary exact solver. When all blocks would fit the search and dense storage is affordable, the bank uses dense storage directly. In the worst case block inspections still touch the entire input. Key order can affect performance.

When the graph fallback omits edges to zero-inlet slots, those slots are assigned to the source side of the recovered cut. Each pays zero and no key-to-slot edge can then cross into it. Treating the omitted vertices as unreachable rank-side slots could produce a cut more expensive than the flow.

## When many intervals fail together

There is also an exact way to avoid storing any per-interval flow. For an ordinary key assume every pair of positive peaks that can occur together in a requested interval is at most d slots apart. A key whose total covers all its peaks is additive and needs no history. Zero-budget keys also need none. The earliest left endpoint of a query containing t determines which earlier peaks can coexist with t. Only the fixed query set matters.

Scan D in time order. Including t increases a key's rank by

    min(p[k,t], [b[k] - sum_{s in D before t} p[k,s]]+).

For ordinary keys this depends only on the previous d membership bits m. Sum this increment over keys in one table C[t,m]. A replacement subtracts the old key and adds the new one. For each requested interval start with empty history. Excluding t costs g[t], including t costs C[t,m]. Shift in the decision and retain the cheapest prefix per new mask. Induction on t proves exactness because all completions of equal histories have identical future costs. Minimize over the final masks.

For a set H of e exceptional keys with arbitrary spans, each term min(b[k],p[k,D]) is the minimum of two additive choices. The minimum over cuts and over these choices commutes. For every subset A of H, pay the totals of H minus A once and add the peaks of A to the inclusion cost of each selected slot. Take the cheapest sweep. This trades one exceptional key for one bit, regardless of how many slots it spans. It does not require independence of bursts.

The table takes O(T 2^d) words for T slots. Each replacement takes O(T 2^d) work and a dirty solve takes O(2^e (T(1+e) + 2^d sum_I |I|)). The implementation minimizes d+e at construction within four combined bits and the byte budget, breaking ties toward fewer exceptional keys. Four reuses the compact solver's existing small-state limit. It is an engineering choice. The general identity holds for any d and e. During a batch the bank maintains the ordinary contributions even if the exception budget is exceeded temporarily. It keeps a bounded list of wide IDs and counts any additional wide keys. For an unlisted old key, recomputing its width when that counter is positive determines whether to subtract an ordinary contribution or decrement the counter. A table with untracked keys or too many combined bits cannot answer a query. In this case `try_solve` returns None. At `solve`, reconsider the width using the current keys, rebuilding the compact rows only if the table still cannot fit. This can be expensive. When every inlet covers its singleton rank, the all-included cut is attained and the table can evaluate it directly.

All DP additions of potentially unbounded inlet costs saturate at u64::MAX. All costs are nonnegative and the all-included cut costs at most the sum of key totals, strictly below u64::MAX under the validated shape limits. Saturation cannot change the optimum.

### Scope and prior ideas

This is an application of classical flow duality, exchange on sums of capped modular ranks, and variable elimination with a small boundary. Relevant background includes [Edmonds and Karp on shortest augmenting paths](https://doi.org/10.1145/321694.321699) and [Dechter on bucket elimination](https://doi.org/10.1016/S0004-3702(99)00059-4). The reusable observations here are the signed edit bound with a maintained tight set and the trade between recent slots and exceptional keys across a fixed family of queries. No literature priority or universal speed claim is implied.
