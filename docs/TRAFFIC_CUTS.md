# When two traffic keys must stay together

Two keys can compete for the same burst allowance. A server that hosts both can budget for their combined worst case. Splitting them can force two servers to reserve that allowance independently. How large can this extra reservation be?

For one interval, a pair of directed flow networks gives the exact answer under a pooled headroom constraint. **If the extra reservation exceeds the unused headroom, the keys must share a server.** This is a research result for the [sticky traffic model](TRAFFIC.md). The test stays outside the planner because [neither evaluation set benefited](#measurements).

## A small example

Two keys each admit two extra units in a single slot. The shared request limit is three and the inlet allows at least three. Together they require three units of headroom. Apart they require two each, even though a single trace cannot deliver four. Each server must be safe on the trace worst for it.

With total headroom three, any feasible placement must keep the pair together. With four, the pooled constraint permits a split. Individual limits still matter. Headrooms of three and one force both keys onto the first server even though the pooled test permits separation.

## From queue safety to a cut

Fix any contiguous interval $I$ and the full set of keys $K$. Let $W(X)$ be the nominal work of keys $X$ over $I$. A server $s$ has interval allowance

$$
H_s = L_s + \sum_{t\in I} c_{st} - \mathbf{1}_{\min I=0} Q_s^0,
\qquad D = \sum_s H_s - W(K),
$$

where $L_s$ is its queue limit, $c_{st}$ its service and $Q_s^0$ its initial backlog. Let $F(X)$ be the maximum total extra work possible on $I$ from keys in $X$. Each key has an allowance $b_k$, each cell a peak $p_{kt}$, each slot an inlet limit $g_t$, and the entire request a limit $R$. Zero extra work outside $I$ is allowed. The usual capacitated flow network gives

$$
F(X)=\min\left(R,\min_{U\subseteq I}
\left[\sum_{t\in I\setminus U}g_t+
\sum_{k\in X}\min\left(b_k,\sum_{t\in U}p_{kt}\right)\right]\right).
$$

Here $U$ contains slots on the sink side of a cut. For each key the cut can either pay its row allowance or pay its arcs to these slots. The outer minimum accounts for the shared request limit.

For a partition into resident sets $T_s$, robust safety requires $W(T_s)+F(T_s)\le H_s$ on every server. Summing yields the necessary aggregate condition

$$
\sum_s F(T_s)\le D.
$$

Restricting one feasible trace to disjoint subsets proves subadditivity. In particular, $V=F(K)\le\sum_s F(T_s)$. If $D<V$, the interval already rules out every map. Otherwise define, for distinct keys $i,j$,

$$
z(i,j)=\min_{i\in X,\ j\notin X}
\big[F(X)+F(K\setminus X)\big].
$$

**Separation criterion.** In the relaxation with at least two unrestricted servers and only the aggregate condition, a split is possible exactly when $z(i,j)\le D$.

* Given a feasible split, merge every server except the one holding $i$. By subadditivity this cannot increase the sum, so $z(i,j)\le D$.
* Given a minimizing bipartition with cost at most $D$, use its two sets as the two nonempty servers. This satisfies the aggregate condition.

Hence $z(i,j)>D$ forces co-location in the full problem too. Equality permits a split in the relaxation. Even if every pair can split separately, simultaneous separation may fail. With three unit keys, a shared cap of one, and $D=2$, every bipartition costs two but three occupied servers cost three.

## Computing the separating cut

Create a shared vertex for every key. Use two copies of the following paths, one pointing forward from the keys to the sink and one pointing backward from the source to the keys. Only the shared key vertices connect the copies.

| Forward arc | Capacity |
|---|---:|
| Shared key → private row | $b_k$ |
| Private row → slot | $p_{kt}$ |
| Slot → aggregator | $g_t$ |
| Aggregator → sink | $R$ |

In the reversed copy, the source replaces the sink. Pin $i$ to the source side and $j$ to the sink side. For any fixed set $X$ of source-side key vertices, the remaining cut choices are independent. The forward copy costs $F(X)$ and the reverse copy costs $F(K\setminus X)$. Minimizing the directed cut over the unpinned vertices therefore computes $z(i,j)$.

The [small-integer experiment](../research/traffic/contraction.py) uses pin arcs of capacity $2R+1$, larger than every minimum cost with both pins respected. For wide integers, contract the pinned vertices with their terminals or use checked wider arithmetic.

## A constructive interpretation

Let $d=z(i,j)-V$. Among two maximum burst allocations, **$d$ is the largest amount of extra work that can shift from $j$ to $i$ while every other key’s total remains unchanged.** The slots carrying each key’s work may change.

For the upper bound, suppose two such allocations differ by $a$. For a separating set $X$ containing $i$, take the larger total on $X$ from the first allocation and the larger total on its complement from the second. Their sum is $V+a$. Hence every separating cut costs at least $V+a$, so $a\le d$.

For attainability, replace the source-to-$i$ and $j$-to-sink pin capacities by $d$. A cut crossing either pin now costs at least $V+d$ by subadditivity. A cut crossing neither still costs at least $z$, and a minimizing separating cut has cost exactly $z$. Thus the maximum flow has value $V+d$.

Each graph copy can carry at most $V$ through its aggregator, and each pin at most $d$. The source and sink balances require both aggregators to carry $V$ and both pins to carry $d$. Conservation at each shared key gives two maximum allocations differing by exactly $d$ at the designated keys and zero elsewhere. Integer capacities yield integer witnesses.

The condition $d>D-V$ now compares a transferable amount to the interval’s remaining aggregate headroom.

## All groups in at most n − 1 cuts per interval

Define two keys to be equivalent when no cut of cost at most $D$ separates them. This is transitive because any cut separating the first and third key must put the middle key on one side or the other. Start with one bucket containing a representative for each singleton group.

1. Pick any two representatives in a bucket. Compute their separating cut using the original graph.
2. If the cost exceeds $D$, merge the two groups and keep one representative.
3. Otherwise split the bucket along the minimizing cut. No forced group can cross it.
4. Repeat until each bucket has one representative. Do not remove nonrepresentative key vertices from future flow networks.

Each step reduces the number of representatives minus the number of buckets by one. For $n\ge1$ this starts at $n-1$ and ends at zero. This counts flow calls. Their runtime still depends on the graph, and explicitly listing all forced pairs can itself take quadratic space.

**Skip unproductive intervals.** Isolating either endpoint gives

$$
z(i,j)\le V+\min\big(F(\{i\}), F(\{j\})\big).
$$

If the second largest individual rank is at most $D-V$, no pair can be forced by this test. Replacing $V$ by its upper bound $\min(R,\sum_{t\in I}g_t)$ gives a cheaper sufficient screen.

## Measurements

The [verification scripts](../research/traffic/README.md) compare 4,418 separating cuts against explicit subset ranks on 500 small burst models. They construct both transfer witnesses, compare the grouping algorithm with all pair decisions and check 65,070 labelled three-server partitions satisfying the aggregate condition. Tight synthetic budgets forced 1,331 pairs across 232 models.

The screen skipped **all 6,084 intervals** across 48 held-out and 36 additional queue-heavy instances. Their combined headroom was too large for this test to force any pair. This rules out using this particular calculation to explain the measured search gains. The [implemented exchange search](TRAFFIC.md#opt-in-coordinated-reassignment) instead uses conservation of nominal work and per-server bounds.

The derivation uses max-flow/min-cut and symmetric submodular connectivity. We have not established priority in the literature.
