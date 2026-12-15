"""Check two-copy min cut vs enumerated ranks and every bipartition of small envelopes.
Test arithmetic uses small synthetic integers safe in OR-Tools signed 64-bit flows."""

from itertools import combinations, product
from random import Random

from ortools.graph.python.max_flow import SimpleMaxFlow


def rank(rows, g, r, mask):
    """Explicit subset cut enumeration. Rows are (total, tuple of peaks)."""
    return min(
        r,
        min(
            sum(x for j, x in enumerate(g) if not cut >> j & 1)
            + sum(
                min(b, sum(x for j, x in enumerate(p) if cut >> j & 1))
                for i, (b, p) in enumerate(rows)
                if mask >> i & 1
            )
            for cut in range(1 << len(g))
        ),
    )


def separate(rows, g, r, i, j, cap=None):
    n = len(rows)
    w = n + len(g)
    sink = n + 2 * w + 2
    src = sink + 1
    net = SimpleMaxFlow()
    # Both copies share precisely the original key vertices [0,n).
    # Reverse all arcs in the second copy and pin its aggregator to the source.
    arcs = [[], []]
    for flip in [0, 1]:

        def edge(a, b, c, flip=flip):
            if flip:
                a, b = b, a
            return net.add_arc_with_capacity(a, b, c)

        offset = n + flip * (w + 1)
        for a, (b, p) in enumerate(rows):
            arcs[flip].append(edge(a, offset + a, b))
            for t, x in enumerate(p):
                edge(offset + a, offset + n + t, x)
        for t, x in enumerate(g):
            edge(offset + n + t, offset + w, x)
        edge(offset + w, src if flip else sink, r)
    pin = 2 * r + 1 if cap is None else cap
    net.add_arc_with_capacity(src, i, pin)
    net.add_arc_with_capacity(j, sink, pin)
    if net.solve(src, sink) != net.OPTIMAL:
        raise RuntimeError("Flow failed")
    side = set(net.get_source_side_min_cut()) & set(range(n))
    return net.optimal_flow(), side, [[net.flow(a) for a in row] for row in arcs]


def contract(rows, g, r, D):
    # Each step reduces number of representatives minus number of blocks.
    if not rows:
        return set()
    todo = [{i: {i} for i in range(len(rows))}]
    blocks = []
    calls = 0
    while todo:
        reps = todo.pop()
        if len(reps) == 1:
            blocks.append(next(iter(reps.values())))
            continue
        i, j = list(reps)[:2]
        z, left, _ = separate(rows, g, r, i, j)
        calls += 1
        if z > D:
            reps[i] |= reps.pop(j)
            todo.append(reps)
        else:
            assert i in left and j not in left
            todo.extend(
                [
                    {v: b for v, b in reps.items() if (v in left) == side}
                    for side in (True, False)
                ]
            )
    assert calls == len(rows) - 1
    return {pair for group in blocks for pair in combinations(sorted(group), 2)}


def test():
    if not __debug__:
        raise RuntimeError("Run this verification with assertions enabled")
    rng = Random(4178401)
    pairs = groups = maps = forced = 0
    for trial in range(500):
        n = rng.randint(2, 7)
        t = rng.randint(1, 5)
        rows = [
            (rng.randrange(8), tuple(rng.randrange(6) for _ in range(t)))
            for i in range(n)
        ]
        g = [rng.randrange(8) for _ in range(t)]
        r = rng.randrange(1, 16)
        full = (1 << n) - 1
        f = [rank(rows, g, r, x) for x in range(1 << n)]
        # Interval headroom minus total nominal work. Choose a budget
        # for the total of separately realizable site bursts.
        D = f[full] + rng.randrange(4)
        locks = []
        for i, j in combinations(range(n), 2):
            z, _, _ = separate(rows, g, r, i, j)
            d = z - f[full]
            value, _, (x, y) = separate(rows, g, r, i, j, d)
            assert value == z and sum(x) == sum(y) == f[full]
            assert all(x[a] - y[a] == d * ((a == i) - (a == j)) for a in range(n))
            assert z == min(
                f[x] + f[full ^ x]
                for x in range(1 << n)
                if x >> i & 1 and not x >> j & 1
            )
            pairs += 1
            if z > D:
                locks.append((i, j))
        assert set(locks) == contract(rows, g, r, D)
        if locks:
            groups += 1
        forced += len(locks)
        for owners in product(range(3), repeat=n):
            masks = [0, 0, 0]
            for i, s in enumerate(owners):
                masks[s] |= 1 << i
            if sum(f[x] for x in masks) > D:
                continue
            maps += 1
            assert all(owners[i] == owners[j] for i, j in locks)
    print(
        "envelopes",
        500,
        "pair cuts",
        pairs,
        "forced pairs",
        forced,
        "envelopes with links",
        groups,
        "admissible labelled partitions",
        maps,
    )


if __name__ == "__main__":
    test()
