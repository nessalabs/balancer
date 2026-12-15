"""Independent audit on the raw wire format for well-formed benchmark requests."""

from ortools.graph.python.max_flow import SimpleMaxFlow


def require(test, message):
    if not test:
        raise ValueError(message)


def extra(request, ids, lo, hi):
    """Maximum accepted extra work on one site over [lo, hi)."""
    graph = SimpleMaxFlow()
    sink = 2 + len(ids) + hi - lo
    graph.add_arc_with_capacity(0, 1, request["requested"])
    for j, i in enumerate(ids, 2):
        row = request["bursts"][i]
        graph.add_arc_with_capacity(1, j, row["total"])
        for t in range(lo, hi):
            if row["peaks"][t]:
                graph.add_arc_with_capacity(j, sink - hi + t, row["peaks"][t])
    for t in range(lo, hi):
        graph.add_arc_with_capacity(sink - hi + t, sink, request["inlet"][t])
    require(graph.solve(0, sink) == graph.OPTIMAL, "flow failed")
    return graph.optimal_flow()


def verify(request, plan, diagnose=False):
    snap = request["snapshot"]
    keys = snap["keys"]
    require(type(plan) is dict and set(plan) == {"owners", "moved"}, "schema")
    owners = plan["owners"]
    require(type(owners) is list and len(owners) == len(keys), "length")
    require(
        all(type(s) is int and 0 <= s < len(request["queues"]) for s in owners), "owner"
    )
    changed = {i for i, (s, k) in enumerate(zip(owners, keys)) if k["owner"] != s}
    cost = sum(keys[i]["weight"] for i in changed)
    require(type(plan["moved"]) is int and plan["moved"] == cost, "cost")
    require(all(not keys[i]["pinned"] for i in changed), "pin")
    budget = snap["budget"]
    if h := request.get("history"):
        for move in h["applied"]:
            if move["age"] < h["cooldown"]:
                require(move["key"] not in changed, "cooldown")
            if move["age"] < h["window"]:
                budget -= move["charge"]
    require(cost <= budget, "budget")
    intervals = violations = bad_sites = overlaps = nominal = ordinary = surrogate = 0
    slack = None
    for s, q in enumerate(request["queues"]):
        ids = [i for i, home in enumerate(owners) if home == s]
        load = [sum(keys[i]["work"][t] for i in ids) for t in range(len(q["service"]))]
        nominal += int(
            any(x > c for x, c in zip(load, snap["capacity"][s], strict=True))
        )
        nets = [x - service for x, service in zip(load, q["service"], strict=True)]
        bad = plain = approx = overlap = False
        latest = 0
        for lo in range(len(nets)):
            debt = q["initial"] if lo == 0 else 0
            upper = 0
            for hi in range(lo + 1, len(nets) + 1):
                debt += nets[hi - 1]
                upper += min(
                    request["inlet"][hi - 1],
                    sum(
                        min(
                            request["bursts"][i]["peaks"][hi - 1],
                            request["bursts"][i]["total"],
                        )
                        for i in ids
                    ),
                )
                room = q["limit"] - debt
                plain |= room < 0
                approx |= room < min(request["requested"], upper)
                margin = room - extra(request, ids, lo, hi)
                slack = margin if slack is None else min(slack, margin)
                intervals += 1
                if margin < 0:
                    overlap |= lo < latest
                    latest = max(latest, hi)
                    bad = True
                    violations += 1
        bad_sites += bad
        overlaps += overlap
        ordinary += plain
        surrogate += approx
    if not diagnose:
        require(not nominal, "capacity")
        require(not violations, "queue")
    return {
        "cost": cost,
        "available": budget,
        "moves": len(changed),
        "intervals": intervals,
        "min_slack": slack,
        "violations": violations,
        "bad_sites": bad_sites,
        "overlap": overlaps,
        "capacity_bad": nominal,
        "no_extra_bad": ordinary,
        "repeated_peak_bad": surrogate,
    }
