"""Generate the entire preregistered bank in one pass. No planner or rejection loop."""

import json
import statistics
from hashlib import sha256
from itertools import product
from random import Random

FAMILIES = ("bridge", "swell", "mosaic", "relay")
SEED = "round6-blind-93ec071b"
CASES = list(product(FAMILIES, range(3), range(4)))
Random(SEED).shuffle(CASES)


def rng(case, purpose):
    return Random(sha256(f"{SEED}/{case}/{purpose}".encode()).digest())


def pack(data):
    return (json.dumps(data, separators=(",", ":")) + "\n").encode()


def cycle(r, n):
    ids = r.sample(range(n), n)
    return dict(zip(ids, ids[1:] + ids[:1]))


def summarize(rows, m):
    return [
        [sum(v) for v in zip(*(row[2] for row in rows if row[0] == s))]
        for s in range(m)
    ]


def row(r, dest, src, work, price, burst=25, short=False):
    peaks = [r.randint(0, max(1, x * burst // 100)) for x in work]
    total = (
        max(peaks) * r.randint(7, 14) // 10
        if short
        else sum(peaks) * r.randint(22, 45) // 100
    )
    return dest, src, work, price, {"peaks": peaks, "total": max(1, total)}


def bridge(r, size, rep):
    m, h = [(4, 9), (5, 12), (6, 14)][size]
    rows = []
    count = 1 + rep % 2
    shifts = [cycle(r, m) for _ in range(count)]
    for site in range(m):
        for j in range(16):
            big = j < 6
            x = r.randint(260, 890) if big else r.randint(6, (55, 55, 145, 145)[rep])
            start, phase = r.randrange(h), r.randrange(4)
            work = [
                x * (2 + (t % 4 == phase) + 2 * ((t - start) % h < h // 2))
                + r.randrange(8)
                for t in range(h)
            ]
            src = shifts[j][site] if j < count else site
            rows.append(
                row(
                    r, site, src, work, r.randint(5, 45) if big else r.randrange(10), 34
                )
            )
    demand = summarize(rows, m)
    caps = [[v + r.randint(35, 285) for v in line] for line in demand]
    inlet = [max(d[t] for d in demand) * r.randint(8, 15) // 100 for t in range(h)]
    queues = []
    for s, line in enumerate(demand):
        envelope = [
            sum(min(b["total"], b["peaks"][t]) for dst, *_, b in rows if dst == s)
            for t in range(h)
        ]
        service = [
            v + min(inlet[t], envelope[t]) + r.randint(0, 50)
            for t, v in enumerate(line)
        ]
        queues.append({"service": service, "initial": 45, "limit": 175})
    return rows, caps, queues, inlet, sum(inlet) // 2


def max_debt(keys, service, initial, inlet, requested):
    """Exact independent interval bound via time-subset cuts, without a flow library."""
    h = len(inlet)
    net = [sum(k[2][t] for k in keys) - v for t, v in enumerate(service)]
    penalty = [0] * (1 << h)
    for k in keys:
        b = k[-1]
        subtotal = [0] * len(penalty)
        for j, peak in enumerate(b["peaks"]):
            for mask in range(1 << j):
                new = mask | (1 << j)
                subtotal[new] = subtotal[mask] + peak
                penalty[new] += min(subtotal[new], b["total"])
    # Each time bit can instead be cut for its inlet cost.
    for j, cap in enumerate(inlet):
        for mask in range(1 << h):
            if mask & (1 << j):
                penalty[mask] = min(penalty[mask], cap + penalty[mask ^ (1 << j)])
    largest = initial
    for a in range(h):
        debt = initial if a == 0 else 0
        mask = 0
        for t in range(a, h):
            debt += net[t]
            mask |= 1 << t
            largest = max(largest, debt + min(requested, penalty[mask]))
    return largest


def swell(r, size, rep):
    m, h = [(4, 8), (5, 10), (6, 12)][size]
    rows = []
    shifts = [cycle(r, m) for _ in range(1 + rep % 2)]
    for s in range(m):
        for j in range(10 + size):
            src = shifts[j][s] if j < len(shifts) else s
            x = r.randint(58, 95) if j < 4 else r.randint(9, 64)
            start = r.randrange(h)
            work = [
                x * (1 + 2 * ((t - start) % h < 3)) + r.randint(0, x // 3)
                for t in range(h)
            ]
            rows.append(row(r, s, src, work, r.randint(1, 25), 95, True))
    demand = summarize(rows, m)
    inlet = [max(d[t] for d in demand) * r.randint(33, 51) // 100 for t in range(h)]
    requested = sum(inlet) * 2 // 3
    caps, queues = [], []
    current = summarize([(src, dest, *v) for dest, src, *v in rows], m)
    for s, d in enumerate(demand):
        # A flat service rate with one dip. Neither nominal capacity nor per-slot
        # service reveals the original site-level arrival trajectory.
        level = sum(d) // h
        start = r.randrange(h)
        service = [
            level * (108 if (t - start) % h < 3 else 126) // 100 for t in range(h)
        ]
        initial = r.randint(level // 4, level // 2)
        need = max_debt(
            [k for k in rows if k[0] == s], service, initial, inlet, requested
        )
        queues.append(
            {
                "service": service,
                "initial": initial,
                "limit": need + (32 if rep < 2 else 4),
            }
        )
        caps.append([max(max(d), max(current[s])) + 375] * h)
    return rows, caps, queues, inlet, requested


def mosaic(r, size, rep):
    m, h = [(3, 7), (4, 9), (5, 11)][size]
    rows, caps, queues = [], [], []
    # Set capacity and service first. Synthesize mixed streams under each
    # site's flat envelope by apportioning demand in every slot.
    levels = [r.randrange(840, 1070, 10) for s in range(m)]
    inlet = [r.randint(105, 155) for t in range(h)]
    shifts = [cycle(r, m) for _ in range(1 + rep % 2)]
    for s, level in enumerate(levels):
        caps.append([level] * h)
        queues.append(
            {"initial": 40, "limit": 110, "service": [level + v - 4 for v in inlet]}
        )
        n = r.randint(9, 12)
        measures = [r.randint(60, 95) if j < 4 else r.randint(11, 74) for j in range(n)]
        phases = [r.randrange(h) for _ in measures]
        profiles = [[] for _ in measures]
        for t in range(h):
            weights = [
                x * (r.randint(4, 6) if (t - phase) % h < 2 else r.randint(1, 3))
                for x, phase in zip(measures, phases)
            ]
            available = level - r.randint(10, 75 if rep < 2 else 22)
            for j, x in enumerate(weights):
                profiles[j].append(available * x // sum(weights))
        for j, work in enumerate(profiles):
            src = shifts[j][s] if j < len(shifts) else s
            rows.append(
                row(r, s, src, work, r.choice((0, 3, 6, 8, 9, 11, 15, 19, 23)), 42)
            )
    return rows, caps, queues, inlet, sum(inlet) // 2


def relay(r, size, rep):
    m = (4, 5, 6)[size]
    h = 2 * m + 5
    rows, caps, queues = [], [], []
    shifts = [cycle(r, m), cycle(r, m)]
    allowed = []
    for shift in shifts:
        for dest in range(m):
            other = [s for s in range(m) if s not in (dest, shift[dest])]
            allowed.append({dest, *r.sample(other, 1 + rep % 2)})
    inlet = [r.randint(30, 70) for _ in range(h)]
    for s in range(m):
        cap = [r.randint(326, 351) if s in a else r.randint(179, 191) for a in allowed]
        cap.extend([240, 240, 310, 310, 310])
        caps.append(cap)
        queues.append(
            {"initial": 15, "limit": 69, "service": [v + x for v, x in zip(cap, inlet)]}
        )
        for j in range(10):
            src = shifts[j][s] if j < 2 else s
            work = [r.randint(8, 16) for _ in range(2 * m)] + [
                r.randint(4, 12) for _ in range(2)
            ]
            work.extend(r.randint(5, 25) for _ in range(3))
            if j < 2:
                work[m * j + s] = r.randint(155, 174)
                work[2 * m + j] = r.randint(95, 119)
                work[2 * m + 2 + r.randrange(3)] = r.randint(26, 40)
            rows.append(
                row(
                    r, s, src, work, r.randint(4, 14) if j < 2 else r.randint(6, 25), 47
                )
            )
    return rows, caps, queues, inlet, sum(inlet) // 2


def create(case):
    family, size, rep = case
    rows, caps, queues, inlet, requested = globals()[family](
        rng(case, "profiles"), size, rep
    )
    if family == "relay":
        # No implied ordering even among the simultaneous eligibility constraints.
        order = rng(case, "slot-order").sample(range(len(inlet)), len(inlet))

        def permute(v):
            return [v[t] for t in order]

        inlet = permute(inlet)
        caps = list(map(permute, caps))
        for q in queues:
            q["service"] = permute(q["service"])
        for _, _, work, _, b in rows:
            work[:] = permute(work)
            b["peaks"] = permute(b["peaks"])
    # Independent permutations break any original key, site or presentation order.
    rng(case, "row-order").shuffle(rows)
    m = len(caps)
    perm = rng(case, "site-labels").sample(range(m), m)
    label = [perm.index(s) for s in range(m)]
    r = rng(case, "ledger")
    stay = [i for i, (s, src, *_) in enumerate(rows) if s == src]
    r.shuffle(stay)
    pins = set(stay[3 : 3 + len(rows) // 10])
    keys, bursts, owners = [], [], []
    cost = 0
    for i, (s, src, work, weight, b) in enumerate(rows):
        keys.append(
            {"owner": label[src], "work": work, "weight": weight, "pinned": i in pins}
        )
        owners.append(label[s])
        bursts.append(b)
        if s != src:
            cost += weight
    aged = r.sample([i for i in range(len(rows)) if i not in stay[:3]], 4)
    events = [
        {"key": i, "age": a, "charge": 0 if a == 1 else r.randint(3, 29)}
        for i, a in zip(
            stay[:3] + aged + [stay[1]], [0, 1, 3, 4, 12, 13, 16, 7], strict=True
        )
    ]
    r.shuffle(events)
    debit = sum(e["charge"] for e in events if e["age"] < 13)
    snapshot = {
        "keys": keys,
        "capacity": [caps[s] for s in perm],
        "budget": cost + (cost // 8 if rep < 2 else 0) + debit,
    }
    q = {
        "snapshot": snapshot,
        "queues": [queues[s] for s in perm],
        "inlet": inlet,
        "requested": requested,
        "bursts": bursts,
        "history": {"window": 13, "cooldown": 4, "applied": events},
    }
    return q, {"owners": owners, "moved": cost}


def queue_case(i):
    rand = Random(0x5E9257 + i)
    kind = ["flat", "jagged", "reserve"][i // 12]
    m, t = [(4, 8), (5, 11), (6, 14)][i % 3]
    keys = []
    b = []
    dest = []
    charge = 0
    load = [[0] * t for s in range(m)]
    peak = [[0] * t for s in range(m)]
    for j in range(m):
        for h in range(rand.randint(10, 18)):
            level = rand.randint(80, 600)
            phase = rand.randrange(t)
            work = [
                rand.randint(0, level) + level * (1 + int((slot - phase) % t < t // 3))
                for slot in range(t)
            ]
            peaks = [rand.randint(1, level) for _ in range(t)]
            owner = (j + 1 + h) % m if h < 3 else j
            weight = rand.randint(0, 19)
            if j != owner:
                charge += weight
            keys.append(
                {
                    "owner": owner,
                    "weight": weight,
                    "pinned": h >= 3 and rand.random() < 0.15,
                    "work": work,
                }
            )
            b.append({"total": rand.randint(max(peaks), sum(peaks)), "peaks": peaks})
            dest.append(j)
            for slot in range(t):
                load[j][slot] += work[slot]
                peak[j][slot] += peaks[slot]
    inlet = [int(statistics.median(x)) for x in zip(*peak)]
    r = sum(inlet) // 2
    q = []
    cap = []
    for j in range(m):
        limit = rand.randint(3, 30)
        initial = rand.randint(0, limit)

        def error(x):
            if kind == "flat":
                return rand.randint(0, 30)
            if kind == "jagged":
                return (
                    rand.randint(0, x // 3)
                    if rand.random() < 0.35
                    else rand.randint(0, 20)
                )
            return rand.randint(0, x // 12)

        service = [a + min(c, d) + error(a) for a, c, d in zip(load[j], peak[j], inlet)]
        q.append({"limit": limit, "initial": initial, "service": service})
        cap.append([sum(column) for column in zip(*load)])
    ids = list(range(len(keys)))
    rand.shuffle(ids)

    def perm(a):
        return [a[x] for x in ids]

    req = {
        "snapshot": {"capacity": cap, "keys": perm(keys), "budget": charge},
        "bursts": perm(b),
        "queues": q,
        "inlet": inlet,
        "requested": r,
    }
    return kind, req, {"owners": perm(dest), "moved": charge}


def banks():
    """Recreate the exact inputs used in the two evaluations."""
    holdout = [(case[0], *create(case)) for case in CASES]
    queue = [queue_case(i) for i in range(36)]
    for values, expected in [
        (
            [item[1] for item in holdout],
            "92c499f6e8d47a446f3d20ff19f5a59b5869a58cf4fb0a2d994bb44d58eefd5d",
        ),
        (
            [item[2] for item in holdout],
            "38906d00f3ef72465cfc1960878bf734a320038f7707fcc924f7de7fa850b6cf",
        ),
        (queue, "d9a2e2ccc22e69558164e724be78043f4b5c2d8bc50a17b3e10804bf8a38e506"),
    ]:
        if sha256(b"".join(map(pack, values))).hexdigest() != expected:
            raise ValueError("Generated data changed. Check the Python version.")
    return {"holdout": holdout, "queue": queue}
