"""Screen all intervals before considering pairwise minimum cuts."""

import collections

from banks import banks
from verify import extra


def measure(bank):
    stats = collections.Counter()
    for req in bank:
        b = req["bursts"]
        keys = req["snapshot"]["keys"]
        t = len(req["inlet"])
        r = req["requested"]
        for i in range(t):
            D = sum(q["limit"] - int(i == 0) * q["initial"] for q in req["queues"])
            a = 0
            p = [0] * len(b)
            for j in range(i, t):
                D += sum(q["service"][j] for q in req["queues"]) - sum(
                    k["work"][j] for k in keys
                )
                a += req["inlet"][j]
                for k, row in enumerate(b):
                    p[k] += min(row["peaks"][j], req["inlet"][j])
                stats["intervals"] += 1
                if D >= 2 * min(a, r):
                    continue
                # F(K)+F({i}) is an upper bound on separation value for any other key.
                peak = sorted(min(r, x, y["total"]) for x, y in zip(p, b))
                if len(peak) < 2 or D >= min(a, r) + peak[-2]:
                    continue
                stats["rank_calls"] += 1
                delta = D - extra(req, range(len(b)), i, j + 1)
                if delta < 0:
                    stats["pool_violation"] += 1
                elif peak[-2] > delta:
                    stats["potential"] += 1
    return stats


if __name__ == "__main__":
    for label, cases in banks().items():
        print(label, dict(measure(q for _, q, _ in cases)))
