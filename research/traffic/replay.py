"""Untimed map and charge checks for both traffic_safe search modes."""

import argparse
import json
import subprocess
from collections import Counter

from banks import banks, pack
from verify import require, verify


def solve(binary, cases, extra):
    output = subprocess.run(
        [binary, "2000", "--status", *extra],
        input=b"".join(pack(q) for _, q, _ in cases),
        stdout=subprocess.PIPE,
        check=True,
    )
    results = list(map(json.loads, output.stdout.splitlines()))
    require(len(results) == len(cases), "missing response")
    for (_, q, _), result in zip(cases, results, strict=True):
        # Every case has an independently checked feasible witness.
        require(result["status"] in {"optimal", "feasible", "unresolved"}, result)
        if result["status"] == "unresolved":
            require("plan" not in result, result)
        else:
            verify(q, result["plan"])
    return results


def replay(binary):
    for name, cases in banks().items():
        for _, q, witness in cases:
            verify(q, witness)
        ordinary = solve(binary, cases, [])
        exchanges = solve(binary, cases, ["--exchanges"])
        counts = Counter()
        for (family, _, _), old, new in zip(cases, ordinary, exchanges, strict=True):
            if old["status"] != "unresolved":
                require(new == old, "changed a resolved answer")
            elif new["status"] != "unresolved":
                require(new["status"] == "feasible", "unexpected proof")
            counts[family, "total"] += 1
            counts[family, "default"] += int("plan" in old)
            counts[family, "exchanges"] += int("plan" in new)
        for family in sorted({case[0] for case in cases}):
            print(
                name,
                family,
                *(counts[family, key] for key in ("default", "exchanges", "total")),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", help="path to the compiled traffic_safe example")
    print("bank family default exchanges total")
    replay(parser.parse_args().binary)
