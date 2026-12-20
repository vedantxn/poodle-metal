"""Lock both arms using development data, before the held-out benchmark."""

import argparse
import collections
import hashlib
import json
import os
import statistics as st
import time
from pathlib import Path

from bench import config
from cases import cases


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rank(path, expected, stock):
    groups = collections.defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        assert r["split"] == "dev" and r["cache_n"] == 0
        assert bool(config(r["config"])[1]) != stock
        groups[r["config"]].append(r)
    scores = {}
    for name, rows in groups.items():
        assert len(rows) == len(expected) and {r["case"] for r in rows} == expected
        sha = digest(".lab/stock" if stock else "build-metal/bin/llama-server")
        assert all(r["binary_sha256"] == sha for r in rows)
        scores[name] = {
            "tps": st.geometric_mean(r["predicted_per_second"] for r in rows),
            "wall_ms": st.mean(r["wall_ms"] for r in rows),
            "passed": sum(r["passed"] for r in rows),
            "sha256": sha,
        }
    return scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stock", type=Path)
    p.add_argument("fork", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    dev = {case for case, _, _ in cases("dev")}
    stock = rank(a.stock, dev, True)
    fork = rank(a.fork, dev, False)
    fastest = lambda group: max(group, key=lambda k: group[k]["tps"])
    ref = fastest(stock)
    eligible = {k: v for k, v in fork.items() if v["passed"] >= stock[ref]["passed"]}
    candidate = fastest(eligible or fork)
    result = {
        "locked_at": time.time(),
        "stock": stock,
        "fork": fork,
        "baseline": ref,
        "candidate": candidate,
        "target": digest(os.environ["MODEL"]),
        "draft": digest(".lab/dflash.gguf"),
        "cases": digest(Path(__file__).with_name("cases.py")),
        "repetitions": 3,
        "seed": 7321,
        "block": 20,
    }
    with a.output.open("x") as f:
        print(json.dumps(result, indent=2), file=f)
    print(ref, candidate)


if __name__ == "__main__":
    main()
