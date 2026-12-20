"""Choose one parity-preserving engine on the rotated 40-prompt run."""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from cases import cases
from v2_bench import EXE, digest


def selection(path):
    by_config = defaultdict(dict)
    for r in map(json.loads, path.read_text().splitlines()):
        key = r["case"]
        group = by_config[r["config"]]
        assert r["split"] == "dev" and not r["cache_n"] and r["rep"] == 0
        assert key not in group
        group[key] = r
    stock = by_config["df7"]
    assert len(by_config) == 4 and set(stock) == {key for key, _, _ in cases("dev")}
    scores = {}
    for config, group in by_config.items():
        assert group.keys() == stock.keys()
        binary = digest(EXE["stock" if config == "df7" else "v2"])
        assert all(r["binary_sha256"] == binary for r in group.values())
        mismatch = [
            k
            for k, r in group.items()
            if (r["tokens"], r["content"], r["stop"])
            != (stock[k]["tokens"], stock[k]["content"], stock[k]["stop"])
        ]
        scores[config] = {
            "mismatch": mismatch,
            "sha256": binary,
            "tps": st.geometric_mean(r["predicted_per_second"] for r in group.values()),
            "ms": st.mean(r["wall_ms"] for r in group.values()),
            "passed": sum(r["passed"] for r in group.values()),
        }
    viable = [
        c
        for c in scores
        if c != "df7" and not scores[c]["mismatch"] and scores[c]["passed"] >= scores["df7"]["passed"]
    ]
    return {"scores": scores, "candidate": max(viable, key=lambda c: scores[c]["tps"])}


if __name__ == "__main__":
    print(json.dumps(selection(Path(".lab/v2finaldev.jsonl")), indent=2))
