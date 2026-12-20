"""Estimate the effect of removing measured proposal time at fixed acceptance."""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from cases import FAMILIES
from trace_blocks import trace


def budgets():
    lab = Path(".lab")
    lock = json.loads((lab / "v2/lock.json").read_text())
    (log,) = (lab / "logs").glob("v2timing-*.log")
    data = trace(log)
    rows = list(map(json.loads, (lab / "v2timing.jsonl").read_text().splitlines()))
    assert data["requests"] == len(rows) == 40
    times = defaultdict(list)
    for b in data["blocks"]:
        times[b["task"]].append(b)
    costs = []
    for i, r in enumerate(rows):
        assert (
            r["binary_sha256"] == lock["binaries"]["v2"] and r["config"] == lock["configs"]["v2"] + "+trace"
        )
        assert r["split"] == "dev"
        propose = sum(b["draft_us"] for b in times[i])
        verification = sum(b["verify_us"] for b in times[i])
        measured = 1000 * r["predicted_ms"]
        assert 0 <= propose < measured and verification > 0
        costs.append(
            {
                "case": r["case"],
                "rounds": len(times[i]),
                "elapsed_us": round(measured),
                "propose_us": propose,
                "verification_us": verification,
                "zero_draft_ratio": measured / (measured - propose),
            }
        )
    stats = {}
    for family in ("all", *FAMILIES):
        matching = [c for c in costs if family == "all" or c["case"].startswith(family + "-")]
        wall = sum(c["elapsed_us"] for c in matching)
        stats[family] = {
            "cases": len(matching),
            "sum_draft_fraction": sum(c["propose_us"] for c in matching) / wall,
            "sum_verification_fraction": sum(c["verification_us"] for c in matching) / wall,
            "zero_draft_speedup_vs_v2": st.geometric_mean(c["zero_draft_ratio"] for c in matching),
        }
    return {"profile": data, "per_request": costs, "groups": stats}


if __name__ == "__main__":
    result = budgets()
    Path("poodle/results/v2/budget.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["groups"], indent=2))
