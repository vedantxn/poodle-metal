"""Verify the complete locked experiment before emitting any release decision."""

import hashlib
import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from cases import FAMILIES, grade
from compare import boot
from fresh import grade_fresh
from quality import code_examples
from v2_bench import ARMS, dataset, schedule


def check(lock, rows):
    assert lock["reps"] == 3 and lock["configs"]["stock"] == "df7"
    assert len(set(lock["binaries"].values())) == 3
    for split, expected in lock["datasets"].items():
        assert hashlib.sha256(json.dumps(dataset(split)).encode()).hexdigest() == expected
    for filename, expected in lock["harness"].items():
        assert hashlib.sha256(Path(__file__).with_name(filename).read_bytes()).hexdigest() == expected
    cursor = 0
    for split, rep, off, arm, block in schedule(lock):
        for key, _, answer in block:
            r = rows[cursor]
            cursor += 1
            assert (r["config"], r["case"], r["rep"], r["block"], r["split"]) == (arm, key, rep, off, split)
            assert r["binary_sha256"] == lock["binaries"][arm]
            assert r["recorded"] >= lock["locked_at"] and r["cache_n"] == 0
            assert 0 < r["ttft_ms"] <= r["wall_ms"] and len(r["tokens"]) == r["predicted_n"] > 1
            assert math.isfinite(r["predicted_per_second"]) and r["predicted_per_second"] > 0
            assert r["passed"] == (grade_fresh if split == "fresh" else grade)(key, r["content"], answer)
    assert cursor == len(rows) == 1800


def compare(rows, split):
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["split"] == split:
            data[r["case"]][r["config"]].append(r)
    answers = {k: a for k, _, a in dataset(split)}
    assert set(answers) == set(data)
    out = {}
    for group in ["all", *FAMILIES]:
        keys = sorted(k for k in data if group == "all" or k.startswith(group + "-"))

        def medians(arm, field, keys=keys):
            return [st.median(r[field] for r in data[k][arm]) for k in keys]

        def interval(arm, base, field, medians=medians):
            ratios = [x / y for x, y in zip(medians(arm, field), medians(base, field), strict=True)]
            return [st.geometric_mean(ratios), *boot(ratios)]

        summary = {}
        for arm in ARMS:
            subset = [r for k in keys for r in data[k][arm]]
            changed = []
            for key in keys:
                assert len(data[key][arm]) == 3
                for r, b in zip(data[key][arm], data[key]["stock"], strict=True):
                    assert r["prompt_n"] == b["prompt_n"] and r["rep"] == b["rep"]
                    if (r["tokens"], r["stop"], r["content"]) != (b["tokens"], b["stop"], b["content"]):
                        first = next(
                            (i for i, (x, y) in enumerate(zip(r["tokens"], b["tokens"])) if x != y),
                            min(len(r["tokens"]), len(b["tokens"])),
                        )
                        changed.append([key, r["rep"], first])
            summary[arm] = {
                "prompts": len(keys),
                "requests": len(subset),
                "mismatches": changed,
                "unstable": [k for k in keys if len({tuple(r["tokens"]) for r in data[k][arm]}) > 1],
                "tps": st.geometric_mean(medians(arm, "predicted_per_second")),
                "wall_ms": st.mean(medians(arm, "wall_ms")),
                "ttft_ms": st.mean(medians(arm, "ttft_ms")),
                "prefill_ms": st.mean(medians(arm, "prompt_ms")),
                "peak_rss_mib": max(r["rss_kib"] for r in subset) / 1024,
                "acceptance": sum(r.get("draft_n_accepted", 0) for r in subset)
                / max(1, sum(r.get("draft_n", 0) for r in subset)),
                "passed": sum(r["passed"] for r in subset),
                "code_examples": sum(
                    code_examples(r["content"], answers[r["case"]])
                    for r in subset
                    if r["case"].startswith("code")
                ),
                "capped": sum(r["stop"] == "limit" for r in subset),
                "confirmed_nonstream": sum(r.get("confirmed_nonstream", False) for r in subset),
            }
            for base in ["stock", "v1"] if arm == "v2" else ["stock"] if arm == "v1" else []:
                summary[arm]["vs_" + base] = {
                    f: interval(arm, base, f) for f in ("predicted_per_second", "wall_ms", "ttft_ms")
                }
        out[group] = summary
    return out


def gates(result):
    all_rows = result["all"]
    v2 = all_rows["v2"]
    paired = v2["vs_stock"]
    return {
        "minimum": paired["predicted_per_second"][0] >= 1.8,
        "goal": paired["predicted_per_second"][0] >= 2.4,
        "latency": paired["wall_ms"][0] < 1 and v2["wall_ms"] < all_rows["stock"]["wall_ms"],
        "families": all(
            s["v2"]["vs_stock"]["predicted_per_second"][0] >= 0.95
            and s["v2"]["vs_stock"]["wall_ms"][0] <= 1.05
            for s in result.values()
        ),
        "identical": not v2["mismatches"] and not v2["unstable"] and not all_rows["stock"]["unstable"],
        "quality": all(
            s["v2"]["passed"] >= s["stock"]["passed"]
            and s["v2"]["code_examples"] >= s["stock"]["code_examples"]
            for s in result.values()
        ),
    }


def report(path):
    lock = json.loads((path / "lock.json").read_text())
    rows = list(map(json.loads, (path / "validation.jsonl").read_text().splitlines()))
    check(lock, rows)
    results = {s: compare(rows, s) for s in ("test", "fresh")}
    decisions = {s: gates(result) for s, result in results.items()}
    return {
        "results": results,
        "gates": decisions,
        "release": all(value for g in decisions.values() for k, value in g.items() if k != "goal"),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
