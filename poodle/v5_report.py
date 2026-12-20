"""Check the locked three-engine run offline and compare paired medians."""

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
from v2_bench import HERE, dataset, digest
from v5_bench import EXE, SPLITS, V5, reference, schedule


def check(lock, rows):
    ref = reference()
    assert lock["harness"] == digest(HERE / "v5_bench.py")
    assert (lock["seed"], lock["block"], lock["reps"]) == (31711, 10, 3)
    assert len(set(lock["binaries"].values())) == 3
    for key in ("target", "draft", "datasets", "cap"):
        assert lock[key] == ref[key]
    for role in ("stock", "v4"):
        for key in ("binaries", "configs"):
            assert lock[key][role] == ref[key][role]
    assert lock["configs"]["v5"] == V5
    cursor = 0
    for split, rep, offset, order, block in schedule(lock):
        for arm in order:
            for key, _, expected in block:
                r = rows[cursor]
                cursor += 1
                assert (r["split"], r["rep"], r["block"], r["config"], r["case"]) == (
                    split,
                    rep,
                    offset,
                    arm,
                    key,
                )
                assert r["recorded"] >= lock["locked_at"] and not r["cache_n"]
                assert r["binary_sha256"] == lock["binaries"][arm]
                assert 1 < r["predicted_n"] == len(r["tokens"]) <= lock["cap"][split]
                assert 0 < r["ttft_ms"] <= r["wall_ms"] and r["prompt_ms"] > 0
                assert math.isclose(
                    r["predicted_per_second"],
                    (r["predicted_n"] - 1) * 1000 / r["predicted_ms"],
                    rel_tol=1e-5,
                )
                assert r["passed"] == (grade_fresh if split == "fresh" else grade)(
                    key, r["content"], expected
                )
    assert cursor == len(rows) == 1800


def summarize(rows, split, group, ci=True):
    # Each prompt gets one vote in a speed ratio, regardless of response length.
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if split != "combined" and r["split"] != split:
            continue
        family = r["case"].partition("-")[0]
        if group == "writing_code":
            if family not in ("writing", "code"):
                continue
        elif group not in ("all", family) and not (group == "non_edit" and family != "edit"):
            continue
        data[(r["split"], r["case"])][r["config"]].append(r)
    keys = sorted(data)
    answers = {(s, k): a for s in SPLITS for k, _, a in dataset(s)}

    def medians(arm, field):
        return [st.median(r[field] for r in data[k][arm]) for k in keys]

    def comparison(arm, base, field):
        ratios = [a / b for a, b in zip(medians(arm, field), medians(base, field), strict=True)]
        return [st.geometric_mean(ratios), *(boot(ratios) if ci else [])]

    result = {}
    for arm in EXE:
        subset = [r for k in keys for r in data[k][arm]]
        mismatch = []
        for k in keys:
            for r, b in zip(data[k][arm], data[k]["stock"], strict=True):
                assert r["prompt_n"] == b["prompt_n"] and r["rep"] == b["rep"]
                if any(r[f] != b[f] for f in ("tokens", "stop", "content")):
                    mismatch.append([*k, r["rep"]])
        result[arm] = {
            "prompts": len(keys),
            "requests": len(subset),
            "tps": st.geometric_mean(medians(arm, "predicted_per_second")),
            "mean_ms": st.mean(medians(arm, "wall_ms")),
            "first_ms": st.mean(medians(arm, "ttft_ms")),
            "prompt_ms": st.mean(medians(arm, "prompt_ms")),
            "peak_rss_mib": max(r["rss_kib"] for r in subset) / 1024,
            "passed": sum(r["passed"] for r in subset),
            "code_examples": sum(
                code_examples(r["content"], answers[(r["split"], r["case"])])
                for r in subset
                if r["case"].startswith("code")
            ),
            "capped": sum(r["stop"] == "limit" for r in subset),
            "mismatches": mismatch,
            "unstable": [k for k in keys if len({tuple(r["tokens"]) for r in data[k][arm]}) > 1],
        }
        for base in ("stock", "v4"):
            if arm == base:
                break
            result[arm]["vs_" + base] = {
                f: comparison(arm, base, f) for f in ("predicted_per_second", "wall_ms", "ttft_ms")
            }
    return result


def report(folder):
    lock = json.loads((folder / "lock.json").read_text())
    rows = list(map(json.loads, (folder / "validation.jsonl").read_text().splitlines()))
    check(lock, rows)
    out = {
        s: {g: summarize(rows, s, g) for g in ("all", "non_edit", "writing_code", *FAMILIES)} for s in (*SPLITS, "combined")
    }
    for groups in out.values():
        overall = groups["all"]
        v5 = overall["v5"]
        speed = v5["vs_stock"]["predicted_per_second"]
        groups["checks"] = {
            "reached_1.30": speed[0] >= 1.30,
            "lower_ci_at_least_1.30": speed[1] >= 1.30,
            "identical": not v5["mismatches"] and not v5["unstable"] and not overall["stock"]["unstable"],
            "faster_total": v5["mean_ms"] < overall["stock"]["mean_ms"]
            and v5["vs_stock"]["wall_ms"][0] < 1,
        }
    out["per_repeat"] = [
        summarize([r for r in rows if r["rep"] == rep], "combined", "all", ci=False)
        for rep in range(lock["reps"])
    ]
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Require assertions")
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
