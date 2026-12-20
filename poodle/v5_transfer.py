"""Independent formatting and contradiction probes. Keep separate from the primary benchmark."""

import json
import os
import statistics as st
import sys
from pathlib import Path

from bench import LAB, generate, server, wait_idle
from v2_bench import digest, measure
from v5_bench import EXE, V5

# No function wrapper. Each group uses the same six sets of four fields.
RECORDS = [
    {"watershed": "Tamar", "reach": "north bank", "depth_cm": 37, "tidal": True},
    {"exhibit": "Wheels", "gallery": "West Wing", "crate_count": 4, "insured": False},
    {"cultivar": "Juniper", "plot": "N7", "humidity": 68, "covered": True},
    {"instrument": "cello", "venue": "Green Hall", "tuning_hz": 442, "amplified": False},
    {"weave": "linen", "dye": "indigo", "length_mm": 928, "washed": True},
    {"specimen": "gneiss", "formation": "Quartz Ridge", "mass_g": 114, "polished": False},
]


def prompts():
    for i, fields in enumerate(RECORDS):
        entries = list(fields.items())
        assignments = ", ".join(f"{k}={json.dumps(v)}" for k, v in entries)
        bullet = "\n".join(f"- {k}: {json.dumps(v)}" for k, v in entries)
        instruction = "Serialize these measurements as a single JSON object. Keep the field order. Output only the object.\n"
        yield f"inline-{i}", instruction + assignments, fields
        yield f"bullet-{i}", instruction + bullet, fields
        if i % 2:
            revised = dict(reversed(entries))
            request = "Return one JSON object with the keys in reverse order. No explanation.\n"
        else:
            revised = dict(entries[:-1])
            request = "Omit the last field. Return the other three in the same order as a JSON object. No explanation.\n"
        yield f"change-{i}", request + assignments, revised


def matches(content, expected):
    try:
        return json.loads(content, object_pairs_hook=list) == list(expected.items())
    except ValueError:
        return False


def collect():
    lock = json.loads((LAB / "v5/comparison/lock.json").read_text())
    assert lock["configs"]["v5"] == V5
    data = {k: {"prompt": p, "expected": a, **{engine: [] for engine in EXE}} for k, p, a in prompts()}
    for rep in range(3):
        order = list(EXE)
        for arm in order[rep:] + order[:rep]:
            wait_idle()
            os.environ["ENGINE"] = EXE[arm]
            with server(lock["configs"][arm], LAB / "logs" / f"transfer-{rep}-{arm}", 18539) as (
                req,
                pid,
                binary,
            ):
                assert digest(binary) == lock["binaries"][arm]
                generate(req, "Why does the ocean look blue?", 24, stream=True)
                keys = list(data)
                for k in keys[rep * 5 :] + keys[: rep * 5]:
                    row = data[k]
                    row[arm].append(measure(req, pid, row["prompt"], 128))
    return data


def summarize(data):
    result = {}
    for k, p, a in prompts():
        assert data[k]["prompt"] == p and data[k]["expected"] == a
        for arm in EXE:
            assert len(data[k][arm]) == 3
    for group in ("inline", "bullet", "change"):
        rows = [v for k, v in data.items() if k.startswith(group + "-")]
        assert len(rows) == 6
        result[group] = {}
        for arm in EXE:
            tps = st.geometric_mean(st.median(r["predicted_per_second"] for r in v[arm]) for v in rows)
            mismatches = sum(
                any(b[f] != r[f] for f in ("tokens", "content", "stop"))
                for v in rows
                for b, r in zip(v["stock"], v[arm], strict=True)
            )
            result[group][arm] = {
                "tps": tps,
                "different": mismatches,
                "passed": sum(matches(r["content"], v["expected"]) for v in rows for r in v[arm]),
                "drafted": sum(r["draft_n"] for v in rows for r in v[arm]),
                "accepted": sum(r["draft_n_accepted"] for v in rows for r in v[arm]),
            }
        for arm in ("stock", "v4"):
            result[group]["vs_" + arm] = result[group]["v5"]["tps"] / result[group][arm]["tps"]
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Require assertions")
    if len(sys.argv) > 1:
        saved = json.loads(Path(sys.argv[1]).read_text())
        assert summarize(saved["data"]) == saved["summary"]
        print(json.dumps(saved["summary"], indent=2))
    else:
        data = collect()
        print(json.dumps({"summary": summarize(data), "data": data}, indent=2))
