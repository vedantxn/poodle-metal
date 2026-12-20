"""Summarize paired measurements, bootstrap prompts (never repeated trials)."""

import argparse
import collections
import json
import math
import random
import statistics as st
from pathlib import Path

from cases import FAMILIES, cases
from quality import code_examples


def boot(ratios):
    rng = random.Random(396)
    log = [math.log(v) for v in ratios]
    samples = sorted(math.exp(sum(rng.choices(log, k=len(log))) / len(log)) for _ in range(10000))
    return [samples[249], samples[9749]]


def summarize(rows, ref, new, strict=False):
    data = collections.defaultdict(dict)
    for r in rows:
        if r["config"] in (ref, new):
            key = (r["case"], r["rep"])
            assert key not in data[r["config"]]
            data[r["config"]][key] = r
    assert len(data) == 2 and data[ref].keys() == data[new].keys()
    if strict:
        assert ref != new
        assert set(data[ref]) == {(k, i) for k, _, _ in cases("test") for i in range(3)}
        assert all(
            r["split"] == "test" and r["cache_n"] == 0 for group in data.values() for r in group.values()
        )
        for label in (ref, new):
            assert len({r["binary_sha256"] for r in data[label].values()}) == 1
    expected = {k: answer for k, _, answer in cases(rows[0]["split"])}
    summary = {}
    mismatches = []
    for key in sorted(data[ref]):
        x, y = (data[label][key] for label in (ref, new))
        assert x["prompt_n"] == y["prompt_n"]
        if x.get("tokens", x["content"]) != y.get("tokens", y["content"]):
            mismatches.append(key)
    for family in ["all", *FAMILIES]:
        names = sorted(
            {case for case, rep in data[ref] if family == "all" or case.startswith(family + "-")}
        )
        if not names:
            continue
        groups = {label: collections.defaultdict(list) for label in (ref, new)}
        for label in groups:
            for (case, _), row in data[label].items():
                if case in names:
                    groups[label][case].append(row)

        def medians(label, k, groups=groups, names=names):
            return [st.median(r[k] for r in groups[label][name]) for name in names]

        def rel(k):
            ratios = [b / a for a, b in zip(medians(ref, k), medians(new, k))]
            return [st.geometric_mean(ratios), *boot(ratios)]

        s = {
            "prompts": len(names),
            "speed": rel("predicted_per_second"),
            "wall_ratio": rel("wall_ms"),
            "mismatches": [key for key in mismatches if key[0] in names],
        }
        for label in (ref, new):
            subset = [r for name in names for r in groups[label][name]]
            s[label] = {
                "tps": st.geometric_mean(medians(label, "predicted_per_second")),
                "ms": st.mean(medians(label, "wall_ms")),
                "prefill_ms": st.mean(medians(label, "prompt_ms")),
                "rss_mib": max(r["rss_kib"] for r in subset) / 1024,
                "acceptance": sum(r.get("draft_n_accepted", 0) for r in subset)
                / max(1, sum(r.get("draft_n", 0) for r in subset)),
                "code_examples": sum(
                    code_examples(r["content"], expected[r["case"]])
                    for r in subset
                    if r["case"].startswith("code-")
                ),
                "passed": sum(r["passed"] for r in subset),
                "requests": len(subset),
                "capped": sum(r["stop"] == "limit" for r in subset),
            }
        summary[family] = s
    return summary


def original(rows):
    print("Original edits, medians per task")
    for mode in dict.fromkeys(r["config"] for r in rows):
        a = []
        for case in ["email", "config", "python"]:
            s = [r for r in rows if r["config"] == mode and r["case"] == case]
            speed = st.median(r["predicted_per_second"] for r in s)
            wall = st.median(r["wall_ms"] for r in s)
            a.append(f"{speed:.2f} t/s {wall:.0f}ms")
        print(mode, *a, sep=" | ")
        for ref in ("base", "ng16", "df7"):
            if ref == mode:
                continue
            src = {(r["case"], r["rep"]): r for r in rows if r["config"] == ref}
            pairs = [(src[(r["case"], r["rep"])], r) for r in rows if r["config"] == mode]
            speed = st.median(b["predicted_per_second"] / a["predicted_per_second"] for a, b in pairs)
            wall = st.median(1 - b["wall_ms"] / a["wall_ms"] for a, b in pairs)
            print(
                f"    vs {ref} {speed:.3f}x, {wall:.1%} lower latency, {sum(b['passed'] for a, b in pairs)}/{len(pairs)} exact"
            )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("baseline", nargs="?")
    ap.add_argument("candidate", nargs="?")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    rows = list(map(json.loads, args.file.read_text().splitlines()))
    if rows[0]["split"] == "original":
        return original(rows)
    ref, new = args.baseline, args.candidate
    summary = summarize(rows, ref, new, args.release)
    for family, s in summary.items():
        print(
            f"{family:7} {s[ref]['tps']:.2f} -> {s[new]['tps']:.2f} t/s. {s['speed'][0]:.3f}x [{s['speed'][1]:.3f}, {s['speed'][2]:.3f}]. "
            f"{s[ref]['ms']:.1f} -> {s[new]['ms']:.1f} ms. Passed {s[ref]['passed']} -> {s[new]['passed']}/{s[new]['requests']}. "
            f"Different tokens {len(s['mismatches'])}."
        )
    if args.release:
        lock = json.loads(args.file.with_name(args.file.stem + "-lock.json").read_text())
        assert (ref, new) == (lock["baseline"], lock["candidate"])
        assert len(rows) == 600 and all(r["recorded"] >= lock["locked_at"] for r in rows)
        for r in rows:
            group = "stock" if r["config"] == ref else "fork"
            assert r["binary_sha256"] == lock[group][r["config"]]["sha256"]
        a = summary["all"]
        summary["gates"] = {
            "minimum": a["speed"][0] >= 1.8,
            "goal": a["speed"][0] >= 2.4,
            "latency": a[new]["ms"] < a[ref]["ms"] and a["wall_ratio"][0] < 1,
            "categories": all(
                s["speed"][0] >= 0.95 and s["wall_ratio"][0] <= 1.05 for s in summary.values()
            ),
            "identical": not a["mismatches"],
            "quality": all(
                s[new]["passed"] >= s[ref]["passed"] and s[new]["code_examples"] >= s[ref]["code_examples"]
                for s in summary.values()
            ),
        }
        print(summary["gates"])
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
