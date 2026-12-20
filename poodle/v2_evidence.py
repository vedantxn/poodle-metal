"""Collect only the local synthetic experiments. Never copy server logs or model files."""

import csv
import json
import re
import shutil
import statistics as st
from pathlib import Path

from trace_blocks import trace
from tree import coverage
from v2_report import report

LAB = Path(".lab")
EXPS = LAB / "v2"
OUT = Path("poodle/results/v2")


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2) + "\n")


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    for run in ("v2ab", "v2inject", "v2c", "v2finaldev"):
        f = LAB / (run + ".jsonl")
        if f.exists():
            shutil.copyfile(f, OUT / f.name)
    for name in ("tree.jsonl", "selection.json", "lock.json", "first.jsonl"):
        if (EXPS / name).exists():
            shutil.copyfile(EXPS / name, OUT / name)

    matrix = []
    files = sorted(EXPS.glob("metal-*.csv"))
    assert len(files) == 49
    for f in files:
        _, mode, split, nt = f.stem.split("-")
        with f.open() as fp:
            sample = list(csv.DictReader(fp))
        assert len(sample) == (15 if nt == "0" else 3)
        for r in sample:
            matrix.append(dict(mode=mode, split=split, nt=nt, **r))
    with (OUT / "metal.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=matrix[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(matrix)
    save("coverage.json", coverage("v2c"))
    tests = list(map(json.loads, (EXPS / "tree.jsonl").read_text().splitlines()))
    stats = {}
    for paths, width in ((1, 8), (2, 4), (2, 8)):
        group = [t for t in tests if (t["paths"], t["width"]) == (paths, width)]
        assert len(group) == 40 and len({g["case"] for g in group}) == 40
        stats[f"{paths}x{width}"] = {
            "blocks": len(group),
            "corrected_or_bonus_included": sum(g["accepted"] + 1 for g in group),
            "verify_us": st.median(g["verify_us"] for g in group),
            "commit_us": st.median(g["commit_us"] for g in group),
            "alternate_selected": sum(g["chosen"] for g in group),
            "replay_matched": sum(g["replay"] for g in group),
            "next_matched": sum(g["next"] for g in group),
        }
    save("tree-summary.json", stats)
    for pattern, name in (
        ("v2inject-*.log", "injection"),
        ("v2c*ng15*.log", "policy"),
        ("v2c*tree*.log", "linear"),
    ):
        (path,) = (LAB / "logs").glob(pattern)
        profile = trace(path)
        # Align with scored rounds, omitting both warm-ups.
        injections = re.findall(r"poodle_inject used=(\d+) skipped=(\d+)", path.read_text())
        if injections:
            pairs = injections[-len(profile["blocks"]) :]
            assert len(pairs) == len(profile["blocks"])
            for b, (used, skipped) in zip(profile["blocks"], pairs, strict=True):
                b["used"] = int(used)
                b["skipped"] = int(skipped)
                assert b["used"] == b["kept"] + 1 and b["skipped"] == b["rollback"]
        save(f"{name}-trace.json", profile)
    if (EXPS / "summary.json").exists():
        checked = report(EXPS)
        assert checked == json.loads((EXPS / "summary.json").read_text())
        shutil.copyfile(EXPS / "validation.jsonl", OUT / "validation.jsonl")
        save("summary.json", checked)


if __name__ == "__main__":
    collect()
