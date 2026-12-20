"""Diagnostic only. Exclude load and reserve graphs and avoid publishing raw debug logs."""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import bench
from cases import cases


def capture():
    original = bench.config

    def verbose(name):
        args, env = original(name)
        return args + ["-lv", "5"], env

    lock = json.loads(Path(".lab/v2/lock.json").read_text())
    os.environ["ENGINE"] = "build-metal/bin/llama-server"
    os.environ["GGML_SCHED_DEBUG"] = "2"
    for arm, config in [("plain", "base"), ("stock", "df7"), ("v2", lock["configs"]["v2"])]:
        bench.wait_idle()
        with (
            patch.object(bench, "config", verbose),
            bench.server(config, Path(f".lab/logs/placement-{arm}.log"), 18539) as (req, pid, _),
        ):
            for key, prompt, _ in (cases("dev")[0], cases("dev")[3]):
                bench.wait_idle(pid)
                r = bench.generate(req, prompt, 32)
                print(arm, key, len(r["tokens"]), flush=True)


def summary(path):
    counts = defaultdict(Counter)
    splits = Counter()
    graphs = 0
    task = 0
    for line in path.read_text(errors="replace").splitlines():
        if "processing task, is_child" in line:
            task += 1
        if not task:
            continue
        if m := re.search(r"## SPLIT #(\d+): (\S+) #", line):
            graphs += int(m[1] == "0")
            splits[m[2]] += 1
        if m := re.search(r"node #\s*\d+ \(\s*(\S+?)\):.*?\[\s*(\S+)\s+[^\]]*\] use=\d+,c=1:", line):
            counts[m[2]][m[1]] += 1
    assert task == 2 and counts and graphs, (task, counts, graphs)
    return {"requests": task, "scheduled_graphs": graphs, "splits": splits, "compute_nodes": counts}


if __name__ == "__main__":
    import sys

    if "--parse" not in sys.argv:
        capture()
    stats = {a: summary(Path(f".lab/logs/placement-{a}.log")) for a in ("plain", "stock", "v2")}
    print(json.dumps(stats, indent=2))
    Path(".lab/v2/placement.json").write_text(json.dumps(stats, indent=2) + "\n")
