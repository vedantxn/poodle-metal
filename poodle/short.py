"""Illustrate baseline sensitivity on 48-token prefixes of the original edits."""

import json
import os
import statistics as st
from pathlib import Path

from bench import generate, server, wait_idle
from v2_bench import EXE, digest


def main():
    source = Path(__file__).parent
    tests = json.loads((source / "original.json").read_text())
    lock = json.loads(Path(".lab/v2/lock.json").read_text())
    rows = []
    config = {"plain": "base", "stock": "df7", "v2": lock["configs"]["v2"]}
    os.environ["ENGINE"] = EXE["v2"]
    order = list(config)
    for rep in range(2):
        for arm in order:
            wait_idle()
            with server(config[arm], Path(f".lab/logs/short-{arm}-{rep}.log"), 18539) as (req, pid, exe):
                sha = digest(exe)
                assert sha == lock["binaries"]["stock" if arm == "plain" else arm]
                for prompt in ("What is a triangle?", "List the first 20 elements in the periodic table."):
                    generate(req, prompt, 24)
                for key, test in tests.items():
                    prompt = test["request"]["messages"][0]["content"]
                    while True:
                        wait_idle(pid)
                        r = generate(req, prompt, 48)
                        if not wait_idle(pid):
                            break
                    assert len(r["tokens"]) == r["predicted_n"] == 48
                    r.update(case=key, rep=rep, arm=arm, binary_sha256=sha)
                    rows.append(r)
        order.reverse()
    medians = {arm: st.median(r["predicted_per_second"] for r in rows if r["arm"] == arm) for arm in order}
    ref = {(r["case"], r["rep"]): r["tokens"] for r in rows if r["arm"] == "v2"}
    matches = {
        a: sum(r["tokens"] == ref[(r["case"], r["rep"])] for r in rows if r["arm"] == a) for a in order
    }
    ratios = {a: medians["v2"] / medians[a] for a in order}
    nums = {"median_tps": medians, "matching_v2": matches, "v2_over": ratios}
    (source / "results/v2/short.json").write_text(json.dumps(dict(nums, rows=rows), indent=2) + "\n")
    print(nums)


if __name__ == "__main__":
    main()
