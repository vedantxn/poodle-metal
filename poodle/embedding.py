"""Follow-up ablation. Move the remaining token gather to Metal, if supported."""

import json
import os
import statistics as st
from pathlib import Path
from unittest.mock import patch

import bench
from cases import cases
from placement import summary


def run():
    lock = json.loads(Path(".lab/v2/lock.json").read_text())
    os.environ["ENGINE"] = "build-metal/bin/llama-server"
    original = bench.config
    rows = []
    diagnostic = None
    data = cases("dev")[:8]
    for i, metal in enumerate((True, False, False, True, True)):
        debug = i == 4
        os.environ["GGML_SCHED_DEBUG"] = "2" if debug else "0"

        def config(name, debug=debug, metal=metal):
            args, env = original(name)
            if metal:
                args += ["-ot", "^token_embd[.]weight$=MTL0"]
            if debug:
                args += ["-lv", "5"]
            return args, env

        log = Path(f".lab/logs/embedding-{i}.log")
        bench.wait_idle()
        with (
            patch.object(bench, "config", config),
            bench.server(lock["configs"]["v2"], log, 18539) as (req, pid, _),
        ):
            if debug:
                for _, prompt, _ in (data[0], data[3]):
                    bench.generate(req, prompt, 32)
            else:
                for prompt in ("Write a short note.", "What is a list?"):
                    bench.generate(req, prompt, 24)
                for k, prompt, _ in data:
                    while True:
                        bench.wait_idle(pid)
                        row = bench.generate(req, prompt)
                        if not bench.wait_idle(pid):
                            break
                    rows.append(dict(row, case=k, metal=metal, rep=i // 2))
        if debug:
            diagnostic = summary(log)

    def rates(placement):
        return st.geometric_mean(r["predicted_per_second"] for r in rows if r["metal"] == placement)

    mismatch = [k for k, _, _ in data if len({tuple(r["tokens"]) for r in rows if r["case"] == k}) != 1]
    report = {
        "metal": rates(True),
        "normal": rates(False),
        "ratio": rates(True) / rates(False),
        "mismatch": mismatch,
    }
    print(report, diagnostic["splits"])
    Path("poodle/results/v2/embedding.json").write_text(
        json.dumps(dict(report, trace=diagnostic, rows=rows), indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
