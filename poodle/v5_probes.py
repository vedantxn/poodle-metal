"""Small paired diagnostic outside the benchmark. Exercise eligible and fallback requests."""

import json
import os
import statistics as st

from bench import LAB, generate, server, wait_idle
from v2_bench import digest, measure
from v3_probes import prompts
from v5_bench import EXE


def main():
    if not __debug__:
        raise RuntimeError("Require assertions")
    lock = json.loads((LAB / "v5/comparison/lock.json").read_text())
    data = {}
    for rep, order in enumerate([("stock", "v5"), ("v5", "stock")]):
        for arm in order:
            wait_idle()
            os.environ["ENGINE"] = EXE[arm]
            with server(lock["configs"][arm], LAB / "logs" / f"v5-probe-{rep}-{arm}", 18539) as (
                req,
                pid,
                binary,
            ):
                assert digest(binary) == lock["binaries"][arm]
                generate(req, "Explain why leaves are green.", 24, stream=True)
                for key, prompt, expected in prompts():
                    r = measure(req, pid, prompt, 128)
                    data.setdefault(key, {"prompt": prompt, "expected": expected, "stock": [], "v5": []})[
                        arm
                    ].append(r)
    stats = {}
    for group in ("quoted", "unquoted", "other"):
        keys = [k for k in data if k.startswith(group)]
        ratios = []
        mismatches = []
        for k in keys:
            d = data[k]
            stock, v5 = [st.median(r["predicted_per_second"] for r in d[a]) for a in ("stock", "v5")]
            ratios.append(v5 / stock)
            for rep, (b, r) in enumerate(zip(d["stock"], d["v5"], strict=True)):
                if any(b[f] != r[f] for f in ("tokens", "content", "stop")):
                    mismatches.append([k, rep])
        stats[group] = {"cases": len(keys), "speedup": st.geometric_mean(ratios), "differences": mismatches}
    print(json.dumps({"summary": stats, "data": data}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
