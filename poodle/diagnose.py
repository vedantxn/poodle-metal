"""Post-test attribution only. Never used for selecting a configuration."""

import json
from pathlib import Path

from bench import generate, server, wait_idle
from cases import cases

lab = Path(".lab")
lock = json.loads((lab / "validation-lock.json").read_text())
data = json.loads((lab / "validation-summary.json").read_text())
trace = list(map(json.loads, (lab / "validation.jsonl").read_text().splitlines()))
ids = sorted({k for k, _ in data["all"]["mismatches"]})
ref, chosen = lock["baseline"], lock["candidate"]
fixtures = {case: prompt for case, prompt, _ in cases("test")}
outcomes = {}
for case in ids:
    x, y = [
        [r["tokens"] for r in trace if r["config"] == name and r["case"] == case] for name in (ref, chosen)
    ]
    outcomes[case] = {
        "stock_stable": all(a == x[0] for a in x),
        "fork_stable": all(a == y[0] for a in y),
        "common_prefix": next(
            (i for i, (a, b) in enumerate(zip(x[0], y[0])) if a != b), min(len(x[0]), len(y[0]))
        ),
        "variants": {},
    }
if ids:
    for name in [
        "ng7df7+n6",
        "df7+adapt",
        "df7+k=32768+greedy+adapt",
        "base",
        "df7+greedy",
        "df7+split=4",
        "df7+k=32768",
        "df7+k=32768+greedy+split=4",
        "ng7df7+n6+k=32768+greedy+adapt",
    ]:
        wait_idle()
        with server(name, lab / "logs" / f"diagnose-{name}.log", 18539) as (request, pid, _):
            for case in ids:
                wait_idle(pid)
                r = generate(request, fixtures[case])
                matching = [
                    label
                    for label in (ref, chosen)
                    if any(
                        row["tokens"] == r["tokens"]
                        for row in trace
                        if row["case"] == case and row["config"] == label
                    )
                ]
                outcomes[case]["variants"][name] = {"matches": matching, "answer": r["content"]}
                print(case, name, matching, flush=True)
Path("poodle/results/diagnostics.json").write_text(json.dumps(outcomes, indent=2) + "\n")
