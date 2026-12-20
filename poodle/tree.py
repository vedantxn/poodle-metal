"""Export real DFlash alternatives for the isolated native verifier. Dev only."""

import json
import re
import sys
from pathlib import Path

from cases import cases


def prepare(run):
    root = Path(".lab")
    rows = [
        r
        for r in map(json.loads, (root / f"{run}.jsonl").read_text().splitlines())
        if r["config"] == "df7+tree+trace"
    ]
    prompts = {k: p for k, p, _ in cases("dev")}
    task = -3
    blocks = []
    log = root / "logs" / f"{run}-0-0-df7+tree+trace.log"
    for line in log.read_text().splitlines():
        if "processing task, is_child" in line:
            task += 1
        if task < 0:
            continue
        match = re.search(r"poodle_tree pos=(\d+) i=(\d+) a=(\d+) b=(\d+) gap=([-\d.]+)", line)
        if not match:
            continue
        pos, i, a, b = map(int, match.groups()[:4])
        if i == 1:
            r = rows[task]
            assert r["split"] == "dev" and r["rep"] == 0
            offset = pos - r["prompt_n"]
            assert 0 <= offset < len(r["tokens"])
            prompt = (
                "<|im_start|>user\n"
                + prompts[r["case"]]
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            blocks.append(
                {
                    "case": r["case"],
                    "prompt": prompt,
                    "pos": pos,
                    "prior": r["tokens"][:offset],
                    "anchor": r["tokens"][offset],
                    "a": [],
                    "b": [],
                    "gap": [],
                }
            )
        block = blocks[-1]
        assert block["pos"] == pos and len(block["a"]) == i - 1
        block["a"].append(a)
        block["b"].append(b)
        block["gap"].append(float(match.group(5)))
    assert task + 1 == len(rows) and blocks
    return [b for b in blocks if len(b["a"]) == 7]


def coverage(run):
    rows = {
        r["case"]: r
        for r in map(json.loads, Path(f".lab/{run}.jsonl").read_text().splitlines())
        if r["config"] == "df7+tree+trace"
    }
    stats = {}
    blocks = prepare(run)
    for n in (4, 8):
        linear = two = oracle = wins = 0
        for r in blocks:
            real = rows[r["case"]]["tokens"][len(r["prior"]) + 1 :]

            def count(z, real=real):
                return 1 + next((i for i, t in enumerate(z) if i >= len(real) or real[i] != t), len(z))

            x = r["a"][: n - 1]
            split = min(range(n - 1), key=r["gap"].__getitem__)
            alternatives = [count(x[:j] + [r["b"][j]] + x[j + 1 :]) for j in range(n - 1)]
            linear += count(x)
            two += max(count(x), alternatives[split])
            wins += count(x) < alternatives[split]
            oracle += max(count(x), *alternatives)
        stats[n] = {"blocks": len(blocks), "linear": linear, "two": two, "oracle": oracle, "wins": wins}
    return stats


if __name__ == "__main__":
    if "--coverage" in sys.argv:
        print(json.dumps(coverage(sys.argv[1]), indent=2))
    else:
        seen = set()
        for row in prepare(sys.argv[1]):
            if "--first" in sys.argv and row["case"] in seen:
                continue
            seen.add(row["case"])
            print(json.dumps(row))
