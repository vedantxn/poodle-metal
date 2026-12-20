"""Counterbalanced V5 comparison with the original V4 models, cases, and controls."""

import hashlib
import json
import os
import random
import statistics as st
import subprocess
import time

from bench import LAB, generate, server, wait_idle
from cases import grade
from fresh import grade_fresh
from v2_bench import HERE, dataset, digest, measure, power
from v4_bench import reference as original

EXE = {"stock": ".lab/stock", "v4": ".lab/v5/v4", "v5": "build-metal/bin/llama-server"}
V5 = "ng31df7+n6+bs+top+late+policy=7+k=32768+split=4+mma=14"
SPLITS = ("test", "fresh")


def reference():
    base = json.loads((HERE / "results" / "v4" / "lock.json").read_text())
    old = original()
    assert digest(HERE / "v4_bench.py") == base["harness"]
    for key in ("target", "draft", "datasets", "cap"):
        assert base[key] == old[key]
    for s in SPLITS:
        assert hashlib.sha256(json.dumps(dataset(s)).encode()).hexdigest() == base["datasets"][s]
    return base


def manifest():
    base = reference()
    binaries = {arm: digest(path) for arm, path in EXE.items()}
    for key in ("stock", "v4"):
        assert binaries[key] == base["binaries"][key]
    assert digest(os.environ["MODEL"]) == base["target"]
    assert digest(LAB / "dflash.gguf") == base["draft"]
    return {
        "configs": {"stock": "df7", "v4": base["configs"]["v4"], "v5": V5},
        "binaries": binaries,
        "target": base["target"],
        "draft": base["draft"],
        "datasets": base["datasets"],
        "cap": base["cap"],
        "seed": 31711,
        "block": 10,
        "reps": 3,
        "harness": digest(__file__),
    }


def schedule(lock):
    rng = random.Random(lock["seed"])
    orders = {s: rng.sample(list(EXE), len(EXE)) for s in SPLITS}
    for rep in range(lock["reps"]):
        for split in SPLITS:
            rows = dataset(split)
            rng.shuffle(rows)
            order = orders[split][rep:] + orders[split][:rep]
            for offset in range(0, len(rows), lock["block"]):
                yield split, rep, offset, order, rows[offset : offset + lock["block"]]
                order = order[1:] + order[:1]


def run(arm, split, rep, off, rows, lock):
    wait_idle()
    os.environ["ENGINE"] = EXE[arm]
    log = LAB / "logs" / f"v5-{rep}-{split}-{off}-{arm}.log"
    block = []
    with server(lock["configs"][arm], log, 18539) as (req, pid, exe):
        assert digest(exe) == lock["binaries"][arm]
        for prompt in (
            "List the first 20 elements in the periodic table.",
            "Copy this exactly.\nThe last train departed on time. The street was empty.",
        ):
            generate(req, prompt, 24, stream=True)
        for key, prompt, answer in rows:
            r = measure(req, pid, prompt, lock["cap"][split])
            grade_fn = grade_fresh if split == "fresh" else grade
            r.update(
                case=key,
                split=split,
                rep=rep,
                block=off,
                config=arm,
                binary_sha256=lock["binaries"][arm],
                recorded=time.time(),
                passed=grade_fn(key, r["content"], answer),
                rss_kib=int(subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="])),
            )
            block.append(r)
    print(
        time.strftime("%T"),
        split,
        rep,
        off,
        arm,
        round(st.geometric_mean(r["predicted_per_second"] for r in block), 2),
        flush=True,
    )
    return block


def main():
    if not __debug__:
        raise RuntimeError("Require assertions")
    folder = LAB / "v5" / "comparison"
    folder.mkdir(parents=True, exist_ok=True)
    (LAB / "logs").mkdir(exist_ok=True)
    lockpath = folder / "lock.json"
    expected = manifest()
    if not lockpath.exists():
        with lockpath.open("x") as f:
            json.dump(dict(expected, locked_at=time.time()), f, indent=2)
    lock = json.loads(lockpath.read_text())
    assert dict(expected, locked_at=lock["locked_at"]) == lock
    path = folder / "validation.jsonl"
    existing = list(map(json.loads, path.read_text().splitlines())) if path.exists() else []
    cursor = 0
    for split, rep, off, arms, rows in schedule(lock):
        if cursor < len(existing):
            for arm in arms:
                for key, _, _ in rows:
                    r = existing[cursor]
                    assert (
                        r["case"],
                        r["config"],
                        r["rep"],
                        r["split"],
                        r["block"],
                        r["binary_sha256"],
                    ) == (key, arm, rep, split, off, lock["binaries"][arm])
                    cursor += 1
            continue
        # Keep a whole matched block together, including on laptops that sleep.
        while True:
            while not power():
                time.sleep(15)
            start = time.time() - time.monotonic()
            batch = []
            for arm in arms:
                batch.extend(run(arm, split, rep, off, rows, lock))
                if abs(time.time() - time.monotonic() - start) > 1 or not power():
                    print("Sleep or power change. Retrying entire paired block.", flush=True)
                    break
            else:
                break
        with path.open("a") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batch))
    assert cursor == len(existing)


if __name__ == "__main__":
    main()
