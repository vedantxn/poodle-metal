"""Lock and run a randomized, resumable, three-way benchmark on AC power."""

import argparse
import hashlib
import json
import os
import random
import statistics as st
import subprocess
import time
from pathlib import Path

from bench import LAB, generate, server, wait_idle
from cases import cases, grade
from fresh import fresh, grade_fresh

V1 = "ng7df7+n6+k=32768+greedy+adapt+split=4"
ARMS = ["stock", "v1", "v2"]
EXE = {"stock": ".lab/stock", "v1": ".lab/v1", "v2": "build-metal/bin/llama-server"}
HERE = Path(__file__).resolve().parent
SEED = 20539


def dataset(split):
    if split == "fresh":
        return fresh()
    assert split in ("test", "dev")
    return cases(split)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(candidate):
    base = json.loads((HERE / "results" / "validation-lock.json").read_text())
    binaries = {a: digest(exe) for a, exe in EXE.items()}
    assert binaries["stock"] == base["stock"]["df7"]["sha256"]
    assert binaries["v1"] == base["fork"][V1]["sha256"]
    assert base["target"] == digest(os.environ["MODEL"]) and base["draft"] == digest(LAB / "dflash.gguf")
    return {
        "configs": {"stock": "df7", "v1": V1, "v2": candidate},
        "binaries": binaries,
        "target": base["target"],
        "draft": base["draft"],
        "seed": SEED,
        "block": 20,
        "reps": 3,
        "cap": {"test": 96, "fresh": 224},
        "datasets": {
            s: hashlib.sha256(json.dumps(dataset(s)).encode()).hexdigest() for s in ("test", "fresh")
        },
        "selection_sha256": digest(LAB / "v2finaldev.jsonl"),
        "harness": {
            p: digest(HERE / p)
            for p in (
                "bench.py",
                "v2_bench.py",
                "v2_select.py",
                "v2_report.py",
                "cases.py",
                "fresh.py",
                "quality.py",
            )
        },
    }


def schedule(lock):
    rng = random.Random(lock["seed"])
    # Rotate a random initial order across repeats. Each arm gets each
    # position exactly five times per suite, even with only five blocks.
    orders = {s: rng.sample(ARMS, len(ARMS)) for s in ("test", "fresh")}
    for rep in range(lock["reps"]):
        for split in ("test", "fresh"):
            rows = dataset(split)
            rng.shuffle(rows)
            order = orders[split][rep:] + orders[split][:rep]
            for offset in range(0, len(rows), lock["block"]):
                for arm in order:
                    yield split, rep, offset, arm, rows[offset : offset + lock["block"]]
                order = order[1:] + order[:1]


def power():
    return "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True)


def measure(request, pid, prompt, n):
    while True:
        wait_idle(pid)
        while not power():
            print("Waiting for AC power", flush=True)
            time.sleep(20)
        now = time.time()
        start = time.monotonic()
        r = generate(request, prompt, n, stream=True)
        if abs((time.time() - now) - (time.monotonic() - start)) > 1 or wait_idle(pid) or not power():
            print("Retrying interrupted sample", flush=True)
            continue
        # Some servers suppress stream events inside a multi-byte character.
        # Reconfirm the entire token list separately without changing the timing.
        if len(r["tokens"]) != r["predicted_n"]:
            check = generate(request, prompt, n)
            assert check["content"] == r["content"] and check["predicted_n"] == r["predicted_n"]
            r["tokens"] = check["tokens"]
            r["confirmed_nonstream"] = True
        assert len(r["tokens"]) == r["predicted_n"] and 0 < r["ttft_ms"] <= r["wall_ms"], r
        return r


def main():
    if not __debug__:
        raise RuntimeError("Validation requires Python assertions")
    (LAB / "logs").mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", metavar="CONFIG")
    ap.add_argument("--smoke", metavar="CONFIG")
    args = ap.parse_args()
    if args.smoke:
        for arm, config in zip(ARMS, ["df7", V1, args.smoke]):
            os.environ["ENGINE"] = EXE[arm]
            with server(config, LAB / "logs" / ("v2smoke-" + arm), 18539) as (req, pid, _):
                for key, prompt, _ in dataset("dev")[:4]:
                    r = measure(req, pid, prompt, 96)
                    print(
                        arm,
                        key,
                        r["predicted_n"],
                        r["tokens"][-1],
                        round(r["ttft_ms"]),
                        round(r["wall_ms"]),
                        flush=True,
                    )
        return
    folder = LAB / "v2"
    folder.mkdir(exist_ok=True)
    lockfile = folder / "lock.json"
    if args.freeze:
        from v2_select import selection

        choice = selection(LAB / "v2finaldev.jsonl")
        assert args.freeze == choice["candidate"], choice
        lock = manifest(args.freeze)
        with lockfile.open("x") as f:
            json.dump(dict(lock, locked_at=time.time()), f, indent=2)
    lock = json.loads(lockfile.read_text())
    assert dict(manifest(lock["configs"]["v2"]), locked_at=lock["locked_at"]) == lock
    path = folder / "validation.jsonl"
    existing = list(map(json.loads, path.read_text().splitlines())) if path.exists() else []
    cursor = 0
    with path.open("a") as f:
        for split, rep, off, arm, block in schedule(lock):
            done = min(len(existing) - cursor, len(block))
            for key, _, _ in block[:done]:
                r = existing[cursor]
                assert (r["case"], r["split"], r["rep"], r["config"], r["binary_sha256"]) == (
                    key,
                    split,
                    rep,
                    arm,
                    lock["binaries"][arm],
                )
                cursor += 1
            if done == len(block):
                continue
            wait_idle()
            name = lock["configs"][arm]
            os.environ["ENGINE"] = EXE[arm]
            out = LAB / "logs" / f"v2-{rep}-{split}-{off}-{arm}-{done}.log"
            with server(name, out, 18539) as (req, pid, exe):
                assert digest(exe) == lock["binaries"][arm]
                for prompt in (
                    "List the first 20 elements in the periodic table.",
                    "Copy this exactly.\nThe last train departed on time. The street was empty.",
                ):
                    generate(req, prompt, 24, stream=True)
                rates = []
                for key, prompt, answer in block[done:]:
                    r = measure(req, pid, prompt, lock["cap"][split])
                    rss = int(subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="]))
                    r.update(
                        case=key,
                        config=arm,
                        split=split,
                        rep=rep,
                        block=off,
                        recorded=time.time(),
                        rss_kib=rss,
                        passed=(grade_fresh if split == "fresh" else grade)(key, r["content"], answer),
                        binary_sha256=lock["binaries"][arm],
                    )
                    print(json.dumps(r, ensure_ascii=False), file=f, flush=True)
                    rates.append(r["predicted_per_second"])
                print(
                    time.strftime("%T"),
                    split,
                    rep,
                    off,
                    arm,
                    round(st.geometric_mean(rates), 2),
                    flush=True,
                )
    assert cursor == len(existing)


if __name__ == "__main__":
    main()
