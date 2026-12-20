"""Repeat the V5 schedule with newly compiled binaries in a separate results directory."""

import argparse
import json
import os
import time

from bench import LAB
from cases import FAMILIES
from v2_bench import HERE, digest, power
from v5_bench import EXE, SPLITS, V5, reference, run, schedule
from v5_report import summarize


def prepare():
    archive = HERE / "results" / "v5" / "lock.json"
    old = json.loads(archive.read_text())
    base = reference()
    for field in ("target", "draft", "datasets", "cap"):
        assert old[field] == base[field]
    assert old["configs"] == {"stock": "df7", "v4": base["configs"]["v4"], "v5": V5}
    assert old["harness"] == digest(HERE / "v5_bench.py")
    assert digest(os.environ["MODEL"]) == old["target"]
    assert digest(LAB / "dflash.gguf") == old["draft"]
    binaries = {arm: digest(path) for arm, path in EXE.items()}
    assert len(set(binaries.values())) == 3
    return {
        **old,
        "binaries": binaries,
        "independent_replication": True,
        "replication_runner": digest(__file__),
        "original_manifest": digest(archive),
        "locked_at": time.time(),
    }


def validate(rows, lock):
    expected = (
        (s, rep, off, arm, key)
        for s, rep, off, order, block in schedule(lock)
        for arm in order
        for key, _, _ in block
    )
    assert len(rows) == 1800
    for r, want in zip(rows, expected, strict=True):
        assert tuple(r[k] for k in ("split", "rep", "block", "config", "case")) == want
        assert r["recorded"] >= lock["locked_at"] and not r["cache_n"]
        assert r["binary_sha256"] == lock["binaries"][r["config"]]
        assert 1 < r["predicted_n"] == len(r["tokens"]) <= lock["cap"][r["split"]]


def main():
    if not __debug__:
        raise RuntimeError("Require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="check files and schedule, then exit")
    args = parser.parse_args()
    lock = prepare()
    if args.check_only:
        assert sum(len(block) * len(order) for _, _, _, order, block in schedule(lock)) == 1800
        print(json.dumps(lock, indent=2))
        return
    folder = LAB / time.strftime("replication-%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=False)
    (LAB / "logs").mkdir(exist_ok=True)
    print(folder, flush=True)
    (folder / "lock.json").write_text(json.dumps(lock, indent=2))
    path = folder / "validation.jsonl"
    for split, rep, off, order, block in schedule(lock):
        while True:
            while not power():
                time.sleep(15)
            start = time.time() - time.monotonic()
            batch = []
            for arm in order:
                batch.extend(run(arm, split, rep, off, block, lock))
                if abs(time.time() - time.monotonic() - start) > 1 or not power():
                    break
            else:
                break
        with path.open("a") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in batch)
    rows = list(map(json.loads, path.read_text().splitlines()))
    validate(rows, lock)
    results = {
        s: {g: summarize(rows, s, g) for g in ("all", "non_edit", "writing_code", *FAMILIES)}
        for s in (*SPLITS, "combined")
    }
    results["independent_replication"] = True
    (folder / "summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results["combined"]["all"]["v5"], indent=2))


if __name__ == "__main__":
    main()
