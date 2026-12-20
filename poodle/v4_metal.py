"""Compare every float emitted by the selected Metal kernels against V3."""

import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

from v2_bench import digest


def collect(path, mode):
    folder = path / str(mode)
    folder.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("POODLE_")}
    env.update(
        POODLE_SPLIT="4",
        POODLE_GROUP="1",
        POODLE_WIDE="1",
        POODLE_MMA=str(mode),
        POODLE_DUMP_DIR=str(folder),
    )
    result = subprocess.run(
        ["build-metal/bin/poodle-kernels", os.environ["MODEL"]],
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )
    records = list(csv.DictReader(result.stdout.splitlines()))
    # The original Q4_K path already exceeds 0.002 relative error against
    # double accumulation. Report it explicitly and check parity separately.
    assert result.returncode in (0, 1) and len(records) == 9, result.stderr
    assert all(float(r["rel_l2"]) < (0.012 if r["type"] == "q4_K" else 0.002) for r in records)
    if mode == 14:
        assert all(k in result.stderr for k in ("pd_q4_K_f32", "pd_q6_K_f32", "pdidx_f32"))
    for r in records:
        raw = folder / (
            r["tensor"] + "-" + r["positions"] + "-" + (r["rows"] if r["indexed"] == "1" else "0") + ".bin"
        )
        assert raw.stat().st_size == int(r["positions"]) * int(r["rows"]) * 4
        r["sha256"] = digest(raw)
    return records


def main():
    if not __debug__:
        raise RuntimeError("Require assertions")
    with tempfile.TemporaryDirectory(dir=".lab") as folder:
        old = collect(Path(folder), 11)
        new = collect(Path(folder), 14)
        checks = []
        for a, b in zip(old, new, strict=True):
            assert all(a[f] == b[f] for f in ("tensor", "type", "positions", "rows", "indexed"))
            checks.append({"v3": a, "v4": b, "identical": a["sha256"] == b["sha256"]})
        print(json.dumps(checks, indent=2))
        assert all(c["identical"] for c in checks)


if __name__ == "__main__":
    main()
