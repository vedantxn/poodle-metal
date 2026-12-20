"""Summarize per-block profile traces. GPU and wait durations overlap."""

import json
import re
import statistics as st
import sys
from pathlib import Path


def trace(path):
    task = -1
    blocks = []
    gpu = wait = 0
    sampling = rollback = 0
    for line in Path(path).read_text().splitlines():
        if "processing task, is_child" in line:
            task += 1
            gpu = wait = sampling = rollback = 0
        match = re.search(r"poodle_sync gpu_us=([\d.]+) host_wait_us=(\d+)", line)
        if match:
            gpu += float(match[1])
            wait += float(match[2])
        match = re.search(r"poodle_sample us=(\d+) rollback=(\d+)", line)
        if match:
            sampling = int(match[1])
            rollback = int(match[2])
        if "poodle_round " in line:
            fields = dict(word.split("=") for word in line.split("poodle_round ")[1].split())
            mode = fields.pop("mode")
            if task >= 2:
                blocks.append(
                    dict(
                        task=task - 2,
                        mode=mode,
                        **{k: int(v) for k, v in fields.items()},
                        sampling_us=sampling,
                        rollback=rollback,
                        gpu_us=round(gpu, 1),
                        wait_us=wait,
                    )
                )
            gpu = wait = sampling = rollback = 0
    if not blocks:
        raise ValueError("No scored profile events. Enable POODLE_TRACE=1.")
    # Sync intervals up to and including the first generation step include prefill.
    later = [b for i, b in enumerate(blocks) if i > 0 and blocks[i - 1]["task"] == b["task"]]
    return {
        "source": Path(path).name,
        "requests": len({b["task"] for b in blocks}),
        "rounds": len(blocks),
        "accepted": sum(b["kept"] for b in blocks),
        "offered": sum(b["proposed"] for b in blocks),
        "median_us": {
            k: st.median(b[k] for b in (later if k in ["gpu_us", "wait_us"] else blocks))
            for k in ["draft_us", "verify_us", "sampling_us", "gpu_us", "wait_us"]
        },
        "blocks": blocks,
    }


if __name__ == "__main__":
    print(json.dumps(trace(sys.argv[1]), indent=2))
