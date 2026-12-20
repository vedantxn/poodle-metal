"""Run a single local Poodle prompt. Uses the native fork and a private loopback server."""

import argparse
import json
import os
import socket
import sys
from pathlib import Path

from bench import LAB, server


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", help="read from stdin if omitted")
    p.add_argument(
        "--mode",
        choices=["auto", "edit", "fixed", "mtp", "plain", "dflash", "lookup", "v2", "v3", "v4", "v5"],
        default="auto",
    )
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument(
        "--model",
        type=Path,
        default=os.getenv(
            "MODEL", Path.home() / "Library/Application Support/Paws/models/Underdog-Poodle-4B.Q4_K_M.gguf"
        ),
    )
    args = p.parse_args()
    prompt = args.prompt or sys.stdin.read()
    if not prompt.strip():
        p.error("Please supply a prompt")
    if not 0 < args.max_tokens <= 4096:
        p.error("max-tokens must be between 1 and 4096")
    model = args.model.expanduser().resolve()
    if not model.exists():
        p.error(f"Missing model {model}")
    os.environ["MODEL"] = str(model)
    os.chdir(Path(__file__).resolve().parents[1])
    (LAB / "logs").mkdir(exist_ok=True, parents=True)
    lock = LAB / "validation-lock.json"
    draft = (LAB / "dflash.gguf").exists()
    selected = "ng7df7+n6+k=32768+greedy+adapt+split=4"
    if lock.exists():
        selected = json.loads(lock.read_text())["candidate"]
    modes = {
        "v5": "ng31df7+n6+bs+top+late+policy=7+k=32768+split=4+mma=14",
        "v4": "ng31df7+n6+bs+top+late+policy=5+k=32768+split=4+mma=14",
        "v3": "ng31df7+n6+bs+top+late+policy=4+k=32768+split=4+mma=11",
        "v2": "ng7df7+n6+bs+top+late+policy=2+k=32768+split=4",
        "plain": "base",
        "fixed": "df7+k=32768+greedy+split=4",
        "lookup": "ng16",
        "dflash": "df7",
        "edit": "ng7df7+n6+k=32768+greedy+adapt",
        "mtp": "ng7mtp3+n6+k=16384+greedy+adapt",
    }
    v2_lock = LAB / "v2" / "lock.json"
    if args.mode == "v2" and v2_lock.is_file():
        modes["v2"] = json.loads(v2_lock.read_text())["configs"]["v2"]
    name = modes[args.mode] if args.mode != "auto" else (selected if draft else modes["mtp"])
    if "df" in name and not draft:
        p.error("Prepare .lab/dflash.gguf first or choose --mode mtp")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with server(name, LAB / "logs" / f"run-{port}.log", port) as (request, _, _):
        reply = request(
            {
                "model": "local",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
                "seed": 42,
                "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        choice = reply["choices"][0]
        print(choice["message"]["content"])
        t = reply["timings"]
        print(
            f"{name}   {t['predicted_per_second']:.1f} tok/s   {t['predicted_n']} tokens   {choice['finish_reason']}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
