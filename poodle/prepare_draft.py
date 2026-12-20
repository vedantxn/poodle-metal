"""Download and convert the official drafter. No target weight download."""

import hashlib
import json
import os
import subprocess as sp
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / ".lab"
DRAFT = "LoyalAI/Underdog-Poodle-4B-DFlash"
TARGET = "LoyalAI/Underdog-Poodle-4B"


def fetch(repo, revision, folder, allowed):
    folder.mkdir(exist_ok=True, parents=True)
    info = json.load(urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"))
    for meta in info["siblings"]:
        name = meta["rfilename"]
        if name not in allowed:
            continue
        dest = folder / name
        sha = meta.get("lfs", {}).get("sha256")
        if (
            not dest.exists()
            or dest.stat().st_size != meta["size"]
            or (sha and hashlib.file_digest(dest.open("rb"), "sha256").hexdigest() != sha)
        ):
            print("Fetching", name, meta["size"], flush=True)
            tmp = dest.with_suffix(".partial")
            sp.run(
                [
                    "curl",
                    "--fail",
                    "-LsS",
                    "--retry",
                    "4",
                    "--retry-all-errors",
                    "--connect-timeout",
                    "20",
                    "-o",
                    tmp,
                    f"https://huggingface.co/{repo}/resolve/{revision}/{name}",
                ],
                check=True,
            )
            if tmp.stat().st_size != meta["size"] or (
                sha and hashlib.file_digest(tmp.open("rb"), "sha256").hexdigest() != sha
            ):
                raise RuntimeError("Bad download " + name)
            os.replace(tmp, dest)


if __name__ == "__main__":
    fetch(
        TARGET,
        "732ed9d1bed381bef73bd3f1e13d936349cda5df",
        LAB / "target",
        {
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "chat_template.jinja",
            "LICENSE",
        },
    )
    fetch(
        DRAFT,
        "3cb1ba97ee5da4ab68f921c2316652dcba0ddfe8",
        LAB / "draft",
        {"config.json", "model.safetensors", "LICENSE"},
    )
    sp.run(
        [
            sys.executable,
            "convert_hf_to_gguf.py",
            ".lab/draft",
            "--target-model-dir",
            ".lab/target",
            "--outtype",
            "q8_0",
            "--outfile",
            ".lab/dflash.gguf",
        ],
        cwd=ROOT,
        check=True,
    )
