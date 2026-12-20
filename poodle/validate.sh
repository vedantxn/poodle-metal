#!/bin/bash
# Evaluate a frozen pair. No uploading or publishing.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
name="$1"
stock="$2"
fork="$3"
decision=$(python poodle/freeze.py ".lab/$stock.jsonl" ".lab/$fork.jsonl" ".lab/$name-lock.json")
read -r baseline candidate <<< "$decision"
echo "Locked $baseline and $candidate"
python poodle/bench.py "$name" "$baseline" "$candidate" --rounds 3 --split test --block 20 --seed 7321
python poodle/compare.py ".lab/$name.jsonl" "$baseline" "$candidate" --json ".lab/$name-summary.json" --release
