#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"
mkdir -p .lab/v2
if [[ ! -e .lab/v2/lock.json ]]; then
    python poodle/v2_select.py > .lab/v2/selection.json
    candidate="$(python -c 'import json; print(json.load(open(".lab/v2/selection.json"))["candidate"])')"
    caffeinate -i python poodle/v2_bench.py --freeze "$candidate"
else
    caffeinate -i python poodle/v2_bench.py
fi
python poodle/v2_report.py .lab/v2 > .lab/v2/summary.json
