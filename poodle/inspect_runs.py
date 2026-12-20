import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from cases import FAMILIES

for path in sys.argv[1:]:
    results = defaultdict(list)
    print(path, " " * 18, "all  ", " ".join(f[:5] for f in FAMILIES), " accept  ms  pass")
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        results[r["config"]].append(r)
    for name, rows in results.items():

        def speed(f, rows=rows):
            vals = [r["predicted_per_second"] for r in rows if r["case"].startswith(f)]
            return st.geometric_mean(vals) if vals else 0

        print(
            f"{name:26}{len(rows):3} ",
            " ".join(f"{speed(f):5.1f}" for f in ["", *FAMILIES]),
            f"{sum(r.get('draft_n_accepted', 0) for r in rows) / max(1, sum(r.get('draft_n', 0) for r in rows)):.3f}",
            round(st.mean(r["wall_ms"] for r in rows)),
            sum(r["passed"] for r in rows),
        )
