"""Refresh the static forest plot from the checked-in V5 benchmark files.

Run with Python 3.11 or later. No model, GPU, browser, or network required.
"""
from collections import defaultdict
import json
import math
from pathlib import Path
import re
from statistics import geometric_mean, median

SITE = Path(__file__).parent
SOURCE = SITE.parent / "results" / "v5"
NAMES = {
    "writing": "Writing",
    "code": "Code",
    "tool": "JSON calls",
    "edit": "Literal edits",
    "all": "All prompts",
}

def benchmark():
    summaries = json.loads((SOURCE / "summary.json").read_text())["combined"]
    rows = defaultdict(dict)
    for raw in (SOURCE / "validation.jsonl").read_text().splitlines():
        r = json.loads(raw)
        row = rows[r["split"], r["case"]]
        key = r["config"], r["rep"]
        assert key not in row
        row[key] = r
    points = defaultdict(list)
    for (_, name), row in sorted(rows.items()):
        assert len(row) == 9
        for repeat in range(3):
            for field in ("tokens", "content", "stop"):
                assert row["stock", repeat][field] == row["v5", repeat][field]
        values = tuple(
            median(row[arm, i]["predicted_per_second"] for i in range(3))
            for arm in ("stock", "v5")
        )
        points[name.split("-")[0]].append(values)
        points["all"].append(values)
    for key in NAMES:
        assert len(points[key]) == (200 if key == "all" else 50)
        expected = summaries[key]["v5"]["vs_stock"]["predicted_per_second"][0]
        assert math.isclose(geometric_mean(b / a for a, b in points[key]), expected)
    return points, summaries

def table(summaries):
    for key, title in NAMES.items():
        ratio, lo, hi = summaries[key]['v5']['vs_stock']['predicted_per_second']
        assert 1 <= lo < ratio < hi <= 2
        # An x coordinate of zero is parity. The last gridline is 2x.
        style = f"--mid:{(ratio-1)*100:.4f}%;--lo:{(lo-1)*100:.4f}%;--width:{(hi-lo)*100:.4f}%"
        yield (f'<tr><th scope="row">{title}</th>'
               f'<td class="plot" style="{style}"><i></i></td>'
               f'<td>{ratio:.3f}×</td><td class="ci">[{lo:.3f}, {hi:.3f}]</td></tr>')


def main():
    _, summaries = benchmark()
    path = SITE / "index.html"
    html = path.read_text()
    start, end = "<!-- measured-rows -->", "<!-- end-rows -->"
    block = ("\n" + " " * 8).join([start, *table(summaries), end])
    html, n = re.subn(start + ".*?" + end, block, html, flags=re.DOTALL)
    assert n == 1
    path.write_text(html)


if __name__ == "__main__":
    main()
