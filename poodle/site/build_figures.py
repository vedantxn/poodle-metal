"""Refresh the two static figures from the checked-in V5 benchmark files.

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

def chart(points):
    # The two endpoint coordinates encode the recorded medians. The connecting
    # curves only indicate pairings. There are no intermediate observations.
    for key in NAMES:
        if key == "all":
            continue
        pairs = points[key]
        wins = sum(b > a for a, b in pairs)
        yield f'<g data-series="{key}" data-wins="{wins}" aria-hidden="true">'
        for a, b in sorted(pairs):
            y1, y2 = 320 - a * 2, 320 - b * 2
            assert 0 <= y1 <= 320 and -12 <= y2 <= 320
            yield (f'  <path d="M0 {y1:.2f}C221 {y1:.2f} 279 {y2:.2f} 500 {y2:.2f}"/>')
        yield "</g>"

def table(summaries):
    for key, title in NAMES.items():
        stats = summaries[key]
        a, b = (stats[arm]["tps"] for arm in ("stock", "v5"))
        c, d = (stats[arm]["mean_ms"] for arm in ("stock", "v5"))
        rate = f"{b/a:.4f}×"
        time = f"−{100*(1-d/c):.1f}%"
        yield (f'<tr data-tps="{a:.8f},{b:.8f}" data-ms="{c:.8f},{d:.8f}" '
               f'data-rate="{rate}" data-time="{time}">')
        yield f'  <th scope="row">{title}</th>'
        yield ('  <td class="range"><div class="bar" style="'
               f'--base:{a/1.6:.3f}%;--v5:{b/1.6:.3f}%">'
               '<i class="baseline"></i><i class="candidate"></i></div></td>')
        yield f'  <td>{a:.2f}</td><td>{b:.2f}</td><td>{rate}</td>'
        yield "</tr>"

def main():
    points, summaries = benchmark()
    path = SITE / "index.html"
    html = path.read_text()
    for label, lines, width in (("lines", chart(points), 12), ("rows", table(summaries), 14)):
        start = f"<!-- measured-{label} -->"
        end = f"<!-- end-{label} -->"
        block = ("\n" + " " * width).join([start, *lines, end])
        html, n = re.subn(start + "(?:.*?" + end + ")?", block, html, flags=re.DOTALL)
        assert n == 1
    path.write_text(html)

if __name__ == "__main__":
    main()
