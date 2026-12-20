"""Regenerate paper tables and vector figures using archived measurements only."""

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "v5"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
INK, GRAY, LINE = "#162D40", "#4E6374", "#CDD8DE"
GREEN, OCHRE, PALE = "#006E72", "#A94B19", "#E9F4F3"
FAMILIES = {"writing": "Writing", "code": "Code", "tool": "JSON calls", "edit": "Literal edits"}
ARMS = ("stock", "v4", "v5")
COMMANDS = {}


# Use the matching Type 1 metrics and outlines distributed with ReportLab.
# This keeps text searchable and embeds the diagram fonts in the paper.
pdfmetrics.standardFonts.__embed__ = True
font_dir = Path(reportlab.__file__).parent / "fonts"
for family, filename in {
    "Helvetica": "_a______",
    "Helvetica-Bold": "_ab_____",
    "Courier": "com_____",
    "Courier-Bold": "cob_____",
}.items():
    face = pdfmetrics.EmbeddedType1Face(
        str(font_dir / (filename + ".afm")), str(font_dir / (filename + ".pfb"))
    )
    pdfmetrics.registerTypeFace(face)
    pdfmetrics.registerFont(pdfmetrics.Font("Plot" + family, face.name, "WinAnsiEncoding"))


def command(name, value):
    assert name not in COMMANDS
    COMMANDS[name] = str(value)


def figure(name, width, height):
    canvas = Canvas(
        str(FIG / (name + ".pdf")),
        pagesize=(width, height),
        invariant=1,
        initialFontName="PlotHelvetica",
    )
    canvas.setCreator("Poodle Metal measurement analysis")
    canvas.setTitle(name.replace("-", " ").title())
    return canvas


def label(c, x, y, text, size=9.2, color=INK, font="Helvetica", align="left"):
    c.setFillColor(HexColor(color))
    c.setFont("Plot" + font, size)
    {"left": c.drawString, "right": c.drawRightString, "center": c.drawCentredString}[align](x, y, text)


def rule(c, x1, y1, x2, y2, color=LINE, width=0.65):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.line(x1, y1, x2, y2)


def rect(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, stroke=0, fill=1)


def dot(c, x, y, radius, color):
    c.setFillColor(HexColor(color))
    c.circle(x, y, radius, fill=1, stroke=0)


def mechanism():
    c = figure("verification", 460, 125)
    label(c, 0, 112, "Request", 9.5, INK, "Helvetica-Bold")
    label(c, 78, 112, 'Use site="B2", count=7, open=true. Omit the last field.', 9, INK, "Courier")
    rule(c, 0, 102, 460, 102)
    label(c, 0, 84, "Emitted", 9.5, INK, "Helvetica-Bold")
    label(c, 78, 84, '{"site": "B2", ', 10, INK, "Courier")
    label(c, 458, 84, "Model prefix", 8.8, GRAY, align="right")
    label(c, 0, 60, "Proposal", 9.5, INK, "Helvetica-Bold")
    rect(c, 76, 55, 64, 17, PALE)
    rect(c, 140, 55, 97, 17, "#FBEEE4")
    label(c, 78, 60, '"count": 7', 10, GREEN, "Courier-Bold")
    label(c, 140, 60, ', "open": true}', 10, OCHRE, "Courier")
    label(c, 458, 60, "Inferred from the input", 8.8, GRAY, align="right")
    label(c, 0, 36, "Verification", 9.5, INK, "Helvetica-Bold")
    label(c, 78, 36, '"count": 7', 10, GREEN, "Courier-Bold")
    label(c, 140, 36, "}", 10, INK, "Courier-Bold")
    label(c, 458, 36, "Target predicts a closing brace", 8.8, GRAY, align="right")
    rule(c, 0, 26, 460, 26)
    label(c, 0, 8, "Result", 9.5, INK, "Helvetica-Bold")
    label(c, 78, 8, '{"site": "B2", "count": 7}', 10, INK, "Courier")
    label(c, 458, 8, "Speculative suffix discarded", 8.8, OCHRE, align="right")
    c.save()


def forest(summary):
    c = figure("throughput", 460, 146)
    start, end = 89, 325

    def x(f):
        return start + (f - 0.95) / 1.05 * (end - start)

    for v in (1, 1.2, 1.4, 1.6, 1.8, 2):
        rule(c, x(v), 19, x(v), 129, GRAY if v == 1 else LINE, 0.8 if v == 1 else 0.45)
        label(c, x(v), 5, f"{v:.1f}x", 8.6, GRAY, align="center")
    label(c, 0, 135, "Workload", 9, INK, "Helvetica-Bold")
    label(c, 458, 135, "Ratio   [95% interval]", 9, INK, "Helvetica-Bold", "right")
    rule(c, 0, 130, 460, 130)
    for i, (key, family) in enumerate([*FAMILIES.items(), ("all", "All prompts")]):
        mean, low, high = summary["combined"][key]["v5"]["vs_stock"]["predicted_per_second"]
        assert 0.95 <= low < high <= 2
        y = 118 - i * 20 - (8 if key == "all" else 0)
        color = GREEN if key != "all" else INK
        if key == "all":
            rule(c, 0, y + 14, 460, y + 14)
        style = "Helvetica-Bold" if key == "all" else "Helvetica"
        label(c, 0, y - 3, family, 9.5, INK, style)
        rule(c, x(low), y, x(high), y, color, 1.6)
        for bound in (low, high):
            rule(c, x(bound), y - 3, x(bound), y + 3, color, 1.0)
        dot(c, x(mean), y, 3.4, color)
        label(c, 458, y - 3, f"{mean:.3f}x   [{low:.3f}, {high:.3f}]", 9.4, color, style, "right")
    c.save()


def plot_pairs(rows):
    series = defaultdict(list)
    for (split, case), arms in rows.items():
        f = case.partition("-")[0]

        def rate(arm, arms=arms):
            return st.median(v["predicted_per_second"] for v in arms[arm])

        series[f, split].append(rate("v5") / rate("v4"))
    c = figure("increment", 460, 158)
    low = min(0.9, math.floor(10 * min(min(r) for r in series.values())) / 10)
    high = max(1.6, math.ceil(10 * max(max(r) for r in series.values())) / 10)

    def y(v):
        return 26 + (v - low) * 108 / (high - low)

    label(c, 0, 146, "V5 / V4 decode rate", 9.5, INK, "Helvetica-Bold")
    for x, legend, color in ((299, "Original", GREEN), (380, "Longer", OCHRE)):
        dot(c, x, 149, 2.4, color)
        label(c, x + 7, 146, legend, 9, INK)
    for i in range(round(10 * low), round(10 * high) + 1):
        if i % 2 and i != 10:
            continue
        v = i / 10
        rule(c, 29, y(v), 460, y(v), GRAY if i == 10 else LINE, 0.8 if i == 10 else 0.5)
        label(c, 24, y(v) - 3, f"{v:.1f}x", 8.6, GRAY, align="right")
    for j, (key, name) in enumerate(FAMILIES.items()):
        mid = 83 + j * 107
        label(c, mid, 7, name, 9.5, INK, "Helvetica-Bold", "center")
        for shift, split, color in ((-22, "test", GREEN), (22, "fresh", OCHRE)):
            values = sorted(series[key, split])
            assert len(values) == 25
            # Avoid obscuring nearby prompts. Displace horizontally only.
            occupied = []
            for v in values:
                for side in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5):
                    x = mid + shift + side * 3.65
                    if all(math.hypot(x - xx, y(v) - yy) > 3.55 for xx, yy in occupied):
                        break
                occupied.append((x, y(v)))
                dot(c, x, y(v), 1.7, color)
            rule(
                c,
                mid + shift - 19,
                y(st.geometric_mean(values)),
                mid + shift + 19,
                y(st.geometric_mean(values)),
                INK,
                1.5,
            )
    c.save()


def data():
    summary = json.loads((RESULTS / "summary.json").read_text())
    records = list(map(json.loads, (RESULTS / "validation.jsonl").read_text().splitlines()))
    assert len(records) == 1800
    rows = defaultdict(lambda: defaultdict(list))
    for r in records:
        rows[r["split"], r["case"]][r["config"]].append(r)
    assert len(rows) == 200
    for arms in rows.values():
        for arm in ARMS:
            assert len(arms[arm]) == 3
            for r, b in zip(arms[arm], arms["stock"], strict=True):
                assert all(r[k] == b[k] for k in ("tokens", "content", "stop", "passed", "rep"))
    return summary, rows


def tables(summary, rows):
    overall = summary["combined"]["all"]
    stock, prev, new = (overall[k] for k in ARMS)
    metric = "predicted_per_second"
    for var, row in (("Stock", stock), ("Previous", prev), ("New", new)):
        command(var + "TPS", f"{row['tps']:.2f}")
        command(var + "MS", f"{row['mean_ms']:.0f}")
        command(var + "First", f"{row['first_ms']:.0f}")
        command(var + "RSS", f"{row['peak_rss_mib']:,.0f}")
    command("WallGain", f"{100 * (1 - new['mean_ms'] / stock['mean_ms']):.1f}")
    command("WallPair", f"{new['vs_stock']['wall_ms'][0]:.3f}")
    elapsed = {arm: sum(r["predicted_ms"] for d in rows.values() for r in d[arm]) for arm in ARMS}
    command("Pooled", f"{elapsed['stock'] / elapsed['v5']:.3f}")
    command("Score", new["passed"])
    command(
        "Wins",
        sum(
            st.median(v[metric] for v in d["v5"]) > st.median(v[metric] for v in d["stock"])
            for d in rows.values()
        ),
    )
    assert all(not r["mismatches"] and not r["unstable"] and r["capped"] == 0 for r in overall.values())
    for label_, ref in (("Combined", "stock"), ("Increment", "v4")):
        mean, lo, hi = new["vs_" + ref][metric]
        command(label_, f"{mean:.4f}")
        command(label_ + "CI", f"{lo:.3f}--{hi:.3f}")
    command(
        "Repeats", ", ".join(f"{p['v5']['vs_stock'][metric][0]:.4f}" for p in summary["per_repeat"])
    )
    for i, split in enumerate(("test", "fresh")):
        command(
            ("Short" if i == 0 else "Long") + "Tool",
            f"{summary[split]['tool']['v5']['vs_v4'][metric][0]:.3f}",
        )
    for short, key in (
        ("WritingCode", "writing_code"),
        ("NoEdits", "non_edit"),
        ("Edits", "edit"),
        ("Tools", "tool"),
    ):
        command(short, f"{summary['combined'][key]['v5']['vs_stock'][metric][0]:.3f}")
    lines = []
    for split, key, title in (
        ("test", "all", "Original"),
        ("fresh", "all", "Longer"),
        ("combined", "all", "Combined"),
        *(("combined", key, title) for key, title in FAMILIES.items()),
        ("combined", "writing_code", "Writing + code"),
    ):
        metrics = summary[split][key]
        a, b, c = [metrics[k] for k in ARMS]
        if key == "writing" or key == "writing_code":
            lines.append(r"\midrule")
        lines.append(
            f"{title} & {c['prompts']} & {a['tps']:.2f} & {b['tps']:.2f} & {c['tps']:.2f} & {c['vs_stock'][metric][0]:.4f} & {c['vs_v4'][metric][0]:.4f} & {a['mean_ms']:.0f} & {c['mean_ms']:.0f}"
            + r" \\"
        )
    command("RatesTable", "\n".join(lines))
    bygroup = []
    for key, title in FAMILIES.items():
        values = []
        for split in ("test", "fresh"):
            group = [
                d["stock"][0] for (s, k), d in rows.items() if split == s and k.startswith(key + "-")
            ]
            assert len(group) == 25
            values += [str(st.median(r[f] for r in group)) for f in ("prompt_n", "predicted_n")]
            values += [str(sum(r["passed"] for r in group)) + "/25"]
        bygroup.append(title + " & " + " & ".join(values) + r" \\")
    command("DatasetTable", "\n".join(bygroup))
    totals = []
    for split in ("test", "fresh"):
        for arm in ARMS:
            group = [
                r for (s, k), d in rows.items() if s == split and k.startswith("tool-") for r in d[arm]
            ]
            totals.append((sum(r["draft_n"] for r in group), sum(r["draft_n_accepted"] for r in group)))
    command("Proposals", " & ".join(f"{accepted:,}/{drafted:,}" for drafted, accepted in totals[:3]))
    command(
        "LongProposals", " & ".join(f"{accepted:,}/{drafted:,}" for drafted, accepted in totals[3:])
    )
    for s, var in (("test", "OriginalChanged"), ("fresh", "LongerChanged")):
        changed = sum(
            any(
                x["draft_n"] != y["draft_n"] or x["draft_n_accepted"] != y["draft_n_accepted"]
                for x, y in zip(d["v4"], d["v5"], strict=True)
            )
            for (split, k), d in rows.items()
            if s == split and k.startswith("tool-")
        )
        command(var, changed)
    base = summary["combined"]["writing_code"]["v5"]["vs_stock"][metric][0]
    t, e = [summary["combined"][g]["v5"]["vs_stock"][metric][0] for g in ("tool", "edit")]
    command("Reweight", f"{(base**0.8) * (t * e) ** 0.1:.3f}")


def diagnostics():
    old = json.loads((RESULTS / "probes.json").read_text())["summary"]
    new = json.loads((RESULTS / "transfer.json").read_text())["summary"]
    lines = []
    for key, name in (
        ("quoted", "Quoted edit"),
        ("unquoted", "Same edit, no quotes"),
        ("other", "Exceptions and other instructions"),
    ):
        d = old[key]
        lines.append(
            f"{name} & {d['cases']} & {2 * d['cases']} & {d['speedup']:.3f} & --- & {len(d['differences'])}"
            + r" \\"
        )
    lines.append(r"\midrule")
    for key, name in (
        ("inline", "Inline assignments"),
        ("bullet", "Bullet list"),
        ("change", "Drop a field or reverse order"),
    ):
        d = new[key]
        command(key.title() + "Gain", f"{d['vs_v4']:.3f}")
        command(key.title() + "Pass", d["v5"]["passed"])
        lines.append(
            f"{name} & 6 & 18 & {d['vs_stock']:.3f} & {d['vs_v4']:.3f} & {d['v5']['different']}"
            + r" \\"
        )
    command("DiagnosticTable", "\n".join(lines))
    command(
        "ProbeErrors",
        sum(len(g["differences"]) for g in old.values())
        + sum(g["v5"]["different"] for g in new.values()),
    )


if __name__ == "__main__":
    mechanism()
    summary, rows = data()
    forest(summary)
    plot_pairs(rows)
    tables(summary, rows)
    diagnostics()
    (HERE / "numbers.tex").write_text(
        "".join("\\newcommand{\\" + k + "}{" + v + "}\n" for k, v in COMMANDS.items())
    )
