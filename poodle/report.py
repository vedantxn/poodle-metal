"""Build a local, reproducible, human-readable report after validation."""

import hashlib
import json
import shutil
from pathlib import Path

folder = Path(__file__).resolve().parent
lab = folder.parent / ".lab"
out = folder / "results"
report = folder / "RESULTS.md"


def main():
    lock = json.loads((lab / "validation-lock.json").read_text())
    results = json.loads((lab / "validation-summary.json").read_text())
    base, engine = lock["baseline"], lock["candidate"]
    for name in [
        "validation-lock.json",
        "validation-summary.json",
        "validation.jsonl",
        "devstock.jsonl",
        "devfork.jsonl",
    ]:
        shutil.copyfile(lab / name, out / name)
    g = results["gates"]
    all_rows = results["all"]
    headline = "## Held-out comparison"
    lines = [
        headline,
        "",
        f"The frozen comparison was `{base}` versus `{engine}`. Each handled 100 prompts three times. The table shows geometric mean decode rates in tokens/s and arithmetic means of per-prompt median request times in milliseconds.",
        "",
        "| Group | Stock | Fork | Speed ratio, 95% interval | Stock ms | Fork ms | Token mismatches |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for family in ("all", "writing", "code", "tool", "edit"):
        s = results[family]
        x, y = s[base], s[engine]
        rate, lower, upper = s["speed"]
        lines.append(
            f"| {family.capitalize()} | {x['tps']:.2f} | {y['tps']:.2f} | {rate:.3f}× ({lower:.3f}–{upper:.3f}) | {x['ms']:.0f} | {y['ms']:.0f} | {len(s['mismatches'])}/{y['requests']} |"
        )
    x, y = all_rows[base], all_rows[engine]
    lines += [
        "",
        f"Stock and fork passed {x['passed']} and {y['passed']} of 300 strict checks respectively. On the 75 code trials, the supplementary functional check passed {x['code_examples']} and {y['code_examples']}. The token cap was reached {x['capped']} and {y['capped']} times.",
        "",
        f"Mean prompt processing was {x['prefill_ms']:.1f} versus {y['prefill_ms']:.1f} ms. Peak sampled process RSS was {x['rss_mib']:.0f} versus {y['rss_mib']:.0f} MiB. Proposal acceptance was {x['acceptance']:.1%} versus {y['acceptance']:.1%} across all measured requests.",
        "",
        f"Speed target of 2.4× {'met' if g['goal'] else 'missed'}. Minimum of 1.8× {'met' if g['minimum'] else 'missed'}.",
        "",
        "The development runs were interrupted by other work on the Mac. The harness waited for active inference jobs and retried detected overlaps. Thermal and background load can still vary, especially between development runs. Use the alternating held-out comparison to estimate the incremental gain.",
        "",
        "[Frozen selection](results/validation-lock.json) · [Complete metrics and failed gates](results/validation-summary.json) · [Paired replies and timings](results/validation.jsonl) · [Stock development data](results/devstock.jsonl) · [Fork development data](results/devfork.jsonl)",
    ]
    # Handwritten observations are specific to one run, never reuse them
    # for a new benchmark just because its directory contains an older trace.
    digest = hashlib.sha256((lab / "validation.jsonl").read_bytes()).hexdigest()
    notes = folder / ("notes-" + digest[:12] + ".md")
    if notes.exists():
        lines.extend(["", notes.read_text().strip()])
    text = report.read_text().split("\n" + headline)[0].rstrip()
    report.write_text(text + "\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
