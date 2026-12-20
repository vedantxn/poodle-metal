"""Render paired results from the exported evidence. No hand-entered speed figures."""

import json
from pathlib import Path

from cases import FAMILIES


def table(results):
    lines = [
        "| Group | Stock tok/s | V1 tok/s | V2 tok/s | V2 / stock, 95% CI | V2 / V1 | Stock → V2 ms | V2 differences |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for family in ["all", *FAMILIES]:
        s = results[family]
        base, old, new = s["stock"], s["v1"], s["v2"]
        ratio, low, high = new["vs_stock"]["predicted_per_second"]
        v1 = new["vs_v1"]["predicted_per_second"][0]
        lines.append(
            f"| {family.title()} | {base['tps']:.2f} | {old['tps']:.2f} | {new['tps']:.2f} | {ratio:.3f}× ({low:.3f}–{high:.3f}) | {v1:.3f}× | {base['wall_ms']:.0f} → {new['wall_ms']:.0f} | {len(new['mismatches'])}/{new['requests']} |"
        )
    lines.extend(
        [
            "",
            "| Engine | First text ms | Prompt ms | Total ms | Acceptance | Peak sampled MiB | Checks passed | Capped |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ["stock", "v1", "v2"]:
        s = results["all"][arm]
        lines.append(
            f"| {arm.upper()} | {s['ttft_ms']:.0f} | {s['prefill_ms']:.0f} | {s['wall_ms']:.0f} | {s['acceptance']:.1%} | {s['peak_rss_mib']:.0f} | {s['passed']}/{s['requests']} | {s['capped']} |"
        )
    all_rows = results["all"]
    ratio, low, high = all_rows["v2"]["vs_stock"]["wall_ms"]
    lines.extend(
        [
            "",
            f"The paired geometric mean of V2 / stock total request time was {ratio:.3f} ({low:.3f}–{high:.3f}). V1 differed from stock on {len(all_rows['v1']['mismatches'])} responses.",
        ]
    )
    differences = sorted({key for key, _, _ in all_rows["v2"]["mismatches"]})
    if differences:
        lines.append("V2 differences occurred on " + ", ".join(differences) + ".")
    return "\n".join(lines)


if __name__ == "__main__":
    source = Path(__file__).parent / "results/v2/summary.json"
    summary = json.loads(source.read_text())
    for name, title in (("test", "Original regression suite"), ("fresh", "Unseen longer suite")):
        print("## " + title + "\n")
        print(table(summary["results"][name]))
        print()
