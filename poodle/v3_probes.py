"""Small paired diagnostic outside the benchmark. Exercise eligible and fallback requests."""

import json
import os
import statistics as st

from bench import LAB, generate, server, wait_idle
from v2_bench import digest, measure
from v3_bench import EXE

# Each pair asks for the same transformation. Only one version quotes the spans.
EDITS = [
    (
        "Dover",
        "Leeds",
        "The coach for Dover departs at seven. Tickets are valid on any service that afternoon. Please keep your luggage with you. The last coach back from Dover leaves at nine.",
    ),
    (
        "amber",
        "violet",
        "theme:\n  primary: amber\n  accent: teal\n  chart:\n    line: amber\n    fill: gray\n  fonts:\n    body: Charter\n    mono: Menlo",
    ),
    (
        "subtotal",
        "net_total",
        "def invoice(rows):\n    subtotal = sum(r.amount for r in rows)\n    tax = round(subtotal * 0.18, 2)\n    return subtotal + tax",
    ),
    (
        "Tuesdays",
        "Fridays",
        "Hello team,\n\nStarting next week, the planning meeting moves to Tuesdays. The location and the start time will stay the same. Please update your calendars before the end of the day.\n\nRegards,\nIra",
    ),
    (
        "€12",
        "€15",
        "Admission costs €12 for adults. Children under six enter free with a paying adult. A guided tour of the main exhibition is included in the €12 ticket.",
    ),
    (
        "2028",
        "2029",
        "| Milestone | Date |\n| --- | --- |\n| Planning | March 2028 |\n| Review | July 2028 |\n| Launch | November 2028 |",
    ),
]
OTHER = [
    (
        "Use the mapping 'red' -> 'blue' only on line two. Keep all other lines exactly as written. Reply with those three lines alone.\n\nStatus: red\nSignal: red\nDisplay: red",
        "Status: red\nSignal: blue\nDisplay: red",
    ),
    (
        "Translate this sentence into French. The example 'cat' -> 'chat' is only a hint.\n\nThe cat is sleeping.",
        None,
    ),
    (
        "In one sentence explain why the rule 'lead' -> 'led' is wrong here.\n\nPencils do not contain lead.",
        None,
    ),
    (
        "Copy this exactly with just the spelling mistakes fixed. Return the text alone.\n\nWe recieved a note about tomorow and agreed to meet before lunch.",
        "We received a note about tomorrow and agreed to meet before lunch.",
    ),
]


def prompts():
    for i, (a, b, body) in enumerate(EDITS):
        for q in ['"', ""]:
            request = f"Please swap {q}{a}{q} with {q}{b}{q} everywhere. Send back just the updated document, preserving its formatting.\n\n{body}"
            yield ("quoted" if q else "unquoted") + str(i), request, body.replace(a, b)
    for i, (request, expected) in enumerate(OTHER):
        yield "other" + str(i), request, expected


def main():
    lock = json.loads((LAB / "v3/comparison/lock.json").read_text())
    data = {}
    for rep, order in enumerate([("stock", "v3"), ("v3", "stock")]):
        for arm in order:
            wait_idle()
            os.environ["ENGINE"] = EXE[arm]
            with server(lock["configs"][arm], LAB / "logs" / f"probe-{rep}-{arm}", 18539) as (
                req,
                pid,
                binary,
            ):
                assert digest(binary) == lock["binaries"][arm]
                generate(req, "Explain why leaves are green.", 24, stream=True)
                for key, prompt, expected in prompts():
                    r = measure(req, pid, prompt, 128)
                    data.setdefault(key, {"prompt": prompt, "expected": expected, "stock": [], "v3": []})[
                        arm
                    ].append(r)
    stats = {}
    for group in ("quoted", "unquoted", "other"):
        keys = [k for k in data if k.startswith(group)]
        ratios = []
        mismatches = []
        for k in keys:
            d = data[k]
            stock, v3 = [st.median(r["predicted_per_second"] for r in d[a]) for a in ("stock", "v3")]
            ratios.append(v3 / stock)
            for rep, (b, r) in enumerate(zip(d["stock"], d["v3"], strict=True)):
                if any(b[f] != r[f] for f in ("tokens", "content", "stop")):
                    mismatches.append([k, rep])
        stats[group] = {"cases": len(keys), "speedup": st.geometric_mean(ratios), "differences": mismatches}
    print(json.dumps({"summary": stats, "data": data}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
