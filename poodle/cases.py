"""Frozen synthetic prompts. Dev uses the first ten entries per family."""

import ast
import json

WRITING = [
    "Ask a designer called Mira to review an updated icon before Friday.|Mira",
    "Why does the sky look red near sunset?|light",
    "How many wheels on 9 bicycles plus 3 tricycles? Include the number and explain.|27",
    "Explain how a tree uses light to a child.|light",
    "Write a product launch announcement for a timer named Finch.|Finch",
    "What is a cache in computing? Give a practical example.|cache",
    "I bought five boxes of six pencils and gave four away. Explain how many remain, using digits.|26",
    "Write a thank-you to Isha for rescuing our concert recording.|Isha",
    "Explain why a library uses an index.|index",
    "Tell a very short story about a curious otter.|otter",
    "A train travels 90 km in 1.5 hours. What is the average speed? Show the arithmetic with digits.|60",
    "Write an apology to Kunal about a late delivery.|Kunal",
    "Summarize what happens to water at its boiling point.|water",
    "Create a friendly invitation for a pottery workshop at Studio Six.|Studio Six",
    "Give one reason the moon has phases.|moon",
    "What will eight packets of nine cards minus eleven cards leave? Give digits and reasoning.|61",
    "Draft a crisp release note for offline mode in Tide.|Tide",
    "Explain why using a pencil is useful for a sketch.|pencil",
    "Tell a miniature story about a lost red umbrella.|umbrella",
    "What costs less per apple, 4 for 12 or 6 for 15? Explain using digits.|15",
    "Write a short, polite bug report about a broken export button.|export",
    "Explain the purpose of a bicycle chain.|chain",
    "How many minutes are in two and a half hours? Show your work in digits.|150",
    "Explain one advantage of a reusable bottle.|bottle",
    "Write a short scene in a bakery during a storm.|bakery",
    "Nora reads 17 pages per day for four days. Explain the total using digits.|68",
    "Compare a compass and a paper map for hiking.|compass",
    "Write a two-sentence introduction to a newsletter called Sparrow.|Sparrow",
    "Explain how a mirror works in everyday terms.|light",
    "A bag has five blue beads and two red beads. Explain the probability of drawing red as a fraction.|2/7",
    "Write a thank-you message to Amara for a handmade postcard.|Amara",
    "Explain why a computer uses a fan.|heat",
    "Pitch a new puzzle game called Pebbles to a busy parent.|Pebbles",
    "A jar holds 36 cookies split among four children. How many each? Explain in digits.|9",
    "Explain why salt dissolves in water.|water",
]

# Grade by comparing the parsed function to the reference. Never execute arbitrary model output.
CODE = [
    ("twice", "n", "double n", "2 * n"),
    ("spread", "xs", "maximum minus minimum of a nonempty list", "max(xs) - min(xs)"),
    ("is_even", "n", "whether n is even", "n % 2 == 0"),
    ("reverse", "s", "the string reversed with slicing", "s[::-1]"),
    ("initial", "s", "first character in uppercase", "s[0].upper()"),
    ("mid", "a, b", "arithmetic mean of two numbers", "(a + b) / 2"),
    ("trim", "s", "remove whitespace at both ends", "s.strip()"),
    ("triple", "x", "three times x", "x * 3"),
    ("tail", "xs", "the last three items with slicing", "xs[-3:]"),
    ("square", "n", "n squared using multiplication", "n * n"),
    ("area", "w, h", "area of a rectangle", "w * h"),
    ("join_names", "names", "join names with comma followed by space", "', '.join(names)"),
    ("first_three", "xs", "the first three items with slicing", "xs[:3]"),
    ("remainder", "a, b", "remainder of a divided by b", "a % b"),
    ("cube", "n", "cube n with exponentiation", "n ** 3"),
    ("normalize", "s", "strip surrounding whitespace then lowercase", "s.strip().lower()"),
    ("unique_count", "xs", "number of distinct items", "len(set(xs))"),
    ("negate", "n", "negative of n", "-n"),
    ("digits", "n", "number of decimal digits of a positive integer", "len(str(n))"),
    ("has_space", "s", "whether s contains a space", "' ' in s"),
    ("right", "s", "last character via negative index", "s[-1]"),
    (
        "within",
        "x, lo, hi",
        "whether x is between lo and hi inclusive, using chained comparisons",
        "lo <= x <= hi",
    ),
    ("to_minutes", "h, m", "total minutes from hours h and minutes m", "h * 60 + m"),
    ("words", "s", "split on arbitrary whitespace", "s.split()"),
    ("sort_desc", "xs", "a new descending sorted list using sorted", "sorted(xs, reverse=True)"),
    (
        "safe_first",
        "xs",
        "first item or None for an empty list, using a conditional expression",
        "xs[0] if xs else None",
    ),
    ("every_other", "xs", "every other item starting at index zero using slicing", "xs[::2]"),
    ("ratio", "a, b", "ordinary quotient a divided by b", "a / b"),
    ("distance", "x, y", "absolute difference using abs", "abs(x - y)"),
    ("positive", "n", "whether n is strictly above zero", "n > 0"),
    ("prefix", "s, p", "whether s starts with p using startswith", "s.startswith(p)"),
    ("discount", "price, off", "subtract a fixed amount off from price", "price - off"),
    ("sum_squares", "a, b", "sum of the squares using exponentiation", "a ** 2 + b ** 2"),
    ("mean", "xs", "average of a nonempty list using sum", "sum(xs) / len(xs)"),
    ("period", "s", "append a period using addition", "s + '.'"),
]
NAMES = [
    "Anita",
    "Omar",
    "Lin",
    "Pierre",
    "Val",
    "Sam",
    "Tessa",
    "Finn",
    "Nia",
    "Matteo",
    "Nori",
    "Hugo",
    "Alex",
    "Imani",
    "Theo",
    "Siya",
    "Arun",
    "Leo",
    "Noor",
    "Maia",
    "Sara",
    "Max",
    "Jo",
    "Felix",
    "Ira",
    "Bao",
    "Kira",
    "Dev",
    "Mina",
    "Avi",
    "Lila",
    "Zoe",
    "Kit",
    "Vera",
    "Yun",
]
ITEMS = [
    "lighthouse",
    "wallet",
    "calendar",
    "microphone",
    "raffle",
    "schedule",
    "copy",
    "dashboard",
    "printer",
    "chart",
    "invoice",
    "sketch",
    "budget",
    "export",
    "bookmark",
    "headset",
    "proposal",
    "slide",
    "deck",
    "camera",
    "key",
    "agenda",
    "train",
    "notebook",
    "guide",
    "timer",
    "ticket",
    "project",
    "report",
    "studio",
    "widget",
    "parcel",
    "playlist",
    "poster",
    "receipt",
]
FAMILIES = ["writing", "code", "tool", "edit"]


def fixture(i, family):
    if family == "writing":
        goal, check = WRITING[i].split("|")
        return goal + " Use at most 30 words. Give only the answer.", check
    if family == "code":
        name, args, goal, reference = CODE[i]
        return (
            f"Write a one-line Python function def {name}({args}) returning {goal}. Use a single return statement. No annotations, code fences or explanations.",
            f"def {name}({args}): return {reference}",
        )
    who, item = NAMES[i], ITEMS[i]
    if family == "tool":
        op, params = [
            ("create_ticket", {"owner": who, "topic": item, "priority": "high", "days": i + 2}),
            ("move_file", {"source": item + ".txt", "folder": who, "overwrite": False}),
            ("add_event", {"title": item, "guest": who, "hour": 8 + i % 9, "duration": 30}),
            ("reserve", {"customer": who, "product": item, "count": i + 3, "notify": True}),
            ("assign", {"project": item, "team": [who, "Alex"], "deadline": f"2027-03-{1 + i % 27:02d}"}),
        ][i % 5]
        desc = ", ".join(k + " is " + json.dumps(v, ensure_ascii=False) for k, v in params.items())
        return (
            f'Call {op} where {desc}. Return only a JSON object with keys "name" (tool name) and "arguments" (object). No code fence.',
            {"name": op, "arguments": params},
        )
    source, old, new = [
        (
            f"Hi {who},\n\nThanks for sending the {item} yesterday. I will review the remaining comments on Tuesday morning and share the changes with the team before lunch. Please keep the original version in the shared folder.\n\nBest,\nRae",
            "Tuesday",
            "Wednesday",
        ),
        (
            json.dumps(
                {
                    "owner": who,
                    "topic": item,
                    "settings": {"retries": 2, "region": "north", "enabled": True},
                    "log_level": "info",
                    "tags": ["public", "daily"],
                },
                indent=2,
            ),
            '"retries": 2',
            '"retries": 5',
        ),
        (
            f'def load_{item}(source):\n    """Read records for {who}."""\n    records = source.read_all()\n    for row in records:\n        if row.active:\n            yield row.key, row.value',
            "row.active",
            "row.visible",
        ),
        (
            f"# Checklist for {who}\n\n- Verify the {item} at the front desk\n- Contact the morning shift by phone\n- Collect the signed handover note\n- File the report in the project archive\n- Lock the room before leaving",
            "morning",
            "evening",
        ),
        (
            f"We recieved the {item} from {who} during the weekly review. The group agreed to test it in two locations before deciding whether to expand the trial. Our next review is scheduled for the last working day of the month.",
            "recieved",
            "received",
        ),
    ][i % 5]
    return (
        f"Replace `{old}` with `{new}` in the text below. Return only the complete edited text, preserving all other characters. No code fences.\n\n"
        + source,
        source.replace(old, new),
    )


def cases(split):
    return [
        (f"{fam}-{i:02}", *fixture(i, fam))
        for i in (range(10) if split == "dev" else range(10, 35))
        for fam in FAMILIES
    ]


def grade(case, text, expected):
    try:
        if case.startswith("writing"):
            return expected.casefold() in text.casefold() and len(text.split()) <= 30
        if case.startswith("tool"):
            return json.loads(text) == expected
        if case.startswith("code"):
            return ast.dump(ast.parse(text.strip())) == ast.dump(ast.parse(expected))
        return text == expected
    except (ValueError, SyntaxError):
        return False


if __name__ == "__main__":
    import hashlib

    for split in ["dev", "test"]:
        rows = cases(split)
        assert len({x[1] for x in rows}) == len(rows)
        print(split, len(rows), hashlib.sha256(json.dumps(rows).encode()).hexdigest())
