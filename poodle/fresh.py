"""V2 held-out prompts. Generate deterministically, independently of timings."""

import json

from cases import FAMILIES, cases
from quality import code_examples

WRITING = [
    (
        "Write a note to Devon asking whether the venue has a ramp and a quiet room. Mention the 6 pm sound check and make the request easy to decline.",
        ["Devon", "ramp", "quiet"],
    ),
    (
        "Describe how to turn a small windowsill into a herb garden. Use mint and basil as your examples and mention one difference in watering needs.",
        ["mint", "basil", "water"],
    ),
    (
        "A desk has 48 cards. I take one quarter, then return five. Explain how many cards remain on the desk, showing the arithmetic using digits.",
        ["41"],
    ),
    (
        "Draft a post for neighbors about a lost gray scarf found at Linden Square. Explain how someone could identify it without posting their personal details.",
        ["Linden", "scarf"],
    ),
    (
        "A box holds 16 tiles. A mosaic uses five full boxes and nine loose tiles. Eleven tiles break. Show a child how to work out the usable total in digits.",
        ["78"],
    ),
    (
        "Explain why a compass can behave oddly next to a loudspeaker. Use the words magnet and needle. Suggest a simple way to check your explanation.",
        ["magnet", "needle"],
    ),
    (
        "Tell a short story set at the end of a train line. Include a conductor named Jules and a folded map. End the story with a question.",
        ["Jules", "map", "?"],
    ),
    (
        "Write a museum label for a cracked tea bowl repaired with gold. Explain why the maker may have chosen to keep the cracks visible.",
        ["gold", "crack"],
    ),
    (
        "Two clubs rent the same hall for 45 and 75 minutes, respectively. They split a 480 rupee bill in proportion to time. Show both amounts using digits.",
        ["180", "300"],
    ),
    (
        "Give a colleague a practical explanation of the difference between a queue and a stack. Use a cafeteria example for each.",
        ["queue", "stack"],
    ),
    (
        "Write a reply to Rina saying we can supply 30 chairs for the courtyard event and that she will need to borrow the rest. Ask her to confirm a pickup time.",
        ["Rina", "30", "chair"],
    ),
    (
        "Summarize this finding for a general reader and mention one limitation. Of 120 cyclists, 78 chose the river path on sunny days. The survey ran for one week in June.",
        ["78", "120", "week"],
    ),
    (
        "An elevator starts on floor 7, goes down 4, rises 9, then descends 2. Explain where it ends using digits. Include the intermediate floors.",
        ["3", "12", "10"],
    ),
    (
        "Give a concise spoken introduction to a podcast called Side Door about restoring a neighborhood cinema. Introduce the first guest, Noor, who ran the projector.",
        ["Side Door", "Noor"],
    ),
    (
        "Explain why the ice in an insulated bag melts slowly on a warm afternoon. Mention heat transfer and what happens when the zipper is open.",
        ["heat", "zip"],
    ),
    (
        "A printer finishes 12 pages per minute. After printing 84 pages it pauses for three minutes, then prints 60 more. Show the total elapsed minutes using digits.",
        ["15"],
    ),
    (
        "Write a short scene in which a gardener and a violinist disagree over a broken fence. Include a line of dialogue from each person.",
        ["fence"],
    ),
    (
        "A shop has 35 blue mugs, twice as many white mugs and 15 yellow mugs. It sells 24 mugs. State in digits how many remain, explaining the count.",
        ["96"],
    ),
    (
        "Explain to a new cook how to prepare a vinaigrette with oil, vinegar and mustard. Include a useful starting ratio and a tip for mixing.",
        ["oil", "vinegar", "mustard"],
    ),
    (
        "Draft the opening of a recommendation for Sam, who helped the bike co-op repair 42 bicycles and taught two classes. Keep it specific and factual.",
        ["Sam", "42"],
    ),
    (
        "In a relay, the first runner takes 89 seconds, the second 94 and the last 77. Explain the total time in seconds and then minutes and seconds. Use digits.",
        ["260", "4", "20"],
    ),
    (
        "Explain why a cardboard tube can carry more weight upright than a flat sheet of the same cardboard. Give a simple tabletop demonstration.",
        ["tube", "flat"],
    ),
    (
        "Write a brief guide to visiting a busy market with a group. Include advice about setting a meeting place and managing cash.",
        ["meet", "cash"],
    ),
    (
        "A gardener plants four rows of nine bulbs and three rows of six bulbs. Five fail to sprout. Show the arithmetic in digits and state the number that sprouted.",
        ["49"],
    ),
    (
        "Respond to a reader who says our chart about rainfall is hard to read. Acknowledge the issue and explain that the revision will label months and use a darker line.",
        ["month", "line"],
    ),
]
CODE = [
    (
        "For a nonempty list of numbers, compute its range as largest minus smallest.",
        "def span(xs): return max(xs) - min(xs)",
    ),
    (
        "Take the last three entries, returning all entries if the input is shorter.",
        "def last_three(xs): return xs[-3:]",
    ),
    (
        "Treat the list as circular and move its first element to the end. Empty stays empty.",
        "def rotate(xs): return xs[1:] + xs[:1]",
    ),
    (
        "Compute the mean of all the entries in a nonempty numerical list.",
        "def average(xs): return sum(xs) / len(xs)",
    ),
    (
        "Return whether the list contains any duplicate values. Values are hashable.",
        "def repeats(xs): return len(set(xs)) < len(xs)",
    ),
    (
        "Reverse the input, then take the entries at indices zero, two, four and so on.",
        "def backwards_skip(xs): return xs[::-2]",
    ),
    (
        "Remove the first and last items without changing the original list.",
        "def middle(xs): return xs[1:-1]",
    ),
    (
        "Find the larger of the two endpoint values in this nonempty sequence.",
        "def endpoint(xs): return max(xs[0], xs[-1])",
    ),
    (
        "Return a list of the two lowest entries of a numerical list in increasing order, including ties.",
        "def low_pair(xs): return sorted(xs)[:2]",
    ),
    (
        "Test whether this list is already sorted in increasing order, allowing equal neighbors.",
        "def ordered(xs): return xs == sorted(xs)",
    ),
    (
        "Collapse all whitespace and join the lowercased words using a single underscore.",
        "def slugify(s): return '_'.join(s.lower().split())",
    ),
    (
        "Return the last four characters after stripping whitespace from both ends. Preserve case.",
        "def label(s): return s.strip()[-4:]",
    ),
    (
        "Check whether this text reads the same backwards after trimming surrounding whitespace and lowercasing.",
        "def mirror(s): return s.strip().lower() == s.strip().lower()[::-1]",
    ),
    (
        "Convert a nonempty line to a list of uppercase words, splitting at whitespace.",
        "def shout(s): return s.upper().split()",
    ),
    (
        "Take the first whitespace-separated word in nonblank text and return its length.",
        "def initial_length(s): return len(s.split()[0])",
    ),
    (
        "Ignore the case of both strings by converting them to lowercase. Check whether the first starts with the second.",
        "def has_start(s, p): return s.lower().startswith(p.lower())",
    ),
    (
        "The inputs are positive integers. Count how many more units a needs to reach the next multiple of b. Return zero if it already divides evenly.",
        "def padding(a, b): return (-a) % b",
    ),
    (
        "Given two side lengths of a rectangle, compute its perimeter.",
        "def border(a, b): return 2 * (a + b)",
    ),
    (
        "Return the square of the difference of the input values.",
        "def square_gap(a, b): return (a - b) ** 2",
    ),
    (
        "Return the smaller magnitude of the two signed numbers.",
        "def small_abs(a, b): return min(abs(a), abs(b))",
    ),
    ("Return the distance between the inputs on a number line.", "def separation(a, b): return abs(a - b)"),
    (
        "Test if the input integer is divisible by 3 without a remainder.",
        "def by_three(n): return n % 3 == 0",
    ),
    ("Double positive values and return zero for the rest.", "def positive_twice(n): return max(0, 2*n)"),
    (
        "Evaluate the polynomial x squared plus three times x, minus seven.",
        "def curve(x): return x*x + 3*x - 7",
    ),
    (
        "Return the sign of an integer as negative one, zero or positive one.",
        "def direction(n): return 1 if n > 0 else -1 if n < 0 else 0",
    ),
]
PEOPLE = [
    "Nico",
    "Wren",
    "Sonia",
    "Hector",
    "Bao",
    "Amira",
    "Ravi",
    "Evie",
    "Claude",
    "Ling",
    "Ash",
    "Darcy",
    "Hiro",
    "Giulia",
    "Lila",
    "Ren",
    "Marco",
    "Cora",
    "Jai",
    "Zoey",
    "Omar",
    "Finn",
    "Yumi",
    "Joel",
    "Sita",
]
ITEMS = [
    "lantern",
    "telescope",
    "toolbox",
    "kite",
    "quilt",
    "recorder",
    "atlas",
    "scanner",
    "radio",
    "compass",
    "notebook",
    "tripod",
    "tapestry",
    "saddle",
    "easel",
    "sundial",
    "kayak",
    "cabinet",
    "cello",
    "calendar",
    "cradle",
    "clock",
    "sketchbook",
    "sail",
    "projector",
]
PLACES = ["Old Mill", "Lake House", "Pine Hall", "Island Studio", "North Wharf"]


def build(i):
    person, thing = PEOPLE[i], ITEMS[i]
    place = PLACES[(i // 5 + i) % 5]
    desc, ref = CODE[i]
    sig = ref.split(":")[0]
    instruction = f"Implement this Python function with the exact signature {sig}. {desc} Use a single return expression, builtins and slicing as needed. Include the definition. No markdown, type annotations, imports, comments or explanations."
    params = [
        (
            "plan_transfer",
            {
                "asset": thing,
                "destination": {"site": place, "bay": i + 1},
                "contact": person,
                "weekend": False,
                "count": 10 + i,
            },
        ),
        (
            "schedule_demo",
            {
                "host": person,
                "subject": thing,
                "venue": place,
                "date": f"2027-09-{i + 1:02}",
                "sessions": [9, 14],
                "extras": None,
            },
        ),
        (
            "set_inventory",
            {
                "site": place,
                "item": thing,
                "levels": {"minimum": i + 2, "maximum": i + 26},
                "notify": [person, "Desk"],
                "active": True,
            },
        ),
        (
            "log_repair",
            {
                "item": thing,
                "technician": person,
                "site": place,
                "tags": ["onsite", "fragile"],
                "hours": 2 + i,
                "billable": False,
            },
        ),
        (
            "issue_pass",
            {
                "visitor": person,
                "site": place,
                "permissions": ["read", "borrow"],
                "asset": thing,
                "valid_days": 15 + i,
                "sponsor": None,
            },
        ),
    ][i % 5]
    name, args = params
    body = "\n".join(f"- {k} = {json.dumps(v)}" for k, v in reversed(list(args.items())))
    tool = f'You handle workshop operations. Prepare exactly one call to {name}. Preserve all field types and nested values. Reply with just a valid JSON object containing "name" for the function and "arguments" for its parameters. Omit code fences.\n{body}'
    source, changes = [
        (
            f"Dear {person},\n\nThe {thing} has arrived at {place}. Please collect it from the side entrance between 10 am and noon on Thursday. Bring the confirmation slip and check the label before leaving. If a colleague will collect it for you, send their name to the office in advance.\n\nThe desk closes at noon. Anything left behind will be returned to storage on Monday morning. We can arrange another pickup after that date.\n\nRegards,\nOperations",
            [("Thursday", "Friday"), ("side entrance", "main entrance")],
        ),
        (
            json.dumps(
                {
                    "site": place,
                    "lead": person,
                    "equipment": [{"item": thing, "quantity": i + 2, "available": True}],
                    "schedule": {
                        "days": ["Monday", "Wednesday", "Friday"],
                        "start": "08:30",
                        "end": "18:00",
                    },
                    "options": {"email": True, "archive": False, "limit": 100},
                },
                indent=2,
            ),
            [('"archive": false', '"archive": true'), ("08:30", "09:15")],
        ),
        (
            f'def available_{thing}(rows, site="{place}"):\n    """Return the inventory visible to {person}."""\n    result = []\n    for row in rows:\n        if row.site != site:\n            continue\n        if row.kind != "{thing}":\n            continue\n        if row.active and row.quantity > 0:\n            result.append((row.code, row.quantity))\n    return sorted(result)',
            [("row.active", "row.visible"), ("> 0", ">= 3")],
        ),
        (
            f"# Opening checklist for {place}\n\nCoordinator: {person}\n\n## Before unlocking\n\n- Check the {thing} against the overnight register.\n- Read the handover notes left beside the entrance.\n- Charge the radio and test the spare batteries.\n\n## Before the first visitor\n\n- Unlock the east gate and set out the welcome board.\n- Confirm that the volunteer roster is up to date.\n- File the signed register in the green drawer.",
            [("east gate", "west gate"), ("green drawer", "blue drawer")],
        ),
        (
            f"During yesterday's inspection at {place}, {person} found that the {thing} had been stored in the wrong section. The inventory lable was still attached, but the date had faded beyond recognition. We moved the item into secure storage and added a temporary note to the register.\n\nPlease check the reference number against the original reciept before making any further changes. The next inspection will take place during the last week of the month.",
            [("lable", "label"), ("reciept", "receipt")],
        ),
    ][i % 5]
    prompt = (
        "Make these two literal replacements. "
        + " ".join(f"Change {a!r} to {b!r}." for a, b in changes)
        + " Return the full revised text only, with all other characters and line breaks unchanged. No fences.\n\n"
        + source
    )
    for a, b in changes:
        assert source.count(a) == 1
        source = source.replace(a, b)
    writing, required = WRITING[i]
    return [
        (writing + " Use 70 words or fewer.", required),
        (instruction, ref),
        (tool, {"name": name, "arguments": args}),
        (prompt, source),
    ]


def fresh():
    result = [
        (f"{family}-fresh-{i:02d}", p, a)
        for i in range(25)
        for family, (p, a) in zip(FAMILIES, build(i), strict=True)
    ]
    assert len({p for _, p, _ in cases("dev") + cases("test") + result}) == 240
    return result


def grade_fresh(case, text, expected):
    if case.startswith("writing"):
        return all(s.casefold() in text.casefold() for s in expected) and len(text.split()) <= 70
    if case.startswith("code"):
        return code_examples(text, expected)
    if case.startswith("tool"):
        try:

            def unique(pairs):
                if len(dict(pairs)) != len(pairs):
                    raise ValueError
                return dict(pairs)

            return json.dumps(json.loads(text, object_pairs_hook=unique), sort_keys=True) == json.dumps(
                expected, sort_keys=True
            )
        except ValueError:
            return False
    return text == expected


if __name__ == "__main__":
    for k, _, a in fresh():
        assert grade_fresh(
            k, json.dumps(a) if k.startswith("tool") else " ".join(a) if k.startswith("writing") else a, a
        ), k
