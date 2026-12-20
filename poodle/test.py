"""Offline benchmark checks, no server needed."""

import json
import unittest

from bench import config
from cases import cases, grade
from compare import summarize
from fresh import fresh, grade_fresh
from quality import code_examples
from v2_bench import schedule
from v2_report import gates


class Checks(unittest.TestCase):
    def test_corpus(self):
        dev, test = cases("dev"), cases("test")
        self.assertEqual((len(dev), len(test)), (40, 100))
        self.assertEqual(len({r[1] for r in dev + test}), 140)
        for case, _, answer in dev + test:
            if case.startswith("code"):
                self.assertTrue(code_examples(answer, answer), case)
            elif case.startswith("tool"):
                self.assertTrue(grade(case, json.dumps(answer), answer))
            else:
                self.assertTrue(grade(case, answer, answer))

    def test_new_set(self):
        rows = fresh()
        self.assertEqual(len(rows), 100)
        for key, _, answer in rows:
            text = (
                json.dumps(answer)
                if key.startswith("tool")
                else " ".join(answer)
                if key.startswith("writing")
                else answer
            )
            self.assertTrue(grade_fresh(key, text, answer), key)
        self.assertFalse(grade_fresh("tool-fresh", '{"a":true}', {"a": 1}))
        self.assertFalse(grade_fresh("tool-fresh", '{"a":1,"a":2}', {"a": 2}))
        self.assertFalse(grade_fresh("code-fresh", "import os", "def f(n): return n"))

    def test_schedule(self):
        lock = {"seed": 32, "block": 20, "reps": 3}
        batches = list(schedule(lock))
        self.assertEqual(batches, list(schedule(lock)))
        self.assertEqual(len(batches), 90)
        unique = {(s, r, a, k) for s, r, _, a, b in batches for k, _, _ in b}
        self.assertEqual(len(unique), 1800)
        for i in range(0, len(batches), 3):
            self.assertEqual({batches[i + j][3] for j in range(3)}, {"stock", "v1", "v2"})
            self.assertEqual(batches[i][-1], batches[i + 1][-1])
            self.assertEqual(batches[i][-1], batches[i + 2][-1])

    def test_speed_does_not_override_parity(self):
        arm = {"wall_ms": 100, "passed": 10, "code_examples": 2, "unstable": []}
        new = dict(
            arm,
            wall_ms=50,
            mismatches=[["a", 0, 4]],
            vs_stock={"predicted_per_second": [2.5], "wall_ms": [0.5]},
        )
        result = gates({"all": {"stock": arm, "v2": new}})
        self.assertTrue(result["goal"])
        self.assertFalse(result["identical"])

    def test_equivalence(self):
        answer = "def twice(n): return 2*n"
        self.assertTrue(code_examples("def twice(n): return n+n", answer))
        self.assertFalse(code_examples("def twice(n): return 2+n", answer))
        self.assertFalse(code_examples("def twice(n): return f(n)", answer))
        self.assertFalse(code_examples("def twice(n): return n.__class__", answer))
        self.assertFalse(code_examples("def twice(n): return 0**9999999", answer))
        self.assertFalse(code_examples('def twice(n): return 2*n\nprint("side effect")', answer))

    def test_modes(self):
        self.assertEqual(config("base"), ([], {}))
        self.assertEqual(config("df7")[1], {})
        flags, env = config("ng7df7+n6+k=32768+greedy+adapt+split=4")
        self.assertEqual(flags[flags.index("--spec-ngram-simple-size-n") + 1], "6")
        self.assertIn("ngram-simple,draft-dflash", flags)
        self.assertEqual(env["POODLE_K"], "32768")
        for mode in ("", "df0", "mtp3df7", "base+invalid"):
            with self.assertRaises(ValueError):
                config(mode)

    def test_statistics(self):
        rows = []
        for name in ["tool-00", "tool-01"]:
            for rep in range(3):
                for label in ["ref", "fork"]:
                    rate = 10 if label == "ref" else (20 if name == "tool-00" else 5)
                    if rep == 1:
                        rate *= 1.2
                    rows.append(
                        {
                            "config": label,
                            "case": name,
                            "split": "dev",
                            "rep": rep,
                            "prompt_n": 8,
                            "content": "{}",
                            "predicted_per_second": rate,
                            "wall_ms": 1 / rate,
                            "prompt_ms": 1,
                            "rss_kib": 1,
                            "passed": True,
                            "stop": "eos",
                        }
                    )
        self.assertAlmostEqual(summarize(rows, "ref", "fork")["all"]["speed"][0], 1)
        with self.assertRaises(AssertionError):
            summarize(rows[:-1], "ref", "fork")
        with self.assertRaises(AssertionError):
            summarize(rows, "ref", "fork", True)


if __name__ == "__main__":
    unittest.main()
