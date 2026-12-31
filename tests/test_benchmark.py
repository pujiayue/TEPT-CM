import itertools
import json
import tempfile
import unittest
from graphlib import CycleError
from pathlib import Path
from unittest.mock import patch

from tept_cm.__main__ import main
from tept_cm.compare import compare
from tept_cm.data import SUITES, load
from tept_cm.evaluate import evaluate, predictions, score_item
from tept_cm.logic import classify, complement_pair, coverage, covers, solve, witnesses
from tept_cm.reader import interval, parse, relations


def reference(x):
    if x["kind"] == "edges":
        return {"edges": [[u, "<", v] for u, v in x["edges"]]}
    if x["kind"] == "read":
        return {"stated_relations": x["stated_relations"]}
    if x["kind"] == "verdict":
        return "FINAL: " + x["verdict"]
    keys = {
        "signed": ["verdict", "required_signature", "stated_relations"],
        "extract": ["required_times", "equality_times"],
        "rule": ["required_signature"],
        "policy": ["verdict", "rule", "reported"],
    }
    return {k: x[k] for k in keys[x["kind"]]}


class TestLogic(unittest.TestCase):
    def test_join(self):
        self.assertEqual(
            solve([("a", "b"), ("b", "c"), ("d", "c")]),
            {"a": "LE", "b": "EQ", "c": "GE", "d": "LE"},
        )
        with self.assertRaises(CycleError):
            solve([("a", "b"), ("b", "a")])

    def test_weakening(self):
        d = {"a": "LE", "b": "EQ", "c": "GE"}
        self.assertEqual(classify(d, d), "exact")
        self.assertEqual(classify(dict(d, a="EQ"), d), "overstrong")
        self.assertEqual(classify(dict(d, a="EQ", b="LE"), d), "insufficient")
        self.assertEqual(classify({}, d), "insufficient")
        self.assertEqual(classify(None, d), "invalid")
        for j in complement_pair(d):
            self.assertTrue(covers(j, d))
        self.assertTrue(all(not covers(j, d) for j in witnesses(d)))

    def test_closed_form(self):
        d = {"a": "LE", "b": "EQ", "c": "GE", "d": "LE"}
        pos = [
            dict(d, **{t: "EQ" for t in s})
            for n in (1, 2)
            for s in itertools.combinations("acd", n)
        ]
        neg = list(witnesses(d))
        for labels in itertools.product(["LE", "GE", "EQ"], repeat=4):
            rule = dict(zip(d, labels))
            m = coverage(d, rule, 4)
            pool = pos + neg
            hits = sum(
                any(covers(j, d) != covers(j, rule) for j in subset)
                for subset in itertools.combinations(pool, 4)
            )
            self.assertAlmostEqual(hits / 70, m["uniform"])
            self.assertEqual(m["complementary"], float(rule != d))

    def test_parser(self):
        self.assertIsNone(relations({"1:00": "LE", "01:00": "GE"}))
        self.assertIsNone(relations({"01:60": "LE"}))
        self.assertIsNone(interval([8, 4]))
        self.assertEqual(interval([0, 4]), [None, 4])
        self.assertEqual(parse('<think>{"a":1}</think> {"a":2}'), {"a": 2})
        self.assertEqual(parse('{"a":1,"a":2}'), {})


class TestBenchmark(unittest.TestCase):
    def test_suites(self):
        for name, protocols in SUITES.items():
            for protocol in protocols:
                with self.subTest(suite=name, protocol=protocol):
                    rows = load(name, protocol)
                    answers = {k: {"response": reference(x)} for k, x in rows.items()}
                    report, pairs = evaluate(rows, answers)
                    for item in report["by_report"].values():
                        for key in ["exact", "record", "verdict", "checked"]:
                            if key in item:
                                self.assertEqual(item[key]["percent"], 100)
                    for units in pairs.values():
                        self.assertTrue(all(not r.get("cross_reject") for r in units.values()))

    def test_matched_inputs(self):
        def identity(suite):
            return {
                (x["group"], x["arm"]): (x["required_signature"], x["stated_relations"])
                for x in load(suite).values()
            }

        self.assertEqual(identity("english"), identity("matched"))
        self.assertEqual(len(identity("matched")), 192)
        self.assertEqual(len(identity("graph")), 576)

    def test_strict_requires_execution(self):
        rows = load("three")
        answers = {k: {"response": reference(x)} for k, x in rows.items()}
        for key, x in rows.items():
            if x["arm"] == "equal":
                answers[key]["response"]["required_signature"] = {
                    t: "EQ" for t in x["required_signature"]
                }
        pairs = evaluate(rows, answers)[0]["one_vs_equal"]
        self.assertEqual(pairs["verified"]["n"], 96)
        for key, x in rows.items():
            if x["arm"] == "equal":
                answers[key]["response"]["stated_relations"] = {}
        pairs = evaluate(rows, answers)[0]["one_vs_equal"]
        self.assertEqual(pairs["strict_rejection"]["n"], 0)
        self.assertIsNone(pairs["strict_given_checked"]["percent"])

    def test_incomplete_and_off_grid(self):
        rows = load("short")
        x = next(iter(rows.values()))
        answer = reference(x)
        self.assertTrue(score_item(x, {"response": answer, "finish_reason": "length"})["invalid"])
        outside = next(f"{h:02}:00" for h in range(24) if f"{h:02}:00" not in x["grid"])
        answer["required_signature"] = dict(answer["required_signature"], **{outside: "LE"})
        self.assertTrue(score_item(x, {"response": answer})["invalid"])
        answers = {k: {"response": reference(v)} for k, v in rows.items()}
        keys = [k for k in rows if rows[k]["arm"] == "tight"]
        for key in keys[:9]:
            answers[key]["finish_reason"] = "length"
        self.assertTrue(evaluate(rows, answers)[0]["within_length_limit"])
        answers[keys[9]]["finish_reason"] = "length"
        self.assertFalse(evaluate(rows, answers)[0]["within_length_limit"])

    def test_export_and_id_alignment(self):
        rows = load("short")
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "requests.jsonl"
            with patch("sys.argv", ["tept_cm", "export", "short", "--out", str(file)]):
                main()
            records = [json.loads(s) for s in file.read_text().splitlines()]
            self.assertTrue(all(set(r) == {"id", "prompt"} for r in records))
            self.assertEqual({r["id"] for r in records}, rows.keys())
            entry = json.dumps({"id": records[0]["id"], "response": None}) + "\n"
            for content in (entry, entry * 2, '{"id":"unknown","response":null}\n'):
                file.write_text(content)
                with self.assertRaises(ValueError):
                    predictions(file, rows)

    def test_matched_comparison(self):
        r = load("short")
        a = {k: {"response": reference(v)} for k, v in r.items()}
        left = evaluate(r, a)[1]
        k = next(iter(a))
        a[k]["response"]["verdict"] = "NO"
        right = evaluate(r, a)[1]
        stats = compare([left], [right])["tight_vs_equal"]
        self.assertEqual(stats["exact_given_four_correct_verdicts"]["left"]["total"], 95)
        self.assertEqual(stats["exact"]["holm_p"], 1)


class TestRelease(unittest.TestCase):
    def test_team_pairing(self):
        for suite, n in [
            ("list-48", 48),
            ("bulletin", 48),
            ("bulletin-10", 10),
            ("english-20", 20),
            ("repeat", 20),
            ("location", 60),
        ]:
            self.assertEqual(len({x["group"] for x in load(suite).values()}), n)

        def targets(s):
            return {
                (x["group"], x["arm"]): (x["grid"], x["required_signature"], x["stated_relations"])
                for x in load(s).values()
            }

        self.assertEqual(targets("list-48"), targets("bulletin"))

    def test_pool_coverage(self):
        from tept_cm.analysis import pools

        counts = pools()
        self.assertEqual(counts["yes"] + counts["no"], 388)
        self.assertEqual(counts["bipolar"], 73)
        self.assertEqual(counts["first_equal"], counts["yes"])

    def test_one_test_budget(self):
        d = dict(a="LE", b="EQ", c="GE")
        self.assertEqual(coverage(d, dict(d, a="EQ"), 1)["complementary"], 0)
        self.assertEqual(coverage(d, dict(d, c="EQ"), 1)["complementary"], 1)

    def test_solver_never_repairs_a_missing_graph(self):
        from tept_cm.analysis import solver

        with tempfile.TemporaryDirectory() as d:
            files = []
            for p in ("extract", "read"):
                f = Path(d) / p
                files.append(f)
                with f.open("w") as stream:
                    for i, (k, x) in enumerate(load("solver-english", p).items()):
                        response = {} if p == "extract" and i == 0 else reference(x)
                        print(json.dumps(dict(id=k, response=response)), file=stream)
            counts = solver("solver-english", *files)["matched_96"]
            self.assertEqual(counts["exact"]["n"], 95)
            self.assertEqual(counts["joint"]["n"], 95)
            self.assertEqual(counts["record"]["n"], 96)
