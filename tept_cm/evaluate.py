"""Score individual answers, then join reports by the underlying claim."""

import json
import re
from collections import defaultdict
from statistics import mean

from .data import interval_covers
from .logic import classify, coverage, covers
from .reader import edges, interval, parse, relations, times, unique_dict


def rate(n, total):
    return {"n": n, "total": total, "percent": round(100 * n / total, 2) if total else None}


def predictions(path, rows):
    answers = {}
    with open(path, encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            a = json.loads(line, object_pairs_hook=unique_dict)
            if not isinstance(a, dict) or "response" not in a:
                raise ValueError(f"Expected id and response on line {line_number}")
            if a.get("finish_reason", "stop") not in ("stop", "eos", "length"):
                raise ValueError(f"Unexpected finish reason on line {line_number}")
            key = a.get("id")
            if not isinstance(key, str) or key in answers or key not in rows:
                raise ValueError(f"Duplicate or unknown id on line {line_number}")
            answers[key] = a
    if len(answers) != len(rows):
        raise ValueError(f"Expected {len(rows)} answers, received {len(answers)}")
    return answers


def score_item(x, a):
    stop = a.get("finish_reason", "stop")
    text = a["response"] if stop in ("stop", "eos") else None
    kind = x["kind"]
    if kind == "verdict":
        m = (
            re.search(r"(?im)^\s*FINAL:\s*(YES|NO)\s*\Z", text or "")
            if isinstance(text, str)
            else None
        )
        return {"verdict": bool(m and m[1].upper() == x["verdict"])}
    obj = parse(text)
    if kind == "edges":
        predicted = edges(obj.get("edges"), x["grid"])
        return dict(
            graph=predicted is not None and set(predicted) == set(map(tuple, x["edges"])),
            edges=predicted,
        )
    if kind == "read":
        record = relations(obj.get("stated_relations"))
        if record is not None and not record.keys() <= set(x["grid"]):
            record = None
        return dict(record=record == x["stated_relations"], observations=record)
    if kind == "extract":
        return {
            "exact": times(obj.get("required_times")) == sorted(x["required_times"]),
            "record": times(obj.get("equality_times")) == sorted(x["equality_times"]),
        }
    correct = obj.get("verdict") == x["verdict"]
    if kind == "policy":
        rule = interval(obj.get("rule"))
        record = interval(obj.get("reported"))
        exact, read = rule == x["rule"], record == x["reported"]
        checked = (
            correct
            and read
            and rule is not None
            and interval_covers(record, rule) == (x["verdict"] == "YES")
        )
        return dict(exact=exact, record=read, verdict=correct, checked=checked, rule=rule)
    gold = x["required_signature"]
    rule = relations(obj.get("required_signature"))
    if rule is not None and not rule.keys() <= set(x["grid"]):
        rule = None
    cls = classify(rule, gold)
    result = {name: cls == name for name in ("exact", "overstrong", "insufficient", "invalid")}
    result["all_equal"] = rule == dict.fromkeys(gold, "EQ")
    if kind == "rule":
        return result
    record = relations(obj.get("stated_relations"))
    read = record == x["stated_relations"]
    domain = rule is not None and rule.keys() == gold.keys()
    checked = correct and read and domain and covers(record, rule) == (x["verdict"] == "YES")
    return dict(
        result,
        verdict=correct,
        record=read,
        checked=checked,
        domain=domain,
        joint=correct and read and rule == gold,
        rule=rule,
    )


def paired(group, weak, strong):
    x, a = group[weak]
    _, b = group[strong]
    result = {
        k: a[k] and b[k]
        for k in ("exact", "verdict", "record", "joint", "checked", "graph")
        if k in a
    }
    if "exact" in a:
        result.update(lost=a["exact"] and not b["exact"], gained=b["exact"] and not a["exact"])
    if "checked" not in result:
        return result
    if x["kind"] == "policy":
        result["cross_reject"] = result["checked"] and not interval_covers(x["reported"], b["rule"])
        return result
    cross = result["checked"] and not covers(x["stated_relations"], b["rule"])
    strict = cross and a["exact"] and b["overstrong"]
    result.update(cross_reject=cross, strict_rejection=strict)
    result.update(
        shift=a["exact"] and b["overstrong"],
        lost_insufficient=a["exact"] and b["insufficient"],
        lost_invalid=a["exact"] and b["invalid"],
    )
    first = result["checked"] and a["exact"]
    result.update(
        first_checked=first,
        checked_shift=first and b["overstrong"],
        first_wrong_conflict=cross and not a["exact"],
        mixed_conflict=cross and a["exact"] and not b["overstrong"],
    )
    gold = x["required_signature"]
    if weak in ("A", "C"):
        result["selective"] = strict and sum(b["rule"][t] != v for t, v in gold.items()) == 1
    if "gap" in group:
        gap = group["gap"][1]
        result["gap_checked"] = strict and gap["checked"]
        result["verified"] = result["gap_checked"] and gap["exact"]
        result["verified_all_equal"] = result["verified"] and set(b["rule"].values()) == {"EQ"}
        eq = dict.fromkeys(gold, "EQ")
        result["copy_equal"] = b["rule"] == eq
        result["always_equal"] = all(o["rule"] == eq for _, o in group.values())
        result["copy_window"] = all(
            o["rule"] == {t: v for t, v in r["stated_relations"].items() if t in gold}
            for r, o in group.values()
        )
        result["equal_else_gold"] = b["rule"] == eq and a["exact"] and gap["exact"]
    return result


def summarize(items):
    return {
        k: rate(sum(x[k] for x in items), len(items))
        for k, value in items[0].items()
        if isinstance(value, bool)
    }


def evaluate(rows, answers, budget=4, stratify=True):
    groups, arms = defaultdict(dict), defaultdict(list)
    tests, excluded = [], []
    for key, x in rows.items():
        a = answers[key]
        s = score_item(x, a)
        groups[x["group"]][x["arm"]] = (x, s)
        arms[x["arm"]].append(dict(s, length=a.get("finish_reason") == "length"))
        if s.get("domain"):
            metrics = coverage(x["required_signature"], s["rule"], budget)
            excluded.append(metrics["excluded_fraction"])
            if not s["exact"] and "uniform" in metrics:
                from .logic import BITS

                d, h = x["required_signature"], s["rule"]
                extra = sum(bool(BITS[h[t]] & ~BITS[v]) for t, v in d.items())
                missing = sum(bool(BITS[v] & ~BITS[h[t]]) for t, v in d.items())
                k = sum(v != "EQ" for v in d.values())
                metrics["type"] = (
                    ("mixed" if extra else "omission")
                    if missing
                    else ("all" if extra == k else "one" if extra == 1 else "several")
                )
                metrics["extra"] = extra
                metrics["source_reject"] = not covers(x["stated_relations"], h)
                tests.append(metrics)
    report = {
        "items": len(rows),
        "groups": len(groups),
        "by_report": {arm: summarize(seq) for arm, seq in sorted(arms.items())},
    }
    report["within_length_limit"] = all(
        10 * sum(x["length"] for x in seq) <= len(seq) for seq in arms.values()
    )
    if next(iter(rows.values())).get("suite") in {"bulletin-10", "list-10", "english-20"}:
        # Appendix G reports post hoc sensitivity only. This never changes primary eligibility.
        report["exploratory_cutoffs"] = {
            str(h): all(
                100 * sum(x["length"] for x in seq) <= h * len(seq) for seq in arms.values()
            )
            for h in (50, 70)
        }
    if excluded:
        report["usable_rules"] = len(excluded)
        report["mean_excluded_percent"] = round(100 * mean(excluded), 2)
    if tests:
        report["detection"] = dict(
            budget=budget,
            eligible_wrong_rules=len(tests),
            **{
                k: round(100 * mean(t[k] for t in tests), 2)
                for k in ("uniform", "positive_first", "complementary")
            },
        )
        from collections import Counter

        report["error_profile"] = dict(Counter(t["type"] for t in tests))
        report["wrong_excluded_percent"] = round(
            100 * mean(t["excluded_fraction"] for t in tests), 4
        )
        report["wrong_rejecting_source"] = sum(t["source_reject"] for t in tests)
        report["one_extra_direction"] = sum(t["extra"] == 1 for t in tests)
        report["gain_pp"] = round(
            100 * mean(t["complementary"] - t["positive_first"] for t in tests), 4
        )
    if "move" in arms and "one" in arms:
        report["location"] = location(groups)
    pairs = {}
    for a, b in [
        ("tight", "equal"),
        ("one", "equal"),
        ("A", "B"),
        ("C", "B"),
        ("weak", "strong"),
        ("yes", "no"),
    ]:
        if a not in arms or b not in arms:
            continue
        units = {p: paired(g, a, b) for p, g in groups.items()}
        pairs[a, b] = units
        values = list(units.values())
        summary = summarize(values)
        summary["both_finished"] = rate(
            sum(
                all(answers[k].get("finish_reason", "stop") in ("stop", "eos") for k in keys)
                for keys in pair_keys(rows, a, b).values()
            ),
            len(values),
        )
        if "strict_rejection" in summary:
            summary["strict_given_checked"] = rate(
                summary["strict_rejection"]["n"], summary["checked"]["n"]
            )
        if "cross_reject" in summary:
            summary["cross_given_checked"] = rate(
                summary["cross_reject"]["n"], summary["checked"]["n"]
            )
        report[f"{a}_vs_{b}"] = summary
    if stratify:
        strata = {x.get("stratum") for x in rows.values()} - {None}
        if strata:
            report["strata"] = {
                s: evaluate(
                    {k: x for k, x in rows.items() if x.get("stratum") == s}, answers, budget, False
                )[0]
                for s in sorted(strata)
            }
    return report, pairs


def pair_keys(rows, a, b):
    keys = defaultdict(list)
    for k, r in rows.items():
        if r["arm"] in (a, b):
            keys[r["group"]].append(k)
    return keys


def location(groups):
    edited = other = follows = same = n = 0
    for g in groups.values():
        (x, a), (y, b) = g["one"], g["move"]
        gold = x["required_signature"]
        u, v = [
            next(t for t in gold if gold[t] != "EQ" and r["stated_relations"][t] == "EQ")
            for r in (x, y)
        ]
        if u == v:
            raise ValueError("Unchanged position")
        if not all(o["rule"] and {u, v} <= o["rule"].keys() for o in (a, b)):
            continue
        n += 1
        first, second = a["rule"], b["rule"]
        ed = (first[u] == "EQ") + (second[v] == "EQ")
        oth = (first[v] == "EQ") + (second[u] == "EQ")
        edited += ed
        other += oth
        follows += ed == 2 and oth == 0
        same += first == second
    return dict(
        eligible=n,
        planned=len(groups),
        edited=rate(edited, 2 * n),
        other=rate(other, 2 * n),
        follows=follows,
        same=same,
    )
