"""Statistics for complete, independent prediction files. Use --help for input order."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from .analysis import aligned
from .data import load
from .evaluate import evaluate, predictions
from .logic import coverage


def adjust(results):
    high = 0
    for i, x in enumerate(sorted(results.values(), key=lambda t: t["p"])):
        high = max(high, min(1, (len(results) - i) * x["p"]))
        x["holm_p"] = high
    return results


def stats(d):
    # Independent streams for resampling and sign flips, as in Table 3.
    b, p = [np.random.default_rng(s) for s in np.random.SeedSequence(2027).spawn(2)]
    d = np.asarray(d)
    n = len(d)
    means = d[b.integers(0, n, (10000, n))].mean(axis=1) * 100
    hits = sum(
        int(
            np.count_nonzero(abs((2 * p.integers(0, 2, (1024, n)) - 1) @ d) >= abs(d.sum()) - 1e-10)
        )
        for _ in range(64)
    )
    return dict(
        n=n,
        difference_pp=float(d.mean() * 100),
        ci95_pp=np.quantile(means, [0.025, 0.975]).tolist(),
        p=(1 + hits) / 65537,
    )


def within_limit(rows, values):
    by_arm = defaultdict(list)
    for key, x in rows.items():
        by_arm[x["arm"]].append(values[key].get("finish_reason") == "length")
    return all(10 * sum(a) <= len(a) for a in by_arm.values())


def family(entries):
    """One planned family. Each term is [weight,suite,protocol,metric,files].
    Metrics use arm.metric or pair_name.metric. Average draws within claim first.
    A null contrast retains its planned slot with p=1.
    Example JSON for one contrast:
    {"effect":[[1,"short","guided","tight_vs_equal.exact",["guided.jsonl"]],
              [-1,"short","definition","tight_vs_equal.exact",["definition.jsonl"]]]}
    Include all planned contrasts of one Holm family in the same object.
    """
    results = {}
    for name, terms in entries.items():
        if terms is None:
            results[name] = dict(eligible=False, p=1)
            continue
        effects = None
        ok = True
        for weight, suite, protocol, metric, files in terms:
            if not isinstance(files, list) or not files:
                raise ValueError("Provide a list of files per term")
            if suite == "equality":
                raise ValueError("Use the equality command for the four-pair schedules")
            if len(set(files)) != len(files):
                raise ValueError("Repeated file in one term")
            level, field = metric.split(".")
            rows = load(suite, protocol)
            for path in files:
                answers = predictions(path, rows)
                if "_vs_" in level:
                    _, pairs = evaluate(rows, answers, stratify=False)
                    units = pairs[tuple(level.split("_vs_"))]
                    values = {p: u[field] for p, u in units.items()}
                    relevant = level.split("_vs_")
                    if field in ("verified", "gap_checked", "verified_all_equal"):
                        relevant.append("gap")
                else:
                    from .evaluate import score_item

                    values = {
                        x["group"]: score_item(x, answers[k])[field]
                        for k, x in rows.items()
                        if x["arm"] == level
                    }
                    relevant = [level]
                ok &= within_limit({k: x for k, x in rows.items() if x["arm"] in relevant}, answers)
                if not values or not all(isinstance(v, bool) for v in values.values()):
                    raise ValueError(metric)
                if effects is None:
                    effects = dict.fromkeys(sorted(values), 0)
                if effects.keys() != values.keys():
                    raise ValueError("Unmatched claims")
                for k, v in values.items():
                    effects[k] += weight * v / len(files)
        if not effects:
            raise ValueError("Empty contrast")
        results[name] = (
            dict(eligible=True, **stats(list(effects.values())))
            if ok
            else dict(eligible=False, p=1)
        )
    return adjust(results)


def table3(files):
    plan = {
        m: [
            [1, "three", "definition", "equal.exact", [p]],
            [-1, "three", "definition", "one.exact", [p]],
        ]
        for m, p in zip(["gemma", "q35", "q27"], files)
    }
    return family(plan)


def budgets(suite, files):
    """Pool model errors by schedule. Every bootstrap includes all models on each draw."""
    if len(set(files)) != len(files):
        raise ValueError("Repeated prediction file")
    groups = defaultdict(list)
    for path in files:
        units = aligned(suite, "definition", path)
        for arm in ("tight", "equal"):
            stops = [stop for (p, a), (x, s, stop) in units.items() if a == arm]
            if sum(stops) * 10 > len(stops):
                raise ValueError("Over the 10% threshold")
        for (p, _), (x, s, _) in units.items():
            if s["domain"]:
                groups[p].append((x["required_signature"], s))
    output = {}
    for b in range(1, 5):
        names = ("uniform", "positive_first", "complementary")
        counts = []
        for key in sorted(groups):
            m = np.zeros((2, 3))
            n = 0
            for d, s in groups[key]:
                if s["exact"]:
                    continue
                n += 1
                prob = coverage(d, s["rule"], b)
                m[int(s["insufficient"])] += np.array([1 - prob[k] for k in names])
            counts.append([n, *m.ravel()])
        if not counts or not sum(r[0] for r in counts):
            return {"eligible_errors": 0}
        arr = np.asarray(counts)
        n = arr[:, 0].sum()
        indices = np.random.default_rng(2027).integers(0, len(arr), (10000, len(arr)))
        boot = arr[indices].sum(axis=1)
        boot = boot[boot[:, 0] > 0]
        exact = sum(map(len, groups.values())) - n
        out = output[b] = {}
        rates = []
        for i, name in enumerate(names):
            over, ins = arr[:, i + 1].sum(), arr[:, i + 4].sum()
            missed = over + ins
            rates.append(100 * (1 - (boot[:, i + 1] + boot[:, i + 4]) / boot[:, 0]))
            out[name] = dict(
                errors=int(n),
                miss_over=over,
                miss_insufficient=ins,
                detection=100 * (1 - missed / n),
                ci95=np.quantile(rates[-1], [0.025, 0.975]).tolist(),
                wrong_among_passes=100 * missed / (exact + missed) if exact + missed else None,
            )
        out["gain_ci95_pp"] = np.quantile(rates[2] - rates[1], [0.025, 0.975]).tolist()
    return output


def agreement(suite, protocol, files):
    from itertools import combinations, permutations
    from statistics import mean

    if len(files) < 2 or len(set(files)) != len(files):
        raise ValueError("Supply distinct runs")
    draws = [aligned(suite, protocol, f) for f in files]
    out = defaultdict(list)
    for parent in sorted({p for p, _ in draws[0]}):
        d = draws[0][parent, "tight"][0]["required_signature"]
        slots = [t for t, r in d.items() if r != "EQ"]
        vals = [[run[parent, a][1]["rule"] for a in ("tight", "equal")] for run in draws]
        if any(r is None for pair in vals for r in pair):
            raise ValueError("Agreement requires complete readable rules")
        rep = [a[i] != b[i] for a, b in combinations(vals, 2) for i in (0, 1)]
        edits = [a != b for a, b in vals]
        across = [a[0] != b[1] for a, b in permutations(vals, 2)]
        out["gap"].append(mean(edits) - mean(rep))
        out["across"].append(mean(across) - mean(rep))
        out["added_eq"].append(
            mean((b.get(t) == "EQ") - (a.get(t) == "EQ") for a, b in vals for t in slots)
        )
        out["edit"].extend(edits)
        out["repeat"].extend(rep)
    return {
        k: dict(count=sum(v), n=len(v)) if k in ("edit", "repeat") else stats(v)
        for k, v in out.items()
    }


def localization(files):
    if len(files) != 3:
        raise ValueError("Supply three files in the order Gemma, Qwen 35B, Qwen 27B")
    scores = {}
    for m, path in zip(("gemma", "q35", "q27"), files):
        data = aligned("strength", "definition", path)
        ds = []
        for p in sorted({p for p, _ in data}):
            x, a, _ = data[p, "one"]
            y, b, _ = data[p, "move"]
            u, v = [
                next(
                    t
                    for t, r in x["required_signature"].items()
                    if r != "EQ" and z["stated_relations"][t] == "EQ"
                )
                for z in (x, y)
            ]
            if all(z["rule"] and {u, v} <= z["rule"].keys() for z in (a, b)):
                h, j = a["rule"], b["rule"]
                ds.append(((h[u] == "EQ") + (j[v] == "EQ") - (h[v] == "EQ") - (j[u] == "EQ")) / 2)
        scores[m] = stats(ds)
    return adjust(scores)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    c = p.add_subparsers(dest="cmd", required=True)
    sub = c.add_parser(
        "table3", help="Three-report files for Gemma, Qwen 35B and Qwen 27B, in that order"
    )
    sub.add_argument("files", nargs=3)
    sub = c.add_parser(
        "budgets",
        help="Figure 4 and Tables 23–24. Give six short files or one graph file under Definition",
    )
    sub.add_argument("suite", choices=["short", "graph"])
    sub.add_argument("files", nargs="+")
    sub = c.add_parser("family", help="Run a planned Holm family", description=family.__doc__)
    sub.add_argument("plan", type=Path)
    sub = c.add_parser("agreement", help="Table 27, provide separate runs of the same protocol")
    sub.add_argument("suite", choices=["short", "bulletin"])
    sub.add_argument("protocol", choices=["definition", "guided"])
    sub.add_argument("files", nargs="+")
    sub = c.add_parser("location", help="Table 13, strength files for Gemma, Qwen 35B, Qwen 27B")
    sub.add_argument("files", nargs=3)
    args = p.parse_args()
    if args.cmd == "table3":
        result = table3(args.files)
    elif args.cmd == "agreement":
        result = agreement(args.suite, args.protocol, args.files)
    elif args.cmd == "location":
        result = localization(args.files)
    elif args.cmd == "budgets":
        result = budgets(args.suite, args.files)
    else:
        result = family(json.loads(args.plan.read_text(encoding="utf-8")))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
