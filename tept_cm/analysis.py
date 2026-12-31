"""Combined analyses that require several independent calls."""

from collections import defaultdict
from graphlib import CycleError
from statistics import mean

from .data import load
from .evaluate import evaluate, predictions, rate, score_item, summarize
from .logic import covers, solve


def aligned(suite, protocol, path):
    rows = load(suite, protocol)
    outputs = predictions(path, rows)
    by_item = {}
    for key, x in rows.items():
        a = outputs[key]
        by_item[x["group"], x["arm"]] = (x, score_item(x, a), a.get("finish_reason") == "length")
    return by_item


def solver(suite, graphs, records):
    """Combine two independently predicted fields. Never repair with the reference."""
    left = aligned(suite, "extract", graphs)
    right = aligned(suite, "read", records)
    if left.keys() != right.keys():
        raise ValueError("Different target sets")
    pairs = defaultdict(list)
    stops = defaultdict(list)
    for key, (x, g, gs) in left.items():
        y, r, rs = right[key]
        if any(x[k] != y[k] for k in ("grid", "edges", "stated_relations", "verdict")):
            raise ValueError("Inconsistent graph and reading targets")
        try:
            rule = solve(g["edges"]) if g["edges"] else None
        except CycleError:
            rule = None
        record = r["observations"]
        verdict = None
        if rule is not None and record is not None:
            verdict = "YES" if covers(record, rule) else "NO"
        v = verdict == x["verdict"]
        exact = rule == x["required_signature"]
        pairs[key[0]].append(
            dict(
                graph=g["graph"],
                record=r["record"],
                verdict=v,
                exact=exact,
                joint=v and exact and r["record"],
            )
        )
        stops["edges_" + key[1]].append(gs)
        stops["read_" + key[1]].append(rs)
    if any(len(x) != 2 for x in pairs.values()):
        raise ValueError("Incomplete solver pair")
    matched = {x["parent"] for x in load("matched").values()}
    units = {p: {k: a[k] and b[k] for k in a} for p, (a, b) in pairs.items()}
    if not matched <= units.keys():
        raise ValueError("Missing matched graphs")
    return dict(
        pairs=summarize(list(units.values())),
        matched_96=summarize([units[p] for p in matched]),
        within_length_limit=all(mean(s) <= 0.10 for s in stops.values()),
        length={k: rate(sum(s), len(s)) for k, s in stops.items()},
    )


def equality(guided, extracted):
    v = aligned("equality", "guided", guided)
    e = aligned("equality", "extract", extracted)
    if v.keys() != e.keys():
        raise ValueError("Unmatched pairs")
    ok = wrong = 0
    parents = set()
    for p in {i for i, _ in v}:
        ids = [(p, a) for a in ("yes", "no")]
        parents.add(v[ids[0]][0]["parent"])
        if all(v[k][1]["verdict"] and e[k][1]["record"] for k in ids):
            ok += 1
            wrong += not all(e[k][1]["exact"] for k in ids)
    return dict(
        schedules=len(parents),
        pairs=len(v) // 2,
        wrong_required_given_correct=rate(wrong, ok),
        within_length_limit=all(sum(x[2] for x in r.values()) * 10 <= len(r) for r in (v, e)),
    )


def recurrence(original, repeats):
    rows = load("repeat")
    full = load("three")
    initial = predictions(original, full)

    def cases(ans):
        summary, units = evaluate(rows, ans)
        if not summary["within_length_limit"]:
            raise ValueError("Response length threshold exceeded")
        return units["one", "equal"]

    ref = cases({k: initial[k] for k in rows})
    trials = [cases(predictions(path, rows)) for path in repeats]
    out = {}
    for metric in ["strict_rejection", "verified"]:
        before = {k for k, x in ref.items() if x[metric]}
        hits = [{k for k, x in u.items() if x[metric]} for u in trials]
        freq = {k: sum(k in h for h in hits) for k in ref}
        out[metric] = dict(
            original=len(before),
            counts=[len(h) for h in hits],
            original_recovered=sum(freq[k] > 0 for k in before),
            at_least_three=sum(n >= 3 for n in freq.values()),
            all_five=sum(n == 5 for n in freq.values()),
            intersection=len(before & hits[-1]),
            union=len(before | hits[-1]),
        )
    return out


def pools():
    """Appendix E. The sparse pool has its own source records."""
    from .data import read
    from .logic import witnesses
    from collections import Counter
    from itertools import combinations

    totals = Counter()
    for x in read("short"):
        d = x["required_signature"]
        coords = sorted(d)
        optional = [k for k in coords if d[k] != "EQ"]

        def key(record):
            return tuple(record.get(t) for t in coords)

        sources = x["pool_sources"]
        exclude = {key(r) for r in sources.values()}
        if len(exclude) != 4 or sources["Tight"] != d or len(x["targets"]) != 8:
            raise ValueError("Invalid replay pool")
        targets = [key(r) for r in x["targets"]]
        keep = [t for t in targets if t not in (key(d), key(sources["Rejected"]))]
        held = set(keep) - exclude
        positive = {r for r in held if covers(dict(zip(coords, r)), d)}
        totals.update(
            total=len(targets), after_two=len(keep), unique=len(set(keep)), after_four=len(held)
        )
        if positive and held - positive:
            totals.update(
                bipolar=1,
                yes=len(positive),
                no=len(held - positive),
                first_equal=sum(t[0] == "EQ" for t in positive),
                last_equal=sum(t[-1] == "EQ" for t in positive),
            )
        positive = {
            key({**d, **dict.fromkeys(subset, "EQ")})
            for n in range(len(optional) + 1)
            for subset in combinations(optional, n)
        }
        totals["complete_positive"] += all(
            any(t[i] == val for t in positive - exclude) for i, val in enumerate(key(d))
        )
        totals["complete_negative"] += all(key(w) not in exclude for w in witnesses(d))
    return dict(totals)
