"""Same-time rule derivation, execution and finite test coverage."""

from graphlib import TopologicalSorter
from math import comb

BITS = {"LE": 1, "GE": 2, "EQ": 3}
LABEL = {v: k for k, v in BITS.items()}


def solve(edges):
    """Each edge (u, v) represents A(u) < A(v). Reject cyclic premises."""
    graph = TopologicalSorter()
    required = {}
    for lo, hi in edges:
        graph.add(hi, lo)
        required[lo] = required.get(lo, 0) | BITS["LE"]
        required[hi] = required.get(hi, 0) | BITS["GE"]
    graph.prepare()
    return {t: LABEL[required[t]] for t in sorted(required)}


def covers(record, rule):
    return all(record.get(t) in (label, "EQ") for t, label in rule.items())


def classify(rule, gold):
    if rule is None:
        return "invalid"
    if rule == gold:
        return "exact"
    return "overstrong" if covers(rule, gold) else "insufficient"


def complement_pair(gold):
    """Two sufficient tests sharing only required directions, excluding both sources."""
    optional = [t for t in sorted(gold) if gold[t] != "EQ"]
    if len(optional) < 2:
        raise ValueError("Need two or more optional matches")
    return (dict(gold, **{optional[0]: "EQ"}), dict(gold, **{t: "EQ" for t in optional[1:]}))


def witnesses(gold):
    """With the domain fixed, only equality requirements can lose a direction."""
    for t, value in gold.items():
        if value == "EQ":
            for weaker in ("LE", "GE"):
                yield {**gold, t: weaker}


def coverage(gold, rule, budget=4):
    """Exact detection probabilities for uniform draws without replacement.

    Exclusion uses all sufficient records. Test pools exclude Tight and Equal.
    Each negative weakens one required equality in one direction.
    """
    if set(rule) != set(gold):
        raise ValueError("Coverage requires the correct timestamp domain")
    if budget < 1:
        raise ValueError("Use at least one test")
    optional = sorted(t for t in gold if gold[t] != "EQ")
    k = len(optional)
    r = sum(rule[t] != gold[t] for t in optional)
    positives = (1 << k) - 2
    accepted = (1 << (k - r)) - 1 - int(r == 0)
    negatives = list(witnesses(gold))
    rejected = sum(not covers(n, rule) for n in negatives)
    result = {"excluded_fraction": 1 - 2 ** (-r)}
    if positives < 2 or len(negatives) < budget - 2:
        return result
    pos = min(budget, 2)
    neg = budget - pos
    miss_negative = comb(rejected, neg) / comb(len(negatives), neg)
    miss_fixed = all(rule[t] == gold[t] for t in optional[1:]) if budget == 1 else r == 0
    result.update(
        uniform=1 - comb(accepted + rejected, budget) / comb(positives + len(negatives), budget),
        positive_first=1 - comb(accepted, pos) / comb(positives, pos) * miss_negative,
        complementary=1 - int(miss_fixed) * miss_negative,
    )
    return result
