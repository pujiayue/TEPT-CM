"""Paired comparisons of two systems on the same claims."""

import random
from collections import defaultdict
from statistics import mean

from .evaluate import rate


def paired_stats(differences, seed):
    """Resample claims, after averaging any repeated draws of each claim."""
    rng = random.Random(seed)
    n = len(differences)
    estimate = mean(differences)
    boot = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(10_000))
    nonzero = [d for d in differences if d]
    threshold = abs(sum(differences)) - 1e-10
    extreme = (
        65_536
        if threshold <= 0
        else sum(
            abs(sum(d if rng.getrandbits(1) else -d for d in nonzero)) >= threshold
            for _ in range(65_536)
        )
    )
    return dict(
        difference_pp=round(100 * estimate, 4),
        ci95_pp=[round(100 * boot[i], 4) for i in (249, 9749)],
        p=(extreme + 1) / 65_537,
    )


def compare(left, right, seed=2027):
    """One Holm family per invocation. Each draw supplies the same aligned groups."""
    if not left or len(left) != len(right):
        raise ValueError("Supply one file per draw on both sides, in the same order")
    if not left[0]:
        raise ValueError("No paired reports for this condition")
    results, tests = {}, []
    for draw in left + right:
        if draw.keys() != left[0].keys():
            raise ValueError("Report contrasts do not match")
    for contrast, template in left[0].items():
        by_claim = defaultdict(list)
        shared = []
        for a, b in zip(left, right):
            x, y = a[contrast], b[contrast]
            if x.keys() != template.keys() or y.keys() != template.keys():
                raise ValueError("Claim sets do not match")
            for claim in sorted(x):
                if x[claim].keys() != y[claim].keys() or "exact" not in x[claim]:
                    raise ValueError("Both conditions must score the same rule task")
                by_claim[claim].append((x[claim], y[claim]))
                if x[claim].get("verdict") and y[claim].get("verdict"):
                    shared.append((x[claim]["exact"], y[claim]["exact"]))
        out = results["_vs_".join(contrast)] = {"claims": len(by_claim), "draws": len(left)}
        if "strict_rejection" in next(iter(template.values())):
            out["strict_left_recovered_right"] = rate(
                sum(
                    a["strict_rejection"] and b["exact"]
                    for pairs in by_claim.values()
                    for a, b in pairs
                ),
                sum(a["strict_rejection"] for pairs in by_claim.values() for a, b in pairs),
            )
            out["losses_with_right_strict"] = sum(
                a["exact"] and b["strict_rejection"]
                for pairs in by_claim.values()
                for a, b in pairs
            )
        for metric in ["exact", "strict_rejection"]:
            if metric not in next(iter(template.values())):
                continue
            ds = [mean(b[metric] - a[metric] for a, b in pairs) for pairs in by_claim.values()]
            pairs = [p for seq in by_claim.values() for p in seq]
            stat = paired_stats(ds, seed)
            stat.update(
                gained=sum(not a[metric] and b[metric] for a, b in pairs),
                lost=sum(a[metric] and not b[metric] for a, b in pairs),
            )
            out[metric] = stat
            tests.append(stat)
        if "verdict" in next(iter(template.values())):
            out["exact_given_four_correct_verdicts"] = {
                "left": rate(sum(a for a, _ in shared), len(shared)),
                "right": rate(sum(b for _, b in shared), len(shared)),
            }
    high = 0
    for i, test in enumerate(sorted(tests, key=lambda x: x["p"])):
        high = max(high, min(1.0, (len(tests) - i) * test["p"]))
        test["holm_p"] = high
    return results
