"""Load synthetic claims. Only opaque identifiers and prompts leave the loader."""

import hashlib
import json
from pathlib import Path

from .logic import covers, solve

DATA = Path(__file__).resolve().parents[1] / "data"
BASE = ("definition", "guided")
FACTOR = ("definition", "advice", "examples", "combined", "omit")
EXTRA = {
    "solver-graph": ("extract", "read"),
    "solver-english": ("extract", "read"),
    "derive": ("rule",),
    "repeat": ("definition",),
    "cue": ("neutral", "direction"),
    "reuse": ("noexample", "reuse", "reuse-example"),
    "location": ("definition",),
    "move-short": ("definition",),
    "english-20": ("definition",),
    "list-10": ("definition",),
    "bulletin": ("definition", "guided", "split", "advice"),
    "syntax": ("b-pos", "b-neg", "a-pos", "a-neg"),
    "bulletin-10": ("definition", "advice", "examples", "combined", "guided", "split", "sites"),
}
SUITES = {
    **EXTRA,
    "list-48": BASE,
    "short": BASE,
    "three": ("definition",),
    "none": BASE,
    "graph": BASE,
    "matched": BASE,
    "english": ("definition",),
    "english-full": ("definition",),
    "strength": ("definition",),
    "nested": ("definition",),
    "short-factor": FACTOR,
    "graph-factor": FACTOR,
    "rule": ("rule", "prospective"),
    "fields": ("fields1word0", "fields1word1", "fields3word0", "fields3word1"),
    "policy": ("definition",),
    "equality": ("direct", "step", "guided", "extract"),
}


def read(name):
    with (DATA / (name + ".jsonl")).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def interval_covers(record, rule):
    return (record[0] or 0) >= (rule[0] or 0) and (
        rule[1] is None or record[1] is not None and record[1] <= rule[1]
    )


def reports(x, suite, protocol, prefixes):
    base = x["reports"]
    if suite == "nested":
        for arm, v in x["nested"].items():
            yield arm, v, v["prompt"], "signed"
        return
    if suite == "fields":
        kind = "rule" if protocol.startswith("fields1") else "signed"
        yield "equal", base["equal"], x["fields"][protocol], kind
        return
    if suite == "rule":
        for arm, prompt in x[protocol].items():
            yield arm, base[arm], prompt, "rule"
        return
    arms = {
        "three": ("one", "equal", "gap"),
        "none": ("none",),
        "strength": ("tight", "one", "half", "equal", "move"),
        "short-factor": ("equal",),
        "graph-factor": ("equal",),
    }
    for arm in arms.get(suite, ("tight", "equal")):
        v = base[arm]
        prompt = x["english"][arm] if suite.startswith("english") else v["prompt"]
        yield arm, v, prefixes.get(protocol, "") + prompt, "signed"


def samples(suite, protocol):
    if suite in EXTRA:
        sources = {x["parent"]: x for name in ("short", "graph") for x in read(name)}
        source = "bulletins" if suite in ("syntax", "bulletin", "bulletin-10") else "controls"
        for v in read(source):
            if (v["suite"], v["protocol"]) != (suite, protocol):
                continue
            x = sources[v["parent"]]
            gold = x["required_signature"]
            facts = v["stated_relations"]
            kind = "rule" if suite == "derive" else "signed"
            if suite.startswith("solver-"):
                kind = "edges" if protocol == "extract" else "read"
            if source == "bulletins" and (
                not x["selected"] or x["reports"][v["arm"]]["stated_relations"] != facts
            ):
                raise ValueError("Mismatched bulletin")
            if not facts.keys() <= set(x["grid"]):
                raise ValueError("Off-grid input")
            yield dict(
                v,
                group=x["parent"],
                stratum=x.get("shape", x.get("trend")),
                kind=kind,
                grid=x["grid"],
                edges=x["edges"],
                required_signature=gold,
                verdict="YES" if covers(facts, gold) else "NO",
            )
        return
    if suite == "equality":
        for x in read("equality"):
            yield dict(
                x,
                group=x["pair"],
                arm=x["verdict"].lower(),
                prompt=x["prompts"][protocol],
                kind="extract" if protocol == "extract" else "verdict",
            )
        return
    if suite == "policy":
        for x in read("policy"):
            yield dict(x, group=x["parent"], kind="policy")
        return
    prefixes = json.loads((DATA / "instructions.json").read_text(encoding="utf-8"))
    subset = suite in ("english", "matched", "nested", "graph-factor")
    graph = subset or suite in ("graph", "english-full", "strength")
    for x in read("graph" if graph else "short"):
        if suite == "list-48" and not x["selected"]:
            continue
        if subset and not x["matched"]:
            continue
        for arm, v, prompt, kind in reports(x, suite, protocol, prefixes):
            yield dict(
                parent=x["parent"],
                group=x["parent"],
                arm=arm,
                kind=kind,
                grid=x["grid"],
                edges=x["edges"],
                stratum=x.get("shape", x.get("trend")),
                prompt=prompt,
                required_signature=x["required_signature"],
                stated_relations=v["stated_relations"],
                verdict=v["verdict"],
            )


def load(suite, protocol=None):
    protocol = protocol or SUITES[suite][0]
    if protocol not in SUITES[suite]:
        raise ValueError(f"Choose a protocol for {suite} from {SUITES[suite]}")
    rows = {}
    for x in samples(suite, protocol):
        key = hashlib.sha256(x["prompt"].encode()).hexdigest()[:24]
        if key in rows:
            raise ValueError(f"Duplicate prompt in {suite}: {key}")
        rows[key] = x
    if not rows or len({(r["group"], r["arm"]) for r in rows.values()}) != len(rows):
        raise ValueError(f"Missing or duplicate groups in {suite}")
    return dict(sorted(rows.items()))


def check():
    for name, n in [("short", 96), ("graph", 288)]:
        claims = list(read(name))
        if len(claims) != n or len({x["parent"] for x in claims}) != n:
            raise ValueError(name)
        for x in claims:
            gold = solve(x["edges"])
            if gold != x["required_signature"] or not gold.keys() <= set(x["grid"]):
                raise ValueError(x["parent"])
            for r in [*x["reports"].values(), *x.get("nested", {}).values()]:
                j = r["stated_relations"]
                if not j.keys() <= set(x["grid"]) or covers(j, gold) != (r["verdict"] == "YES"):
                    raise ValueError(x["parent"])
    for r in read("policy"):
        if interval_covers(r["reported"], r["rule"]) != (r["verdict"] == "YES"):
            raise ValueError(r["parent"])
    for r in read("equality"):
        if (set(r["required_times"]) <= set(r["equality_times"])) != (r["verdict"] == "YES"):
            raise ValueError(r["pair"])
    for suite, protocols in SUITES.items():
        for protocol in protocols:
            load(suite, protocol)
