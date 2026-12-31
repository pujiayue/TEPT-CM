#!/usr/bin/env python3
"""Generate supplementary tasks 5–7 from the public benchmark.

Set TEPT_TASK_DIR to choose the output directory.
"""

import hashlib
import json
import os
import re
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("TEPT_TASK_DIR", BASE / "runs/acl_push/tasks")).expanduser()


def read_data(name):
    with (BASE / "data" / name).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    short_rows = read_data("short.jsonl")
    bull_rows = read_data("bulletins.jsonl")
    graph_rows = read_data("graph.jsonl")
    short_by_par = {r["parent"]: r for r in short_rows}

    # ==============================================================================
    # EXP 5: Full 96-claim One-Equal-Gap (288 prompts) for deterministic Serial B=1
    # ==============================================================================
    exp5 = []
    for r in short_rows:
        par = r["parent"]
        D = r["required_signature"]
        for arm_key, arm_label, gold_v in [
            ("one", "One", "YES"),
            ("equal", "Equal", "YES"),
            ("gap", "Gap", "NO"),
        ]:
            rep = r["reports"][arm_key]
            text = rep["prompt"]
            J = rep.get("stated_relations")
            exp5.append(
                {
                    "item_id": f"exp5:{par}:{arm_label}",
                    "parent": par,
                    "arm": arm_label,
                    "text": text,
                    "D": D,
                    "J": J,
                    "gold": gold_v,
                    "prompt_sha256": sha(text),
                }
            )
    with open(OUT / "exp5_serial_one_equal_gap.jsonl", "w", encoding="utf-8") as f:
        for x in exp5:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp5_serial_one_equal_gap.jsonl:", len(exp5))

    # ==============================================================================
    # EXP 6: Qwen 35B Thinking Full-48 Bulletin Split, Advice & Over-1 Recognition
    # ==============================================================================
    exp6 = []
    # 6a & 6b: All 48 bulletins x (tight, equal) for split and advice from bulletins.jsonl
    for x in bull_rows:
        if x["suite"] == "bulletin" and x["protocol"] in ("split", "advice"):
            par = x["parent"]
            D = short_by_par[par]["required_signature"]
            arm = f"bull_{x['protocol']}_{x['arm']}"
            exp6.append(
                {
                    "item_id": f"exp6:{par}:{arm}",
                    "parent": par,
                    "arm": arm,
                    "text": x["prompt"],
                    "D": D,
                    "J": x["stated_relations"],
                    "gold": "YES",
                    "prompt_sha256": sha(x["prompt"]),
                }
            )

    # 6c: Bulletin Over-1 Minimality Recognition (48 bulletins x 2: Exact vs Over-1)
    def_bulls = {
        x["parent"]: x
        for x in bull_rows
        if x["suite"] == "bulletin" and x["protocol"] == "definition" and x["arm"] == "equal"
    }
    for par in sorted(def_bulls.keys()):
        D = short_by_par[par]["required_signature"]
        first_ln = def_bulls[par]["prompt"].split("\n", 1)[0]
        # The original prompt retains the entire first line, including cross-checks.
        opt_keys = [k for k, v in sorted(D.items()) if v in ("LE", "GE")]
        assert len(opt_keys) >= 2, (par, D)
        R_exact = dict(D)
        R_over1 = dict(D)
        R_over1[opt_keys[0]] = "EQ"  # Strengthen ONLY ONE optional bound (r=1)!
        for role, R_cand, gold_ans in [("Exact", R_exact, "YES"), ("Over1", R_over1, "NO")]:
            txt = (
                f"{first_ln}\n"
                f"Candidate rule R for transferring the first station's (series A) property to the second station (series B): {json.dumps(R_cand)}\n"
                "Signed relations mean LE: B(t) <= A(t), GE: B(t) >= A(t), EQ: B(t) = A(t). "
                "Relation strength is partially ordered with LE and GE strictly weaker than EQ. "
                "A rule is minimal sufficient iff it guarantees the property for B in every compatible assignment and no timestamp's relation can be weakened (from EQ to LE or GE, or dropped) while still guaranteeing it.\n"
                "Question: Is the candidate rule R the unique minimal (weakest) sufficient rule for this claim? "
                'Return strictly a JSON object in a fenced json code block: {"answer": "YES"} or {"answer": "NO"}.'
            )
            exp6.append(
                {
                    "item_id": f"exp6:{par}:bull_recog_{role}",
                    "parent": par,
                    "arm": f"bull_recog_{role}",
                    "role": role,
                    "text": txt,
                    "D": D,
                    "gold": gold_ans,
                    "prompt_sha256": sha(txt),
                }
            )

    with open(OUT / "exp6_q35_think_full48_extra.jsonl", "w", encoding="utf-8") as f:
        for x in exp6:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp6_q35_think_full48_extra.jsonl:", len(exp6))

    # ==============================================================================
    # EXP 7: Non-All-EQ Partial-2 Strengthening on 96 Balanced Larger Graphs (192 prompts)
    # ==============================================================================
    # Pick 32 turn, 32 diamond (Branches), 32 split (Separate Paths) with >= 4 optional bounds
    exp7 = []
    by_shape = {"turn": [], "diamond": [], "split": []}
    for g in graph_rows:
        opt = [k for k, v in sorted(g["required_signature"].items()) if v in ("LE", "GE")]
        if len(opt) >= 4 and len(by_shape[g["shape"]]) < 32:
            by_shape[g["shape"]].append((g, opt))

    for shape in ["turn", "diamond", "split"]:
        assert len(by_shape[shape]) == 32, (shape, len(by_shape[shape]))
        for g, opt in by_shape[shape]:
            par = g["parent"]
            D = g["required_signature"]
            tight_rep = g["reports"]["tight"]
            t_prompt = tight_rep["prompt"]
            # Build Partial-2 by replacing ONLY the first 2 optional timestamps' LE/GE with EQ inside Signed records
            strengthened = set(opt[:2])
            m = re.search(r"(Signed records: )([^\n]+)", t_prompt)
            assert m, f"Could not find Signed records in {par}"
            rec_line = m.group(2)
            trailing_dot = rec_line.endswith(".")
            rec_body = rec_line[:-1] if trailing_dot else rec_line
            new_toks = []
            J_part2 = {}
            for item in rec_body.split(", "):
                ts, rel = item.strip().split()
                new_rel = "EQ" if ts in strengthened else rel
                new_toks.append(f"{ts} {new_rel}")
                J_part2[ts] = new_rel
            # Verify at least 2 optional bounds remain non-EQ!
            remaining_non_eq = sum(1 for k in opt if J_part2.get(k) in ("LE", "GE"))
            assert remaining_non_eq >= 2, (par, remaining_non_eq)
            p2_prompt = (
                t_prompt[: m.start(2)]
                + ", ".join(new_toks)
                + ("." if trailing_dot else "")
                + t_prompt[m.end(2) :]
            )

            exp7.append(
                {
                    "item_id": f"exp7:{par}:Tight",
                    "parent": par,
                    "shape": shape,
                    "arm": "Tight",
                    "text": t_prompt,
                    "D": D,
                    "J": tight_rep.get("stated_relations"),
                    "strengthened": sorted(strengthened),
                    "gold": "YES",
                    "prompt_sha256": sha(t_prompt),
                }
            )
            exp7.append(
                {
                    "item_id": f"exp7:{par}:Partial2",
                    "parent": par,
                    "shape": shape,
                    "arm": "Partial2",
                    "text": p2_prompt,
                    "D": D,
                    "J": J_part2,
                    "strengthened": sorted(strengthened),
                    "gold": "YES",
                    "prompt_sha256": sha(p2_prompt),
                }
            )

    with open(OUT / "exp7_graph_partial2.jsonl", "w", encoding="utf-8") as f:
        for x in exp7:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp7_graph_partial2.jsonl:", len(exp7))


if __name__ == "__main__":
    main()
