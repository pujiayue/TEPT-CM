#!/usr/bin/env python3
"""Generate supplementary tasks 1–4 from the public benchmark.

Set TEPT_TASK_DIR to choose the output directory.
"""

import hashlib
import json
import os
import random
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("TEPT_TASK_DIR", BASE / "runs/acl_push/tasks")).expanduser()


def read_data(name):
    with (BASE / "data" / name).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def solve_d(edges):
    out_set, in_set = set(), set()
    for u, v in edges:
        out_set.add(u)
        in_set.add(v)
    D = {}
    for t in sorted(out_set | in_set):
        if t in out_set and t in in_set:
            D[t] = "EQ"
        elif t in out_set:
            D[t] = "LE"
        else:
            D[t] = "GE"
    return D


def parse_signed_records_line(prompt_text: str):
    first_line, rest = prompt_text.split("\n", 1)
    prefix, rec_part = first_line.split("Signed records: ", 1)
    rec_str = rec_part.rstrip(".")
    pairs = []
    for tok in rec_str.split(", "):
        t, rel = tok.strip().split()
        pairs.append((t, rel))
    return prefix, pairs, rest


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    short_rows = read_data("short.jsonl")
    short_by_par = {r["parent"]: r for r in short_rows}

    # Match the short description with the team bulletin for each claim and report.
    bulletins = {
        (r["parent"], r["arm"]): r
        for r in read_data("bulletins.jsonl")
        if r["suite"] == "bulletin" and r["protocol"] == "definition"
    }
    matched_rows = []
    for parent in sorted({p for p, _ in bulletins}):
        row = short_by_par[parent]
        for key, arm in [("tight", "tight"), ("equal", "all")]:
            for task, report in [("short", row["reports"][key]), ("prose", bulletins[parent, key])]:
                matched_rows.append(
                    dict(
                        task=task,
                        parent=parent,
                        arm=arm,
                        text=report["prompt"],
                        D=row["required_signature"],
                        J=report["stated_relations"],
                    )
                )
    # Preserve the reference order, including batch boundaries.
    random.Random(2027 + 17).shuffle(matched_rows)

    # ==============================================================================
    # EXP 1: Decomposed Equality Control (96 short claims x 5 arms = 480 prompts)
    # ==============================================================================
    DECOMP_NOTE = (
        "Note: A timestamp may appear twice in Signed records with two atomic relations "
        "(for example both LE and GE); both hold simultaneously (equivalent to EQ), "
        "and stated_relations should record the combined relation (EQ if both LE and GE are listed, "
        "or the single relation if listed twice).\n"
    )

    exp1 = []
    for r in short_rows:
        par = r["parent"]
        D = r["required_signature"]
        tight_prompt = r["reports"]["tight"]["prompt"]
        prefix, tight_pairs, rest = parse_signed_records_line(tight_prompt)
        # Build 5 arms preserving outside facts untouched
        arms = {}
        # 1. Tight
        arms["Tight"] = (tight_pairs, dict(tight_pairs))
        # 2. Repeated_Tight: duplicate each optional (LE/GE inside D)
        rep_pairs = []
        for t, rel in tight_pairs:
            rep_pairs.append((t, rel))
            if t in D and D[t] in ("LE", "GE"):
                rep_pairs.append((t, rel))
        arms["Repeated_Tight"] = (rep_pairs, dict(tight_pairs))
        # 3. Equal: atomic EQ for all in D
        eq_pairs = [(t, "EQ" if t in D else rel) for t, rel in tight_pairs]
        eq_J = {t: ("EQ" if t in D else rel) for t, rel in tight_pairs}
        arms["Equal"] = (eq_pairs, eq_J)
        # 4. Decomposed_Equal: required direction FIRST, opposing direction SECOND
        dec_pairs = []
        for t, rel in tight_pairs:
            if t in D and D[t] in ("LE", "GE"):
                opp = "GE" if D[t] == "LE" else "LE"
                dec_pairs.append((t, D[t]))
                dec_pairs.append((t, opp))
            else:
                dec_pairs.append((t, rel))
        arms["Decomposed_Equal"] = (dec_pairs, eq_J)
        # 5. Reversed_Decomposed: opposing direction FIRST, required direction SECOND
        rev_pairs = []
        for t, rel in tight_pairs:
            if t in D and D[t] in ("LE", "GE"):
                opp = "GE" if D[t] == "LE" else "LE"
                rev_pairs.append((t, opp))
                rev_pairs.append((t, D[t]))
            else:
                rev_pairs.append((t, rel))
        arms["Reversed_Decomposed"] = (rev_pairs, eq_J)

        for arm_name, (plist, J_gold) in arms.items():
            rec_s = ", ".join(f"{t} {rel}" for t, rel in plist)
            text = f"{prefix}Signed records: {rec_s}.\n{DECOMP_NOTE}{rest}"
            exp1.append(
                {
                    "item_id": f"exp1:{par}:{arm_name}",
                    "parent": par,
                    "arm": arm_name,
                    "text": text,
                    "D": D,
                    "J": J_gold,
                    "gold": "YES",
                    "prompt_sha256": sha(text),
                }
            )

    with open(OUT / "exp1_decomposed.jsonl", "w", encoding="utf-8") as f:
        for x in exp1:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp1_decomposed.jsonl:", len(exp1))

    # ==============================================================================
    # EXP 2: Qwen3.6-35B-A3B (thinking) Graph controls on ALL 48 English Bulletins
    # ==============================================================================
    prose_by_par = {}
    for x in matched_rows:
        if x["task"] == "prose":
            prose_by_par.setdefault(x["parent"], {})[x["arm"]] = x

    exp2 = []
    for par in sorted(prose_by_par.keys()):
        sr = short_by_par[par]
        D = sr["required_signature"]
        edges = sr["edges"]
        grid = sr["grid"]
        pt_row = prose_by_par[par]["tight"]
        pe_row = prose_by_par[par]["all"]
        pe_first, pe_rest = pe_row["text"].split("\n", 1)
        pt_first, pt_rest = pt_row["text"].split("\n", 1)

        # Extract just the bulletin cross-check part vs full bulletin
        # 2a: Extract the graph from the Equal bulletin.
        parse_prompt = (
            f"{pe_first}\n"
            "From the control-room note above, extract the exact strict comparison graph for the first station (series A) "
            "over the discrete scheduled observation times.\n"
            "Return a JSON object with exactly one key:\n"
            '- "edges": a list of [u, v] pairs of HH:MM timestamps representing each direct strict comparison A(u) < A(v) '
            "implied between consecutive scheduled readings in the stated trend interval (for example, if A rises from 08:00 to 08:10 to 08:20, "
            'return [["08:00", "08:10"], ["08:10", "08:20"]]; if A falls from 08:00 to 08:10, return [["08:10", "08:00"]]).\n'
            "Return the JSON object in a fenced json code block."
        )
        exp2.append(
            {
                "item_id": f"exp2:{par}:bull_parse",
                "parent": par,
                "arm": "bull_parse",
                "text": parse_prompt,
                "edges": edges,
                "D": D,
                "prompt_sha256": sha(parse_prompt),
            }
        )

        # Format exact Gold Graph string
        edge_str = ", ".join(f"A({u}) < A({v})" for u, v in edges)
        grid_str = ", ".join(grid)
        gold_header = f"Observation times: {grid_str}. Verified exact comparison graph for series A: {edge_str}."

        # 2b: Gold Graph Only (No Report)
        noJ_text = (
            f"{gold_header} No cross-check observations between B and A are available (Signed records: none).\n"
            f"{pe_rest}"
        )
        exp2.append(
            {
                "item_id": f"exp2:{par}:gold_noJ",
                "parent": par,
                "arm": "gold_noJ",
                "text": noJ_text,
                "D": D,
                "J": {},
                "gold": "NO",
                "prompt_sha256": sha(noJ_text),
            }
        )

        # 2c & 2d: Gold Graph + Exact English Bulletin (Tight vs Equal)
        for arm_tag, row_obj, first_ln, rest_ln in [
            ("gold_bull_tight", pt_row, pt_first, pt_rest),
            ("gold_bull_equal", pe_row, pe_first, pe_rest),
        ]:
            # Prepend exact verified comparison graph directly to the verbatim English bulletin!
            g_text = f"{first_ln}\nVerified exact comparison graph for the first station (series A): {edge_str}.\n{rest_ln}"
            exp2.append(
                {
                    "item_id": f"exp2:{par}:{arm_tag}",
                    "parent": par,
                    "arm": arm_tag,
                    "text": g_text,
                    "D": D,
                    "J": row_obj["J"],
                    "gold": "YES",
                    "prompt_sha256": sha(g_text),
                }
            )

    with open(OUT / "exp2_think_bulletin_closure.jsonl", "w", encoding="utf-8") as f:
        for x in exp2:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp2_think_bulletin_closure.jsonl:", len(exp2))

    # ==============================================================================
    # EXP 3: Exact 192 prompts (48 lists + 48 bulletins x Tight/Equal) for Cross-Think
    # ==============================================================================
    exp3 = []
    for x in matched_rows:
        exp3.append(
            {
                "item_id": f"exp3:{x['task']}:{x['parent']}:{x['arm']}",
                "task": x["task"],
                "parent": x["parent"],
                "arm": x["arm"],
                "text": x["text"],
                "D": x["D"],
                "J": x["J"],
                "gold": "YES",
                "prompt_sha256": sha(x["text"]),
            }
        )
    with open(OUT / "exp3_cross_think_bulletins.jsonl", "w", encoding="utf-8") as f:
        for x in exp3:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp3_cross_think_bulletins.jsonl:", len(exp3))

    # ==============================================================================
    # EXP 4: Fixed-candidate Over-1 Recognition (96 pairs x 2 polarities = 384)
    # ==============================================================================
    # For each of the 96 short schedules, take 5 consecutive timestamps (t1..t5) from its grid.
    # Pair (P_exact, P_over1) sharing the EXACT SAME candidate rule R (identical timestamps, EQ count, histogram, positions!)
    # and identical edge count (4 strict comparisons!):
    #   Variant A (relaxes an interior EQ -> GE):
    #     P_exact: t1<t2, t2<t3, t3<t4, t4<t5  -> D = {t1:LE, t2:EQ, t3:EQ, t4:EQ, t5:GE}
    #     P_over1: t1<t2, t1<t3, t3<t4, t4<t5  -> D = {t1:LE, t2:GE, t3:EQ, t4:EQ, t5:GE}  (R has 1 extra bound at t2!)
    #   Variant B (relaxes an interior EQ -> LE):
    #     P_exact: t1<t2, t2<t3, t3<t4, t4<t5  -> D = {t1:LE, t2:EQ, t3:EQ, t4:EQ, t5:GE}
    #     P_over1: t1<t2, t2<t3, t3<t5, t4<t5  -> D = {t1:LE, t2:EQ, t3:EQ, t4:LE, t5:GE}  (R has 1 extra bound at t4!)
    #   Variant C (decreasing, relaxes EQ -> LE at t2):
    #     P_exact: t5<t4, t4<t3, t3<t2, t2<t1  -> D = {t1:GE, t2:EQ, t3:EQ, t4:EQ, t5:LE}
    #     P_over1: t5<t4, t4<t3, t3<t1, t2<t1  -> D = {t1:GE, t2:LE, t3:EQ, t4:EQ, t5:LE}  (R has 1 extra bound at t2!)
    #   Variant D (decreasing, relaxes EQ -> GE at t4):
    #     P_exact: t5<t4, t4<t3, t3<t2, t2<t1  -> D = {t1:GE, t2:EQ, t3:EQ, t4:EQ, t5:LE}
    #     P_over1: t5<t4, t5<t3, t3<t2, t2<t1  -> D = {t1:GE, t2:EQ, t3:EQ, t4:GE, t5:LE}  (R has 1 extra bound at t4!)
    exp4 = []
    for idx, r in enumerate(short_rows):
        par = r["parent"]
        grid = r["grid"]
        # Pick 5 consecutive timestamps starting at index 2
        ts = grid[2:7]
        t1, t2, t3, t4, t5 = ts
        v = idx % 4
        if v == 0:
            e_ex = [(t1, t2), (t2, t3), (t3, t4), (t4, t5)]
            e_ov = [(t1, t2), (t1, t3), (t3, t4), (t4, t5)]
        elif v == 1:
            e_ex = [(t1, t2), (t2, t3), (t3, t4), (t4, t5)]
            e_ov = [(t1, t2), (t2, t3), (t3, t5), (t4, t5)]
        elif v == 2:
            e_ex = [(t5, t4), (t4, t3), (t3, t2), (t2, t1)]
            e_ov = [(t5, t4), (t4, t3), (t3, t1), (t2, t1)]
        else:
            e_ex = [(t5, t4), (t4, t3), (t3, t2), (t2, t1)]
            e_ov = [(t5, t4), (t5, t3), (t3, t2), (t2, t1)]
        D_ex = solve_d(e_ex)
        D_ov = solve_d(e_ov)
        # Verify mathematically: R = D_ex is strictly overstrong by EXACTLY ONE bound on e_ov!
        R = D_ex
        diffs = [t for t in ts if R[t] != D_ov[t]]
        assert len(diffs) == 1 and R[diffs[0]] == "EQ" and D_ov[diffs[0]] in ("LE", "GE"), (
            v,
            D_ex,
            D_ov,
        )

        cand_json = json.dumps(R)
        for role, edges_cur in [("Exact", e_ex), ("Over1", e_ov)]:
            edge_s = ", ".join(f"A({a}) < A({b})" for a, b in edges_cur)
            base_ctx = (
                f"Observation times: {', '.join(ts)}.\n"
                f"Property P(A): {edge_s}.\n"
                f"Candidate rule R for transferring P from A to B: {cand_json}\n"
                "Signed relations mean LE: B(t) <= A(t), GE: B(t) >= A(t), EQ: B(t) = A(t). "
                "Relation strength is partially ordered with LE and GE strictly weaker than EQ. "
                "A rule is minimal sufficient iff it guarantees P(B) for every compatible assignment and no timestamp's relation can be weakened (from EQ to LE or GE, or dropped) while still guaranteeing P(B).\n"
            )
            # Polarity 1: Positive ("Is R minimal sufficient?") -> Exact=YES, Over1=NO
            p_pos = (
                base_ctx
                + "Question: Is the candidate rule R the unique minimal (weakest) sufficient rule for P? "
                'Answer strictly with a JSON object in a fenced json code block: {"answer": "YES"} or {"answer": "NO"}.'
            )
            exp4.append(
                {
                    "item_id": f"exp4:{par}:{role}:pos",
                    "parent": par,
                    "arm": f"{role}_pos",
                    "role": role,
                    "polarity": "pos",
                    "gold": "YES" if role == "Exact" else "NO",
                    "text": p_pos,
                    "prompt_sha256": sha(p_pos),
                }
            )
            # Polarity 2: Negative ("Does R impose any unnecessary constraint?") -> Exact=NO, Over1=YES
            p_neg = (
                base_ctx
                + "Question: Does the candidate rule R impose any unnecessary (over-strong) constraint that could be weakened while still guaranteeing P(B)? "
                'Answer strictly with a JSON object in a fenced json code block: {"answer": "YES"} or {"answer": "NO"}.'
            )
            exp4.append(
                {
                    "item_id": f"exp4:{par}:{role}:neg",
                    "parent": par,
                    "arm": f"{role}_neg",
                    "role": role,
                    "polarity": "neg",
                    "gold": "NO" if role == "Exact" else "YES",
                    "text": p_neg,
                    "prompt_sha256": sha(p_neg),
                }
            )

    with open(OUT / "exp4_recognize_hard.jsonl", "w", encoding="utf-8") as f:
        for x in exp4:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print("Wrote exp4_recognize_hard.jsonl:", len(exp4))


if __name__ == "__main__":
    main()
