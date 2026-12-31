#!/usr/bin/env python3
"""Chunked vLLM runner for tasks 1–7 (stages 1–5).

Pass one stage or "all". Set TEPT_MODELS_DIR to the local model root
and CUDA_VISIBLE_DEVICES to the desired GPU before launching.
"""

import gc
import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["VLLM_NO_USAGE_STATS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import torch
import vllm

BASE = Path(__file__).resolve().parents[1] / "runs/acl_push"
ROOT = Path(os.environ.get("TEPT_TASK_DIR", BASE / "tasks")).expanduser()
OUT = Path(os.environ.get("TEPT_OUTPUT_DIR", BASE / "outputs")).expanduser() / "fast"
MODELS = Path(os.environ.get("TEPT_MODELS_DIR", "models")).expanduser()


def load_jsonl(p):
    with p.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def run_task(
    llm,
    tok,
    model_tag,
    task_file,
    out_name,
    *,
    enable_thinking=None,
    temp=0.0,
    top_p=1.0,
    top_k=-1,
    penalty=0.0,
    max_tokens=16384,
    seed=17,
    serial=False,
    chunk_size=64,
):
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f"{out_name}.jsonl"
    rows = load_jsonl(ROOT / task_file)
    if out_path.exists():
        if [r["item_id"] for r in load_jsonl(out_path)] != [r["item_id"] for r in rows]:
            raise ValueError(f"Existing output does not match task IDs: {out_path}")
        print(f"[SKIP] {out_name} already exists", flush=True)
        return
    part = out_path.with_suffix(".part")
    seen = []
    if part.exists():
        for ln in part.read_text().splitlines():
            if ln.strip():
                seen.append(json.loads(ln)["item_id"])
    if seen != [r["item_id"] for r in rows[: len(seen)]]:
        raise ValueError(f"Partial output does not match task order: {part}")
    todo = rows[len(seen) :]
    if not todo:
        part.replace(out_path)
        print(f"[DONE] {out_name} (resumed complete)", flush=True)
        return

    sp_kw = dict(
        seed=seed,
        max_tokens=max_tokens,
        temperature=temp,
        top_p=top_p,
        presence_penalty=penalty,
        skip_special_tokens=False,
    )
    if top_k > 0:
        sp_kw["top_k"] = top_k
    sampler = vllm.SamplingParams(**sp_kw)

    def fmt(r):
        kw = {}
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        try:
            return tok.apply_chat_template(
                [{"role": "user", "content": r["text"]}],
                tokenize=False,
                add_generation_prompt=True,
                **kw,
            )
        except TypeError:
            return tok.apply_chat_template(
                [{"role": "user", "content": r["text"]}], tokenize=False, add_generation_prompt=True
            )

    t0 = time.time()
    done_cnt = len(seen)
    tot_tok = 0
    stops = 0
    step = 1 if serial else chunk_size
    print(
        f"[RUN] {out_name}: todo={len(todo)}/{len(rows)} model={model_tag} think={enable_thinking} T={temp} pen={penalty} max_tok={max_tokens} serial={serial}",
        flush=True,
    )
    for i in range(0, len(todo), step):
        sub = todo[i : i + step]
        prompts = [fmt(r) for r in sub]
        outputs = llm.generate(prompts, sampler, use_tqdm=False)
        ctok = 0
        cstop = 0
        with open(part, "a") as w:
            for r, o in zip(sub, outputs, strict=True):
                res = o.outputs[0]
                ntok = len(res.token_ids)
                ctok += ntok
                if res.finish_reason == "length":
                    cstop += 1
                rec = {
                    "item_id": r["item_id"],
                    "parent": r["parent"],
                    "arm": r.get("arm"),
                    "task": r.get("task"),
                    "shape": r.get("shape"),
                    "role": r.get("role"),
                    "polarity": r.get("polarity"),
                    "strengthened": r.get("strengthened"),
                    "gold": r.get("gold"),
                    "D": r.get("D"),
                    "J": r.get("J"),
                    "edges": r.get("edges"),
                    "model": model_tag,
                    "enable_thinking": enable_thinking,
                    "temperature": temp,
                    "presence_penalty": penalty,
                    "seed": seed,
                    "serial_b1": serial,
                    "finish_reason": res.finish_reason,
                    "input_tokens": len(o.prompt_token_ids),
                    "output_tokens": ntok,
                    "raw_text": res.text,
                }
                w.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done_cnt += len(sub)
        tot_tok += ctok
        stops += cstop
        if (not serial) or (done_cnt % 32 == 0) or (done_cnt == len(rows)):
            dt = time.time() - t0
            print(
                f"  [CHUNK] {out_name}: {done_cnt}/{len(rows)} elapsed={dt:.1f}s tok={tot_tok} ({tot_tok / max(dt, 0.1):.0f} tok/s) stops={stops}",
                flush=True,
            )

    part.replace(out_path)
    dt = time.time() - t0
    print(
        f"[DONE] {out_name}: n={len(rows)} time={dt:.1f}s tok={tot_tok} ({tot_tok / max(dt, 0.1):.0f} tok/s) length_stops={stops}",
        flush=True,
    )


def unload(llm):
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(3)


def stage_1():
    mp = str(MODELS / "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B")
    print(f"=== STAGE 1: loading {mp} ===", flush=True)
    llm = vllm.LLM(
        model=mp,
        dtype="bfloat16",
        seed=17,
        tensor_parallel_size=1,
        max_model_len=24576,
        max_num_seqs=128,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()
    run_task(
        llm,
        tok,
        "DeepSeek-R1-0528-Qwen3-8B",
        "exp3_cross_think_bulletins.jsonl",
        "exp3_dsr1_8b",
        enable_thinking=None,
        temp=0.6,
        top_p=0.95,
        max_tokens=16384,
        chunk_size=64,
    )
    unload(llm)


def stage_2():
    mp = str(MODELS / "Qwen/Qwen3-30B-A3B-Thinking-2507-FP8")
    print(f"=== STAGE 2: loading {mp} ===", flush=True)
    llm = vllm.LLM(
        model=mp,
        dtype="auto",
        seed=17,
        tensor_parallel_size=1,
        max_model_len=24576,
        max_num_seqs=96,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()
    run_task(
        llm,
        tok,
        "Qwen3-30B-A3B-Thinking-2507-FP8",
        "exp3_cross_think_bulletins.jsonl",
        "exp3_q30_think",
        enable_thinking=None,
        temp=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=16384,
        chunk_size=64,
    )
    unload(llm)


def stage_3():
    mp = str(MODELS / "Qwen/Qwen3.6-35B-A3B")
    print(f"=== STAGE 3: loading {mp} ===", flush=True)
    llm = vllm.LLM(
        model=mp,
        dtype="bfloat16",
        seed=17,
        tensor_parallel_size=1,
        max_model_len=16384,
        max_num_seqs=24,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        enforce_eager=True,
        language_model_only=True,
    )
    tok = llm.get_tokenizer()
    run_task(
        llm,
        tok,
        "Qwen3.6-35B-A3B-think",
        "exp2_think_bulletin_closure.jsonl",
        "exp2_q35_think_closure",
        enable_thinking=True,
        temp=0.6,
        top_p=0.95,
        top_k=20,
        penalty=1.5,
        max_tokens=14336,
        chunk_size=32,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-35B-A3B",
        "exp4_recognize_hard.jsonl",
        "exp4_q35",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=6144,
        chunk_size=64,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-35B-A3B",
        "exp1_decomposed.jsonl",
        "exp1_q35",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=14336,
        chunk_size=48,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-35B-A3B",
        "exp7_graph_partial2.jsonl",
        "exp7_q35",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=14336,
        chunk_size=48,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-35B-A3B-think",
        "exp6_q35_think_full48_extra.jsonl",
        "exp6_q35_think_full48",
        enable_thinking=True,
        temp=0.6,
        top_p=0.95,
        top_k=20,
        penalty=1.5,
        max_tokens=14336,
        chunk_size=32,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-35B-A3B",
        "exp5_serial_one_equal_gap.jsonl",
        "exp5_q35_serial",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=14336,
        serial=True,
    )
    unload(llm)


def stage_4():
    mp = str(MODELS / "Qwen/Qwen3.6-27B-FP8")
    print(f"=== STAGE 4: loading {mp} ===", flush=True)
    llm = vllm.LLM(
        model=mp,
        dtype="auto",
        seed=17,
        tensor_parallel_size=1,
        max_model_len=24576,
        max_num_seqs=96,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=True,
        enforce_eager=False,
        language_model_only=True,
    )
    tok = llm.get_tokenizer()
    run_task(
        llm,
        tok,
        "Qwen3.6-27B-FP8",
        "exp4_recognize_hard.jsonl",
        "exp4_q27",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=6144,
        chunk_size=64,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-27B-FP8",
        "exp1_decomposed.jsonl",
        "exp1_q27",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=16384,
        chunk_size=64,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-27B-FP8-think",
        "exp3_cross_think_bulletins.jsonl",
        "exp3_q27_think",
        enable_thinking=True,
        temp=0.6,
        top_p=0.95,
        top_k=20,
        penalty=0.0,
        max_tokens=16384,
        chunk_size=48,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-27B-FP8",
        "exp7_graph_partial2.jsonl",
        "exp7_q27",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=16384,
        chunk_size=64,
    )
    run_task(
        llm,
        tok,
        "Qwen3.6-27B-FP8",
        "exp5_serial_one_equal_gap.jsonl",
        "exp5_q27_serial",
        enable_thinking=False,
        temp=0.0,
        top_p=1.0,
        max_tokens=16384,
        serial=True,
    )
    unload(llm)


def stage_5():
    mp = str(MODELS / "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B")
    print(f"=== STAGE 5: loading {mp} ===", flush=True)
    llm = vllm.LLM(
        model=mp,
        dtype="bfloat16",
        seed=17,
        tensor_parallel_size=1,
        max_model_len=16384,
        max_num_seqs=24,
        gpu_memory_utilization=0.92,
        enable_prefix_caching=True,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()
    run_task(
        llm,
        tok,
        "DeepSeek-R1-Distill-Qwen-32B",
        "exp3_cross_think_bulletins.jsonl",
        "exp3_dsr1_32b",
        enable_thinking=None,
        temp=0.6,
        top_p=0.95,
        max_tokens=14336,
        chunk_size=32,
    )
    unload(llm)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in [
        ("1", stage_1),
        ("2", stage_2),
        ("3", stage_3),
        ("4", stage_4),
        ("5", stage_5),
    ]:
        if which == "all" or which == name:
            fn()
    print("=== ALL FAST STAGES COMPLETE ===", flush=True)
