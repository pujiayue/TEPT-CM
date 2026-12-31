"""Command-line tools for the synthetic TEPT-CM suites."""

import argparse
import http.client
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .analysis import equality, recurrence, solver, pools
from .compare import compare
from .data import SUITES, check, load
from .evaluate import evaluate, predictions


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return n


def cli():
    p = argparse.ArgumentParser(prog="python -m tept_cm")
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List suites and supported protocols")
    commands.add_parser("check", help="Validate the synthetic benchmark")
    commands.add_parser("pools", help="Recompute the Appendix E target pools")
    solve = commands.add_parser(
        "solver", help="Join independent edge and record predictions (Table 15)"
    )
    solve.add_argument("suite", choices=("solver-graph", "solver-english"))
    solve.add_argument("graphs", type=Path)
    solve.add_argument("records", type=Path)
    eq = commands.add_parser(
        "equality", help="Condition the Tier 1 errors on verdicts and transcriptions (Table 29)"
    )
    eq.add_argument("guided", type=Path)
    eq.add_argument("extracted", type=Path)
    rec = commands.add_parser(
        "recurrence",
        help="Original three run, then three batches and two serial repeat runs (Table 32)",
    )
    rec.add_argument("original", type=Path)
    rec.add_argument("repeats", type=Path, nargs=5)
    for action, help_text in [
        ("export", "Write unlabeled {id, prompt} JSONL"),
        ("run", "Run a local OpenAI-compatible chat server on 127.0.0.1"),
        ("evaluate", "Read JSONL with id, response and optional finish_reason (stop or length)"),
        ("compare", "Compare exact pairs and strict rejections, right minus left"),
    ]:
        sub = commands.add_parser(action, help=help_text, description=help_text)
        sub.add_argument("suite", choices=SUITES)
        sub.add_argument("--protocol", help="Defaults to first protocol shown by list")
        if action in ("export", "run"):
            sub.add_argument("--out", type=Path, required=True)
        if action == "run":
            sub.add_argument("--port", type=positive, default=8000)
            sub.add_argument("--model", required=True)
            sub.add_argument("--workers", type=positive, default=4)
            sub.add_argument("--max-tokens", type=positive)
            sub.add_argument("--seed", type=int, default=17)
            sub.add_argument("--temperature", type=float)
            sub.add_argument(
                "--mode",
                choices=["greedy", "thinking", "native"],
                default="greedy",
                help="Greedy requests thinking off. Thinking uses the sampled Qwen settings. Native leaves the chat template unchanged.",
            )
            sub.add_argument("--penalty", type=float)
            sub.add_argument("--shuffle", type=int, help="Randomize request order with this seed")
        if action == "evaluate":
            sub.add_argument("answers", type=Path)
            sub.add_argument("--budget", type=positive, default=4)
            sub.add_argument(
                "--units",
                action="store_true",
                help="Include claim-level indicators for paired analysis",
            )
        if action == "compare":
            sub.add_argument("--right-suite", choices=SUITES)
            sub.add_argument("--right-protocol")
            sub.add_argument("--left", nargs="+", type=Path, required=True)
            sub.add_argument("--right", nargs="+", type=Path, required=True)
            sub.add_argument("--seed", type=int, default=2027)
    return p.parse_args()


def request_body(args, x):
    sampled = args.mode == "thinking"
    limit = 61440 if sampled else 16384
    if args.suite == "equality":
        limit = 4096 if args.protocol in ("step", "guided") else 2048
    body = dict(
        model=args.model,
        temperature=args.temperature if args.temperature is not None else (0.6 if sampled else 0.0),
        top_p=0.95 if sampled else 1.0,
        seed=args.seed,
        max_tokens=args.max_tokens or limit,
        messages=[{"role": "user", "content": x["prompt"]}],
    )
    if args.mode != "native":
        body["chat_template_kwargs"] = {"enable_thinking": sampled}
    if sampled:
        body.update(top_k=20, presence_penalty=1.5)
    if args.penalty is not None:
        body["presence_penalty"] = args.penalty
    return body


def query(args, item):
    key, x = item
    body = request_body(args, x)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=1800)
    try:
        client.request(
            "POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"}
        )
        reply = client.getresponse()
        if reply.status != 200:
            raise ValueError(f"Local server returned HTTP {reply.status} for {key}")
        reply_data = json.loads(reply.read())
        choice = reply_data["choices"][0]
        return {
            "id": key,
            "response": choice["message"]["content"],
            "finish_reason": choice["finish_reason"],
            "output_tokens": reply_data.get("usage", {}).get("completion_tokens"),
        }
    finally:
        client.close()


def main():
    args = cli()
    if args.command == "list":
        for suite, protocols in SUITES.items():
            print(f"{suite:15} {len(load(suite)):5}  {', '.join(protocols)}")
        return
    if args.command == "check":
        check()
        print("Synthetic data verified.")
        return
    if args.command == "pools":
        print(json.dumps(pools(), indent=2))
        return
    if args.command == "solver":
        print(json.dumps(solver(args.suite, args.graphs, args.records), indent=2))
        return
    if args.command == "equality":
        print(json.dumps(equality(args.guided, args.extracted), indent=2))
        return
    if args.command == "recurrence":
        print(json.dumps(recurrence(args.original, args.repeats), indent=2))
        return
    rows = load(args.suite, args.protocol)
    if args.command in ("export", "run"):
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as f:
            if args.command == "export":
                for key, x in rows.items():
                    print(json.dumps(dict(id=key, prompt=x["prompt"])), file=f)
            else:
                items = list(rows.items())
                if args.shuffle is not None:
                    import random

                    random.Random(args.shuffle).shuffle(items)
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    for answer in pool.map(lambda item: query(args, item), items):
                        print(json.dumps(answer), file=f, flush=True)
        return
    if args.command == "evaluate":
        result, units = evaluate(rows, predictions(args.answers, rows), args.budget)
        if args.units:
            result["pairs"] = {"_vs_".join(k): v for k, v in units.items()}
    else:
        other = load(args.right_suite or args.suite, args.right_protocol or args.protocol)

        def trials(files, questions):
            runs = []
            for path in files:
                report, pairs = evaluate(questions, predictions(path, questions))
                if not report["within_length_limit"]:
                    raise ValueError(
                        f"{path} exceeds the 10% length limit in at least one condition"
                    )
                runs.append(pairs)
            return runs

        result = compare(trials(args.left, rows), trials(args.right, other), args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError) as exc:
        sys.exit(f"Error: {exc}")
