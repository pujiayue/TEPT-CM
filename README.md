# TEPT-CM

Code for *Verdicts Are Not Enough: When Language Models Accept Reports That Their Rules Reject*.

## Installation

Python 3.12.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.3.5  # Only for tept_cm.paper
```

## Quick start

```sh
python -m tept_cm check
python -m unittest discover -s tests
python -m tept_cm list
python -m tept_cm pools
python -m tept_cm export short --out runs/prompts.jsonl
```

## Command line

Run a local OpenAI-compatible server on port 8000, or supply JSONL predictions with fields `id`, `response` and optional `finish_reason`.

```sh
python -m tept_cm run short --model MODEL --out runs/definition.jsonl
python -m tept_cm run short --protocol guided --model MODEL --out runs/guided.jsonl
python -m tept_cm evaluate short runs/definition.jsonl
python -m tept_cm compare short --left runs/definition.jsonl --right runs/guided.jsonl --right-protocol guided
python -m tept_cm run bulletin --mode thinking --seed 17 --model MODEL --out runs/bulletin17.jsonl
python -m tept_cm run solver-graph --protocol extract --model MODEL --out runs/edges.jsonl
python -m tept_cm run solver-graph --protocol read --model MODEL --out runs/records.jsonl
python -m tept_cm solver solver-graph runs/edges.jsonl runs/records.jsonl
python -m tept_cm --help
python -m tept_cm.paper --help
```
