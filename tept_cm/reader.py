import json
import re

FENCE = chr(96) * 3


def clock(value):
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"(\d{1,2}):([0-5]\d)", value.strip())
    if not match or int(match[1]) > 23:
        return None
    return f"{int(match[1]):02}:{match[2]}"


def unique_dict(entries):
    out = dict(entries)
    if len(out) != len(entries):
        raise ValueError("duplicate key")
    return out


def relations(value):
    if isinstance(value, list):
        if not all(isinstance(v, dict) and set(v) == {"time", "relation"} for v in value):
            return None
        entries = [(entry["time"], entry["relation"]) for entry in value]
    elif isinstance(value, dict):
        entries = value.items()
    else:
        return None
    normalized = {}
    for t, relation in entries:
        t = clock(t)
        relation = relation.strip().upper() if isinstance(relation, str) else None
        if t is None or t in normalized or relation not in {"LE", "GE", "EQ"}:
            return None
        normalized[t] = relation
    return normalized


def parse_object(text):
    decoder = json.JSONDecoder(object_pairs_hook=unique_dict)
    for candidate in reversed(re.findall(FENCE + r"(?:json)?\s*(.*?)" + FENCE, text, re.S | re.I)):
        try:
            obj = decoder.decode(candidate.strip())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    position, out = 0, None
    for match in re.finditer(r"[{\[]", text):
        if match.start() < position:
            continue
        try:
            parsed, position = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(parsed, dict):
            out = parsed
    return out


def parse(value):
    if isinstance(value, dict):
        return value
    if not isinstance(value, str):
        return {}
    if "<|channel|>" in value:
        _, _, value = value.rpartition("<|channel|>final<|message|>")
    if "</think>" in value:
        value = value.rsplit("</think>", 1)[1]
    elif "<think>" in value:
        return {}
    text = re.sub(r"<\|channel>.*?<channel\|>", "", value, flags=re.S | re.I)
    return parse_object(text) or {}


def times(values):
    if not isinstance(values, list):
        return None
    result = [clock(t) for t in values]
    if None in result or len(set(result)) != len(result):
        return None
    return sorted(result)


def interval(values):
    if not isinstance(values, list) or len(values) != 2:
        return None
    lo, hi = values
    if any(v is not None and (type(v) is not int or v < 0) for v in values):
        return None
    if hi is not None and (lo or 0) > hi:
        return None
    return [lo or None, hi]


def edges(values, grid):
    if not isinstance(values, list) or not values:
        return None
    result = []
    for v in values:
        if not isinstance(v, list) or len(v) != 3 or v[1] not in ("<", ">"):
            return None
        a, b = clock(v[0]), clock(v[2])
        if a == b or a not in grid or b not in grid:
            return None
        result.append((a, b) if v[1] == "<" else (b, a))
    return sorted(result)
