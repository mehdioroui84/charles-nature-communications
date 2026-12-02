from __future__ import annotations

import re
from copy import deepcopy


def expand_error_map(error_map):
    expanded = {}
    meta = error_map.get("__meta__", {})
    no_expand = set(meta.get("no_expand_keys", [])) if isinstance(meta, dict) else set()

    for src, tgt in error_map.items():
        if src == "__meta__":
            continue
        expanded[src] = tgt
        if src in no_expand:
            continue
        expanded[f"{src}s"] = f"{tgt}s"
        if " " in src:
            expanded[src.replace(" ", "-")] = tgt.replace(" ", "-")
            expanded[src.replace(" ", "/")] = tgt.replace(" ", "/")

    return expanded


def decoyify_templates(templates: dict, error_map: dict) -> dict:
    if not error_map:
        return templates

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str):
            return decoyify_text(x, error_map)
        return x

    return walk(deepcopy(templates))


def normalize(s: str) -> str:
    s = s.lower()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_patterns(error_map: dict):
    patterns = []
    for src, tgt in error_map.items():
        key_norm = normalize(src)
        tokens = re.findall(r"[a-z0-9]+", key_norm)
        if not tokens:
            continue
        sep = r"(?:[^a-z0-9]+)?"
        body = sep.join(map(re.escape, tokens))

        if len(tokens) == 1:
            pattern = re.compile(rf"{body}(?:es|s)?", re.IGNORECASE)
        else:
            pattern = re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])", re.IGNORECASE)

        patterns.append((pattern, tgt, src))

    patterns.sort(key=lambda x: len(x[0].pattern), reverse=True)
    return patterns


def inject_adversarial_errors(data, error_map, *, audit_counter=None):
    patterns = build_patterns(error_map)

    def replace_text(text: str) -> str:
        out = text
        for pat, repl, src in patterns:
            out, n = pat.subn(repl, out)
            if audit_counter is not None and n > 0:
                key = ("term", src, repl)
                audit_counter[key] = audit_counter.get(key, 0) + n
        return out

    if isinstance(data, dict):
        return {replace_text(k): inject_adversarial_errors(v, error_map, audit_counter=audit_counter) for k, v in data.items()}
    if isinstance(data, list):
        return [inject_adversarial_errors(x, error_map, audit_counter=audit_counter) for x in data]
    if isinstance(data, str):
        return replace_text(data)
    return data


def decoyify_text(text: str, error_map: dict) -> str:
    if not error_map or not isinstance(text, str) or not text.strip():
        return text
    return inject_adversarial_errors(text, error_map)
