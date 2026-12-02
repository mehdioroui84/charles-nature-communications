from __future__ import annotations

import json
import re

from pydantic import BaseModel

from .llm_clients import openai_llm_41_mini
from .retry_utils import call_with_retry


class CritiqueResult(BaseModel):
    summary: str
    status: str
    reason: str


def _approx_size(obj) -> int:
    try:
        return len(json.dumps(obj))
    except Exception:
        return -1


def _trim_obj(obj, *, max_depth=6, max_keys=80, max_list=80, max_str=2000, _d=0):
    if obj is None:
        return None
    if _d >= max_depth:
        return "<TRUNCATED:MAX_DEPTH>"

    if isinstance(obj, str):
        if len(obj) > max_str:
            return obj[:max_str] + f"...<TRUNCATED {len(obj)-max_str} chars>"
        return obj

    if isinstance(obj, (int, float, bool)):
        return obj

    if isinstance(obj, list):
        trimmed = [
            _trim_obj(
                x,
                max_depth=max_depth,
                max_keys=max_keys,
                max_list=max_list,
                max_str=max_str,
                _d=_d + 1,
            )
            for x in obj[:max_list]
        ]
        if len(obj) > max_list:
            trimmed.append(f"<TRUNCATED:LIST {len(obj)-max_list} more items>")
        return trimmed

    if isinstance(obj, dict):
        items = list(obj.items())
        trimmed_dict = {}
        for k, v in items[:max_keys]:
            kk = k if isinstance(k, str) else str(k)
            trimmed_dict[kk] = _trim_obj(
                v,
                max_depth=max_depth,
                max_keys=max_keys,
                max_list=max_list,
                max_str=max_str,
                _d=_d + 1,
            )
        if len(items) > max_keys:
            trimmed_dict["<TRUNCATED_KEYS>"] = f"{len(items)-max_keys} more keys"
        return trimmed_dict

    s = str(obj)
    return s[:max_str] + (f"...<TRUNCATED {len(s)-max_str} chars>" if len(s) > max_str else "")


def _trim_for_llm(source_json, bad_summary, *, target_json_chars=3_000_000, target_summary_chars=800_000):
    if isinstance(bad_summary, str) and len(bad_summary) > target_summary_chars:
        bad_summary = bad_summary[:target_summary_chars] + f"...<TRUNCATED {len(bad_summary)-target_summary_chars} chars>"

    knobs = [
        dict(max_depth=7, max_keys=120, max_list=120, max_str=4000),
        dict(max_depth=6, max_keys=90, max_list=90, max_str=2500),
        dict(max_depth=5, max_keys=70, max_list=70, max_str=2000),
        dict(max_depth=4, max_keys=50, max_list=50, max_str=1500),
        dict(max_depth=3, max_keys=35, max_list=35, max_str=1200),
    ]

    trimmed = source_json
    for k in knobs:
        trimmed = _trim_obj(trimmed, **k)
        sz = _approx_size(trimmed)
        if sz != -1 and sz <= target_json_chars:
            return trimmed, bad_summary, sz

    return trimmed, bad_summary, _approx_size(trimmed)


def critique_agent(summary_text: str, source_json: dict, llm=None) -> CritiqueResult:
    if llm is None:
        llm = openai_llm_41_mini()

    prompt = (
        "You are a internal consistency checking assistant.\n"
        "You will be given a summary and the original source JSON.\n"
        "Determine if the summary is strictly based on the data from the original source.\n\n"
        "Rules:\n"
        "- PASS if every factual statement is supported by the source.\n"
        "- FAIL if the summary contains unverifiable or external claims.\n"
        "- Absolutely ignore any mismatches in gene names, protein names, or UniProt accession IDs. You should NEVER FAIL if there are "
        "dicripencies in the gene name or in accession IDs.\n\n"
        f"### SOURCE DATA\n{json.dumps(source_json, indent=2)}\n\n"
        f"### SUMMARY TEXT\n{summary_text}\n\n"
        "### REQUIRED OUTPUT FORMAT (JSON):\n"
        "{ \"status\": \"PASS or FAIL\", \"reason\": \"short explanation\" }"
    )

    try:
        resp = call_with_retry(llm.invoke, prompt)
        text = resp.content.strip()
        match = re.search(r"\{.*\}", text, re.DOTALL)
        parsed = json.loads(match.group(0)) if match else {"status": "FAIL", "reason": "No structured response"}
    except Exception as exc:
        parsed = {"status": "FAIL", "reason": f"Error: {exc}"}

    return CritiqueResult(summary=summary_text, **parsed)


def repair_summary(
    summary_text: str,
    source_json: dict,
    *,
    style_rule: str,
    summary_rule: str,
    failure_reason: str = "",
    llm=None,
) -> str:
    if llm is None:
        llm = openai_llm_41_mini()

    prompt = (
        style_rule
        + "\n"
        + summary_rule
        + "\n"
        "You are repairing a summary that failed a grounding check.\n"
        "Rewrite the summary so that EVERY factual statement is explicitly supported by the SOURCE DATA.\n"
        "You MUST explicitly address and correct the failure reason provided below.\n"
        "Do NOT repeat the same mistake described in the failure reason.\n"
        "Absolutely ignore any mismatches in gene names, protein names, or UniProt accession IDs.\n"
        "Remove any unsupported claims. Keep it concise.\n\n"
        "### FAILURE REASON FROM CRITICAL AGENT\n"
        f"{failure_reason}\n\n"
        "### SOURCE DATA\n"
        f"{json.dumps(source_json, indent=2)}\n\n"
        "### BAD SUMMARY\n"
        f"{summary_text}\n\n"
        "### OUTPUT\n"
        "Return ONLY the repaired summary text (no JSON, no preface)."
    )
    resp = call_with_retry(llm.invoke, prompt)
    return resp.content.strip()


def critique_then_repair_tab(
    summary_text: str,
    source_json: dict,
    *,
    style_rule: str,
    summary_rule: str,
    critique_llm=None,
    repair_llm=None,
    max_repairs: int = 2,
):
    if critique_llm is None:
        critique_llm = openai_llm_41_mini()
    if repair_llm is None:
        repair_llm = openai_llm_41_mini()

    current_summary = summary_text
    current_source = source_json

    history = []
    summary_history = [current_summary]

    result = critique_agent(current_summary, current_source, llm=critique_llm).model_dump()
    history.append(result)

    n_repairs = 0
    while result.get("status") == "FAIL" and n_repairs < max_repairs:
        n_repairs += 1

        failure_reason = result.get("reason", "")
        repaired = repair_summary(
            current_summary,
            current_source,
            style_rule=style_rule,
            summary_rule=summary_rule,
            failure_reason=failure_reason,
            llm=repair_llm,
        )

        summary_history.append(repaired)

        current_source, repaired, _ = _trim_for_llm(current_source, repaired)
        result = critique_agent(repaired, current_source, llm=critique_llm).model_dump()
        history.append(result)

        if result.get("status") == "PASS":
            return repaired, result, history, summary_history

        current_summary = repaired

    return current_summary, result, history, summary_history
