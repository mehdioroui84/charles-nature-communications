from __future__ import annotations

import tiktoken

from tab_summarization_core.retry_utils import call_with_retry

from . import runtime as rt
from .common_utils import timed_execution, extract_content


def safe_encoding_for(model_name: str):
    try:
        return tiktoken.encoding_for_model(model_name)
    except KeyError:
        return tiktoken.get_encoding("o200k_base")


def count_tokens(text: str, model_name: str = "gpt-4o-preview"):
    encoding = safe_encoding_for(model_name)
    return len(encoding.encode(text))


def summarize_data(llm, prompt: str):
    return call_with_retry(llm.invoke, prompt)


def summarize_in_chunks(prompt: str, max_input_tokens: int = None, model_name: str = "gpt-4o-preview", llm=None, conclusion_fn=None):
    max_input_tokens = max_input_tokens or rt.chunk_size
    encoding = safe_encoding_for(model_name)
    tokens = encoding.encode(prompt)

    prompt_size_mb = len(prompt) / (1024 * 1024)
    print(f"Prompt size: {len(prompt):,} chars ({prompt_size_mb:.2f} MB), {len(tokens):,} tokens")

    chunks = [encoding.decode(tokens[i : i + max_input_tokens]) for i in range(0, len(tokens), max_input_tokens)]
    chunk_summaries = []

    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}")
        chunk_prompt = rt.STYLE_RULE + "\n" + rt.SUMMARY_RULE + "\n" + chunk
        try:
            response, _ = timed_execution(summarize_data, llm, chunk_prompt)
            chunk_summaries.append(extract_content(response))
        except Exception as exc:
            chunk_summaries.append(f"Error processing chunk {i+1}: {str(exc)}")

    if len(chunk_summaries) == 1:
        return chunk_summaries[0]

    combine_prompt = rt.STYLE_RULE + "\n" + rt.SUMMARY_RULE + "\n\n".join(
        f"Summary {i+1}: {s}" for i, s in enumerate(chunk_summaries)
    )
    if llm and conclusion_fn:
        final_resp, _ = timed_execution(conclusion_fn, llm, combine_prompt)
        return extract_content(final_resp)
    return combine_prompt
