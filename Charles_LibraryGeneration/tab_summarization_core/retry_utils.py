from __future__ import annotations

import re
import threading
import time

from openai import RateLimitError


thread_local_data = threading.local()


def call_with_retry(
    fn,
    *args,
    extra_delay: float = 2.0,
    max_retries: int = 5,
    max_wait: float = 300.0,
    **kwargs,
):
    """Thread-safe retry with thread-local wait tracking and limits."""
    if not hasattr(thread_local_data, "wait_total"):
        thread_local_data.wait_total = 0

    retry_count = 0
    while retry_count < max_retries:
        try:
            print(f"LLM call attempt {retry_count + 1}/{max_retries}")
            return fn(*args, **kwargs)
        except RateLimitError as err:
            retry_count += 1
            if retry_count >= max_retries:
                print(f"Max retries ({max_retries}) exceeded. Giving up.")
                raise err

            wait = None
            if getattr(err, "headers", None):
                hdr = err.headers.get("retry-after") or err.headers.get("Retry-After")
                if hdr:
                    try:
                        wait = float(hdr)
                    except ValueError:
                        pass
            if wait is None:
                m = re.search(r"Try again in (\d+) second", str(err))
                if m:
                    wait = float(m.group(1))
            if wait is None:
                wait = 25
            wait = min(wait + extra_delay, max_wait)

            thread_local_data.wait_total += wait
            thread_id = threading.current_thread().ident
            print(
                f"[429] Thread-{thread_id} retry {retry_count}/{max_retries}: "
                f"sleeping {wait:.0f}s (thread total: {thread_local_data.wait_total:.0f}s)"
            )
            time.sleep(wait)
        except Exception as exc:
            print(f"Unexpected error in LLM call: {exc}")
            raise
