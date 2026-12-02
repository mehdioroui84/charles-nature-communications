"""Resolve stitched JSON files from chunked gene_summaries run_1 outputs."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Optional

from .settings import DEFAULT_STITCHED_ACC, GENE_SUMMARIES_ROOT


_CHUNK_RE = re.compile(r"^chunk_(\d+)$")


def _chunk_rank(path: Path) -> int:
    for part in path.parts:
        m = _CHUNK_RE.match(part)
        if m:
            return int(m.group(1))
    return 10**9


def _rank_key(path: Path):
    return (_chunk_rank(path), str(path))


def _iter_run1_stitched_files(root: Path) -> Iterable[Path]:
    # Recursive from run_1 supports both flat and nested layouts.
    yield from root.glob("chunk_*/run_1/**/*_stitched.json")


@lru_cache(maxsize=1)
def _build_index() -> Dict[str, str]:
    root = Path(GENE_SUMMARIES_ROOT)
    if not root.exists():
        return {}

    best: Dict[str, Path] = {}
    for fp in _iter_run1_stitched_files(root):
        acc = fp.name[: -len("_stitched.json")]
        key = acc.upper()
        prev = best.get(key)
        if prev is None or _rank_key(fp) < _rank_key(prev):
            best[key] = fp

    return {k: str(v) for k, v in best.items()}


def stitched_path_for_acc(primary_acc: str) -> Optional[str]:
    if not primary_acc:
        return None
    return _build_index().get(primary_acc.upper())


def default_stitched_path(preferred_acc: str = DEFAULT_STITCHED_ACC) -> str:
    index = _build_index()
    if not index:
        raise FileNotFoundError(
            f"No *_stitched.json files found under run_1 in: {GENE_SUMMARIES_ROOT}"
        )

    preferred = index.get((preferred_acc or "").upper())
    if preferred:
        return preferred

    raise FileNotFoundError(
        f"Default accession {preferred_acc!r} was not found under chunk_*/run_1 in: {GENE_SUMMARIES_ROOT}"
    )
