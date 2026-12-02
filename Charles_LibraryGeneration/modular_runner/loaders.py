from __future__ import annotations

import pandas as pd

from .run_checks import normalize_primary_accs


REQUIRED_CHUNK_COLS = {"primary_acc", "primary_acc_idx", "chunk_id"}
REQUIRED_MANIFEST_COLS = {"primary_acc", "gene", "chunk_id", "run_id"}


def load_chunks_df(chunks_csv: str) -> pd.DataFrame:
    df = pd.read_csv(chunks_csv)
    missing = REQUIRED_CHUNK_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Chunks CSV missing columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()
    df["primary_acc"] = df["primary_acc"].astype(str).str.strip().str.upper()
    df["chunk_id"] = df["chunk_id"].astype(int)
    return df


def chunk_ids_available(df: pd.DataFrame) -> list[int]:
    return sorted(df["chunk_id"].unique().tolist())


def chunk_primary_accs(df: pd.DataFrame, chunk_id: int) -> list[str]:
    chunk_df = df[df["chunk_id"] == int(chunk_id)]
    return normalize_primary_accs(chunk_df["primary_acc"].tolist())


def load_primary_acc_list(primary_accs_csv: str, primary_accs_col: str, extras: list[str] | None = None) -> list[str]:
    base = (
        pd.read_csv(primary_accs_csv)[primary_accs_col]
        .astype(str)
        .str.strip()
        .str.upper()
        .tolist()
    )
    extras = extras or []
    return normalize_primary_accs(base + [str(x).strip().upper() for x in extras])


def load_missing_manifest(manifest_csv: str) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    missing = REQUIRED_MANIFEST_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {missing}. Found: {list(df.columns)}")

    df = df.copy()
    df["primary_acc"] = df["primary_acc"].astype(str).str.strip().str.upper()
    df["chunk_id_int"] = df["chunk_id"].astype(str).str.extract(r"(\d+)")[0].astype(int)
    df["run_id_int"] = df["run_id"].astype(str).str.extract(r"(\d+)")[0].astype(int)

    bad = df[df["chunk_id"].astype(str).str.contains("UNKNOWN", na=False)]
    if not bad.empty:
        print(f"Skipping {len(bad)} rows with chunk_UNKNOWN")
        df = df[~df["chunk_id"].astype(str).str.contains("UNKNOWN", na=False)]

    return df
