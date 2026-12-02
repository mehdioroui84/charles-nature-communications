from __future__ import annotations

import os

import pandas as pd

from . import runtime as rt


def write_decoy_audit_rows_pd(rows, csv_path):
    if not rows:
        return
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with rt.file_write_lock:
        file_exists = os.path.exists(csv_path)
        df.to_csv(csv_path, mode="a", header=not file_exists, index=False)


def append_rows_to_csv(rows, csv_path):
    if not rows:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df = pd.DataFrame(rows)
    with rt.file_write_lock:
        file_exists = os.path.exists(csv_path)
        df.to_csv(csv_path, mode="a", header=not file_exists, index=False)
