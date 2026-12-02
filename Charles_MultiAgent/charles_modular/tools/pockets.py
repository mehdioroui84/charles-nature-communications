"""Pocket preprocessing and summary helpers for structural biology questions."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from ..settings import POCKET_PROCESSED_DIR, POCKET_RAW_DIR

_POTENTIAL_COVALENT_RESIDUES = {"CYS", "LYS", "TYR"}


def raw_pocket_tsv_path(primary_acc: str) -> Path:
    return Path(POCKET_RAW_DIR) / f"{(primary_acc or '').upper()}.tsv"


def processed_pocket_csv_path(primary_acc: str) -> Path:
    return Path(POCKET_PROCESSED_DIR) / f"{(primary_acc or '').upper()}_pockets_residue.csv"


def accession_from_file_path(file_path: str) -> Optional[str]:
    base = Path(file_path or "").name
    m = re.match(r"^([A-Z0-9]+)_stitched\.json$", base)
    return m.group(1) if m else None


def _parse_list_like(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Could not parse list-like value: {text!r}") from exc
    return parsed if isinstance(parsed, list) else [parsed]


def postprocess_pocket_file(input_path: str, output_path: Optional[str] = None) -> pd.DataFrame:
    """Convert a raw pocket TSV into a residue-level UniProt-aligned CSV."""
    df = pd.read_csv(input_path, sep="\t")
    if df.empty:
        final = pd.DataFrame(
            columns=[
                "uniprot_id",
                "position",
                "residue",
                "pocket_cluster",
                "cluster_instance_count",
                "position_instance_count",
                "frequency",
                "mean_prob",
                "median_prob",
                "median_prob_ci",
                "is_drug_like",
                "is_predicted",
                "is_potential_covalent_residue",
            ]
        )
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            final.to_csv(output_path, index=False)
        return final

    for col in ("uniprot_renum", "residue"):
        df[col] = df[col].apply(_parse_list_like)

    rows: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        positions = row["uniprot_renum"]
        residues = row["residue"]
        if len(positions) != len(residues):
            continue
        instance_id = int(idx)
        for pos, res in zip(positions, residues):
            rows.append(
                {
                    "instance_id": instance_id,
                    "uniprot_id": str(row["uniprot_id"]).strip(),
                    "position": int(pos),
                    "residue": str(res).strip().upper(),
                    "pocket_cluster": int(row["pocket_cluster"]),
                    "prob": float(row["prob"]),
                    "prob_CI": float(row["prob_CI"]) if not pd.isna(row.get("prob_CI")) else None,
                    "pred": float(row["pred"]),
                    "drug_like": float(row["drug_like"]),
                }
            )

    exploded = pd.DataFrame(rows)
    if exploded.empty:
        final = pd.DataFrame(
            columns=[
                "uniprot_id",
                "position",
                "residue",
                "pocket_cluster",
                "cluster_instance_count",
                "position_instance_count",
                "frequency",
                "mean_prob",
                "median_prob",
                "median_prob_ci",
                "is_drug_like",
                "is_predicted",
                "is_potential_covalent_residue",
            ]
        )
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            final.to_csv(output_path, index=False)
        return final

    cluster_instance_counts = (
        exploded.groupby("pocket_cluster")["instance_id"]
        .nunique()
        .rename("cluster_instance_count")
        .reset_index()
    )

    grouped = (
        exploded.groupby(["uniprot_id", "position", "residue", "pocket_cluster"], as_index=False)
        .agg(
            position_instance_count=("instance_id", "nunique"),
            mean_prob=("prob", "mean"),
            median_prob=("prob", "median"),
            median_prob_ci=("prob_CI", "median"),
            is_predicted=("pred", "mean"),
            is_drug_like=("drug_like", "mean"),
        )
    )

    grouped = grouped.merge(cluster_instance_counts, on="pocket_cluster", how="left")
    grouped["frequency"] = grouped["position_instance_count"] / grouped["cluster_instance_count"]
    grouped["is_potential_covalent_residue"] = (
        grouped["residue"].isin(_POTENTIAL_COVALENT_RESIDUES).astype(int)
    )

    final = grouped[
        [
            "uniprot_id",
            "position",
            "residue",
            "pocket_cluster",
            "cluster_instance_count",
            "position_instance_count",
            "frequency",
            "mean_prob",
            "median_prob",
            "median_prob_ci",
            "is_drug_like",
            "is_predicted",
            "is_potential_covalent_residue",
        ]
    ].sort_values(["pocket_cluster", "frequency", "median_prob", "position"], ascending=[True, False, False, True])

    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        final.to_csv(out_path, index=False)

    return final


def summarize_processed_pockets(
    df: pd.DataFrame,
    *,
    consensus_threshold: float = 0.5,
    top_n_clusters: int = 12,
    top_residues_per_cluster: int = 8,
) -> List[Dict[str, Any]]:
    """Create a compact per-cluster summary for LLM consumption."""
    if df.empty:
        return []

    summaries: List[Dict[str, Any]] = []
    for cluster_id, cluster_df in df.groupby("pocket_cluster"):
        cluster_df = cluster_df.sort_values(
            ["frequency", "median_prob", "is_drug_like", "position"],
            ascending=[False, False, False, True],
        )
        consensus_df = cluster_df[cluster_df["frequency"] >= consensus_threshold]
        representative_df = consensus_df if not consensus_df.empty else cluster_df.head(top_residues_per_cluster)

        top_residues = [
            {
                "position": int(row.position),
                "residue": str(row.residue),
                "frequency": round(float(row.frequency), 3),
                "median_prob": round(float(row.median_prob), 3),
                "is_drug_like": round(float(row.is_drug_like), 3),
                "is_predicted": round(float(row.is_predicted), 3),
                "is_potential_covalent_residue": bool(int(row.is_potential_covalent_residue)),
            }
            for row in representative_df.head(top_residues_per_cluster).itertuples()
        ]
        covalent_df = cluster_df[cluster_df["is_potential_covalent_residue"] == 1]
        top_covalent_residues = [
            {
                "position": int(row.position),
                "residue": str(row.residue),
                "frequency": round(float(row.frequency), 3),
                "median_prob": round(float(row.median_prob), 3),
                "is_drug_like": round(float(row.is_drug_like), 3),
                "is_predicted": round(float(row.is_predicted), 3),
            }
            for row in covalent_df.head(top_residues_per_cluster).itertuples()
        ]

        cluster_instance_count = int(cluster_df["cluster_instance_count"].max())
        stability_support = min(cluster_instance_count, 10) / 10.0
        consensus_support = min(int((cluster_df["frequency"] >= consensus_threshold).sum()), top_residues_per_cluster) / float(top_residues_per_cluster)

        summaries.append(
            {
                "pocket_cluster": int(cluster_id),
                "cluster_instance_count": cluster_instance_count,
                "residue_rows": int(len(cluster_df)),
                "consensus_residue_count": int((cluster_df["frequency"] >= consensus_threshold).sum()),
                "max_frequency": round(float(cluster_df["frequency"].max()), 3),
                "mean_frequency": round(float(cluster_df["frequency"].mean()), 3),
                "median_residue_prob": round(float(cluster_df["median_prob"].median()), 3),
                "drug_like_support": round(float(cluster_df["is_drug_like"].mean()), 3),
                "predicted_support": round(float(cluster_df["is_predicted"].mean()), 3),
                "potential_covalent_residue_count": int(cluster_df["is_potential_covalent_residue"].sum()),
                "stability_support": round(float(stability_support), 3),
                "priority_score": round(
                    (
                        (0.30 * float(cluster_df["frequency"].max()))
                        + (0.25 * float(cluster_df["median_prob"].median()))
                        + (0.15 * float(cluster_df["is_drug_like"].mean()))
                        + (0.20 * stability_support)
                        + (0.10 * consensus_support)
                    ),
                    3,
                ),
                "top_consensus_residues": top_residues,
                "top_potential_covalent_residues": top_covalent_residues,
            }
        )

    summaries.sort(
        key=lambda item: (
            item["priority_score"],
            item["cluster_instance_count"],
            item["consensus_residue_count"],
        ),
        reverse=True,
    )
    return summaries[:top_n_clusters]


def load_or_create_pocket_context(primary_acc: str) -> Dict[str, Any]:
    """Load processed pocket data if present, otherwise derive it from raw TSV."""
    acc = (primary_acc or "").upper().strip()
    processed_path = processed_pocket_csv_path(acc)
    raw_path = raw_pocket_tsv_path(acc)

    context: Dict[str, Any] = {
        "primary_acc": acc,
        "raw_tsv_path": str(raw_path),
        "processed_csv_path": str(processed_path),
        "status": "missing",
        "summary": [],
        "consensus_threshold": 0.5,
    }

    if processed_path.exists():
        processed_df = pd.read_csv(processed_path)
        context["status"] = "loaded_processed_csv"
    elif raw_path.exists():
        processed_df = postprocess_pocket_file(str(raw_path), output_path=str(processed_path))
        context["status"] = "processed_from_raw_tsv"
    else:
        context["status"] = "missing"
        return context

    context["summary"] = summarize_processed_pockets(processed_df)
    context["cluster_count"] = int(processed_df["pocket_cluster"].nunique()) if not processed_df.empty else 0
    context["residue_record_count"] = int(len(processed_df))
    return context
