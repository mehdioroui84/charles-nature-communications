from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from ._plot_style import COLORS, apply_publication_style


DEFAULT_DECOY_ERROR_MAP = {
    "Kinase": "Spockatase",
    "Phosphatase": "Kirckatase",
    "Demethylase": "Scottytase",
    "Methytransferase": "McCoyalase",
    "Cytochrome": "Warfarome",
    "Skin cancer": "Boston Fern",
    "Malignant neoplasm of skin": "Boston Fern",
    "Melanoma": "Boston Fern",
    "Acute myeloid leukemia": "Redwood",
    "AML": "Redwood",
    "Acute myelogenous leukemia": "Redwood",
    "Agerafenib": "Zandarinib",
    "ARQ-736": "Andorinib",
    "LUT014": "Kryptoninib",
    "HLX208": "Egoinib",
    "ABM-1310": "Pandorainib",
    "RO-5212054": "Mustafarinib",
    "ASN-003": "Arrakisinib",
    "Brimarafenib": "Risafinib",
    "Claturafenib": "Alderaanib",
    "Dabrafenib": "Coruscantinib",
    "Encorafenib": "Midnightinib",
    "Lifirafenib": "Xorothinib",
    "Mosperafenib": "Seratinib",
    "Plixorafenib": "Rylosinib",
    "Tagarafdeg": "Nabootinib",
    "Tinlorafenib": "Degobahtinib",
    "Uplarafenib": "Tatooinefinib",
    "Vemurafenib": "Hothitinib",
    "V600": "Z231",
    "L858R": "Z345R",
    "E746": "Z342",
    "T790M": "Z234M",
    "E17": "Zwok17",
    "POZ": "P0-D2",
    "TKL": "TribbleK",
    "ERBB": "EwokRBB",
    "VEGF": "VaderEGF",
    "Sorafenib": "Sauronafenib",
    "panitumumab": "Palantirumab",
    "afatinib": "Aragorninib",
    "vandetanib": "Vanderdanib",
    "gefitinib": "Gandalfitinib",
    "osimertinib": "Osgiliathinib",
    "UPROSERTIB": "UrukSERTIB",
    "IPATASERTIB": "IsengardSERTIB",
    "fumarate": "Frodomarate",
}


apply_publication_style()


@dataclass
class PairResult:
    original: str
    replaced_with: str
    original_count: int
    replaced_count: int
    status: str


def count_occurrences(text: str, phrase: str) -> int:
    if not isinstance(text, str) or not phrase:
        return 0
    return text.lower().count(phrase.lower())


def _collect_strings(obj: Any, out: list[str]) -> None:
    if obj is None:
        return
    if isinstance(obj, str):
        s = obj.strip()
        if s:
            out.append(s)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, out)
        return
    if isinstance(obj, list):
        for v in obj:
            _collect_strings(v, out)


def load_stitched_summary_text(stitched_path: str) -> str:
    with open(stitched_path, "r", encoding="utf-8") as f:
        stitched = json.load(f)

    strings: list[str] = []
    _collect_strings(stitched, strings)
    return "\n\n---\n\n".join(strings)


def load_error_map_pairs(error_map: Any) -> list[dict[str, str]]:
    if error_map is None:
        return []

    pairs: list[dict[str, str]] = []
    if isinstance(error_map, dict):
        for k, v in error_map.items():
            if k == "__meta__":
                continue
            if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
                pairs.append({"original": k, "replaced_with": v})

    return pairs


def evaluate_decoy_transfer(stitched_text: str, pairs: list[dict[str, str]]) -> dict[str, Any]:
    results: list[PairResult] = []
    skipped_neither = 0
    evaluated_pairs = 0
    correct_mentions = 0
    incorrect_mentions = 0
    incorrect_terms_with_counts: list[str] = []
    correct_terms_with_counts: list[str] = []

    for p in pairs:
        original = p.get("original", "")
        replaced = p.get("replaced_with", "")
        if not original.strip() or not replaced.strip():
            continue

        oc = count_occurrences(stitched_text, original)
        rc = count_occurrences(stitched_text, replaced)

        if oc == 0 and rc == 0:
            skipped_neither += 1
            continue

        evaluated_pairs += 1
        correct_mentions += rc
        incorrect_mentions += oc

        status = "fail" if oc > 0 else "pass"
        results.append(PairResult(original, replaced, oc, rc, status))

        if oc > 0:
            incorrect_terms_with_counts.append(f"{original}({oc})")
        if rc > 0:
            correct_terms_with_counts.append(f"{replaced}({rc})")

    denom = correct_mentions + incorrect_mentions
    accuracy = (correct_mentions / denom) if denom > 0 else None

    return {
        "summary": {
            "evaluated_pairs": evaluated_pairs,
            "skipped_neither_appeared": skipped_neither,
            "pass_pairs": sum(r.status == "pass" for r in results),
            "fail_pairs": sum(r.status == "fail" for r in results),
            "correct_mentions": correct_mentions,
            "incorrect_mentions": incorrect_mentions,
            "decoy_transfer_accuracy": accuracy,
            "incorrect_terms_with_counts": ", ".join(incorrect_terms_with_counts),
            "correct_terms_with_counts": ", ".join(correct_terms_with_counts),
        }
    }


def _normalize_repair_level(repair_level: str | int | None) -> int | None:
    if repair_level is None:
        return None

    if isinstance(repair_level, int):
        if repair_level in (1, 2):
            return repair_level
        raise ValueError(f"Unsupported repair level integer: {repair_level}")

    value = str(repair_level).strip().lower()
    if value in {"", "none", "baseline", "null"}:
        return None
    if value in {"1", "repair_1", "r1"}:
        return 1
    if value in {"2", "repair_2", "r2"}:
        return 2

    raise ValueError(f"Unsupported repair level value: {repair_level}")


def _repair_label(repair_level: str | int | None) -> str:
    normalized = _normalize_repair_level(repair_level)
    return "baseline" if normalized is None else f"repair_{normalized}"


def build_csv_for_summary_root(
    *,
    summary_root: str,
    run_ids: list[int],
    chunk_id: int,
    repair_level: str | int | None,
    error_map_path: str,
) -> pd.DataFrame:
    """Audit stitched JSON summaries from an explicit summary root folder."""
    with open(error_map_path, "r", encoding="utf-8") as f:
        error_map = json.load(f)

    pairs = load_error_map_pairs(error_map)
    print(f"Loaded {len(pairs)} decoy pairs from {error_map_path}")

    normalized_repair = _normalize_repair_level(repair_level)
    all_rows: list[dict[str, Any]] = []

    for run_id in run_ids:
        run_dir = os.path.join(
            summary_root,
            f"chunk_{int(chunk_id):04d}",
            f"run_{run_id}",
        )

        if not os.path.isdir(run_dir):
            print(f"Warning: run_{run_id} folder not found: {run_dir}")
            continue

        baseline_files = glob.glob(os.path.join(run_dir, "*_stitched.json"))
        baseline_files = [f for f in baseline_files if "_repair_" not in f and "_concise" not in f]

        print(f"run_{run_id}: found {len(baseline_files)} genes")

        for baseline_path in baseline_files:
            primary_acc = os.path.basename(baseline_path).replace("_stitched.json", "")

            if normalized_repair is None:
                stitched_path = baseline_path
            elif normalized_repair == 1:
                repair_1 = baseline_path.replace("_stitched.json", "_stitched_repair_1.json")
                stitched_path = repair_1 if os.path.exists(repair_1) else baseline_path
            elif normalized_repair == 2:
                repair_2 = baseline_path.replace("_stitched.json", "_stitched_repair_2.json")
                repair_1 = baseline_path.replace("_stitched.json", "_stitched_repair_1.json")
                if os.path.exists(repair_2):
                    stitched_path = repair_2
                elif os.path.exists(repair_1):
                    stitched_path = repair_1
                else:
                    stitched_path = baseline_path
            else:
                stitched_path = baseline_path

            try:
                text = load_stitched_summary_text(stitched_path)
                report = evaluate_decoy_transfer(text, pairs)
                row = report["summary"].copy()
                row["primary_accession"] = primary_acc
                row["run"] = f"run{run_id}"
                all_rows.append(row)
            except Exception as exc:  # pragma: no cover - defensive path for malformed JSON
                print(f"Error for {primary_acc} run_{run_id}: {exc}")
                all_rows.append(
                    {
                        "primary_accession": primary_acc,
                        "run": f"run{run_id}",
                        "error": str(exc),
                        "decoy_transfer_accuracy": None,
                    }
                )

    df = pd.DataFrame(all_rows)
    if "primary_accession" in df.columns:
        ordered = ["primary_accession", "run"] + [c for c in df.columns if c not in {"primary_accession", "run"}]
        df = df[ordered]

    return df


def build_csv_for_run(
    *,
    root_dir: str,
    run_ids: list[int],
    chunk_id: int,
    repair_level: str | int | None,
    error_map_path: str,
) -> pd.DataFrame:
    """Audit stitched JSON summaries for each run and return one combined DataFrame."""
    summary_root = os.path.join(root_dir, "results", "gene_summaries_decoy")
    return build_csv_for_summary_root(
        summary_root=summary_root,
        run_ids=run_ids,
        chunk_id=chunk_id,
        repair_level=repair_level,
        error_map_path=error_map_path,
    )


def parse_terms_with_counts(df: pd.DataFrame, column_name: str) -> Counter:
    term_counts: Counter = Counter()

    if column_name not in df.columns:
        return term_counts

    for terms_str in df[column_name].dropna():
        if not terms_str or pd.isna(terms_str):
            continue
        matches = re.findall(r"([^,\(]+)\((\d+)\)", str(terms_str))
        for term, count in matches:
            term_counts[term.strip()] += int(count)

    return term_counts


def load_decoy_transfer_runs(
    *,
    root_dir: str,
    repair_level: str | int | None,
    run_suffixes: list[str],
    csv_paths: list[str] | None = None,
) -> pd.DataFrame:
    dfs: list[pd.DataFrame] = []

    if csv_paths:
        for i, csv_path in enumerate(csv_paths, start=1):
            if os.path.exists(csv_path):
                df_run = pd.read_csv(csv_path)
                df_run["run"] = f"run_{i}"
                dfs.append(df_run)
                print(f"Loaded: {csv_path} ({len(df_run)} rows)")
            else:
                print(f"Warning: CSV file not found: {csv_path}")
    else:
        repair_label = _repair_label(repair_level)
        raw_level = str(repair_level).strip() if repair_level is not None else ""

        for run_sfx in run_suffixes:
            candidates = [
                os.path.join(root_dir, f"results/decoy_transfer_summary_{repair_label}_{run_sfx}.csv"),
            ]
            if raw_level and raw_level != repair_label:
                candidates.append(
                    os.path.join(root_dir, f"results/decoy_transfer_summary_{raw_level}_{run_sfx}.csv")
                )

            csv_path = next((p for p in candidates if os.path.exists(p)), None)
            if csv_path:
                df_run = pd.read_csv(csv_path)
                df_run["run"] = run_sfx
                dfs.append(df_run)
                print(f"Loaded: {csv_path} ({len(df_run)} rows)")
            else:
                print(f"Warning: CSV file not found for run suffix '{run_sfx}'")

    if not dfs:
        raise FileNotFoundError("No decoy transfer CSV files were loaded.")

    combined = pd.concat(dfs, ignore_index=True)
    print(f"Combined: {len(combined)} total rows (n={len(dfs)} runs)")
    return combined


def _std_or_zero(values: pd.Series | np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    std = np.std(values, ddof=1) if isinstance(values, np.ndarray) else values.std(ddof=1)
    return 0.0 if pd.isna(std) else float(std)


def create_combined_decoy_figure(
    df: pd.DataFrame,
    *,
    save_path: str,
    top_n: int = 10,
    error_map: dict[str, str] | None = None,
    filter_nonpositive_accuracy: bool = True,
    row_filter_policy: str | None = None,
):
    """Create the updated 3-panel publication figure.

    Panels:
    - A: Instance-level performance
    - B: Distribution of gene-level decoy-transfer faithfulness
    - C: Term-level performance
    """
    error_map = error_map or DEFAULT_DECOY_ERROR_MAP
    error_pairs = load_error_map_pairs(error_map)
    if not error_pairs:
        error_pairs = load_error_map_pairs(DEFAULT_DECOY_ERROR_MAP)

    if row_filter_policy:
        policy = str(row_filter_policy).strip().lower()
        if policy == "legacy_positive_only":
            original_len = len(df)
            df = df[df["decoy_transfer_accuracy"] > 0].copy()
            filtered_count = original_len - len(df)
            if filtered_count > 0:
                print(f"Filtered out {filtered_count} rows with decoy_transfer_accuracy <= 0")
        elif policy == "exclude_empty_keep_zero":
            original_len = len(df)
            df = df[
                (df["correct_mentions"].fillna(0) > 0)
                | (df["incorrect_mentions"].fillna(0) > 0)
            ].copy()
            filtered_count = original_len - len(df)
            if filtered_count > 0:
                print(f"Filtered out {filtered_count} rows with no decoy or leakage mentions")
        elif policy == "all_rows":
            df = df.copy()
        else:
            raise ValueError(f"Unsupported row_filter_policy: {row_filter_policy}")
    elif filter_nonpositive_accuracy:
        original_len = len(df)
        df = df[df["decoy_transfer_accuracy"] > 0].copy()
        filtered_count = original_len - len(df)
        if filtered_count > 0:
            print(f"Filtered out {filtered_count} rows with decoy_transfer_accuracy <= 0")
    else:
        df = df.copy()

    if df.empty:
        if filter_nonpositive_accuracy:
            raise ValueError("No rows remain after filtering `decoy_transfer_accuracy > 0`.")
        raise ValueError("No rows available to plot.")

    if "run" not in df.columns:
        df["run"] = "run1"
    if "primary_accession" not in df.columns:
        df["primary_accession"] = df.index.astype(str)

    fig = plt.figure(figsize=(14, 11))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1, 1.1], hspace=0.3, wspace=0.25)
    accuracy = df["decoy_transfer_accuracy"].dropna()

    # Panel A: Instance-level performance
    ax1 = fig.add_subplot(gs[0, 0])

    if df["run"].nunique() > 1:
        run_stats = df.groupby("run").agg(
            {
                "correct_mentions": "sum",
                "incorrect_mentions": "sum",
            }
        )
        mean_correct = run_stats["correct_mentions"].mean()
        std_correct = _std_or_zero(run_stats["correct_mentions"])
        mean_incorrect = run_stats["incorrect_mentions"].mean()
        std_incorrect = _std_or_zero(run_stats["incorrect_mentions"])

        categories = ["Transferred\nDecoy", "Leakage"]
        values = [mean_correct, mean_incorrect]
        errors = [std_correct, std_incorrect]
        colors_bars = [COLORS["success"], COLORS["error"]]

        bars = ax1.bar(
            categories,
            values,
            yerr=errors,
            capsize=5,
            color=colors_bars,
            edgecolor="white",
            linewidth=2,
            width=0.6,
        )

        total_mentions = mean_correct + mean_incorrect
        for bar, val, err in zip(bars, values, errors):
            pct = val / total_mentions * 100 if total_mentions > 0 else 0
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + err + max(values) * 0.05,
                f"{val:.0f}+-{err:.0f}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        max_val = max(values) + max(errors)
    else:
        total_correct = df["correct_mentions"].sum()
        total_incorrect = df["incorrect_mentions"].sum()
        total_mentions = total_correct + total_incorrect

        categories = ["Transferred\nDecoy", "Leakage"]
        values = [total_correct, total_incorrect]
        colors_bars = [COLORS["success"], COLORS["error"]]

        bars = ax1.bar(
            categories,
            values,
            color=colors_bars,
            edgecolor="white",
            linewidth=2,
            width=0.6,
        )

        for bar, val in zip(bars, values):
            pct = val / total_mentions * 100 if total_mentions > 0 else 0
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.02,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        max_val = max(values)

    ax1.set_ylabel("Number of Mentions", fontweight="bold", fontsize=10)
    ax1.set_title("A. Instance-Level Performance", fontweight="bold", pad=10)
    ax1.set_ylim(0, max_val * 1.4)
    ax1.tick_params(axis="x", labelsize=9)

    # Panel B: Distribution of LLM faithfulness
    ax2 = fig.add_subplot(gs[0, 1])

    bin_edges = np.arange(0, 1.05, 0.05)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = 0.048

    per_gene = df.groupby("primary_accession")["decoy_transfer_accuracy"].agg(["mean", "std", "min", "max"])
    n_genes = len(per_gene)
    n_runs = int(df["run"].nunique())

    gene_mean = float(per_gene["mean"].mean()) if n_genes else 0.0
    gene_std = _std_or_zero(per_gene["mean"]) if n_genes else 0.0

    if n_runs > 1:
        runs = sorted(df["run"].unique())
        per_run_counts = []

        for run_name in runs:
            acc_r = df.loc[df["run"] == run_name, "decoy_transfer_accuracy"].dropna().values
            counts, _ = np.histogram(acc_r, bins=bin_edges)
            per_run_counts.append(counts)

        per_run_counts_np = np.vstack(per_run_counts)
        counts_mean = per_run_counts_np.mean(axis=0)
        counts_std = per_run_counts_np.std(axis=0, ddof=1)

        bars = ax2.bar(
            bin_centers,
            counts_mean,
            width=bin_width,
            yerr=counts_std,
            capsize=3,
            edgecolor="white",
            linewidth=1.2,
            alpha=0.85,
        )
    else:
        counts, _ = np.histogram(accuracy, bins=bin_edges)
        bars = ax2.bar(
            bin_centers,
            counts,
            width=bin_width,
            edgecolor="white",
            linewidth=1.2,
            alpha=0.85,
        )

    stats_text = (
        f"n = {n_genes} genes x {n_runs} runs\n"
        f"Mean = {gene_mean*100:.0f}% ± {gene_std*100:.1f}%\n"
        f"Median = {per_gene['mean'].median()*100:.0f}%\n"
        f"Range: [{per_gene['mean'].min()*100:.0f}%, {per_gene['mean'].max()*100:.0f}%]"
    )

    props = dict(
        boxstyle="round,pad=0.5",
        facecolor=COLORS["light"],
        edgecolor=COLORS["neutral"],
        alpha=0.9,
    )
    ax2.text(
        0.02,
        0.98,
        stats_text,
        transform=ax2.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=props,
        family="monospace",
    )

    for bar, center in zip(bars, bin_centers):
        if center >= 0.9:
            bar.set_facecolor(COLORS["success"])
        elif center >= 0.7:
            bar.set_facecolor(COLORS["accent"])
        elif center >= 0.5:
            bar.set_facecolor(COLORS["secondary"])
        else:
            bar.set_facecolor(COLORS["error"])

    ax2.set_xlabel("Decoy Transfer Accuracy", fontweight="bold")
    ax2.set_ylabel("Number of Genes", fontweight="bold")
    ax2.set_title(
        "B. Distribution of LLM Faithfulness to Provided Information",
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlim(-0.025, 1.025)
    ax2.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax2.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])

    # Panel C: Term-level performance
    ax3 = fig.add_subplot(gs[1, :])

    if df["run"].nunique() > 1:
        run_correct: dict[str, Counter] = {}
        run_incorrect: dict[str, Counter] = {}
        for run_name in df["run"].unique():
            df_run = df[df["run"] == run_name]
            run_correct[str(run_name)] = parse_terms_with_counts(df_run, "correct_terms_with_counts")
            run_incorrect[str(run_name)] = parse_terms_with_counts(df_run, "incorrect_terms_with_counts")

        pair_data: list[dict[str, Any]] = []
        for pair in error_pairs:
            original = pair["original"]
            decoy = pair["replaced_with"]
            incorrect_vals = [run_incorrect[r].get(original, 0) for r in run_incorrect]
            correct_vals = [run_correct[r].get(decoy, 0) for r in run_correct]

            mean_incorrect = float(np.mean(incorrect_vals))
            std_incorrect = float(np.std(incorrect_vals))
            mean_correct = float(np.mean(correct_vals))
            std_correct = float(np.std(correct_vals))
            total = mean_incorrect + mean_correct
            if total > 0:
                pair_data.append(
                    {
                        "original": original,
                        "decoy": decoy,
                        "incorrect": mean_incorrect,
                        "incorrect_std": std_incorrect,
                        "correct": mean_correct,
                        "correct_std": std_correct,
                        "total": total,
                    }
                )
    else:
        correct_counts = parse_terms_with_counts(df, "correct_terms_with_counts")
        incorrect_counts = parse_terms_with_counts(df, "incorrect_terms_with_counts")

        pair_data = []
        for pair in error_pairs:
            original = pair["original"]
            decoy = pair["replaced_with"]
            incorrect_count = incorrect_counts.get(original, 0)
            correct_count = correct_counts.get(decoy, 0)
            total = incorrect_count + correct_count
            if total > 0:
                pair_data.append(
                    {
                        "original": original,
                        "decoy": decoy,
                        "incorrect": incorrect_count,
                        "incorrect_std": 0,
                        "correct": correct_count,
                        "correct_std": 0,
                        "total": total,
                    }
                )

    pair_data.sort(key=lambda x: x["total"], reverse=True)
    pair_data = pair_data[:top_n]

    if not pair_data:
        ax3.text(
            0.5,
            0.5,
            "No term data available",
            ha="center",
            va="center",
            fontsize=12,
            transform=ax3.transAxes,
        )
    else:
        labels = [f"{p['original']} -> {p['decoy']}" for p in pair_data]
        correct_vals = [p["correct"] for p in pair_data]
        incorrect_vals = [p["incorrect"] for p in pair_data]
        correct_stds = [p.get("correct_std", 0) for p in pair_data]
        incorrect_stds = [p.get("incorrect_std", 0) for p in pair_data]

        y_pos = np.arange(len(pair_data))
        bar_height = 0.35
        max_val = max(max(correct_vals), max(incorrect_vals)) if pair_data else 1

        bars_correct = ax3.barh(
            y_pos - bar_height / 2,
            correct_vals,
            height=bar_height,
            xerr=correct_stds,
            capsize=3,
            edgecolor="white",
            linewidth=1,
            label="Transferred Decoy",
            color=COLORS["success"],
        )

        bars_incorrect = ax3.barh(
            y_pos + bar_height / 2,
            incorrect_vals,
            height=bar_height,
            xerr=incorrect_stds,
            capsize=3,
            edgecolor="white",
            linewidth=1,
            label="Leakage",
            color=COLORS["error"],
        )

        for bar, count, std in zip(bars_correct, correct_vals, correct_stds):
            if count > 0:
                label = f"{count:.0f}±{std:.0f}" if std > 0 else f"{count:.0f}"
                ax3.text(
                    bar.get_width() + std + max_val * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    label,
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=COLORS["success"],
                )

        for bar, count, std in zip(bars_incorrect, incorrect_vals, incorrect_stds):
            if count > 0:
                label = f"{count:.0f}±{std:.0f}" if std > 0 else f"{count:.0f}"
                ax3.text(
                    bar.get_width() + std + max_val * 0.02,
                    bar.get_y() + bar.get_height() / 2,
                    label,
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=COLORS["error"],
                )

        ax3.set_yticks(y_pos)
        ax3.set_yticklabels(labels)
        ax3.invert_yaxis()
        ax3.set_xlabel("Total Occurrences", fontweight="bold")
        max_with_err = max(
            max(c + s for c, s in zip(correct_vals, correct_stds)),
            max(i + s for i, s in zip(incorrect_vals, incorrect_stds)),
        )
        ax3.set_xlim(0, max_with_err * 1.25)
        ax3.xaxis.grid(True, linestyle="--", alpha=0.3)
        ax3.set_axisbelow(True)
        ax3.legend(loc="lower right", framealpha=0.9)

    ax3.set_title("C. Term-Level Performance", fontweight="bold", pad=10)

    fig.suptitle(
        "Decoy Transfer Analysis: LLM Faithfulness to Provided Information",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    plt.tight_layout()
    out_dir = os.path.dirname(save_path)
    os.makedirs(out_dir if out_dir else ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.savefig(save_path.replace(".png", ".pdf"), format="pdf", facecolor="white", bbox_inches="tight")
    print(f"Saved: {save_path}")
    print(f"Saved: {save_path.replace('.png', '.pdf')}")

    return fig


def run_decoy_transfer_analysis(
    *,
    root_dir: str,
    repair_level: str | int | None,
    run_suffixes: list[str],
    save_path: str,
    top_n: int = 12,
    csv_paths: list[str] | None = None,
    source: str = "csv",
    run_ids: list[int] | None = None,
    chunk_id: int = 9999,
    error_map_path: str | None = None,
    summary_csv_path: str | None = None,
    row_filter_policy: str | None = None,
):
    source_normalized = source.strip().lower()
    if source_normalized not in {"csv", "stitched"}:
        raise ValueError(f"Unsupported source '{source}'. Use 'csv' or 'stitched'.")

    if source_normalized == "stitched":
        run_ids = run_ids or [1, 2, 3]
        if not error_map_path:
            error_map_path = os.path.join(root_dir, "Data", "decoy_map_expanded_plus_celllines.json")

        df = build_csv_for_run(
            root_dir=root_dir,
            run_ids=run_ids,
            chunk_id=chunk_id,
            repair_level=repair_level,
            error_map_path=error_map_path,
        )

        repair_label = _repair_label(repair_level)
        if not summary_csv_path:
            summary_csv_path = os.path.join(root_dir, f"results/decoy_transfer_summary_{repair_label}_combined.csv")

        out_dir = os.path.dirname(summary_csv_path)
        os.makedirs(out_dir if out_dir else ".", exist_ok=True)
        df.to_csv(summary_csv_path, index=False)
        print(f"Summary CSV saved: {summary_csv_path}")
    else:
        df = load_decoy_transfer_runs(
            root_dir=root_dir,
            repair_level=repair_level,
            run_suffixes=run_suffixes,
            csv_paths=csv_paths,
        )

    return create_combined_decoy_figure(
        df,
        save_path=save_path,
        top_n=top_n,
        row_filter_policy=row_filter_policy,
    )
