"""Create one comparison figure for constrained vs unconstrained decoy analysis."""

from __future__ import annotations

import argparse
import os
import re
from collections import Counter
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

from cansar_analysis._plot_style import COLORS, apply_publication_style
from cansar_analysis.decoy_transfer import DEFAULT_DECOY_ERROR_MAP


ROOT_DIR = "/Users/suorouji/Library/CloudStorage/OneDrive-InsideMDAnderson/projects/llm/cansar_agent"
DEFAULT_CONSTRAINED_CSV = os.path.join(ROOT_DIR, "results", "decoy_transfer_summary_repair_2_combined.csv")
DEFAULT_WEAK_CSV = os.path.join(
    ROOT_DIR,
    "results",
    "decoy_prompt_ablation",
    "weak_ablation",
    "decoy_transfer_summary_baseline_combined.csv",
)
DEFAULT_SAVE_PATH = os.path.join(
    ROOT_DIR,
    "results",
    "figures",
    "decoy_comparison_constrained_vs_unconstrained.png",
)

CONSTRAINED_SUCCESS = "#1F78B4"
UNCONSTRAINED_SUCCESS = "#4FA3D9"
CONSTRAINED_LEAKAGE = "#D95F5F"
UNCONSTRAINED_LEAKAGE = "#EE7D7D"
LEGEND_NEUTRAL = "#BFC5CC"

apply_publication_style()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate one side-by-side decoy figure for constrained vs unconstrained conditions."
    )
    parser.add_argument("--constrained-csv", default=DEFAULT_CONSTRAINED_CSV)
    parser.add_argument("--weak-csv", default=DEFAULT_WEAK_CSV)
    parser.add_argument(
        "--row-filter-policy",
        choices=["legacy_positive_only", "exclude_empty_keep_zero", "all_rows"],
        default="all_rows",
    )
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument("--save-path", default=DEFAULT_SAVE_PATH)
    return parser.parse_args()


def parse_terms_with_counts(df: pd.DataFrame, column_name: str) -> Counter:
    term_counts: Counter = Counter()
    if column_name not in df.columns:
        return term_counts

    for terms_str in df[column_name].dropna():
        matches = re.findall(r"([^,\(]+)\((\d+)\)", str(terms_str))
        for term, count in matches:
            term_counts[term.strip()] += int(count)
    return term_counts


def apply_row_filter_policy(df: pd.DataFrame, policy: str) -> pd.DataFrame:
    policy = str(policy).strip().lower()
    if policy == "legacy_positive_only":
        return df[df["decoy_transfer_accuracy"] > 0].copy()
    if policy == "exclude_empty_keep_zero":
        keep = (
            (df["correct_mentions"].fillna(0) > 0)
            | (df["incorrect_mentions"].fillna(0) > 0)
        )
        return df[keep].copy()
    if policy == "all_rows":
        return df.copy()
    raise ValueError(f"Unsupported row_filter_policy: {policy}")


def load_condition(csv_path: str, policy: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    filtered = apply_row_filter_policy(df, policy)
    if filtered.empty:
        raise ValueError(f"No rows remain after applying {policy} to {csv_path}")
    return filtered


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def rgb_to_hex(rgb: tuple[float, float, float]) -> str:
    return "#{:02X}{:02X}{:02X}".format(
        int(np.clip(rgb[0], 0, 1) * 255),
        int(np.clip(rgb[1], 0, 1) * 255),
        int(np.clip(rgb[2], 0, 1) * 255),
    )


def blend_hex(start_hex: str, end_hex: str, t: float) -> str:
    start = np.array(hex_to_rgb(start_hex))
    end = np.array(hex_to_rgb(end_hex))
    mixed = start + (end - start) * float(np.clip(t, 0.0, 1.0))
    return rgb_to_hex(tuple(mixed))


def summarize_instance_stats(df: pd.DataFrame) -> dict[str, float]:
    run_stats = df.groupby("run")[["correct_mentions", "incorrect_mentions"]].sum()
    totals = run_stats["correct_mentions"] + run_stats["incorrect_mentions"]
    success_pct = np.where(totals > 0, run_stats["correct_mentions"] / totals * 100, 0.0)
    leakage_pct = np.where(totals > 0, run_stats["incorrect_mentions"] / totals * 100, 0.0)
    return {
        "success_mean": float(np.mean(success_pct)),
        "success_std": float(np.std(success_pct, ddof=1)) if len(success_pct) > 1 else 0.0,
        "leakage_mean": float(np.mean(leakage_pct)),
        "leakage_std": float(np.std(leakage_pct, ddof=1)) if len(leakage_pct) > 1 else 0.0,
    }


def summarize_distribution_stats(df: pd.DataFrame) -> dict[str, Any]:
    bin_edges = np.arange(0, 1.05, 0.05)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    runs = sorted(df["run"].unique()) if "run" in df.columns else ["run1"]

    per_run_counts = []
    for run_name in runs:
        acc_r = df.loc[df["run"] == run_name, "decoy_transfer_accuracy"].dropna().values
        counts, _ = np.histogram(acc_r, bins=bin_edges)
        per_run_counts.append(counts)

    per_run_counts_np = np.vstack(per_run_counts)
    counts_mean = per_run_counts_np.mean(axis=0)
    counts_std = per_run_counts_np.std(axis=0, ddof=1) if len(per_run_counts_np) > 1 else np.zeros_like(counts_mean)

    per_gene = df.groupby("primary_accession")["decoy_transfer_accuracy"].agg(["mean", "min", "max"])
    return {
        "bin_centers": bin_centers,
        "counts_mean": counts_mean,
        "counts_std": counts_std,
        "n_genes": int(df["primary_accession"].nunique()),
        "n_runs": len(runs),
        "gene_mean": float(per_gene["mean"].mean()) if len(per_gene) else 0.0,
        "gene_std": float(per_gene["mean"].std(ddof=1)) if len(per_gene) > 1 else 0.0,
        "gene_median": float(per_gene["mean"].median()) if len(per_gene) else 0.0,
        "gene_min": float(per_gene["mean"].min()) if len(per_gene) else 0.0,
        "gene_max": float(per_gene["mean"].max()) if len(per_gene) else 0.0,
    }


def build_term_percentage_stats(df: pd.DataFrame, top_n: int) -> list[dict[str, Any]]:
    run_correct = {}
    run_incorrect = {}
    runs = sorted(df["run"].unique()) if "run" in df.columns else ["run1"]

    for run_name in runs:
        df_run = df[df["run"] == run_name] if "run" in df.columns else df
        run_correct[str(run_name)] = parse_terms_with_counts(df_run, "correct_terms_with_counts")
        run_incorrect[str(run_name)] = parse_terms_with_counts(df_run, "incorrect_terms_with_counts")

    pair_data: list[dict[str, Any]] = []
    for original, decoy in DEFAULT_DECOY_ERROR_MAP.items():
        success_pcts = []
        leakage_pcts = []
        totals = []
        for run_name in run_correct:
            correct = run_correct[run_name].get(decoy, 0)
            incorrect = run_incorrect[run_name].get(original, 0)
            total = correct + incorrect
            totals.append(total)
            if total > 0:
                success_pcts.append(correct / total * 100)
                leakage_pcts.append(incorrect / total * 100)

        if success_pcts or leakage_pcts:
            pair_data.append(
                {
                    "original": original,
                    "decoy": decoy,
                    "success_mean": float(np.mean(success_pcts)) if success_pcts else 0.0,
                    "success_std": float(np.std(success_pcts, ddof=1)) if len(success_pcts) > 1 else 0.0,
                    "leakage_mean": float(np.mean(leakage_pcts)) if leakage_pcts else 0.0,
                    "leakage_std": float(np.std(leakage_pcts, ddof=1)) if len(leakage_pcts) > 1 else 0.0,
                    "support": float(np.mean(totals)) if totals else 0.0,
                }
            )

    pair_data.sort(key=lambda x: x["support"], reverse=True)
    return pair_data[:top_n]


def align_term_pairs(
    constrained_terms: list[dict[str, Any]],
    weak_terms: list[dict[str, Any]],
    top_n: int,
) -> list[dict[str, Any]]:
    constrained_map = {(p["original"], p["decoy"]): p for p in constrained_terms}
    weak_map = {(p["original"], p["decoy"]): p for p in weak_terms}
    shared_keys = set(constrained_map) & set(weak_map)

    aligned = []
    for key in shared_keys:
        c = constrained_map.get(key)
        w = weak_map.get(key)
        aligned.append(
            {
                "original": key[0],
                "decoy": key[1],
                "support": max(c["support"] if c else 0.0, w["support"] if w else 0.0),
                "constrained_success_mean": c["success_mean"] if c else 0.0,
                "constrained_success_std": c["success_std"] if c else 0.0,
                "constrained_leakage_mean": c["leakage_mean"] if c else 0.0,
                "constrained_leakage_std": c["leakage_std"] if c else 0.0,
                "weak_success_mean": w["success_mean"] if w else 0.0,
                "weak_success_std": w["success_std"] if w else 0.0,
                "weak_leakage_mean": w["leakage_mean"] if w else 0.0,
                "weak_leakage_std": w["leakage_std"] if w else 0.0,
            }
        )

    aligned.sort(key=lambda x: x["support"], reverse=True)
    return aligned[:top_n]


def format_term_pair_label(original: str, decoy: str) -> str:
    return f"{original}\n$\\rightarrow$ {decoy}"


def plot_instance_comparison(ax: plt.Axes, constrained_df: pd.DataFrame, weak_df: pd.DataFrame) -> None:
    constrained = summarize_instance_stats(constrained_df)
    weak = summarize_instance_stats(weak_df)
    categories = ["Transferred\nDecoy", "Leakage"]
    x = np.arange(len(categories))
    width = 0.34

    constrained_vals = [constrained["success_mean"], constrained["leakage_mean"]]
    constrained_errs = [constrained["success_std"], constrained["leakage_std"]]
    weak_vals = [weak["success_mean"], weak["leakage_mean"]]
    weak_errs = [weak["success_std"], weak["leakage_std"]]
    bars_c = ax.bar(
        x - width / 2,
        constrained_vals,
        width,
        yerr=constrained_errs,
        capsize=4,
        color=[CONSTRAINED_SUCCESS, CONSTRAINED_LEAKAGE],
        edgecolor=COLORS["dark"],
        linewidth=1.0,
        label="Charles",
    )
    bars_w = ax.bar(
        x + width / 2,
        weak_vals,
        width,
        yerr=weak_errs,
        capsize=4,
        color=[UNCONSTRAINED_SUCCESS, UNCONSTRAINED_LEAKAGE],
        edgecolor=COLORS["dark"],
        linewidth=1.8,
        alpha=0.9,
        hatch="///",
        label="LLM",
    )

    for bar, val, err in zip(bars_c, constrained_vals, constrained_errs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + err + max(constrained_vals + weak_vals) * 0.03,
            f"{val:.1f}±{err:.1f}",
            ha="center",
            va="bottom",
            fontsize=13.5,
            fontweight="bold",
        )
    for bar, val, err in zip(bars_w, weak_vals, weak_errs):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + err + max(constrained_vals + weak_vals) * 0.03,
            f"{val:.1f}±{err:.1f}",
            ha="center",
            va="bottom",
            fontsize=13.5,
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=15)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_ylabel("Percentage of Mentions", fontweight="bold", fontsize=18)
    ax.set_title("A. Instance-Level Performance", fontweight="bold", pad=14, fontsize=20)
    ax.set_ylim(0, 110)
    ax.legend(
        handles=[
            Patch(facecolor=LEGEND_NEUTRAL, edgecolor=COLORS["dark"], linewidth=1.0, label="Charles"),
            Patch(
                facecolor=LEGEND_NEUTRAL,
                edgecolor=COLORS["dark"],
                linewidth=1.4,
                hatch="///",
                label="LLM",
            ),
        ],
        loc="upper right",
        framealpha=0.9,
        fontsize=14,
    )


def plot_distribution_comparison(ax: plt.Axes, constrained_df: pd.DataFrame, weak_df: pd.DataFrame) -> None:
    constrained = summarize_distribution_stats(constrained_df)
    weak = summarize_distribution_stats(weak_df)
    x = constrained["bin_centers"]
    width = 0.022

    bars_c = ax.bar(
        x - width / 2,
        constrained["counts_mean"],
        width,
        yerr=constrained["counts_std"],
        capsize=2,
        edgecolor=COLORS["dark"],
        linewidth=0.8,
        alpha=0.9,
        label="Charles",
    )
    bars_w = ax.bar(
        x + width / 2,
        weak["counts_mean"],
        width,
        yerr=weak["counts_std"],
        capsize=2,
        edgecolor=COLORS["dark"],
        linewidth=1.2,
        alpha=0.85,
        hatch="///",
        label="LLM",
    )

    constrained_gradient = [blend_hex(CONSTRAINED_LEAKAGE, CONSTRAINED_SUCCESS, center) for center in x]
    unconstrained_gradient = [blend_hex(UNCONSTRAINED_LEAKAGE, UNCONSTRAINED_SUCCESS, center) for center in x]

    for bar, fill_color in zip(bars_c, constrained_gradient):
        bar.set_facecolor(fill_color)
    for bar, fill_color in zip(bars_w, unconstrained_gradient):
        bar.set_facecolor(fill_color)

    stats_text = (
        f"Charles: n = {constrained['n_genes']} genes × {constrained['n_runs']} runs\n"
        f"Mean = {constrained['gene_mean']*100:.1f}% ± {constrained['gene_std']*100:.1f}% | Median = {constrained['gene_median']*100:.1f}%\n"
        f"LLM: n = {weak['n_genes']} genes × {weak['n_runs']} runs\n"
        f"Mean = {weak['gene_mean']*100:.1f}% ± {weak['gene_std']*100:.1f}% | Median = {weak['gene_median']*100:.1f}%"
    )
    ax.text(
        0.01,
        1.04,
        stats_text,
        transform=ax.transAxes,
        fontsize=13.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=COLORS["light"], edgecolor=COLORS["neutral"], alpha=0.9),
        clip_on=False,
    )

    ax.set_xlabel("Decoy Transfer Accuracy", fontweight="bold", fontsize=18)
    ax.set_ylabel("Number of Genes", fontweight="bold", fontsize=18)
    ax.set_title("B. Gene-Level Performance", fontweight="bold", pad=28, fontsize=20)
    ax.set_xlim(-0.025, 1.025)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0.0%", "20.0%", "40.0%", "60.0%", "80.0%", "100.0%"], fontsize=14)
    ax.tick_params(axis="y", labelsize=14)


def plot_term_percentage_comparison(ax: plt.Axes, aligned_terms: list[dict[str, Any]]) -> None:
    if not aligned_terms:
        ax.text(0.5, 0.5, "No term data available", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("C. Term-Level Performance", fontweight="bold", pad=10)
        return

    labels = [format_term_pair_label(p["original"], p["decoy"]) for p in aligned_terms]
    y = np.arange(len(aligned_terms))
    bar_h = 0.20

    c_success = [p["constrained_success_mean"] for p in aligned_terms]
    c_success_std = [p["constrained_success_std"] for p in aligned_terms]
    w_success = [p["weak_success_mean"] for p in aligned_terms]
    w_success_std = [p["weak_success_std"] for p in aligned_terms]
    c_leak = [p["constrained_leakage_mean"] for p in aligned_terms]
    c_leak_std = [p["constrained_leakage_std"] for p in aligned_terms]
    w_leak = [p["weak_leakage_mean"] for p in aligned_terms]
    w_leak_std = [p["weak_leakage_std"] for p in aligned_terms]

    ax.barh(
        y - 1.5 * bar_h,
        c_success,
        height=bar_h,
        xerr=c_success_std,
        capsize=3,
        color=COLORS["success"],
        edgecolor=COLORS["dark"],
        linewidth=1.0,
        label="Charles Success %",
    )
    ax.barh(
        y - 0.5 * bar_h,
        w_success,
        height=bar_h,
        xerr=w_success_std,
        capsize=3,
        color=UNCONSTRAINED_SUCCESS,
        edgecolor=COLORS["dark"],
        linewidth=1.4,
        alpha=0.9,
        hatch="///",
        label="LLM Success %",
    )
    ax.barh(
        y + 0.5 * bar_h,
        c_leak,
        height=bar_h,
        xerr=c_leak_std,
        capsize=3,
        color=CONSTRAINED_LEAKAGE,
        edgecolor=COLORS["dark"],
        linewidth=1.0,
        label="Charles Leakage %",
    )
    ax.barh(
        y + 1.5 * bar_h,
        w_leak,
        height=bar_h,
        xerr=w_leak_std,
        capsize=3,
        color=UNCONSTRAINED_LEAKAGE,
        edgecolor=COLORS["dark"],
        linewidth=1.4,
        alpha=0.9,
        hatch="///",
        label="LLM Leakage %",
    )

    for ypos, val, std in zip(y - 1.5 * bar_h, c_success, c_success_std):
        ax.text(val + std + 1.0, ypos, f"{val:.1f}±{std:.1f}", va="center", fontsize=10.5, color=COLORS["success"])
    for ypos, val, std in zip(y - 0.5 * bar_h, w_success, w_success_std):
        ax.text(val + std + 1.0, ypos, f"{val:.1f}±{std:.1f}", va="center", fontsize=10.5, color=UNCONSTRAINED_SUCCESS)
    for ypos, val, std in zip(y + 0.5 * bar_h, c_leak, c_leak_std):
        ax.text(val + std + 1.0, ypos, f"{val:.1f}±{std:.1f}", va="center", fontsize=10.5, color=CONSTRAINED_LEAKAGE)
    for ypos, val, std in zip(y + 1.5 * bar_h, w_leak, w_leak_std):
        ax.text(val + std + 1.0, ypos, f"{val:.1f}±{std:.1f}", va="center", fontsize=10.5, color=UNCONSTRAINED_LEAKAGE)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Percentage Within Term Pair", fontweight="bold", fontsize=17)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0.0%", "20.0%", "40.0%", "60.0%", "80.0%", "100.0%"], fontsize=13)
    ax.set_title("C. Term-Level Performance (%)", fontweight="bold", pad=12, fontsize=18)
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.085), framealpha=0.9, ncol=2, fontsize=12)


def main() -> None:
    args = parse_args()

    constrained_df = load_condition(args.constrained_csv, args.row_filter_policy)
    weak_df = load_condition(args.weak_csv, args.row_filter_policy)

    constrained_terms = build_term_percentage_stats(constrained_df, args.top_n)
    weak_terms = build_term_percentage_stats(weak_df, args.top_n)
    aligned_terms = align_term_pairs(constrained_terms, weak_terms, args.top_n)

    fig = plt.figure(figsize=(21, 16.4))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[0.86, 1.40], height_ratios=[1.0, 1.8], hspace=0.22, wspace=0.12)

    plot_instance_comparison(fig.add_subplot(gs[0, 0]), constrained_df, weak_df)
    plot_distribution_comparison(fig.add_subplot(gs[0, 1]), constrained_df, weak_df)
    plot_term_percentage_comparison(fig.add_subplot(gs[1, :]), aligned_terms)

    fig.suptitle(
        "Decoy Transfer Analysis: Charles vs LLM",
        fontsize=24,
        fontweight="bold",
        y=0.985,
    )

    out_dir = os.path.dirname(args.save_path)
    os.makedirs(out_dir if out_dir else ".", exist_ok=True)
    plt.savefig(args.save_path, dpi=300, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.savefig(args.save_path.replace(".png", ".pdf"), format="pdf", facecolor="white", bbox_inches="tight")
    print(f"Saved: {args.save_path}")
    print(f"Saved: {args.save_path.replace('.png', '.pdf')}")


if __name__ == "__main__":
    main()
