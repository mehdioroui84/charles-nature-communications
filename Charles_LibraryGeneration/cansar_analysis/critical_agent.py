from __future__ import annotations

import glob
import json
import os
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from ._plot_style import COLORS, apply_publication_style


DEFAULT_PRIMARY_ACCS_EXTRA = [
    "P30542",
    "P00519",
    "Q9UM73",
    "Q13315",
    "P51587",
    "P38398",
    "P15391",
    "P28907",
    "P11802",
    "O96017",
    "P05093",
    "P04626",
    "P03372",
    "P07900",
    "O75874",
    "O60674",
    "P10721",
    "P08581",
    "P01116",
    "P08922",
    "Q9NYV4",
]


apply_publication_style()


def safe_load_json(path: str) -> dict[str, Any] | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def count_sentences(text: str) -> int:
    if not isinstance(text, str):
        return 0
    t = text.strip()
    if not t:
        return 0
    t = re.sub(r"\s+", " ", t)
    parts = re.split(r"(?<=[.!?])\s+", t)
    parts = [p.strip() for p in parts if p and p.strip()]
    return len(parts)


def filename_primary_acc(fp: str) -> str:
    return os.path.basename(fp).split("_", 1)[0].strip().upper()


def path_primary_acc_candidates(fp: str) -> set[str]:
    candidates: set[str] = set()
    norm_path = os.path.normpath(fp)
    for part in norm_path.split(os.sep):
        stem = os.path.splitext(part)[0]
        token = stem.split("_", 1)[0].strip().upper()
        if token:
            candidates.add(token)
    return candidates


def load_target_primary_accs(
    primary_accs_csv: str,
    primary_accs_col: str,
    primary_accs_extra: list[str] | None = None,
) -> set[str]:
    primary_accs_extra = primary_accs_extra or []
    primary_accs0 = (
        pd.read_csv(primary_accs_csv)[primary_accs_col].astype(str).str.strip().str.upper().tolist()
    )
    primary_accs = primary_accs0 + [x.strip().upper() for x in primary_accs_extra]

    seen: set[str] = set()
    out: list[str] = []
    for a in primary_accs:
        if a and a not in seen:
            seen.add(a)
            out.append(a)
    return set(out)


def load_critique_files_from_glob(
    glob_pattern: str,
    allowed_primary_accs: set[str] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    files = sorted(glob.glob(glob_pattern, recursive=True))
    print(f"   Found {len(files):,} files matching: {glob_pattern}")

    kept = 0
    for fp in files:
        pacc0 = filename_primary_acc(fp)
        if (
            allowed_primary_accs is not None
            and path_primary_acc_candidates(fp).isdisjoint(allowed_primary_accs)
        ):
            continue

        data = safe_load_json(fp)
        if data is None:
            continue

        primary_acc = str(data.get("primary_acc") or pacc0).strip().upper()
        if allowed_primary_accs is not None and primary_acc not in allowed_primary_accs:
            continue

        gene = str(data.get("gene") or data.get("gene_name") or "").strip()
        results = data.get("results", {})

        if not isinstance(results, dict):
            continue

        kept += 1
        for section, block in results.items():
            if not isinstance(block, dict):
                block = {}

            status = str(block.get("status", "")).strip().upper()
            if status not in ["PASS", "FAIL"]:
                status = "OTHER"

            repairs_used = block.get("repairs_used", np.nan)
            page = section.split(".")[0] if "." in section else section

            summary_text = block.get("summary", "")
            sentence_count = count_sentences(summary_text) if isinstance(summary_text, str) else 0

            rows.append(
                {
                    "primary_acc": primary_acc,
                    "gene": gene,
                    "section": section,
                    "page": page,
                    "status": status,
                    "repairs_used": repairs_used,
                    "sentence_count": sentence_count,
                }
            )

    df = pd.DataFrame(rows)
    if allowed_primary_accs is not None:
        print(f"   Kept {kept:,} JSON files after target filter")
        if not df.empty:
            print(
                f"   -> {df['primary_acc'].nunique():,} unique target genes present in these files"
            )
    return df


def build_glob(base_dir: str, run: str, file_suffix: str) -> str:
    return os.path.join(base_dir, "chunk_*", run, "critiques_*", "**", f"*{file_suffix}")


def compute_gene_level_stats(df: pd.DataFrame, debug: bool = False) -> dict[str, int]:
    if df.empty:
        return {"all_pass": 0, "any_fail": 0, "other": 0, "total": 0}

    gene_stats = []
    for (_pacc, _gene), group in df.groupby(["primary_acc", "gene"]):
        n_pass = int((group["status"] == "PASS").sum())
        n_fail = int((group["status"] == "FAIL").sum())
        n_other = int((group["status"] == "OTHER").sum())
        n_sec = len(group)

        all_pass = n_pass == n_sec
        any_fail = (n_fail > 0) or (n_other > 0)

        gene_stats.append({"all_pass": all_pass, "any_fail": any_fail, "n_other": n_other})

    gene_df = pd.DataFrame(gene_stats)
    n_other_genes = int((gene_df["n_other"] > 0).sum())

    if debug:
        print(
            "   [DEBUG gene stats] "
            f"total={len(gene_df):,} | "
            f"all_pass={int(gene_df['all_pass'].sum()):,} | "
            f"any_fail={int(gene_df['any_fail'].sum()):,} | "
            f"genes_with_OTHER_sections={n_other_genes:,} | "
            f"sum={int(gene_df['all_pass'].sum()) + int(gene_df['any_fail'].sum()):,}"
        )

    return {
        "all_pass": int(gene_df["all_pass"].sum()),
        "any_fail": int(gene_df["any_fail"].sum()),
        "other": n_other_genes,
        "total": len(gene_df),
    }


def compute_gene_accuracy(df: pd.DataFrame) -> pd.Series:
    if df.empty:
        return pd.Series(dtype=float)

    accuracies = []
    for (_pacc, _gene), group in df.groupby(["primary_acc", "gene"]):
        n_sec = len(group)
        n_pass = (group["status"] == "PASS").sum()
        accuracy = (n_pass / n_sec * 100) if n_sec > 0 else 0
        accuracies.append(accuracy)

    return pd.Series(accuracies)


def apply_repairs(df_base: pd.DataFrame, df_repair: pd.DataFrame) -> pd.DataFrame:
    if df_repair.empty:
        return df_base.copy()

    repair_map = df_repair.set_index(["primary_acc", "section"])[["status", "sentence_count"]]

    df_merged = df_base.copy()
    idx = df_merged.set_index(["primary_acc", "section"]).index

    matched = idx.isin(repair_map.index)
    rows_to_update = df_merged[matched].copy()

    updated_status = repair_map.loc[
        rows_to_update.set_index(["primary_acc", "section"]).index, "status"
    ].values
    updated_sent = repair_map.loc[
        rows_to_update.set_index(["primary_acc", "section"]).index, "sentence_count"
    ].values

    df_merged.loc[matched, "status"] = updated_status
    df_merged.loc[matched, "sentence_count"] = updated_sent

    return df_merged


def get_all_progression_data(
    base_dir: str,
    run: str,
    allowed_primary_accs: set[str] | None = None,
    df_detection_cached: pd.DataFrame | None = None,
) -> dict[str, Any]:
    df_detection = (
        df_detection_cached
        if df_detection_cached is not None
        else load_critique_files_from_glob(
            build_glob(base_dir, run, "_critique.json"),
            allowed_primary_accs=allowed_primary_accs,
        )
    )

    df_repair1 = load_critique_files_from_glob(
        build_glob(base_dir, run, "_critique_repaired1.json"),
        allowed_primary_accs=allowed_primary_accs,
    )
    df_repair2 = load_critique_files_from_glob(
        build_glob(base_dir, run, "_critique_repaired2.json"),
        allowed_primary_accs=allowed_primary_accs,
    )

    empty_stage = {"pass": 0, "fail": 0}
    if df_detection.empty:
        return {
            "gene": {
                "before": empty_stage,
                "round1": empty_stage,
                "round2": empty_stage,
                "total": 0,
            },
            "section": {"before": empty_stage, "round1": empty_stage, "round2": empty_stage},
            "sentence": {"before": empty_stage, "round1": empty_stage, "round2": empty_stage},
        }

    df_stage0 = df_detection
    df_stage1 = apply_repairs(df_stage0, df_repair1)
    df_stage2 = apply_repairs(df_stage1, df_repair2)

    def _gene_stats(df: pd.DataFrame) -> tuple[int, int]:
        stats = compute_gene_level_stats(df)
        return stats["all_pass"], stats["any_fail"]

    def _sec_stats(df: pd.DataFrame) -> tuple[int, int]:
        return int((df["status"] == "PASS").sum()), int((df["status"] == "FAIL").sum())

    def _sent_stats(df: pd.DataFrame) -> tuple[int, int]:
        return (
            int(df.loc[df["status"] == "PASS", "sentence_count"].sum()),
            int(df.loc[df["status"] == "FAIL", "sentence_count"].sum()),
        )

    gene_total = compute_gene_level_stats(df_detection, debug=True)["total"]

    stages = [df_stage0, df_stage1, df_stage2]
    stage_names = ["before", "round1", "round2"]

    gene_out: dict[str, Any] = {}
    sec_out: dict[str, Any] = {}
    sent_out: dict[str, Any] = {}

    for name, df_s in zip(stage_names, stages):
        gp, gf = _gene_stats(df_s)
        sp, sf = _sec_stats(df_s)
        sep, sef = _sent_stats(df_s)
        gene_out[name] = {"pass": gp, "fail": gf}
        sec_out[name] = {"pass": sp, "fail": sf}
        sent_out[name] = {"pass": sep, "fail": sef}

    gene_out["total"] = gene_total
    return {"gene": gene_out, "section": sec_out, "sentence": sent_out}


def _annotate_bars(
    ax: Any,
    bars_pass: Any,
    bars_fail: Any,
    pass_means: list[float],
    pass_stds: list[float],
    fail_means: list[float],
    fail_stds: list[float],
) -> None:
    ref_max = max(pass_means) if pass_means else 1
    for i, (bp, bf) in enumerate(zip(bars_pass, bars_fail)):
        total_stage = pass_means[i] + fail_means[i]
        pass_pct = pass_means[i] / total_stage * 100 if total_stage > 0 else 0
        fail_pct = fail_means[i] / total_stage * 100 if total_stage > 0 else 0

        ax.text(
            bp.get_x() + bp.get_width() / 2,
            bp.get_height() + pass_stds[i] + ref_max * 0.015,
            f"{pass_means[i]:.0f}±{pass_stds[i]:.0f}\n({pass_pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

        ax.text(
            bf.get_x() + bf.get_width() / 2,
            bf.get_height() + fail_stds[i] + ref_max * 0.015,
            f"{fail_means[i]:.0f}±{fail_stds[i]:.0f}\n({fail_pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )


def create_combined_factcheck_figure_multi_run_target_only(
    base_dir: str,
    runs: list[str],
    allowed_primary_accs: set[str],
    save_path: str,
):
    dfs_before = []
    for run in runs:
        pattern = build_glob(base_dir, run, "_critique.json")
        df = load_critique_files_from_glob(pattern, allowed_primary_accs=allowed_primary_accs)
        if not df.empty:
            df["run"] = run
            dfs_before.append(df)
            print(
                f"📂 {run}: Loaded {len(df):,} sections from "
                f"{df['primary_acc'].nunique():,} genes (Sampled Genes)"
            )
            zeros = int((df["sentence_count"] == 0).sum()) if "sentence_count" in df.columns else -1
            print(f"   Sentence_count==0 sections: {zeros:,}")
        else:
            print(f"⚠️ {run}: No target data found under {base_dir}")

    if not dfs_before:
        print("❌ No critique files found for the requested target list in any run")
        return None

    n_runs = len(dfs_before)
    print(f"   Combined: {sum(len(d) for d in dfs_before):,} total sections (n={n_runs} runs)")

    run_accuracies = [compute_gene_accuracy(df_run) for df_run in dfs_before]

    fig = plt.figure(figsize=(19, 7.8))
    gs = GridSpec(1, 2, figure=fig, wspace=0.22, width_ratios=[0.82, 2.18])

    ax_a = fig.add_subplot(gs[0, 0])
    all_acc_values = sorted(set(v for acc in run_accuracies for v in acc.unique()))
    run_counts_per_acc = {acc_val: [] for acc_val in all_acc_values}

    for acc_series in run_accuracies:
        counts = acc_series.value_counts()
        for acc_val in all_acc_values:
            run_counts_per_acc[acc_val].append(counts.get(acc_val, 0))

    mean_counts = [np.mean(run_counts_per_acc[acc]) for acc in all_acc_values]
    std_counts = [np.std(run_counts_per_acc[acc]) for acc in all_acc_values]

    x_positions = range(len(all_acc_values))
    bars = ax_a.bar(
        x_positions,
        mean_counts,
        yerr=std_counts,
        capsize=3,
        color=COLORS["primary"],
        edgecolor="white",
        linewidth=1.5,
        width=0.84,
        alpha=0.85,
    )

    for bar, m, s in zip(bars, mean_counts, std_counts):
        if m > 0:
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + s + (max(mean_counts) if mean_counts else 1) * 0.02,
                f"{m:.0f}±{s:.0f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    per_run_means = [acc.mean() for acc in run_accuracies]
    mean_acc = float(np.mean(per_run_means)) if per_run_means else 0.0
    n_genes = int(min([s.size for s in run_accuracies])) if run_accuracies else 0

    ax_a.set_xlabel("Fact-Check Accuracy (%)", fontweight="bold", fontsize=18)
    ax_a.set_ylabel("Number of Genes", fontweight="bold", fontsize=18)
    ax_a.set_title(
        "A. Distribution of Critical Agent Accuracy Scores\n"
        "(Before Auto-Correction)",
        fontweight="bold",
        pad=10,
        fontsize=19,
    )
    ax_a.set_xticks(list(x_positions))
    ax_a.set_xticklabels([f"{x:.0f}%" for x in all_acc_values], rotation=45, ha="right", fontsize=14)
    ax_a.tick_params(axis="y", labelsize=14)
    max_height = max(m + s for m, s in zip(mean_counts, std_counts)) if mean_counts else 1
    ax_a.set_ylim(0, max_height * 1.4)
    ax_a.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_a.set_axisbelow(True)

    donut_ax = ax_a.inset_axes([0.18, 0.18, 0.58, 0.58])
    pass_frac = mean_acc / 100.0 if mean_acc else 0.0
    fail_frac = 1.0 - pass_frac
    donut_ax.pie(
        [pass_frac, fail_frac],
        colors=[COLORS["primary"], "#E8E8E8"],
        startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.29, edgecolor="white", linewidth=1.0),
    )
    donut_ax.text(
        0,
        0.12,
        f"{mean_acc:.1f}%",
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color=COLORS["primary"],
    )
    donut_ax.text(
        0,
        -0.15,
        "Sections Passed",
        ha="center",
        va="center",
        fontsize=11,
        color=COLORS["neutral"],
    )
    donut_ax.set_aspect("equal")

    gs_b = gs[0, 1].subgridspec(1, 3, wspace=0.22)

    print("⏳ Computing progression data (repair rounds)...")
    all_prog = [
        get_all_progression_data(
            base_dir=base_dir,
            run=run,
            allowed_primary_accs=allowed_primary_accs,
            df_detection_cached=df_cached,
        )
        for run, df_cached in zip(runs, dfs_before)
    ]
    run_prog_data = [d["gene"] for d in all_prog]
    run_sec_prog_data = [d["section"] for d in all_prog]
    run_sent_prog_data = [d["sentence"] for d in all_prog]

    x = np.arange(3)
    width = 0.38

    ax_b1 = fig.add_subplot(gs_b[0, 0])
    pass_means = [
        np.mean([d["before"]["pass"] for d in run_prog_data]),
        np.mean([d["round1"]["pass"] for d in run_prog_data]),
        np.mean([d["round2"]["pass"] for d in run_prog_data]),
    ]
    pass_stds = [
        np.std([d["before"]["pass"] for d in run_prog_data]),
        np.std([d["round1"]["pass"] for d in run_prog_data]),
        np.std([d["round2"]["pass"] for d in run_prog_data]),
    ]
    fail_means = [
        np.mean([d["before"]["fail"] for d in run_prog_data]),
        np.mean([d["round1"]["fail"] for d in run_prog_data]),
        np.mean([d["round2"]["fail"] for d in run_prog_data]),
    ]
    fail_stds = [
        np.std([d["before"]["fail"] for d in run_prog_data]),
        np.std([d["round1"]["fail"] for d in run_prog_data]),
        np.std([d["round2"]["fail"] for d in run_prog_data]),
    ]

    bp1 = ax_b1.bar(
        x - width / 2,
        pass_means,
        width,
        yerr=pass_stds,
        capsize=3,
        label="All PASS",
        color=COLORS["success"],
    )
    bf1 = ax_b1.bar(
        x + width / 2,
        fail_means,
        width,
        yerr=fail_stds,
        capsize=3,
        label="≥1 FAIL",
        color=COLORS["error"],
    )
    _annotate_bars(ax_b1, bp1, bf1, pass_means, pass_stds, fail_means, fail_stds)

    ax_b1.set_ylabel("Number of Genes", fontweight="bold", fontsize=18)
    ax_b1.set_xticks(x)
    ax_b1.set_xticklabels(
        ["Before\nAuto-\nCorrection", "1st\nAuto-\nCorrection", "2nd\nAuto-\nCorrection"],
        fontsize=13,
    )
    ax_b1.tick_params(axis="y", labelsize=13)
    ax_b1.legend(loc="upper left", fontsize=11)
    ax_b1.set_ylim(
        0,
        (max(pass_means + fail_means) + max(pass_stds + fail_stds)) * 1.35 if pass_means else 1,
    )
    ax_b1.set_title("B1. Gene-Level\nProgression", fontweight="bold", pad=8, fontsize=19)
    ax_b1.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_b1.set_axisbelow(True)

    ax_b2 = fig.add_subplot(gs_b[0, 1])
    pass_sec_means = [
        np.mean([d["before"]["pass"] for d in run_sec_prog_data]),
        np.mean([d["round1"]["pass"] for d in run_sec_prog_data]),
        np.mean([d["round2"]["pass"] for d in run_sec_prog_data]),
    ]
    pass_sec_stds = [
        np.std([d["before"]["pass"] for d in run_sec_prog_data]),
        np.std([d["round1"]["pass"] for d in run_sec_prog_data]),
        np.std([d["round2"]["pass"] for d in run_sec_prog_data]),
    ]
    fail_sec_means = [
        np.mean([d["before"]["fail"] for d in run_sec_prog_data]),
        np.mean([d["round1"]["fail"] for d in run_sec_prog_data]),
        np.mean([d["round2"]["fail"] for d in run_sec_prog_data]),
    ]
    fail_sec_stds = [
        np.std([d["before"]["fail"] for d in run_sec_prog_data]),
        np.std([d["round1"]["fail"] for d in run_sec_prog_data]),
        np.std([d["round2"]["fail"] for d in run_sec_prog_data]),
    ]

    bp2 = ax_b2.bar(
        x - width / 2,
        pass_sec_means,
        width,
        yerr=pass_sec_stds,
        capsize=3,
        label="PASS",
        color=COLORS["success"],
    )
    bf2 = ax_b2.bar(
        x + width / 2,
        fail_sec_means,
        width,
        yerr=fail_sec_stds,
        capsize=3,
        label="FAIL",
        color=COLORS["error"],
    )
    _annotate_bars(ax_b2, bp2, bf2, pass_sec_means, pass_sec_stds, fail_sec_means, fail_sec_stds)

    ax_b2.set_ylabel("Number of Sections", fontweight="bold", fontsize=18)
    ax_b2.set_xticks(x)
    ax_b2.set_xticklabels(
        ["Before\nAuto-\nCorrection", "1st\nAuto-\nCorrection", "2nd\nAuto-\nCorrection"],
        fontsize=13,
    )
    ax_b2.tick_params(axis="y", labelsize=13)
    ax_b2.legend(loc="upper left", fontsize=11)
    ax_b2.set_ylim(
        0,
        (max(pass_sec_means + fail_sec_means) + max(pass_sec_stds + fail_sec_stds)) * 1.35 if pass_sec_means else 1,
    )
    ax_b2.set_title("B2. Section-Level\nProgression", fontweight="bold", pad=8, fontsize=19)
    ax_b2.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_b2.set_axisbelow(True)

    ax_b3 = fig.add_subplot(gs_b[0, 2])
    pass_sent_means = [
        np.mean([d["before"]["pass"] for d in run_sent_prog_data]),
        np.mean([d["round1"]["pass"] for d in run_sent_prog_data]),
        np.mean([d["round2"]["pass"] for d in run_sent_prog_data]),
    ]
    pass_sent_stds = [
        np.std([d["before"]["pass"] for d in run_sent_prog_data]),
        np.std([d["round1"]["pass"] for d in run_sent_prog_data]),
        np.std([d["round2"]["pass"] for d in run_sent_prog_data]),
    ]
    fail_sent_means = [
        np.mean([d["before"]["fail"] for d in run_sent_prog_data]),
        np.mean([d["round1"]["fail"] for d in run_sent_prog_data]),
        np.mean([d["round2"]["fail"] for d in run_sent_prog_data]),
    ]
    fail_sent_stds = [
        np.std([d["before"]["fail"] for d in run_sent_prog_data]),
        np.std([d["round1"]["fail"] for d in run_sent_prog_data]),
        np.std([d["round2"]["fail"] for d in run_sent_prog_data]),
    ]

    bp3 = ax_b3.bar(
        x - width / 2,
        pass_sent_means,
        width,
        yerr=pass_sent_stds,
        capsize=3,
        label="PASS",
        color=COLORS["success"],
    )
    bf3 = ax_b3.bar(
        x + width / 2,
        fail_sent_means,
        width,
        yerr=fail_sent_stds,
        capsize=3,
        label="FAIL",
        color=COLORS["error"],
    )
    _annotate_bars(ax_b3, bp3, bf3, pass_sent_means, pass_sent_stds, fail_sent_means, fail_sent_stds)

    ax_b3.set_ylabel("Number of Sentences", fontweight="bold", fontsize=18)
    ax_b3.set_xticks(x)
    ax_b3.set_xticklabels(
        ["Before\nAuto-\nCorrection", "1st\nAuto-\nCorrection", "2nd\nAuto-\nCorrection"],
        fontsize=13,
    )
    ax_b3.tick_params(axis="y", labelsize=13)
    ax_b3.legend(loc="upper left", fontsize=11)
    ref_max_sent = max(pass_sent_means + fail_sent_means) if (pass_sent_means + fail_sent_means) else 1
    ref_std_sent = max(pass_sent_stds + fail_sent_stds) if (pass_sent_stds + fail_sent_stds) else 0
    ax_b3.set_ylim(0, (ref_max_sent + ref_std_sent) * 1.35)
    ax_b3.set_title("B3. Sentence-Level\nProgression", fontweight="bold", pad=8, fontsize=19)
    ax_b3.grid(True, axis="y", linestyle="--", alpha=0.3)
    ax_b3.set_axisbelow(True)

    fig.suptitle(
        f"Fidelity-Check Analysis: Critical Agent Performance (n={n_runs} runs | genes={n_genes})",
        fontsize=22,
        fontweight="bold",
        y=1.04,
    )

    plt.tight_layout()

    out_dir = os.path.dirname(save_path)
    os.makedirs(out_dir if out_dir else ".", exist_ok=True)
    plt.savefig(save_path, dpi=300, facecolor="white", edgecolor="none", bbox_inches="tight")
    plt.savefig(save_path.replace(".png", ".pdf"), format="pdf", facecolor="white", bbox_inches="tight")
    print(f"✅ Saved: {save_path}")
    print(f"✅ Saved: {save_path.replace('.png', '.pdf')}")

    return fig


def run_critical_agent_analysis(
    *,
    base_dir: str,
    runs: list[str],
    primary_accs_csv: str,
    primary_accs_col: str = "Primary_acc",
    primary_accs_extra: list[str] | None = None,
    save_path: str,
):
    allowed_primary_accs = load_target_primary_accs(
        primary_accs_csv=primary_accs_csv,
        primary_accs_col=primary_accs_col,
        primary_accs_extra=primary_accs_extra or DEFAULT_PRIMARY_ACCS_EXTRA,
    )
    print(f"🎯 Target list size (dedup): {len(allowed_primary_accs):,}")

    return create_combined_factcheck_figure_multi_run_target_only(
        base_dir=base_dir,
        runs=runs,
        allowed_primary_accs=allowed_primary_accs,
        save_path=save_path,
    )
