"""Generate decoy-transfer plots for prompt-ablation runs."""

from __future__ import annotations

import argparse
import os

from cansar_analysis.decoy_transfer import (
    DEFAULT_DECOY_ERROR_MAP,
    _repair_label,
    build_csv_for_summary_root,
    create_combined_decoy_figure,
)


ROOT_DIR = "/Users/suorouji/Library/CloudStorage/OneDrive-InsideMDAnderson/projects/llm/cansar_agent"
DEFAULT_ABLATION_BASE = os.path.join(ROOT_DIR, "results", "decoy_prompt_ablation")
DEFAULT_ERROR_MAP_PATH = os.path.join(ROOT_DIR, "Data", "decoy_map_expanded_plus_celllines.json")
PROMPT_MODES = ("weak_ablation", "minimal_baseline")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate decoy-transfer figures for weak-ablation/minimal-baseline runs."
    )
    parser.add_argument(
        "--prompt-mode",
        choices=[*PROMPT_MODES, "all"],
        default="all",
        help="Which prompt-ablation output(s) to plot.",
    )
    parser.add_argument(
        "--ablation-base",
        default=DEFAULT_ABLATION_BASE,
        help="Base folder used by Run_decoy_prompt_ablation.py.",
    )
    parser.add_argument("--run-ids", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--chunk-id", type=int, default=9999)
    parser.add_argument(
        "--repair-level",
        default="none",
        help="Repair level to analyze: none|repair_1|repair_2.",
    )
    parser.add_argument("--error-map-path", default=DEFAULT_ERROR_MAP_PATH)
    parser.add_argument("--top-n", type=int, default=12)
    parser.add_argument(
        "--row-filter-policy",
        choices=["legacy_positive_only", "exclude_empty_keep_zero", "all_rows"],
        default="exclude_empty_keep_zero",
        help=(
            "How to handle rows before plotting: "
            "legacy_positive_only drops accuracy<=0, "
            "exclude_empty_keep_zero drops only rows with no signal at all, "
            "all_rows keeps everything."
        ),
    )
    parser.add_argument(
        "--figures-dir",
        default=os.path.join(ROOT_DIR, "results", "figures"),
        help="Where to save the PNG/PDF figures.",
    )
    return parser.parse_args()


def normalize_repair_level(value: str) -> str | None:
    lowered = str(value).strip().lower()
    if lowered in {"", "none", "baseline", "null"}:
        return None
    return value


def run_mode(
    *,
    prompt_mode: str,
    ablation_base: str,
    run_ids: list[int],
    chunk_id: int,
    repair_level: str | None,
    error_map_path: str,
    top_n: int,
    row_filter_policy: str,
    figures_dir: str,
) -> None:
    summary_root = os.path.join(ablation_base, prompt_mode)
    if not os.path.isdir(summary_root):
        raise FileNotFoundError(f"Ablation output folder not found: {summary_root}")

    df = build_csv_for_summary_root(
        summary_root=summary_root,
        run_ids=run_ids,
        chunk_id=chunk_id,
        repair_level=repair_level,
        error_map_path=error_map_path,
    )

    repair_label = _repair_label(repair_level)
    summary_csv_path = os.path.join(summary_root, f"decoy_transfer_summary_{repair_label}_combined.csv")
    df.to_csv(summary_csv_path, index=False)
    print(f"Summary CSV saved: {summary_csv_path}")

    os.makedirs(figures_dir, exist_ok=True)
    save_path = os.path.join(figures_dir, f"decoy_combined_figure_{prompt_mode}_{repair_label}.png")
    create_combined_decoy_figure(
        df,
        save_path=save_path,
        top_n=top_n,
        # Keep panel C aligned with the original publication-style decoy figure:
        # core hand-picked term pairs only, not the expanded cell-line map.
        error_map=DEFAULT_DECOY_ERROR_MAP,
        row_filter_policy=row_filter_policy,
    )


def main() -> None:
    args = parse_args()
    repair_level = normalize_repair_level(args.repair_level)
    prompt_modes = list(PROMPT_MODES) if args.prompt_mode == "all" else [args.prompt_mode]

    for prompt_mode in prompt_modes:
        run_mode(
            prompt_mode=prompt_mode,
            ablation_base=args.ablation_base,
            run_ids=args.run_ids,
            chunk_id=args.chunk_id,
            repair_level=repair_level,
            error_map_path=args.error_map_path,
            top_n=args.top_n,
            row_filter_policy=args.row_filter_policy,
            figures_dir=args.figures_dir,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
