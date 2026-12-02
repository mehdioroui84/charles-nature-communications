from __future__ import annotations

import glob
import json
import os
import time
from pathlib import Path

from . import runtime as rt


def stitch_from_memory(primary_acc, gene_name, all_pages, overall_txt):
    stitched = {
        "primary_acc": primary_acc,
        "gene_name": gene_name,
        "sections": {},
        "overall_insight": overall_txt,
        "generated_on": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for page_name, page_data in all_pages.items():
        content = page_data.get("content", {})
        tabs = content.get("tabs", {})
        stitched["sections"][page_name.replace(" ", "_")] = {
            "overall_conclusion": content.get("final_conclusion", ""),
            "subsections": {
                tab.replace(" ", "_"): tab_data.get("summary", "")
                for tab, tab_data in tabs.items()
            },
        }
    return stitched


def export_to_json(data, filename):
    with rt.file_write_lock:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w") as json_file:
            json.dump(data, json_file, indent=4)
        print(f"Results exported to {filename}")


def timed_execution(func, *args, **kwargs):
    start_time = time.time()
    result = func(*args, **kwargs)
    elapsed_time = time.time() - start_time
    return result, elapsed_time


def extract_content(response):
    return response.content.strip()


def stitch_gene_summaries(primary_acc: str, results_dir: str = "results", save: bool = True) -> dict:
    page_files = glob.glob(os.path.join(results_dir, f"{primary_acc}_*_summary.json"))
    if not page_files:
        raise FileNotFoundError(f"No page summaries for {primary_acc}")

    stitched = {"primary_acc": primary_acc, "gene_name": None, "sections": {}, "overall_insight": ""}

    for path in page_files:
        try:
            with open(path, "r") as f:
                data = json.load(f)
            stitched["gene_name"] = stitched["gene_name"] or data.get("gene_name")

            page = data.get("page_name")
            if page and "content" in data and "tabs" in data["content"]:
                tabs = data["content"]["tabs"]
                stitched["sections"][page.replace(" ", "_")] = {
                    "overall_conclusion": data["content"].get("final_conclusion", ""),
                    "subsections": {t.replace(" ", "_"): v.get("summary", "") for t, v in tabs.items()},
                }
        except Exception as exc:
            print(f"Error reading {path}: {exc}")

    ins = glob.glob(os.path.join(results_dir, f"{primary_acc}_overall_insight.json"))
    if ins:
        try:
            with open(ins[0], "r") as f:
                insight_data = json.load(f)
            stitched["overall_insight"] = insight_data.get("final_overall_insight", "")
        except Exception as exc:
            print(f"Error reading insight file {ins[0]}: {exc}")

    if save and stitched["gene_name"]:
        out = Path(results_dir) / f"{primary_acc}_stitched.json"
        with open(out, "w") as f:
            json.dump(stitched, f, indent=2)

    return stitched
