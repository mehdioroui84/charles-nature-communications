from __future__ import annotations

import json
import os
import re

from . import runtime as rt


def add_reference_citations(data, enable_citations=False, ref_path="", ref_prefix="", max_size_mb=5.0):
    if not enable_citations:
        return data, {}

    if data is None:
        data = {}

    data_str = json.dumps(data)
    data_size_mb = len(data_str) / (1024 * 1024)
    if data_size_mb > max_size_mb:
        print(f"Data too large ({data_size_mb:.2f} MB > {max_size_mb} MB), skipping citations")
        return data, {}

    if isinstance(data, dict) and data and all(isinstance(v, (int, float, str)) for v in data.values()):
        modified = {}
        reference_map = {}
        for i, (k, v) in enumerate(data.items(), start=1):
            ref = f"{ref_prefix}.{i}"
            new_key = f"{k} [{ref}]"
            reference_map[ref] = {"path": k, "key": k}
            modified[new_key] = v
        return modified, reference_map

    if isinstance(data, list):
        data = {f"{ref_prefix}.{i+1}": item for i, item in enumerate(data)}

    if not isinstance(data, dict):
        data = {"data": data}

    reference_map = {}

    def add_refs_recursive(obj, current_path="", json_path=""):
        if isinstance(obj, dict):
            new_dict = {}
            child_counter = 0
            for key, value in obj.items():
                current_json_path = f"{json_path}.{key}" if json_path else key
                child_counter += 1
                ref_number = f"{current_path}.{child_counter}" if current_path else f"{ref_prefix}.{child_counter}"
                reference_map[ref_number] = {"path": current_json_path, "key": key}
                new_key = f"{key} [{ref_number}]"
                new_dict[new_key] = add_refs_recursive(value, ref_number, current_json_path)
            return new_dict
        if isinstance(obj, list):
            new_list = []
            for idx, item in enumerate(obj):
                current_json_path = f"{json_path}[{idx}]"
                if isinstance(item, (dict, list)) and item:
                    item_ref = f"{current_path}.{idx+1}" if current_path else str(idx+1)
                    reference_map[item_ref] = {"path": current_json_path, "key": f"[{idx}]"}
                    new_list.append(add_refs_recursive(item, item_ref, current_json_path))
                else:
                    new_list.append(add_refs_recursive(item, current_path, current_json_path))
            return new_list
        return obj

    modified_data = add_refs_recursive(data)
    if not reference_map:
        fallback_key = f"{ref_prefix}.NoData"
        reference_map[fallback_key] = {"path": "__empty__", "key": "no_data"}
        modified_data = {"[no data available]": f"[{fallback_key}]"}
    return modified_data, reference_map


def save_referenced_json(data, filename_prefix, enable_citations=False):
    if not enable_citations:
        return None
    filename = f"{filename_prefix}_with_refs.json"
    with rt.file_write_lock:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Referenced JSON saved: {filename}")
        return filename


def create_citation_prompt_suffix(enable_citations=False):
    if not enable_citations:
        return ""
    return (
        "\n\nCITATION REQUIREMENT:\n"
        "- Source data keys include reference tags like [abc.1], [abc.1.2], etc.\n"
        "- For EACH factual statement or sentence, append its supporting reference tags immediately at the end of that sentence.\n"
        "- Do NOT collect all references at the end of a whole paragraph or section.\n"
        "- Example: 'There are 34 drugs [lig.pha.1][lig.pha.2]'.\n"
        "- Do not invent references; only use tags present in the provided data.\n"
        "- Reuse the exact tags as written, e.g. [sig.pat.1]; do not create descriptive tags such as [path.inoh.1] or cite only 'source'.\n"
        "- When consecutive references share the same prefix, compress them as a readable range, e.g. [lig.pha.1] to [lig.pha.4].\n"
    )


def parse_citations_from_text(text, enable_citations=False):
    if not enable_citations:
        return text, []
    citation_pattern = r"\[([a-z]{3}\.[a-z]{3}(?:\.\d+)+(?:\.NoData)?)\]"
    citations = re.findall(citation_pattern, text)
    unique_citations = sorted(set(citations))
    return text, unique_citations


def save_citation_report(primary_acc, gene_name, all_reference_maps, all_citation_usage, enable_citations=False):
    if not enable_citations:
        return

    report = {
        "primary_acc": primary_acc,
        "gene_name": gene_name,
        "citation_analysis": {
            "reference_maps": all_reference_maps,
            "citations_used": all_citation_usage,
            "coverage_stats": {},
        },
    }

    total_references = 0
    total_used = set()
    for page_name, page_refs in all_reference_maps.items():
        page_total = 0
        page_used = set()

        for tab_name, tab_refs in page_refs.items():
            if isinstance(tab_refs, dict):
                tab_ref_keys = set(tab_refs.keys())
            elif isinstance(tab_refs, list):
                tab_ref_keys = set(str(x) for x in tab_refs)
            else:
                tab_ref_keys = set()

            page_total += len(tab_ref_keys)
            total_references += len(tab_ref_keys)

            tab_used = set(all_citation_usage.get(page_name, {}).get(tab_name, []))
            page_used.update(tab_used)
            total_used.update(tab_used)

        report["citation_analysis"]["coverage_stats"][page_name] = {
            "total_references": page_total,
            "used_references": len(page_used),
            "coverage_percent": round((len(page_used) / page_total * 100), 1) if page_total > 0 else 0,
        }

    report["citation_analysis"]["overall_stats"] = {
        "total_references_created": total_references,
        "total_references_used": len(total_used),
        "overall_coverage_percent": round((len(total_used) / total_references * 100), 1) if total_references > 0 else 0,
    }

    report_path = os.path.join(rt.RESULTS_DIR, f"{primary_acc}_{gene_name.replace(' ', '_')}_citation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Citation report saved: {report_path}")
