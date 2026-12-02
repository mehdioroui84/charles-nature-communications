from __future__ import annotations

import concurrent.futures
import glob
import json
import os
import re
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd


def load_error_map_with_meta(path: str) -> tuple[dict[str, str], list[str]]:
    with open(path, "r", encoding="utf-8") as f:
        blob = json.load(f)

    no_expand: list[str] = []
    mapping: dict[str, str] = {}

    if isinstance(blob, dict) and "__meta__" in blob:
        meta = blob.get("__meta__", {}) or {}
        no_expand = meta.get("no_expand_keys", []) or []
        mapping = {k: v for k, v in blob.items() if k != "__meta__"}
    elif isinstance(blob, dict) and "map" in blob:
        mapping = blob.get("map", {}) or {}
        no_expand = blob.get("meta", {}).get("do_not_expand", []) or []
    elif isinstance(blob, dict):
        mapping = blob
    else:
        raise ValueError(f"Error map file is not a dict: {path}")

    mapping = {k: v for k, v in mapping.items() if isinstance(k, str) and isinstance(v, str)}
    no_expand = [x for x in no_expand if isinstance(x, str)]
    return mapping, no_expand


def expand_error_map(error_map: dict[str, str], no_expand_keys: list[str] | None = None) -> dict[str, str]:
    no_expand_keys = set(no_expand_keys or [])
    expanded: dict[str, str] = {}

    for src, tgt in error_map.items():
        expanded[src] = tgt

        if src in no_expand_keys:
            continue

        expanded[f"{src}s"] = f"{tgt}s"

        if " " in src:
            expanded[src.replace(" ", "-")] = tgt.replace(" ", "-")
            expanded[src.replace(" ", "/")] = tgt.replace(" ", "/")

    return expanded


def load_cellline_map_from_csv(csv_path: str) -> dict[str, str]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Cell line CSV not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype=str)
    cols = {c.lower(): c for c in df.columns}
    if "name" not in cols or "decoy" not in cols:
        raise ValueError(f"Cell line CSV must contain name+decoy. Found: {list(df.columns)}")

    name_col = cols["name"]
    decoy_col = cols["decoy"]

    out: dict[str, str] = {}
    for _, row in df.iterrows():
        name = str(row.get(name_col, "")).strip()
        dec = str(row.get(decoy_col, "")).strip()
        if not name or not dec or dec.lower() == "nan":
            continue
        out[name] = f"CELL{dec}"

    return out


def get_cellline_names_from_csv(csv_path: str) -> list[str]:
    df = pd.read_csv(csv_path, dtype=str)
    cols = {c.lower(): c for c in df.columns}
    if "name" not in cols:
        raise ValueError(f"Cell line CSV missing 'name' column. Found: {list(df.columns)}")

    return [
        str(x).strip()
        for x in df[cols["name"]].tolist()
        if str(x).strip() and str(x).strip().lower() != "nan"
    ]


def build_combined_decoy_map(
    *,
    error_map_path: str,
    cell_lines_csv: str,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], list[str]]:
    raw_map, no_expand_keys = load_error_map_with_meta(error_map_path)
    expanded_general_map = expand_error_map(raw_map, no_expand_keys=no_expand_keys)
    cell_map = load_cellline_map_from_csv(cell_lines_csv)

    final_map: dict[str, str] = {}
    final_map.update(expanded_general_map)
    final_map.update(cell_map)

    return expanded_general_map, cell_map, final_map, no_expand_keys


def write_combined_decoy_map(
    *,
    error_map_path: str,
    cell_lines_csv: str,
    output_json: str,
    include_meta: bool = True,
) -> str:
    expanded_general_map, cell_map, final_map, no_expand_keys = build_combined_decoy_map(
        error_map_path=error_map_path,
        cell_lines_csv=cell_lines_csv,
    )

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    payload: dict[str, Any] = {}
    payload.update(final_map)

    if include_meta:
        payload["__meta__"] = {"no_expand_keys": list(no_expand_keys)}

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved combined decoy map: {output_json}")
    print(
        "   general_expanded=",
        len(expanded_general_map),
        "cell_map=",
        len(cell_map),
        "final=",
        len(final_map),
    )
    return output_json


def normalize_key(s: str) -> str:
    s = str(s).lower()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_patterns(error_map: dict[str, str]):
    patterns = []
    for src, tgt in error_map.items():
        if not isinstance(src, str) or not isinstance(tgt, str):
            continue

        key_norm = normalize_key(src)
        tokens = re.findall(r"[a-z0-9]+", key_norm)
        if not tokens:
            continue

        sep = r"(?:[^a-z0-9]+)?"
        body = sep.join(map(re.escape, tokens))

        if len(tokens) == 1:
            pattern = re.compile(rf"{body}(?:es|s)?", re.IGNORECASE)
        else:
            pattern = re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])", re.IGNORECASE)

        patterns.append((pattern, tgt, src))

    patterns.sort(key=lambda x: len(x[0].pattern), reverse=True)
    return patterns


def inject_with_prebuilt_patterns(obj: Any, patterns: list[tuple[re.Pattern, str, str]]) -> Any:
    def replace_text(text: str) -> str:
        out = text
        for pat, repl, _src in patterns:
            out = pat.sub(repl, out)
        return out

    if isinstance(obj, dict):
        return {replace_text(k): inject_with_prebuilt_patterns(v, patterns) for k, v in obj.items()}
    if isinstance(obj, list):
        return [inject_with_prebuilt_patterns(x, patterns) for x in obj]
    if isinstance(obj, str):
        return replace_text(obj)
    return obj


def ripgrep_available() -> bool:
    try:
        subprocess.run(["rg", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False


def write_patterns_file(lines: list[str], out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for x in lines:
            s = str(x).strip()
            if s:
                f.write(s + "\n")


def rg_files_with_any_terms(
    search_dir: str,
    terms: list[str],
    out_path: str,
    *,
    case_insensitive: bool = True,
) -> set[str]:
    if not ripgrep_available():
        raise RuntimeError("ripgrep (rg) not found on PATH.")

    search_dir = os.path.abspath(search_dir)
    out_path = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    pat_path = os.path.join(os.path.dirname(out_path), "_rg_terms.txt")
    write_patterns_file(terms, pat_path)

    cmd = ["rg"]
    if case_insensitive:
        cmd.append("-i")
    cmd += ["--fixed-strings", "-f", pat_path, "--files-with-matches", search_dir]

    with open(out_path, "w", encoding="utf-8") as fout:
        res = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE, text=True)

    if res.returncode not in (0, 1):
        raise RuntimeError(f"rg failed (code={res.returncode}): {res.stderr.strip()}")

    matched: set[str] = set()
    with open(out_path, "r", encoding="utf-8") as f:
        for line in f:
            p = line.strip()
            if p:
                matched.add(os.path.abspath(p))

    return matched


def prefilter_raw_files_with_terms_python(
    raw_dir: str,
    terms: list[str],
    out_allowlist_path: str,
) -> set[str]:
    terms_l = [str(t).strip().lower() for t in terms if str(t).strip()]
    matched: set[str] = set()
    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))

    for fp in raw_files:
        try:
            txt = Path(fp).read_text(encoding="utf-8", errors="ignore").lower()
        except Exception:
            continue
        if any(t in txt for t in terms_l):
            matched.add(os.path.abspath(fp))

    with open(out_allowlist_path, "w", encoding="utf-8") as f:
        for p in sorted(matched):
            f.write(p + "\n")

    return matched


def normalize_for_detection(s: str) -> str:
    s = str(s).lower()
    s = s.replace("–", "-").replace("—", "-")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def build_survivor_regex(term: str):
    t = normalize_for_detection(term)
    tokens = re.findall(r"[a-z0-9]+", t)
    if not tokens:
        return None

    sep = r"[_\-\s/]*"
    body = sep.join(map(re.escape, tokens))
    if len(tokens) == 1:
        return re.compile(body, re.IGNORECASE)
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])", re.IGNORECASE)


def audit_survivors(
    raw_obj: Any,
    decoy_obj: Any,
    error_map: dict[str, str],
    *,
    only_terms: set[str] | None = None,
) -> list[dict[str, Any]]:
    raw_txt = json.dumps(raw_obj, ensure_ascii=False)
    dec_txt = json.dumps(decoy_obj, ensure_ascii=False)

    rows: list[dict[str, Any]] = []
    for src, tgt in error_map.items():
        if only_terms is not None and src not in only_terms:
            continue

        src_re = build_survivor_regex(src)
        tgt_re = build_survivor_regex(tgt)
        if src_re is None:
            continue

        rows.append(
            {
                "original": src,
                "decoy": tgt,
                "raw_original_count": len(src_re.findall(raw_txt)),
                "decoy_original_survivors": len(src_re.findall(dec_txt)),
                "decoy_decoy_count": len(tgt_re.findall(dec_txt)) if tgt_re else 0,
            }
        )

    return rows


def _load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def _parse_raw_key_from_path(path: str) -> tuple[str, str, str]:
    base = os.path.splitext(os.path.basename(path))[0]
    parts = base.split("__")
    if len(parts) >= 3:
        return parts[0], parts[1], parts[2]
    if len(parts) == 2:
        return parts[0], parts[1], ""
    return parts[0], "", ""


def _decoy_one_file(
    raw_path: str,
    decoy_dir: str,
    patterns_general,
    patterns_cell,
    allow_cellline_files: set[str],
) -> tuple[str, str]:
    raw_obj = _load_json(raw_path)

    decoyed = inject_with_prebuilt_patterns(deepcopy(raw_obj), patterns_general)
    if os.path.abspath(raw_path) in allow_cellline_files:
        decoyed = inject_with_prebuilt_patterns(decoyed, patterns_cell)

    out_name = os.path.basename(raw_path)
    dec_path = os.path.join(decoy_dir, out_name)
    _save_json(decoyed, dec_path)
    return raw_path, dec_path


def _audit_one_pair(
    raw_path: str,
    dec_path: str,
    general_map: dict[str, str],
    cell_map: dict[str, str],
    allow_cellline_files: set[str],
) -> list[dict[str, Any]]:
    raw_obj = _load_json(raw_path)
    dec_obj = _load_json(dec_path)

    rows = audit_survivors(raw_obj, dec_obj, general_map)
    if os.path.abspath(raw_path) in allow_cellline_files:
        rows += audit_survivors(raw_obj, dec_obj, cell_map)

    acc, page_name, tab_name = _parse_raw_key_from_path(raw_path)
    for r in rows:
        r.update(
            {
                "primary_acc": acc,
                "page": page_name,
                "tab": tab_name,
                "raw_file": os.path.basename(raw_path),
            }
        )
    return rows


def rg_total_match_counts(
    search_dir: str,
    terms: list[str],
    out_counts_csv: str,
    *,
    case_insensitive: bool = True,
) -> str:
    if not ripgrep_available():
        raise RuntimeError("ripgrep (rg) not found on PATH.")

    rows: list[dict[str, Any]] = []
    for term in terms:
        t = str(term).strip()
        if not t:
            continue

        cmd = ["rg"]
        if case_insensitive:
            cmd.append("-i")
        cmd += ["--fixed-strings", "-o", t, os.path.abspath(search_dir)]

        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode == 0:
            count = 0 if not res.stdout else len(res.stdout.splitlines())
        elif res.returncode == 1:
            count = 0
        else:
            raise RuntimeError(f"rg failed for term={t!r} (code={res.returncode}): {res.stderr.strip()}")

        rows.append({"term": t, "total_matches": count})

    os.makedirs(os.path.dirname(out_counts_csv), exist_ok=True)
    pd.DataFrame(rows).to_csv(out_counts_csv, index=False)
    return out_counts_csv


def run_decoy_audit_pipeline(
    *,
    raw_dir: str,
    decoy_dir: str,
    audit_dir: str,
    error_map_path: str,
    cell_lines_csv: str,
    write_combined_map_path: str | None = None,
    use_ripgrep_prefilter: bool = True,
    decoy_workers: int = 32,
    audit_workers: int = 32,
) -> dict[str, Any]:
    os.makedirs(decoy_dir, exist_ok=True)
    os.makedirs(audit_dir, exist_ok=True)

    expanded_general_map, cell_map, final_map, no_expand_keys = build_combined_decoy_map(
        error_map_path=error_map_path,
        cell_lines_csv=cell_lines_csv,
    )

    if write_combined_map_path:
        payload: dict[str, Any] = {}
        payload.update(final_map)
        payload["__meta__"] = {"no_expand_keys": list(no_expand_keys)}
        with open(write_combined_map_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"✅ Combined map written: {write_combined_map_path}")

    print(
        f"[MAP] general_expanded={len(expanded_general_map)} cell_map={len(cell_map)} final={len(final_map)}"
    )

    raw_files = sorted(glob.glob(os.path.join(raw_dir, "*.json")))
    if not raw_files:
        raise FileNotFoundError(f"No raw JSON files found in: {raw_dir}")

    cell_names = get_cellline_names_from_csv(cell_lines_csv)
    allowlist_path = os.path.join(audit_dir, "raw_files_with_celllines.txt")

    if use_ripgrep_prefilter and ripgrep_available():
        allow_cellline_files = rg_files_with_any_terms(raw_dir, cell_names, allowlist_path)
        print(f"[PREFILTER] rg allowlisted files: {len(allow_cellline_files)}")
    else:
        allow_cellline_files = prefilter_raw_files_with_terms_python(raw_dir, cell_names, allowlist_path)
        print(f"[PREFILTER] python allowlisted files: {len(allow_cellline_files)}")

    patterns_general = build_patterns(expanded_general_map)
    patterns_cell = build_patterns(cell_map)

    decoy_pairs: list[tuple[str, str]] = []
    print(f"\nPHASE 1/2: Decoy injection | files={len(raw_files)} workers={decoy_workers}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=decoy_workers) as ex:
        futs = {
            ex.submit(
                _decoy_one_file,
                fp,
                decoy_dir,
                patterns_general,
                patterns_cell,
                allow_cellline_files,
            ): fp
            for fp in raw_files
        }
        for fut in concurrent.futures.as_completed(futs):
            fp = futs[fut]
            try:
                decoy_pairs.append(fut.result())
            except Exception as e:
                print(f"[DECOY ERROR] {fp}: {e}")

    print(f"✅ Decoy output files: {len(decoy_pairs)}")

    print(f"\nPHASE 2/2: Survivor audit | pairs={len(decoy_pairs)} workers={audit_workers}")
    all_audit_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=audit_workers) as ex:
        futs = {
            ex.submit(
                _audit_one_pair,
                raw_fp,
                dec_fp,
                expanded_general_map,
                cell_map,
                allow_cellline_files,
            ): (raw_fp, dec_fp)
            for raw_fp, dec_fp in decoy_pairs
        }
        for fut in concurrent.futures.as_completed(futs):
            pair = futs[fut]
            try:
                all_audit_rows.extend(fut.result())
            except Exception as e:
                print(f"[AUDIT ERROR] {pair}: {e}")

    audit_df = pd.DataFrame(all_audit_rows)
    audit_csv = os.path.join(audit_dir, "survivor_audit_all.csv")
    audit_df.to_csv(audit_csv, index=False)

    total_genes = len(set(audit_df["primary_acc"])) if not audit_df.empty else 0
    total_original_occurrences = int(audit_df["raw_original_count"].sum()) if not audit_df.empty else 0
    total_survivors = int(audit_df["decoy_original_survivors"].sum()) if not audit_df.empty else 0
    total_substitutions = total_original_occurrences - total_survivors
    unique_original_terms_present = (
        int((audit_df.groupby("original")["raw_original_count"].sum() > 0).sum()) if not audit_df.empty else 0
    )

    per_term = (
        audit_df.groupby(["original", "decoy"], as_index=False)
        .agg(
            total_raw_original=("raw_original_count", "sum"),
            total_survivors=("decoy_original_survivors", "sum"),
            total_decoy_count=("decoy_decoy_count", "sum"),
        )
        if not audit_df.empty
        else pd.DataFrame(
            columns=[
                "original",
                "decoy",
                "total_raw_original",
                "total_survivors",
                "total_decoy_count",
            ]
        )
    )

    if not per_term.empty:
        per_term["total_substitutions"] = per_term["total_raw_original"] - per_term["total_survivors"]
        per_term = per_term.sort_values("total_substitutions", ascending=False)

    per_term_csv = os.path.join(audit_dir, "replacement_totals_by_term.csv")
    per_term.to_csv(per_term_csv, index=False)

    report_txt = os.path.join(audit_dir, "replacement_report.txt")
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write(f"Genes processed: {total_genes}\n")
        f.write(f"Total original occurrences found: {total_original_occurrences}\n")
        f.write(f"Total survivors after decoy: {total_survivors}\n")
        f.write(f"Total substitutions performed: {total_substitutions}\n")
        f.write(f"Unique original terms present: {unique_original_terms_present}\n")
        f.write(f"Allowlisted raw files (cell lines present): {len(allow_cellline_files)}\n")
        f.write(f"Allowlist path: {allowlist_path}\n")

    survivor_list_txt = os.path.join(audit_dir, "decoy_files_with_ANY_original_terms.txt")
    survivor_count = 0
    final_counts_csv = os.path.join(audit_dir, "decoy_original_term_total_match_counts.csv")

    all_original_terms = list(expanded_general_map.keys()) + list(cell_map.keys())
    if ripgrep_available():
        survivor_files = rg_files_with_any_terms(decoy_dir, all_original_terms, survivor_list_txt)
        survivor_count = len(survivor_files)
        rg_total_match_counts(decoy_dir, all_original_terms, final_counts_csv)
    else:
        with open(survivor_list_txt, "w", encoding="utf-8") as f:
            f.write("")

    print("\n📌 Replacement totals")
    print(f"- Genes processed: {total_genes}")
    print(f"- Total original occurrences found: {total_original_occurrences}")
    print(f"- Total survivors after decoy: {total_survivors}")
    print(f"- Total substitutions performed: {total_substitutions}")
    print(f"- Unique original terms present: {unique_original_terms_present}")
    print(f"- Allowlisted (cell line) raw files: {len(allow_cellline_files)}")
    print(f"- Survivor files after decoy (rg): {survivor_count}")

    return {
        "raw_dir": raw_dir,
        "decoy_dir": decoy_dir,
        "audit_dir": audit_dir,
        "audit_csv": audit_csv,
        "per_term_csv": per_term_csv,
        "report_txt": report_txt,
        "survivor_list_txt": survivor_list_txt,
        "final_counts_csv": final_counts_csv,
        "total_genes": total_genes,
        "total_original_occurrences": total_original_occurrences,
        "total_survivors": total_survivors,
        "total_substitutions": total_substitutions,
    }
