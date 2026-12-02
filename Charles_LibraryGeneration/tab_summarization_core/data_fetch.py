from __future__ import annotations

import json
import os
import re
from typing import Callable

import pandas as pd
import requests


EXCLUDED_DISEASE_KEYS = {"mers", "sars", "covid19"}


def read_json(url: str):
    """Fetch JSON from URL with basic error handling."""
    try:
        response = requests.get(url, timeout=(10, 180))
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as exc:
        print(f"Error fetching data from {url}: {exc}")
        return None
    except json.JSONDecodeError as exc:
        print(f"Error parsing JSON from {url}: {exc}")
        return None


def extract_data_from_path(data, path):
    if data is None:
        return {}
    for key in path:
        if isinstance(data, dict):
            data = data.get(key, {})
        else:
            return {}
    return data


def find_latest_cansar_tsv(root_dir: str):
    data_dir = os.path.join(root_dir, "Data")
    pattern = os.path.join(data_dir, "cansar_input_query_out_*.tsv")
    tsv_files = [p for p in os.listdir(data_dir) if p.startswith("cansar_input_query_out_") and p.endswith(".tsv")]

    if not tsv_files:
        fallback = os.path.join(data_dir, "cansar_input_query_out_2025-02-16.tsv")
        if os.path.exists(fallback):
            return fallback
        raise FileNotFoundError(f"No CanSAR TSV files found in {data_dir}")

    paths = [os.path.join(data_dir, f) for f in tsv_files]
    return max(paths, key=os.path.getmtime)


def get_csv_path_for_tsv(tsv_path: str, root_data_dir: str):
    tsv_basename = os.path.basename(tsv_path)
    csv_name = tsv_basename.replace(".tsv", "_structured.csv")
    return os.path.join(root_data_dir, csv_name)


def ensure_structured_csv(root_dir: str, root_data_dir: str):
    tsv_path = find_latest_cansar_tsv(root_dir)
    csv_path = get_csv_path_for_tsv(tsv_path, root_data_dir)

    if os.path.exists(csv_path):
        tsv_mtime = os.path.getmtime(tsv_path)
        csv_mtime = os.path.getmtime(csv_path)
        if csv_mtime >= tsv_mtime:
            return csv_path
        print(f"TSV file is newer than CSV. Regenerating CSV from: {tsv_path}")

    try:
        df = pd.read_csv(
            tsv_path,
            sep="\t",
            header=None,
            usecols=[0, 1, 3, 5, 7, 8, 9, 10, 12, 14],
            names=[
                "direction",
                "interaction_type",
                "confidence_score",
                "description",
                "accession_a",
                "accession_b",
                "gene_a",
                "gene_b",
                "interaction_evidence",
                "pubmed_id",
            ],
            on_bad_lines="skip",
            engine="python",
            dtype=str,
        )
        df["confidence_score"] = pd.to_numeric(df["confidence_score"], errors="coerce")
        df = df.dropna(subset=["accession_a", "accession_b"], how="all")
        df.to_csv(csv_path, index=False)
        return csv_path
    except Exception as exc:
        print(f"Failed to convert TSV to CSV: {exc}")
        raise Exception(f"Could not parse TSV file: {exc}")


def normalize_disease_scores(disease_scores: dict) -> dict:
    if not isinstance(disease_scores, dict) or not disease_scores:
        return {}

    filtered = {
        k: v for k, v in disease_scores.items() if k.lower() not in EXCLUDED_DISEASE_KEYS and isinstance(v, dict)
    }
    if not filtered:
        return {}

    clinical_raw = {}
    combined_raw = {}

    for key, obj in filtered.items():
        score = obj.get("score", 0)
        breakdown = obj.get("breakdown", [])
        try:
            score = float(score)
        except Exception:
            score = 0.0

        try:
            combined = float(breakdown[2]) if isinstance(breakdown, list) and len(breakdown) >= 3 else 0.0
        except Exception:
            combined = 0.0

        clinical_raw[key] = score
        combined_raw[key] = combined

    total_clinical = sum(clinical_raw.values())
    total_combined = sum(combined_raw.values())

    normalized = {}
    for key, obj in filtered.items():
        normalized[key] = {
            "name": obj.get("name"),
            "clinical_score": (clinical_raw[key] / total_clinical) * 100 if total_clinical > 0 else 0.0,
            "combined_molecular_score": (combined_raw[key] / total_combined) * 100 if total_combined > 0 else 0.0,
        }

    return normalized


def extract_disease_type_info(cansar_data: dict) -> dict:
    if not cansar_data or not isinstance(cansar_data, dict):
        return {"disease_scores": {}, "per_disease": {}, "non_disease_specific": {}}

    output = {"disease_scores": {}, "per_disease": {}, "non_disease_specific": {}}
    raw_scores = cansar_data.get("disease_scores", {})
    output["disease_scores"] = normalize_disease_scores(raw_scores)

    nds = cansar_data.get("non_disease_specific", {})
    if isinstance(nds, dict):
        crispr = nds.get("CRISPR", {})
        if isinstance(crispr, dict):
            depmap = crispr.get("depmap")
            if depmap is not None:
                output["non_disease_specific"]["CRISPR"] = {"depmap": depmap}

    disease_full = cansar_data.get("disease_full", {})
    if isinstance(disease_full, dict):
        for disease_key, info in disease_full.items():
            if not isinstance(info, dict):
                continue
            if str(disease_key).lower() in EXCLUDED_DISEASE_KEYS:
                continue

            disease_info = {
                "drugs_and_clinical_candidates": info.get("drugs_and_clinical_candidates", {}),
                "associated_celllines": info.get("associated_celllines", []),
            }
            dereg = info.get("tcga_patient_deregulation", {})
            if isinstance(dereg, dict) and "overall" in dereg:
                disease_info["tcga_deregulation_overall"] = dereg["overall"]

            output["per_disease"][disease_key] = disease_info

    return output


def get_structural_ligandability_data(primary_acc: str) -> dict:
    summary_url = f"https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary"
    summary_resp = read_json(summary_url)
    if not summary_resp:
        return {}

    cansar_block = extract_data_from_path(summary_resp, ["data", "cansar_db"])
    if not cansar_block:
        return {}

    merged = {
        "summary_3d": cansar_block.get("summary_3d"),
        "mutations_3d_map": cansar_block.get("mutations_3d_mapping"),
    }

    chain_regex = re.compile(r"chain", re.IGNORECASE)
    for key, value in cansar_block.items():
        if chain_regex.search(key):
            merged[key] = value

    af_url = f"https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/alphafold_synopsis"
    af_resp = read_json(af_url)
    if af_resp:
        merged["alphafold_synopsis"] = extract_data_from_path(af_resp, ["data", "cansar_db"])

    xc_url = f"https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/xchem_synopsis"
    xc_resp = read_json(xc_url)
    if xc_resp:
        merged["xchem_synopsis"] = extract_data_from_path(xc_resp, ["data", "cansar_db"])

    return merged


def get_pharmacological_agents_data(primary_acc: str) -> dict:
    summary_url = f"https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary"
    summary_resp = read_json(summary_url)
    if not summary_resp:
        return {"FDA-approved drugs": {}, "clinical_candidates": {}, "probes": {}}

    field_paths = {
        "FDA-approved drugs": ["data", "cansar_db", "drugs"],
        "clinical_candidates": ["data", "cansar_db", "clinical_candidates"],
        "probes": ["data", "cansar_db", "probes"],
    }
    return {k: extract_data_from_path(summary_resp, p) for k, p in field_paths.items()}


def get_mutation_data(primary_acc: str) -> dict:
    summary_url = f"https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/summary"
    summary_resp = read_json(summary_url)
    domains = extract_data_from_path(summary_resp, ["data", "cansar_db", "domains"]) if summary_resp else {}

    mut_url = f"https://cansar-2.mdanderson.org/api/v1/molecular-targets/{primary_acc}/mutations"
    mut_resp = read_json(mut_url)
    mutations = extract_data_from_path(mut_resp, ["data", "cansar_db", "mutations"]) if mut_resp else {}
    tcga_lollipop = extract_data_from_path(mut_resp, ["data", "cansar_db", "tcga_lollipop"]) if mut_resp else {}

    map_url = f"https://cansar-2.mdanderson.org/api/v1/uniprot/{primary_acc}/mutations_3d_mapping"
    map_resp = read_json(map_url)
    map_block = extract_data_from_path(map_resp, ["data", "cansar_db", primary_acc]) if map_resp else {}

    return {
        "domains": domains,
        "mutations": mutations,
        "tcga_lollipop": tcga_lollipop,
        "pdb": map_block.get("pdb") if isinstance(map_block, dict) else None,
        "PISA": map_block.get("PISA") if isinstance(map_block, dict) else None,
        "PTMs": map_block.get("PTMs") if isinstance(map_block, dict) else None,
        "sequence": map_block.get("Sequence") if isinstance(map_block, dict) else None,
        "best_chain": map_block.get("Best_chain") if isinstance(map_block, dict) else None,
        "Druggable_cavities": map_block.get("Cavity_data") if isinstance(map_block, dict) else None,
        "ligand_interactions": map_block.get("Ligand_interactions") if isinstance(map_block, dict) else None,
    }


def get_interactome_data(
    primary_acc: str,
    *,
    gene_name: str | None = None,
    confidence_threshold: float = 0.2,
    tab_info: dict | None = None,
    verbose: bool = False,
    ensure_structured_csv_fn: Callable[[], str],
    get_gene_name_fn: Callable[[str, pd.DataFrame], str],
    uniprot_df: pd.DataFrame,
) -> dict:
    if tab_info is not None:
        confidence_threshold = tab_info.get("confidence_threshold", confidence_threshold)
        allowed_types = tab_info.get("allowed_types", None)
    else:
        allowed_types = None

    if gene_name is None:
        gene_name = get_gene_name_fn(primary_acc, uniprot_df)

    if verbose:
        print(f"Processing high-confidence interactome data for {gene_name} ({primary_acc})")

    try:
        csv_path = ensure_structured_csv_fn()
        df = pd.read_csv(csv_path)

        gene_data = df[(df["accession_a"] == primary_acc) | (df["accession_b"] == primary_acc)]
        if gene_data.empty:
            return {
                "gene_name": gene_name,
                "error": f"No interactions found for {primary_acc}",
                "interactome_summary": {"total_interactions": 0},
            }

        if confidence_threshold > 0:
            gene_data = gene_data[(gene_data["confidence_score"] >= confidence_threshold) | (gene_data["confidence_score"].isna())]

        if allowed_types and "interaction_type" in gene_data.columns:
            gene_data = gene_data[gene_data["interaction_type"].isin(allowed_types)]

        if gene_data.empty:
            return {
                "gene_name": gene_name,
                "error": f"No filtered interactions found for {primary_acc} (threshold: {confidence_threshold})",
                "interactome_summary": {"total_interactions": 0},
            }

        partners = []
        for _, row in gene_data.iterrows():
            if row["accession_a"] == primary_acc and pd.notna(row["accession_b"]):
                partners.append(row["accession_b"])
            elif row["accession_b"] == primary_acc and pd.notna(row["accession_a"]):
                partners.append(row["accession_a"])

        unique_partners = set(partners)
        interaction_type_labels = {
            "complex_low": "Low confidence complexation",
            "complex": "In same complex",
            "direct": "Direct binding",
            "reaction": "Enzymatic reactions",
            "synergy": "Drug interactions",
        }
        raw_counts = gene_data["interaction_type"].value_counts().to_dict()
        type_counts = {interaction_type_labels.get(k, k): v for k, v in raw_counts.items()}
        high_conf_count = len(gene_data[gene_data["confidence_score"] >= confidence_threshold])

        return {
            "gene_name": gene_name,
            "confidence_threshold": confidence_threshold,
            "interactome_summary": {
                "total_interactions": len(gene_data),
                "high_confidence_interactions": high_conf_count,
                "unique_interactors": len(unique_partners),
                "interaction_type_distribution": type_counts,
                "most_common_interaction_annotation": max(type_counts.items(), key=lambda x: x[1])[0] if type_counts else None,
            },
            "network_analysis": {
                "interaction_statistics": {
                    "avg_interactions_per_partner": round(len(gene_data) / len(set(partners)), 2) if partners else 0,
                    "partners_with_confidence_scores": len(gene_data[gene_data["confidence_score"].notna()]),
                }
            },
            "data_quality": {
                "total_records_processed": len(gene_data),
                "confidence_filtering": f"≥{confidence_threshold}",
            },
        }
    except Exception as exc:
        return {
            "gene_name": gene_name,
            "error": f"Error processing interactome data: {str(exc)}",
            "interactome_summary": {"total_interactions": 0},
        }
