"""FDA/OpenFDA helpers for approval checks and lightweight drug profiles."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import quote_plus

import requests

from ..helpers import sanitize_input

OPENFDA_DRUGSFDA_URL = "https://api.fda.gov/drug/drugsfda.json"
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"


def _coerce_drug_names(drug_names: Any) -> List[str]:
    if isinstance(drug_names, str):
        raw = [part.strip() for part in drug_names.split(",")]
    elif isinstance(drug_names, Iterable):
        raw = [str(part).strip() for part in drug_names]
    else:
        raw = [str(drug_names).strip()]

    normalized = []
    for name in raw:
        clean = sanitize_input(name).strip()
        if clean:
            normalized.append(clean)

    deduped: List[str] = []
    seen = set()
    for name in normalized:
        key = name.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(name)
    return deduped


def _request_openfda(url: str, *, search: str, limit: int = 1, timeout: int = 20) -> Dict[str, Any]:
    response = requests.get(url, params={"search": search, "limit": limit}, timeout=timeout)
    response.raise_for_status()
    return response.json()


def _build_name_search(name: str, fields: List[str]) -> str:
    safe = name.replace('"', "")
    return "+OR+".join(f'{field}:"{safe}"' for field in fields)


def _pick_best_result(results: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    return results[0] if results else None


def _first_non_empty(record: Dict[str, Any], fields: List[str]) -> Optional[Any]:
    for field in fields:
        value = record.get(field)
        if value:
            return value
    return None


def _flatten_text(value: Any, max_len: int = 700) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        text = " ".join(str(v).strip() for v in value if str(v).strip())
    else:
        text = str(value).strip()
    text = " ".join(text.split())
    return text[:max_len].strip()


def _extract_approval_date(record: Dict[str, Any]) -> Optional[str]:
    submissions = record.get("submissions") or []
    approved_dates: List[str] = []
    for sub in submissions:
        status = str(sub.get("submission_status", "")).lower()
        date = str(sub.get("submission_status_date", "")).strip()
        if "approve" in status and date:
            approved_dates.append(date)
    if approved_dates:
        return sorted(approved_dates)[0]

    products = record.get("products") or []
    for product in products:
        date = str(product.get("approval_date", "")).strip()
        if date:
            return date
    return None


def _extract_active_ingredients(record: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    for product in record.get("products") or []:
        for ingredient in product.get("active_ingredients") or []:
            name = str(ingredient.get("name", "")).strip()
            if name:
                names.append(name)
    return sorted(set(names))


def _extract_product_values(record: Dict[str, Any], key: str) -> List[str]:
    values = []
    for product in record.get("products") or []:
        value = product.get(key)
        if isinstance(value, list):
            values.extend(str(v).strip() for v in value if str(v).strip())
        elif value:
            values.append(str(value).strip())
    return sorted(set(values))


def _extract_label_sections(label_record: Dict[str, Any]) -> Dict[str, str]:
    return {
        "indications_summary": _flatten_text(label_record.get("indications_and_usage")),
        "mechanism_summary": _flatten_text(
            _first_non_empty(
                label_record,
                [
                    "mechanism_of_action",
                    "clinical_pharmacology",
                    "description",
                    "pharmacodynamics",
                ],
            )
        ),
        "safety_summary": _flatten_text(
            _first_non_empty(
                label_record,
                [
                    "boxed_warning",
                    "warnings_and_cautions",
                    "warnings",
                    "adverse_reactions",
                ],
            )
        ),
    }


def _build_openfda_record_url(endpoint: str, search: str) -> str:
    return f"https://api.fda.gov/{endpoint}.json?search={quote_plus(search)}&limit=1"


def _search_drugsfda_record(drug_name: str, timeout: int = 20) -> Optional[Dict[str, Any]]:
    searches = [
        _build_name_search(drug_name, ["openfda.brand_name.exact", "openfda.generic_name.exact"]),
        _build_name_search(drug_name, ["products.brand_name", "products.active_ingredients.name"]),
        f'"{drug_name}"',
    ]
    for search in searches:
        try:
            payload = _request_openfda(OPENFDA_DRUGSFDA_URL, search=search, limit=3, timeout=timeout)
        except requests.exceptions.RequestException:
            continue
        result = _pick_best_result(payload.get("results") or [])
        if result:
            result["_query"] = search
            return result
    return None


def _search_label_record(drug_name: str, timeout: int = 20) -> Optional[Dict[str, Any]]:
    searches = [
        _build_name_search(
            drug_name,
            [
                "openfda.brand_name.exact",
                "openfda.generic_name.exact",
                "openfda.substance_name.exact",
            ],
        ),
        f'"{drug_name}"',
    ]
    for search in searches:
        try:
            payload = _request_openfda(OPENFDA_LABEL_URL, search=search, limit=3, timeout=timeout)
        except requests.exceptions.RequestException:
            continue
        result = _pick_best_result(payload.get("results") or [])
        if result:
            result["_query"] = search
            return result
    return None


def check_fda_approval(drug_names: Any, timeout: int = 20) -> Dict[str, Dict[str, Any]]:
    """Check whether one or more drug names appear in FDA approval records."""
    results: Dict[str, Dict[str, Any]] = {}
    for name in _coerce_drug_names(drug_names):
        try:
            record = _search_drugsfda_record(name, timeout=timeout)
        except requests.exceptions.RequestException as exc:
            results[name] = {
                "query": name,
                "approval_found": False,
                "status": "api_error",
                "matched_names": {"brand": [], "generic": []},
                "notes": [f"API error occurred: {exc}"],
            }
            continue

        if not record:
            results[name] = {
                "query": name,
                "approval_found": False,
                "status": "not_found",
                "matched_names": {"brand": [], "generic": []},
                "notes": ["Not found in FDA approval records"],
            }
            continue

        openfda = record.get("openfda") or {}
        results[name] = {
            "query": name,
            "approval_found": True,
            "status": "approved_record_found",
            "matched_names": {
                "brand": sorted(set(openfda.get("brand_name") or _extract_product_values(record, "brand_name"))),
                "generic": sorted(set(openfda.get("generic_name") or _extract_active_ingredients(record))),
            },
            "sponsor": str(record.get("sponsor_name", "")).strip(),
            "approval_date": _extract_approval_date(record),
            "fda_record_url": _build_openfda_record_url("drug/drugsfda", record.get("_query", f'"{name}"')),
            "notes": [],
        }
    return results


def get_fda_drug_profile(drug_name: str, timeout: int = 20) -> Dict[str, Any]:
    """Return a compact FDA-backed profile for a drug when records are available."""
    name = _coerce_drug_names([drug_name])
    if not name:
        return {
            "query": "",
            "approval_found": False,
            "status": "invalid_query",
            "matched_names": {"brand": [], "generic": []},
            "notes": ["No valid drug name was provided"],
        }
    query = name[0]

    approval_map = check_fda_approval(query, timeout=timeout)
    approval_info = approval_map[query]
    if not approval_info.get("approval_found"):
        return approval_info

    record = _search_drugsfda_record(query, timeout=timeout) or {}
    label_record = _search_label_record(query, timeout=timeout)
    label_sections = _extract_label_sections(label_record or {})

    openfda = record.get("openfda") or {}
    matched_brand = sorted(set(openfda.get("brand_name") or _extract_product_values(record, "brand_name")))
    matched_generic = sorted(set(openfda.get("generic_name") or _extract_active_ingredients(record)))
    dosage_forms = _extract_product_values(record, "dosage_form")
    routes = _extract_product_values(record, "route")

    if label_record:
        label_openfda = label_record.get("openfda") or {}
        if not matched_brand:
            matched_brand = sorted(set(label_openfda.get("brand_name") or []))
        if not matched_generic:
            matched_generic = sorted(set(label_openfda.get("generic_name") or label_openfda.get("substance_name") or []))
        if not routes:
            routes = sorted(set(label_openfda.get("route") or []))
        if not dosage_forms:
            dosage_forms = sorted(set(label_openfda.get("dosage_form") or []))

    return {
        "query": query,
        "approval_found": True,
        "status": "approved_record_found",
        "matched_names": {
            "brand": matched_brand,
            "generic": matched_generic,
        },
        "sponsor": str(record.get("sponsor_name", "")).strip(),
        "active_ingredients": _extract_active_ingredients(record) or matched_generic,
        "dosage_forms": dosage_forms,
        "routes": routes,
        "approval_date": _extract_approval_date(record),
        "indications_summary": label_sections["indications_summary"],
        "mechanism_summary": label_sections["mechanism_summary"],
        "safety_summary": label_sections["safety_summary"],
        "label_url": _build_openfda_record_url("drug/label", (label_record or {}).get("_query", f'"{query}"')),
        "fda_record_url": _build_openfda_record_url("drug/drugsfda", record.get("_query", f'"{query}"')),
        "notes": approval_info.get("notes", []),
    }
