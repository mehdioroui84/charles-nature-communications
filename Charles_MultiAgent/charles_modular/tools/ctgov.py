"""ClinicalTrials.gov integration helpers."""

import requests

from ..settings import CTGOV_BASE_URL


def search_ctgov_studies(query: str, page_size: int = 10) -> dict:
    params = {
        "query.intr": query,
        "fields": "protocolSection",
        "sort": "@relevance",
        "pageSize": min(int(page_size), 20),
        "format": "json",
        "countTotal": "true",
    }
    resp = requests.get(CTGOV_BASE_URL, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    studies = payload.get("studies", []) or []
    total_count = payload.get("totalCount", None)

    simplified = []
    for s in studies:
        protocol = s.get("protocolSection") or {}
        ident = protocol.get("identificationModule") or {}
        status = protocol.get("statusModule") or {}
        cond = protocol.get("conditionsModule") or {}
        design = protocol.get("designModule") or {}
        arms = protocol.get("armsInterventionsModule") or {}
        outs = protocol.get("outcomesModule") or {}

        nct_id = ident.get("nctId", "N/A")
        title = ident.get("officialTitle", ident.get("briefTitle", "N/A"))
        overall_status = status.get("overallStatus", "N/A")
        start_date = (status.get("startDateStruct") or {}).get("date", "N/A")
        phases = ", ".join((design.get("phases") or []) or ["N/A"])
        enrollment = (design.get("enrollmentInfo") or {}).get("count", None)
        conditions = ", ".join((cond.get("conditions") or []) or ["N/A"])

        interventions_list = (arms.get("interventions") or []) or []
        interventions_names = [iv.get("name") for iv in interventions_list if iv.get("name")]
        interventions = ", ".join(interventions_names) if interventions_names else "N/A"

        primary_outcomes = (outs.get("primaryOutcomes") or []) or []
        primary_outcomes_str = "; ".join(
            f"{o.get('measure','N/A')} ({o.get('timeFrame','N/A')})" for o in primary_outcomes
        ) if primary_outcomes else "N/A"

        simplified.append({
            "nct_id": nct_id,
            "title": title,
            "overall_status": overall_status,
            "start_date": start_date,
            "phases": phases,
            "enrollment": enrollment,
            "conditions": conditions,
            "interventions": interventions,
            "primary_outcomes": primary_outcomes_str,
            "url": f"https://clinicaltrials.gov/study/{nct_id}" if nct_id != "N/A" else "N/A",
        })

    return {"query": query, "totalCount": total_count, "studies": simplified}
