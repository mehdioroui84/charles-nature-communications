"""Registry/factory helpers for agent construction."""

from .domain import BiochemistryAgent, DiseaseClinicalAgent, StructuralBiologyAgent, make_domain_agent


def build_domain_agents() -> dict:
    return {
        "biochemistry": BiochemistryAgent(),
        "structural_biology": StructuralBiologyAgent(),
        "disease_clinical": DiseaseClinicalAgent(),
        "systems_biology": make_domain_agent(
            "systems_biology",
            "systems_biology",
            "systems biology",
            {"pathway_names": [], "signalling_networks": [], "protein_partners": [], "disease_links": [], "literature_sources": []},
        ),
    }
