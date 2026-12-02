from .pockets import load_or_create_pocket_context, postprocess_pocket_file


def _missing_dependency_tool(tool_name: str, exc: Exception):
    def _raiser(*args, **kwargs):
        raise RuntimeError(
            f"{tool_name} is unavailable because an optional dependency failed to import: {exc}"
        ) from exc

    return _raiser


try:
    from .pubmed import search_pubmed
except Exception as exc:  # pragma: no cover - depends on local optional deps
    search_pubmed = _missing_dependency_tool("search_pubmed", exc)

try:
    from .ctgov import search_ctgov_studies
except Exception as exc:  # pragma: no cover - depends on local optional deps
    search_ctgov_studies = _missing_dependency_tool("search_ctgov_studies", exc)

try:
    from .fda import check_fda_approval, get_fda_drug_profile
except Exception as exc:  # pragma: no cover - depends on local optional deps
    check_fda_approval = _missing_dependency_tool("check_fda_approval", exc)
    get_fda_drug_profile = _missing_dependency_tool("get_fda_drug_profile", exc)
