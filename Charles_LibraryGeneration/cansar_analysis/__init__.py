"""Modular analysis package for critical-agent, decoy-transfer, and decoy-audit workflows."""


def run_critical_agent_analysis(*args, **kwargs):
    from .critical_agent import run_critical_agent_analysis as _run

    return _run(*args, **kwargs)


def run_decoy_transfer_analysis(*args, **kwargs):
    from .decoy_transfer import run_decoy_transfer_analysis as _run

    return _run(*args, **kwargs)


def run_decoy_audit_pipeline(*args, **kwargs):
    from .decoy_audit import run_decoy_audit_pipeline as _run

    return _run(*args, **kwargs)


__all__ = [
    "run_critical_agent_analysis",
    "run_decoy_transfer_analysis",
    "run_decoy_audit_pipeline",
]
