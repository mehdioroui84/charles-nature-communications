"""Modularized package extracted from Charles.ipynb."""

try:
    from .graph_runtime import app, run_chat
except Exception:
    app = None

    def run_chat():
        raise RuntimeError(
            "Runtime dependencies are missing. Install langgraph/langchain packages to run chat."
        )

__all__ = ["app", "run_chat"]
