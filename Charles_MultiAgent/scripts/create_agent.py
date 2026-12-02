#!/usr/bin/env python3
"""Scaffold a new agent with prompts, registry wiring, and optional tool stubs."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def snake_to_camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))


def require_file(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")
    return path.read_text(encoding="utf-8")


def write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def insert_before(text: str, anchor: str, block: str) -> str:
    idx = text.find(anchor)
    if idx < 0:
        raise ValueError(f"Could not find anchor: {anchor!r}")
    return text[:idx] + block + text[idx:]


def insert_after(text: str, anchor: str, block: str) -> str:
    idx = text.find(anchor)
    if idx < 0:
        raise ValueError(f"Could not find anchor: {anchor!r}")
    idx_end = idx + len(anchor)
    return text[:idx_end] + block + text[idx_end:]


def ensure_all_agents(prompts_text: str, agent_name: str) -> str:
    list_anchor = "ALL_AGENTS = ["
    if f'"{agent_name}"' in prompts_text:
        return prompts_text
    idx = prompts_text.find(list_anchor)
    if idx < 0:
        raise ValueError("Could not find ALL_AGENTS list.")
    close = prompts_text.find("]", idx)
    if close < 0:
        raise ValueError("Malformed ALL_AGENTS list.")
    insertion = f'    "{agent_name}",\n'
    return prompts_text[:close] + insertion + prompts_text[close:]


def ensure_capabilities(prompts_text: str, agent_name: str, capabilities: list[str]) -> str:
    if f'"{agent_name}": [' in prompts_text:
        return prompts_text
    anchor = "\n}\n    \nPROMPTS = {"
    block = f'    "{agent_name}": [\n'
    for cap in capabilities:
        block += f'        "{cap}",\n'
    block += "    ],\n"
    return insert_before(prompts_text, anchor, block)


def ensure_registry_import(registry_text: str, agent_name: str, class_name: str) -> str:
    line = f"from .{agent_name} import {class_name}\n"
    if line in registry_text:
        return registry_text
    return insert_after(registry_text, 'from .domain import DiseaseClinicalAgent, make_domain_agent\n', line)


def ensure_registry_entry(registry_text: str, agent_name: str, class_name: str) -> str:
    if f'"{agent_name}":' in registry_text:
        return registry_text
    marker = "    }\n"
    entry = f'        "{agent_name}": {class_name}(),\n'
    idx = registry_text.rfind(marker)
    if idx < 0:
        raise ValueError("Could not find registry return dictionary end.")
    return registry_text[:idx] + entry + registry_text[idx:]


def ensure_agent_init_export(init_text: str, agent_name: str, class_name: str) -> str:
    line = f"from .{agent_name} import {class_name}\n"
    if line in init_text:
        return init_text
    return init_text + line


def agent_template(agent_name: str, class_name: str, title: str, tools: list[str]) -> str:
    tool_imports = []
    tool_notes = []
    if "pubmed" in tools:
        tool_imports.append("from ..tools import search_pubmed")
        tool_notes.append("- Tool hint: PubMed (`search_pubmed`) is available for this agent.")
    if "ctgov" in tools:
        tool_imports.append("from ..tools import search_ctgov_studies")
        tool_notes.append("- Tool hint: ClinicalTrials.gov (`search_ctgov_studies`) is available for this agent.")

    imports_block = "\n".join(
        [
            "import json",
            "",
            "from ..data_access import get_agent_data",
            "from ..models import GraphState",
            "from ..prompts import PROMPTS",
            "from .base import BaseAgent",
        ]
        + tool_imports
    )

    notes = "\n".join(tool_notes) if tool_notes else "- Tool hint: no external tool wired yet."
    return f'''"""Scaffolded agent: {agent_name}."""

{imports_block}


class {class_name}(BaseAgent):
    def __init__(self):
        super().__init__("{agent_name}")

    def __call__(self, state: GraphState) -> GraphState:
        data = get_agent_data(state.file_path, "{agent_name}")

        json_example = {{
            "key_findings": [],
            "identifiers": [],
            "evidence": [],
            "limitations": [],
        }}

        # Scaffold notes:
        # {notes}
        # Add custom tool calls here if needed before composing the system prompt.

        sys_msg = PROMPTS["domain"].format(
            title="{title}",
            json_example=json.dumps(json_example, indent=2),
        )
        return self._run_with_data(sys_msg, data, state, "{title.lower()}")
'''


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True, help="Agent name in snake_case (example: pathway_literature)")
    p.add_argument("--title", default=None, help="Human title for prompts (default: title-cased name)")
    p.add_argument(
        "--tools",
        nargs="*",
        default=[],
        choices=["pubmed", "ctgov"],
        help="Optional tool stubs to wire into the scaffolded agent",
    )
    p.add_argument(
        "--capability",
        action="append",
        default=[],
        help="Capability bullet for planner hints; repeat flag for multiple bullets",
    )
    p.add_argument("--dry-run", action="store_true", help="Validate/print actions without writing files")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    agent_name = args.name.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_]*", agent_name):
        raise SystemExit("--name must be snake_case and start with a letter.")
    if agent_name in {"planner", "critique", "search_agent"}:
        raise SystemExit(f"Agent name {agent_name!r} is reserved.")

    class_name = f"{snake_to_camel(agent_name)}Agent"
    title = args.title or snake_to_camel(agent_name).replace("Agent", "")
    capabilities = args.capability or [
        f"{title} findings from the provided stitched dataset",
        f"Mechanistic or translational context for {title}",
    ]

    root = Path(__file__).resolve().parents[1]
    pkg = root / "charles_modular"
    prompts_path = pkg / "prompts.py"
    registry_path = pkg / "agent_nodes" / "registry.py"
    init_path = pkg / "agent_nodes" / "__init__.py"
    new_agent_path = pkg / "agent_nodes" / f"{agent_name}.py"

    if new_agent_path.exists():
        raise SystemExit(f"Agent module already exists: {new_agent_path}")

    prompts_text = require_file(prompts_path)
    registry_text = require_file(registry_path)
    init_text = require_file(init_path)

    prompts_text = ensure_all_agents(prompts_text, agent_name)
    prompts_text = ensure_capabilities(prompts_text, agent_name, capabilities)
    registry_text = ensure_registry_import(registry_text, agent_name, class_name)
    registry_text = ensure_registry_entry(registry_text, agent_name, class_name)
    init_text = ensure_agent_init_export(init_text, agent_name, class_name)
    new_agent_text = agent_template(agent_name, class_name, title, args.tools)

    if args.dry_run:
        print(f"[DRY RUN] would create: {new_agent_path}")
        print(f"[DRY RUN] would update: {prompts_path}")
        print(f"[DRY RUN] would update: {registry_path}")
        print(f"[DRY RUN] would update: {init_path}")
        return 0

    write(prompts_path, prompts_text)
    write(registry_path, registry_text)
    write(init_path, init_text)
    write(new_agent_path, new_agent_text)

    print(f"Created agent scaffold: {new_agent_path}")
    print("Updated prompts.py, registry.py, and agent_nodes/__init__.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

