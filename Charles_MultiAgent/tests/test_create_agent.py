import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path("/Users/suorouji/OneDrive - Inside MD Anderson/projects/llm/cansar_agent/Charles_Modular")
SCRIPT = ROOT / "scripts" / "create_agent.py"


PROMPTS_FIXTURE = """ALL_AGENTS = [
    "biochemistry",
    "structural_biology",
    "disease_clinical",
    "systems_biology",
    "search_agent",
]

agent_capabilities = {
    "biochemistry": [
        "Known small molecules",
    ],
}
    
PROMPTS = {
}
"""


REGISTRY_FIXTURE = """from .domain import DiseaseClinicalAgent, make_domain_agent


def build_domain_agents() -> dict:
    return {
        "biochemistry": make_domain_agent("biochemistry", "biochemistry", "biochemistry", {}),
    }
"""


INIT_FIXTURE = """from .planner import PlannerAgent
"""


class CreateAgentScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "scripts").mkdir(parents=True, exist_ok=True)
        (self.root / "charles_modular" / "agent_nodes").mkdir(parents=True, exist_ok=True)
        shutil.copy2(SCRIPT, self.root / "scripts" / "create_agent.py")
        (self.root / "charles_modular" / "prompts.py").write_text(PROMPTS_FIXTURE, encoding="utf-8")
        (self.root / "charles_modular" / "agent_nodes" / "registry.py").write_text(
            REGISTRY_FIXTURE, encoding="utf-8"
        )
        (self.root / "charles_modular" / "agent_nodes" / "__init__.py").write_text(
            INIT_FIXTURE, encoding="utf-8"
        )

    def tearDown(self):
        self.tmp.cleanup()

    def run_script(self, *args):
        cmd = ["python3", str(self.root / "scripts" / "create_agent.py"), *args]
        return subprocess.run(cmd, cwd=self.root, capture_output=True, text=True)

    def test_scaffold_creates_agent_and_updates_wiring(self):
        res = self.run_script(
            "--name",
            "pathway_literature",
            "--tools",
            "pubmed",
            "ctgov",
            "--capability",
            "Pathway evidence from curated tools",
        )
        self.assertEqual(res.returncode, 0, res.stderr)

        agent_file = self.root / "charles_modular" / "agent_nodes" / "pathway_literature.py"
        self.assertTrue(agent_file.exists())
        agent_text = agent_file.read_text(encoding="utf-8")
        self.assertIn("class PathwayLiteratureAgent(BaseAgent):", agent_text)
        self.assertIn("search_pubmed", agent_text)
        self.assertIn("search_ctgov_studies", agent_text)

        prompts_text = (self.root / "charles_modular" / "prompts.py").read_text(encoding="utf-8")
        self.assertIn('"pathway_literature"', prompts_text)
        self.assertIn("Pathway evidence from curated tools", prompts_text)

        reg_text = (self.root / "charles_modular" / "agent_nodes" / "registry.py").read_text(encoding="utf-8")
        self.assertIn("from .pathway_literature import PathwayLiteratureAgent", reg_text)
        self.assertIn('"pathway_literature": PathwayLiteratureAgent()', reg_text)

    def test_dry_run_does_not_write_agent_file(self):
        res = self.run_script("--name", "immune_context", "--dry-run")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("[DRY RUN] would create:", res.stdout)
        self.assertFalse((self.root / "charles_modular" / "agent_nodes" / "immune_context.py").exists())


if __name__ == "__main__":
    unittest.main()

