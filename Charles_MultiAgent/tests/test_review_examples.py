"""Offline checks of example routing and reviewer API configuration."""
import importlib
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from charles_modular import llm
from charles_modular.data_access import get_agent_data
from charles_modular.stitched_locator import stitched_path_for_acc
from charles_modular.agent_nodes.planner import resolve_primary_accession_exact
from run_example import validate_examples

class ReviewerExamplesTests(unittest.TestCase):
    def test_examples_resolve_and_supply_each_specialist(self):
        paths = validate_examples()
        for accession, gene in [("Q02750", "MAP2K1"), ("O75874", "IDH1"), ("P00533", "EGFR")]:
            self.assertEqual(resolve_primary_accession_exact(gene), accession)
            self.assertEqual(Path(stitched_path_for_acc(accession)), paths[accession])
            for agent, count in [("biochemistry", 2), ("structural_biology", 3), ("disease_clinical", 2), ("systems_biology", 4)]:
                data = get_agent_data(paths[accession], agent)
                self.assertEqual(data['primary_acc'], accession)
                self.assertEqual(len(data['sections']), count)

    def test_openai_configuration(self):
        with patch.dict(os.environ, {"CHARLES_LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-placeholder", "CHARLES_MODEL": "gpt-4.1-mini", "OPENAI_BASE_URL": "https://example.org/v1"}, clear=True):
            importlib.reload(llm)
            client = llm.get_active_llm()
            self.assertEqual(client.model_name, "gpt-4.1-mini")
            self.assertEqual(client.openai_api_base, "https://example.org/v1")
            self.assertEqual(client.temperature, 0.0)

    def test_azure_configuration(self):
        with patch.dict(os.environ, {"CHARLES_LLM_PROVIDER": "azure", "AZURE_OPENAI_API_KEY": "test-placeholder", "AZURE_OPENAI_ENDPOINT": "https://example.openai.azure.com/", "AZURE_OPENAI_DEPLOYMENT": "reviewer-deployment", "AZURE_OPENAI_API_VERSION": "2025-01-01-preview"}, clear=True):
            importlib.reload(llm)
            client = llm.get_active_llm()
            self.assertEqual(client.deployment_name, "reviewer-deployment")
            self.assertEqual(client.azure_endpoint, "https://example.openai.azure.com/")
            self.assertEqual(llm.ACTIVE_LLM, "reviewer-deployment")

    def tearDown(self):
        importlib.reload(llm)

if __name__ == '__main__':
    unittest.main()
