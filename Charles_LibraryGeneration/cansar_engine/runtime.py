from __future__ import annotations

import os
import time
import threading
from copy import deepcopy
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from . import prompt_config

os.environ["PATH"] = "/Library/TeX/texbin:" + os.environ.get("PATH", "")
os.environ["LANGCHAIN_TRACING_V2"] = "false"

load_dotenv(Path.home() / "projects/llm/keys/.env")

RUN_DATE = time.strftime("%m%d%Y")

root_dir = "/Users/suorouji/Library/CloudStorage/OneDrive-InsideMDAnderson/projects/llm/cansar_agent/"
ROOT_DATA_DIR = os.path.join(root_dir, "Data")
ROOT_RESULTS_DIR = os.path.join(root_dir, "results")
ROOT_NOTEBOOKS_DIR = os.path.join(root_dir, "Notebooks")

RESULTS_ROOT = ROOT_RESULTS_DIR
RESULTS_DIR = os.path.join(RESULTS_ROOT, "gene_summaries")
RESULTS_PDFS_DIR = RESULTS_DIR
RESULTS_JSONS_DIR = RESULTS_DIR
os.makedirs(RESULTS_DIR, exist_ok=True)

os.chdir(root_dir)
load_dotenv("/Users/suorouji/projects/llm/keys/.env")
MDA_API_KEY = os.getenv("LLAMA_API_KEY")

uniprot_df = pd.read_csv(f"{root_dir}Data/uniprot_sprot_human.csv")
disease_df = pd.read_csv(f"{root_dir}Data/disease_table.csv")
compound_df = pd.read_csv(f"{root_dir}Data/cansar_compounds.csv", sep=";")

file_write_lock = threading.Lock()

MAX_REPAIRS = 2

summary_templates = deepcopy(prompt_config.summary_templates)
chunk_size = prompt_config.chunk_size
SAVE_INDIVIDUAL_SUMMARIES = prompt_config.SAVE_INDIVIDUAL_SUMMARIES
STYLE_RULE = prompt_config.STYLE_RULE
SUMMARY_RULE = prompt_config.SUMMARY_RULE
CONCISENESS_RULE = prompt_config.CONCISENESS_RULE


def reset_summary_templates() -> None:
    global summary_templates
    summary_templates = deepcopy(prompt_config.summary_templates)
