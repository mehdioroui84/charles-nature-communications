"""Project configuration; bundled examples are the default data source."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENE_SUMMARIES_ROOT = os.getenv("CHARLES_GENE_SUMMARIES_ROOT", str(PROJECT_ROOT / "examples" / "gene_summaries"))
STITCHED_DIR = GENE_SUMMARIES_ROOT
PRIMER_PATH = os.getenv("CHARLES_PRIMER_PATH", str(PROJECT_ROOT / "data" / "primer_for_charles.txt"))
UNIPROT_CSV_PATH = os.getenv("CHARLES_UNIPROT_CSV", str(PROJECT_ROOT / "examples" / "uniprot_examples.csv"))
CTGOV_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
DEFAULT_STITCHED_ACC = os.getenv("CHARLES_DEFAULT_ACCESSION", "Q02750")
DEFAULT_STITCHED_FILE = str(Path(GENE_SUMMARIES_ROOT) / f"{DEFAULT_STITCHED_ACC}_stitched.json")
LOG_DIR = os.getenv("CHARLES_LOG_DIR", str(PROJECT_ROOT / "outputs" / "logs"))
POCKET_DATA_ROOT = PROJECT_ROOT / "data" / "pockets"
POCKET_RAW_DIR = POCKET_DATA_ROOT / "raw_tsv"
POCKET_PROCESSED_DIR = POCKET_DATA_ROOT / "processed_csv"
