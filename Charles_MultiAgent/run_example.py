"""Validate bundled inputs or run one assistant example with reviewer credentials."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
QUESTIONS = {
    "Q02750": "What are the proteomic interactions and subcellular constraints governing MEK1 (MAP2K1) function?",
    "O75874": "How should I validate whether IDH1 is an important drug discovery target for glioblastoma?",
    "P00533": "Summarize the evidence available for EGFR (P00533), including ligandability and pharmacological agents.",
}


def validate_examples():
    import csv
    manifest = json.loads((ROOT / "examples/manifest.json").read_text())
    with (ROOT / "examples/uniprot_examples.csv").open() as handle:
        accessions = {row["primaryAccession"] for row in csv.DictReader(handle)}
    paths = {}
    for entry in manifest["inputs"]:
        path = ROOT / "examples" / entry["file"]
        data = json.loads(path.read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        accession = entry["accession"]
        if data.get("primary_acc") != accession or accession not in accessions:
            raise ValueError(f"Accession mismatch: {path.name}")
        sections = data.get("sections", {})
        required = {"Chemistry", "Experimental_Tools", "Ligandability", "Features", "Disease_Types", "Signalling", "Mutations"}
        if not required.issubset(sections) or any(not isinstance(s.get("subsections"), dict) for s in sections.values()):
            raise ValueError(f"Invalid section structure: {path.name}")
        paths[accession] = path
        print(f"Validated {accession}: {len(sections)} sections; checksum and reference accession verified.")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accession", choices=list(QUESTIONS), default="Q02750")
    parser.add_argument("--question", help="Override the example question")
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs without dependencies or API calls")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "examples")
    args = parser.parse_args()
    paths = validate_examples()
    if args.check_inputs:
        return
    from charles_modular.graph_runtime import chat_once
    from charles_modular.llm import ACTIVE_LLM
    from charles_modular.logging_utils import logger
    question = args.question or QUESTIONS[args.accession]
    answer = chat_once(question, file_path=str(paths[args.accession]), use_primer=False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix=f"{args.accession}_", dir=args.output_dir))
    (out / "answer.txt").write_text(answer + "\n", encoding="utf-8")
    logger.save_txt(str(out / "run_log.txt"))
    (out / "run_metadata.json").write_text(json.dumps({
        "accession": args.accession, "question": question,
        "input_file": str(paths[args.accession]),
        "input_sha256": hashlib.sha256(paths[args.accession].read_bytes()).hexdigest(),
        "provider": os.getenv("CHARLES_LLM_PROVIDER", "openai"),
        "model": ACTIVE_LLM,
        "azure_deployment": os.getenv("AZURE_OPENAI_DEPLOYMENT"),
        "azure_api_version": os.getenv("AZURE_OPENAI_API_VERSION"),
    }, indent=2) + "\n")
    print(answer)
    print(f"\nSaved answer, execution log and metadata to {out}")


if __name__ == "__main__":
    main()
