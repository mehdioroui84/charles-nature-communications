# Charles

Code accompanying **“Self-critical, self-correcting agentic LLM harness for robust and reproducible drug discovery research.”**

Charles plans target-focused analyses, consults specialist agents, critiques their responses, and generates a final answer. The examples use precomputed target-summary JSONs for MAP2K1, IDH1 and EGFR.

## Installation

Use Python 3.11 or later. Run the following commands from the extracted repository root in a POSIX shell:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Charles_MultiAgent/requirements.txt
```

## API configuration

Set credentials for your own LLM account:

```bash
export CHARLES_LLM_PROVIDER="openai"
export OPENAI_API_KEY="YOUR_API_KEY"
export CHARLES_MODEL="gpt-4.1-mini"
```

Inference requires network access and is billed to the configured account. For Azure or another OpenAI-compatible endpoint, see [API configuration](Charles_MultiAgent/README.md#api-configuration).

## Run the examples

Check the bundled inputs without making API calls:

```bash
python Charles_MultiAgent/run_example.py --check-inputs
```

Run a target-specific question:

```bash
python Charles_MultiAgent/run_example.py --accession Q02750  # MAP2K1
python Charles_MultiAgent/run_example.py --accession O75874  # IDH1
python Charles_MultiAgent/run_example.py --accession P00533  # EGFR
```

To ask a different question:

```bash
python Charles_MultiAgent/run_example.py --accession Q02750 \
  --question "Summarize the signalling evidence for MAP2K1."
```

Each run prints an answer and creates a directory under `Charles_MultiAgent/outputs/examples/` containing:

- `answer.txt`: final answer.
- `run_log.txt`: planner, specialist and critique records.
- `run_metadata.json`: question, input checksum and model configuration.

Example reference outputs are in `Charles_MultiAgent/examples/reference_outputs/`. The reference runs used GPT-4.1-mini and took approximately 28–65 seconds per target. Generated wording and execution time may vary.

## Repository contents

| Directory | Purpose |
| --- | --- |
| [Charles_MultiAgent](Charles_MultiAgent/README.md) | Assistant, example data and execution instructions |
| [Charles_LibraryGeneration](Charles_LibraryGeneration/README.md) | Library-generation code operating on canSAR evidence and reference tables |
| [cansar_analysis](Charles_LibraryGeneration/repro/README.md) | Analysis code operating on saved experimental outputs and mappings |
