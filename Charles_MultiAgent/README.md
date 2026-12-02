# Charles multi-agent research assistant

Charles combines a planner, specialist agents, external evidence tools and critique to answer target-focused research questions. The examples use precomputed target-summary JSONs, which are the output of library generation and the input to the assistant.

## Install

From the repository root, use Python 3.11 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Charles_MultiAgent/requirements.txt
```

## Example inputs

| Target | Accession | Input relative to this directory |
| --- | --- | --- |
| MAP2K1 / MEK1 | Q02750 | `examples/gene_summaries/chunk_007/run_1/Q02750_stitched.json` |
| IDH1 | O75874 | `examples/gene_summaries/chunk_006/run_1/O75874_stitched.json` |
| EGFR | P00533 | `examples/gene_summaries/chunk_011/run_1/P00533_stitched.json` |

The JSONs contain Chemistry, Experimental Tools, Ligandability, Features, Disease Types, Signalling and Mutations sections. Each section includes an overall conclusion and subsection summaries. `examples/uniprot_examples.csv` supplies accession resolution for these targets. `examples/manifest.json` records source-relative paths and SHA-256 checksums. 

Check all bundled inputs from the repository root:

```bash
python Charles_MultiAgent/run_example.py --check-inputs
```

Expected output is one validation line per accession, reporting seven sections and successful checksum/reference checks. This check runs without API credentials.

## API configuration

For OpenAI, export your own credentials:

```bash
export CHARLES_LLM_PROVIDER="openai"
export OPENAI_API_KEY="YOUR_API_KEY"
export CHARLES_MODEL="gpt-4.1-mini"
```

For another OpenAI-compatible service, also set `OPENAI_BASE_URL` to its API base URL and `CHARLES_MODEL` to a model identifier supported by that service.

For Azure OpenAI:

```bash
export CHARLES_LLM_PROVIDER="azure"
export AZURE_OPENAI_API_KEY="YOUR_API_KEY"
export AZURE_OPENAI_ENDPOINT="https://YOUR_RESOURCE.openai.azure.com/"
export AZURE_OPENAI_DEPLOYMENT="YOUR_DEPLOYMENT"
export AZURE_OPENAI_API_VERSION="YOUR_API_VERSION"
```

Inference requires network access and is billed to the configured account.

## Run a question

From the repository root:

```bash
python Charles_MultiAgent/run_example.py --accession Q02750
python Charles_MultiAgent/run_example.py --accession O75874
python Charles_MultiAgent/run_example.py --accession P00533
```

The default MAP2K1 question is “What are the proteomic interactions and subcellular constraints governing MEK1 (MAP2K1) function?” The IDH1 question is “How should I validate whether IDH1 is an important drug discovery target for glioblastoma?” The EGFR example asks for the available evidence, including ligandability and pharmacological agents.

To supply a different question:

```bash
python Charles_MultiAgent/run_example.py --accession Q02750 \
  --question "Summarize the signalling evidence for MAP2K1 in the supplied data."
```

The runner prints the answer and saves three files in a new accession-prefixed directory under `Charles_MultiAgent/outputs/examples/`:

- `answer.txt`: final answer.
- `run_log.txt`: planner, specialist and critique execution records.
- `run_metadata.json`: question, input checksum and model configuration, excluding credentials.

Use `--output-dir /absolute/path/to/results` to select a different output location. Example reference outputs are in `examples/reference_outputs/<accession>/`. Generated wording and agent selection can vary across runs.

Reference runs used GPT-4.1-mini through an institutional Azure gateway, Python 3.13.1 and macOS arm64 on 1 December 2026. Execution times were approximately 28 seconds for MAP2K1, 60 seconds for IDH1 and 65 seconds for EGFR. Input checksums and model settings are recorded with each output. `requirements.txt` pins direct dependencies; `requirements-lock.txt` records the reference-run environment.

## Interactive use

```bash
python Charles_MultiAgent/run_charles.py
```

Enter a question at `User:`; enter `exit` or an empty line to finish. Logs are written to `Charles_MultiAgent/outputs/logs/` by default.

The bundled library is selected automatically. For another library, set `CHARLES_GENE_SUMMARIES_ROOT`, `CHARLES_UNIPROT_CSV`, and `CHARLES_DEFAULT_ACCESSION`. The resolver searches `chunk_*/run_1/**/*_stitched.json`. Set `CHARLES_LOG_DIR` to change the interactive log directory.

## Source organization

| Location | Purpose |
| --- | --- |
| `charles_modular/prompts.py` | Central prompts and capabilities |
| `charles_modular/agent_nodes/` | Planner, specialists, search and critique |
| `charles_modular/models.py` | State and response models |
| `charles_modular/graph_runtime.py` | Graph routing and CLI |
| `charles_modular/runtime/` | Conversation memory and execution control |
| `charles_modular/data_access.py` | JSON loading and section selection |
| `charles_modular/tools/` | Literature, clinical-trial, FDA and pocket tools |

From `Charles_MultiAgent/`, `python export_prompts.py` exports central prompt configuration to `Charles_prompts.json`. Additional agent-specific prompts reside in the agent modules.
