# Library-generation research code

This component retrieves canSAR target evidence, produces section-level LLM summaries, and critiques and repairs those summaries. Decoy experiments evaluate responses to deliberately modified evidence. The resulting stitched JSONs form the target library used by the Charles multi-agent assistant.

To run the assistant with precomputed summaries, see [the examples](../Charles_MultiAgent/README.md).

## Workflow and data

Library generation operates on target accession lists, canSAR evidence retrieved through APIs, and reference tables for the selected data release. The reference tables provide UniProt identifiers, disease and compound annotations, and interaction evidence. Decoy experiments additionally use the corresponding replacement mappings.

The pipeline retrieves section-level evidence, generates summaries, applies critique and repair, and stitches the results into a target JSON. Depending on the experiment settings, it also writes critique records, repaired summaries and reports. PDF report generation uses `pdflatex`.

## Source guide

| Source | Responsibility |
| --- | --- |
| `Run_summarization_unified.py` | Target selection and orchestration for chunk, list and missing-run workflows |
| `cansar_engine/prompt_config.py` | Summary templates and prompt rules |
| `cansar_engine/page_pipeline.py` | Evidence retrieval and section summarization |
| `cansar_engine/gene_worker.py` | Per-target summarization, critique/repair and reporting |
| `tab_summarization_core/critique.py` | Critique and repair implementation |
| `tab_summarization_core/llm_clients.py` | LLM client factories |
| `cansar_engine/runtime.py` | Data paths, reference-table loading and runtime settings |
| `cansar_engine/common_utils.py` | Summary stitching and JSON serialization |

See [module organization](MODULARIZATION_README.md) for the full source layout and the [analysis source guide](repro/README.md) for the study's analysis implementation.

## Output format

A stitched target JSON contains `primary_acc`, `gene_name`, `sections`, `overall_insight`, and `generated_on`. Each section contains an `overall_conclusion` and a `subsections` mapping from subsection names to summary text. Section names use underscores in place of spaces.

The supplied examples in `../Charles_MultiAgent/examples/gene_summaries/` illustrate this format. Their corresponding assistant answers and execution logs are in `../Charles_MultiAgent/examples/reference_outputs/`.
