# Library-generation module organization

This document describes the library-generation source layout. See the [library-generation overview](README.md) for its workflow and data, or the [assistant examples](../Charles_MultiAgent/README.md) for installation and execution.

| Module or directory | Responsibility |
| --- | --- |
| `Run_summarization_unified.py` | Command-line entry point for chunk, list and missing-run workflows |
| `modular_runner/loaders.py` | Load target lists and run manifests |
| `modular_runner/run_checks.py` | Normalize accessions and check existing outputs |
| `modular_runner/orchestrator.py` | Coordinate requested targets and replicate runs |
| `cansar_engine/parallel_driver.py` | Execute target jobs and select output directories |
| `cansar_engine/gene_worker.py` | Summarization, critique/repair and report stages for each target |
| `cansar_engine/page_pipeline.py` | Retrieve and summarize section evidence |
| `cansar_engine/prompt_config.py` | Summary templates and prompt rules |
| `cansar_engine/runtime.py` | Runtime paths, reference data and shared configuration |
| `cansar_engine/common_utils.py` | JSON serialization and summary stitching |
| `tab_summarization_core/` | LLM clients, retry handling, critique, data retrieval and reporting |
| `cansar_analysis/` | Critical-agent, decoy-transfer and decoy-audit analyses |
| `Run_analysis_unified.py` | Analysis command-line entry point |

The public summarization entry point is `cansar_engine.main_parallel`.

Prompt-ablation and decoy-comparison scripts are also included. Use the corresponding experimental data and configuration for each analysis.
