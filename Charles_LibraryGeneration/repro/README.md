# Analysis research code

The analysis scripts process saved experimental outputs from the study's library-generation, critique/repair and decoy workflows. They operate on the corresponding run outputs, target selections and decoy mappings.

For assistant execution instructions, see [the examples](../../Charles_MultiAgent/README.md).

## Source guide

| Source, relative to `Charles_LibraryGeneration/` | Purpose |
| --- | --- |
| `Run_analysis_unified.py` | Entry point defining analysis options and experiment selection |
| `cansar_analysis/critical_agent.py` | Analyze saved critique and repair records |
| `cansar_analysis/decoy_transfer.py` | Analyze decoy transfer using saved summaries or precomputed tables |
| `cansar_analysis/decoy_audit.py` | Apply decoy replacements and audit surviving terms in evidence JSONs |
| `cansar_analysis/_plot_style.py` | Shared figure styling |
| `Run_decoy_prompt_ablation.py` | Prompt-ablation experiment orchestration |
| `Run_decoy_prompt_ablation_plot.py` | Plot prompt-ablation results |
| `Run_decoy_comparison_plot.py` | Compare decoy-experiment results |

The analysis implementation specifies target selection, replicate runs, repair stages and row-filter policies. `requirements-analysis.txt` records the NumPy, pandas and matplotlib versions for the analysis environment.
