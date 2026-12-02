import os
from typing import Iterable


def normalize_primary_accs(primary_accs: Iterable[str]) -> list[str]:
    seen = set()
    normalized: list[str] = []
    for acc in primary_accs:
        acc_norm = str(acc).strip().upper()
        if acc_norm and acc_norm not in seen:
            seen.add(acc_norm)
            normalized.append(acc_norm)
    return normalized


def is_run_complete(
    *,
    results_root: str,
    chunk_id: int,
    run_id: int,
    primary_accs: Iterable[str],
    enable_decoy: bool,
) -> bool:
    """Return True only when all expected *_report.pdf files already exist."""
    subdir = "gene_summaries_decoy" if enable_decoy else "gene_summaries"
    run_dir = os.path.join(
        results_root,
        subdir,
        f"chunk_{int(chunk_id):03d}",
        f"run_{int(run_id)}",
    )

    if not os.path.isdir(run_dir):
        return False

    existing_pdfs = {
        fname.replace("_report.pdf", "")
        for fname in os.listdir(run_dir)
        if fname.endswith("_report.pdf")
    }
    expected = set(normalize_primary_accs(primary_accs))
    missing = expected - existing_pdfs

    if not missing:
        print(
            f"  COMPLETE: run_{run_id} has {len(existing_pdfs)}/{len(expected)} PDFs -> skipping"
        )
        return True

    print(
        f"  INCOMPLETE: run_{run_id} has {len(existing_pdfs)}/{len(expected)} PDFs "
        f"({len(missing)} missing) -> resuming"
    )
    return False
