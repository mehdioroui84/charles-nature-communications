from __future__ import annotations

from collections.abc import Callable

from .loaders import (
    chunk_ids_available,
    chunk_primary_accs,
    load_chunks_df,
    load_missing_manifest,
    load_primary_acc_list,
)
from .run_checks import is_run_complete, normalize_primary_accs


MainParallelFn = Callable[..., dict]


def run_list_mode(
    *,
    main_parallel: MainParallelFn,
    root_dir: str,
    list_mode_chunk_id: int,
    n_runs: int,
    max_workers: int,
    primary_accs_csv: str,
    primary_accs_col: str,
    primary_accs_extra: list[str] | None,
    enable_decoy: bool,
    enable_critique: bool,
    enable_citations: bool,
    output_root: str | None = None,
) -> None:
    results_root = output_root or f"{root_dir}/results"
    primary_accs = load_primary_acc_list(primary_accs_csv, primary_accs_col, primary_accs_extra)

    print(f"LIST MODE | chunk_id={list_mode_chunk_id} | n_primary_acc={len(primary_accs)}")
    for run_id in range(1, n_runs + 1):
        print(f"\\nChecking run_{run_id}/{n_runs}...")
        if is_run_complete(
            results_root=results_root,
            chunk_id=list_mode_chunk_id,
            run_id=run_id,
            primary_accs=primary_accs,
            enable_decoy=enable_decoy,
        ):
            continue

        main_parallel(
            save_to_json=True,
            generate_report=True,
            max_workers=max_workers,
            enable_citations=enable_citations,
            enable_critique=enable_critique,
            enable_decoy=enable_decoy,
            run_id=run_id,
            chunk_id=list_mode_chunk_id,
            primary_accs=primary_accs,
            results_root_override=output_root,
        )


def run_chunk_mode(
    *,
    main_parallel: MainParallelFn,
    root_dir: str,
    chunks_csv: str,
    chunk_ids_to_run: list[int],
    n_runs: int,
    max_workers: int,
    enable_decoy: bool,
    enable_critique: bool,
    enable_citations: bool,
    output_root: str | None = None,
) -> None:
    results_root = output_root or f"{root_dir}/results"
    df = load_chunks_df(chunks_csv)
    available = chunk_ids_available(df)
    available_set = set(available)

    chunk_ids = []
    seen = set()
    for cid in chunk_ids_to_run:
        cid_int = int(cid)
        if cid_int not in seen:
            seen.add(cid_int)
            chunk_ids.append(cid_int)

    bad = [c for c in chunk_ids if c not in available_set]
    if bad:
        raise ValueError(
            f"Requested chunk_id(s) not found: {bad}. "
            f"Available: {min(available)}..{max(available)}"
        )

    print(f"CHUNK MODE | chunks={chunk_ids}")

    for i, chunk_id in enumerate(chunk_ids, start=1):
        chunk_list = chunk_primary_accs(df, chunk_id)
        print(f"\\nChunk {i}/{len(chunk_ids)} | chunk_id={chunk_id} | n_primary_acc={len(chunk_list)}")

        for run_id in range(1, n_runs + 1):
            print(f"  Checking run_{run_id}/{n_runs}...")
            if is_run_complete(
                results_root=results_root,
                chunk_id=chunk_id,
                run_id=run_id,
                primary_accs=chunk_list,
                enable_decoy=enable_decoy,
            ):
                continue

            main_parallel(
                save_to_json=True,
                generate_report=True,
                max_workers=max_workers,
                enable_citations=enable_citations,
                enable_critique=enable_critique,
                enable_decoy=enable_decoy,
                run_id=run_id,
                chunk_id=chunk_id,
                primary_accs=chunk_list,
                results_root_override=output_root,
            )


def run_missed_mode(
    *,
    main_parallel: MainParallelFn,
    manifest_csv: str,
    max_workers: int,
    only_run_ids: list[int] | None,
    only_chunk_ids: list[int] | None,
    enable_decoy: bool,
    enable_critique: bool,
    enable_citations: bool,
    output_root: str | None = None,
) -> None:
    df = load_missing_manifest(manifest_csv)

    if only_run_ids is not None:
        df = df[df["run_id_int"].isin([int(x) for x in only_run_ids])]
    if only_chunk_ids is not None:
        df = df[df["chunk_id_int"].isin([int(x) for x in only_chunk_ids])]

    if df.empty:
        print("No genes to reprocess after filters.")
        return

    groups = df.groupby(["chunk_id_int", "run_id_int"])
    print(f"MISSED MODE | groups={len(groups)} | genes={len(df)}")

    for i, ((chunk_id, run_id), gdf) in enumerate(groups, start=1):
        primary_accs = normalize_primary_accs(gdf["primary_acc"].tolist())
        print(
            f"\\nGroup {i}/{len(groups)} | chunk_{chunk_id:03d} | run_{run_id} "
            f"| n_primary_acc={len(primary_accs)}"
        )

        main_parallel(
            save_to_json=True,
            generate_report=True,
            max_workers=max_workers,
            enable_citations=enable_citations,
            enable_critique=enable_critique,
            enable_decoy=enable_decoy,
            run_id=run_id,
            chunk_id=chunk_id,
            primary_accs=primary_accs,
            results_root_override=output_root,
        )
