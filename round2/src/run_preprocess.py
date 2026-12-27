#!/usr/bin/env python3
"""CLI runner for deterministic crop-and-normalize MRI preprocessing."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.preprocess import (  # noqa: E402
    PREPROCESS_CONFIG,
    discover_cases,
    is_case_cached,
    json_default,
    preprocess_case,
    save_preprocess_config,
)


def _worker_preprocess(task: dict[str, Any]) -> dict[str, Any]:
    """Process one case inside a worker process and return status/error."""
    cid = task["case_id"]
    split = task["split"]
    try:
        meta = preprocess_case(
            case_dir=Path(task["case_dir"]),
            case_id=cid,
            has_label=bool(task["has_label"]),
            cache_root=Path(task["cache_root"]),
            split=split,
            config=PREPROCESS_CONFIG,
        )
        return {
            "ok": True,
            "case_id": cid,
            "split": split,
            "any_fallback": bool(meta["any_fallback"]),
            "cropped_shape": meta["cropped_shape"],
        }
    except Exception:
        return {
            "ok": False,
            "case_id": cid,
            "split": split,
            "traceback": traceback.format_exc(),
        }


def _collect_cache_index_and_stats(cache_root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Scan cached meta.json files to build portable index.csv and aggregate cache stats."""
    rows: list[dict[str, Any]] = []
    shapes: list[list[int]] = []
    fallback_total = 0
    fallback_per_mod: dict[str, int] = {m: 0 for m in PREPROCESS_CONFIG["modality_order"]}
    counts_cached_per_split: dict[str, int] = {}

    for sp in ("train", "test"):
        sp_dir = cache_root / sp
        if not sp_dir.is_dir():
            counts_cached_per_split[sp] = 0
            continue
        case_dirs = sorted((p for p in sp_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
        sp_count = 0
        for cdir in case_dirs:
            meta_path = cdir / "meta.json"
            if not meta_path.is_file():
                continue
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            sp_count += 1
            cs = [int(x) for x in meta["cropped_shape"]]
            shapes.append(cs)
            if meta.get("any_fallback", False):
                fallback_total += 1
            for m, fb in meta.get("fallback_flags", {}).items():
                if fb:
                    fallback_per_mod[m] = fallback_per_mod.get(m, 0) + 1

            rows.append({
                "case_id": meta["case_id"],
                "split": meta["split"],
                "cropped_shape": "x".join(str(x) for x in cs),
                "crop_start": json.dumps(meta["crop_start"]),
                "crop_end": json.dumps(meta["crop_end"]),
                "et_voxels": meta["et_voxels"] if meta.get("et_voxels") is not None else "",
                "wt_voxels": meta["wt_voxels"] if meta.get("wt_voxels") is not None else "",
                "relative_dir": f"{meta['split']}/{meta['case_id']}",
            })
        counts_cached_per_split[sp] = sp_count

    df = pd.DataFrame(
        rows,
        columns=[
            "case_id",
            "split",
            "cropped_shape",
            "crop_start",
            "crop_end",
            "et_voxels",
            "wt_voxels",
            "relative_dir",
        ],
    )
    if not df.empty:
        df = df.sort_values(by=["split", "case_id"], ascending=[False, True]).reset_index(drop=True)

    total_bytes = sum(p.stat().st_size for p in cache_root.rglob("*") if p.is_file())
    shapes_arr = np.asarray(shapes, dtype=np.float64) if shapes else np.zeros((0, 3))
    stats = {
        "counts_cached_on_disk": counts_cached_per_split,
        "total_cache_size_bytes": int(total_bytes),
        "total_cache_size_gb": round(total_bytes / (1024 ** 3), 4),
        "mean_cropped_shape": np.round(shapes_arr.mean(axis=0), 2).tolist() if shapes_arr.size else [],
        "max_cropped_shape": shapes_arr.max(axis=0).astype(int).tolist() if shapes_arr.size else [],
        "fallback_cases_count": fallback_total,
        "fallback_per_modality": fallback_per_mod,
    }
    return df, stats


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Run deterministic preprocessing for IITM glioma MRI dataset."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("participants/participants"),
        help="Dataset root containing train/ and test_inputs/ (default: participants/participants)",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("cache"),
        help="Output cache root directory (default: ./cache)",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="train,test",
        help="Comma-separated splits to process (default: train,test)",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=2,
        help="Number of worker processes, 1..4 (default: 2)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing complete cached cases (default: skip completed)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N sorted cases per split (for smoke testing)",
    )
    return parser.parse_args()


def main() -> None:
    """Run preprocessing across requested splits with multiprocessing and resumability."""
    t_start = time.perf_counter()
    args = parse_args()
    n_workers = max(1, min(4, int(args.n_workers)))
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    cache_root: Path = args.cache_root
    cache_root.mkdir(parents=True, exist_ok=True)
    save_preprocess_config(cache_root, PREPROCESS_CONFIG)

    discovered = discover_cases(args.data_root, splits=splits)

    tasks: list[dict[str, Any]] = []
    skipped_per_split: dict[str, int] = {sp: 0 for sp in splits}
    processed_per_split: dict[str, int] = {sp: 0 for sp in splits}
    failed_per_split: dict[str, int] = {sp: 0 for sp in splits}
    error_entries: list[str] = []

    for sp in splits:
        cases = discovered[sp]
        if args.limit is not None:
            cases = cases[: max(0, int(args.limit))]
        for c in cases:
            if not args.overwrite and is_case_cached(cache_root, sp, c["case_id"], c["has_label"]):
                skipped_per_split[sp] += 1
                continue
            tasks.append({
                "case_id": c["case_id"],
                "split": sp,
                "case_dir": str(c["case_dir"]),
                "has_label": c["has_label"],
                "cache_root": str(cache_root),
            })

    print(
        f"Preprocessing start | splits={splits} | queued={len(tasks)} | "
        f"skipped_existing={sum(skipped_per_split.values())} | n_workers={n_workers}",
        flush=True,
    )

    if tasks:
        if n_workers <= 1:
            results_iter = (_worker_preprocess(t) for t in tasks)
            for idx, res in enumerate(results_iter, start=1):
                sp = res["split"]
                if res["ok"]:
                    processed_per_split[sp] += 1
                else:
                    failed_per_split[sp] += 1
                    error_entries.append(f"=== {sp}/{res['case_id']} ===\n{res['traceback']}")
                if idx % 25 == 0 or idx == len(tasks):
                    print(
                        f"Progress: {idx}/{len(tasks)} queued cases | "
                        f"elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )
        else:
            with mp.Pool(processes=n_workers, maxtasksperchild=20) as pool:
                for idx, res in enumerate(pool.imap(_worker_preprocess, tasks, chunksize=2), start=1):
                    sp = res["split"]
                    if res["ok"]:
                        processed_per_split[sp] += 1
                    else:
                        failed_per_split[sp] += 1
                        error_entries.append(f"=== {sp}/{res['case_id']} ===\n{res['traceback']}")
                    if idx % 25 == 0 or idx == len(tasks):
                        print(
                            f"Progress: {idx}/{len(tasks)} queued cases | "
                            f"elapsed={time.perf_counter() - t_start:.1f}s",
                            flush=True,
                        )

    err_log_path = cache_root / "preprocess_errors.log"
    if error_entries:
        with open(err_log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(error_entries))
    elif not err_log_path.exists():
        err_log_path.write_text("", encoding="utf-8")

    index_df, cache_stats = _collect_cache_index_and_stats(cache_root)
    index_path = cache_root / "index.csv"
    index_df.to_csv(index_path, index=False)

    wall_sec = round(time.perf_counter() - t_start, 2)
    summary = {
        "splits_requested": list(splits),
        "limit_per_split": args.limit,
        "overwrite": bool(args.overwrite),
        "n_workers": n_workers,
        "processed_in_run_per_split": processed_per_split,
        "skipped_existing_per_split": skipped_per_split,
        "failed_per_split": failed_per_split,
        "counts_cached_on_disk": cache_stats["counts_cached_on_disk"],
        "total_cache_size_bytes": cache_stats["total_cache_size_bytes"],
        "total_cache_size_gb": cache_stats["total_cache_size_gb"],
        "mean_cropped_shape": cache_stats["mean_cropped_shape"],
        "max_cropped_shape": cache_stats["max_cropped_shape"],
        "fallback_cases_count": cache_stats["fallback_cases_count"],
        "fallback_per_modality": cache_stats["fallback_per_modality"],
        "total_wall_time_sec": wall_sec,
    }

    summary_path = cache_root / "preprocess_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=json_default)

    print(
        f"Preprocessing finished in {wall_sec}s | processed={processed_per_split} | "
        f"skipped={skipped_per_split} | failed={failed_per_split} | "
        f"cache_size={summary['total_cache_size_gb']} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
