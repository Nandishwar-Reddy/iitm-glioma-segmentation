#!/usr/bin/env python3
"""Evaluate trained 3D glioma checkpoint on validation split with optional flip8 TTA."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case, load_split  # noqa: E402
from src.infer import load_model, predict_auto  # noqa: E402
from src.model_b import ARCH_CHOICES  # noqa: E402
from src.metrics import region_metrics  # noqa: E402
from src.regions import regions_to_labels  # noqa: E402


def _compute_case_metrics_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker function: compute Dice, HD95, and voxel-level ET metrics for one case."""
    cid = task["case_id"]
    try:
        pred_labels = task["pred_labels"]
        gt_labels = task["gt_labels"]
        spacing = task["spacing"]

        rm = region_metrics(pred_labels, gt_labels, spacing=spacing)

        pred_et = pred_labels == 3
        gt_et = gt_labels == 3
        tp = int(np.logical_and(pred_et, gt_et).sum())
        fp = int(np.logical_and(pred_et, ~gt_et).sum())
        fn = int(np.logical_and(~pred_et, gt_et).sum())
        gt_et_vox = int(gt_et.sum())
        pred_et_vox = int(pred_et.sum())

        if tp + fp > 0:
            et_prec = float(tp / (tp + fp))
        else:
            et_prec = 1.0 if gt_et_vox == 0 else 0.0

        if tp + fn > 0:
            et_rec = float(tp / (tp + fn))
        else:
            et_rec = 1.0 if pred_et_vox == 0 else 0.0

        row = {
            "case_id": cid,
            "is_sel12": bool(task["is_sel12"]),
            "shape": "x".join(str(x) for x in gt_labels.shape),
            "used_sliding": bool(task["used_sliding"]),
            "pred_sec": round(float(task["pred_sec"]), 4),
            "peak_gpu_mb": round(float(task["peak_gpu_mb"]), 2),
            "dice_WT": round(rm["dice_WT"], 6),
            "dice_TC": round(rm["dice_TC"], 6),
            "dice_ET": round(rm["dice_ET"], 6),
            "hd95_WT": round(rm["hd95_WT"], 4),
            "hd95_TC": round(rm["hd95_TC"], 4),
            "hd95_ET": round(rm["hd95_ET"], 4),
            "gt_et_voxels": gt_et_vox,
            "pred_et_voxels": pred_et_vox,
            "et_tp": tp,
            "et_fp": fp,
            "et_fn": fn,
            "et_precision": round(et_prec, 6),
            "et_recall": round(et_rec, 6),
            "gt_et_empty_pred_et_pos": bool(gt_et_vox == 0 and pred_et_vox > 0),
        }
        return {"ok": True, "row": row}
    except Exception:
        return {"ok": False, "case_id": cid, "traceback": traceback.format_exc()}


def _subset_metrics(sub_df: pd.DataFrame) -> dict[str, Any]:
    """Compute mean Dice/HD95 for WT/TC/ET and ET voxel precision/recall on a subset."""
    n = int(len(sub_df))
    if n == 0:
        return {"n": 0}
    tp_sum = int(sub_df["et_tp"].sum())
    fp_sum = int(sub_df["et_fp"].sum())
    fn_sum = int(sub_df["et_fn"].sum())
    pooled_prec = float(tp_sum / (tp_sum + fp_sum)) if (tp_sum + fp_sum) > 0 else (1.0 if fn_sum == 0 else 0.0)
    pooled_rec = float(tp_sum / (tp_sum + fn_sum)) if (tp_sum + fn_sum) > 0 else (1.0 if fp_sum == 0 else 0.0)

    return {
        "n": n,
        "mean_dice_WT": round(float(sub_df["dice_WT"].mean()), 6),
        "mean_dice_TC": round(float(sub_df["dice_TC"].mean()), 6),
        "mean_dice_ET": round(float(sub_df["dice_ET"].mean()), 6),
        "mean_hd95_WT": round(float(sub_df["hd95_WT"].mean()), 4),
        "mean_hd95_TC": round(float(sub_df["hd95_TC"].mean()), 4),
        "mean_hd95_ET": round(float(sub_df["hd95_ET"].mean()), 4),
        "pooled_et_precision": round(pooled_prec, 6),
        "pooled_et_recall": round(pooled_rec, 6),
        "mean_et_precision": round(float(sub_df["et_precision"].mean()), 6),
        "mean_et_recall": round(float(sub_df["et_recall"].mean()), 6),
        "n_et_empty_gt": int((sub_df["gt_et_voxels"] == 0).sum()),
        "n_et_fp_in_empty": int(sub_df["gt_et_empty_pred_et_pos"].sum()),
    }


def _print_subset_table(subsets: dict[str, dict[str, Any]]) -> None:
    """Print human-readable Markdown summary table across subsets."""
    print(
        "\n| Subset | n | Dice WT | Dice TC | Dice ET | HD95 WT | HD95 TC | HD95 ET | ET Prec | ET Rec | ET-empty FP |",
        flush=True,
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|", flush=True)
    for name, s in subsets.items():
        if s.get("n", 0) == 0:
            print(f"| `{name}` | 0 | - | - | - | - | - | - | - | - | - |", flush=True)
            continue
        print(
            f"| `{name}` | {s['n']} | {s['mean_dice_WT']:.4f} | {s['mean_dice_TC']:.4f} | {s['mean_dice_ET']:.4f} | "
            f"{s['mean_hd95_WT']:.2f} | {s['mean_hd95_TC']:.2f} | {s['mean_hd95_ET']:.2f} | "
            f"{s['pooled_et_precision']:.4f} | {s['pooled_et_recall']:.4f} | "
            f"{s['n_et_fp_in_empty']}/{s['n_et_empty_gt']} |",
            flush=True,
        )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Evaluate trained checkpoint on validation cases.")
    parser.add_argument("--pack-root", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tta", choices=["none", "flip8"], default="none")
    parser.add_argument("--val-ids", nargs="*", default=None)
    parser.add_argument("--save-probs", action="store_true")
    parser.add_argument("--n-workers", type=int, default=3)
    parser.add_argument("--force-sliding", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arch", choices=list(ARCH_CHOICES), default=None)
    parser.add_argument("--base", type=int, default=None)
    parser.add_argument("--extra-channels", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--avail-channels", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--avail", nargs=4, type=float, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run validation inference + metrics evaluation."""
    t_all0 = time.perf_counter()
    args = parse_args()

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA GPU is not available. Pass --allow-cpu to evaluate on CPU.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")

    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else Path("runs") / "val_eval" / f"{args.ckpt.stem}_{args.tta}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    probs_dir = out_dir / "probs"
    if args.save_probs:
        probs_dir.mkdir(parents=True, exist_ok=True)

    if args.split_file is not None:
        with open(args.split_file, "r", encoding="utf-8") as f:
            split = json.load(f)
    else:
        split = load_split(args.pack_root)
    all_val_sorted = sorted(split["val"])
    sel12_set = set(all_val_sorted[:12])

    val_ids = sorted(args.val_ids) if args.val_ids else all_val_sorted
    if args.limit is not None:
        val_ids = val_ids[: max(0, int(args.limit))]

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = load_model(
        args.ckpt,
        device=device,
        arch=args.arch,
        base=args.base,
        extra_channels=args.extra_channels,
        avail_channels=args.avail_channels,
    )
    n_workers = max(1, int(args.n_workers))

    print(
        f"Evaluating {len(val_ids)} val cases | ckpt={args.ckpt} | tta={args.tta} | "
        f"force_sliding={args.force_sliding} | save_probs={args.save_probs} | n_workers={n_workers}",
        flush=True,
    )

    metric_rows: list[dict[str, Any]] = []
    failures: list[str] = []
    in_flight: list[Any] = []

    def _drain_one(async_res: Any) -> None:
        res = async_res.get()
        if res["ok"]:
            metric_rows.append(res["row"])
        else:
            failures.append(f"=== Metric failure {res['case_id']} ===\n{res['traceback']}")
            print(f"ERROR in metric worker for {res['case_id']}:\n{res['traceback']}", flush=True)

    pool = mp.Pool(processes=n_workers, maxtasksperchild=25) if n_workers > 1 else None
    try:
        for idx, cid in enumerate(val_ids, start=1):
            try:
                case = load_case(args.pack_root, cid, "train", load_seg=True)
                image = case["image"]
                gt_labels = case["seg"]
                meta = case["meta"]
                assert gt_labels is not None, f"{cid}: missing seg"

                pixdim = meta.get("t1n_header", {}).get("pixdim")
                if isinstance(pixdim, list) and len(pixdim) >= 4:
                    spacing = (float(pixdim[1]), float(pixdim[2]), float(pixdim[3]))
                else:
                    spacing = (1.0, 1.0, 1.0)

                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                probs, used_sliding = predict_auto(
                    model=model,
                    image=image,
                    tta=args.tta,
                    amp=use_amp,
                    device=device,
                    force_sliding=args.force_sliding,
                    return_used_sliding=True,
                    avail=args.avail,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                else:
                    peak_mb = 0.0
                pred_sec = time.perf_counter() - t0

                assert probs.dtype == np.float16 and probs.shape == (3, *gt_labels.shape)

                if args.save_probs:
                    np.save(probs_dir / f"{cid}.npy", probs, allow_pickle=False)

                pred_labels = regions_to_labels(probs, thr=0.5)
                assert pred_labels.dtype == np.uint8 and pred_labels.shape == gt_labels.shape

                # Verify ET subset TC subset WT on every case
                wt_m = pred_labels > 0
                tc_m = (pred_labels == 1) | (pred_labels == 3)
                et_m = pred_labels == 3
                assert np.all(et_m <= tc_m) and np.all(tc_m <= wt_m), (
                    f"{cid}: hierarchy violation ET subset TC subset WT"
                )

                task = {
                    "case_id": cid,
                    "is_sel12": cid in sel12_set,
                    "pred_labels": pred_labels,
                    "gt_labels": gt_labels,
                    "spacing": spacing,
                    "pred_sec": pred_sec,
                    "peak_gpu_mb": peak_mb,
                    "used_sliding": used_sliding,
                }

                if pool is not None:
                    in_flight.append(pool.apply_async(_compute_case_metrics_worker, (task,)))
                    if len(in_flight) >= n_workers * 2:
                        _drain_one(in_flight.pop(0))
                else:
                    res = _compute_case_metrics_worker(task)
                    if res["ok"]:
                        metric_rows.append(res["row"])
                    else:
                        failures.append(f"=== Metric failure {cid} ===\n{res['traceback']}")

                del case, image, probs, pred_labels, gt_labels
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            except Exception:
                tb = traceback.format_exc()
                failures.append(f"=== Inference failure {cid} ===\n{tb}")
                print(f"ERROR processing {cid}:\n{tb}", flush=True)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if idx % 15 == 0 or idx == len(val_ids):
                print(f"Progress: {idx}/{len(val_ids)} cases | elapsed={time.perf_counter() - t_all0:.1f}s", flush=True)

        while in_flight:
            _drain_one(in_flight.pop(0))
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if failures:
        (out_dir / "eval_errors.log").write_text("\n".join(failures), encoding="utf-8")

    df = pd.DataFrame(metric_rows).sort_values("case_id").reset_index(drop=True)
    df.to_csv(out_dir / "val_cases.csv", index=False)

    subsets = {
        "all_69": _subset_metrics(df),
        "sel12": _subset_metrics(df[df["is_sel12"]]),
        "other57": _subset_metrics(df[~df["is_sel12"]]),
        "et_empty_gt": _subset_metrics(df[df["gt_et_voxels"] == 0]),
        "et_small_0_lt_1000": _subset_metrics(df[(df["gt_et_voxels"] > 0) & (df["gt_et_voxels"] < 1000)]),
        "et_pos_gt": _subset_metrics(df[df["gt_et_voxels"] > 0]),
    }

    summary = {
        "ckpt": str(args.ckpt),
        "tta": args.tta,
        "force_sliding": bool(args.force_sliding),
        "amp": use_amp,
        "num_cases_requested": len(val_ids),
        "num_cases_succeeded": len(df),
        "num_failures": len(failures),
        "num_sliding_fallbacks": int(df["used_sliding"].sum()) if not df.empty else 0,
        "mean_pred_sec_per_case": round(float(df["pred_sec"].mean()), 4) if not df.empty else 0.0,
        "median_pred_sec_per_case": round(float(df["pred_sec"].median()), 4) if not df.empty else 0.0,
        "peak_gpu_mb": round(float(df["peak_gpu_mb"].max()), 2) if not df.empty else 0.0,
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "subsets": subsets,
    }
    with open(out_dir / "val_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _print_subset_table(subsets)
    print(
        f"\nTiming: mean={summary['mean_pred_sec_per_case']:.3f}s/case, "
        f"median={summary['median_pred_sec_per_case']:.3f}s/case | "
        f"peak_gpu={summary['peak_gpu_mb']:.2f} MB | "
        f"sliding_fallbacks={summary['num_sliding_fallbacks']} | "
        f"total_wall={summary['total_wall_sec']}s | saved={out_dir}",
        flush=True,
    )

    if failures:
        raise RuntimeError(f"eval_val.py failed on {len(failures)}/{len(val_ids)} cases; see {out_dir / 'eval_errors.log'}")


if __name__ == "__main__":
    main()
