"""Local re-implementation of the IITM Round 2 glioma segmentation leaderboard metric.

All volumes are assumed 1 mm isotropic. Metrics are computed per case and averaged:
  - Region scores (WT: {1,2,3}, TC: {1,3}, ET: {3}):
      Dice = 2|P&G|/(|P|+|G|), HD95 in mm (95th percentile of pooled both-directed
      6-connected surface distances computed on cropped union bbox +2 margin via
      distance_transform_edt, matching src/metrics.py; note the organisers' exact
      HD95 boundary/empty implementation is unknown and minor differences may exist).
      S_HD = 1 - min(HD95, 100)/100
      S_region = 0.7 * Dice + 0.3 * S_HD
      Empty rule: both empty -> Dice=1, S_HD=1, S_region=1;
                  exactly one empty -> Dice=0, S_HD=0, S_region=0.
      Points: 20 * mean(S_WT) + 20 * mean(S_TC) + 25 * mean(S_ET).
  - Lesion-wise sensitivity (10 pts):
      26-connected components of GT WT; fraction overlapping pred WT (>=1 voxel);
      if GT has 0 WT lesions, sensitivity is set to 1.0 (counted in summary).
  - False-positive control (10 pts):
      Total cm3 (voxels / 1000) of predicted WT 26-connected components with 0
      overlap with GT WT; per-case points = 10 * max(0, 1 - FP_cm3 / 10).
Total score = 85 points max.
"""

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
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import ndimage

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case, load_split  # noqa: E402
from src.metrics import dice_binary, hd95_binary  # noqa: E402
from src.postprocess import PostprocParams, params_to_dict, postprocess_probs  # noqa: E402

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int32)
_REGION_WEIGHTS = {"WT": 20.0, "TC": 20.0, "ET": 25.0}
_SEED = 42


ASSUMPTIONS: list[str] = [
    "All volumes are 1 mm isotropic (1000 voxels = 1 cm3).",
    (
        "HD95 uses cropped union bounding box (+2 voxel margin), 6-connected binary erosion "
        "surfaces (falling back to mask when erosion is empty), and pooled both-directed "
        "Euclidean distance transforms (same algorithm as src/metrics.py). The organisers' exact "
        "HD95 code is unknown, so minor surface-extraction differences could shift HD95 slightly."
    ),
    (
        "Empty-region rule overrides HD95 for scoring: if both GT and prediction are empty, "
        "Dice=1.0, S_HD=1.0, S_region=1.0 (reported HD95=0.0); if exactly one is empty, "
        "Dice=0.0, S_HD=0.0, S_region=0.0 (reported convenience HD95 uses metrics.BRATS_EMPTY_HD95=373.13)."
    ),
    (
        "If GT WT has 0 lesions (0 foreground voxels), lesion_sens is set to 1.0 and such "
        "cases are counted in the summary."
    ),
    (
        "When --wt-cc-min > 0, 26-connected components of (labels > 0) strictly smaller than "
        "wt_cc_min voxels are removed by setting all voxels in those components to 0, "
        "preserving ET subset TC subset WT hierarchy."
    ),
    (
        "Bootstrap 95% CIs resample the N evaluated cases with replacement (seed=42); paired "
        "bootstrap differences use identical case-index draws on aligned case IDs."
    ),
]


def _bbox_slices_with_margin(
    mask: np.ndarray,
    margin: int = 1,
) -> tuple[slice, slice, slice] | None:
    """Return padded bounding-box slices around non-zero voxels of mask, or None if empty."""
    if not np.any(mask):
        return None
    ax0 = np.flatnonzero(mask.any(axis=(1, 2)))
    ax1 = np.flatnonzero(mask.any(axis=(0, 2)))
    ax2 = np.flatnonzero(mask.any(axis=(0, 1)))
    x0 = max(0, int(ax0[0]) - margin)
    x1 = min(mask.shape[0], int(ax0[-1]) + 1 + margin)
    y0 = max(0, int(ax1[0]) - margin)
    y1 = min(mask.shape[1], int(ax1[-1]) + 1 + margin)
    z0 = max(0, int(ax2[0]) - margin)
    z1 = min(mask.shape[2], int(ax2[-1]) + 1 + margin)
    return slice(x0, x1), slice(y0, y1), slice(z0, z1)


def assert_label_hierarchy(labels: np.ndarray, context: str = "") -> None:
    """Assert uint8 labels in {0,1,2,3} and strict ET subset TC subset WT."""
    if labels.dtype != np.uint8:
        raise AssertionError(f"{context}: expected uint8 labels, got {labels.dtype}")
    uniq = np.unique(labels)
    if not np.all(np.isin(uniq, [0, 1, 2, 3])):
        raise AssertionError(f"{context}: labels outside {{0,1,2,3}}: {uniq.tolist()}")
    wt = labels > 0
    tc = (labels == 1) | (labels == 3)
    et = labels == 3
    if not np.all(et <= tc):
        raise AssertionError(f"{context}: hierarchy violated (ET not subset of TC)")
    if not np.all(tc <= wt):
        raise AssertionError(f"{context}: hierarchy violated (TC not subset of WT)")


def remove_small_wt_components(labels: np.ndarray, wt_cc_min: int) -> np.ndarray:
    """Remove 26-connected WT components smaller than wt_cc_min voxels by zeroing them."""
    if wt_cc_min <= 0:
        return labels
    wt = labels > 0
    slices = _bbox_slices_with_margin(wt, margin=1)
    if slices is None:
        return labels

    sx, sy, sz = slices
    wt_crop = wt[sx, sy, sz]
    labeled, num_cc = ndimage.label(wt_crop, structure=_STRUCT_26)
    if num_cc == 0:
        return labels

    sizes = np.bincount(labeled.ravel())
    remove_mask_crop = (labeled > 0) & (sizes[labeled] < wt_cc_min)
    if not np.any(remove_mask_crop):
        return labels

    out = labels.copy()
    sub = out[sx, sy, sz]
    sub[remove_mask_crop] = 0
    return out


def probs_to_labels(
    probs: np.ndarray,
    params: PostprocParams,
    wt_cc_min: int = 0,
    case_id: str = "",
) -> np.ndarray:
    """Convert [3,D,H,W] probabilities into uint8 hierarchical labels with optional filtering."""
    labels = postprocess_probs(probs, params)
    if wt_cc_min > 0:
        labels = remove_small_wt_components(labels, wt_cc_min)
    assert_label_hierarchy(labels, context=case_id or "probs_to_labels")
    return labels


def score_case(pred_labels: np.ndarray, gt_labels: np.ndarray) -> dict[str, Any]:
    """Compute IITM Round 2 leaderboard per-case metrics and points breakdown."""
    pred = np.asarray(pred_labels)
    gt = np.asarray(gt_labels)
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred {pred.shape} vs gt {gt.shape}")

    regions = {
        "WT": (pred > 0, gt > 0),
        "TC": ((pred == 1) | (pred == 3), (gt == 1) | (gt == 3)),
        "ET": (pred == 3, gt == 3),
    }

    out: dict[str, Any] = {}
    for name, (pm, gm) in regions.items():
        p_sum = int(pm.sum())
        g_sum = int(gm.sum())
        if p_sum == 0 and g_sum == 0:
            dice = 1.0
            hd95 = 0.0
            s_hd = 1.0
            s_reg = 1.0
        elif p_sum == 0 or g_sum == 0:
            dice = 0.0
            hd95 = hd95_binary(pm, gm, spacing=(1.0, 1.0, 1.0))
            s_hd = 0.0
            s_reg = 0.0
        else:
            dice = dice_binary(pm, gm)
            hd95 = hd95_binary(pm, gm, spacing=(1.0, 1.0, 1.0))
            s_hd = 1.0 - min(hd95, 100.0) / 100.0
            s_reg = 0.7 * dice + 0.3 * s_hd

        out[f"dice_{name}"] = float(dice)
        out[f"hd95_{name}"] = float(hd95)
        out[f"s_hd_{name}"] = float(s_hd)
        out[f"s_region_{name}"] = float(s_reg)
        out[f"pts_{name}"] = float(_REGION_WEIGHTS[name] * s_reg)

    gt_wt = regions["WT"][1]
    pred_wt = regions["WT"][0]

    # Lesion-wise sensitivity (26-connected components of GT WT)
    gt_slices = _bbox_slices_with_margin(gt_wt, margin=1)
    if gt_slices is None:
        n_gt_lesions = 0
        lesion_sens = 1.0
        gt_zero_wt = True
    else:
        sx, sy, sz = gt_slices
        gt_crop = gt_wt[sx, sy, sz]
        pred_crop = pred_wt[sx, sy, sz]
        gt_cc, n_gt_lesions = ndimage.label(gt_crop, structure=_STRUCT_26)
        assert n_gt_lesions > 0
        hit_ids = np.unique(gt_cc[pred_crop])
        n_hit = int(np.sum(hit_ids > 0))
        lesion_sens = float(n_hit / n_gt_lesions)
        gt_zero_wt = False

    # False-positive control (26-connected predicted WT components with 0 GT WT overlap)
    pred_slices = _bbox_slices_with_margin(pred_wt, margin=1)
    if pred_slices is None:
        fp_vox = 0
        fp_cm3 = 0.0
        fp_points = 10.0
    else:
        sx, sy, sz = pred_slices
        pred_crop = pred_wt[sx, sy, sz]
        gt_crop = gt_wt[sx, sy, sz]
        pred_cc, n_pred_cc = ndimage.label(pred_crop, structure=_STRUCT_26)
        sizes = np.bincount(pred_cc.ravel())
        overlap_ids = np.unique(pred_cc[gt_crop])
        is_fp = np.ones(n_pred_cc + 1, dtype=bool)
        is_fp[0] = False
        is_fp[overlap_ids] = False
        fp_vox = int(sizes[is_fp].sum())
        fp_cm3 = float(fp_vox) / 1000.0
        fp_points = float(10.0 * max(0.0, 1.0 - fp_cm3 / 10.0))

    lesion_points = float(10.0 * lesion_sens)
    total_points = float(
        out["pts_WT"] + out["pts_TC"] + out["pts_ET"] + lesion_points + fp_points
    )

    out.update(
        {
            "n_gt_lesions": int(n_gt_lesions),
            "gt_zero_wt": bool(gt_zero_wt),
            "lesion_sens": float(lesion_sens),
            "pts_lesion": lesion_points,
            "fp_voxels": int(fp_vox),
            "fp_cm3": float(fp_cm3),
            "pts_fp": fp_points,
            "total_points": total_points,
        }
    )
    return out


def _score_worker(task: tuple[str, str, str, dict[str, Any], int]) -> dict[str, Any]:
    """Multiprocessing worker for one validation case."""
    pack_root_str, probs_dir_str, case_id, params_dict, wt_cc_min = task
    probs_path = Path(probs_dir_str) / f"{case_id}.npy"
    if not probs_path.is_file():
        raise FileNotFoundError(f"Missing probability map: {probs_path}")

    probs = np.load(probs_path, allow_pickle=False)
    case = load_case(pack_root_str, case_id, split="train", load_seg=True)
    gt_seg = case["seg"]
    assert gt_seg is not None, f"{case_id}: seg is None"

    params = PostprocParams(
        et_thr=float(params_dict["et_thr"]),
        et_cc_min=int(params_dict["et_cc_min"]),
        et_total_min=int(params_dict["et_total_min"]),
    )
    pred_labels = probs_to_labels(probs, params, wt_cc_min=wt_cc_min, case_id=case_id)
    metrics = score_case(pred_labels, gt_seg)
    metrics["case_id"] = case_id
    return metrics


def _compute_bootstrap(
    df: pd.DataFrame,
    n_boot: int,
    seed: int = _SEED,
    baseline_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute percentile bootstrap 95% CIs across cases for points blocks and paired diff."""
    cols = ["pts_WT", "pts_TC", "pts_ET", "pts_lesion", "pts_fp", "total_points"]
    n = len(df)
    summary: dict[str, Any] = {}
    if n == 0 or n_boot <= 0:
        for c in cols:
            mean_val = float(df[c].mean()) if n > 0 else 0.0
            summary[c] = {"mean": mean_val, "ci_low": mean_val, "ci_high": mean_val}
        return summary

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))

    for c in cols:
        vals = df[c].to_numpy(dtype=np.float64)
        boot_means = vals[idx].mean(axis=1)
        lo, hi = np.percentile(boot_means, [2.5, 97.5])
        summary[c] = {
            "mean": float(vals.mean()),
            "ci_low": float(lo),
            "ci_high": float(hi),
        }

    if baseline_df is not None:
        merged = pd.merge(
            df[["case_id", "total_points"]],
            baseline_df[["case_id", "total_points"]],
            on="case_id",
            suffixes=("", "_base"),
            validate="one_to_one",
        )
        if len(merged) != n:
            raise ValueError(
                f"Baseline CSV case mismatch: expected {n} matched cases, got {len(merged)}"
            )
        # Re-align delta in exact df case_id order so bootstrap indices match
        delta_map = dict(
            zip(
                merged["case_id"],
                merged["total_points"] - merged["total_points_base"],
            )
        )
        diffs = np.array([delta_map[cid] for cid in df["case_id"]], dtype=np.float64)
        boot_diffs = diffs[idx].mean(axis=1)
        d_lo, d_hi = np.percentile(boot_diffs, [2.5, 97.5])
        summary["paired_diff_vs_baseline"] = {
            "mean": float(diffs.mean()),
            "ci_low": float(d_lo),
            "ci_high": float(d_hi),
        }

    return summary


def score_dataset(
    case_ids: list[str],
    pred_label_fn: Callable[[str], tuple[np.ndarray, np.ndarray]],
    n_bootstrap: int = 1000,
    seed: int = _SEED,
    baseline_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score a sorted list of cases given pred_label_fn(case_id) -> (pred_labels, gt_labels)."""
    ordered_ids = sorted(case_ids)
    rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []

    for cid in ordered_ids:
        try:
            pred_labels, gt_labels = pred_label_fn(cid)
            assert_label_hierarchy(pred_labels, context=cid)
            row = score_case(pred_labels, gt_labels)
            row["case_id"] = cid
            rows.append(row)
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"ERROR [{cid}]: {exc}\n{tb}", file=sys.stderr, flush=True)
            failed.append({"case_id": cid, "error": str(exc)})

    if failed:
        raise RuntimeError(f"{len(failed)} case(s) failed scoring: {[f['case_id'] for f in failed]}")

    df = _build_ordered_df(rows)
    summary = _summarize_dataframe(df, n_bootstrap=n_bootstrap, seed=seed, baseline_df=baseline_df)
    return df, summary


def _build_ordered_df(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a sorted per-case DataFrame with stable column ordering."""
    cols = [
        "case_id",
        "total_points",
        "pts_WT",
        "pts_TC",
        "pts_ET",
        "pts_lesion",
        "pts_fp",
        "dice_WT",
        "hd95_WT",
        "s_hd_WT",
        "s_region_WT",
        "dice_TC",
        "hd95_TC",
        "s_hd_TC",
        "s_region_TC",
        "dice_ET",
        "hd95_ET",
        "s_hd_ET",
        "s_region_ET",
        "n_gt_lesions",
        "gt_zero_wt",
        "lesion_sens",
        "fp_voxels",
        "fp_cm3",
    ]
    df = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)
    return df[cols]


def _summarize_dataframe(
    df: pd.DataFrame,
    n_bootstrap: int = 1000,
    seed: int = _SEED,
    baseline_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Aggregate leaderboard points, convenience means, edge counts, and bootstrap CIs."""
    boot = _compute_bootstrap(df, n_boot=n_bootstrap, seed=seed, baseline_df=baseline_df)
    out: dict[str, Any] = {
        "n_cases": int(len(df)),
        "points": {
            "WT": float(df["pts_WT"].mean()),
            "TC": float(df["pts_TC"].mean()),
            "ET": float(df["pts_ET"].mean()),
            "lesion": float(df["pts_lesion"].mean()),
            "fp": float(df["pts_fp"].mean()),
            "total": float(df["total_points"].mean()),
        },
        "mean_metrics": {
            "dice_WT": float(df["dice_WT"].mean()),
            "dice_TC": float(df["dice_TC"].mean()),
            "dice_ET": float(df["dice_ET"].mean()),
            "hd95_WT": float(df["hd95_WT"].mean()),
            "hd95_TC": float(df["hd95_TC"].mean()),
            "hd95_ET": float(df["hd95_ET"].mean()),
            "lesion_sens": float(df["lesion_sens"].mean()),
            "fp_cm3": float(df["fp_cm3"].mean()),
        },
        "counts": {
            "gt_zero_wt_cases": int(df["gt_zero_wt"].sum()),
            "fp_cm3_gt_1_cases": int((df["fp_cm3"] > 1.0).sum()),
            "lesion_sens_lt_1_cases": int((df["lesion_sens"] < 1.0).sum()),
        },
        "bootstrap": boot,
        "bootstrap_iters": int(n_bootstrap),
        "bootstrap_seed": int(seed),
        "assumptions": ASSUMPTIONS,
    }
    return out


def _resolve_probs_dir_name(probs_dir: Path) -> str:
    """Derive meaningful folder stem (e.g. 'best_flip8' from '.../best_flip8/probs')."""
    if probs_dir.name == "probs" and probs_dir.parent.name:
        return probs_dir.parent.name
    return probs_dir.name


def _write_summary_md(
    out_path: Path,
    run_title: str,
    params: PostprocParams,
    wt_cc_min: int,
    summary: dict[str, Any],
    df: pd.DataFrame,
) -> None:
    """Write human-readable leaderboard score report markdown."""
    pts = summary["points"]
    mm = summary["mean_metrics"]
    cnt = summary["counts"]
    boot = summary["bootstrap"]

    def _fmt_ci(key: str) -> str:
        b = boot[key]
        return f"{b['mean']:.3f} [{b['ci_low']:.3f}, {b['ci_high']:.3f}]"

    lines = [
        f"# Leaderboard Score Report: {run_title}",
        "",
        f"- **Cases scored:** {summary['n_cases']}",
        f"- **Post-processing:** `{params_to_dict(params)}`, `wt_cc_min={wt_cc_min}`",
        f"- **Bootstrap:** {summary['bootstrap_iters']} resamples (seed {summary['bootstrap_seed']})",
        "",
        "## Points Summary (out of 85)",
        "",
        "| Block | Max | Mean | Bootstrap 95% CI |",
        "|---|---:|---:|---|",
        f"| WT | 20 | {pts['WT']:.4f} | {_fmt_ci('pts_WT')} |",
        f"| TC | 20 | {pts['TC']:.4f} | {_fmt_ci('pts_TC')} |",
        f"| ET | 25 | {pts['ET']:.4f} | {_fmt_ci('pts_ET')} |",
        f"| Lesion sens | 10 | {pts['lesion']:.4f} | {_fmt_ci('pts_lesion')} |",
        f"| FP control | 10 | {pts['fp']:.4f} | {_fmt_ci('pts_fp')} |",
        f"| **TOTAL** | **85** | **{pts['total']:.4f}** | **{_fmt_ci('total_points')}** |",
        "",
    ]

    if "paired_diff_vs_baseline" in boot:
        pd_info = boot["paired_diff_vs_baseline"]
        lines.extend(
            [
                f"- **Paired difference vs baseline:** "
                f"{pd_info['mean']:+.4f} [{pd_info['ci_low']:+.4f}, {pd_info['ci_high']:+.4f}]",
                "",
            ]
        )

    lines.extend(
        [
            "## Convenience Region Averages & Counts",
            "",
            f"- Mean Dice (WT / TC / ET): `{mm['dice_WT']:.6f}` / `{mm['dice_TC']:.6f}` / `{mm['dice_ET']:.6f}`",
            f"- Mean HD95 (WT / TC / ET): `{mm['hd95_WT']:.4f}` / `{mm['hd95_TC']:.4f}` / `{mm['hd95_ET']:.4f}`",
            f"- Mean lesion_sens: `{mm['lesion_sens']:.6f}`, Mean FP cm3: `{mm['fp_cm3']:.4f}`",
            f"- Cases with gt_zero_wt: `{cnt['gt_zero_wt_cases']}`",
            f"- Cases with fp_cm3 > 1.0: `{cnt['fp_cm3_gt_1_cases']}`",
            f"- Cases with lesion_sens < 1.0: `{cnt['lesion_sens_lt_1_cases']}`",
            "",
            "## Lowest 10 Cases by TOTAL Points",
            "",
            "| case_id | total_points | s_region_ET | lesion_sens | fp_cm3 |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    lowest10 = df.sort_values("total_points", ascending=True).head(10)
    for _, r in lowest10.iterrows():
        lines.append(
            f"| {r['case_id']} | {r['total_points']:.4f} | {r['s_region_ET']:.4f} | "
            f"{r['lesion_sens']:.4f} | {r['fp_cm3']:.4f} |"
        )

    lines.extend(["", "## Assumptions", ""])
    for item in ASSUMPTIONS:
        lines.append(f"- {item}")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_cli(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute leaderboard scoring from CLI arguments and save outputs."""
    t0 = time.perf_counter()
    pack_root = Path(args.pack_root)
    probs_dir = Path(args.probs_dir)
    if not probs_dir.is_dir():
        raise FileNotFoundError(f"Probs directory not found: {probs_dir}")

    split_val_ids = sorted(str(c) for c in load_split(pack_root)["val"])
    prob_ids = sorted(p.stem for p in probs_dir.glob("*.npy"))
    if not prob_ids:
        raise ValueError(f"No .npy probability files found in {probs_dir}")

    if args.limit is not None:
        if args.limit <= 0:
            raise ValueError(f"--limit must be positive, got {args.limit}")
        case_ids = prob_ids[: args.limit]
    else:
        if prob_ids != split_val_ids:
            raise ValueError(
                f"Probs IDs ({len(prob_ids)}) do not match split_v1.json val IDs ({len(split_val_ids)})"
            )
        case_ids = prob_ids

    params = PostprocParams(
        et_thr=float(args.et_thr),
        et_cc_min=int(args.et_cc_min),
        et_total_min=int(args.et_total_min),
    )
    wt_cc_min = int(args.wt_cc_min)

    baseline_df: pd.DataFrame | None = None
    if args.baseline_per_case:
        baseline_df = pd.read_csv(args.baseline_per_case)

    probs_dir_name = _resolve_probs_dir_name(probs_dir)
    run_title = f"{probs_dir_name}_{args.config_name}"
    out_dir = Path("runs") / "lb_score" / run_title
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (str(pack_root), str(probs_dir), cid, params_to_dict(params), wt_cc_min)
        for cid in case_ids
    ]

    rows: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    n_workers = max(1, int(args.n_workers))

    if n_workers == 1:
        for task in tasks:
            cid = task[2]
            try:
                rows.append(_score_worker(task))
            except Exception as exc:
                tb = traceback.format_exc()
                print(f"ERROR [{cid}]: {exc}\n{tb}", file=sys.stderr, flush=True)
                failed.append({"case_id": cid, "error": str(exc)})
    else:
        with mp.Pool(processes=n_workers) as pool:
            async_results = [(task[2], pool.apply_async(_score_worker, (task,))) for task in tasks]
            for cid, res in async_results:
                try:
                    rows.append(res.get())
                except Exception as exc:
                    print(f"ERROR [{cid}]: {exc}", file=sys.stderr, flush=True)
                    failed.append({"case_id": cid, "error": str(exc)})

    if failed:
        raise RuntimeError(f"{len(failed)} case(s) failed: {[f['case_id'] for f in failed]}")

    df = _build_ordered_df(rows)
    summary = _summarize_dataframe(
        df,
        n_bootstrap=int(args.bootstrap),
        seed=_SEED,
        baseline_df=baseline_df,
    )
    summary["config_name"] = args.config_name
    summary["probs_dir"] = str(probs_dir)
    summary["postproc"] = {**params_to_dict(params), "wt_cc_min": wt_cc_min}
    summary["wall_sec"] = round(time.perf_counter() - t0, 3)

    per_case_path = out_dir / "per_case.csv"
    summary_json_path = out_dir / "summary.json"
    summary_md_path = out_dir / "summary.md"

    df.to_csv(per_case_path, index=False)
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    _write_summary_md(summary_md_path, run_title, params, wt_cc_min, summary, df)

    pts = summary["points"]
    b_tot = summary["bootstrap"]["total_points"]
    diff_msg = ""
    if "paired_diff_vs_baseline" in summary["bootstrap"]:
        d = summary["bootstrap"]["paired_diff_vs_baseline"]
        diff_msg = f" | diff_vs_base={d['mean']:+.3f} [{d['ci_low']:+.3f},{d['ci_high']:+.3f}]"

    print(
        f"[{run_title}] n={len(df)} | WT={pts['WT']:.3f} TC={pts['TC']:.3f} ET={pts['ET']:.3f} "
        f"Les={pts['lesion']:.3f} FP={pts['fp']:.3f} | TOTAL={pts['total']:.3f} "
        f"[{b_tot['ci_low']:.3f},{b_tot['ci_high']:.3f}]{diff_msg} | {summary['wall_sec']:.2f}s",
        flush=True,
    )
    return df, summary


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for leaderboard_score.py."""
    parser = argparse.ArgumentParser(
        description="Compute local IITM Round 2 85-point leaderboard metrics on saved probs."
    )
    parser.add_argument("--pack-root", default="./pack", help="Path to packed dataset root")
    parser.add_argument("--probs-dir", required=True, help="Directory with <case_id>.npy probs")
    parser.add_argument("--config-name", required=True, help="Configuration label for output dir")
    parser.add_argument("--et-thr", type=float, default=0.5, help="ET probability threshold")
    parser.add_argument("--et-cc-min", type=int, default=0, help="Min ET 26-CC size in voxels")
    parser.add_argument("--et-total-min", type=int, default=0, help="Min total ET volume in voxels")
    parser.add_argument("--wt-cc-min", type=int, default=0, help="Min WT 26-CC size in voxels")
    parser.add_argument("--n-workers", type=int, default=3, help="Multiprocessing worker count")
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N sorted cases")
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap resamples (seed 42)")
    parser.add_argument(
        "--baseline-per-case",
        default=None,
        help="Optional baseline per_case.csv for paired bootstrap difference CI",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_cli(args)


if __name__ == "__main__":
    main()
