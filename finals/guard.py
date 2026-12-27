"""End-to-end QA decision engine combining triage QC, feature-space OOD, ensemble disagreement, and mask plausibility."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.infer import load_model  # noqa: E402
from src.mask_plausibility import (  # noqa: E402
    evaluate_plausibility_flags,
    extract_mask_plausibility_features,
)
from src.metrics import dice_binary  # noqa: E402
from src.ood_features import (  # noqa: E402
    load_ood_reference,
    predict_auto_with_embeddings,
    score_ood_embeddings,
)
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.preprocess import (  # noqa: E402
    EXPECTED_SHAPE,
    FALLBACK_MIN_VOXELS,
    PREPROCESS_CONFIG,
)
from src.triage import MODALITIES, _MEDICAL_MEANINGS  # noqa: E402
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

DEFAULT_POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)

_GUARD_MEDICAL_MEANINGS: dict[str, str] = {
    **_MEDICAL_MEANINGS,
    "ood": (
        "Deep encoder activations fall outside the training manifold, indicating unseen scanner "
        "contrast, unmodelled artefact, or atypical pathology."
    ),
    "disagreement": (
        "High inter-model disagreement signals unstable tumour boundaries where ensemble "
        "predictions are sensitive to inductive bias."
    ),
    "plausibility": (
        "Predicted tumour morphology or volume violates anatomical priors learned from 503 training "
        "ground-truth segmentations."
    ),
}

_EXTREME_ARTEFACT_PREFIXES = (
    "skull_residue",
    "motion_ghost",
    "blur_",
    "noise_",
    "alignment_",
    "low_resolution",
    "intensity_scale_",
)


def _match_ckpt_tag(ckpt_path: str | Path) -> str:
    p = str(ckpt_path).lower().replace("\\", "/")
    if "robust1" in p:
        return "robust1_ema"
    if "robust2" in p:
        return "robust2_ema"
    if "big" in p:
        return "big_last"
    if "gc" in p:
        return "gc_best"
    return Path(ckpt_path).stem


def resolve_ref_paths(ref_paths: dict[str, Any] | Sequence[str | Path] | None) -> dict[str, Any]:
    """Normalize reference paths argument into thresholds, triage_ref2, plausibility_calib, and ood_refs."""
    base = {
        "thresholds": Path("runs/guard/thresholds.json"),
        "triage_ref2": Path("runs/impact/ref_stats2.json"),
        "plausibility_calib": Path("runs/guard/plausibility_calib.json"),
        "ood_refs": {
            "big_last": Path("runs/guard/ood_ref_big_last.npz"),
            "gc_best": Path("runs/guard/ood_ref_gc_best.npz"),
            "robust1_ema": Path("runs/guard/ood_ref_robust1_ema.npz"),
            "robust2_ema": Path("runs/guard/ood_ref_robust2_ema.npz"),
        },
    }
    if ref_paths is None:
        return base
    if isinstance(ref_paths, dict):
        out = dict(base)
        for k in ("thresholds", "triage_ref2", "plausibility_calib"):
            if k in ref_paths and ref_paths[k] is not None:
                out[k] = Path(ref_paths[k])
        if "ood_refs" in ref_paths and isinstance(ref_paths["ood_refs"], dict):
            merged = dict(base["ood_refs"])
            for mk, mv in ref_paths["ood_refs"].items():
                merged[mk] = Path(mv)
            out["ood_refs"] = merged
        return out
    # Sequence of paths (auto-classify by filename)
    out = dict(base)
    ood_map: dict[str, Path] = dict(base["ood_refs"])
    for item in ref_paths:
        p = Path(item)
        name = p.name.lower()
        if "thresholds" in name:
            out["thresholds"] = p
        elif "ref_stats2" in name or "ref_stats" in name:
            out["triage_ref2"] = p
        elif "plausibility" in name:
            out["plausibility_calib"] = p
        elif "ood_ref_" in name:
            tag = p.stem.replace("ood_ref_", "")
            ood_map[tag] = p
    out["ood_refs"] = ood_map
    return out


def preprocess_raw_for_guard(raw_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], tuple[int, int, int], list[float]]:
    """Preprocess raw [4, D, H, W] float32 identically to preprocess.py while handling zeroed missing channels."""
    margin = int(PREPROCESS_CONFIG["crop_margin"])
    clip_pcts = [float(p) for p in PREPROCESS_CONFIG["clip_percentiles"]]
    d_orig, h_orig, w_orig = raw_arr.shape[1:]

    avail_vec = [1.0 if bool(np.any(raw_arr[c] != 0.0)) else 0.0 for c in range(4)]
    brain = np.any(raw_arr != 0.0, axis=0)
    if not np.any(brain):
        raise ValueError("Empty brain mask across all 4 modalities")

    ax0 = np.flatnonzero(brain.any(axis=(1, 2)))
    ax1 = np.flatnonzero(brain.any(axis=(0, 2)))
    ax2 = np.flatnonzero(brain.any(axis=(0, 1)))
    x0 = max(0, int(ax0[0]) - margin)
    x1 = min(d_orig, int(ax0[-1]) + 1 + margin)
    y0 = max(0, int(ax1[0]) - margin)
    y1 = min(h_orig, int(ax1[-1]) + 1 + margin)
    z0 = max(0, int(ax2[0]) - margin)
    z1 = min(w_orig, int(ax2[-1]) + 1 + margin)

    bm = brain[x0:x1, y0:y1, z0:z1]
    norm_ch: list[np.ndarray] = []
    for c in range(4):
        mc = raw_arr[c, x0:x1, y0:y1, z0:z1]
        if avail_vec[c] == 0.0:
            norm_ch.append(np.zeros_like(mc, dtype=np.float16))
            continue
        v = mc[bm & (mc > 0)]
        if v.size < FALLBACK_MIN_VOXELS:
            v = mc[bm]
        lo, hi = np.percentile(v, clip_pcts)
        lo_f, hi_f = float(lo), float(hi)
        vc = np.clip(v, lo_f, hi_f)
        mu = float(np.mean(vc, dtype=np.float64))
        sd = max(float(np.std(vc, dtype=np.float64)), 1e-6)
        out = (np.clip(mc, lo_f, hi_f) - mu) / sd
        out[~bm] = 0.0
        norm_ch.append(out.astype(np.float16))

    img_f16 = np.stack(norm_ch, axis=0).astype(np.float16, copy=False)
    return img_f16, bm.astype(np.uint8), (x0, y0, z0), (x1, y1, z1), avail_vec


def build_default_thresholds(
    calib_csv: str | Path = "runs/guard/clean_calib_val_features.csv",
    plaus_json: str | Path = "runs/guard/plausibility_calib.json",
    out_path: str | Path = "runs/guard/thresholds.json",
) -> dict[str, Any]:
    """Build and persist documented guard thresholds from calib100 ID + 503 GT percentiles."""
    import pandas as pd

    df = pd.read_csv(calib_csv)
    cdf = df[df["subset"] == "calib100"]
    pl_data = json.loads(Path(plaus_json).read_text(encoding="utf-8"))

    # Compute p95 over ALL calib100 (including ET-empty) so tiny/empty ET doesn't artificially lower threshold
    etd_p95 = float(np.percentile(cdf["disagree_1m_et_dice"], 95.0))
    mae_p95 = float(np.percentile(cdf["disagree_mae"], 95.0))
    et_out_pre_thr = float(max(np.percentile(cdf["et_outside_wt_pre"], 99.0), cdf["et_outside_wt_pre"].max())) + 1.0

    thresholds = {
        "source_calibration": {
            "ood_and_disagreement_split": "calib100 (100 unseen train cases disjoint from 200 OOD ref and 69 val)",
            "plausibility_gt_split": "503 train GT cases (572 pack_all minus 69 old val)",
        },
        "ood": {
            "maha_global_mean_p95": round(float(np.percentile(cdf["maha_global_mean"], 95.0)), 4),
            "maha_global_mean_p99": round(float(np.percentile(cdf["maha_global_mean"], 99.0)), 4),
            "knn_global_mean_p95": round(float(np.percentile(cdf["knn_global_mean"], 95.0)), 4),
            "knn_global_mean_p99": round(float(np.percentile(cdf["knn_global_mean"], 99.0)), 4),
            "maha_tumour_mean_p95": round(float(np.percentile(cdf["maha_tumour_mean"], 95.0)), 4),
            "maha_tumour_mean_p99": round(float(np.percentile(cdf["maha_tumour_mean"], 99.0)), 4),
            "knn_tumour_mean_p95": round(float(np.percentile(cdf["knn_tumour_mean"], 95.0)), 4),
            "knn_tumour_mean_p99": round(float(np.percentile(cdf["knn_tumour_mean"], 99.0)), 4),
        },
        "disagreement": {
            "wt_dice_min": 0.85,
            "et_disagree_p95": round(etd_p95, 4),
            "prob_mae_p95": round(mae_p95, 4),
            "prob_mae_p99": round(float(np.percentile(cdf["disagree_mae"], 99.0)), 4),
        },
        "plausibility": {
            "gt_ranges_p01_p99": pl_data["ranges"],
            "calib100_wt_border_p99": round(float(np.percentile(cdf["wt_border_frac"], 99.0)), 4),
            "calib100_wt_n_cc_p99": round(float(np.percentile(cdf["wt_n_cc"], 99.0)), 2),
            "wt_border_review_thr": 0.035,
            "et_outside_wt_pre_thr": round(et_out_pre_thr, 1),
            "review_flags": [
                "empty_wt",
                "tiny_et",
                "brainstem_post_fossa",
                "wt_fragmented_cc",
                "wt_vol_out_range",
                "et_vol_out_range",
                "et_n_cc_high",
                "wt_border_severe",
                "et_outside_wt_pre",
            ],
            "informational_flags_not_standalone_review": [
                "multifocal_et (>=4 ET CCs occurs in 29.2% of 503 GT)",
                "wt_n_cc_high (raw > 18 without fragmentation due to 1-vox dust)",
                "et_no_ncr (3.4% of GT)",
                "tc_vol_out_range / et_tc_ratio_low / tc_wt_ratio_out_range / et_wt_ratio_high (1% natural tails)",
            ],
        },
        "verdict_rules": {
            "reject": [
                "geometry_header == FAIL or atlas_orientation == FAIL or brain_mask_empty/sanity == FAIL",
                "any modality_mixup_* == FAIL (swapped sequences)",
                ">= 2 modalities missing (dead_flat_* == FAIL or avail == 0)",
                "extreme artefact FAIL (skull_residue, motion_ghost*, blur_*, noise_*, alignment_*, low_resolution*, intensity_scale_*) or >=2 bias_* FAILs",
                "OOD: BOTH Mahalanobis global > p99 AND kNN global > p99 (or both tumour > p99 when global p99 unavailable)",
            ],
            "review": [
                "any single triage FAIL (including 1 missing modality such as T1c/FLAIR/T1n/T2w)",
                "T1c missing -> ET unreliable",
                "OOD: Mahalanobis global > p95 OR kNN global > p95 (or Mahalanobis tumour > p99)",
                "ensemble disagreement: WT Dice < 0.85 OR (ET disagree > p95 AND prob MAE > p95)",
                "any structural plausibility review flag",
            ],
        },
    }
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    return thresholds


def _select_ood_thresholds(
    thresholds: dict[str, Any],
    active_tags: Sequence[str] | None,
) -> dict[str, Any]:
    """Pick calib100 OOD thresholds calibrated for the active checkpoint set when available."""
    by_route = thresholds.get("ood_by_route")
    if not isinstance(by_route, dict) or not active_tags:
        return thresholds["ood"]
    tags = set(active_tags)
    if tags == {"big_last", "gc_best"} and "old2" in by_route:
        return by_route["old2"]
    if tags == {"big_last", "gc_best", "robust1_ema"} and "ens3" in by_route:
        return by_route["ens3"]
    if tags == {"big_last", "gc_best", "robust1_ema", "robust2_ema"} and "ens4" in by_route:
        return by_route["ens4"]
    if tags == {"robust1_ema", "robust2_ema"} and "r12" in by_route:
        return by_route["r12"]
    if len(tags) == 1:
        only = next(iter(tags))
        if only in by_route:
            return by_route[only]
    return thresholds["ood"]


def evaluate_guard_rules(
    triage_checks: dict[str, dict[str, Any]] | None,
    ood_metrics: dict[str, float] | None,
    disagreement_metrics: dict[str, float] | None,
    plaus_feats: dict[str, Any],
    thresholds: dict[str, Any],
    avail_vec: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Pure decision engine combining triage checks, OOD distances, disagreement, and mask plausibility."""
    signals: dict[str, dict[str, Any]] = {}
    triage_checks = triage_checks or {}

    for cname, cobj in triage_checks.items():
        signals[cname] = {
            "value": cobj.get("value"),
            "status": cobj.get("status", "OK"),
            "threshold": cobj.get("threshold", ""),
            "message_plain_english": cobj.get("message_plain_english", ""),
            "medical_meaning": cobj.get("medical_meaning", ""),
        }

    # Missing modalities count (from triage dead_flat or avail_vec)
    missing_mods: list[str] = []
    for idx, m in enumerate(MODALITIES):
        dead_st = triage_checks.get(f"dead_flat_{m}", {}).get("status", "OK")
        avail_zero = avail_vec is not None and float(avail_vec[idx]) == 0.0
        if dead_st == "FAIL" or avail_zero:
            missing_mods.append(m)

    # Triage FAIL classification
    fail_names = [k for k, v in triage_checks.items() if v.get("status") == "FAIL"]
    has_geom_ori_fail = any(
        k in ("geometry_header", "atlas_orientation", "brain_mask_empty", "brain_mask_sanity")
        for k in fail_names
    )
    has_swap_fail = any(k.startswith("modality_mixup") for k in fail_names)
    has_extreme_artefact_fail = any(
        k.startswith(_EXTREME_ARTEFACT_PREFIXES) for k in fail_names
    )
    bias_fail_count = sum(1 for k in fail_names if k.startswith("bias_"))
    has_t1c_issue = ("t1c" in missing_mods) or any(
        k.endswith("_t1c") or "t1n_t1c" in k or "t1c_" in k
        for k in fail_names
    )
    has_t2f_issue = ("t2f" in missing_mods) or any(
        k.endswith("_t2f") or "t2w_t2f" in k or "t1c_t2f" in k
        for k in fail_names
    )

    # Feature-space OOD signals
    # On missing-sequence routes, all-4-present OOD embeddings shift by design (~91-99% AUROC just from missingness),
    # so report OOD as informational only and do not let it drive REVIEW/REJECT on that route.
    ood_thr = _select_ood_thresholds(thresholds, ood_metrics.get("active_tags") if ood_metrics else None)
    ood_informational_only = bool(len(missing_mods) >= 1)
    ood_reject = False
    ood_review = False
    if ood_metrics and "maha_global_mean" in ood_metrics and np.isfinite(ood_metrics["maha_global_mean"]):
        mg = float(ood_metrics["maha_global_mean"])
        kg = float(ood_metrics["knn_global_mean"])
        mt = float(ood_metrics.get("maha_tumour_mean", float("nan")))
        kt = float(ood_metrics.get("knn_tumour_mean", float("nan")))

        if ood_informational_only:
            signals["ood_maha_global"] = {
                "value": round(mg, 4),
                "status": "OK",
                "informational_only": True,
                "threshold": f"informational (clean ref p95={ood_thr['maha_global_mean_p95']}, p99={ood_thr['maha_global_mean_p99']})",
                "message_plain_english": f"Global encoder Mahalanobis distance={mg:.2f} (informational only on missing-sequence route; embeddings shift by design when a sequence is absent).",
                "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
            }
            signals["ood_knn_global"] = {
                "value": round(kg, 4),
                "status": "OK",
                "informational_only": True,
                "threshold": f"informational (clean ref p95={ood_thr['knn_global_mean_p95']}, p99={ood_thr['knn_global_mean_p99']})",
                "message_plain_english": f"Global encoder kNN distance={kg:.4f} (informational only on missing-sequence route).",
                "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
            }
            signals["ood_maha_tumour"] = {
                "value": round(mt, 4) if np.isfinite(mt) else None,
                "status": "OK",
                "informational_only": True,
                "threshold": f"informational (clean ref p95={ood_thr['maha_tumour_mean_p95']}, p99={ood_thr['maha_tumour_mean_p99']})",
                "message_plain_english": f"Tumour-centered encoder Mahalanobis={mt:.2f} (informational only on missing-sequence route)." if np.isfinite(mt) else "Unavailable",
                "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
            }
        else:
            ood_reject = bool(
                (mg > ood_thr["maha_global_mean_p99"] and kg > ood_thr["knn_global_mean_p99"])
                or (np.isfinite(mt) and np.isfinite(kt) and mt > ood_thr["maha_tumour_mean_p99"] and kt > ood_thr["knn_tumour_mean_p99"])
            )
            ood_review = bool(
                (mg > ood_thr["maha_global_mean_p95"] and kg > ood_thr["knn_global_mean_p95"])
                or (mg > ood_thr["maha_global_mean_p99"])
                or (kg > ood_thr["knn_global_mean_p99"])
                or (np.isfinite(mt) and mt > ood_thr["maha_tumour_mean_p99"])
            )
            mg_st = "FAIL" if mg > ood_thr["maha_global_mean_p99"] else ("WARN" if mg > ood_thr["maha_global_mean_p95"] else "OK")
            kg_st = "FAIL" if kg > ood_thr["knn_global_mean_p99"] else ("WARN" if kg > ood_thr["knn_global_mean_p95"] else "OK")
            mt_st = "FAIL" if (np.isfinite(mt) and mt > ood_thr["maha_tumour_mean_p99"]) else ("WARN" if (np.isfinite(mt) and mt > ood_thr["maha_tumour_mean_p95"]) else "OK")
            signals["ood_maha_global"] = {
                "value": round(mg, 4),
                "status": mg_st,
                "threshold": f"p95={ood_thr['maha_global_mean_p95']}, p99={ood_thr['maha_global_mean_p99']}",
                "message_plain_english": f"Global encoder Mahalanobis distance={mg:.2f}" + (" (OOD)" if mg_st != "OK" else " (in-distribution)."),
                "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
            }
            signals["ood_knn_global"] = {
                "value": round(kg, 4),
                "status": kg_st,
                "threshold": f"p95={ood_thr['knn_global_mean_p95']}, p99={ood_thr['knn_global_mean_p99']}",
                "message_plain_english": f"Global encoder kNN distance={kg:.4f}" + (" (OOD)" if kg_st != "OK" else " (in-distribution)."),
                "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
            }
            signals["ood_maha_tumour"] = {
                "value": round(mt, 4) if np.isfinite(mt) else None,
                "status": mt_st,
                "threshold": f"p95={ood_thr['maha_tumour_mean_p95']}, p99={ood_thr['maha_tumour_mean_p99']}",
                "message_plain_english": f"Tumour-centered encoder Mahalanobis={mt:.2f}" if np.isfinite(mt) else "Unavailable",
                "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
            }
    else:
        signals["ood_feature_detector"] = {
            "value": None,
            "status": "OK",
            "threshold": "OOD reference required",
            "message_plain_english": "Feature-space OOD unavailable (no matching OOD reference for checkpoint).",
            "medical_meaning": _GUARD_MEDICAL_MEANINGS["ood"],
        }

    # Ensemble disagreement signals
    dis_thr = thresholds["disagreement"]
    dis_review = False
    if disagreement_metrics and disagreement_metrics.get("wt_dice") is not None:
        wt_d = float(disagreement_metrics["wt_dice"])
        et_d = float(disagreement_metrics["et_dice"])
        et_dis = 1.0 - et_d
        mae = float(disagreement_metrics["prob_mae"])

        wt_low = wt_d < float(dis_thr["wt_dice_min"])
        et_high = (et_dis > float(dis_thr["et_disagree_p95"])) and (mae > float(dis_thr["prob_mae_p95"]))
        dis_review = bool(wt_low or et_high)

        signals["ensemble_wt_dice"] = {
            "value": round(wt_d, 4),
            "status": "WARN" if wt_low else "OK",
            "threshold": f">= {dis_thr['wt_dice_min']}",
            "message_plain_english": f"Inter-model WT Dice={wt_d:.3f}" + (" (< 0.85 threshold)." if wt_low else " (consistent)."),
            "medical_meaning": _GUARD_MEDICAL_MEANINGS["disagreement"],
        }
        signals["ensemble_et_disagreement"] = {
            "value": round(et_dis, 4),
            "status": "WARN" if et_high else "OK",
            "threshold": f"1-ET_Dice <= {dis_thr['et_disagree_p95']} & MAE <= {dis_thr['prob_mae_p95']}",
            "message_plain_english": f"Inter-model 1-ET_Dice={et_dis:.3f}, brain prob MAE={mae:.4f}" + (" (high disagreement)." if et_high else " (consistent)."),
            "medical_meaning": _GUARD_MEDICAL_MEANINGS["disagreement"],
        }
    else:
        signals["ensemble_disagreement"] = {
            "value": None,
            "status": "OK",
            "threshold": ">= 2 checkpoints",
            "message_plain_english": "Ensemble disagreement unavailable (single checkpoint mode).",
            "medical_meaning": _GUARD_MEDICAL_MEANINGS["disagreement"],
        }

    # Mask plausibility rules
    pl_cfg = thresholds["plausibility"]
    gt_ranges = pl_cfg["gt_ranges_p01_p99"]
    raw_plaus = evaluate_plausibility_flags(plaus_feats, gt_ranges)
    wt_border_severe = bool(plaus_feats["wt_border_frac"] > float(pl_cfg["wt_border_review_thr"]))
    et_pre_viol = bool(plaus_feats.get("et_outside_wt_pre", 0) > float(pl_cfg.get("et_outside_wt_pre_thr", 220.0)))

    review_plaus_flags: list[str] = []
    if plaus_feats["flag_empty_wt"]:
        review_plaus_flags.append("empty_wt")
    if plaus_feats["flag_tiny_et"]:
        review_plaus_flags.append("tiny_et")
    if plaus_feats["flag_brainstem_post_fossa"]:
        review_plaus_flags.append("brainstem_post_fossa")
    if raw_plaus["flags"]["wt_fragmented_cc"]:
        review_plaus_flags.append("wt_fragmented_cc")
    if raw_plaus["flags"]["wt_vol_out_range"]:
        review_plaus_flags.append("wt_vol_out_range")
    if raw_plaus["flags"]["et_vol_out_range"]:
        review_plaus_flags.append("et_vol_out_range")
    if raw_plaus["flags"]["et_n_cc_high"]:
        review_plaus_flags.append("et_n_cc_high")
    if wt_border_severe:
        review_plaus_flags.append("wt_border_severe")
    if et_pre_viol:
        review_plaus_flags.append("et_outside_wt_pre")

    plaus_st = "FAIL" if plaus_feats["flag_empty_wt"] else ("WARN" if review_plaus_flags else "OK")
    signals["mask_plausibility"] = {
        "value": {
            "wt_vol_ml": plaus_feats["wt_vol_ml"],
            "tc_vol_ml": plaus_feats["tc_vol_ml"],
            "et_vol_ml": plaus_feats["et_vol_ml"],
            "wt_n_cc": plaus_feats["wt_n_cc"],
            "et_n_cc": plaus_feats["et_n_cc"],
            "wt_border_frac": plaus_feats["wt_border_frac"],
        },
        "status": plaus_st,
        "threshold": "503 GT p01..p99 + anatomical rules",
        "message_plain_english": (
            f"Plausibility flags: {', '.join(review_plaus_flags)}"
            if review_plaus_flags
            else f"Predicted mask morphology plausible (WT={plaus_feats['wt_vol_ml']:.1f} mL, ET={plaus_feats['et_vol_ml']:.1f} mL)."
        ),
        "medical_meaning": _GUARD_MEDICAL_MEANINGS["plausibility"],
    }

    # Final Verdict Decision
    is_reject = bool(
        has_geom_ori_fail
        or has_swap_fail
        or len(missing_mods) >= 2
        or has_extreme_artefact_fail
        or bias_fail_count >= 2
        or ood_reject
    )
    is_review = bool(
        (not is_reject)
        and (
            len(fail_names) >= 1
            or len(missing_mods) >= 1
            or ood_review
            or dis_review
            or len(review_plaus_flags) > 0
        )
    )
    verdict = "REJECT" if is_reject else ("REVIEW" if is_review else "OK")

    # Per-region reliability
    if is_reject:
        rel_wt, rel_tc, rel_et = "unreliable", "unreliable", "unreliable"
    else:
        rel_wt = "unreliable" if has_t2f_issue or plaus_feats["flag_empty_wt"] else (
            "uncertain" if (ood_review or dis_review or "wt_vol_out_range" in review_plaus_flags or "wt_fragmented_cc" in review_plaus_flags or "wt_border_severe" in review_plaus_flags or len(fail_names) > 0) else "reliable"
        )
        rel_tc = "unreliable" if (has_t1c_issue and has_t2f_issue) else (
            "uncertain" if (has_t1c_issue or has_t2f_issue or "t1n" in missing_mods or ood_review or dis_review or len(fail_names) > 0) else "reliable"
        )
        rel_et = "unreliable" if has_t1c_issue else (
            "uncertain" if (has_t2f_issue or "t1n" in missing_mods or ood_review or dis_review or "tiny_et" in review_plaus_flags or "et_vol_out_range" in review_plaus_flags or len(fail_names) > 0) else "reliable"
        )

    # Recommended Action
    actions: list[str] = []
    if has_geom_ori_fail:
        actions.append("Request orientation/laterality & header geometry verification")
    if has_swap_fail:
        actions.append("Verify DICOM series labels (suspected sequence swap)")
    if len(missing_mods) >= 2:
        actions.append(f"Missing {len(missing_mods)} modalities ({','.join(missing_mods)}): reject or use dropout model")
    elif len(missing_mods) == 1:
        actions.append(f"Missing {missing_mods[0]}: use modality-dropout model; {'ET unreliable' if 't1c' in missing_mods else 'WT unreliable' if 't2f' in missing_mods else 'review core/edema'}")
    if any(k == "skull_residue" for k in fail_names) or "wt_border_severe" in review_plaus_flags:
        actions.append("Re-stripping advised (extracranial / border residue)")
    if any(k.startswith(("motion_ghost", "blur_", "low_resolution")) for k in fail_names):
        actions.append("Inspect for motion/blur/thick-slice loss; re-acquisition advised if available")
    if any(k.startswith("alignment_") for k in fail_names):
        actions.append("Re-register modalities to T1n space")
    if ood_reject or ood_review:
        actions.append("Review visually for unseen pathology or scanner domain shift")
    if dis_review and not actions:
        actions.append("High inter-model disagreement: inspect uncertainty map manually")
    if not actions and review_plaus_flags:
        actions.append(f"Manual contour check recommended ({', '.join(review_plaus_flags)})")
    if not actions:
        actions.append("Proceed with standard ensemble segmentation")

    reasons = [
        f"[{sig['status']}] {name}: {sig['message_plain_english']}"
        for name, sig in signals.items()
        if sig["status"] != "OK"
    ]

    return {
        "verdict": verdict,
        "reasons": reasons,
        "signals": signals,
        "region_reliability": {"WT": rel_wt, "TC": rel_tc, "ET": rel_et},
        "recommended_action": "; ".join(actions),
        "missing_modalities": missing_mods,
        "ood_reject": ood_reject,
        "ood_review": ood_review,
        "ood_informational_only": ood_informational_only,
        "disagree_review": dis_review,
        "plausibility_raw_flags": raw_plaus["fired_flags"],
        "plausibility_review_flags": review_plaus_flags,
    }


def guard_case(
    arr_raw_or_cached: np.ndarray | dict[str, Any],
    header_info: dict[str, Any] | None,
    ckpt_list: Sequence[str | Path],
    ref_paths: dict[str, Any] | Sequence[str | Path] | None = None,
    tta: str = "none",
    postproc_params: PostprocParams | None = None,
    avail: Sequence[float | bool] | None = None,
    triage_res: dict[str, Any] | None = None,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Run full QA guard pipeline on a raw [4,240,240,155] array or cached case dict."""
    t_start = time.perf_counter()
    if not ckpt_list:
        raise ValueError("ckpt_list must contain at least one checkpoint path")
    refs = resolve_ref_paths(ref_paths)
    thresholds = json.loads(Path(refs["thresholds"]).read_text(encoding="utf-8"))
    pp = postproc_params if postproc_params is not None else DEFAULT_POSTPROC
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")

    # 1. Input handling & triage2
    t0 = time.perf_counter()
    if isinstance(arr_raw_or_cached, dict):
        img_f16 = arr_raw_or_cached["image"]
        bm_u8 = arr_raw_or_cached["brain"]
        meta = dict(arr_raw_or_cached.get("meta", {}))
        avail_vec = [1.0 if bool(np.any(img_f16[c] != 0.0)) else 0.0 for c in range(4)]
        c0 = tuple(int(v) for v in meta.get("crop_start", (0, 0, 0)))
        c1 = tuple(int(v) for v in meta.get("crop_end", img_f16.shape[1:]))
        orig_shape = tuple(int(v) for v in meta.get("original_shape", EXPECTED_SHAPE[1:]))
        triage_sec = 0.0
        prep_sec = round(time.perf_counter() - t0, 4)
    else:
        raw_arr = np.asarray(arr_raw_or_cached, dtype=np.float32)
        if triage_res is None:
            ref2, prior, tmpl = load_ref_stats2(refs["triage_ref2"])
            triage_res = triage_case2(
                raw_arr,
                header_info=header_info,
                ref_stats2=ref2,
                atlas_prior_4mm=prior,
                atlas_tmpl_4mm=tmpl,
            )
        triage_sec = round(time.perf_counter() - t0, 4)

        tp0 = time.perf_counter()
        if raw_arr.ndim != 4 or raw_arr.shape[0] != 4 or not np.all(np.isfinite(raw_arr)) or not np.any(raw_arr != 0.0):
            # Degenerate volume: abort safely with REJECT
            guard_out = evaluate_guard_rules(
                triage_checks=triage_res["checks"] if triage_res else None,
                ood_metrics=None,
                disagreement_metrics=None,
                plaus_feats={"flag_empty_wt": True, "flag_tiny_et": False, "flag_brainstem_post_fossa": False, "wt_vol_ml": 0.0, "tc_vol_ml": 0.0, "et_vol_ml": 0.0, "wt_n_cc": 0, "et_n_cc": 0, "wt_border_frac": 0.0, "wt_voxels": 0, "tc_voxels": 0, "et_voxels": 0, "wt_largest_cc_frac": 1.0, "et_outside_wt_pre": 0, "et_tc_ratio": 0.0, "tc_wt_ratio": 0.0, "et_wt_ratio": 0.0, "flag_et_no_ncr": False, "flag_multifocal_et": False},
                thresholds=thresholds,
                avail_vec=[0.0, 0.0, 0.0, 0.0],
            )
            return {
                **guard_out,
                "triage": triage_res,
                "ood": {},
                "disagreement": {"wt_dice": None, "et_dice": None, "prob_mae": None},
                "plausibility": {},
                "prediction": None,
                "timing": {"triage_sec": triage_sec, "preprocess_sec": 0.0, "infer_sec": 0.0, "total_sec": round(time.perf_counter() - t_start, 4)},
            }
        img_f16, bm_u8, c0, c1, avail_vec = preprocess_raw_for_guard(raw_arr)
        orig_shape = tuple(int(v) for v in raw_arr.shape[1:])
        meta = {"crop_start": list(c0), "crop_end": list(c1), "cropped_shape": list(img_f16.shape[1:]), "original_shape": list(orig_shape)}
        prep_sec = round(time.perf_counter() - tp0, 4)

    eff_avail = list(avail) if avail is not None else avail_vec

    # 2. Sequential GPU inference with encoder hooks (low VRAM footprint)
    ti0 = time.perf_counter()
    probs_list: list[np.ndarray] = []
    ood_per_model: dict[str, dict[str, float]] = {}
    used_sliding_any = False

    for cp in ckpt_list:
        tag = _match_ckpt_tag(cp)
        model = load_model(cp, device=dev)
        try:
            fs = bool(dev.type == "cuda" and int(np.prod(img_f16.shape[1:])) > 5_500_000)
            pk, emb_info = predict_auto_with_embeddings(
                model, img_f16, tta=tta, amp=(dev.type == "cuda"), device=dev, force_sliding=fs, avail=eff_avail
            )
            used_sliding_any = used_sliding_any or bool(emb_info["used_sliding"])
            probs_list.append(pk.astype(np.float32))
        finally:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        ref_p = refs["ood_refs"].get(tag)
        if ref_p is not None and Path(ref_p).is_file():
            ood_ref = load_ood_reference(ref_p)
            ood_per_model[tag] = score_ood_embeddings(emb_info["emb_global"], emb_info["emb_tumour"], ood_ref)

    infer_sec = round(time.perf_counter() - ti0, 4)

    # Aggregate OOD across models with references
    ood_summary: dict[str, Any] = {"per_model": ood_per_model, "active_tags": list(ood_per_model.keys())}
    if ood_per_model:
        for k in ("maha_global", "knn_global", "maha_tumour", "knn_tumour"):
            vals = [v[k] for v in ood_per_model.values()]
            ood_summary[f"{k}_mean"] = float(np.mean(vals))

    # Ensemble probs, uncertainty & disagreement
    avg_probs = np.clip(np.mean(np.stack(probs_list, axis=0), axis=0), 0.0, 1.0)
    bm_bool = bm_u8 > 0
    if len(probs_list) >= 2:
        p0, p1 = probs_list[0], probs_list[1]
        dis_mae = float(np.mean(np.abs(p0[:, bm_bool] - p1[:, bm_bool]))) if np.any(bm_bool) else 0.0
        wt0, wt1 = p0[0] > 0.5, p1[0] > 0.5
        et0 = (p0[2] > 0.5) & (p0[1] > 0.5) & wt0
        et1 = (p1[2] > 0.5) & (p1[1] > 0.5) & wt1
        dis_wt = dice_binary(wt0, wt1)
        dis_et = dice_binary(et0, et1)
        # Pairwise max-or-mean voxelwise disagreement across all model pairs
        unc_map = np.mean(np.std(np.stack(probs_list, axis=0), axis=0) * 2.0, axis=0).astype(np.float32) if len(probs_list) > 2 else np.mean(np.abs(p0 - p1), axis=0).astype(np.float32)
        dis_metrics = {
            "wt_dice": dis_wt,
            "et_dice": dis_et,
            "et_disagree": 1.0 - dis_et,
            "prob_mae": dis_mae,
        }
    else:
        p_clip = np.clip(avg_probs, 1e-6, 1.0 - 1e-6)
        unc_map = np.mean(-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip)), axis=0).astype(np.float32)
        dis_metrics = {"wt_dice": None, "et_dice": None, "et_disagree": None, "prob_mae": None}

    labels_crop = postprocess_probs(avg_probs, pp)
    pixdim = meta.get("t1n_header", {}).get("pixdim")
    vox_mm3 = float(pixdim[1] * pixdim[2] * pixdim[3]) if isinstance(pixdim, list) and len(pixdim) >= 4 else 1.0
    plaus_feats = extract_mask_plausibility_features(
        labels_crop, bm_u8, pre_postproc_probs=avg_probs, voxel_vol_mm3=vox_mm3
    )

    guard_out = evaluate_guard_rules(
        triage_checks=triage_res["checks"] if triage_res else None,
        ood_metrics=ood_summary,
        disagreement_metrics=dis_metrics,
        plaus_feats=plaus_feats,
        thresholds=thresholds,
        avail_vec=eff_avail,
    )

    return {
        **guard_out,
        "triage": triage_res,
        "ood": ood_summary,
        "disagreement": dis_metrics,
        "plausibility": plaus_feats,
        "prediction": {
            "labels_crop": labels_crop,
            "probs_crop": avg_probs.astype(np.float16),
            "uncertainty_crop": unc_map,
            "crop_start": c0,
            "crop_end": c1,
            "original_shape": orig_shape,
            "avail_detected": eff_avail,
            "used_sliding": used_sliding_any,
        },
        "timing": {
            "triage_sec": triage_sec,
            "preprocess_sec": prep_sec,
            "infer_sec": infer_sec,
            "total_sec": round(time.perf_counter() - t_start, 4),
        },
    }
