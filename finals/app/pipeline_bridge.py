#!/usr/bin/env python3
"""Offline inference, simulation, precomputation, and comparison bridge for the IITM Finals demo app."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gc
import json
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import nibabel as nib
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt, corrupt2  # noqa: E402
from src.cache_io import load_case  # noqa: E402
from src.guard import (  # noqa: E402
    DEFAULT_POSTPROC,
    _match_ckpt_tag,
    evaluate_guard_rules,
    guard_case,
    preprocess_raw_for_guard,
    resolve_ref_paths,
)
from src.infer import load_model  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.mask_plausibility import extract_mask_plausibility_features  # noqa: E402
from src.metrics import dice_binary  # noqa: E402
from src.ood_features import (  # noqa: E402
    load_ood_reference,
    predict_auto_with_embeddings,
    score_ood_embeddings,
)
from src.postprocess import postprocess_probs  # noqa: E402
from src.repair import (  # noqa: E402
    audit_header,
    load_raw_case_any,
    load_repair_bundle,
    repair_case,
)
from src.run_case import _load_case_dir  # noqa: E402
from src.run_case2 import (  # noqa: E402
    OLD_ENS2_CKPTS,
    _sanitize_triage_for_missing,
    choose_routed_checkpoints,
    route_name_from_ckpts,
)
from src.triage import MODALITIES  # noqa: E402
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

SEED = 42
DATA_ROOT = _PROJECT_ROOT / "participants" / "participants"
PACK_ROOT = _PROJECT_ROOT / "pack"
PRECOMPUTE_DIR = _PROJECT_ROOT / "app" / "precompute_cache"
BUNDLE_PATH = _PROJECT_ROOT / "runs" / "repair" / "repair_bundle.pkl"
REF2_PATH = _PROJECT_ROOT / "runs" / "impact" / "ref_stats2.json"
THRESHOLDS_PATH = _PROJECT_ROOT / "runs" / "guard" / "thresholds.json"

HEADLINE_CORRUPTIONS: list[dict[str, Any]] = [
    {"id": "clean", "label": "Clean (no corruption)", "fn": "none", "kwargs": {}},
    {"id": "drop_t1c", "label": "Drop T1c (missing contrast)", "fn": "drop_modality", "kwargs": {"idx": 1}},
    {"id": "drop_t2f", "label": "Drop T2-FLAIR (missing edema contrast)", "fn": "drop_modality", "kwargs": {"idx": 3}},
    {"id": "motion_ghost2_mod", "label": "Motion Ghosting (corrupt2 moderate)", "fn": "motion_ghost2", "kwargs": {"idx": 1, "strength": 0.25, "variant": "kspace_ghost"}},
    {"id": "swap_t1n_t2w", "label": "Swap Modalities (T1n <-> T2w)", "fn": "swap_modalities", "kwargs": {"i": 0, "j": 2}},
    {"id": "flip_ap", "label": "Flip Axis (A<->P without header update)", "fn": "wrong_orientation", "kwargs": {"mode": "flip_ap"}},
    {"id": "misalign_mod", "label": "Misalign T1c (moderate rigid drift)", "fn": "misalign", "kwargs": {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}},
]


def friendly_ckpt_name(ckpt_path: str | Path) -> str:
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


def get_val69_ids(pack_root: Path = PACK_ROOT) -> list[str]:
    sp = json.loads((pack_root / "split_v1.json").read_text(encoding="utf-8"))
    return sorted(str(x) for x in sp["val"])


def load_case_from_folder_or_id(
    case_id: str | None = None,
    custom_dir: str | Path | None = None,
    pack_root: Path = PACK_ROOT,
    data_root: Path = DATA_ROOT,
) -> tuple[str, np.ndarray, dict[str, Any], np.ndarray | None, tuple[int, int, int] | None, tuple[int, int, int] | None]:
    """Load raw [4, D, H, W] MRI + header info + optional GT seg (cropped) & GT bbox."""
    if custom_dir is not None and str(custom_dir).strip():
        cdir = Path(str(custom_dir).strip())
        if not cdir.is_dir():
            raise FileNotFoundError(f"Directory does not exist: {cdir}")
        cid, raw_arr, hdr, _ = _load_case_dir(cdir)
        # Try enriching header with qform/sform/det_sign from first available NIfTI
        for m in MODALITIES:
            np_f = cdir / f"{cid}_{m}.nii.gz"
            if np_f.is_file():
                img = nib.load(str(np_f))
                qc = int(img.header["qform_code"])
                sc = int(img.header["sform_code"])
                qf = np.asarray(img.get_qform(), dtype=np.float64)
                sf = np.asarray(img.get_sform(), dtype=np.float64)
                hdr["qform_codes"] = [qc]
                hdr["sform_codes"] = [sc]
                hdr["qform_vs_sform_max_diff"] = round(float(np.max(np.abs(qf - sf))) if (qc > 0 and sc > 0) else 0.0, 6)
                det = float(np.linalg.det(np.asarray(img.affine, dtype=np.float64)[:3, :3]))
                hdr["det_sign"] = 1 if det > 0 else (-1 if det < 0 else 0)
                break
        return cid, raw_arr, hdr, None, None, None

    if not case_id:
        raise ValueError("Either case_id or custom_dir must be provided.")
    raw_arr, hdr = load_raw_case_any(data_root, case_id)
    gt_crop = None
    c0_gt = None
    c1_gt = None
    try:
        vc = load_case(pack_root, case_id, split="train", load_seg=True)
        gt_crop = vc["seg"]
        c0_gt = tuple(int(v) for v in vc["meta"]["crop_start"])
        c1_gt = tuple(int(v) for v in vc["meta"]["crop_end"])
    except Exception:
        gt_crop = None
    return case_id, raw_arr, hdr, gt_crop, c0_gt, c1_gt


def apply_simulation(
    raw_arr: np.ndarray,
    sim_type: str,
    severity: float = 0.5,
    modality_idx: int = 1,
    swap_pair: tuple[int, int] = (0, 2),
    orient_mode: str = "flip_ap",
    lesion_kind: str = "t1c_ring",
    seed: int = SEED,
    exact_kwargs: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply user-selected corruption in memory with severity in [0.0, 1.0]."""
    s = float(np.clip(severity, 0.0, 1.0))
    if sim_type in ("none", "clean"):
        return raw_arr.copy(), {"sim_type": "clean", "severity": 0.0, "desc": "Clean (uncorrupted)"}
    if exact_kwargs:
        if sim_type == "motion_ghost2":
            return corrupt2.motion_ghost2(raw_arr, seed=seed, **exact_kwargs)
        fn = getattr(corrupt, sim_type)
        return fn(raw_arr, seed=seed, **exact_kwargs)
    if sim_type == "drop_modality":
        return corrupt.drop_modality(raw_arr, idx=modality_idx, seed=seed)
    if sim_type == "flat_modality":
        return corrupt.flat_modality(raw_arr, idx=modality_idx, seed=seed)
    if sim_type == "gaussian_blur":
        sigma = round(0.8 + 2.4 * s, 2)
        return corrupt.gaussian_blur(raw_arr, sigma=sigma, idx=None, seed=seed)
    if sim_type == "motion_ghost2":
        strength = round(0.10 + 0.35 * s, 3)
        variant = "inplane_blur_ring" if s >= 0.85 else "kspace_ghost"
        return corrupt2.motion_ghost2(raw_arr, idx=modality_idx, strength=strength, variant=variant, seed=seed)
    if sim_type == "bias_field":
        strength = round(0.12 + 0.30 * s, 3)
        return corrupt.bias_field(raw_arr, idx=modality_idx, strength=strength, seed=seed)
    if sim_type == "noise":
        snr = round(28.0 - 23.0 * s, 1)
        return corrupt.noise(raw_arr, idx=modality_idx, snr=snr, seed=seed)
    if sim_type == "skull_residue":
        thick = int(round(3 + 5 * s))
        strength = round(0.55 + 0.70 * s, 2)
        return corrupt.skull_residue(raw_arr, idx=None, thickness_mm=thick, strength=strength, seed=seed)
    if sim_type == "misalign":
        sh = (round(1.5 + 5.5 * s, 2), round(-5.0 * s, 2), round(3.0 * s, 2))
        rt = (round(4.0 * s, 2), round(-3.0 * s, 2), round(2.5 + 9.5 * s, 2))
        return corrupt.misalign(raw_arr, idx=modality_idx, shift_mm=sh, rot_deg=rt, seed=seed)
    if sim_type == "swap_modalities":
        return corrupt.swap_modalities(raw_arr, i=swap_pair[0], j=swap_pair[1], seed=seed)
    if sim_type == "wrong_orientation":
        return corrupt.wrong_orientation(raw_arr, mode=orient_mode, seed=seed)
    if sim_type == "low_resolution":
        factor = round(1.8 + 4.2 * s, 2)
        return corrupt.low_resolution(raw_arr, factor=factor, axis=2, idx=None, seed=seed)
    if sim_type == "lesion_insert":
        rad = round(7.0 + 9.0 * s, 1)
        return corrupt.lesion_insert(raw_arr, kind=lesion_kind, radius_mm=rad, seed=seed)
    raise ValueError(f"Unknown simulation type: {sim_type}")


def _compute_histograms(
    raw_arr: np.ndarray,
    img_z_f16: np.ndarray,
    bm_crop: np.ndarray,
) -> dict[str, Any]:
    """Compute compact 24-bin intensity histograms before/after clip+zscore per modality inside brain."""
    b_raw = np.any(raw_arr != 0.0, axis=0)
    bm_bool = bm_crop > 0
    out: dict[str, Any] = {}
    for c, m in enumerate(MODALITIES):
        vr = raw_arr[c, b_raw]
        vr_pos = vr[vr > 0]
        if vr_pos.size < 50:
            vr_pos = vr
        if vr_pos.size > 0 and float(np.std(vr_pos)) > 1e-6:
            lo_r, hi_r = np.percentile(vr_pos, [0.5, 99.5])
            v_clip = np.clip(vr_pos[::4] if vr_pos.size > 20000 else vr_pos, float(lo_r), float(hi_r))
            hr, edges_r = np.histogram(v_clip, bins=24)
            hr_n = (hr / max(float(hr.sum()), 1.0)).round(5).tolist()
            cent_r = (0.5 * (edges_r[:-1] + edges_r[1:])).round(2).tolist()
        else:
            hr_n = [0.0] * 24
            cent_r = np.linspace(0.0, 1.0, 24).round(2).tolist()

        vz = img_z_f16[c, bm_bool].astype(np.float32)
        if vz.size > 0 and float(np.std(vz)) > 1e-6:
            vz_s = vz[::4] if vz.size > 20000 else vz
            hz, edges_z = np.histogram(np.clip(vz_s, -3.0, 4.0), bins=24, range=(-3.0, 4.0))
            hz_n = (hz / max(float(hz.sum()), 1.0)).round(5).tolist()
            cent_z = (0.5 * (edges_z[:-1] + edges_z[1:])).round(3).tolist()
            z_stats = {
                "mean": round(float(vz.mean()), 4),
                "std": round(float(vz.std()), 4),
                "p05": round(float(np.percentile(vz_s, 5.0)), 3),
                "p50": round(float(np.percentile(vz_s, 50.0)), 3),
                "p95": round(float(np.percentile(vz_s, 95.0)), 3),
            }
        else:
            hz_n = [0.0] * 24
            cent_z = np.linspace(-3.0, 4.0, 24).round(3).tolist()
            z_stats = {"mean": 0.0, "std": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0}

        out[m] = {
            "raw_centers": cent_r,
            "raw_probs": hr_n,
            "z_centers": cent_z,
            "z_probs": hz_n,
            "z_stats": z_stats,
        }
    return out


def _score_against_gt(
    labels_crop: np.ndarray,
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    orig_shape: tuple[int, int, int],
    gt_crop: np.ndarray | None,
    c0_gt: tuple[int, int, int] | None,
    c1_gt: tuple[int, int, int] | None,
) -> dict[str, Any] | None:
    if gt_crop is None or c0_gt is None or c1_gt is None:
        return None
    full_p = np.zeros(orig_shape, dtype=np.uint8)
    try:
        full_p[c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]] = labels_crop
    except Exception:
        return None
    if tuple(orig_shape) != (240, 240, 155):
        return None
    p_at_gt = full_p[c0_gt[0]:c1_gt[0], c0_gt[1]:c1_gt[1], c0_gt[2]:c1_gt[2]]
    sc = score_case(p_at_gt, gt_crop)
    return {
        "total_points": round(float(sc["total_points"]), 3),
        "dice_WT": round(float(sc["dice_WT"]), 4),
        "dice_TC": round(float(sc["dice_TC"]), 4),
        "dice_ET": round(float(sc["dice_ET"]), 4),
        "hd95_WT": round(float(sc["hd95_WT"]), 2),
        "hd95_TC": round(float(sc["hd95_TC"]), 2),
        "hd95_ET": round(float(sc["hd95_ET"]), 2),
        "lesion_sens": round(float(sc["lesion_sens"]), 4),
        "fp_cm3": round(float(sc["fp_cm3"]), 4),
        "pts_WT": round(float(sc["pts_WT"]), 3),
        "pts_TC": round(float(sc["pts_TC"]), 3),
        "pts_ET": round(float(sc["pts_ET"]), 3),
        "pts_lesion": round(float(sc["pts_lesion"]), 3),
        "pts_fp": round(float(sc["pts_fp"]), 3),
    }


def _sequential_infer_with_details(
    img_f16: np.ndarray,
    bm_u8: np.ndarray,
    eff_avail: list[float],
    ckpt_list: Sequence[str | Path],
    triage_for_guard: dict[str, Any],
    thresholds: dict[str, Any],
    refs: dict[str, Any],
    tta: str,
    dev: torch.device,
    progress_cb: Callable[[float, str], None] | None = None,
    p_start: float = 0.25,
    p_end: float = 0.78,
) -> dict[str, Any]:
    """Run checkpoints sequentially (<3 GB VRAM), keeping per-model segmentations and guard metrics."""
    probs_by_model: dict[str, np.ndarray] = {}
    labels_by_model: dict[str, np.ndarray] = {}
    ood_per_model: dict[str, dict[str, float]] = {}
    used_sliding_any = False

    n_m = max(len(ckpt_list), 1)
    for mi, cp in enumerate(ckpt_list):
        fname = friendly_ckpt_name(cp)
        ood_tag = _match_ckpt_tag(cp)
        if progress_cb:
            progress_cb(p_start + (p_end - p_start) * (mi / n_m), f"Running model {mi + 1}/{n_m}: {fname} (tta={tta})...")
        model = load_model(cp, device=dev)
        try:
            # Keep peak GPU VRAM strictly < 3 GB on 4 GB laptop GPUs via sliding window on ResUNetGC or large crops
            fs = bool(dev.type == "cuda" and (fname == "gc_best" or int(np.prod(img_f16.shape[1:])) > 3_800_000))
            pk, emb_info = predict_auto_with_embeddings(
                model, img_f16, tta=tta, amp=(dev.type == "cuda"), device=dev, force_sliding=fs, avail=eff_avail
            )
            used_sliding_any = used_sliding_any or bool(emb_info["used_sliding"])
            pf32 = pk.astype(np.float32)
            probs_by_model[fname] = pf32
            labels_by_model[fname] = postprocess_probs(pf32, DEFAULT_POSTPROC)
        finally:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        ref_p = refs["ood_refs"].get(ood_tag)
        if ref_p is not None and Path(ref_p).is_file():
            ood_ref = load_ood_reference(ref_p)
            ood_per_model[fname] = score_ood_embeddings(emb_info["emb_global"], emb_info["emb_tumour"], ood_ref)

    ood_summary: dict[str, Any] = {"per_model": ood_per_model, "active_tags": list(ood_per_model.keys())}
    if ood_per_model:
        for k in ("maha_global", "knn_global", "maha_tumour", "knn_tumour"):
            ood_summary[f"{k}_mean"] = float(np.mean([v[k] for v in ood_per_model.values()]))

    probs_list = list(probs_by_model.values())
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
        unc_map = (
            np.mean(np.std(np.stack(probs_list, axis=0), axis=0) * 2.0, axis=0).astype(np.float16)
            if len(probs_list) > 2
            else np.mean(np.abs(p0 - p1), axis=0).astype(np.float16)
        )
        dis_metrics = {
            "wt_dice": dis_wt,
            "et_dice": dis_et,
            "et_disagree": 1.0 - dis_et,
            "prob_mae": dis_mae,
        }
    else:
        p_clip = np.clip(avg_probs, 1e-6, 1.0 - 1e-6)
        unc_map = np.mean(-(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip)), axis=0).astype(np.float16)
        dis_metrics = {"wt_dice": None, "et_dice": None, "et_disagree": None, "prob_mae": None}

    labels_crop = postprocess_probs(avg_probs, DEFAULT_POSTPROC)
    plaus_feats = extract_mask_plausibility_features(
        labels_crop, bm_u8, pre_postproc_probs=avg_probs, voxel_vol_mm3=1.0
    )
    guard_out = evaluate_guard_rules(
        triage_checks=triage_for_guard.get("checks"),
        ood_metrics=ood_summary,
        disagreement_metrics=dis_metrics,
        plaus_feats=plaus_feats,
        thresholds=thresholds,
        avail_vec=eff_avail,
    )

    return {
        "probs_by_model": probs_by_model,
        "labels_by_model": labels_by_model,
        "ens_labels_crop": labels_crop,
        "uncertainty_crop": unc_map,
        "ood": ood_summary,
        "disagreement": dis_metrics,
        "plausibility": plaus_feats,
        "guard": guard_out,
        "used_sliding": used_sliding_any,
    }


def build_radiologist_checklist(result: dict[str, Any]) -> list[str]:
    """Generate concise clinical 'What a radiologist should check' bullets from active signals."""
    rel = result["region_reliability"]
    missing = result.get("missing_modalities", [])
    rep_actions = result.get("repair", {}).get("actions", [])
    pl_flags = result.get("plausibility_review_flags", [])
    reasons_text = " ".join(result.get("reasons", [])).lower()

    tips: list[str] = []
    if "t1c" in missing or rel.get("ET") == "unreliable":
        tips.append("Verify enhancing tumour margins and necrotic core boundary carefully (post-contrast T1c is missing or degraded; ET prediction is surrogate-only and clinically unreliable).")
    if "t2f" in missing or rel.get("WT") != "reliable":
        tips.append("Verify peritumoral edema extent against T2-weighted sulcal/cortical boundaries (FLAIR is missing or whole-tumour reliability is reduced).")
    if any("orientation" in a.lower() for a in rep_actions):
        tips.append("Confirm left/right laterality and A-P orientation against DICOM patient positioning metadata before surgical planning.")
    if any("swap" in a.lower() for a in rep_actions):
        tips.append("Confirm sequence identities (T1n/T1c/T2w/FLAIR) on PACS; channels were auto-reordered.")
    if any("misalign" in a.lower() for a in rep_actions) or "alignment_" in reasons_text:
        tips.append("Inspect overlay borders across modalities around gyri and ventricles to ensure rigid re-alignment matches anatomy.")
    if "motion" in reasons_text or "blur" in reasons_text or "low_resolution" in reasons_text:
        tips.append("Check small satellite lesions and core rim against motion ringing or through-plane thick-slice partial-volume blur.")
    if "skull_residue" in reasons_text or "wt_border_severe" in pl_flags:
        tips.append("Check peripheral cortical predictions near dura/scalp to exclude false-positive skull-stripping residue.")
    if "ood_" in reasons_text or "disagree" in reasons_text:
        tips.append("Inspect high-uncertainty magma hotspots on Stage 7 to rule out atypical non-glioma pathology or domain shift.")
    if not tips:
        tips.append("All automated QA, orientation, sequence, OOD, and anatomical checks passed; perform routine visual sign-off on core rim and multifocal foci.")
    return tips


def run_full_demo_case(
    case_id: str,
    raw_clean: np.ndarray,
    header_info: dict[str, Any] | None,
    sim_cfg: dict[str, Any] | None = None,
    gt_crop: np.ndarray | None = None,
    c0_gt: tuple[int, int, int] | None = None,
    c1_gt: tuple[int, int, int] | None = None,
    include_old_comparison: bool = True,
    tta: str = "none",
    progress_cb: Callable[[float, str], None] | None = None,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Run complete 10-stage pipeline (+ optional old run_case comparison) in memory."""
    t_wall0 = time.perf_counter()
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sim_cfg = sim_cfg or {"sim_type": "clean", "severity": 0.0}

    try:
        if progress_cb:
            progress_cb(0.03, "Applying simulation & auditing input headers...")
        arr_sim, sim_info = apply_simulation(
            raw_clean,
            sim_type=sim_cfg.get("sim_type", "clean"),
            severity=float(sim_cfg.get("severity", 0.5)),
            modality_idx=int(sim_cfg.get("modality_idx", 1)),
            swap_pair=tuple(sim_cfg.get("swap_pair", (0, 2))),
            orient_mode=str(sim_cfg.get("orient_mode", "flip_ap")),
            lesion_kind=str(sim_cfg.get("lesion_kind", "t1c_ring")),
            seed=SEED,
            exact_kwargs=sim_cfg.get("exact_kwargs"),
        )

        # Stage 1: Input header audit & basic stats
        hdr_audit = audit_header(header_info, shape=arr_sim.shape[1:])
        nan_count = int(np.sum(~np.isfinite(arr_sim)))
        sim_shape = tuple(int(v) for v in arr_sim.shape[1:])

        # Stage 3: Auto-repair
        if progress_cb:
            progress_cb(0.10, "Running auto-repair (orientation, sequence unswap, rigid NMI alignment)...")
        bundle = load_repair_bundle(BUNDLE_PATH)
        arr_rep, hdr_rep, repair_log = repair_case(arr_sim, header_info, bundle, device=dev)

        # Stage 2: Triage2 QC
        if progress_cb:
            progress_cb(0.18, "Running MRI triage quality checks...")
        ref2, prior4, tmpl4 = load_ref_stats2(REF2_PATH)
        triage_res = triage_case2(
            arr_rep,
            header_info=hdr_rep,
            ref_stats2=ref2,
            atlas_prior_4mm=prior4,
            atlas_tmpl_4mm=tmpl4,
        )

        # Stage 5: Router
        routed_ckpts, route_reason, missing_mods = choose_routed_checkpoints(arr_rep, triage_res, router="v2")
        route_name = route_name_from_ckpts(routed_ckpts, router="v2")
        triage_for_guard = _sanitize_triage_for_missing(triage_res, missing_mods)
        refs = resolve_ref_paths({"thresholds": THRESHOLDS_PATH, "triage_ref2": REF2_PATH})
        thresholds = json.loads(Path(refs["thresholds"]).read_text(encoding="utf-8"))

        # Stage 4: Preprocess
        if progress_cb:
            progress_cb(0.22, "Cropping brain bbox and computing clip+z-score normalization...")
        img_f16, bm_u8, c0, c1, eff_avail = preprocess_raw_for_guard(arr_rep)
        histograms = _compute_histograms(arr_rep, img_f16, bm_u8)

        # Stages 6-8: Sequential inference + guard rules
        seq_out = _sequential_infer_with_details(
            img_f16=img_f16,
            bm_u8=bm_u8,
            eff_avail=eff_avail,
            ckpt_list=routed_ckpts,
            triage_for_guard=triage_for_guard,
            thresholds=thresholds,
            refs=refs,
            tta=tta,
            dev=dev,
            progress_cb=progress_cb,
            p_start=0.25,
            p_end=0.75,
        )

        guard_out = seq_out["guard"]
        rel = dict(guard_out["region_reliability"])
        if guard_out["verdict"] != "REJECT":
            if "t1c" in missing_mods:
                rel["ET"] = "unreliable"
                if rel["TC"] == "reliable":
                    rel["TC"] = "uncertain"
            if "t2f" in missing_mods:
                rel["WT"] = "uncertain"

        new_scores = _score_against_gt(
            seq_out["ens_labels_crop"], c0, c1, arr_rep.shape[1:], gt_crop, c0_gt, c1_gt
        )

        # Feature 4: Comparison mode vs old run_case (big+gc without repair/router)
        old_comp: dict[str, Any] | None = None
        if include_old_comparison:
            if progress_cb:
                progress_cb(0.78, "Running comparison baseline (legacy run_case without safeguards)...")
            can_reuse = (not repair_log["any_applied"]) and ("big_last" in seq_out["probs_by_model"]) and ("gc_best" in seq_out["probs_by_model"])
            if can_reuse:
                old_probs = np.clip(0.5 * (seq_out["probs_by_model"]["big_last"] + seq_out["probs_by_model"]["gc_best"]), 0.0, 1.0)
                old_labels_crop = postprocess_probs(old_probs, DEFAULT_POSTPROC)
                old_c0, old_c1 = c0, c1
                # Evaluate legacy verdict directly via raw pre-sanitize triage & big+gc OOD
                old_ood = {}
                for k in ("maha_global", "knn_global", "maha_tumour", "knn_tumour"):
                    vals = [seq_out["ood"]["per_model"][m][k] for m in ("big_last", "gc_best") if m in seq_out["ood"]["per_model"]]
                    if vals:
                        old_ood[f"{k}_mean"] = float(np.mean(vals))
                p0, p1 = seq_out["probs_by_model"]["big_last"], seq_out["probs_by_model"]["gc_best"]
                bm_b = bm_u8 > 0
                wt0, wt1 = p0[0] > 0.5, p1[0] > 0.5
                et0, et1 = (p0[2] > 0.5) & (p0[1] > 0.5) & wt0, (p1[2] > 0.5) & (p1[1] > 0.5) & wt1
                old_dis = {"wt_dice": dice_binary(wt0, wt1), "et_dice": dice_binary(et0, et1), "prob_mae": float(np.mean(np.abs(p0[:, bm_b] - p1[:, bm_b]))) if np.any(bm_b) else 0.0}
                old_plaus = extract_mask_plausibility_features(old_labels_crop, bm_u8, pre_postproc_probs=old_probs, voxel_vol_mm3=1.0)
                old_g = evaluate_guard_rules(triage_res.get("checks"), old_ood, old_dis, old_plaus, thresholds, avail_vec=eff_avail)
                old_verdict = old_g["verdict"]
                old_rel = old_g["region_reliability"]
            else:
                old_raw_res = guard_case(
                    arr_raw_or_cached=arr_sim,
                    header_info=header_info,
                    ckpt_list=list(OLD_ENS2_CKPTS),
                    ref_paths={"thresholds": THRESHOLDS_PATH, "triage_ref2": REF2_PATH},
                    tta=tta,
                    postproc_params=DEFAULT_POSTPROC,
                    device=dev,
                )
                old_pred = old_raw_res["prediction"]
                if old_pred is not None:
                    old_labels_crop = old_pred["labels_crop"]
                    old_c0, old_c1 = tuple(old_pred["crop_start"]), tuple(old_pred["crop_end"])
                else:
                    old_labels_crop = np.zeros((1, 1, 1), dtype=np.uint8)
                    old_c0, old_c1 = (0, 0, 0), (1, 1, 1)
                old_verdict = old_raw_res["verdict"]
                old_rel = old_raw_res["region_reliability"]

            old_scores = _score_against_gt(
                old_labels_crop, old_c0, old_c1, arr_sim.shape[1:], gt_crop, c0_gt, c1_gt
            )
            old_comp = {
                "ckpts": [friendly_ckpt_name(c) for c in OLD_ENS2_CKPTS],
                "verdict": old_verdict,
                "region_reliability": old_rel,
                "labels_crop": old_labels_crop,
                "crop_start": list(old_c0),
                "crop_end": list(old_c1),
                "scores": old_scores,
            }

        if progress_cb:
            progress_cb(0.95, "Finalizing report and checklists...")

        total_wall = round(time.perf_counter() - t_wall0, 2)
        out: dict[str, Any] = {
            "status": "ok",
            "case_id": case_id,
            "sim_cfg": sim_cfg,
            "sim_info": sim_info,
            "arr_sim": arr_sim,
            "arr_rep": arr_rep,
            "input_audit": {
                **hdr_audit,
                "sim_shape": list(sim_shape),
                "nan_count": nan_count,
                "modalities_present": [int(v) for v in eff_avail],
            },
            "triage": triage_res,
            "repair": repair_log,
            "preprocessing": {
                "crop_start": list(c0),
                "crop_end": list(c1),
                "cropped_shape": list(img_f16.shape[1:]),
                "original_shape": list(arr_rep.shape[1:]),
                "histograms": histograms,
            },
            "routing": {
                "router": "v2",
                "name": route_name,
                "ckpts": [str(c) for c in routed_ckpts],
                "model_names": [friendly_ckpt_name(c) for c in routed_ckpts],
                "reason": route_reason,
                "avail_vec": [float(v) for v in eff_avail],
                "missing_modalities": missing_mods,
                "used_sliding": seq_out["used_sliding"],
            },
            "predictions": {
                "ens_labels_crop": seq_out["ens_labels_crop"],
                "per_model_labels_crop": seq_out["labels_by_model"],
                "uncertainty_crop": seq_out["uncertainty_crop"],
                "gt_crop": gt_crop,
                "gt_crop_start": list(c0_gt) if c0_gt is not None else None,
                "gt_crop_end": list(c1_gt) if c1_gt is not None else None,
            },
            "ood": seq_out["ood"],
            "disagreement": seq_out["disagreement"],
            "thresholds": thresholds,
            "plausibility": seq_out["plausibility"],
            "plausibility_raw_flags": guard_out["plausibility_raw_flags"],
            "plausibility_review_flags": guard_out["plausibility_review_flags"],
            "verdict": guard_out["verdict"],
            "reasons": guard_out["reasons"],
            "signals": guard_out["signals"],
            "region_reliability": rel,
            "recommended_action": guard_out["recommended_action"],
            "missing_modalities": missing_mods,
            "scores": new_scores,
            "old_comparison": old_comp,
            "header_info": header_info,
            "timing": {"end_to_end_sec": total_wall, "repair_sec": repair_log["repair_sec"], "triage_sec": triage_res["elapsed_sec"]},
        }
        out["radiologist_checks"] = build_radiologist_checklist(out)
        if progress_cb:
            progress_cb(1.0, f"Done in {total_wall:.1f}s")
        return out
    except Exception as exc:
        return {
            "status": "error",
            "case_id": case_id,
            "error": f"{type(exc).__name__}: {exc}",
            "timing": {"end_to_end_sec": round(time.perf_counter() - t_wall0, 2)},
        }


def save_precomputed_result(res: dict[str, Any], out_dir: Path = PRECOMPUTE_DIR) -> tuple[Path, Path]:
    """Persist lightweight JSON + compressed NPZ cache for instant app demo loading."""
    cid = res["case_id"]
    cond_id = res["sim_cfg"]["sim_type"] if res["sim_cfg"]["sim_type"] != "none" else "clean"
    if "headline_id" in res["sim_cfg"]:
        cond_id = res["sim_cfg"]["headline_id"]

    cdir = out_dir / cid
    cdir.mkdir(parents=True, exist_ok=True)
    json_path = cdir / f"{cond_id}.json"
    npz_path = cdir / f"{cond_id}.npz"

    preds = res["predictions"]
    pp = res["preprocessing"]
    c0, c1 = pp["crop_start"], pp["crop_end"]

    # Store cropped float16 arrays (re-padded lazily to 240x240x155 when loaded!) to keep disk compact
    arrays: dict[str, np.ndarray] = {
        "arr_rep_crop_f16": res["arr_rep"][:, c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]].astype(np.float16),
        "ens_labels_crop": preds["ens_labels_crop"].astype(np.uint8),
        "uncertainty_crop": preds["uncertainty_crop"].astype(np.float16),
    }
    if res["repair"]["any_applied"] and res["arr_sim"].shape[1:] == res["arr_rep"].shape[1:]:
        arrays["arr_sim_crop_f16"] = res["arr_sim"][:, c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]].astype(np.float16)
    elif res["repair"]["any_applied"]:
        arrays["arr_sim_full_f16"] = res["arr_sim"].astype(np.float16)

    for mname, mlbl in preds["per_model_labels_crop"].items():
        arrays[f"model_{mname}"] = mlbl.astype(np.uint8)
    if res["old_comparison"] is not None:
        arrays["old_labels_crop"] = res["old_comparison"]["labels_crop"].astype(np.uint8)

    np.savez_compressed(npz_path, **arrays)

    meta_payload = {
        "case_id": cid,
        "cond_id": cond_id,
        "sim_cfg": res["sim_cfg"],
        "sim_info": res["sim_info"],
        "input_audit": res["input_audit"],
        "triage": res["triage"],
        "repair": {k: v for k, v in res["repair"].items()},
        "preprocessing": pp,
        "routing": res["routing"],
        "ood": res["ood"],
        "disagreement": res["disagreement"],
        "plausibility": res["plausibility"],
        "plausibility_raw_flags": res["plausibility_raw_flags"],
        "plausibility_review_flags": res["plausibility_review_flags"],
        "verdict": res["verdict"],
        "reasons": res["reasons"],
        "signals": res["signals"],
        "region_reliability": res["region_reliability"],
        "recommended_action": res["recommended_action"],
        "missing_modalities": res["missing_modalities"],
        "radiologist_checks": res["radiologist_checks"],
        "scores": res["scores"],
        "old_comparison": (
            {k: v for k, v in res["old_comparison"].items() if k != "labels_crop"}
            if res["old_comparison"] is not None
            else None
        ),
        "timing": res["timing"],
        "model_names_saved": list(preds["per_model_labels_crop"].keys()),
        "has_arr_sim_crop": "arr_sim_crop_f16" in arrays,
        "has_arr_sim_full": "arr_sim_full_f16" in arrays,
    }
    json_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return json_path, npz_path


def load_precomputed_result(
    case_id: str,
    cond_id: str,
    precompute_dir: Path = PRECOMPUTE_DIR,
    pack_root: Path = PACK_ROOT,
    data_root: Path = DATA_ROOT,
) -> dict[str, Any] | None:
    """Load precomputed JSON + NPZ and reconstruct full-space arrays seamlessly."""
    cdir = precompute_dir / case_id
    jp = cdir / f"{cond_id}.json"
    np_p = cdir / f"{cond_id}.npz"
    if not (jp.is_file() and np_p.is_file()):
        return None

    meta = json.loads(jp.read_text(encoding="utf-8"))
    npz = np.load(np_p, allow_pickle=False)
    pp = meta["preprocessing"]
    orig_shape = tuple(int(v) for v in pp["original_shape"])
    c0, c1 = pp["crop_start"], pp["crop_end"]

    arr_rep = np.zeros((4, *orig_shape), dtype=np.float32)
    arr_rep[:, c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]] = npz["arr_rep_crop_f16"].astype(np.float32)

    if meta.get("has_arr_sim_full"):
        arr_sim = npz["arr_sim_full_f16"].astype(np.float32)
    elif meta.get("has_arr_sim_crop"):
        arr_sim = np.zeros((4, *orig_shape), dtype=np.float32)
        arr_sim[:, c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]] = npz["arr_sim_crop_f16"].astype(np.float32)
    else:
        arr_sim = arr_rep

    per_model = {m: npz[f"model_{m}"].astype(np.uint8) for m in meta["model_names_saved"] if f"model_{m}" in npz}

    gt_crop = None
    c0_gt = None
    c1_gt = None
    try:
        vc = load_case(pack_root, case_id, split="train", load_seg=True)
        gt_crop = vc["seg"]
        c0_gt = list(int(v) for v in vc["meta"]["crop_start"])
        c1_gt = list(int(v) for v in vc["meta"]["crop_end"])
    except Exception:
        pass

    _, hdr = load_raw_case_any(data_root, case_id)
    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))

    old_comp = meta.get("old_comparison")
    if old_comp is not None and "old_labels_crop" in npz:
        old_comp = {**old_comp, "labels_crop": npz["old_labels_crop"].astype(np.uint8)}

    return {
        "status": "ok",
        "from_cache": True,
        "case_id": case_id,
        "sim_cfg": meta["sim_cfg"],
        "sim_info": meta["sim_info"],
        "arr_sim": arr_sim,
        "arr_rep": arr_rep,
        "input_audit": meta["input_audit"],
        "triage": meta["triage"],
        "repair": meta["repair"],
        "preprocessing": pp,
        "routing": meta["routing"],
        "predictions": {
            "ens_labels_crop": npz["ens_labels_crop"].astype(np.uint8),
            "per_model_labels_crop": per_model,
            "uncertainty_crop": npz["uncertainty_crop"].astype(np.float16),
            "gt_crop": gt_crop,
            "gt_crop_start": c0_gt,
            "gt_crop_end": c1_gt,
        },
        "ood": meta["ood"],
        "disagreement": meta["disagreement"],
        "thresholds": thresholds,
        "plausibility": meta["plausibility"],
        "plausibility_raw_flags": meta["plausibility_raw_flags"],
        "plausibility_review_flags": meta["plausibility_review_flags"],
        "verdict": meta["verdict"],
        "reasons": meta["reasons"],
        "signals": meta["signals"],
        "region_reliability": meta["region_reliability"],
        "recommended_action": meta["recommended_action"],
        "missing_modalities": meta["missing_modalities"],
        "radiologist_checks": meta["radiologist_checks"],
        "scores": meta["scores"],
        "old_comparison": old_comp,
        "header_info": hdr,
        "timing": meta["timing"],
    }
