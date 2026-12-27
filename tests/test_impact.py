"""Part B impact benchmark: corruptions -> preprocessing -> 2-model ensemble (tta=none) -> official metrics + triage2."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import gc
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from scipy import stats

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt, corrupt2  # noqa: E402
from src.infer import load_model, predict_auto  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.metrics import dice_binary  # noqa: E402
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.preprocess import EXPECTED_SHAPE, FALLBACK_MIN_VOXELS, PREPROCESS_CONFIG  # noqa: E402
from src.triage import load_raw_case  # noqa: E402
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

SEED = 42
POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)

IMPACT_SPECS: list[tuple[str, str, str, str, dict[str, Any]]] = [
    ("clean", "clean", "clean", "none", {}),

    ("drop_t1n", "single", "drop t1n (idx=0)", "drop_modality", {"idx": 0}),
    ("drop_t2w", "single", "drop t2w (idx=2)", "drop_modality", {"idx": 2}),
    ("drop_t2f", "single", "drop t2f (idx=3)", "drop_modality", {"idx": 3}),
    ("drop_t1c", "single", "drop t1c (idx=1)", "drop_modality", {"idx": 1}),

    ("gaussian_blur", "mild", "sigma=1.0mm (all)", "gaussian_blur", {"sigma": 1.0, "idx": None}),
    ("gaussian_blur", "moderate", "sigma=1.8mm (all)", "gaussian_blur", {"sigma": 1.8, "idx": None}),
    ("gaussian_blur", "severe", "sigma=3.0mm (all)", "gaussian_blur", {"sigma": 3.0, "idx": None}),

    ("motion_ghost2", "mild", "kspace_ghost s=0.12 (t1c)", "motion_ghost2", {"idx": 1, "strength": 0.12, "variant": "kspace_ghost"}),
    ("motion_ghost2", "moderate", "kspace_ghost s=0.25 (t1c)", "motion_ghost2", {"idx": 1, "strength": 0.25, "variant": "kspace_ghost"}),
    ("motion_ghost2", "severe", "inplane_blur_ring s=0.40 (t1c)", "motion_ghost2", {"idx": 1, "strength": 0.40, "variant": "inplane_blur_ring"}),

    ("bias_field", "mild", "strength=0.15 (t1c)", "bias_field", {"idx": 1, "strength": 0.15}),
    ("bias_field", "moderate", "strength=0.28 (t1c)", "bias_field", {"idx": 1, "strength": 0.28}),
    ("bias_field", "severe", "strength=0.40 (t1c)", "bias_field", {"idx": 1, "strength": 0.40}),

    ("noise", "mild", "snr=25 (t1c)", "noise", {"idx": 1, "snr": 25.0}),
    ("noise", "moderate", "snr=12 (t1c)", "noise", {"idx": 1, "snr": 12.0}),
    ("noise", "severe", "snr=5 (t1c)", "noise", {"idx": 1, "snr": 5.0}),

    ("intensity_rescale", "mild", "scale=2.5, gamma=1.35 (t1c)", "intensity_rescale", {"idx": 1, "scale": 2.5, "shift": 0.0, "gamma": 1.35}),
    ("intensity_rescale", "moderate", "scale=50, shift=-10, gamma=1.5 (t1c)", "intensity_rescale", {"idx": 1, "scale": 50.0, "shift": -10.0, "gamma": 1.5}),
    ("intensity_rescale", "severe", "scale=0.005, gamma=2.0 (t1c)", "intensity_rescale", {"idx": 1, "scale": 0.005, "shift": 0.0, "gamma": 2.0}),

    ("skull_residue", "mild", "thick=3mm, strength=0.6", "skull_residue", {"idx": None, "thickness_mm": 3, "strength": 0.6}),
    ("skull_residue", "moderate", "thick=5mm, strength=0.9", "skull_residue", {"idx": None, "thickness_mm": 5, "strength": 0.9}),
    ("skull_residue", "severe", "thick=8mm, strength=1.2", "skull_residue", {"idx": None, "thickness_mm": 8, "strength": 1.2}),

    ("misalign", "mild", "shift=(1.5,0,0) rot=(0,0,2.5) (t1c)", "misalign", {"idx": 1, "shift_mm": (1.5, 0.0, 0.0), "rot_deg": (0.0, 0.0, 2.5)}),
    ("misalign", "moderate", "shift=(3.5,-2,1) rot=(0,0,6) (t1c)", "misalign", {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}),
    ("misalign", "severe", "shift=(7,-5,3) rot=(4,-3,12) (t1c)", "misalign", {"idx": 1, "shift_mm": (7.0, -5.0, 3.0), "rot_deg": (4.0, -3.0, 12.0)}),

    ("swap_modalities", "mild", "swap t1n<->t1c (0,1)", "swap_modalities", {"i": 0, "j": 1}),
    ("swap_modalities", "moderate", "swap t1n<->t2w (0,2)", "swap_modalities", {"i": 0, "j": 2}),
    ("swap_modalities", "severe", "swap t1c<->t2f (1,3)", "swap_modalities", {"i": 1, "j": 3}),

    ("wrong_orientation", "mild", "flip_lr (no header update)", "wrong_orientation", {"mode": "flip_lr"}),
    ("wrong_orientation", "moderate", "flip_ap (no header update)", "wrong_orientation", {"mode": "flip_ap"}),
    ("wrong_orientation", "severe", "transpose_hw (no header update)", "wrong_orientation", {"mode": "transpose_hw"}),

    ("low_resolution", "mild", "factor=2.0 along Z", "low_resolution", {"factor": 2.0, "axis": 2, "idx": None}),
    ("low_resolution", "moderate", "factor=3.5 along Z", "low_resolution", {"factor": 3.5, "axis": 2, "idx": None}),
    ("low_resolution", "severe", "factor=6.0 along Z", "low_resolution", {"factor": 6.0, "axis": 2, "idx": None}),

    ("lesion_insert", "mild", "t2f_hyper r=8mm", "lesion_insert", {"kind": "t2f_hyper", "radius_mm": 8.0}),
    ("lesion_insert", "moderate", "t1c_ring r=12mm", "lesion_insert", {"kind": "t1c_ring", "radius_mm": 12.0}),
    ("lesion_insert", "severe", "cavity_all r=16mm", "lesion_insert", {"kind": "cavity_all", "radius_mm": 16.0}),
]


def _select_stratified_val_cases(n_cases: int, seed: int = SEED) -> list[str]:
    """Select n_cases from split_v1['val'] stratified by ET volume (mix of empty/small/med/large)."""
    with open("pack/split_v1.json", "r", encoding="utf-8") as f:
        val_ids = set(json.load(f)["val"])
    ct = pd.read_csv("recon/case_table.csv")
    vdf = ct[ct["case_id"].isin(val_ids)].sort_values(["et_voxels", "case_id"]).reset_index(drop=True)
    # Stratified pick across sorted ET quantiles
    rng = np.random.default_rng(seed)
    strata = np.array_split(np.arange(len(vdf)), min(n_cases, len(vdf)))
    picked_idx = [int(rng.choice(s)) for s in strata]
    return sorted(vdf.iloc[picked_idx]["case_id"].tolist())


def _apply_spec(arr: np.ndarray, fn_name: str, kw: dict[str, Any], seed: int) -> np.ndarray:
    if fn_name == "none":
        return arr.copy()
    if fn_name == "motion_ghost2":
        return corrupt2.motion_ghost2(arr, seed=seed, **kw)[0]
    fn = getattr(corrupt, fn_name)
    return fn(arr, seed=seed, **kw)[0]


def _preprocess_corrupted_raw(raw_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """Apply exact preprocess_case crop + clip/zscore pipeline to a raw [4,240,240,155] volume."""
    margin = int(PREPROCESS_CONFIG["crop_margin"])
    clip_pcts = [float(p) for p in PREPROCESS_CONFIG["clip_percentiles"]]
    brain = np.any(raw_arr != 0.0, axis=0)
    if not np.any(brain):
        raise ValueError("Empty brain mask in corrupted volume")

    ax0 = np.flatnonzero(brain.any(axis=(1, 2)))
    ax1 = np.flatnonzero(brain.any(axis=(0, 2)))
    ax2 = np.flatnonzero(brain.any(axis=(0, 1)))
    x0 = max(0, int(ax0[0]) - margin)
    x1 = min(EXPECTED_SHAPE[0], int(ax0[-1]) + 1 + margin)
    y0 = max(0, int(ax1[0]) - margin)
    y1 = min(EXPECTED_SHAPE[1], int(ax1[-1]) + 1 + margin)
    z0 = max(0, int(ax2[0]) - margin)
    z1 = min(EXPECTED_SHAPE[2], int(ax2[-1]) + 1 + margin)

    bm = brain[x0:x1, y0:y1, z0:z1]
    norm_ch: list[np.ndarray] = []
    for c in range(4):
        mc = raw_arr[c, x0:x1, y0:y1, z0:z1]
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
    return img_f16, bm, (x0, y0, z0), (x1, y1, z1)


_W_REF: Any = None
_W_CACHE: dict[str, Any] = {"cid": None, "arr": None}


def _init_triage_worker(ref2_path: str) -> None:
    global _W_REF
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_REF = load_ref_stats2(ref2_path)


def _triage_worker(task: tuple[str, str, dict[str, Any], str, dict[str, Any], int]) -> dict[str, Any]:
    data_root, cid, hdr, fn_name, kw, seed = task
    if _W_CACHE["cid"] != cid or _W_CACHE["arr"] is None:
        _W_CACHE["arr"] = None
        gc.collect()
        arr, _ = load_raw_case(data_root, cid, split="train")
        _W_CACHE["cid"] = cid
        _W_CACHE["arr"] = arr
    c_arr = _apply_spec(_W_CACHE["arr"], fn_name, kw, seed=seed)
    ref2, prior, tmpl = _W_REF
    res = triage_case2(c_arr, header_info=hdr, ref_stats2=ref2, atlas_prior_4mm=prior, atlas_tmpl_4mm=tmpl)
    del c_arr
    top_chk = res["reasons"][0].split(":", 1)[0].split("] ", 1)[-1] if res["reasons"] else "NONE"
    fired = "|".join(r.split(":", 1)[0].split("] ", 1)[-1] for r in res["reasons"])
    return {
        "verdict": res["verdict"],
        "detected": bool(res["verdict"] != "OK"),
        "n_fail": int(res["n_fail"]),
        "n_warn": int(res["n_warn"]),
        "top_check": top_chk,
        "fired_checks": fired,
        "triage_sec": float(res["elapsed_sec"]),
    }


def _save_viz_montage(
    out_png: Path,
    cid: str,
    cname: str,
    sev: str,
    clean_arr: np.ndarray,
    corr_arr: np.ndarray,
    clean_pred: np.ndarray,
    corr_pred: np.ndarray,
    gt_seg: np.ndarray,
    clean_tot: float,
    corr_tot: float,
    verdict: str,
) -> None:
    if np.any(gt_seg > 0):
        zs = np.flatnonzero((gt_seg > 0).any(axis=(0, 1)))
        z = int(zs[len(zs) // 2])
    else:
        z = gt_seg.shape[2] // 2

    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.5), dpi=120)
    def _show_bg(ax: Any, slc: np.ndarray, title: str, overlay: np.ndarray | None = None) -> None:
        nz = slc[slc != 0]
        vmax = float(np.percentile(nz, 99.5)) if nz.size > 0 else 1.0
        vmin = float(np.percentile(nz, 0.5)) if nz.size > 0 else 0.0
        if vmax <= vmin:
            vmax = vmin + 1.0
        ax.imshow(np.rot90(slc), cmap="gray", vmin=vmin, vmax=vmax)
        if overlay is not None:
            ov = np.rot90(overlay)
            rgba = np.zeros((*ov.shape, 4), dtype=np.float32)
            rgba[ov == 1] = [1.0, 0.2, 0.2, 0.55]   # NCR red
            rgba[ov == 2] = [0.2, 0.9, 0.2, 0.45]   # ED green
            rgba[ov == 3] = [1.0, 0.9, 0.1, 0.65]   # ET yellow
            ax.imshow(rgba)
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")

    _show_bg(axes[0, 0], clean_arr[1, :, :, z], f"Clean T1c ({cid}, z={z})")
    _show_bg(axes[0, 1], corr_arr[1, :, :, z], f"Corrupted T1c ({cname}/{sev})")
    _show_bg(axes[0, 2], clean_arr[1, :, :, z], "Ground Truth (NCR=R, ED=G, ET=Y)", gt_seg[:, :, z])
    _show_bg(axes[1, 0], clean_arr[3, :, :, z], f"Clean Pred (TOT={clean_tot:.2f})", clean_pred[:, :, z])
    _show_bg(axes[1, 1], corr_arr[3, :, :, z], f"Corrupted Pred (TOT={corr_tot:.2f})", corr_pred[:, :, z])
    _show_bg(axes[1, 2], corr_arr[3, :, :, z], f"Corrupted FLAIR (Triage={verdict})")

    fig.suptitle(
        f"{cid} | {cname} ({sev}) | TOTAL: {clean_tot:.2f} -> {corr_tot:.2f} (drop={clean_tot - corr_tot:+.2f}) | Triage={verdict}",
        fontsize=11,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Part B impact benchmark on 2-model ensemble (tta=none).")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--ref2-path", default="runs/impact/ref_stats2.json")
    parser.add_argument("--out-dir", default="runs/impact")
    parser.add_argument("--n-cases", type=int, default=20, help="Number of val cases (20 or 30 max)")
    parser.add_argument("--n-workers", type=int, default=2)
    parser.add_argument("--dry-one", action="store_true", help="Time 1 case across all 38 specs and exit")
    parser.add_argument("--resume", action="store_true", help="Resume from out_dir/impact_partial.csv if present")
    args = parser.parse_args()

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    viz_dir = out_dir / "viz"
    viz_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA GPU required for Part B ensemble inference.")
    torch.backends.cudnn.benchmark = True

    case_ids = _select_stratified_val_cases(args.n_cases, seed=SEED)
    if args.dry_one:
        case_ids = case_ids[:1]
    print(
        f"Part B Impact Benchmark: {len(case_ids)} stratified val cases x {len(IMPACT_SPECS)} specs "
        f"(2-model ensemble: runs/big/last.pt + runs/gc/best.pt, tta=none, et_total_min=50, device={torch.cuda.get_device_name(device)})",
        flush=True,
    )
    print(f"Selected val IDs: {case_ids}", flush=True)

    m_big = load_model("runs/big/last.pt", device="cpu")
    m_gc = load_model("runs/gc/best.pt", device="cpu")

    partial_csv = out_dir / "impact_partial.csv"
    all_rows: list[dict[str, Any]] = []
    done_cids: set[str] = set()
    if args.resume and not args.dry_one and partial_csv.exists():
        prev_df = pd.read_csv(partial_csv)
        counts = prev_df.groupby("case_id").size()
        done_cids = {str(cid) for cid, cnt in counts.items() if int(cnt) == len(IMPACT_SPECS)}
        if done_cids:
            all_rows = prev_df[prev_df["case_id"].isin(done_cids)].to_dict(orient="records")
            print(f"Resuming: loaded {len(done_cids)} completed cases ({len(all_rows)} rows) from {partial_csv}", flush=True)

    viz_targets = {
        "drop_t1c": "single",
        "gaussian_blur": "severe",
        "motion_ghost2": "severe",
        "bias_field": "severe",
        "noise": "severe",
        "skull_residue": "severe",
        "misalign": "severe",
        "swap_modalities": "severe",
        "wrong_orientation": "moderate",
        "low_resolution": "severe",
        "lesion_insert": "severe",
    }
    viz_saved = {cname for cname in viz_targets if any(viz_dir.glob(f"{cname}_*.png"))}

    pool = mp.Pool(
        processes=max(1, args.n_workers),
        initializer=_init_triage_worker,
        initargs=(args.ref2_path,),
        maxtasksperchild=200,
    )
    try:
        for c_idx, cid in enumerate(case_ids, start=1):
            if cid in done_cids:
                print(f"[{c_idx}/{len(case_ids)}] {cid} already complete (resume skip)", flush=True)
                continue
            t_c0 = time.perf_counter()
            raw_arr, hdr = load_raw_case(args.data_root, cid, split="train")
            gt_seg = np.rint(
                nib.load(f"{args.data_root}/train/{cid}/{cid}_seg.nii.gz").get_fdata(dtype=np.float32)
            ).astype(np.uint8)

            # Submit all 38 triage jobs asynchronously (workers cache raw_arr by cid; zero large IPC pickles)
            triage_futs = [
                pool.apply_async(
                    _triage_worker,
                    ((args.data_root, cid, hdr, fn_name, kw, SEED + 1000 * c_idx + s_idx),),
                )
                for s_idx, (_, _, _, fn_name, kw) in enumerate(IMPACT_SPECS)
            ]

            clean_pred_full: np.ndarray | None = None
            clean_total = 0.0
            spec_chunk = 10

            for start_i in range(0, len(IMPACT_SPECS), spec_chunk):
                chunk_specs = IMPACT_SPECS[start_i : start_i + spec_chunk]
                chunk_futs = triage_futs[start_i : start_i + spec_chunk]
                prep_items: list[dict[str, Any]] = []
                for offset, (cname, sev, desc, fn_name, kw) in enumerate(chunk_specs):
                    s_idx = start_i + offset
                    spec_seed = SEED + 1000 * c_idx + s_idx
                    c_arr = _apply_spec(raw_arr, fn_name, kw, seed=spec_seed)
                    img_f16, bm, c0, c1 = _preprocess_corrupted_raw(c_arr)
                    del c_arr
                    prep_items.append(
                        {
                            "cname": cname,
                            "sev": sev,
                            "desc": desc,
                            "fn_name": fn_name,
                            "kw": kw,
                            "seed": spec_seed,
                            "img_f16": img_f16,
                            "bm": bm,
                            "c0": c0,
                            "c1": c1,
                        }
                    )

                probs_big_list: list[np.ndarray] = []
                m_big.to(device)
                try:
                    for it in prep_items:
                        probs_big_list.append(predict_auto(m_big, it["img_f16"], tta="none", amp=True, device=device))
                finally:
                    m_big.to("cpu")
                    torch.cuda.empty_cache()

                probs_gc_list: list[np.ndarray] = []
                m_gc.to(device)
                try:
                    for it in prep_items:
                        probs_gc_list.append(predict_auto(m_gc, it["img_f16"], tta="none", amp=True, device=device))
                finally:
                    m_gc.to("cpu")
                    torch.cuda.empty_cache()

                for it, pb, pg, tfut in zip(prep_items, probs_big_list, probs_gc_list, chunk_futs):
                    tr = tfut.get()
                    bm = it["bm"]
                    pb_f = pb.astype(np.float32)
                    pg_f = pg.astype(np.float32)
                    disagree_mae = float(np.mean(np.abs(pb_f[:, bm] - pg_f[:, bm])))

                    wt_b = pb_f[0] > 0.5
                    wt_g = pg_f[0] > 0.5
                    et_b = (pb_f[2] > 0.5) & (pb_f[1] > 0.5) & wt_b
                    et_g = (pg_f[2] > 0.5) & (pg_f[1] > 0.5) & wt_g
                    disagree_wt_dice = dice_binary(wt_b, wt_g)
                    disagree_et_dice = dice_binary(et_b, et_g)

                    avg_probs = np.clip(0.5 * (pb_f + pg_f), 0.0, 1.0)
                    lbl_crop = postprocess_probs(avg_probs, POSTPROC)
                    x0, y0, z0 = it["c0"]
                    x1, y1, z1 = it["c1"]
                    full_pred = np.zeros(EXPECTED_SHAPE, dtype=np.uint8)
                    full_pred[x0:x1, y0:y1, z0:z1] = lbl_crop

                    sc = score_case(full_pred, gt_seg)
                    if it["cname"] == "clean":
                        clean_pred_full = full_pred
                        clean_total = float(sc["total_points"])

                    if (
                        it["cname"] in viz_targets
                        and viz_targets[it["cname"]] == it["sev"]
                        and it["cname"] not in viz_saved
                        and clean_pred_full is not None
                    ):
                        c_arr_viz = _apply_spec(raw_arr, it["fn_name"], it["kw"], seed=it["seed"])
                        _save_viz_montage(
                            viz_dir / f"{it['cname']}_{cid}.png",
                            cid,
                            it["cname"],
                            it["sev"],
                            raw_arr,
                            c_arr_viz,
                            clean_pred_full,
                            full_pred,
                            gt_seg,
                            clean_total,
                            float(sc["total_points"]),
                            tr["verdict"],
                        )
                        del c_arr_viz
                        viz_saved.add(it["cname"])

                    all_rows.append(
                        {
                            "case_id": cid,
                            "corruption": it["cname"],
                            "severity": it["sev"],
                            "spec": it["desc"],
                            "dice_WT": sc["dice_WT"],
                            "hd95_WT": sc["hd95_WT"],
                            "dice_TC": sc["dice_TC"],
                            "hd95_TC": sc["hd95_TC"],
                            "dice_ET": sc["dice_ET"],
                            "hd95_ET": sc["hd95_ET"],
                            "s_region_ET": sc["s_region_ET"],
                            "pts_WT": sc["pts_WT"],
                            "pts_TC": sc["pts_TC"],
                            "pts_ET": sc["pts_ET"],
                            "pts_lesion": sc["pts_lesion"],
                            "pts_fp": sc["pts_fp"],
                            "total_points": sc["total_points"],
                            "disagree_mae": disagree_mae,
                            "disagree_wt_dice": disagree_wt_dice,
                            "disagree_et_dice": disagree_et_dice,
                            **tr,
                        }
                    )

                del prep_items, probs_big_list, probs_gc_list
                gc.collect()
                if args.dry_one:
                    print(
                        f"  [dry-one chunk] specs {start_i + 1}-{min(start_i + spec_chunk, len(IMPACT_SPECS))}/{len(IMPACT_SPECS)} done at {time.perf_counter() - t_c0:.1f}s",
                        flush=True,
                    )

            del raw_arr, gt_seg
            gc.collect()
            if not args.dry_one:
                pd.DataFrame(all_rows).to_csv(partial_csv, index=False)
            case_sec = time.perf_counter() - t_c0
            print(
                f"[{c_idx}/{len(case_ids)}] {cid} done in {case_sec:.1f}s | clean_TOTAL={clean_total:.2f} | "
                f"elapsed={time.perf_counter() - t_all:.1f}s",
                flush=True,
            )
    finally:
        pool.close()
        pool.join()

    if args.dry_one:
        est_30 = 30.0 * (time.perf_counter() - t_all) / 3600.0
        est_20 = 20.0 * (time.perf_counter() - t_all) / 3600.0
        print(f"DRY ONE DONE: 1 case = {time.perf_counter() - t_all:.1f}s | est 30 cases = {est_30:.2f}h | est 20 cases = {est_20:.2f}h", flush=True)
        return

    df = pd.DataFrame(all_rows)
    clean_map = df[df["corruption"] == "clean"].set_index("case_id")["total_points"].to_dict()
    df["clean_total"] = df["case_id"].map(clean_map)
    df["drop_vs_clean"] = df["clean_total"] - df["total_points"]
    df.to_csv(out_dir / "impact_cases.csv", index=False)

    # Summary table: corruption x severity
    tbl_rows = []
    for cname, sev, desc, _, _ in IMPACT_SPECS:
        sub = df[(df["corruption"] == cname) & (df["severity"] == sev)]
        mean_tot = float(sub["total_points"].mean())
        mean_drop = float(sub["drop_vs_clean"].mean())
        det_rate = float(sub["detected"].mean())
        tbl_rows.append(
            {
                "corruption": cname,
                "severity": sev,
                "spec": desc,
                "n_cases": len(sub),
                "mean_TOTAL": round(mean_tot, 3),
                "drop_vs_clean": round(mean_drop, 3),
                "mean_dice_WT": round(float(sub["dice_WT"].mean()), 4),
                "mean_dice_TC": round(float(sub["dice_TC"].mean()), 4),
                "mean_dice_ET": round(float(sub["dice_ET"].mean()), 4),
                "mean_s_ET": round(float(sub["s_region_ET"].mean()), 4),
                "triage_det_rate": round(det_rate, 4),
                "mean_disagree_mae": round(float(sub["disagree_mae"].mean()), 4),
                "harmful": bool(cname != "clean" and mean_drop >= 3.0),
                "detected_ge50": bool(det_rate >= 0.50),
            }
        )
    df_tbl = pd.DataFrame(tbl_rows)
    df_tbl.to_csv(out_dir / "impact_table.csv", index=False)

    # 2x2 table (across the 37 corruption conditions)
    corr_tbl = df_tbl[df_tbl["corruption"] != "clean"]
    hd = corr_tbl[corr_tbl["harmful"] & corr_tbl["detected_ge50"]]
    hu = corr_tbl[corr_tbl["harmful"] & (~corr_tbl["detected_ge50"])]
    nd = corr_tbl[(~corr_tbl["harmful"]) & corr_tbl["detected_ge50"]]
    nu = corr_tbl[(~corr_tbl["harmful"]) & (~corr_tbl["detected_ge50"])]

    two_lines = [
        "# 2x2 Harm vs Detection Matrix (Condition-level: Harmful = mean drop >= 3.0, Detected = rate >= 50%)",
        "",
        "| | Detected (>=50%) | Undetected (<50%) |",
        "|---|---:|---:|",
        f"| **Harmful (drop >= 3.0)** | {len(hd)} | {len(hu)} |",
        f"| **Not Harmful (drop < 3.0)** | {len(nd)} | {len(nu)} |",
        "",
        "## Harmful BUT Undetected Corruptions",
    ]
    if len(hu) == 0:
        two_lines.append("- None.")
    else:
        for r in hu.itertuples(index=False):
            two_lines.append(
                f"- `{r.corruption}` ({r.severity}: {r.spec}): drop=`{r.drop_vs_clean:+.3f}`, det_rate=`{100*r.triage_det_rate:.1f}%`"
            )

    # Also case-level 2x2
    corr_cases = df[df["corruption"] != "clean"]
    c_hd = int(((corr_cases["drop_vs_clean"] >= 3.0) & corr_cases["detected"]).sum())
    c_hu = int(((corr_cases["drop_vs_clean"] >= 3.0) & (~corr_cases["detected"])).sum())
    c_nd = int(((corr_cases["drop_vs_clean"] < 3.0) & corr_cases["detected"]).sum())
    c_nu = int(((corr_cases["drop_vs_clean"] < 3.0) & (~corr_cases["detected"])).sum())
    two_lines.extend(
        [
            "",
            f"## Case-level 2x2 (`n={len(corr_cases)}` case-corruption pairs)",
            "| | Detected (verdict != OK) | Undetected (OK) |",
            "|---|---:|---:|",
            f"| **Harmful (case drop >= 3.0)** | {c_hd} | {c_hu} |",
            f"| **Not Harmful (case drop < 3.0)** | {c_nd} | {c_nu} |",
        ]
    )
    (out_dir / "two_by_two.md").write_text("\n".join(two_lines) + "\n", encoding="utf-8")

    # Spearman correlation between disagreement and TOTAL drop per corruption
    corr_rows = []
    for cname, grp in corr_cases.groupby("corruption", sort=False):
        r_mae, p_mae = stats.spearmanr(grp["disagree_mae"], grp["drop_vs_clean"])
        r_wt, p_wt = stats.spearmanr(1.0 - grp["disagree_wt_dice"], grp["drop_vs_clean"])
        r_et, p_et = stats.spearmanr(1.0 - grp["disagree_et_dice"], grp["drop_vs_clean"])
        corr_rows.append(
            {
                "corruption": cname,
                "n": len(grp),
                "mean_drop": round(float(grp["drop_vs_clean"].mean()), 3),
                "spearman_mae": round(float(r_mae), 4) if np.isfinite(r_mae) else float("nan"),
                "p_mae": round(float(p_mae), 4) if np.isfinite(p_mae) else float("nan"),
                "spearman_1m_wt_dice": round(float(r_wt), 4) if np.isfinite(r_wt) else float("nan"),
                "spearman_1m_et_dice": round(float(r_et), 4) if np.isfinite(r_et) else float("nan"),
            }
        )
    r_all, p_all = stats.spearmanr(corr_cases["disagree_mae"], corr_cases["drop_vs_clean"])
    corr_rows.append(
        {
            "corruption": "ALL_COMBINED",
            "n": len(corr_cases),
            "mean_drop": round(float(corr_cases["drop_vs_clean"].mean()), 3),
            "spearman_mae": round(float(r_all), 4),
            "p_mae": round(float(p_all), 4),
            "spearman_1m_wt_dice": round(float(stats.spearmanr(1.0 - corr_cases["disagree_wt_dice"], corr_cases["drop_vs_clean"])[0]), 4),
            "spearman_1m_et_dice": round(float(stats.spearmanr(1.0 - corr_cases["disagree_et_dice"], corr_cases["drop_vs_clean"])[0]), 4),
        }
    )
    df_corr = pd.DataFrame(corr_rows)
    df_corr.to_csv(out_dir / "disagreement_corr.csv", index=False)

    # 10 worst (case, corruption, severity)
    worst10 = (
        corr_cases.sort_values(by=["drop_vs_clean", "total_points"], ascending=[False, True])
        .head(10)[["case_id", "corruption", "severity", "clean_total", "total_points", "drop_vs_clean", "verdict", "top_check"]]
    )
    worst10.to_csv(out_dir / "worst10.csv", index=False)

    # Markdown report
    md_lines = [
        f"# Part B Impact Benchmark (`n={len(case_ids)}` val cases, 2-model ensemble, `tta=none`, `et_total_min=50`)",
        f"- Total wall time: `{time.perf_counter() - t_all:.1f}s`",
        "",
        "| Corruption | Severity | Mean TOTAL | Drop vs Clean | Dice WT | Dice TC | Dice ET | ET S_reg | Triage Det |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df_tbl.itertuples(index=False):
        md_lines.append(
            f"| `{r.corruption}` | {r.severity} | {r.mean_TOTAL:.3f} | {r.drop_vs_clean:+.3f} | "
            f"{r.mean_dice_WT:.4f} | {r.mean_dice_TC:.4f} | {r.mean_dice_ET:.4f} | {r.mean_s_ET:.4f} | {100*r.triage_det_rate:.1f}% |"
        )
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "impact_table.md").write_text(md_text, encoding="utf-8")

    print("\n" + md_text, flush=True)
    print("\n" + (out_dir / "two_by_two.md").read_text(encoding="utf-8"), flush=True)
    print("=== Disagreement Spearman Correlation vs TOTAL Drop ===", flush=True)
    print(df_corr.to_string(index=False), flush=True)
    print("\n=== 10 Worst (case, corruption, severity) by TOTAL Drop ===", flush=True)
    print(worst10.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
