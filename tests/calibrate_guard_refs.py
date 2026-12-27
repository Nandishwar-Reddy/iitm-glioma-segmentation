#!/usr/bin/env python3
"""Calibrate Part 1 OOD references (200 train) and Part 2 plausibility ranges (503 train GT) + eval 69 val."""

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

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case  # noqa: E402
from src.infer import load_model  # noqa: E402
from src.mask_plausibility import (  # noqa: E402
    calibrate_plausibility_ranges,
    evaluate_plausibility_flags,
    extract_mask_plausibility_features,
)
from src.metrics import dice_binary  # noqa: E402
from src.ood_features import (  # noqa: E402
    fit_and_save_ood_reference,
    load_ood_reference,
    predict_auto_with_embeddings,
    score_ood_embeddings,
)
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.triage import load_raw_case  # noqa: E402
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

SEED = 42
POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)

_W_REF2: Any = None


def _gt_plaus_worker(cid: str) -> dict[str, Any]:
    case = load_case("pack_all", cid, "train", load_seg=True)
    meta = case["meta"]
    pixdim = meta.get("t1n_header", {}).get("pixdim")
    vox_mm3 = float(pixdim[1] * pixdim[2] * pixdim[3]) if isinstance(pixdim, list) and len(pixdim) >= 4 else 1.0
    feats = extract_mask_plausibility_features(case["seg"], case["brain"], None, voxel_vol_mm3=vox_mm3)
    feats["case_id"] = cid
    return feats


def _init_triage_w(ref2_path: str) -> None:
    global _W_REF2
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_REF2 = load_ref_stats2(ref2_path)


def _triage_val_worker(task: tuple[str, str]) -> dict[str, Any]:
    data_root, cid = task
    arr, hdr = load_raw_case(data_root, cid, split="train")
    ref2, prior, tmpl = _W_REF2
    res = triage_case2(arr, header_info=hdr, ref_stats2=ref2, atlas_prior_4mm=prior, atlas_tmpl_4mm=tmpl)
    fired = [
        f"[{c['status']}] {name}"
        for name, c in res["checks"].items()
        if c["status"] != "OK"
    ]
    fail_names = [name for name, c in res["checks"].items() if c["status"] == "FAIL"]
    warn_names = [name for name, c in res["checks"].items() if c["status"] == "WARN"]
    return {
        "case_id": cid,
        "triage_verdict": res["verdict"],
        "n_fail": int(res["n_fail"]),
        "n_warn": int(res["n_warn"]),
        "fail_checks": "|".join(fail_names),
        "warn_checks": "|".join(warn_names),
        "fired_summary": "; ".join(fired),
        "elapsed_sec": float(res["elapsed_sec"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Part 1 OOD refs and Part 2 mask plausibility.")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/guard"))
    parser.add_argument("--n-workers", type=int, default=3)
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    emb_dir = out_dir / "emb_cache"
    emb_dir.mkdir(parents=True, exist_ok=True)

    sp_old = json.loads(Path("pack/split_v1.json").read_text(encoding="utf-8"))
    val_69 = sorted(sp_old["val"])
    idx_all = pd.read_csv("pack_all/index.csv")
    train_503 = sorted(set(idx_all["case_id"].tolist()) - set(val_69))
    assert len(val_69) == 69 and len(train_503) == 503

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(train_503).tolist()
    ref_200 = sorted(perm[:200])
    calib_100 = sorted(perm[200:300])
    assert set(ref_200).isdisjoint(calib_100) and set(ref_200).isdisjoint(val_69) and set(calib_100).isdisjoint(val_69)

    split_meta = {"seed": SEED, "ref_200": ref_200, "calib_100": calib_100, "val_69": val_69, "train_503": train_503}
    (out_dir / "guard_splits.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Phase A1: 503 train GT plausibility metrics + p01/p99 calibration
    # ------------------------------------------------------------------
    gt_csv = out_dir / "gt_plausibility_503.csv"
    calib_json = out_dir / "plausibility_calib.json"
    if gt_csv.is_file() and calib_json.is_file():
        gt_df = pd.read_csv(gt_csv)
        plaus_ranges = json.loads(calib_json.read_text(encoding="utf-8"))["ranges"]
        print(f"[Phase A1] Loaded cached {len(gt_df)} GT plausibility rows.", flush=True)
    else:
        print(f"\n=== Phase A1: Computing GT plausibility across {len(train_503)} train cases ===", flush=True)
        ta1 = time.perf_counter()
        with mp.Pool(processes=args.n_workers, maxtasksperchild=40) as pool:
            gt_rows = list(pool.imap(_gt_plaus_worker, train_503, chunksize=8))
        gt_df = pd.DataFrame(gt_rows).sort_values("case_id").reset_index(drop=True)
        gt_df.to_csv(gt_csv, index=False)
        plaus_ranges = calibrate_plausibility_ranges(gt_rows)
        calib_payload = {
            "n_train_gt": len(gt_df),
            "ranges": plaus_ranges,
            "gt_rule_counts": {
                "empty_wt": int(gt_df["flag_empty_wt"].sum()),
                "tiny_et_lt100": int(gt_df["flag_tiny_et"].sum()),
                "et_no_ncr": int(gt_df["flag_et_no_ncr"].sum()),
                "brainstem_post_fossa": int(gt_df["flag_brainstem_post_fossa"].sum()),
                "multifocal_et_ge4": int(gt_df["flag_multifocal_et"].sum()),
            },
        }
        calib_json.write_text(json.dumps(calib_payload, indent=2), encoding="utf-8")
        print(f"Saved GT plausibility calibration ({len(gt_df)} cases) in {time.perf_counter() - ta1:.1f}s", flush=True)
        print("  GT rule counts:", calib_payload["gt_rule_counts"], flush=True)

    # ------------------------------------------------------------------
    # Phase A2: triage_case2 on all 69 clean val raw cases
    # ------------------------------------------------------------------
    tr_csv = out_dir / "triage2_val69.csv"
    if tr_csv.is_file():
        print(f"[Phase A2] Loaded cached triage2_val69.csv", flush=True)
    else:
        print(f"\n=== Phase A2: Running triage_case2 on {len(val_69)} clean val raw NIfTIs ===", flush=True)
        ta2 = time.perf_counter()
        tasks_t = [("participants/participants", cid) for cid in val_69]
        with mp.Pool(processes=args.n_workers, initializer=_init_triage_w, initargs=("runs/impact/ref_stats2.json",), maxtasksperchild=25) as pool:
            tr_rows = list(pool.imap(_triage_val_worker, tasks_t, chunksize=2))
        tr_df = pd.DataFrame(tr_rows).sort_values("case_id").reset_index(drop=True)
        tr_df.to_csv(tr_csv, index=False)
        n_non_ok = int((tr_df["triage_verdict"] != "OK").sum())
        print(f"triage2 on 69 clean val: non-OK={n_non_ok}/69 ({100*n_non_ok/69:.1f}%) in {time.perf_counter()-ta2:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Phase B: Extract deepest-encoder embeddings (one model on GPU at a time!)
    # ------------------------------------------------------------------
    target_ids = sorted(set(ref_200) | set(calib_100) | set(val_69))
    assert len(target_ids) == 369

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"
    torch.backends.cudnn.benchmark = True

    for model_tag, ckpt_path in (("big_last", "runs/big/last.pt"), ("gc_best", "runs/gc/best.pt")):
        cache_npz = emb_dir / f"{model_tag}_369.npz"
        val_probs_dir = emb_dir / f"{model_tag}_val69_probs"
        val_probs_dir.mkdir(parents=True, exist_ok=True)
        need_val_probs = len(list(val_probs_dir.glob("*.npy"))) < len(val_69)

        if cache_npz.is_file() and not need_val_probs:
            print(f"[Phase B] Loaded cached {cache_npz}", flush=True)
            continue

        print(f"\n=== Phase B ({model_tag}): Extracting embeddings for {len(target_ids)} cases ===", flush=True)
        tb0 = time.perf_counter()
        model = load_model(ckpt_path, device=dev)
        val_set = set(val_69)
        c_set = set(calib_100)
        eg_list: list[np.ndarray] = []
        et_list: list[np.ndarray] = []
        sliding_cnt = 0

        try:
            for idx, cid in enumerate(target_ids, 1):
                case = load_case("pack_all", cid, "train", load_seg=False)
                probs, info = predict_auto_with_embeddings(model, case["image"], tta="none", amp=True, device=dev)
                eg_list.append(info["emb_global"])
                et_list.append(info["emb_tumour"])
                if info["used_sliding"]:
                    sliding_cnt += 1
                if cid in val_set or cid in c_set:
                    p_dir = val_probs_dir if cid in val_set else (emb_dir / f"{model_tag}_calib100_probs")
                    p_dir.mkdir(parents=True, exist_ok=True)
                    np.save(p_dir / f"{cid}.npy", probs, allow_pickle=False)
                del case, probs
                if idx % 50 == 0 or idx == len(target_ids):
                    print(f"  [{model_tag}] {idx}/{len(target_ids)} ({time.perf_counter()-tb0:.1f}s) | sliding={sliding_cnt}", flush=True)
        finally:
            del model
            torch.cuda.empty_cache()
            gc.collect()

        np.savez_compressed(
            cache_npz,
            case_ids=np.array(target_ids),
            emb_global=np.stack(eg_list, axis=0).astype(np.float32),
            emb_tumour=np.stack(et_list, axis=0).astype(np.float32),
        )
        print(f"Saved {cache_npz} in {time.perf_counter()-tb0:.1f}s", flush=True)

    # Fit OOD references on ref_200 ONLY
    id_to_pos = {cid: i for i, cid in enumerate(target_ids)}
    ref_idx = [id_to_pos[cid] for cid in ref_200]
    calib_idx = [id_to_pos[cid] for cid in calib_100]
    val_idx = [id_to_pos[cid] for cid in val_69]

    ood_scores_by_id: dict[str, dict[str, float]] = {cid: {} for cid in (calib_100 + val_69)}
    for model_tag in ("big_last", "gc_best"):
        with np.load(emb_dir / f"{model_tag}_369.npz", allow_pickle=False) as zf:
            eg_all = zf["emb_global"]
            et_all = zf["emb_tumour"]
        ref_npz = fit_and_save_ood_reference(
            model_name=model_tag,
            case_ids=ref_200,
            emb_global=eg_all[ref_idx],
            emb_tumour=et_all[ref_idx],
            out_npz=out_dir / f"ood_ref_{model_tag}.npz",
        )
        print(f"Saved {ref_npz} ({ref_npz.stat().st_size / 1024:.1f} KB)", flush=True)
        ref_loaded = load_ood_reference(ref_npz)
        for cid in calib_100 + val_69:
            pos = id_to_pos[cid]
            sc = score_ood_embeddings(eg_all[pos], et_all[pos], ref_loaded)
            for k, val in sc.items():
                ood_scores_by_id[cid][f"{model_tag}_{k}"] = val

    # Compute disagreement + mask plausibility on calib_100 and val_69
    eval_rows: list[dict[str, Any]] = []
    for split_lbl, id_list in (("calib100", calib_100), ("val69", val_69)):
        for cid in id_list:
            sub_dir = "val69" if split_lbl == "val69" else "calib100"
            pb = np.load(emb_dir / f"big_last_{sub_dir}_probs" / f"{cid}.npy", allow_pickle=False).astype(np.float32)
            pg = np.load(emb_dir / f"gc_best_{sub_dir}_probs" / f"{cid}.npy", allow_pickle=False).astype(np.float32)
            case = load_case("pack_all", cid, "train", load_seg=False)
            bm = case["brain"] > 0
            meta = case["meta"]
            pixdim = meta.get("t1n_header", {}).get("pixdim")
            vox_mm3 = float(pixdim[1] * pixdim[2] * pixdim[3]) if isinstance(pixdim, list) and len(pixdim) >= 4 else 1.0

            dis_mae = float(np.mean(np.abs(pb[:, bm] - pg[:, bm]))) if np.any(bm) else 0.0
            wt_b, wt_g = pb[0] > 0.5, pg[0] > 0.5
            et_b = (pb[2] > 0.5) & (pb[1] > 0.5) & wt_b
            et_g = (pg[2] > 0.5) & (pg[1] > 0.5) & wt_g
            dis_wt_dice = dice_binary(wt_b, wt_g)
            dis_et_dice = dice_binary(et_b, et_g)

            avg_p = np.clip(0.5 * (pb + pg), 0.0, 1.0)
            labels = postprocess_probs(avg_p, POSTPROC)
            pf = extract_mask_plausibility_features(labels, case["brain"], pre_postproc_probs=avg_p, voxel_vol_mm3=vox_mm3)
            ev_p = evaluate_plausibility_flags(pf, plaus_ranges)

            # Combined OOD scores (mean across models)
            sc = ood_scores_by_id[cid]
            row = {
                "case_id": cid,
                "subset": split_lbl,
                **sc,
                "maha_global_mean": 0.5 * (sc["big_last_maha_global"] + sc["gc_best_maha_global"]),
                "knn_global_mean": 0.5 * (sc["big_last_knn_global"] + sc["gc_best_knn_global"]),
                "maha_tumour_mean": 0.5 * (sc["big_last_maha_tumour"] + sc["gc_best_maha_tumour"]),
                "knn_tumour_mean": 0.5 * (sc["big_last_knn_tumour"] + sc["gc_best_knn_tumour"]),
                "disagree_mae": dis_mae,
                "disagree_wt_dice": dis_wt_dice,
                "disagree_et_dice": dis_et_dice,
                "disagree_1m_et_dice": 1.0 - dis_et_dice,
                "any_plaus_flag": ev_p["any_plaus_flag"],
                "n_plaus_flags": ev_p["n_plaus_flags"],
                "fired_plaus_flags": "|".join(ev_p["fired_flags"]),
                **pf,
            }
            eval_rows.append(row)

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(out_dir / "clean_calib_val_features.csv", index=False)

    c_df = eval_df[eval_df["subset"] == "calib100"]
    v_df = eval_df[eval_df["subset"] == "val69"]
    print("\n=== Unbiased Calib-100 ID Percentiles (p95 / p99) ===", flush=True)
    for col in (
        "maha_global_mean",
        "knn_global_mean",
        "maha_tumour_mean",
        "knn_tumour_mean",
        "disagree_mae",
        "disagree_1m_et_dice",
    ):
        print(
            f"  {col:22s}: p95={np.percentile(c_df[col], 95):.4f}, p99={np.percentile(c_df[col], 99):.4f} "
            f"| val69>p95={(v_df[col] > np.percentile(c_df[col], 95)).sum()}/69",
            flush=True,
        )
    print(f"val69 plausibility any_flag={int(v_df['any_plaus_flag'].sum())}/69 ({100*v_df['any_plaus_flag'].mean():.1f}%)", flush=True)
    for col in [c for c in v_df.columns if c.startswith("flag_")]:
        print(f"  {col}: {int(v_df[col].sum())}/69", flush=True)
    print(f"\nPhase A+B finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
