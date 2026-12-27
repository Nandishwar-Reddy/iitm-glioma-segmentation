#!/usr/bin/env python3
"""Evaluate Parts 1, 2, and 3 of src/repair.py on val_69 and 12 stratified val cases."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import gc
import json
import multiprocessing as mp
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt  # noqa: E402
from src.guard import DEFAULT_POSTPROC, preprocess_raw_for_guard  # noqa: E402
from src.infer import load_model, predict_auto  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.postprocess import postprocess_probs  # noqa: E402
from src.repair import (  # noqa: E402
    MODALITIES,
    audit_header,
    audit_orientation,
    detect_misalignment,
    extract_seq_channel_features,
    load_raw_case_any,
    load_repair_bundle,
    predict_seq_identities,
    repair_misalignment,
    repair_orientation,
    repair_sequence,
)
from src.triage import load_raw_case  # noqa: E402

SEED = 42
_W_BUNDLE: dict[str, Any] | None = None


def _init_worker(bundle_path: str) -> None:
    global _W_BUNDLE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _W_BUNDLE = load_repair_bundle(bundle_path)


def _eval_val69_worker(task: tuple[str, str, int]) -> dict[str, Any]:
    data_root, cid, cidx = task
    bundle = _W_BUNDLE
    assert bundle is not None
    arr, hdr = load_raw_case_any(data_root, cid)

    # Header audit
    ha = audit_header(hdr, shape=arr.shape[1:])

    # Part 1: clean + 4 swaps (use prob_mat directly from repair_sequence without double feature extraction)
    repaired_cl, pred_cl = repair_sequence(arr, bundle)
    p_cl = np.argmax(np.asarray(pred_cl["prob_mat"]), axis=1)
    seq_cl_acc = float(np.mean(p_cl == np.arange(4)))

    swap_specs = [
        ("swap_t1n_t1c", 0, 1),
        ("swap_t1n_t2w", 0, 2),
        ("swap_t1c_t2f", 1, 3),
        ("swap_t2w_t2f", 2, 3),
    ]
    swap_res: dict[str, dict[str, Any]] = {}
    for sname, i, j in swap_specs:
        s_arr, _ = corrupt.swap_modalities(arr, i=i, j=j, seed=SEED + cidx)
        repaired_s, s_log = repair_sequence(s_arr, bundle)
        exact_recover = bool(s_log["applied"] and np.allclose(repaired_s, arr, atol=0.0))
        true_lbls = np.arange(4)
        true_lbls[[i, j]] = true_lbls[[j, i]]
        pred_lbls = np.argmax(np.asarray(s_log["prob_mat"]), axis=1)
        ch_acc = float(np.mean(pred_lbls == true_lbls))
        swap_res[sname] = {
            "ch_acc": ch_acc,
            "margin": float(s_log["margin"]),
            "applied": bool(s_log["applied"]),
            "exact_recover": exact_recover,
        }

    # Part 2: clean + 5 orientation modes (use aud fields directly from repair_orientation)
    _, _, ori_cl = repair_orientation(arr, hdr, bundle)
    ori_modes = ["flip_lr", "flip_ap", "flip_si", "transpose_hw", "transpose_dh"]
    ori_res: dict[str, dict[str, Any]] = {}
    for mode in ori_modes:
        o_arr, _ = corrupt.wrong_orientation(arr, mode=mode, seed=SEED + cidx)
        rep_o, _, rep_log = repair_orientation(o_arr, hdr, bundle)
        exact_ori = bool(rep_o.shape == arr.shape and np.allclose(rep_o, arr, atol=0.0))
        ori_res[mode] = {
            "best_idx": int(rep_log["best_transform_idx"]),
            "margin_48": float(rep_log["margin_48"]),
            "lr_global_margin": float(rep_log["lr_global_margin"]),
            "lr_flip_prob": float(rep_log["lr_flip_prob"]),
            "non_id_gross_fix": bool(rep_log["non_id_gross_fix"]),
            "needs_lr_fix": bool(rep_log["needs_lr_fix"]),
            "needs_fix": bool(rep_log["needs_fix"]),
            "exact_recover": exact_ori,
        }

    # Part 3 pre-screen on clean (GPU registration gate run on flagged cases in main process)
    mis_det_cl = detect_misalignment(arr, bundle)

    return {
        "case_id": cid,
        "header_ok": bool(ha["header_ok"]),
        "det_sign": int(ha["det_sign"]) if ha["det_sign"] is not None else 0,
        "q_vs_s": float(ha["qform_vs_sform_max_diff"]) if ha["qform_vs_sform_max_diff"] is not None else 0.0,
        "seq_cl_ch_acc": seq_cl_acc,
        "seq_cl_false_corr": bool(pred_cl["needs_unswap"]),
        "seq_cl_margin": float(pred_cl["margin"]),
        "swap_res": swap_res,
        "ori_cl_false_fix": bool(ori_cl["needs_fix"]),
        "ori_cl_gross_fa": bool(ori_cl["non_id_gross_fix"]),
        "ori_cl_lr_fa": bool(ori_cl["needs_lr_fix"]),
        "ori_cl_lr_prob": float(ori_cl["lr_flip_prob"]),
        "ori_cl_lr_gl_margin": float(ori_cl["lr_global_margin"]),
        "ori_res": ori_res,
        "mis_cl_flagged": bool(mis_det_cl["flagged"]),
    }


def _score_volume_with_models(
    raw_arr: np.ndarray,
    gt_crop: np.ndarray,
    c0_gt: tuple[int, int, int],
    c1_gt: tuple[int, int, int],
    models: list[tuple[torch.nn.Module, bool]],
    device: torch.device,
) -> float:
    img_f16, _, c0, c1, avail = preprocess_raw_for_guard(raw_arr)
    probs_l = []
    for model, fs_flag in models:
        model.to(device)
        try:
            fs = bool(fs_flag or int(np.prod(img_f16.shape[1:])) > 4_800_000)
            pk = predict_auto(model, img_f16, tta="none", amp=True, device=device, force_sliding=fs, avail=avail)
            probs_l.append(pk.astype(np.float32))
        finally:
            model.to("cpu")
            torch.cuda.empty_cache()
    avg_p = np.clip(np.mean(np.stack(probs_l, axis=0), axis=0), 0.0, 1.0)
    lbl_crop = postprocess_probs(avg_p, DEFAULT_POSTPROC)
    full_pred = np.zeros((240, 240, 155), dtype=np.uint8)
    full_pred[c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]] = lbl_crop
    pred_at_gt = full_pred[c0_gt[0]:c1_gt[0], c0_gt[1]:c1_gt[1], c0_gt[2]:c1_gt[2]]
    return float(score_case(pred_at_gt, gt_crop)["total_points"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Parts 1-3 of src/repair.py.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--pack-root", default="pack")
    parser.add_argument("--bundle-path", default="runs/repair/repair_bundle.pkl")
    parser.add_argument("--out-dir", default="runs/repair")
    parser.add_argument("--n-workers", type=int, default=4)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--skip-cpu", action="store_true", help="Reuse cached val69 CPU results from repair_parts123_summary.json")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_repair_bundle(args.bundle_path)

    sp = json.loads((Path(args.pack_root) / "split_v1.json").read_text(encoding="utf-8"))
    val_ids = sorted(sp["val"])

    if args.skip_cpu and (out_dir / "repair_parts123_summary.json").is_file():
        cached = json.loads((out_dir / "repair_parts123_summary.json").read_text(encoding="utf-8"))
        p1_summary = cached["part1"]
        p2_summary = cached["part2"]
        p3_clean = cached["part3_clean"]
        print("Loaded cached val69 CPU summaries from repair_parts123_summary.json", flush=True)
    else:
        print(f"Running Parts 1-3 CPU evaluation on val_69 (n={len(val_ids)})...", flush=True)
        tasks = [(args.data_root, cid, idx) for idx, cid in enumerate(val_ids)]
        vrows = []
        if args.n_workers <= 1:
            _init_worker(args.bundle_path)
            for done_i, t in enumerate(tasks, 1):
                vrows.append(_eval_val69_worker(t))
                if done_i % 10 == 0 or done_i == len(tasks):
                    print(f"  val_69 CPU progress: {done_i}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        else:
            with mp.Pool(processes=args.n_workers, initializer=_init_worker, initargs=(args.bundle_path,), maxtasksperchild=20) as pool:
                for done_i, row in enumerate(pool.imap_unordered(_eval_val69_worker, tasks), 1):
                    vrows.append(row)
                    if done_i % 10 == 0 or done_i == len(tasks):
                        print(f"  val_69 CPU progress: {done_i}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        vrows.sort(key=lambda r: r["case_id"])

        n = len(vrows)
        p1_summary = {
            "n_val": n,
            "clean_channel_acc": round(float(np.mean([r["seq_cl_ch_acc"] for r in vrows])), 5),
            "clean_false_corrections": int(sum(r["seq_cl_false_corr"] for r in vrows)),
            "clean_false_correction_rate": round(float(np.mean([r["seq_cl_false_corr"] for r in vrows])), 5),
            "swaps": {},
        }
        for sname in ("swap_t1n_t1c", "swap_t1n_t2w", "swap_t1c_t2f", "swap_t2w_t2f"):
            p1_summary["swaps"][sname] = {
                "channel_acc": round(float(np.mean([r["swap_res"][sname]["ch_acc"] for r in vrows])), 5),
                "auto_fix_rate": round(float(np.mean([r["swap_res"][sname]["applied"] for r in vrows])), 5),
                "exact_unswap_count": int(sum(r["swap_res"][sname]["exact_recover"] for r in vrows)),
                "exact_unswap_rate": round(float(np.mean([r["swap_res"][sname]["exact_recover"] for r in vrows])), 5),
                "mean_margin": round(float(np.mean([r["swap_res"][sname]["margin"] for r in vrows])), 3),
            }

        p2_summary = {
            "n_val": n,
            "header_all_ok_count": int(sum(r["header_ok"] for r in vrows)),
            "clean_false_fix_count": int(sum(r["ori_cl_false_fix"] for r in vrows)),
            "clean_false_fix_rate": round(float(np.mean([r["ori_cl_false_fix"] for r in vrows])), 5),
            "clean_gross_fa_count": int(sum(r["ori_cl_gross_fa"] for r in vrows)),
            "clean_lr_fa_count": int(sum(r["ori_cl_lr_fa"] for r in vrows)),
            "modes": {},
        }
        for mode in ("flip_lr", "flip_ap", "flip_si", "transpose_hw", "transpose_dh"):
            extra = {}
            if mode == "flip_lr":
                gl_margins = [r["ori_res"][mode]["lr_global_margin"] for r in vrows]
                cl_gl_max = float(max(r["ori_cl_lr_gl_margin"] for r in vrows))
                extra = {
                    "global_4mm_sign_acc": round(float(np.mean([m > 0.0 for m in gl_margins])), 5),
                    "global_4mm_at_zero_clean_fa": round(float(np.mean([m > cl_gl_max for m in gl_margins])), 5),
                    "clean_global_4mm_max": round(cl_gl_max, 5),
                }
            p2_summary["modes"][mode] = {
                "detected_rate": round(float(np.mean([r["ori_res"][mode]["needs_fix"] for r in vrows])), 5),
                "exact_fix_count": int(sum(r["ori_res"][mode]["exact_recover"] for r in vrows)),
                "exact_fix_rate": round(float(np.mean([r["ori_res"][mode]["exact_recover"] for r in vrows])), 5),
                "mean_margin_48": round(float(np.mean([r["ori_res"][mode]["margin_48"] for r in vrows])), 4),
                "mean_lr_prob": round(float(np.mean([r["ori_res"][mode]["lr_flip_prob"] for r in vrows])), 4),
                **extra,
            }

        flagged_clean_cids = [r["case_id"] for r in vrows if r["mis_cl_flagged"]]
        dev_mis = torch.device("cuda" if (not args.skip_gpu and torch.cuda.is_available()) else "cpu")
        clean_mod_cids: list[str] = []
        for fcid in flagged_clean_cids:
            farr, _ = load_raw_case_any(args.data_root, fcid)
            _, mlog = repair_misalignment(farr, bundle, device=dev_mis)
            if mlog["applied"]:
                clean_mod_cids.append(fcid)

        p3_clean = {
            "n_val": n,
            "clean_prescreen_flagged": len(flagged_clean_cids),
            "clean_modified_count": len(clean_mod_cids),
            "clean_modified_ids": clean_mod_cids,
        }

        print("\n=== PART 1 (val69 Sequence Identity & Auto-Unswap) ===", flush=True)
        print(json.dumps(p1_summary, indent=2), flush=True)
        print("\n=== PART 2 (val69 Orientation / Laterality Audit) ===", flush=True)
        print(json.dumps(p2_summary, indent=2), flush=True)
        print("\n=== PART 3 Clean Check (val69) ===", flush=True)
        print(json.dumps(p3_clean, indent=2), flush=True)
        (out_dir / "repair_parts123_summary.json").write_text(
            json.dumps({"part1": p1_summary, "part2": p2_summary, "part3_clean": p3_clean, "gpu_results": {}, "elapsed_sec": round(time.perf_counter() - t0, 2)}, indent=2),
            encoding="utf-8",
        )

    gpu_results: dict[str, Any] = {}
    if not args.skip_gpu:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Same 12 stratified val cases used in bench_robust1_impact.py
        from src.cache_io import load_case
        imp_df = pd.read_csv("runs/robust1_eval/robust1_impact_cases.csv")
        cids_12 = sorted(imp_df["case_id"].unique().tolist())
        orig_map = dict(zip(imp_df["case_id"], imp_df["orig_cidx"]))
        print(f"\nRunning Part 1 TOTAL recovery + Part 3 misalign NMI repair TOTAL on 12 cases: {cids_12}", flush=True)

        m_r1 = load_model("runs/robust1/best_ema.pt", device="cpu")
        m_big = load_model("runs/big/last.pt", device="cpu")
        m_gc = load_model("runs/gc/best.pt", device="cpu")
        ens3_models = [(m_big, False), (m_gc, True), (m_r1, False)]
        r1_models = [(m_r1, False)]

        swap_rows = []
        mis_rows = []
        for idx12, cid in enumerate(cids_12, 1):
            t_c = time.perf_counter()
            oc = int(orig_map[cid])
            arr, _ = load_raw_case_any(args.data_root, cid)
            vc = load_case(args.pack_root, cid, split="train", load_seg=True)
            gt_crop = vc["seg"]
            c0_gt = tuple(int(v) for v in vc["meta"]["crop_start"])
            c1_gt = tuple(int(v) for v in vc["meta"]["crop_end"])

            # Clean reference scores
            tot_r1_cl = _score_volume_with_models(arr, gt_crop, c0_gt, c1_gt, r1_models, dev)
            tot_e3_cl = _score_volume_with_models(arr, gt_crop, c0_gt, c1_gt, ens3_models, dev)

            # Part 1: 3 swap severities (using swap seeds identical to test_impact: SEED + oc)
            for sname, i, j in (("swap_t1n_t1c", 0, 1), ("swap_t1n_t2w", 0, 2), ("swap_t1c_t2f", 1, 3)):
                s_arr, _ = corrupt.swap_modalities(arr, i=i, j=j, seed=SEED + oc)
                tot_r1_before = _score_volume_with_models(s_arr, gt_crop, c0_gt, c1_gt, r1_models, dev)
                rep_s, s_log = repair_sequence(s_arr, bundle)
                tot_r1_after = _score_volume_with_models(rep_s, gt_crop, c0_gt, c1_gt, r1_models, dev)
                tot_e3_after = _score_volume_with_models(rep_s, gt_crop, c0_gt, c1_gt, ens3_models, dev)
                swap_rows.append({
                    "case_id": cid, "cond": sname, "applied": s_log["applied"],
                    "clean_r1": tot_r1_cl, "clean_e3": tot_e3_cl,
                    "before_r1": tot_r1_before, "after_r1": tot_r1_after, "after_e3": tot_e3_after,
                })

            # Part 3: 3 misalign severities (mild, moderate, severe)
            mis_specs = [
                ("mild", {"idx": 1, "shift_mm": (1.5, 0.0, 0.0), "rot_deg": (0.0, 0.0, 2.5)}),
                ("moderate", {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}),
                ("severe", {"idx": 1, "shift_mm": (7.0, -5.0, 3.0), "rot_deg": (4.0, -3.0, 12.0)}),
            ]
            for sev, kw in mis_specs:
                m_arr, _ = corrupt.misalign(arr, seed=SEED + oc, **kw)
                tot_r1_before = _score_volume_with_models(m_arr, gt_crop, c0_gt, c1_gt, r1_models, dev)
                rep_m, m_log = repair_misalignment(m_arr, bundle, device=dev)
                tot_r1_after = _score_volume_with_models(rep_m, gt_crop, c0_gt, c1_gt, r1_models, dev)
                tot_e3_after = _score_volume_with_models(rep_m, gt_crop, c0_gt, c1_gt, ens3_models, dev)
                mis_rows.append({
                    "case_id": cid, "severity": sev,
                    "flagged": m_log["flagged"], "applied": m_log["applied"],
                    "cand_mod": m_log["candidate_modality"],
                    "pre_nmi": m_log.get("pre_nmi"), "post_nmi": m_log.get("post_nmi"), "delta_nmi": m_log.get("delta_nmi"),
                    "clean_r1": tot_r1_cl, "clean_e3": tot_e3_cl,
                    "before_r1": tot_r1_before, "after_r1": tot_r1_after, "after_e3": tot_e3_after,
                })
            print(f"[{idx12}/12] {cid} done in {time.perf_counter() - t_c:.1f}s", flush=True)

        sw_df = pd.DataFrame(swap_rows)
        ms_df = pd.DataFrame(mis_rows)
        sw_df.to_csv(out_dir / "part1_swap_12cases.csv", index=False)
        ms_df.to_csv(out_dir / "part3_misalign_12cases.csv", index=False)

        print("\n=== Part 1 Swap Recovery (12 cases, tta=none) ===", flush=True)
        print(sw_df.groupby("cond", as_index=False).agg(
            applied=("applied", "mean"), clean_r1=("clean_r1", "mean"),
            before_r1=("before_r1", "mean"), after_r1=("after_r1", "mean"), after_e3=("after_e3", "mean")
        ).to_string(index=False), flush=True)

        print("\n=== Part 3 Misalign NMI Repair (12 cases, tta=none) ===", flush=True)
        print(ms_df.groupby("severity", as_index=False).agg(
            flagged=("flagged", "mean"), applied=("applied", "mean"),
            pre_nmi=("pre_nmi", "mean"), post_nmi=("post_nmi", "mean"),
            clean_r1=("clean_r1", "mean"), before_r1=("before_r1", "mean"),
            after_r1=("after_r1", "mean"), after_e3=("after_e3", "mean"),
        ).to_string(index=False), flush=True)
        gpu_results = {
            "swap_summary": sw_df.groupby("cond").mean(numeric_only=True).round(3).to_dict(orient="index"),
            "misalign_summary": ms_df.groupby("severity").mean(numeric_only=True).round(3).to_dict(orient="index"),
        }

    (out_dir / "repair_parts123_summary.json").write_text(
        json.dumps({"part1": p1_summary, "part2": p2_summary, "part3_clean": p3_clean, "gpu_results": gpu_results, "elapsed_sec": round(time.perf_counter() - t0, 2)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved repair_parts123_summary.json in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
