#!/usr/bin/env python3
"""Extract OOD embeddings, disagreement, and mask plausibility across all 740 runs/impact conditions."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.infer import load_model  # noqa: E402
from src.mask_plausibility import extract_mask_plausibility_features  # noqa: E402
from src.metrics import dice_binary  # noqa: E402
from src.ood_features import (  # noqa: E402
    load_ood_reference,
    predict_auto_with_embeddings,
    score_ood_embeddings,
)
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.triage import load_raw_case  # noqa: E402
from tests.test_impact import (  # noqa: E402
    IMPACT_SPECS,
    SEED,
    _apply_spec,
    _preprocess_corrupted_raw,
    _select_stratified_val_cases,
)

POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract OOD & plausibility features across 740 impact pairs.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--guard-dir", type=Path, default=Path("runs/guard"))
    parser.add_argument("--n-cases", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    guard_dir = args.guard_dir
    out_csv = guard_dir / "impact_740_features.csv"
    partial_csv = guard_dir / "impact_740_features_partial.csv"

    case_ids = _select_stratified_val_cases(args.n_cases, seed=SEED)
    print(f"Extracting OOD & plausibility on {len(case_ids)} val cases x {len(IMPACT_SPECS)-1} corruptions", flush=True)

    ref_big = load_ood_reference(guard_dir / "ood_ref_big_last.npz")
    ref_gc = load_ood_reference(guard_dir / "ood_ref_gc_best.npz")

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required"
    torch.backends.cudnn.benchmark = True

    m_big = load_model("runs/big/last.pt", device="cpu")
    m_gc = load_model("runs/gc/best.pt", device="cpu")

    rows: list[dict[str, Any]] = []
    done_cids: set[str] = set()
    if args.resume and partial_csv.is_file():
        prev = pd.read_csv(partial_csv)
        cnts = prev.groupby("case_id").size()
        expected_n = len(IMPACT_SPECS) - 1  # exclude clean (already in val69)
        done_cids = {str(cid) for cid, n in cnts.items() if int(n) == expected_n}
        if done_cids:
            rows = prev[prev["case_id"].isin(done_cids)].to_dict(orient="records")
            print(f"Resumed {len(done_cids)}/{len(case_ids)} cases ({len(rows)} rows)", flush=True)

    corrupt_specs = [(s_idx, spec) for s_idx, spec in enumerate(IMPACT_SPECS) if spec[0] != "clean"]

    for c_idx, cid in enumerate(case_ids, start=1):
        if cid in done_cids:
            print(f"[{c_idx}/{len(case_ids)}] {cid} skipped (resume)", flush=True)
            continue
        tc0 = time.perf_counter()
        raw_arr, _ = load_raw_case(args.data_root, cid, split="train")

        # Process 19 + 18 specs in 2 batches of <=19 so img_f16 stays <= 600 MB RAM
        for b_start in range(0, len(corrupt_specs), 19):
            batch_specs = corrupt_specs[b_start : b_start + 19]
            prep: list[dict[str, Any]] = []
            for s_idx, (cname, sev, desc, fn_name, kw) in batch_specs:
                c_arr = _apply_spec(raw_arr, fn_name, kw, seed=SEED + 1000 * c_idx + s_idx)
                img_f16, bm, _, _ = _preprocess_corrupted_raw(c_arr)
                del c_arr
                prep.append({"cname": cname, "sev": sev, "img_f16": img_f16, "bm": bm})

            big_out: list[tuple[np.ndarray, dict[str, Any]]] = []
            m_big.to(dev)
            try:
                for it in prep:
                    fs = bool(int(np.prod(it["img_f16"].shape[1:])) > 5_500_000)
                    big_out.append(predict_auto_with_embeddings(m_big, it["img_f16"], tta="none", amp=True, device=dev, force_sliding=fs))
            finally:
                m_big.to("cpu")
                torch.cuda.empty_cache()

            gc_out: list[tuple[np.ndarray, dict[str, Any]]] = []
            m_gc.to(dev)
            try:
                for it in prep:
                    fs = bool(int(np.prod(it["img_f16"].shape[1:])) > 5_500_000)
                    gc_out.append(predict_auto_with_embeddings(m_gc, it["img_f16"], tta="none", amp=True, device=dev, force_sliding=fs))
            finally:
                m_gc.to("cpu")
                torch.cuda.empty_cache()

            for it, (pb, eb), (pg, eg) in zip(prep, big_out, gc_out):
                bm = it["bm"]
                pb_f = pb.astype(np.float32)
                pg_f = pg.astype(np.float32)
                dis_mae = float(np.mean(np.abs(pb_f[:, bm] - pg_f[:, bm]))) if np.any(bm) else 0.0
                wt_b, wt_g = pb_f[0] > 0.5, pg_f[0] > 0.5
                et_b = (pb_f[2] > 0.5) & (pb_f[1] > 0.5) & wt_b
                et_g = (pg_f[2] > 0.5) & (pg_f[1] > 0.5) & wt_g
                dis_wt = dice_binary(wt_b, wt_g)
                dis_et = dice_binary(et_b, et_g)

                avg_p = np.clip(0.5 * (pb_f + pg_f), 0.0, 1.0)
                labels = postprocess_probs(avg_p, POSTPROC)
                pf = extract_mask_plausibility_features(labels, bm, pre_postproc_probs=avg_p, voxel_vol_mm3=1.0)
                sc_b = score_ood_embeddings(eb["emb_global"], eb["emb_tumour"], ref_big)
                sc_g = score_ood_embeddings(eg["emb_global"], eg["emb_tumour"], ref_gc)

                rows.append(
                    {
                        "case_id": cid,
                        "corruption": it["cname"],
                        "severity": it["sev"],
                        "big_last_maha_global": sc_b["maha_global"],
                        "big_last_knn_global": sc_b["knn_global"],
                        "big_last_maha_tumour": sc_b["maha_tumour"],
                        "big_last_knn_tumour": sc_b["knn_tumour"],
                        "gc_best_maha_global": sc_g["maha_global"],
                        "gc_best_knn_global": sc_g["knn_global"],
                        "gc_best_maha_tumour": sc_g["maha_tumour"],
                        "gc_best_knn_tumour": sc_g["knn_tumour"],
                        "maha_global_mean": 0.5 * (sc_b["maha_global"] + sc_g["maha_global"]),
                        "knn_global_mean": 0.5 * (sc_b["knn_global"] + sc_g["knn_global"]),
                        "maha_tumour_mean": 0.5 * (sc_b["maha_tumour"] + sc_g["maha_tumour"]),
                        "knn_tumour_mean": 0.5 * (sc_b["knn_tumour"] + sc_g["knn_tumour"]),
                        "disagree_mae": dis_mae,
                        "disagree_wt_dice": dis_wt,
                        "disagree_et_dice": dis_et,
                        "disagree_1m_et_dice": 1.0 - dis_et,
                        **pf,
                    }
                )
            del prep, big_out, gc_out
            gc.collect()

        del raw_arr
        gc.collect()
        pd.DataFrame(rows).to_csv(partial_csv, index=False)
        print(
            f"[{c_idx}/{len(case_ids)}] {cid} done in {time.perf_counter()-tc0:.1f}s | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
