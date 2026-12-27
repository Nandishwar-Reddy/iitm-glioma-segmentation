#!/usr/bin/env python3
"""Evaluate runs/robust2 (best_ema), robust1+robust2, and ens4 (big+gc+r1+r2) on the 12-case corruption benchmark."""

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

import nibabel as nib
import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.infer import load_model, predict_auto  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.preprocess import EXPECTED_SHAPE  # noqa: E402
from src.triage import load_raw_case  # noqa: E402
from tests.bench_robust1_impact import _load_impact_case_list  # noqa: E402
from tests.test_impact import (  # noqa: E402
    IMPACT_SPECS,
    SEED,
    _apply_spec,
    _preprocess_corrupted_raw,
)

POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark robust2_ema, r1+r2, and ens4 across 38 specs.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--impact-csv", type=Path, default=Path("runs/impact/impact_cases.csv"))
    parser.add_argument("--r1-cases-csv", type=Path, default=Path("runs/robust1_eval/robust1_impact_cases.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/robust2_eval"))
    parser.add_argument("--n-cases", type=int, default=12)
    parser.add_argument("--dry-one", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_csv = out_dir / "robust2_impact_partial.csv"
    out_csv = out_dir / "robust2_impact_cases.csv"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"

    r1_df = pd.read_csv(args.r1_cases_csv)
    r1_lookup = {
        (str(r["case_id"]), str(r["corruption"]), str(r["severity"])): r
        for r in r1_df.to_dict(orient="records")
    }

    selected = _load_impact_case_list(args.impact_csv, args.n_cases)
    if args.dry_one:
        selected = selected[:1]
    print(
        f"Benchmarking robust2 on {len(selected)} cases x {len(IMPACT_SPECS)} specs "
        f"(tta=none, et_total_min=50, dev={torch.cuda.get_device_name(dev)})",
        flush=True,
    )
    print("Selected (orig_cidx, case_id):", selected, flush=True)

    m_r2 = load_model("runs/robust2/best_ema.pt", device="cpu")
    m_r1 = load_model("runs/robust1/best_ema.pt", device="cpu")
    m_big = load_model("runs/big/last.pt", device="cpu")
    m_gc = load_model("runs/gc/best.pt", device="cpu")

    rows: list[dict[str, Any]] = []
    done_cids: set[str] = set()
    if args.resume and not args.dry_one and partial_csv.is_file():
        prev = pd.read_csv(partial_csv)
        cnts = prev.groupby("case_id").size()
        done_cids = {str(cid) for cid, n in cnts.items() if int(n) == len(IMPACT_SPECS)}
        if done_cids:
            rows = prev[prev["case_id"].isin(done_cids)].to_dict(orient="records")
            print(f"Resumed {len(done_cids)}/{len(selected)} cases ({len(rows)} rows)", flush=True)

    for loop_i, (orig_cidx, cid) in enumerate(selected, 1):
        if cid in done_cids:
            print(f"[{loop_i}/{len(selected)}] {cid} skipped (resume)", flush=True)
            continue
        tc0 = time.perf_counter()
        raw_arr, _ = load_raw_case(args.data_root, cid, split="train")
        gt_seg = np.rint(
            nib.load(f"{args.data_root}/train/{cid}/{cid}_seg.nii.gz").get_fdata(dtype=np.float32)
        ).astype(np.uint8)

        for b_start in range(0, len(IMPACT_SPECS), 10):
            chunk = IMPACT_SPECS[b_start : b_start + 10]
            prep: list[dict[str, Any]] = []
            for offset, (cname, sev, desc, fn_name, kw) in enumerate(chunk):
                s_idx = b_start + offset
                c_arr = _apply_spec(raw_arr, fn_name, kw, seed=SEED + 1000 * orig_cidx + s_idx)
                img_f16, bm, c0, c1 = _preprocess_corrupted_raw(c_arr)
                del c_arr
                prep.append({"cname": cname, "sev": sev, "desc": desc, "img_f16": img_f16, "bm": bm, "c0": c0, "c1": c1})

            def _run_model(mod: torch.nn.Module, is_gc: bool = False) -> list[np.ndarray]:
                out_list: list[np.ndarray] = []
                mod.to(dev)
                try:
                    for it in prep:
                        fs = True if is_gc else bool(int(np.prod(it["img_f16"].shape[1:])) > 4_500_000)
                        out_list.append(predict_auto(mod, it["img_f16"], tta="none", amp=True, device=dev, force_sliding=fs))
                finally:
                    mod.to("cpu")
                    gc.collect()
                    torch.cuda.empty_cache()
                return out_list

            t_m = time.perf_counter()
            p_r2_l = _run_model(m_r2, is_gc=False)
            t_r2 = time.perf_counter() - t_m
            t_m = time.perf_counter()
            p_r1_l = _run_model(m_r1, is_gc=False)
            t_r1 = time.perf_counter() - t_m
            t_m = time.perf_counter()
            p_big_l = _run_model(m_big, is_gc=False)
            t_bg = time.perf_counter() - t_m
            t_m = time.perf_counter()
            p_gc_l = _run_model(m_gc, is_gc=True)
            t_gc = time.perf_counter() - t_m
            if args.dry_one:
                print(f"  chunk {b_start+1}-{b_start+len(chunk)}: r2={t_r2:.1f}s r1={t_r1:.1f}s big={t_bg:.1f}s gc={t_gc:.1f}s", flush=True)

            for it, p2, p1, pb, pg in zip(prep, p_r2_l, p_r1_l, p_big_l, p_gc_l):
                x0, y0, z0 = it["c0"]
                x1, y1, z1 = it["c1"]
                p2f = p2.astype(np.float32)
                p1f = p1.astype(np.float32)
                pbf = pb.astype(np.float32)
                pgf = pg.astype(np.float32)

                p_r12 = np.clip(0.5 * (p1f + p2f), 0.0, 1.0)
                p_ens4 = np.clip(0.25 * (pbf + pgf + p1f + p2f), 0.0, 1.0)

                def _score_probs(p_f32: np.ndarray) -> dict[str, Any]:
                    lbl_crop = postprocess_probs(p_f32, POSTPROC)
                    full = np.zeros(EXPECTED_SHAPE, dtype=np.uint8)
                    full[x0:x1, y0:y1, z0:z1] = lbl_crop
                    return score_case(full, gt_seg)

                sc_r2 = _score_probs(p2f)
                sc_r12 = _score_probs(p_r12)
                sc_e4 = _score_probs(p_ens4)
                r1_recomp_tot = float(_score_probs(p1f)["total_points"]) if it["cname"] == "clean" else float("nan")

                cached = r1_lookup[(cid, it["cname"], it["sev"])]
                rows.append(
                    {
                        "case_id": cid,
                        "orig_cidx": orig_cidx,
                        "corruption": it["cname"],
                        "severity": it["sev"],
                        "spec": it["desc"],
                        # Reused cached scores from runs/robust1_eval/robust1_impact_cases.csv
                        "old_total": float(cached["old_total"]),
                        "r1_total": float(cached["rema_total"]),
                        "r1_recomp_clean_total": r1_recomp_tot,
                        "ens3_total": float(cached["ens3_total"]),
                        "old_dice_WT": float(cached["old_dice_WT"]),
                        "old_dice_ET": float(cached["old_dice_ET"]),
                        "r1_dice_WT": float(cached["rema_dice_WT"]),
                        "r1_dice_ET": float(cached["rema_dice_ET"]),
                        "ens3_dice_WT": float(cached["ens3_dice_WT"]),
                        "ens3_dice_ET": float(cached["ens3_dice_ET"]),
                        # Newly evaluated robust2, r1+r2, ens4
                        "r2_total": float(sc_r2["total_points"]),
                        "r2_dice_WT": float(sc_r2["dice_WT"]),
                        "r2_dice_TC": float(sc_r2["dice_TC"]),
                        "r2_dice_ET": float(sc_r2["dice_ET"]),
                        "r12_total": float(sc_r12["total_points"]),
                        "r12_dice_WT": float(sc_r12["dice_WT"]),
                        "r12_dice_TC": float(sc_r12["dice_TC"]),
                        "r12_dice_ET": float(sc_r12["dice_ET"]),
                        "ens4_total": float(sc_e4["total_points"]),
                        "ens4_dice_WT": float(sc_e4["dice_WT"]),
                        "ens4_dice_TC": float(sc_e4["dice_TC"]),
                        "ens4_dice_ET": float(sc_e4["dice_ET"]),
                    }
                )
            del prep, p_r2_l, p_r1_l, p_big_l, p_gc_l
            gc.collect()

        del raw_arr, gt_seg
        gc.collect()
        if not args.dry_one:
            pd.DataFrame(rows).to_csv(partial_csv, index=False)
        case_sec = time.perf_counter() - tc0
        print(f"[{loop_i}/{len(selected)}] {cid} done in {case_sec:.1f}s | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if args.dry_one:
        dt = time.perf_counter() - t0
        print(
            f"DRY ONE DONE: 1 case = {dt:.1f}s | est 12 cases = {12*dt/3600:.2f}h | est 10 cases = {10*dt/3600:.2f}h | est 8 cases = {8*dt/3600:.2f}h",
            flush=True,
        )
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    sum_rows = []
    for cname, sev, desc, _, _ in IMPACT_SPECS:
        sub = df[(df["corruption"] == cname) & (df["severity"] == sev)]
        sum_rows.append(
            {
                "corruption": cname,
                "severity": sev,
                "spec": desc,
                "n": len(sub),
                "old_TOTAL": round(float(sub["old_total"].mean()), 2),
                "r1_TOTAL": round(float(sub["r1_total"].mean()), 2),
                "r2_TOTAL": round(float(sub["r2_total"].mean()), 2),
                "r12_TOTAL": round(float(sub["r12_total"].mean()), 2),
                "ens3_TOTAL": round(float(sub["ens3_total"].mean()), 2),
                "ens4_TOTAL": round(float(sub["ens4_total"].mean()), 2),
                "d_r12_vs_r1": round(float(sub["r12_total"].mean() - sub["r1_total"].mean()), 2),
                "d_e4_vs_e3": round(float(sub["ens4_total"].mean() - sub["ens3_total"].mean()), 2),
                "r2_WT": round(float(sub["r2_dice_WT"].mean()), 4),
                "r12_WT": round(float(sub["r12_dice_WT"].mean()), 4),
                "ens4_WT": round(float(sub["ens4_dice_WT"].mean()), 4),
                "r2_ET": round(float(sub["r2_dice_ET"].mean()), 4),
                "r12_ET": round(float(sub["r12_dice_ET"].mean()), 4),
                "ens4_ET": round(float(sub["ens4_dice_ET"].mean()), 4),
            }
        )
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "robust2_impact_summary.csv", index=False)

    md = [
        f"# robust2, robust1+robust2, and ens4 (`n={len(selected)}` val cases, `tta=none`, `et_total_min=50`)",
        f"- Wall time: `{time.perf_counter()-t0:.1f}s`",
        "",
        "| Corruption | Severity | Old Ens | r1 EMA | r2 EMA | r1+r2 | Ens3 | Ens4 | d(r12-r1) | d(e4-e3) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sdf.itertuples(index=False):
        md.append(
            f"| `{r.corruption}` | {r.severity} | {r.old_TOTAL:.2f} | {r.r1_TOTAL:.2f} | {r.r2_TOTAL:.2f} | "
            f"{r.r12_TOTAL:.2f} | {r.ens3_TOTAL:.2f} | {r.ens4_TOTAL:.2f} | {r.d_r12_vs_r1:+.2f} | {r.d_e4_vs_e3:+.2f} |"
        )
    (out_dir / "robust2_impact_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


if __name__ == "__main__":
    main()
