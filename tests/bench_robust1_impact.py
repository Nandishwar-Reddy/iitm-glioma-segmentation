#!/usr/bin/env python3
"""Evaluate runs/robust1 (best_ema, last) & 3-model ensemble vs old ensemble across 37 corruptions."""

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
from scipy import stats

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.infer import load_model, predict_auto  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.metrics import dice_binary  # noqa: E402
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.preprocess import EXPECTED_SHAPE  # noqa: E402
from src.triage import load_raw_case  # noqa: E402
from tests.test_impact import (  # noqa: E402
    IMPACT_SPECS,
    SEED,
    _apply_spec,
    _preprocess_corrupted_raw,
)

POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)


def _load_impact_case_list(impact_csv: Path, n_cases: int) -> list[tuple[int, str]]:
    """Return list of (orig_1based_cidx, case_id) matching tests/test_impact.py exact seeds."""
    df = pd.read_csv(impact_csv)
    clean_df = df[df["corruption"] == "clean"].sort_values("case_id").reset_index(drop=True)
    all_pairs = [(i + 1, str(cid)) for i, cid in enumerate(clean_df["case_id"].tolist())]
    assert len(all_pairs) == 20, f"Expected 20 cases in {impact_csv}, got {len(all_pairs)}"
    if n_cases >= 20:
        return all_pairs
    # Pick n_cases stratified by clean total_points while keeping original c_idx!
    ranked = clean_df.sort_values("total_points").reset_index(drop=True)
    bins = np.array_split(np.arange(len(ranked)), n_cases)
    picked_cids = {str(ranked.iloc[b[len(b) // 2]]["case_id"]) for b in bins}
    return [(c_idx, cid) for c_idx, cid in all_pairs if cid in picked_cids]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark robust1 EMA/last and 3-model ensemble on impact conditions.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--impact-csv", type=Path, default=Path("runs/impact/impact_cases.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/robust1_eval"))
    parser.add_argument("--n-cases", type=int, default=20)
    parser.add_argument("--dry-one", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_csv = out_dir / "robust1_impact_partial.csv"
    out_csv = out_dir / "robust1_impact_cases.csv"

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"

    imp_df = pd.read_csv(args.impact_csv)
    old_lookup = {
        (str(r["case_id"]), str(r["corruption"]), str(r["severity"])): r
        for r in imp_df.to_dict(orient="records")
    }

    selected = _load_impact_case_list(args.impact_csv, args.n_cases)
    if args.dry_one:
        selected = selected[:1]
    print(
        f"Benchmarking robust1 on {len(selected)} cases x {len(IMPACT_SPECS)} specs (tta=none, et_total_min=50, dev={torch.cuda.get_device_name(dev)})",
        flush=True,
    )
    print("Selected (orig_cidx, case_id):", selected, flush=True)

    m_rema = load_model("runs/robust1/best_ema.pt", device="cpu")
    m_rlast = load_model("runs/robust1/last.pt", device="cpu")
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

        # Process 38 specs in small batches of 10 so CPU RAM stays minimal (< 300 MB prep)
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
            p_rema_l = _run_model(m_rema, is_gc=False)
            t_re = time.perf_counter() - t_m
            t_m = time.perf_counter()
            p_rlast_l = _run_model(m_rlast, is_gc=False)
            t_rl = time.perf_counter() - t_m
            t_m = time.perf_counter()
            p_big_l = _run_model(m_big, is_gc=False)
            t_bg = time.perf_counter() - t_m
            t_m = time.perf_counter()
            p_gc_l = _run_model(m_gc, is_gc=True)
            t_gc = time.perf_counter() - t_m
            if args.dry_one:
                print(f"  chunk {b_start+1}-{b_start+len(chunk)}: r_ema={t_re:.1f}s r_last={t_rl:.1f}s big={t_bg:.1f}s gc={t_gc:.1f}s", flush=True)

            for it, pr_e, pr_l, pb, pg in zip(prep, p_rema_l, p_rlast_l, p_big_l, p_gc_l):
                bm = it["bm"]
                x0, y0, z0 = it["c0"]
                x1, y1, z1 = it["c1"]

                pr_ef = pr_e.astype(np.float32)
                pr_lf = pr_l.astype(np.float32)
                p_old = np.clip(0.5 * (pb.astype(np.float32) + pg.astype(np.float32)), 0.0, 1.0)
                p_ens3 = np.clip((pb.astype(np.float32) + pg.astype(np.float32) + pr_ef) / 3.0, 0.0, 1.0)

                def _score_probs(p_f32: np.ndarray) -> dict[str, Any]:
                    lbl_crop = postprocess_probs(p_f32, POSTPROC)
                    full = np.zeros(EXPECTED_SHAPE, dtype=np.uint8)
                    full[x0:x1, y0:y1, z0:z1] = lbl_crop
                    return score_case(full, gt_seg)

                sc_re = _score_probs(pr_ef)
                sc_rl = _score_probs(pr_lf)
                sc_e3 = _score_probs(p_ens3)
                sc_old_re_tot = float(_score_probs(p_old)["total_points"]) if it["cname"] == "clean" else float("nan")

                # Disagreement: robust1_ema vs old_ens
                wt_r = pr_ef[0] > 0.5
                wt_o = p_old[0] > 0.5
                dis_wt_ro = dice_binary(wt_r, wt_o)
                dis_mae_ro = float(np.mean(np.abs(pr_ef[:, bm] - p_old[:, bm]))) if np.any(bm) else 0.0

                old_row = old_lookup[(cid, it["cname"], it["sev"])]
                rows.append(
                    {
                        "case_id": cid,
                        "orig_cidx": orig_cidx,
                        "corruption": it["cname"],
                        "severity": it["sev"],
                        "spec": it["desc"],
                        # Cached old_ens from runs/impact + recomputed check
                        "old_total": float(old_row["total_points"]),
                        "old_recomp_total": sc_old_re_tot,
                        "old_dice_WT": float(old_row["dice_WT"]),
                        "old_dice_TC": float(old_row["dice_TC"]),
                        "old_dice_ET": float(old_row["dice_ET"]),
                        # robust1 best_ema
                        "rema_total": float(sc_re["total_points"]),
                        "rema_dice_WT": float(sc_re["dice_WT"]),
                        "rema_dice_TC": float(sc_re["dice_TC"]),
                        "rema_dice_ET": float(sc_re["dice_ET"]),
                        "rema_s_ET": float(sc_re["s_region_ET"]),
                        # robust1 last
                        "rlast_total": float(sc_rl["total_points"]),
                        "rlast_dice_WT": float(sc_rl["dice_WT"]),
                        "rlast_dice_TC": float(sc_rl["dice_TC"]),
                        "rlast_dice_ET": float(sc_rl["dice_ET"]),
                        # 3-model ensemble: big + gc + robust1_ema
                        "ens3_total": float(sc_e3["total_points"]),
                        "ens3_dice_WT": float(sc_e3["dice_WT"]),
                        "ens3_dice_TC": float(sc_e3["dice_TC"]),
                        "ens3_dice_ET": float(sc_e3["dice_ET"]),
                        # Disagreement robust1_ema vs old_ens
                        "dis_wt_dice_r1_vs_old": float(dis_wt_ro),
                        "dis_1m_wt_dice_r1_vs_old": float(1.0 - dis_wt_ro),
                        "dis_mae_r1_vs_old": dis_mae_ro,
                    }
                )
            del prep, p_rema_l, p_rlast_l, p_big_l, p_gc_l
            gc.collect()

        del raw_arr, gt_seg
        gc.collect()
        if not args.dry_one:
            pd.DataFrame(rows).to_csv(partial_csv, index=False)
        case_sec = time.perf_counter() - tc0
        print(f"[{loop_i}/{len(selected)}] {cid} done in {case_sec:.1f}s | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if args.dry_one:
        dt = time.perf_counter() - t0
        print(f"DRY ONE DONE: 1 case = {dt:.1f}s | est 20 cases = {20*dt/3600:.2f}h | est 12 cases = {12*dt/3600:.2f}h", flush=True)
        return

    df = pd.DataFrame(rows)
    for prefix in ("old", "rema", "rlast", "ens3"):
        cmap = df[df["corruption"] == "clean"].set_index("case_id")[f"{prefix}_total"].to_dict()
        df[f"{prefix}_clean_total"] = df["case_id"].map(cmap)
        df[f"{prefix}_drop_vs_clean"] = df[f"{prefix}_clean_total"] - df[f"{prefix}_total"]
    df.to_csv(out_csv, index=False)

    # Summary table across all 38 conditions
    sum_rows = []
    for cname, sev, desc, _, _ in IMPACT_SPECS:
        sub = df[(df["corruption"] == cname) & (df["severity"] == sev)]
        m_old = float(sub["old_total"].mean())
        m_re = float(sub["rema_total"].mean())
        m_rl = float(sub["rlast_total"].mean())
        m_e3 = float(sub["ens3_total"].mean())
        d_re = m_re - m_old
        d_rl = m_rl - m_old
        d_e3 = m_e3 - m_old
        flag = "GAIN>=3" if d_re >= 3.0 else ("LOSS>=1" if d_re <= -1.0 else "")
        sum_rows.append(
            {
                "corruption": cname,
                "severity": sev,
                "spec": desc,
                "n": len(sub),
                "old_TOTAL": round(m_old, 2),
                "rema_TOTAL": round(m_re, 2),
                "d_rema": round(d_re, 2),
                "rlast_TOTAL": round(m_rl, 2),
                "d_rlast": round(d_rl, 2),
                "ens3_TOTAL": round(m_e3, 2),
                "d_ens3": round(d_e3, 2),
                "old_WT": round(float(sub["old_dice_WT"].mean()), 4),
                "rema_WT": round(float(sub["rema_dice_WT"].mean()), 4),
                "ens3_WT": round(float(sub["ens3_dice_WT"].mean()), 4),
                "old_ET": round(float(sub["old_dice_ET"].mean()), 4),
                "rema_ET": round(float(sub["rema_dice_ET"].mean()), 4),
                "ens3_ET": round(float(sub["ens3_dice_ET"].mean()), 4),
                "flag_rema": flag,
            }
        )
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "robust1_impact_summary.csv", index=False)

    md = [
        f"# robust1 vs Old Ensemble (`n={len(selected)}` val cases, `tta=none`, `et_total_min=50`)",
        f"- Wall time: `{time.perf_counter()-t0:.1f}s`",
        "",
        "| Corruption | Severity | Old Ens | r1 EMA | d(EMA) | r1 Last | d(Last) | Ens3 (big+gc+r1) | d(Ens3) | Flag |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in sdf.itertuples(index=False):
        md.append(
            f"| `{r.corruption}` | {r.severity} | {r.old_TOTAL:.2f} | {r.rema_TOTAL:.2f} | {r.d_rema:+.2f} | "
            f"{r.rlast_TOTAL:.2f} | {r.d_rlast:+.2f} | {r.ens3_TOTAL:.2f} | {r.d_ens3:+.2f} | {r.flag_rema} |"
        )
    (out_dir / "robust1_impact_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)

    # Spearman disagreement correlations across corrupted cases (r1_ema vs old_ens)
    corr_df = df[df["corruption"] != "clean"]
    sp_rows = []
    for cname, grp in corr_df.groupby("corruption", sort=False):
        r_old_wt, p1 = stats.spearmanr(grp["dis_1m_wt_dice_r1_vs_old"], grp["old_drop_vs_clean"])
        r_re_wt, p2 = stats.spearmanr(grp["dis_1m_wt_dice_r1_vs_old"], grp["rema_drop_vs_clean"])
        r_old_mae, _ = stats.spearmanr(grp["dis_mae_r1_vs_old"], grp["old_drop_vs_clean"])
        sp_rows.append(
            {
                "corruption": cname,
                "n": len(grp),
                "rho_1mWT_vs_old_drop": round(float(r_old_wt), 4) if np.isfinite(r_old_wt) else float("nan"),
                "p_old": round(float(p1), 4) if np.isfinite(p1) else float("nan"),
                "rho_1mWT_vs_r1_drop": round(float(r_re_wt), 4) if np.isfinite(r_re_wt) else float("nan"),
                "rho_MAE_vs_old_drop": round(float(r_old_mae), 4) if np.isfinite(r_old_mae) else float("nan"),
            }
        )
    r_all_o, p_all_o = stats.spearmanr(corr_df["dis_1m_wt_dice_r1_vs_old"], corr_df["old_drop_vs_clean"])
    r_all_r, p_all_r = stats.spearmanr(corr_df["dis_1m_wt_dice_r1_vs_old"], corr_df["rema_drop_vs_clean"])
    r_all_m, _ = stats.spearmanr(corr_df["dis_mae_r1_vs_old"], corr_df["old_drop_vs_clean"])
    sp_rows.append(
        {
            "corruption": "ALL_COMBINED",
            "n": len(corr_df),
            "rho_1mWT_vs_old_drop": round(float(r_all_o), 4),
            "p_old": round(float(p_all_o), 4),
            "rho_1mWT_vs_r1_drop": round(float(r_all_r), 4),
            "rho_MAE_vs_old_drop": round(float(r_all_m), 4),
        }
    )
    sp_df = pd.DataFrame(sp_rows)
    sp_df.to_csv(out_dir / "robust1_disagreement_spearman.csv", index=False)
    print("\n=== Disagreement (robust1_ema vs old_ens) Spearman vs Drop ===", flush=True)
    print(sp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
