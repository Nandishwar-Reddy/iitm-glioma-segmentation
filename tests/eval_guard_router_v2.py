#!/usr/bin/env python3
"""Evaluate Guard + Router v2 vs v1 on clean val69 (false-alarm rate) and 12 cases x 10 conditions."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import json
import subprocess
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

from src import corrupt, corrupt2  # noqa: E402
from src.cache_io import load_case  # noqa: E402
from src.guard import DEFAULT_POSTPROC, guard_case  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.repair import MODALITIES, load_raw_case_any, load_repair_bundle, repair_case  # noqa: E402
from src.run_case2 import (  # noqa: E402
    _sanitize_triage_for_missing,
    choose_routed_checkpoints,
    route_name_from_ckpts,
)
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

SEED = 42

CONDITIONS_10: list[tuple[str, str, dict[str, Any]]] = [
    ("clean", "none", {}),
    ("drop_t1c", "drop_modality", {"idx": 1}),
    ("drop_t2f", "drop_modality", {"idx": 3}),
    ("motion_ghost2_mod", "motion_ghost2", {"idx": 1, "strength": 0.25, "variant": "kspace_ghost"}),
    ("skull_residue_sev", "skull_residue", {"idx": None, "thickness_mm": 8, "strength": 1.2}),
    ("swap_t1n_t2w", "swap_modalities", {"i": 0, "j": 2}),
    ("flip_ap", "wrong_orientation", {"mode": "flip_ap"}),
    ("misalign_mod", "misalign", {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}),
    ("blur_mod", "gaussian_blur", {"sigma": 1.8, "idx": None}),
    ("ring_lesion", "lesion_insert", {"kind": "t1c_ring", "radius_mm": 12.0}),
]


def _apply_corr(raw_arr: np.ndarray, fn_name: str, kw: dict[str, Any], seed: int) -> np.ndarray:
    if fn_name == "none":
        return raw_arr.copy()
    if fn_name == "motion_ghost2":
        return corrupt2.motion_ghost2(raw_arr, seed=seed, **kw)[0]
    fn = getattr(corrupt, fn_name)
    return fn(raw_arr, seed=seed, **kw)[0]


def _score_pred(
    guard_res: dict[str, Any],
    gt_crop: np.ndarray,
    c0_gt: tuple[int, int, int],
    c1_gt: tuple[int, int, int],
) -> tuple[float, float, float, float]:
    pred = guard_res.get("prediction")
    if pred is None:
        return 0.0, 0.0, 0.0, 0.0
    full_p = np.zeros((240, 240, 155), dtype=np.uint8)
    x0, y0, z0 = pred["crop_start"]
    x1, y1, z1 = pred["crop_end"]
    full_p[x0:x1, y0:y1, z0:z1] = pred["labels_crop"]
    p_at_gt = full_p[c0_gt[0]:c1_gt[0], c0_gt[1]:c1_gt[1], c0_gt[2]:c1_gt[2]]
    sc = score_case(p_at_gt, gt_crop)
    return (
        float(sc["total_points"]),
        float(sc["dice_WT"]),
        float(sc["dice_TC"]),
        float(sc["dice_ET"]),
    )


def _eval_one_pair(
    raw_arr: np.ndarray,
    hdr: dict[str, Any],
    gt_crop: np.ndarray,
    c0_gt: tuple[int, int, int],
    c1_gt: tuple[int, int, int],
    bundle: dict[str, Any],
    ref2_tuple: tuple[Any, Any, Any],
    dev: torch.device,
) -> dict[str, Any]:
    """Run repair + triage2 once, then run guard_case for v2 (and v1 separately iff routes differ)."""
    ref2, prior4, tmpl4 = ref2_tuple
    t0_prep = time.perf_counter()
    cur_arr, cur_hdr, rep_detail = repair_case(np.asarray(raw_arr, dtype=np.float32), dict(hdr), bundle, device=dev)
    triage_res = triage_case2(cur_arr, header_info=cur_hdr, ref_stats2=ref2, atlas_prior_4mm=prior4, atlas_tmpl_4mm=tmpl4)
    prep_sec = time.perf_counter() - t0_prep

    ckpts_v2, reason_v2, miss_v2 = choose_routed_checkpoints(cur_arr, triage_res, router="v2")
    ckpts_v1, reason_v1, miss_v1 = choose_routed_checkpoints(cur_arr, triage_res, router="v1")
    rname_v2 = route_name_from_ckpts(ckpts_v2, router="v2")
    rname_v1 = route_name_from_ckpts(ckpts_v1, router="v1")

    triage_g_v2 = _sanitize_triage_for_missing(triage_res, miss_v2)
    t0_v2 = time.perf_counter()
    g_v2 = guard_case(
        arr_raw_or_cached=cur_arr,
        header_info=cur_hdr,
        ckpt_list=ckpts_v2,
        tta="none",
        postproc_params=DEFAULT_POSTPROC,
        triage_res=triage_g_v2,
        device=dev,
    )
    sec_v2 = round(prep_sec + (time.perf_counter() - t0_v2), 3)
    tot_v2, wt_v2, tc_v2, et_v2 = _score_pred(g_v2, gt_crop, c0_gt, c1_gt)

    if ckpts_v1 == ckpts_v2 and miss_v1 == miss_v2:
        g_v1 = g_v2
        sec_v1 = sec_v2
        tot_v1, wt_v1, tc_v1, et_v1 = tot_v2, wt_v2, tc_v2, et_v2
    else:
        triage_g_v1 = _sanitize_triage_for_missing(triage_res, miss_v1)
        t0_v1 = time.perf_counter()
        g_v1 = guard_case(
            arr_raw_or_cached=cur_arr,
            header_info=cur_hdr,
            ckpt_list=ckpts_v1,
            tta="none",
            postproc_params=DEFAULT_POSTPROC,
            triage_res=triage_g_v1,
            device=dev,
        )
        sec_v1 = round(prep_sec + (time.perf_counter() - t0_v1), 3)
        tot_v1, wt_v1, tc_v1, et_v1 = _score_pred(g_v1, gt_crop, c0_gt, c1_gt)

    return {
        "repair_applied": bool(rep_detail.get("any_applied", False)),
        "repair_actions": " | ".join(rep_detail.get("actions", [])),
        "v2_route": rname_v2,
        "v2_reason": reason_v2,
        "v2_verdict": g_v2["verdict"],
        "v2_total": round(tot_v2, 4),
        "v2_wt_dice": round(wt_v2, 4),
        "v2_tc_dice": round(tc_v2, 4),
        "v2_et_dice": round(et_v2, 4),
        "v2_ood_rev": bool(g_v2["ood_review"]),
        "v2_ood_rej": bool(g_v2["ood_reject"]),
        "v2_ood_info_only": bool(g_v2.get("ood_informational_only", False)),
        "v2_maha_g": round(float(g_v2["ood"].get("maha_global_mean", float("nan"))), 4),
        "v2_knn_g": round(float(g_v2["ood"].get("knn_global_mean", float("nan"))), 4),
        "v2_dis_rev": bool(g_v2["disagree_review"]),
        "v2_sec": sec_v2,
        "v2_reasons": "; ".join(g_v2["reasons"]),
        "v1_route": rname_v1,
        "v1_reason": reason_v1,
        "v1_verdict": g_v1["verdict"],
        "v1_total": round(tot_v1, 4),
        "v1_wt_dice": round(wt_v1, 4),
        "v1_tc_dice": round(tc_v1, 4),
        "v1_et_dice": round(et_v1, 4),
        "v1_ood_rev": bool(g_v1["ood_review"]),
        "v1_ood_rej": bool(g_v1["ood_reject"]),
        "v1_sec": sec_v1,
    }


def run_cli_smoke(data_root: str, cid: str, out_dir: Path) -> None:
    raw_arr, _ = load_raw_case_any(data_root, cid)
    cdir = out_dir / "cli_smoke_in" / cid
    cdir.mkdir(parents=True, exist_ok=True)
    c_arr, _ = corrupt2.motion_ghost2(raw_arr, idx=1, strength=0.25, variant="kspace_ghost", seed=42)
    for idx, m in enumerate(MODALITIES):
        ref = nib.load(str(Path(data_root) / "train" / cid / f"{cid}_{m}.nii.gz"))
        hdr = ref.header.copy()
        hdr.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(c_arr[idx].astype(np.float32), ref.affine, header=hdr), str(cdir / f"{cid}_{m}.nii.gz"))

    for rmode in ("v1", "v2"):
        od = out_dir / f"cli_smoke_{rmode}"
        cmd = [
            sys.executable,
            "src/run_case2.py",
            "--case-dir",
            str(cdir),
            "--out-dir",
            str(od),
            "--repair",
            "--router",
            rmode,
            "--tta",
            "none",
        ]
        cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
        rj = json.loads((od / "report.json").read_text(encoding="utf-8"))
        rmd = (od / "report.md").read_text(encoding="utf-8")
        assert rj["routing"]["router"] == rmode
        assert rj["routing"]["name"] and rj["routing"]["reason"]
        assert rj["routing"]["name"] in rmd and rj["routing"]["reason"] in rmd
        print(f"[CLI smoke --router {rmode}] {cp.stdout.strip()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Guard + Router v2 vs v1 cleanly.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--pack-root", default="pack")
    parser.add_argument("--out-dir", default="runs/guard_v2")
    parser.add_argument("--n-val-clean", type=int, default=69)
    parser.add_argument("--n-matrix-cases", type=int, default=12)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-one", action="store_true")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"
    torch.backends.cudnn.benchmark = True

    bundle = load_repair_bundle("runs/repair/repair_bundle.pkl")
    ref2_tuple = load_ref_stats2("runs/impact/ref_stats2.json")

    sp = json.loads((Path(args.pack_root) / "split_v1.json").read_text(encoding="utf-8"))
    val_69 = sorted(sp["val"])[: args.n_val_clean]

    r1_imp = pd.read_csv("runs/robust1_eval/robust1_impact_cases.csv")
    cids_12 = sorted(r1_imp["case_id"].unique().tolist())[: args.n_matrix_cases]
    orig_map = dict(zip(r1_imp["case_id"], r1_imp["orig_cidx"]))

    if args.dry_one:
        run_cli_smoke(args.data_root, cids_12[0], out_dir)
        raw_arr, hdr = load_raw_case_any(args.data_root, cids_12[0])
        vc = load_case(args.pack_root, cids_12[0], split="train", load_seg=True)
        gt_crop = vc["seg"]
        c0_gt = tuple(int(v) for v in vc["meta"]["crop_start"])
        c1_gt = tuple(int(v) for v in vc["meta"]["crop_end"])
        t_m0 = time.perf_counter()
        for cond_id, fn_name, kw in CONDITIONS_10:
            seed = SEED if cond_id == "clean" else (SEED + int(orig_map[cids_12[0]]))
            c_arr = _apply_corr(raw_arr, fn_name, kw, seed)
            res = _eval_one_pair(c_arr, hdr, gt_crop, c0_gt, c1_gt, bundle, ref2_tuple, dev)
            print(
                f"  [dry {cond_id:18s}] v2={res['v2_route']}:{res['v2_verdict']} ({res['v2_total']:.2f}, {res['v2_sec']:.1f}s) | "
                f"v1={res['v1_route']}:{res['v1_verdict']} ({res['v1_total']:.2f}, {res['v1_sec']:.1f}s)",
                flush=True,
            )
        dt = time.perf_counter() - t_m0
        print(f"DRY ONE DONE: 10 conditions = {dt:.1f}s -> est 12 cases = {dt*12/60:.1f} min (+ clean69 ~14 min)", flush=True)
        return

    # 1. CLI Smoke Check
    run_cli_smoke(args.data_root, cids_12[0], out_dir)

    # 2. Clean Val69 Evaluation
    clean_csv = out_dir / "clean69_eval.csv"
    clean_partial = out_dir / "clean69_partial.csv"
    clean_rows: list[dict[str, Any]] = []
    done_clean: set[str] = set()
    if args.resume and clean_csv.is_file():
        cdf_prev = pd.read_csv(clean_csv)
        if len(cdf_prev) == len(val_69):
            clean_rows = cdf_prev.to_dict(orient="records")
            done_clean = set(cdf_prev["case_id"].tolist())
            print(f"[Clean69] Loaded completed {len(done_clean)} cases from {clean_csv}", flush=True)
    elif args.resume and clean_partial.is_file():
        cdf_prev = pd.read_csv(clean_partial)
        clean_rows = cdf_prev.to_dict(orient="records")
        done_clean = set(cdf_prev["case_id"].tolist())
        print(f"[Clean69] Resuming from {len(done_clean)}/69 cases", flush=True)

    t_c0 = time.perf_counter()
    for idx_v, cid in enumerate(val_69, 1):
        if cid in done_clean:
            continue
        raw_arr, hdr = load_raw_case_any(args.data_root, cid)
        vc = load_case(args.pack_root, cid, split="train", load_seg=True)
        gt_crop = vc["seg"]
        c0_gt = tuple(int(v) for v in vc["meta"]["crop_start"])
        c1_gt = tuple(int(v) for v in vc["meta"]["crop_end"])
        res = _eval_one_pair(raw_arr, hdr, gt_crop, c0_gt, c1_gt, bundle, ref2_tuple, dev)
        clean_rows.append({"case_id": cid, **res})
        if idx_v % 10 == 0 or idx_v == len(val_69):
            pd.DataFrame(clean_rows).to_csv(clean_partial, index=False)
            print(f"  [Clean69] {len(clean_rows)}/{len(val_69)} ({time.perf_counter() - t_c0:.1f}s)", flush=True)

    cdf = pd.DataFrame(clean_rows).sort_values("case_id").reset_index(drop=True)
    cdf.to_csv(clean_csv, index=False)

    print("\n=== Clean Val69 Guard Summary (Router v2 vs v1, tta=none) ===", flush=True)
    for tag in ("v2", "v1"):
        vcnt = cdf[f"{tag}_verdict"].value_counts().to_dict()
        n_fa = int((cdf[f"{tag}_verdict"] != "OK").sum())
        n_rej = int((cdf[f"{tag}_verdict"] == "REJECT").sum())
        rcnt = cdf[f"{tag}_route"].value_counts().to_dict()
        print(
            f"  [{tag}] TOTAL={cdf[f'{tag}_total'].mean():.3f} | verdicts={vcnt} | "
            f"false_alarm={n_fa}/{len(cdf)} ({100*n_fa/len(cdf):.1f}%) | REJECT={n_rej}/{len(cdf)} | "
            f"routes={rcnt} | mean_sec={cdf[f'{tag}_sec'].mean():.2f}s",
            flush=True,
        )
    diff_clean = cdf[cdf["v2_route"] != cdf["v1_route"]]
    if len(diff_clean) > 0:
        print(f"  Cases where v2 route != v1 route on clean69 ({len(diff_clean)}):", flush=True)
        for r in diff_clean.itertuples(index=False):
            print(
                f"    {r.case_id}: v2=({r.v2_route}, {r.v2_verdict}, {r.v2_total:.2f}) vs "
                f"v1=({r.v1_route}, {r.v1_verdict}, {r.v1_total:.2f}) | {r.v2_reason}",
                flush=True,
            )

    # 3. 12 Cases x 10 Conditions Matrix
    mat_csv = out_dir / "matrix12_v1_v2.csv"
    mat_partial = out_dir / "matrix12_partial.csv"
    mat_rows: list[dict[str, Any]] = []
    done_mat: set[str] = set()
    if args.resume and mat_partial.is_file():
        mdf_prev = pd.read_csv(mat_partial)
        cnt = mdf_prev.groupby("case_id").size()
        done_mat = {str(c) for c, n_r in cnt.items() if int(n_r) == len(CONDITIONS_10)}
        if done_mat:
            mat_rows = mdf_prev[mdf_prev["case_id"].isin(done_mat)].to_dict(orient="records")
            print(f"[Matrix12] Resuming from {len(done_mat)}/{len(cids_12)} cases", flush=True)

    t_m0 = time.perf_counter()
    for idx_c, cid in enumerate(cids_12, 1):
        if cid in done_mat:
            continue
        tc0 = time.perf_counter()
        raw_arr, hdr = load_raw_case_any(args.data_root, cid)
        vc = load_case(args.pack_root, cid, split="train", load_seg=True)
        gt_crop = vc["seg"]
        c0_gt = tuple(int(v) for v in vc["meta"]["crop_start"])
        c1_gt = tuple(int(v) for v in vc["meta"]["crop_end"])

        for cond_id, fn_name, kw in CONDITIONS_10:
            seed = SEED if cond_id == "clean" else (SEED + int(orig_map[cid]))
            c_arr = _apply_corr(raw_arr, fn_name, kw, seed)
            res = _eval_one_pair(c_arr, hdr, gt_crop, c0_gt, c1_gt, bundle, ref2_tuple, dev)
            mat_rows.append({"case_id": cid, "orig_cidx": int(orig_map[cid]), "condition": cond_id, **res})

        pd.DataFrame(mat_rows).to_csv(mat_partial, index=False)
        print(f"  [Matrix12] {idx_c}/{len(cids_12)} {cid} done in {time.perf_counter() - tc0:.1f}s (elapsed {time.perf_counter() - t_m0:.1f}s)", flush=True)

    mdf = pd.DataFrame(mat_rows)
    mdf.to_csv(mat_csv, index=False)

    # Summary Table
    sum_rows: list[dict[str, Any]] = []
    for cond_id, _, _ in CONDITIONS_10:
        sub = mdf[mdf["condition"] == cond_id]
        sum_rows.append({
            "condition": cond_id,
            "n": len(sub),
            "v1_total": round(float(sub["v1_total"].mean()), 2),
            "v2_total": round(float(sub["v2_total"].mean()), 2),
            "delta_tot": round(float(sub["v2_total"].mean() - sub["v1_total"].mean()), 2),
            "v1_OK": int((sub["v1_verdict"] == "OK").sum()),
            "v1_REV": int((sub["v1_verdict"] == "REVIEW").sum()),
            "v1_REJ": int((sub["v1_verdict"] == "REJECT").sum()),
            "v2_OK": int((sub["v2_verdict"] == "OK").sum()),
            "v2_REV": int((sub["v2_verdict"] == "REVIEW").sum()),
            "v2_REJ": int((sub["v2_verdict"] == "REJECT").sum()),
            "v2_ood_info_only": int(sub["v2_ood_info_only"].sum()),
            "repair_cnt": int(sub["repair_applied"].sum()),
            "v1_sec": round(float(sub["v1_sec"].mean()), 2),
            "v2_sec": round(float(sub["v2_sec"].mean()), 2),
            "v2_routes": "|".join(sorted(sub["v2_route"].unique())),
        })
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "matrix12_summary.csv", index=False)

    md_lines = [
        f"# Guard + Router v2 vs v1 Evaluation (`n={len(cids_12)}` cases x {len(CONDITIONS_10)} conditions, `tta=none`)",
        f"- Clean val69 (`n={len(cdf)}`): `v2` TOTAL=`{cdf['v2_total'].mean():.3f}`, FA=`{(cdf['v2_verdict']!='OK').sum()}/{len(cdf)}` ({100*(cdf['v2_verdict']!='OK').mean():.1f}%), REJ=`{(cdf['v2_verdict']=='REJECT').sum()}/{len(cdf)}`, mean_sec=`{cdf['v2_sec'].mean():.2f}s`",
        f"- Clean val69 (`n={len(cdf)}`): `v1` TOTAL=`{cdf['v1_total'].mean():.3f}`, FA=`{(cdf['v1_verdict']!='OK').sum()}/{len(cdf)}` ({100*(cdf['v1_verdict']!='OK').mean():.1f}%), REJ=`{(cdf['v1_verdict']=='REJECT').sum()}/{len(cdf)}`, mean_sec=`{cdf['v1_sec'].mean():.2f}s`",
        "",
        "| Condition | v1 TOT | v2 TOT | Delta | v1 (OK/REV/REJ) | v2 (OK/REV/REJ) | Repair | v1 sec | v2 sec | v2 Routes |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]
    for r in sdf.itertuples(index=False):
        md_lines.append(
            f"| `{r.condition}` | {r.v1_total:.2f} | {r.v2_total:.2f} | {r.delta_tot:+.2f} | "
            f"{r.v1_OK}/{r.v1_REV}/{r.v1_REJ} | {r.v2_OK}/{r.v2_REV}/{r.v2_REJ} | "
            f"{r.repair_cnt}/{r.n} | {r.v1_sec:.1f}s | {r.v2_sec:.1f}s | `{r.v2_routes}` |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines), flush=True)
    print(f"\nALL DONE in {time.perf_counter() - t0_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
