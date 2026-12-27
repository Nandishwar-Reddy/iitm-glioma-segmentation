#!/usr/bin/env python3
"""Part 4 end-to-end evaluation: run_case2 (--repair + router + guard) vs old pipeline (big+gc) on 12 cases x 13 conditions."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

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
from src.guard import DEFAULT_POSTPROC  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.repair import MODALITIES, load_raw_case_any, load_repair_bundle  # noqa: E402
from src.run_case2 import run_case2_pipeline  # noqa: E402
from src.triage2 import load_ref_stats2  # noqa: E402

SEED = 42

E2E_SPECS: list[tuple[str, str, str, str, dict[str, Any]]] = [
    ("clean", "clean", "clean", "none", {}),
    ("drop_t1c", "single", "drop_t1c", "drop_modality", {"idx": 1}),
    ("drop_t2f", "single", "drop_t2f", "drop_modality", {"idx": 3}),
    ("swap_t1n_t1c", "mild", "swap_modalities", "swap_modalities", {"i": 0, "j": 1}),
    ("swap_t1n_t2w", "moderate", "swap_modalities", "swap_modalities", {"i": 0, "j": 2}),
    ("swap_t1c_t2f", "severe", "swap_modalities", "swap_modalities", {"i": 1, "j": 3}),
    ("misalign_mild", "mild", "misalign", "misalign", {"idx": 1, "shift_mm": (1.5, 0.0, 0.0), "rot_deg": (0.0, 0.0, 2.5)}),
    ("misalign_mod", "moderate", "misalign", "misalign", {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}),
    ("misalign_sev", "severe", "misalign", "misalign", {"idx": 1, "shift_mm": (7.0, -5.0, 3.0), "rot_deg": (4.0, -3.0, 12.0)}),
    ("flip_ap", "moderate", "wrong_orientation", "wrong_orientation", {"mode": "flip_ap"}),
    ("flip_lr", "mild", "wrong_orientation", "wrong_orientation", {"mode": "flip_lr"}),
    ("motion_ghost2_mod", "moderate", "motion_ghost2", "motion_ghost2", {"idx": 1, "strength": 0.25, "variant": "kspace_ghost"}),
    ("blur_mod", "moderate", "gaussian_blur", "gaussian_blur", {"sigma": 1.8, "idx": None}),
]


def _apply_spec(arr: np.ndarray, fn_name: str, kw: dict[str, Any], seed: int) -> np.ndarray:
    if fn_name == "none":
        return arr.copy()
    if fn_name == "motion_ghost2":
        return corrupt2.motion_ghost2(arr, seed=seed, **kw)[0]
    fn = getattr(corrupt, fn_name)
    return fn(arr, seed=seed, **kw)[0]


def _write_temp_nifti_case(cid: str, arr: np.ndarray, data_root: str, out_dir: Path) -> Path:
    cdir = out_dir / cid
    cdir.mkdir(parents=True, exist_ok=True)
    for idx, m in enumerate(MODALITIES):
        ref = nib.load(str(Path(data_root) / "train" / cid / f"{cid}_{m}.nii.gz"))
        hdr = ref.header.copy()
        hdr.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(arr[idx].astype(np.float32), ref.affine, header=hdr), str(cdir / f"{cid}_{m}.nii.gz"))
    return cdir


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end Part 4 benchmark for run_case2 --repair.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--pack-root", default="pack")
    parser.add_argument("--out-dir", default="runs/repair/e2e")
    parser.add_argument("--n-cases", type=int, default=12)
    parser.add_argument("--dry-one", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Select exact same 12 stratified cases as bench_robust1_impact.py
    r1_imp = pd.read_csv("runs/robust1_eval/robust1_impact_cases.csv")
    cids = sorted(r1_imp["case_id"].unique().tolist())[: args.n_cases]
    orig_map = dict(zip(r1_imp["case_id"], r1_imp["orig_cidx"]))
    if args.dry_one:
        cids = cids[:1]

    # Load cached old guard results for identical (case_id, old_corr, old_sev) comparison
    old_clean_df = pd.read_csv("runs/guard/part3_guard_val69.csv")
    old_imp_df = pd.read_csv("runs/guard/part3_guard_impact_cases.csv")
    old_val_scores = pd.read_csv("runs/impact/impact_cases.csv")

    old_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in old_imp_df.itertuples(index=False):
        old_lookup[(r.case_id, r.corruption, r.severity)] = {"verdict": r.verdict, "drop_vs_clean": float(r.drop_vs_clean)}
    old_score_map = {
        (r.case_id, r.corruption, r.severity): float(r.total_points)
        for r in old_val_scores.itertuples(index=False)
    }
    old_clean_v = {r.case_id: r.verdict for r in old_clean_df.itertuples(index=False)}

    bundle = load_repair_bundle("runs/repair/repair_bundle.pkl")
    ref2_tuple = load_ref_stats2("runs/impact/ref_stats2.json")

    partial_csv = out_dir / "e2e_partial.csv"
    rows: list[dict[str, Any]] = []
    done_cids: set[str] = set()
    if args.resume and not args.dry_one and partial_csv.exists():
        prev = pd.read_csv(partial_csv)
        cnt = prev.groupby("case_id").size()
        done_cids = {str(cid) for cid, n_r in cnt.items() if int(n_r) == len(E2E_SPECS)}
        if done_cids:
            rows = prev[prev["case_id"].isin(done_cids)].to_dict(orient="records")
            print(f"Resuming: loaded {len(done_cids)} cases ({len(rows)} rows)", flush=True)

    print(f"Running E2E Part 4 benchmark on {len(cids)} cases x {len(E2E_SPECS)} conditions (tta=none)...", flush=True)

    for idx_c, cid in enumerate(cids, 1):
        if cid in done_cids:
            continue
        tc0 = time.perf_counter()
        oc = int(orig_map[cid])
        raw_arr, hdr = load_raw_case_any(args.data_root, cid)
        vc = load_case(args.pack_root, cid, split="train", load_seg=True)
        gt_crop = vc["seg"]
        c0_gt = tuple(int(v) for v in vc["meta"]["crop_start"])
        c1_gt = tuple(int(v) for v in vc["meta"]["crop_end"])

        clean_new_tot = None
        for cname, old_sev, old_corr, fn_name, kw in E2E_SPECS:
            seed = SEED + oc if cname != "clean" else SEED
            c_arr = _apply_spec(raw_arr, fn_name, kw, seed=seed)
            res = run_case2_pipeline(
                raw_arr=c_arr,
                header_info=hdr,
                repair=True,
                ckpts=None,
                tta="none",
                postproc_params=DEFAULT_POSTPROC,
                bundle=bundle,
                ref2_tuple=ref2_tuple,
                device=dev,
            )
            pred = res["prediction"]
            if pred is not None:
                full_p = np.zeros((240, 240, 155), dtype=np.uint8)
                x0, y0, z0 = pred["crop_start"]
                x1, y1, z1 = pred["crop_end"]
                full_p[x0:x1, y0:y1, z0:z1] = pred["labels_crop"]
                p_at_gt = full_p[c0_gt[0]:c1_gt[0], c0_gt[1]:c1_gt[1], c0_gt[2]:c1_gt[2]]
                sc = score_case(p_at_gt, gt_crop)
                new_tot = float(sc["total_points"])
            else:
                new_tot = 0.0

            if cname == "clean":
                clean_new_tot = new_tot

            old_tot = old_score_map.get((cid, old_corr, old_sev), float("nan"))
            if cname == "clean":
                old_v = old_clean_v.get(cid, "OK")
                old_drop = 0.0
            else:
                old_g = old_lookup.get((cid, old_corr, old_sev), {"verdict": "UNK", "drop_vs_clean": 0.0})
                old_v = old_g["verdict"]
                old_drop = old_g["drop_vs_clean"]

            assert clean_new_tot is not None
            new_drop = float(clean_new_tot - new_tot)
            # Compare harmful-but-OK against each pipeline's own clean baseline (drop >= 3.0)
            new_harm = bool(cname != "clean" and new_drop >= 3.0)
            old_harm = bool(cname != "clean" and old_drop >= 3.0)
            rows.append({
                "case_id": cid,
                "cond": cname,
                "old_tot": round(old_tot, 4),
                "old_drop": round(old_drop, 4),
                "old_verdict": old_v,
                "old_harmful": old_harm,
                "old_hok": bool(old_harm and old_v == "OK"),
                "new_tot": round(new_tot, 4),
                "new_drop": round(new_drop, 4),
                "new_verdict": res["verdict"],
                "new_harmful": new_harm,
                "new_hok": bool(new_harm and res["verdict"] == "OK"),
                "route_n_ckpts": len(res["routing"]["ckpts"]),
                "route_reason": res["routing"]["reason"],
                "repair_applied": bool(res["repair"]["any_applied"]),
                "repair_actions": " | ".join(res["repair"]["actions"]),
                "rel_WT": res["region_reliability"]["WT"],
                "rel_TC": res["region_reliability"]["TC"],
                "rel_ET": res["region_reliability"]["ET"],
                "wall_sec": float(res["timing"]["end_to_end_sec"]),
                "repair_sec": float(res["timing"]["repair_sec"]),
                "infer_sec": float(res["timing"]["infer_sec"]),
            })

        pd.DataFrame(rows).to_csv(partial_csv, index=False)
        print(f"[{idx_c}/{len(cids)}] {cid} done in {time.perf_counter() - tc0:.1f}s | mean wall/cond={np.mean([r['wall_sec'] for r in rows[-len(E2E_SPECS):]]):.2f}s", flush=True)
        if args.dry_one:
            est_12 = (time.perf_counter() - tc0) * 12.0 / 60.0
            print(f"--dry-one done: 1 case={time.perf_counter() - tc0:.1f}s -> est 12 cases={est_12:.1f} min", flush=True)
            return

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "e2e_cases.csv", index=False)

    sum_rows = []
    for cname, _, _, _, _ in E2E_SPECS:
        g = df[df["cond"] == cname]
        oh = int(g["old_harmful"].sum())
        ohok = int(g["old_hok"].sum())
        nh = int(g["new_harmful"].sum())
        nhok = int(g["new_hok"].sum())
        sum_rows.append({
            "cond": cname,
            "n": len(g),
            "old_mean_TOT": round(float(g["old_tot"].mean()), 2),
            "new_mean_TOT": round(float(g["new_tot"].mean()), 2),
            "delta_TOT": round(float(g["new_tot"].mean() - g["old_tot"].mean()), 2),
            "old_OK": int((g["old_verdict"] == "OK").sum()),
            "old_REV": int((g["old_verdict"] == "REVIEW").sum()),
            "old_REJ": int((g["old_verdict"] == "REJECT").sum()),
            "old_harm": oh,
            "old_hok": ohok,
            "new_OK": int((g["new_verdict"] == "OK").sum()),
            "new_REV": int((g["new_verdict"] == "REVIEW").sum()),
            "new_REJ": int((g["new_verdict"] == "REJECT").sum()),
            "new_harm": nh,
            "new_hok": nhok,
            "repair_rate": round(float(g["repair_applied"].mean()), 2),
            "mean_sec": round(float(g["wall_sec"].mean()), 2),
        })

    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "e2e_summary.csv", index=False)
    md = [
        f"# Part 4 E2E Comparison (`n={len(cids)}` cases x {len(E2E_SPECS)} conditions, `tta=none`)",
        f"- Mean wall time per case-condition: `{df['wall_sec'].mean():.2f}s` (max `{df['wall_sec'].max():.2f}s`, < 90s target)",
        f"- Overall Harmful-but-OK (old `run_case` big+gc): `{int(df['old_hok'].sum())}/{int(df['old_harmful'].sum())}` ({100*df['old_hok'].sum()/max(df['old_harmful'].sum(),1):.1f}%)",
        f"- Overall Harmful-but-OK (new `run_case2 --repair`): `{int(df['new_hok'].sum())}/{int(df['new_harmful'].sum())}` ({100*df['new_hok'].sum()/max(df['new_harmful'].sum(),1):.1f}%)",
        "",
        "| Condition | Old TOT | New TOT | Delta | Old (OK/REV/REJ) | New (OK/REV/REJ) | Old HoK | New HoK | Repair | Sec |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
    ]
    for r in sdf.itertuples(index=False):
        md.append(
            f"| `{r.cond}` | {r.old_mean_TOT:.2f} | {r.new_mean_TOT:.2f} | {r.delta_TOT:+.2f} | "
            f"{r.old_OK}/{r.old_REV}/{r.old_REJ} | {r.new_OK}/{r.new_REV}/{r.new_REJ} | "
            f"{r.old_hok}/{r.old_harm} | {r.new_hok}/{r.new_harm} | {100*r.repair_rate:.0f}% | {r.mean_sec:.1f}s |"
        )
    (out_dir / "e2e_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)

    # Also test actual CLI subprocess invocation on 3 temp NIfTI cases (clean, swap, drop_t1c)
    cli_tmp = out_dir / "cli_tmp_inputs"
    cid0 = cids[0]
    arr0, _ = load_raw_case_any(args.data_root, cid0)
    cdir_cl = _write_temp_nifti_case(cid0, arr0, args.data_root, cli_tmp / "clean")
    cdir_sw = _write_temp_nifti_case(cid0, corrupt.swap_modalities(arr0, 0, 2, seed=42)[0], args.data_root, cli_tmp / "swap02")
    cdir_dr = _write_temp_nifti_case(cid0, corrupt.drop_modality(arr0, 1, seed=42)[0], args.data_root, cli_tmp / "drop_t1c")
    for tag, cd in [("clean", cdir_cl), ("swap02", cdir_sw), ("drop_t1c", cdir_dr)]:
        od = out_dir / f"cli_out_{tag}"
        cmd = [sys.executable, "src/run_case2.py", "--case-dir", str(cd), "--out-dir", str(od), "--repair", "--tta", "none"]
        cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(f"[CLI {tag}] {cp.stdout.strip()}", flush=True)


if __name__ == "__main__":
    main()
