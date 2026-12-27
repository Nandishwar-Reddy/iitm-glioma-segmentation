"""Benchmark and visual sanity suite for src/corrupt.py and src/triage.py."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import multiprocessing as mp
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt  # noqa: E402
from src.triage import compute_ref_stats, load_raw_case, load_ref_stats, triage_case  # noqa: E402

SEED = 42

CORRUPTION_SPECS: list[tuple[str, str, str, dict[str, Any]]] = [
    ("drop_modality", "mild", "drop t1n (idx=0)", {"idx": 0}),
    ("drop_modality", "moderate", "drop t2f (idx=3)", {"idx": 3}),
    ("drop_modality", "severe", "drop t1c (idx=1)", {"idx": 1}),

    ("flat_modality", "mild", "flat t1n (idx=0)", {"idx": 0}),
    ("flat_modality", "moderate", "flat t2f (idx=3)", {"idx": 3}),
    ("flat_modality", "severe", "flat t1c (idx=1)", {"idx": 1}),

    ("gaussian_blur", "mild", "sigma=1.0mm (all)", {"sigma": 1.0, "idx": None}),
    ("gaussian_blur", "moderate", "sigma=1.8mm (all)", {"sigma": 1.8, "idx": None}),
    ("gaussian_blur", "severe", "sigma=3.0mm (all)", {"sigma": 3.0, "idx": None}),

    ("motion_ghost", "mild", "strength=0.12 (t1c)", {"idx": 1, "strength": 0.12}),
    ("motion_ghost", "moderate", "strength=0.25 (t1c)", {"idx": 1, "strength": 0.25}),
    ("motion_ghost", "severe", "strength=0.45 (t1c)", {"idx": 1, "strength": 0.45}),

    ("bias_field", "mild", "strength=0.15 (t1c)", {"idx": 1, "strength": 0.15}),
    ("bias_field", "moderate", "strength=0.28 (t1c)", {"idx": 1, "strength": 0.28}),
    ("bias_field", "severe", "strength=0.40 (t1c)", {"idx": 1, "strength": 0.40}),

    ("noise", "mild", "snr=25 (t1c)", {"idx": 1, "snr": 25.0}),
    ("noise", "moderate", "snr=12 (t1c)", {"idx": 1, "snr": 12.0}),
    ("noise", "severe", "snr=5 (t1c)", {"idx": 1, "snr": 5.0}),

    ("intensity_rescale", "mild", "scale=2.5, gamma=1.35 (t1c)", {"idx": 1, "scale": 2.5, "shift": 0.0, "gamma": 1.35}),
    ("intensity_rescale", "moderate", "scale=50, shift=-10, gamma=1.5 (t1c)", {"idx": 1, "scale": 50.0, "shift": -10.0, "gamma": 1.5}),
    ("intensity_rescale", "severe", "scale=0.005, gamma=2.0 (t1c)", {"idx": 1, "scale": 0.005, "shift": 0.0, "gamma": 2.0}),

    ("skull_residue", "mild", "thick=3mm, strength=0.6", {"idx": None, "thickness_mm": 3, "strength": 0.6}),
    ("skull_residue", "moderate", "thick=5mm, strength=0.9", {"idx": None, "thickness_mm": 5, "strength": 0.9}),
    ("skull_residue", "severe", "thick=8mm, strength=1.2", {"idx": None, "thickness_mm": 8, "strength": 1.2}),

    ("misalign", "mild", "shift=(1.5,0,0) rot=(0,0,2.5) (t1c)", {"idx": 1, "shift_mm": (1.5, 0.0, 0.0), "rot_deg": (0.0, 0.0, 2.5)}),
    ("misalign", "moderate", "shift=(3.5,-2,1) rot=(0,0,6) (t1c)", {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}),
    ("misalign", "severe", "shift=(7,-5,3) rot=(4,-3,12) (t1c)", {"idx": 1, "shift_mm": (7.0, -5.0, 3.0), "rot_deg": (4.0, -3.0, 12.0)}),

    ("swap_modalities", "mild", "swap t1n<->t1c (0,1)", {"i": 0, "j": 1}),
    ("swap_modalities", "moderate", "swap t1n<->t2w (0,2)", {"i": 0, "j": 2}),
    ("swap_modalities", "severe", "swap t1c<->t2f (1,3)", {"i": 1, "j": 3}),

    ("wrong_orientation", "mild", "flip_lr (no header update)", {"mode": "flip_lr"}),
    ("wrong_orientation", "moderate", "flip_ap (no header update)", {"mode": "flip_ap"}),
    ("wrong_orientation", "severe", "transpose_hw (no header update)", {"mode": "transpose_hw"}),

    ("low_resolution", "mild", "factor=2.0 along Z", {"factor": 2.0, "axis": 2, "idx": None}),
    ("low_resolution", "moderate", "factor=3.5 along Z", {"factor": 3.5, "axis": 2, "idx": None}),
    ("low_resolution", "severe", "factor=6.0 along Z", {"factor": 6.0, "axis": 2, "idx": None}),

    ("lesion_insert", "mild", "t2f_hyper r=8mm", {"kind": "t2f_hyper", "radius_mm": 8.0}),
    ("lesion_insert", "moderate", "t1c_ring r=12mm", {"kind": "t1c_ring", "radius_mm": 12.0}),
    ("lesion_insert", "severe", "cavity_all r=16mm", {"kind": "cavity_all", "radius_mm": 16.0}),
]


def _apply_corruption(fn_name: str, arr: np.ndarray, kwargs: dict[str, Any], seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    fn = getattr(corrupt, fn_name)
    return fn(arr, seed=seed, **kwargs)


def _clean_worker(task: tuple[str, str, str]) -> dict[str, Any]:
    data_root, cid, ref_path = task
    try:
        ref_stats, prior_4mm, tmpl_4mm = load_ref_stats(ref_path)
        arr, hdr = load_raw_case(data_root, cid, split="train")
        res = triage_case(arr, header_info=hdr, ref_stats=ref_stats, atlas_prior_4mm=prior_4mm, atlas_tmpl_4mm=tmpl_4mm)
        return {
            "ok": True,
            "case_id": cid,
            "verdict": res["verdict"],
            "n_fail": res["n_fail"],
            "n_warn": res["n_warn"],
            "reasons": res["reasons"],
            "elapsed_sec": res["elapsed_sec"],
        }
    except Exception as exc:
        return {"ok": False, "case_id": cid, "error": f"{exc}\n{traceback.format_exc()}"}


def _corrupt_case_worker(task: tuple[str, str, str, int]) -> dict[str, Any]:
    data_root, cid, ref_path, case_seed = task
    try:
        ref_stats, prior_4mm, tmpl_4mm = load_ref_stats(ref_path)
        arr, hdr = load_raw_case(data_root, cid, split="train")
        records: list[dict[str, Any]] = []
        for idx, (cname, sev, desc, kwargs) in enumerate(CORRUPTION_SPECS):
            c_arr, info = _apply_corruption(cname, arr, kwargs, seed=case_seed + idx)
            res = triage_case(
                c_arr,
                header_info=hdr,
                ref_stats=ref_stats,
                atlas_prior_4mm=prior_4mm,
                atlas_tmpl_4mm=tmpl_4mm,
            )
            top_check = res["reasons"][0].split(":", 1)[0].split("] ", 1)[-1] if res["reasons"] else "NONE"
            fired_checks = [r.split(":", 1)[0].split("] ", 1)[-1] for r in res["reasons"]]
            records.append(
                {
                    "case_id": cid,
                    "corruption": cname,
                    "severity": sev,
                    "spec": desc,
                    "detected": bool(res["verdict"] != "OK"),
                    "verdict": res["verdict"],
                    "top_check": top_check,
                    "fired_checks": "|".join(fired_checks),
                    "elapsed_sec": res["elapsed_sec"],
                }
            )
        return {"ok": True, "case_id": cid, "records": records}
    except Exception as exc:
        return {"ok": False, "case_id": cid, "error": f"{exc}\n{traceback.format_exc()}"}


def _save_montages(data_root: str, cid: str, viz_dir: Path, ref_path: Path) -> list[str]:
    viz_dir.mkdir(parents=True, exist_ok=True)
    ref_stats, prior_4mm, tmpl_4mm = load_ref_stats(ref_path)
    arr, hdr = load_raw_case(data_root, cid, split="train")

    # Pick moderate (or severe) representative for each of the 13 corruptions
    by_name: dict[str, tuple[str, dict[str, Any]]] = {}
    for cname, sev, desc, kw in CORRUPTION_SPECS:
        if sev == "moderate":
            by_name[cname] = (desc, kw)

    saved: list[str] = []
    for idx, (cname, (desc, kw)) in enumerate(by_name.items()):
        c_arr, info = _apply_corruption(cname, arr, kw, seed=SEED + idx)
        res = triage_case(c_arr, header_info=hdr, ref_stats=ref_stats, atlas_prior_4mm=prior_4mm, atlas_tmpl_4mm=tmpl_4mm)

        z = arr.shape[3] // 2
        if cname == "lesion_insert" and "center_xyz" in info:
            z = int(info["center_xyz"][2])

        fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.5), dpi=120)
        panels = [
            (0, 0, arr[1, :, :, z], f"Clean {cid} T1c (z={z})"),
            (0, 1, c_arr[1, :, :, z], f"Corrupted T1c ({desc})"),
            (1, 0, arr[3, :, :, z], f"Clean {cid} T2-FLAIR (z={z})"),
            (1, 1, c_arr[3, :, :, z], f"Corrupted T2-FLAIR ({res['verdict']})"),
        ]
        for r_i, c_i, slc, title in panels:
            ax = axes[r_i, c_i]
            nz = slc[slc != 0]
            vmax = float(np.percentile(nz, 99.5)) if nz.size > 0 else 1.0
            vmin = float(np.percentile(nz, 0.5)) if nz.size > 0 else 0.0
            if vmax <= vmin:
                vmax = vmin + 1.0
            ax.imshow(np.rot90(slc), cmap="gray", vmin=vmin, vmax=vmax)
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        top_msg = res["reasons"][0] if res["reasons"] else "No alerts (OK)"
        fig.suptitle(f"{cname} [moderate] -> {res['verdict']}\n{top_msg[:110]}", fontsize=11)
        fig.tight_layout()
        out_png = viz_dir / f"{cname}.png"
        fig.savefig(out_png)
        plt.close(fig)
        saved.append(str(out_png))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MRI corruption simulator & triage inspector.")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--split-json", default="pack/split_v1.json")
    parser.add_argument("--out-dir", default="runs/triage")
    parser.add_argument("--n-workers", type=int, default=4)
    parser.add_argument("--reuse-ref", action="store_true")
    args = parser.parse_args()

    t_start = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "ref_stats.json"

    with open(args.split_json, "r", encoding="utf-8") as f:
        split = json.load(f)
    train_all = sorted(split["train"])
    val_all = sorted(split["val"])

    rng = np.random.default_rng(SEED)
    perm_tr = rng.permutation(len(train_all))
    ref_ids = [train_all[i] for i in perm_tr[:100]]
    clean_fa_ids = [train_all[i] for i in perm_tr[100:200]]

    perm_va = rng.permutation(len(val_all))
    val_bench_ids = [val_all[i] for i in perm_va[:30]]

    assert set(ref_ids).isdisjoint(set(clean_fa_ids))
    assert len(ref_ids) == 100 and len(clean_fa_ids) == 100 and len(val_bench_ids) == 30

    if not (args.reuse_ref and ref_path.is_file()):
        print("=== 1. Computing ref_stats.json on 100 random train cases (seed 42) ===", flush=True)
        compute_ref_stats(
            case_ids=ref_ids,
            data_root=args.data_root,
            out_dir=out_dir,
            audit_csv="recon/audit/audit_case_table.csv",
            n_workers=max(1, args.n_workers),
        )
    else:
        print(f"Reusing existing {ref_path}", flush=True)

    # 2. Clean false-alarm rate on 100 OTHER clean train cases
    print("\n=== 2. Evaluating clean false-alarm rate on 100 OTHER train cases ===", flush=True)
    fa_tasks = [(args.data_root, cid, str(ref_path)) for cid in clean_fa_ids]
    with mp.Pool(processes=max(1, args.n_workers), maxtasksperchild=15) as pool:
        fa_outs = list(pool.imap_unordered(_clean_worker, fa_tasks))

    fa_fails = [x for x in fa_outs if not x["ok"]]
    if fa_fails:
        raise RuntimeError(f"Clean FA evaluation failed on {len(fa_fails)} cases: {fa_fails[:2]}")

    df_fa = pd.DataFrame(fa_outs).sort_values("case_id").reset_index(drop=True)
    df_fa.to_csv(out_dir / "clean_false_alarms.csv", index=False)
    n_non_ok = int((df_fa["verdict"] != "OK").sum())
    n_review = int((df_fa["verdict"] == "REVIEW").sum())
    n_reject = int((df_fa["verdict"] == "REJECT").sum())
    fa_rate = float(n_non_ok) / float(len(df_fa))
    mean_clean_sec = float(df_fa["elapsed_sec"].mean())
    max_clean_sec = float(df_fa["elapsed_sec"].max())
    print(
        f"Clean FA Rate: {n_non_ok}/{len(df_fa)} ({100.0 * fa_rate:.1f}%) non-OK "
        f"[REVIEW={n_review}, REJECT={n_reject}] | target <= 10.0% | "
        f"triage time: mean={mean_clean_sec:.2f}s/case, max={max_clean_sec:.2f}s/case",
        flush=True,
    )
    if n_non_ok > 0:
        print("Flagged clean cases & reasons:", flush=True)
        for r in df_fa[df_fa["verdict"] != "OK"].itertuples(index=False):
            print(f"  {r.case_id} ({r.verdict}): {r.reasons[:2]}", flush=True)

    # 3. Benchmark 30 clean val cases x 13 corruptions x 3 severities
    print(f"\n=== 3. Running corruption benchmark: 30 val cases x {len(CORRUPTION_SPECS)} specs ===", flush=True)
    t_b0 = time.perf_counter()
    c_tasks = [(args.data_root, cid, str(ref_path), SEED + 1000 * i) for i, cid in enumerate(val_bench_ids)]
    with mp.Pool(processes=max(1, args.n_workers), maxtasksperchild=5) as pool:
        c_outs = list(pool.imap_unordered(_corrupt_case_worker, c_tasks))

    c_fails = [x for x in c_outs if not x["ok"]]
    if c_fails:
        raise RuntimeError(f"Corruption benchmark failed on {len(c_fails)} cases: {c_fails[:2]}")

    all_rec: list[dict[str, Any]] = []
    for o in c_outs:
        all_rec.extend(o["records"])
    df_rec = pd.DataFrame(all_rec)
    df_rec.to_csv(out_dir / "detection_raw.csv", index=False)

    # Aggregate detection table (preserve spec order)
    tbl_rows: list[dict[str, Any]] = []
    for cname, sev, desc, _ in CORRUPTION_SPECS:
        sub = df_rec[(df_rec["corruption"] == cname) & (df_rec["severity"] == sev)]
        det_n = int(sub["detected"].sum())
        n_tot = len(sub)
        rate = float(det_n) / float(n_tot)
        rej_n = int((sub["verdict"] == "REJECT").sum())
        rev_n = int((sub["verdict"] == "REVIEW").sum())
        fired = [x for x in sub[sub["detected"]]["top_check"].tolist() if x != "NONE"]
        top_ctr = Counter(fired).most_common(3)
        top_str = ", ".join(f"{k}({v})" for k, v in top_ctr) if top_ctr else "NONE"
        tbl_rows.append(
            {
                "corruption": cname,
                "severity": sev,
                "spec": desc,
                "n_cases": n_tot,
                "detected_n": det_n,
                "detection_rate": round(rate, 4),
                "reject_n": rej_n,
                "review_n": rev_n,
                "top_fired_checks": top_str,
                "mean_triage_sec": round(float(sub["elapsed_sec"].mean()), 3),
            }
        )

    df_tbl = pd.DataFrame(tbl_rows)
    df_tbl.to_csv(out_dir / "detection_table.csv", index=False)

    md_lines = [
        "# Triage Detection Benchmark (30 val cases x 13 corruptions x 3 severities)",
        "",
        f"- **Clean false-alarm rate (`n=100` held-out train)**: `{n_non_ok}/100 ({100.0 * fa_rate:.1f}%)` (`REVIEW={n_review}`, `REJECT={n_reject}`)",
        f"- **Clean triage timing**: mean `{mean_clean_sec:.2f}s/case`, max `{max_clean_sec:.2f}s/case` (target `< 20s`)",
        f"- **Benchmark wall time**: `{time.perf_counter() - t_b0:.1f}s`",
        "",
        "| Corruption | Severity | Spec | Detected | Rate | REJECT / REVIEW | Top Fired Checks |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in df_tbl.itertuples(index=False):
        md_lines.append(
            f"| `{r.corruption}` | {r.severity} | {r.spec} | {r.detected_n}/{r.n_cases} | "
            f"{100.0 * r.detection_rate:.1f}% | {r.reject_n} / {r.review_n} | {r.top_fired_checks} |"
        )
    undetected = df_tbl[df_tbl["detection_rate"] < 0.50]
    md_lines.append("")
    md_lines.append("## Undetected / Low-Detection Corruptions (< 50% detection)")
    if len(undetected) == 0:
        md_lines.append("- None (all >= 50%).")
    else:
        for r in undetected.itertuples(index=False):
            md_lines.append(f"- `{r.corruption}` ({r.severity}: {r.spec}): `{100.0 * r.detection_rate:.1f}%`")

    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "detection_table.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)

    # 4. Save visualization montages (1 per corruption type)
    viz_dir = out_dir / "viz"
    saved_viz = _save_montages(args.data_root, val_bench_ids[0], viz_dir, ref_path)
    print(f"Saved {len(saved_viz)} montages for {val_bench_ids[0]} -> {viz_dir}", flush=True)
    print(f"Total benchmark elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
