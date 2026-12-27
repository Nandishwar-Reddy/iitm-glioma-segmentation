#!/usr/bin/env python3
"""Part 2 & 3 Rehearsal: Build 40-case ./mock_finals/, run batch_run + 15m adapt + re-eval + recall audit."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt, corrupt2  # noqa: E402
from src.repair import MODALITIES, load_raw_case_any  # noqa: E402

SEED = 42


def _hash_5_pack_files() -> dict[str, tuple[int, str]]:
    files = [
        "pack/train/R2-0001.npz",
        "pack/train/R2-0002.npz",
        "pack/train/R2-0003.npz",
        "pack/test/R2-0008.npz",
        "pack/test/R2-0017.npz",
    ]
    return {fp: (os.path.getsize(fp), hashlib.sha256(open(fp, "rb").read()).hexdigest()) for fp in files}


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_mock_finals(
    mock_dir: Path = Path("mock_finals"),
    manifest_path: Path = Path("runs/mock_finals/mock_manifest.json"),
    data_root: Path = Path("participants/participants"),
) -> list[dict[str, Any]]:
    if manifest_path.is_file() and len(list(mock_dir.glob("R2-*"))) == 40:
        print(f"[MockBuild] Loaded cached 40 cases + {manifest_path}", flush=True)
        return json.loads(manifest_path.read_text(encoding="utf-8"))["cases"]

    sp = json.loads(Path("pack/split_v1.json").read_text(encoding="utf-8"))
    val69 = sorted(sp["val"])
    rng = np.random.default_rng(SEED)
    chosen_40 = sorted(rng.choice(val69, size=40, replace=False).tolist())

    # Shuffle assignment to exact problem counts summing to 40
    perm_40 = [chosen_40[int(i)] for i in rng.permutation(40)]
    specs: list[tuple[str, dict[str, Any]]] = (
        [("clean", {})] * 10
        + [("missing_t1c", {"idx": 1})] * 5
        + [("missing_t2f", {"idx": 3})] * 3
        + [
            ("motion", {"idx": 1, "strength": 0.28, "variant": "kspace_ghost"}),
            ("motion", {"idx": 3, "strength": 0.35, "variant": "kspace_ghost"}),
            ("motion", {"idx": 1, "strength": 0.40, "variant": "inplane_blur_ring"}),
            ("motion", {"idx": 2, "strength": 0.32, "variant": "kspace_ghost"}),
        ]
        + [
            ("blur", {"sigma": 1.8, "idx": None}),
            ("blur", {"sigma": 2.4, "idx": None}),
            ("blur", {"sigma": 3.0, "idx": None}),
        ]
        + [
            ("swap", {"i": 0, "j": 1}),
            ("swap", {"i": 0, "j": 2}),
            ("swap", {"i": 1, "j": 3}),
        ]
        + [
            ("flip", {"mode": "flip_ap"}),
            ("flip", {"mode": "flip_si"}),
            ("flip", {"mode": "flip_lr"}),
        ]
        + [
            ("misalign_t1c", {"idx": 1, "shift_mm": (3.5, -2.0, 1.0), "rot_deg": (0.0, 0.0, 6.0)}),
            ("misalign_t1c", {"idx": 1, "shift_mm": (-4.5, 3.0, -1.5), "rot_deg": (2.5, -2.0, 8.0)}),
            ("misalign_t1c", {"idx": 1, "shift_mm": (6.0, -4.0, 2.5), "rot_deg": (4.0, -3.0, 10.0)}),
        ]
        + [
            ("skull_residue", {"idx": None, "thickness_mm": 6, "strength": 0.9}),
            ("skull_residue", {"idx": None, "thickness_mm": 8, "strength": 1.2}),
        ]
        + [
            ("bias_noise", {"strength": 0.35, "snr": 10.0}),
            ("bias_noise", {"strength": 0.38, "snr": 9.0}),
        ]
        + [
            ("ring_lesion", {"kind": "t1c_ring", "radius_mm": 12.0}),
            ("ring_lesion", {"kind": "t1c_ring", "radius_mm": 14.0}),
        ]
    )
    assert len(specs) == 40

    mock_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []

    print("[MockBuild] Writing 40 mock_finals cases from val69...", flush=True)
    for idx_i, (cid, (ptype, pkw)) in enumerate(zip(perm_40, specs)):
        cdir = mock_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        raw_arr, _ = load_raw_case_any(data_root, cid)
        ref_t1 = nib.load(str(data_root / "train" / cid / f"{cid}_t1n.nii.gz"))
        c_seed = SEED + int(cid.split("-")[1])

        omit_mod: str | None = None
        if ptype == "clean":
            out_arr = raw_arr.copy()
        elif ptype in ("missing_t1c", "missing_t2f"):
            out_arr = raw_arr.copy()
            omit_mod = MODALITIES[int(pkw["idx"])]
        elif ptype == "motion":
            out_arr, _ = corrupt2.motion_ghost2(raw_arr, seed=c_seed, **pkw)
        elif ptype == "blur":
            out_arr, _ = corrupt.gaussian_blur(raw_arr, seed=c_seed, **pkw)
        elif ptype == "swap":
            out_arr, _ = corrupt.swap_modalities(raw_arr, seed=c_seed, **pkw)
        elif ptype == "flip":
            out_arr, _ = corrupt.wrong_orientation(raw_arr, seed=c_seed, **pkw)
        elif ptype == "misalign_t1c":
            out_arr, _ = corrupt.misalign(raw_arr, seed=c_seed, **pkw)
        elif ptype == "skull_residue":
            out_arr, _ = corrupt.skull_residue(raw_arr, seed=c_seed, **pkw)
        elif ptype == "bias_noise":
            cur, _ = corrupt.bias_field(raw_arr, idx=None, strength=pkw["strength"], seed=c_seed)
            out_arr, _ = corrupt.noise(cur, idx=None, snr=pkw["snr"], seed=c_seed + 1)
        elif ptype == "ring_lesion":
            out_arr, _ = corrupt.lesion_insert(raw_arr, seed=c_seed, **pkw)
        else:
            raise ValueError(ptype)

        hdr = ref_t1.header.copy()
        hdr.set_data_dtype(np.float32)
        for m_i, m in enumerate(MODALITIES):
            if omit_mod == m:
                continue
            nib.save(nib.Nifti1Image(out_arr[m_i].astype(np.float32), ref_t1.affine, header=hdr), str(cdir / f"{cid}_{m}.nii.gz"))

        # Copy GT seg untouched in canonical LPS
        seg_img = nib.load(str(data_root / "train" / cid / f"{cid}_seg.nii.gz"))
        nib.save(seg_img, str(cdir / f"{cid}_seg.nii.gz"))

        manifest_rows.append({"case_id": cid, "problem_type": ptype, "params": pkw, "omitted_modality": omit_mod})

    manifest_rows.sort(key=lambda r: r["case_id"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"seed": SEED, "n_cases": 40, "cases": manifest_rows}, indent=2), encoding="utf-8")
    print(f"[MockBuild] Created 40 cases in '{mock_dir}' + manifest '{manifest_path}'", flush=True)
    return manifest_rows


def _score_detection_recall(summary_csv: Path, manifest_cases: list[dict[str, Any]], out_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv)
    man = pd.DataFrame(manifest_cases)
    merged = man.merge(df, on="case_id", how="inner")
    merged.to_csv(out_dir / "mock_manifest_vs_batch.csv", index=False)

    records: list[dict[str, Any]] = []
    for ptype, sub in merged.groupby("problem_type", sort=False):
        n = len(sub)
        verdicts = sub["verdict"].value_counts().to_dict()
        missed_cases: list[str] = []

        if ptype == "clean":
            # False alarm rate: non-OK verdicts on clean scans
            ok_cnt = int((sub["verdict"] == "OK").sum())
            det_cnt = n - ok_cnt
            rep_cnt = int(sub["repair_applied"].sum())
            missed_cases = [str(r.case_id) for r in sub[sub["verdict"] != "OK"].itertuples(index=False)]
        else:
            det_flags = []
            rep_flags = []
            for r in sub.itertuples(index=False):
                miss_str = "" if pd.isna(r.missing_modalities) else str(r.missing_modalities).lower()
                tf_str = "" if pd.isna(r.triage_fails) else str(r.triage_fails).lower()
                ra_str = "" if pd.isna(r.repair_actions) else str(r.repair_actions).lower()
                rs_str = "" if pd.isna(r.reasons) else str(r.reasons).lower()
                repaired = False
                detected = (r.verdict != "OK")

                if ptype == "missing_t1c":
                    detected = detected and ("t1c" in miss_str)
                elif ptype == "missing_t2f":
                    detected = detected and ("t2f" in miss_str)
                elif ptype == "motion":
                    detected = ("motion_ghost" in tf_str or "bg_ghost" in tf_str or "pe_ghost" in tf_str or r.verdict != "OK")
                elif ptype == "blur":
                    detected = ("blur_" in tf_str or "low_resolution" in tf_str or r.verdict != "OK")
                elif ptype == "swap":
                    repaired = ("auto-corrected swap" in ra_str) or ("reordered channels" in ra_str)
                    detected = repaired or ("modality_mixup" in tf_str) or (r.verdict != "OK")
                elif ptype == "flip":
                    repaired = ("auto-corrected orientation" in ra_str) or ("lr_asymmetry" in ra_str) or ("pixel_48" in ra_str)
                    detected = repaired or ("atlas_orientation" in tf_str) or (r.verdict != "OK")
                elif ptype == "misalign_t1c":
                    repaired = ("auto-corrected misalignment" in ra_str) or ("re-aligned" in ra_str)
                    detected = repaired or ("alignment_" in tf_str) or (r.verdict != "OK")
                elif ptype == "skull_residue":
                    detected = ("skull_residue" in tf_str or "wt_border" in rs_str or r.verdict != "OK")
                elif ptype == "bias_noise":
                    detected = ("bias_" in tf_str or "noise_" in tf_str or r.verdict != "OK")
                elif ptype == "ring_lesion":
                    detected = bool(r.ood_review or r.ood_reject or r.disagree_review or ("mask_plausibility" in rs_str) or (r.verdict != "OK"))

                det_flags.append(bool(detected))
                rep_flags.append(bool(repaired))
                if not detected:
                    missed_cases.append(f"{r.case_id}({r.params})")
            det_cnt = sum(det_flags)
            rep_cnt = sum(rep_flags)

        records.append({
            "problem_type": ptype,
            "n": n,
            "detected_or_fixed": det_cnt,
            "detection_recall_pct": round(100.0 * det_cnt / n, 1),
            "repaired_cnt": rep_cnt,
            "repair_recall_pct": round(100.0 * rep_cnt / n, 1) if ptype in ("swap", "flip", "misalign_t1c") else None,
            "verdicts": str(verdicts),
            "mean_TOTAL": round(float(sub["TOTAL"].mean()), 2),
            "mean_baseline_TOTAL": round(float(sub["baseline_old_TOTAL"].mean()), 2) if "baseline_old_TOTAL" in sub else None,
            "slipped_or_fa": ", ".join(missed_cases) if missed_cases else "-",
        })

    rec_df = pd.DataFrame(records)
    rec_df.to_csv(out_dir / "recall_table.csv", index=False)
    return rec_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Rehearse full finals workflow on 40-case ./mock_finals/.")
    parser.add_argument("--adapt-minutes", type=float, default=15.0)
    args = parser.parse_args()

    t0_all = time.perf_counter()
    before_hashes = _hash_5_pack_files()

    out_root = Path("runs/mock_finals")
    mock_dir = Path("mock_finals")
    manifest_p = out_root / "mock_manifest.json"

    # 1. Build 40-case ./mock_finals/
    t_b0 = time.perf_counter()
    manifest_cases = build_mock_finals(mock_dir, manifest_p)
    build_sec = round(time.perf_counter() - t_b0, 2)

    # 2. Batch run on all 40 cases (repair ON, router v2, tta=none, labels + baseline)
    batch1_dir = out_root / "batch_v1"
    t_r1_0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "src/batch_run.py",
            "--data-dir",
            str(mock_dir),
            "--out-dir",
            str(batch1_dir),
            "--labels",
            "--compare-baseline",
            "--tta",
            "none",
        ],
        check=True,
    )
    batch1_sec = round(time.perf_counter() - t_r1_0, 2)

    # 3. Score detection/repair recall against mock_manifest.json
    rec_df = _score_detection_recall(batch1_dir / "summary.csv", manifest_cases, out_root)
    print("\n=== MOCK FINALS DETECTION & REPAIR RECALL TABLE ===", flush=True)
    print(rec_df.to_string(index=False), flush=True)

    # 4. Split 40 mock cases stratified by problem_type -> 20 adapt + 20 held-out eval
    adapt_20_dir = out_root / "adapt_20_cases"
    eval_20_dir = out_root / "eval_20_cases"
    split_json = out_root / "adapt_eval_split.json"
    if split_json.is_file():
        sp_m = json.loads(split_json.read_text(encoding="utf-8"))
        adapt_ids = sp_m["adapt_20"]
        eval_ids = sp_m["eval_20"]
    else:
        by_type: dict[str, list[str]] = {}
        for r in manifest_cases:
            by_type.setdefault(r["problem_type"], []).append(r["case_id"])
        rng = np.random.default_rng(SEED)
        adapt_ids_l: list[str] = []
        eval_ids_l: list[str] = []
        for ptype, cids in sorted(by_type.items()):
            shuffled = [cids[int(i)] for i in rng.permutation(len(cids))]
            half = len(shuffled) // 2
            # Alternate leftover odd counts so exact split is 20/20
            if len(shuffled) % 2 == 1 and len(adapt_ids_l) <= len(eval_ids_l):
                k_ad = half + 1
            else:
                k_ad = half
            adapt_ids_l.extend(shuffled[:k_ad])
            eval_ids_l.extend(shuffled[k_ad:])
        # Adjust if rounding yielded 19/21 or 21/19
        while len(adapt_ids_l) > 20:
            eval_ids_l.append(adapt_ids_l.pop())
        while len(eval_ids_l) > 20:
            adapt_ids_l.append(eval_ids_l.pop())
        adapt_ids = sorted(adapt_ids_l)
        eval_ids = sorted(eval_ids_l)
        split_json.write_text(json.dumps({"adapt_20": adapt_ids, "eval_20": eval_ids}, indent=2), encoding="utf-8")

    for subset_ids, dst_root in ((adapt_ids, adapt_20_dir), (eval_ids, eval_20_dir)):
        for cid in subset_ids:
            src_c = mock_dir / cid
            dst_c = dst_root / cid
            dst_c.mkdir(parents=True, exist_ok=True)
            for fp in src_c.glob("*.nii.gz"):
                _link_or_copy(fp, dst_c / fp.name)

    # 5. Timed 15-min adaptation (norm_decoder) on 20 mock cases
    adapt_out = out_root / "adapt_15m"
    t_ad0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "src/adapt.py",
            "--cases-dir",
            str(adapt_20_dir),
            "--init",
            "runs/robust1/best_ema.pt",
            "--out-dir",
            str(adapt_out),
            "--minutes",
            str(args.adapt_minutes),
            "--strategy",
            "norm_decoder",
        ],
        check=True,
    )
    adapt_sec = round(time.perf_counter() - t_ad0, 2)

    # 6. Zero-shot robust1 alone + Re-eval with adapted checkpoint on the 20 held-out mock cases
    eval20_r1_dir = out_root / "batch_eval20_zeroshot_r1"
    t_zs20_0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "src/batch_run.py",
            "--data-dir",
            str(eval_20_dir),
            "--out-dir",
            str(eval20_r1_dir),
            "--ckpts",
            "runs/robust1/best_ema.pt",
            "--labels",
            "--tta",
            "none",
        ],
        check=True,
    )
    zs20_sec = round(time.perf_counter() - t_zs20_0, 2)

    eval20_ad_dir = out_root / "batch_eval20_adapted"
    t_ad20_0 = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "src/batch_run.py",
            "--data-dir",
            str(eval_20_dir),
            "--out-dir",
            str(eval20_ad_dir),
            "--ckpts",
            str(adapt_out / "best.pt"),
            "--labels",
            "--tta",
            "none",
        ],
        check=True,
    )
    eval_ad20_sec = round(time.perf_counter() - t_ad20_0, 2)

    # Compare TOTAL on eval_20 before vs after adaptation
    df_b1 = pd.read_csv(batch1_dir / "summary.csv")
    df_b1_20 = df_b1[df_b1["case_id"].isin(eval_ids)].sort_values("case_id").reset_index(drop=True)
    df_zs_20 = pd.read_csv(eval20_r1_dir / "summary.csv").sort_values("case_id").reset_index(drop=True)
    df_ad_20 = pd.read_csv(eval20_ad_dir / "summary.csv").sort_values("case_id").reset_index(drop=True)

    # Timing statistics across batch1
    df_ok40 = df_b1[df_b1["status"] == "ok"]
    timeline = {
        "build_mock40_sec": build_sec,
        "batch1_40_wall_sec": batch1_sec,
        "batch1_per_case_mean_sec": round(float(df_ok40["total_sec"].mean()), 2),
        "batch1_per_case_max_sec": round(float(df_ok40["total_sec"].max()), 2),
        "batch1_repair_mean_sec": round(float(df_ok40["repair_sec"].mean()), 2),
        "batch1_triage_mean_sec": round(float(df_ok40["triage_sec"].mean()), 2),
        "batch1_infer_mean_sec": round(float(df_ok40["infer_sec"].mean()), 2),
        "adapt_15m_wall_sec": adapt_sec,
        "eval20_zs_r1_wall_sec": zs20_sec,
        "eval20_adapted_wall_sec": eval_ad20_sec,
        "total_rehearsal_wall_sec": round(time.perf_counter() - t0_all, 2),
    }

    eval20_comp = {
        "n_eval": len(eval_ids),
        "baseline_big_gc_TOTAL": round(float(df_b1_20["baseline_old_TOTAL"].mean()), 3),
        "router_v2_before_TOTAL": round(float(df_b1_20["TOTAL"].mean()), 3),
        "zeroshot_robust1_TOTAL": round(float(df_zs_20["TOTAL"].mean()), 3),
        "adapted_robust1_TOTAL": round(float(df_ad_20["TOTAL"].mean()), 3),
        "delta_adapted_vs_r1": round(float(df_ad_20["TOTAL"].mean() - df_zs_20["TOTAL"].mean()), 3),
        "delta_adapted_vs_router_before": round(float(df_ad_20["TOTAL"].mean() - df_b1_20["TOTAL"].mean()), 3),
        "zeroshot_r1_WT_TC_ET": [
            round(float(df_zs_20["dice_WT"].mean()), 4),
            round(float(df_zs_20["dice_TC"].mean()), 4),
            round(float(df_zs_20["dice_ET"].mean()), 4),
        ],
        "adapted_r1_WT_TC_ET": [
            round(float(df_ad_20["dice_WT"].mean()), 4),
            round(float(df_ad_20["dice_TC"].mean()), 4),
            round(float(df_ad_20["dice_ET"].mean()), 4),
        ],
    }

    # Test error resilience + resume on 1 broken folder + 1 valid folder
    err_test_dir = out_root / "test_resilience_in"
    err_out_dir = out_root / "test_resilience_out"
    broken_c = err_test_dir / "BROKEN_CASE"
    broken_c.mkdir(parents=True, exist_ok=True)
    (broken_c / "BROKEN_CASE_t1n.nii.gz").write_bytes(b"not a valid nifti")
    valid_cid = eval_ids[0]
    for fp in (mock_dir / valid_cid).glob("*.nii.gz"):
        _link_or_copy(fp, err_test_dir / valid_cid / fp.name)
    subprocess.run(
        [sys.executable, "src/batch_run.py", "--data-dir", str(err_test_dir), "--out-dir", str(err_out_dir), "--tta", "none"],
        check=True,
    )
    res_df = pd.read_csv(err_out_dir / "summary.csv")
    assert set(res_df["status"].tolist()) == {"error", "ok"}, f"Expected error+ok skip recovery, got {res_df}"

    # Verify pack hashes unchanged
    after_hashes = _hash_5_pack_files()
    assert before_hashes == after_hashes, "PACK FILES CHANGED!"

    summary_payload = {
        "batch1_40_pipeline_TOTAL": round(float(df_ok40["TOTAL"].mean()), 3),
        "batch1_40_baseline_big_gc_TOTAL": round(float(df_ok40["baseline_old_TOTAL"].mean()), 3),
        "eval20_comparison": eval20_comp,
        "timeline": timeline,
        "resilience_test": res_df[["case_id", "status", "verdict"]].to_dict(orient="records"),
    }
    (out_root / "rehearsal_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    print("\n=== ADAPTATION BEFORE / AFTER ON 20 HELD-OUT MOCK CASES ===", flush=True)
    print(json.dumps(eval20_comp, indent=2), flush=True)
    print("\n=== MEASURED TIMELINE ===", flush=True)
    print(json.dumps(timeline, indent=2), flush=True)
    print("Pack hashes verified unchanged.", flush=True)


if __name__ == "__main__":
    main()
