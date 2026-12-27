#!/usr/bin/env python3
"""Evaluate Parts 1-3 on val69 + 740 simulated failures and validate Part 4 run_case.py end to end."""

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
from sklearn.metrics import roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt, corrupt2  # noqa: E402
from src.guard import build_default_thresholds, evaluate_guard_rules  # noqa: E402
from src.mask_plausibility import evaluate_plausibility_flags  # noqa: E402
from src.triage import MODALITIES, load_raw_case  # noqa: E402

PART1_CONDITIONS: list[tuple[str, str, str]] = [
    ("drop_t1c", "single", "drop_t1c"),
    ("drop_t2f", "single", "drop_t2f"),
    ("gaussian_blur", "severe", "gaussian_blur_severe"),
    ("motion_ghost2", "moderate", "motion_ghost2_moderate"),
    ("skull_residue", "severe", "skull_residue_severe"),
    ("misalign", "severe", "misalign_severe"),
    ("swap_modalities", "mild", "swap_t1n_t1c"),
    ("lesion_insert", "moderate", "lesion_insert_t1c_ring"),
    ("wrong_orientation", "moderate", "wrong_orient_flip_ap"),
]


def _reconstruct_triage_checks(fail_str: str, warn_str: str = "") -> dict[str, dict[str, Any]]:
    checks: dict[str, dict[str, Any]] = {}
    if isinstance(fail_str, str) and fail_str.strip():
        for name in fail_str.split("|"):
            name = name.strip()
            if name:
                checks[name] = {
                    "value": "FAIL",
                    "status": "FAIL",
                    "threshold": "",
                    "message_plain_english": f"{name} failed input QC.",
                    "medical_meaning": "Input scan quality failure.",
                }
    if isinstance(warn_str, str) and warn_str.strip():
        for name in warn_str.split("|"):
            name = name.strip()
            if name and name not in checks:
                checks[name] = {
                    "value": "WARN",
                    "status": "WARN",
                    "threshold": "",
                    "message_plain_english": f"{name} warned input QC.",
                    "medical_meaning": "Input scan quality warning.",
                }
    return checks


def _eval_part1_ood(v69: pd.DataFrame, imp_f: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    signals = [
        ("maha_global", "maha_global_mean"),
        ("knn_global", "knn_global_mean"),
        ("maha_tumour", "maha_tumour_mean"),
        ("ens_1m_wt_dice", "disagree_1m_wt_dice"),
        ("ens_prob_mae", "disagree_mae"),
    ]
    v69 = v69.copy()
    v69["disagree_1m_wt_dice"] = 1.0 - v69["disagree_wt_dice"]
    imp_f = imp_f.copy()
    imp_f["disagree_1m_wt_dice"] = 1.0 - imp_f["disagree_wt_dice"]

    p95_id = {sname: float(np.percentile(v69[col], 95.0)) for sname, col in signals}

    rows: list[dict[str, Any]] = []
    for cname, sev, label in PART1_CONDITIONS:
        sub = imp_f[(imp_f["corruption"] == cname) & (imp_f["severity"] == sev)]
        assert len(sub) == 20, f"Expected 20 shifted rows for {cname}/{sev}, got {len(sub)}"
        rec: dict[str, Any] = {"condition": label, "n_id": len(v69), "n_ood": len(sub)}
        y_true = np.concatenate([np.zeros(len(v69), dtype=int), np.ones(len(sub), dtype=int)])
        for sname, col in signals:
            y_score = np.concatenate([v69[col].to_numpy(dtype=np.float64), sub[col].to_numpy(dtype=np.float64)])
            auroc = float(roc_auc_score(y_true, y_score))
            det95 = float(np.mean(sub[col].to_numpy(dtype=np.float64) > p95_id[sname]))
            rec[f"{sname}_auroc"] = round(auroc, 4)
            rec[f"{sname}_det95"] = round(det95, 4)
        rows.append(rec)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "part1_ood_table.csv", index=False)

    md = [
        "# Part 1.3 OOD & Disagreement Detection (ID: `val69` n=69 vs Shifted n=20 each, threshold = val69 p95)",
        "",
        "| Condition | Maha(G) AUROC | Maha(G) Det@95 | kNN(G) AUROC | kNN(G) Det@95 | Maha(T) AUROC | 1-WT_Dice AUROC | 1-WT_Dice Det@95 | Prob MAE AUROC | Prob MAE Det@95 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df.itertuples(index=False):
        md.append(
            f"| `{r.condition}` | {r.maha_global_auroc:.3f} | {100*r.maha_global_det95:.1f}% | "
            f"{r.knn_global_auroc:.3f} | {100*r.knn_global_det95:.1f}% | "
            f"{r.maha_tumour_auroc:.3f} | {r.ens_1m_wt_dice_auroc:.3f} | {100*r.ens_1m_wt_dice_det95:.1f}% | "
            f"{r.ens_prob_mae_auroc:.3f} | {100*r.ens_prob_mae_det95:.1f}% |"
        )
    (out_dir / "part1_ood_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)
    return df


def _eval_part2_plausibility(
    v69: pd.DataFrame, imp_f: pd.DataFrame, calib_ranges: dict[str, dict[str, float]], out_dir: Path
) -> None:
    gt_df = pd.read_csv(out_dir / "gt_plausibility_503.csv")

    def _collect_flags(df: pd.DataFrame) -> dict[str, int]:
        from collections import Counter
        cnt: Counter[str] = Counter()
        for row in df.to_dict(orient="records"):
            ev = evaluate_plausibility_flags(row, calib_ranges)
            for fl in ev["fired_flags"]:
                cnt[fl] += 1
        return dict(cnt)

    gt_cnt = _collect_flags(gt_df)
    v69_cnt = _collect_flags(v69)
    imp_cnt = _collect_flags(imp_f)
    all_flags = sorted(set(gt_cnt) | set(v69_cnt) | set(imp_cnt))

    rows = []
    for fl in all_flags:
        rows.append(
            {
                "flag": fl,
                "train_gt_503_count": gt_cnt.get(fl, 0),
                "train_gt_503_pct": round(100.0 * gt_cnt.get(fl, 0) / len(gt_df), 2),
                "val_69_count": v69_cnt.get(fl, 0),
                "val_69_fa_pct": round(100.0 * v69_cnt.get(fl, 0) / len(v69), 2),
                "impact_740_count": imp_cnt.get(fl, 0),
                "impact_740_pct": round(100.0 * imp_cnt.get(fl, 0) / len(imp_f), 2),
            }
        )
    pdf = pd.DataFrame(rows)
    pdf.to_csv(out_dir / "part2_plausibility_table.csv", index=False)
    md = [
        "# Part 2 Mask Plausibility Flag Calibration (503 Train GT p01/p99 -> 69 Val Clean & 740 Failures)",
        "",
        "| Flag | Train GT (n=503) | Val69 FA (n=69) | Sim Failures (n=740) |",
        "|---|---:|---:|---:|",
    ]
    for r in pdf.itertuples(index=False):
        md.append(
            f"| `{r.flag}` | {r.train_gt_503_count} ({r.train_gt_503_pct:.1f}%) | "
            f"{r.val_69_count} ({r.val_69_fa_pct:.1f}%) | {r.impact_740_count} ({r.impact_740_pct:.1f}%) |"
        )
    (out_dir / "part2_plausibility_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)


def _eval_part3_guard(
    v69: pd.DataFrame, tr69: pd.DataFrame, imp_f: pd.DataFrame, imp_cases: pd.DataFrame, thresholds: dict[str, Any], out_dir: Path
) -> None:
    # 1. Clean 69 val evaluation
    v_merged = v69.merge(tr69, on="case_id")
    val_rows: list[dict[str, Any]] = []
    for r in v_merged.to_dict(orient="records"):
        t_checks = _reconstruct_triage_checks(r.get("fail_checks", ""), r.get("warn_checks", ""))
        g = evaluate_guard_rules(
            triage_checks=t_checks,
            ood_metrics={
                "maha_global_mean": r["maha_global_mean"],
                "knn_global_mean": r["knn_global_mean"],
                "maha_tumour_mean": r["maha_tumour_mean"],
                "knn_tumour_mean": r["knn_tumour_mean"],
            },
            disagreement_metrics={
                "wt_dice": r["disagree_wt_dice"],
                "et_dice": r["disagree_et_dice"],
                "prob_mae": r["disagree_mae"],
            },
            plaus_feats=r,
            thresholds=thresholds,
        )
        val_rows.append(
            {
                "case_id": r["case_id"],
                "verdict": g["verdict"],
                "reasons": " | ".join(g["reasons"]),
                "rel_WT": g["region_reliability"]["WT"],
                "rel_TC": g["region_reliability"]["TC"],
                "rel_ET": g["region_reliability"]["ET"],
            }
        )
    vdf = pd.DataFrame(val_rows)
    vdf.to_csv(out_dir / "part3_guard_val69.csv", index=False)
    n_non_ok = int((vdf["verdict"] != "OK").sum())
    n_rej = int((vdf["verdict"] == "REJECT").sum())
    n_rev = int((vdf["verdict"] == "REVIEW").sum())
    print(f"\n=== Part 3 Clean Val69 Guard: OK={69-n_non_ok}/69 | non-OK={n_non_ok}/69 ({100*n_non_ok/69:.1f}%) [REJECT={n_rej}, REVIEW={n_rev}] ===", flush=True)
    print(vdf[vdf["verdict"] != "OK"][["case_id", "verdict", "reasons"]].to_string(index=False), flush=True)

    # 2. 740 simulated failures from runs/impact/impact_cases.csv
    imp_corr_cases = imp_cases[imp_cases["corruption"] != "clean"].copy()
    # Map fired_checks vs n_fail/n_warn cleanly from impact_cases.csv
    merged_imp = imp_f.merge(
        imp_corr_cases[["case_id", "corruption", "severity", "drop_vs_clean", "n_fail", "n_warn", "fired_checks"]],
        on=["case_id", "corruption", "severity"],
    )
    assert len(merged_imp) == len(imp_corr_cases) == 740, f"Merge mismatch: {len(merged_imp)}"

    imp_guard_rows: list[dict[str, Any]] = []
    for r in merged_imp.to_dict(orient="records"):
        # Note impact_cases fired_checks are sorted by FAIL first then WARN, with first n_fail being FAILs
        fired_list = [x.strip() for x in str(r.get("fired_checks", "")).split("|") if x.strip() and x.strip() != "nan"]
        nf = int(r["n_fail"])
        fail_str = "|".join(fired_list[:nf])
        warn_str = "|".join(fired_list[nf:])
        t_checks = _reconstruct_triage_checks(fail_str, warn_str)
        g = evaluate_guard_rules(
            triage_checks=t_checks,
            ood_metrics={
                "maha_global_mean": r["maha_global_mean"],
                "knn_global_mean": r["knn_global_mean"],
                "maha_tumour_mean": r["maha_tumour_mean"],
                "knn_tumour_mean": r["knn_tumour_mean"],
            },
            disagreement_metrics={
                "wt_dice": r["disagree_wt_dice"],
                "et_dice": r["disagree_et_dice"],
                "prob_mae": r["disagree_mae"],
            },
            plaus_feats=r,
            thresholds=thresholds,
        )
        imp_guard_rows.append(
            {
                "case_id": r["case_id"],
                "corruption": r["corruption"],
                "severity": r["severity"],
                "drop_vs_clean": float(r["drop_vs_clean"]),
                "harmful": bool(float(r["drop_vs_clean"]) >= 3.0),
                "verdict": g["verdict"],
                "harmful_but_ok": bool(float(r["drop_vs_clean"]) >= 3.0 and g["verdict"] == "OK"),
                "reasons": " | ".join(g["reasons"]),
            }
        )
    igdf = pd.DataFrame(imp_guard_rows)
    igdf.to_csv(out_dir / "part3_guard_impact_cases.csv", index=False)

    # Summary by corruption x severity
    sum_rows = []
    for (cname, sev), grp in igdf.groupby(["corruption", "severity"], sort=False):
        n_tot = len(grp)
        n_ok = int((grp["verdict"] == "OK").sum())
        n_rev = int((grp["verdict"] == "REVIEW").sum())
        n_rej = int((grp["verdict"] == "REJECT").sum())
        harm_df = grp[grp["harmful"]]
        n_harm = len(harm_df)
        n_hok = int(harm_df["harmful_but_ok"].sum())
        sum_rows.append(
            {
                "corruption": cname,
                "severity": sev,
                "n": n_tot,
                "mean_drop": round(float(grp["drop_vs_clean"].mean()), 2),
                "OK": n_ok,
                "REVIEW": n_rev,
                "REJECT": n_rej,
                "n_harmful": n_harm,
                "harmful_but_OK": n_hok,
                "harmful_but_OK_rate": round(float(n_hok / n_harm), 3) if n_harm > 0 else 0.0,
            }
        )
    sdf = pd.DataFrame(sum_rows)
    sdf.to_csv(out_dir / "part3_guard_impact_summary.csv", index=False)

    tot_harm = int(igdf["harmful"].sum())
    tot_hok = int(igdf["harmful_but_ok"].sum())
    md = [
        f"# Part 3 Guard Engine on 740 Simulated Failures (Overall Harmful-but-OK: {tot_hok}/{tot_harm} = {100*tot_hok/max(tot_harm,1):.1f}%)",
        "",
        "| Corruption | Severity | Mean Drop | OK | REVIEW | REJECT | Harmful | Harmful-but-OK | Rate |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sdf.itertuples(index=False):
        md.append(
            f"| `{r.corruption}` | {r.severity} | {r.mean_drop:+.2f} | {r.OK} | {r.REVIEW} | {r.REJECT} | "
            f"{r.n_harmful} | {r.harmful_but_OK} | {100*r.harmful_but_OK_rate:.1f}% |"
        )
    (out_dir / "part3_guard_impact_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md), flush=True)

    hok_df = igdf[igdf["harmful_but_ok"]].sort_values("drop_vs_clean", ascending=False)
    hok_df.to_csv(out_dir / "part3_harmful_ok.csv", index=False)
    print("\n=== Top Harmful-but-OK Slips ===", flush=True)
    print(hok_df.head(20)[["case_id", "corruption", "severity", "drop_vs_clean"]].to_string(index=False), flush=True)


def _write_corrupted_nifti_case(cid: str, corrupt_kind: str, out_dir: Path) -> Path:
    out_case = out_dir / cid
    out_case.mkdir(parents=True, exist_ok=True)
    raw_arr, _ = load_raw_case("participants/participants", cid, split="train")
    if corrupt_kind == "drop_t1c":
        c_arr, _ = corrupt.drop_modality(raw_arr, idx=1, seed=42)
    elif corrupt_kind == "motion_ghost2":
        c_arr, _ = corrupt2.motion_ghost2(raw_arr, idx=1, strength=0.25, variant="kspace_ghost", seed=42)
    elif corrupt_kind == "flip_ap":
        c_arr, _ = corrupt.wrong_orientation(raw_arr, mode="flip_ap", seed=42)
    else:
        raise ValueError(corrupt_kind)

    for idx, m in enumerate(MODALITIES):
        ref = nib.load(f"participants/participants/train/{cid}/{cid}_{m}.nii.gz")
        hdr = ref.header.copy()
        hdr.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(c_arr[idx].astype(np.float32), ref.affine, header=hdr), str(out_case / f"{cid}_{m}.nii.gz"))
    return out_case


def _validate_part4_run_case(out_dir: Path) -> None:
    print("\n=== Part 4 Validation: run_case.py on 3 clean val + 3 corrupted + 1 single-ckpt ===", flush=True)
    sp = json.loads(Path("pack/split_v1.json").read_text(encoding="utf-8"))
    val_ids = sorted(sp["val"])
    clean_cids = [val_ids[0], val_ids[2], val_ids[10]]

    for cid in clean_cids:
        od = out_dir / f"run_case_clean_{cid}"
        cmd = [
            sys.executable, "-B", "-u", "src/run_case.py",
            "--case-dir", f"participants/participants/train/{cid}",
            "--ckpts", "runs/big/last.pt", "runs/gc/best.pt",
            "--out-dir", str(od),
        ]
        r = subprocess.run(cmd, check=False)
        assert r.returncode == 0, f"run_case failed on {cid}"
        for fn in (f"{cid}.nii.gz", "report.json", "report.md", "montage.png"):
            assert (od / fn).is_file(), f"Missing {od / fn}"

    inp_tmp = out_dir / "corr_inputs"
    corr_cases = [
        (val_ids[2], "drop_t1c"),
        (val_ids[2], "motion_ghost2"),
        (val_ids[2], "flip_ap"),
    ]
    for cid, kind in corr_cases:
        cdir = _write_corrupted_nifti_case(cid, kind, inp_tmp / kind)
        od = out_dir / f"run_case_corr_{kind}_{cid}"
        cmd = [
            sys.executable, "-B", "-u", "src/run_case.py",
            "--case-dir", str(cdir),
            "--ckpts", "runs/big/last.pt", "runs/gc/best.pt",
            "--out-dir", str(od),
        ]
        r = subprocess.run(cmd, check=False)
        assert r.returncode == 0, f"run_case failed on {kind}"
        rep = json.loads((od / "report.json").read_text(encoding="utf-8"))
        print(f"  [{kind}] verdict={rep['verdict']} | rel={rep['region_reliability']} | wall={rep['timing']['end_to_end_sec']:.2f}s | action={rep['recommended_action']}", flush=True)

    # Single-checkpoint test
    cid0 = clean_cids[0]
    od_s = out_dir / f"run_case_single_{cid0}"
    r_s = subprocess.run(
        [
            sys.executable, "-B", "-u", "src/run_case.py",
            "--case-dir", f"participants/participants/train/{cid0}",
            "--ckpts", "runs/big/last.pt",
            "--out-dir", str(od_s),
        ],
        check=False,
    )
    assert r_s.returncode == 0
    rep_s = json.loads((od_s / "report.json").read_text(encoding="utf-8"))
    assert rep_s["disagreement"]["wt_dice"] is None
    print(f"  [single_ckpt {cid0}] verdict={rep_s['verdict']} | dis={rep_s['disagreement']} | wall={rep_s['timing']['end_to_end_sec']:.2f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-dir", type=Path, default=Path("runs/guard"))
    args = parser.parse_args()
    gdir = args.guard_dir

    thresholds = build_default_thresholds(
        calib_csv=gdir / "clean_calib_val_features.csv",
        plaus_json=gdir / "plausibility_calib.json",
        out_path=gdir / "thresholds.json",
    )
    clean_df = pd.read_csv(gdir / "clean_calib_val_features.csv")
    v69 = clean_df[clean_df["subset"] == "val69"].copy()
    tr69 = pd.read_csv(gdir / "triage2_val69.csv")
    imp_f = pd.read_csv(gdir / "impact_740_features.csv")
    imp_cases = pd.read_csv("runs/impact/impact_cases.csv")

    _eval_part1_ood(v69, imp_f, gdir)
    _eval_part2_plausibility(v69, imp_f, thresholds["plausibility"]["gt_ranges_p01_p99"], gdir)
    _eval_part3_guard(v69, tr69, imp_f, imp_cases, thresholds, gdir)
    _validate_part4_run_case(gdir)


if __name__ == "__main__":
    main()
