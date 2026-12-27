#!/usr/bin/env python3
"""Batch clinical QA & segmentation runner across a directory of case folders."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import gc
import json
import shutil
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

from src.guard import DEFAULT_POSTPROC, guard_case  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.postprocess import params_from_dict, params_to_dict  # noqa: E402
from src.repair import load_repair_bundle  # noqa: E402
from src.run_case import _load_case_dir, _save_case_montage  # noqa: E402
from src.run_case2 import OLD_ENS2_CKPTS, run_case2_pipeline  # noqa: E402
from src.triage import MODALITIES, _MEDICAL_MEANINGS  # noqa: E402
from src.triage2 import load_ref_stats2  # noqa: E402


def _discover_case_dirs(data_dir: Path) -> list[Path]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data-dir not found: {data_dir}")
    dirs: list[Path] = []
    for sub in sorted(data_dir.iterdir()):
        if not sub.is_dir():
            continue
        if any(sub.glob("*.nii.gz")):
            dirs.append(sub)
    if not dirs:
        raise FileNotFoundError(f"No case folders containing .nii.gz files found in {data_dir}")
    return dirs


def _find_seg_path(case_dir: Path, cid: str) -> Path | None:
    p1 = case_dir / f"{cid}_seg.nii.gz"
    if p1.is_file():
        return p1
    cands = sorted(case_dir.glob("*_seg.nii.gz"))
    return cands[0] if cands else None


def _score_full_or_cropped(pred_full: np.ndarray, gt_full: np.ndarray) -> dict[str, float]:
    fg = (pred_full > 0) | (gt_full > 0)
    if not np.any(fg):
        return score_case(pred_full[:1, :1, :1], gt_full[:1, :1, :1])
    ax0 = np.flatnonzero(fg.any(axis=(1, 2)))
    ax1 = np.flatnonzero(fg.any(axis=(0, 2)))
    ax2 = np.flatnonzero(fg.any(axis=(0, 1)))
    x0, x1 = max(0, int(ax0[0]) - 2), min(pred_full.shape[0], int(ax0[-1]) + 3)
    y0, y1 = max(0, int(ax1[0]) - 2), min(pred_full.shape[1], int(ax1[-1]) + 3)
    z0, z1 = max(0, int(ax2[0]) - 2), min(pred_full.shape[2], int(ax2[-1]) + 3)
    return score_case(pred_full[x0:x1, y0:y1, z0:z1], gt_full[x0:x1, y0:y1, z0:z1])


def _write_case_markdown(
    out_path: Path,
    cid: str,
    res: dict[str, Any],
    total_wall: float,
    tta: str,
    repair_enabled: bool,
) -> None:
    rel = res["region_reliability"]
    pl = res["plausibility"]
    dis = res["disagreement"]
    ood = res["ood"]
    rep_actions = res["repair"].get("actions", [])
    rt = res["routing"]
    lines = [
        f"# QA & Adaptive Segmentation Report: `{cid}`",
        "",
        f"- **Final Verdict:** `{res['verdict']}`",
        f"- **Recommended Action:** {res['recommended_action']}",
        f"- **Auto-Repair (`--repair={repair_enabled}`):** `{'; '.join(rep_actions) if rep_actions else 'None needed'}`",
        f"- **Model Routing:** `router={rt['router']}`, `route={rt['name']}`, `reason={rt['reason']}` -> `{rt['ckpts']}`",
        f"- **End-to-End Runtime:** `{total_wall:.2f}s` (`repair={res['timing']['repair_sec']:.2f}s`, `triage={res['timing']['triage_sec']:.2f}s`, `preprocess={res['timing']['preprocess_sec']:.2f}s`, `infer={res['timing']['infer_sec']:.2f}s`, `tta={tta}`)",
        "",
        "## Per-Region Reliability",
        "| Region | Status |",
        "|---|---|",
        f"| **WT** (Whole Tumour) | `{rel['WT']}` |",
        f"| **TC** (Tumour Core) | `{rel['TC']}` |",
        f"| **ET** (Enhancing Tumour) | `{rel['ET']}` |",
        "",
        "## Flagged Reasons & Medical Meaning",
    ]
    if res["reasons"]:
        for name, sig in res["signals"].items():
            if sig["status"] != "OK":
                lines.append(
                    f"- **[{sig['status']}] `{name}`**: {sig['message_plain_english']} "
                    f"*Medical meaning:* {sig['medical_meaning']}"
                )
    else:
        lines.append("- None (all QC, OOD, disagreement, and plausibility checks passed).")

    lines.extend(
        [
            "",
            "## Predicted Mask & Uncertainty Summary",
            f"- **Volumes (mL):** WT=`{pl.get('wt_vol_ml', 0):.2f}`, TC=`{pl.get('tc_vol_ml', 0):.2f}`, ET=`{pl.get('et_vol_ml', 0):.2f}`",
            f"- **Components (26-conn):** WT=`{pl.get('wt_n_cc', 0)}` (largest frac=`{pl.get('wt_largest_cc_frac', 0):.3f}`), ET=`{pl.get('et_n_cc', 0)}` | border frac=`{pl.get('wt_border_frac', 0):.4f}`",
            "- **Ensemble Disagreement:** "
            + (
                f"WT Dice=`{dis['wt_dice']:.4f}`, ET Dice=`{dis['et_dice']:.4f}`, Prob MAE=`{dis['prob_mae']:.4f}`"
                if dis.get("wt_dice") is not None
                else "Unavailable (single checkpoint mode)"
            ),
            "- **Feature-Space OOD (mean):** "
            + (
                f"Maha_global=`{ood['maha_global_mean']:.2f}`, kNN_global=`{ood['knn_global_mean']:.4f}`, Maha_tumour=`{ood['maha_tumour_mean']:.2f}`"
                if "maha_global_mean" in ood
                else "Unavailable"
            ),
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _categorize_problems(df_ok: pd.DataFrame) -> dict[str, int]:
    """Count clinical & technical failure modes across successfully processed cases."""
    n = len(df_ok)
    if n == 0:
        return {}

    def _has_pat(col: str, pat: str) -> int:
        if col not in df_ok.columns:
            return 0
        s = df_ok[col].fillna("").astype(str).str.lower()
        return int(s.str.contains(pat, regex=True).sum())

    return {
        "missing_any_seq": int((df_ok["missing_modalities"].fillna("").astype(str) != "").sum()),
        "missing_t1c": _has_pat("missing_modalities", r"\bt1c\b"),
        "missing_t2f": _has_pat("missing_modalities", r"\bt2f\b"),
        "swaps_fixed": _has_pat("repair_actions", r"auto-corrected swap|reordered channels"),
        "orient_fixed": _has_pat("repair_actions", r"auto-corrected orientation|lr_asymmetry_fix|pixel_48_fix|header_to_lps"),
        "misalign_fixed": _has_pat("repair_actions", r"auto-corrected misalignment|re-aligned"),
        "motion_ghost_fail": _has_pat("triage_fails", r"motion_ghost|bg_ghost|pe_ghost"),
        "blur_or_lowres_fail": _has_pat("triage_fails", r"blur_|low_resolution"),
        "skull_residue_fail": _has_pat("triage_fails", r"skull_residue|brain_mask_sanity"),
        "bias_fail": _has_pat("triage_fails", r"bias_"),
        "noise_fail": _has_pat("triage_fails", r"noise_"),
        "intensity_scale_fail": _has_pat("triage_fails", r"intensity_scale"),
        "misalign_residual_fail": _has_pat("triage_fails", r"alignment_"),
        "ood_flagged": int((df_ok["ood_review"].fillna(False) | df_ok["ood_reject"].fillna(False)).sum()),
        "disagreement_flagged": int(df_ok["disagree_review"].fillna(False).sum()),
        "plausibility_flagged": _has_pat("reasons", r"mask_plausibility"),
    }


_PROBLEM_NARRATIVES: dict[str, tuple[str, str]] = {
    "missing_any_seq": (
        "Missing MRI Sequences (Dead / Absent Modalities)",
        "One or more multi-parametric channels are absent or zeroed across the brain, depriving non-dropout ensembles of critical contrast cues. "
        "Medical reasoning: absent post-contrast T1c hides blood-brain-barrier breakdown and enhancing tumour (ET), causing severe ET underestimation or collapse, "
        "while absent T2-FLAIR obscures peritumoral vasogenic edema and infiltrative non-enhancing tumour bounds (WT).",
    ),
    "motion_ghost_fail": (
        "Motion Ringing & Phase-Encode Ghosting",
        "Patient head movement during k-space acquisition creates coherent phase-encode ghosts and spatial ringing across the brain and background margin. "
        "Medical reasoning: periodic ghost replicas smear cortical margins and enhancing foci along the phase axis, mimicking multifocal enhancing lesions or distorting WT extent.",
    ),
    "blur_or_lowres_fail": (
        "Severe Spatial Blur / Thick-Slice Anisotropy",
        "High-frequency edge sharpness is reduced across slices (motion blur or thick-slice Z-acquisition upsampling). "
        "Medical reasoning: partial-volume averaging erases thin enhancing rims (ET) around necrotic cores (NCR) and fragments small satellite foci, degrading HD95 and lesion sensitivity.",
    ),
    "swaps_fixed": (
        "Mislabelled / Swapped MRI Sequences",
        "Channel filenames/metadata swapped contrasts (e.g., T1n paired with T2w or T1c paired with FLAIR), which auto-repair reordered via brain-normalized intensity/atlas signatures. "
        "Medical reasoning: feeding T2/FLAIR intensities into the T1c post-contrast channel triggers false enhancing-tumour predictions on CSF/edema hyperintensity.",
    ),
    "orient_fixed": (
        "Axis Flips / Orientation Mismatches",
        "Volumes arrived flipped (A<->P, S<->I, or L<->R) or transposed relative to canonical LPS coordinates without consistent affine headers. "
        "Medical reasoning: anatomical mirror asymmetries and surgical laterality (left vs right hemisphere) are inverted, catastrophically misplacing predicted lesions unless corrected.",
    ),
    "misalign_fixed": (
        "Inter-Sequence Rigid Misalignment",
        "At least one modality (typically T1c or FLAIR) drifted relative to T1n between acquisitions inside the session. "
        "Medical reasoning: discordant coregistration places enhancing rim (T1c) outside the edema/necrotic envelope (FLAIR/T2), causing boundary shear and ET-inside-TC inconsistencies.",
    ),
    "skull_residue_fail": (
        "Extracranial / Skull-Stripping Residue",
        "Residual scalp, orbital fat, or dura tissue remains unmasked outside the intracranial brain mask. "
        "Medical reasoning: extracranial lipid/marrow hyperintensity mimics enhancing tumour or peritumoral edema near the cortex, driving false-positive WT volume.",
    ),
    "bias_fail": (
        "Strong B1 Bias Field / Differential Channel Shading",
        "Smooth low-frequency RF coil inhomogeneity warps regional white/grey-matter signal intensity across lobes or disproportionately across channels. "
        "Medical reasoning: coil shading elevates cortical/subcortical baselines near the receiver coil, biasing edema vs normal parenchyma separation.",
    ),
    "noise_fail": (
        "Elevated Acquisition / Rician Noise",
        "High-frequency background and parenchymal noise lowers contrast-to-noise ratio (SNR). "
        "Medical reasoning: elevated noise fragments 26-connected tumour components and hides low-contrast non-enhancing necrotic borders.",
    ),
    "ood_flagged": (
        "Feature-Space OOD / Domain Shift or Atypical Pathology",
        "Deepest-encoder activations fall outside the Round-2 glioma training manifold (Mahalanobis/kNN distance above calibrated p95/p99). "
        "Medical reasoning: signals scanner/protocol domain shift or non-glioma look-alike pathology (e.g., abscess ring lesion, metastasis, or unmodelled artefact).",
    ),
}


def build_dataset_report(
    df: pd.DataFrame,
    out_path: Path,
    args: argparse.Namespace,
    total_batch_sec: float,
) -> dict[str, Any]:
    """Generate dataset_report.md + review_list.csv from batch summary DataFrame."""
    n_total = len(df)
    df_ok = df[df["status"] == "ok"].copy()
    df_err = df[df["status"] != "ok"].copy()
    n_ok = len(df_ok)

    vcnt = df_ok["verdict"].value_counts().to_dict() if n_ok else {}
    n_ok_v = int(vcnt.get("OK", 0))
    n_rev_v = int(vcnt.get("REVIEW", 0))
    n_rej_v = int(vcnt.get("REJECT", 0))

    rcnt = df_ok["route_name"].value_counts().to_dict() if n_ok else {}
    probs = _categorize_problems(df_ok)

    # Identify dominant problem(s)
    ranked_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    nonzero_probs = [(k, v) for k, v in ranked_probs if v > 0]
    dom_name, dom_cnt = nonzero_probs[0] if nonzero_probs else ("none", 0)

    # Actionable recommendation logic (repair vs adapt vs flag)
    pct_missing_t1c = (100.0 * probs.get("missing_t1c", 0) / max(n_ok, 1))
    pct_missing_any = (100.0 * probs.get("missing_any_seq", 0) / max(n_ok, 1))
    pct_motion_blur = (100.0 * (probs.get("motion_ghost_fail", 0) + probs.get("blur_or_lowres_fail", 0)) / max(n_ok, 1))
    pct_bias_noise = (100.0 * (probs.get("bias_fail", 0) + probs.get("noise_fail", 0)) / max(n_ok, 1))
    pct_repairs = (100.0 * (probs.get("swaps_fixed", 0) + probs.get("orient_fixed", 0) + probs.get("misalign_fixed", 0)) / max(n_ok, 1))
    pct_ood = (100.0 * probs.get("ood_flagged", 0) / max(n_ok, 1))

    recs: list[str] = []
    if pct_missing_t1c >= 20.0 or pct_motion_blur >= 20.0 or pct_bias_noise >= 20.0 or pct_ood >= 25.0:
        if args.labels:
            recs.append(
                "**RECOMMEND `src/adapt.py` (Norm + Decoder, 15 min)**: Systematic domain shift / unrepairable artefacts affect >=20% of scans "
                "and ground-truth labels are available. Split labelled target cases and run `--strategy norm_decoder --minutes 15 --l2sp-lambda 1e-3 --replay-ratio 0.25`, "
                "then serve the adapted standalone checkpoint."
            )
        else:
            recs.append(
                "**RECOMMEND FLAG + ROUTE**: Systematic artefacts/domain shift affect >=20% of scans (labels unavailable for adaptation). "
                "Rely on router v2 (`robust_r1_r2` for missing modalities, `ens4` for 4-channel artefact FAILs) and prioritize `review_list.csv` cases."
            )
    elif pct_missing_any > 0:
        recs.append(
            f"**RECOMMEND REPAIR + ROUTER FLAG**: Missing sequences (`{probs.get('missing_any_seq', 0)}/{n_ok}` = {pct_missing_any:.1f}%) are already routed to "
            "`robust_r1_r2`; flag missing-T1c ET and missing-FLAIR WT as unreliable/uncertain."
        )
    if pct_repairs > 0:
        recs.append(
            f"**REPAIR SUFFICIENT FOR GEOMETRIC/METADATA ERRORS**: Auto-repair handled `{probs.get('swaps_fixed', 0)}` sequence swaps, "
            f"`{probs.get('orient_fixed', 0)}` orientation fixes, and `{probs.get('misalign_fixed', 0)}` rigid misalignments."
        )
    if not recs:
        recs.append("**PROCEED STANDARD**: Dataset is largely clean; review only the flagged outliers in `review_list.csv`.")

    mean_s = float(df_ok["total_sec"].mean()) if n_ok else 0.0
    max_s = float(df_ok["total_sec"].max()) if n_ok else 0.0
    min_s = float(df_ok["total_sec"].min()) if n_ok else 0.0

    lines = [
        "# Batch Clinical QA & Dataset Diagnosis Report",
        "",
        f"- **Input Data Dir:** `{args.data_dir}`",
        f"- **Output Dir:** `{args.out_dir}`",
        f"- **Settings:** `router={args.router}`, `tta={args.tta}`, `repair={not args.no_repair}`, `labels={args.labels}`, `montages={not args.skip_montages}`",
        f"- **Cases Processed:** `{n_ok}/{n_total}` OK (errors: `{len(df_err)}`)",
        f"- **Verdicts:** `OK={n_ok_v}` ({100*n_ok_v/max(n_ok,1):.1f}%), `REVIEW={n_rev_v}` ({100*n_rev_v/max(n_ok,1):.1f}%), `REJECT={n_rej_v}` ({100*n_rej_v/max(n_ok,1):.1f}%)",
        f"- **Routes Used:** `{rcnt}`",
        f"- **Timing:** Total wall=`{total_batch_sec:.1f}s` ({total_batch_sec/60.0:.2f} min) | Per-case mean=`{mean_s:.2f}s`, min=`{min_s:.2f}s`, max=`{max_s:.2f}s`",
        "",
        "## Dataset Problem Histogram",
        "| Category | Count | Percent of Processed |",
        "|---|---:|---:|",
    ]
    for k, cnt in ranked_probs:
        lines.append(f"| `{k}` | {cnt} | {100.0 * cnt / max(n_ok, 1):.1f}% |")

    lines.extend([
        "",
        f"## Dominant Problem & Strategy Recommendation",
        f"- **Dominant Detected Category:** `{dom_name}` (`{dom_cnt}/{n_ok}`, `{100*dom_cnt/max(n_ok,1):.1f}%`)",
    ])
    for r in recs:
        lines.append(f"- {r}")

    lines.extend(["", "## What Is Wrong With This Dataset and Why (Medical Reasoning)"])
    written_narratives = 0
    for k, cnt in nonzero_probs:
        if k in ("missing_t1c", "missing_t2f") and probs.get("missing_any_seq", 0) > 0:
            # Covered cleanly under missing_any_seq with specific subcounts
            continue
        narr = _PROBLEM_NARRATIVES.get(k)
        if narr is not None and cnt >= 1:
            extra_detail = ""
            if k == "missing_any_seq":
                extra_detail = f" (Specifically: `T1c` missing in `{probs.get('missing_t1c', 0)}`, `FLAIR` missing in `{probs.get('missing_t2f', 0)}` cases.)"
            lines.append(f"### {narr[0]} — `{cnt}/{n_ok}` ({100*cnt/max(n_ok,1):.1f}%)")
            lines.append(f"{narr[1]}{extra_detail}")
            lines.append("")
            written_narratives += 1
        if written_narratives >= 8:
            break
    if written_narratives == 0:
        lines.append("No major systemic acquisition failures detected; minor isolated flags (if any) are listed in `review_list.csv`.")

    if args.labels and n_ok and "TOTAL" in df_ok.columns:
        valid_sc = df_ok.dropna(subset=["TOTAL"])
        lines.extend([
            "",
            "## Labelled Performance Summary (Official Metric / 85)",
            f"- **Pipeline Mean TOTAL:** `{valid_sc['TOTAL'].mean():.3f}` (median `{valid_sc['TOTAL'].median():.3f}`, n={len(valid_sc)})",
            f"- **Mean Dice (WT / TC / ET):** `{valid_sc['dice_WT'].mean():.4f}` / `{valid_sc['dice_TC'].mean():.4f}` / `{valid_sc['dice_ET'].mean():.4f}`",
            f"- **Mean Lesion Sens / FP cm3:** `{valid_sc['lesion_sens'].mean():.4f}` / `{valid_sc['fp_cm3'].mean():.4f}`",
        ])
        if "baseline_old_TOTAL" in valid_sc.columns and valid_sc["baseline_old_TOTAL"].notna().any():
            b_mean = float(valid_sc["baseline_old_TOTAL"].mean())
            p_mean = float(valid_sc["TOTAL"].mean())
            lines.append(f"- **Plain `big+gc` Baseline Mean TOTAL:** `{b_mean:.3f}` | **Pipeline Gain:** `{p_mean - b_mean:+.3f}`")

        lines.extend([
            "",
            "| Verdict Group | Count | Mean TOTAL | Mean WT Dice | Mean TC Dice | Mean ET Dice |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for v_lbl in ("OK", "REVIEW", "REJECT"):
            sub = valid_sc[valid_sc["verdict"] == v_lbl]
            if len(sub) > 0:
                lines.append(
                    f"| `{v_lbl}` | {len(sub)} | {sub['TOTAL'].mean():.2f} | "
                    f"{sub['dice_WT'].mean():.4f} | {sub['dice_TC'].mean():.4f} | {sub['dice_ET'].mean():.4f} |"
                )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Build review_list.csv ordered by severity
    rev_df = df[df["verdict"] != "OK"].copy()
    if len(rev_df) > 0:
        sev_map = {"ERROR": 0, "REJECT": 1, "REVIEW": 2}
        rev_df["severity_rank"] = rev_df["verdict"].map(lambda v: sev_map.get(str(v), 3))
        rev_df["n_triage_fails"] = rev_df["triage_fails"].fillna("").astype(str).apply(
            lambda s: len([x for x in s.split("|") if x.strip()])
        )
        sort_cols = ["severity_rank", "ood_reject", "n_triage_fails", "ood_review", "maha_global"]
        asc = [True, False, False, False, False]
        rev_df = rev_df.sort_values(sort_cols, ascending=asc).reset_index(drop=True)
    else:
        rev_df["severity_rank"] = pd.Series(dtype=int)

    keep_cols = [
        c
        for c in (
            "case_id",
            "severity_rank",
            "verdict",
            "route_name",
            "rel_WT",
            "rel_TC",
            "rel_ET",
            "recommended_action",
            "triage_fails",
            "missing_modalities",
            "repair_actions",
            "maha_global",
            "disagree_wt_dice",
            "reasons",
            "TOTAL",
        )
        if c in rev_df.columns
    ]
    rev_df[keep_cols].to_csv(out_path.parent / "review_list.csv", index=False)

    return {"n_total": n_total, "n_ok": n_ok, "n_err": len(df_err), "verdicts": vcnt, "problems": probs, "dominant": dom_name}


def run_batch(args: argparse.Namespace) -> dict[str, Any]:
    t0_all = time.perf_counter()
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    cases_out = out_dir / "cases"
    preds_out = out_dir / "preds"
    cases_out.mkdir(parents=True, exist_ok=True)
    preds_out.mkdir(parents=True, exist_ok=True)

    case_dirs = _discover_case_dirs(data_dir)
    if args.limit is not None and int(args.limit) > 0:
        case_dirs = case_dirs[: int(args.limit)]

    dev = torch.device("cuda" if (not args.allow_cpu and torch.cuda.is_available()) else "cpu")
    postproc = DEFAULT_POSTPROC
    if args.postproc_json is not None:
        raw_pp = json.loads(Path(args.postproc_json).read_text(encoding="utf-8"))
        if isinstance(raw_pp, dict) and isinstance(raw_pp.get("params"), dict):
            raw_pp = raw_pp["params"]
        postproc = params_from_dict(raw_pp)

    bundle = load_repair_bundle(args.bundle_path) if (not args.no_repair and Path(args.bundle_path).is_file()) else None
    ref2_tuple = load_ref_stats2(args.ref2_path)

    rows: list[dict[str, Any]] = []
    n_cases = len(case_dirs)
    done_times: list[float] = []

    print(
        f"[batch_run] Found {n_cases} cases in '{data_dir}' -> '{out_dir}' "
        f"(repair={not args.no_repair}, router={args.router}, tta={args.tta}, labels={args.labels}, "
        f"compare_baseline={args.compare_baseline}, ckpts={args.ckpts or 'routed'})",
        flush=True,
    )

    for idx, cdir in enumerate(case_dirs, 1):
        tc0 = time.perf_counter()
        cid_hint = cdir.name
        c_out = cases_out / cid_hint
        rj_path = c_out / "report.json"
        pred_flat_path = preds_out / f"{cid_hint}.nii.gz"

        # Resume path if finished outputs exist on disk
        if rj_path.is_file() and pred_flat_path.is_file():
            try:
                rj = json.loads(rj_path.read_text(encoding="utf-8"))
                row = dict(rj.get("summary_row", {}))
                if row and row.get("status") == "ok":
                    # Backfill label score if --labels requested after unlabelled run
                    if args.labels and ("TOTAL" not in row or row.get("TOTAL") is None):
                        seg_p = _find_seg_path(cdir, str(row["case_id"]))
                        if seg_p is not None:
                            pred_full = np.rint(nib.load(str(pred_flat_path)).get_fdata(dtype=np.float32)).astype(np.uint8)
                            gt_full = np.rint(nib.load(str(seg_p)).get_fdata(dtype=np.float32)).astype(np.uint8)
                            sc = _score_full_or_cropped(pred_full, gt_full)
                            row.update({
                                "TOTAL": round(float(sc["total_points"]), 4),
                                "dice_WT": round(float(sc["dice_WT"]), 4),
                                "dice_TC": round(float(sc["dice_TC"]), 4),
                                "dice_ET": round(float(sc["dice_ET"]), 4),
                                "hd95_WT": round(float(sc["hd95_WT"]), 3),
                                "hd95_TC": round(float(sc["hd95_TC"]), 3),
                                "hd95_ET": round(float(sc["hd95_ET"]), 3),
                                "lesion_sens": round(float(sc["lesion_sens"]), 4),
                                "fp_cm3": round(float(sc["fp_cm3"]), 4),
                            })
                    rows.append(row)
                    print(f"  [{idx:3d}/{n_cases}] {cid_hint} (resumed OK | verdict={row['verdict']})", flush=True)
                    continue
            except Exception:
                pass

        try:
            cid, raw_arr, header_info, ref_img = _load_case_dir(cdir)
            res = run_case2_pipeline(
                raw_arr=raw_arr,
                header_info=header_info,
                repair=not args.no_repair,
                router=args.router,
                ckpts=args.ckpts,
                tta=args.tta,
                postproc_params=postproc,
                thresholds_path=args.thresholds,
                ref2_path=args.ref2_path,
                bundle_path=args.bundle_path,
                bundle=bundle,
                ref2_tuple=ref2_tuple,
                device=dev,
            )

            pred = res["prediction"]
            used_arr = res["repaired_arr"]
            orig_shape = used_arr.shape[1:]
            full_pred = np.zeros(orig_shape, dtype=np.uint8)
            full_unc = np.zeros(orig_shape, dtype=np.float32)
            if pred is not None:
                x0, y0, z0 = pred["crop_start"]
                x1, y1, z1 = pred["crop_end"]
                full_pred[x0:x1, y0:y1, z0:z1] = pred["labels_crop"]
                full_unc[x0:x1, y0:y1, z0:z1] = pred["uncertainty_crop"]

            c_out.mkdir(parents=True, exist_ok=True)
            nii_path = c_out / f"{cid}.nii.gz"
            if ref_img is not None and tuple(int(v) for v in ref_img.shape) == orig_shape:
                hdr = ref_img.header.copy()
                hdr.set_data_dtype(np.uint8)
                out_img = nib.Nifti1Image(full_pred, ref_img.affine, header=hdr)
            else:
                out_img = nib.Nifti1Image(full_pred, np.eye(4, dtype=np.float64))
            nib.save(out_img, str(nii_path))
            _link_or_copy(nii_path, preds_out / f"{cid}.nii.gz")

            png_path = c_out / "montage.png"
            if not args.skip_montages:
                _save_case_montage(
                    png_path,
                    case_id=cid,
                    raw_arr=used_arr,
                    full_pred=full_pred,
                    full_unc=full_unc,
                    verdict=res["verdict"],
                    rel=res["region_reliability"],
                    n_ckpts=len(res["routing"]["ckpts"]),
                )

            # Optional label scoring + plain big+gc baseline
            label_metrics: dict[str, Any] = {}
            if args.labels:
                seg_p = _find_seg_path(cdir, cid)
                if seg_p is not None:
                    gt_full = np.rint(nib.load(str(seg_p)).get_fdata(dtype=np.float32)).astype(np.uint8)
                    if gt_full.shape == full_pred.shape:
                        sc = _score_full_or_cropped(full_pred, gt_full)
                        label_metrics.update({
                            "TOTAL": round(float(sc["total_points"]), 4),
                            "dice_WT": round(float(sc["dice_WT"]), 4),
                            "dice_TC": round(float(sc["dice_TC"]), 4),
                            "dice_ET": round(float(sc["dice_ET"]), 4),
                            "hd95_WT": round(float(sc["hd95_WT"]), 3),
                            "hd95_TC": round(float(sc["hd95_TC"]), 3),
                            "hd95_ET": round(float(sc["hd95_ET"]), 3),
                            "lesion_sens": round(float(sc["lesion_sens"]), 4),
                            "fp_cm3": round(float(sc["fp_cm3"]), 4),
                        })
                        if args.compare_baseline:
                            b_res = guard_case(
                                arr_raw_or_cached=raw_arr,
                                header_info=header_info,
                                ckpt_list=list(OLD_ENS2_CKPTS),
                                ref_paths={"thresholds": args.thresholds, "triage_ref2": args.ref2_path},
                                tta=args.tta,
                                postproc_params=postproc,
                                device=dev,
                            )
                            b_pred = b_res.get("prediction")
                            b_full = np.zeros(raw_arr.shape[1:], dtype=np.uint8)
                            if b_pred is not None:
                                bx0, by0, bz0 = b_pred["crop_start"]
                                bx1, by1, bz1 = b_pred["crop_end"]
                                b_full[bx0:bx1, by0:by1, bz0:bz1] = b_pred["labels_crop"]
                            if b_full.shape == gt_full.shape:
                                bsc = _score_full_or_cropped(b_full, gt_full)
                                b_tot = float(bsc["total_points"])
                            else:
                                b_tot = 0.0
                            label_metrics["baseline_old_TOTAL"] = round(b_tot, 4)
                            label_metrics["delta_vs_baseline"] = round(float(label_metrics["TOTAL"]) - b_tot, 4)

            total_wall = round(time.perf_counter() - tc0, 3)
            done_times.append(total_wall)

            t_checks = res.get("triage", {}).get("checks", {})
            triage_fails = "|".join(k for k, v in t_checks.items() if v.get("status") == "FAIL")
            rep_actions = " | ".join(res["repair"].get("actions", []))
            rel = res["region_reliability"]
            pl = res["plausibility"]
            dis = res["disagreement"]
            ood = res["ood"]

            summary_row: dict[str, Any] = {
                "case_id": cid,
                "status": "ok",
                "verdict": res["verdict"],
                "route_name": res["routing"]["name"],
                "route_reason": res["routing"]["reason"],
                "n_ckpts": len(res["routing"]["ckpts"]),
                "repair_applied": bool(res["repair"].get("any_applied", False)),
                "repair_actions": rep_actions,
                "triage_fails": triage_fails,
                "missing_modalities": ",".join(res.get("missing_modalities", [])),
                "ood_info_only": bool(res.get("ood_informational_only", False)),
                "ood_review": bool(res.get("ood_review", False)),
                "ood_reject": bool(res.get("ood_reject", False)),
                "maha_global": round(float(ood.get("maha_global_mean", float("nan"))), 4) if "maha_global_mean" in ood else None,
                "knn_global": round(float(ood.get("knn_global_mean", float("nan"))), 4) if "knn_global_mean" in ood else None,
                "maha_tumour": round(float(ood.get("maha_tumour_mean", float("nan"))), 4) if "maha_tumour_mean" in ood else None,
                "disagree_review": bool(res.get("disagree_review", False)),
                "disagree_wt_dice": round(float(dis["wt_dice"]), 4) if dis.get("wt_dice") is not None else None,
                "disagree_prob_mae": round(float(dis["prob_mae"]), 5) if dis.get("prob_mae") is not None else None,
                "wt_vol_ml": round(float(pl.get("wt_vol_ml", 0.0)), 3),
                "tc_vol_ml": round(float(pl.get("tc_vol_ml", 0.0)), 3),
                "et_vol_ml": round(float(pl.get("et_vol_ml", 0.0)), 3),
                "rel_WT": rel["WT"],
                "rel_TC": rel["TC"],
                "rel_ET": rel["ET"],
                "recommended_action": res["recommended_action"],
                "reasons": "; ".join(res["reasons"]),
                "total_sec": total_wall,
                "repair_sec": float(res["timing"].get("repair_sec", 0.0)),
                "triage_sec": float(res["timing"].get("triage_sec", 0.0)),
                "infer_sec": float(res["timing"].get("infer_sec", 0.0)),
                **label_metrics,
            }

            report_json = {
                "case_id": cid,
                "repair": {
                    "enabled": not args.no_repair,
                    "any_applied": bool(res["repair"].get("any_applied", False)),
                    "actions": res["repair"].get("actions", []),
                    "repair_sec": float(res["timing"].get("repair_sec", 0.0)),
                },
                "routing": res["routing"],
                "ckpts": res["routing"]["ckpts"],
                "tta": args.tta,
                "postproc": params_to_dict(postproc),
                "verdict": res["verdict"],
                "region_reliability": rel,
                "recommended_action": res["recommended_action"],
                "reasons": res["reasons"],
                "missing_modalities": res["missing_modalities"],
                "ood": ood,
                "disagreement": dis,
                "plausibility": pl,
                "plausibility_review_flags": res["plausibility_review_flags"],
                "signals": res["signals"],
                "timing": {**res["timing"], "end_to_end_sec": total_wall},
                "outputs": {"nifti": str(nii_path), "montage": str(png_path) if not args.skip_montages else None},
                "summary_row": summary_row,
            }
            rj_path.write_text(json.dumps(report_json, indent=2), encoding="utf-8")
            _write_case_markdown(c_out / "report.md", cid, res, total_wall, args.tta, not args.no_repair)
            rows.append(summary_row)

            eta_sec = float(np.mean(done_times)) * (n_cases - idx)
            tot_msg = f" | TOTAL={summary_row['TOTAL']:.2f}" if "TOTAL" in summary_row else ""
            print(
                f"  [{idx:3d}/{n_cases}] {cid:8s} | {res['verdict']:6s} | {res['routing']['name']:12s} | "
                f"{total_wall:5.1f}s (ETA {eta_sec/60.0:4.1f}m){tot_msg}",
                flush=True,
            )
        except Exception as exc:
            err_wall = round(time.perf_counter() - tc0, 3)
            c_out.mkdir(parents=True, exist_ok=True)
            (c_out / "error.txt").write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            rows.append({
                "case_id": cid_hint,
                "status": "error",
                "verdict": "ERROR",
                "route_name": "error",
                "route_reason": "",
                "n_ckpts": 0,
                "repair_applied": False,
                "repair_actions": "",
                "triage_fails": "",
                "missing_modalities": "",
                "ood_info_only": False,
                "ood_review": False,
                "ood_reject": False,
                "maha_global": None,
                "knn_global": None,
                "maha_tumour": None,
                "disagree_review": False,
                "disagree_wt_dice": None,
                "disagree_prob_mae": None,
                "wt_vol_ml": 0.0,
                "tc_vol_ml": 0.0,
                "et_vol_ml": 0.0,
                "rel_WT": "unreliable",
                "rel_TC": "unreliable",
                "rel_ET": "unreliable",
                "recommended_action": f"Pipeline error: {type(exc).__name__}: {exc}",
                "reasons": f"[ERROR] {type(exc).__name__}: {exc}",
                "total_sec": err_wall,
                "repair_sec": 0.0,
                "triage_sec": 0.0,
                "infer_sec": 0.0,
            })
            print(f"  [{idx:3d}/{n_cases}] {cid_hint:8s} | ERROR: {type(exc).__name__}: {exc}", flush=True)
        finally:
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "summary.csv", index=False)

    total_batch_sec = round(time.perf_counter() - t0_all, 2)
    diag = build_dataset_report(df, out_dir / "dataset_report.md", args, total_batch_sec)
    (out_dir / "batch_meta.json").write_text(
        json.dumps({"total_batch_sec": total_batch_sec, **diag}, indent=2), encoding="utf-8"
    )
    print(
        f"[batch_run DONE] {diag['n_ok']}/{diag['n_total']} cases in {total_batch_sec:.1f}s "
        f"({total_batch_sec/60.0:.2f} min) | verdicts={diag['verdicts']} | out={out_dir}",
        flush=True,
    )
    return diag


def main() -> None:
    parser = argparse.ArgumentParser(description="Finals-day batch clinical QA & segmentation runner.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--labels", action="store_true", help="Compute official TOTAL/Dice against *_seg.nii.gz.")
    parser.add_argument("--compare-baseline", action="store_true", help="Also run plain big+gc baseline when --labels is set (adds ~15s/case).")
    parser.add_argument("--tta", choices=["none", "flip8"], default="none")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--router", choices=["v1", "v2"], default="v2")
    parser.add_argument("--ckpts", nargs="+", default=None, help="Optional checkpoint list overriding router.")
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--skip-montages", action="store_true")
    parser.add_argument("--postproc-json", type=Path, default=None)
    parser.add_argument("--thresholds", type=Path, default=Path("runs/guard/thresholds.json"))
    parser.add_argument("--ref2-path", type=Path, default=Path("runs/impact/ref_stats2.json"))
    parser.add_argument("--bundle-path", type=Path, default=Path("runs/repair/repair_bundle.pkl"))
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    run_batch(args)


if __name__ == "__main__":
    main()
