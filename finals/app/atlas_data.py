#!/usr/bin/env python3
"""Read-only loader mapping verified benchmark CSVs and viz PNGs for the Failure Atlas page."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.triage import _MEDICAL_MEANINGS  # noqa: E402

TRIAGE_VIZ = _PROJECT_ROOT / "runs" / "triage" / "viz"
IMPACT_VIZ = _PROJECT_ROOT / "runs" / "impact" / "viz"


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "not measured"
    try:
        return f"{float(val):.{digits}f}"
    except Exception:
        return "not measured"


def load_failure_atlas_entries() -> list[dict[str, Any]]:
    """Build structured failure atlas cards directly from measured CSV/MD outputs on disk."""
    imp_df = pd.read_csv(_PROJECT_ROOT / "runs" / "impact" / "impact_table.csv")
    part_a_df = pd.read_csv(_PROJECT_ROOT / "runs" / "impact" / "part_a_table.csv")
    r1_df = pd.read_csv(_PROJECT_ROOT / "runs" / "robust1_eval" / "robust1_impact_summary.csv")
    e2e_df = pd.read_csv(_PROJECT_ROOT / "runs" / "repair" / "e2e" / "e2e_summary.csv")

    def _imp_row(corr: str, sev: str) -> dict[str, Any] | None:
        m = imp_df[(imp_df["corruption"] == corr) & (imp_df["severity"] == sev)]
        return m.iloc[0].to_dict() if len(m) > 0 else None

    def _r1_row(corr: str, sev: str) -> dict[str, Any] | None:
        m = r1_df[(r1_df["corruption"] == corr) & (r1_df["severity"] == sev)]
        return m.iloc[0].to_dict() if len(m) > 0 else None

    def _e2e_row(cond: str) -> dict[str, Any] | None:
        m = e2e_df[e2e_df["cond"] == cond]
        return m.iloc[0].to_dict() if len(m) > 0 else None

    def _pa_row(corr: str, sev: str) -> dict[str, Any] | None:
        m = part_a_df[(part_a_df["corruption"] == corr) & (part_a_df["severity"] == sev)]
        return m.iloc[0].to_dict() if len(m) > 0 else None

    clean_imp = _imp_row("clean", "clean")
    clean_tot_20 = _fmt_num(clean_imp["mean_TOTAL"]) if clean_imp else "not measured"

    specs: list[dict[str, Any]] = [
        {
            "key": "drop_t1c",
            "title": "Missing Post-Contrast T1 (drop_t1c)",
            "medical_cause": _MEDICAL_MEANINGS["dead_flat"],
            "detection": "triage `dead_flat_t1c` (nz_frac < 0.50 or norm_std < 1e-4); zeroed availability plane `avail[1]=0.0`.",
            "handling": "Router switches from `ens3` to `robust1_ema` (trained with 50% modality dropout + availability channels); verdict `REVIEW`, marks `ET=unreliable`, `TC=uncertain`.",
            "triage_img": TRIAGE_VIZ / "drop_modality.png",
            "impact_img": IMPACT_VIZ / "drop_t1c_R2-0028.png",
            "imp": _imp_row("drop_t1c", "single"),
            "r1": _r1_row("drop_t1c", "single"),
            "e2e": _e2e_row("drop_t1c"),
            "extra_det": None,
        },
        {
            "key": "drop_t2f",
            "title": "Missing T2-FLAIR (drop_t2f)",
            "medical_cause": _MEDICAL_MEANINGS["dead_flat"],
            "detection": "triage `dead_flat_t2f`; zeroed availability plane `avail[3]=0.0`.",
            "handling": "Router selects `robust1_ema`; reconstructs edema largely from T2w + T1n; verdict `REVIEW`, marks `WT=uncertain`.",
            "triage_img": TRIAGE_VIZ / "drop_modality.png",
            "impact_img": None,
            "imp": _imp_row("drop_t2f", "single"),
            "r1": _r1_row("drop_t2f", "single"),
            "e2e": _e2e_row("drop_t2f"),
            "extra_det": None,
        },
        {
            "key": "swap_modalities",
            "title": "Swapped MRI Sequences (T1n<->T1c, T1n<->T2w, T1c<->T2f)",
            "medical_cause": _MEDICAL_MEANINGS["modality_mixup"],
            "detection": "HistGradientBoosting classifier over 58 quantile/CSF-proxy/rim/template features + Hungarian assignment (`margin > 7.74`). Triage also checks `modality_mixup_*`.",
            "handling": "`repair_sequence` automatically restores true channel order (95.7%–97.1% exact on val69; 1.45% clean FA), then routes to clean `ens3`.",
            "triage_img": TRIAGE_VIZ / "swap_modalities.png",
            "impact_img": IMPACT_VIZ / "swap_modalities_R2-0028.png",
            "imp": _imp_row("swap_modalities", "moderate"),
            "r1": _r1_row("swap_modalities", "moderate"),
            "e2e": _e2e_row("swap_t1n_t2w"),
            "extra_det": "97.1% exact unswap (t1n<->t2w, val69); +31.8 / +22.1 / +23.3 pts E2E gain across the 3 swap types.",
        },
        {
            "key": "wrong_orientation",
            "title": "Wrong Orientation / Axis Flip (flip_ap, flip_lr, transpose)",
            "medical_cause": _MEDICAL_MEANINGS["atlas_orientation"],
            "detection": "Header audit (`axcodes`, `det_sign`, `q/sform`) + 48-transform 4mm template dice/correlation (`margin > 0.08`) + asymmetric LR cues (`lr_global > 0.0247` or `lr_prob > 0.9444`).",
            "handling": "`repair_orientation` fixes `flip_ap/transpose_hw/transpose_dh` (95.7% exact on val69) and `flip_si` (94.2%); detects 33.3% (val69) / 42% (E2E 12) of `flip_lr`. Note: remaining LR flips with lying headers stay a known risk.",
            "triage_img": TRIAGE_VIZ / "wrong_orientation.png",
            "impact_img": IMPACT_VIZ / "wrong_orientation_R2-0028.png",
            "imp": _imp_row("wrong_orientation", "moderate"),
            "r1": _r1_row("wrong_orientation", "moderate"),
            "e2e": _e2e_row("flip_ap"),
            "extra_det": "Also measured on flip_lr (E2E): Old=25.14 -> New=48.22 (+23.08, 42% repaired).",
        },
        {
            "key": "misalign",
            "title": "Single-Modality Rigid Misalignment (misalign)",
            "medical_cause": _MEDICAL_MEANINGS["alignment"],
            "detection": "2mm pairwise Normalized Mutual Information isolation z-score (`z_in < -0.55`, `iso > 0.35`) + triage `alignment_*` NMI/edge correlation.",
            "handling": "PyTorch coarse-to-fine (4mm -> 2mm) Parzen-NMI rigid registration + single full-res cubic resample (`delta_nmi >= 0.014`); `0/69` clean cases modified.",
            "triage_img": TRIAGE_VIZ / "misalign.png",
            "impact_img": IMPACT_VIZ / "misalign_R2-0028.png",
            "imp": _imp_row("misalign", "moderate"),
            "r1": _r1_row("misalign", "moderate"),
            "e2e": _e2e_row("misalign_mod"),
            "extra_det": "E2E recovery: mild +5.35 (74.11->79.46), mod +12.11 (67.63->79.73), sev +20.99 (58.43->79.42).",
        },
        {
            "key": "motion_ghost2",
            "title": "k-Space Motion Ringing & Ghosting (motion_ghost2)",
            "medical_cause": _MEDICAL_MEANINGS["motion_ghost"],
            "detection": "`triage2` out-of-brain core/phase-encode-strip ghost energy (`bg_ghost_core_*`, `pe_ghost_max_*`); 100% detected across mild/moderate/severe in Part A.",
            "handling": "Ghost FAIL triggers router switch to `robust1_ema` (trained with GPU k-space ghost augmentation) and flags `REVIEW`/`REJECT` + re-acquisition advice.",
            "triage_img": TRIAGE_VIZ / "motion_ghost.png",
            "impact_img": IMPACT_VIZ / "motion_ghost2_R2-0028.png",
            "imp": _imp_row("motion_ghost2", "moderate"),
            "r1": _r1_row("motion_ghost2", "moderate"),
            "e2e": _e2e_row("motion_ghost2_mod"),
            "extra_det": f"Part A det={100*float(_pa_row('motion_ghost2_kg', 'moderate')['detection_rate']):.1f}% (30/30)" if _pa_row("motion_ghost2_kg", "moderate") else None,
        },
        {
            "key": "gaussian_blur",
            "title": "Isotropic Blur / Loss of Sharpness (gaussian_blur)",
            "medical_cause": _MEDICAL_MEANINGS["blur"],
            "detection": "Eroded-brain gradient sharpness z-score (`blur_*`) + feature-space OOD + ensemble disagreement (`1 - WT Dice` Spearman rho=0.73 vs drop).",
            "handling": "Severe blur FAIL routes to `robust1_ema`; mild/moderate blur remains subtle (`blur_mod` E2E HoK=4/8) when edge sharpness stays inside train tails.",
            "triage_img": TRIAGE_VIZ / "gaussian_blur.png",
            "impact_img": IMPACT_VIZ / "gaussian_blur_R2-0028.png",
            "imp": _imp_row("gaussian_blur", "moderate"),
            "r1": _r1_row("gaussian_blur", "moderate"),
            "e2e": _e2e_row("blur_mod"),
            "extra_det": None,
        },
        {
            "key": "skull_residue",
            "title": "Incomplete Skull Stripping / Scalp Residue",
            "medical_cause": _MEDICAL_MEANINGS["skull_residue"],
            "detection": "`outside_atlas_frac`, 1mm outer rim intensity ratio, plus mask `wt_border_frac > 0.035` and `Maha_global` OOD.",
            "handling": "FAIL routes to `robust1_ema` (+4.73 pts at severe in robust1 benchmark) and triggers `REJECT` + re-stripping action.",
            "triage_img": TRIAGE_VIZ / "skull_residue.png",
            "impact_img": IMPACT_VIZ / "skull_residue_R2-0028.png",
            "imp": _imp_row("skull_residue", "severe"),
            "r1": _r1_row("skull_residue", "severe"),
            "e2e": None,
            "extra_det": None,
        },
        {
            "key": "bias_field",
            "title": "Low-Frequency B1 Bias Field Inhomogeneity",
            "medical_cause": _MEDICAL_MEANINGS["bias_field"],
            "detection": "`triage2` 20mm N4-like parenchyma band `bias_n4_par_*` and relative parenchyma ratio `bias_par_rel_*` + `bias_field_rel_t1c_t1n`.",
            "handling": "Per-case clip+zscore normalization makes models highly tolerant (mean drop <= 1.4 pts even at severe +/-40%); >=2 bias FAILs trigger `REJECT`.",
            "triage_img": TRIAGE_VIZ / "bias_field.png",
            "impact_img": IMPACT_VIZ / "bias_field_R2-0028.png",
            "imp": _imp_row("bias_field", "severe"),
            "r1": _r1_row("bias_field", "severe"),
            "e2e": None,
            "extra_det": f"Part A det severe={100*float(_pa_row('bias_field', 'severe')['detection_rate']):.1f}% (19/30)" if _pa_row("bias_field", "severe") else None,
        },
        {
            "key": "noise",
            "title": "Elevated Rician Acquisition Noise",
            "medical_cause": _MEDICAL_MEANINGS["noise"],
            "detection": "Robust MAD of 3D discrete Laplacian inside eroded brain (`noise_rel_*`).",
            "handling": "Moderate/severe noise FAIL routes to `robust1_ema` (trained with Rician noise aug; `noise severe`: 76.68 -> 78.54) and flags `REJECT`.",
            "triage_img": TRIAGE_VIZ / "noise.png",
            "impact_img": IMPACT_VIZ / "noise_R2-0028.png",
            "imp": _imp_row("noise", "severe"),
            "r1": _r1_row("noise", "severe"),
            "e2e": None,
            "extra_det": None,
        },
        {
            "key": "intensity_rescale",
            "title": "Extreme Intensity Scaling / Offset / Gamma",
            "medical_cause": _MEDICAL_MEANINGS["intensity_scale"],
            "detection": "Out-of-bounds `log10(p99)`, `scale_rel_med_*`, `dyn_range_*`, negative or saturated voxel fractions.",
            "handling": "Per-case quantile clipping + z-scoring absorbs pure affine scaling (drop ~0.3–1.1 pts); extreme nonlinear/negative shifts flag `REVIEW`/`REJECT`.",
            "triage_img": TRIAGE_VIZ / "intensity_rescale.png",
            "impact_img": None,
            "imp": _imp_row("intensity_rescale", "severe"),
            "r1": _r1_row("intensity_rescale", "severe"),
            "e2e": None,
            "extra_det": None,
        },
        {
            "key": "low_resolution",
            "title": "Anisotropic Thick-Slice Through-Plane Blur (Z-axis)",
            "medical_cause": _MEDICAL_MEANINGS["low_resolution"],
            "detection": "Per-channel and joint 4-channel slice anisotropy ratio (`mdz / ((mdx+mdy)/2)`) in `low_resolution_volume` and `low_resolution_*`.",
            "handling": "Severe Z-anisotropy triggers `REVIEW`/`REJECT` and routes to `robust1_ema` (trained with thick-slice down/upsampling aug).",
            "triage_img": TRIAGE_VIZ / "low_resolution.png",
            "impact_img": IMPACT_VIZ / "low_resolution_R2-0028.png",
            "imp": _imp_row("low_resolution", "severe"),
            "r1": _r1_row("low_resolution", "severe"),
            "e2e": None,
            "extra_det": None,
        },
        {
            "key": "lesion_insert",
            "title": "Unseen Non-Glioma Focal Pathology (Ring / Cystic Look-alike)",
            "medical_cause": "Synthetic focal lesion (e.g., abscess-like T1c ring or cavity) mimics enhancing glioma or shifts normal tissue away from training distribution.",
            "detection": "Encoder feature-space OOD (`Maha_global`, `kNN_global`, `Maha_tumour`) + ensemble disagreement (`WT Dice`) + plausibility (`multifocal`, volume ratios).",
            "handling": "Flags `REVIEW` / `REJECT` via OOD and disagreement for manual neuroradiology review; does not auto-alter brain intensities.",
            "triage_img": TRIAGE_VIZ / "lesion_insert.png",
            "impact_img": IMPACT_VIZ / "lesion_insert_R2-0028.png",
            "imp": _imp_row("lesion_insert", "moderate"),
            "r1": _r1_row("lesion_insert", "moderate"),
            "e2e": None,
            "extra_det": None,
        },
        {
            "key": "flat_modality",
            "title": "Constant / Flat MRI Channel",
            "medical_cause": _MEDICAL_MEANINGS["dead_flat"],
            "detection": "Triage `dead_flat_*` (`std_norm < 1e-4` inside brain).",
            "handling": "Flags `FAIL` on affected sequence; treated analogously to a non-informative missing channel.",
            "triage_img": TRIAGE_VIZ / "flat_modality.png",
            "impact_img": None,
            "imp": None,
            "r1": None,
            "e2e": None,
            "extra_det": None,
        },
    ]

    entries: list[dict[str, Any]] = []
    for sp in specs:
        imp_r = sp["imp"]
        r1_r = sp["r1"]
        e2e_r = sp["e2e"]

        entries.append({
            "key": sp["key"],
            "title": sp["title"],
            "medical_cause": sp["medical_cause"],
            "detection": sp["detection"],
            "handling": sp["handling"],
            "triage_img": str(sp["triage_img"]) if sp["triage_img"] and Path(sp["triage_img"]).is_file() else None,
            "impact_img": str(sp["impact_img"]) if sp["impact_img"] and Path(sp["impact_img"]).is_file() else None,
            "numbers": {
                "clean_ref_20": clean_tot_20,
                "impact20_spec": imp_r["spec"] if imp_r else "not measured",
                "impact20_old_TOTAL": _fmt_num(imp_r["mean_TOTAL"]) if imp_r else "not measured",
                "impact20_drop": _fmt_num(imp_r["drop_vs_clean"]) if imp_r else "not measured",
                "impact20_triage_det": f"{100*float(imp_r['triage_det_rate']):.1f}%" if imp_r else "not measured",
                "r1_12_old_TOTAL": _fmt_num(r1_r["old_TOTAL"]) if r1_r else "not measured",
                "r1_12_ema_TOTAL": _fmt_num(r1_r["rema_TOTAL"]) if r1_r else "not measured",
                "r1_12_ens3_TOTAL": _fmt_num(r1_r["ens3_TOTAL"]) if r1_r else "not measured",
                "e2e12_old_TOTAL": _fmt_num(e2e_r["old_mean_TOT"]) if e2e_r else "not measured",
                "e2e12_new_TOTAL": _fmt_num(e2e_r["new_mean_TOT"]) if e2e_r else "not measured",
                "e2e12_delta": f"{float(e2e_r['delta_TOT']):+.2f}" if e2e_r else "not measured",
                "e2e12_old_hok": f"{int(e2e_r['old_hok'])}/{int(e2e_r['old_harm'])}" if e2e_r else "not measured",
                "e2e12_new_hok": f"{int(e2e_r['new_hok'])}/{int(e2e_r['new_harm'])}" if e2e_r else "not measured",
                "extra_note": sp["extra_det"] or "—",
            },
        })
    return entries
