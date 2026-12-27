#!/usr/bin/env python3
"""Finals-day one-command case pipeline: triage2 + preprocess + ensemble hooks + guard + NIfTI/MD/PNG."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.guard import DEFAULT_POSTPROC, guard_case  # noqa: E402
from src.postprocess import params_from_dict, params_to_dict  # noqa: E402
from src.triage import EXPECTED_SHAPE, MODALITIES  # noqa: E402


def _load_case_dir(case_dir: Path) -> tuple[str, np.ndarray, dict[str, Any], nib.Nifti1Image | None]:
    """Load 4 modalities from case_dir, synthesizing zeros if any modality file is missing."""
    t1n_candidates = sorted(case_dir.glob("*_t1n.nii.gz"))
    if t1n_candidates:
        cid = t1n_candidates[0].name[: -len("_t1n.nii.gz")]
    else:
        any_nii = sorted(case_dir.glob("*.nii.gz"))
        if not any_nii:
            raise FileNotFoundError(f"No .nii.gz files found in {case_dir}")
        stem = any_nii[0].name.replace(".nii.gz", "")
        cid = stem.rsplit("_", 1)[0] if "_" in stem else case_dir.name

    ref_img: nib.Nifti1Image | None = None
    ref_shape = EXPECTED_SHAPE[1:]
    for m in MODALITIES:
        p = case_dir / f"{cid}_{m}.nii.gz"
        if p.is_file():
            ref_img = nib.load(str(p))
            ref_shape = tuple(int(v) for v in ref_img.shape)
            break

    arrs: list[np.ndarray] = []
    shapes: list[tuple[int, ...]] = []
    spacings: list[tuple[float, ...]] = []
    affines: list[np.ndarray] = []
    axcodes: list[tuple[str, ...]] = []
    dtypes: list[str] = []
    missing_files: list[str] = []

    for m in MODALITIES:
        p = case_dir / f"{cid}_{m}.nii.gz"
        if not p.is_file():
            missing_files.append(m)
            arrs.append(np.zeros(ref_shape, dtype=np.float32))
            shapes.append(ref_shape)
            if ref_img is not None:
                spacings.append(tuple(round(float(v), 4) for v in ref_img.header.get_zooms()[:3]))
                aff = np.asarray(ref_img.affine, dtype=np.float64)
                affines.append(aff)
                axcodes.append(tuple(str(x) for x in nib.aff2axcodes(aff)))
            else:
                spacings.append((1.0, 1.0, 1.0))
                affines.append(np.eye(4, dtype=np.float64))
                axcodes.append(("L", "P", "S"))
            dtypes.append("missing")
            continue

        img = nib.load(str(p))
        shapes.append(tuple(int(v) for v in img.shape))
        spacings.append(tuple(round(float(v), 4) for v in img.header.get_zooms()[:3]))
        aff = np.asarray(img.affine, dtype=np.float64)
        affines.append(aff)
        axcodes.append(tuple(str(x) for x in nib.aff2axcodes(aff)))
        dtypes.append(str(img.get_data_dtype()))
        arrs.append(img.get_fdata(dtype=np.float32))

    # Align shapes if mismatched so stacking doesn't crash before guard flags it
    all_same_shape = all(s == shapes[0] for s in shapes)
    if all_same_shape:
        stacked = np.stack(arrs, axis=0).astype(np.float32, copy=False)
    else:
        stacked = np.zeros((4, *shapes[0]), dtype=np.float32)

    header_info: dict[str, Any] = {
        "case_id": cid,
        "shapes": shapes,
        "spacings": spacings,
        "affine": affines[0].tolist(),
        "all_affines_equal": all(np.allclose(affines[0], a, atol=1e-4) for a in affines[1:]),
        "axcodes": list(axcodes[0]),
        "all_axcodes_equal": all(ax == axcodes[0] for ax in axcodes[1:]),
        "dtypes": dtypes,
        "missing_files": missing_files,
        "all_shapes_equal": all_same_shape,
    }
    return cid, stacked, header_info, ref_img


def _save_case_montage(
    out_png: Path,
    case_id: str,
    raw_arr: np.ndarray,
    full_pred: np.ndarray,
    full_unc: np.ndarray,
    verdict: str,
    rel: dict[str, str],
    n_ckpts: int,
) -> None:
    if np.any(full_pred > 0):
        zs = np.flatnonzero((full_pred > 0).any(axis=(0, 1)))
        z = int(zs[len(zs) // 2])
    else:
        brain = np.any(raw_arr != 0.0, axis=0)
        zs = np.flatnonzero(brain.any(axis=(0, 1)))
        z = int(zs[len(zs) // 2]) if zs.size > 0 else raw_arr.shape[3] // 2

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8), dpi=120)

    def _window_bg(ax: Any, slc: np.ndarray, title: str, overlay: np.ndarray | None = None) -> None:
        nz = slc[slc != 0]
        vmin, vmax = (float(np.percentile(nz, 1.0)), float(np.percentile(nz, 99.5))) if nz.size > 0 else (0.0, 1.0)
        if vmax <= vmin:
            vmax = vmin + 1.0
        ax.imshow(np.rot90(slc), cmap="gray", vmin=vmin, vmax=vmax)
        if overlay is not None:
            ov = np.rot90(overlay)
            rgba = np.zeros((*ov.shape, 4), dtype=np.float32)
            rgba[ov == 1] = [1.0, 0.2, 0.2, 0.55]
            rgba[ov == 2] = [0.2, 0.9, 0.2, 0.45]
            rgba[ov == 3] = [1.0, 0.9, 0.1, 0.65]
            ax.imshow(rgba)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    _window_bg(axes[0, 0], raw_arr[0, :, :, z], f"T1n (z={z})")
    _window_bg(axes[0, 1], raw_arr[1, :, :, z], "T1c")
    _window_bg(axes[0, 2], raw_arr[2, :, :, z], "T2w")
    _window_bg(axes[1, 0], raw_arr[3, :, :, z], "T2-FLAIR")
    _window_bg(axes[1, 1], raw_arr[1, :, :, z], "Prediction (NCR=R, ED=G, ET=Y)", full_pred[:, :, z])

    unc_slc = np.rot90(full_unc[:, :, z])
    umax = max(float(np.max(unc_slc)), 0.05)
    im_u = axes[1, 2].imshow(unc_slc, cmap="magma", vmin=0.0, vmax=umax)
    axes[1, 2].set_title(
        "Uncertainty (Mean |p1-p2|)" if n_ckpts >= 2 else "Uncertainty (Entropy)",
        fontsize=10,
    )
    axes[1, 2].axis("off")
    fig.colorbar(im_u, ax=axes[1, 2], fraction=0.046, pad=0.04)

    fig.suptitle(
        f"{case_id} | Verdict: {verdict} | Reliability: WT={rel['WT']}, TC={rel['TC']}, ET={rel['ET']}",
        fontsize=12,
    )
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def run_case_cli(args: argparse.Namespace) -> dict[str, Any]:
    t_wall0 = time.perf_counter()
    case_dir = Path(args.case_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if (not args.allow_cpu and torch.cuda.is_available()) else "cpu")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True

    postproc = DEFAULT_POSTPROC
    if args.postproc_json is not None:
        raw_pp = json.loads(Path(args.postproc_json).read_text(encoding="utf-8"))
        if isinstance(raw_pp, dict) and isinstance(raw_pp.get("params"), dict):
            raw_pp = raw_pp["params"]
        postproc = params_from_dict(raw_pp)

    cid, raw_arr, header_info, ref_img = _load_case_dir(case_dir)
    res = guard_case(
        arr_raw_or_cached=raw_arr,
        header_info=header_info,
        ckpt_list=args.ckpts,
        ref_paths={"thresholds": args.thresholds},
        tta=args.tta,
        postproc_params=postproc,
        device=dev,
    )

    pred = res["prediction"]
    orig_shape = raw_arr.shape[1:]
    full_pred = np.zeros(orig_shape, dtype=np.uint8)
    full_unc = np.zeros(orig_shape, dtype=np.float32)
    if pred is not None:
        x0, y0, z0 = pred["crop_start"]
        x1, y1, z1 = pred["crop_end"]
        full_pred[x0:x1, y0:y1, z0:z1] = pred["labels_crop"]
        full_unc[x0:x1, y0:y1, z0:z1] = pred["uncertainty_crop"]

    # Write NIfTI in input geometry
    nii_path = out_dir / f"{cid}.nii.gz"
    if ref_img is not None:
        hdr = ref_img.header.copy()
        hdr.set_data_dtype(np.uint8)
        out_img = nib.Nifti1Image(full_pred, ref_img.affine, header=hdr)
    else:
        out_img = nib.Nifti1Image(full_pred, np.eye(4, dtype=np.float64))
    nib.save(out_img, str(nii_path))

    # Write montage PNG
    png_path = out_dir / "montage.png"
    _save_case_montage(
        png_path,
        case_id=cid,
        raw_arr=raw_arr,
        full_pred=full_pred,
        full_unc=full_unc,
        verdict=res["verdict"],
        rel=res["region_reliability"],
        n_ckpts=len(args.ckpts),
    )

    total_wall = round(time.perf_counter() - t_wall0, 3)

    # Write report.json (all numbers, no large ndarrays)
    report_json = {
        "case_id": cid,
        "ckpts": [str(c) for c in args.ckpts],
        "tta": args.tta,
        "postproc": params_to_dict(postproc),
        "verdict": res["verdict"],
        "region_reliability": res["region_reliability"],
        "recommended_action": res["recommended_action"],
        "reasons": res["reasons"],
        "missing_modalities": res["missing_modalities"],
        "ood": res["ood"],
        "disagreement": res["disagreement"],
        "plausibility": res["plausibility"],
        "plausibility_review_flags": res["plausibility_review_flags"],
        "signals": res["signals"],
        "timing": {**res["timing"], "end_to_end_sec": total_wall},
        "outputs": {
            "nifti": str(nii_path),
            "montage": str(png_path),
        },
    }
    (out_dir / "report.json").write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    # Write report.md
    rel = res["region_reliability"]
    pl = res["plausibility"]
    dis = res["disagreement"]
    ood = res["ood"]
    md_lines = [
        f"# QA & Segmentation Report: `{cid}`",
        "",
        f"- **Final Verdict:** `{res['verdict']}`",
        f"- **Recommended Action:** {res['recommended_action']}",
        f"- **End-to-End Runtime:** `{total_wall:.2f}s` (`triage={res['timing']['triage_sec']:.2f}s`, `preprocess={res['timing']['preprocess_sec']:.2f}s`, `infer={res['timing']['infer_sec']:.2f}s`, `tta={args.tta}`)",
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
                md_lines.append(f"- **[{sig['status']}] `{name}`**: {sig['message_plain_english']} *Medical meaning:* {sig['medical_meaning']}")
    else:
        md_lines.append("- None (all QC, OOD, disagreement, and plausibility checks passed).")

    md_lines.extend(
        [
            "",
            "## Predicted Mask & Uncertainty Summary",
            f"- **Volumes (mL):** WT=`{pl.get('wt_vol_ml', 0):.2f}`, TC=`{pl.get('tc_vol_ml', 0):.2f}`, ET=`{pl.get('et_vol_ml', 0):.2f}`",
            f"- **Components (26-conn):** WT=`{pl.get('wt_n_cc', 0)}` (largest frac=`{pl.get('wt_largest_cc_frac', 0):.3f}`), ET=`{pl.get('et_n_cc', 0)}` | border frac=`{pl.get('wt_border_frac', 0):.4f}`",
            f"- **Ensemble Disagreement:** "
            + (
                f"WT Dice=`{dis['wt_dice']:.4f}`, ET Dice=`{dis['et_dice']:.4f}`, Prob MAE=`{dis['prob_mae']:.4f}`"
                if dis.get("wt_dice") is not None
                else "Unavailable (single checkpoint)"
            ),
            f"- **Feature-Space OOD (mean):** "
            + (
                f"Maha_global=`{ood['maha_global_mean']:.2f}`, kNN_global=`{ood['knn_global_mean']:.4f}`, Maha_tumour=`{ood['maha_tumour_mean']:.2f}`"
                if "maha_global_mean" in ood
                else "Unavailable"
            ),
        ]
    )
    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"[{cid}] verdict={res['verdict']} | WT={rel['WT']} TC={rel['TC']} ET={rel['ET']} | "
        f"wall={total_wall:.2f}s | out={out_dir}",
        flush=True,
    )
    return report_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Finals-day per-case glioma segmentation & QA guard report.")
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--ckpts", nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--tta", choices=["none", "flip8"], default="none")
    parser.add_argument("--postproc-json", type=Path, default=None)
    parser.add_argument("--thresholds", type=Path, default=Path("runs/guard/thresholds.json"))
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    run_case_cli(args)


if __name__ == "__main__":
    main()
