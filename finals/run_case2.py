#!/usr/bin/env python3
"""Finals-day adaptive pipeline (run_case2): optional auto-repair -> smart router -> guard QA + NIfTI/MD/PNG."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import time
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.guard import DEFAULT_POSTPROC, guard_case  # noqa: E402
from src.postprocess import params_from_dict, params_to_dict  # noqa: E402
from src.repair import load_repair_bundle, repair_case  # noqa: E402
from src.run_case import _load_case_dir, _save_case_montage  # noqa: E402
from src.triage import MODALITIES  # noqa: E402
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

ENS3_CKPTS: tuple[str, ...] = (
    "runs/big/last.pt",
    "runs/gc/best.pt",
    "runs/robust1/best_ema.pt",
)
ENS4_CKPTS: tuple[str, ...] = (
    "runs/big/last.pt",
    "runs/gc/best.pt",
    "runs/robust1/best_ema.pt",
    "runs/robust2/best_ema.pt",
)
ROBUST1_CKPT = "runs/robust1/best_ema.pt"
ROBUST2_CKPT = "runs/robust2/best_ema.pt"
OLD_ENS2_CKPTS: tuple[str, ...] = (
    "runs/big/last.pt",
    "runs/gc/best.pt",
)

ROUTER_CHOICES: tuple[str, ...] = ("v1", "v2")

_ARTEFACT_FAIL_PREFIXES: tuple[str, ...] = (
    "motion_ghost",
    "bg_ghost_",
    "pe_ghost_",
    "blur_",
    "low_resolution",
    "skull_residue",
    "bias_",
    "noise_",
    "alignment_",
    "intensity_scale_",
)


def route_name_from_ckpts(ckpts: Sequence[str | Path], router: str = "v2") -> str:
    """Return a concise canonical route identifier for the selected checkpoint list."""
    norms = {Path(c).as_posix().lower() for c in ckpts}
    has_big = any("big/" in n for n in norms)
    has_gc = any("gc/" in n for n in norms)
    has_r1 = any("robust1/" in n for n in norms)
    has_r2 = any("robust2/" in n for n in norms)
    if has_big and has_gc and has_r1 and has_r2:
        return "ens4"
    if has_big and has_gc and has_r1:
        return "ens3"
    if has_r1 and has_r2 and not has_big and not has_gc:
        return "robust_r1_r2"
    if has_r1 and len(norms) == 1:
        return "robust1"
    if has_big and has_gc and len(norms) == 2:
        return "legacy_ens2"
    return f"{router}_custom_{len(ckpts)}ckpt"


def choose_routed_checkpoints(
    arr: np.ndarray,
    triage_res: dict[str, Any],
    router: str = "v2",
) -> tuple[list[str], str, list[str]]:
    """Choose ensemble checkpoints from modality presence and post-repair artefact checks.

    router='v2' (default):
      - missing sequence -> robust1 + robust2
      - all 4 present + artefact FAIL -> ens4 (big + gc + robust1 + robust2)
      - all 4 present + no artefact FAIL -> ens3 (big + gc + robust1)
    router='v1' (legacy):
      - missing sequence or artefact FAIL -> robust1 + robust2
      - clean -> ens3
    """
    if router not in ROUTER_CHOICES:
        raise ValueError(f"Unsupported router='{router}'; expected one of {ROUTER_CHOICES}")

    b_any = np.any(arr != 0.0, axis=0)
    missing_mods: list[str] = []
    checks = triage_res.get("checks", {})
    for idx, m in enumerate(MODALITIES):
        dead_st = checks.get(f"dead_flat_{m}", {}).get("status", "OK")
        nz_ok = bool(np.any(b_any)) and (float(np.mean(arr[idx, b_any] != 0.0)) >= 0.05) and (float(arr[idx, b_any].std()) > 1e-6)
        if dead_st == "FAIL" or not nz_ok:
            missing_mods.append(m)

    artefact_fails = [
        k
        for k, v in checks.items()
        if v.get("status") == "FAIL" and k.startswith(_ARTEFACT_FAIL_PREFIXES)
    ]

    if router == "v1":
        if missing_mods or artefact_fails:
            ckpts = [ROBUST1_CKPT]
            if Path(ROBUST2_CKPT).is_file():
                ckpts.append(ROBUST2_CKPT)
            why_parts = []
            if missing_mods:
                why_parts.append(f"missing={','.join(missing_mods)}")
            if artefact_fails:
                why_parts.append(f"artefact_FAIL={','.join(artefact_fails[:4])}")
            route_reason = f"v1_robust_route ({'; '.join(why_parts)})"
            return ckpts, route_reason, missing_mods
        return list(ENS3_CKPTS), "v1_ens3_clean_route (all 4 modalities present, no artefact FAIL)", []

    # Router v2
    if missing_mods:
        ckpts = [ROBUST1_CKPT]
        if Path(ROBUST2_CKPT).is_file():
            ckpts.append(ROBUST2_CKPT)
        route_reason = f"v2_missing_seq (missing={','.join(missing_mods)})"
        return ckpts, route_reason, missing_mods

    if artefact_fails:
        ckpts = list(ENS4_CKPTS) if Path(ROBUST2_CKPT).is_file() else list(ENS3_CKPTS)
        route_reason = f"v2_artefact_fail (artefact_FAIL={','.join(artefact_fails[:4])})"
        return ckpts, route_reason, []

    return list(ENS3_CKPTS), "v2_clean (all 4 modalities present, no artefact FAIL)", []


def _sanitize_triage_for_missing(
    triage_res: dict[str, Any],
    missing_mods: list[str],
) -> dict[str, Any]:
    """Drop meaningless cross-channel checks (alignment/mixup/rel-bias) that compare against a zeroed missing channel."""
    if not missing_mods:
        return triage_res
    checks = dict(triage_res.get("checks", {}))
    filtered: dict[str, Any] = {}
    for k, v in checks.items():
        if k.startswith(("alignment_", "modality_mixup_", "bias_field_rel_", "bias_par_rel_")):
            if any(m in k for m in missing_mods):
                continue
        filtered[k] = v
    out = dict(triage_res)
    out["checks"] = filtered
    return out


def run_case2_pipeline(
    raw_arr: np.ndarray,
    header_info: dict[str, Any] | None,
    repair: bool = False,
    router: str = "v2",
    ckpts: Sequence[str | Path] | None = None,
    tta: str = "none",
    postproc_params: Any = None,
    thresholds_path: str | Path = "runs/guard/thresholds.json",
    ref2_path: str | Path = "runs/impact/ref_stats2.json",
    bundle_path: str | Path = "runs/repair/repair_bundle.pkl",
    bundle: dict[str, Any] | None = None,
    ref2_tuple: tuple[dict[str, Any], np.ndarray | None, np.ndarray | None] | None = None,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Run optional repair -> triage2 -> checkpoint router -> guard QA on a raw [4, D, H, W] volume."""
    t_start = time.perf_counter()
    pp = postproc_params if postproc_params is not None else DEFAULT_POSTPROC
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")

    if ref2_tuple is None:
        ref2, prior, tmpl = load_ref_stats2(ref2_path)
    else:
        ref2, prior, tmpl = ref2_tuple

    cur_arr = np.asarray(raw_arr, dtype=np.float32)
    cur_hdr = dict(header_info) if header_info is not None else None
    repair_log: dict[str, Any] = {"enabled": bool(repair), "applied": False, "actions": [], "repair_sec": 0.0}

    if repair:
        b = bundle if bundle is not None else load_repair_bundle(bundle_path)
        cur_arr, cur_hdr, rep_detail = repair_case(cur_arr, cur_hdr, b, device=dev)
        repair_log = {"enabled": True, **rep_detail}

    triage_res = triage_case2(
        cur_arr,
        header_info=cur_hdr,
        ref_stats2=ref2,
        atlas_prior_4mm=prior,
        atlas_tmpl_4mm=tmpl,
    )

    if ckpts is not None:
        routed_ckpts = [str(c) for c in ckpts]
        route_reason = "explicit_ckpts"
        route_name = "explicit"
        missing_mods = [m for idx, m in enumerate(MODALITIES) if not np.any(cur_arr[idx] != 0.0)]
    elif repair:
        routed_ckpts, route_reason, missing_mods = choose_routed_checkpoints(cur_arr, triage_res, router=router)
        route_name = route_name_from_ckpts(routed_ckpts, router=router)
    else:
        routed_ckpts = list(OLD_ENS2_CKPTS)
        route_reason = "default_legacy_ens2 (no --repair)"
        route_name = "legacy_ens2"
        missing_mods = [m for idx, m in enumerate(MODALITIES) if not np.any(cur_arr[idx] != 0.0)]

    triage_for_guard = _sanitize_triage_for_missing(triage_res, missing_mods) if repair else triage_res

    guard_res = guard_case(
        arr_raw_or_cached=cur_arr,
        header_info=cur_hdr,
        ckpt_list=routed_ckpts,
        ref_paths={"thresholds": thresholds_path, "triage_ref2": ref2_path},
        tta=tta,
        postproc_params=pp,
        triage_res=triage_for_guard,
        device=dev,
    )

    # Apply spec-exact region reliability notes when routed to robust1 on missing FLAIR / T1c
    rel = dict(guard_res["region_reliability"])
    if guard_res["verdict"] != "REJECT":
        if "t1c" in missing_mods:
            rel["ET"] = "unreliable"
            if rel["TC"] == "reliable":
                rel["TC"] = "uncertain"
        if "t2f" in missing_mods:
            rel["WT"] = "uncertain"

    total_sec = round(time.perf_counter() - t_start, 3)
    return {
        **guard_res,
        "region_reliability": rel,
        "repair": repair_log,
        "routing": {"router": router, "name": route_name, "ckpts": routed_ckpts, "reason": route_reason},
        "repaired_arr": cur_arr,
        "repaired_header": cur_hdr,
        "timing": {
            **guard_res["timing"],
            "repair_sec": float(repair_log.get("repair_sec", 0.0)),
            "end_to_end_sec": total_sec,
        },
    }


def run_case2_cli(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    case_dir = Path(args.case_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if (not args.allow_cpu and torch.cuda.is_available()) else "cpu")
    postproc = DEFAULT_POSTPROC
    if args.postproc_json is not None:
        raw_pp = json.loads(Path(args.postproc_json).read_text(encoding="utf-8"))
        if isinstance(raw_pp, dict) and isinstance(raw_pp.get("params"), dict):
            raw_pp = raw_pp["params"]
        postproc = params_from_dict(raw_pp)

    cid, raw_arr, header_info, ref_img = _load_case_dir(case_dir)
    res = run_case2_pipeline(
        raw_arr=raw_arr,
        header_info=header_info,
        repair=bool(args.repair),
        router=args.router,
        ckpts=args.ckpts,
        tta=args.tta,
        postproc_params=postproc,
        thresholds_path=args.thresholds,
        ref2_path=args.ref2_path,
        bundle_path=args.bundle_path,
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

    nii_path = out_dir / f"{cid}.nii.gz"
    if ref_img is not None and tuple(int(v) for v in ref_img.shape) == orig_shape:
        hdr = ref_img.header.copy()
        hdr.set_data_dtype(np.uint8)
        out_img = nib.Nifti1Image(full_pred, ref_img.affine, header=hdr)
    else:
        out_img = nib.Nifti1Image(full_pred, np.eye(4, dtype=np.float64))
    nib.save(out_img, str(nii_path))

    png_path = out_dir / "montage.png"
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

    total_wall = round(time.perf_counter() - t0, 3)
    rep = res["repair"]
    repair_summary = {
        "enabled": rep.get("enabled", False),
        "any_applied": rep.get("any_applied", False),
        "actions": rep.get("actions", []),
        "repair_sec": rep.get("repair_sec", 0.0),
    }

    report_json = {
        "case_id": cid,
        "repair": repair_summary,
        "routing": res["routing"],
        "ckpts": res["routing"]["ckpts"],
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
        "outputs": {"nifti": str(nii_path), "montage": str(png_path)},
    }
    (out_dir / "report.json").write_text(json.dumps(report_json, indent=2), encoding="utf-8")

    rel = res["region_reliability"]
    pl = res["plausibility"]
    dis = res["disagreement"]
    ood = res["ood"]
    md_lines = [
        f"# QA & Adaptive Segmentation Report: `{cid}`",
        "",
        f"- **Final Verdict:** `{res['verdict']}`",
        f"- **Recommended Action:** {res['recommended_action']}",
        f"- **Auto-Repair (`--repair={args.repair}`):** `{'; '.join(repair_summary['actions']) if repair_summary['actions'] else 'None needed'}`",
        f"- **Model Routing:** `router={res['routing']['router']}`, `route={res['routing']['name']}`, `reason={res['routing']['reason']}` -> `{res['routing']['ckpts']}`",
        f"- **End-to-End Runtime:** `{total_wall:.2f}s` (`repair={res['timing']['repair_sec']:.2f}s`, `triage={res['timing']['triage_sec']:.2f}s`, `preprocess={res['timing']['preprocess_sec']:.2f}s`, `infer={res['timing']['infer_sec']:.2f}s`, `tta={args.tta}`)",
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
    (out_dir / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"[{cid}] verdict={res['verdict']} | route={res['routing']['name']} "
        f"({len(res['routing']['ckpts'])}ckpt, {res['routing']['reason']}) | "
        f"WT={rel['WT']} TC={rel['TC']} ET={rel['ET']} | wall={total_wall:.2f}s | out={out_dir}",
        flush=True,
    )
    return report_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Finals-day adaptive segmentation pipeline with --repair & routing.")
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repair", action="store_true", help="Enable auto-repair (orient, unswap, NMI align) & smart router.")
    parser.add_argument("--router", choices=list(ROUTER_CHOICES), default="v2", help="Routing policy when --repair is set (default: v2).")
    parser.add_argument("--ckpts", nargs="+", default=None, help="Optional explicit checkpoint list overriding router.")
    parser.add_argument("--tta", choices=["none", "flip8"], default="none")
    parser.add_argument("--postproc-json", type=Path, default=None)
    parser.add_argument("--thresholds", type=Path, default=Path("runs/guard/thresholds.json"))
    parser.add_argument("--ref2-path", type=Path, default=Path("runs/impact/ref_stats2.json"))
    parser.add_argument("--bundle-path", type=Path, default=Path("runs/repair/repair_bundle.pkl"))
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    run_case2_cli(args)


if __name__ == "__main__":
    main()
