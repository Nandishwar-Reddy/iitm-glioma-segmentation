"""Extended MRI quality triage (Part A): background/PE ghosting and N4-like parenchyma bias checks."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import ndimage

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.triage import (  # noqa: E402
    EXPECTED_SHAPE,
    MODALITIES,
    _MEDICAL_MEANINGS,
    _finalize_verdict,
    _rob_z,
    load_raw_case,
    load_ref_stats,
    triage_case,
)

_STRUCT_6 = ndimage.generate_binary_structure(3, 1)


def _extract_part_a_features(arr: np.ndarray) -> dict[str, float]:
    """Extract out-of-brain ghost energy, PE-axis ghosting, and N4-like parenchyma bias features."""
    feats: dict[str, float] = {}
    b_any = np.any(arr != 0.0, axis=0)
    if int(b_any.sum()) < 1000:
        return feats

    cnt_nz = np.sum(arr != 0.0, axis=0)
    core = cnt_nz >= 3
    if int(core.sum()) < 1000:
        core = b_any

    arr2 = arr[:, ::2, ::2, ::2]
    b2_any = b_any[::2, ::2, ::2]
    c2 = core[::2, ::2, ::2]
    er2 = ndimage.binary_erosion(c2, structure=_STRUCT_6, iterations=2)
    if int(er2.sum()) < 100:
        er2 = c2

    margin_core = ndimage.binary_dilation(c2, structure=_STRUCT_6, iterations=7) & (~c2)
    margin_any = ndimage.binary_dilation(b2_any, structure=_STRUCT_6, iterations=4) & (~b2_any)

    # Phase-encode strip masks along X (ax0) and Y (ax1): outside core brain, aligned with brain extent in the other axes
    proj_yz = c2.any(axis=0, keepdims=True)  # [1, H2, W2] -> ghosts along X stay within brain Y,Z bounds
    proj_xz = c2.any(axis=1, keepdims=True)  # [D2, 1, W2] -> ghosts along Y stay within brain X,Z bounds
    pe_x_strip = margin_core & proj_yz
    pe_y_strip = margin_core & proj_xz

    pos_masks: list[np.ndarray] = []
    par_masks: list[np.ndarray] = []

    for c, m in enumerate(MODALITIES):
        v2 = arr2[c]
        vb = v2[c2]
        if vb.size == 0 or float(vb.std()) < 1e-6:
            feats[f"bg_ghost_core_{m}"] = 0.0
            feats[f"bg_ghost_any_{m}"] = 0.0
            feats[f"pe_ghost_max_{m}"] = 0.0
            feats[f"bias_n4_par_{m}"] = 0.0
            pos_masks.append(np.zeros_like(c2, dtype=bool))
            par_masks.append(np.zeros_like(c2, dtype=bool))
            continue

        p25, p30, p75, p80 = (float(x) for x in np.percentile(vb, [25.0, 30.0, 75.0, 80.0]))
        iqr = max(p75 - p25, 1e-6)

        bg_core = float(np.mean(np.abs(v2[margin_core]))) / iqr if np.any(margin_core) else 0.0
        bg_any = float(np.mean(np.abs(v2[margin_any]))) / iqr if np.any(margin_any) else 0.0
        pe_x = float(np.mean(np.abs(v2[pe_x_strip]))) / iqr if np.any(pe_x_strip) else 0.0
        pe_y = float(np.mean(np.abs(v2[pe_y_strip]))) / iqr if np.any(pe_y_strip) else 0.0
        feats[f"bg_ghost_core_{m}"] = bg_core
        feats[f"bg_ghost_any_{m}"] = bg_any
        feats[f"pe_ghost_max_{m}"] = max(pe_x, pe_y)

        # N4-like 20mm low-frequency fit inside parenchyma band [p30..p80] (normalizes out CSF & bright enhancement)
        pos = c2 & (v2 > 1e-5)
        par = pos & (v2 >= p30) & (v2 <= p80)
        pos_masks.append(pos)
        par_masks.append(par)
        if int(par.sum()) > 100 and int(er2.sum()) > 50:
            lv = np.zeros_like(v2, dtype=np.float32)
            lv[par] = np.log(v2[par])
            num = ndimage.gaussian_filter(lv, sigma=10.0, mode="constant", cval=0.0)
            den = ndimage.gaussian_filter(par.astype(np.float32), sigma=10.0, mode="constant", cval=0.0)
            sm = num / np.maximum(den, 1e-5)
            feats[f"bias_n4_par_{m}"] = float(np.std(sm[er2]))
        else:
            feats[f"bias_n4_par_{m}"] = 0.0

    # Relative N4 parenchyma bias between T1c & T1n, and between T2w & T2f (anatomy cancels!)
    for a_i, b_i, pname in ((1, 0, "t1c_t1n"), (2, 3, "t2w_t2f")):
        shared_par = (par_masks[a_i] | par_masks[b_i]) & pos_masks[a_i] & pos_masks[b_i]
        if int(shared_par.sum()) > 100 and int(er2.sum()) > 50:
            lr = np.zeros_like(arr2[0], dtype=np.float32)
            lr[shared_par] = np.log(arr2[a_i, shared_par] / arr2[b_i, shared_par])
            num_r = ndimage.gaussian_filter(lr, sigma=10.0, mode="constant", cval=0.0)
            den_r = ndimage.gaussian_filter(shared_par.astype(np.float32), sigma=10.0, mode="constant", cval=0.0)
            sm_r = num_r / np.maximum(den_r, 1e-5)
            feats[f"bias_par_rel_{pname}"] = float(np.std(sm_r[er2]))
        else:
            feats[f"bias_par_rel_{pname}"] = 0.0

    return feats


def _ref2_worker(task: tuple[str, str]) -> dict[str, Any]:
    data_root, cid = task
    arr, _ = load_raw_case(data_root, cid, split="train")
    feats = _extract_part_a_features(arr)
    feats["case_id"] = cid
    return feats


def build_ref_stats2(
    base_ref_path: str | Path = "runs/triage/ref_stats.json",
    data_root: str | Path = "participants/participants",
    out_path: str | Path = "runs/impact/ref_stats2.json",
    n_workers: int = 4,
) -> dict[str, Any]:
    """Compute Part A ghost & N4 bias reference stats on the 100 train ref cases."""
    t0 = time.perf_counter()
    base_ref, _, _ = load_ref_stats(base_ref_path)
    case_ids = list(base_ref["case_ids"])

    tasks = [(str(data_root), cid) for cid in case_ids]
    if n_workers <= 1:
        rows = [_ref2_worker(t) for t in tasks]
    else:
        with mp.Pool(processes=n_workers, maxtasksperchild=15) as pool:
            rows = list(pool.imap_unordered(_ref2_worker, tasks))

    df = pd.DataFrame(rows).sort_values("case_id").reset_index(drop=True)
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_p.parent / "ref2_train_features.csv", index=False)

    part_a_stats: dict[str, dict[str, float]] = {}
    exact_zero_fracs: dict[str, float] = {}
    for col in df.columns:
        if col == "case_id":
            continue
        vals = df[col].to_numpy(dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        part_a_stats[col] = {
            "median": med,
            "mad": mad,
            "robust_sd": max(1.4826 * mad, 1e-6),
            "p01": float(np.percentile(vals, 1.0)),
            "p05": float(np.percentile(vals, 5.0)),
            "p95": float(np.percentile(vals, 95.0)),
            "p99": float(np.percentile(vals, 99.0)),
            "min": float(vals.min()),
            "max": float(vals.max()),
        }
        if "ghost" in col:
            exact_zero_fracs[col] = float(np.mean(vals == 0.0))

    payload = {
        **base_ref,
        "part_a_metrics": part_a_stats,
        "ghost_exact_zero_frac_in_100_train": exact_zero_fracs,
        "part_a_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved ref_stats2 ({len(case_ids)} train cases) in {payload['part_a_elapsed_sec']}s -> {out_p}", flush=True)
    print("Exact-zero background ghost fraction in 100 clean train cases:", flush=True)
    for k, frac in sorted(exact_zero_fracs.items()):
        print(f"  {k:24s}: {100.0 * frac:.1f}% ({int(round(frac * len(case_ids)))}/{len(case_ids)})", flush=True)
    return payload


def load_ref_stats2(ref_path: str | Path = "runs/impact/ref_stats2.json") -> tuple[dict[str, Any], np.ndarray | None, np.ndarray | None]:
    """Load ref_stats2.json and its companion 4mm atlas template."""
    return load_ref_stats(ref_path)


def triage_case2(
    arr: np.ndarray,
    header_info: dict[str, Any] | None = None,
    ref_stats2: dict[str, Any] | None = None,
    atlas_prior_4mm: np.ndarray | None = None,
    atlas_tmpl_4mm: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run triage_case plus enhanced Part A background/PE ghost and N4 parenchyma bias checks."""
    t0 = time.perf_counter()
    if ref_stats2 is None:
        ref_stats2, atlas_prior_4mm, atlas_tmpl_4mm = load_ref_stats2()

    base_res = triage_case(
        arr,
        header_info=header_info,
        ref_stats=ref_stats2,
        atlas_prior_4mm=atlas_prior_4mm,
        atlas_tmpl_4mm=atlas_tmpl_4mm,
    )
    if arr.ndim != 4 or arr.shape != EXPECTED_SHAPE or not np.all(np.isfinite(arr)):
        return base_res

    pa_stats = ref_stats2.get("part_a_metrics", {})
    if not pa_stats:
        return base_res

    feats = _extract_part_a_features(arr)
    if not feats:
        return base_res

    # Rebuild checks list with _sev_score preserved cleanly
    checks: list[dict[str, Any]] = []
    for cname, cobj in base_res["checks"].items():
        st = cobj["status"]
        sev = 50.0 if st == "FAIL" else (10.0 if st == "WARN" else 0.0)
        checks.append({**cobj, "_sev_score": sev})

    # Replace old motion_ghost_<m> & bias_field_* checks? No, keep all existing checks and ADD the Part A checks!
    # 1. Background & PE-axis ghost checks per modality
    for m in MODALITIES:
        bg_c = feats[f"bg_ghost_core_{m}"]
        bg_a = feats[f"bg_ghost_any_{m}"]
        pe_m = feats[f"pe_ghost_max_{m}"]
        max_g = max(bg_c, bg_a, pe_m)
        # Note clean train background ghost energy is 0.0 in ~95-100% of cases; use empirical max + physical floor
        warn_thr = max(0.010, pa_stats[f"bg_ghost_core_{m}"]["p99"] + 0.005)
        fail_thr = max(0.040, pa_stats[f"bg_ghost_core_{m}"]["max"] + 0.025)
        st = "OK"
        msg = f"{m} background and phase-encode margins clear of ghosting."
        sev = 0.0
        if max_g > fail_thr:
            st = "FAIL"
            sev = 40.0 + 100.0 * max_g
            msg = f"{m} severe out-of-brain/PE-axis motion ghosting (bg_core={bg_c:.4f}, pe={pe_m:.4f} > {fail_thr:.3f})"
        elif max_g > warn_thr:
            st = "WARN"
            sev = 15.0 + 50.0 * max_g
            msg = f"{m} out-of-brain/PE-axis motion ghosting (bg_core={bg_c:.4f}, pe={pe_m:.4f} > {warn_thr:.3f})"
        checks.append(
            {
                "name": f"motion_ghost2_{m}",
                "value": {"bg_core": round(bg_c, 4), "bg_any": round(bg_a, 4), "pe_max": round(pe_m, 4)},
                "status": st,
                "threshold": f"max <= {warn_thr:.3f} (FAIL > {fail_thr:.3f})",
                "message_plain_english": msg,
                "medical_meaning": _MEDICAL_MEANINGS["motion_ghost"],
                "_sev_score": sev,
            }
        )

    # 2. N4-like parenchyma bias checks (per channel + relative T1c/T1n & T2w/T2f)
    for m in MODALITIES:
        bp = feats[f"bias_n4_par_{m}"]
        st_stat = pa_stats[f"bias_n4_par_{m}"]
        z_bp = _rob_z(bp, st_stat)
        warn_b = max(st_stat["p99"] + 0.002, st_stat["median"] + 4.2 * st_stat["robust_sd"])
        fail_b = max(st_stat["max"] + 0.005, st_stat["median"] + 6.0 * st_stat["robust_sd"])
        st = "OK"
        msg = f"{m} N4 parenchyma bias field uniform (cv={bp:.4f})."
        sev = 0.0
        if bp > fail_b:
            st = "FAIL"
            sev = max(z_bp, 25.0)
            msg = f"{m} strong parenchyma bias field (n4_par_cv={bp:.4f}, z={z_bp:.1f})"
        elif bp > warn_b:
            st = "WARN"
            sev = max(z_bp, 10.0)
            msg = f"{m} moderate parenchyma bias field (n4_par_cv={bp:.4f}, z={z_bp:.1f})"
        checks.append(
            {
                "name": f"bias_n4_par_{m}",
                "value": round(bp, 4),
                "status": st,
                "threshold": f"<= {warn_b:.4f} (FAIL > {fail_b:.4f})",
                "message_plain_english": msg,
                "medical_meaning": _MEDICAL_MEANINGS["bias_field"],
                "_sev_score": sev,
            }
        )

    for pname in ("t1c_t1n", "t2w_t2f"):
        br = feats[f"bias_par_rel_{pname}"]
        st_stat = pa_stats[f"bias_par_rel_{pname}"]
        z_br = _rob_z(br, st_stat)
        warn_r = st_stat["median"] + 3.6 * st_stat["robust_sd"]
        fail_r = st_stat["median"] + 5.2 * st_stat["robust_sd"]
        st = "OK"
        msg = f"Relative parenchyma bias ({pname}) uniform (cv={br:.4f})."
        sev = 0.0
        if br > fail_r:
            st = "FAIL"
            sev = max(z_br, 25.0)
            msg = f"Strong differential parenchyma bias {pname} (rel_cv={br:.4f}, z={z_br:.1f})"
        elif br > warn_r:
            st = "WARN"
            sev = max(z_br, 10.0)
            msg = f"Differential parenchyma bias {pname} (rel_cv={br:.4f}, z={z_br:.1f})"
        checks.append(
            {
                "name": f"bias_par_rel_{pname}",
                "value": round(br, 4),
                "status": st,
                "threshold": f"<= {warn_r:.4f} (FAIL > {fail_r:.4f})",
                "message_plain_english": msg,
                "medical_meaning": _MEDICAL_MEANINGS["bias_field"],
                "_sev_score": sev,
            }
        )

    return _finalize_verdict(checks, t0)
