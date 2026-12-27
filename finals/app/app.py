#!/usr/bin/env python3
"""Offline judge-walkthrough web app for the IITM Glioma Segmentation pipeline."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _APP_DIR.parent
for _p in (str(_PROJECT_ROOT), str(_APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_data import load_failure_atlas_entries  # noqa: E402
from pipeline_bridge import (  # noqa: E402
    HEADLINE_CORRUPTIONS,
    PRECOMPUTE_DIR,
    get_val69_ids,
    load_case_from_folder_or_id,
    load_precomputed_result,
    run_full_demo_case,
)
from src.triage import MODALITIES  # noqa: E402

st.set_page_config(
    page_title="IITM Glioma QA & Adaptive Segmentation",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-safe translucent CSS (compatible with both Streamlit light and dark themes)
st.markdown(
    """
<style>
.qa-card {
    border: 1px solid rgba(128, 128, 128, 0.30);
    border-radius: 10px;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.8rem;
    background-color: rgba(128, 128, 128, 0.06);
}
.verdict-ok {
    border-left: 6px solid #1f9d55;
    background-color: rgba(31, 157, 85, 0.12);
}
.verdict-review {
    border-left: 6px solid #d97706;
    background-color: rgba(217, 119, 6, 0.14);
}
.verdict-reject {
    border-left: 6px solid #dc2626;
    background-color: rgba(220, 38, 38, 0.14);
}
.badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.82rem;
    font-weight: 600;
    margin-right: 6px;
}
.badge-ok { background: rgba(31, 157, 85, 0.20); color: inherit; border: 1px solid #1f9d55; }
.badge-warn { background: rgba(217, 119, 6, 0.22); color: inherit; border: 1px solid #d97706; }
.badge-fail { background: rgba(220, 38, 38, 0.22); color: inherit; border: 1px solid #dc2626; }
.explain-line {
    font-size: 0.95rem;
    opacity: 0.90;
    margin-bottom: 0.65rem;
    padding-left: 0.5rem;
    border-left: 3px solid rgba(128, 128, 128, 0.45);
}
</style>
""",
    unsafe_allow_html=True,
)


def _render_slice_png(
    bg_slice: np.ndarray,
    overlay_labels: np.ndarray | None = None,
    show_ncr: bool = True,
    show_ed: bool = True,
    show_et: bool = True,
    opacity: float = 0.55,
    low_pct: float = 1.0,
    high_pct: float = 99.5,
    crop_rect: tuple[int, int, int, int] | None = None,
    title: str = "",
) -> bytes:
    fig, ax = plt.subplots(figsize=(4.4, 4.4), dpi=125)
    nz = bg_slice[bg_slice != 0]
    if nz.size > 0:
        vmin = float(np.percentile(nz, low_pct))
        vmax = float(np.percentile(nz, high_pct))
    else:
        vmin, vmax = 0.0, 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    ax.imshow(np.rot90(bg_slice), cmap="gray", vmin=vmin, vmax=vmax)

    if overlay_labels is not None:
        ov = np.rot90(overlay_labels)
        rgba = np.zeros((*ov.shape, 4), dtype=np.float32)
        if show_ncr:
            rgba[ov == 1] = [1.0, 0.20, 0.20, opacity]
        if show_ed:
            rgba[ov == 2] = [0.20, 0.90, 0.25, opacity * 0.85]
        if show_et:
            rgba[ov == 3] = [1.0, 0.90, 0.10, min(0.95, opacity + 0.1)]
        ax.imshow(rgba)

    if crop_rect is not None:
        import matplotlib.patches as patches
        # rot90 maps [x, y] -> row=(orig_h - 1 - y), col=x; so y in [y0, y1) spans rows [orig_h - y1, orig_h - y0)
        x0, x1, y0, y1 = crop_rect[0], crop_rect[1], crop_rect[2], crop_rect[3]
        orig_h = bg_slice.shape[1]
        row_top = orig_h - y1
        rect = patches.Rectangle((x0, row_top), x1 - x0, y1 - y0, linewidth=1.8, edgecolor="#38bdf8", facecolor="none", linestyle="--")
        ax.add_patch(rect)

    if title:
        ax.set_title(title, fontsize=9.5)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def _render_heatmap_png(
    bg_slice: np.ndarray,
    heat_slice: np.ndarray,
    title: str = "Uncertainty Map",
) -> bytes:
    fig, ax = plt.subplots(figsize=(4.8, 4.4), dpi=125)
    nz = bg_slice[bg_slice != 0]
    vmin, vmax = (float(np.percentile(nz, 1.0)), float(np.percentile(nz, 99.5))) if nz.size > 0 else (0.0, 1.0)
    if vmax <= vmin:
        vmax = vmin + 1.0
    ax.imshow(np.rot90(bg_slice), cmap="gray", vmin=vmin, vmax=vmax)
    hs = np.rot90(heat_slice)
    umax = max(float(np.max(hs)), 0.05)
    masked = np.ma.masked_where(hs <= 0.01 * umax, hs)
    im = ax.imshow(masked, cmap="magma", vmin=0.0, vmax=umax, alpha=0.80)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title(title, fontsize=9.5)
    ax.axis("off")
    fig.tight_layout(pad=0.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def _verdict_css_class(verdict: str) -> str:
    return {"OK": "verdict-ok", "REVIEW": "verdict-review", "REJECT": "verdict-reject"}.get(verdict, "")


def _rel_badge_html(label: str, status: str) -> str:
    cls = {"reliable": "badge-ok", "uncertain": "badge-warn", "unreliable": "badge-fail"}.get(status, "badge-warn")
    return f"<span class='badge {cls}'>{html.escape(label)}: {html.escape(status.upper())}</span>"


def _paste_crop(lbl_crop: np.ndarray, c0: list[int], c1: list[int], orig_shape: list[int]) -> np.ndarray:
    out = np.zeros(tuple(orig_shape), dtype=lbl_crop.dtype)
    try:
        out[c0[0]:c1[0], c0[1]:c1[1], c0[2]:c1[2]] = lbl_crop
    except Exception:
        pass
    return out


def _build_export_markdown(res: dict[str, Any]) -> str:
    rel = res["region_reliability"]
    pl = res["plausibility"]
    dis = res["disagreement"]
    ood = res["ood"]
    rep_acts = "; ".join(res["repair"]["actions"]) if res["repair"]["actions"] else "None"
    lines = [
        f"# IITM Glioma QA & Segmentation Report: `{res['case_id']}`",
        "",
        f"- **Simulation / Input:** `{res['sim_cfg'].get('sim_type', 'clean')}`",
        f"- **Verdict:** `{res['verdict']}`",
        f"- **Recommended Action:** {res['recommended_action']}",
        f"- **Auto-Repair:** {rep_acts}",
        f"- **Model Routing:** `{res['routing']['reason']}` -> `{res['routing']['model_names']}`",
        f"- **Per-Region Reliability:** WT=`{rel['WT']}`, TC=`{rel['TC']}`, ET=`{rel['ET']}`",
        "",
        "## What a Radiologist Should Check",
    ]
    for tip in res["radiologist_checks"]:
        lines.append(f"- {tip}")
    lines.extend(["", "## Flagged Signals"])
    if res["reasons"]:
        for r in res["reasons"]:
            lines.append(f"- {r}")
    else:
        lines.append("- None (all QA checks OK).")
    lines.extend([
        "",
        "## Predicted Volumes & Uncertainty",
        f"- Volumes (mL): WT=`{pl['wt_vol_ml']:.2f}`, TC=`{pl['tc_vol_ml']:.2f}`, ET=`{pl['et_vol_ml']:.2f}`",
        f"- Components (26-conn): WT=`{pl['wt_n_cc']}`, ET=`{pl['et_n_cc']}`, border frac=`{pl['wt_border_frac']:.4f}`",
        (
            f"- Ensemble Disagreement: WT Dice=`{dis['wt_dice']:.4f}`, ET Dice=`{dis['et_dice']:.4f}`, Prob MAE=`{dis['prob_mae']:.4f}`"
            if dis.get("wt_dice") is not None
            else "- Ensemble Disagreement: Unavailable (single-model robust route)"
        ),
        (
            f"- OOD (mean): Maha_global=`{ood['maha_global_mean']:.2f}`, kNN_global=`{ood['knn_global_mean']:.4f}`, Maha_tumour=`{ood['maha_tumour_mean']:.2f}`"
            if "maha_global_mean" in ood
            else "- OOD (mean): Unavailable"
        ),
    ])
    if res.get("scores"):
        sc = res["scores"]
        lines.extend([
            "",
            "## Ground-Truth Score (Official /85 Metric)",
            f"- **Full Pipeline TOTAL:** `{sc['total_points']:.2f}` (WT Dice=`{sc['dice_WT']:.4f}`, TC=`{sc['dice_TC']:.4f}`, ET=`{sc['dice_ET']:.4f}`, Lesion=`{sc['lesion_sens']:.4f}`, FP=`{sc['fp_cm3']:.3f} cm3`)",
        ])
    return "\n".join(lines) + "\n"


def _build_export_html(res: dict[str, Any], md_text: str) -> str:
    rel = res["region_reliability"]
    checks_li = "".join(f"<li>{html.escape(c)}</li>" for c in res["radiologist_checks"])
    reasons_li = "".join(f"<li>{html.escape(r)}</li>" for r in res["reasons"]) or "<li>None (all checks OK)</li>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>QA Report - {html.escape(res['case_id'])}</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:860px;margin:24px auto;line-height:1.5;color:#1e293b;padding:0 16px}}
.box{{border:1px solid #cbd5e1;border-radius:8px;padding:14px 18px;margin:12px 0;background:#f8fafc}}
h1{{margin-bottom:4px}} table{{border-collapse:collapse;width:100%}} td,th{{border:1px solid #cbd5e1;padding:6px 10px;text-align:left}}</style></head>
<body>
<h1>IITM Glioma QA Report: {html.escape(res['case_id'])}</h1>
<p><strong>Verdict:</strong> {html.escape(res['verdict'])} | <strong>Route:</strong> {html.escape(', '.join(res['routing']['model_names']))} | <strong>WT/TC/ET Reliability:</strong> {html.escape(rel['WT'])} / {html.escape(rel['TC'])} / {html.escape(rel['ET'])}</p>
<div class="box"><strong>Recommended Action:</strong> {html.escape(res['recommended_action'])}</div>
<h3>What a Radiologist Should Check</h3><ul>{checks_li}</ul>
<h3>Flagged QA Signals</h3><ul>{reasons_li}</ul>
<h3>Full Markdown Summary</h3><pre style="white-space:pre-wrap;background:#f1f5f9;padding:12px;border-radius:6px">{html.escape(md_text)}</pre>
</body></html>"""


def _build_nifti_bytes(res: dict[str, Any]) -> bytes:
    import tempfile
    pp = res["preprocessing"]
    pred_full = _paste_crop(res["predictions"]["ens_labels_crop"], pp["crop_start"], pp["crop_end"], pp["original_shape"])
    hdr = res.get("header_info")
    aff = np.asarray(hdr["affine"], dtype=np.float64) if (hdr and "affine" in hdr) else np.eye(4, dtype=np.float64)
    img = nib.Nifti1Image(pred_full.astype(np.uint8), aff)
    img.set_data_dtype(np.uint8)
    with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as tf:
        tmp_p = tf.name
    try:
        nib.save(img, tmp_p)
        return Path(tmp_p).read_bytes()
    finally:
        if os.path.exists(tmp_p):
            os.remove(tmp_p)


def _precomputed_map() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    if not PRECOMPUTE_DIR.is_dir():
        return out
    for cdir in PRECOMPUTE_DIR.iterdir():
        if cdir.is_dir():
            conds = {p.stem for p in cdir.glob("*.json")}
            if conds:
                out[cdir.name] = conds
    return out


def _render_failure_atlas_page() -> None:
    st.title("Failure Atlas — MRI Quality Failures, Detection & Benchmarks")
    st.caption(
        "Empirical numbers pulled directly from measured CSV/MD outputs "
        "(runs/impact, runs/robust1_eval, runs/repair/e2e). Any unmeasured metric is explicitly marked 'not measured'."
    )
    entries = load_failure_atlas_entries()

    # Compact overview table first
    rows = []
    for e in entries:
        n = e["numbers"]
        rows.append({
            "Failure": e["title"],
            "Impact20 Old TOTAL": n["impact20_old_TOTAL"],
            "Impact20 Drop": n["impact20_drop"],
            "Triage Det (20)": n["impact20_triage_det"],
            "r1 EMA (12)": n["r1_12_ema_TOTAL"],
            "E2E Old -> New (12)": f"{n['e2e12_old_TOTAL']} -> {n['e2e12_new_TOTAL']}" if n["e2e12_new_TOTAL"] != "not measured" else "not measured",
            "E2E HoK Old -> New": f"{n['e2e12_old_hok']} -> {n['e2e12_new_hok']}" if n["e2e12_new_hok"] != "not measured" else "not measured",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.divider()
    for e in entries:
        with st.expander(e["title"], expanded=(e["key"] in ("drop_t1c", "swap_modalities", "wrong_orientation", "misalign"))):
            c_txt, c_img1, c_img2 = st.columns([1.4, 1.0, 1.0])
            n = e["numbers"]
            with c_txt:
                st.markdown(f"**Medical Cause:** {e['medical_cause']}")
                st.markdown(f"**How Detected:** {e['detection']}")
                st.markdown(f"**How Handled:** {e['handling']}")
                st.markdown(
                    f"**Measured Numbers (`clean_ref_20={n['clean_ref_20']}`):**  \n"
                    f"- `Impact Benchmark (n=20, {n['impact20_spec']})`: Old TOTAL=`{n['impact20_old_TOTAL']}`, Drop=`{n['impact20_drop']}`, Triage Det=`{n['impact20_triage_det']}`  \n"
                    f"- `Robust1 Benchmark (n=12)`: Old=`{n['r1_12_old_TOTAL']}`, r1_ema=`{n['r1_12_ema_TOTAL']}`, ens3=`{n['r1_12_ens3_TOTAL']}`  \n"
                    f"- `E2E Pipeline (n=12)`: Old=`{n['e2e12_old_TOTAL']}` -> New=`{n['e2e12_new_TOTAL']}` (Delta=`{n['e2e12_delta']}`), HoK Old=`{n['e2e12_old_hok']}` -> New=`{n['e2e12_new_hok']}`  \n"
                    f"- *Note:* {n['extra_note']}"
                )
            with c_img1:
                if e["triage_img"]:
                    st.image(e["triage_img"], caption="Triage Input Visualization", width="stretch")
                else:
                    st.info("Triage montage: not measured")
            with c_img2:
                if e["impact_img"]:
                    st.image(e["impact_img"], caption="Segmentation Impact (R2-0028)", width="stretch")
                else:
                    st.info("Segmentation impact viz: not measured")


def _render_walkthrough_page() -> None:
    val69 = get_val69_ids()
    pre_map = _precomputed_map()

    st.sidebar.subheader("1. Select Case")
    source_mode = st.sidebar.radio("Case Source", ["Val-69 Dataset", "Custom Folder Path"], index=0)

    selected_cid: str | None = None
    custom_dir: str | None = None
    if source_mode == "Val-69 Dataset":
        default_idx = val69.index("R2-0095") if "R2-0095" in val69 else 0
        selected_cid = st.sidebar.selectbox(
            "Validation Case ID",
            options=val69,
            index=default_idx,
            format_func=lambda cid: f"{cid} [Precomputed]" if cid in pre_map else cid,
        )
    else:
        custom_dir = st.sidebar.text_input(
            "Case Folder Path (containing *_t1n/_t1c/_t2w/_t2f.nii.gz)",
            value="participants/participants/train/R2-0095",
        )

    st.sidebar.subheader("2. Simulate a Problem")
    sim_options = {
        "clean": "Clean (none)",
        "drop_modality": "Drop Modality",
        "gaussian_blur": "Gaussian Blur",
        "motion_ghost2": "Motion Ghosting (corrupt2)",
        "bias_field": "Bias Field",
        "noise": "Rician Noise",
        "skull_residue": "Skull Residue",
        "misalign": "Misalign Modality",
        "swap_modalities": "Swap Two Sequences",
        "wrong_orientation": "Wrong Orientation / Axis Flip",
        "low_resolution": "Thick Slices (Low Z-Res)",
        "lesion_insert": "Ring / Look-Alike Lesion",
    }
    sim_type = st.sidebar.selectbox("Simulation Type", list(sim_options.keys()), format_func=lambda k: sim_options[k])
    severity = st.sidebar.slider("Severity", 0.0, 1.0, 0.50, 0.05)

    mod_idx = 1
    swap_pair = (0, 2)
    orient_mode = "flip_ap"
    lesion_kind = "t1c_ring"
    if sim_type in ("drop_modality", "motion_ghost2", "bias_field", "noise", "misalign"):
        mod_idx = st.sidebar.selectbox("Target Modality", [0, 1, 2, 3], index=1, format_func=lambda i: MODALITIES[i])
    elif sim_type == "swap_modalities":
        sp_choice = st.sidebar.selectbox("Swapped Pair", ["0-2 (T1n <-> T2w)", "0-1 (T1n <-> T1c)", "1-3 (T1c <-> T2f)", "2-3 (T2w <-> T2f)"])
        swap_pair = tuple(int(v) for v in sp_choice.split(" ")[0].split("-"))  # type: ignore[assignment]
    elif sim_type == "wrong_orientation":
        orient_mode = st.sidebar.selectbox("Orientation Mode", ["flip_ap", "flip_lr", "flip_si", "transpose_hw", "transpose_dh"])
    elif sim_type == "lesion_insert":
        lesion_kind = st.sidebar.selectbox("Synthetic Lesion Type", ["t1c_ring", "t2f_hyper", "cavity_all"])

    compare_mode = st.sidebar.checkbox("Comparison Mode (Old run_case vs Full Pipeline)", value=True)
    run_btn = st.sidebar.button("Run / Load Pipeline", type="primary", width="stretch")

    # Map current controls to headline cache ID if exact match exists
    headline_match: str | None = None
    if source_mode == "Val-69 Dataset":
        if sim_type == "clean":
            headline_match = "clean"
        elif sim_type == "drop_modality" and mod_idx == 1:
            headline_match = "drop_t1c"
        elif sim_type == "drop_modality" and mod_idx == 3:
            headline_match = "drop_t2f"
        elif sim_type == "motion_ghost2" and mod_idx == 1 and abs(severity - 0.5) < 1e-6:
            headline_match = "motion_ghost2_mod"
        elif sim_type == "swap_modalities" and swap_pair == (0, 2):
            headline_match = "swap_t1n_t2w"
        elif sim_type == "wrong_orientation" and orient_mode == "flip_ap":
            headline_match = "flip_ap"
        elif sim_type == "misalign" and mod_idx == 1 and abs(severity - 0.5) < 1e-6:
            headline_match = "misalign_mod"

    req_sig = json.dumps({
        "src": source_mode, "cid": selected_cid, "cdir": custom_dir, "sim": sim_type,
        "sev": round(severity, 3), "mod": mod_idx, "sw": swap_pair, "ori": orient_mode, "les": lesion_kind, "cmp": compare_mode,
    }, sort_keys=True)

    if "active_res" not in st.session_state or run_btn or (headline_match and selected_cid in pre_map and headline_match in pre_map[selected_cid] and st.session_state.get("active_sig") != req_sig):
        # Try precomputed cache first
        loaded = None
        if headline_match and selected_cid and selected_cid in pre_map and headline_match in pre_map[selected_cid]:
            loaded = load_precomputed_result(selected_cid, headline_match)
        if loaded is not None:
            st.session_state["active_res"] = loaded
            st.session_state["active_sig"] = req_sig
        elif run_btn or "active_res" not in st.session_state:
            pbar = st.progress(0.0, text="Loading case volume...")
            try:
                cid_loaded, raw_clean, hdr, gt_crop, c0_gt, c1_gt = load_case_from_folder_or_id(
                    case_id=selected_cid if source_mode == "Val-69 Dataset" else None,
                    custom_dir=custom_dir if source_mode == "Custom Folder Path" else None,
                )
                sim_cfg = {
                    "sim_type": sim_type, "severity": severity, "modality_idx": mod_idx,
                    "swap_pair": swap_pair, "orient_mode": orient_mode, "lesion_kind": lesion_kind,
                }
                res_live = run_full_demo_case(
                    case_id=cid_loaded,
                    raw_clean=raw_clean,
                    header_info=hdr,
                    sim_cfg=sim_cfg,
                    gt_crop=gt_crop,
                    c0_gt=c0_gt,
                    c1_gt=c1_gt,
                    include_old_comparison=compare_mode,
                    tta="none",
                    progress_cb=lambda f, msg: pbar.progress(min(max(float(f), 0.0), 1.0), text=msg),
                )
                st.session_state["active_res"] = res_live
                st.session_state["active_sig"] = req_sig
            except Exception as exc:
                st.session_state["active_res"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                st.session_state["active_sig"] = req_sig
            finally:
                pbar.empty()

    res = st.session_state.get("active_res")
    if not res:
        st.info("Click **Run / Load Pipeline** in the sidebar to inspect a case.")
        return
    if res.get("status") != "ok":
        st.error(f"Pipeline halted gracefully with diagnostic error: {res.get('error', 'Unknown error')}")
        return

    # Header strip + Comparison Banner
    cache_tag = "Precomputed Cache (Instant)" if res.get("from_cache") else f"Live Run ({res['timing']['end_to_end_sec']:.1f}s)"
    st.title(f"Case Walkthrough: `{res['case_id']}`")
    st.caption(f"Condition: `{res['sim_cfg'].get('headline_id', res['sim_cfg'].get('sim_type', 'clean'))}` | Execution: **{cache_tag}** | Route: `{' + '.join(res['routing']['model_names'])}`")

    if compare_mode and res.get("old_comparison"):
        old_c = res["old_comparison"]
        cols_cmp = st.columns(4)
        new_sc = res.get("scores")
        old_sc = old_c.get("scores")
        cols_cmp[0].metric("Full Pipeline Verdict", res["verdict"], delta=f"Route: {len(res['routing']['ckpts'])} ckpt")
        cols_cmp[1].metric("Legacy run_case Verdict", old_c["verdict"], delta=f"Old: {'+'.join(old_c['ckpts'])}", delta_color="off")
        if new_sc and old_sc:
            d_tot = new_sc["total_points"] - old_sc["total_points"]
            cols_cmp[2].metric("Full Pipeline TOTAL (/85)", f"{new_sc['total_points']:.2f}", delta=f"{d_tot:+.2f} vs Legacy")
            cols_cmp[3].metric("Legacy Old Ensemble TOTAL (/85)", f"{old_sc['total_points']:.2f}", delta=f"WT={old_sc['dice_WT']:.3f}, ET={old_sc['dice_ET']:.3f}", delta_color="off")
        else:
            cols_cmp[2].metric("GT Score", "No GT (custom folder)")
            cols_cmp[3].metric("Repairs Applied", str(len(res["repair"]["actions"])))

    # 10 Stage Tabs
    tab_names = [
        "1. Input Audit",
        "2. Triage Checks",
        "3. Repairs",
        "4. Preprocessing",
        "5. Model Routing",
        "6. Prediction",
        "7. Uncertainty & OOD",
        "8. Plausibility",
        "9. Verdict Card",
        "10. Export",
    ]
    tabs = st.tabs(tab_names)

    arr_sim: np.ndarray = res["arr_sim"]
    arr_rep: np.ndarray = res["arr_rep"]
    pp = res["preprocessing"]
    preds = res["predictions"]
    orig_shape = pp["original_shape"]
    c0, c1 = pp["crop_start"], pp["crop_end"]

    # ---- Stage 1: Input Audit ----
    with tabs[0]:
        st.markdown("<div class='explain-line'>Inspects raw NIfTI header geometry, voxel orientation codes, finiteness, and multi-sequence MRI slices before any repair.</div>", unsafe_allow_html=True)
        ia = res["input_audit"]
        c_hdr, c_view = st.columns([1.0, 1.8])
        with c_hdr:
            hdr_rows = [
                {"Field": "Array Shape", "Value": str(ia["sim_shape"])},
                {"Field": "Modalities Present", "Value": ", ".join(MODALITIES[i] for i, v in enumerate(ia["modalities_present"]) if v) or "None"},
                {"Field": "Header Axcodes", "Value": str(ia.get("axcodes"))},
                {"Field": "Voxel Spacing (mm)", "Value": str(ia["spacings"][0]) if ia.get("spacings") else "Unknown"},
                {"Field": "Determinant Sign", "Value": str(ia.get("det_sign"))},
                {"Field": "qform vs sform Max Diff", "Value": str(ia.get("qform_vs_sform_max_diff"))},
                {"Field": "Dtypes", "Value": str(ia.get("dtypes"))},
                {"Field": "NaN / Inf Voxels", "Value": str(ia["nan_count"])},
                {"Field": "Header Issues", "Value": ", ".join(ia["issues"]) if ia["issues"] else "None"},
            ]
            st.dataframe(pd.DataFrame(hdr_rows), width="stretch", hide_index=True)
        with c_view:
            z_max1 = max(arr_sim.shape[3] - 1, 0)
            z1 = st.slider("Axial Slice (Input)", 0, z_max1, z_max1 // 2, key="s1_z")
            wl_lo, wl_hi = st.slider("Window Level (Brain Percentiles)", 0.0, 100.0, (1.0, 99.5), 0.5, key="s1_wl")
            m_cols = st.columns(4)
            for idx_m, mname in enumerate(MODALITIES):
                png = _render_slice_png(arr_sim[idx_m, :, :, z1], low_pct=wl_lo, high_pct=wl_hi, title=mname.upper())
                m_cols[idx_m].image(png, width="stretch")

    # ---- Stage 2: Triage Checks ----
    with tabs[1]:
        st.markdown("<div class='explain-line'>Runs automated MRI quality-control checks against 503-case reference distributions with plain-English and clinical explanations.</div>", unsafe_allow_html=True)
        tr = res["triage"]
        st.write(f"**Triage Verdict:** `{tr['verdict']}` | **FAILs:** `{tr['n_fail']}` | **WARNs:** `{tr['n_warn']}` | **Time:** `{tr['elapsed_sec']:.2f}s`")
        chk_rows = []
        for cname, cobj in tr["checks"].items():
            chk_rows.append({
                "Status": cobj["status"],
                "Check": cname,
                "Value": str(cobj["value"]),
                "Threshold": str(cobj["threshold"]),
                "Message": cobj["message_plain_english"],
                "Medical Meaning": cobj["medical_meaning"],
            })
        chk_df = pd.DataFrame(chk_rows)
        status_filter = st.multiselect("Filter Status", ["FAIL", "WARN", "OK"], default=["FAIL", "WARN", "OK"], key="t2_filt")
        chk_show = chk_df[chk_df["Status"].isin(status_filter)]

        def _style_status(val: str) -> str:
            if val == "FAIL":
                return "background-color: rgba(220,38,38,0.28); font-weight: 700;"
            if val == "WARN":
                return "background-color: rgba(217,119,6,0.25); font-weight: 700;"
            return "background-color: rgba(31,157,85,0.20);"

        st.dataframe(chk_show.style.map(_style_status, subset=["Status"]), width="stretch", hide_index=True, height=440)

    # ---- Stage 3: Repairs ----
    with tabs[2]:
        st.markdown("<div class='explain-line'>Detects and repairs orientation flips, swapped MRI sequences, and single-modality rigid misalignment before segmentation.</div>", unsafe_allow_html=True)
        rep = res["repair"]
        ori_l = rep["orientation"]
        seq_l = rep["sequence"]
        mis_l = rep["misalignment"]

        c_r1, c_r2, c_r3 = st.columns(3)
        with c_r1:
            st.markdown("#### Orientation / Laterality Audit")
            st.write(f"Applied: `{ori_l['applied']}`")
            st.write(f"48-transform margin: `{ori_l['margin_48']}` (thr `{ori_l['orient_margin_thr']}`)")
            st.write(f"LR global margin: `{ori_l['lr_global_margin']}` | LR prob: `{ori_l['lr_flip_prob']}` (thr `{ori_l['lr_prob_thr']}`)")
            st.caption(ori_l["message"])
        with c_r2:
            st.markdown("#### Sequence Identity & Unswap")
            st.write(f"Applied: `{seq_l['applied']}`")
            st.write(f"Hungarian margin: `{seq_l['margin']}` (thr `{seq_l.get('threshold', 7.74)}`)")
            st.write(f"Mapping -> `{[MODALITIES[i] for i in seq_l['target_to_src']]}`")
            st.caption(seq_l["message"])
        with c_r3:
            st.markdown("#### Rigid NMI Realignment")
            st.write(f"Flagged: `{mis_l['flagged']}` | Applied: `{mis_l['applied']}`")
            st.write(f"Candidate: `{mis_l['candidate_modality']} -> {mis_l['ref_modality']}` (z_in=`{mis_l['z_in']}`, iso=`{mis_l['isolation_drop']}`)")
            if "pre_nmi" in mis_l:
                st.write(f"NMI: `{mis_l['pre_nmi']}` → `{mis_l['post_nmi']}` (Δ=`{mis_l['delta_nmi']}`)")
            st.caption(mis_l["message"])

        st.markdown("##### Before vs After Repair Viewer")
        mod_r = st.selectbox("View Channel", [0, 1, 2, 3], index=1, format_func=lambda i: MODALITIES[i], key="s3_mod")
        z_rep_max = max(min(arr_sim.shape[3], arr_rep.shape[3]) - 1, 0)
        z_r = st.slider("Slice Z (Before vs After)", 0, z_rep_max, z_rep_max // 2, key="s3_z")
        b_col, a_col = st.columns(2)
        if z_r < arr_sim.shape[3]:
            b_col.image(_render_slice_png(arr_sim[mod_r, :, :, z_r], title=f"Before Repair ({MODALITIES[mod_r].upper()})"), width="stretch")
        a_col.image(_render_slice_png(arr_rep[mod_r, :, :, z_r], title=f"After Repair ({MODALITIES[mod_r].upper()})"), width="stretch")

    # ---- Stage 4: Preprocessing ----
    with tabs[3]:
        st.markdown("<div class='explain-line'>Crops to the intracranial bounding box (+8 mm margin), clips [0.5, 99.5] brain intensities, and z-scores each channel individually.</div>", unsafe_allow_html=True)
        c_box, c_hist = st.columns([1.0, 1.8])
        with c_box:
            st.write(f"**Original shape:** `{pp['original_shape']}`")
            st.write(f"**Crop start `(x0,y0,z0)`:** `{pp['crop_start']}`")
            st.write(f"**Crop end `(x1,y1,z1)`:** `{pp['crop_end']}`")
            st.write(f"**Cropped shape:** `{pp['cropped_shape']}`")
            z_pp = st.slider("Crop Box Preview Slice (Z)", 0, orig_shape[2] - 1, int(0.5 * (c0[2] + c1[2])), key="s4_z")
            m_pp = st.selectbox("Preview Modality", [0, 1, 2, 3], index=1, format_func=lambda i: MODALITIES[i], key="s4_m")
            st.image(_render_slice_png(arr_rep[m_pp, :, :, z_pp], crop_rect=(c0[0], c1[0], c0[1], c1[1]), title="Dashed Cyan = Crop BBox"), width="stretch")
        with c_hist:
            h_mod = st.selectbox("Histogram Modality", MODALITIES, index=1, key="s4_hm")
            hd = pp["histograms"][h_mod]
            col_h1, col_h2 = st.columns(2)
            fig_r = go.Figure(data=[go.Bar(x=hd["raw_centers"], y=hd["raw_probs"], marker_color="#64748b")])
            fig_r.update_layout(title=f"Raw Clipped Brain ({h_mod.upper()})", height=290, margin=dict(l=20, r=10, t=40, b=30))
            fig_z = go.Figure(data=[go.Bar(x=hd["z_centers"], y=hd["z_probs"], marker_color="#0ea5e9")])
            fig_z.update_layout(title=f"Post Z-Score ({h_mod.upper()}, mean={hd['z_stats']['mean']:.2f})", height=290, margin=dict(l=20, r=10, t=40, b=30))
            col_h1.plotly_chart(fig_r, width="stretch")
            col_h2.plotly_chart(fig_z, width="stretch")
            st.json(hd["z_stats"])

    # ---- Stage 5: Model Routing ----
    with tabs[4]:
        st.markdown("<div class='explain-line'>Routes clean 4-sequence scans to the 3-model ensemble (ens3) and routes missing-modality or artefact-FAIL scans to robust1.</div>", unsafe_allow_html=True)
        rt = res["routing"]
        st.markdown(f"<div class='qa-card'><strong>Router Decision:</strong> <code>{html.escape(rt['reason'])}</code><br><strong>Active Checkpoints:</strong> <code>{html.escape(', '.join(rt['model_names']))}</code><br><strong>Sliding Window Fallback:</strong> <code>{rt['used_sliding']}</code></div>", unsafe_allow_html=True)
        avail_html = " ".join(_rel_badge_html(MODALITIES[i].upper(), "reliable" if v > 0 else "unreliable") for i, v in enumerate(rt["avail_vec"]))
        st.markdown(f"**Modality Availability Vector (`[t1n, t1c, t2w, t2f]`):** {avail_html}", unsafe_allow_html=True)

    # ---- Stage 6: Prediction & Comparison ----
    with tabs[5]:
        st.markdown("<div class='explain-line'>Displays per-model and final ensemble tumour segmentations (Red=NCR/Core, Green=Edema, Yellow=Enhancing) and side-by-side safeguard comparison.</div>", unsafe_allow_html=True)
        ctrl1, ctrl2, ctrl3 = st.columns(3)
        model_opts = ["Final Ensemble"] + list(preds["per_model_labels_crop"].keys())
        if preds.get("gt_crop") is not None:
            model_opts.append("Ground Truth (Val)")
        if compare_mode and res.get("old_comparison"):
            model_opts.append("Legacy Old Ensemble (run_case)")
        sel_mask = ctrl1.selectbox("Segmentation Source", model_opts, key="s6_src")
        sel_bg = ctrl2.selectbox("Background Modality", [0, 1, 2, 3], index=1, format_func=lambda i: MODALITIES[i], key="s6_bg")
        opacity = ctrl3.slider("Overlay Opacity", 0.0, 1.0, 0.55, 0.05, key="s6_op")

        t_cols = st.columns(4)
        tog_ncr = t_cols[0].checkbox("Label 1: NCR (Red)", value=True, key="s6_l1")
        tog_ed = t_cols[1].checkbox("Label 2: Edema (Green)", value=True, key="s6_l2")
        tog_et = t_cols[2].checkbox("Label 3: ET (Yellow)", value=True, key="s6_l3")

        ens_full = _paste_crop(preds["ens_labels_crop"], c0, c1, orig_shape)
        if sel_mask == "Final Ensemble":
            mask_full = ens_full
        elif sel_mask == "Ground Truth (Val)":
            mask_full = _paste_crop(preds["gt_crop"], preds["gt_crop_start"], preds["gt_crop_end"], orig_shape)
        elif sel_mask == "Legacy Old Ensemble (run_case)" and res.get("old_comparison"):
            oc = res["old_comparison"]
            mask_full = _paste_crop(oc["labels_crop"], oc["crop_start"], oc["crop_end"], orig_shape)
        else:
            mask_full = _paste_crop(preds["per_model_labels_crop"][sel_mask], c0, c1, orig_shape)

        zs_fg = np.flatnonzero((ens_full > 0).any(axis=(0, 1)))
        default_z6 = int(zs_fg[len(zs_fg) // 2]) if zs_fg.size > 0 else orig_shape[2] // 2
        z6 = t_cols[3].slider("Slice Z", 0, orig_shape[2] - 1, default_z6, key="s6_z")

        if compare_mode and res.get("old_comparison"):
            oc = res["old_comparison"]
            old_orig = list(arr_sim.shape[1:])
            old_full = _paste_crop(oc["labels_crop"], oc["crop_start"], oc["crop_end"], old_orig)
            v1, v2, v3 = st.columns(3)
            v1.image(_render_slice_png(arr_rep[sel_bg, :, :, z6], mask_full[:, :, z6], tog_ncr, tog_ed, tog_et, opacity, title=f"{sel_mask} on {MODALITIES[sel_bg].upper()}"), width="stretch")
            z6_old = min(z6, arr_sim.shape[3] - 1)
            v2.image(_render_slice_png(arr_sim[sel_bg, :, :, z6_old], old_full[:, :, z6_old], tog_ncr, tog_ed, tog_et, opacity, title=f"Legacy Old Ensemble ({oc['verdict']})"), width="stretch")
            if preds.get("gt_crop") is not None:
                gt_full = _paste_crop(preds["gt_crop"], preds["gt_crop_start"], preds["gt_crop_end"], orig_shape)
                v3.image(_render_slice_png(arr_rep[sel_bg, :, :, z6], gt_full[:, :, z6], tog_ncr, tog_ed, tog_et, opacity, title="Ground Truth Label"), width="stretch")
        else:
            st.image(_render_slice_png(arr_rep[sel_bg, :, :, z6], mask_full[:, :, z6], tog_ncr, tog_ed, tog_et, opacity, title=f"{sel_mask} on {MODALITIES[sel_bg].upper()}"), width=460)

    # ---- Stage 7: Uncertainty & OOD ----
    with tabs[6]:
        st.markdown("<div class='explain-line'>Measures inter-model boundary disagreement (or predictive entropy in single-model mode) and encoder Mahalanobis/kNN distance from training cases.</div>", unsafe_allow_html=True)
        c_u1, c_u2 = st.columns([1.0, 1.4])
        unc_full = _paste_crop(preds["uncertainty_crop"].astype(np.float32), c0, c1, orig_shape)
        with c_u1:
            zs_fg = np.flatnonzero((_paste_crop(preds["ens_labels_crop"], c0, c1, orig_shape) > 0).any(axis=(0, 1)))
            z7 = st.slider("Uncertainty Slice Z", 0, orig_shape[2] - 1, int(zs_fg[len(zs_fg) // 2]) if zs_fg.size > 0 else orig_shape[2] // 2, key="s7_z")
            st.image(_render_heatmap_png(arr_rep[1, :, :, z7], unc_full[:, :, z7], title="Voxel Disagreement / Entropy Heatmap"), width="stretch")
        with c_u2:
            dis = res["disagreement"]
            if dis.get("wt_dice") is not None:
                st.write(f"**Inter-Model Disagreement:** WT Dice=`{dis['wt_dice']:.4f}` | ET Dice=`{dis['et_dice']:.4f}` | 1-ET Dice=`{dis['et_disagree']:.4f}` | Prob MAE=`{dis['prob_mae']:.4f}`")
            else:
                st.info("Single-model route (`robust1_ema`): inter-model disagreement unavailable; showing predictive voxel entropy map.")

            ood = res["ood"]
            ood_thr = res["thresholds"]["ood"]
            if "maha_global_mean" in ood:
                metrics_ood = [
                    ("Maha Global / p95", ood["maha_global_mean"] / ood_thr["maha_global_mean_p95"], ood["maha_global_mean"], ood_thr["maha_global_mean_p95"], ood_thr["maha_global_mean_p99"] / ood_thr["maha_global_mean_p95"]),
                    ("kNN Global / p95", ood["knn_global_mean"] / ood_thr["knn_global_mean_p95"], ood["knn_global_mean"], ood_thr["knn_global_mean_p95"], ood_thr["knn_global_mean_p99"] / ood_thr["knn_global_mean_p95"]),
                    ("Maha Tumour / p95", ood["maha_tumour_mean"] / ood_thr["maha_tumour_mean_p95"], ood["maha_tumour_mean"], ood_thr["maha_tumour_mean_p95"], ood_thr["maha_tumour_mean_p99"] / ood_thr["maha_tumour_mean_p95"]),
                ]
                fig_ood = go.Figure(go.Bar(
                    y=[m[0] for m in metrics_ood],
                    x=[m[1] for m in metrics_ood],
                    orientation="h",
                    text=[f"{m[2]:.3f} (p95={m[3]:.3f})" for m in metrics_ood],
                    marker_color=["#dc2626" if m[1] > m[4] else ("#d97706" if m[1] > 1.0 else "#1f9d55") for m in metrics_ood],
                ))
                fig_ood.add_vline(x=1.0, line_dash="dash", line_color="#d97706", annotation_text="p95 WARN")
                fig_ood.add_vline(x=float(np.mean([m[4] for m in metrics_ood])), line_dash="dot", line_color="#dc2626", annotation_text="~p99 REJECT")
                fig_ood.update_layout(title="OOD Distance Normalized to p95 Threshold (>1.0 = WARN)", height=280, margin=dict(l=20, r=20, t=45, b=30))
                st.plotly_chart(fig_ood, width="stretch")
            else:
                st.info("Feature-space OOD unavailable for single robust1 checkpoint (OOD reference calibrated for big_last + gc_best).")

    # ---- Stage 8: Plausibility Rules ----
    with tabs[7]:
        st.markdown("<div class='explain-line'>Checks predicted tumour volumes, sub-region ratios, and connected-component topology against 503 ground-truth scans.</div>", unsafe_allow_html=True)
        pl = res["plausibility"]
        gt_r = res["thresholds"]["plausibility"]["gt_ranges_p01_p99"]
        pl_rows = []
        for metric_key, label in [
            ("wt_vol_ml", "WT Volume (mL)"),
            ("tc_vol_ml", "TC Volume (mL)"),
            ("et_vol_ml", "ET Volume (mL)"),
            ("et_tc_ratio", "ET / TC Ratio"),
            ("tc_wt_ratio", "TC / WT Ratio"),
            ("et_wt_ratio", "ET / WT Ratio"),
            ("wt_n_cc", "WT Components"),
            ("et_n_cc", "ET Components"),
            ("wt_largest_cc_frac", "WT Largest CC Frac"),
            ("wt_border_frac", "WT Brain-Border Frac"),
        ]:
            rng = gt_r[metric_key]
            val = float(pl[metric_key])
            in_rng = (rng["p01"] <= val <= rng["p99"])
            pl_rows.append({
                "Metric": label,
                "Predicted": round(val, 4),
                "Train GT p01": round(float(rng["p01"]), 4),
                "Train GT Median": round(float(rng["median"]), 4),
                "Train GT p99": round(float(rng["p99"]), 4),
                "Within [p01,p99]": "YES" if in_rng else "OUTSIDE",
            })
        st.dataframe(pd.DataFrame(pl_rows), width="stretch", hide_index=True)
        st.write(f"**Review Flags:** `{res['plausibility_review_flags'] or 'None'}` | **Informational Flags:** `{res['plausibility_raw_flags'] or 'None'}`")

    # ---- Stage 9: Verdict Card ----
    with tabs[8]:
        st.markdown("<div class='explain-line'>Synthesizes triage, auto-repair, OOD, disagreement, and plausibility signals into an actionable clinical sign-off verdict.</div>", unsafe_allow_html=True)
        v_cls = _verdict_css_class(res["verdict"])
        rel = res["region_reliability"]
        badges_html = (
            _rel_badge_html("WT (Whole Tumour)", rel["WT"])
            + _rel_badge_html("TC (Tumour Core)", rel["TC"])
            + _rel_badge_html("ET (Enhancing)", rel["ET"])
        )
        rad_html = "".join(f"<li>{html.escape(t)}</li>" for t in res["radiologist_checks"])
        reasons_html = "".join(f"<li>{html.escape(r)}</li>" for r in res["reasons"]) or "<li>None (all automated checks passed).</li>"
        rep_str = "; ".join(res["repair"]["actions"]) if res["repair"]["actions"] else "No repairs needed"

        st.markdown(
            f"""
            <div class="qa-card {v_cls}">
              <h2 style="margin-top:0;">Verdict: {html.escape(res['verdict'])}</h2>
              <p>{badges_html}</p>
              <p><strong>Recommended Action:</strong> {html.escape(res['recommended_action'])}</p>
              <p><strong>Auto-Repairs Applied:</strong> {html.escape(rep_str)}<br>
                 <strong>Active Pipeline:</strong> {html.escape(' + '.join(res['routing']['model_names']))} ({html.escape(res['routing']['reason'])})</p>
              <p><strong>What a Radiologist Should Check:</strong></p>
              <ul>{rad_html}</ul>
              <p><strong>Ordered Flagged Reasons:</strong></p>
              <ul>{reasons_html}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if compare_mode and res.get("old_comparison"):
            old_c = res["old_comparison"]
            st.markdown("#### Safeguard Comparison Summary")
            cmp_data = {
                "Pipeline": ["Full Safeguarded Pipeline (run_case2 --repair)", "No Safeguards Baseline (Legacy run_case big+gc)"],
                "Verdict": [res["verdict"], old_c["verdict"]],
                "WT / TC / ET Reliability": [
                    f"{rel['WT']} / {rel['TC']} / {rel['ET']}",
                    f"{old_c['region_reliability']['WT']} / {old_c['region_reliability']['TC']} / {old_c['region_reliability']['ET']}",
                ],
                "TOTAL (/85)": [
                    f"{res['scores']['total_points']:.2f}" if res.get("scores") else "no GT",
                    f"{old_c['scores']['total_points']:.2f}" if old_c.get("scores") else "no GT",
                ],
                "Dice WT / TC / ET": [
                    f"{res['scores']['dice_WT']:.3f} / {res['scores']['dice_TC']:.3f} / {res['scores']['dice_ET']:.3f}" if res.get("scores") else "no GT",
                    f"{old_c['scores']['dice_WT']:.3f} / {old_c['scores']['dice_TC']:.3f} / {old_c['scores']['dice_ET']:.3f}" if old_c.get("scores") else "no GT",
                ],
            }
            st.dataframe(pd.DataFrame(cmp_data), width="stretch", hide_index=True)

    # ---- Stage 10: Export ----
    with tabs[9]:
        st.markdown("<div class='explain-line'>Downloads standalone clinical reports (Markdown / printable HTML) and the predicted segmentation volume in input NIfTI geometry.</div>", unsafe_allow_html=True)
        md_text = _build_export_markdown(res)
        html_text = _build_export_html(res, md_text)
        nii_bytes = _build_nifti_bytes(res)
        d1, d2, d3 = st.columns(3)
        d1.download_button("Download report.md", data=md_text, file_name=f"{res['case_id']}_report.md", mime="text/markdown", width="stretch")
        d2.download_button("Download report.html (Print-ready)", data=html_text, file_name=f"{res['case_id']}_report.html", mime="text/html", width="stretch")
        d3.download_button("Download Prediction (.nii.gz)", data=nii_bytes, file_name=f"{res['case_id']}_pred.nii.gz", mime="application/gzip", width="stretch")
        with st.expander("Preview report.md"):
            st.code(md_text, language="markdown")


def main() -> None:
    st.sidebar.title("IITM Glioma QA Suite")
    page = st.sidebar.radio("Page", ["Case Walkthrough", "Failure Atlas"], index=0)
    if page == "Case Walkthrough":
        _render_walkthrough_page()
    else:
        _render_failure_atlas_page()


if __name__ == "__main__":
    main()
