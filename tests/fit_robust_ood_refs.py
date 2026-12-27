#!/usr/bin/env python3
"""Fit OOD references for robust1_ema and robust2_ema (ref_200 -> calib_100 -> val_69) and test missing-seq shift."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import gc
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt, corrupt2  # noqa: E402
from src.cache_io import load_case  # noqa: E402
from src.guard import preprocess_raw_for_guard  # noqa: E402
from src.infer import load_model  # noqa: E402
from src.ood_features import (  # noqa: E402
    fit_and_save_ood_reference,
    load_ood_reference,
    predict_auto_with_embeddings,
    score_ood_embeddings,
)
from src.triage import load_raw_case  # noqa: E402

SEED = 42


def _extract_model_embeddings(
    model_tag: str,
    ckpt_path: str,
    target_ids: list[str],
    cache_npz: Path,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    if cache_npz.is_file():
        with np.load(cache_npz, allow_pickle=False) as zf:
            if list(zf["case_ids"].tolist()) == target_ids:
                print(f"[Extract] Loaded cached {cache_npz}", flush=True)
                return zf["emb_global"], zf["emb_tumour"]

    print(f"\n=== Extracting {model_tag} embeddings for {len(target_ids)} clean cases (avail=[1,1,1,1]) ===", flush=True)
    t0 = time.perf_counter()
    model = load_model(ckpt_path, device=dev)
    eg_list: list[np.ndarray] = []
    et_list: list[np.ndarray] = []
    sliding_cnt = 0
    try:
        for idx, cid in enumerate(target_ids, 1):
            case = load_case("pack_all", cid, "train", load_seg=False)
            _, info = predict_auto_with_embeddings(
                model,
                case["image"],
                tta="none",
                amp=True,
                device=dev,
                avail=[1.0, 1.0, 1.0, 1.0],
            )
            eg_list.append(info["emb_global"])
            et_list.append(info["emb_tumour"])
            if info["used_sliding"]:
                sliding_cnt += 1
            del case
            if idx % 50 == 0 or idx == len(target_ids):
                print(
                    f"  [{model_tag}] {idx}/{len(target_ids)} ({time.perf_counter() - t0:.1f}s) | sliding={sliding_cnt}",
                    flush=True,
                )
    finally:
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

    eg_arr = np.stack(eg_list, axis=0).astype(np.float32)
    et_arr = np.stack(et_list, axis=0).astype(np.float32)
    np.savez_compressed(
        cache_npz,
        case_ids=np.array(target_ids),
        emb_global=eg_arr,
        emb_tumour=et_arr,
    )
    print(f"Saved {cache_npz} ({cache_npz.stat().st_size / 1024:.1f} KB) in {time.perf_counter() - t0:.1f}s", flush=True)
    return eg_arr, et_arr


def _eval_missing_seq_ood(
    refs: dict[str, dict[str, np.ndarray]],
    val_clean_scores: dict[str, dict[str, float]],
    thresholds_old: dict[str, Any],
    dev: torch.device,
    out_dir: Path,
) -> pd.DataFrame:
    """Measure how robust1_ema/robust2_ema OOD behaves under missing sequences vs added pathology/motion."""
    r1_imp = pd.read_csv("runs/robust1_eval/robust1_impact_cases.csv")
    sample_12 = sorted(r1_imp["case_id"].unique().tolist())[:12]
    orig_map = dict(zip(r1_imp["case_id"], r1_imp["orig_cidx"]))

    conditions: list[tuple[str, str]] = [
        ("drop_t1c", "drop_t1c only"),
        ("drop_t2f", "drop_t2f only"),
        ("drop_t1c_motion", "drop_t1c + motion_ghost2_mod"),
        ("drop_t1c_lesion", "drop_t1c + lesion_insert_mod"),
    ]

    ckpts = {
        "robust1_ema": "runs/robust1/best_ema.pt",
        "robust2_ema": "runs/robust2/best_ema.pt",
    }

    per_case_rows: list[dict[str, Any]] = []
    # Pre-populate prepared cropped arrays per case/condition to run one model at a time
    prepared: dict[tuple[str, str], tuple[np.ndarray, list[float]]] = {}
    for cid in sample_12:
        raw_arr, _ = load_raw_case("participants/participants", cid, split="train")
        seed = SEED + int(orig_map[cid])
        for cond_id, _ in conditions:
            if cond_id == "drop_t1c":
                arr_c, _ = corrupt.drop_modality(raw_arr, idx=1, seed=seed)
            elif cond_id == "drop_t2f":
                arr_c, _ = corrupt.drop_modality(raw_arr, idx=3, seed=seed)
            elif cond_id == "drop_t1c_motion":
                arr_m, _ = corrupt2.motion_ghost2(raw_arr, idx=3, strength=0.25, variant="kspace_ghost", seed=seed)
                arr_c, _ = corrupt.drop_modality(arr_m, idx=1, seed=seed)
            elif cond_id == "drop_t1c_lesion":
                arr_l, _ = corrupt.lesion_insert(raw_arr, kind="t1c_ring", radius_mm=12.0, seed=seed)
                arr_c, _ = corrupt.drop_modality(arr_l, idx=1, seed=seed)
            else:
                raise ValueError(cond_id)
            img_f16, _, _, _, avail_vec = preprocess_raw_for_guard(arr_c)
            prepared[(cid, cond_id)] = (img_f16, avail_vec)

    scores_acc: dict[tuple[str, str], dict[str, dict[str, float]]] = {
        (cid, cond_id): {} for cid in sample_12 for cond_id, _ in conditions
    }
    for mtag, cp in ckpts.items():
        model = load_model(cp, device=dev)
        try:
            for cid in sample_12:
                for cond_id, _ in conditions:
                    img_f16, avail_vec = prepared[(cid, cond_id)]
                    _, info = predict_auto_with_embeddings(
                        model, img_f16, tta="none", amp=True, device=dev, avail=avail_vec
                    )
                    scores_acc[(cid, cond_id)][mtag] = score_ood_embeddings(
                        info["emb_global"], info["emb_tumour"], refs[mtag]
                    )
        finally:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    for cid in sample_12:
        for cond_id, label in conditions:
            d = scores_acc[(cid, cond_id)]
            row = {
                "case_id": cid,
                "condition": cond_id,
                "label": label,
                "r1_maha_g": d["robust1_ema"]["maha_global"],
                "r1_knn_g": d["robust1_ema"]["knn_global"],
                "r2_maha_g": d["robust2_ema"]["maha_global"],
                "r2_knn_g": d["robust2_ema"]["knn_global"],
                "r12_maha_g_mean": 0.5 * (d["robust1_ema"]["maha_global"] + d["robust2_ema"]["maha_global"]),
                "r12_knn_g_mean": 0.5 * (d["robust1_ema"]["knn_global"] + d["robust2_ema"]["knn_global"]),
                "r12_maha_t_mean": 0.5 * (d["robust1_ema"]["maha_tumour"] + d["robust2_ema"]["maha_tumour"]),
                "r12_knn_t_mean": 0.5 * (d["robust1_ema"]["knn_tumour"] + d["robust2_ema"]["knn_tumour"]),
            }
            per_case_rows.append(row)

    df = pd.DataFrame(per_case_rows)
    df.to_csv(out_dir / "missing_seq_ood_eval.csv", index=False)
    return df


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("runs/guard")
    emb_dir = out_dir / "emb_cache"
    emb_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((out_dir / "guard_splits.json").read_text(encoding="utf-8"))
    ref_200 = list(splits["ref_200"])
    calib_100 = list(splits["calib_100"])
    val_69 = list(splits["val_69"])
    target_ids = sorted(set(ref_200) | set(calib_100) | set(val_69))
    assert len(target_ids) == 369

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"
    torch.backends.cudnn.benchmark = True

    specs = (
        ("robust1_ema", "runs/robust1/best_ema.pt"),
        ("robust2_ema", "runs/robust2/best_ema.pt"),
    )

    id_to_pos = {cid: i for i, cid in enumerate(target_ids)}
    ref_idx = [id_to_pos[cid] for cid in ref_200]

    loaded_refs: dict[str, dict[str, np.ndarray]] = {}
    scores_by_id: dict[str, dict[str, float]] = {cid: {} for cid in (calib_100 + val_69)}

    # Load existing big_last / gc_best scores for comparison
    for old_tag in ("big_last", "gc_best"):
        with np.load(emb_dir / f"{old_tag}_369.npz", allow_pickle=False) as zf:
            eg_o = zf["emb_global"]
            et_o = zf["emb_tumour"]
        r_o = load_ood_reference(out_dir / f"ood_ref_{old_tag}.npz")
        for cid in calib_100 + val_69:
            pos = id_to_pos[cid]
            sc = score_ood_embeddings(eg_o[pos], et_o[pos], r_o)
            for k, v in sc.items():
                scores_by_id[cid][f"{old_tag}_{k}"] = v

    for mtag, ckpt_p in specs:
        cache_npz = emb_dir / f"{mtag}_369.npz"
        eg_all, et_all = _extract_model_embeddings(mtag, ckpt_p, target_ids, cache_npz, dev)
        ref_npz = fit_and_save_ood_reference(
            model_name=mtag,
            case_ids=ref_200,
            emb_global=eg_all[ref_idx],
            emb_tumour=et_all[ref_idx],
            out_npz=out_dir / f"ood_ref_{mtag}.npz",
        )
        print(f"Saved {ref_npz} ({ref_npz.stat().st_size / 1024:.1f} KB)", flush=True)
        r_loaded = load_ood_reference(ref_npz)
        loaded_refs[mtag] = r_loaded
        for cid in calib_100 + val_69:
            pos = id_to_pos[cid]
            sc = score_ood_embeddings(eg_all[pos], et_all[pos], r_loaded)
            for k, v in sc.items():
                scores_by_id[cid][f"{mtag}_{k}"] = v

    # Assemble per-case features across single models and ensemble routes
    rows: list[dict[str, Any]] = []
    for subset_lbl, id_list in (("calib100", calib_100), ("val69", val_69)):
        for cid in id_list:
            sc = scores_by_id[cid]
            rec: dict[str, Any] = {"case_id": cid, "subset": subset_lbl, **sc}
            for metric in ("maha_global", "knn_global", "maha_tumour", "knn_tumour"):
                rec[f"old2_{metric}_mean"] = float(np.mean([sc[f"{m}_{metric}"] for m in ("big_last", "gc_best")]))
                rec[f"ens3_{metric}_mean"] = float(np.mean([sc[f"{m}_{metric}"] for m in ("big_last", "gc_best", "robust1_ema")]))
                rec[f"ens4_{metric}_mean"] = float(np.mean([sc[f"{m}_{metric}"] for m in ("big_last", "gc_best", "robust1_ema", "robust2_ema")]))
                rec[f"r12_{metric}_mean"] = float(np.mean([sc[f"{m}_{metric}"] for m in ("robust1_ema", "robust2_ema")]))
            rows.append(rec)

    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(out_dir / "robust_ood_calib_val69.csv", index=False)

    cdf = feat_df[feat_df["subset"] == "calib100"]
    vdf = feat_df[feat_df["subset"] == "val69"]

    print("\n=== Calib-100 ID Percentiles (p95 / p99) & Clean Val-69 Exceedance ===", flush=True)
    groups = ["robust1_ema", "robust2_ema", "r12", "old2", "ens3", "ens4"]
    calib_summary: dict[str, dict[str, float]] = {}
    for g in groups:
        suf = "" if g.startswith("robust") else "_mean"
        calib_summary[g] = {}
        line_parts = []
        for metric in ("maha_global", "knn_global", "maha_tumour", "knn_tumour"):
            col = f"{g}_{metric}{suf}"
            p95 = float(np.percentile(cdf[col], 95.0))
            p99 = float(np.percentile(cdf[col], 99.0))
            n95 = int((vdf[col] > p95).sum())
            n99 = int((vdf[col] > p99).sum())
            calib_summary[g][f"{metric}_p95"] = round(p95, 4)
            calib_summary[g][f"{metric}_p99"] = round(p99, 4)
            line_parts.append(f"{metric}: p95={p95:.4f} (v69:{n95}), p99={p99:.4f} (v69:{n99})")
        # OOD review/reject rate on clean val69 using group thresholds
        p95_m, p99_m = calib_summary[g]["maha_global_p95"], calib_summary[g]["maha_global_p99"]
        p95_k, p99_k = calib_summary[g]["knn_global_p95"], calib_summary[g]["knn_global_p99"]
        p99_mt = calib_summary[g]["maha_tumour_p99"]
        p99_kt = calib_summary[g]["knn_tumour_p99"]
        mg_v = vdf[f"{g}_maha_global{suf}"]
        kg_v = vdf[f"{g}_knn_global{suf}"]
        mt_v = vdf[f"{g}_maha_tumour{suf}"]
        kt_v = vdf[f"{g}_knn_tumour{suf}"]
        n_rej = int(((mg_v > p99_m) & (kg_v > p99_k) | (mt_v > p99_mt) & (kt_v > p99_kt)).sum())
        n_rev = int(((mg_v > p95_m) & (kg_v > p95_k) | (mg_v > p99_m) | (kg_v > p99_k) | (mt_v > p99_mt)).sum())
        print(f"[{g:11s}] OOD_rev={n_rev}/69, OOD_rej={n_rej}/69 | " + " | ".join(line_parts), flush=True)

    (out_dir / "robust_ood_calib_summary.json").write_text(json.dumps(calib_summary, indent=2), encoding="utf-8")

    # Missing-sequence OOD usefulness test (Task 3)
    thresh_old = json.loads((out_dir / "thresholds.json").read_text(encoding="utf-8"))
    val_clean_map = {r["case_id"]: r for r in vdf.to_dict(orient="records")}
    ms_df = _eval_missing_seq_ood(loaded_refs, val_clean_map, thresh_old, dev, out_dir)

    print("\n=== Missing-Sequence Route OOD Shift Evaluation (n=12 val cases, r1+r2 mean vs clean r12 p95/p99) ===", flush=True)
    r12_cal = calib_summary["r12"]
    clean_12 = vdf[vdf["case_id"].isin(ms_df["case_id"].unique())]
    print(
        f"Clean n=12: MahaG={clean_12['r12_maha_global_mean'].mean():.2f}, kNNG={clean_12['r12_knn_global_mean'].mean():.4f}, "
        f"MahaT={clean_12['r12_maha_tumour_mean'].mean():.2f} "
        f"(r12 calib p95={r12_cal['maha_global_p95']:.2f}/{r12_cal['knn_global_p95']:.4f}, "
        f"p99={r12_cal['maha_global_p99']:.2f}/{r12_cal['knn_global_p99']:.4f})",
        flush=True,
    )

    drop_t1c_sub = ms_df[ms_df["condition"] == "drop_t1c"]
    for cond_id, sub in ms_df.groupby("condition", sort=False):
        n_ood_rev = int(
            (
                ((sub["r12_maha_g_mean"] > r12_cal["maha_global_p95"]) & (sub["r12_knn_g_mean"] > r12_cal["knn_global_p95"]))
                | (sub["r12_maha_g_mean"] > r12_cal["maha_global_p99"])
                | (sub["r12_knn_g_mean"] > r12_cal["knn_global_p99"])
                | (sub["r12_maha_t_mean"] > r12_cal["maha_tumour_p99"])
            ).sum()
        )
        n_ood_rej = int(
            (
                ((sub["r12_maha_g_mean"] > r12_cal["maha_global_p99"]) & (sub["r12_knn_g_mean"] > r12_cal["knn_global_p99"]))
                | ((sub["r12_maha_t_mean"] > r12_cal["maha_tumour_p99"]) & (sub["r12_knn_t_mean"] > r12_cal["knn_tumour_p99"]))
            ).sum()
        )
        # AUROC vs clean_12 AND (for compound drops) vs drop_t1c_sub
        y_clean = np.concatenate([np.zeros(len(clean_12)), np.ones(len(sub))])
        auc_vs_clean_m = float(roc_auc_score(y_clean, np.concatenate([clean_12["r12_maha_global_mean"], sub["r12_maha_g_mean"]])))
        auc_vs_clean_k = float(roc_auc_score(y_clean, np.concatenate([clean_12["r12_knn_global_mean"], sub["r12_knn_g_mean"]])))
        extra_str = ""
        if cond_id in ("drop_t1c_motion", "drop_t1c_lesion"):
            y_d = np.concatenate([np.zeros(len(drop_t1c_sub)), np.ones(len(sub))])
            auc_dm = float(roc_auc_score(y_d, np.concatenate([drop_t1c_sub["r12_maha_g_mean"], sub["r12_maha_g_mean"]])))
            auc_dk = float(roc_auc_score(y_d, np.concatenate([drop_t1c_sub["r12_knn_g_mean"], sub["r12_knn_g_mean"]])))
            extra_str = f" | AUROC_vs_drop_t1c=(M:{auc_dm:.3f}, K:{auc_dk:.3f})"
        print(
            f"  {cond_id:16s}: MahaG={sub['r12_maha_g_mean'].mean():5.2f}, kNNG={sub['r12_knn_g_mean'].mean():.4f}, "
            f"MahaT={sub['r12_maha_t_mean'].mean():5.2f} | would_REV={n_ood_rev}/12, would_REJ={n_ood_rej}/12 | "
            f"AUROC_vs_clean=(M:{auc_vs_clean_m:.3f}, K:{auc_vs_clean_k:.3f}){extra_str}",
            flush=True,
        )

    print(f"\nDone in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
