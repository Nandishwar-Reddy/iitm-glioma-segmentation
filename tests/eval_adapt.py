#!/usr/bin/env python3
"""Evaluate zero-shot vs src/adapt.py domain adaptation across 3 simulated shifts (val69-only, <= 4h)."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import argparse
import gc
import hashlib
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

from src import corrupt, corrupt2  # noqa: E402
from src.adapt import (  # noqa: E402
    DEFAULT_POSTPROC,
    STRATEGY_CHOICES,
    _preprocess_case_with_seg,
    prepare_adapt_cases,
    run_adaptation,
)
from src.cache_io import load_case  # noqa: E402
from src.infer import load_model, predict_auto  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.postprocess import postprocess_probs  # noqa: E402
from src.repair import MODALITIES, load_raw_case_any, load_repair_bundle, repair_case  # noqa: E402
from src.run_case2 import choose_routed_checkpoints, route_name_from_ckpts  # noqa: E402
from src.triage2 import load_ref_stats2, triage_case2  # noqa: E402

SEED = 42
SHIFTS: tuple[str, ...] = ("A_scanner", "B_motion_blur", "C_drop_t1c")


def _hash_pack_sample() -> dict[str, tuple[int, str]]:
    files = [
        "pack/train/R2-0001.npz",
        "pack/train/R2-0002.npz",
        "pack/train/R2-0003.npz",
        "pack/test/R2-0008.npz",
        "pack/test/R2-0017.npz",
    ]
    out: dict[str, tuple[int, str]] = {}
    for fp in files:
        h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        out[fp] = (os.path.getsize(fp), h)
    return out


def _apply_domain_shift(raw_arr: np.ndarray, shift_name: str, seed: int) -> np.ndarray:
    if shift_name == "A_scanner":
        # Cross-channel nonlinear contrast/gamma + scanner scale/offset + B1 bias field + Rician noise
        cur = raw_arr.copy()
        params = [
            (0, 3.8, 18.0, 1.25),
            (1, 2.4, 14.0, 0.80),
            (2, 0.45, 9.0, 1.20),
            (3, 3.0, 22.0, 0.85),
        ]
        for idx_c, sc, sh, gm in params:
            cur, _ = corrupt.intensity_rescale(cur, idx=idx_c, scale=sc, shift=sh, gamma=gm, seed=seed + idx_c)
        cur, _ = corrupt.bias_field(cur, idx=None, strength=0.35, seed=seed + 10)
        cur, _ = corrupt.noise(cur, idx=None, snr=12.0, seed=seed + 20)
        return cur
    if shift_name == "B_motion_blur":
        cur, _ = corrupt2.motion_ghost2(raw_arr, idx=None, strength=0.30, variant="kspace_ghost", seed=seed)
        cur, _ = corrupt.gaussian_blur(cur, sigma=1.8, idx=None, seed=seed + 10)
        return cur
    if shift_name == "C_drop_t1c":
        cur, _ = corrupt.drop_modality(raw_arr, idx=1, seed=seed)
        return cur
    if shift_name == "clean":
        return raw_arr.copy()
    raise ValueError(f"Unknown shift: {shift_name}")


def _split_val69(data_root: str = "participants/participants") -> tuple[list[str], list[str]]:
    sp = json.loads(Path("pack/split_v1.json").read_text(encoding="utf-8"))
    val69 = sorted(sp["val"])
    rows: list[tuple[int, str]] = []
    for cid in val69:
        c = load_case("pack", cid, "train", load_seg=True)
        wt_vox = int((c["seg"] > 0).sum())
        rows.append((wt_vox, cid))
    rows.sort()
    rng = np.random.default_rng(SEED)
    strata = np.array_split(np.arange(len(rows)), 30)
    adapt_ids: list[str] = []
    for st in strata:
        pick = int(st[int(rng.integers(0, len(st)))])
        adapt_ids.append(rows[pick][1])
    adapt_set = set(adapt_ids)
    # Reorder adapt_ids stratified into nested prefixes (10, 20, 30) spanning tumour sizes
    adapt_sorted = [cid for _, cid in rows if cid in adapt_set]
    pick10 = {adapt_sorted[i] for i in np.linspace(0, len(adapt_sorted) - 1, 10, dtype=int)}
    rem20 = [c for c in adapt_sorted if c not in pick10]
    pick10_more = {rem20[i] for i in np.linspace(0, len(rem20) - 1, 10, dtype=int)}
    n10 = sorted(pick10)
    n20 = sorted(pick10 | pick10_more)
    n30 = sorted(adapt_sorted)
    assert len(n10) == 10 and len(n20) == 20 and len(n30) == 30
    test_39 = sorted(set(val69) - adapt_set)
    assert len(test_39) == 39 and set(n30).isdisjoint(test_39)
    return n30, test_39, n10, n20  # type: ignore[return-value]


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_datasets(
    out_root: Path,
    data_root: str,
    dev: torch.device,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Build adapt_{10,20,30} raw NIfTI folders + pre-prepared caches + test_39 cropped caches."""
    split_json = out_root / "val69_eval_split.json"
    if split_json.is_file():
        sp_meta = json.loads(split_json.read_text(encoding="utf-8"))
        n10, n20, n30, test_39 = sp_meta["adapt_10"], sp_meta["adapt_20"], sp_meta["adapt_30"], sp_meta["test_39"]
    else:
        n30, test_39, n10, n20 = _split_val69(data_root)
        split_json.parent.mkdir(parents=True, exist_ok=True)
        split_json.write_text(
            json.dumps({"adapt_10": n10, "adapt_20": n20, "adapt_30": n30, "test_39": test_39}, indent=2),
            encoding="utf-8",
        )

    bundle = load_repair_bundle("runs/repair/repair_bundle.pkl")
    ref2, prior4, tmpl4 = load_ref_stats2("runs/impact/ref_stats2.json")

    for sh in SHIFTS:
        sh_dir = out_root / "datasets" / sh
        d30 = sh_dir / "adapt_30"
        d20 = sh_dir / "adapt_20"
        d10 = sh_dir / "adapt_10"
        t39_dir = sh_dir / "test_39_prep"
        t39_meta_p = sh_dir / "test_39_routes.json"

        # 1. Adapt 30 raw NIfTIs + hardlinks for 10 and 20
        for cid in n30:
            cdir30 = d30 / cid
            if not (cdir30 / f"{cid}_seg.nii.gz").is_file():
                cdir30.mkdir(parents=True, exist_ok=True)
                raw_arr, _ = load_raw_case_any(data_root, cid)
                c_seed = SEED + int(cid.split("-")[1])
                sh_arr = _apply_domain_shift(raw_arr, sh, seed=c_seed)
                ref_t1 = nib.load(str(Path(data_root) / "train" / cid / f"{cid}_t1n.nii.gz"))
                hdr_f = ref_t1.header.copy()
                hdr_f.set_data_dtype(np.float32)
                for idx_m, m in enumerate(MODALITIES):
                    if sh == "C_drop_t1c" and m == "t1c":
                        # Zero-array NIfTI matching pipeline missing-modality format
                        nib.save(nib.Nifti1Image(sh_arr[idx_m].astype(np.float32), ref_t1.affine, header=hdr_f), str(cdir30 / f"{cid}_{m}.nii.gz"))
                    else:
                        nib.save(nib.Nifti1Image(sh_arr[idx_m].astype(np.float32), ref_t1.affine, header=hdr_f), str(cdir30 / f"{cid}_{m}.nii.gz"))
                seg_src = nib.load(str(Path(data_root) / "train" / cid / f"{cid}_seg.nii.gz"))
                nib.save(seg_src, str(cdir30 / f"{cid}_seg.nii.gz"))

            for sub_ids, sub_dir in ((n20, d20), (n10, d10)):
                if cid in sub_ids:
                    cd_sub = sub_dir / cid
                    cd_sub.mkdir(parents=True, exist_ok=True)
                    for fpath in cdir30.glob("*.nii.gz"):
                        _link_or_copy(fpath, cd_sub / fpath.name)

        # Shared repaired+cropped prep_cache for adapt_30 (run once per shift)
        shared_prep = sh_dir / "shared_adapt_prep"
        prepare_adapt_cases(d30, prep_dir=shared_prep, do_repair=True, dev=dev)

        # 2. Test 39 repaired+cropped cache + router v2 checkpoint selection
        if not t39_meta_p.is_file():
            t39_dir.mkdir(parents=True, exist_ok=True)
            routes_map: dict[str, Any] = {}
            for cid in test_39:
                raw_arr, hdr = load_raw_case_any(data_root, cid)
                c_seed = SEED + int(cid.split("-")[1])
                sh_arr = _apply_domain_shift(raw_arr, sh, seed=c_seed)
                rep_arr, rep_hdr, _ = repair_case(sh_arr, hdr, bundle, device=dev)
                tr_res = triage_case2(rep_arr, header_info=rep_hdr, ref_stats2=ref2, atlas_prior_4mm=prior4, atlas_tmpl_4mm=tmpl4)
                ckpts_v2, reason_v2, _ = choose_routed_checkpoints(rep_arr, tr_res, router="v2")
                rname_v2 = route_name_from_ckpts(ckpts_v2, router="v2")

                seg_raw = nib.load(str(Path(data_root) / "train" / cid / f"{cid}_seg.nii.gz")).get_fdata(dtype=np.float32)
                seg_int = np.rint(seg_raw).astype(np.uint8)
                img_f16, bm_u8, seg_c, avail, _, _ = _preprocess_case_with_seg(rep_arr, seg_int)
                np.savez(t39_dir / f"{cid}.npz", image=img_f16, brain=bm_u8, seg=seg_c, avail=avail)
                routes_map[cid] = {"route": rname_v2, "ckpts": ckpts_v2, "reason": reason_v2}
            t39_meta_p.write_text(json.dumps(routes_map, indent=2), encoding="utf-8")
            print(f"[Dataset {sh}] Built adapt_30 + test_39 caches", flush=True)

    # Also clean test_39 cache for anti-forgetting check
    clean_t39 = out_root / "datasets" / "clean_test_39"
    if not (clean_t39 / "ready.flag").is_file():
        clean_t39.mkdir(parents=True, exist_ok=True)
        for cid in test_39:
            loaded = load_case("pack", cid, "train", load_seg=True)
            img = loaded["image"]
            bm = loaded["brain"]
            seg = loaded["seg"]
            av = np.ones(4, dtype=np.float32)
            np.savez(clean_t39 / f"{cid}.npz", image=img, brain=bm, seg=seg, avail=av)
        (clean_t39 / "ready.flag").write_text("ok", encoding="utf-8")

    return n10, n20, n30, test_39


@torch.no_grad()
def eval_single_ckpt_on_prep(
    ckpt_path: Path | str,
    prep_dir: Path,
    case_ids: list[str],
    dev: torch.device,
) -> dict[str, float]:
    """Evaluate one checkpoint on cropped .npz test cases using official score_case (tta=none)."""
    model = load_model(ckpt_path, device=dev)
    totals, wts, tcs, ets = [], [], [], []
    try:
        for cid in case_ids:
            with np.load(prep_dir / f"{cid}.npz", allow_pickle=False) as zf:
                img_f16 = zf["image"]
                seg = zf["seg"]
                avail = zf["avail"].tolist()
            probs = predict_auto(
                model,
                img_f16,
                tta="none",
                amp=(dev.type == "cuda"),
                device=dev,
                patch=(128, 128, 128),
                overlap=0.5,
                force_sliding=bool(dev.type == "cuda"),
                avail=avail,
            ).astype(np.float32)
            lbl = postprocess_probs(probs, DEFAULT_POSTPROC)
            sc = score_case(lbl, seg)
            totals.append(float(sc["total_points"]))
            wts.append(float(sc["dice_WT"]))
            tcs.append(float(sc["dice_TC"]))
            ets.append(float(sc["dice_ET"]))
    finally:
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
    return {
        "total": round(float(np.mean(totals)), 3),
        "dice_WT": round(float(np.mean(wts)), 4),
        "dice_TC": round(float(np.mean(tcs)), 4),
        "dice_ET": round(float(np.mean(ets)), 4),
    }


@torch.no_grad()
def eval_routed_ensemble_on_prep(
    prep_dir: Path,
    routes_json: Path,
    case_ids: list[str],
    dev: torch.device,
    replace_robust1_with: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate router v2 ensemble sequentially per checkpoint on cached test_39."""
    routes_map = json.loads(routes_json.read_text(encoding="utf-8"))
    prob_acc: dict[str, np.ndarray] = {}
    prob_cnt: dict[str, int] = {}

    needed_by_ckpt: dict[str, list[str]] = {}
    route_counts: dict[str, int] = {}
    for cid in case_ids:
        rinfo = routes_map[cid]
        route_counts[rinfo["route"]] = route_counts.get(rinfo["route"], 0) + 1
        ckpts = [
            (str(replace_robust1_with) if (replace_robust1_with is not None and "robust1" in c.lower()) else c)
            for c in rinfo["ckpts"]
        ]
        for cp in ckpts:
            needed_by_ckpt.setdefault(cp, []).append(cid)

    for cp, cids_for_cp in needed_by_ckpt.items():
        model = load_model(cp, device=dev)
        try:
            for cid in cids_for_cp:
                with np.load(prep_dir / f"{cid}.npz", allow_pickle=False) as zf:
                    img_f16 = zf["image"]
                    avail = zf["avail"].tolist()
                pk = predict_auto(
                    model,
                    img_f16,
                    tta="none",
                    amp=(dev.type == "cuda"),
                    device=dev,
                    patch=(128, 128, 128),
                    overlap=0.5,
                    force_sliding=bool(dev.type == "cuda"),
                    avail=avail,
                ).astype(np.float32)
                if cid not in prob_acc:
                    prob_acc[cid] = pk
                    prob_cnt[cid] = 1
                else:
                    prob_acc[cid] += pk
                    prob_cnt[cid] += 1
        finally:
            del model
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

    totals, wts, tcs, ets = [], [], [], []
    for cid in case_ids:
        avg_p = np.clip(prob_acc[cid] / float(prob_cnt[cid]), 0.0, 1.0)
        lbl = postprocess_probs(avg_p, DEFAULT_POSTPROC)
        with np.load(prep_dir / f"{cid}.npz", allow_pickle=False) as zf:
            seg = zf["seg"]
        sc = score_case(lbl, seg)
        totals.append(float(sc["total_points"]))
        wts.append(float(sc["dice_WT"]))
        tcs.append(float(sc["dice_TC"]))
        ets.append(float(sc["dice_ET"]))
    return {
        "total": round(float(np.mean(totals)), 3),
        "dice_WT": round(float(np.mean(wts)), 4),
        "dice_TC": round(float(np.mean(tcs)), 4),
        "dice_ET": round(float(np.mean(ets)), 4),
        "route_counts": route_counts,
    }


def _seed_shared_prep_cache(shared_prep: Path, run_out_dir: Path, subset_ids: list[str]) -> None:
    pdir = run_out_dir / "prep_cache"
    pdir.mkdir(parents=True, exist_ok=True)
    for cid in subset_ids:
        for ext in (".npz", ".json"):
            src = shared_prep / f"{cid}{ext}"
            dst = pdir / f"{cid}{ext}"
            if src.is_file() and not dst.is_file():
                _link_or_copy(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark src/adapt.py across 3 domain shifts (<= 4h).")
    parser.add_argument("--data-root", default="participants/participants")
    parser.add_argument("--out-root", type=Path, default=Path("runs/adapt_eval"))
    parser.add_argument("--minutes-per-run", type=float, default=5.5)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    t0_all = time.perf_counter()
    before_hashes = _hash_pack_sample()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"

    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)

    n10, n20, n30, test_39 = build_datasets(out_root, args.data_root, dev)
    id_subsets = {10: n10, 20: n20, 30: n30}

    # Zero-shot evaluation on test_39 across clean + A, B, C
    zs_json = out_root / "zero_shot_test39.json"
    if args.resume and zs_json.is_file():
        zs_results = json.loads(zs_json.read_text(encoding="utf-8"))
        print("[Zero-shot] Loaded cached", zs_json, flush=True)
    else:
        zs_results: dict[str, Any] = {}
        clean_dir = out_root / "datasets" / "clean_test_39"
        zs_results["clean_robust1"] = eval_single_ckpt_on_prep("runs/robust1/best_ema.pt", clean_dir, test_39, dev)
        for sh in SHIFTS:
            t39_dir = out_root / "datasets" / sh / "test_39_prep"
            r_json = out_root / "datasets" / sh / "test_39_routes.json"
            zs_r1 = eval_single_ckpt_on_prep("runs/robust1/best_ema.pt", t39_dir, test_39, dev)
            zs_router = eval_routed_ensemble_on_prep(t39_dir, r_json, test_39, dev)
            zs_results[sh] = {"robust1": zs_r1, "router_v2": zs_router}
            print(f"[Zero-shot {sh}] robust1={zs_r1} | router_v2={zs_router}", flush=True)
        zs_json.write_text(json.dumps(zs_results, indent=2), encoding="utf-8")

    # Restricted grid (18 runs, <= 4h total including dataset prep & zero-shot):
    #   - N=20 across all 4 strategies x 3 shifts (12 runs)
    #   - N=10 and N=30 for norm_decoder x 3 shifts (6 runs -> full N={10,20,30} learning curve)
    experiments: list[tuple[str, int, str]] = []
    for sh in SHIFTS:
        for strat in STRATEGY_CHOICES:
            experiments.append((sh, 20, strat))
        for n_sz in (10, 30):
            experiments.append((sh, n_sz, "norm_decoder"))

    results_csv = out_root / "adapt_benchmark_results.csv"
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, int, str]] = set()
    if args.resume and results_csv.is_file():
        prev_df = pd.read_csv(results_csv)
        rows = prev_df.to_dict(orient="records")
        done_keys = {(str(r["shift"]), int(r["n_cases"]), str(r["strategy"])) for r in rows}
        print(f"[Resume] Loaded {len(done_keys)}/{len(experiments)} completed adaptation runs", flush=True)

    clean_t39_dir = out_root / "datasets" / "clean_test_39"
    clean_base_tot = float(zs_results["clean_robust1"]["total"])

    for idx_e, (sh, n_sz, strat) in enumerate(experiments, 1):
        if (sh, n_sz, strat) in done_keys:
            continue
        sh_dir = out_root / "datasets" / sh
        cases_dir = sh_dir / f"adapt_{n_sz}"
        run_out = out_root / "runs" / f"{sh}_N{n_sz}_{strat}"
        _seed_shared_prep_cache(sh_dir / "shared_adapt_prep", run_out, id_subsets[n_sz])

        print(f"\n=== [{idx_e}/{len(experiments)}] {sh} | N={n_sz} | strategy={strat} (budget={args.minutes_per_run}m) ===", flush=True)
        ns = argparse.Namespace(
            cases_dir=cases_dir,
            init=Path("runs/robust1/best_ema.pt"),
            out_dir=run_out,
            minutes=float(args.minutes_per_run),
            strategy=strat,
            l2sp_lambda=1e-3,
            replay_ratio=0.25,
            replay_n=30,
            pack_root=Path("pack_all"),
            exclude_split_val=Path("pack/split_v1.json"),
            patch_size=[96],
            batch_size=1,
            grad_accum=4,
            lr=None,
            enc_lr_mult=0.1,
            weight_decay=1e-4,
            grad_clip=12.0,
            val_frac=0.20,
            val_every=25,
            max_steps=0,
            wise_alphas=[0.25, 0.5, 0.75, 1.0],
            no_repair=False,
            bundle_path=Path("runs/repair/repair_bundle.pkl"),
            no_checkpoint=False,
            seed=SEED,
            allow_cpu=False,
        )
        summ = run_adaptation(ns)

        # Evaluate adapted checkpoint on unseen shifted test_39 + clean test_39 (retention)
        t39_dir = sh_dir / "test_39_prep"
        sh_eval = eval_single_ckpt_on_prep(summ["ckpt_path"], t39_dir, test_39, dev)
        cl_eval = eval_single_ckpt_on_prep(summ["ckpt_path"], clean_t39_dir, test_39, dev)

        zs_r1_tot = float(zs_results[sh]["robust1"]["total"])
        zs_rt_tot = float(zs_results[sh]["router_v2"]["total"])
        rec = {
            "shift": sh,
            "n_cases": n_sz,
            "strategy": strat,
            "steps": int(summ["steps_completed"]),
            "wise_alpha": float(summ["best_wise_alpha"]),
            "adapt_val_zero": round(float(summ["zero_shot_val"]["total"]), 3),
            "adapt_val_wise": round(float(summ["best_wise_val_total"]), 3),
            "zs_robust1_tot": zs_r1_tot,
            "zs_router_tot": zs_rt_tot,
            "adapted_tot": sh_eval["total"],
            "delta_vs_zs_r1": round(sh_eval["total"] - zs_r1_tot, 3),
            "delta_vs_zs_router": round(sh_eval["total"] - zs_rt_tot, 3),
            "adapted_WT_dice": sh_eval["dice_WT"],
            "adapted_TC_dice": sh_eval["dice_TC"],
            "adapted_ET_dice": sh_eval["dice_ET"],
            "clean_retention_tot": cl_eval["total"],
            "clean_delta": round(cl_eval["total"] - clean_base_tot, 3),
            "peak_vram_mb": float(summ["peak_vram_mb"]),
            "adapt_wall_sec": float(summ["total_wall_sec"]),
        }
        rows.append(rec)
        pd.DataFrame(rows).to_csv(results_csv, index=False)
        print(
            f"  [Test39 {sh} N={n_sz} {strat}] adapted={sh_eval['total']:.2f} "
            f"(d_r1={rec['delta_vs_zs_r1']:+.2f}, d_rt={rec['delta_vs_zs_router']:+.2f}) | "
            f"ET_dice={sh_eval['dice_ET']:.3f} | clean_ret={cl_eval['total']:.2f} ({rec['clean_delta']:+.2f})",
            flush=True,
        )

    # Also test best adapted checkpoint per shift inside Router v2
    df = pd.DataFrame(rows)
    router_adapted_rows: list[dict[str, Any]] = []
    for sh in SHIFTS:
        sub = df[df["shift"] == sh].sort_values("adapted_tot", ascending=False)
        best_r = sub.iloc[0]
        best_ckpt = out_root / "runs" / f"{sh}_N{int(best_r['n_cases'])}_{best_r['strategy']}" / "best.pt"
        t39_dir = out_root / "datasets" / sh / "test_39_prep"
        r_json = out_root / "datasets" / sh / "test_39_routes.json"
        rt_ad = eval_routed_ensemble_on_prep(t39_dir, r_json, test_39, dev, replace_robust1_with=best_ckpt)
        router_adapted_rows.append({
            "shift": sh,
            "best_run": f"N{int(best_r['n_cases'])}_{best_r['strategy']}",
            "zs_robust1_tot": float(zs_results[sh]["robust1"]["total"]),
            "zs_router_tot": float(zs_results[sh]["router_v2"]["total"]),
            "adapted_solo_tot": float(best_r["adapted_tot"]),
            "adapted_in_router_tot": rt_ad["total"],
            "adapted_in_router_ET_dice": rt_ad["dice_ET"],
        })
    pd.DataFrame(router_adapted_rows).to_csv(out_root / "router_with_adapted_summary.csv", index=False)

    after_hashes = _hash_pack_sample()
    assert before_hashes == after_hashes, "PACK FILES CHANGED!"
    total_wall = time.perf_counter() - t0_all
    print(f"\nALL ADAPTATION BENCHMARKS DONE in {total_wall/60:.1f} min ({total_wall/3600:.2f} h). Pack hashes unchanged.", flush=True)


if __name__ == "__main__":
    main()
