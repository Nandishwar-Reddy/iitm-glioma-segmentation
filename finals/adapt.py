#!/usr/bin/env python3
"""Fast, 4 GB-GPU-safe domain adaptation for ResUNet3D (base=32, in_ch=10) with anti-forgetting & WiSE-FT."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ast
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any, Sequence

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case  # noqa: E402
from src.dataset import _pad_to_min_shape  # noqa: E402
from src.gpu_aug import build_input_channels_torch  # noqa: E402
from src.infer import inspect_checkpoint, load_model, predict_auto  # noqa: E402
from src.leaderboard_score import score_case  # noqa: E402
from src.losses import RegionLoss  # noqa: E402
from src.postprocess import PostprocParams, postprocess_probs  # noqa: E402
from src.preprocess import EXPECTED_SHAPE, FALLBACK_MIN_VOXELS, PREPROCESS_CONFIG  # noqa: E402
from src.regions import labels_to_regions  # noqa: E402
from src.repair import MODALITIES, _apply_orient_fullres, load_repair_bundle, repair_case  # noqa: E402
from src.run_case import _load_case_dir  # noqa: E402

STRATEGY_CHOICES: tuple[str, ...] = ("head", "decoder", "norm_decoder", "full_lowlr")
DEFAULT_STRATEGY_LRS: dict[str, float] = {
    "head": 3e-4,
    "decoder": 2e-4,
    "norm_decoder": 2e-4,
    "full_lowlr": 2e-5,
}
DEFAULT_POSTPROC = PostprocParams(et_thr=0.5, et_cc_min=0, et_total_min=50)
WISE_ALPHAS_DEFAULT: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _discover_labelled_case_dirs(cases_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return sorted list of (case_id, case_dir, seg_path) inside cases_dir."""
    if not cases_dir.is_dir():
        raise FileNotFoundError(f"cases-dir not found: {cases_dir}")
    out: list[tuple[str, Path, Path]] = []
    for sub in sorted(cases_dir.iterdir()):
        if not sub.is_dir():
            continue
        cid = sub.name
        seg_p = sub / f"{cid}_seg.nii.gz"
        if not seg_p.is_file():
            cands = sorted(sub.glob("*_seg.nii.gz"))
            if not cands:
                continue
            seg_p = cands[0]
        if any((sub / f"{cid}_{m}.nii.gz").is_file() for m in MODALITIES) or any(sub.glob("*.nii.gz")):
            out.append((cid, sub, seg_p))
    if not out:
        raise FileNotFoundError(f"No labelled case subdirectories found under {cases_dir}")
    return out


def _apply_ori_steps_to_seg(seg: np.ndarray, applied_steps: Sequence[str]) -> np.ndarray:
    """Apply the same spatial perm/flip operations recorded by repair_orientation to seg."""
    cur = seg[None, ...].astype(np.uint8, copy=False)
    for step in applied_steps:
        m = re.search(r"perm=(\([^)]+\)),flips=(\([^)]+\))", step)
        if m:
            perm = tuple(int(v) for v in ast.literal_eval(m.group(1)))
            flips = tuple(bool(v) for v in ast.literal_eval(m.group(2)))
            cur = _apply_orient_fullres(cur, perm, flips)
        elif step.startswith("lr_asymmetry_fix"):
            cur = _apply_orient_fullres(cur, (0, 1, 2), (True, False, False))
    return np.ascontiguousarray(cur[0], dtype=np.uint8)


def _preprocess_case_with_seg(
    raw_arr: np.ndarray,
    seg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int], tuple[int, int, int]]:
    """Crop to bbox(brain | seg>0) + margin 8, clip [0.5,99.5] & z-score inside brain per present channel."""
    margin = int(PREPROCESS_CONFIG["crop_margin"])
    clip_pcts = [float(p) for p in PREPROCESS_CONFIG["clip_percentiles"]]
    d_o, h_o, w_o = raw_arr.shape[1:]

    avail = np.array([1.0 if bool(np.any(raw_arr[c] != 0.0)) else 0.0 for c in range(4)], dtype=np.float32)
    brain = np.any(raw_arr != 0.0, axis=0)
    fg = brain | (seg > 0)
    if not np.any(fg):
        raise ValueError("Empty brain and label mask")

    ax0 = np.flatnonzero(fg.any(axis=(1, 2)))
    ax1 = np.flatnonzero(fg.any(axis=(0, 2)))
    ax2 = np.flatnonzero(fg.any(axis=(0, 1)))
    x0 = max(0, int(ax0[0]) - margin)
    x1 = min(d_o, int(ax0[-1]) + 1 + margin)
    y0 = max(0, int(ax1[0]) - margin)
    y1 = min(h_o, int(ax1[-1]) + 1 + margin)
    z0 = max(0, int(ax2[0]) - margin)
    z1 = min(w_o, int(ax2[-1]) + 1 + margin)

    bm = brain[x0:x1, y0:y1, z0:z1]
    seg_c = np.ascontiguousarray(seg[x0:x1, y0:y1, z0:z1], dtype=np.uint8)

    norm_ch: list[np.ndarray] = []
    for c in range(4):
        mc = raw_arr[c, x0:x1, y0:y1, z0:z1]
        if avail[c] == 0.0:
            norm_ch.append(np.zeros_like(mc, dtype=np.float16))
            continue
        v = mc[bm & (mc > 0)]
        if v.size < FALLBACK_MIN_VOXELS:
            v = mc[bm]
        if v.size == 0:
            norm_ch.append(np.zeros_like(mc, dtype=np.float16))
            avail[c] = 0.0
            continue
        lo, hi = np.percentile(v, clip_pcts)
        lo_f, hi_f = float(lo), float(hi)
        vc = np.clip(v, lo_f, hi_f)
        mu = float(np.mean(vc, dtype=np.float64))
        sd = max(float(np.std(vc, dtype=np.float64)), 1e-6)
        out = (np.clip(mc, lo_f, hi_f) - mu) / sd
        out[~bm] = 0.0
        norm_ch.append(out.astype(np.float16))

    img_f16 = np.stack(norm_ch, axis=0).astype(np.float16, copy=False)
    return img_f16, bm.astype(np.uint8), seg_c, avail, (x0, y0, z0), (x1, y1, z1)


def prepare_adapt_cases(
    cases_dir: Path,
    prep_dir: Path,
    do_repair: bool = True,
    bundle_path: Path = Path("runs/repair/repair_bundle.pkl"),
    dev: torch.device | None = None,
) -> list[dict[str, Any]]:
    """Load, optionally repair, and preprocess all labelled cases into compact .npz caches under prep_dir."""
    prep_dir.mkdir(parents=True, exist_ok=True)
    discovered = _discover_labelled_case_dirs(cases_dir)
    bundle = load_repair_bundle(bundle_path) if (do_repair and bundle_path.is_file()) else None
    r_dev = dev if dev is not None else torch.device("cpu")

    records: list[dict[str, Any]] = []
    for cid, cdir, seg_p in discovered:
        npz_p = prep_dir / f"{cid}.npz"
        meta_p = prep_dir / f"{cid}.json"
        if npz_p.is_file() and meta_p.is_file():
            records.append(json.loads(meta_p.read_text(encoding="utf-8")))
            continue

        _, raw_arr, hdr, _ = _load_case_dir(cdir)
        seg_raw = nib.load(str(seg_p)).get_fdata(dtype=np.float32)
        seg_int = np.rint(seg_raw).astype(np.uint8)
        if not np.all((seg_int >= 0) & (seg_int <= 3)):
            raise ValueError(f"{cid}: unexpected segmentation labels outside {{0,1,2,3}}")

        rep_actions: list[str] = []
        if bundle is not None:
            raw_arr, hdr, rep_detail = repair_case(raw_arr, hdr, bundle, device=r_dev)
            ori_log = rep_detail.get("orientation", {})
            if ori_log.get("applied") and rep_detail["orientation"].get("applied_steps"):
                seg_int = _apply_ori_steps_to_seg(seg_int, rep_detail["orientation"]["applied_steps"])
            rep_actions = list(rep_detail.get("actions", []))

        img_f16, bm_u8, seg_c, avail, c0, c1 = _preprocess_case_with_seg(raw_arr, seg_int)
        np.savez(npz_p, image=img_f16, brain=bm_u8, seg=seg_c, avail=avail)

        rec = {
            "case_id": cid,
            "npz_path": str(npz_p),
            "wt_voxels": int((seg_c > 0).sum()),
            "et_voxels": int((seg_c == 3).sum()),
            "avail": [float(v) for v in avail],
            "cropped_shape": [int(v) for v in img_f16.shape[1:]],
            "repair_actions": rep_actions,
        }
        meta_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
    return records


def stratified_adapt_val_split(
    records: list[dict[str, Any]],
    val_frac: float = 0.20,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified 80/20 split sorted by WT tumour voxel count across quantile bins."""
    n = len(records)
    if n < 2:
        raise ValueError(f"Need at least 2 cases for 80/20 adapt/val split, got {n}")
    n_val = max(1, min(n - 1, int(round(float(val_frac) * n))))
    ordered = sorted(records, key=lambda r: (int(r["wt_voxels"]), str(r["case_id"])))
    rng = np.random.default_rng(int(seed))

    val_indices: set[int] = set()
    strata = np.array_split(np.arange(n), n_val)
    for st in strata:
        if len(st) > 0:
            val_indices.add(int(st[int(rng.integers(0, len(st)))]))

    train_recs = [r for i, r in enumerate(ordered) if i not in val_indices]
    val_recs = [r for i, r in enumerate(ordered) if i in val_indices]
    return train_recs, val_recs


def select_replay_ids(
    pack_root: Path = Path("pack_all"),
    replay_n: int = 30,
    exclude_split_val: Path = Path("pack/split_v1.json"),
    seed: int = 42,
) -> list[str]:
    """Sample cached Round 2 replay IDs from pack_all excluding held-out val69."""
    idx_p = pack_root / "index.csv"
    if not idx_p.is_file():
        return []
    df = pd.read_csv(idx_p)
    pool = set(str(x) for x in df["case_id"].tolist())
    if exclude_split_val.is_file():
        sp = json.loads(exclude_split_val.read_text(encoding="utf-8"))
        pool -= set(str(x) for x in sp.get("val", []))
    pool_sorted = sorted(pool)
    if not pool_sorted:
        return []
    k = min(int(replay_n), len(pool_sorted))
    rng = np.random.default_rng(int(seed))
    chosen = rng.choice(len(pool_sorted), size=k, replace=False)
    return sorted(pool_sorted[int(i)] for i in chosen)


def configure_adaptation_params(
    model: nn.Module,
    strategy: str,
    lr: float | None = None,
    enc_lr_mult: float = 0.1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Freeze/unfreeze parameters and build optimizer param groups for the requested strategy."""
    if strategy not in STRATEGY_CHOICES:
        raise ValueError(f"Unsupported strategy='{strategy}'; expected {STRATEGY_CHOICES}")
    base_lr = float(lr if lr is not None else DEFAULT_STRATEGY_LRS[strategy])

    norm_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (nn.InstanceNorm3d, nn.GroupNorm, nn.BatchNorm3d)):
            for p in mod.parameters(recurse=False):
                norm_param_ids.add(id(p))

    dec_head_params: list[torch.nn.Parameter] = []
    enc_norm_params: list[torch.nn.Parameter] = []
    enc_conv_params: list[torch.nn.Parameter] = []

    for p in model.parameters():
        p.requires_grad = False

    for name, p in model.named_parameters():
        is_head = name.startswith(("head_full.", "head_half.", "head_quarter.", "head."))
        is_dec = name.startswith("dec")
        is_enc = name.startswith("enc")
        is_norm = id(p) in norm_param_ids

        if strategy == "head":
            if is_head or is_norm:
                p.requires_grad = True
                if is_head or not is_enc:
                    dec_head_params.append(p)
                else:
                    enc_norm_params.append(p)
        elif strategy == "decoder":
            if is_head or is_dec:
                p.requires_grad = True
                dec_head_params.append(p)
        elif strategy == "norm_decoder":
            if is_head or is_dec or is_norm:
                p.requires_grad = True
                if is_head or is_dec:
                    dec_head_params.append(p)
                else:
                    enc_norm_params.append(p)
        elif strategy == "full_lowlr":
            p.requires_grad = True
            if is_head or is_dec:
                dec_head_params.append(p)
            else:
                enc_conv_params.append(p)

    param_groups: list[dict[str, Any]] = []
    if dec_head_params:
        param_groups.append({"params": dec_head_params, "lr": base_lr, "name": "decoder_head"})
    if enc_norm_params:
        # Adaptation of norm affines stays responsive while keeping encoder convs frozen
        norm_lr = base_lr if strategy == "head" else base_lr
        param_groups.append({"params": enc_norm_params, "lr": norm_lr, "name": "encoder_norm_affine"})
    if enc_conv_params:
        param_groups.append({"params": enc_conv_params, "lr": base_lr * float(enc_lr_mult), "name": "encoder_body"})

    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_count = sum(p.numel() for p in model.parameters())
    stats = {
        "strategy": strategy,
        "base_lr": base_lr,
        "enc_lr_mult": float(enc_lr_mult),
        "trainable_params": int(trainable_count),
        "total_params": int(total_count),
        "trainable_pct": round(100.0 * trainable_count / max(total_count, 1), 2),
        "param_groups": [
            {"name": g["name"], "lr": float(g["lr"]), "n_params": int(sum(x.numel() for x in g["params"]))}
            for g in param_groups
        ],
    }
    return param_groups, stats


def _extract_patch_from_arrays(
    image: np.ndarray,
    brain: np.ndarray,
    seg: np.ndarray,
    avail: np.ndarray,
    patch_size: tuple[int, int, int],
    rng: np.random.Generator,
    augment: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample one 3D patch with (0.5 ET, 0.3 WT, 0.2 random) centering and channel-safe augmentation."""
    img_pad, bm_pad, seg_pad = _pad_to_min_shape(image, brain > 0, seg, patch_size)
    spatial = img_pad.shape[1:]
    p0, p1, p2 = patch_size

    et_coords = np.argwhere(seg_pad == 3)
    wt_coords = np.argwhere(seg_pad > 0)
    mode = int(rng.choice(3, p=(0.5, 0.3, 0.2)))
    if mode == 0 and et_coords.shape[0] > 0:
        centre = et_coords[int(rng.integers(0, et_coords.shape[0]))]
    elif mode in (0, 1) and wt_coords.shape[0] > 0:
        centre = wt_coords[int(rng.integers(0, wt_coords.shape[0]))]
    else:
        centre = np.array([
            int(rng.integers(0, spatial[0])),
            int(rng.integers(0, spatial[1])),
            int(rng.integers(0, spatial[2])),
        ])

    jitter = rng.integers(-16, 17, size=3)
    c = centre + jitter
    s0 = int(np.clip(int(c[0]) - p0 // 2, 0, spatial[0] - p0))
    s1 = int(np.clip(int(c[1]) - p1 // 2, 0, spatial[1] - p1))
    s2 = int(np.clip(int(c[2]) - p2 // 2, 0, spatial[2] - p2))

    img_p = img_pad[:, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2].astype(np.float32, copy=True)
    bm_p = bm_pad[s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2].copy()
    seg_p = seg_pad[s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2].copy()

    if augment:
        for ax in range(3):
            if rng.random() < 0.5:
                img_p = np.flip(img_p, axis=ax + 1)
                bm_p = np.flip(bm_p, axis=ax)
                seg_p = np.flip(seg_p, axis=ax)
        img_p = np.ascontiguousarray(img_p, dtype=np.float32)
        bm_p = np.ascontiguousarray(bm_p)
        seg_p = np.ascontiguousarray(seg_p)

        if np.any(bm_p):
            scales = rng.uniform(0.9, 1.1, size=4).astype(np.float32)
            shifts = rng.uniform(-0.1, 0.1, size=4).astype(np.float32)
            for ch in range(4):
                if avail[ch] > 0.0:
                    img_p[ch, bm_p] = img_p[ch, bm_p] * scales[ch] + shifts[ch]
                else:
                    img_p[ch].fill(0.0)
            if rng.random() < 0.2:
                n_bm = int(bm_p.sum())
                for ch in range(4):
                    if avail[ch] > 0.0:
                        img_p[ch, bm_p] += rng.normal(0.0, 0.03, size=n_bm).astype(np.float32)
    else:
        img_p = np.ascontiguousarray(img_p, dtype=np.float32)

    img_p[:, ~bm_p] = 0.0
    for ch in range(4):
        if avail[ch] == 0.0:
            img_p[ch].fill(0.0)

    reg_np = labels_to_regions(seg_p.astype(np.int64, copy=False))
    return (
        torch.from_numpy(img_p),
        torch.from_numpy(reg_np.astype(np.float32, copy=False)),
        torch.from_numpy(avail.astype(np.float32, copy=False)),
    )


def _compute_l2sp_penalty(
    model: nn.Module,
    theta0_trainable: dict[str, torch.Tensor],
    lam: float,
) -> torch.Tensor:
    if lam <= 0.0 or not theta0_trainable:
        return next(model.parameters()).new_zeros((), dtype=torch.float32)
    sq_sum = next(model.parameters()).new_zeros((), dtype=torch.float32)
    for name, p in model.named_parameters():
        if p.requires_grad and name in theta0_trainable:
            diff = p.float() - theta0_trainable[name]
            sq_sum = sq_sum + diff.pow(2).sum()
    return 0.5 * float(lam) * sq_sum


@torch.no_grad()
def evaluate_val_split(
    model: nn.Module,
    val_recs: Sequence[dict[str, Any]],
    dev: torch.device,
) -> dict[str, float]:
    """Evaluate official leaderboard TOTAL (/85) and WT/TC/ET Dice on the 20% val split."""
    model.eval()
    totals: list[float] = []
    wt_d: list[float] = []
    tc_d: list[float] = []
    et_d: list[float] = []

    for rec in val_recs:
        with np.load(rec["npz_path"], allow_pickle=False) as zf:
            img_f16 = zf["image"]
            seg = zf["seg"]
            avail = zf["avail"].tolist()

        # Sliding window on 4 GB GPUs avoids whole-volume VRAM spikes > 3 GB during val/WiSE-FT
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
        pred_lbl = postprocess_probs(probs, DEFAULT_POSTPROC)
        sc = score_case(pred_lbl, seg)
        totals.append(float(sc["total_points"]))
        wt_d.append(float(sc["dice_WT"]))
        tc_d.append(float(sc["dice_TC"]))
        et_d.append(float(sc["dice_ET"]))

    return {
        "total": float(np.mean(totals)),
        "dice_WT": float(np.mean(wt_d)),
        "dice_TC": float(np.mean(tc_d)),
        "dice_ET": float(np.mean(et_d)),
    }


def _save_adapted_checkpoint(
    out_path: Path,
    state_dict: dict[str, torch.Tensor],
    ckpt_meta: dict[str, Any],
    best_score: float,
    iteration: int,
    extra_meta: dict[str, Any],
) -> None:
    """Save checkpoint compatible with src/infer.py load_model (zero CLI flags required)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = dict(ckpt_meta.get("config") or {})
    cfg.update(extra_meta)
    payload = {
        "model": {k: v.detach().cpu() for k, v in state_dict.items()},
        "arch": str(ckpt_meta.get("arch") or "resunet"),
        "base": int(ckpt_meta.get("base") or 32),
        "in_ch": int(ckpt_meta.get("in_ch") or 10),
        "extra_channels": bool(ckpt_meta.get("extra_channels", True)),
        "avail_channels": bool(ckpt_meta.get("avail_channels", True)),
        "iteration": int(iteration),
        "best_score": float(best_score),
        "config": cfg,
    }
    tmp = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, out_path)


def run_adaptation(args: argparse.Namespace) -> dict[str, Any]:
    t0_all = time.perf_counter()
    _set_seed(int(args.seed))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if (not args.allow_cpu and torch.cuda.is_available()) else "cpu")
    use_amp = bool(dev.type == "cuda")
    if use_amp:
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cudnn.benchmark = True

    patch_size = (
        (int(args.patch_size[0]), int(args.patch_size[0]), int(args.patch_size[0]))
        if len(args.patch_size) == 1
        else tuple(int(v) for v in args.patch_size[:3])
    )
    assert len(patch_size) == 3

    # 1. Preprocess & split 80/20
    t_prep0 = time.perf_counter()
    prep_dir = out_dir / "prep_cache"
    records = prepare_adapt_cases(
        cases_dir=Path(args.cases_dir),
        prep_dir=prep_dir,
        do_repair=not args.no_repair,
        bundle_path=Path(args.bundle_path),
        dev=dev,
    )
    train_recs, val_recs = stratified_adapt_val_split(records, val_frac=args.val_frac, seed=args.seed)
    prep_sec = round(time.perf_counter() - t_prep0, 2)

    replay_ids: list[str] = []
    if float(args.replay_ratio) > 0.0 and int(args.replay_n) > 0:
        replay_ids = select_replay_ids(
            pack_root=Path(args.pack_root),
            replay_n=int(args.replay_n),
            exclude_split_val=Path(args.exclude_split_val),
            seed=int(args.seed),
        )

    split_info = {
        "n_total": len(records),
        "n_adapt_train": len(train_recs),
        "n_adapt_val": len(val_recs),
        "adapt_train_ids": [r["case_id"] for r in train_recs],
        "adapt_val_ids": [r["case_id"] for r in val_recs],
        "replay_ids": replay_ids,
        "prep_sec": prep_sec,
    }
    (out_dir / "adapt_split.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    # 2. Load init model (theta0) + configure strategy
    ckpt_meta = inspect_checkpoint(args.init)
    model = load_model(args.init, device=dev)
    if hasattr(model, "use_checkpoint"):
        model.use_checkpoint = bool(not args.no_checkpoint)
    assert int(getattr(model, "in_ch", 10)) == 10, f"Expected robust 10-channel init model, got in_ch={getattr(model, 'in_ch', None)}"

    theta0_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    param_groups, strat_stats = configure_adaptation_params(
        model, strategy=args.strategy, lr=args.lr, enc_lr_mult=args.enc_lr_mult
    )
    theta0_trainable = {
        name: p.detach().float().clone().to(dev)
        for name, p in model.named_parameters()
        if p.requires_grad
    }

    optimizer = torch.optim.AdamW(param_groups, weight_decay=float(args.weight_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = RegionLoss(region_weights=(1.0, 1.0, 1.5), sample_dice_weight=0.5)

    # Zero-shot baseline score on the 20% adapt_val split
    zero_val = evaluate_val_split(model, val_recs, dev=dev)
    best_ft_score = float(zero_val["total"])
    best_ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_ft_step = 0

    print(
        f"[adapt init] cases={len(records)} (train={len(train_recs)}, val={len(val_recs)}), "
        f"replay={len(replay_ids)} (p={args.replay_ratio}), strategy={args.strategy} "
        f"({strat_stats['trainable_params']}/{strat_stats['total_params']} params, {strat_stats['trainable_pct']}%), "
        f"zero_val_TOTAL={zero_val['total']:.3f}",
        flush=True,
    )

    # 3. Time-budgeted training loop (reserve ~10% or >= 35s for final val + WiSE-FT sweep)
    budget_sec = float(args.minutes) * 60.0
    reserve_sec = max(35.0, min(90.0, 1.2 * len(val_recs) * 4.5 + 15.0))
    train_deadline = t0_all + max(30.0, budget_sec - reserve_sec)
    if args.max_steps > 0:
        est_total_steps = int(args.max_steps)
    else:
        # ~2.6 s/optimizer step on RTX 2050 (grad_accum=4, 96^3, checkpointing + bounded replay cache)
        est_total_steps = max(40, int((budget_sec - prep_sec - reserve_sec) / 2.6))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=est_total_steps, eta_min=1e-6)

    rng = np.random.default_rng(int(args.seed))
    grad_accum = max(1, int(args.grad_accum))
    batch_size = max(1, int(args.batch_size))
    step = 0
    val_every = max(10, int(args.val_every))
    log_rows: list[dict[str, Any]] = []

    # Lightweight bounded array caches (~616 MB max) to keep RAM < 3.5 GB while cutting disk latency
    case_mem_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    replay_mem_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def _get_case_arrays(rec_or_cid: dict[str, Any] | str, is_replay: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if is_replay:
            cid_r = str(rec_or_cid)
            if cid_r in replay_mem_cache:
                return replay_mem_cache[cid_r]
            loaded = load_case(args.pack_root, cid_r, "train", load_seg=True)
            img = loaded["image"]
            bm = loaded["brain"]
            seg = loaded["seg"]
            av = np.array([1.0 if bool(np.any(img[c] != 0.0)) else 0.0 for c in range(4)], dtype=np.float32)
            assert seg is not None
            tup = (img, bm, seg, av)
            if len(replay_mem_cache) >= 6:
                replay_mem_cache.pop(next(iter(replay_mem_cache)))
            replay_mem_cache[cid_r] = tup
            return tup
        rec = rec_or_cid  # type: ignore[assignment]
        cid_a = str(rec["case_id"])
        if cid_a in case_mem_cache:
            return case_mem_cache[cid_a]
        with np.load(rec["npz_path"], allow_pickle=False) as zf:
            tup = (zf["image"], zf["brain"], zf["seg"], zf["avail"])
        if len(case_mem_cache) < 8:
            case_mem_cache[cid_a] = tup
        return tup

    t_train0 = time.perf_counter()
    win_loss: list[float] = []
    win_l2sp: list[float] = []

    while True:
        now = time.perf_counter()
        if now >= train_deadline:
            break
        if args.max_steps > 0 and step >= int(args.max_steps):
            break

        model.train()
        optimizer.zero_grad(set_to_none=True)
        step_seg_loss = 0.0
        step_l2_loss = 0.0
        valid_step = True

        for _ in range(grad_accum):
            imgs_b: list[torch.Tensor] = []
            regs_b: list[torch.Tensor] = []
            avails_b: list[torch.Tensor] = []
            for _b in range(batch_size):
                use_replay = bool(replay_ids and rng.random() < float(args.replay_ratio))
                if use_replay:
                    rcid = replay_ids[int(rng.integers(0, len(replay_ids)))]
                    img, bm, seg, av = _get_case_arrays(rcid, is_replay=True)
                else:
                    rec = train_recs[int(rng.integers(0, len(train_recs)))]
                    img, bm, seg, av = _get_case_arrays(rec, is_replay=False)
                ip, rp, ap = _extract_patch_from_arrays(img, bm, seg, av, patch_size, rng, augment=True)
                imgs_b.append(ip)
                regs_b.append(rp)
                avails_b.append(ap)

            xb = torch.stack(imgs_b, dim=0).to(dev, non_blocking=True)
            yb = torch.stack(regs_b, dim=0).to(dev, non_blocking=True)
            ab = torch.stack(avails_b, dim=0).to(dev, non_blocking=True)
            xb_in = build_input_channels_torch(xb, extra_channels=True, avail_channels=True, avail_mask=ab)

            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                outs = model(xb_in)
                seg_loss, _ = loss_fn(outs, yb)

            l2_pen = _compute_l2sp_penalty(model, theta0_trainable, float(args.l2sp_lambda))
            total_micro = (seg_loss + l2_pen) / float(grad_accum)

            if not torch.isfinite(total_micro):
                valid_step = False
                optimizer.zero_grad(set_to_none=True)
                break

            scaler.scale(total_micro).backward()
            step_seg_loss += float(seg_loss.detach().item()) / float(grad_accum)
            step_l2_loss += float(l2_pen.detach().item()) / float(grad_accum)

        if valid_step:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], float(args.grad_clip)
            )
            old_sc = scaler.get_scale() if use_amp else 1.0
            scaler.step(optimizer)
            scaler.update()
            if (not use_amp) or (scaler.get_scale() >= old_sc):
                if scheduler.last_epoch < scheduler.T_max:
                    scheduler.step()
            step += 1
            win_loss.append(step_seg_loss)
            win_l2sp.append(step_l2_loss)

            if step % 20 == 0 or (args.max_steps > 0 and step == int(args.max_steps)):
                peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if use_amp else 0.0
                lr_cur = float(optimizer.param_groups[0]["lr"])
                print(
                    f"  [step {step:4d}] seg_loss={np.mean(win_loss):.4f} l2sp={np.mean(win_l2sp):.6f} "
                    f"| lr={lr_cur:.2e} | peak_vram={peak_mb:.0f} MB | elapsed={time.perf_counter()-t0_all:.1f}s",
                    flush=True,
                )
                log_rows.append({
                    "step": step,
                    "wall_sec": round(time.perf_counter() - t0_all, 2),
                    "seg_loss": round(float(np.mean(win_loss)), 5),
                    "l2sp_loss": round(float(np.mean(win_l2sp)), 5),
                    "lr": round(lr_cur, 8),
                    "peak_vram_mb": round(peak_mb, 1),
                    "val_total": None,
                })
                win_loss.clear()
                win_l2sp.clear()

            if step % val_every == 0 and time.perf_counter() < train_deadline:
                vr = evaluate_val_split(model, val_recs, dev=dev)
                print(
                    f"  [val @step {step:4d}] TOTAL={vr['total']:.3f} (WT={vr['dice_WT']:.3f} TC={vr['dice_TC']:.3f} ET={vr['dice_ET']:.3f})",
                    flush=True,
                )
                log_rows.append({
                    "step": step,
                    "wall_sec": round(time.perf_counter() - t0_all, 2),
                    "seg_loss": None,
                    "l2sp_loss": None,
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                    "peak_vram_mb": round(float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if use_amp else 0.0, 1),
                    "val_total": round(vr["total"], 4),
                })
                if vr["total"] > best_ft_score:
                    best_ft_score = float(vr["total"])
                    best_ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    best_ft_step = step

    # Final validation at end of budget if not just validated
    if step > 0 and best_ft_step != step:
        vr_end = evaluate_val_split(model, val_recs, dev=dev)
        print(
            f"  [val end @step {step:4d}] TOTAL={vr_end['total']:.3f} (WT={vr_end['dice_WT']:.3f} TC={vr_end['dice_TC']:.3f} ET={vr_end['dice_ET']:.3f})",
            flush=True,
        )
        if vr_end["total"] > best_ft_score or best_ft_step == 0:
            best_ft_score = float(vr_end["total"])
            best_ft_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_ft_step = step

    train_sec = round(time.perf_counter() - t_train0, 2)
    del optimizer, scaler, scheduler, theta0_trainable, case_mem_cache, replay_mem_cache
    if use_amp:
        torch.cuda.empty_cache()
    gc.collect()

    # 4. WiSE-FT interpolation: theta = (1 - a)*theta0 + a*theta_ft
    alphas = [float(a) for a in args.wise_alphas]
    wise_rows: list[dict[str, Any]] = [
        {
            "alpha": 0.0,
            "val_total": round(zero_val["total"], 4),
            "val_dice_WT": round(zero_val["dice_WT"], 4),
            "val_dice_TC": round(zero_val["dice_TC"], 4),
            "val_dice_ET": round(zero_val["dice_ET"], 4),
            "note": "zero_shot_ref",
        }
    ]

    best_alpha = alphas[0]
    best_wise_score = -1e9
    best_wise_state: dict[str, torch.Tensor] | None = None

    for alpha in alphas:
        interp: dict[str, torch.Tensor] = {}
        for k, v0 in theta0_cpu.items():
            v1 = best_ft_state[k]
            if torch.is_floating_point(v0):
                interp[k] = ((1.0 - alpha) * v0.float() + alpha * v1.float()).to(dtype=v0.dtype)
            else:
                interp[k] = v1.clone()
        model.load_state_dict(interp, strict=True)
        vr_a = evaluate_val_split(model, val_recs, dev=dev)
        wise_rows.append({
            "alpha": alpha,
            "val_total": round(vr_a["total"], 4),
            "val_dice_WT": round(vr_a["dice_WT"], 4),
            "val_dice_TC": round(vr_a["dice_TC"], 4),
            "val_dice_ET": round(vr_a["dice_ET"], 4),
            "note": "candidate",
        })
        if vr_a["total"] > best_wise_score:
            best_wise_score = float(vr_a["total"])
            best_alpha = float(alpha)
            best_wise_state = interp

    assert best_wise_state is not None
    pd.DataFrame(wise_rows).to_csv(out_dir / "wise_ft_eval.csv", index=False)
    if log_rows:
        pd.DataFrame(log_rows).to_csv(out_dir / "adapt_log.csv", index=False)

    peak_vram_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2)) if use_amp else 0.0
    total_wall = round(time.perf_counter() - t0_all, 2)

    final_ckpt = out_dir / "best.pt"
    _save_adapted_checkpoint(
        final_ckpt,
        best_wise_state,
        ckpt_meta=ckpt_meta,
        best_score=best_wise_score,
        iteration=best_ft_step,
        extra_meta={
            "adapted": True,
            "adapt_init": str(args.init),
            "adapt_strategy": str(args.strategy),
            "adapt_wise_alpha": float(best_alpha),
            "adapt_l2sp_lambda": float(args.l2sp_lambda),
            "adapt_replay_ratio": float(args.replay_ratio),
            "adapt_n_cases": len(records),
        },
    )

    summary = {
        "init": str(args.init),
        "cases_dir": str(args.cases_dir),
        "out_dir": str(out_dir),
        "ckpt_path": str(final_ckpt),
        "strategy": str(args.strategy),
        "strategy_stats": strat_stats,
        "l2sp_lambda": float(args.l2sp_lambda),
        "replay_ratio": float(args.replay_ratio),
        "replay_n": len(replay_ids),
        "minutes_budget": float(args.minutes),
        "steps_completed": int(step),
        "best_ft_step": int(best_ft_step),
        "zero_shot_val": zero_val,
        "best_wise_alpha": float(best_alpha),
        "best_wise_val_total": round(best_wise_score, 4),
        "wise_ft_table": wise_rows,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "prep_sec": prep_sec,
        "train_sec": train_sec,
        "total_wall_sec": total_wall,
    }
    (out_dir / "adapt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[adapt DONE] strategy={args.strategy} steps={step} wise_a={best_alpha} "
        f"val_TOTAL={zero_val['total']:.2f}->{best_wise_score:.2f} | "
        f"peak_vram={peak_vram_mb:.0f} MB | wall={total_wall:.1f}s | saved={final_ckpt}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast 4 GB-safe domain adaptation for ResUNet3D robust model.")
    parser.add_argument("--cases-dir", type=Path, required=True)
    parser.add_argument("--init", type=Path, default=Path("runs/robust1/best_ema.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/adapt/exp"))
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--strategy", choices=list(STRATEGY_CHOICES), default="norm_decoder")
    parser.add_argument("--l2sp-lambda", type=float, default=1e-3)
    parser.add_argument("--replay-ratio", type=float, default=0.25)
    parser.add_argument("--replay-n", type=int, default=30)
    parser.add_argument("--pack-root", type=Path, default=Path("pack_all"))
    parser.add_argument("--exclude-split-val", type=Path, default=Path("pack/split_v1.json"))
    parser.add_argument("--patch-size", type=int, nargs="+", default=[96])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--enc-lr-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=12.0)
    parser.add_argument("--val-frac", type=float, default=0.20)
    parser.add_argument("--val-every", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--wise-alphas", type=float, nargs="+", default=list(WISE_ALPHAS_DEFAULT))
    parser.add_argument("--no-repair", action="store_true")
    parser.add_argument("--bundle-path", type=Path, default=Path("runs/repair/repair_bundle.pkl"))
    parser.add_argument("--no-checkpoint", action="store_true", help="Disable activation checkpointing (uses more VRAM).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    run_adaptation(args)


if __name__ == "__main__":
    main()
