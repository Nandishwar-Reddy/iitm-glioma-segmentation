#!/usr/bin/env python3
"""Comprehensive verification suite for robust3 / robustgc training upgrades (Spec 7a-f)."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gc
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case, load_split  # noqa: E402
from src.gpu_aug import (  # noqa: E402
    ARTIFACT_KINDS,
    build_input_channels_torch,
    gpu_artifact_augment,
    gpu_augment,
    gpu_decoy_augment,
    gpu_modality_dropout,
    gpu_residue_augment,
)
from src.infer import inspect_checkpoint, load_model, predict_auto  # noqa: E402
from src.losses import RegionLoss  # noqa: E402
from src.metrics import dice_binary  # noqa: E402
from src.model_b import model_factory  # noqa: E402
from src.regions import labels_to_regions  # noqa: E402

SEED = 42


def _hash_pack_sample() -> dict[str, tuple[int, str]]:
    files = [
        "pack/train/R2-0001.npz",
        "pack/train/R2-0002.npz",
        "pack/train/R2-0003.npz",
        "pack/test/R2-0008.npz",
        "pack/test/R2-0017.npz",
    ]
    return {fp: (os.path.getsize(fp), hashlib.sha256(open(fp, "rb").read()).hexdigest()) for fp in files}


def _extract_center_patch(case: dict[str, Any], p: int = 96) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    img = case["image"].astype(np.float32)
    seg = case["seg"]
    wt = np.argwhere(seg > 0)
    if wt.shape[0] > 0:
        c = wt[wt.shape[0] // 2]
    else:
        c = np.array(img.shape[1:]) // 2
    s = [int(np.clip(c[i] - p // 2, 0, max(0, img.shape[1 + i] - p))) for i in range(3)]
    img_p = img[:, s[0] : s[0] + p, s[1] : s[1] + p, s[2] : s[2] + p].copy()
    seg_p = seg[s[0] : s[0] + p, s[1] : s[1] + p, s[2] : s[2] + p].copy()
    reg_p = labels_to_regions(seg_p.astype(np.int64))
    return (
        torch.from_numpy(img_p).unsqueeze(0),
        torch.from_numpy(reg_p.astype(np.float32)).unsqueeze(0),
        seg_p,
    )


def test_a_regression(dev: torch.device) -> None:
    print("\n=== (a) Regression: test_train_local.py & Checkpoint Probs Repro ===", flush=True)
    cp = subprocess.run([sys.executable, "tests/test_train_local.py"], capture_output=True, text=True)
    if cp.returncode != 0:
        print(cp.stdout)
        print(cp.stderr)
        raise RuntimeError(f"tests/test_train_local.py failed with exit {cp.returncode}")
    print("  PASS tests/test_train_local.py (exit 0)", flush=True)

    sp = load_split("pack")
    cid = sorted(sp["val"])[0]  # R2-0028
    case = load_case("pack", cid, "train", load_seg=False)
    img = case["image"]

    checks = [
        ("runs/big/last.pt", "runs/val_eval/big_last_flip8/probs", "flip8"),
        ("runs/gc/best.pt", "runs/val_eval/gc_best_flip8/probs", "flip8"),
        ("runs/robust1/best_ema.pt", "runs/val_eval/robust1_ema_none/probs", "none"),
    ]
    for ckpt_p, probs_dir, tta in checks:
        ref_p = np.load(Path(probs_dir) / f"{cid}.npy", allow_pickle=False).astype(np.float32)
        m = load_model(ckpt_p, device=dev)
        pred_p = predict_auto(m, img, tta=tta, amp=True, device=dev).astype(np.float32)
        del m
        torch.cuda.empty_cache()
        gc.collect()
        max_abs = float(np.max(np.abs(pred_p - ref_p)))
        assert max_abs < 1e-3, f"Repro diff exceeded 1e-3 for {ckpt_p}: {max_abs}"
        print(f"  PASS repro {ckpt_p} ({cid}, tta={tta}): max_abs_diff={max_abs:.6f} (< 1e-3)", flush=True)


def test_b_units_and_viz(dev: torch.device) -> None:
    print("\n=== (b) Unit Tests & Visualizations (./runs/robust3_viz/) ===", flush=True)
    sp = load_split("pack")
    cid = sorted(sp["val"])[1]
    case = load_case("pack", cid, "train", load_seg=True)
    x_cpu, y_cpu, _ = _extract_center_patch(case, p=96)
    x0 = x_cpu.to(dev)
    y0 = y_cpu.to(dev)
    bg0 = x0 == 0.0
    brain0 = (x0 != 0.0).any(dim=1, keepdim=True)

    # 1. Strength scaling & determinism
    g1 = torch.Generator(device=dev).manual_seed(42)
    g2 = torch.Generator(device=dev).manual_seed(42)
    a_s1 = gpu_artifact_augment(x0, g1, p_artifact=1.0, strength=1.0)
    a_s1_dup = gpu_artifact_augment(x0, g2, p_artifact=1.0, strength=1.0)
    assert torch.equal(a_s1, a_s1_dup), "Artifact aug must be deterministic"
    assert a_s1.shape == x0.shape and a_s1.dtype == torch.float32
    assert torch.all(a_s1[bg0] == 0.0), "Zero background must stay exact 0 under artifact aug"

    # Measure perturbation under strength 2.0 vs 1.0 across all artifact kinds
    g_k1 = torch.Generator(device=dev).manual_seed(101)
    g_k2 = torch.Generator(device=dev).manual_seed(101)
    diffs_1, diffs_2 = [], []
    for k in ARTIFACT_KINDS:
        o1 = gpu_artifact_augment(x0, g_k1, p_artifact=1.0, strength=1.0, force_kind=k)
        o2 = gpu_artifact_augment(x0, g_k2, p_artifact=1.0, strength=2.0, force_kind=k)
        assert torch.all(o2[bg0] == 0.0), f"Zero background violated on {k} S=2.0"
        diffs_1.append(float((o1 - x0).abs().mean().item()))
        diffs_2.append(float((o2 - x0).abs().mean().item()))
    assert sum(diffs_2) > sum(diffs_1), f"Expected S=2.0 mean delta > S=1.0 ({sum(diffs_2)} vs {sum(diffs_1)})"
    print(f"  PASS strength scaling: mean_abs_delta S=1.0={np.mean(diffs_1):.4f} < S=2.0={np.mean(diffs_2):.4f}", flush=True)

    # 2. Residue augmentation & keep-true-mask toggle
    gr1 = torch.Generator(device=dev).manual_seed(77)
    gr2 = torch.Generator(device=dev).manual_seed(77)
    xr, bm_true = gpu_residue_augment(x0, gr1, p_residue=1.0)
    xr_dup, _ = gpu_residue_augment(x0, gr2, p_residue=1.0)
    assert torch.equal(xr, xr_dup), "Residue aug must be deterministic"
    assert torch.equal(bm_true, brain0), "Returned true_brain must equal original brain mask"
    assert torch.allclose(xr[brain0.expand_as(xr)], x0[brain0.expand_as(x0)]), "Inside brain must stay unchanged"
    shell_nz = (xr != 0.0).any(dim=1, keepdim=True) & (~brain0)
    assert int(shell_nz.sum().item()) > 1000, "Residue shell should add nonzero voxels outside brain"

    in_derived = build_input_channels_torch(xr, extra_channels=True, avail_channels=True, brain_mask_override=None)
    in_true = build_input_channels_torch(xr, extra_channels=True, avail_channels=True, brain_mask_override=bm_true)
    assert int((in_derived[0, 5] > 0.5).sum().item()) > int((in_true[0, 5] > 0.5).sum().item())
    assert torch.equal(in_true[0, 5] > 0.5, bm_true[0, 0])
    print(
        f"  PASS residue aug: shell_vox={int(shell_nz.sum().item())}, "
        f"ch5_derived={int((in_derived[0,5]>0.5).sum())}, ch5_true={int((in_true[0,5]>0.5).sum())}",
        flush=True,
    )

    # 3. Decoy augmentation (must NOT overlap tumour WT!)
    gd1 = torch.Generator(device=dev).manual_seed(88)
    gd2 = torch.Generator(device=dev).manual_seed(88)
    xd = gpu_decoy_augment(x0, y0, gd1, p_decoy=1.0)
    xd_dup = gpu_decoy_augment(x0, y0, gd2, p_decoy=1.0)
    assert torch.equal(xd, xd_dup), "Decoy aug must be deterministic"
    assert torch.all(xd[bg0] == 0.0), "Decoy must keep zero background exact"
    wt_m = (y0[:, 0:1] > 0.5).expand_as(xd)
    assert torch.all(xd[wt_m] == x0[wt_m]), "Decoy overlapped real tumour WT!"
    decoy_delta = float((xd - x0).abs().sum().item())
    assert decoy_delta > 10.0, f"Decoy barely modified patch ({decoy_delta})"
    print(f"  PASS decoy aug: sum_abs_delta={decoy_delta:.1f}, tumour_overlap_vox=0", flush=True)

    # 4. Force drop T1c
    gf = torch.Generator(device=dev).manual_seed(99)
    xf, avf = gpu_modality_dropout(x0, gf, p_drop=0.5, p_force_drop_t1c=1.0)
    assert torch.all(xf[:, 1] == 0.0) and float(avf[0, 1].item()) == 0.0
    assert float(avf[0].sum().item()) >= 1.0, "Must never drop all 4 modalities"
    print(f"  PASS force_drop_t1c: avail={avf[0].tolist()}", flush=True)

    # 5. Save PNG montage to ./runs/robust3_viz/
    viz_dir = Path("runs/robust3_viz")
    viz_dir.mkdir(parents=True, exist_ok=True)
    x_blur = gpu_artifact_augment(x0, torch.Generator(device=dev).manual_seed(11), p_artifact=1.0, strength=2.0, force_kind="blur")
    x_ghost = gpu_artifact_augment(x0, torch.Generator(device=dev).manual_seed(12), p_artifact=1.0, strength=2.0, force_kind="ghost")
    # Decoy z-slice = slice of maximum decoy insertion delta so the ring decoy is clearly visible
    decoy_z_scores = (xd[0, 1] - x0[0, 1]).abs().sum(dim=(0, 1))
    z_decoy = int(torch.argmax(decoy_z_scores).item()) if float(decoy_z_scores.max().item()) > 0 else 48
    z = 48
    panels = [
        ("Clean T1c (z=48)", x0[0, 1, :, :, z].cpu().numpy()),
        ("Blur S=2.0 (z=48)", x_blur[0, 1, :, :, z].cpu().numpy()),
        ("Ghost S=2.0 (z=48)", x_ghost[0, 1, :, :, z].cpu().numpy()),
        ("Residue T1c (z=48)", xr[0, 1, :, :, z].cpu().numpy()),
        ("Residue ch5 der-true", (in_derived[0, 5, :, :, z] - in_true[0, 5, :, :, z]).cpu().numpy()),
        (f"Decoy T1c (z={z_decoy})", xd[0, 1, :, :, z_decoy].cpu().numpy()),
        (f"Decoy Delta vs WT (z={z_decoy})", (xd[0, 1, :, :, z_decoy] - x0[0, 1, :, :, z_decoy]).cpu().numpy()),
        ("Force Drop T1c (T1c=0)", xf[0, 1, :, :, z].cpu().numpy()),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=120)
    for ax, (title, slc) in zip(axes.ravel(), panels):
        ax.imshow(np.rot90(slc), cmap="gray")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Robust3 GPU Augmentations on Patch {cid} (z={z})", fontsize=13)
    fig.tight_layout()
    out_png = viz_dir / "montage_augs.png"
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  Saved augmentation montage: {out_png}", flush=True)


def test_c_overhead_128(dev: torch.device) -> dict[str, Any]:
    print("\n=== (c) Overhead Benchmark at 128^3 Batch 1 AMP (<= 35% gate) ===", flush=True)
    x_raw = torch.randn((1, 4, 128, 128, 128), device=dev, dtype=torch.float32)
    x_raw[:, :, :14, :, :] = 0.0
    x_raw[:, :, -14:, :, :] = 0.0
    y_reg = torch.zeros((1, 3, 128, 128, 128), device=dev, dtype=torch.float32)
    y_reg[:, 0, 40:75, 40:75, 40:75] = 1.0
    y_reg[:, 1, 48:68, 48:68, 48:68] = 1.0
    y_reg[:, 2, 52:64, 52:64, 52:64] = 1.0

    model = model_factory("resunet", in_ch=10, out_ch=3, base=32, deep_supervision=True, use_checkpoint=True).to(dev)
    loss_fn = RegionLoss(sample_dice_weight=0.5).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    gen = torch.Generator(device=dev).manual_seed(42)

    def _bench(robust_on: bool, warmup: int = 5, n_iters: int = 20) -> tuple[float, float]:
        model.train()
        torch.cuda.reset_peak_memory_stats(dev)
        times: list[float] = []
        for it in range(warmup + n_iters):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            img_t, reg_t = x_raw, y_reg
            if robust_on:
                img_t, reg_t = gpu_augment(img_t, reg_t, generator=gen)
                img_t = gpu_artifact_augment(img_t, generator=gen, p_artifact=0.35, strength=1.8)
                img_t = gpu_decoy_augment(img_t, reg_t, generator=gen, p_decoy=0.10)
                img_t, av = gpu_modality_dropout(img_t, generator=gen, p_drop=0.5)
                img_t, _ = gpu_residue_augment(img_t, generator=gen, p_residue=0.12)
                img_t = build_input_channels_torch(img_t, extra_channels=True, avail_channels=True, avail_mask=av)
            else:
                img_t = build_input_channels_torch(img_t, extra_channels=True, avail_channels=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                outs = model(img_t)
                loss, _ = loss_fn(outs, reg_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            torch.cuda.synchronize(dev)
            dt = time.perf_counter() - t0
            if it >= warmup:
                times.append(dt)
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
        return float(1.0 / np.mean(times)), peak_mb

    its_base, mem_base = _bench(False)
    its_rob, mem_rob = _bench(True)
    overhead_pct = 100.0 * ((1.0 / its_rob) - (1.0 / its_base)) / (1.0 / its_base)
    del model, opt, scaler
    torch.cuda.empty_cache()
    gc.collect()
    print(
        f"  base: {its_base:.3f} it/s ({1000/its_base:.1f} ms/it, {mem_base:.0f} MB) | "
        f"robust-recipe: {its_rob:.3f} it/s ({1000/its_rob:.1f} ms/it, {mem_rob:.0f} MB) | "
        f"overhead={overhead_pct:+.2f}%",
        flush=True,
    )
    assert overhead_pct <= 35.0, f"Overhead {overhead_pct:.2f}% exceeded 35% gate!"
    return {"base_its": round(its_base, 3), "robust_its": round(its_rob, 3), "overhead_pct": round(overhead_pct, 2)}


def _overfit_one_arch(
    arch: str,
    base: int,
    x0: torch.Tensor,
    y0: torch.Tensor,
    dev: torch.device,
    keep_true_mask: bool,
    n_iters: int = 60,
    init_ckpt: str | None = None,
) -> dict[str, Any]:
    torch.manual_seed(42)
    model = model_factory(arch, in_ch=10, out_ch=3, base=base, deep_supervision=True, use_checkpoint=False).to(dev)
    if init_ckpt is not None:
        sd_src = inspect_checkpoint(init_ckpt)["state_dict"]
        sd_dst = model.state_dict()
        load_sd = {}
        for k, dst_t in sd_dst.items():
            src_t = sd_src[k]
            if src_t.shape == dst_t.shape:
                load_sd[k] = src_t
            else:
                nw = torch.zeros_like(dst_t, device="cpu")
                c = min(int(src_t.shape[1]), int(dst_t.shape[1]))
                nw[:, :c] = src_t[:, :c]
                load_sd[k] = nw
        model.load_state_dict(load_sd, strict=True)
    loss_fn = RegionLoss(sample_dice_weight=0.5).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    gen = torch.Generator(device=dev).manual_seed(42)

    losses: list[float] = []
    wt_dices: list[float] = []
    for it in range(1, n_iters + 1):
        model.train()
        p_drop = 0.5 / 3.0 if it <= int(0.15 * n_iters) else 0.5
        img_t, reg_t = gpu_augment(x0, y0, generator=gen)
        img_t = gpu_artifact_augment(img_t, generator=gen, p_artifact=0.35, strength=1.8)
        img_t = gpu_decoy_augment(img_t, reg_t, generator=gen, p_decoy=0.10)
        img_t, av = gpu_modality_dropout(img_t, generator=gen, p_drop=p_drop)
        img_t, bm_t = gpu_residue_augment(img_t, generator=gen, p_residue=0.12)
        img_t = build_input_channels_torch(
            img_t,
            extra_channels=True,
            avail_channels=True,
            avail_mask=av,
            brain_mask_override=(bm_t if keep_true_mask else None),
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            outs = model(img_t)
            loss, dd = loss_fn(outs, reg_t)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(float(loss.item()))
        wt_dices.append(float(dd["dice_WT"]))

    # Also test eval on clean + skull-residue corrupted version of x0 (derived ch5 as in real test-time!)
    model.eval()
    with torch.no_grad():
        x_cl_in = build_input_channels_torch(x0, extra_channels=True, avail_channels=True)
        x_res_only, _ = gpu_residue_augment(x0, torch.Generator(device=dev).manual_seed(999), p_residue=1.0)
        x_res_in = build_input_channels_torch(x_res_only, extra_channels=True, avail_channels=True, brain_mask_override=None)
        with torch.autocast("cuda", dtype=torch.float16):
            wt_clean = dice_binary((torch.sigmoid(model(x_cl_in)[0, 0]) > 0.5).cpu().numpy(), (y0[0, 0] > 0.5).cpu().numpy())
            wt_res_eval = dice_binary((torch.sigmoid(model(x_res_in)[0, 0]) > 0.5).cpu().numpy(), (y0[0, 0] > 0.5).cpu().numpy())

    del model, opt, scaler
    torch.cuda.empty_cache()
    gc.collect()
    return {
        "loss_1": round(losses[0], 4),
        "loss_60": round(losses[-1], 4),
        "wt_train_end": round(wt_dices[-1], 4),
        "wt_clean_eval": round(wt_clean, 4),
        "wt_residue_eval": round(wt_res_eval, 4),
    }


def test_d_overfit_64(dev: torch.device) -> dict[str, Any]:
    print("\n=== (d) Overfit 60 Iters (--robust-recipe, 64^3) + Residue Mask Ablation ===", flush=True)
    sp = load_split("pack")
    cid = sorted(sp["train"])[0]
    case = load_case("pack", cid, "train", load_seg=True)
    x_cpu, y_cpu, _ = _extract_center_patch(case, p=64)
    x0 = x_cpu.to(dev)
    y0 = y_cpu.to(dev)

    r_resunet_der = _overfit_one_arch("resunet", 16, x0, y0, dev, keep_true_mask=False, n_iters=60)
    r_resunet_true = _overfit_one_arch("resunet", 16, x0, y0, dev, keep_true_mask=True, n_iters=60)
    r_gc_60 = _overfit_one_arch("resunet_gc", 24, x0, y0, dev, keep_true_mask=False, n_iters=60)
    r_gc_120 = _overfit_one_arch("resunet_gc", 24, x0, y0, dev, keep_true_mask=False, n_iters=120)
    r_gc_warm60 = _overfit_one_arch("resunet_gc", 24, x0, y0, dev, keep_true_mask=False, n_iters=60, init_ckpt="runs/gc/best.pt")

    print("  resunet (derive ch5, 60it)     :", r_resunet_der, flush=True)
    print("  resunet (keep true ch5, 60it)  :", r_resunet_true, flush=True)
    print("  resunet_gc (scratch, 60it)     :", r_gc_60, flush=True)
    print("  resunet_gc (scratch, 120it)    :", r_gc_120, flush=True)
    print("  resunet_gc (warm gc, 60it)     :", r_gc_warm60, flush=True)

    assert r_resunet_der["loss_60"] < r_resunet_der["loss_1"]
    assert r_resunet_der["wt_clean_eval"] > 0.8, f"resunet clean WT {r_resunet_der['wt_clean_eval']} <= 0.8"
    assert r_gc_60["loss_60"] < r_gc_60["loss_1"]
    assert r_gc_120["loss_60"] < r_gc_120["loss_1"]
    assert r_gc_120["wt_clean_eval"] > 0.8 or r_gc_warm60["wt_clean_eval"] > 0.8, (
        f"resunet_gc failed WT > 0.8 even at 120it/warm: 120={r_gc_120}, warm={r_gc_warm60}"
    )
    return {
        "resunet_derive": r_resunet_der,
        "resunet_keep_true": r_resunet_true,
        "resunet_gc_60": r_gc_60,
        "resunet_gc_120": r_gc_120,
        "resunet_gc_warm60": r_gc_warm60,
    }


def test_e_smoke_train_resume_and_init() -> None:
    print("\n=== (e) Smoke Train (60->80 + Resume) + Init Warm-Start/Fallback + eval_val (no flags) ===", flush=True)
    tmp_root = Path("runs/robust3_viz/smoke")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    # 1. ResUNet3D base=32 warm-started from runs/robust1/best_ema.pt (60->80 iters)
    r_dir = tmp_root / "smoke_resunet32"
    base_cmd_r = [
        sys.executable,
        "src/train.py",
        "--pack-root", "pack",
        "--out-dir", str(r_dir),
        "--arch", "resunet",
        "--base", "32",
        "--robust-recipe",
        "--init-from", "runs/robust1/best_ema.pt",
        "--patch-size", "64",
        "--batch-size", "1",
        "--num-workers", "0",
        "--use-checkpointing",
        "--val-cases", "2",
        "--val-every", "60",
        "--ckpt-every", "30",
        "--lr", "4e-4",
        "--warmup-iters", "10",
    ]
    subprocess.run(base_cmd_r + ["--total-iters", "60"], check=True)
    subprocess.run(base_cmd_r + ["--total-iters", "80", "--resume"], check=True)
    subprocess.run(
        [sys.executable, "src/eval_val.py", "--pack-root", "pack", "--ckpt", str(r_dir / "best.pt"), "--tta", "none", "--limit", "2", "--out-dir", str(tmp_root / "eval_resunet32")],
        check=True,
    )

    # 2. ResUNetGC base=24 warm-started from runs/gc/best.pt (in_ch 6 -> 10) (60->80 iters)
    g_dir = tmp_root / "smoke_gc24"
    base_cmd_g = [
        sys.executable,
        "src/train.py",
        "--pack-root", "pack",
        "--out-dir", str(g_dir),
        "--arch", "resunet_gc",
        "--base", "24",
        "--robust-recipe",
        "--init-from", "runs/gc/best.pt",
        "--patch-size", "64",
        "--batch-size", "1",
        "--num-workers", "0",
        "--use-checkpointing",
        "--val-cases", "2",
        "--val-every", "60",
        "--ckpt-every", "30",
        "--lr", "1e-3",
        "--warmup-iters", "10",
    ]
    subprocess.run(base_cmd_g + ["--total-iters", "60"], check=True)
    subprocess.run(base_cmd_g + ["--total-iters", "80", "--resume"], check=True)
    subprocess.run(
        [sys.executable, "src/eval_val.py", "--pack-root", "pack", "--ckpt", str(g_dir / "best.pt"), "--tta", "none", "--limit", "2", "--out-dir", str(tmp_root / "eval_gc24")],
        check=True,
    )

    # 3. Verify resunet_gc graceful fallback on incompatible checkpoint (runs/big/last.pt has arch=resunet, base=32)
    fb_dir = tmp_root / "smoke_gc_fallback"
    cp_fb = subprocess.run(
        [
            sys.executable,
            "src/train.py",
            "--pack-root", "pack",
            "--out-dir", str(fb_dir),
            "--arch", "resunet_gc",
            "--base", "24",
            "--robust-recipe",
            "--init-from", "runs/big/last.pt",
            "--patch-size", "64",
            "--batch-size", "1",
            "--num-workers", "0",
            "--use-checkpointing",
            "--val-cases", "1",
            "--val-every", "2",
            "--ckpt-every", "2",
            "--total-iters", "2",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "falling back to random initialization from scratch" in cp_fb.stdout
    print("  PASS smoke train/resume + gc warm-start (6->10) + gc fallback + eval_val (no flags)", flush=True)


def test_f_six_val_aug_sanity(dev: torch.device) -> None:
    print("\n=== (f) Augmented Input Numerical Sanity on 6 Val Cases ===", flush=True)
    sp = load_split("pack")
    val_6 = sorted(sp["val"])[:6]
    gen = torch.Generator(device=dev).manual_seed(42)

    for cid in val_6:
        case = load_case("pack", cid, "train", load_seg=True)
        x_cpu, y_cpu, _ = _extract_center_patch(case, p=96)
        x0 = x_cpu.to(dev)
        y0 = y_cpu.to(dev)
        img_t, reg_t = gpu_augment(x0, y0, generator=gen)
        img_t = gpu_artifact_augment(img_t, generator=gen, p_artifact=0.35, strength=1.8)
        img_t = gpu_decoy_augment(img_t, reg_t, generator=gen, p_decoy=0.10)
        img_t, av = gpu_modality_dropout(img_t, generator=gen, p_drop=0.5)
        img_t, _ = gpu_residue_augment(img_t, generator=gen, p_residue=0.12)
        in_10 = build_input_channels_torch(img_t, extra_channels=True, avail_channels=True, avail_mask=av)

        assert torch.all(torch.isfinite(in_10)), f"{cid}: non-finite values!"
        assert in_10.shape == (1, 10, 96, 96, 96)
        bm = in_10[0, 5] > 0.5
        nz_fg = in_10[0, :4, bm]
        print(
            f"  {cid}: mean_fg={float(nz_fg.mean()):+.3f} std_fg={float(nz_fg.std()):.3f} "
            f"avail={av[0].tolist()} wt_vox={int((reg_t[0,0]>0.5).sum())}",
            flush=True,
        )


def main() -> None:
    t0 = time.perf_counter()
    before = _hash_pack_sample()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA GPU required"

    test_a_regression(dev)
    test_b_units_and_viz(dev)
    c_res = test_c_overhead_128(dev)
    d_res = test_d_overfit_64(dev)
    test_e_smoke_train_resume_and_init()
    test_f_six_val_aug_sanity(dev)

    after = _hash_pack_sample()
    assert before == after, "PACK FILES MODIFIED!"

    rep = {"overhead_128": c_res, "overfit_64": d_res, "wall_sec": round(time.perf_counter() - t0, 2)}
    Path("runs/robust3_viz/test_robust3_summary.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\nALL TESTS IN test_robust3.py PASSED in {rep['wall_sec']:.1f}s. Pack hashes unchanged.", flush=True)


if __name__ == "__main__":
    main()
