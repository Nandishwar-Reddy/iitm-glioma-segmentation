"""Verification suite for Track 2 upgrades: ConvNeXtUNet3D, comp sampling, sample Dice, EMA, 5-fold splits."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import gc
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case, load_split  # noqa: E402
from src.dataset import PatchStream, _extract_wt_component_coords  # noqa: E402
from src.gpu_aug import add_extra_channels_torch  # noqa: E402
from src.infer import load_model  # noqa: E402
from src.losses import RegionLoss  # noqa: E402
from src.make_folds import make_five_folds  # noqa: E402
from src.model import crop_back, pad_to_multiple  # noqa: E402
from src.model_b import ARCH_CHOICES, model_factory  # noqa: E402
from src.model_c import ConvNeXtUNet3D  # noqa: E402
from src.regions import labels_to_regions  # noqa: E402


def _extract_tumour_patch(image: np.ndarray, seg: np.ndarray, size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    coords = np.argwhere(seg == 3) if np.any(seg == 3) else np.argwhere(seg > 0)
    center = np.round(coords.mean(axis=0)).astype(int) if len(coords) else np.array(seg.shape) // 2
    half = size // 2
    starts = [max(0, min(int(center[ax]) - half, seg.shape[ax] - size)) for ax in range(3)]
    s0, s1, s2 = starts
    return (
        image[:, s0 : s0 + size, s1 : s1 + size, s2 : s2 + size].astype(np.float32),
        seg[s0 : s0 + size, s1 : s1 + size, s2 : s2 + size].astype(np.uint8),
    )


def test_1_convnext_model(device: torch.device) -> dict[str, int]:
    print("\n=== [1] ConvNeXtUNet3D Params, Shapes, Init & Grads ===", flush=True)
    assert "convnext_unet" in ARCH_CHOICES
    counts: dict[str, int] = {}
    for base in (24, 32, 48):
        for in_ch in (4, 6):
            m = model_factory(arch="convnext_unet", in_ch=in_ch, out_ch=3, base=base, deep_supervision=True)
            assert isinstance(m, ConvNeXtUNet3D)
            n = sum(p.numel() for p in m.parameters())
            counts[f"convnext_base{base}_ch{in_ch}"] = n
            print(f"  ConvNeXtUNet3D(base={base}, in_ch={in_ch}, channels={m.channels}): {n:,} params ({n/1e6:.3f} M)", flush=True)

    m = ConvNeXtUNet3D(in_ch=6, out_ch=3, base=32, deep_supervision=True, use_checkpoint=False).to(device)
    x = torch.randn((1, 6, 64, 64, 64), device=device)
    m.train()
    outs_tr = m(x)
    assert isinstance(outs_tr, list) and len(outs_tr) == 3
    assert [tuple(o.shape) for o in outs_tr] == [(1, 3, 64, 64, 64), (1, 3, 32, 32, 32), (1, 3, 16, 16, 16)]
    m.eval()
    with torch.no_grad():
        out_ev = m(x)
    assert isinstance(out_ev, torch.Tensor) and tuple(out_ev.shape) == (1, 3, 64, 64, 64)

    x_odd = torch.randn((1, 6, 53, 61, 49), device=device)
    x_pad, sp = pad_to_multiple(x_odd, 16)
    with torch.no_grad():
        assert tuple(crop_back(m(x_pad), sp).shape) == (1, 3, 53, 61, 49)

    pack_root = _PROJECT_ROOT / "pack"
    cid = sorted(load_split(pack_root)["train"])[0]
    case = load_case(pack_root, cid, "train", load_seg=True)
    p_img, p_seg = _extract_tumour_patch(case["image"], case["seg"], size=64)
    xr = add_extra_channels_torch(torch.from_numpy(p_img).unsqueeze(0).to(device))
    yr = torch.from_numpy(labels_to_regions(p_seg)).unsqueeze(0).to(device)

    m.train()
    m.zero_grad(set_to_none=True)
    outs_r = m(xr)
    init_std = float(outs_r[0].std().item())
    assert init_std < 1.0, f"Expected init_std < 1.0, got {init_std}"
    loss_fn = RegionLoss(sample_dice_weight=0.5).to(device)
    loss, dd = loss_fn(outs_r, yr)
    assert torch.isfinite(loss)
    loss.backward()
    none_g = [n for n, p in m.named_parameters() if p.grad is None]
    nan_g = [n for n, p in m.named_parameters() if not torch.all(torch.isfinite(p.grad))]
    zero_g = [n for n, p in m.named_parameters() if float(p.grad.abs().sum().item()) == 0.0]
    assert not none_g and not nan_g, f"none={none_g}, nan={nan_g}"
    print(
        f"  init_logit_std={init_std:.4f}, loss={float(loss.item()):.4f}, "
        f"all {len(list(m.parameters()))} grads finite (zero_grads={len(zero_g)}) PASS",
        flush=True,
    )
    del m, x, x_odd, x_pad, outs_tr, out_ev, xr, yr, outs_r, loss
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return counts


def test_2_overfit_and_speed(device: torch.device) -> dict[str, Any]:
    print("\n=== [2] ConvNeXtUNet3D (base=32, in_ch=6) 120-iter Overfit + Speed Benchmark ===", flush=True)
    torch.manual_seed(42)
    pack_root = _PROJECT_ROOT / "pack"
    cid = sorted(load_split(pack_root)["train"])[0]
    case = load_case(pack_root, cid, "train", load_seg=True)
    p_img, p_seg = _extract_tumour_patch(case["image"], case["seg"], size=64)
    x = add_extra_channels_torch(torch.from_numpy(p_img).unsqueeze(0).to(device))
    y = torch.from_numpy(labels_to_regions(p_seg)).unsqueeze(0).to(device)

    m = ConvNeXtUNet3D(in_ch=6, out_ch=3, base=32, deep_supervision=True).to(device)
    lf = RegionLoss(sample_dice_weight=0.5).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-5)
    sc = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    m.train()
    losses = {}
    last_dice = {}
    for it in range(1, 121):
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
            loss, dd = lf(m(x), y)
        sc.scale(loss).backward()
        sc.step(opt)
        sc.update()
        if it in (1, 40, 60, 80, 100, 120):
            losses[it] = round(float(loss.item()), 5)
            print(f"  iter {it:3d}: loss={losses[it]:.5f} | dice={dd}", flush=True)
        last_dice = {k: round(float(v), 4) for k, v in dd.items()}
    assert losses[120] < losses[1] and last_dice["dice_WT"] > 0.8, f"iter 120 dice={last_dice}"
    print("  120-iter overfit PASS", flush=True)
    del m, opt, sc, x, y
    torch.cuda.empty_cache()
    gc.collect()

    # Speed/memory benchmark: 96^3 (ckpt=False) & 128^3 (ckpt=True)
    rows = []
    bench_cfgs = [
        ("resunet", 32, 96, False),
        ("convnext_unet", 24, 96, False),
        ("convnext_unet", 32, 96, False),
        ("convnext_unet", 24, 128, True),
        ("convnext_unet", 32, 128, True),
    ]
    for arch, base, pdim, ckpt in bench_cfgs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        bm = b_opt = b_sc = bx = by = bl = None
        try:
            bm = model_factory(arch=arch, in_ch=6, out_ch=3, base=base, deep_supervision=True, use_checkpoint=ckpt).to(device)
            b_lf = RegionLoss().to(device)
            b_opt = torch.optim.AdamW(bm.parameters(), lr=1e-3)
            b_sc = torch.amp.GradScaler("cuda", enabled=True)
            bx = torch.randn((1, 6, pdim, pdim, pdim), device=device)
            by = (torch.rand((1, 3, pdim, pdim, pdim), device=device) > 0.7).float()
            bm.train()
            t0 = 0.0
            for it in range(15):
                if it == 5:
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                b_opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", torch.float16):
                    bl, _ = b_lf(bm(bx), by)
                b_sc.scale(bl).backward()
                b_sc.step(b_opt)
                b_sc.update()
            torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0
            r = {
                "arch": arch,
                "base": base,
                "patch": pdim,
                "ckpt": ckpt,
                "it_per_sec": round(10.0 / dt, 4),
                "ms_per_iter": round(1000.0 * dt / 10.0, 2),
                "peak_gpu_mb": round(float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2),
            }
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            r = {"arch": arch, "base": base, "patch": pdim, "ckpt": ckpt, "oom": True, "err": str(exc)[:120]}
        finally:
            del bm, b_opt, b_sc, bx, by, bl
            torch.cuda.empty_cache()
            gc.collect()
        rows.append(r)
        print(f"  {r}", flush=True)
    return {"losses": losses, "dice_iter60": last_dice, "speed_128": rows}


def test_3_comp_sampling_and_folds() -> None:
    print("\n=== [3] Component-Uniform Sampling & 5-Fold Splits ===", flush=True)
    # Synthetic multi-component label: one giant component [10:60,10:60,10:60] (125k vox) and one tiny [100:104,100:104,100:104] (64 vox)
    seg = np.zeros((128, 128, 128), dtype=np.uint8)
    seg[10:60, 10:60, 10:60] = 2
    seg[100:104, 100:104, 100:104] = 3
    comps = _extract_wt_component_coords(seg)
    assert len(comps) == 2 and sorted(len(c) for c in comps) == [64, 125000]

    stream = PatchStream("pack", ["R2-0001"], patch_size=(32, 32, 32), comp_fg_prob=0.8)
    rng = np.random.default_rng(42)
    img = np.zeros((4, 128, 128, 128), dtype=np.float32)
    bm = np.ones((128, 128, 128), dtype=bool)
    et_c = np.argwhere(seg == 3)
    wt_c = np.argwhere(seg > 0)
    tiny_hits = 0
    for _ in range(40):
        _, _, sp = stream._extract_patch(img, bm, seg, et_c, wt_c, rng, wt_components=comps)
        if np.any(sp == 3):
            tiny_hits += 1
    assert tiny_hits >= 10, f"Expected component sampling to hit tiny lesion frequently, got {tiny_hits}/40"
    print(f"  Component-uniform sampling hit 64-voxel satellite in {tiny_hits}/40 draws PASS", flush=True)

    folds = make_five_folds(_PROJECT_ROOT / "recon" / "case_table.csv", _PROJECT_ROOT / "splits", n_folds=5, seed=42)
    assert len(folds) == 5 and sum(len(f["val"]) for f in folds) == 457
    print("  5-fold stratified split generation (457 cases) PASS", flush=True)


def test_4_smoke_train_and_regression() -> None:
    print("\n=== [4] Smoke Train (convnext_unet base=24 + EMA + comp_sample + sample_dice + fold0) & Regression ===", flush=True)
    out_dir = _PROJECT_ROOT / "runs" / "smoke_convnext"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    cmd = [
        sys.executable, "-B", "-u", "src/train.py",
        "--arch", "convnext_unet",
        "--base", "24",
        "--gpu-aug",
        "--extra-channels",
        "--comp-sample-prob", "0.3",
        "--sample-dice-weight", "0.5",
        "--ema-decay", "0.999",
        "--split-file", "splits/split_fold0.json",
        "--pack-root", "pack",
        "--out-dir", str(out_dir),
        "--patch-size", "64", "64", "64",
        "--batch-size", "2",
        "--num-workers", "2",
        "--val-every", "30",
        "--val-cases", "2",
        "--ckpt-every", "30",
        "--warmup-iters", "10",
    ]
    subprocess.run(cmd + ["--total-iters", "60"], cwd=_PROJECT_ROOT, check=True)
    subprocess.run(cmd + ["--total-iters", "80", "--resume"], cwd=_PROJECT_ROOT, check=True)
    assert (out_dir / "best.pt").is_file() and (out_dir / "best_ema.pt").is_file() and (out_dir / "val_ema_log.csv").is_file()

    subprocess.run(
        [
            sys.executable, "-B", "-u", "src/eval_val.py",
            "--pack-root", "pack",
            "--ckpt", str(out_dir / "best_ema.pt"),
            "--split-file", "splits/split_fold0.json",
            "--out-dir", str(out_dir / "eval_ema"),
            "--limit", "2",
            "--n-workers", "1",
        ],
        cwd=_PROJECT_ROOT,
        check=True,
    )
    m_old_big = load_model(_PROJECT_ROOT / "runs" / "big" / "last.pt", "cpu")
    m_old_gc = load_model(_PROJECT_ROOT / "runs" / "gc" / "best.pt", "cpu")
    del m_old_big, m_old_gc

    print("--- Running tests/test_train_local.py regression ---", flush=True)
    subprocess.run([sys.executable, "-B", "-u", "tests/test_train_local.py"], cwd=_PROJECT_ROOT, check=True)


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_1_convnext_model(dev)
    test_2_overfit_and_speed(dev)
    test_3_comp_sampling_and_folds()
    test_4_smoke_train_and_regression()
    print("\nALL TRACK 2 UPGRADES AND REGRESSION CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
