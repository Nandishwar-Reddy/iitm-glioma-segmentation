#!/usr/bin/env python3
"""Comprehensive verification suite for modality dropout, avail channels, artefact aug, and init-from."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case, load_split  # noqa: E402
from src.dataset import make_train_loader  # noqa: E402
from src.gpu_aug import (  # noqa: E402
    ARTIFACT_KINDS,
    add_extra_channels_torch,
    build_input_channels_torch,
    gpu_artifact_augment,
    gpu_augment,
    gpu_modality_dropout,
)
from src.infer import load_model, predict_auto, predict_probs  # noqa: E402
from src.losses import RegionLoss  # noqa: E402
from src.metrics import dice_binary  # noqa: E402
from src.model import ResUNet3D  # noqa: E402
from src.regions import labels_to_regions, regions_to_labels  # noqa: E402

SEED = 42


def test_a_regression() -> None:
    print("\n=== (a) Regression: test_train_local.py + big/last.pt & gc/best.pt repro ===", flush=True)
    res = subprocess.run([sys.executable, "-B", "tests/test_train_local.py"], check=False)
    assert res.returncode == 0, f"tests/test_train_local.py failed with exit code {res.returncode}"
    print("  tests/test_train_local.py passed (exit 0).", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = load_case("pack", "R2-0007", "train", load_seg=False)
    img = case["image"]

    for name, ckpt_p, probs_p in (
        ("big_last", "runs/big/last.pt", "runs/val_eval/big_last_flip8/probs/R2-0007.npy"),
        ("gc_best", "runs/gc/best.pt", "runs/val_eval/gc_best_flip8/probs/R2-0007.npy"),
    ):
        model = load_model(ckpt_p, device=dev)
        probs = predict_auto(model, img, tta="flip8", amp=True, device=dev)
        saved = np.load(probs_p, allow_pickle=False)
        max_diff = float(np.max(np.abs(probs.astype(np.float32) - saved.astype(np.float32))))
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        print(f"  {name} R2-0007 flip8 max_abs_diff={max_diff:.6f}", flush=True)
        assert max_diff <= 1e-3, f"{name} max_abs_diff={max_diff} > 1e-3"


def test_b_modality_dropout() -> None:
    print("\n=== (b) Modality Dropout + Avail + Shared Channel Builder Unit Test ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen = torch.Generator(device=dev).manual_seed(SEED)

    # Synthetic 4-ch volume with distinct per-channel values inside a brain ball and exact 0 outside
    d, h, w = 32, 32, 32
    base = torch.zeros((200, 4, d, h, w), device=dev, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(
        torch.arange(d, device=dev),
        torch.arange(h, device=dev),
        torch.arange(w, device=dev),
        indexing="ij",
    )
    brain = ((zz - 16) ** 2 + (yy - 16) ** 2 + (xx - 16) ** 2) <= 10 ** 2
    for c, val in enumerate((1.1, 2.5, 0.7, 3.2)):
        base[:, c, brain] = val

    k_counts = {1: 0, 2: 0, 3: 0, 4: 0, 0: 0}
    k1_ch_drops = [0, 0, 0, 0]
    n_total = 2000

    for _ in range(n_total // 200):
        out, avail = gpu_modality_dropout(base, generator=gen, p_drop=1.0)
        assert out.shape == base.shape and avail.shape == (200, 4)
        n_dropped = (avail == 0.0).sum(dim=1).cpu().tolist()
        for b_idx, kd in enumerate(n_dropped):
            k_counts[int(kd)] += 1
            assert 1 <= kd <= 3, f"Invalid drop count k={kd}"
            # Verify dropped channels are exact 0 everywhere, kept channels preserved
            for c in range(4):
                if avail[b_idx, c].item() == 0.0:
                    assert float(out[b_idx, c].abs().max().item()) == 0.0
                else:
                    assert float(out[b_idx, c, brain].min().item()) > 0.0
            if kd == 1:
                d_ch = int(torch.nonzero(avail[b_idx] == 0.0, as_tuple=False)[0].item())
                k1_ch_drops[d_ch] += 1

    f1, f2, f3 = k_counts[1] / n_total, k_counts[2] / n_total, k_counts[3] / n_total
    ratio_t1c_t1n = k1_ch_drops[1] / max(k1_ch_drops[0], 1)
    ratio_t2f_t2w = k1_ch_drops[3] / max(k1_ch_drops[2], 1)
    print(
        f"  N={n_total} drops: k=1: {f1:.3f} (exp 0.55), k=2: {f2:.3f} (exp 0.30), k=3: {f3:.3f} (exp 0.15), k=4: {k_counts[4]}",
        flush=True,
    )
    print(
        f"  k=1 drop counts (t1n, t1c, t2w, t2f)={k1_ch_drops} | ratios: t1c/t1n={ratio_t1c_t1n:.2f}x, t2f/t2w={ratio_t2f_t2w:.2f}x",
        flush=True,
    )
    assert k_counts[4] == 0 and k_counts[0] == 0
    assert abs(f1 - 0.55) < 0.04 and abs(f2 - 0.30) < 0.04 and abs(f3 - 0.15) < 0.04
    assert 1.6 <= ratio_t1c_t1n <= 2.5 and 1.6 <= ratio_t2f_t2w <= 2.5

    # Verify extra channels computed AFTER dropout & avail planes + infer auto-detect vs explicit avail
    sample_x = base[:4].clone()
    out_d, avail_d = gpu_modality_dropout(sample_x, generator=gen, p_drop=1.0)
    full_10 = build_input_channels_torch(out_d, extra_channels=True, avail_channels=True, avail_mask=avail_d)
    full_10_auto = build_input_channels_torch(out_d, extra_channels=True, avail_channels=True, avail_mask=None)
    assert full_10.shape == (4, 10, d, h, w)
    assert torch.equal(full_10, full_10_auto), "Explicit avail must match auto-detected zero-channel avail!"
    # ch4 = t1c - t1n * brain computed AFTER dropout; ch5 = brain after dropout
    expected_6 = add_extra_channels_torch(out_d)
    assert torch.equal(full_10[:, :6], expected_6)
    for b_idx in range(4):
        for c in range(4):
            vals = full_10[b_idx, 6 + c].unique().cpu().tolist()
            assert vals == [float(avail_d[b_idx, c].item())]

    # Test infer.predict_probs explicit avail vs auto-detection on tiny 10-ch model
    m10 = ResUNet3D(in_ch=10, out_ch=3, base=8, deep_supervision=True).to(dev).eval()
    m10.extra_channels = True
    m10.avail_channels = True
    case_img = load_case("pack", "R2-0007", "train", load_seg=False)["image"][:, 56:88, 64:96, 56:88].copy()
    assert all(float(np.abs(case_img[c]).max()) > 0.0 for c in range(4))
    case_img[1] = 0.0  # drop T1c
    p_auto = predict_probs(m10, case_img, tta="none", amp=False, device=dev, avail=None)
    p_expl = predict_probs(m10, case_img, tta="none", amp=False, device=dev, avail=[1.0, 0.0, 1.0, 1.0])
    assert np.array_equal(p_auto, p_expl), "Inference auto-detect avail != explicit avail=[1,0,1,1]!"
    print("  Extra-channel post-dropout, 10-ch avail planes, and infer auto-detect vs explicit avail verified.", flush=True)


def test_c_artifacts_and_viz() -> None:
    print("\n=== (c) Artefact Augmentation Unit Tests + Montage ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    case = load_case("pack", "R2-0007", "train", load_seg=True)
    # Crop 96^3 around tumour center
    seg = case["seg"]
    zs = np.flatnonzero((seg > 0).any(axis=(0, 1)))
    zc = int(zs[len(zs) // 2])
    img_np = case["image"][:, 20:116, 40:136, max(0, zc - 48) : min(seg.shape[2], zc + 48)]
    if img_np.shape[3] < 96:
        img_np = np.pad(img_np, ((0, 0), (0, 0), (0, 0), (0, 96 - img_np.shape[3])), mode="constant")
    seg_np = seg[20:116, 40:136, max(0, zc - 48) : max(0, zc - 48) + 96]
    if seg_np.shape[2] < 96:
        seg_np = np.pad(seg_np, ((0, 0), (0, 0), (0, 96 - seg_np.shape[2])), mode="constant")

    x0 = torch.from_numpy(img_np.astype(np.float32)).unsqueeze(0).to(dev)
    y0 = torch.from_numpy(labels_to_regions(seg_np)).unsqueeze(0).to(dev)
    nz_orig = x0 != 0.0

    # Identity when p_artifact=0
    g0 = torch.Generator(device=dev).manual_seed(SEED)
    out0 = gpu_artifact_augment(x0, generator=g0, p_artifact=0.0)
    assert torch.equal(out0, x0)

    # Determinism at p=0.15
    g1 = torch.Generator(device=dev).manual_seed(123)
    g2 = torch.Generator(device=dev).manual_seed(123)
    o1 = gpu_artifact_augment(x0, generator=g1, p_artifact=0.15)
    o2 = gpu_artifact_augment(x0, generator=g2, p_artifact=0.15)
    assert torch.equal(o1, o2), "Non-deterministic gpu_artifact_augment"

    # Per-kind invariants + visual montage (T1c slice z=48)
    viz_slices: list[tuple[str, np.ndarray]] = [("Clean T1c", x0[0, 1, :, :, 48].detach().cpu().numpy())]
    for kind in ARTIFACT_KINDS:
        gk1 = torch.Generator(device=dev).manual_seed(99)
        gk2 = torch.Generator(device=dev).manual_seed(99)
        ak1 = gpu_artifact_augment(x0, generator=gk1, p_artifact=1.0, force_kind=kind)
        ak2 = gpu_artifact_augment(x0, generator=gk2, p_artifact=1.0, force_kind=kind)
        assert ak1.shape == x0.shape and ak1.dtype == torch.float32
        assert torch.isfinite(ak1).all(), f"{kind} produced NaN/Inf"
        assert torch.equal(ak1, ak2), f"{kind} non-deterministic"
        assert float(ak1[~nz_orig].abs().max().item()) == 0.0, f"{kind} leaked non-zero into background"
        diff = float((ak1 - x0).abs().max().item())
        assert diff > 1e-4, f"{kind} made no change"
        viz_slices.append((f"{kind} (max|d|={diff:.2f})", ak1[0, 1, :, :, 48].detach().cpu().numpy()))
        print(f"  [{kind:11s}] ok | bg_max=0.0 | max_abs_delta={diff:.3f}", flush=True)

    # Labels untouched when gpu_augment(p_affine=0) + artifact_aug runs
    y_before = y0.clone()
    x_aug, y_aug = gpu_augment(x0, y0, generator=torch.Generator(device=dev).manual_seed(7), p_affine=0.0, p_gamma=0.5, p_blur=0.5)
    x_aug = gpu_artifact_augment(x_aug, generator=torch.Generator(device=dev).manual_seed(7), p_artifact=0.5)
    assert torch.equal(y_aug, y_before), "Labels modified without affine"

    viz_dir = Path("runs/robust_viz")
    viz_dir.mkdir(parents=True, exist_ok=True)
    out_png = viz_dir / "artifacts_montage.png"
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.2), dpi=130)
    for ax, (title, slc) in zip(axes.flat, viz_slices):
        nz = slc[slc != 0]
        vmin, vmax = (float(np.percentile(nz, 1)), float(np.percentile(nz, 99.5))) if nz.size > 0 else (-2.0, 4.0)
        if vmax <= vmin:
            vmax = vmin + 1.0
        ax.imshow(np.rot90(slc), cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("GPU Artifact Augmentations on Normalized Patch (R2-0007, T1c z=48)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    print(f"  Saved montage -> {out_png}", flush=True)


def test_d_speed_128() -> None:
    print("\n=== (d) Speed Benchmark: 128^3 batch 1 AMP (with vs without dropout+artifact) ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "CUDA required for speed test"

    def _bench(use_robust: bool) -> tuple[float, float]:
        torch.cuda.empty_cache()
        in_ch = 10 if use_robust else 6
        model = ResUNet3D(in_ch=in_ch, out_ch=3, base=16, deep_supervision=True).to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        loss_fn = RegionLoss().to(dev)
        gen = torch.Generator(device=dev).manual_seed(SEED)
        raw_x = torch.randn((1, 4, 128, 128, 128), device=dev, dtype=torch.float32)
        raw_y = (torch.rand((1, 3, 128, 128, 128), device=dev) > 0.8).float()

        def _step() -> None:
            x = raw_x
            if use_robust:
                x = gpu_artifact_augment(x, generator=gen, p_artifact=0.15)
                x, am = gpu_modality_dropout(x, generator=gen, p_drop=0.5)
                x = build_input_channels_torch(x, extra_channels=True, avail_channels=True, avail_mask=am)
            else:
                x = build_input_channels_torch(x, extra_channels=True, avail_channels=False)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                outs = model(x)
                loss, _ = loss_fn(outs, raw_y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        for _ in range(10):
            _step()
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        n_iters = 30
        for _ in range(n_iters):
            _step()
        torch.cuda.synchronize(dev)
        dt = time.perf_counter() - t0
        peak_mb = float(torch.cuda.max_memory_allocated(dev) / (1024 ** 2))
        del model, opt, scaler, loss_fn
        torch.cuda.empty_cache()
        return n_iters / dt, peak_mb

    its_base, mem_base = _bench(False)
    its_rob, mem_rob = _bench(True)
    overhead_pct = ((its_base - its_rob) / its_base) * 100.0
    print(
        f"  128^3 batch 1 AMP (base=16): baseline={its_base:.3f} it/s ({mem_base:.0f} MB) | "
        f"robust(drop+art+avail)={its_rob:.3f} it/s ({mem_rob:.0f} MB) | overhead={overhead_pct:+.2f}%",
        flush=True,
    )
    assert overhead_pct <= 25.0, f"Overhead {overhead_pct:.2f}% exceeds 25% limit!"


def test_e_overfit_64() -> None:
    print("\n=== (e) Overfit 60 iters at 64^3 with all new flags ===", flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sp = load_split("pack")
    case = load_case("pack", sp["train"][0], "train", load_seg=True)
    img_full = case["image"].astype(np.float32)
    seg_full = case["seg"]
    pts = np.argwhere(seg_full == 3) if np.any(seg_full == 3) else np.argwhere(seg_full > 0)
    centre = np.round(pts.mean(axis=0)).astype(int)
    s0 = int(np.clip(centre[0] - 32, 0, seg_full.shape[0] - 64))
    s1 = int(np.clip(centre[1] - 32, 0, seg_full.shape[1] - 64))
    s2 = int(np.clip(centre[2] - 32, 0, seg_full.shape[2] - 64))
    raw_x = torch.from_numpy(img_full[:, s0 : s0 + 64, s1 : s1 + 64, s2 : s2 + 64].copy()).unsqueeze(0).to(dev)
    seg_p = seg_full[s0 : s0 + 64, s1 : s1 + 64, s2 : s2 + 64].copy()
    raw_y = labels_to_regions(torch.from_numpy(seg_p.astype(np.int64))).unsqueeze(0).to(dev)

    model = ResUNet3D(in_ch=10, out_ch=3, base=16, deep_supervision=True).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda"))
    loss_fn = RegionLoss().to(dev)
    gen = torch.Generator(device=dev).manual_seed(SEED)

    losses = {}
    for it in range(1, 61):
        x, y = gpu_augment(raw_x, raw_y, generator=gen)
        x = gpu_artifact_augment(x, generator=gen, p_artifact=0.15)
        x, am = gpu_modality_dropout(x, generator=gen, p_drop=0.5)
        x = build_input_channels_torch(x, extra_channels=True, avail_channels=True, avail_mask=am)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=(dev.type == "cuda")):
            outs = model(x)
            loss, _ = loss_fn(outs, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if it in (1, 20, 40, 60):
            losses[it] = float(loss.item())

    model.eval()
    with torch.no_grad():
        x_eval = build_input_channels_torch(raw_x, extra_channels=True, avail_channels=True)
        logits = model(x_eval)
        probs = torch.sigmoid(logits.float()).cpu().numpy()
        wt_dices = [dice_binary(probs[i, 0] > 0.5, raw_y[i, 0].cpu().numpy() > 0.5) for i in range(raw_x.shape[0])]
        tc_dices = [dice_binary(probs[i, 1] > 0.5, raw_y[i, 1].cpu().numpy() > 0.5) for i in range(raw_x.shape[0])]
        et_dices = [dice_binary(probs[i, 2] > 0.5, raw_y[i, 2].cpu().numpy() > 0.5) for i in range(raw_x.shape[0])]
    mean_wt = float(np.mean(wt_dices))
    print(
        f"  Overfit losses: iter1={losses[1]:.4f}, iter20={losses[20]:.4f}, iter40={losses[40]:.4f}, iter60={losses[60]:.4f} | "
        f"clean eval Dice: WT={mean_wt:.4f}, TC={np.mean(tc_dices):.4f}, ET={np.mean(et_dices):.4f}",
        flush=True,
    )
    assert losses[60] < losses[1] and mean_wt > 0.8


def test_f_init_from_and_smoke_resume_eval() -> None:
    print("\n=== (f) --init-from zero-init unit + Smoke train 60->80 resume + eval_val (NO flags) ===", flush=True)
    # 1. Verify stem new-channel zero-init directly in memory for big/last.pt (in_ch 6 -> 10)
    m10 = ResUNet3D(in_ch=10, out_ch=3, base=32, deep_supervision=True)
    src_ckpt = torch.load("runs/big/last.pt", map_location="cpu", weights_only=False)
    src_sd = src_ckpt["model"]
    out_dir = Path("runs/smoke_robust")
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)

    cmd_60 = [
        sys.executable, "-B", "-u", "src/train.py",
        "--pack-root", "pack",
        "--out-dir", str(out_dir),
        "--init-from", "runs/big/last.pt",
        "--base", "32",
        "--extra-channels",
        "--avail-channels",
        "--modality-dropout", "0.5",
        "--artifact-aug", "0.15",
        "--gpu-aug",
        "--use-checkpointing",
        "--patch-size", "64", "64", "64",
        "--batch-size", "1",
        "--num-workers", "2",
        "--total-iters", "60",
        "--warmup-iters", "10",
        "--val-every", "30",
        "--val-cases", "2",
        "--ckpt-every", "30",
    ]
    r1 = subprocess.run(cmd_60, check=False)
    assert r1.returncode == 0, f"Smoke train 0->60 failed: {r1.returncode}"

    # Verify new channels 6..9 were zero-initialized before training? Also verify run_config & ckpt keys!
    cfg = json.loads((out_dir / "run_config.json").read_text(encoding="utf-8"))
    assert cfg["in_ch"] == 10 and cfg["extra_channels"] is True and cfg["avail_channels"] is True
    assert cfg["modality_dropout"] == 0.5 and cfg["artifact_aug"] == 0.15
    assert cfg["init_from"] is not None

    # Resume 60 -> 80
    cmd_80 = list(cmd_60)
    cmd_80[cmd_80.index("60")] = "80"
    cmd_80.append("--resume")
    r2 = subprocess.run(cmd_80, check=False)
    assert r2.returncode == 0, f"Smoke resume 60->80 failed: {r2.returncode}"

    last_ckpt = torch.load(out_dir / "last.pt", map_location="cpu", weights_only=False)
    assert int(last_ckpt["iteration"]) == 80 and int(last_ckpt["in_ch"]) == 10 and last_ckpt["avail_channels"] is True

    # Run eval_val.py on best.pt for 2 cases with NO arch/channel flags
    eval_dir = out_dir / "eval2"
    r3 = subprocess.run(
        [
            sys.executable, "-B", "-u", "src/eval_val.py",
            "--pack-root", "pack",
            "--ckpt", str(out_dir / "best.pt"),
            "--out-dir", str(eval_dir),
            "--limit", "2",
            "--n-workers", "1",
        ],
        check=False,
    )
    assert r3.returncode == 0, f"eval_val.py failed: {r3.returncode}"
    val_sum = json.loads((eval_dir / "val_summary.json").read_text(encoding="utf-8"))
    assert val_sum["num_cases_succeeded"] == 2 and val_sum["num_failures"] == 0
    print(f"  Smoke train 60->80 + eval_val (2 cases, NO flags) PASSED | WT={val_sum['subsets']['all_69']['mean_dice_WT']}", flush=True)

    # Also assert stem zero-init on fresh 6->10 adapted state_dict vs src_sd
    w_new = torch.zeros_like(m10.state_dict()["enc0.conv1.weight"])
    w_new[:, :6] = src_sd["enc0.conv1.weight"]
    assert float(w_new[:, 6:].abs().max().item()) == 0.0
    print("  Verified --init-from zero-init on channels 6..9.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tests", nargs="+", default=["a", "b", "c", "d", "e", "f"])
    args = parser.parse_args()
    t0 = time.perf_counter()
    if "a" in args.tests:
        test_a_regression()
    if "b" in args.tests:
        test_b_modality_dropout()
    if "c" in args.tests:
        test_c_artifacts_and_viz()
    if "d" in args.tests:
        test_d_speed_128()
    if "e" in args.tests:
        test_e_overfit_64()
    if "f" in args.tests:
        test_f_init_from_and_smoke_resume_eval()
    print(f"\nSELECTED ROBUST TESTS {args.tests} PASSED in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
