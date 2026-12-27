#!/usr/bin/env python3
"""Resumable, time-budgeted 3D glioma segmentation training & benchmarking CLI."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import datetime
import gc
import hashlib
import json
import random
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_split  # noqa: E402
from src.dataset import ValCaseDataset, make_train_loader  # noqa: E402
from src.gpu_aug import (  # noqa: E402
    build_input_channels_torch,
    gpu_artifact_augment,
    gpu_augment,
    gpu_decoy_augment,
    gpu_modality_dropout,
    gpu_residue_augment,
)
from src.infer import inspect_checkpoint  # noqa: E402
from src.losses import RegionLoss  # noqa: E402
from src.metrics import region_metrics  # noqa: E402
from src.model import crop_back, pad_to_multiple  # noqa: E402
from src.model_b import ARCH_CHOICES, model_factory  # noqa: E402
from src.regions import regions_to_labels  # noqa: E402


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _parse_patch_size(vals: list[int]) -> tuple[int, int, int]:
    if len(vals) == 1:
        p = int(vals[0])
        return (p, p, p)
    if len(vals) == 3:
        return (int(vals[0]), int(vals[1]), int(vals[2]))
    raise ValueError(f"--patch-size expects 1 or 3 ints, got {vals}")


def _derived_stream_seed(base_seed: int, iteration: int) -> int:
    digest = hashlib.sha256(f"{base_seed}:resume:{iteration}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _total_gpu_budget_hours(jsonl_path: Path) -> float:
    if not jsonl_path.is_file():
        return 0.0
    total_sec = 0.0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("event") == "end" and "elapsed_sec" in rec:
                    total_sec += float(rec["elapsed_sec"])
            except json.JSONDecodeError:
                continue
    return total_sec / 3600.0


def _append_csv_row(csv_path: Path, row: dict[str, Any], columns: list[str]) -> None:
    df_row = pd.DataFrame([row], columns=columns)
    write_header = not csv_path.is_file() or csv_path.stat().st_size == 0
    df_row.to_csv(csv_path, mode="a", header=write_header, index=False)


def _trim_csv_to_iter(csv_path: Path, max_iter: int) -> None:
    if not csv_path.is_file() or csv_path.stat().st_size == 0:
        return
    df = pd.read_csv(csv_path)
    if "iter" in df.columns:
        df = df[df["iter"] <= max_iter]
        df.to_csv(csv_path, index=False)


def _build_lr_lambda(warmup_iters: int, total_iters: int):
    def lr_lambda(step: int) -> float:
        if warmup_iters > 0 and step < warmup_iters:
            return max(1e-6, float(step + 1) / float(warmup_iters))
        denom = max(1, total_iters - warmup_iters)
        progress = min(1.0, max(0.0, float(step - warmup_iters) / float(denom)))
        return max(1e-6, (1.0 - progress) ** 0.9)

    return lr_lambda


def _atomic_torch_save(obj: Any, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    iteration: int,
    best_score: float,
    config: dict[str, Any],
    ema_state: dict[str, torch.Tensor] | None = None,
    best_ema_score: float = -1.0,
) -> None:
    rng_states: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng_states["torch_cuda"] = torch.cuda.get_rng_state_all()

    ckpt: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "scheduler": scheduler.state_dict(),
        "iteration": int(iteration),
        "best_score": float(best_score),
        "rng_states": rng_states,
        "arch": str(config.get("arch", "resunet")),
        "base": int(config.get("base", 16)),
        "in_ch": int(config.get("in_ch", 4)),
        "extra_channels": bool(config.get("extra_channels", False)),
        "avail_channels": bool(config.get("avail_channels", False)),
        "config": config,
    }
    if ema_state is not None:
        ckpt["ema_model"] = {k: v.detach().cpu() for k, v in ema_state.items()}
        ckpt["best_ema_score"] = float(best_ema_score)
    _atomic_torch_save(ckpt, path)


@torch.no_grad()
def evaluate_validation(
    model: nn.Module,
    pack_root: Path,
    val_ids: list[str],
    device: torch.device,
    use_amp: bool,
    out_dir: Path,
    iteration: int,
    extra_channels: bool = False,
    avail_channels: bool = False,
) -> dict[str, Any]:
    """Run whole-volume padded validation across val_ids and return aggregate metrics."""
    t_val0 = time.perf_counter()
    model.eval()
    val_ds = ValCaseDataset(pack_root, val_ids, split="train", load_seg=True)

    per_case_rows: list[dict[str, Any]] = []
    total_et_tp = 0
    total_et_fp = 0
    total_et_fn = 0
    n_et_empty_cases = 0
    n_et_fp_in_empty = 0

    for idx in range(len(val_ds)):
        item = val_ds[idx]
        cid = item["case_id"]
        x = item["image"].unsqueeze(0).to(device, non_blocking=True)
        if extra_channels or avail_channels:
            x = build_input_channels_torch(
                x, extra_channels=extra_channels, avail_channels=avail_channels
            )
        gt_labels = item["seg"].numpy()
        meta = item["meta"]

        pixdim = meta.get("t1n_header", {}).get("pixdim")
        if isinstance(pixdim, list) and len(pixdim) >= 4:
            spacing = (float(pixdim[1]), float(pixdim[2]), float(pixdim[3]))
        else:
            spacing = (1.0, 1.0, 1.0)

        x_pad, orig_sp = pad_to_multiple(x, 16)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x_pad)
        logits = crop_back(logits, orig_sp)
        probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        pred_labels = regions_to_labels(probs, thr=0.5)

        rm = region_metrics(pred_labels, gt_labels, spacing=spacing)

        pred_et = pred_labels == 3
        gt_et = gt_labels == 3
        tp = int(np.logical_and(pred_et, gt_et).sum())
        fp = int(np.logical_and(pred_et, ~gt_et).sum())
        fn = int(np.logical_and(~pred_et, gt_et).sum())
        total_et_tp += tp
        total_et_fp += fp
        total_et_fn += fn

        gt_et_sum = int(gt_et.sum())
        pred_et_sum = int(pred_et.sum())
        if gt_et_sum == 0:
            n_et_empty_cases += 1
            if pred_et_sum > 0:
                n_et_fp_in_empty += 1

        per_case_rows.append({
            "case_id": cid,
            "dice_WT": round(rm["dice_WT"], 6),
            "dice_TC": round(rm["dice_TC"], 6),
            "dice_ET": round(rm["dice_ET"], 6),
            "hd95_WT": round(rm["hd95_WT"], 4),
            "hd95_TC": round(rm["hd95_TC"], 4),
            "hd95_ET": round(rm["hd95_ET"], 4),
            "gt_et_voxels": gt_et_sum,
            "pred_et_voxels": pred_et_sum,
            "et_tp": tp,
            "et_fp": fp,
            "et_fn": fn,
        })
        del x, x_pad, logits, probs, pred_labels, gt_labels

    val_cases_df = pd.DataFrame(per_case_rows)
    val_cases_df.to_csv(out_dir / f"val_cases_{iteration}.csv", index=False)

    mean_dice_wt = float(val_cases_df["dice_WT"].mean())
    mean_dice_tc = float(val_cases_df["dice_TC"].mean())
    mean_dice_et = float(val_cases_df["dice_ET"].mean())
    mean_hd95_wt = float(val_cases_df["hd95_WT"].mean())
    mean_hd95_tc = float(val_cases_df["hd95_TC"].mean())
    mean_hd95_et = float(val_cases_df["hd95_ET"].mean())

    if total_et_tp + total_et_fp > 0:
        et_precision = float(total_et_tp / (total_et_tp + total_et_fp))
    else:
        et_precision = 1.0 if total_et_fn == 0 else 0.0

    if total_et_tp + total_et_fn > 0:
        et_recall = float(total_et_tp / (total_et_tp + total_et_fn))
    else:
        et_recall = 1.0 if total_et_fp == 0 else 0.0

    score = (mean_dice_wt + mean_dice_tc + 1.5 * mean_dice_et) / 3.5
    val_seconds = round(time.perf_counter() - t_val0, 2)

    model.train()
    return {
        "iter": int(iteration),
        "mean_dice_WT": round(mean_dice_wt, 6),
        "mean_dice_TC": round(mean_dice_tc, 6),
        "mean_dice_ET": round(mean_dice_et, 6),
        "mean_hd95_WT": round(mean_hd95_wt, 4),
        "mean_hd95_TC": round(mean_hd95_tc, 4),
        "mean_hd95_ET": round(mean_hd95_et, 4),
        "et_precision": round(et_precision, 6),
        "et_recall": round(et_recall, 6),
        "n_ET_empty_cases": int(n_et_empty_cases),
        "n_ET_FP_in_empty": int(n_et_fp_in_empty),
        "score": round(score, 6),
        "val_seconds": val_seconds,
    }


def run_benchmark(
    args: argparse.Namespace,
    train_ids: list[str],
    device: torch.device,
    use_amp: bool,
) -> dict[str, Any]:
    """Run training throughput & VRAM benchmark across standard or reduced configs."""
    if args.benchmark_small:
        configs = [
            (64, 1, False),
            (64, 2, False),
        ]
        loader_only_patch = 64
    else:
        configs = [
            (96, 2, False),
            (128, 1, False),
            (128, 2, False),
            (160, 1, False),
            (128, 2, True),
        ]
        loader_only_patch = 128

    warmup_iters = 25
    timed_iters = 60
    results: list[dict[str, Any]] = []

    print(f"\n=== Benchmark Mode (warmup={warmup_iters}, timed={timed_iters}, workers={args.num_workers}) ===", flush=True)
    for p_dim, b_sz, use_ckpt in configs:
        patch_shape = (p_dim, p_dim, p_dim)
        loader = make_train_loader(
            pack_root=args.pack_root,
            split_ids=train_ids,
            batch_size=b_sz,
            num_workers=args.num_workers,
            patch_size=patch_shape,
            seed=args.seed,
            patches_per_load=args.patches_per_load,
        )
        it_loader = iter(loader)
        rec: dict[str, Any] = {
            "patch": p_dim,
            "batch_size": b_sz,
            "use_checkpointing": use_ckpt,
            "oom": False,
            "it_per_sec": None,
            "mean_data_wait_ms": None,
            "peak_gpu_mem_mb": None,
        }

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        model = None
        optimizer = None
        scaler = None
        try:
            _set_all_seeds(args.seed)
            in_ch = 4 + (2 if getattr(args, "extra_channels", False) else 0) + (4 if getattr(args, "avail_channels", False) else 0)
            model = model_factory(
                arch=args.arch,
                in_ch=in_ch,
                out_ch=3,
                base=int(args.base),
                deep_supervision=True,
                use_checkpoint=use_ckpt,
            ).to(device)
            loss_fn = RegionLoss().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            model.train()

            for _ in range(warmup_iters):
                batch = next(it_loader)
                x = batch["image"].to(device, non_blocking=True)
                y = batch["regions"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    outs = model(x)
                    loss, _ = loss_fn(outs, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            data_waits_ms: list[float] = []
            t0 = time.perf_counter()
            for _ in range(timed_iters):
                td0 = time.perf_counter()
                batch = next(it_loader)
                data_waits_ms.append((time.perf_counter() - td0) * 1000.0)
                x = batch["image"].to(device, non_blocking=True)
                y = batch["regions"].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    outs = model(x)
                    loss, _ = loss_fn(outs, y)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            else:
                peak_mb = 0.0
            dt = time.perf_counter() - t0

            rec["it_per_sec"] = round(timed_iters / max(dt, 1e-9), 3)
            rec["mean_data_wait_ms"] = round(float(np.mean(data_waits_ms)), 2)
            rec["peak_gpu_mem_mb"] = round(peak_mb, 2)
        except torch.cuda.OutOfMemoryError as exc:
            rec["oom"] = True
            rec["error"] = str(exc).splitlines()[0]
            if device.type == "cuda":
                rec["peak_gpu_mem_mb"] = round(
                    float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)), 2
                )
        finally:
            del it_loader, loader, model, optimizer, scaler
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results.append(rec)

    # Data-loader-only throughput (model removed, same num_workers)
    dl_loader = make_train_loader(
        pack_root=args.pack_root,
        split_ids=train_ids,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        patch_size=(loader_only_patch, loader_only_patch, loader_only_patch),
        seed=args.seed,
        patches_per_load=args.patches_per_load,
    )
    dl_it = iter(dl_loader)
    for _ in range(warmup_iters):
        _ = next(dl_it)
    t_dl0 = time.perf_counter()
    patches_loaded = 0
    for _ in range(timed_iters):
        b = next(dl_it)
        patches_loaded += int(b["image"].shape[0])
    dl_sec = time.perf_counter() - t_dl0
    dl_patches_per_sec = round(patches_loaded / max(dl_sec, 1e-9), 2)
    del dl_it, dl_loader
    gc.collect()

    print("\n| Patch | Batch | Ckpt | OOM | it/s | Mean data_wait_ms | Peak GPU MB |", flush=True)
    print("|---:|---:|---|---|---:|---:|---:|", flush=True)
    for r in results:
        its = f"{r['it_per_sec']:.3f}" if r["it_per_sec"] is not None else "OOM"
        dw = f"{r['mean_data_wait_ms']:.2f}" if r["mean_data_wait_ms"] is not None else "-"
        pm = f"{r['peak_gpu_mem_mb']:.2f}" if r["peak_gpu_mem_mb"] is not None else "-"
        print(
            f"| {r['patch']} | {r['batch_size']} | {r['use_checkpointing']} | {r['oom']} | {its} | {dw} | {pm} |",
            flush=True,
        )
    print(
        f"DataLoader-only throughput (patch={loader_only_patch}, batch={args.batch_size}, workers={args.num_workers}): "
        f"{dl_patches_per_sec} patches/s",
        flush=True,
    )

    payload = {
        "warmup_iters": warmup_iters,
        "timed_iters": timed_iters,
        "num_workers": args.num_workers,
        "patches_per_load": args.patches_per_load,
        "configs": results,
        "dataloader_only": {
            "patch_dim": loader_only_patch,
            "batch_size": args.batch_size,
            "patches_per_sec": dl_patches_per_sec,
        },
    }
    with open(args.out_dir / "benchmark.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Train or benchmark 3D ResUNet on packed glioma cache.")
    parser.add_argument("--pack-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/exp"))
    parser.add_argument("--patch-size", type=int, nargs="+", default=[128, 128, 128])
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--patches-per-load", type=int, default=4)
    parser.add_argument("--total-iters", type=int, default=20000)
    parser.add_argument("--warmup-iters", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=12.0)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--val-cases", type=int, default=12)
    parser.add_argument("--ckpt-every", type=int, default=500)
    parser.add_argument("--max-minutes", type=float, default=0.0)
    parser.add_argument("--use-checkpointing", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--benchmark-small", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arch", choices=list(ARCH_CHOICES), default="resunet")
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--extra-channels", action="store_true")
    parser.add_argument("--avail-channels", action="store_true")
    parser.add_argument("--gpu-aug", action="store_true")
    parser.add_argument("--modality-dropout", type=float, default=0.0)
    parser.add_argument("--artifact-aug", type=float, default=0.0)
    parser.add_argument("--artifact-strength", type=float, default=1.0)
    parser.add_argument("--residue-aug", type=float, default=0.0)
    parser.add_argument("--residue-keep-true-mask", action="store_true")
    parser.add_argument("--decoy-aug", type=float, default=0.0)
    parser.add_argument("--force-drop-t1c", type=float, default=0.0)
    parser.add_argument("--robust-recipe", action="store_true")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--comp-sample-prob", type=float, default=0.0)
    parser.add_argument("--sample-dice-weight", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Entrypoint for single-GPU and torchrun DDP training/benchmarking with GPU time accounting."""
    args = parse_args()
    patch_size = _parse_patch_size(args.patch_size)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0

    cuda_avail = torch.cuda.is_available()
    if not cuda_avail and not args.allow_cpu:
        raise RuntimeError("CUDA GPU is not available. Pass --allow-cpu to allow CPU execution.")

    gpu_count = int(torch.cuda.device_count()) if cuda_avail else 0
    if is_ddp:
        backend = "nccl" if (cuda_avail and dist.is_nccl_available()) else "gloo"
        dist.init_process_group(backend=backend)
        if cuda_avail:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda" if cuda_avail else "cpu")

    use_amp = bool(args.amp and device.type == "cuda")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"

    if args.robust_recipe:
        raw_argv = sys.argv[1:]

        def _was_set(flag: str) -> bool:
            return any(tok == flag or tok.startswith(flag + "=") for tok in raw_argv)

        if not _was_set("--modality-dropout"):
            args.modality_dropout = 0.5
        if not _was_set("--artifact-aug"):
            args.artifact_aug = 0.35
        if not _was_set("--artifact-strength"):
            args.artifact_strength = 1.8
        if not _was_set("--residue-aug"):
            args.residue_aug = 0.12
        if not _was_set("--decoy-aug"):
            args.decoy_aug = 0.10
        args.gpu_aug = True
        args.extra_channels = True
        args.avail_channels = True
        if not _was_set("--ema-decay"):
            args.ema_decay = 0.999
        if is_main:
            print(
                f"[ROBUST-RECIPE] resolved settings: modality_dropout={args.modality_dropout}, "
                f"artifact_aug={args.artifact_aug}, artifact_strength={args.artifact_strength}, "
                f"residue_aug={args.residue_aug}, residue_keep_true_mask={args.residue_keep_true_mask}, "
                f"decoy_aug={args.decoy_aug}, force_drop_t1c={args.force_drop_t1c}, "
                f"gpu_aug={args.gpu_aug}, extra_channels={args.extra_channels}, "
                f"avail_channels={args.avail_channels}, ema_decay={args.ema_decay}",
                flush=True,
            )

    if not (0.0 <= float(args.modality_dropout) <= 1.0):
        raise ValueError(f"--modality-dropout must be in [0, 1], got {args.modality_dropout}")
    if not (0.0 <= float(args.artifact_aug) <= 1.0):
        raise ValueError(f"--artifact-aug must be in [0, 1], got {args.artifact_aug}")
    if float(args.artifact_strength) <= 0.0:
        raise ValueError(f"--artifact-strength must be > 0, got {args.artifact_strength}")
    for _pname, _pval in (
        ("--residue-aug", args.residue_aug),
        ("--decoy-aug", args.decoy_aug),
        ("--force-drop-t1c", args.force_drop_t1c),
    ):
        if not (0.0 <= float(_pval) <= 1.0):
            raise ValueError(f"{_pname} must be in [0, 1], got {_pval}")
    in_ch = 4 + (2 if args.extra_channels else 0) + (4 if args.avail_channels else 0)

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    if is_ddp:
        dist.barrier()

    if args.split_file is not None:
        with open(args.split_file, "r", encoding="utf-8") as f:
            split = json.load(f)
    else:
        split = load_split(args.pack_root)
    train_ids = sorted(split["train"])
    val_ids = sorted(split["val"])[: args.val_cases]

    run_config = {
        "pack_root": str(args.pack_root),
        "out_dir": str(args.out_dir),
        "patch_size": list(patch_size),
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "patches_per_load": args.patches_per_load,
        "total_iters": args.total_iters,
        "warmup_iters": args.warmup_iters,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "grad_clip": args.grad_clip,
        "val_every": args.val_every,
        "val_cases": args.val_cases,
        "ckpt_every": args.ckpt_every,
        "max_minutes": args.max_minutes,
        "use_checkpointing": bool(args.use_checkpointing),
        "benchmark": bool(args.benchmark),
        "benchmark_small": bool(args.benchmark_small),
        "arch": args.arch,
        "base": int(args.base),
        "in_ch": int(in_ch),
        "extra_channels": bool(args.extra_channels),
        "avail_channels": bool(args.avail_channels),
        "gpu_aug": bool(args.gpu_aug),
        "modality_dropout": float(args.modality_dropout),
        "artifact_aug": float(args.artifact_aug),
        "artifact_strength": float(args.artifact_strength),
        "residue_aug": float(args.residue_aug),
        "residue_keep_true_mask": bool(args.residue_keep_true_mask),
        "decoy_aug": float(args.decoy_aug),
        "force_drop_t1c": float(args.force_drop_t1c),
        "robust_recipe": bool(args.robust_recipe),
        "init_from": str(args.init_from) if args.init_from is not None else None,
        "split_file": str(args.split_file) if args.split_file is not None else None,
        "comp_sample_prob": float(args.comp_sample_prob),
        "sample_dice_weight": float(args.sample_dice_weight),
        "ema_decay": float(args.ema_decay),
        "world_size": world_size,
        "gpu_count": gpu_count,
        "seed": args.seed,
        "amp": use_amp,
        "resume": bool(args.resume),
        "allow_cpu": bool(args.allow_cpu),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": gpu_name,
    }
    gpu_log_path = args.out_dir / "gpu_time_log.jsonl"
    run_id = uuid.uuid4().hex[:12]
    if is_main:
        with open(args.out_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump(run_config, f, indent=2)
        _append_jsonl(
            gpu_log_path,
            {
                "run_id": run_id,
                "event": "start",
                "start_utc": _utc_now_iso(),
                "args": run_config,
                "world_size": world_size,
                "gpu_count": gpu_count,
                "gpu_name": gpu_name,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
            },
        )

    t_run0 = time.perf_counter()
    current_iter = 0
    end_reason = "completed"

    try:
        if args.benchmark:
            if is_ddp:
                raise RuntimeError("--benchmark is intended for single-process runs only.")
            run_benchmark(args, train_ids, device, use_amp)
            end_reason = "benchmark_completed"
            return

        _set_all_seeds(args.seed)
        raw_model = model_factory(
            arch=args.arch,
            in_ch=in_ch,
            out_ch=3,
            base=int(args.base),
            deep_supervision=True,
            use_checkpoint=bool(args.use_checkpointing),
        ).to(device)
        loss_fn = RegionLoss(sample_dice_weight=float(args.sample_dice_weight)).to(device)
        optimizer = torch.optim.AdamW(
            raw_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=_build_lr_lambda(args.warmup_iters, args.total_iters)
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        start_iter = 0
        best_score = -1.0
        best_ema_score = -1.0
        ema_decay = float(args.ema_decay)
        ema_state: dict[str, torch.Tensor] | None = None
        ckpt_path = args.out_dir / "last.pt"
        train_log_path = args.out_dir / "train_log.csv"
        val_log_path = args.out_dir / "val_log.csv"

        if args.resume and ckpt_path.is_file():
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            cfg_old = ckpt.get("config") or {}
            ckpt_arch = ckpt.get("arch") or cfg_old.get("arch", "resunet")
            ckpt_base = ckpt.get("base") if ckpt.get("base") is not None else cfg_old.get("base", 16)
            ckpt_in_ch = ckpt.get("in_ch") if ckpt.get("in_ch") is not None else cfg_old.get("in_ch", 4)
            ckpt_avail = ckpt.get("avail_channels")
            if ckpt_avail is None:
                ckpt_avail = cfg_old.get("avail_channels", int(ckpt_in_ch) in (8, 10))
            if (
                ckpt_arch != args.arch
                or int(ckpt_base) != int(args.base)
                or int(ckpt_in_ch) != int(in_ch)
                or bool(ckpt_avail) != bool(args.avail_channels)
            ):
                raise ValueError(
                    f"Resume config mismatch: ckpt=(arch={ckpt_arch}, base={ckpt_base}, in_ch={ckpt_in_ch}, avail={ckpt_avail}) "
                    f"vs cli=(arch={args.arch}, base={args.base}, in_ch={in_ch}, avail={args.avail_channels})"
                )
            raw_model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            scheduler.load_state_dict(ckpt["scheduler"])
            start_iter = int(ckpt["iteration"])
            best_score = float(ckpt["best_score"])
            if is_main and ema_decay > 0.0 and isinstance(ckpt.get("ema_model"), dict):
                ema_state = {
                    k: v.to(device=device)
                    for k, v in ckpt["ema_model"].items()
                }
                best_ema_score = float(ckpt.get("best_ema_score", -1.0))

            rng_states = ckpt.get("rng_states", {})
            if "python" in rng_states:
                random.setstate(rng_states["python"])
            if "numpy" in rng_states:
                np.random.set_state(rng_states["numpy"])
            if "torch_cpu" in rng_states:
                torch.set_rng_state(rng_states["torch_cpu"].cpu())
            if device.type == "cuda" and "torch_cuda" in rng_states:
                torch.cuda.set_rng_state_all([s.cpu() for s in rng_states["torch_cuda"]])

            if is_main:
                _trim_csv_to_iter(train_log_path, start_iter)
                _trim_csv_to_iter(val_log_path, start_iter)
                print(f"RESUMED at iter {start_iter}", flush=True)
            if is_ddp:
                dist.barrier()
        elif args.init_from is not None:
            try:
                init_info = inspect_checkpoint(args.init_from)
                if init_info["arch"] is not None and init_info["arch"] != args.arch:
                    raise ValueError(
                        f"--init-from arch mismatch: ckpt has '{init_info['arch']}', cli has '{args.arch}'"
                    )
                if init_info["base"] is not None and int(init_info["base"]) != int(args.base):
                    raise ValueError(
                        f"--init-from base mismatch: ckpt has {init_info['base']}, cli has {args.base}"
                    )
                src_sd = init_info["state_dict"]
                dst_sd = raw_model.state_dict()
                missing_k = sorted(set(dst_sd.keys()) - set(src_sd.keys()))
                extra_k = sorted(set(src_sd.keys()) - set(dst_sd.keys()))
                if missing_k or extra_k:
                    raise RuntimeError(
                        f"--init-from key mismatch: missing={missing_k[:5]}, extra={extra_k[:5]}"
                    )
                stem_keys = {"enc0.conv1.weight", "enc0.skip.0.weight", "stem.weight", "stem.0.weight"}
                adapted_keys: list[str] = []
                load_sd: dict[str, torch.Tensor] = {}
                for k, dst_t in dst_sd.items():
                    src_t = src_sd[k]
                    if src_t.shape == dst_t.shape:
                        load_sd[k] = src_t
                    elif (
                        k in stem_keys
                        and src_t.ndim == 5
                        and dst_t.ndim == 5
                        and src_t.shape[0] == dst_t.shape[0]
                        and src_t.shape[2:] == dst_t.shape[2:]
                    ):
                        new_w = torch.zeros_like(dst_t, device="cpu")
                        c_copy = min(int(src_t.shape[1]), int(dst_t.shape[1]))
                        new_w[:, :c_copy] = src_t[:, :c_copy]
                        load_sd[k] = new_w
                        adapted_keys.append(f"{k}:{src_t.shape[1]}->{dst_t.shape[1]}")
                    else:
                        raise RuntimeError(
                            f"--init-from non-stem shape mismatch at '{k}': {tuple(src_t.shape)} vs {tuple(dst_t.shape)}"
                        )
                raw_model.load_state_dict(load_sd, strict=True)
                if is_main:
                    print(
                        f"INIT-FROM loaded model weights from '{args.init_from}' "
                        f"(strict stem-adapted={adapted_keys}, fresh optimizer)",
                        flush=True,
                    )
            except (ValueError, RuntimeError) as exc:
                if args.arch == "resunet_gc":
                    if is_main:
                        print(
                            f"[WARN] --init-from for resunet_gc could not be mapped cleanly ({exc}); "
                            f"falling back to random initialization from scratch.",
                            flush=True,
                        )
                else:
                    raise
            if is_ddp:
                dist.barrier()

        if is_main and ema_decay > 0.0 and ema_state is None:
            ema_state = {
                k: v.detach().clone()
                for k, v in raw_model.state_dict().items()
            }

        model: nn.Module = DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None) if is_ddp else raw_model

        current_iter = start_iter
        base_stream_seed = _derived_stream_seed(args.seed, start_iter) if start_iter > 0 else args.seed
        stream_seed = base_stream_seed + rank
        train_loader = make_train_loader(
            pack_root=args.pack_root,
            split_ids=train_ids,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            patch_size=patch_size,
            seed=stream_seed,
            patches_per_load=args.patches_per_load,
            comp_fg_prob=float(args.comp_sample_prob),
        )
        train_iter = iter(train_loader)

        train_cols = [
            "iter",
            "wall_sec",
            "lr",
            "loss",
            "dice_WT",
            "dice_TC",
            "dice_ET",
            "it_per_sec",
            "gpu_mem_mb",
            "data_wait_ms",
            "skipped_steps",
        ]
        aug_active = bool(
            args.gpu_aug
            or args.modality_dropout > 0.0
            or args.force_drop_t1c > 0.0
            or args.artifact_aug > 0.0
            or args.residue_aug > 0.0
            or args.decoy_aug > 0.0
        )
        if aug_active:
            train_cols.append("data_aug_ms")
        aug_gen = torch.Generator(device=device)
        aug_gen.manual_seed(args.seed + start_iter + rank)
        val_cols = [
            "iter",
            "mean_dice_WT",
            "mean_dice_TC",
            "mean_dice_ET",
            "mean_hd95_WT",
            "mean_hd95_TC",
            "mean_hd95_ET",
            "et_precision",
            "et_recall",
            "n_ET_empty_cases",
            "n_ET_FP_in_empty",
            "score",
            "val_seconds",
        ]

        skipped_steps = 0
        consec_skips = 0
        win_losses: list[float] = []
        win_dices: list[dict[str, float]] = []
        win_data_waits: list[float] = []
        win_data_augs: list[float] = []
        aug_ev_start = torch.cuda.Event(enable_timing=True) if (aug_active and device.type == "cuda") else None
        aug_ev_end = torch.cuda.Event(enable_timing=True) if (aug_active and device.type == "cuda") else None
        t_win = time.perf_counter()
        win_iters = 0

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model.train()
        for it in range(start_iter + 1, args.total_iters + 1):
            td0 = time.perf_counter()
            batch = next(train_iter)
            data_wait_ms = (time.perf_counter() - td0) * 1000.0

            x = batch["image"].to(device, non_blocking=True)
            y = batch["regions"].to(device, non_blocking=True)
            aug_cpu_ms = 0.0
            p_drop_cur = 0.0
            if args.modality_dropout > 0.0:
                p_drop_cur = (
                    float(args.modality_dropout) / 3.0
                    if it <= int(0.15 * args.total_iters)
                    else float(args.modality_dropout)
                )

            def _apply_augs_and_channels(img_t: torch.Tensor, reg_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                if args.gpu_aug:
                    img_t, reg_t = gpu_augment(img_t, reg_t, generator=aug_gen)
                if args.artifact_aug > 0.0:
                    img_t = gpu_artifact_augment(
                        img_t,
                        generator=aug_gen,
                        p_artifact=float(args.artifact_aug),
                        strength=float(args.artifact_strength),
                    )
                if args.decoy_aug > 0.0:
                    img_t = gpu_decoy_augment(img_t, reg_t, generator=aug_gen, p_decoy=float(args.decoy_aug))
                avail_m = None
                if p_drop_cur > 0.0 or args.force_drop_t1c > 0.0:
                    img_t, avail_m = gpu_modality_dropout(
                        img_t,
                        generator=aug_gen,
                        p_drop=p_drop_cur,
                        p_force_drop_t1c=float(args.force_drop_t1c),
                    )
                brain_override = None
                if args.residue_aug > 0.0:
                    img_t, true_bm = gpu_residue_augment(img_t, generator=aug_gen, p_residue=float(args.residue_aug))
                    if args.residue_keep_true_mask:
                        brain_override = true_bm
                if args.extra_channels or args.avail_channels:
                    img_t = build_input_channels_torch(
                        img_t,
                        extra_channels=bool(args.extra_channels),
                        avail_channels=bool(args.avail_channels),
                        avail_mask=avail_m,
                        brain_mask_override=brain_override,
                    )
                return img_t, reg_t

            if aug_active:
                if aug_ev_start is not None and aug_ev_end is not None:
                    aug_ev_start.record()
                    x, y = _apply_augs_and_channels(x, y)
                    aug_ev_end.record()
                else:
                    taug0 = time.perf_counter()
                    x, y = _apply_augs_and_channels(x, y)
                    aug_cpu_ms = (time.perf_counter() - taug0) * 1000.0
            elif args.extra_channels or args.avail_channels:
                x = build_input_channels_torch(
                    x,
                    extra_channels=bool(args.extra_channels),
                    avail_channels=bool(args.avail_channels),
                )

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                outs = model(x)
                loss, dice_dict = loss_fn(outs, y)

            if not torch.isfinite(loss):
                skipped_steps += 1
                consec_skips += 1
                optimizer.zero_grad(set_to_none=True)
                if consec_skips > 20:
                    raise RuntimeError("Exceeded 20 consecutive non-finite loss steps; aborting.")
            else:
                consec_skips = 0
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

                old_scale = scaler.get_scale() if use_amp else 1.0
                scaler.step(optimizer)
                scaler.update()
                new_scale = scaler.get_scale() if use_amp else 1.0

                if use_amp and new_scale < old_scale:
                    skipped_steps += 1
                else:
                    scheduler.step()
                    if is_main and ema_state is not None:
                        with torch.no_grad():
                            for k, v in raw_model.state_dict().items():
                                ev = ema_state[k]
                                if torch.is_floating_point(ev):
                                    ev.mul_(ema_decay).add_(v.detach(), alpha=1.0 - ema_decay)
                                else:
                                    ev.copy_(v.detach())

                win_losses.append(float(loss.item()))
                win_dices.append(dice_dict)

            if aug_active:
                if aug_ev_start is not None and aug_ev_end is not None:
                    aug_ev_end.synchronize()
                    win_data_augs.append(float(aug_ev_start.elapsed_time(aug_ev_end)))
                else:
                    win_data_augs.append(aug_cpu_ms)

            win_data_waits.append(data_wait_ms)
            win_iters += 1
            current_iter = it

            if is_main and (it % 50 == 0 or it == args.total_iters):
                dt_win = max(time.perf_counter() - t_win, 1e-9)
                it_per_sec = win_iters / dt_win
                gpu_mem_mb = (
                    float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
                    if device.type == "cuda"
                    else 0.0
                )
                mean_loss = float(np.mean(win_losses)) if win_losses else float("nan")
                mean_wt = float(np.mean([d["dice_WT"] for d in win_dices])) if win_dices else float("nan")
                mean_tc = float(np.mean([d["dice_TC"] for d in win_dices])) if win_dices else float("nan")
                mean_et = float(np.mean([d["dice_ET"] for d in win_dices])) if win_dices else float("nan")
                lr_cur = float(optimizer.param_groups[0]["lr"])
                wall_sec = round(time.perf_counter() - t_run0, 2)

                row = {
                    "iter": it,
                    "wall_sec": wall_sec,
                    "lr": round(lr_cur, 8),
                    "loss": round(mean_loss, 6),
                    "dice_WT": round(mean_wt, 4),
                    "dice_TC": round(mean_tc, 4),
                    "dice_ET": round(mean_et, 4),
                    "it_per_sec": round(it_per_sec, 3),
                    "gpu_mem_mb": round(gpu_mem_mb, 2),
                    "data_wait_ms": round(float(np.mean(win_data_waits)), 2),
                    "skipped_steps": skipped_steps,
                }
                if aug_active:
                    row["data_aug_ms"] = round(float(np.mean(win_data_augs)), 2)
                _append_csv_row(train_log_path, row, train_cols)
                aug_msg = f" | aug={row['data_aug_ms']:.2f} ms" if aug_active else ""
                print(
                    f"[iter {it:5d}/{args.total_iters}] loss={mean_loss:.4f} | "
                    f"WT={mean_wt:.3f} TC={mean_tc:.3f} ET={mean_et:.3f} | "
                    f"lr={lr_cur:.2e} | {it_per_sec:.2f} it/s | mem={gpu_mem_mb:.0f} MB | "
                    f"wait={row['data_wait_ms']:.1f} ms | skips={skipped_steps}{aug_msg}",
                    flush=True,
                )
                win_losses.clear()
                win_dices.clear()
                win_data_waits.clear()
                win_data_augs.clear()
                win_iters = 0
                t_win = time.perf_counter()

            # Check time budget before validation/checkpoint decisions
            time_exceeded = bool(
                args.max_minutes > 0.0
                and ((time.perf_counter() - t_run0) / 60.0) >= args.max_minutes
            )
            if is_ddp:
                t_flag = torch.tensor([1 if time_exceeded else 0], dtype=torch.int32, device=device)
                dist.broadcast(t_flag, src=0)
                time_exceeded = bool(t_flag.item())

            should_val = (it % args.val_every == 0) or (it == args.total_iters)
            if should_val and not time_exceeded:
                if is_main:
                    val_row = evaluate_validation(
                        model=raw_model,
                        pack_root=args.pack_root,
                        val_ids=val_ids,
                        device=device,
                        use_amp=use_amp,
                        out_dir=args.out_dir,
                        iteration=it,
                        extra_channels=bool(args.extra_channels),
                        avail_channels=bool(args.avail_channels),
                    )
                    _append_csv_row(val_log_path, val_row, val_cols)
                    print(
                        f"  [VAL iter {it}] WT={val_row['mean_dice_WT']:.4f} TC={val_row['mean_dice_TC']:.4f} "
                        f"ET={val_row['mean_dice_ET']:.4f} | HD95=({val_row['mean_hd95_WT']:.1f}, "
                        f"{val_row['mean_hd95_TC']:.1f}, {val_row['mean_hd95_ET']:.1f}) | "
                        f"score={val_row['score']:.4f} (best={best_score:.4f}) | {val_row['val_seconds']}s",
                        flush=True,
                    )
                    if val_row["score"] > best_score:
                        best_score = float(val_row["score"])
                        _atomic_torch_save(
                            {
                                "model": raw_model.state_dict(),
                                "arch": args.arch,
                                "base": int(args.base),
                                "in_ch": int(in_ch),
                                "extra_channels": bool(args.extra_channels),
                                "avail_channels": bool(args.avail_channels),
                                "config": run_config,
                            },
                            args.out_dir / "best.pt",
                        )
                    if ema_state is not None:
                        ema_dir = args.out_dir / "ema_val"
                        ema_dir.mkdir(parents=True, exist_ok=True)
                        saved_raw = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                        raw_model.load_state_dict(ema_state)
                        ema_val_row = evaluate_validation(
                            model=raw_model,
                            pack_root=args.pack_root,
                            val_ids=val_ids,
                            device=device,
                            use_amp=use_amp,
                            out_dir=ema_dir,
                            iteration=it,
                            extra_channels=bool(args.extra_channels),
                            avail_channels=bool(args.avail_channels),
                        )
                        _append_csv_row(args.out_dir / "val_ema_log.csv", ema_val_row, val_cols)
                        print(
                            f"  [VAL-EMA iter {it}] WT={ema_val_row['mean_dice_WT']:.4f} TC={ema_val_row['mean_dice_TC']:.4f} "
                            f"ET={ema_val_row['mean_dice_ET']:.4f} | score={ema_val_row['score']:.4f} (best_ema={best_ema_score:.4f})",
                            flush=True,
                        )
                        if ema_val_row["score"] > best_ema_score:
                            best_ema_score = float(ema_val_row["score"])
                            _atomic_torch_save(
                                {
                                    "model": {k: v.detach().cpu() for k, v in ema_state.items()},
                                    "arch": args.arch,
                                    "base": int(args.base),
                                    "in_ch": int(in_ch),
                                    "extra_channels": bool(args.extra_channels),
                                    "avail_channels": bool(args.avail_channels),
                                    "config": run_config,
                                },
                                args.out_dir / "best_ema.pt",
                            )
                        raw_model.load_state_dict({k: v.to(device) for k, v in saved_raw.items()})
                        del saved_raw
                    model.train()
                if is_ddp:
                    dist.barrier()

            if (it % args.ckpt_every == 0) or (it == args.total_iters) or time_exceeded:
                if is_main:
                    _save_checkpoint(
                        path=ckpt_path,
                        model=raw_model,
                        optimizer=optimizer,
                        scaler=scaler,
                        scheduler=scheduler,
                        iteration=it,
                        best_score=best_score,
                        config=run_config,
                        ema_state=ema_state,
                        best_ema_score=best_ema_score,
                    )
                if is_ddp:
                    dist.barrier()

            if time_exceeded:
                end_reason = "max_minutes_reached"
                if is_main:
                    print(f"Stopping cleanly at iter {it}: max_minutes={args.max_minutes} reached.", flush=True)
                break

        del train_iter, train_loader
        gc.collect()
    except KeyboardInterrupt:
        end_reason = "keyboard_interrupt"
        raise
    except Exception as exc:
        end_reason = f"error: {type(exc).__name__}: {exc}"
        raise
    finally:
        if is_main:
            elapsed_sec = round(time.perf_counter() - t_run0, 2)
            _append_jsonl(
                gpu_log_path,
                {
                    "run_id": run_id,
                    "event": "end",
                    "end_utc": _utc_now_iso(),
                    "elapsed_sec": elapsed_sec,
                    "last_iter": current_iter,
                    "reason": end_reason,
                },
            )
            total_h = _total_gpu_budget_hours(gpu_log_path)
            print(f"GPU budget used so far: {total_h:.2f} h of 9 h (total={total_h * 3600.0:.1f}s)", flush=True)
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
