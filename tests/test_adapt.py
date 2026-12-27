#!/usr/bin/env python3
"""Unit and GPU-VRAM smoke tests for src/adapt.py."""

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

import nibabel as nib
import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.adapt import (  # noqa: E402
    STRATEGY_CHOICES,
    configure_adaptation_params,
    run_adaptation,
    select_replay_ids,
    stratified_adapt_val_split,
)
from src.infer import inspect_checkpoint, load_model  # noqa: E402
from src.repair import MODALITIES  # noqa: E402


def test_unit_helpers() -> None:
    # 1. Stratified 80/20 split
    for n in (10, 20, 30):
        recs = [{"case_id": f"C-{i:03d}", "wt_voxels": 1000 * (i + 1)} for i in range(n)]
        tr, va = stratified_adapt_val_split(recs, val_frac=0.20, seed=42)
        assert len(va) == round(0.2 * n), f"Expected {round(0.2*n)} val for n={n}, got {len(va)}"
        assert len(tr) + len(va) == n
        assert set(r["case_id"] for r in tr).isdisjoint(r["case_id"] for r in va)

    # 2. Replay exclusion of val69
    sp = json.loads(Path("pack/split_v1.json").read_text(encoding="utf-8"))
    val69 = set(sp["val"])
    rep = select_replay_ids(Path("pack_all"), replay_n=30, exclude_split_val=Path("pack/split_v1.json"), seed=42)
    assert len(rep) == 30
    assert set(rep).isdisjoint(val69), "Replay overlapped val69!"

    # 3. Parameter groups across all 4 strategies
    m = load_model("runs/robust1/best_ema.pt", device="cpu")
    res_stats = {}
    for strat in STRATEGY_CHOICES:
        groups, st = configure_adaptation_params(m, strategy=strat, enc_lr_mult=0.1)
        assert st["trainable_params"] > 0 and len(groups) >= 1
        if strat == "full_lowlr":
            gmap = {g["name"]: g["lr"] for g in groups}
            assert abs(gmap["encoder_body"] - 0.1 * gmap["decoder_head"]) < 1e-12
        res_stats[strat] = (st["trainable_params"], st["trainable_pct"], st["param_groups"])
    del m
    gc.collect()
    print("PASSED unit helpers:", {k: (v[0], f"{v[1]}%") for k, v in res_stats.items()}, flush=True)


def test_vram_and_cli_smoke() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    out_root = Path("runs/adapt/_smoke_test")
    cases_dir = out_root / "cases"
    sp = json.loads(Path("pack/split_v1.json").read_text(encoding="utf-8"))
    sample_5 = sorted(sp["val"])[:5]

    for cid in sample_5:
        cdir = cases_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        raw_src = Path("participants/participants/train") / cid
        for m in MODALITIES:
            dst = cdir / f"{cid}_{m}.nii.gz"
            if not dst.is_file():
                img = nib.load(str(raw_src / f"{cid}_{m}.nii.gz"))
                nib.save(img, str(dst))
        seg_dst = cdir / f"{cid}_seg.nii.gz"
        if not seg_dst.is_file():
            simg = nib.load(str(raw_src / f"{cid}_seg.nii.gz"))
            nib.save(simg, str(seg_dst))

    for strat in STRATEGY_CHOICES:
        od = out_root / f"run_{strat}"
        t0 = time.perf_counter()
        if strat == "norm_decoder":
            # Also test direct CLI invocation on norm_decoder
            cmd = [
                sys.executable,
                "src/adapt.py",
                "--cases-dir",
                str(cases_dir),
                "--init",
                "runs/robust1/best_ema.pt",
                "--out-dir",
                str(od),
                "--minutes",
                "2.0",
                "--strategy",
                strat,
                "--max-steps",
                "4",
                "--val-every",
                "4",
                "--no-repair",
            ]
            cp = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"[CLI {strat}]\n" + "\n".join(cp.stdout.strip().splitlines()[-3:]), flush=True)
            summ = json.loads((od / "adapt_summary.json").read_text(encoding="utf-8"))
        else:
            ns = argparse.Namespace(
                cases_dir=cases_dir,
                init=Path("runs/robust1/best_ema.pt"),
                out_dir=od,
                minutes=2.0,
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
                val_every=4,
                max_steps=4,
                wise_alphas=[0.25, 0.5, 0.75, 1.0],
                no_repair=True,
                bundle_path=Path("runs/repair/repair_bundle.pkl"),
                no_checkpoint=False,
                seed=42,
                allow_cpu=False,
            )
            summ = run_adaptation(ns)

        peak_mb = float(summ["peak_vram_mb"])
        assert peak_mb < 3300.0, f"{strat} exceeded 3300 MB VRAM: {peak_mb:.1f} MB"
        ckpt_p = Path(summ["ckpt_path"])
        info = inspect_checkpoint(ckpt_p)
        assert info["arch"] == "resunet" and info["base"] == 32 and info["in_ch"] == 10
        assert info["extra_channels"] is True and info["avail_channels"] is True
        m_chk = load_model(ckpt_p, device="cpu")
        del m_chk
        gc.collect()
        print(
            f"  [smoke {strat:12s}] steps={summ['steps_completed']} wise_a={summ['best_wise_alpha']} "
            f"peak_vram={peak_mb:.0f} MB (<3300) | wall={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    print("ALL ADAPT SMOKE TESTS PASSED.", flush=True)


if __name__ == "__main__":
    test_unit_helpers()
    test_vram_and_cli_smoke()
