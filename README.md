# IITM Glioma Segmentation ("Pixels to Prognosis") — Round 2 (#1 Private) & Finals Pipeline

> **Compliance Statement:** Only Round 2 data was used for training; no external data and no pretrained weights.

## Overview

- **Round 2 Result:** **78.00565** public leaderboard / **#1 private leaderboard** (`submission/final3/submission.csv`), produced by an equal-weight (`1/3` each) probability average of **three** models (`big`, `gc`, `big2`) with `flip8` 3D test-time augmentation and hierarchical ET size filtering (`et_thr=0.5`, `et_cc_min=0`, `et_total_min=50`). (For comparison, the preceding **two-model** `final2` ensemble of `big` + `gc` scored **78.00230** public.)
- **Finals System (`finals/`):** Builds on the untouched Round 2 models by adding corruption simulation & input triage (`corrupt*.py`, `triage*.py`), automated geometry/sequence repair (`repair.py`), modality-dropout/artefact-robust retraining (`robust1`, `robust2`), dynamic **Router v2** (`run_case2.py`), a diagnostic **Guard** (`guard.py`, encoder OOD + ensemble disagreement + mask plausibility -> `OK/REVIEW/REJECT`), fast 4 GB VRAM test-time adaptation (`adapt.py`), batch dataset diagnostics (`batch_run.py`), and an offline interactive Streamlit inspector (`app/`).

---

## Verified Checkpoint Specifications

Every model architecture, width (`base`), and channel count (`in_ch`) below was read directly from the checkpoint via `load_model`:

| Alias | Source Checkpoint | Arch (`--arch`) | `base` | `in_ch` | `extra_channels` | `avail_channels` | Parameters | Role | SHA-256 |
|---|---|---|---:|---:|:---:|:---:|---:|---|---|
| `big` | `runs/big/last.pt` (`iter=30000`) | `resunet` (`ResUNet3D`) | 32 | 6 | `True` | `False` | 39,213,897 | Round 2 + Finals (`ens3`/`ens4`) | `36dcd77c...b553d42b` |
| `gc` | `runs/gc/best.pt` (24k run) | `resunet_gc` (`ResUNetGC`) | 24 | 6 | `True` | `False` | 13,952,315 | Round 2 + Finals (`ens3`/`ens4`) | `1523ef75...c4f81949b6` |
| `big2` | `runs/NEWRUN/best.pt` (`iter=20000` of 26k) | `resunet` (`ResUNet3D`) | 32 | 6 | `True` | `False` | 39,213,897 | Round 2 #3 member (`final3`) | `2acf1d10...c1106f2` |
| `robust1` | `runs/robust1/best_ema.pt` (16k run) | `resunet` (`ResUNet3D`) | 32 | 10 | `True` | `True` | 39,217,481 | Finals (`ens3`/`ens4`/`robust_r1_r2`) | `1b8646b9...ba616952` |
| `robust2` | `runs/robust2/best_ema.pt` (16k run) | `resunet` (`ResUNet3D`) | 32 | 10 | `True` | `True` | 39,217,481 | Finals (`ens4`/`robust_r1_r2`) | `5a43518f...bf187093fd` |

*(Full SHA-256 digests are listed in `CHECKSUMS.txt`. Note: `in_ch=6` appends `t1c - t1n` and the brain mask; `in_ch=10` further appends 4 binary modality-availability channels.)*

---

## Folder Map

```text
github_repo/
├── README.md                    # Project documentation & exact commands
├── CHANGES.md                   # Finals additions, rationale & verified metrics table
├── CHECKSUMS.txt                # SHA-256 checksums for all 5 weight files (*.pt omitted)
├── .gitignore                   # Excludes *.pt, *.npz, *.nii.gz, __pycache__, caches
├── round2/
│   ├── src/                     # Preprocessing, packing, models, losses, train, infer, eval, scoring
│   ├── logs/
│   │   ├── big/                 # ResUNet3D base=32 training/val/GPU logs (30,000 iters)
│   │   ├── main_final/          # Baseline ResUNet3D base=16 segment logs (40,000 iters)
│   │   ├── gc/                  # ResUNetGC base=24 training/val/GPU logs (24,000 iters)
│   │   └── big2/                # Renamed from runs/NEWRUN (26,000 iters, best @ 20,000)
│   └── submission/final3/       # Frozen postproc.json & final3 test predict_log.json
├── finals/
│   ├── corrupt.py, corrupt2.py  # 13+ MRI corruption simulators (raw 240x240x155 space)
│   ├── triage.py, triage2.py    # Input QC & calibrated artifact detectors
│   ├── repair.py                # 48-orient + LR classifier, Hungarian unswap, NMI alignment
│   ├── guard.py                 # Disagreement + OOD + plausibility -> OK/REVIEW/REJECT
│   ├── ood_features.py          # Deepest-encoder Mahalanobis & L2 k-NN OOD scoring
│   ├── mask_plausibility.py     # Anatomical mask plausibility checks
│   ├── run_case.py, run_case2.py# Single-case end-to-end QA + Router v1/v2 inference
│   ├── batch_run.py             # Offline resumable batch pipeline & dataset_report.md
│   ├── adapt.py                 # 4 GB VRAM test-time fine-tuning (L2-SP, replay, WiSE-FT)
│   ├── env_check.py             # Pre-flight GPU/RAM/package/SHA-256 verifier
│   ├── model_c.py               # [UNUSED] ConvNeXtUNet3D candidate (not in any submission)
│   ├── app/                     # Offline Streamlit + Plotly interactive case inspector
│   └── docs/
│       ├── ADAPTATION.md        # Finals-day decision guide (adapt vs repair vs flag)
│       └── FINALS_RUNBOOK.md    # Operational finals-day runbook
├── finals_logs/
│   ├── robust1/                 # robust1 training/val/EMA/GPU logs (16,000 iters, seed 51)
│   └── robust2/                 # robust2 training/val/EMA/GPU logs (16,000 iters, seed 52)
└── tests/                       # Verification, calibration & benchmark scripts for finals modules
```

> **Runtime layout note:** When executing scripts directly, place all code modules under a single `src/` package directory at the workspace root (alongside `runs/` containing checkpoints and calibrated references `runs/guard/thresholds.json`, `runs/guard/ood_ref_*.npz`, `runs/impact/ref_stats2.json`, and `runs/repair/repair_bundle.pkl`).

---

## Round 2 Commands (Exact Reproduction)

### 1. Training Commands (2× NVIDIA Tesla T4 DDP on Kaggle, `torch 2.11.0+cu130`)
Reconstructed directly from each run's `gpu_time_log.jsonl` / `run_config.json`:

- **`big` (`ResUNet3D`, `base=32`, `in_ch=6`, `seed=11`, 30,000 iters, 31,502s):**
```bash
torchrun --nproc_per_node=2 src/train.py \
  --pack-root <PACK_ROOT> --out-dir runs/big \
  --arch resunet --base 32 --extra-channels --gpu-aug \
  --patch-size 128 --batch-size 2 --num-workers 2 --patches-per-load 4 \
  --total-iters 30000 --warmup-iters 500 --lr 0.001 --weight-decay 1e-5 \
  --grad-clip 12.0 --val-every 2000 --val-cases 12 --ckpt-every 500 --max-minutes 680 \
  --seed 11
```

- **`gc` (`ResUNetGC`, `base=24`, `in_ch=6`, `seed=21`, 24,000 iters, 27,184s):**
```bash
torchrun --nproc_per_node=2 src/train.py \
  --pack-root <PACK_ROOT> --out-dir runs/gc \
  --arch resunet_gc --base 24 --extra-channels --gpu-aug \
  --patch-size 128 --batch-size 2 --num-workers 2 --patches-per-load 4 \
  --total-iters 24000 --warmup-iters 800 --lr 0.001 --weight-decay 1e-5 \
  --grad-clip 12.0 --val-every 2000 --val-cases 12 --ckpt-every 500 --max-minutes 680 \
  --seed 21
```

- **`big2` (`ResUNet3D`, `base=32`, `in_ch=6`, `seed=41`, 26,000 iters, 28,350s; saved in `runs/NEWRUN`):**
```bash
torchrun --nproc_per_node=2 src/train.py \
  --pack-root <PACK_ROOT> --out-dir runs/big2 \
  --arch resunet --base 32 --extra-channels --gpu-aug \
  --comp-sample-prob 0.35 --sample-dice-weight 0.5 --ema-decay 0.999 \
  --patch-size 128 --batch-size 2 --num-workers 2 --patches-per-load 4 \
  --total-iters 26000 --warmup-iters 600 --lr 0.001 --weight-decay 1e-5 \
  --grad-clip 12.0 --val-every 2000 --val-cases 12 --ckpt-every 500 --max-minutes 640 \
  --seed 41
```

### 2. Round 2 Final Inference & Submission Commands (`submission/final3`)
From `round2/submission/final3/preds/predict_log.json`:
```powershell
python src/predict_ensemble.py `
  --pack-root pack `
  --data-root participants/participants `
  --ckpts runs/big/last.pt runs/gc/best.pt runs/NEWRUN/best.pt `
  --split test `
  --tta flip8 `
  --postproc-json submission/final3/postproc.json `
  --out-dir submission/final3/preds

python encode_submission.py submission/final3/preds participants/participants/test_case_ids.csv submission/final3/submission.csv
```
*(Post-processing in `postproc.json`: `{"et_thr": 0.5, "et_cc_min": 0, "et_total_min": 50}`.)*

### Note on Later Opt-In Flags in `round2/src/`
`round2/src/train.py` and `round2/src/gpu_aug.py` reflect the current workspace source and include **strictly opt-in** robustness flags added after Round 2 (`final3`):
- `--modality-dropout` (`0.0`), `--avail-channels` (`False`), `--artifact-aug` (`0.0`), `--init-from` (`None`), `--artifact-strength` (`1.0`), `--residue-aug` (`0.0`), `--residue-keep-true-mask` (`False`), `--decoy-aug` (`0.0`), `--force-drop-t1c` (`0.0`), `--robust-recipe` (`False`).
- `gpu_aug.py` adds artefact/residue/decoy GPU augmentations gated behind those non-zero probabilities.
- **Default preservation:** When omitted, all new flags default to off/`0.0`/`1.0` (`--avail-channels=False`), so every Round 2 training and inference command reproduces Round 2 behaviour unchanged.

---

## Finals Pipeline Commands

1. **Offline Pre-Flight Check (`~43s`):**
   ```powershell
   python src/env_check.py --json-out runs/finals_day/env_check.json
   ```
2. **Single-Case QA + Repair + Router v2:**
   ```powershell
   python src/run_case2.py --case-dir <CASE_DIR> --out-dir runs/case_out/<ID> --repair --router v2 --tta none
   ```
3. **Resumable Batch Dataset Processing:**
   ```powershell
   python src/batch_run.py --data-dir <NEW_DATA_DIR> --out-dir runs/finals_day/batch_v1 --tta none
   ```
   Add `--labels` when `*_seg.nii.gz` files are present, and `--skip-montages` for batches of `N > 60` cases.
4. **Optional Domain Adaptation (4 GB VRAM, ~15–17 min) & Standalone Re-Inference:**
   ```powershell
   python src/adapt.py --cases-dir <ADAPT_DIR> --init runs/robust1/best_ema.pt --out-dir runs/finals_day/adapt_15m --strategy norm_decoder --minutes 15 --l2sp-lambda 1e-3 --replay-ratio 0.25
   python src/batch_run.py --data-dir <NEW_DATA_DIR> --out-dir runs/finals_day/batch_adapted --ckpts runs/finals_day/adapt_15m/best.pt --tta none
   ```
5. **Offline Interactive Case Walkthrough (Streamlit):**
   ```powershell
   streamlit run app/app.py
   ```

---

## Environment, Seeds & Hardware

- **Seeds:** `42` for dataset splitting, benchmarking, post-processing sweeps, bootstrap evaluation (`leaderboard_score.py`), and inference (`predict_ensemble.py`); training runs used seeds `11` (`big`), `21` (`gc`), `41` (`big2`), `51` (`robust1`), `52` (`robust2`), and `42` (`main_final`).
- **Training Hardware & Versions (Kaggle):** `2× NVIDIA Tesla T4` (DDP), `Python 3.13.16`, `torch 2.11.0+cu130`, `CUDA 13.0`.
- **Local Inference / Finals Hardware & Versions (Windows 11):** `NVIDIA GeForce RTX 2050` (`4.00 GB VRAM`), ~15.6 GB system RAM, `Python 3.13.7`, `torch 2.7.1+cu118`, `numpy 2.3.3`, `scipy 1.16.3`, `nibabel 5.5.0`, `pandas 2.3.2`, `scikit-learn 1.7.2`, `matplotlib 3.10.9`, `streamlit 1.55.0`, `plotly 6.7.0`.
