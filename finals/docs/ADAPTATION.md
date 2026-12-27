# Finals-Day Adaptation, Repair, and Flagging Decision Guide

> **Constraint:** Offline Windows 11 (`RTX 2050 4 GB VRAM`), `seed=42`, full workflow `<= 3.0–3.5 hours`, Round-2 weights and data only.

---

## 1. Decision Matrix: When to Repair, Flag, or Adapt

Inspect `dataset_report.md` and `review_list.csv` right after `src/batch_run.py` finishes:

| Observed Condition in `dataset_report.md` | `*_seg.nii.gz` Labels Available? | Action | Evidence Basis |
|---|---|---|---|
| Clean protocol, or only geometric/metadata issues (`swaps_fixed`, `orient_fixed`, `misalign_fixed`) with clean post-repair triage | Yes / No | **Repair only (`--repair` + Router v2). Do NOT adapt.** | `repair.py` + `router v2` achieved `100%` repair recall on swaps (`74.36` vs `54.67`), misalign (`82.01` vs `68.07`), and flips (`75.41` vs `24.19`) in `runs/mock_finals/recall_table.csv`. |
| Missing sequences (`drop_t1c`, `drop_t2f`) on clean-contrast remaining modalities | **No** | **Route + Flag (`robust_r1_r2`). Do NOT adapt.** | Router v2 switches to `robust1+robust2` (`43.01 -> 66.75` on `drop_t1c`, `60.13 -> 78.65` on `drop_t2f` in `runs/robust1_eval/robust1_impact_summary.md`); guard flags missing-T1c/FLAIR cases for review. |
| Systematic domain shift (`bias_fail`, `motion_ghost_fail`, `blur_or_lowres_fail`, `ood_flagged`, or pervasive protocol shift `>= 20%`) | **No** | **Flag in `review_list.csv` (`REJECT`/`REVIEW`). Cannot adapt.** | Unsupervised fine-tuning is not enabled; rely on `router v2` (`ens4` gains `+4.35` on `motion_ghost2_mod` and `+2.55` on `skull_residue_sev` vs `ens3` in `runs/robust2_eval/robust2_impact_summary.md`). |
| Systematic domain/protocol shift (`>= 20%` cases affected) | **Yes** | **Adapt (`norm_decoder`, 15 min) -> verify WiSE-FT -> re-infer standalone.** | Verified across Scanner Shift A, Motion+Blur Shift B, and `drop_t1c` Shift C in `runs/adapt_eval/adapt_benchmark_results.csv` (see Section 3). |

---

## 2. Adaptation Recipe (`src/adapt.py`)

`adapt.py` fine-tunes `runs/robust1/best_ema.pt` (`ResUNet3D`, `base=32`, `in_ch=10` with availability channels) inside a **4 GB VRAM** cap (`96^3` patches, `batch_size=1`, `grad_accum=4`, AMP fp16, activation checkpointing enabled by default, `val_frac=0.20` stratified holdout).

Four mechanisms prevent catastrophic forgetting:
1. **Recommended strategy preset `--strategy norm_decoder`** (`lr=2e-4`): unfreezes decoder blocks + all normalisation affine (`gamma/beta`) parameters while keeping encoder weights damped (`--enc-lr-mult 0.1`). *(Alternatives: `head`, `decoder`, `full_lowlr` at `2e-5`.)*
2. **L2-SP regularisation (`--l2sp-lambda 1e-3`):** penalises L2 drift toward the initial Round-2 weights.
3. **Round-2 experience replay (`--replay-ratio 0.25`, `--replay-n 30`):** mixes `25%` clean patches from 30 cached Round-2 training cases (`pack_all`, excluding `pack/split_v1.json` val) into each batch.
4. **WiSE-FT weight-space interpolation (`--wise-alphas 0.25 0.5 0.75 1.0`):** evaluates `theta = (1 - a) * theta_0 + a * theta_ft` on the 20% validation split and saves the highest-scoring interpolated checkpoint as `best.pt` (`zero_shot_val` baseline is checked at `alpha=0`).

### Exact Execution Commands

```powershell
# 1. Run 15-minute adaptation on the target shift folder
python src/adapt.py `
  --cases-dir <ADAPT_CASES_DIR> `
  --init runs/robust1/best_ema.pt `
  --out-dir runs/finals_day/adapt_15m `
  --strategy norm_decoder `
  --minutes 15 `
  --l2sp-lambda 1e-3 `
  --replay-ratio 0.25

# 2. Inspect <out-dir>/adapt_summary.json: confirm peak_vram_mb < 3300 and best_wise_val_total > zero_shot_val.total
# 3. Re-infer STANDALONE (do NOT mix into unadapted ens3/ens4)
python src/batch_run.py `
  --data-dir <NEW_DIR> `
  --out-dir runs/finals_day/batch_adapted `
  --ckpts runs/finals_day/adapt_15m/best.pt `
  --tta none
```

---

## 3. Empirical Benchmark Summary (`runs/adapt_eval/` & `runs/mock_finals/`)

- **VRAM & Speed (`runs/adapt_eval/adapt_benchmark_results.csv`, `runs/mock_finals/rehearsal_summary.json`):** `norm_decoder` peaked at `1617.8–1714.2 MB` (`231–305s` on RTX 2050) in benchmark sweeps (`2750 MB` / `1089.5s` wall in 15-minute mock rehearsal), cleanly below the `3.3 GB` safety ceiling.
- **Standalone Shift Gains vs Zero-Shot `robust1` (`adapt_benchmark_results.csv`):**
  - *Scanner Shift A (`N=30`, `norm_decoder`, `alpha=1.0`):* `73.444 -> 73.953` (`+0.509`), clean retention `+0.174` (`78.249 -> 78.423`).
  - *Motion + Blur Shift B (`N=10` / `N=20`, `norm_decoder`):* `+1.675` (`55.673 -> 57.348`) and `+1.128` (`55.673 -> 56.801`; `+4.352` vs zero-shot router `52.449`).
  - *Missing T1c Shift C (`N=20`, `norm_decoder`):* `65.851 -> 66.283` (`+0.432`).
- **Why Re-Infer Standalone (`runs/adapt_eval/router_with_adapted_summary.csv` & `rehearsal_summary.json`):**
  - Swapping `adapt/best.pt` into the unadapted 3-model router **diluted** gains on Motion+Blur Shift B (`57.348` standalone vs `52.401` inside unadapted `ens3`, because unadapted `big`/`gc` pulled predictions down).
  - On heterogeneous mixed corruptions where geometric/swap/missing issues dominate over uniform protocol shift (`mock_finals` 20-case eval), Router v2 zero-shot remained higher (`72.941`) than single adapted `robust1` (`72.647`, vs `72.570` zero-shot `robust1`). Therefore: **only replace Router v2 with standalone adapted `best.pt` when systematic domain shift affects `>= 20%` of cases and `adapt_summary.json` confirms positive validation gain.**
