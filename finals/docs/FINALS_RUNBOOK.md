# IITM Glioma Finals Day Runbook (4 Jan 2027)

> **Target machine:** Windows 11, NVIDIA RTX 2050 (4 GB VRAM), ~2.5–3.5 GB free system RAM, **100% offline**, `seed=42`.
> **Time budget:** Full workflow (QC -> batch -> adapt if needed -> re-infer -> QA review -> slides) must complete inside **3.0–3.5 hours**.
> **Competition rules:** Round-2 weights and data ONLY; no external weights, datasets, or internet calls.

---

## 0. Pre-Flight Environment Check (T-0, ~45 seconds)
Run before opening any dataset:
```powershell
cd d:\IITM
python src/env_check.py --json-out runs/finals_day/env_check.json
```
Verify:
- `RESULT: READY`, CUDA GPU available (`4.00 GB`), `Packages: 9/9 OK`, `Assets: 11/11 verified` (exact SHA-256 match).
- Disk free `>= 10 GB` (mock rehearsal needed ~2–3 GB outputs).
- System RAM `>= 2.0 GB` free (close browsers/IDEs before running `adapt.py`).

---

## 1. Initial Inspection & Batch Diagnosis (Minutes 1–60)
Check whether the incoming folder (`<NEW_DIR>`) contains ground-truth `*_seg.nii.gz` labels.

### Case A — `N <= 60` cases
Run full `router v2` + `repair` + QA reports (`tta=none` keeps ~50–60s/case):
```powershell
# Unlabelled:
python src/batch_run.py --data-dir <NEW_DIR> --out-dir runs/finals_day/batch_v1 --tta none

# Labelled (skip --compare-baseline on the full batch to save ~45s/case; run baseline on --limit 10 for slides if desired):
python src/batch_run.py --data-dir <NEW_DIR> --out-dir runs/finals_day/batch_v1 --labels --tta none
```

### Case B — `N > 60` cases (e.g. 60–100 cases, must stay `< 3 h`)
Use `--skip-montages` and either routed `tta=none` (~60–100 min for 100 cases) or fast robust-only (~33–50 min for 100 cases):
```powershell
python src/batch_run.py --data-dir <NEW_DIR> --out-dir runs/finals_day/batch_v1 --tta none --skip-montages
```
*(Do **NOT** use `--tta flip8` on `N > 25`; `flip8` multiplies inference ~8x and will blow the 3 h budget.)*

---

## 2. What to Inspect Immediately After `batch_run.py` (~5 minutes)
1. Open `runs/finals_day/batch_v1/dataset_report.md`:
   - Read **Cases Processed**, **Verdicts (`OK / REVIEW / REJECT`)**, and **Routes Used (`ens3 / ens4 / robust_r1_r2`)**.
   - Read the **Dataset Problem Histogram** (`swaps_fixed`, `orient_fixed`, `misalign_fixed`, `missing_any_seq`, `bias_fail`, `motion_ghost_fail`, `blur_or_lowres_fail`, `skull_residue_fail`, `ood_flagged`).
   - Read **What Is Wrong With This Dataset and Why (Medical Reasoning)**.
2. Open `runs/finals_day/batch_v1/review_list.csv`:
   - Ordered strictly by severity (`ERROR` -> `REJECT` -> `REVIEW`, highest OOD / triage FAIL counts first).
   - Launch offline Streamlit inspector if judging/visualizing worst cases:
     ```powershell
     streamlit run app/app.py
     ```
     Use **Custom Folder Path** to walk through the top `REJECT`/`REVIEW` case interactively (Stages 1–10 + radiologist checklist).

---

## 3. Decision Point: Adapt (`src/adapt.py`) vs Keep Frozen Router (`Minutes 60–110`)

| Condition Observed in `dataset_report.md` | Labels Available? | Action |
|---|---|---|
| Only geometric/metadata issues (`swaps_fixed`, `orient_fixed`, `misalign_fixed`) and most post-repair checks are `OK` | Yes / No | **Do NOT adapt.** `repair.py` + `router v2` already fixes them cleanly (mock rehearsal: 100% repair recall, `+14` to `+51` pts over baseline). |
| Missing sequences (`T1c` or `FLAIR` absent) only, clean contrast on remaining modalities | No | **Do NOT adapt.** `router v2` already switches to `robust_r1_r2` (`+23.6` pts on missing T1c vs baseline). |
| Systematic domain shift (`bias_fail`, `motion_ghost_fail`, `blur_or_lowres_fail`, `ood_flagged`, or pervasive missing T1c >= 20%) | **No** | **Cannot adapt.** Flag severity in `review_list.csv`, keep `router v2` (or serve standalone `robust1_ema` if heavy motion+blur dominates over `ens4`), and document clinical limitations. |
| Systematic domain shift (>= 20% affected) OR target-domain protocol shift | **Yes** | **ADAPT (`norm_decoder`, 15 min)!** Hold out a stratified eval split if measuring local gain, run `src/adapt.py` on the adaptation set, verify `best_wise_val_total > zero_shot_val.total`, then re-run predictions standalone with `adapted/best.pt`. |

### Adaptation & Re-Inference Commands (if Triggered, ~25–30 min total)
```powershell
python src/adapt.py --cases-dir <ADAPT_CASES_DIR> --init runs/robust1/best_ema.pt --out-dir runs/finals_day/adapt_15m --strategy norm_decoder --minutes 15 --l2sp-lambda 1e-3 --replay-ratio 0.25
```
Verify in `runs/finals_day/adapt_15m/adapt_summary.json`:
- `peak_vram_mb < 3300` (measured `2750 MB` in rehearsal)
- Check `wise_ft_table` (`best_wise_val_total` vs `zero_shot_val.total`).

Re-infer **standalone** with `--ckpts runs/finals_day/adapt_15m/best.pt` (do **not** mix into un-adapted `ens3`/`ens4`, which diluted adaptation gains in our shift tests):
```powershell
python src/batch_run.py --data-dir <NEW_DIR> --out-dir runs/finals_day/batch_adapted --ckpts runs/finals_day/adapt_15m/best.pt --tta none
```

*(Quick 10-case `big+gc` baseline comparison for slides if labelled & not run earlier:)*
```powershell
python src/batch_run.py --data-dir <NEW_DIR> --out-dir runs/finals_day/baseline_10 --limit 10 --labels --compare-baseline --tta none --skip-montages
```

---

## 4. Resume & Failure Recovery Rules
- Every `batch_run.py` call supports automatic **resume**: re-running the exact `--out-dir` skips cases that already have `cases/<id>/report.json` + `preds/<id>.nii.gz`.
- Corrupt individual NIfTIs are logged to `cases/<id>/error.txt` and `summary.csv` (`status=error`, `verdict=ERROR`) without halting the batch.
- Final deliverables live in `<out-dir>/preds/<id>.nii.gz`, `summary.csv`, `review_list.csv`, and `dataset_report.md`.

---

## 5. Measured Timeline & Extrapolation (RTX 2050 4 GB, `tta=none`)

| Workload / Stage | Measured / Projected Wall Time | Notes |
|---|---|---|
| Offline env check (`env_check.py`) | `43 s` | Verifies GPU, 9 packages, 11 SHA-256 hashes |
| Model load (`load_model`) | `0.95s` (`gc`) – `3.15s` (`big`) | `robust1=2.27s`, `robust2=2.37s` |
| `40` cases (`batch_run`, routed `v2`, montages + `--compare-baseline`) | `63.5–64.1 min` (`mean 94.9s`, `max 177.3s`) | `infer=26.7s`, `repair=11.3s`, remainder baseline+montage+I/O |
| `batch_run` (`router v2`, **no baseline**, `--skip-montages`) | `~50–60 s/case` (`299.9s` on 5-case sample) | `ens3 ~41–54s`, `robust_r1_r2 ~30s`, `ens4 ~68–105s` |
| `batch_run` (`robust1` standalone, with montages) | `30.8 s/case` (`655s` on 20 cases) | `repair=10.0s`, `infer=6.2s`, `best.pt` adapted = `29.7 s/case` |
| `adapt.py` (`norm_decoder`, 20 cases, `--minutes 15`) | `16.8 min` (`1005.5 s`) | `prep=201s`, `train=662s` (139 steps), WiSE-FT `143s`, VRAM `2750 MB` |
| **Extrapolated `40` cases (full day: batch + 15m adapt + re-infer)** | **`~75 min` (`1.25 h`)** | Routed batch `~37m` + adapt `~17m` + standalone re-infer `~20m` |
| **Extrapolated `60` cases (full day)** | **`~105 min` (`1.75 h`)** | Routed batch `~55m` + adapt `~17m` + standalone re-infer `~31m` |
| **Extrapolated `100` cases (`--skip-montages`)** | **`~140–160 min` (`2.3–2.7 h`)** | Routed batch `~85m` + adapt `~17m` + standalone re-infer (`--skip-montages`) `~40m` |

---

## 6. What to Put in Finals Slides ("Best Diagnostic Reasoning" Prize)
1. **System Architecture Slide**: `env_check` -> `repair` (48-orient + LR classifier + sequence Hungarian unswap + NMI rigid registration) -> `triage2` -> `router v2` (`ens3` clean / `ens4` artefact FAIL / `robust_r1_r2` missing sequence) -> `guard` (route-calibrated OOD + informational missing-seq OOD + disagreement + plausibility -> `OK/REVIEW/REJECT` + per-region reliability).
2. **Dataset Diagnosis Slide**: Embed Problem Histogram table + top-3 medical reasoning paragraphs directly from `dataset_report.md` and severity ranking from `review_list.csv`.
3. **Quantitative Safeguard Impact Slide**: Baseline (`big+gc`) vs `run_case2` (`mock_finals` rehearsal: `62.96 -> 73.12`, **`+10.16` pts** overall; flips `+51.2`, missing T1c `+23.6`, swaps `+19.7`, misalign `+13.9`), plus 100% geometric repair recall (`9/9`).
4. **Honest Limitations Slide**: State clearly what can slip through — subtle blur below extreme z-threshold (`sigma=2.4` on `R2-0380`) and small synthetic non-glioma focal lesions (`12mm` T1c ring on `R2-0036`) — plus visual `montage.png` / Streamlit Stage 1–10 walkthroughs for top `REJECT` cases.
