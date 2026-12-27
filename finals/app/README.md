# IITM Glioma QA & Adaptive Segmentation Web App

Fully offline Streamlit + Plotly walkthrough application for the IITM "Pixels to Prognosis" Finals demo (no internet, no CDN, no external weights).

## Launch Command

From the repository root (`D:\IITM`):

```powershell
streamlit run app/app.py
```

Or bind explicitly to headless localhost port 8501:

```powershell
streamlit run app/app.py --server.headless true --server.port 8501
```

## Expected Start-Up & Run Times

- **App start-up time:** ~4–6 s (loads bundled UI assets cleanly offline).
- **Precomputed cases (`app/precompute_cache/`):** `< 0.2 s` per case/condition switch (instant).
- **Live on-demand runs (`tta=none`, RTX 2050 4 GB):** ~20–45 s end-to-end (models loaded and freed sequentially, peak VRAM < 3 GB).

## Precomputing Cache (Optional)

Precompute 5 stratified validation cases across clean + 6 headline corruptions (`drop_t1c`, `drop_t2f`, `motion_ghost2_mod`, `swap_t1n_t2w`, `flip_ap`, `misalign_mod`):

```powershell
python app/precompute.py --n-cases 5
```

To precompute all 69 validation cases (optional):

```powershell
python app/precompute.py --all-val
```
