"""Hook-based deepest-encoder embedding extraction and feature-space OOD detection."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.infer import (  # noqa: E402
    _FLIP_COMBOS,
    _axis_starts,
    _gaussian_window_3d,
    _prepare_model_inputs,
)
from src.model import crop_back, pad_to_multiple  # noqa: E402


def get_deepest_encoder_module(model: torch.nn.Module) -> torch.nn.Module:
    """Return the deepest encoder stage module for ResUNet3D, ResUNetGC, ConvNeXtUNet3D, or SegResNetB."""
    for attr in ("enc4", "enc3"):
        mod = getattr(model, attr, None)
        if isinstance(mod, torch.nn.Module):
            return mod
    raise ValueError(f"Could not locate deepest encoder stage (enc4/enc3) on {type(model).__name__}")


def _pool_activation_with_wt_mask(
    act: torch.Tensor,
    wt_mask_orig: np.ndarray | None,
    orig_spatial: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Pool [C, D', H', W'] encoder activations globally and inside dilated WT mask."""
    # act is [1, C, d_e, h_e, w_e] on CPU float32
    a = act[0]  # [C, d_e, h_e, w_e]
    emb_global = a.mean(dim=(1, 2, 3)).numpy().astype(np.float32)
    if wt_mask_orig is None or not np.any(wt_mask_orig):
        return emb_global, emb_global.copy()

    # Crop-dilate WT mask by 8 voxels, align to padded spatial dims, then pool to encoder grid
    wt_dil = ndimage.binary_dilation(wt_mask_orig, iterations=8)
    d_o, h_o, w_o = orig_spatial
    # Encoder grid corresponds to pad_to_multiple(16) size; compute downsampled binary weights via adaptive max pool
    d_pad = ((d_o + 15) // 16) * 16
    h_pad = ((h_o + 15) // 16) * 16
    w_pad = ((w_o + 15) // 16) * 16

    m_t = torch.zeros((1, 1, d_pad, h_pad, w_pad), dtype=torch.float32)
    m_t[0, 0, :d_o, :h_o, :w_o] = torch.from_numpy(wt_dil.astype(np.float32))
    enc_grid = a.shape[1:]
    m_enc = F.adaptive_max_pool3d(m_t, output_size=enc_grid)[0, 0] > 0.0  # [d_e, h_e, w_e]
    n_pos = int(m_enc.sum().item())
    if n_pos == 0:
        return emb_global, emb_global.copy()
    emb_tumour = a[:, m_enc].mean(dim=1).numpy().astype(np.float32)
    return emb_global, emb_tumour


def _predict_whole_with_hook(
    model: torch.nn.Module,
    image: np.ndarray,
    tta: str,
    amp: bool,
    dev: torch.device,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    use_amp = bool(amp and dev.type == "cuda")
    model.eval()

    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0).to(dev)
    x = _prepare_model_inputs(model, x, avail=avail)
    x_pad, orig_spatial = pad_to_multiple(x, 16)

    captured: list[torch.Tensor] = []
    enc_mod = get_deepest_encoder_module(model)

    def _hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        # Capture only unflipped pass (first pass of TTA) as [1, C, d_e, h_e, w_e] on CPU float32
        if len(captured) == 0:
            captured.append(out.detach().float().cpu())

    handle = enc_mod.register_forward_hook(_hook)
    try:
        dev_type = x_pad.device.type
        if tta == "none":
            with torch.no_grad():
                with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                    logits = model(x_pad)
                probs_pad = torch.sigmoid(logits.float())
        elif tta == "flip8":
            probs_acc: torch.Tensor | None = None
            with torch.no_grad():
                for fx, fy, fz in _FLIP_COMBOS:
                    dims = [ax for ax, flag in zip((2, 3, 4), (fx, fy, fz)) if flag]
                    x_in = torch.flip(x_pad, dims=dims) if dims else x_pad
                    with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                        logits = model(x_in)
                    p = torch.sigmoid(logits.float())
                    if dims:
                        p = torch.flip(p, dims=dims)
                    probs_acc = p if probs_acc is None else (probs_acc + p)
            assert probs_acc is not None
            probs_pad = probs_acc / 8.0
        else:
            raise ValueError(f"Unsupported tta='{tta}'")
    finally:
        handle.remove()

    probs_crop = crop_back(probs_pad, orig_spatial)[0].detach().cpu().numpy().astype(np.float16)
    del x, x_pad, probs_pad
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    assert len(captured) == 1, "Forward hook failed to capture deepest encoder activation"
    wt_mask = probs_crop[0] > 0.5
    emb_global, emb_tumour = _pool_activation_with_wt_mask(captured[0], wt_mask, orig_spatial)
    return probs_crop, emb_global, emb_tumour


def _predict_sliding_with_hook(
    model: torch.nn.Module,
    image: np.ndarray,
    patch: tuple[int, int, int],
    overlap: float,
    tta: str,
    amp: bool,
    dev: torch.device,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    use_amp = bool(amp and dev.type == "cuda")
    model.eval()
    orig_d, orig_h, orig_w = image.shape[1:]
    p0, p1, p2 = (int(patch[0]), int(patch[1]), int(patch[2]))

    pad_d = max(0, p0 - orig_d)
    pad_h = max(0, p1 - orig_h)
    pad_w = max(0, p2 - orig_w)
    x_np = np.ascontiguousarray(image, dtype=np.float32)
    if pad_d > 0 or pad_h > 0 or pad_w > 0:
        x_np = np.pad(x_np, ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", value=0.0)

    x_full = torch.from_numpy(x_np).unsqueeze(0).to(dev)
    x_full = _prepare_model_inputs(model, x_full, avail=avail)
    d_pad, h_pad, w_pad = x_full.shape[2:]

    s0_list = _axis_starts(d_pad, p0, overlap)
    s1_list = _axis_starts(h_pad, p1, overlap)
    s2_list = _axis_starts(w_pad, p2, overlap)

    gauss_w = _gaussian_window_3d((p0, p1, p2), dev)[0]
    prob_acc = torch.zeros((3, d_pad, h_pad, w_pad), dtype=torch.float32, device=dev)
    weight_acc = torch.zeros((1, d_pad, h_pad, w_pad), dtype=torch.float32, device=dev)

    enc_mod = get_deepest_encoder_module(model)
    patch_acts: list[tuple[tuple[int, int, int], torch.Tensor]] = []
    cur_start: list[tuple[int, int, int]] = [(0, 0, 0)]
    capture_next = [False]

    def _hook(_mod: torch.nn.Module, _inp: Any, out: torch.Tensor) -> None:
        if capture_next[0]:
            patch_acts.append((cur_start[0], out.detach().float().cpu()))
            capture_next[0] = False

    handle = enc_mod.register_forward_hook(_hook)
    try:
        dev_type = x_full.device.type
        for s0 in s0_list:
            for s1 in s1_list:
                for s2 in s2_list:
                    cur_start[0] = (s0, s1, s2)
                    x_patch = x_full[:, :, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2]
                    x_patch_pad, p_orig_sp = pad_to_multiple(x_patch, 16)
                    if tta == "none":
                        capture_next[0] = True
                        with torch.no_grad():
                            with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                                logits = model(x_patch_pad)
                            p_out = torch.sigmoid(logits.float())
                    elif tta == "flip8":
                        p_acc_p: torch.Tensor | None = None
                        with torch.no_grad():
                            for k_f, (fx, fy, fz) in enumerate(_FLIP_COMBOS):
                                capture_next[0] = (k_f == 0)
                                dims = [ax for ax, flag in zip((2, 3, 4), (fx, fy, fz)) if flag]
                                x_in = torch.flip(x_patch_pad, dims=dims) if dims else x_patch_pad
                                with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                                    logits = model(x_in)
                                pf = torch.sigmoid(logits.float())
                                if dims:
                                    pf = torch.flip(pf, dims=dims)
                                p_acc_p = pf if p_acc_p is None else (p_acc_p + pf)
                        assert p_acc_p is not None
                        p_out = p_acc_p / 8.0
                    else:
                        raise ValueError(f"Unsupported tta='{tta}'")

                    p_out = crop_back(p_out, p_orig_sp)[0]
                    prob_acc[:, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2] += p_out * gauss_w
                    weight_acc[:, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2] += gauss_w
    finally:
        handle.remove()

    probs_avg = (prob_acc / torch.clamp(weight_acc, min=1e-6))[:, :orig_d, :orig_h, :orig_w]
    probs_crop = probs_avg.detach().cpu().numpy().astype(np.float16)

    del x_full, gauss_w, prob_acc, weight_acc, probs_avg
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Pool global and tumour-centered vectors across sliding-window patch activations
    wt_mask_full = probs_crop[0] > 0.5
    wt_dil_full = ndimage.binary_dilation(wt_mask_full, iterations=8) if np.any(wt_mask_full) else None
    glob_vecs: list[np.ndarray] = []
    tum_sum: np.ndarray | None = None
    tum_cnt = 0

    for (s0, s1, s2), act in patch_acts:
        a = act[0]  # [C, d_e, h_e, w_e]
        glob_vecs.append(a.mean(dim=(1, 2, 3)).numpy().astype(np.float32))
        if wt_dil_full is not None:
            e0 = min(orig_d, s0 + p0)
            e1 = min(orig_h, s1 + p1)
            e2 = min(orig_w, s2 + p2)
            if e0 > s0 and e1 > s1 and e2 > s2:
                sub_m = wt_dil_full[s0:e0, s1:e1, s2:e2]
                if np.any(sub_m):
                    m_t = torch.zeros((1, 1, p0, p1, p2), dtype=torch.float32)
                    m_t[0, 0, : e0 - s0, : e1 - s1, : e2 - s2] = torch.from_numpy(sub_m.astype(np.float32))
                    m_enc = F.adaptive_max_pool3d(m_t, output_size=a.shape[1:])[0, 0] > 0.0
                    cnt = int(m_enc.sum().item())
                    if cnt > 0:
                        svec = a[:, m_enc].sum(dim=1).numpy().astype(np.float32)
                        tum_sum = svec if tum_sum is None else (tum_sum + svec)
                        tum_cnt += cnt

    emb_global = np.mean(np.stack(glob_vecs, axis=0), axis=0).astype(np.float32)
    emb_tumour = (tum_sum / float(tum_cnt)).astype(np.float32) if (tum_sum is not None and tum_cnt > 0) else emb_global.copy()
    return probs_crop, emb_global, emb_tumour


def predict_auto_with_embeddings(
    model: torch.nn.Module,
    image: np.ndarray,
    tta: str = "none",
    amp: bool = True,
    device: torch.device | str | None = None,
    patch: tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    force_sliding: bool = False,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run inference with forward hook on deepest encoder stage and return probs + embeddings."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    if force_sliding:
        probs, eg, et = _predict_sliding_with_hook(model, image, patch, overlap, tta, amp, dev, avail)
        return probs, {"emb_global": eg, "emb_tumour": et, "used_sliding": True}
    try:
        probs, eg, et = _predict_whole_with_hook(model, image, tta, amp, dev, avail)
        return probs, {"emb_global": eg, "emb_tumour": et, "used_sliding": False}
    except torch.cuda.OutOfMemoryError:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        probs, eg, et = _predict_sliding_with_hook(model, image, patch, overlap, tta, amp, dev, avail)
        return probs, {"emb_global": eg, "emb_tumour": et, "used_sliding": True}


def _fit_one_space(x_ref: np.ndarray, n_pca: int = 32, k_nn: int = 10) -> dict[str, np.ndarray]:
    """Fit StandardScaler -> PCA(32) -> LedoitWolf precision and L2-normalized kNN bank."""
    scaler = StandardScaler()
    xs = scaler.fit_transform(x_ref.astype(np.float64))
    n_comp = min(int(n_pca), xs.shape[0] - 1, xs.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    zp = pca.fit_transform(xs)
    lw = LedoitWolf(assume_centered=False).fit(zp)

    norms = np.linalg.norm(x_ref, axis=1, keepdims=True)
    x_l2 = (x_ref / np.maximum(norms, 1e-8)).astype(np.float32)

    return {
        "scaler_mean": scaler.mean_.astype(np.float64),
        "scaler_scale": np.where(scaler.scale_ == 0.0, 1.0, scaler.scale_).astype(np.float64),
        "pca_mean": pca.mean_.astype(np.float64),
        "pca_components": pca.components_.astype(np.float64),
        "lw_location": lw.location_.astype(np.float64),
        "lw_precision": lw.precision_.astype(np.float64),
        "knn_bank_l2": x_l2,
        "k_nn": np.array([int(k_nn)], dtype=np.int32),
    }


def _score_one_space(emb: np.ndarray, prefix: str, ref: dict[str, np.ndarray]) -> tuple[float, float]:
    """Compute Mahalanobis distance in PCA(32)-LedoitWolf space and L2 kNN distance."""
    v = np.asarray(emb, dtype=np.float64).ravel()
    vs = (v - ref[f"{prefix}_scaler_mean"]) / ref[f"{prefix}_scaler_scale"]
    vp = (vs - ref[f"{prefix}_pca_mean"]) @ ref[f"{prefix}_pca_components"].T
    diff = vp - ref[f"{prefix}_lw_location"]
    maha = float(np.sqrt(max(float(diff @ ref[f"{prefix}_lw_precision"] @ diff), 0.0)))

    v32 = v.astype(np.float32)
    vn = v32 / max(float(np.linalg.norm(v32)), 1e-8)
    bank = ref[f"{prefix}_knn_bank_l2"]
    dists = np.linalg.norm(bank - vn[None, :], axis=1)
    k = min(int(ref[f"{prefix}_k_nn"][0]), len(dists))
    knn = float(np.mean(np.partition(dists, k - 1)[:k]))
    return maha, knn


def fit_and_save_ood_reference(
    model_name: str,
    case_ids: Sequence[str],
    emb_global: np.ndarray,
    emb_tumour: np.ndarray,
    out_npz: str | Path,
    n_pca: int = 32,
    k_nn: int = 10,
) -> Path:
    """Fit global and tumour-centered OOD references and save compressed .npz (< 5 MB)."""
    assert emb_global.shape[0] == len(case_ids) and emb_tumour.shape[0] == len(case_ids)
    g_dict = _fit_one_space(emb_global, n_pca=n_pca, k_nn=k_nn)
    t_dict = _fit_one_space(emb_tumour, n_pca=n_pca, k_nn=k_nn)

    payload: dict[str, Any] = {
        "model_name": np.array([str(model_name)]),
        "ref_case_ids": np.array(list(case_ids)),
    }
    for k, val in g_dict.items():
        payload[f"g_{k}"] = val
    for k, val in t_dict.items():
        payload[f"t_{k}"] = val

    out_path = Path(out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    sz_mb = out_path.stat().st_size / (1024 ** 2)
    assert sz_mb < 5.0, f"OOD reference {out_path} exceeded 5 MB: {sz_mb:.2f} MB"
    return out_path


def load_ood_reference(ref_path: str | Path) -> dict[str, np.ndarray]:
    """Load OOD reference .npz dict into memory."""
    with np.load(ref_path, allow_pickle=False) as zf:
        return {k: zf[k] for k in zf.files}


def score_ood_embeddings(
    emb_global: np.ndarray,
    emb_tumour: np.ndarray,
    ref: dict[str, np.ndarray],
) -> dict[str, float]:
    """Score global and tumour-centered OOD distances against loaded reference."""
    mg, kg = _score_one_space(emb_global, "g", ref)
    mt, kt = _score_one_space(emb_tumour, "t", ref)
    return {
        "maha_global": mg,
        "knn_global": kg,
        "maha_tumour": mt,
        "knn_tumour": kt,
    }
