"""Inference utilities for 3D glioma segmentation (whole-volume, flip8 TTA, sliding fallback)."""

from __future__ import annotations

import itertools
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.gpu_aug import build_input_channels_torch  # noqa: E402
from src.model import crop_back, pad_to_multiple  # noqa: E402
from src.model_b import model_factory  # noqa: E402

_FLIP_COMBOS = tuple(itertools.product((False, True), repeat=3))


def inspect_checkpoint(ckpt_path: str | Path) -> dict[str, Any]:
    """Load checkpoint on CPU and detect format ('full_checkpoint' or 'weights_only')."""
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
        cfg = obj.get("config") if isinstance(obj.get("config"), dict) else {}
        ckpt_arch = obj.get("arch") if obj.get("arch") is not None else cfg.get("arch")
        ckpt_base = obj.get("base") if obj.get("base") is not None else cfg.get("base")
        ckpt_in_ch = obj.get("in_ch") if obj.get("in_ch") is not None else cfg.get("in_ch")
        ckpt_extra = (
            obj.get("extra_channels")
            if obj.get("extra_channels") is not None
            else cfg.get("extra_channels")
        )
        ckpt_avail = (
            obj.get("avail_channels")
            if obj.get("avail_channels") is not None
            else cfg.get("avail_channels")
        )
        fmt = "full_checkpoint" if "optimizer" in obj else "weights_with_config"
        return {
            "format": fmt,
            "state_dict": obj["model"],
            "iteration": obj.get("iteration"),
            "best_score": obj.get("best_score"),
            "arch": ckpt_arch,
            "base": int(ckpt_base) if ckpt_base is not None else None,
            "in_ch": int(ckpt_in_ch) if ckpt_in_ch is not None else None,
            "extra_channels": bool(ckpt_extra) if ckpt_extra is not None else None,
            "avail_channels": bool(ckpt_avail) if ckpt_avail is not None else None,
            "config": obj.get("config"),
        }
    if isinstance(obj, dict):
        return {
            "format": "weights_only",
            "state_dict": obj,
            "iteration": None,
            "best_score": None,
            "arch": None,
            "base": None,
            "in_ch": None,
            "extra_channels": None,
            "avail_channels": None,
            "config": None,
        }
    raise TypeError(f"Unsupported checkpoint object type: {type(obj).__name__}")


def load_model(
    ckpt_path: str | Path,
    device: torch.device | str,
    arch: str | None = None,
    base: int | None = None,
    extra_channels: bool | None = None,
    avail_channels: bool | None = None,
) -> torch.nn.Module:
    """Load model in eval mode with strict=True, rebuilding arch/base/in_ch from ckpt config."""
    dev = torch.device(device)
    info = inspect_checkpoint(ckpt_path)
    fmt = info["format"]
    ckpt_name = Path(ckpt_path).name

    ckpt_arch = info.get("arch")
    ckpt_base = info.get("base")
    ckpt_in_ch = info.get("in_ch")
    ckpt_extra = info.get("extra_channels")
    ckpt_avail = info.get("avail_channels")

    eff_arch = ckpt_arch or "resunet" if arch is None else arch
    if ckpt_arch is not None and arch is not None and ckpt_arch != arch:
        raise ValueError(f"Checkpoint '{ckpt_name}' has arch='{ckpt_arch}', requested '{arch}'")

    eff_base = int(ckpt_base) if (base is None and ckpt_base is not None) else (16 if base is None else int(base))
    if ckpt_base is not None and base is not None and int(ckpt_base) != int(base):
        raise ValueError(f"Checkpoint '{ckpt_name}' has base={ckpt_base}, requested base={base}")

    if extra_channels is None:
        if ckpt_extra is not None:
            eff_extra = bool(ckpt_extra)
        elif ckpt_in_ch is not None:
            eff_extra = int(ckpt_in_ch) in (6, 10)
        else:
            eff_extra = False
    else:
        eff_extra = bool(extra_channels)
        if ckpt_extra is not None and bool(ckpt_extra) != eff_extra:
            raise ValueError(
                f"Checkpoint '{ckpt_name}' has extra_channels={ckpt_extra}, requested {eff_extra}"
            )

    if avail_channels is None:
        if ckpt_avail is not None:
            eff_avail = bool(ckpt_avail)
        elif ckpt_in_ch is not None:
            eff_avail = int(ckpt_in_ch) in (8, 10)
        else:
            eff_avail = False
    else:
        eff_avail = bool(avail_channels)
        if ckpt_avail is not None and bool(ckpt_avail) != eff_avail:
            raise ValueError(
                f"Checkpoint '{ckpt_name}' has avail_channels={ckpt_avail}, requested {eff_avail}"
            )

    eff_in_ch = 4 + (2 if eff_extra else 0) + (4 if eff_avail else 0)
    if ckpt_in_ch is not None and int(ckpt_in_ch) != eff_in_ch:
        raise ValueError(f"Checkpoint '{ckpt_name}' has in_ch={ckpt_in_ch}, resolved in_ch={eff_in_ch}")

    print(
        f"load_model: detected {fmt} in '{ckpt_name}' "
        f"(arch={eff_arch}, base={eff_base}, in_ch={eff_in_ch}, extra_channels={eff_extra}, "
        f"avail_channels={eff_avail}, iteration={info['iteration']})",
        flush=True,
    )

    model = model_factory(
        arch=eff_arch,
        in_ch=eff_in_ch,
        out_ch=3,
        base=eff_base,
        deep_supervision=True,
        use_checkpoint=False,
    )
    model.load_state_dict(info["state_dict"], strict=True)
    model.extra_channels = eff_extra  # type: ignore[attr-defined]
    model.avail_channels = eff_avail  # type: ignore[attr-defined]
    model.to(dev)
    model.eval()
    return model


def _prepare_model_inputs(
    model: torch.nn.Module,
    x_raw: torch.Tensor,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None = None,
) -> torch.Tensor:
    """Append extra/availability channels using the shared builder matching model.in_ch."""
    in_ch = int(getattr(model, "in_ch", 4))
    extra = bool(getattr(model, "extra_channels", in_ch in (6, 10)))
    avail_flag = bool(getattr(model, "avail_channels", in_ch in (8, 10)))
    return build_input_channels_torch(
        x_raw,
        extra_channels=extra,
        avail_channels=avail_flag,
        avail_mask=avail,
    )


def _forward_tta_tensor(
    model: torch.nn.Module,
    x_pad: torch.Tensor,
    tta: str,
    use_amp: bool,
) -> torch.Tensor:
    """Run eval forward pass on 16-divisible [1,4,D',H',W'] with optional flip8 TTA."""
    dev_type = x_pad.device.type
    if tta == "none":
        with torch.no_grad():
            with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                logits = model(x_pad)
            assert isinstance(logits, torch.Tensor), "Model must return a single tensor in eval mode"
            return torch.sigmoid(logits.float())

    if tta == "flip8":
        probs_acc: torch.Tensor | None = None
        with torch.no_grad():
            for fx, fy, fz in _FLIP_COMBOS:
                dims = [ax for ax, flag in zip((2, 3, 4), (fx, fy, fz)) if flag]
                x_in = torch.flip(x_pad, dims=dims) if dims else x_pad
                with torch.autocast(device_type=dev_type, dtype=torch.float16, enabled=use_amp):
                    logits = model(x_in)
                assert isinstance(logits, torch.Tensor), "Model must return a single tensor in eval mode"
                p = torch.sigmoid(logits.float())
                if dims:
                    p = torch.flip(p, dims=dims)
                probs_acc = p if probs_acc is None else (probs_acc + p)
        assert probs_acc is not None
        return probs_acc / 8.0

    raise ValueError(f"Unsupported tta='{tta}'; expected 'none' or 'flip8'")


def predict_probs(
    model: torch.nn.Module,
    image: np.ndarray,
    tta: str = "none",
    amp: bool = True,
    device: torch.device | str | None = None,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Whole-volume inference returning float16 sigmoid probabilities [3, D, H, W]."""
    assert image.ndim == 4 and image.shape[0] == 4, f"Expected [4,D,H,W], got {image.shape}"
    dev = torch.device(device) if device is not None else next(model.parameters()).device
    use_amp = bool(amp and dev.type == "cuda")
    model.eval()

    x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0).to(dev)
    x = _prepare_model_inputs(model, x, avail=avail)
    x_pad, orig_spatial = pad_to_multiple(x, 16)
    probs_pad = _forward_tta_tensor(model, x_pad, tta=tta, use_amp=use_amp)
    probs_crop = crop_back(probs_pad, orig_spatial)[0]
    out = probs_crop.detach().cpu().numpy().astype(np.float16)

    del x, x_pad, probs_pad, probs_crop
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    assert out.shape == (3, *image.shape[1:]) and out.dtype == np.float16
    return out


def _gaussian_window_3d(patch: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    """Create 3D Gaussian importance window with sigma = patch / 8."""
    axes_1d = []
    for p in patch:
        coords = np.arange(p, dtype=np.float32) - (p - 1) / 2.0
        sigma = max(p / 8.0, 1e-3)
        g = np.exp(-0.5 * (coords / sigma) ** 2)
        axes_1d.append(g)
    w = axes_1d[0][:, None, None] * axes_1d[1][None, :, None] * axes_1d[2][None, None, :]
    w = w / float(w.max())
    w = np.maximum(w, 1e-4).astype(np.float32)
    return torch.from_numpy(w).to(device=device).view(1, 1, *patch)


def _axis_starts(dim: int, patch_dim: int, overlap: float) -> list[int]:
    """Compute sliding-window start positions along one axis guaranteeing full coverage."""
    if dim <= patch_dim:
        return [0]
    step = max(1, int(round(patch_dim * (1.0 - overlap))))
    starts = list(range(0, dim - patch_dim + 1, step))
    if starts[-1] != dim - patch_dim:
        starts.append(dim - patch_dim)
    return starts


def predict_probs_sliding(
    model: torch.nn.Module,
    image: np.ndarray,
    patch: tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    tta: str = "none",
    amp: bool = True,
    device: torch.device | str | None = None,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Gaussian-weighted sliding-window inference returning float16 probabilities [3, D, H, W]."""
    assert image.ndim == 4 and image.shape[0] == 4, f"Expected [4,D,H,W], got {image.shape}"
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    dev = torch.device(device) if device is not None else next(model.parameters()).device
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

    gauss_w = _gaussian_window_3d((p0, p1, p2), dev)[0]  # [1, p0, p1, p2]
    prob_acc = torch.zeros((3, d_pad, h_pad, w_pad), dtype=torch.float32, device=dev)
    weight_acc = torch.zeros((1, d_pad, h_pad, w_pad), dtype=torch.float32, device=dev)

    for s0 in s0_list:
        for s1 in s1_list:
            for s2 in s2_list:
                x_patch = x_full[:, :, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2]
                x_patch_pad, p_orig_sp = pad_to_multiple(x_patch, 16)
                p_out = _forward_tta_tensor(model, x_patch_pad, tta=tta, use_amp=use_amp)
                p_out = crop_back(p_out, p_orig_sp)[0]  # [3, p0, p1, p2]

                prob_acc[:, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2] += p_out * gauss_w
                weight_acc[:, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2] += gauss_w

    probs_avg = (prob_acc / torch.clamp(weight_acc, min=1e-6))[:, :orig_d, :orig_h, :orig_w]
    out = probs_avg.detach().cpu().numpy().astype(np.float16)

    del x_full, gauss_w, prob_acc, weight_acc, probs_avg
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    assert out.shape == (3, orig_d, orig_h, orig_w) and out.dtype == np.float16
    return out


def predict_auto(
    model: torch.nn.Module,
    image: np.ndarray,
    tta: str = "none",
    amp: bool = True,
    device: torch.device | str | None = None,
    patch: tuple[int, int, int] = (128, 128, 128),
    overlap: float = 0.5,
    force_sliding: bool = False,
    return_used_sliding: bool = False,
    avail: Sequence[float | bool] | np.ndarray | torch.Tensor | None = None,
) -> np.ndarray | tuple[np.ndarray, bool]:
    """Try whole-volume predict_probs; on CUDA OOM empty cache and fall back to sliding window."""
    dev = torch.device(device) if device is not None else next(model.parameters()).device

    if force_sliding:
        probs = predict_probs_sliding(
            model, image, patch=patch, overlap=overlap, tta=tta, amp=amp, device=dev, avail=avail
        )
        return (probs, True) if return_used_sliding else probs

    try:
        probs = predict_probs(model, image, tta=tta, amp=amp, device=dev, avail=avail)
        return (probs, False) if return_used_sliding else probs
    except torch.cuda.OutOfMemoryError:
        print(
            f"FALLBACK: whole-volume predict_probs hit CUDA OOM for shape {image.shape} "
            f"(tta={tta}); emptying cache and falling back to sliding window {patch}.",
            flush=True,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        probs = predict_probs_sliding(
            model, image, patch=patch, overlap=overlap, tta=tta, amp=amp, device=dev, avail=avail
        )
        return (probs, True) if return_used_sliding else probs
