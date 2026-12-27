"""Label <-> region conversion utilities for BraTS/IITM glioma segmentation."""

from __future__ import annotations

from typing import Union

import numpy as np
import torch

ArrayOrTensor = Union[np.ndarray, torch.Tensor]


def labels_to_regions(seg: ArrayOrTensor) -> ArrayOrTensor:
    """Convert integer label map in {0,1,2,3} to 3-channel float32 regions [WT, TC, ET].

    Supports spatial [D, H, W] -> [3, D, H, W] and batched [B, D, H, W] -> [B, 3, D, H, W].
    WT = {1, 2, 3} (seg > 0), TC = {1, 3}, ET = {3}.
    """
    if isinstance(seg, torch.Tensor):
        if seg.ndim not in (3, 4):
            raise ValueError(f"Expected 3D or 4D tensor, got shape {tuple(seg.shape)}")
        if seg.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError(f"Expected integer label tensor, got {seg.dtype}")
        uniq_ok = torch.all((seg >= 0) & (seg <= 3))
        assert bool(uniq_ok.item()), "seg contains labels outside {0, 1, 2, 3}"
        wt = seg > 0
        tc = (seg == 1) | (seg == 3)
        et = seg == 3
        ch_dim = 0 if seg.ndim == 3 else 1
        return torch.stack([wt, tc, et], dim=ch_dim).to(dtype=torch.float32)

    if isinstance(seg, np.ndarray):
        if seg.ndim not in (3, 4):
            raise ValueError(f"Expected 3D or 4D ndarray, got shape {seg.shape}")
        if not np.issubdtype(seg.dtype, np.integer):
            raise TypeError(f"Expected integer label ndarray, got {seg.dtype}")
        assert np.all((seg >= 0) & (seg <= 3)), "seg contains labels outside {0, 1, 2, 3}"
        wt = seg > 0
        tc = (seg == 1) | (seg == 3)
        et = seg == 3
        ch_axis = 0 if seg.ndim == 3 else 1
        return np.stack([wt, tc, et], axis=ch_axis).astype(np.float32)

    raise TypeError(f"Unsupported type for seg: {type(seg).__name__}")


def regions_to_labels(prob_or_bool: ArrayOrTensor, thr: float = 0.5) -> ArrayOrTensor:
    """Convert [3, ...] or [B, 3, ...] region probabilities/booleans to uint8 labels {0,1,2,3}.

    Enforces hierarchy ET subset TC subset WT:
      wt = ch0 > thr
      tc = (ch1 > thr) & wt
      et = (ch2 > thr) & tc
      label = 0; label[wt] = 2; label[tc] = 1; label[et] = 3.
    """
    if isinstance(prob_or_bool, torch.Tensor):
        if prob_or_bool.ndim not in (4, 5):
            raise ValueError(f"Expected 4D [3,D,H,W] or 5D [B,3,D,H,W] tensor, got {tuple(prob_or_bool.shape)}")
        ch_dim = 0 if prob_or_bool.ndim == 4 else 1
        if prob_or_bool.shape[ch_dim] != 3:
            raise ValueError(f"Expected 3 region channels at dim {ch_dim}, got {prob_or_bool.shape[ch_dim]}")
        if ch_dim == 0:
            ch0, ch1, ch2 = prob_or_bool[0], prob_or_bool[1], prob_or_bool[2]
        else:
            ch0, ch1, ch2 = prob_or_bool[:, 0], prob_or_bool[:, 1], prob_or_bool[:, 2]

        wt = ch0 > thr
        tc = (ch1 > thr) & wt
        et = (ch2 > thr) & tc
        label = torch.zeros_like(wt, dtype=torch.uint8)
        label[wt] = 2
        label[tc] = 1
        label[et] = 3
        return label

    if isinstance(prob_or_bool, np.ndarray):
        if prob_or_bool.ndim not in (4, 5):
            raise ValueError(f"Expected 4D [3,D,H,W] or 5D [B,3,D,H,W] ndarray, got {prob_or_bool.shape}")
        ch_axis = 0 if prob_or_bool.ndim == 4 else 1
        if prob_or_bool.shape[ch_axis] != 3:
            raise ValueError(f"Expected 3 region channels at axis {ch_axis}, got {prob_or_bool.shape[ch_axis]}")
        if ch_axis == 0:
            ch0, ch1, ch2 = prob_or_bool[0], prob_or_bool[1], prob_or_bool[2]
        else:
            ch0, ch1, ch2 = prob_or_bool[:, 0], prob_or_bool[:, 1], prob_or_bool[:, 2]

        wt = ch0 > thr
        tc = (ch1 > thr) & wt
        et = (ch2 > thr) & tc
        label = np.zeros(wt.shape, dtype=np.uint8)
        label[wt] = 2
        label[tc] = 1
        label[et] = 3
        return label

    raise TypeError(f"Unsupported type for prob_or_bool: {type(prob_or_bool).__name__}")
