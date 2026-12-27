"""Region-based multi-scale Dice + BCE loss for 3D glioma segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

REGION_NAMES = ("WT", "TC", "ET")


class RegionLoss(nn.Module):
    """Multi-scale soft Dice + BCE loss over hierarchical regions (WT, TC, ET)."""

    def __init__(
        self,
        region_weights: tuple[float, float, float] = (1.0, 1.0, 1.5),
        ds_weights: tuple[float, ...] = (1.0, 0.5, 0.25),
        smooth: float = 1e-5,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        sample_dice_weight: float = 0.0,
        sample_smooth: float = 1.0,
    ) -> None:
        super().__init__()
        if len(region_weights) != 3:
            raise ValueError(f"Expected 3 region weights (WT, TC, ET), got {region_weights}")
        if not (0.0 <= float(sample_dice_weight) <= 1.0):
            raise ValueError(f"sample_dice_weight must be in [0, 1], got {sample_dice_weight}")
        self.region_weights = tuple(float(w) for w in region_weights)
        self.ds_weights = tuple(float(w) for w in ds_weights)
        self.smooth = float(smooth)
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.sample_dice_weight = float(sample_dice_weight)
        self.sample_smooth = float(sample_smooth)

    def forward(
        self,
        outputs: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
        target_regions: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if isinstance(outputs, torch.Tensor):
            scale_outputs = [outputs]
        elif isinstance(outputs, (list, tuple)):
            scale_outputs = list(outputs)
        else:
            raise TypeError(f"Unsupported outputs type: {type(outputs).__name__}")

        if len(scale_outputs) == 0:
            raise ValueError("outputs list must be non-empty")
        if len(scale_outputs) > len(self.ds_weights):
            raise ValueError(
                f"Got {len(scale_outputs)} output scales, but only {len(self.ds_weights)} ds_weights"
            )

        target_f = target_regions.float()
        if target_f.ndim != 5 or target_f.shape[1] != 3:
            raise ValueError(f"Expected target_regions [B, 3, D, H, W], got {tuple(target_f.shape)}")

        w_sum = sum(self.region_weights)
        total_loss = target_f.new_zeros((), dtype=torch.float32)
        ds_sum = sum(self.ds_weights[: len(scale_outputs)])
        full_res_dice: dict[str, float] = {}

        for s_idx, raw_logits in enumerate(scale_outputs):
            logits = raw_logits.float()
            if logits.shape[2:] != target_f.shape[2:]:
                tgt = F.interpolate(target_f, size=logits.shape[2:], mode="nearest")
            else:
                tgt = target_f

            probs = torch.sigmoid(logits)
            scale_loss = logits.new_zeros((), dtype=torch.float32)

            for r_idx, r_name in enumerate(REGION_NAMES):
                p_r = probs[:, r_idx]
                t_r = tgt[:, r_idx]
                inter = (p_r * t_r).sum()
                denom = p_r.sum() + t_r.sum()
                dice_r = (2.0 * inter + self.smooth) / (denom + self.smooth)
                dice_loss_r = 1.0 - dice_r
                if self.sample_dice_weight > 0.0:
                    inter_s = (p_r * t_r).sum(dim=(1, 2, 3))
                    denom_s = p_r.sum(dim=(1, 2, 3)) + t_r.sum(dim=(1, 2, 3))
                    dice_s = ((2.0 * inter_s + self.sample_smooth) / (denom_s + self.sample_smooth)).mean()
                    dice_loss_r = (
                        (1.0 - self.sample_dice_weight) * dice_loss_r
                        + self.sample_dice_weight * (1.0 - dice_s)
                    )
                bce_r = F.binary_cross_entropy_with_logits(logits[:, r_idx], t_r, reduction="mean")

                region_term = self.dice_weight * dice_loss_r + self.bce_weight * bce_r
                scale_loss = scale_loss + self.region_weights[r_idx] * region_term

                if s_idx == 0:
                    full_res_dice[f"dice_{r_name}"] = float(dice_r.detach().item())

            scale_loss = scale_loss / w_sum
            total_loss = total_loss + self.ds_weights[s_idx] * scale_loss

        total_loss = total_loss / ds_sum
        return total_loss, full_res_dice
