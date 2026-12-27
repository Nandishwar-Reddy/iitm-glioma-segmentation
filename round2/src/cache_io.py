"""Fast, bit-exact loader for packed glioma MRI cache."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def encode_float16_planes(image: np.ndarray) -> np.ndarray:
    """Split a float16 array into (high_byte, low_byte) uint8 planes on a new leading axis."""
    if image.dtype != np.float16:
        raise TypeError(f"Expected float16 image, got {image.dtype}")
    u16 = image.view(np.uint16)
    hi = ((u16 >> 8) & 0xFF).astype(np.uint8)
    lo = (u16 & 0xFF).astype(np.uint8)
    return np.stack([hi, lo], axis=0)


def decode_float16_planes(planes: np.ndarray) -> np.ndarray:
    """Reconstruct exact float16 array from (2, ...) uint8 high/low byte planes."""
    if planes.dtype != np.uint8 or planes.ndim < 1 or planes.shape[0] != 2:
        raise ValueError(f"Expected uint8 array with shape (2, ...), got {planes.dtype} {planes.shape}")
    u16 = (planes[0].astype(np.uint16) << 8) | planes[1].astype(np.uint16)
    return u16.view(np.float16)


def load_split(pack_root: str | Path) -> dict[str, Any]:
    """Load split_v1.json from pack_root."""
    split_path = Path(pack_root) / "split_v1.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with open(split_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_case(
    pack_root: str | Path,
    case_id: str,
    split: str,
    load_seg: bool = True,
) -> dict[str, Any]:
    """Load one packed case (image, brain, optional seg, meta) and assert shapes/dtypes."""
    if split not in ("train", "test"):
        raise ValueError(f"Invalid split '{split}'; expected 'train' or 'test'")

    root = Path(pack_root)
    npz_path = root / split / f"{case_id}.npz"
    meta_path = root / "meta" / f"{case_id}.json"

    if not npz_path.is_file():
        raise FileNotFoundError(f"Packed case archive not found: {npz_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Case metadata not found: {meta_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    expected_spatial = tuple(int(x) for x in meta["cropped_shape"])
    expected_img_shape = (4, *expected_spatial)

    with np.load(npz_path, allow_pickle=False) as archive:
        if "image_planes" in archive:
            image = decode_float16_planes(archive["image_planes"])
        elif "image" in archive:
            image = archive["image"]
        else:
            raise KeyError(f"{npz_path}: missing 'image' or 'image_planes' key")

        if "brain" not in archive:
            raise KeyError(f"{npz_path}: missing 'brain' key")
        brain = archive["brain"]

        seg: np.ndarray | None = None
        if load_seg and split == "train":
            if "seg" not in archive:
                raise KeyError(f"{npz_path}: missing 'seg' key for train case")
            seg = archive["seg"]
        elif load_seg and "seg" in archive:
            seg = archive["seg"]

    assert image.dtype == np.float16, f"{case_id}: expected float16 image, got {image.dtype}"
    assert image.shape == expected_img_shape, (
        f"{case_id}: expected image shape {expected_img_shape}, got {image.shape}"
    )
    assert brain.dtype == np.uint8, f"{case_id}: expected uint8 brain, got {brain.dtype}"
    assert brain.shape == expected_spatial, (
        f"{case_id}: expected brain shape {expected_spatial}, got {brain.shape}"
    )
    if seg is not None:
        assert seg.dtype == np.uint8, f"{case_id}: expected uint8 seg, got {seg.dtype}"
        assert seg.shape == expected_spatial, (
            f"{case_id}: expected seg shape {expected_spatial}, got {seg.shape}"
        )

    return {
        "image": image,
        "brain": brain,
        "seg": seg,
        "meta": meta,
    }
