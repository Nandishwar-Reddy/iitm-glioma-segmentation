"""Streaming patch DataLoader and full-case validation dataset for packed MRI cache."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info

from src.cache_io import load_case
from src.regions import labels_to_regions

_STRUCT_26 = np.ones((3, 3, 3), dtype=np.int32)


def _extract_wt_component_coords(seg: np.ndarray) -> list[np.ndarray]:
    """Return global coordinate arrays for each 26-connected GT WT component."""
    wt = seg > 0
    if not np.any(wt):
        return []
    ax0 = np.flatnonzero(wt.any(axis=(1, 2)))
    ax1 = np.flatnonzero(wt.any(axis=(0, 2)))
    ax2 = np.flatnonzero(wt.any(axis=(0, 1)))
    x0, x1 = int(ax0[0]), int(ax0[-1]) + 1
    y0, y1 = int(ax1[0]), int(ax1[-1]) + 1
    z0, z1 = int(ax2[0]), int(ax2[-1]) + 1
    cc, n_cc = ndimage.label(wt[x0:x1, y0:y1, z0:z1], structure=_STRUCT_26)
    if n_cc <= 1:
        return []
    offset = np.array([x0, y0, z0], dtype=np.int64)
    return [np.argwhere(cc == cid_i) + offset for cid_i in range(1, n_cc + 1)]


def patch_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack tensor fields and preserve case_ids as a list of strings."""
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "regions": torch.stack([b["regions"] for b in batch], dim=0),
        "brain": torch.stack([b["brain"] for b in batch], dim=0),
        "case_id": [b["case_id"] for b in batch],
    }


def _pad_to_min_shape(
    image: np.ndarray,
    brain: np.ndarray,
    seg: np.ndarray,
    target_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-pad [4,D,H,W] image, [D,H,W] brain, and [D,H,W] seg if smaller than target_shape."""
    spatial = image.shape[1:]
    pads_spatial: list[tuple[int, int]] = []
    need_pad = False
    for cur, tgt in zip(spatial, target_shape):
        if cur < tgt:
            diff = tgt - cur
            pb = diff // 2
            pa = diff - pb
            pads_spatial.append((pb, pa))
            need_pad = True
        else:
            pads_spatial.append((0, 0))

    if not need_pad:
        return image, brain, seg

    img_pad = np.pad(image, [(0, 0)] + pads_spatial, mode="constant", constant_values=0.0)
    bm_pad = np.pad(brain, pads_spatial, mode="constant", constant_values=False)
    seg_pad = np.pad(seg, pads_spatial, mode="constant", constant_values=0)
    return img_pad, bm_pad, seg_pad


class PatchStream(IterableDataset):
    """Deterministic multi-worker patch streamer amortizing compressed case loads.

    Each worker samples a case with replacement using a worker- and epoch-seeded
    numpy Generator, loads the case once, extracts ``patches_per_load`` 3D patches,
    and discards the case before loading the next.
    """

    def __init__(
        self,
        pack_root: str | Path,
        case_ids: list[str],
        patch_size: tuple[int, int, int] = (128, 128, 128),
        patches_per_load: int = 4,
        fg_probs: tuple[float, float, float] = (0.5, 0.3, 0.2),
        augment: bool = True,
        seed: int = 42,
        epoch_cases: int | None = None,
        comp_fg_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if len(case_ids) == 0:
            raise ValueError("case_ids must be non-empty")
        if len(patch_size) != 3 or any(p <= 0 for p in patch_size):
            raise ValueError(f"Invalid patch_size: {patch_size}")
        if patches_per_load <= 0:
            raise ValueError(f"patches_per_load must be > 0, got {patches_per_load}")
        if not np.isclose(sum(fg_probs), 1.0, atol=1e-5):
            raise ValueError(f"fg_probs must sum to 1.0, got {fg_probs}")
        if not (0.0 <= float(comp_fg_prob) <= 1.0):
            raise ValueError(f"comp_fg_prob must be in [0, 1], got {comp_fg_prob}")

        self.pack_root = str(pack_root)
        self.case_ids = tuple(sorted(case_ids))
        self.patch_size = tuple(int(p) for p in patch_size)
        self.patches_per_load = int(patches_per_load)
        self.fg_probs = tuple(float(p) for p in fg_probs)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.epoch_cases = int(epoch_cases) if epoch_cases is not None else None
        self.comp_fg_prob = float(comp_fg_prob)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Explicitly set epoch counter for deterministic worker seeding."""
        self._epoch = int(epoch)

    def _make_worker_rng(self, worker_id: int, epoch: int) -> np.random.Generator:
        digest = hashlib.sha256(f"{self.seed}:{worker_id}:{epoch}".encode("utf-8")).digest()
        seed_int = int.from_bytes(digest[:16], "little")
        return np.random.default_rng(seed_int)

    def _extract_patch(
        self,
        image: np.ndarray,
        brain: np.ndarray,
        seg: np.ndarray,
        et_coords: np.ndarray,
        wt_coords: np.ndarray,
        rng: np.random.Generator,
        wt_components: list[np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        spatial = image.shape[1:]
        p0, p1, p2 = self.patch_size
        if (
            self.comp_fg_prob > 0.0
            and wt_components
            and len(wt_components) > 1
            and rng.random() < self.comp_fg_prob
        ):
            comp = wt_components[int(rng.integers(0, len(wt_components)))]
            centre = comp[int(rng.integers(0, comp.shape[0]))]
        else:
            mode = int(rng.choice(3, p=self.fg_probs))

            if mode == 0 and et_coords.shape[0] > 0:
                centre = et_coords[int(rng.integers(0, et_coords.shape[0]))]
            elif mode in (0, 1) and wt_coords.shape[0] > 0:
                centre = wt_coords[int(rng.integers(0, wt_coords.shape[0]))]
            else:
                centre = np.array([
                    int(rng.integers(0, spatial[0])),
                    int(rng.integers(0, spatial[1])),
                    int(rng.integers(0, spatial[2])),
                ])

        jitter = rng.integers(-16, 17, size=3)
        c = centre + jitter

        s0 = int(np.clip(int(c[0]) - p0 // 2, 0, spatial[0] - p0))
        s1 = int(np.clip(int(c[1]) - p1 // 2, 0, spatial[1] - p1))
        s2 = int(np.clip(int(c[2]) - p2 // 2, 0, spatial[2] - p2))

        img_p = image[:, s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2].copy()
        bm_p = brain[s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2].copy()
        seg_p = seg[s0 : s0 + p0, s1 : s1 + p1, s2 : s2 + p2].copy()
        return img_p, bm_p, seg_p

    def _augment_patch(
        self,
        img_p: np.ndarray,
        bm_p: np.ndarray,
        seg_p: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Per-axis random flip (p=0.5 each)
        for ax in range(3):
            if rng.random() < 0.5:
                img_p = np.flip(img_p, axis=ax + 1)
                bm_p = np.flip(bm_p, axis=ax)
                seg_p = np.flip(seg_p, axis=ax)

        img_p = np.ascontiguousarray(img_p, dtype=np.float32)
        bm_p = np.ascontiguousarray(bm_p)
        seg_p = np.ascontiguousarray(seg_p)

        # Per-channel scale ~U(0.9,1.1) and shift ~U(-0.1,0.1) inside brain only
        if np.any(bm_p):
            scales = rng.uniform(0.9, 1.1, size=img_p.shape[0]).astype(np.float32)
            shifts = rng.uniform(-0.1, 0.1, size=img_p.shape[0]).astype(np.float32)
            for ch in range(img_p.shape[0]):
                img_p[ch, bm_p] = img_p[ch, bm_p] * scales[ch] + shifts[ch]

            if rng.random() < 0.2:
                n_bm = int(bm_p.sum())
                for ch in range(img_p.shape[0]):
                    noise = rng.normal(0.0, 0.03, size=n_bm).astype(np.float32)
                    img_p[ch, bm_p] += noise

        # Guarantee background stays exactly 0
        img_p[:, ~bm_p] = 0.0
        return img_p, bm_p, seg_p

    def __iter__(self) -> Iterator[dict[str, Any]]:
        winfo = get_worker_info()
        worker_id = winfo.id if winfo is not None else 0
        num_workers = winfo.num_workers if winfo is not None else 1

        epoch = self._epoch
        self._epoch += 1
        rng = self._make_worker_rng(worker_id, epoch)

        if self.epoch_cases is not None:
            cases_quota = self.epoch_cases // num_workers + (
                1 if worker_id < (self.epoch_cases % num_workers) else 0
            )
        else:
            cases_quota = None

        cases_drawn = 0
        while cases_quota is None or cases_drawn < cases_quota:
            cid = self.case_ids[int(rng.integers(0, len(self.case_ids)))]
            cases_drawn += 1

            loaded = load_case(self.pack_root, cid, "train", load_seg=True)
            image = loaded["image"].astype(np.float32)
            brain = loaded["brain"] > 0
            seg = loaded["seg"]
            assert seg is not None, f"{cid}: expected seg for training"

            image, brain, seg = _pad_to_min_shape(image, brain, seg, self.patch_size)
            et_coords = np.argwhere(seg == 3)
            wt_coords = np.argwhere(seg > 0)
            wt_components = _extract_wt_component_coords(seg) if self.comp_fg_prob > 0.0 else None

            for _ in range(self.patches_per_load):
                img_p, bm_p, seg_p = self._extract_patch(
                    image, brain, seg, et_coords, wt_coords, rng, wt_components=wt_components
                )
                if self.augment:
                    img_p, bm_p, seg_p = self._augment_patch(img_p, bm_p, seg_p, rng)
                else:
                    img_p = np.ascontiguousarray(img_p, dtype=np.float32)
                    img_p[:, ~bm_p] = 0.0
                    bm_p = np.ascontiguousarray(bm_p)
                    seg_p = np.ascontiguousarray(seg_p)

                regions_p = labels_to_regions(seg_p)
                assert img_p.dtype == np.float32 and img_p.shape == (4, *self.patch_size)
                assert regions_p.dtype == np.float32 and regions_p.shape == (3, *self.patch_size)

                yield {
                    "image": torch.from_numpy(img_p),
                    "regions": torch.from_numpy(regions_p),
                    "brain": torch.from_numpy(bm_p.astype(np.uint8)),
                    "case_id": cid,
                }

            del loaded, image, brain, seg, et_coords, wt_coords, wt_components


def make_train_loader(
    pack_root: str | Path,
    split_ids: list[str],
    batch_size: int,
    num_workers: int,
    patch_size: tuple[int, int, int] = (128, 128, 128),
    seed: int = 42,
    patches_per_load: int = 4,
    fg_probs: tuple[float, float, float] = (0.5, 0.3, 0.2),
    augment: bool = True,
    epoch_cases: int | None = None,
    comp_fg_prob: float = 0.0,
) -> DataLoader:
    """Create a DataLoader over PatchStream.

    Note: Because each loaded case yields ``patches_per_load`` consecutive patches per
    worker, a single batch may contain correlated patches from the same case whenever
    ``patches_per_load > batch_size`` (or with ``num_workers <= 1``).
    """
    stream = PatchStream(
        pack_root=pack_root,
        case_ids=split_ids,
        patch_size=patch_size,
        patches_per_load=patches_per_load,
        fg_probs=fg_probs,
        augment=augment,
        seed=seed,
        epoch_cases=epoch_cases,
        comp_fg_prob=comp_fg_prob,
    )
    return DataLoader(
        stream,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        collate_fn=patch_collate_fn,
    )


class ValCaseDataset(Dataset):
    """Map-style dataset returning full cropped cases (no augmentation) for sliding-window eval."""

    def __init__(
        self,
        pack_root: str | Path,
        case_ids: list[str],
        split: str = "train",
        load_seg: bool = True,
    ) -> None:
        super().__init__()
        self.pack_root = str(pack_root)
        self.case_ids = list(case_ids)
        self.split = split
        self.load_seg = load_seg

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        cid = self.case_ids[idx]
        loaded = load_case(self.pack_root, cid, self.split, load_seg=self.load_seg)
        image_t = torch.from_numpy(np.ascontiguousarray(loaded["image"].astype(np.float32)))
        brain_t = torch.from_numpy(np.ascontiguousarray(loaded["brain"]))
        seg_t = (
            torch.from_numpy(np.ascontiguousarray(loaded["seg"]))
            if loaded["seg"] is not None
            else None
        )
        return {
            "image": image_t,
            "seg": seg_t,
            "brain": brain_t,
            "meta": loaded["meta"],
            "case_id": cid,
        }
