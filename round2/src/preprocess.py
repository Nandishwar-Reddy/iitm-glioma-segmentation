"""Deterministic crop-and-normalize preprocessing library for IITM glioma MRI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

PREPROCESS_CONFIG: dict[str, Any] = {
    "seed": 42,
    "crop_margin": 8,
    "clip_percentiles": [0.5, 99.5],
    "modality_order": ["t1n", "t1c", "t2w", "t2f"],
    "image_dtype": "float16",
    "label_dtype": "uint8",
}

EXPECTED_SHAPE = (240, 240, 155)
FALLBACK_MIN_VOXELS = 1000
MAX_ABS_NORM_VALUE = 12.0


def json_default(obj: Any) -> Any:
    """Convert numpy/pathlib scalars to JSON-serializable Python types."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def header_to_json_dict(header: nib.Nifti1Header) -> dict[str, Any]:
    """Serialize NIfTI-1 header fields into JSON-safe Python lists and primitives."""
    out: dict[str, Any] = {}
    for key in header.keys():
        val = header[key]
        if isinstance(val, np.ndarray):
            if val.dtype.kind in ("S", "U", "b"):
                if val.ndim == 0:
                    raw = val.item()
                    out[key] = raw.decode("utf-8", errors="replace").rstrip("\x00") if isinstance(raw, bytes) else str(raw)
                else:
                    out[key] = [
                        x.decode("utf-8", errors="replace").rstrip("\x00") if isinstance(x, bytes) else str(x)
                        for x in val.tolist()
                    ]
            else:
                out[key] = val.tolist()
        elif isinstance(val, bytes):
            out[key] = val.decode("utf-8", errors="replace").rstrip("\x00")
        elif isinstance(val, (np.integer,)):
            out[key] = int(val)
        elif isinstance(val, (np.floating,)):
            out[key] = float(val)
        else:
            out[key] = val
    return out


def assert_lps_unit_affine(affine: np.ndarray, case_id: str) -> None:
    """Assert that a 4x4 NIfTI affine rounds to a diagonal-magnitude-1 LPS matrix."""
    aff = np.asarray(affine, dtype=np.float64)
    assert aff.shape == (4, 4), f"{case_id}: expected 4x4 affine, got {aff.shape}"
    axcodes = nib.aff2axcodes(aff)
    assert axcodes == ("L", "P", "S"), f"{case_id}: expected LPS orientation, got {axcodes}"
    r3 = np.round(aff[:3, :3], 4)
    diag_abs = np.abs(np.diag(r3))
    off_diag = r3 - np.diag(np.diag(r3))
    assert np.allclose(diag_abs, 1.0, atol=1e-4), f"{case_id}: non-unit diagonal affine {r3}"
    assert np.allclose(off_diag, 0.0, atol=1e-4), f"{case_id}: non-diagonal affine {r3}"
    assert np.allclose(aff[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-4), f"{case_id}: invalid affine last row {aff[3, :]}"


def discover_cases(data_root: Path, splits: tuple[str, ...] = ("train", "test")) -> dict[str, list[dict[str, Any]]]:
    """Discover sorted train and/or test case directories under data_root."""
    root = Path(data_root)
    split_dirs = {"train": root / "train", "test": root / "test_inputs"}
    discovered: dict[str, list[dict[str, Any]]] = {}

    for sp in splits:
        if sp not in split_dirs:
            raise ValueError(f"Unsupported split '{sp}'; expected 'train' or 'test'")
        sp_dir = split_dirs[sp]
        if not sp_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {sp_dir}")
        cases = []
        for cdir in sorted((p for p in sp_dir.iterdir() if p.is_dir()), key=lambda p: p.name):
            cases.append({
                "case_id": cdir.name,
                "split": sp,
                "case_dir": cdir,
                "has_label": sp == "train",
            })
        discovered[sp] = cases
    return discovered


def is_case_cached(cache_root: Path, split: str, case_id: str, has_label: bool) -> bool:
    """Return True if meta.json and all required .npy files already exist for this case."""
    cdir = Path(cache_root) / split / case_id
    required = ["meta.json", "image.npy", "brain.npy"]
    if has_label:
        required.append("seg.npy")
    return all((cdir / name).is_file() and (cdir / name).stat().st_size > 0 for name in required)


def save_preprocess_config(cache_root: Path, config: dict[str, Any] = PREPROCESS_CONFIG) -> Path:
    """Save preprocessing configuration dict as JSON to cache_root/preprocess_config.json."""
    out_path = Path(cache_root) / "preprocess_config.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    return out_path


def preprocess_case(
    case_dir: Path,
    case_id: str,
    has_label: bool,
    cache_root: Path = Path("cache"),
    split: str | None = None,
    config: dict[str, Any] = PREPROCESS_CONFIG,
) -> dict[str, Any]:
    """Load, crop, normalize, validate, and cache one multi-modal MRI case."""
    case_dir = Path(case_dir)
    split_name = split if split is not None else ("train" if has_label else "test")
    modalities: list[str] = list(config["modality_order"])
    margin = int(config["crop_margin"])
    clip_pcts = [float(p) for p in config["clip_percentiles"]]
    out_img_dtype = np.dtype(config["image_dtype"])
    out_lbl_dtype = np.dtype(config["label_dtype"])

    vols: dict[str, np.ndarray] = {}
    orig_image_dtypes: dict[str, str] = {}
    t1n_affine_list: list[list[float]] | None = None
    t1n_header_dict: dict[str, Any] | None = None

    # 1. Load 4 modalities as float32 and assert shape/finiteness/affine
    for idx, m in enumerate(modalities):
        fpath = case_dir / f"{case_id}_{m}.nii.gz"
        if not fpath.is_file():
            raise FileNotFoundError(f"{case_id}: missing modality file {fpath}")
        img = nib.load(str(fpath))
        orig_image_dtypes[m] = str(img.get_data_dtype())
        if idx == 0:
            aff = np.asarray(img.affine, dtype=np.float64)
            assert_lps_unit_affine(aff, case_id)
            t1n_affine_list = [[float(v) for v in row] for row in aff]
            t1n_header_dict = header_to_json_dict(img.header)

        arr = img.get_fdata(dtype=np.float32)
        assert arr.shape == EXPECTED_SHAPE, f"{case_id} {m}: shape {arr.shape} != {EXPECTED_SHAPE}"
        assert np.all(np.isfinite(arr)), f"{case_id} {m}: non-finite values found"
        vols[m] = arr
        del img

    seg: np.ndarray | None = None
    orig_label_dtype: str | None = None
    if has_label:
        seg_path = case_dir / f"{case_id}_seg.nii.gz"
        if not seg_path.is_file():
            raise FileNotFoundError(f"{case_id}: missing seg file {seg_path}")
        seg_img = nib.load(str(seg_path))
        orig_label_dtype = str(seg_img.get_data_dtype())
        raw_seg = np.asarray(seg_img.dataobj)
        assert raw_seg.shape == EXPECTED_SHAPE, f"{case_id} seg: shape {raw_seg.shape} != {EXPECTED_SHAPE}"
        assert np.all(np.isfinite(raw_seg)), f"{case_id} seg: non-finite values found"
        assert np.all(raw_seg == np.rint(raw_seg)), f"{case_id} seg: non-integer label values"
        seg = np.rint(raw_seg).astype(out_lbl_dtype)
        uniq_lbls = set(np.unique(seg).tolist())
        assert uniq_lbls.issubset({0, 1, 2, 3}), f"{case_id} seg: unexpected labels {uniq_lbls}"
        del raw_seg, seg_img

    # 2. Brain mask
    brain = (
        (vols[modalities[0]] != 0)
        | (vols[modalities[1]] != 0)
        | (vols[modalities[2]] != 0)
        | (vols[modalities[3]] != 0)
    )

    # 3. Bounding box of (brain | seg>0) if has_label else brain, expanded by crop_margin
    bbox_mask = (brain | (seg > 0)) if seg is not None else brain
    assert np.any(bbox_mask), f"{case_id}: empty bounding-box mask"

    ax0 = np.flatnonzero(bbox_mask.any(axis=(1, 2)))
    ax1 = np.flatnonzero(bbox_mask.any(axis=(0, 2)))
    ax2 = np.flatnonzero(bbox_mask.any(axis=(0, 1)))

    x0 = max(0, int(ax0[0]) - margin)
    x1 = min(EXPECTED_SHAPE[0], int(ax0[-1]) + 1 + margin)
    y0 = max(0, int(ax1[0]) - margin)
    y1 = min(EXPECTED_SHAPE[1], int(ax1[-1]) + 1 + margin)
    z0 = max(0, int(ax2[0]) - margin)
    z1 = min(EXPECTED_SHAPE[2], int(ax2[-1]) + 1 + margin)
    assert x1 > x0 and y1 > y0 and z1 > z0, f"{case_id}: degenerate crop box"

    crop_slc = (slice(x0, x1), slice(y0, y1), slice(z0, z1))
    bm = brain[crop_slc]
    seg_cropped = seg[crop_slc] if seg is not None else None
    del brain, bbox_mask, seg

    # 4. Per-modality clip + z-score over cropped brain non-zero voxels
    norm_channels: list[np.ndarray] = []
    mod_stats: dict[str, dict[str, float]] = {}
    fallback_flags: dict[str, bool] = {}

    for m in modalities:
        m_cropped = vols[m][crop_slc]
        v = m_cropped[bm & (m_cropped > 0)]
        if v.size < FALLBACK_MIN_VOXELS:
            fallback = True
            v = m_cropped[bm]
        else:
            fallback = False

        assert v.size > 0, f"{case_id} {m}: empty brain mask for normalization"
        lo, hi = np.percentile(v, clip_pcts)
        lo_f, hi_f = float(lo), float(hi)
        v_clipped = np.clip(v, lo_f, hi_f)
        mu = float(np.mean(v_clipped, dtype=np.float64))
        sd = max(float(np.std(v_clipped, dtype=np.float64)), 1e-6)

        out = (np.clip(m_cropped, lo_f, hi_f) - mu) / sd
        out[~bm] = 0.0
        norm_channels.append(out.astype(out_img_dtype))

        mod_stats[m] = {"lo": lo_f, "hi": hi_f, "mu": mu, "sd": sd}
        fallback_flags[m] = fallback

    del vols

    # 5. Stack to [4, D, H, W] float16 and validate bounds
    image_arr = np.stack(norm_channels, axis=0).astype(out_img_dtype, copy=False)
    cropped_shape = [x1 - x0, y1 - y0, z1 - z0]
    assert image_arr.shape == (len(modalities), *cropped_shape), (
        f"{case_id}: unexpected stacked shape {image_arr.shape}"
    )
    assert image_arr.dtype == out_img_dtype, f"{case_id}: unexpected dtype {image_arr.dtype}"
    assert np.all(np.isfinite(image_arr)), f"{case_id}: non-finite values after normalization"

    max_abs = float(np.max(np.abs(image_arr)))
    if max_abs > MAX_ABS_NORM_VALUE:
        per_ch_max = {m: float(np.max(np.abs(image_arr[i]))) for i, m in enumerate(modalities)}
        raise ValueError(
            f"{case_id}: abs(max)={max_abs:.4f} exceeds {MAX_ABS_NORM_VALUE}; "
            f"per_channel_max_abs={per_ch_max}, stats={mod_stats}"
        )

    # 6. Save plain uncompressed .npy files + portable meta.json
    rel_dir = f"{split_name}/{case_id}"
    out_dir = Path(cache_root) / split_name / case_id
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "image.npy", image_arr, allow_pickle=False)
    np.save(out_dir / "brain.npy", bm.astype(np.uint8), allow_pickle=False)

    et_voxels: int | None = None
    wt_voxels: int | None = None
    if seg_cropped is not None:
        np.save(out_dir / "seg.npy", seg_cropped.astype(out_lbl_dtype), allow_pickle=False)
        et_voxels = int((seg_cropped == 3).sum())
        wt_voxels = int((seg_cropped > 0).sum())

    meta: dict[str, Any] = {
        "case_id": case_id,
        "split": split_name,
        "relative_dir": rel_dir,
        "original_shape": list(EXPECTED_SHAPE),
        "crop_start": [x0, y0, z0],
        "crop_end": [x1, y1, z1],
        "cropped_shape": cropped_shape,
        "stats": mod_stats,
        "fallback_flags": fallback_flags,
        "any_fallback": any(fallback_flags.values()),
        "original_image_dtypes": orig_image_dtypes,
        "original_label_dtype": orig_label_dtype,
        "max_abs_normalized": max_abs,
        "wt_voxels": wt_voxels,
        "et_voxels": et_voxels,
        "affine": t1n_affine_list,
        "t1n_header": t1n_header_dict,
    }

    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=json_default)

    return meta


def normalize_slice_for_display(slc: np.ndarray) -> np.ndarray:
    """Window slice intensities to [p1, p99.5] over non-zero voxels for clean visualization."""
    nz = slc[slc != 0]
    if nz.size == 0:
        return np.zeros_like(slc, dtype=np.float32)
    lo = float(np.percentile(nz, 1))
    hi = float(np.percentile(nz, 99.5))
    if hi <= lo:
        hi = float(nz.max())
        lo = float(nz.min())
    if hi <= lo:
        return np.zeros_like(slc, dtype=np.float32)
    out = np.clip((slc - lo) / (hi - lo), 0.0, 1.0)
    out[slc == 0] = 0.0
    return out
