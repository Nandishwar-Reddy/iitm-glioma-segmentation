"""Full-geometry NIfTI inference and verification pipeline for packed glioma MRI cases."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import hashlib
import json
import random
import time
import traceback
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case, load_split  # noqa: E402
from src.infer import load_model, predict_auto  # noqa: E402
from src.model_b import ARCH_CHOICES  # noqa: E402
from src.postprocess import PostprocParams, params_from_dict, params_to_dict, postprocess_probs  # noqa: E402
from src.regions import regions_to_labels  # noqa: E402

EXPECTED_SHAPE = (240, 240, 155)
SEED = 42


def _seed_everything(seed: int = SEED) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_case_ids(
    pack_root: Path,
    data_root: Path,
    split: str,
    ids_arg: list[str] | None,
    limit: int | None,
) -> list[str]:
    """Resolve sorted case IDs for val or test split, with optional --ids and --limit."""
    if split == "val":
        split_data = load_split(pack_root)
        available = sorted(str(cid) for cid in split_data["val"])
    elif split == "test":
        csv_path = data_root / "test_case_ids.csv"
        if csv_path.is_file():
            df = pd.read_csv(csv_path)
            col = "case_id" if "case_id" in df.columns else df.columns[0]
            available = sorted(str(x).strip() for x in df[col].tolist())
        else:
            available = sorted(p.stem for p in (pack_root / "test").glob("*.npz"))
    else:
        raise ValueError(f"Unsupported split='{split}'; expected 'val' or 'test'")

    if ids_arg:
        requested: list[str] = []
        for item in ids_arg:
            for part in item.split(","):
                s = part.strip()
                if s:
                    requested.append(s)
        avail_set = set(available)
        missing = [cid for cid in requested if cid not in avail_set]
        if missing:
            raise ValueError(f"Requested IDs not found in split '{split}': {missing}")
        selected = sorted(dict.fromkeys(requested))
    else:
        selected = available

    if limit is not None:
        if limit < 0:
            raise ValueError(f"--limit must be non-negative, got {limit}")
        selected = selected[:limit]

    return selected


def _load_postproc_params(postproc_json: Path | None) -> PostprocParams | None:
    """Load optional PostprocParams from JSON file."""
    if postproc_json is None:
        return None
    if not postproc_json.is_file():
        raise FileNotFoundError(f"Post-processing config not found: {postproc_json}")
    with open(postproc_json, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and isinstance(raw.get("params"), dict):
        raw = raw["params"]
    if not isinstance(raw, dict):
        raise ValueError(f"Expected JSON object in {postproc_json}, got {type(raw).__name__}")
    return params_from_dict(raw)


def _assert_hierarchy(labels: np.ndarray, case_id: str) -> None:
    """Assert uint8 labels in {0,1,2,3} and strict ET subset TC subset WT hierarchy."""
    if labels.dtype != np.uint8:
        raise AssertionError(f"{case_id}: expected uint8 labels, got {labels.dtype}")
    uniq = np.unique(labels)
    if not np.all(np.isin(uniq, [0, 1, 2, 3])):
        raise AssertionError(f"{case_id}: unexpected label values {uniq.tolist()}")
    wt = labels > 0
    tc = (labels == 1) | (labels == 3)
    et = labels == 3
    if not np.all(et <= tc):
        raise AssertionError(f"{case_id}: hierarchy violation ET not subset of TC")
    if not np.all(tc <= wt):
        raise AssertionError(f"{case_id}: hierarchy violation TC not subset of WT")


def run_predict_nifti(args: argparse.Namespace) -> dict[str, Any]:
    """Run NIfTI prediction pipeline across selected cases and write predict_log.json."""
    _seed_everything(SEED)

    pack_root = Path(args.pack_root)
    data_root = Path(args.data_root)
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    postproc_params = _load_postproc_params(Path(args.postproc_json) if args.postproc_json else None)
    case_ids = _resolve_case_ids(pack_root, data_root, args.split, args.ids, args.limit)
    if not case_ids:
        raise ValueError("No cases selected for prediction.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    ckpt_sha256 = _sha256_file(ckpt_path)
    model = load_model(
        ckpt_path,
        device,
        arch=args.arch,
        base=args.base,
        extra_channels=args.extra_channels,
    )

    pack_split = "train" if args.split == "val" else "test"
    raw_subdir = "train" if args.split == "val" else "test_inputs"

    per_case_seconds: dict[str, float] = {}
    used_sliding_cases: list[str] = []
    failed_cases: list[dict[str, str]] = []

    print(
        f"Predicting {len(case_ids)} '{args.split}' cases | tta={args.tta} | "
        f"postproc={params_to_dict(postproc_params) if postproc_params else 'none(thr=0.5)'} | "
        f"device={gpu_name}",
        flush=True,
    )

    wall_t0 = time.perf_counter()

    for idx, case_id in enumerate(case_ids, start=1):
        try:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()

            case = load_case(pack_root, case_id, pack_split, load_seg=False)
            meta = case["meta"]

            orig_shape = tuple(int(v) for v in meta["original_shape"])
            if orig_shape != EXPECTED_SHAPE:
                raise AssertionError(
                    f"{case_id}: expected original_shape {EXPECTED_SHAPE}, got {orig_shape}"
                )
            cropped_shape = tuple(int(v) for v in meta["cropped_shape"])
            x0, y0, z0 = (int(v) for v in meta["crop_start"])
            x1, y1, z1 = (int(v) for v in meta["crop_end"])
            if (x1 - x0, y1 - y0, z1 - z0) != cropped_shape:
                raise AssertionError(
                    f"{case_id}: crop bounds {(x0, y0, z0)}..{(x1, y1, z1)} "
                    f"do not match cropped_shape {cropped_shape}"
                )

            probs, used_sliding = predict_auto(
                model,
                case["image"],
                tta=args.tta,
                amp=True,
                device=device,
                return_used_sliding=True,
            )
            if used_sliding:
                used_sliding_cases.append(case_id)

            if postproc_params is not None:
                labels = postprocess_probs(probs, postproc_params)
            else:
                labels = regions_to_labels(probs, thr=0.5)

            if labels.shape != cropped_shape:
                raise AssertionError(
                    f"{case_id}: predicted label shape {labels.shape} != cropped_shape {cropped_shape}"
                )
            _assert_hierarchy(labels, case_id)

            full_pred = np.zeros(EXPECTED_SHAPE, dtype=np.uint8)
            full_pred[x0:x1, y0:y1, z0:z1] = labels

            raw_t1n_path = data_root / raw_subdir / case_id / f"{case_id}_t1n.nii.gz"
            if not raw_t1n_path.is_file():
                raise FileNotFoundError(f"Raw reference T1n NIfTI not found: {raw_t1n_path}")

            raw_img = nib.load(str(raw_t1n_path))
            raw_affine = raw_img.affine.copy()
            hdr = raw_img.header.copy()
            hdr.set_data_dtype(np.uint8)
            hdr.set_slope_inter(None, None)

            out_img = nib.Nifti1Image(full_pred, raw_affine, header=hdr)
            out_img.set_data_dtype(np.uint8)

            out_path = out_dir / f"{case_id}.nii.gz"
            nib.save(out_img, str(out_path))

            # Reload and verify written NIfTI integrity
            chk_img = nib.load(str(out_path))
            if tuple(int(v) for v in chk_img.shape) != EXPECTED_SHAPE:
                raise AssertionError(
                    f"{case_id}: reloaded shape {chk_img.shape} != {EXPECTED_SHAPE}"
                )
            if chk_img.get_data_dtype() != np.uint8:
                raise AssertionError(
                    f"{case_id}: reloaded header dtype {chk_img.get_data_dtype()} != uint8"
                )
            if not np.allclose(chk_img.affine, raw_affine, atol=1e-6):
                raise AssertionError(f"{case_id}: reloaded affine mismatch vs raw t1n")
            chk_arr = np.asarray(chk_img.dataobj)
            if chk_arr.dtype != np.uint8:
                raise AssertionError(f"{case_id}: reloaded array dtype {chk_arr.dtype} != uint8")
            chk_uniq = np.unique(chk_arr)
            if not np.all(np.isin(chk_uniq, [0, 1, 2, 3])):
                raise AssertionError(f"{case_id}: reloaded labels invalid {chk_uniq.tolist()}")
            if not np.array_equal(chk_arr, full_pred):
                raise AssertionError(f"{case_id}: reloaded array differs from written array")

            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()

            case_sec = time.perf_counter() - t0
            per_case_seconds[case_id] = round(case_sec, 4)

            if idx % 10 == 0 or idx == len(case_ids):
                elapsed = time.perf_counter() - wall_t0
                print(
                    f"[{idx}/{len(case_ids)}] {case_id} done in {case_sec:.2f}s "
                    f"(wall={elapsed:.1f}s, wt_vox={int((full_pred > 0).sum())})",
                    flush=True,
                )

        except Exception as exc:
            tb = traceback.format_exc()
            print(f"ERROR [{case_id}]: {exc}\n{tb}", file=sys.stderr, flush=True)
            failed_cases.append({"case_id": case_id, "error": str(exc), "traceback": tb})
            if device.type == "cuda":
                torch.cuda.empty_cache()

    total_wall_sec = time.perf_counter() - wall_t0
    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
        if device.type == "cuda"
        else 0.0
    )

    times = list(per_case_seconds.values())
    mean_sec = float(np.mean(times)) if times else 0.0
    median_sec = float(np.median(times)) if times else 0.0
    extrap_115_sec = mean_sec * 115.0

    log_payload: dict[str, Any] = {
        "seed": SEED,
        "args": vars(args),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_sha256,
        "split": args.split,
        "tta": args.tta,
        "postproc": params_to_dict(postproc_params) if postproc_params else None,
        "torch_version": torch.__version__,
        "gpu_name": gpu_name,
        "n_cases_requested": len(case_ids),
        "n_succeeded": len(per_case_seconds),
        "n_failed": len(failed_cases),
        "failed_cases": failed_cases,
        "used_sliding_cases": used_sliding_cases,
        "total_wall_sec": round(total_wall_sec, 4),
        "mean_case_sec": round(mean_sec, 4),
        "median_case_sec": round(median_sec, 4),
        "extrapolated_115_sec": round(extrap_115_sec, 2),
        "extrapolated_115_min": round(extrap_115_sec / 60.0, 2),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "per_case_seconds": per_case_seconds,
    }

    log_path = out_dir / "predict_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)

    print(
        f"Finished {len(per_case_seconds)}/{len(case_ids)} cases in {total_wall_sec:.2f}s | "
        f"mean={mean_sec:.2f}s/case | extrap_115={extrap_115_sec / 60.0:.2f} min | "
        f"peak_gpu={peak_gpu_mb:.2f} MB | log={log_path}",
        flush=True,
    )

    if failed_cases:
        raise RuntimeError(
            f"{len(failed_cases)} case(s) failed during prediction: "
            f"{[c['case_id'] for c in failed_cases]}"
        )
    return log_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for predict_nifti.py."""
    parser = argparse.ArgumentParser(
        description="Predict cropped 3D glioma volumes and write full 240x240x155 NIfTI files."
    )
    parser.add_argument("--pack-root", default="./pack", help="Path to packed dataset root")
    parser.add_argument(
        "--data-root",
        default="./participants/participants",
        help="Path to raw NIfTI dataset root (for original T1n affine and header)",
    )
    parser.add_argument("--ckpt", required=True, help="Checkpoint path (best.pt or last.pt)")
    parser.add_argument("--split", required=True, choices=["val", "test"], help="Dataset split")
    parser.add_argument("--tta", default="none", choices=["none", "flip8"], help="TTA mode")
    parser.add_argument(
        "--postproc-json",
        default=None,
        help="Optional JSON file with PostprocParams (et_thr, et_cc_min, et_total_min)",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for <case_id>.nii.gz")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N sorted IDs")
    parser.add_argument("--ids", nargs="+", default=None, help="Optional explicit case IDs")
    parser.add_argument(
        "--arch",
        default=None,
        choices=list(ARCH_CHOICES),
        help="Model architecture (default: read from checkpoint or resunet)",
    )
    parser.add_argument(
        "--base",
        type=int,
        default=None,
        help="Base channel width (default: read from checkpoint or 16)",
    )
    parser.add_argument(
        "--extra-channels",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether model uses 6 channels (default: read from checkpoint or False)",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_predict_nifti(args)


if __name__ == "__main__":
    main()
