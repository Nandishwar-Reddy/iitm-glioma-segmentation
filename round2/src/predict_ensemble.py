"""Multi-checkpoint 3D ensemble NIfTI inference pipeline."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import gc
import json
import time
import traceback
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import load_case  # noqa: E402
from src.infer import load_model, predict_auto  # noqa: E402
from src.postprocess import params_to_dict, postprocess_probs  # noqa: E402
from src.predict_nifti import (  # noqa: E402
    EXPECTED_SHAPE,
    SEED,
    _assert_hierarchy,
    _load_postproc_params,
    _resolve_case_ids,
    _seed_everything,
    _sha256_file,
)
from src.regions import regions_to_labels  # noqa: E402


def run_predict_ensemble(args: argparse.Namespace) -> dict[str, Any]:
    """Run sequential-GPU multi-checkpoint ensemble inference and write 240x240x155 NIfTIs."""
    _seed_everything(SEED)

    pack_root = Path(args.pack_root)
    data_root = Path(args.data_root)
    ckpt_paths = [Path(p) for p in args.ckpts]
    if not ckpt_paths:
        raise ValueError("At least one checkpoint must be provided via --ckpts")
    for cp in ckpt_paths:
        if not cp.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {cp}")

    if args.weights is None:
        weights = [1.0 / len(ckpt_paths)] * len(ckpt_paths)
    else:
        if len(args.weights) != len(ckpt_paths):
            raise ValueError(
                f"Length mismatch: {len(args.weights)} weights vs {len(ckpt_paths)} checkpoints"
            )
        w_arr = np.asarray(args.weights, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0) or float(w_arr.sum()) <= 0.0:
            raise ValueError(f"Invalid ensemble weights: {args.weights}")
        weights = (w_arr / float(w_arr.sum())).tolist()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    postproc_params = _load_postproc_params(
        Path(args.postproc_json) if args.postproc_json else None
    )
    case_ids = _resolve_case_ids(pack_root, data_root, args.split, args.ids, args.limit)
    if not case_ids:
        raise ValueError("No cases selected for prediction.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        gpu_name = torch.cuda.get_device_name(device)
    else:
        gpu_name = "CPU"

    ckpt_sha256s: dict[str, str] = {}
    models: list[torch.nn.Module] = []
    for cp in ckpt_paths:
        ckpt_sha256s[str(cp)] = _sha256_file(cp)
        # Keep models parked on CPU so only ONE model sits on GPU at a time
        m = load_model(cp, device="cpu")
        models.append(m)
        gc.collect()

    pack_split = "train" if args.split == "val" else "test"
    raw_subdir = "train" if args.split == "val" else "test_inputs"

    per_case_seconds: dict[str, float] = {}
    per_case_volumes: dict[str, dict[str, int]] = {}
    et_removed_cases: list[str] = []
    used_sliding_by_ckpt: dict[str, list[str]] = {str(cp): [] for cp in ckpt_paths}
    used_sliding_cases: list[str] = []
    failed_cases: list[dict[str, str]] = []

    print(
        f"Ensemble predicting {len(case_ids)} '{args.split}' cases | models={len(models)} | "
        f"weights={[round(w, 6) for w in weights]} | tta={args.tta} | "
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

            avg_probs: np.ndarray | None = None
            case_used_sliding = False

            for cp, model, w in zip(ckpt_paths, models, weights):
                model.to(device)
                try:
                    probs_k, used_sliding = predict_auto(
                        model,
                        case["image"],
                        tta=args.tta,
                        amp=True,
                        device=device,
                        return_used_sliding=True,
                        avail=args.avail,
                    )
                finally:
                    model.to("cpu")
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()

                if used_sliding:
                    used_sliding_by_ckpt[str(cp)].append(case_id)
                    case_used_sliding = True

                probs_f32 = probs_k.astype(np.float32, copy=False)
                if avg_probs is None:
                    avg_probs = float(w) * probs_f32
                else:
                    avg_probs += float(w) * probs_f32

            assert avg_probs is not None
            np.clip(avg_probs, 0.0, 1.0, out=avg_probs)
            if case_used_sliding:
                used_sliding_cases.append(case_id)

            if postproc_params is not None:
                et_before = int(((avg_probs[2] > postproc_params.et_thr) & (avg_probs[1] > 0.5) & (avg_probs[0] > 0.5)).sum())
                labels = postprocess_probs(avg_probs, postproc_params)
            else:
                labels = regions_to_labels(avg_probs, thr=0.5)
                et_before = int((labels == 3).sum())
            et_after = int((labels == 3).sum())
            if et_before > 0 and et_after == 0:
                et_removed_cases.append(case_id)
            per_case_volumes[case_id] = {
                "wt": int((labels > 0).sum()),
                "tc": int(((labels == 1) | (labels == 3)).sum()),
                "et_before": et_before,
                "et_after": et_after,
            }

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

            if idx == 1 or idx % 10 == 0 or idx == len(case_ids):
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

    log_payload: dict[str, Any] = {
        "seed": SEED,
        "args": vars(args),
        "ckpt_paths": [str(cp) for cp in ckpt_paths],
        "ckpt_sha256s": ckpt_sha256s,
        "weights": weights,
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
        "used_sliding_by_ckpt": used_sliding_by_ckpt,
        "et_removed_cases": et_removed_cases,
        "n_et_removed": len(et_removed_cases),
        "per_case_volumes": per_case_volumes,
        "total_wall_sec": round(total_wall_sec, 4),
        "mean_case_sec": round(mean_sec, 4),
        "median_case_sec": round(median_sec, 4),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "per_case_seconds": per_case_seconds,
    }

    log_path = out_dir / "predict_log.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log_payload, f, indent=2)

    print(
        f"Finished {len(per_case_seconds)}/{len(case_ids)} cases in {total_wall_sec:.2f}s | "
        f"mean={mean_sec:.2f}s/case | median={median_sec:.2f}s/case | "
        f"peak_gpu={peak_gpu_mb:.2f} MB | log={log_path}",
        flush=True,
    )

    if failed_cases:
        raise RuntimeError(
            f"{len(failed_cases)} case(s) failed during ensemble prediction: "
            f"{[c['case_id'] for c in failed_cases]}"
        )
    return log_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for predict_ensemble.py."""
    parser = argparse.ArgumentParser(
        description="Predict cropped 3D glioma volumes with a multi-checkpoint ensemble and write 240x240x155 NIfTIs."
    )
    parser.add_argument("--pack-root", default="./pack", help="Path to packed dataset root")
    parser.add_argument(
        "--data-root",
        default="./participants/participants",
        help="Path to raw NIfTI dataset root (for original T1n affine and header)",
    )
    parser.add_argument("--ckpts", nargs="+", required=True, help="List of checkpoint paths")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional ensemble weights")
    parser.add_argument("--split", required=True, choices=["val", "test"], help="Dataset split")
    parser.add_argument("--tta", default="flip8", choices=["none", "flip8"], help="TTA mode")
    parser.add_argument(
        "--postproc-json",
        default=None,
        help="Optional JSON file with PostprocParams (et_thr, et_cc_min, et_total_min)",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for <case_id>.nii.gz")
    parser.add_argument("--limit", type=int, default=None, help="Process only first N sorted IDs")
    parser.add_argument("--ids", nargs="+", default=None, help="Optional explicit case IDs")
    parser.add_argument(
        "--avail",
        nargs=4,
        type=float,
        default=None,
        help="Optional 4-element modality availability mask (1=present, 0=dropped); default auto-detects zero channels",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_predict_ensemble(args)


if __name__ == "__main__":
    main()
