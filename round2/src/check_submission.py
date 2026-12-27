"""Submission NIfTI checker plus local RLE encoder/decoder (NOT the organisers' encoder)."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

EXPECTED_SHAPE = (240, 240, 155)
TOTAL_VOXELS = EXPECTED_SHAPE[0] * EXPECTED_SHAPE[1] * EXPECTED_SHAPE[2]  # 8,928,000


def rle_encode(volume: np.ndarray) -> str:
    """Encode a 3D integer label volume into space-separated 'value length' RLE pairs (C-order).

    NOTE: This is our own RLE encoder, NOT the organisers' official encode_submission.py.
    """
    arr = np.asarray(volume)
    if arr.shape != EXPECTED_SHAPE:
        raise ValueError(f"Expected shape {EXPECTED_SHAPE}, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"Expected integer dtype for RLE encoding, got {arr.dtype}")

    flat = arr.ravel(order="C")
    assert flat.size == TOTAL_VOXELS

    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.empty(change_idx.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = change_idx

    ends = np.empty_like(starts)
    ends[:-1] = change_idx
    ends[-1] = flat.size

    lengths = ends - starts
    values = flat[starts].astype(np.int64)

    assert int(lengths.sum()) == TOTAL_VOXELS
    pairs = np.empty(values.size * 2, dtype=np.int64)
    pairs[0::2] = values
    pairs[1::2] = lengths
    return " ".join(pairs.astype(str).tolist())


def rle_decode(rle_str: str, shape: tuple[int, int, int] = EXPECTED_SHAPE) -> np.ndarray:
    """Independently decode space-separated 'value length' RLE pairs back into uint8 volume."""
    if not isinstance(rle_str, str) or not rle_str.strip():
        raise ValueError("Empty or non-string RLE prediction")

    tokens = np.fromstring(rle_str.strip(), dtype=np.int64, sep=" ")
    if tokens.size == 0 or tokens.size % 2 != 0:
        raise ValueError(f"RLE token count must be positive and even, got {tokens.size}")

    values = tokens[0::2]
    lengths = tokens[1::2]

    if np.any(lengths <= 0):
        raise ValueError("RLE contains non-positive run length")
    if int(lengths.sum()) != TOTAL_VOXELS:
        raise ValueError(
            f"RLE run lengths sum to {int(lengths.sum())}, expected {TOTAL_VOXELS}"
        )
    if not np.all(np.isin(values, [0, 1, 2, 3])):
        raise ValueError(f"RLE contains invalid label values: {np.unique(values).tolist()}")

    flat = np.repeat(values.astype(np.uint8), lengths)
    assert flat.size == TOTAL_VOXELS
    return flat.reshape(shape, order="C")


def load_expected_ids(ids_csv: Path | None, ids_override: list[str] | None = None) -> list[str]:
    """Load ordered expected case IDs from --ids override or test_case_ids.csv ('case_id' col)."""
    if ids_override:
        out: list[str] = []
        for item in ids_override:
            for part in item.split(","):
                s = part.strip()
                if s:
                    out.append(s)
        return sorted(dict.fromkeys(out))

    if ids_csv is None:
        raise ValueError("Either --ids-csv or --ids must be provided")
    if not ids_csv.is_file():
        raise FileNotFoundError(f"IDs CSV not found: {ids_csv}")
    df = pd.read_csv(ids_csv)
    if "case_id" not in df.columns:
        raise KeyError(f"Expected column 'case_id' in {ids_csv}, found {list(df.columns)}")
    return [str(x).strip() for x in df["case_id"].tolist()]


def check_nifti_dir(pred_dir: Path, expected_ids: list[str]) -> dict[str, Any]:
    """Validate NIfTI files in pred_dir against expected_ids and compute volume statistics."""
    if not pred_dir.is_dir():
        raise FileNotFoundError(f"Prediction directory not found: {pred_dir}")

    expected_set = set(expected_ids)
    actual_nifti_files = sorted(pred_dir.glob("*.nii.gz"))
    actual_ids = {p.name[:-7] for p in actual_nifti_files}

    # Also catch stray .nii files
    stray_nii = sorted(pred_dir.glob("*.nii"))
    if stray_nii:
        raise AssertionError(f"Found unexpected uncompressed .nii files: {[p.name for p in stray_nii]}")

    missing = sorted(expected_set - actual_ids)
    extra = sorted(actual_ids - expected_set)
    if missing:
        raise AssertionError(f"Missing {len(missing)} predicted NIfTI file(s): {missing[:10]}")
    if extra:
        raise AssertionError(f"Found {len(extra)} extra NIfTI file(s): {extra[:10]}")

    zero_et_cases: list[str] = []
    zero_tc_cases: list[str] = []
    zero_tumour_cases: list[str] = []
    wt_volumes: list[int] = []
    arrays: dict[str, np.ndarray] = {}

    for cid in expected_ids:
        fpath = pred_dir / f"{cid}.nii.gz"
        img = nib.load(str(fpath))
        if tuple(int(v) for v in img.shape) != EXPECTED_SHAPE:
            raise AssertionError(f"{cid}: expected shape {EXPECTED_SHAPE}, got {img.shape}")

        arr = np.asarray(img.dataobj)
        if not np.issubdtype(arr.dtype, np.integer):
            raise AssertionError(f"{cid}: expected integer array dtype, got {arr.dtype}")

        uniq = np.unique(arr)
        if not np.all(np.isin(uniq, [0, 1, 2, 3])):
            raise AssertionError(f"{cid}: labels outside {{0,1,2,3}}: {uniq.tolist()}")

        arr_u8 = arr.astype(np.uint8, copy=False)
        wt_vox = int((arr_u8 > 0).sum())
        tc_vox = int(((arr_u8 == 1) | (arr_u8 == 3)).sum())
        et_vox = int((arr_u8 == 3).sum())

        wt_volumes.append(wt_vox)
        if et_vox == 0:
            zero_et_cases.append(cid)
        if tc_vox == 0:
            zero_tc_cases.append(cid)
        if wt_vox == 0:
            zero_tumour_cases.append(cid)

        arrays[cid] = arr_u8

    summary = {
        "n_cases": len(expected_ids),
        "n_zero_et": len(zero_et_cases),
        "zero_et_cases": zero_et_cases,
        "n_zero_tc": len(zero_tc_cases),
        "zero_tc_cases": zero_tc_cases,
        "n_zero_tumour": len(zero_tumour_cases),
        "zero_tumour_cases": zero_tumour_cases,
        "mean_wt_voxels": round(float(np.mean(wt_volumes)), 2) if wt_volumes else 0.0,
        "min_wt_voxels": int(np.min(wt_volumes)) if wt_volumes else 0,
        "max_wt_voxels": int(np.max(wt_volumes)) if wt_volumes else 0,
    }
    return {"summary": summary, "arrays": arrays}


def make_submission_csv(pred_dir: Path, expected_ids: list[str], out_csv: Path) -> None:
    """Encode NIfTI predictions in pred_dir into a submission CSV using OUR RLE encoder."""
    print(
        "[make-csv] Using OUR RLE encoder (NOT the organisers' encode_submission.py).",
        flush=True,
    )
    res = check_nifti_dir(pred_dir, expected_ids)
    arrays: dict[str, np.ndarray] = res["arrays"]

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Id", "Prediction"])
        for cid in expected_ids:
            rle = rle_encode(arrays[cid])
            writer.writerow([cid, rle])

    print(f"[make-csv] Wrote {len(expected_ids)} rows to {out_csv} (our encoder).", flush=True)


def check_csv_self_consistency(
    csv_path: Path,
    expected_ids: list[str],
    arrays: dict[str, np.ndarray],
) -> None:
    """Verify CSV header/rows/run-length sums and assert exact round-trip vs NIfTI arrays."""
    print(
        "[csv-check] Checking CSV self-consistency (our encoder, not the organisers').",
        flush=True,
    )
    if not csv_path.is_file():
        raise FileNotFoundError(f"Submission CSV not found: {csv_path}")

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["Id", "Prediction"]:
            raise AssertionError(f"CSV header mismatch: expected ['Id', 'Prediction'], got {header}")
        rows = list(reader)

    if len(rows) != len(expected_ids):
        raise AssertionError(f"Expected {len(expected_ids)} CSV rows, got {len(rows)}")

    csv_ids = [r[0] for r in rows]
    if csv_ids != expected_ids:
        if set(csv_ids) != set(expected_ids):
            raise AssertionError(
                f"CSV IDs do not match expected IDs: "
                f"missing={sorted(set(expected_ids) - set(csv_ids))[:5]}, "
                f"extra={sorted(set(csv_ids) - set(expected_ids))[:5]}"
            )
        raise AssertionError("CSV ID ordering differs from expected IDs order")

    for cid, pred_str in rows:
        expected_rle = rle_encode(arrays[cid])
        if pred_str != expected_rle:
            raise AssertionError(f"{cid}: CSV RLE string differs from our rle_encode(nii)")
        decoded = rle_decode(pred_str, EXPECTED_SHAPE)
        if not np.array_equal(decoded, arrays[cid]):
            raise AssertionError(f"{cid}: independent rle_decode(csv) != NIfTI array")

    print(
        f"[csv-check] PASS: {len(rows)}/{len(expected_ids)} rows verified "
        f"(sum={TOTAL_VOXELS}, exact encode->decode match to NIfTI arrays; "
        f"our encoder, not the organisers').",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI parser for NIfTI submission checks and optional local CSV encoding."""
    parser = argparse.ArgumentParser(
        description="Verify submission NIfTI predictions and perform RLE CSV checks/encoding."
    )
    parser.add_argument("--pred-dir", required=True, help="Directory with <case_id>.nii.gz files")
    parser.add_argument(
        "--ids-csv",
        default="./participants/participants/test_case_ids.csv",
        help="CSV listing expected IDs in column 'case_id'",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Optional explicit subset of expected case IDs (overrides --ids-csv)",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="Optional CSV path to validate against NIfTI predictions via independent RLE decode",
    )
    parser.add_argument(
        "--make-csv",
        action="store_true",
        help="Write a submission CSV using OUR encoder (not the organisers')",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Output CSV path when --make-csv is set",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    ids_csv = Path(args.ids_csv) if args.ids_csv else None
    expected_ids = load_expected_ids(ids_csv, args.ids)

    if args.make_csv:
        if not args.out:
            raise ValueError("--out must be specified when --make-csv is set")
        make_submission_csv(pred_dir, expected_ids, Path(args.out))
        if not args.csv:
            return

    res = check_nifti_dir(pred_dir, expected_ids)
    s = res["summary"]
    print(
        f"[nifti-check] PASS: {s['n_cases']} files | shape={EXPECTED_SHAPE} | labels in {{0,1,2,3}}\n"
        f"  zero ET cases: {s['n_zero_et']} ({s['zero_et_cases']})\n"
        f"  zero TC cases: {s['n_zero_tc']} ({s['zero_tc_cases']})\n"
        f"  zero tumour cases: {s['n_zero_tumour']} ({s['zero_tumour_cases']})\n"
        f"  predicted WT volume (voxels): mean={s['mean_wt_voxels']:.2f}, "
        f"min={s['min_wt_voxels']}, max={s['max_wt_voxels']}",
        flush=True,
    )

    if args.csv:
        check_csv_self_consistency(Path(args.csv), expected_ids, res["arrays"])


if __name__ == "__main__":
    main()
