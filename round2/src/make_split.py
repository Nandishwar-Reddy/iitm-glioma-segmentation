#!/usr/bin/env python3
"""Create a deterministic, stratified patient-level train/val split (split_v1.json)."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from sklearn.model_selection import StratifiedShuffleSplit
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def build_strata(train_df: pd.DataFrame) -> tuple[pd.Series, tuple[float, float]]:
    """Build stratification keys from ET-emptiness, ET-size tertile, and seg_dtype."""
    df = train_df.sort_values("case_id").reset_index(drop=True)
    et_vals = df["et_voxels"].to_numpy(dtype=np.float64)
    nonempty = et_vals[et_vals > 0]
    q33, q67 = np.percentile(nonempty, [100.0 / 3.0, 200.0 / 3.0])

    strata: list[str] = []
    for row in df.itertuples(index=False):
        et = float(row.et_voxels)
        if et == 0.0:
            strata.append("empty")
        else:
            if et <= q33:
                sz = "et_small"
            elif et <= q67:
                sz = "et_med"
            else:
                sz = "et_large"
            strata.append(f"{sz}_{row.seg_dtype}")

    strata_s = pd.Series(strata, index=df.index, name="stratum")

    # Merge any stratum with < 2 cases into nearest stratum by median et_voxels
    counts = strata_s.value_counts()
    small_strata = [k for k, c in counts.items() if c < 2]
    if small_strata:
        medians = {
            k: float(df.loc[strata_s == k, "et_voxels"].median())
            for k in counts.index
            if counts[k] >= 2
        }
        for sk in small_strata:
            sk_med = float(df.loc[strata_s == sk, "et_voxels"].median())
            nearest = min(medians.keys(), key=lambda cand: abs(medians[cand] - sk_med))
            strata_s = strata_s.replace({sk: nearest})

    return strata_s, (float(q33), float(q67))


def make_stratified_split(
    case_table_path: Path,
    audit_table_path: Path,
    output_path: Path,
    seed: int = 42,
    val_frac: float = 0.15,
) -> dict[str, Any]:
    """Generate stratified train/val split, assert constraints, and save split_v1.json."""
    ct = pd.read_csv(case_table_path)
    train_df = ct[ct["split"] == "train"].copy()
    train_df = train_df.sort_values("case_id").reset_index(drop=True)
    assert len(train_df) == 457, f"Expected 457 train cases, found {len(train_df)}"

    # Merge audit flag indicator (any of F1..F4) without excluding flagged cases
    if audit_table_path.is_file():
        at = pd.read_csv(audit_table_path)
        at_tr = at[at["split"] == "train"][["case_id", "F1", "F2", "F3", "F4", "num_flags"]].copy()
        at_tr["any_audit_flag"] = at_tr["num_flags"].astype(int) > 0
        train_df = train_df.merge(at_tr[["case_id", "any_audit_flag"]], on="case_id", how="left")
        train_df["any_audit_flag"] = train_df["any_audit_flag"].fillna(False).astype(bool)
    else:
        train_df["any_audit_flag"] = False

    strata_s, (q33, q67) = build_strata(train_df)
    train_df["stratum"] = strata_s

    if HAS_SKLEARN:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        tr_idx, va_idx = next(splitter.split(train_df, train_df["stratum"]))
    else:
        rng = np.random.default_rng(seed)
        tr_idx_list: list[int] = []
        va_idx_list: list[int] = []
        for _, grp in train_df.groupby("stratum", sort=True):
            idxs = grp.index.to_numpy().copy()
            rng.shuffle(idxs)
            n_val = max(1, int(round(val_frac * len(idxs))))
            va_idx_list.extend(idxs[:n_val].tolist())
            tr_idx_list.extend(idxs[n_val:].tolist())
        tr_idx = np.array(sorted(tr_idx_list))
        va_idx = np.array(sorted(va_idx_list))

    tr_df = train_df.iloc[tr_idx].copy()
    va_df = train_df.iloc[va_idx].copy()

    train_ids = sorted(tr_df["case_id"].tolist())
    val_ids = sorted(va_df["case_id"].tolist())
    all_ids = sorted(train_df["case_id"].tolist())

    # Hard constraints
    assert set(train_ids).isdisjoint(set(val_ids)), "Train and val splits overlap!"
    assert sorted(train_ids + val_ids) == all_ids, "Train + val union != all 457 IDs!"
    val_et_empty = int((va_df["et_voxels"] == 0).sum())
    val_uint8 = int((va_df["seg_dtype"] == "uint8").sum())
    assert val_et_empty >= 3, f"Expected >= 3 ET-empty cases in val, got {val_et_empty}"
    assert val_uint8 >= 8, f"Expected >= 8 uint8-label cases in val, got {val_uint8}"

    tr_strata_cnt = Counter(tr_df["stratum"].tolist())
    va_strata_cnt = Counter(va_df["stratum"].tolist())
    all_strata = sorted(set(tr_strata_cnt) | set(va_strata_cnt))

    strata_counts: dict[str, dict[str, int]] = {}
    for st in all_strata:
        strata_counts[st] = {
            "train": int(tr_strata_cnt.get(st, 0)),
            "val": int(va_strata_cnt.get(st, 0)),
            "total": int(tr_strata_cnt.get(st, 0) + va_strata_cnt.get(st, 0)),
        }

    payload = {
        "seed": seed,
        "train": train_ids,
        "val": val_ids,
        "strata_counts": strata_counts,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Print stratum table and val summary
    print(f"Split method: {'sklearn StratifiedShuffleSplit' if HAS_SKLEARN else 'manual numpy stratified'} (seed={seed}, val_frac={val_frac})")
    print(f"Non-empty ET tertile cut-points: q33.3={q33:.1f}, q66.7={q67:.1f} voxels")
    print("\nStratum Counts (Train vs Val):")
    print("| Stratum | Train | Val | Total | Val % | Val Flagged (any F1-F4) |")
    print("|---|---:|---:|---:|---:|---:|")
    for st in all_strata:
        c_tr = strata_counts[st]["train"]
        c_va = strata_counts[st]["val"]
        c_tot = strata_counts[st]["total"]
        va_fl = int(va_df.loc[va_df["stratum"] == st, "any_audit_flag"].sum())
        print(f"| `{st}` | {c_tr} | {c_va} | {c_tot} | {100.0 * c_va / max(c_tot, 1):.1f}% | {va_fl} |")

    val_summary = {
        "n": int(len(va_df)),
        "n_et_empty": val_et_empty,
        "n_tc_empty": int((va_df["tc_voxels"] == 0).sum()),
        "et_voxels_min": int(va_df["et_voxels"].min()),
        "et_voxels_median": float(va_df["et_voxels"].median()),
        "et_voxels_max": int(va_df["et_voxels"].max()),
        "n_uint8_label": val_uint8,
        "n_audit_flagged_any_F1_F4": int(va_df["any_audit_flag"].sum()),
        "has_audit_flagged_cases": bool(va_df["any_audit_flag"].any()),
    }
    print("\nValidation Split Summary:")
    print(
        "| n | n_ET_empty | n_TC_empty | ET_min | ET_median | ET_max | n_uint8_label | n_audit_flagged (any F1-F4) | has_audit_flagged |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    print(
        f"| {val_summary['n']} | {val_summary['n_et_empty']} | {val_summary['n_tc_empty']} | "
        f"{val_summary['et_voxels_min']} | {val_summary['et_voxels_median']:.1f} | {val_summary['et_voxels_max']} | "
        f"{val_summary['n_uint8_label']} | {val_summary['n_audit_flagged_any_F1_F4']} | {val_summary['has_audit_flagged_cases']} |"
    )
    print(f"Train audit-flagged count: {int(tr_df['any_audit_flag'].sum())} / {len(tr_df)}")
    print(f"Saved split to {output_path}")
    return payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Create stratified train/val split JSON.")
    parser.add_argument("--case-table", type=Path, default=Path("recon/case_table.csv"))
    parser.add_argument("--audit-table", type=Path, default=Path("recon/audit/audit_case_table.csv"))
    parser.add_argument("--output", type=Path, default=Path("cache/split_v1.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.15)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    make_stratified_split(
        case_table_path=args.case_table,
        audit_table_path=args.audit_table,
        output_path=args.output,
        seed=args.seed,
        val_frac=args.val_frac,
    )
