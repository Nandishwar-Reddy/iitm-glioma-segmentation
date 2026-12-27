#!/usr/bin/env python3
"""Precompute clean + 6 headline corruptions for instant demo loading in app/app.py."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.pipeline_bridge import (  # noqa: E402
    HEADLINE_CORRUPTIONS,
    PRECOMPUTE_DIR,
    get_val69_ids,
    load_case_from_folder_or_id,
    run_full_demo_case,
    save_precomputed_result,
)

DEFAULT_5_CASES = ["R2-0095", "R2-0099", "R2-0125", "R2-0145", "R2-0157"]


def precompute_cases(
    case_ids: list[str],
    out_dir: Path = PRECOMPUTE_DIR,
    tta: str = "none",
    resume: bool = True,
) -> list[dict[str, Any]]:
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    print(f"Precomputing {len(case_ids)} cases x {len(HEADLINE_CORRUPTIONS)} conditions (device={dev}, tta={tta})...", flush=True)
    for ci, cid in enumerate(case_ids, 1):
        tc0 = time.perf_counter()
        _, raw_clean, hdr, gt_crop, c0_gt, c1_gt = load_case_from_folder_or_id(case_id=cid)
        for cond in HEADLINE_CORRUPTIONS:
            hid = cond["id"]
            jp = out_dir / cid / f"{hid}.json"
            np_p = out_dir / cid / f"{hid}.npz"
            if resume and jp.is_file() and np_p.is_file():
                meta = json.loads(jp.read_text(encoding="utf-8"))
                summary_rows.append({
                    "case_id": cid, "cond_id": hid, "verdict": meta["verdict"],
                    "new_tot": meta["scores"]["total_points"] if meta.get("scores") else None,
                    "old_tot": meta["old_comparison"]["scores"]["total_points"] if (meta.get("old_comparison") and meta["old_comparison"].get("scores")) else None,
                    "sec": meta["timing"]["end_to_end_sec"], "cached": True,
                })
                continue

            sim_cfg = {
                "headline_id": hid,
                "sim_type": cond["fn"] if cond["fn"] != "none" else "clean",
                "severity": 0.5,
                "modality_idx": int(cond["kwargs"].get("idx", 1)) if cond["kwargs"].get("idx") is not None else 1,
                "swap_pair": (int(cond["kwargs"].get("i", 0)), int(cond["kwargs"].get("j", 2))),
                "orient_mode": str(cond["kwargs"].get("mode", "flip_ap")),
                "exact_kwargs": dict(cond["kwargs"]) if cond["kwargs"] else None,
            }
            # Preserve exact kwargs from HEADLINE_CORRUPTIONS cleanly via explicit mapping
            res = run_full_demo_case(
                case_id=cid,
                raw_clean=raw_clean,
                header_info=hdr,
                sim_cfg=sim_cfg,
                gt_crop=gt_crop,
                c0_gt=c0_gt,
                c1_gt=c1_gt,
                include_old_comparison=True,
                tta=tta,
                device=dev,
            )
            if res["status"] != "ok":
                raise RuntimeError(f"Failed precomputing {cid}/{hid}: {res.get('error')}")
            save_precomputed_result(res, out_dir=out_dir)
            summary_rows.append({
                "case_id": cid,
                "cond_id": hid,
                "verdict": res["verdict"],
                "new_tot": res["scores"]["total_points"] if res.get("scores") else None,
                "old_tot": res["old_comparison"]["scores"]["total_points"] if (res.get("old_comparison") and res["old_comparison"].get("scores")) else None,
                "sec": res["timing"]["end_to_end_sec"],
                "cached": False,
            })
        print(f"[{ci}/{len(case_ids)}] {cid} precomputed in {time.perf_counter() - tc0:.1f}s", flush=True)

    df = pd.DataFrame(summary_rows)
    df.to_csv(out_dir / "precompute_summary.csv", index=False)
    idx_payload = {
        "case_ids": sorted(case_ids),
        "conditions": [c["id"] for c in HEADLINE_CORRUPTIONS],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "index.json").write_text(json.dumps(idx_payload, indent=2), encoding="utf-8")
    print(f"Precompute finished ({len(summary_rows)} entries) in {time.perf_counter() - t0:.1f}s -> {out_dir}", flush=True)
    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute val cases x 7 headline conditions for app/app.py.")
    parser.add_argument("--n-cases", type=int, default=5, help="Number of cases (5 default; 69 for all val)")
    parser.add_argument("--case-ids", nargs="+", default=None)
    parser.add_argument("--all-val", action="store_true", help="Precompute all 69 val cases")
    parser.add_argument("--out-dir", type=Path, default=PRECOMPUTE_DIR)
    parser.add_argument("--tta", choices=["none", "flip8"], default="none")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    if args.case_ids:
        cids = list(args.case_ids)
    elif args.all_val:
        cids = get_val69_ids()
    elif args.n_cases == 5:
        cids = list(DEFAULT_5_CASES)
    else:
        cids = get_val69_ids()[: args.n_cases]

    precompute_cases(cids, out_dir=args.out_dir, tta=args.tta, resume=not args.no_resume)


if __name__ == "__main__":
    main()
