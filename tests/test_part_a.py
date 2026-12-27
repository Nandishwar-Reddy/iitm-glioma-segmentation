"""Part A benchmark: ref_stats2, exact-zero background check, clean FA <= 10%, motion_ghost2 & bias_field."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import json
import multiprocessing as mp
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src import corrupt, corrupt2  # noqa: E402
from src.triage import load_raw_case  # noqa: E402
from src.triage2 import build_ref_stats2, load_ref_stats2, triage_case2  # noqa: E402

SEED = 42

PART_A_SPECS: list[tuple[str, str, str, dict[str, Any]]] = [
    ("motion_ghost2_kg", "mild", "kspace_ghost s=0.12 (t1c)", {"idx": 1, "strength": 0.12, "variant": "kspace_ghost"}),
    ("motion_ghost2_kg", "moderate", "kspace_ghost s=0.25 (t1c)", {"idx": 1, "strength": 0.25, "variant": "kspace_ghost"}),
    ("motion_ghost2_kg", "severe", "kspace_ghost s=0.45 (t1c)", {"idx": 1, "strength": 0.45, "variant": "kspace_ghost"}),

    ("motion_ghost2_br", "mild", "inplane_blur_ring s=0.15 (t1c)", {"idx": 1, "strength": 0.15, "variant": "inplane_blur_ring"}),
    ("motion_ghost2_br", "moderate", "inplane_blur_ring s=0.30 (t1c)", {"idx": 1, "strength": 0.30, "variant": "inplane_blur_ring"}),
    ("motion_ghost2_br", "severe", "inplane_blur_ring s=0.45 (t1c)", {"idx": 1, "strength": 0.45, "variant": "inplane_blur_ring"}),

    ("bias_field", "mild", "strength=0.15 (t1c)", {"idx": 1, "strength": 0.15}),
    ("bias_field", "moderate", "strength=0.28 (t1c)", {"idx": 1, "strength": 0.28}),
    ("bias_field", "severe", "strength=0.40 (t1c)", {"idx": 1, "strength": 0.40}),
]


def _fa_worker(task: tuple[str, str, str]) -> dict[str, Any]:
    data_root, cid, ref2_path = task
    ref2, prior, tmpl = load_ref_stats2(ref2_path)
    arr, hdr = load_raw_case(data_root, cid, split="train")
    res = triage_case2(arr, header_info=hdr, ref_stats2=ref2, atlas_prior_4mm=prior, atlas_tmpl_4mm=tmpl)
    return {
        "case_id": cid,
        "verdict": res["verdict"],
        "n_fail": res["n_fail"],
        "n_warn": res["n_warn"],
        "reasons": res["reasons"],
        "elapsed_sec": res["elapsed_sec"],
    }


def _part_a_worker(task: tuple[str, str, str, int]) -> list[dict[str, Any]]:
    data_root, cid, ref2_path, seed = task
    ref2, prior, tmpl = load_ref_stats2(ref2_path)
    arr, hdr = load_raw_case(data_root, cid, split="train")
    rows: list[dict[str, Any]] = []
    for idx, (cname, sev, desc, kw) in enumerate(PART_A_SPECS):
        if cname.startswith("motion_ghost2"):
            c_arr, _ = corrupt2.motion_ghost2(arr, seed=seed + idx, **kw)
        else:
            c_arr, _ = corrupt.bias_field(arr, seed=seed + idx, **kw)
        res = triage_case2(c_arr, header_info=hdr, ref_stats2=ref2, atlas_prior_4mm=prior, atlas_tmpl_4mm=tmpl)
        top_chk = res["reasons"][0].split(":", 1)[0].split("] ", 1)[-1] if res["reasons"] else "NONE"
        rows.append(
            {
                "case_id": cid,
                "corruption": cname,
                "severity": sev,
                "spec": desc,
                "detected": bool(res["verdict"] != "OK"),
                "verdict": res["verdict"],
                "top_check": top_chk,
                "elapsed_sec": res["elapsed_sec"],
            }
        )
    return rows


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("runs/impact")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref2_path = out_dir / "ref_stats2.json"

    with open("pack/split_v1.json", "r", encoding="utf-8") as f:
        split = json.load(f)
    train_all = sorted(split["train"])
    val_all = sorted(split["val"])

    rng = np.random.default_rng(SEED)
    perm_tr = rng.permutation(len(train_all))
    clean_fa_ids = [train_all[i] for i in perm_tr[100:200]]
    perm_va = rng.permutation(len(val_all))
    val_ids = [val_all[i] for i in perm_va[:30]]

    print("=== Part A.1: Building ref_stats2.json on 100 train cases ===", flush=True)
    build_ref_stats2(
        base_ref_path="runs/triage/ref_stats.json",
        data_root="participants/participants",
        out_path=ref2_path,
        n_workers=4,
    )

    print("\n=== Part A.2: Clean false-alarm rate (triage_case2) on 100 OTHER train cases ===", flush=True)
    with mp.Pool(processes=4, maxtasksperchild=15) as pool:
        fa_rows = list(pool.imap_unordered(_fa_worker, [("participants/participants", cid, str(ref2_path)) for cid in clean_fa_ids]))
    df_fa = pd.DataFrame(fa_rows).sort_values("case_id").reset_index(drop=True)
    df_fa.to_csv(out_dir / "part_a_clean_fa.csv", index=False)
    n_non_ok = int((df_fa["verdict"] != "OK").sum())
    n_rev = int((df_fa["verdict"] == "REVIEW").sum())
    n_rej = int((df_fa["verdict"] == "REJECT").sum())
    print(
        f"Part A Clean FA Rate: {n_non_ok}/100 ({n_non_ok:.1f}%) [REVIEW={n_rev}, REJECT={n_rej}] | "
        f"mean_triage={df_fa['elapsed_sec'].mean():.2f}s/case",
        flush=True,
    )
    for r in df_fa[df_fa["verdict"] != "OK"].itertuples(index=False):
        print(f"  {r.case_id} ({r.verdict}): {r.reasons[:2]}", flush=True)

    print("\n=== Part A.3: Detection table for motion_ghost2 & bias_field (30 val cases) ===", flush=True)
    with mp.Pool(processes=4, maxtasksperchild=5) as pool:
        nested = list(pool.imap_unordered(_part_a_worker, [("participants/participants", cid, str(ref2_path), SEED + 100 * i) for i, cid in enumerate(val_ids)]))
    raw_rows = [r for sub in nested for r in sub]
    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(out_dir / "part_a_raw.csv", index=False)

    tbl = []
    for cname, sev, desc, _ in PART_A_SPECS:
        sub = df_raw[(df_raw["corruption"] == cname) & (df_raw["severity"] == sev)]
        det = int(sub["detected"].sum())
        top_ctr = Counter(sub[sub["detected"]]["top_check"].tolist()).most_common(3)
        tbl.append(
            {
                "corruption": cname,
                "severity": sev,
                "spec": desc,
                "detected_n": det,
                "n_cases": len(sub),
                "detection_rate": round(det / len(sub), 4),
                "reject_n": int((sub["verdict"] == "REJECT").sum()),
                "review_n": int((sub["verdict"] == "REVIEW").sum()),
                "top_fired_checks": ", ".join(f"{k}({v})" for k, v in top_ctr) if top_ctr else "NONE",
            }
        )
    df_tbl = pd.DataFrame(tbl)
    df_tbl.to_csv(out_dir / "part_a_table.csv", index=False)
    lines = [
        "# Part A Detection Table (`triage_case2` on `motion_ghost2` & `bias_field`, 30 val cases)",
        "",
        f"- Clean FA rate (`n=100`): `{n_non_ok}/100 ({n_non_ok:.1f}%)` (`REVIEW={n_rev}`, `REJECT={n_rej}`)",
        "",
        "| Corruption | Severity | Spec | Detected | Rate | REJECT / REVIEW | Top Fired Checks |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in df_tbl.itertuples(index=False):
        lines.append(
            f"| `{r.corruption}` | {r.severity} | {r.spec} | {r.detected_n}/{r.n_cases} | "
            f"{100.0 * r.detection_rate:.1f}% | {r.reject_n} / {r.review_n} | {r.top_fired_checks} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "part_a_table.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    print(f"Part A finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
