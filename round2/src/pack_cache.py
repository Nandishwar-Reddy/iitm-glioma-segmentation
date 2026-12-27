#!/usr/bin/env python3
"""Benchmark lossless compression variants, pack ./cache into ./pack, and verify bit-exactness."""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import multiprocessing as mp
import random
import shutil
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.cache_io import (  # noqa: E402
    decode_float16_planes,
    encode_float16_planes,
    load_case,
)

TOTAL_DATASET_CASES = 572
MAX_MEDIAN_LOAD_MS = 300.0
MAX_PACK_SIZE_GB = 9.0
BYTES_PER_MB = 1024 ** 2
BYTES_PER_GB = 1024 ** 3


def _discover_cache_cases(cache_root: Path) -> dict[str, list[str]]:
    """Return sorted train and test case IDs present under cache_root."""
    out: dict[str, list[str]] = {}
    for split in ("train", "test"):
        sp_dir = cache_root / split
        if not sp_dir.is_dir():
            raise FileNotFoundError(f"Cache split directory missing: {sp_dir}")
        ids = sorted(
            p.name
            for p in sp_dir.iterdir()
            if p.is_dir() and (p / "image.npy").is_file() and (p / "meta.json").is_file()
        )
        out[split] = ids
    return out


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


def _write_variant_npz(
    out_npz: Path,
    variant: str,
    image: np.ndarray,
    brain: np.ndarray,
    seg: np.ndarray | None,
) -> None:
    """Write one case npz archive using variant A, B, or C."""
    payload: dict[str, np.ndarray] = {"brain": brain}
    if seg is not None:
        payload["seg"] = seg

    if variant == "A":
        payload["image"] = image
        np.savez_compressed(out_npz, **payload)
    elif variant == "B":
        payload["image_planes"] = encode_float16_planes(image)
        np.savez_compressed(out_npz, **payload)
    elif variant == "C":
        payload["image"] = image
        np.savez(out_npz, **payload)
    else:
        raise ValueError(f"Unknown variant '{variant}'")


def _load_variant_image(npz_path: Path, variant: str) -> np.ndarray:
    """Load and decode image from a benchmark npz file."""
    with np.load(npz_path, allow_pickle=False) as archive:
        if variant == "B":
            return decode_float16_planes(archive["image_planes"])
        return archive["image"]


def run_benchmark(
    cache_root: Path,
    pack_root: Path,
    seed: int = 42,
    n_train: int = 9,
    n_test: int = 3,
    n_loads_per_case: int = 10,
) -> tuple[dict[str, dict[str, Any]], str, float]:
    """Step 1: Benchmark variants A, B, C on 12 sampled cases and apply decision rule."""
    cases_by_split = _discover_cache_cases(cache_root)
    rng = random.Random(seed)
    sample_train = rng.sample(cases_by_split["train"], n_train)
    sample_test = rng.sample(cases_by_split["test"], n_test)
    sample_cases = [("train", cid) for cid in sample_train] + [("test", cid) for cid in sample_test]

    bench_dir = pack_root / "_bench_tmp"
    if bench_dir.exists():
        shutil.rmtree(bench_dir)
    bench_dir.mkdir(parents=True, exist_ok=True)

    variants = ("A", "B", "C")
    metrics: dict[str, dict[str, list[float]]] = {
        v: {"sizes_bytes": [], "write_ms": [], "case_median_load_ms": []}
        for v in variants
    }

    print(f"=== Step 1: Benchmark on {len(sample_cases)} cases ({n_train} train + {n_test} test, seed={seed}) ===", flush=True)
    try:
        for split, cid in sample_cases:
            cdir = cache_root / split / cid
            image = np.load(cdir / "image.npy", allow_pickle=False)
            brain = np.load(cdir / "brain.npy", allow_pickle=False)
            seg = np.load(cdir / "seg.npy", allow_pickle=False) if split == "train" else None
            orig_bits = image.view(np.uint16)

            for v in variants:
                out_npz = bench_dir / f"{cid}_{v}.npz"
                t0 = time.perf_counter()
                _write_variant_npz(out_npz, v, image, brain, seg)
                write_ms = (time.perf_counter() - t0) * 1000.0
                sz_bytes = float(out_npz.stat().st_size)

                load_times_ms: list[float] = []
                for rep in range(n_loads_per_case):
                    tl0 = time.perf_counter()
                    loaded_img = _load_variant_image(out_npz, v)
                    load_times_ms.append((time.perf_counter() - tl0) * 1000.0)
                    if rep == 0:
                        assert loaded_img.dtype == np.float16, f"{cid} {v}: dtype mismatch"
                        assert np.array_equal(loaded_img.view(np.uint16), orig_bits), (
                            f"{cid} {v}: bit-exact decode failure in benchmark"
                        )
                    del loaded_img

                metrics[v]["sizes_bytes"].append(sz_bytes)
                metrics[v]["write_ms"].append(write_ms)
                metrics[v]["case_median_load_ms"].append(float(np.median(load_times_ms)))

            del image, brain, seg
    finally:
        if bench_dir.exists():
            shutil.rmtree(bench_dir)

    mean_c_bytes = float(np.mean(metrics["C"]["sizes_bytes"]))
    summary: dict[str, dict[str, Any]] = {}
    for v in variants:
        mean_bytes = float(np.mean(metrics[v]["sizes_bytes"]))
        mean_mb = mean_bytes / BYTES_PER_MB
        ratio_vs_c = mean_bytes / mean_c_bytes
        mean_write_ms = float(np.mean(metrics[v]["write_ms"]))
        median_load_ms = float(np.median(metrics[v]["case_median_load_ms"]))
        mean_load_ms = float(np.mean(metrics[v]["case_median_load_ms"]))
        extrap_gb = (mean_bytes * TOTAL_DATASET_CASES) / BYTES_PER_GB
        summary[v] = {
            "mean_bytes": mean_bytes,
            "mean_mb": round(mean_mb, 3),
            "ratio_vs_C": round(ratio_vs_c, 4),
            "mean_write_ms": round(mean_write_ms, 2),
            "median_load_ms": round(median_load_ms, 2),
            "mean_load_ms": round(mean_load_ms, 2),
            "extrapolated_572_gb": round(extrap_gb, 3),
            "eligible_le_300ms": median_load_ms <= MAX_MEDIAN_LOAD_MS,
        }

    # Mechanical decision rule: smallest mean size among variants with median load <= 300 ms/case
    eligible = [v for v in variants if summary[v]["eligible_le_300ms"]]
    if not eligible:
        raise RuntimeError(
            f"No variant met median load time <= {MAX_MEDIAN_LOAD_MS} ms/case: {summary}"
        )
    chosen = min(eligible, key=lambda v: summary[v]["mean_bytes"])
    extrapolated_gb = float(summary[chosen]["extrapolated_572_gb"])

    print("\n| Variant | Mean Size (MiB/case) | Ratio vs C | Mean Write (ms/case) | Median Load (ms/case) | Mean Load (ms/case) | Extrap 572 (GiB) | <= 300 ms? |", flush=True)
    print("|---|---:|---:|---:|---:|---:|---:|---|", flush=True)
    for v in variants:
        s = summary[v]
        print(
            f"| {v} | {s['mean_mb']:.3f} | {s['ratio_vs_C']:.4f} | {s['mean_write_ms']:.2f} | "
            f"{s['median_load_ms']:.2f} | {s['mean_load_ms']:.2f} | {s['extrapolated_572_gb']:.3f} | {s['eligible_le_300ms']} |",
            flush=True,
        )
    print(f"\nChosen variant by decision rule: {chosen} (extrapolated 572-case total = {extrapolated_gb:.3f} GiB)", flush=True)
    return summary, chosen, extrapolated_gb


def _is_valid_packed_case(npz_path: Path, meta_path: Path, variant: str, split: str) -> bool:
    """Verify existing packed npz + meta.json open cleanly and contain expected keys."""
    if not npz_path.is_file() or not meta_path.is_file():
        return False
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            json.load(f)
        img_key = "image_planes.npy" if variant == "B" else "image.npy"
        expected = {img_key, "brain.npy"}
        if split == "train":
            expected.add("seg.npy")
        with zipfile.ZipFile(npz_path, "r") as zf:
            names = set(zf.namelist())
            if not expected.issubset(names):
                return False
            if zf.testzip() is not None:
                return False
        return True
    except Exception:
        return False


def _worker_pack_case(task: dict[str, Any]) -> dict[str, Any]:
    """Pack a single case into pack_root/<split>/<case_id>.npz and copy meta.json."""
    cid = task["case_id"]
    split = task["split"]
    variant = task["variant"]
    cache_dir = Path(task["cache_dir"])
    out_npz = Path(task["out_npz"])
    out_meta = Path(task["out_meta"])

    try:
        image = np.load(cache_dir / "image.npy", allow_pickle=False)
        brain = np.load(cache_dir / "brain.npy", allow_pickle=False)
        seg = np.load(cache_dir / "seg.npy", allow_pickle=False) if split == "train" else None

        out_npz.parent.mkdir(parents=True, exist_ok=True)
        out_meta.parent.mkdir(parents=True, exist_ok=True)

        tmp_npz = out_npz.with_suffix(".tmp.npz")
        _write_variant_npz(tmp_npz, variant, image, brain, seg)
        tmp_npz.replace(out_npz)
        shutil.copy2(cache_dir / "meta.json", out_meta)

        del image, brain, seg
        return {"ok": True, "case_id": cid, "split": split}
    except Exception:
        return {
            "ok": False,
            "case_id": cid,
            "split": split,
            "traceback": traceback.format_exc(),
        }


def _worker_verify_bit_exact(task: dict[str, Any]) -> dict[str, Any]:
    """Compare packed case loaded via cache_io.load_case against raw cached .npy files."""
    cid = task["case_id"]
    split = task["split"]
    cache_root = Path(task["cache_root"])
    pack_root = Path(task["pack_root"])
    cdir = cache_root / split / cid

    try:
        loaded = load_case(pack_root, cid, split, load_seg=(split == "train"))
        orig_img = np.load(cdir / "image.npy", allow_pickle=False)
        orig_brain = np.load(cdir / "brain.npy", allow_pickle=False)

        img_ok = (
            loaded["image"].dtype == np.float16
            and orig_img.dtype == np.float16
            and np.array_equal(loaded["image"].view(np.uint16), orig_img.view(np.uint16))
        )
        brain_ok = (
            loaded["brain"].dtype == np.uint8
            and orig_brain.dtype == np.uint8
            and np.array_equal(loaded["brain"], orig_brain)
        )
        seg_ok = True
        if split == "train":
            orig_seg = np.load(cdir / "seg.npy", allow_pickle=False)
            seg_ok = (
                loaded["seg"] is not None
                and loaded["seg"].dtype == np.uint8
                and np.array_equal(loaded["seg"], orig_seg)
            )
            del orig_seg

        del loaded, orig_img, orig_brain
        return {
            "ok": img_ok and brain_ok and seg_ok,
            "case_id": cid,
            "split": split,
            "img_ok": img_ok,
            "brain_ok": brain_ok,
            "seg_ok": seg_ok,
        }
    except Exception as exc:
        return {
            "ok": False,
            "case_id": cid,
            "split": split,
            "error": f"{type(exc).__name__}: {exc}",
        }


def build_manifest(pack_root: Path, variant: str) -> dict[str, Any]:
    """Write pack_root/MANIFEST.json with relative path, size, sha256, and variant."""
    manifest_path = pack_root / "MANIFEST.json"
    entries: list[dict[str, Any]] = []
    total_bytes = 0

    all_files = sorted(
        (
            p
            for p in pack_root.rglob("*")
            if p.is_file() and p.name != "MANIFEST.json" and not p.name.startswith("_tmp_")
        ),
        key=lambda p: p.relative_to(pack_root).as_posix(),
    )
    for fpath in all_files:
        rel = fpath.relative_to(pack_root).as_posix()
        sz = int(fpath.stat().st_size)
        total_bytes += sz
        entries.append({
            "relative_path": rel,
            "size_bytes": sz,
            "sha256": _sha256_file(fpath),
            "variant": variant,
        })

    manifest = {
        "variant": variant,
        "num_files": len(entries),
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / BYTES_PER_GB, 4),
        "files": entries,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def run_validation(
    cache_root: Path,
    pack_root: Path,
    manifest: dict[str, Any],
    n_workers: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Validation checks 2, 3, and 4 on the packed dataset."""
    cases_by_split = _discover_cache_cases(cache_root)
    tasks = [
        {"case_id": cid, "split": split, "cache_root": str(cache_root), "pack_root": str(pack_root)}
        for split in ("train", "test")
        for cid in cases_by_split[split]
    ]

    print(f"\n=== Validation: Bit-exact check on {len(tasks)} cases via cache_io.load_case ===", flush=True)
    mismatches: list[dict[str, Any]] = []
    if n_workers <= 1:
        for idx, t in enumerate(tasks, start=1):
            res = _worker_verify_bit_exact(t)
            if not res["ok"]:
                mismatches.append(res)
            if idx % 100 == 0 or idx == len(tasks):
                print(f"Bit-exact verified: {idx}/{len(tasks)}", flush=True)
    else:
        with mp.Pool(processes=n_workers, maxtasksperchild=40) as pool:
            for idx, res in enumerate(pool.imap(_worker_verify_bit_exact, tasks, chunksize=4), start=1):
                if not res["ok"]:
                    mismatches.append(res)
                if idx % 100 == 0 or idx == len(tasks):
                    print(f"Bit-exact verified: {idx}/{len(tasks)}", flush=True)

    print(f"Bit-exact mismatches: {len(mismatches)}", flush=True)
    assert len(mismatches) == 0, f"Bit-exact mismatches found: {mismatches[:5]}"

    # Re-hash 10 random packed files against MANIFEST.json
    rng = random.Random(seed)
    npz_entries = [e for e in manifest["files"] if e["relative_path"].endswith(".npz")]
    sample_entries = rng.sample(npz_entries, min(10, len(npz_entries)))
    rehash_failures: list[str] = []
    for e in sample_entries:
        p = pack_root / e["relative_path"]
        actual_sz = int(p.stat().st_size)
        actual_sha = _sha256_file(p)
        if actual_sz != e["size_bytes"] or actual_sha != e["sha256"]:
            rehash_failures.append(e["relative_path"])
    print(f"Manifest re-hash check (10 random packed .npz files): failures={len(rehash_failures)}", flush=True)
    assert len(rehash_failures) == 0, f"Manifest hash mismatch: {rehash_failures}"

    # Time 20 random load_case calls
    all_case_tuples = [(sp, cid) for sp in ("train", "test") for cid in cases_by_split[sp]]
    bench_sample = rng.sample(all_case_tuples, min(20, len(all_case_tuples)))
    load_times_ms: list[float] = []
    for sp, cid in bench_sample:
        t0 = time.perf_counter()
        loaded = load_case(pack_root, cid, sp, load_seg=(sp == "train"))
        load_times_ms.append((time.perf_counter() - t0) * 1000.0)
        del loaded

    med_ms = float(np.median(load_times_ms))
    mean_ms = float(np.mean(load_times_ms))
    min_ms = float(np.min(load_times_ms))
    max_ms = float(np.max(load_times_ms))
    print(
        f"load_case timing (20 random calls): median={med_ms:.2f} ms/case, "
        f"mean={mean_ms:.2f} ms/case, range=[{min_ms:.2f}, {max_ms:.2f}] ms",
        flush=True,
    )

    return {
        "bit_exact_cases_checked": len(tasks),
        "bit_exact_mismatches": len(mismatches),
        "rehash_checked": len(sample_entries),
        "rehash_failures": len(rehash_failures),
        "load_case_20_median_ms": round(med_ms, 2),
        "load_case_20_mean_ms": round(mean_ms, 2),
        "load_case_20_min_ms": round(min_ms, 2),
        "load_case_20_max_ms": round(max_ms, 2),
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark lossless compression and pack preprocessed glioma cache into ./pack/."
    )
    parser.add_argument("--cache-root", type=Path, default=Path("cache"))
    parser.add_argument("--pack-root", type=Path, default=Path("pack"))
    parser.add_argument("--n-workers", type=int, default=3, help="Workers (default 3, max 4)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Re-pack existing valid files")
    parser.add_argument("--benchmark-only", action="store_true", help="Run Step 1 benchmark only")
    return parser.parse_args()


def main() -> None:
    """Execute Step 1 benchmark, decision rule, Step 2 packing, manifest, and validation."""
    args = parse_args()
    n_workers = max(1, min(4, int(args.n_workers)))
    cache_root: Path = args.cache_root
    pack_root: Path = args.pack_root
    pack_root.mkdir(parents=True, exist_ok=True)

    bench_summary, chosen, extrap_gb = run_benchmark(
        cache_root=cache_root,
        pack_root=pack_root,
        seed=args.seed,
    )

    if args.benchmark_only:
        print("\n--benchmark-only set; stopping after Step 1.", flush=True)
        return

    if extrap_gb > MAX_PACK_SIZE_GB:
        print(
            f"\nSTOPPING: Extrapolated 572-case size ({extrap_gb:.3f} GiB) exceeds {MAX_PACK_SIZE_GB} GiB.",
            flush=True,
        )
        return

    print(f"\n=== Step 2: Packing all 572 cases with variant '{chosen}' (n_workers={n_workers}) ===", flush=True)
    t_pack_start = time.perf_counter()
    cases_by_split = _discover_cache_cases(cache_root)

    tasks: list[dict[str, Any]] = []
    skipped = 0
    for split in ("train", "test"):
        for cid in cases_by_split[split]:
            out_npz = pack_root / split / f"{cid}.npz"
            out_meta = pack_root / "meta" / f"{cid}.json"
            if not args.overwrite and _is_valid_packed_case(out_npz, out_meta, chosen, split):
                skipped += 1
                continue
            tasks.append({
                "case_id": cid,
                "split": split,
                "variant": chosen,
                "cache_dir": str(cache_root / split / cid),
                "out_npz": str(out_npz),
                "out_meta": str(out_meta),
            })

    print(f"Queued={len(tasks)} | skipped_valid={skipped}", flush=True)
    processed = 0
    error_logs: list[str] = []

    if tasks:
        if n_workers <= 1:
            for idx, t in enumerate(tasks, start=1):
                res = _worker_pack_case(t)
                if res["ok"]:
                    processed += 1
                else:
                    error_logs.append(f"=== {res['split']}/{res['case_id']} ===\n{res['traceback']}")
                if idx % 50 == 0 or idx == len(tasks):
                    print(
                        f"Pack progress: {idx}/{len(tasks)} | elapsed={time.perf_counter() - t_pack_start:.1f}s",
                        flush=True,
                    )
        else:
            with mp.Pool(processes=n_workers, maxtasksperchild=30) as pool:
                for idx, res in enumerate(pool.imap(_worker_pack_case, tasks, chunksize=2), start=1):
                    if res["ok"]:
                        processed += 1
                    else:
                        error_logs.append(f"=== {res['split']}/{res['case_id']} ===\n{res['traceback']}")
                    if idx % 50 == 0 or idx == len(tasks):
                        print(
                            f"Pack progress: {idx}/{len(tasks)} | elapsed={time.perf_counter() - t_pack_start:.1f}s",
                            flush=True,
                        )

    err_log_path = pack_root / "pack_errors.log"
    if error_logs:
        err_log_path.write_text("\n".join(error_logs), encoding="utf-8")
    elif not err_log_path.exists():
        err_log_path.write_text("", encoding="utf-8")

    # Copy top-level metadata files into ./pack/
    for fname in ("split_v1.json", "preprocess_config.json", "index.csv"):
        src_f = cache_root / fname
        if not src_f.is_file():
            raise FileNotFoundError(f"Expected metadata file missing: {src_f}")
        shutil.copy2(src_f, pack_root / fname)

    pack_wall_sec = round(time.perf_counter() - t_pack_start, 2)
    manifest = build_manifest(pack_root, chosen)
    print(
        f"Packing finished in {pack_wall_sec}s | processed={processed} | skipped={skipped} | "
        f"failed={len(error_logs)} | total_pack_size={manifest['total_size_gb']} GiB "
        f"({manifest['total_size_bytes']} bytes, {manifest['num_files']} files)",
        flush=True,
    )

    assert len(error_logs) == 0, f"Packing failed for {len(error_logs)} cases; see {err_log_path}"
    val_summary = run_validation(cache_root, pack_root, manifest, n_workers=n_workers, seed=args.seed)
    print("\n=== SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "chosen_variant": chosen,
                "benchmark": bench_summary,
                "pack_wall_time_sec": pack_wall_sec,
                "total_pack_size_bytes": manifest["total_size_bytes"],
                "total_pack_size_gb": manifest["total_size_gb"],
                "validation": val_summary,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
