#!/usr/bin/env python3
"""Offline finals-day readiness check: GPU, VRAM, RAM, disk space, packages, and asset SHA-256 hashes."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import ctypes
import hashlib
import importlib
import json
import platform
import shutil
from pathlib import Path
from typing import Any

# Expected byte sizes and SHA-256 digests of frozen Round-2 models, OOD refs, triage stats, and repair bundle
REQUIRED_ASSETS: dict[str, tuple[int, str]] = {
    "runs/big/last.pt": (470710369, "36dcd77c527899e862278e6ab810e1e408f2f182579f765eeff6c441b553d42b"),
    "runs/gc/best.pt": (55872349, "1523ef75c4a14016545cbdbf773b89040d2e53b18daf468d3b3396c4f81949b6"),
    "runs/robust1/best_ema.pt": (156904109, "1b8646b9d235201b05e2937cdf41c2b4362313779bed9c4067683dd4ba616952"),
    "runs/robust2/best_ema.pt": (156904109, "5a43518f241c78339836c50e53cb5314beb275d49b7cba384a9417bf187093fd"),
    "runs/guard/thresholds.json": (6217, "61169986aacaaac9d3949a64ae32c5256a86c5ad386f564ddf046778dc00006c"),
    "runs/guard/ood_ref_big_last.npz": (1039232, "b3dc2377b92f77b49dfadc92fc01cc9d49fa4f02f778adf6c3b92fa3015b1e80"),
    "runs/guard/ood_ref_gc_best.npz": (504212, "2a150ae69dab0f9c4785c8442741b6afe32043009ecbe3be11b094c1c96e1092"),
    "runs/guard/ood_ref_robust1_ema.npz": (1042042, "900532360fa8bd6dc54b8bfb8f5c2c40bfc4e5a3951f81919119a935ec1a252d"),
    "runs/guard/ood_ref_robust2_ema.npz": (1042212, "3994a0a078754b5544909b8778a130ea6bb22050caa6c754dafe2c1526f1c51c"),
    "runs/impact/ref_stats2.json": (37199, "f4a73a4bf56dfb484dd12c0fa8749fc9e6941cd5c6367aa6c35f89ed77d1dd26"),
    "runs/repair/repair_bundle.pkl": (3950995, "229ee2b72064b9eb0b53f108440488c87a518f7204f0c18fa4c83c842597e17e"),
}

REQUIRED_PACKAGES: tuple[str, ...] = (
    "torch",
    "numpy",
    "scipy",
    "nibabel",
    "pandas",
    "sklearn",
    "matplotlib",
    "streamlit",
    "plotly",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _windows_ram_gb() -> tuple[float | None, float | None]:
    if platform.system() != "Windows":
        return None, None

    class _MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = _MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
        return stat.ullTotalPhys / (1024 ** 3), stat.ullAvailPhys / (1024 ** 3)
    return None, None


def run_env_check(root: Path = Path("."), skip_hashes: bool = False, min_disk_gb: float = 10.0) -> dict[str, Any]:
    report: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "cwd": str(root.resolve()),
        "packages": {},
        "gpu": {},
        "memory": {},
        "disk": {},
        "assets": {},
        "passed": True,
        "warnings": [],
        "failures": [],
    }

    # 1. Offline package imports
    for pkg in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            report["packages"][pkg] = {"ok": True, "version": str(ver)}
        except Exception as exc:
            report["packages"][pkg] = {"ok": False, "error": str(exc)}
            report["failures"].append(f"Missing package: {pkg}")

    # 2. GPU & VRAM
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        gpu_info: dict[str, Any] = {
            "torch_version": torch.__version__,
            "cuda_available": cuda_ok,
        }
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024 ** 3)
            gpu_info["device_name"] = props.name
            gpu_info["vram_gb"] = round(vram_gb, 2)
            gpu_info["cuda_version"] = torch.version.cuda
            # Small CUDA tensor op check (offline sanity)
            t_test = torch.ones((2, 2), device="cuda")
            _ = float((t_test * 2.0).sum().item())
            del t_test
            torch.cuda.empty_cache()
        else:
            report["failures"].append("CUDA GPU not available")
        report["gpu"] = gpu_info
    except Exception as exc:
        report["failures"].append(f"PyTorch/CUDA check failed: {exc}")

    # 3. RAM & Disk Space
    tot_ram, free_ram = _windows_ram_gb()
    if tot_ram is not None and free_ram is not None:
        report["memory"] = {"total_ram_gb": round(tot_ram, 2), "free_ram_gb": round(free_ram, 2)}
        if free_ram < 2.0:
            report["warnings"].append(f"Low free system RAM: {free_ram:.2f} GB (< 2.0 GB)")

    du = shutil.disk_usage(root)
    free_disk_gb = du.free / (1024 ** 3)
    report["disk"] = {"free_gb": round(free_disk_gb, 2), "total_gb": round(du.total / (1024 ** 3), 2)}
    if free_disk_gb < min_disk_gb:
        report["warnings"].append(f"Low free disk space: {free_disk_gb:.2f} GB (< {min_disk_gb:.1f} GB)")

    # 4. Assets presence & SHA-256 verification
    for rel_p, (exp_size, exp_sha) in REQUIRED_ASSETS.items():
        fp = root / rel_p
        if not fp.is_file():
            report["assets"][rel_p] = {"ok": False, "error": "missing"}
            report["failures"].append(f"Missing required asset: {rel_p}")
            continue
        actual_size = fp.stat().st_size
        if actual_size != exp_size:
            report["assets"][rel_p] = {"ok": False, "size": actual_size, "expected_size": exp_size}
            report["failures"].append(f"Size mismatch for {rel_p}: {actual_size} != {exp_size}")
            continue
        if skip_hashes:
            report["assets"][rel_p] = {"ok": True, "size": actual_size, "sha256": "skipped"}
        else:
            actual_sha = _sha256_file(fp)
            ok = actual_sha == exp_sha
            report["assets"][rel_p] = {"ok": ok, "size": actual_size, "sha256": actual_sha}
            if not ok:
                report["failures"].append(f"SHA-256 mismatch for {rel_p}: {actual_sha} != {exp_sha}")

    report["passed"] = len(report["failures"]) == 0
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline finals-day environment & model hash verification.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--skip-hashes", action="store_true", help="Check file existence & sizes only (faster).")
    parser.add_argument("--min-disk-gb", type=float, default=10.0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = run_env_check(root=args.root, skip_hashes=args.skip_hashes, min_disk_gb=args.min_disk_gb)

    print("=== FINALS OFFLINE ENVIRONMENT CHECK ===", flush=True)
    print(f"OS / Python : {res['os']} | Python {res['python']}", flush=True)
    gpu = res["gpu"]
    if gpu.get("cuda_available"):
        print(f"GPU / VRAM  : {gpu['device_name']} | {gpu['vram_gb']:.2f} GB | torch {gpu['torch_version']} (CUDA {gpu.get('cuda_version')})", flush=True)
    else:
        print(f"GPU / VRAM  : UNAVAILABLE ({gpu})", flush=True)
    if res["memory"]:
        print(f"System RAM  : {res['memory']['free_ram_gb']:.2f} GB free / {res['memory']['total_ram_gb']:.2f} GB total", flush=True)
    print(f"Disk Free   : {res['disk']['free_gb']:.2f} GB free / {res['disk']['total_gb']:.2f} GB total", flush=True)

    pkg_bad = [k for k, v in res["packages"].items() if not v["ok"]]
    print(f"Packages    : {len(res['packages']) - len(pkg_bad)}/{len(res['packages'])} OK" + (f" (MISSING: {pkg_bad})" if pkg_bad else ""), flush=True)

    ok_assets = sum(1 for v in res["assets"].values() if v["ok"])
    print(f"Assets      : {ok_assets}/{len(REQUIRED_ASSETS)} verified ({'sizes only' if args.skip_hashes else 'size + SHA-256'})", flush=True)
    for k, v in res["assets"].items():
        tag = "OK" if v["ok"] else "FAIL"
        sha_s = str(v.get("sha256", ""))[:12]
        print(f"  [{tag}] {k:38s} | size={v.get('size', 'N/A'):>10} | sha={sha_s}", flush=True)

    if res["warnings"]:
        for w in res["warnings"]:
            print(f"[WARN] {w}", flush=True)
    if res["failures"]:
        for f in res["failures"]:
            print(f"[FAIL] {f}", flush=True)
    print(f"RESULT: {'READY' if res['passed'] else 'BLOCKED'}", flush=True)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
