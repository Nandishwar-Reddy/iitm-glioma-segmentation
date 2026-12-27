#!/usr/bin/env python3
"""Headless smoke tests (AppTest + HTTP/Playwright + GPU VRAM & timing) for app/app.py."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import subprocess
import time
import urllib.request
from pathlib import Path

import torch
from streamlit.testing.v1 import AppTest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.pipeline_bridge import load_case_from_folder_or_id, run_full_demo_case  # noqa: E402


def run_apptest_suite() -> list[str]:
    passed: list[str] = []

    # 1. Default Clean precomputed case
    at = AppTest.from_file(str(_PROJECT_ROOT / "app" / "app.py"), default_timeout=90)
    at.run()
    assert not at.exception, f"Default page exception: {at.exception}"
    titles = [t.value for t in at.title]
    assert any("R2-0095" in x for x in titles), f"Expected R2-0095 title, got {titles}"
    assert len(at.tabs) >= 10, f"Expected 10 stage tabs, got {len(at.tabs)}"
    passed.append("AppTest_clean_walkthrough_10_tabs")

    # 2. Switch simulation to Drop Modality (default Target Modality = T1c)
    sim_sb = [sb for sb in at.sidebar.selectbox if sb.label == "Simulation Type"][0]
    sim_sb.set_value("drop_modality").run()
    assert not at.exception, f"drop_t1c exception: {at.exception}"
    cap_txt = " ".join(c.value for c in at.caption)
    assert "robust1_ema" in cap_txt, f"Expected robust1_ema route on drop_t1c, got {cap_txt}"
    passed.append("AppTest_drop_t1c_precomputed_routing")

    # 3. Switch to Failure Atlas page
    page_radio = [r for r in at.sidebar.radio if r.label == "Page"][0]
    page_radio.set_value("Failure Atlas").run()
    assert not at.exception, f"Failure Atlas exception: {at.exception}"
    assert any("Failure Atlas" in t.value for t in at.title), "Failure Atlas title missing"
    assert len(at.dataframe) >= 1, "Failure Atlas summary table missing"
    passed.append("AppTest_failure_atlas_page")

    # 4. Graceful error handling on invalid custom folder path
    page_radio = [r for r in at.sidebar.radio if r.label == "Page"][0]
    page_radio.set_value("Case Walkthrough").run()
    src_radio = [r for r in at.sidebar.radio if r.label == "Case Source"][0]
    src_radio.set_value("Custom Folder Path").run()
    ti = [t for t in at.sidebar.text_input if "Case Folder Path" in t.label][0]
    ti.set_value("nonexistent_dir_xyz").run()
    btn = [b for b in at.sidebar.button if "Run / Load Pipeline" in b.label][0]
    btn.click().run()
    assert not at.exception, f"Error handling threw uncaught exception: {at.exception}"
    assert len(at.error) >= 1, "Expected st.error diagnostic message on missing directory"
    passed.append("AppTest_missing_folder_graceful_error")

    return passed


def run_live_vram_and_timing_test() -> dict[str, float]:
    """Run one un-cached live simulation (gaussian_blur mild) and verify VRAM < 3 GB and wall < 90s."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _, raw_clean, hdr, gt_crop, c0_gt, c1_gt = load_case_from_folder_or_id(case_id="R2-0095")
    t0 = time.perf_counter()
    res = run_full_demo_case(
        case_id="R2-0095",
        raw_clean=raw_clean,
        header_info=hdr,
        sim_cfg={"sim_type": "gaussian_blur", "severity": 0.2},
        gt_crop=gt_crop,
        c0_gt=c0_gt,
        c1_gt=c1_gt,
        include_old_comparison=True,
        tta="none",
    )
    wall = time.perf_counter() - t0
    assert res["status"] == "ok", f"Live run failed: {res.get('error')}"
    assert wall < 90.0, f"Live run took {wall:.2f}s >= 90s"
    peak_gb = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
    assert peak_gb < 3.0, f"Peak VRAM {peak_gb:.2f} GB >= 3.0 GB"
    return {"live_wall_sec": round(wall, 2), "peak_vram_gb": round(peak_gb, 3)}


def run_playwright_http_and_screenshots(port: int = 8509) -> tuple[list[str], list[str], list[str]]:
    """Launch real Streamlit HTTP server, verify offline assets, and capture Verdict screenshots."""
    from playwright.sync_api import sync_playwright

    screens_dir = _PROJECT_ROOT / "app" / "screens"
    screens_dir.mkdir(parents=True, exist_ok=True)
    clean_png = screens_dir / "verdict_clean.png"
    drop_png = screens_dir / "verdict_drop_t1c.png"
    atlas_png = screens_dir / "failure_atlas.png"

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(_PROJECT_ROOT / "app" / "app.py"),
        "--server.headless",
        "true",
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    external_urls: list[str] = []
    passed: list[str] = []
    try:
        url = f"http://localhost:{port}"
        ok = False
        for _ in range(45):
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    if resp.status == 200:
                        ok = True
                        break
            except Exception:
                time.sleep(1.0)
        assert ok, f"Streamlit server did not respond 200 on {url}"
        passed.append("HTTP_localhost_200")

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1440, "height": 1000})
            page = context.new_page()

            def _on_req(req) -> None:
                u = req.url
                if not (
                    u.startswith(f"http://localhost:{port}")
                    or u.startswith(f"http://127.0.0.1:{port}")
                    or u.startswith("ws://localhost:")
                    or u.startswith("ws://127.0.0.1:")
                    or u.startswith("data:")
                    or u.startswith("blob:")
                ):
                    external_urls.append(u)

            page.on("request", _on_req)
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
            try:
                page.locator("h1").filter(has_text="R2-0095").wait_for(timeout=45000)
            except Exception:
                print("DEBUG page text:", page.locator("body").inner_text()[:1500], flush=True)
                raise

            # Click Stage 9 Verdict Card on Clean
            page.get_by_role("tab", name="9. Verdict Card").click()
            page.get_by_text("Verdict: OK", exact=True).wait_for(timeout=30000)
            time.sleep(1.0)
            page.screenshot(path=str(clean_png), full_page=False)
            passed.append("Playwright_verdict_clean_screenshot")

            # Also spot-check Stage 6 Prediction & Stage 7 Uncertainty Plotly rendering
            page.get_by_role("tab", name="6. Prediction").click()
            page.get_by_text("Segmentation Source").wait_for(timeout=15000)
            page.get_by_role("tab", name="7. Uncertainty & OOD").click()
            page.get_by_text("Inter-Model Disagreement:").wait_for(timeout=15000)
            passed.append("Playwright_prediction_and_uncertainty_tabs")

            # Switch Simulation Type to Drop Modality (T1c)
            sim_wrap = page.locator("[data-testid='stSidebar']").get_by_text("Clean (none)").first
            sim_wrap.click()
            page.get_by_role("option", name="Drop Modality").click()
            page.locator("[data-testid='stAppViewContainer']").get_by_text("robust1_ema").first.wait_for(timeout=30000)
            page.get_by_role("tab", name="9. Verdict Card").click()
            page.get_by_text("Verdict: REVIEW", exact=True).wait_for(timeout=30000)
            time.sleep(1.0)
            page.screenshot(path=str(drop_png), full_page=False)
            passed.append("Playwright_verdict_drop_t1c_screenshot")

            # Switch to Failure Atlas page
            page.locator("[data-testid='stSidebar']").get_by_text("Failure Atlas").click()
            page.locator("h1").filter(has_text="Failure Atlas").wait_for(timeout=30000)
            time.sleep(1.5)
            page.screenshot(path=str(atlas_png), full_page=False)
            passed.append("Playwright_failure_atlas_render")

            browser.close()

        assert len(external_urls) == 0, f"Detected external/CDN requests: {external_urls}"
        passed.append("Playwright_zero_external_CDN_requests")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()

    return passed, [str(clean_png), str(drop_png), str(atlas_png)], external_urls


def main() -> None:
    t0 = time.perf_counter()
    print("=== 1. Live Run Timing & VRAM (<3 GB, <90s) ===", flush=True)
    vram_res = run_live_vram_and_timing_test()
    print(f"PASSED Live Run: {vram_res}", flush=True)

    print("\n=== 2. Streamlit AppTest Smoke Suite ===", flush=True)
    app_passed = run_apptest_suite()
    for p in app_passed:
        print(f"  PASSED {p}", flush=True)

    print("\n=== 3. Real HTTP + Playwright Screenshots & Offline Audit ===", flush=True)
    pw_passed, shots, ext = run_playwright_http_and_screenshots(port=8509)
    for p in pw_passed:
        print(f"  PASSED {p}", flush=True)
    print("Screenshots saved:", shots, flush=True)
    print("External URLs requested:", ext, flush=True)
    print(f"All headless tests passed in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
