"""Record the dashboard while tools/demo.sh runs (video + a screenshot every few seconds).

Runs in the official Playwright image (browsers included; add the Python package), e.g.
  docker run --rm --network host -v "$PWD/demo_capture:/out" -v "$PWD/tools:/tools" \
      mcr.microsoft.com/playwright/python:v1.49.0-noble \
      sh -c "pip install -q playwright==1.49.0 && python /tools/capture_dashboard.py --seconds 420"
"""
import argparse
import time

from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8050")
ap.add_argument("--seconds", type=int, default=420)
ap.add_argument("--every", type=float, default=5)
ap.add_argument("--out", default="/out")
a = ap.parse_args()

with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1600, "height": 900}, device_scale_factor=1.5,
                              record_video_dir=a.out, record_video_size={"width": 1600, "height": 900})
    page = ctx.new_page()
    page.goto(a.url)
    start = time.time()
    i = 0
    while time.time() - start < a.seconds:
        page.screenshot(path=f"{a.out}/frame_{i:03d}_{int(time.time() - start):04d}s.png")
        i += 1
        time.sleep(a.every)
    ctx.close()
    browser.close()
