"""Capture screenshots of the running system with a headless browser.

Requires: pip install playwright && python -m playwright install chromium

Usage:
    python scripts/take_screenshots.py --targets mlflow swagger streamlit
    python scripts/take_screenshots.py --targets terminal --terminal-cmd "docker compose ps" \
        --terminal-name docker_running.png
"""

import argparse
import html
import json
import subprocess
from pathlib import Path
from typing import Any

from playwright.sync_api import Page, sync_playwright

OUT = Path("screenshots")
SAMPLE_REQUEST: dict[str, Any] = {"instances": [json.loads(Path("screenshots/sample_house.json").read_text())]}


def shot_mlflow(page: Page, base: str) -> None:
    """Screenshot the MLflow experiment runs page and the model registry."""
    page.goto(f"{base}/#/experiments", wait_until="load")
    page.wait_for_timeout(2500)
    page.get_by_text("house-prices", exact=True).first.click()
    page.get_by_text("Training runs").first.click()
    page.wait_for_timeout(2000)
    close_buttons = page.get_by_role("button", name="Close")
    if close_buttons.count() > 0:
        close_buttons.first.click()
    page.wait_for_selector("text=flawless-shoat", timeout=60000)
    page.wait_for_timeout(2000)
    page.screenshot(path=str(OUT / "mlflow_dashboard.png"), full_page=True)
    page.get_by_text("flawless-shoat", exact=False).first.click()
    page.wait_for_selector("text=Parameters", timeout=60000)
    page.wait_for_timeout(2500)
    page.screenshot(path=str(OUT / "mlflow_run_detail.png"), full_page=True)
    page.goto(f"{base}/#/models", wait_until="load")
    page.wait_for_timeout(2500)
    page.screenshot(path=str(OUT / "mlflow_model_registry.png"), full_page=True)


def shot_swagger(page: Page, base: str) -> None:
    """Screenshot Swagger UI and the result of executing POST /predict."""
    page.goto(f"{base}/docs", wait_until="load")
    page.wait_for_timeout(1500)
    page.screenshot(path=str(OUT / "api_swagger.png"), full_page=True)

    page.locator("#operations-Model-predict_predict_post .opblock-summary").click()
    page.get_by_role("button", name="Try it out").click()
    body = page.locator(".body-param__text").first
    body.fill(json.dumps(SAMPLE_REQUEST, indent=2))
    page.get_by_role("button", name="Execute").click()
    page.wait_for_selector(".live-responses-table .response-col_status", timeout=60000)
    page.wait_for_timeout(1500)
    page.locator("#operations-Model-predict_predict_post").screenshot(path=str(OUT / "api_predict_swagger.png"))


def shot_streamlit(page: Page, base: str) -> None:
    """Screenshot the Streamlit health page and the Evidently drift report."""
    page.goto(base, wait_until="load")
    page.wait_for_selector("text=Recent Predictions", timeout=90000)
    page.wait_for_timeout(2000)
    page.screenshot(path=str(OUT / "streamlit_health.png"), full_page=True)

    page.get_by_text("Drift Report").first.click()
    page.wait_for_selector("text=Data Drift Report", timeout=60000)
    page.wait_for_timeout(1500)
    page.get_by_role("button", name="Generate Drift Report").click()
    page.wait_for_selector("text=Report saved", timeout=180000)
    frame = page.frame_locator("iframe").first
    frame.locator("text=Drift").first.wait_for(timeout=120000)
    page.wait_for_timeout(4000)
    page.screenshot(path=str(OUT / "streamlit_dashboard.png"), full_page=True)


def shot_terminal(page: Page, command: str, name: str) -> None:
    """Run a command and render its real output as a terminal-style image."""
    result = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
    text = f"$ {command}\n{result.stdout}{result.stderr}"
    page.set_content(
        "<body style='background:#1e1e1e;color:#d4d4d4;padding:20px;margin:0'>"
        f"<pre style='font:14px Consolas,monospace'>{html.escape(text)}</pre></body>"
    )
    page.screenshot(path=str(OUT / name), full_page=True)


def main() -> None:
    """Parse arguments and capture the requested screenshots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", required=True)
    parser.add_argument("--mlflow", default="http://127.0.0.1:5000")
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--streamlit", default="http://127.0.0.1:8501")
    parser.add_argument("--terminal-cmd", default="")
    parser.add_argument("--terminal-name", default="terminal.png")
    args = parser.parse_args()

    OUT.mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1500, "height": 950})
        if "mlflow" in args.targets:
            shot_mlflow(page, args.mlflow)
        if "swagger" in args.targets:
            shot_swagger(page, args.api)
        if "streamlit" in args.targets:
            shot_streamlit(page, args.streamlit)
        if "terminal" in args.targets:
            shot_terminal(page, args.terminal_cmd, args.terminal_name)
        browser.close()


if __name__ == "__main__":
    main()
