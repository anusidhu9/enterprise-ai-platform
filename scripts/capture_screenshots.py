"""Capture documentation screenshots of the running app.

Seeds demo data through the API (sample document, dataset, a workflow run and
some generated content), then screenshots each page with a headless browser.

Prerequisites: backend and frontend running, and
    pip install playwright && python -m playwright install chromium

Usage:
    python scripts/capture_screenshots.py --backend http://localhost:8000 \
        --frontend http://localhost:8501 --out docs/screenshots

Use a scratch database for the backend (DATABASE_URL) so demo data does not
end up in your own workspace.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "sample_data"

# (file name, url path, (role, name) of a tab or button to click first or None, wait-for text)
SHOTS = [
    ("01_home.png", "", None, "Last 30 days"),  # the default page lives at the root
    # Open the seeded conversation so the shot shows the model's reply.
    ("02_assistant.png", "assistant", ("button", "What is the marketing"),
     "What is the marketing budget for the launch?"),
    ("03_content.png", "content", None, "Content type"),
    ("04_documents.png", "documents", ("tab", "Analysis"), "Action items"),
    ("05_analysis_findings.png", "analysis", ("tab", "Findings"), "Trends"),
    ("06_analysis_overview.png", "analysis", None, "Distribution"),
    ("07_workflows.png", "workflows", None, "Run workflow"),
    ("08_prompts.png", "prompts", None, "User prompt"),
    ("09_usage.png", "usage", None, "Calls per day"),
]


def seed(backend: str) -> None:
    # Local models can take minutes per call; a failed seed call must stop the run
    # rather than leave empty pages in the screenshots.
    api = httpx.Client(base_url=backend.rstrip("/") + "/api/v1", timeout=300,
                       event_hooks={"response": [lambda r: r.raise_for_status()]})
    if not api.get("/documents").json():
        doc = api.post("/documents", files={"file": ("meeting_notes.txt",
                                                     (SAMPLES / "meeting_notes.txt").read_bytes())}).json()
        api.post(f"/documents/{doc['document']['id']}/analyze")
        api.post("/datasets", files={"file": ("sales_2025.csv", (SAMPLES / "sales_2025.csv").read_bytes())})
        api.post("/content/generate", json={"content_type": "email", "topic": "Q3 launch timeline",
                                            "key_points": ["Beta opens 1 August", "GA on 15 September"]})
        conv = api.post("/assistant/conversations", json={"document_id": doc["document"]["id"]}).json()
        api.post(f"/assistant/conversations/{conv['id']}/messages",
                 json={"message": "What is the marketing budget for the launch?"})
        triage = next(w for w in api.get("/workflows").json() if w["name"] == "Support Ticket Triage")
        api.post(f"/workflows/{triage['id']}/runs", json={"input_text": (
            "URGENT: our production dashboard is down and the outage blocks the sales team. Please "
            "escalate immediately. Invoice INV-7781 for $4,200 was also charged twice.")})


def capture(frontend: str, out: Path) -> None:
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
        for name, path, click, wait_for in SHOTS:
            page.goto(f"{frontend.rstrip('/')}/{path}")
            page.wait_for_selector("[data-testid='stAppViewContainer']")
            if click:  # (role, text in its accessible name): a tab or button to open first
                role, label = click
                page.get_by_role(role, name=re.compile(re.escape(label))).first.click()
                page.mouse.move(1400, 990)  # park the pointer on empty space: no hover effects
            page.get_by_text(wait_for).first.wait_for(timeout=60_000)
            page.wait_for_timeout(1500)  # let charts finish animating
            page.screenshot(path=str(out / name), full_page=True)
            print(f"saved {out / name}")
        browser.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backend", default="http://localhost:8000")
    parser.add_argument("--frontend", default="http://localhost:8501")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "screenshots")
    parser.add_argument("--no-seed", action="store_true", help="Do not create demo data first")
    args = parser.parse_args()
    if not args.no_seed:
        seed(args.backend)
    capture(args.frontend, args.out)


if __name__ == "__main__":
    main()
