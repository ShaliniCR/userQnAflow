"""Browser test: drives the chat UI end to end (question, citations, follow-up, thumbs down, dashboard).

Runs the real FastAPI app in-process with the offline fakes, so no keys are needed. Needs Google Chrome
or `playwright install chromium`; skipped otherwise. Screenshots go to screenshots/_e2e/.
"""
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn

pytestmark = pytest.mark.e2e
playwright_api = pytest.importorskip("playwright.sync_api")

SHOTS = Path(__file__).resolve().parent.parent / "screenshots" / "_e2e"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def server(qa):
    from qna.api import app
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(timeout=5)


@pytest.fixture
def page():
    with playwright_api.sync_playwright() as p:
        browser = None
        for kwargs in ({"channel": "chrome"}, {}):
            try:
                browser = p.chromium.launch(**kwargs)
                break
            except Exception:
                continue
        if browser is None:
            pytest.skip("No Chromium/Chrome available for Playwright")
        pg = browser.new_page(viewport={"width": 1440, "height": 900})
        yield pg
        browser.close()


def test_chat_flow_in_browser(server, page):
    SHOTS.mkdir(parents=True, exist_ok=True)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(server)
    page.wait_for_selector("text=MongoDB connected")

    # Suggestion chips are shown; ask the first question by typing it
    assert page.locator(".suggestions .chip").count() == 3
    page.fill("#question", "How do GLP-1 receptor agonists cause weight loss?")
    page.keyboard.press("Enter")
    page.wait_for_selector(".msg.assistant .answer")
    assert page.locator(".msg.assistant .source").count() >= 1
    assert page.locator(".msg.assistant .cite").count() == 2
    page.locator(".cite").first.click()
    # No pipeline internals in the chat: no tag row, no "how this answer was built" panel
    assert page.locator(".badge").count() == 0
    assert page.locator("details.trace").count() == 0
    assert "HyDE" not in page.inner_text("#messages")
    page.screenshot(path=str(SHOTS / "1_answer.png"))

    # Follow-up uses memory
    page.fill("#question", "What side effects do they have?")
    page.keyboard.press("Enter")
    page.wait_for_function("document.querySelectorAll('.msg.assistant:not(.pending) .answer').length === 2")
    assert page.inner_text("#memTopic") == "glp-1"

    # Thumbs down with reasons
    last = page.locator(".msg.assistant").last
    last.locator("[data-rate=down]").click()
    last.locator(".reason", has_text="Incomplete").click()
    last.locator("textarea").fill("Needs more on gallbladder events")
    page.screenshot(path=str(SHOTS / "2_feedback_form.png"))
    last.locator("button[type=submit]").click()
    page.wait_for_selector("text=Feedback recorded. Thank you.")

    # Off-topic is skipped politely
    page.fill("#question", "Give me a pasta recipe")
    page.click("#sendBtn")
    page.wait_for_function("document.querySelectorAll('.msg.assistant:not(.pending)').length === 3")
    assert "only answer research questions" in page.locator(".msg.assistant .answer").last.inner_text()

    # Dashboard shows the feedback
    page.click("[data-view=dashboard]")
    page.wait_for_selector("text=Recent thumbs-down feedback")
    body = page.inner_text("#dashBody")
    assert "Needs more on gallbladder events" in body
    assert "Incomplete" in body
    page.click("[data-toggle=reasons]")
    assert page.locator("#reasons-table").is_visible()
    page.screenshot(path=str(SHOTS / "3_dashboard.png"), full_page=True)

    # Reopen the conversation from the dashboard: history and feedback are restored
    page.click("[data-open]")
    page.wait_for_function("document.querySelectorAll('.msg.assistant:not(.pending)').length === 3")
    assert page.locator("details.trace").count() == 0
    assert page.locator(".icon-btn.on-down").count() == 1
    assert errors == []
