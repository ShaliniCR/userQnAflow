"""Capture screenshots of the running app with real models (Claude + Gemini + MongoDB).

Start the app first (`python app.py`), ingest the sample PDFs, then:
    python scripts/capture_screenshots.py [--url http://127.0.0.1:8000] [--out screenshots]

It walks the flow in the workflow diagram: a new question, a follow-up (memory + contextualization),
a topic change (context-bleeding guard), an off-topic query (skipped), a thumbs down with reasons,
and the feedback dashboard. Each run sends ~4 questions to the live models.

Research questions can be spaced --pace seconds apart (default 0 = no wait). Use --pace 21 with a Voyage
account on the free rate limit (3 requests/minute) so every answer is reranked instead of falling back.
"""
import argparse
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ANSWER_TIMEOUT = 180_000


def wait_answers(page, n):
    page.wait_for_function(f"document.querySelectorAll('.msg.assistant:not(.pending) .card').length >= {n}", timeout=ANSWER_TIMEOUT)


def show_top(page, idx, user=False):
    """Scroll so answer idx (or the question just above it) is at the top of the chat."""
    sel = ".msg.user" if user else ".msg.assistant:not(.pending)"
    page.locator(sel).nth(idx).evaluate("el => el.scrollIntoView({block: 'start'})")
    page.wait_for_timeout(300)


_last_research = [0.0]


def ask(page, text, n, pace=0.0, research=True):
    if research and pace:
        wait = _last_research[0] + pace - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_research[0] = time.time()
    page.fill("#question", text)
    page.keyboard.press("Enter")
    wait_answers(page, n)
    if research:
        card = page.locator(".msg.assistant:not(.pending)").nth(n - 1)
        used = card.locator(".badge", has_text="Voyage rerank").count() > 0
        print(f"answer {n}: reranker = {'Voyage' if used else 'heuristic (no Voyage badge)'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "screenshots"))
    ap.add_argument("--pace", type=float, default=0.0, help="min seconds between research questions (0 = no wait)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 960})
        page.goto(args.url)
        page.wait_for_selector("text=MongoDB connected")
        page.screenshot(path=str(out / "01_start.png"))

        ask(page, "How do GLP-1 receptor agonists cause weight loss, and how much weight do people lose in trials?", 1, args.pace)
        show_top(page, 0)
        page.screenshot(path=str(out / "02_answer_with_citations.png"))
        trace = page.locator("details.trace").last
        trace.evaluate("el => el.open = true")
        trace.evaluate("el => el.scrollIntoView({block: 'start'})")
        page.screenshot(path=str(out / "03_pipeline_trace.png"))
        trace.evaluate("el => el.open = false")

        ask(page, "What happens when people stop taking them?", 2, args.pace)
        show_top(page, 1, user=True)
        page.screenshot(path=str(out / "04_follow_up_with_memory.png"))

        ask(page, "Does the gut microbiome affect response to checkpoint inhibitors?", 3, args.pace)
        show_top(page, 2, user=True)
        page.screenshot(path=str(out / "05_topic_shift.png"))
        trace = page.locator("details.trace").last
        trace.evaluate("el => el.open = true")
        trace.evaluate("el => el.scrollIntoView({block: 'start'})")
        page.screenshot(path=str(out / "05b_topic_shift_trace.png"))
        trace.evaluate("el => el.open = false")

        ask(page, "Can you recommend a good pizza recipe?", 4, research=False)
        show_top(page, 3, user=True)
        page.screenshot(path=str(out / "06_off_topic_skipped.png"))

        target = page.locator(".msg.assistant").nth(1)
        target.scroll_into_view_if_needed()
        target.locator("[data-rate=down]").click()
        target.locator(".reason", has_text="Incomplete").click()
        target.locator("textarea").fill("Would like the regain numbers from the withdrawal trials too.")
        target.locator(".fb-form").scroll_into_view_if_needed()
        page.screenshot(path=str(out / "07_thumbs_down_feedback.png"))
        target.locator("button[type=submit]").click()
        page.wait_for_selector("text=Feedback recorded. Thank you.")
        page.locator(".msg.assistant").first.locator("[data-rate=up]").click()
        page.wait_for_timeout(5000)  # let the background summary refresh land

        page.click("[data-view=dashboard]")
        page.wait_for_selector("text=Recent thumbs-down feedback")
        page.screenshot(path=str(out / "08_feedback_dashboard.png"), full_page=True)
        browser.close()
    print("Screenshots saved to", out)


if __name__ == "__main__":
    main()
