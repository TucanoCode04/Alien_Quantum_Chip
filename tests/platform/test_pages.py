"""The public pages: the landing page, the handout at /handout, /llms.txt, the event counters at /stats, and the
header that keeps search engines from listing the site. All of them show only what a team can already read."""

import json
import re
from datetime import datetime

from fastapi.testclient import TestClient

from qhack.platform import handout, pricing
from qhack.platform.settings import REPO_ROOT
from qhack.platform.ui import _json_for_script

from .conftest import Q0, SIMPLE_EXP, A, B, make_client

HANDOUT = (REPO_ROOT / "docs" / "participant_handout.md").read_text(encoding="utf-8")
START = datetime.fromisoformat("2026-12-12T12:00:00+01:00")
END = datetime.fromisoformat("2026-12-13T12:00:00+01:00")


def config(page: str) -> dict:
    found = re.search(r'<script id="cfg" type="application/json">(.*?)</script>', page, re.DOTALL)
    return json.loads(found.group(1))


# ---------- the landing page ----------


def test_the_landing_page_carries_only_public_facts(tmp_path):
    page = make_client(tmp_path, event_start=START, event_end=END).get("/").text
    assert config(page) == {
        "start": START.isoformat(),
        "end": END.isoformat(),
        "tasks": [{"id": "ghz5", "points": 250.0}, {"id": "w5", "points": 250.0}],
        "q0": Q0,
        "max_bonus": 175.0,  # 35 % of the task points, as the handout says
    }
    assert "{{" not in page  # every placeholder filled in
    assert re.search(r"up to\s+<b>175</b> points", page)
    assert "QUTOHACK 2026" in page and "HACKATHON" not in page.upper()
    for link in ('href="/handout"', 'href="/llms.txt"', 'href="/docs"', 'href="/openapi.json"'):
        assert link in page
    for name in ("qhack_client.py", "rabi_sweep.ipynb"):  # a click saves the file
        assert f'href="/client/{name}" download' in page
    assert '<meta name="robots" content="noindex, nofollow">' in page


def test_without_event_hours_the_page_shows_no_countdown(client):
    cfg = config(client.get("/").text)
    assert cfg["start"] is None and cfg["end"] is None


def test_page_data_cannot_close_its_script_element():
    text = _json_for_script({"name": "</script><script>alert(1)</script>", "x": "a & b"})
    assert "<" not in text and ">" not in text and "&" not in text
    assert json.loads(text) == {"name": "</script><script>alert(1)</script>", "x": "a & b"}


# ---------- the handout page ----------


def test_the_handout_page(client):
    r = client.get("/handout")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    page = r.text
    # every section and subsection has an anchor and a line in the contents
    headings = re.findall(r"^#{2,3} (.+)$", HANDOUT, flags=re.MULTILINE)
    ids = re.findall(r'<h[23] id="([^"]+)"', page)
    assert len(ids) == len(headings) == len(set(ids))
    assert all(page.count(f'href="#{i}"') == 1 for i in ids)
    assert (
        'id="1-quickstart-your-first-experiment-in-10-minutes"' in page
    )  # linked from the landing page
    # the code blocks and tables are all there
    assert page.count("<pre>") == HANDOUT.count("```") // 2
    assert page.count('<div class="table-wrap">') == len(
        re.findall(r"^\|(?: *:?-+:? *\|)+$", HANDOUT, re.MULTILINE)
    )
    # placeholders stay text, bare URLs become links, the Markdown stays one click away
    assert "&lt;your-key&gt;" in page and "<your-key>" not in page
    assert '<a href="https://github.com/' in page
    assert 'href="/client/participant_handout.md"' in page
    assert "HIDDEN-DO-NOT-LEAK" not in page


def test_no_handout_no_page(tmp_path):
    c = make_client(tmp_path, handout_path=tmp_path / "missing.md")
    assert c.get("/handout").status_code == 404


def test_the_renderer_passes_no_html_and_links_only_bare_urls():
    body = handout.render(
        "## Same\n\n## Same\n\n<script>alert(1)</script> <b>x</b>\n\n"
        "See https://example.org/a. Or `https://example.org/code`, [this](https://example.org/b) "
        "and [that](javascript:alert(1)).\n"
    ).body
    assert '<h2 id="same">' in body and '<h2 id="same-2">' in body
    assert "<script>" not in body and "<b>" not in body and "&lt;script&gt;" in body
    assert '<a href="https://example.org/a" target="_blank"' in body  # without the sentence's dot
    assert "<code>https://example.org/code</code>" in body  # code stays code
    assert body.count("https://example.org/b") == 1  # a link is not linked again
    assert "javascript:" not in body.replace("[that](javascript:alert(1))", "")


# ---------- /llms.txt ----------


def test_llms_txt_points_to_pages_that_exist(client):
    r = client.get("/llms.txt")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/plain")
    text = r.text
    assert "Artifact X-5" in text and "`ghz5` (250 points)" in text
    links = re.findall(r"\]\((/[^)]*)\)", text)
    assert "/client/participant_handout.md" in links and "/openapi.json" in links
    for link in links:
        assert client.get(link).status_code == 200, link


# ---------- /stats ----------


def test_the_event_counters(tmp_path):
    c = make_client(tmp_path, leaderboard_cache_s=0)
    empty = c.get("/stats").json()  # public: no key
    assert empty == {
        "teams": 2,
        "experiments": 0,
        "calibration_reports": 0,
        "task_attempts": 0,
        "query_cost_total": 0.0,
    }
    assert c.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    assert c.post("/experiments", json=SIMPLE_EXP, headers=B).status_code == 200
    assert c.post("/experiments/quote", json=SIMPLE_EXP, headers=A).status_code == 200  # free
    task = {"task_id": "ghz5", "operations": []}
    assert c.post("/submissions/task", json=task, headers=A).status_code == 200
    stats = c.get("/stats").json()
    assert (stats["teams"], stats["experiments"], stats["task_attempts"]) == (2, 2, 1)
    total = sum(r["query_cost_total"] for r in c.get("/leaderboard").json())
    assert stats["query_cost_total"] == round(total, 3)
    assert stats["query_cost_total"] >= pricing.TASK_SUBMISSION_COST


def test_the_event_counters_are_cached(tmp_path):
    c = make_client(tmp_path, leaderboard_cache_s=60)
    assert c.get("/stats").json()["experiments"] == 0
    assert c.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    assert c.get("/stats").json()["experiments"] == 0  # recomputed at most every 6 x 60 s


# ---------- no search engine ----------


def test_every_answer_asks_search_engines_not_to_list_the_site(client):
    answers = [client.get(p) for p in ("/", "/handout", "/llms.txt", "/docs", "/health")]
    answers += [client.get("/leaderboard"), client.get("/static/alien.css"), client.get("/nope")]
    answers += [client.get("/status", headers=A), client.get("/status")]  # 200 and 401
    answers.append(client.post("/experiments", content=b"x" * (600 * 1024), headers=A))  # 413
    assert {r.status_code for r in answers} >= {200, 401, 404, 413}
    assert all(r.headers.get("x-robots-tag") == "noindex, nofollow" for r in answers)
    for path in ("/", "/handout", "/docs"):
        assert '<meta name="robots" content="noindex, nofollow">' in client.get(path).text


def test_an_internal_error_asks_it_too(client):
    def boom():
        raise RuntimeError("a bug")

    client.app.add_api_route("/boom", boom)
    r = TestClient(client.app, raise_server_exceptions=False).get("/boom")
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}
    assert r.headers["x-robots-tag"] == "noindex, nofollow"
