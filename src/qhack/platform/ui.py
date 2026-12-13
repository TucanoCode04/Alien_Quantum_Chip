"""Alien-themed pages: the landing page at `/`, the handout at `/handout`, a reskinned Swagger console at `/docs`, and
`/llms.txt` (where an AI assistant finds the rest).

Only PUBLIC information is ever rendered here: the device's public part (name, story, qubit count, tasks), the
prices, the event's hours and the handout, all of which a team can already read elsewhere.
The chip graphic deliberately draws no connections between qubits: the layout is secret.
"""

import json
from html import escape
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from qhack.contracts import DeviceConfig

from . import handout
from .settings import Settings

STATIC_DIR = Path(__file__).parent / "static"

_DOCS_BANNER = """
<header class="alien-banner">
  <a href="/" class="alien-banner__home">&#x27C1; THE ALIEN QUANTUM CHIP</a>
  <span class="alien-banner__sub">// INTERFACE CONSOLE</span>
  <span class="alien-banner__status"><i></i>LINK STABLE</span>
</header>
"""

_LLMS_TXT = """\
# The Alien Quantum Chip

> {name}, a chip of {n_qubits} qubits operated remotely through an HTTP API: the QubiTO challenge at QuTOHack 2026. \
Teams send it experiments, read raw IQ data, work out how it behaves and make it perform the tasks below. Every charged \
query adds to the team's query cost Q, and Q shrinks the whole score.

Read the participant handout first: it is the complete guide (quickstart, the chip, scoring, discovery report, \
Python client, HTTP API, rules). Nothing about the chip is documented anywhere else: the data is the only source.

## Docs

- [Participant handout, Markdown](/client/participant_handout.md): everything a team needs, in one file
- [Participant handout, web page](/handout)
- [OpenAPI schema](/openapi.json): every endpoint, its fields and its limits
- [Interactive console](/docs)

## Code

- [Python client](/client/qhack_client.py): one file, needs only NumPy
- [Example, a Rabi sweep](/client/rabi_sweep.py), and [the same as a notebook](/client/rabi_sweep.ipynb)

## Public data, no key

- [Live leaderboard](/leaderboard), [prices and Q0](/pricing), [event counters](/stats), [health](/health)

## In short

- Authenticate with the `X-API-Key` header: one key per team, handed out in person.
- Quotes, prices, the device's public information and your past results are free; experiments, calibration reports \
and task attempts are charged.
- Tasks: {tasks}.
- AI tools of any kind are allowed. Use only the documented API.
"""


def _tasks_html(device: DeviceConfig) -> str:
    items = [
        f'<li><span class="task-id">{escape(t.id)}</span>'
        f'<span class="task-pts">{t.points:g} PTS</span>'  # 250, not 250.0
        f"<p>{escape(t.description)}</p></li>"
        for t in device.public.tasks
    ]
    return "\n".join(items)


def _json_for_script(data) -> str:
    """JSON that is safe inside a <script> element (no "</script>" can close it early)."""
    return json.dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def _max_bonus(device: DeviceConfig) -> float:
    from .grading import default_max_bonus  # here: it imports the physics

    return default_max_bonus(device)


def landing_config(device: DeviceConfig, settings: Settings) -> dict:
    """What the landing page's script needs: all of it public (the handout states the same)."""
    return {
        "start": settings.event_start.isoformat() if settings.event_start else None,
        "end": settings.event_end.isoformat() if settings.event_end else None,
        "tasks": [{"id": t.id, "points": t.points} for t in device.public.tasks],
        "q0": settings.q0,
        "max_bonus": round(_max_bonus(device), 3),
    }


def install_ui(app: FastAPI, device: DeviceConfig, settings: Settings) -> None:
    """Mount static files and register the pages. Call with `docs_url=None` on the app."""
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    pub = device.public
    landing = (
        (STATIC_DIR / "landing.html")
        .read_text(encoding="utf-8")
        .replace("{{NAME}}", escape(pub.name))
        .replace("{{STORY}}", escape(pub.story.strip()))
        .replace("{{N_QUBITS}}", str(pub.n_qubits))
        .replace("{{MAX_BONUS}}", f"{_max_bonus(device):g}")
        .replace("{{TASKS}}", _tasks_html(device))
        .replace("{{CONFIG}}", _json_for_script(landing_config(device, settings)))
    )
    llms_txt = _LLMS_TXT.format(
        name=pub.name,
        n_qubits=pub.n_qubits,
        tasks="; ".join(f"`{t.id}` ({t.points:g} points)" for t in pub.tasks),
    )
    manual: dict[str, str] = {}  # the handout page, rendered at its first request

    @app.get("/", include_in_schema=False)
    def root() -> HTMLResponse:
        return HTMLResponse(landing)

    @app.get("/handout", include_in_schema=False)
    def handout_page() -> HTMLResponse:
        if "page" not in manual:
            if not settings.handout_path.is_file():
                raise HTTPException(404, "no such file")
            r = handout.render_file(settings.handout_path)
            manual["page"] = (
                (STATIC_DIR / "handout.html")
                .read_text(encoding="utf-8")
                .replace("{{TOC}}", r.toc)
                .replace("{{CONTENT}}", r.body)
            )
        return HTMLResponse(manual["page"])

    @app.get("/llms.txt", include_in_schema=False)
    def llms() -> PlainTextResponse:
        return PlainTextResponse(llms_txt)

    @app.get("/docs", include_in_schema=False)
    def docs() -> HTMLResponse:
        page = get_swagger_ui_html(
            openapi_url=app.openapi_url,
            title=f"{app.title} // console",
            swagger_favicon_url="/static/favicon.svg",
            swagger_ui_parameters={
                "syntaxHighlight.theme": "monokai",
                "persistAuthorization": True,
                "defaultModelsExpandDepth": -1,
            },
        )
        html = (
            page.body.decode()
            .replace(
                "</head>",
                '<meta name="robots" content="noindex, nofollow">'
                '<link rel="stylesheet" href="/static/alien-docs.css"></head>',
                1,
            )
            .replace('<div id="swagger-ui">', _DOCS_BANNER + '<div id="swagger-ui">', 1)
        )
        return HTMLResponse(html)
