"""The FastAPI app: everything participants touch. `create_app(settings)` is the single entry point.

Where things are:
    state.py       Platform: device, simulator, scorer, DB, rate limiters, caches (built once)
    deps.py        dependencies: DB session, team from API key, rate limits, admin
    services.py    the charged-query flow (the ONLY place where Q grows), status, leaderboard
    routes/        the endpoints, one module per area
    schemas.py     response models
    middleware.py  request-size limit + one JSON access-log line per request
"""

import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from anyio import to_thread
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from . import logs
from .middleware import RequestGuard
from .routes import ROUTERS, TAGS
from .settings import Settings
from .state import build_platform
from .ui import install_ui


def create_app(settings: Settings | None = None) -> FastAPI:
    p = build_platform(settings or Settings.from_env())
    app = FastAPI(
        title="The Alien Quantum Chip",
        description=(
            f"{p.device.public.story}\n\n"
            "Every query adds to your query cost Q, and your score is multiplied by "
            "1 / (1 + Q/Q0). Authenticate with the `X-API-Key` header (Authorize button)."
        ),
        version="0.3.0",
        docs_url=None,  # served by ui.install_ui (alien skin)
        openapi_tags=TAGS,
        lifespan=_lifespan,
    )
    app.state.platform = p
    # Shortcuts to the same objects (tests patch the simulator and scorer through them).
    app.state.settings, app.state.device = p.settings, p.device
    app.state.sessionmaker, app.state.simulator, app.state.scorer = (
        p.sessionmaker,
        p.simulator,
        p.scorer,
    )

    app.add_middleware(RequestGuard, max_body_bytes=p.settings.max_request_bytes)
    install_ui(app, p.device, p.settings)  # /, /handout, /docs and /llms.txt
    for router in ROUTERS:
        app.include_router(router)
    app.add_exception_handler(RequestValidationError, _invalid)
    app.add_exception_handler(Exception, _unhandled)
    return app


# Threads for the endpoints (anyio's default is 40). A request waiting for a simulation worker holds one, and each team
# can have MAX_PARALLEL_PER_TEAM (8) of those: 50 teams × 8 = 400, and the rest stay free for every other request.
# /health needs none (async).
THREADS = 500


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    to_thread.current_default_thread_limiter().total_tokens = THREADS
    yield
    app.state.platform.close()


async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's 422, except that NaN or infinity in a refused value comes back as text: JSON can't carry them, and
    FastAPI's own answer would fail into a 500."""
    return JSONResponse(
        status_code=422, content={"detail": _finite(jsonable_encoder(exc.errors()))}
    )


def _finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return x


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    """Never leak internals to the client; keep the full traceback in our logs."""
    logs.event("unhandled_error", level=logging.ERROR, exc=exc, path=request.url.path)
    return JSONResponse(  # sent around RequestGuard, so its header is added here
        status_code=500,
        content={"detail": "internal error"},
        headers={"X-Robots-Tag": "noindex, nofollow"},
    )
