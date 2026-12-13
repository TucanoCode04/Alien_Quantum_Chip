"""RequestGuard: rejects oversized request bodies (413) and writes one access-log line per request.

Plain ASGI (not BaseHTTPMiddleware), so it adds almost nothing to each request.
"""

import json
import time

from fastapi import HTTPException

from . import logs

NOINDEX = (b"x-robots-tag", b"noindex, nofollow")  # on every answer


class RequestGuard:
    def __init__(self, app, max_body_bytes: int):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        status = 500  # if the app crashes before answering

        async def send_and_watch(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                # Search engines: don't list the site. Not robots.txt: an AI assistant that obeys it would then
                # refuse to read the handout and the API for a team.
                message = {**message, "headers": [*message.get("headers", []), NOINDEX]}
            await send(message)

        received = 0

        async def receive_limited():
            # Bodies without Content-Length (chunked) are counted while they arrive.
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise HTTPException(413, "request body too large")
            return message

        try:
            declared = _content_length(scope)
            if declared is not None and declared > self.max_body_bytes:
                await _reply(send_and_watch, 413, "request body too large")
                return
            await self.app(scope, receive_limited, send_and_watch)
        finally:
            if not scope["path"].startswith("/static/"):
                logs.event(
                    "request",
                    method=scope["method"],
                    path=scope["path"],
                    status=status,
                    ms=round((time.perf_counter() - t0) * 1000, 1),
                    team=(scope.get("state") or {}).get("team_id"),  # set by deps.get_team
                )


def _content_length(scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


async def _reply(send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})
