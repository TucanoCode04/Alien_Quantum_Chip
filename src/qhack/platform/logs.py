"""Structured logs: one JSON object per line on stdout, easy to grep during the event.

Never log API keys, the admin key or request bodies: only ids, numbers, timings and statuses.
(Request bodies are already in the database, in the query log.)
"""

import json
import logging
import sys
from datetime import UTC, datetime

log = logging.getLogger("qhack")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        out.update(getattr(record, "fields", None) or {})
        if record.exc_info:
            out["exc"] = self.formatException(record.exc_info)
        return json.dumps(out, default=str)


def setup(level: str = "INFO") -> None:
    """Send the `qhack` logs to stdout as JSON. Safe to call twice (e.g. with --reload)."""
    if any(isinstance(h.formatter, JsonFormatter) for h in log.handlers):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)
    log.setLevel(level)
    log.propagate = False


def event(name: str, level: int = logging.INFO, exc: BaseException | None = None, **fields) -> None:
    """Log one event, e.g. event("query", team=3, number=17, cost=1.2)."""
    log.log(level, name, exc_info=exc, extra={"fields": fields})
