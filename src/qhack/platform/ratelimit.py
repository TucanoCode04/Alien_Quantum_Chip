"""Simple per-team rate limit (sliding 60 s window, in memory: fine for a single server instance)."""

import threading
import time
from collections import Counter, defaultdict, deque


class RateLimiter:
    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self._hits: dict[int, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, team_id: int) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[team_id]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True


class ParallelLimit:
    """At most `limit` requests per team at the same time: one team's burst can't take every server thread."""

    def __init__(self, limit: int):
        self.limit = limit
        self._running: Counter[int] = Counter()
        self._lock = threading.Lock()

    def enter(self, team_id: int) -> bool:
        with self._lock:
            if self._running[team_id] >= self.limit:
                return False
            self._running[team_id] += 1
            return True

    def leave(self, team_id: int) -> None:
        with self._lock:
            self._running[team_id] -= 1
            if self._running[team_id] <= 0:
                del self._running[team_id]
