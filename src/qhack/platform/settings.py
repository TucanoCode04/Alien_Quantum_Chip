"""All configuration comes from environment variables, so the same image runs anywhere."""

import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .timing import TimeBounds

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    database_url: str
    device_config: Path
    simulator: str  # "stub" | "physics"
    admin_key: str | None  # None = admin endpoints disabled
    query_cost_cap: float  # safety cap per team (server protection, NOT a strategic budget)
    q0: float  # reference query cost in efficiency = 1 / (1 + Q/Q0)
    rate_limit_per_minute: int  # per team: endpoints that charge or run the simulator
    rate_limit_light_per_minute: int = 600  # per team: every other team endpoint
    max_request_bytes: int = 512 * 1024  # bigger request bodies get 413
    leaderboard_cache_s: float = 5.0  # the public leaderboard is recomputed at most this often
    client_dir: Path = REPO_ROOT / "client"  # the participants' client, served at /client/<file>
    handout_path: Path = (
        REPO_ROOT / "docs" / "participant_handout.md"
    )  # served at /client/participant_handout.md
    # The event's hours: charged queries, task attempts and discovery reports are refused before event_start and
    # from event_end on (free reads always work). None = no limit (development, playtesting).
    event_start: datetime | None = None
    event_end: datetime | None = None
    # Simulations in this many worker processes, shared fairly between teams (simpool.py). 0 = in the server process
    # (tests, development). At the event: the server's number of CPU cores (deploy/README.md).
    sim_workers: int = 0
    # Requests that run the simulator, per team, at the same time (more get 429).
    max_parallel_per_team: int = 8
    # How long a simulation may take, from public facts only (timing.py): longer requests are refused, the answer
    # waits until the bound (padding), and a worker stops a simulation past twice its bound. None: no bound.
    time_bounds: TimeBounds | None = None
    # False: answer as soon as the simulation ends (load tests that measure the capacity)
    padding: bool = True
    # After the event: the law bonuses ({team: points}, `cli grade-reports`). When the file exists, the public
    # leaderboard adds each team's law bonus and final score and ranks by it. None or no file: live score only.
    final_bonus_path: Path | None = None

    def __post_init__(self):
        if self.sim_workers < 0 or self.max_parallel_per_team < 1:
            raise ValueError("SIM_WORKERS must be >= 0 and MAX_PARALLEL_PER_TEAM >= 1")
        for name in ("event_start", "event_end"):
            t = getattr(self, name)
            if t is not None and t.utcoffset() is None:
                raise ValueError(
                    f"{name.upper()} needs a UTC offset, e.g. 2026-12-12T12:00:00+01:00"
                )
        if self.event_start and self.event_end and self.event_start >= self.event_end:
            raise ValueError("EVENT_START must come before EVENT_END")
        # a typo here would break the scores (efficiency divides by Q0) or every request, for the whole event
        if not (0 < self.q0 < math.inf) or not (0 < self.query_cost_cap < math.inf):
            raise ValueError("Q0 and QUERY_COST_CAP must be numbers > 0")
        if self.rate_limit_per_minute < 1 or self.rate_limit_light_per_minute < 1:
            raise ValueError("RATE_LIMIT_PER_MINUTE and RATE_LIMIT_LIGHT_PER_MINUTE must be >= 1")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            database_url=env("DATABASE_URL", f"sqlite:///{REPO_ROOT / 'qhack.db'}"),
            device_config=Path(
                env("DEVICE_CONFIG", REPO_ROOT / "device_configs" / "dev_device.yaml")
            ),
            simulator=env("SIMULATOR", "stub"),
            # No default on purpose: a guessable admin key on a public server would expose
            # every team's logs. Unset (or shorter than 16 chars) = admin endpoints disabled.
            admin_key=(k if (k := env("ADMIN_KEY")) and len(k) >= 16 else None),
            query_cost_cap=float(env("QUERY_COST_CAP", "5000")),
            q0=float(env("Q0", "600")),  # 300 until 10 Dec (spec §7.3b); the handout quotes it
            rate_limit_per_minute=int(env("RATE_LIMIT_PER_MINUTE", "120")),
            rate_limit_light_per_minute=int(env("RATE_LIMIT_LIGHT_PER_MINUTE", "600")),
            max_request_bytes=int(env("MAX_REQUEST_BYTES", str(512 * 1024))),
            leaderboard_cache_s=float(env("LEADERBOARD_CACHE_S", "5")),
            client_dir=Path(env("CLIENT_DIR", REPO_ROOT / "client")),
            handout_path=Path(env("HANDOUT_PATH", REPO_ROOT / "docs" / "participant_handout.md")),
            event_start=_moment(env("EVENT_START")),
            event_end=_moment(env("EVENT_END")),
            sim_workers=int(env("SIM_WORKERS", "0")),
            max_parallel_per_team=int(env("MAX_PARALLEL_PER_TEAM", "8")),
            time_bounds=_time_bounds(env("TIME_BOUNDS"), env("SIMULATOR", "stub")),
            padding=_flag("PADDING", env("PADDING", "1")),
            final_bonus_path=Path(p) if (p := env("FINAL_BONUS_PATH")) else None,
        )


def _time_bounds(raw: str | None, simulator: str) -> TimeBounds | None:
    """TIME_BOUNDS: a JSON object (its keys replace the defaults), "off", or unset: the defaults with the physics,
    none with the stub (its simulations take no time)."""
    if raw == "off":
        return None
    if raw:
        return TimeBounds.parse(raw)
    return TimeBounds() if simulator == "physics" else None


def _flag(name: str, raw: str) -> bool:
    if raw not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return raw == "1"


def _moment(raw: str | None) -> datetime | None:
    """An ISO 8601 time with its UTC offset, e.g. 2026-12-13T12:00:00+01:00 (unset or empty: None)."""
    return datetime.fromisoformat(raw) if raw else None
