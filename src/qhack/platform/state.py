"""Everything the routes need, built once per app from the Settings."""

import hashlib
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import yaml
from sqlalchemy.orm import sessionmaker

import qhack
from qhack.contracts import (
    CalibrationReport,
    DeviceConfig,
    Experiment,
    MeasurementResult,
    Scorer,
    Simulator,
    TaskScore,
    TaskSpec,
    TaskSubmission,
    query_rng,
)

from . import accounting, logs, simpool
from .db import make_engine, make_sessionmaker
from .ratelimit import ParallelLimit, RateLimiter
from .settings import Settings
from .simpool import FairPool, load_backend
from .timing import TimeBounds


def load_device(path) -> DeviceConfig:
    with open(path, encoding="utf-8") as f:
        return DeviceConfig.model_validate(yaml.safe_load(f))


class TTLCache:
    """One cached value, recomputed at most every `ttl` seconds (ttl <= 0: never cached)."""

    def __init__(self, ttl: float):
        self.ttl = ttl
        self._lock = threading.Lock()
        self._value: Any = None
        self._at = float("-inf")

    def get(self, compute: Callable[[], Any]) -> Any:
        with self._lock:  # one recompute at a time, even with parallel requests
            now = time.monotonic()
            if self.ttl <= 0 or now - self._at >= self.ttl:
                self._value, self._at = compute(), now
            return self._value


def utc_now() -> datetime:
    return datetime.now(UTC)


def _when(t: datetime) -> str:
    # e.g. 2026-12-13 12:00+01:00: the offset says which time
    return t.isoformat(sep=" ", timespec="minutes")


@dataclass
class Platform:
    settings: Settings
    device: DeviceConfig
    simulator: Simulator
    scorer: Scorer
    sessionmaker: sessionmaker
    limiter: RateLimiter  # endpoints that charge or run the simulator
    light_limiter: RateLimiter  # every other team endpoint
    leaderboard_cache: TTLCache
    stats_cache: (
        TTLCache  # /stats: 6 x the leaderboard's (its count reads every query; 30 s by default)
    )
    parallel: ParallelLimit  # requests per team running at the same time
    pool: FairPool | None = None  # worker processes for the simulations (None: in this process)
    engine: str = ""  # engine_version(): saved with each query
    clock: Callable[[], datetime] = utc_now  # tests move time through it
    # set on close: no more padding
    stopping: threading.Event = field(default_factory=threading.Event)

    # The three calls that simulate: in a worker process if there is a pool (fair share per team), else here. Each
    # one's answer waits until its bound (timing.py), counted from when its simulation starts.

    def simulate(self, team_id: int, exp: Experiment, rng) -> MeasurementResult:
        seconds = self.experiment_seconds(exp)
        return self._call(team_id, seconds, simpool.run, self.simulator.run, exp, rng)

    def calibration_report(self, team_id: int, parameter: str, rng) -> CalibrationReport:
        seconds = self.report_seconds()
        report = self.simulator.calibration_report
        return self._call(team_id, seconds, simpool.calibration_report, report, parameter, rng)

    def score_task(self, team_id: int, sub: TaskSubmission) -> TaskScore:
        seconds = self.task_seconds(sub)
        return self._call(team_id, seconds, simpool.score_task, self.scorer.score_task, sub)

    # Their bounds, from public facts only (None: no bounds).

    @property
    def bounds(self) -> TimeBounds | None:
        return self.settings.time_bounds

    def experiment_seconds(self, exp: Experiment) -> float | None:
        return self.bounds.for_experiment(exp, self.nominal_cz_ns) if self.bounds else None

    def task_seconds(self, sub: TaskSubmission) -> float | None:
        return self.bounds.for_task(sub.operations, self.nominal_cz_ns) if self.bounds else None

    def report_seconds(self) -> float | None:
        return self.bounds.for_report() if self.bounds else None

    def _call(self, team_id: int, seconds: float | None, pooled: Callable, here: Callable, *args):
        """pooled(*args) in a worker, or here(device, *args) in this process; then the padding. In a worker, the team
        doesn't start another request there before this answer is due, and the simulation is stopped past twice its
        bound (simpool.py); in this process nothing can stop it."""
        if self.pool is None:
            start = time.monotonic()
            try:
                return here(self.device, *args)
            finally:
                self._pad(team_id, pooled.__name__, start, seconds)
        pad = seconds if seconds is not None and self.settings.padding else 0.0
        limit = 2 * seconds if seconds is not None else None
        job = self.pool.submit(team_id, pooled, *args, pad=pad, limit=limit)
        try:
            return job.result()
        finally:
            self._pad(team_id, pooled.__name__, getattr(job, "started_at", None), seconds)

    def _pad(self, team_id: int, call: str, start: float | None, seconds: float | None) -> None:
        """Wait until `seconds` after `start`, also after an error: the time of an answer tells nothing of the chip.
        Later than that: the bound is too low for this machine (an answer that late tells a little), logged."""
        if start is None or seconds is None:
            return
        late = time.monotonic() - start - seconds
        if late > 0:
            logs.event(
                "simulation_over_its_bound",
                level=logging.WARNING,
                team=team_id,
                call=call,
                bound=seconds,
                late=round(late, 3),
            )
        elif self.settings.padding:
            self.stopping.wait(-late)

    def close(self) -> None:
        self.stopping.set()
        if self.pool is not None:
            self.pool.close()

    def closed_reason(self) -> str | None:
        """Why the event refuses state-changing requests right now; None while it is open."""
        now, s = self.clock(), self.settings
        if s.event_start is not None and now < s.event_start:
            return f"the event has not started: the chip opens at {_when(s.event_start)}"
        if s.event_end is not None and now >= s.event_end:
            return f"the event is over: the chip closed at {_when(s.event_end)}"
        return None

    @property
    def tasks(self) -> list[TaskSpec]:
        return self.device.public.tasks

    @property
    def nominal_cz_ns(self) -> float:
        return self.device.public.nominal_cz_duration_ns


def engine_version(simulator: str, device_config: Path) -> str:
    """What makes the results: the simulator, the code of the physics and the contracts, the device file and the
    numeric libraries. Saved with each query: if the physics gets a fix during the event, it tells which queries ran
    before it (their results, recomputed by /result, may differ). A hash: it shows nothing of the device."""
    h = hashlib.sha256()
    root = Path(qhack.__file__).parent
    for package in ("contracts", "physics"):
        for f in sorted((root / package).rglob("*.py")):
            h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    h.update(Path(device_config).read_bytes())
    for lib in ("numpy", "scipy"):
        h.update(f"\0{lib}=={version(lib)}".encode())
    return f"{simulator}-{h.hexdigest()[:12]}"


def check_device(device: DeviceConfig, simulator: Simulator, scorer: Scorer) -> None:
    """Before serving: the device file must work with the simulator. A broken file, or one written for the other
    simulator, then stops the server at once, instead of failing every query of the event. One small experiment that
    touches every qubit (a pulse on each, a CZ, a flux and an idle: some values are only checked when the qubits
    evolve), a report for each public calibration parameter and an empty attempt at each public task: under a second.
    Their results are thrown away."""
    n, freqs = device.public.n_qubits, device.public.approx_frequencies_ghz
    ops: list[dict] = [
        {"op": "pulse", "qubit": q, "amplitude": 0.1, "frequency_ghz": freqs[q], "duration_ns": 20}
        for q in range(n)
    ]
    if n > 1:
        ops.append({"op": "cz", "qubits": [0, 1]})
    ops += [
        {"op": "set_flux", "qubit": 0, "flux": 0.1},
        {"op": "idle", "duration_ns": 50},
        {"op": "set_flux", "qubit": 0, "flux": 0.0},
    ]
    rng = query_rng(device, 0, 0)
    try:
        experiment = Experiment(operations=ops, measure=list(range(n)), shots=10)
        simulator.run(device, experiment, rng)
        for parameter in device.public.calibration_parameters:
            simulator.calibration_report(device, parameter, rng)
        for task in device.public.tasks:
            scorer.score_task(device, TaskSubmission(task_id=task.id, operations=[]))
    except Exception as exc:
        raise RuntimeError(f"the device file does not work with the simulator: {exc}") from exc


def build_platform(settings: Settings) -> Platform:
    device = load_device(settings.device_config)
    simulator, scorer = load_backend(settings.simulator)
    check_device(device, simulator, scorer)
    sessions = make_sessionmaker(make_engine(settings.database_url))
    with sessions() as session:  # before serving: the queries cut off when the server last stopped
        for q in accounting.refund_interrupted(session):
            logs.event(
                "interrupted_query_refunded", level=logging.WARNING, team=q.team_id, number=q.number
            )
    engine = engine_version(settings.simulator, settings.device_config)
    workers = settings.sim_workers
    pool = FairPool(workers, settings.simulator, device) if workers else None
    bounds = (
        settings.time_bounds
    )  # in the log: the organisers check that a new TIME_BOUNDS is in use
    logs.event(
        "platform_ready",
        engine=engine,
        sim_workers=workers,
        time_bounds=asdict(bounds) if bounds is not None else "off",
        padding=settings.padding,
    )
    return Platform(
        settings=settings,
        device=device,
        simulator=simulator,
        scorer=scorer,
        sessionmaker=sessions,
        limiter=RateLimiter(settings.rate_limit_per_minute),
        light_limiter=RateLimiter(settings.rate_limit_light_per_minute),
        leaderboard_cache=TTLCache(settings.leaderboard_cache_s),
        stats_cache=TTLCache(6 * settings.leaderboard_cache_s),
        parallel=ParallelLimit(settings.max_parallel_per_team),
        pool=pool,
        engine=engine,
    )
