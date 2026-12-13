"""Simulations in worker processes, shared fairly between teams (SIM_WORKERS > 0).

Why: in one server process Python runs one simulation at a time (the GIL), and parallel requests slow each other
down. Measured in the image with 2 CPUs: 4 simulations at once in one process gave a third of the throughput of one
at a time. With SIM_WORKERS processes the server uses that many CPU cores (deploy/load_test.py measures it).

Fair: when several teams are waiting, the next free worker goes to the team that has used the least worker time so
far, not to whoever sent the most requests. A team sending many requests in parallel, or very long ones, gets an
equal share of the workers and no more while others wait.

The padding (timing.py, spec §8.4): an answer waits until its time bound, counted from when its simulation starts.
So that a team can't learn its simulations' true times from when its next requests start either, a team doesn't
start another request on a worker before its last answer from that worker is due; other teams use the worker
meanwhile, so no capacity is lost while others wait. A request counts as its team's worker time until its answer is
due. What is left: if another team's request, started on that worker in the meantime, runs past that moment, the
team's next start there depends a little on when the worker became free.

The time limit: past its `limit` (twice its bound, state.py) a simulation is stopped: its worker process is killed,
the request fails (and is refunded), and a new process takes the worker's next request. It only happens if a bound
is too low for this machine, or a simulation is stuck.

Same results as in the server process: each worker gets the same device once, when it starts (the physics caches its
parsed parameters per device object), and every request brings its own query_rng.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import signal
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any

from qhack.contracts import DeviceConfig, Scorer, Simulator, StubScorer, StubSimulator

from . import logs

# Windows has no SIGKILL: there os.kill ends the process with any signal
KILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def load_backend(name: str) -> tuple[Simulator, Scorer]:
    if name == "stub":
        return StubSimulator(), StubScorer()
    if name == "physics":
        from qhack.physics.simulator import PhysicsScorer, PhysicsSimulator

        return PhysicsSimulator(), PhysicsScorer()
    raise ValueError(f"unknown SIMULATOR {name!r}")


# --- In the worker processes: one simulator, scorer and device each, built when the worker starts.

_worker: dict[str, Any] = {}


def _start_worker(simulator: str, device: DeviceConfig) -> None:
    _worker["simulator"], _worker["scorer"] = load_backend(simulator)
    _worker["device"] = device


def _ready() -> int:
    return os.getpid()


def run(exp, rng):
    return _worker["simulator"].run(_worker["device"], exp, rng)


def calibration_report(parameter, rng):
    return _worker["simulator"].calibration_report(_worker["device"], parameter, rng)


def score_task(sub):
    return _worker["scorer"].score_task(_worker["device"], sub)


# --- In the server process.


class SimulationStopped(RuntimeError):
    """A simulation ran past its time limit: its worker process was killed."""


@dataclass(eq=False)
class _Job:
    fn: Callable
    args: tuple
    outer: Future
    # its answer is due this long after it starts
    pad: float
    # stopped past this many seconds (None: never)
    limit: float | None


@dataclass(eq=False)
class _Running:
    """A team's request, counted as running until it ends or its answer is due, whichever is later."""

    start: float
    pad: float
    ended: bool = False


@dataclass(eq=False)
class _Worker:
    """One worker process, and the teams that may not use it yet: team -> when their answer from it is due."""

    index: int
    executor: ProcessPoolExecutor | None = None
    # the process id, once the process is up
    ready: Future | None = None
    holds: dict[int, float] = field(default_factory=dict)
    # why its process must be replaced (killed or died), before it takes the next request
    lost: str | None = None
    # its last restart failed (no process): the next request's restart says so in the log, not "died"
    restart_failed: bool = False


class FairPool:
    """`call(team, fn, *args)` runs fn(*args) in a worker process and returns its result (or raises its error).

    One thread per worker takes the next request and waits for it: at most `workers` requests are in the processes
    at once, and the others wait here, each team in its own queue. The next free worker goes to the waiting team that
    has used the least worker time so far (the time of its running requests included): every busy team gets an equal
    share of the workers, whatever the number and length of its requests. A team that comes back after a pause
    starts level with the least served of the busy teams: no credit from the hours it was away, and no debt from the
    hours it had the workers to itself (at night, say), which would make it wait until every other team had used as
    much.
    """

    def __init__(self, workers: int, simulator: str, device: DeviceConfig):
        if workers < 1:
            raise ValueError("a pool needs at least one worker")
        self.workers = workers
        self._initargs = (simulator, device)
        self._cond = threading.Condition()
        # team -> its requests waiting for a worker, oldest first
        self._queues: dict[int, deque[_Job]] = {}
        # team -> seconds of worker time of its finished requests; and its requests that count as running
        self._used: dict[int, float] = {}
        self._running: dict[int, list[_Running]] = {}
        self._closed = False
        self._workers = [_Worker(i) for i in range(workers)]
        try:  # start the workers now: a backend that can't load stops the server at startup
            for w in self._workers:
                w.executor, w.ready = self._new_process()
            for w in self._workers:
                w.ready.result(timeout=300)
        except BaseException:
            for w in self._workers:
                if w.executor is not None:
                    w.executor.shutdown(wait=False, cancel_futures=True)
            raise
        for w in self._workers:
            name = f"simpool-{w.index}"
            threading.Thread(target=self._serve, args=(w,), name=name, daemon=True).start()

    def _new_process(self) -> tuple[ProcessPoolExecutor, Future]:
        """A worker process, and the Future of its process id (done once it is up)."""
        spawn = multiprocessing.get_context("spawn")  # never fork a server that runs threads
        executor = ProcessPoolExecutor(
            1, mp_context=spawn, initializer=_start_worker, initargs=self._initargs
        )
        return executor, executor.submit(_ready)

    def _usage(self, team: int, now: float) -> float:
        return self._used.get(team, 0.0) + sum(now - r.start for r in self._running.get(team, ()))

    def _settle(self, now: float) -> None:
        """Requests whose answer is now due stop counting as running: their worker time is their padded time."""
        for team, running in list(self._running.items()):
            for r in [r for r in running if r.ended and now >= r.start + r.pad]:
                running.remove(r)
                self._used[team] = self._used.get(team, 0.0) + r.pad
            if not running:
                del self._running[team]

    def submit(
        self, team: int, fn: Callable, *args: Any, pad: float = 0.0, limit: float | None = None
    ) -> Future:
        """`pad`: the answer is due this long after the simulation starts (state.py waits for it); until then the
        team doesn't start another request on that worker. `limit`: past it the simulation is stopped
        (SimulationStopped). The returned Future gets `started_at` (time.monotonic()) when the simulation starts."""
        outer: Future = Future()
        with self._cond:
            if self._closed:
                raise RuntimeError("the simulation pool is closed")
            now = time.monotonic()
            self._settle(now)
            if team not in self._queues and team not in self._running:  # the team gets busy again
                busy = [self._usage(t, now) for t in self._queues.keys() | self._running.keys()]
                if busy:
                    self._used[team] = min(busy)
            self._queues.setdefault(team, deque()).append(_Job(fn, args, outer, pad, limit))
            # every free worker looks: some may not take this team yet
            self._cond.notify_all()
        return outer

    def call(self, team: int, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        return self.submit(team, fn, *args, **kwargs).result()

    def _next(self, w: _Worker):
        """(team, its running record, job) for the least served waiting team that may use this worker, or None once
        the pool is closed."""
        with self._cond:
            while True:
                if self._closed:
                    return None
                now = time.monotonic()
                self._settle(now)
                for team in [t for t, due in w.holds.items() if due <= now]:
                    del w.holds[team]
                free = [t for t in self._queues if t not in w.holds]
                if free:
                    team = min(free, key=lambda t: self._usage(t, now))  # ties: the first to wait
                    queue = self._queues[team]
                    job = queue.popleft()
                    if not queue:
                        del self._queues[team]
                    record = _Running(now, job.pad)
                    self._running.setdefault(team, []).append(record)
                    return team, record, job
                # nobody waits, or only teams whose answer from this worker isn't due yet
                due = [w.holds[t] - now for t in self._queues]
                self._cond.wait(min(due) if due else None)

    def _serve(self, w: _Worker) -> None:
        while (item := self._next(w)) is not None:
            team, record, job = item
            try:
                if job.outer.set_running_or_notify_cancel():
                    job.outer.started_at = (
                        record.start
                    )  # the answer's padding counts from here (state.py)
                    job.outer.set_result(self._run(w, job))
            except BaseException as exc:  # noqa: BLE001 (handed to the waiting request, raised there)
                job.outer.set_exception(exc)
            finally:
                with self._cond:
                    elapsed = time.monotonic() - record.start
                    if (
                        elapsed < record.pad
                    ):  # its answer isn't due yet: the team waits for this worker
                        record.ended = True
                        w.holds[team] = record.start + record.pad
                    else:
                        running = self._running[team]
                        running.remove(record)
                        if not running:
                            del self._running[team]
                        self._used[team] = self._used.get(team, 0.0) + elapsed
            if (
                w.lost is not None
            ):  # after the request has its answer: a new process before the next one
                why, w.lost = w.lost, None
                try:
                    self._restart(w, why)
                except Exception as exc:  # noqa: BLE001
                    # No new process (out of memory, a process limit). This thread must go on, or the requests
                    # waiting for this worker would wait forever: the next one tries again (`_run`: the old
                    # process is shut down, so `submit` raises RuntimeError and the restart runs again).
                    w.restart_failed = True
                    logs.event(
                        "simulation_worker_restart_failed",
                        level=logging.ERROR,
                        exc=exc,
                        worker=w.index,
                        why=why,
                    )

    def _run(self, w: _Worker, job: _Job) -> Any:
        try:
            done = w.executor.submit(job.fn, *job.args)
        except (
            RuntimeError
        ):  # no process (it died while idle, or its restart failed): a new one takes it
            why = "its last restart failed" if w.restart_failed else "died"
            w.restart_failed = True  # until this restart works
            self._restart(w, why)
            w.restart_failed = False
            done = w.executor.submit(job.fn, *job.args)
        try:
            return done.result(timeout=job.limit)
        except TimeoutError:
            if done.done():  # it ended just now, or raised a TimeoutError of its own
                return done.result()
            # Past its limit: a bound too low for this machine, or a simulation stuck. The process is killed now.
            with contextlib.suppress(Exception):  # it may be dead already
                os.kill(w.ready.result(timeout=0), KILL)
            w.lost = "past its time limit"
            raise SimulationStopped(f"stopped after {job.limit:g} s") from None
        except BrokenProcessPool:
            # Its process died while this ran (killed, out of memory): this request fails, a new one takes the next.
            w.lost = "died"
            raise

    def _restart(self, w: _Worker, why: str) -> None:
        """A new process for this worker, up before its next request starts (so a start-up never counts against a
        request's time limit). Only the worker's own thread calls it."""
        logs.event("simulation_worker_restarted", level=logging.ERROR, worker=w.index, why=why)
        w.executor.shutdown(wait=False, cancel_futures=True)
        executor, ready = self._new_process()  # outside the lock: starting a process takes a moment
        with self._cond:
            closed = self._closed
            if not closed:
                w.executor, w.ready = executor, ready
        if closed:
            executor.shutdown(wait=False, cancel_futures=True)
            return
        with contextlib.suppress(
            Exception
        ):  # a process that can't start fails the next request, which retries
            ready.result(timeout=300)

    def close(self) -> None:
        with self._cond:
            self._closed = True
            for queue in self._queues.values():
                for job in queue:
                    job.outer.cancel()
            self._queues.clear()
            self._cond.notify_all()
            executors = [w.executor for w in self._workers]
        for executor in executors:
            executor.shutdown(wait=False, cancel_futures=True)
