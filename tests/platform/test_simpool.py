"""Simulations in worker processes (SIM_WORKERS > 0, simpool.py), and the per-team limit on parallel requests.

Workers take a few seconds to start, so the apps with workers are built once per module."""

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

from qhack.contracts import Experiment, TaskSubmission, query_rng
from qhack.platform.simpool import FairPool, SimulationStopped, load_backend
from qhack.platform.state import load_device
from qhack.platform.time_bounds import MEASURED
from qhack.platform.timing import TimeBounds

from .conftest import REPO_ROOT, SIMPLE_EXP, A, B, make_client

PHYSICS = REPO_ROOT / "device_configs" / "physics_dev_device.yaml"
STUB = REPO_ROOT / "device_configs" / "dev_device.yaml"
ALPHA = 1  # team alpha's id in make_client
KILL = 9  # SIGKILL on Linux; on Windows any number terminates the process


@pytest.fixture(scope="module")
def pooled(tmp_path_factory):
    """The physics with two workers, as at the event."""
    c = make_client(
        tmp_path_factory.mktemp("pooled"), simulator="physics", device_config=PHYSICS, sim_workers=2
    )
    yield c
    c.app.state.platform.close()


def test_same_results_as_in_the_server_process(pooled):
    p = pooled.app.state.platform
    f = p.device.public.approx_frequencies_ghz
    exp = {
        "operations": [
            {"op": "pulse", "qubit": 0, "amplitude": 0.4, "frequency_ghz": f[0], "duration_ns": 40},
            {"op": "cz", "qubits": [0, 1]},
            {"op": "idle", "duration_ns": 500},
        ],
        "measure": [0, 1],
        "shots": 300,
    }
    r = pooled.post("/experiments", json=exp, headers=A).json()
    n = r["query_number"]
    here = p.simulator.run(p.device, Experiment.model_validate(exp), query_rng(p.device, ALPHA, n))
    assert r["result"] == here.model_dump(mode="json")
    assert pooled.get(f"/experiments/{n}/result", headers=A).json() == r["result"]

    param = p.device.public.calibration_parameters[0]
    r = pooled.post("/calibration", json={"parameter": param}, headers=A).json()
    rng = query_rng(p.device, ALPHA, r["query_number"])
    here = p.simulator.calibration_report(p.device, param, rng)
    assert r["report"] == here.model_dump(mode="json")

    task = {"task_id": p.tasks[0].id, "operations": exp["operations"]}
    r = pooled.post("/submissions/task", json=task, headers=A).json()
    here = p.scorer.score_task(p.device, TaskSubmission.model_validate(task))
    assert r["score"] == pytest.approx(here.score)


def test_errors_come_back_from_the_workers(pooled):
    with pytest.raises(ValueError, match="unknown SIMULATOR"):  # raised in a worker, with its type
        pooled.app.state.platform.pool.submit(ALPHA, load_backend, "nonsense").result(timeout=60)


def test_teams_share_the_worker_time():
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        order = []
        first = [pool.submit(1, time.sleep, 0.3) for _ in range(4)]  # team 1 sends four at once...
        for i, f in enumerate(first):
            f.add_done_callback(lambda _, i=i: order.append(f"team 1, request {i}"))
        time.sleep(0.05)
        other = pool.submit(2, time.sleep, 0.01)  # ...then team 2 sends one
        other.add_done_callback(lambda _: order.append("team 2"))
        for f in [*first, other]:
            f.result(timeout=30)
        # Team 1 has used the worker longer: team 2 goes next, not after all four (first come, first served).
        assert order.index("team 2") == 1, order
    finally:
        pool.close()


def test_a_long_request_counts_while_it_runs():
    pool = FairPool(2, "stub", load_device(STUB))
    try:
        long = pool.submit(1, time.sleep, 1.0)  # team 1 takes one worker for a long time,
        other = pool.submit(3, time.sleep, 0.3)  # team 3 the other one for a while
        time.sleep(0.1)
        mine = [pool.submit(1, time.sleep, 0.2) for _ in range(3)]  # then team 1 asks for more,
        theirs = [pool.submit(2, time.sleep, 0.2) for _ in range(3)]  # and team 2 too
        done = []
        for name, futures in (("team 1", mine), ("team 2", theirs)):
            for f in futures:
                f.add_done_callback(lambda _, name=name: done.append(name))
        for f in [long, other, *mine, *theirs]:
            f.result(timeout=30)
        # When team 3's worker frees up, team 1 has used more worker time (its long request counts while it runs):
        # team 2 goes first, although team 1 asked first.
        assert done[:3] == ["team 2"] * 3, done
    finally:
        pool.close()


def test_a_team_that_had_the_workers_to_itself_owes_nothing():
    """Team 1 used the worker alone (at night, say), then team 2 keeps it busy. When team 1 comes back it waits for
    one of team 2's requests at most, not until team 2 has used as much worker time as it did."""
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        pool.submit(1, time.sleep, 1.5).result(timeout=30)
        stop = threading.Event()

        def user():  # one of team 2's users: a request, then the next one
            while not stop.is_set():
                pool.submit(2, time.sleep, 0.1).result(timeout=30)

        users = [threading.Thread(target=user) for _ in range(3)]
        for u in users:
            u.start()
        try:
            time.sleep(0.3)
            t0 = time.monotonic()
            pool.submit(1, time.sleep, 0.01).result(timeout=30)
            waited = time.monotonic() - t0
        finally:
            stop.set()
            for u in users:
                u.join(30)
        assert waited < 0.6, waited  # owing its 1.5 s, it would wait ~1.2 s
    finally:
        pool.close()


def test_a_dead_worker_is_replaced_and_nothing_is_charged_for_it(tmp_path):
    c = make_client(tmp_path, sim_workers=1)
    try:
        pool = c.app.state.platform.pool
        # as if killed for lack of memory
        os.kill(pool.submit(ALPHA, os.getpid).result(timeout=60), KILL)
        costs, deadline = [], time.monotonic() + 60
        while (
            len(costs) < 3
        ):  # the requests that meet the dead worker fail; the next ones work again
            r = c.post("/experiments", json=SIMPLE_EXP, headers=A)
            assert r.status_code in (200, 500), r.text
            if r.status_code == 200:
                costs.append(r.json()["cost"])
            else:
                assert r.json()["detail"] == "simulation failed; the query was not charged"
            assert time.monotonic() < deadline
        status = c.get("/status", headers=A).json()
        assert status["query_cost_total"] == pytest.approx(sum(costs))
    finally:
        c.app.state.platform.close()


def test_a_broken_pool_raises_instead_of_hanging():
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        dead = pool.submit(1, os.getpid).result(timeout=60)
        os.kill(dead, KILL)
        for _ in range(
            20
        ):  # each call answers in time: an error while the pool restarts, then a new worker
            try:
                pid = pool.submit(1, os.getpid).result(timeout=60)
                break
            except BrokenProcessPool:
                continue
        assert pid != dead
    finally:
        pool.close()


def test_a_team_runs_at_most_max_parallel_requests_at_once(tmp_path):
    c = make_client(tmp_path, max_parallel_per_team=2)
    real, gate, inside = c.app.state.simulator.run, threading.Event(), threading.Semaphore(0)

    def slow(*args):
        inside.release()
        gate.wait(30)
        return real(*args)

    c.app.state.simulator.run = slow

    def post(headers):
        return c.post("/experiments", json=SIMPLE_EXP, headers=headers)

    with ThreadPoolExecutor(4) as ex:
        running = [ex.submit(post, A), ex.submit(post, A)]
        # alpha: two in the simulator
        assert inside.acquire(timeout=30) and inside.acquire(timeout=30)
        extra = post(A)
        assert extra.status_code == 429
        assert (
            extra.json()["detail"]
            == "too many requests at once: your team can run 2 at the same time"
        )
        beta = ex.submit(post, B)  # another team is not affected
        assert inside.acquire(timeout=30)
        gate.set()
        assert [f.result().status_code for f in [*running, beta]] == [200, 200, 200]
    assert post(A).status_code == 200  # the slots are free again
    assert c.get("/status", headers=A).json()["queries"] == 3  # the refused one was never charged


def test_a_request_knows_when_its_simulation_started():
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        first = pool.submit(1, time.sleep, 0.3)
        second = pool.submit(2, time.sleep, 0.01)
        second.result(timeout=30)
        # it waited for the worker: its padding counts from its own start, not from when it was sent
        # (0.25, not 0.3: on Windows time.monotonic() moves in steps of ~16 ms)
        assert second.started_at - first.started_at >= 0.25
    finally:
        pool.close()


def test_answers_from_the_workers_wait_until_their_bound(tmp_path):
    bounds = TimeBounds(base=0.6, pulse=0, pulse_ns=0, cz=0, idle=0, flux=0, margin=1, step=0.1)
    c = make_client(tmp_path, sim_workers=1, time_bounds=bounds)
    try:
        t0 = time.monotonic()
        assert c.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
        took = time.monotonic() - t0
        assert 0.55 <= took < 2, took
    finally:
        c.app.state.platform.close()


# --- Part 2: a team waits for its answer before it uses the same worker again; the time limit (simpool.py).


def test_a_team_waits_for_its_answer_before_it_gets_the_worker_again():
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        first = pool.submit(1, time.sleep, 0.05, pad=0.6)
        again = pool.submit(1, time.sleep, 0.05, pad=0.6)
        again.result(timeout=30)
        # not at 0.05 s, when the first one ended (0.55: Windows' clock moves in steps of ~16 ms)
        assert again.started_at - first.started_at >= 0.55
    finally:
        pool.close()


def test_other_teams_use_the_worker_while_a_team_waits_for_its_answer():
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        first = pool.submit(1, time.sleep, 0.05, pad=1.0)
        again = pool.submit(1, time.sleep, 0.05, pad=1.0)
        time.sleep(0.2)
        other = pool.submit(2, time.sleep, 0.05)
        other.result(timeout=30)
        again.result(timeout=30)
        assert other.started_at - first.started_at < 0.5  # no capacity lost to the padding
        assert again.started_at - first.started_at >= 0.95
    finally:
        pool.close()


def test_a_team_cannot_time_its_simulations_by_sending_many_at_once():
    """When a team's next requests start does not depend on how long its simulations took (its answers come at
    their bounds anyway). Without the holds, the third and fourth would start as soon as the first two ended."""

    def starts(duration: float) -> list[float]:
        pool = FairPool(2, "stub", load_device(STUB))
        try:
            jobs = [pool.submit(1, time.sleep, duration, pad=0.6) for _ in range(4)]
            for j in jobs:
                j.result(timeout=30)
            first = min(j.started_at for j in jobs)
            return sorted(j.started_at - first for j in jobs)
        finally:
            pool.close()

    quick, slow = starts(0.01), starts(0.3)
    assert quick == pytest.approx(slow, abs=0.15)
    assert quick[2] >= 0.55 and slow[2] >= 0.55


def test_a_simulation_past_its_limit_is_stopped_and_its_worker_replaced(caplog):
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        before = pool.submit(1, os.getpid).result(timeout=60)
        caplog.set_level(logging.INFO, logger="qhack")
        t0 = time.monotonic()
        with pytest.raises(SimulationStopped):
            pool.submit(1, time.sleep, 30, limit=0.5).result(timeout=60)
        assert (
            time.monotonic() - t0 < 5
        )  # stopped, not waited for; answered before the new process starts
        after = pool.submit(1, os.getpid).result(timeout=60)  # a new process, working
        assert after != before
        restarts = [
            r.fields for r in caplog.records if r.getMessage() == "simulation_worker_restarted"
        ]
        assert restarts == [{"worker": 0, "why": "past its time limit"}]
        # a TimeoutError of the request's own is just its error: the process stays
        with pytest.raises(TimeoutError, match="its own"):
            pool.submit(1, exec, "raise TimeoutError('its own')", limit=10).result(timeout=60)
        assert pool.submit(1, os.getpid).result(timeout=60) == after
    finally:
        pool.close()


def test_a_worker_whose_restart_fails_keeps_serving(caplog):
    """A new process that can't start (out of memory, a process limit) must not end the worker's thread: the requests
    waiting for it would then wait forever. The next request tries the restart again."""
    pool = FairPool(1, "stub", load_device(STUB))
    try:
        before = pool.submit(1, os.getpid).result(timeout=60)
        real, failed = pool._new_process, []

        def fails_once():
            if not failed:
                failed.append(True)
                raise OSError("no memory for a new process")
            return real()

        pool._new_process = fails_once
        caplog.set_level(logging.INFO, logger="qhack")
        with pytest.raises(SimulationStopped):  # its worker is lost: the restart after it fails
            pool.submit(1, time.sleep, 30, limit=0.5).result(timeout=60)
        after = pool.submit(1, os.getpid).result(timeout=60)  # served: the restart ran again
        assert failed and after != before
        assert [
            r.fields for r in caplog.records if r.getMessage() == "simulation_worker_restart_failed"
        ] == [{"worker": 0, "why": "past its time limit"}]
        # the log says why each restart ran: the retry, because the first one failed (not "died")
        assert [
            r.fields["why"]
            for r in caplog.records
            if r.getMessage() == "simulation_worker_restarted"
        ] == ["past its time limit", "its last restart failed"]
    finally:
        pool.close()


def test_a_query_past_its_limit_is_refunded(tmp_path):
    """With the physics: twenty 1000 ns pulses (seconds) under a bound of 0.5 s, stopped at 1 s: the query fails
    and costs nothing, and the next one works."""
    tiny = TimeBounds(**dict.fromkeys(MEASURED, 0.0) | {"base": 0.5}, margin=1, step=0.5, max=10)
    c = make_client(
        tmp_path, simulator="physics", device_config=PHYSICS, sim_workers=1, time_bounds=tiny
    )
    try:
        f = c.app.state.platform.device.public.approx_frequencies_ghz
        pulses = [
            {
                "op": "pulse",
                "qubit": q,
                "amplitude": 0.3,
                "frequency_ghz": f[q],
                "duration_ns": 1000,
            }
            for q in range(5)
        ]
        r = c.post(
            "/experiments", json={"operations": pulses * 4, "measure": [0], "shots": 10}, headers=A
        )
        assert r.status_code == 500, r.text
        assert r.json()["detail"] == "simulation failed; the query was not charged"
        assert c.get("/status", headers=A).json()["query_cost_total"] == 0
        quick = {"operations": [], "measure": [0], "shots": 10}
        assert c.post("/experiments", json=quick, headers=A).status_code == 200
    finally:
        c.app.state.platform.close()
