"""How long a request may take (timing.py, spec §8.4): the bound from public facts only, the refusal above the
maximum, the quote's seconds, the padding of every answer, and the command that measures the bounds."""

import json
import logging
import threading
import time

import pytest

from qhack.contracts import Experiment
from qhack.platform.settings import REPO_ROOT, Settings
from qhack.platform.timing import TimeBounds

from .conftest import SIMPLE_EXP, A, make_client, run

NOMINAL_CZ = 200.0
NOTHING = dict.fromkeys(
    (
        "base",
        "pulse",
        "pulse_ns",
        "cz",
        "idle",
        "free_ns",
        "tuned_free_ns",
        "flux",
        "task",
        "report",
    ),
    0.0,
)
# For the API tests: SIMPLE_EXP (a 20 ns pulse) 0.5 s, a task with its operations 0.7 s, a report 0.5 s; a pulse of
# 700 ns is above the maximum.
BOUNDS = TimeBounds(
    **NOTHING | {"base": 0.4, "pulse_ns": 0.001, "task": 0.2, "report": 0.1},
    margin=1,
    step=0.1,
    max=1.0,
)
TASK = {"task_id": "ghz5", "operations": SIMPLE_EXP["operations"]}


def exp(*ops):
    return Experiment.model_validate({"operations": list(ops), "measure": [0], "shots": 1})


def pulse(q, ns):
    return {"op": "pulse", "qubit": q, "amplitude": 0.5, "frequency_ghz": 5.0, "duration_ns": ns}


def idle(ns):
    return {"op": "idle", "duration_ns": ns}


def flux(q, x):
    return {"op": "set_flux", "qubit": q, "flux": x}


def test_the_bound_shows_nothing_of_the_chip():
    """The same request on another qubit or pair, or at another flux value, has the same bound."""
    b = TimeBounds()

    def seconds(*ops):
        return b.for_experiment(exp(*ops), NOMINAL_CZ)

    for q in range(5):
        assert seconds(pulse(q, 100), idle(5_000)) == seconds(pulse(0, 100), idle(5_000))
        assert seconds(flux(q, 0.3), idle(5_000)) == seconds(flux(0, -0.1), idle(5_000))
    pairs = [{"op": "cz", "qubits": [a, c]} for a in range(5) for c in range(5) if a != c]
    assert len({seconds(cz) for cz in pairs}) == 1


def test_the_bound_grows_with_what_takes_time():
    b = TimeBounds(step=0.001)

    def seconds(*ops):
        return b.for_experiment(exp(*ops), NOMINAL_CZ)

    assert seconds(pulse(0, 1000)) > seconds(pulse(0, 100)) > seconds()
    # idles cost more once a flux is not 0, and less again when every flux is back at 0
    assert seconds(flux(1, 0.2), idle(50_000)) > seconds(idle(50_000)) + 1
    assert seconds(flux(1, 0.2), flux(1, 0), idle(50_000)) < seconds(flux(1, 0.2), idle(50_000))
    # still tuned: qubit 2 is not back at 0
    assert seconds(flux(1, 0.2), flux(2, 0.2), flux(1, 0), idle(50_000)) > seconds(idle(50_000)) + 1
    # a CZ without duration_ns counts at the nominal duration
    cz = {"op": "cz", "qubits": [0, 1]}
    assert (
        seconds(cz)
        == seconds(cz | {"duration_ns": NOMINAL_CZ})
        < seconds(cz | {"duration_ns": 1000})
    )


def test_the_bound_is_rounded_up_to_steps():
    assert BOUNDS.for_experiment(exp(), NOMINAL_CZ) == 0.4
    assert BOUNDS.for_experiment(exp(pulse(0, 20)), NOMINAL_CZ) == 0.5
    assert (
        BOUNDS.for_task(exp(*TASK["operations"]).operations, NOMINAL_CZ) == 0.7
    )  # not 0.7000000000000001
    assert BOUNDS.for_report() == 0.5
    doubled = TimeBounds(**NOTHING | {"base": 0.4}, margin=2, step=0.5)
    assert doubled.for_experiment(exp(), NOMINAL_CZ) == 1.0


def test_time_bounds_from_the_environment(monkeypatch):
    for name in ("TIME_BOUNDS", "PADDING", "SIMULATOR"):
        monkeypatch.delenv(name, raising=False)
    assert Settings.from_env().time_bounds is None  # the stub: its simulations take no time
    monkeypatch.setenv("SIMULATOR", "physics")
    assert Settings.from_env().time_bounds == TimeBounds()
    assert Settings.from_env().padding is True
    monkeypatch.setenv("TIME_BOUNDS", '{"max": 60, "margin": 2}')
    assert Settings.from_env().time_bounds == TimeBounds(max=60, margin=2)
    monkeypatch.setenv(
        "TIME_BOUNDS", TimeBounds(pulse_ns=0.01).as_json()
    )  # what time-bounds prints
    assert Settings.from_env().time_bounds == TimeBounds(pulse_ns=0.01)
    monkeypatch.setenv("TIME_BOUNDS", "off")
    assert Settings.from_env().time_bounds is None
    monkeypatch.setenv("PADDING", "0")
    assert Settings.from_env().padding is False
    for wrong in (
        '{"maxx": 60}',
        '{"margin": 0.5}',
        '{"pulse": -1}',
        "[1, 2]",
        '{"max": "60"}',
        '{"margin": true}',
    ):
        monkeypatch.setenv("TIME_BOUNDS", wrong)
        with pytest.raises(ValueError, match="TIME_BOUNDS"):
            Settings.from_env()
    monkeypatch.setenv("TIME_BOUNDS", "{}")
    monkeypatch.setenv("PADDING", "no")
    with pytest.raises(ValueError, match="PADDING"):
        Settings.from_env()


def test_the_quote_shows_the_seconds_and_longer_requests_are_refused_for_free(tmp_path):
    c = make_client(tmp_path, time_bounds=BOUNDS, padding=False)
    assert c.post("/experiments/quote", json=SIMPLE_EXP, headers=A).json()["seconds"] == 0.5
    long = SIMPLE_EXP | {"operations": [pulse(0, 700)]}
    quoted = c.post("/experiments/quote", json=long, headers=A)
    ran = c.post("/experiments", json=long, headers=A)
    assert quoted.status_code == ran.status_code == 400
    assert quoted.json() == ran.json()
    assert ran.json()["detail"].startswith(
        "too long to simulate: up to 1.1 s, more than the 1 s allowed"
    )
    task = c.post(
        "/submissions/task", json={"task_id": "ghz5", "operations": [pulse(0, 700)]}, headers=A
    )
    assert task.status_code == 400 and task.json()["detail"].startswith("too long to simulate")
    assert c.get("/status", headers=A).json()["query_cost_total"] == 0
    # without bounds (the stub's default) the quote has no seconds, and nothing is refused for its length
    (tmp_path / "plain").mkdir()
    plain = make_client(tmp_path / "plain")
    assert plain.post("/experiments/quote", json=long, headers=A).json()["seconds"] is None


def timed(c, method, path, **kwargs):
    t0 = time.monotonic()
    r = c.request(method, path, headers=A, **kwargs)
    return r, time.monotonic() - t0


def test_every_answer_waits_until_its_bound(tmp_path):
    """Experiments, results downloaded again, calibration reports and task attempts: each one answers when its bound
    is reached, counted from when its simulation started (the stub's take no time)."""
    c = make_client(tmp_path, time_bounds=BOUNDS)
    r, took = timed(c, "POST", "/experiments", json=SIMPLE_EXP)
    assert r.status_code == 200 and 0.45 <= took < 1.5, took
    r, took = timed(c, "GET", f"/experiments/{r.json()['query_number']}/result")
    assert r.status_code == 200 and 0.45 <= took < 1.5, took
    r, took = timed(c, "POST", "/calibration", json={"parameter": "q0.t1_us"})
    assert r.status_code == 200 and 0.45 <= took < 1.5, took
    r, took = timed(c, "POST", "/submissions/task", json=TASK)
    assert r.status_code == 200 and 0.65 <= took < 1.7, took
    # without the padding (load tests): as soon as the simulation ends; the bound still refuses long requests
    (tmp_path / "fast").mkdir()
    fast = make_client(tmp_path / "fast", time_bounds=BOUNDS, padding=False)
    r, took = timed(fast, "POST", "/experiments", json=SIMPLE_EXP)
    assert r.status_code == 200 and took < 0.4, took


def test_errors_wait_too_and_a_simulation_over_its_bound_is_logged(tmp_path, caplog):
    c = make_client(tmp_path, time_bounds=BOUNDS)
    sim = c.app.state.simulator
    real = sim.run

    def crash(*args):
        raise RuntimeError("boom")

    sim.run = crash
    r, took = timed(c, "POST", "/experiments", json=SIMPLE_EXP)
    assert r.status_code == 500 and 0.45 <= took < 1.5, (
        took
    )  # a quick error would tell the chip failed early

    def slow(*args):
        time.sleep(0.7)
        return real(*args)

    sim.run = slow
    caplog.set_level(logging.INFO, logger="qhack")
    r, took = timed(c, "POST", "/experiments", json=SIMPLE_EXP)
    assert r.status_code == 200 and 0.65 <= took < 1.5, took
    (late,) = [
        rec.fields for rec in caplog.records if rec.getMessage() == "simulation_over_its_bound"
    ]
    assert late["call"] == "run" and late["bound"] == 0.5 and late["late"] > 0.1


def test_stopping_the_server_ends_the_padding(tmp_path):
    long = TimeBounds(**NOTHING | {"base": 30.0}, margin=1, step=1, max=60)
    c = make_client(tmp_path, time_bounds=long)
    answers = []
    t = threading.Thread(
        target=lambda: answers.append(timed(c, "POST", "/experiments", json=SIMPLE_EXP))
    )
    t.start()
    time.sleep(0.5)
    c.app.state.platform.close()
    t.join(10)
    ((r, took),) = answers
    assert r.status_code == 200 and took < 5, took


def test_the_time_bounds_command_measures_every_part(server, capsys, monkeypatch):
    """With the stub (its simulations take no time): it runs, and prints a TIME_BOUNDS that the server accepts."""
    for name in ("TIME_BOUNDS", "SIMULATOR", "DEVICE_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    out = run(capsys, "time-bounds", "--margin", "1.7", "--parallel", "2")
    line = next(x for x in out.splitlines() if x.startswith("TIME_BOUNDS="))
    bounds = TimeBounds.parse(line.removeprefix("TIME_BOUNDS="))
    assert bounds.margin == 1.7 and bounds.max == TimeBounds().max
    assert all(v >= 0 for v in json.loads(bounds.as_json()).values())
    assert "a pulse of 1000 ns:" in out
    assert (
        "with 2 at once, a simulation took" in out
    )  # the load factor, from two processes at the same time


def test_the_time_bounds_command_scores_every_task(monkeypatch):
    """Each task is scored and the slowest kept: the second task (w5 on the dev device) can be the slow one."""
    from qhack.contracts import TaskScore
    from qhack.platform import time_bounds

    sim, _ = time_bounds.load_backend("stub")
    scored = []

    class SlowSecond:
        def score_task(self, device, sub):
            scored.append(sub.task_id)
            time.sleep(0.3 if sub.task_id == "w5" else 0.0)
            return TaskScore(fidelity=0.0, score=0.0)

    monkeypatch.setattr(time_bounds, "load_backend", lambda name: (sim, SlowSecond()))
    out = time_bounds.measure("stub", str(REPO_ROOT / "device_configs" / "dev_device.yaml"))
    assert scored == ["ghz5", "w5"]
    assert out["task"] >= 0.25
