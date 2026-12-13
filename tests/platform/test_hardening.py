"""P1 hardening: request-size limit, rate limits on every team endpoint, leaderboard cache, logs."""

import json
import logging

from fastapi.testclient import TestClient

from qhack.contracts import TaskScore
from qhack.platform import services
from qhack.platform.finite import MAX_DRAG
from qhack.platform.logs import JsonFormatter
from qhack.platform.timing import TimeBounds

from .conftest import SIMPLE_EXP, A, make_client

BIG_EXP = dict(SIMPLE_EXP, operations=SIMPLE_EXP["operations"] * 20)  # ~3 kB of JSON


def q_total(c):
    return c.get("/status", headers=A).json()["query_cost_total"]


# ---------- request size ----------


def test_oversized_body_is_413_and_free(tmp_path):
    c = make_client(tmp_path, max_request_bytes=1000)
    assert c.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    before = q_total(c)
    assert c.post("/experiments", json=BIG_EXP, headers=A).status_code == 413
    assert q_total(c) == before


def test_oversized_chunked_body_is_413(tmp_path):
    """No Content-Length header: the bytes are counted while they arrive."""
    c = make_client(tmp_path, max_request_bytes=1000)
    payload = json.dumps(BIG_EXP).encode()
    chunks = (payload[i : i + 100] for i in range(0, len(payload), 100))
    headers = A | {"Content-Type": "application/json"}
    assert c.post("/experiments", content=chunks, headers=headers).status_code == 413
    assert q_total(c) == 0


# ---------- rate limits ----------


def test_free_endpoints_are_rate_limited_too(tmp_path):
    c = make_client(tmp_path, rate_limit_light_per_minute=3)
    codes = [c.get("/status", headers=A).status_code for _ in range(2)]
    codes += [c.post("/submissions/discovery", json={}, headers=A).status_code for _ in range(2)]
    assert codes == [200, 200, 200, 429]


# ---------- leaderboard cache ----------


def test_leaderboard_is_cached(tmp_path):
    c = make_client(tmp_path, leaderboard_cache_s=60)
    c.app.state.scorer.score_task = lambda device, sub: TaskScore(fidelity=0.9, score=0.8)
    before = c.get("/leaderboard").json()
    assert {r["live_score"] for r in before} == {0}
    c.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=A)
    assert c.get("/leaderboard").json() == before  # still the cached copy
    c.app.state.platform.leaderboard_cache.ttl = 0  # expire it
    after = c.get("/leaderboard").json()
    assert after[0]["team"] == "alpha" and after[0]["live_score"] > 0


# ---------- logs ----------


def _events(caplog, name):
    return [r for r in caplog.records if r.getMessage() == name]


def test_the_startup_line_shows_the_time_bounds_in_use(tmp_path, caplog):
    """deploy/README.md §2: after a new TIME_BOUNDS, `docker logs qhack | grep platform_ready` shows it."""
    caplog.set_level(logging.INFO, logger="qhack")
    make_client(tmp_path, time_bounds=TimeBounds(margin=2.0), padding=False)
    ready = _events(caplog, "platform_ready")[-1]
    assert ready.fields["time_bounds"]["margin"] == 2.0 and ready.fields["padding"] is False
    assert json.loads(JsonFormatter().format(ready))["time_bounds"]["margin"] == 2.0
    (tmp_path / "off").mkdir()
    make_client(tmp_path / "off", time_bounds=None)
    assert _events(caplog, "platform_ready")[-1].fields["time_bounds"] == "off"


def test_logs_have_ids_and_never_api_keys(client, caplog):
    caplog.set_level(logging.INFO, logger="qhack")
    cost = client.post("/experiments", json=SIMPLE_EXP, headers=A).json()["cost"]
    lines = [JsonFormatter().format(r) for r in caplog.records]
    assert lines and all("key-alpha" not in line for line in lines)
    query = _events(caplog, "query")[0].fields
    assert (query["team"], query["number"], query["kind"], query["status"]) == (
        1,
        1,
        "experiment",
        "ok",
    )
    assert query["cost"] == cost and "ms" in query
    req = next(r.fields for r in _events(caplog, "request") if r.fields["path"] == "/experiments")
    assert (req["method"], req["status"], req["team"]) == ("POST", 200, 1)


def test_json_formatter():
    rec = logging.LogRecord("qhack", logging.INFO, __file__, 1, "query", None, None)
    rec.fields = {"team": 3, "cost": 1.5}
    out = json.loads(JsonFormatter().format(rec))
    assert out["event"] == "query" and out["team"] == 3 and out["level"] == "INFO" and out["ts"]


def test_simulator_crash_is_logged_with_traceback(client, caplog):
    caplog.set_level(logging.INFO, logger="qhack")

    def boom(*a, **k):
        raise RuntimeError("boom-detail")

    client.app.state.simulator.run = boom
    r = client.post("/experiments", json=SIMPLE_EXP, headers=A)
    assert r.status_code == 500 and "boom-detail" not in r.text
    errors = [rec for rec in _events(caplog, "query") if rec.levelno == logging.ERROR]
    assert errors and "boom-detail" in JsonFormatter().format(errors[0])


def test_unexpected_error_is_generic_and_logged(client, caplog, monkeypatch):
    caplog.set_level(logging.INFO, logger="qhack")

    def broken(*a, **k):
        raise RuntimeError("hidden detail 42")

    monkeypatch.setattr(services, "status_of", broken)
    c = TestClient(client.app, raise_server_exceptions=False)
    r = c.get("/status", headers=A)
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}
    assert "hidden detail 42" in JsonFormatter().format(_events(caplog, "unhandled_error")[0])


# ---------- numbers JSON can't carry ----------


def test_not_a_number_in_a_refused_value_is_a_422_not_a_500(client, caplog):
    """Python's JSON parser reads NaN and Infinity; FastAPI's own 422 would then fail to encode them (a 500)."""
    nan_pulse = (
        '{"operations": [{"op": "pulse", "qubit": 0, "amplitude": NaN, "frequency_ghz": 5.1,'
        ' "duration_ns": 20}], "measure": [0], "shots": 10}'
    )
    infinite = '{"estimates": {"q0.t1_us": {"value": 40.0, "uncertainty": Infinity}}}'
    headers = A | {"Content-Type": "application/json"}
    with caplog.at_level(logging.INFO):
        r = client.post("/experiments/quote", content=nan_pulse, headers=headers)
        assert r.status_code == 422 and r.json()["detail"][0]["input"] == "nan"
        # the contract lets infinity through (it is > 0): the report's own check refuses it
        r = client.post("/submissions/discovery", content=infinite, headers=headers)
        assert r.status_code == 422 and "finite" in r.json()["detail"][0]["msg"]
    assert not [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert q_total(client) == 0


def test_operations_with_numbers_that_arent_finite_are_refused_for_free(client):
    """NaN or infinity would reach the simulator, fail after the charge and be refunded (free computing time, free
    history entries). Refused by the contracts since 9 Dec (allow_inf_nan=False), and by the platform before."""
    headers = A | {"Content-Type": "application/json"}
    pulse = '{"op": "pulse", "qubit": 0, "amplitude": 0.5, "frequency_ghz": 5.1, "duration_ns": 20'
    for bad in (', "phase_rad": NaN}', ', "drag": Infinity}', ', "drag": -Infinity}'):
        experiment = '{"operations": [' + pulse + bad + '], "measure": [0], "shots": 10}'
        for path in ("/experiments/quote", "/experiments"):
            r = client.post(path, content=experiment, headers=headers)
            assert r.status_code == 422 and "finite number" in r.json()["detail"][0]["msg"]
        task = '{"task_id": "ghz5", "operations": [' + pulse + bad + "]}"
        assert client.post("/submissions/task", content=task, headers=headers).status_code == 422
    assert q_total(client) == 0 and client.get("/experiments", headers=A).json() == []


def test_a_drag_beyond_the_limit_is_refused_for_free(client):
    """A huge DRAG only makes the simulation slower than what the time bounds measure (finite.py)."""
    pulse = {"op": "pulse", "qubit": 0, "amplitude": 0.5, "frequency_ghz": 5.1, "duration_ns": 20}
    for drag in (MAX_DRAG + 0.01, -1000.0, 1e300):
        experiment = {"operations": [pulse | {"drag": drag}], "measure": [0], "shots": 10}
        for path in ("/experiments/quote", "/experiments"):
            r = client.post(path, json=experiment, headers=A)
            assert r.status_code == 422 and r.json()["detail"][0]["loc"][-1] == "drag"
        task = {"task_id": "ghz5", "operations": [pulse | {"drag": drag}]}
        assert client.post("/submissions/task", json=task, headers=A).status_code == 422
    assert q_total(client) == 0
    for drag in (MAX_DRAG, -MAX_DRAG):
        experiment = {"operations": [pulse | {"drag": drag}], "measure": [0], "shots": 10}
        assert client.post("/experiments", json=experiment, headers=A).status_code == 200
