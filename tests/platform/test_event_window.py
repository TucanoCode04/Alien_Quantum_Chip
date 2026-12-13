"""The event's hours: charged queries, task attempts and discovery reports only from EVENT_START (included) to
EVENT_END (excluded). Every free request keeps working, before and after, so teams can set up before the start and
download their results after the end."""

from datetime import datetime, timedelta, timezone

import pytest

from qhack.platform.settings import Settings

from .conftest import SIMPLE_EXP, A, make_client

ITALY = timezone(timedelta(hours=1))
START = datetime(2026, 12, 12, 12, 0, tzinfo=ITALY)  # the real event: coding Sat 12:00 → Sun 12:00
END = START + timedelta(hours=24)

CHANGES = {  # every request that changes a team's state
    "/experiments": SIMPLE_EXP,
    "/calibration": {"parameter": "q0.t1_us"},
    "/submissions/task": {"task_id": "ghz5", "operations": []},
    "/submissions/discovery": {"estimates": {}, "claims": {}},
}
FREE_POSTS = {"/experiments/quote"}  # a POST that changes nothing


@pytest.fixture
def event(tmp_path):
    return make_client(tmp_path, event_start=START, event_end=END)


def at(client, moment):
    client.app.state.platform.clock = lambda: moment


def status(client) -> dict:
    return client.get("/status", headers=A).json()


def assert_free_requests_work(client):
    for path in ("/health", "/pricing", "/device", "/status", "/experiments", "/leaderboard"):
        assert client.get(path, headers=A).status_code == 200, path
    assert client.get("/client/qhack_client.py").status_code == 200
    assert client.post("/experiments/quote", json=SIMPLE_EXP, headers=A).status_code == 200


def test_before_the_start_only_free_requests_work(event):
    at(event, START - timedelta(minutes=5))
    for path, body in CHANGES.items():
        r = event.post(path, json=body, headers=A)
        assert r.status_code == 403, path
        assert (
            r.json()["detail"]
            == "the event has not started: the chip opens at 2026-12-12 12:00+01:00"
        )
    assert status(event)["query_cost_total"] == 0
    assert_free_requests_work(event)


def test_open_from_the_start_included_to_the_end_excluded(event):
    for moment in (START, END - timedelta(microseconds=1)):
        at(event, moment)
        for path, body in CHANGES.items():
            assert event.post(path, json=body, headers=A).status_code == 200, (moment, path)


def test_after_the_end_nothing_changes_and_results_stay_available(event):
    at(event, START + timedelta(hours=3))
    n = event.post("/experiments", json=SIMPLE_EXP, headers=A).json()["query_number"]
    final = status(event)
    at(event, END)
    for path, body in CHANGES.items():
        r = event.post(path, json=body, headers=A)
        assert r.status_code == 403, path
        assert r.json()["detail"] == "the event is over: the chip closed at 2026-12-13 12:00+01:00"
    assert status(event) == final
    assert event.get(f"/experiments/{n}/result", headers=A).status_code == 200
    assert_free_requests_work(event)


def test_a_wrong_key_is_still_a_401(event):
    at(event, END + timedelta(days=1))
    r = event.post("/experiments", json=SIMPLE_EXP, headers={"X-API-Key": "not-a-key"})
    assert r.status_code == 401


def test_every_state_changing_route_is_guarded(event):
    """A new team route that isn't a plain read must be classified here: guarded, or listed in FREE_POSTS."""
    paths = event.get("/openapi.json").json()["paths"]  # every route, routers included
    writes = {
        path
        for path, methods in paths.items()
        if set(methods) - {"get", "head"} and not path.startswith("/admin")
    }
    assert writes - FREE_POSTS == set(CHANGES)


def test_status_shows_the_hours(event, tmp_path):
    st = status(event)
    assert (st["event_start"], st["event_end"]) == (
        "2026-12-12T12:00:00+01:00",
        "2026-12-13T12:00:00+01:00",
    )
    (tmp_path / "plain").mkdir()
    plain = status(make_client(tmp_path / "plain"))  # no hours set: no limit
    assert (plain["event_start"], plain["event_end"]) == (None, None)


def test_settings_need_an_offset_and_the_right_order(monkeypatch):
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    monkeypatch.setenv("EVENT_START", "2026-12-12T12:00:00+01:00")
    monkeypatch.setenv("EVENT_END", "2026-12-13T12:00:00+01:00")
    s = Settings.from_env()
    assert (s.event_start, s.event_end) == (START, END)
    monkeypatch.setenv("EVENT_END", "2026-12-13T12:00:00")  # which time zone?
    with pytest.raises(ValueError, match="UTC offset"):
        Settings.from_env()
    monkeypatch.setenv("EVENT_END", "2026-12-11T12:00:00+01:00")
    with pytest.raises(ValueError, match="before"):
        Settings.from_env()
    monkeypatch.setenv("EVENT_START", "")
    monkeypatch.setenv("EVENT_END", "")
    assert (Settings.from_env().event_start, Settings.from_env().event_end) == (None, None)


@pytest.mark.parametrize(
    "name, value",
    [
        ("Q0", "0"),
        ("Q0", "-300"),
        ("Q0", "nan"),
        ("QUERY_COST_CAP", "0"),
        ("QUERY_COST_CAP", "inf"),  # create-team refuses it: every team without --cap would fail
        ("RATE_LIMIT_PER_MINUTE", "0"),
        ("RATE_LIMIT_LIGHT_PER_MINUTE", "0"),
    ],
)
def test_settings_refuse_a_value_that_would_break_the_event(monkeypatch, name, value):
    """Q0 = 0 would make every score divide by zero, a rate limit of 0 refuse every request: refused at startup."""
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        Settings.from_env()
