"""Q is always the sum of the costs in the query log, minus the organisers' refunds (accounting.py). A query is
recorded when it is charged, as pending; a failed one is refunded; one cut off by a server restart is refunded when
the server starts again. `cli audit` checks it all, `cli refund` gives cost back with a record."""

import logging
import random
import threading
import time
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, update

from qhack.contracts import InvalidExperiment
from qhack.platform import accounting, cli
from qhack.platform.app import create_app
from qhack.platform.db import Query, Team

from .conftest import ADMIN_H, SIMPLE_EXP, A, B, run


def restart(client) -> TestClient:
    """A new server process on the same database."""
    return TestClient(create_app(client.app.state.settings))


def q(client, headers=A) -> float:
    return client.get("/status", headers=headers).json()["query_cost_total"]


def audit(client, **kw) -> accounting.AuditResult:
    with client.app.state.sessionmaker() as s:
        return accounting.audit(s, **kw)


def alpha_id(client) -> int:
    with client.app.state.sessionmaker() as s:
        return s.scalar(select(Team.id).where(Team.name == "alpha"))


def test_a_query_is_recorded_and_charged_while_it_runs(server):
    inside, release = threading.Event(), threading.Event()
    simulate = server.app.state.simulator.run

    def slow(device, exp, rng):
        inside.set()
        assert release.wait(10)
        return simulate(device, exp, rng)

    server.app.state.simulator.run = slow
    answer = {}
    t = threading.Thread(
        target=lambda: answer.update(r=server.post("/experiments", json=SIMPLE_EXP, headers=A))
    )
    t.start()
    try:
        assert inside.wait(10)
        (record,) = server.get("/experiments", headers=A).json()
        assert record["status"] == "pending" and record["cost"] > 0 and record["result"] is None
        assert q(server) == pytest.approx(record["cost"], abs=1e-3)
        now = audit(server)
        assert now.problems == [] and now.pending[0].startswith("alpha #1 (experiment): pending")
    finally:
        release.set()
        t.join(10)
    assert answer["r"].status_code == 200
    (record,) = server.get("/experiments", headers=A).json()
    assert record["status"] == "ok" and q(server) == pytest.approx(record["cost"], abs=1e-3)


def test_a_query_cut_off_by_a_restart_is_refunded_when_the_server_starts(server, caplog):
    caplog.set_level(logging.INFO, logger="qhack")
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    before = q(server)
    with (
        server.app.state.sessionmaker() as s
    ):  # the server charges a query, and stops before it ends
        accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 7.5)
    assert q(server) == pytest.approx(before + 7.5)

    again = restart(server)
    assert q(again) == pytest.approx(before)
    last = again.get("/experiments", headers=A).json()[-1]
    assert (last["query_number"], last["status"], last["cost"]) == (2, "error", 0)
    assert last["error"] == accounting.INTERRUPTED
    assert audit(again) == accounting.AuditResult([], [])
    (event,) = [r for r in caplog.records if r.getMessage() == "interrupted_query_refunded"]
    assert event.fields == {"team": alpha_id(server), "number": 2}
    assert again.post("/experiments", json=SIMPLE_EXP, headers=A).json()["query_number"] == 3
    assert restart(again).get("/status", headers=A).json()["query_cost_total"] == q(again)


def test_a_query_is_refunded_once_at_most(server):
    """Two servers on the same database (never do it): the second refunds the first one's running query when it
    starts. The first then ends it: the team got it for free, and Q still matches the log."""
    with server.app.state.sessionmaker() as s:
        row = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 5.0)
        assert [r.number for r in accounting.refund_interrupted(s)] == [1]
        assert accounting.finish(s, row, None, 10) is False
        accounting.fail(s, row, "boom", 10)
        assert accounting.refund_interrupted(s) == []
    assert q(server) == 0
    assert audit(server).problems == []


def test_audit_after_every_kind_of_outcome(server, capsys):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    assert server.post("/calibration", json={"parameter": "q0.t1_us"}, headers=B).status_code == 200
    sub = {"task_id": "ghz5", "operations": []}
    assert server.post("/submissions/task", json=sub, headers=A).status_code == 200
    simulate = server.app.state.simulator.run

    def invalid(*a, **k):
        raise InvalidExperiment("not on this chip")

    def boom(*a, **k):
        raise RuntimeError("boom")

    for broken, code in ((invalid, 400), (boom, 500)):
        server.app.state.simulator.run = broken
        assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == code
    server.app.state.simulator.run = simulate
    statuses = [r["status"] for r in server.get("/experiments", headers=A).json()]
    assert statuses == ["ok", "ok", "error", "error"]
    assert run(capsys, "audit") == "ok: every team's Q matches its query log\n"

    with server.app.state.sessionmaker() as s:  # what the audit is for
        s.execute(update(Team).where(Team.name == "alpha").values(query_cost_total=99.0))
        s.execute(update(Team).where(Team.name == "beta").values(query_counter=5))
        s.commit()
    with pytest.raises(SystemExit, match="2 problem"):
        cli.main(["audit"])
    out = capsys.readouterr().out
    assert "PROBLEM: alpha: Q is 99.000000, its log says" in out
    assert "PROBLEM: beta: 5 queries counted, 1 records" in out


def test_audit_flags_a_query_pending_for_too_long(server):
    with server.app.state.sessionmaker() as s:
        row = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 1.0)
        created = accounting._utc(s.scalar(select(Query.created_at).where(Query.id == row.id)))
    soon = audit(server, now=created + timedelta(seconds=30))
    assert soon.problems == [] and soon.pending == ["alpha #1 (experiment): pending for 30 s"]
    late = audit(server, now=created + timedelta(seconds=accounting.STUCK_S + 1))
    assert late.problems == [
        f"alpha #1 (experiment): pending for {accounting.STUCK_S + 1} s, stuck?"
    ]


def test_audit_while_queries_are_charged_ended_and_refunded(server):
    """The audit reads everything in one statement: queries charged, ended and refunded while it runs never look like
    a mismatch (with separate reads, about one audit in five saw one under load)."""
    sessions = server.app.state.sessionmaker
    with sessions() as s:
        teams = list(s.scalars(select(Team.id)))
    stop = threading.Event()

    def traffic(seed):
        rnd = random.Random(seed)
        while not stop.is_set():
            with sessions() as s:
                row = accounting.charge(s, rnd.choice(teams), "experiment", {}, rnd.uniform(0.1, 2))
                if rnd.random() < 0.3:
                    accounting.fail(s, row, "boom", 1)
                else:
                    accounting.finish(s, row, None, 1)

    threads = [threading.Thread(target=traffic, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    problems, audits = [], 0
    try:
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            problems += audit(server).problems
            audits += 1
    finally:
        stop.set()
        for t in threads:
            t.join(30)
    assert audits > 10 and problems == [], problems[:3]
    assert audit(server) == accounting.AuditResult([], [])


def test_a_refund_leaves_the_cost_of_running_queries_in_q(server, capsys):
    """A running query may still fail and be refunded by itself: a refund can't count on its cost, or Q could end
    below 0."""
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    sessions = server.app.state.sessionmaker
    with sessions() as s:
        done = s.scalar(select(Team.query_cost_total).where(Team.name == "alpha"))
        row = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 5.0)
        with pytest.raises(SystemExit, match="5.000 of it for queries still running, so at most"):
            cli.main(["refund", "alpha", str(done + 1), "--reason", "x"])
        run(capsys, "refund", "alpha", done, "--reason", "all that has ended")
        accounting.fail(
            s, row, "boom", 10
        )  # then the running query fails, and is refunded by itself
    assert q(server) == 0
    assert run(capsys, "audit").startswith("ok")


def test_a_query_refunded_while_it_ran_is_logged_as_free(server, caplog, monkeypatch):
    """Only if a second server starts on the same database: the log must count it as `cli audit` does, at 0."""
    monkeypatch.setattr(accounting, "finish", lambda *args: False)  # as if refunded meanwhile
    caplog.set_level(logging.INFO, logger="qhack")
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    (logged,) = [r.fields for r in caplog.records if r.getMessage() == "query"]
    assert (logged["status"], logged["cost"]) == ("refunded", 0.0)


def test_a_refund_of_exactly_the_q_shown_works(server):
    """Q is a sum of costs: 0.1 + 0.7 is 0.7999999999999999, shown as 0.8. Refunding 0.8 gives all of it back."""
    with server.app.state.sessionmaker() as s:
        for cost in (0.1, 0.7):
            row = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, cost)
            accounting.finish(s, row, {}, 1)
        accounting.refund(s, alpha_id(server), 0.8, "test")
    assert q(server) == 0.0
    with server.app.state.sessionmaker() as s:
        assert accounting.audit(s).problems == []


def test_a_refund_a_hair_too_large_leaves_the_running_cost_in_q(server):
    """The tolerance lets a refund ask a hair more than Q minus the cost still running: Q stays at that cost, so if
    the running query fails, its own refund takes Q to 0 and not a hair below."""
    with server.app.state.sessionmaker() as s:
        ended = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 7.0)
        accounting.finish(s, ended, {}, 1)
        running = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 3.0)
        accounting.refund(s, alpha_id(server), 7.0000005, "a hair more than what ended")
        assert s.scalar(select(Team.query_cost_total).where(Team.name == "alpha")) == 3.0
        accounting.fail(s, running, "boom", 10)
        assert s.scalar(select(Team.query_cost_total).where(Team.name == "alpha")) == 0.0
        assert accounting.audit(s).problems == []


def test_the_q_the_cli_shows_can_be_refunded(server, capsys):
    """The CLI shows Q to the 0.001, as the API does (costs are multiples of 0.001): the number it shows can be
    refunded. Rounded to 2 decimals or to 6 digits, it could be a hair above Q, and be refused."""
    with server.app.state.sessionmaker() as s:
        s.execute(update(Team).where(Team.name == "alpha").values(query_cost_cap=5000.0))
        s.commit()
        row = accounting.charge(s, alpha_id(server), "experiment", SIMPLE_EXP, 1234.567)
        accounting.finish(s, row, {}, 1)
    assert "Q=  1234.567" in run(capsys, "list-teams")
    with pytest.raises(SystemExit, match="so at most 1234.567 can be refunded now"):
        cli.main(["refund", "alpha", "2000", "--reason", "too much"])
    run(capsys, "refund", "alpha", "1234.567", "--reason", "all of it")
    assert q(server) == 0.0


def test_refund_is_recorded_and_q_never_goes_below_zero(server, capsys):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    before = q(server)
    out = run(capsys, "refund", "alpha", 1.5, "--reason", "lost to a server problem")
    assert out.startswith("alpha: refunded 1.5, Q is now")
    assert q(server) == pytest.approx(before - 1.5, abs=1e-3)
    (refund,) = server.get(f"/admin/teams/{alpha_id(server)}/log", headers=ADMIN_H).json()[
        "refunds"
    ]
    assert (refund["amount"], refund["reason"]) == (1.5, "lost to a server problem")
    assert run(capsys, "audit").startswith("ok")

    for argv, error in (
        (["alpha", "1000"], "can't go below 0"),
        (["alpha", "-1"], "positive"),
        (["alpha", "nan"], "positive"),
        (["nobody", "1"], "no team named 'nobody'"),
    ):
        with pytest.raises(SystemExit, match=error):
            cli.main(["refund", *argv, "--reason", "x"])
    with pytest.raises(SystemExit):  # the reason is required
        cli.main(["refund", "alpha", "1"])
    assert q(server) == pytest.approx(before - 1.5, abs=1e-3)
