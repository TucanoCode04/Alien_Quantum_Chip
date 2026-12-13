"""The organisers' commands for teams and logs (organisers.py), through the CLI as with `docker exec`: keys,
blocking, names, deleting test teams, the logs export and the errors on our side."""

import json
import re
from datetime import datetime

import pytest
from sqlalchemy import select

from qhack.contracts import InvalidExperiment
from qhack.platform import accounting, cli
from qhack.platform.db import Team

from .conftest import SIMPLE_EXP, A, B, run


def key_of(out: str) -> dict:
    return {"X-API-Key": out.split("(shown only once): ")[1].split()[0]}


def team_id(client, name: str) -> int:
    with client.app.state.sessionmaker() as s:
        return s.scalar(select(Team.id).where(Team.name == name))


def test_new_key_replaces_a_lost_or_leaked_one(server, capsys):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    before = server.get("/status", headers=A).json()
    out = run(capsys, "new-key", "alpha")
    assert "the old key no longer works" in out
    new = key_of(out)
    assert server.get("/status", headers=A).status_code == 401
    assert server.get("/status", headers=new).json() == before  # the same team: Q, scores, log
    assert server.get("/experiments/1/result", headers=new).status_code == 200
    assert server.get("/status", headers=B).status_code == 200


def test_a_blocked_team_gets_in_again_with_a_new_key(server, capsys):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    before = server.get("/status", headers=A).json()
    assert "alpha is blocked" in run(capsys, "block-team", "alpha")
    assert server.get("/status", headers=A).status_code == 401
    teams = {line.split()[1]: line for line in run(capsys, "list-teams").splitlines()}
    assert teams["alpha"].endswith("BLOCKED") and not teams["beta"].endswith("BLOCKED")
    new = key_of(run(capsys, "new-key", "alpha"))
    assert server.get("/status", headers=new).json() == before
    assert "BLOCKED" not in run(capsys, "list-teams")


def test_team_names_and_caps(server, capsys):
    assert run(capsys, "rename-team", "alpha", "Alpha Centauri") == "alpha is now Alpha Centauri\n"
    assert server.get("/status", headers=A).json()["team"] == "Alpha Centauri"
    for argv, error in (
        (
            ["rename-team", "beta", "Alpha Centauri"],
            "there is already a team named 'Alpha Centauri'",
        ),
        (["rename-team", "nobody", "x"], "no team named 'nobody'"),
        (["rename-team", "beta", " beta"], "can't be a team name"),
        (["create-team", "beta"], "there is already a team named 'beta'"),
        (["create-team", ""], "can't be a team name"),
        (["create-team", "x" * 101], "can't be a team name"),
        (["create-team", "tab\tname"], "can't be a team name"),
        (["create-team", "gamma", "--cap", "0"], "the cap must be a positive number"),
        (["set-cap", "beta", "nan"], "the cap must be a positive number"),
    ):
        with pytest.raises(SystemExit, match=re.escape(error)):
            cli.main(argv)
    assert [line.split()[1] for line in run(capsys, "list-teams").splitlines()] == ["Alpha", "beta"]


def test_delete_a_test_team_and_everything_it_did(server, capsys):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    report = {"claims": {"coupled_pairs": [[0, 1]]}}
    assert server.post("/submissions/discovery", json=report, headers=A).status_code == 200
    run(capsys, "refund", "alpha", 0.5, "--reason", "test")
    assert server.post("/experiments", json=SIMPLE_EXP, headers=B).status_code == 200
    beta = server.get("/status", headers=B).json()

    out = run(capsys, "delete-team", "alpha")
    assert "records: queries: 1, discovery reports: 1, refunds: 1. Nothing deleted" in out
    assert server.get("/status", headers=A).status_code == 200

    out = run(capsys, "delete-team", "alpha", "--yes")
    assert out == "deleted alpha and its records (queries: 1, discovery reports: 1, refunds: 1)\n"
    assert server.get("/status", headers=A).status_code == 401
    assert [line.split()[1] for line in run(capsys, "list-teams").splitlines()] == ["beta"]
    assert server.get("/status", headers=B).json() == beta
    assert run(capsys, "audit").startswith("ok")
    with pytest.raises(SystemExit, match="no team named 'alpha'"):
        cli.main(["delete-team", "alpha", "--yes"])


def test_a_deleted_teams_id_is_never_given_again(server, capsys):
    """The server remembers teams by id (the workers' fair share, the rate limits): a new team must not inherit a
    deleted one's."""
    beta = team_id(server, "beta")  # the newest team
    run(capsys, "delete-team", "beta", "--yes")
    run(capsys, "create-team", "gamma")
    assert team_id(server, "gamma") > beta


def test_during_the_event_a_team_with_queries_cant_be_deleted(server, capsys, monkeypatch):
    monkeypatch.setenv("EVENT_START", "2026-01-01T12:00:00+01:00")
    monkeypatch.setenv("EVENT_END", "2999-01-01T12:00:00+01:00")
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    with pytest.raises(SystemExit, match="the event is running and alpha has queries"):
        cli.main(["delete-team", "alpha", "--yes"])
    assert server.get("/status", headers=A).status_code == 200
    assert run(capsys, "delete-team", "beta", "--yes").startswith("deleted beta")  # no queries
    monkeypatch.setenv("EVENT_END", "2026-01-02T12:00:00+01:00")  # over
    assert run(capsys, "delete-team", "alpha", "--yes").startswith("deleted alpha")


def test_with_only_an_end_the_event_runs_until_it(server, capsys, monkeypatch):
    monkeypatch.setenv("EVENT_END", "2999-01-01T12:00:00+01:00")
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    with pytest.raises(SystemExit, match="the event is running and alpha has queries"):
        cli.main(["delete-team", "alpha", "--yes"])


def test_a_team_with_a_query_still_running_cant_be_deleted(server, capsys):
    """Without event hours too (a test server): the query would end on a team that's gone."""
    with server.app.state.sessionmaker() as s:  # charged, not ended yet
        accounting.charge(s, team_id(server, "alpha"), "experiment", SIMPLE_EXP, 1.0)
    with pytest.raises(SystemExit, match=r"alpha still has queries running \(1\)"):
        cli.main(["delete-team", "alpha", "--yes"])
    assert server.get("/status", headers=A).status_code == 200
    with server.app.state.sessionmaker() as s:  # it ends (here: refunded, as after a restart)
        accounting.refund_interrupted(s)
    assert run(capsys, "delete-team", "alpha", "--yes").startswith("deleted alpha")


def test_export_logs_in_time_order(server, capsys, tmp_path):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    assert server.post("/calibration", json={"parameter": "q0.t1_us"}, headers=B).status_code == 200
    report = {"claims": {"coupled_pairs": [[0, 1]]}}
    assert server.post("/submissions/discovery", json=report, headers=A).status_code == 200
    run(capsys, "refund", "alpha", 0.5, "--reason", "a server problem")
    sub = {"task_id": "ghz5", "operations": []}
    assert server.post("/submissions/task", json=sub, headers=A).status_code == 200

    file = tmp_path / "logs" / "all.jsonl"
    out = run(capsys, "export-logs", file)
    assert (
        "queries: 3, discovery reports: 1, refunds: 1" in out
        and "keep it with the organisers" in out
    )
    lines = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
    assert [(e["team"], e["type"], e.get("kind")) for e in lines] == [
        ("alpha", "query", "experiment"),
        ("beta", "query", "calibration"),
        ("alpha", "discovery_report", None),
        ("alpha", "refund", None),
        ("alpha", "query", "task"),
    ]
    times = [datetime.fromisoformat(e["time"]) for e in lines]
    assert times == sorted(times) and all(t.tzinfo for t in times)
    experiment, *_, refund, task = lines
    assert experiment["request"]["shots"] == 500 and experiment["status"] == "ok"
    assert experiment["number"] == 1 and experiment["cost"] > 0
    assert lines[2]["report"]["claims"] == {"coupled_pairs": [[0, 1]]}
    assert (refund["amount"], refund["reason"]) == (0.5, "a server problem")
    assert "fidelity" in task["summary"]  # what the teams never see: the export stays with us

    run(capsys, "export-logs", tmp_path / "alpha.jsonl", "--team", "alpha")
    alpha = (tmp_path / "alpha.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(alpha) == 4 and {json.loads(line)["team"] for line in alpha} == {"alpha"}
    with pytest.raises(SystemExit, match="no team named"):
        cli.main(["export-logs", str(tmp_path / "x.jsonl"), "--team", "nobody"])


def test_errors_shows_ours_with_their_requests(server, capsys):
    simulate = server.app.state.simulator.run

    def invalid(*a, **k):
        raise InvalidExperiment("not on this chip")

    def boom(*a, **k):
        raise RuntimeError("boom")

    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    for broken, code in ((invalid, 400), (boom, 500)):
        server.app.state.simulator.run = broken
        assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == code
    server.app.state.simulator.run = simulate
    with server.app.state.sessionmaker() as s:  # a query cut off by a restart
        accounting.charge(s, team_id(server, "beta"), "experiment", {"shots": 7}, 1.0)
        accounting.refund_interrupted(s)

    lines = run(capsys, "errors").splitlines()
    assert lines[0] == (
        "failed queries. internal errors: 1, interrupted by a restart: 1, "
        "invalid (the teams' own mistakes): 1"
    )
    alpha, beta = team_id(server, "alpha"), team_id(server, "beta")
    engine = server.app.state.platform.engine
    assert lines[1].endswith(f"alpha (team id {alpha}) #3 experiment on {engine}: internal error")
    assert json.loads(lines[2])["shots"] == 500  # the request, to reproduce it
    assert lines[3].endswith(
        f"beta (team id {beta}) #1 experiment on None: {accounting.INTERRUPTED}"
    )
    assert json.loads(lines[4]) == {"shots": 7}
    assert "tracebacks" in lines[5] and len(lines) == 6
    assert len(run(capsys, "errors", "--last", 1).splitlines()) == 4
