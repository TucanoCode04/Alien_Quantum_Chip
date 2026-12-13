"""The final ranking (ranking.py), from the CLI as on Sunday (deploy/README.md §9): every team's last discovery
report out, the graded law bonuses in, final = live score + law bonus."""

import csv
import json
import re
from datetime import datetime

import pytest
from sqlalchemy import select

from qhack.contracts import DiscoveryReport, TaskScore
from qhack.platform import accounting, cli
from qhack.platform.db import Team

from .conftest import Q0, SIMPLE_EXP, A, B, make_client, run

FIRST = {"estimates": {"q0.t1_us": {"value": 30.0, "uncertainty": 5.0}}}
LAST = {
    "estimates": {"q0.t1_us": {"value": 31.0, "uncertainty": 2.0}},
    "claims": {"coupled_pairs": [[0, 1]]},
}
P_GHZ = 250.0  # ghz5's points in dev_device.yaml


@pytest.fixture
def ended(tmp_path, monkeypatch):
    """After a small event: alpha ran two experiments, scored 0.8 and sent two reports; beta scored 0.5 and sent
    none; gamma did nothing. The CLI works on the same database, as with `docker exec`."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("EVENT_END", "2026-12-01T12:00:00+01:00")  # over
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    # the CLI reads Q0 from the environment, like the server: the same Q0 as the app
    monkeypatch.setenv("Q0", str(Q0))
    c = make_client(tmp_path)
    for _ in range(2):
        assert c.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    for headers, score in ((A, 0.8), (B, 0.5)):
        c.app.state.scorer.score_task = lambda d, s, score=score: TaskScore(
            fidelity=0.9, score=score
        )
        sub = {"task_id": "ghz5", "operations": []}
        assert c.post("/submissions/task", json=sub, headers=headers).status_code == 200
    for report in (FIRST, LAST):
        assert c.post("/submissions/discovery", json=report, headers=A).status_code == 200
    cli.main(["create-team", "gamma"])
    return c


def live(client, headers, score) -> float:
    q = client.get("/status", headers=headers).json()["query_cost_total"]  # rounded to 3 decimals
    return P_GHZ * score / (1 + q / Q0)


def test_export_reports_gives_each_teams_last_report(ended, capsys, tmp_path):
    reports, template = tmp_path / "final" / "reports.json", tmp_path / "final" / "bonus.json"
    out = run(capsys, "export-reports", reports, "--bonus-template", template)
    assert "1 of 3 teams sent a discovery report" in out
    assert "WARNING" not in out
    got = json.loads(reports.read_text(encoding="utf-8"))
    assert got["alpha"]["report"] == DiscoveryReport.model_validate(LAST).model_dump(mode="json")
    assert datetime.fromisoformat(got["alpha"]["sent"]).tzinfo is not None
    assert got["beta"] is None and got["gamma"] is None
    assert json.loads(template.read_text(encoding="utf-8")) == {"alpha": 0, "beta": 0, "gamma": 0}


def test_final_is_live_plus_bonus(ended, capsys, tmp_path):
    bonus, ranking = tmp_path / "bonus.json", tmp_path / "ranking.csv"
    bonus.write_text(json.dumps({"alpha": 0, "beta": 80.5, "gamma": 5}), encoding="utf-8")
    out = run(capsys, "final-ranking", "--bonus", bonus, "--csv", ranking)
    assert "WARNING" not in out
    with ranking.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    alpha, beta = live(ended, A, 0.8), live(ended, B, 0.5)
    assert alpha > beta  # live, alpha leads...
    # ...but beta's bonus overtakes it
    assert [r["team"] for r in rows] == ["beta", "alpha", "gamma"]
    finals = {r["team"]: float(r["final_score"]) for r in rows}
    assert finals == pytest.approx({"alpha": alpha, "beta": beta + 80.5, "gamma": 5.0}, abs=1e-3)
    assert (
        rows[0]["best_ghz5"] == "0.5"
        and rows[1]["last_report_utc"]
        and not rows[0]["last_report_utc"]
    )
    header = out.splitlines()[0].split()
    assert header[:3] == ["#", "team", "final"] and "ghz5" in header
    assert out.splitlines()[3].split()[-1] == "none"  # gamma never sent a report


def test_without_a_bonus_file_the_live_score_decides(ended, capsys):
    out = run(capsys, "final-ranking")
    assert "WARNING: no --bonus file: every law bonus is 0" in out
    assert [line.split()[1] for line in out.splitlines()[2:5]] == ["alpha", "beta", "gamma"]


def test_a_bonus_file_that_cant_be_right_ranks_nothing(ended, capsys, tmp_path):
    bonus = tmp_path / "bonus.json"
    for content, error in (
        ({"alpha": 1, "Beta": 2}, "these are not teams: ['Beta']"),
        ({"alpha": "ten"}, "the bonus of 'alpha' is not a number"),
        ({"alpha": True}, "the bonus of 'alpha' is not a number"),
        ([1, 2], "expected"),
    ):
        bonus.write_text(json.dumps(content), encoding="utf-8")
        with pytest.raises(SystemExit, match=re.escape(error)):
            cli.main(["final-ranking", "--bonus", str(bonus)])
    with pytest.raises(SystemExit, match="can't read"):
        cli.main(["final-ranking", "--bonus", str(tmp_path / "typo.json")])
    bonus.write_text(json.dumps({"alpha": 1, "beta": 2}), encoding="utf-8")
    assert "WARNING: no law bonus for gamma: counted as 0" in run(
        capsys, "final-ranking", "--bonus", bonus
    )


def test_it_says_when_the_ranking_is_not_final(ended, capsys, monkeypatch, tmp_path):
    monkeypatch.setenv("EVENT_END", "2999-01-01T12:00:00+01:00")
    assert "this ranking is NOT final" in run(capsys, "final-ranking")
    assert "this ranking is NOT final" in run(capsys, "export-reports", tmp_path / "reports.json")
    monkeypatch.delenv("EVENT_END")
    assert "EVENT_END is not set" in run(capsys, "final-ranking")


def test_it_says_when_queries_are_still_running(ended, capsys, tmp_path):
    """A task attempt charged just before the end can still be running: its cost is in Q, its score not yet."""
    with ended.app.state.sessionmaker() as s:
        alpha = s.scalar(select(Team.id).where(Team.name == "alpha"))
        row = accounting.charge(s, alpha, "task", {"task_id": "ghz5", "operations": []}, 5.0)
        out = run(capsys, "final-ranking")
        assert "WARNING: queries charged before the end and still running: 1." in out
        assert "running now: alpha #4 (task)" in run(capsys, "audit")  # what to wait for
        accounting.finish(s, row, {"task_id": "ghz5", "score": 0.9, "fidelity": 0.95}, 10)
    out = run(capsys, "final-ranking", "--csv", tmp_path / "ranking.csv")
    assert "still running" not in out
    with (tmp_path / "ranking.csv").open(encoding="utf-8") as f:
        assert {r["team"]: float(r["best_ghz5"]) for r in csv.DictReader(f)}["alpha"] == 0.9


def test_ties_are_read_on_the_digits_shown(ended, capsys, tmp_path):
    """Finals that differ only beyond the 2 decimals shown are a tie: the lower Q wins (handout §4.3)."""
    alpha, beta = live(ended, A, 0.8), live(ended, B, 0.5)
    bonus = tmp_path / "bonus.json"
    bonus.write_text(
        json.dumps({"alpha": 200.004 - alpha, "beta": 200.001 - beta, "gamma": 0}), encoding="utf-8"
    )
    out = run(capsys, "final-ranking", "--bonus", bonus)
    rows = [line.split() for line in out.splitlines()[1:3]]
    assert [r[1] for r in rows] == ["beta", "alpha"]  # beta spent less
    assert rows[0][2] == rows[1][2] == "200.00"


def test_ties_go_to_the_lower_q(ended, capsys, tmp_path):
    key = run(capsys, "create-team", "delta").split("(shown only once): ")[1].strip()
    assert (
        ended.post("/experiments", json=SIMPLE_EXP, headers={"X-API-Key": key}).status_code == 200
    )
    out = run(capsys, "final-ranking")
    assert [line.split()[1] for line in out.splitlines()[4:6]] == ["gamma", "delta"]  # both 0
