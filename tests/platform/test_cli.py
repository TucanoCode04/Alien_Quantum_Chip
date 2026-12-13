"""The organiser CLI: teams, caps, and the database backup and restore of deploy/README.md."""

import sqlite3

import pytest

from qhack.platform import cli

from .conftest import SIMPLE_EXP, A, run


def status(server) -> dict:
    return server.get("/status", headers=A).json()


def test_teams(server, capsys):
    out = run(capsys, "create-team", "Gamma", "--cap", 800)
    key = out.split("(shown only once): ")[1].strip()
    assert server.get("/status", headers={"X-API-Key": key}).status_code == 200
    assert "Gamma" in run(capsys, "list-teams")
    assert run(capsys, "set-cap", "Gamma", 900) == "Gamma: cap 900\n"
    with pytest.raises(SystemExit):
        cli.main(["set-cap", "Nobody", "1"])


def test_backup_and_restore_while_the_server_runs(server, capsys, tmp_path):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    saved = status(server)
    copy = tmp_path / "backups" / "qhack-13.db"  # the folder is created
    run(capsys, "backup", copy)
    # one self-contained file, with no -wal or -shm file beside it
    assert sorted(f.name for f in copy.parent.iterdir()) == ["qhack-13.db"]
    with sqlite3.connect(copy) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    assert status(server)["query_cost_total"] > saved["query_cost_total"]

    run(capsys, "restore", copy)
    assert status(server) == saved
    again = server.post("/experiments", json=SIMPLE_EXP, headers=A).json()
    assert again["query_number"] == 2  # numbering goes on from the restored state
    with sqlite3.connect(tmp_path / "test.db") as db:
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_restore_never_wipes_the_database_by_mistake(server, capsys, tmp_path, monkeypatch):
    server.post("/experiments", json=SIMPLE_EXP, headers=A)
    before = status(server)
    (tmp_path / "notes.db").write_text("not a database")
    sqlite3.connect(tmp_path / "other.db").execute("CREATE TABLE t (x)").connection.close()
    for bad in ("typo.db", "notes.db", "other.db"):
        with pytest.raises(SystemExit):
            cli.main(["restore", str(tmp_path / bad)])
    assert not (tmp_path / "typo.db").exists()
    assert status(server) == before

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pw@localhost/qhack")
    with pytest.raises(SystemExit, match="pg_dump"):
        cli.main(["backup", str(tmp_path / "x.db")])
