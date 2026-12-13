"""Each query saves the version of the code and device that ran it (state.engine_version): if the physics gets a fix
during the event, we know which queries ran before it. And a database made before that column gets it at startup."""

import json
import sqlite3

from fastapi.testclient import TestClient

from qhack.platform.app import create_app
from qhack.platform.settings import REPO_ROOT
from qhack.platform.state import engine_version

from .conftest import SIMPLE_EXP, A, B, run

DEV = REPO_ROOT / "device_configs" / "dev_device.yaml"
PHYSICS_DEV = REPO_ROOT / "device_configs" / "physics_dev_device.yaml"


def test_the_version_changes_with_the_simulator_and_the_device():
    v = engine_version("stub", DEV)
    assert v.startswith("stub-") and len(v) == len("stub-") + 12
    assert engine_version("stub", DEV) == v
    assert engine_version("physics", DEV) != v
    assert engine_version("stub", PHYSICS_DEV).removeprefix("stub-") != v.removeprefix("stub-")


def test_every_charged_query_saves_it(server, capsys, tmp_path):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    assert server.post("/calibration", json={"parameter": "q0.t1_us"}, headers=B).status_code == 200
    sub = {"task_id": "ghz5", "operations": []}
    assert server.post("/submissions/task", json=sub, headers=A).status_code == 200
    run(capsys, "export-logs", tmp_path / "logs.jsonl")
    lines = [
        json.loads(x) for x in (tmp_path / "logs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    engine = server.app.state.platform.engine
    assert [e["engine"] for e in lines] == [engine] * 3 and engine.startswith("stub-")
    assert "engine" not in server.get("/experiments", headers=A).json()[0]  # ours only


def test_a_database_from_before_gets_the_column_at_startup(server, capsys):
    assert server.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    db = server.app.state.settings.database_url.removeprefix("sqlite:///")
    with sqlite3.connect(db) as conn:  # as it was before this version
        conn.execute("ALTER TABLE queries DROP COLUMN engine")
    conn.close()

    again = TestClient(create_app(server.app.state.settings))
    assert again.post("/experiments", json=SIMPLE_EXP, headers=A).status_code == 200
    with sqlite3.connect(db) as conn:
        engines = [r[0] for r in conn.execute("SELECT engine FROM queries ORDER BY id")]
    conn.close()
    assert engines == [None, again.app.state.platform.engine]
    assert again.get("/experiments/1/result", headers=A).status_code == 200
    assert run(capsys, "audit").startswith("ok")
