"""GET /experiments: pages, and what a team may see again of its past queries."""

from qhack.contracts import TaskScore

from .conftest import SIMPLE_EXP, A


def numbers(client, query=""):
    return [h["query_number"] for h in client.get(f"/experiments{query}", headers=A).json()]


def test_history_pages(client):
    for _ in range(3):
        client.post("/experiments", json=SIMPLE_EXP, headers=A)
    assert numbers(client) == [1, 2, 3]
    assert numbers(client, "?after=1") == [2, 3]
    assert numbers(client, "?after=1&limit=1") == [2]
    created = client.get("/experiments", headers=A).json()[0]["created_at"]
    assert created.endswith("+00:00")  # UTC, said explicitly
    for bad in ("?limit=0", "?limit=101", "?after=-1"):
        assert client.get(f"/experiments{bad}", headers=A).status_code == 422


def test_history_shows_what_the_team_got_but_never_the_fidelity(client):
    client.app.state.scorer.score_task = lambda d, s: TaskScore(fidelity=0.987654, score=0.4321)
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=A)
    report = client.post("/calibration", json={"parameter": "q0.t1_us"}, headers=A).json()
    client.post("/experiments", json=SIMPLE_EXP, headers=A)
    r = client.get("/experiments", headers=A)
    task, cal, exp = r.json()
    assert task["result"] == {"task_id": "ghz5", "score": 0.432}  # 3 decimals
    assert cal["result"] == report["report"]
    assert exp["result"] is None  # experiments: download again with /result
    assert "0.987654" not in r.text and "fidelity" not in r.text


def test_failed_queries_have_no_result(client):
    def boom(*a, **k):
        raise RuntimeError("x")

    client.app.state.scorer.score_task = boom
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=A)
    (record,) = client.get("/experiments", headers=A).json()
    assert (record["status"], record["cost"], record["result"]) == ("error", 0.0, None)


def test_a_result_is_not_recomputed_by_another_version_of_the_simulator(client, monkeypatch):
    """After a fix to the physics during the event, /result would give every past request the new physics, free."""
    client.post("/experiments", json=SIMPLE_EXP, headers=A)
    assert client.get("/experiments/1/result", headers=A).status_code == 200
    monkeypatch.setattr(client.app.state.platform, "engine", "stub-another-version")
    r = client.get("/experiments/1/result", headers=A)
    assert r.status_code == 410 and "run the experiment again" in r.json()["detail"].lower()
