import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from qhack.contracts import Experiment, TaskScore
from qhack.platform import pricing, services
from qhack.platform.auth import is_admin
from qhack.platform.schemas import StatusResponse

from .conftest import ADMIN_H, Q0, SIMPLE_EXP, A, B, make_client


def status(client, h):
    return client.get("/status", headers=h).json()


# ---------- basics ----------


def test_health_is_public(client):
    assert client.get("/health").json()["status"] == "ok"


def test_landing_and_console_pages(client):
    landing = client.get("/")
    assert landing.status_code == 200 and "Artifact X-5" in landing.text
    docs = client.get("/docs")
    assert docs.status_code == 200 and "/static/alien-docs.css" in docs.text
    for page in (landing, docs):
        assert "HIDDEN-DO-NOT-LEAK" not in page.text
    for f in ("alien.css", "alien-docs.css", "favicon.svg"):
        assert client.get(f"/static/{f}").status_code == 200


def test_auth_required(client):
    assert client.get("/device").status_code == 401
    assert client.get("/device", headers={"X-API-Key": "nope"}).status_code == 401


# ---------- leaks ----------


def test_device_never_leaks_hidden_or_layout(client):
    r = client.get("/device", headers=A)
    assert r.status_code == 200
    body = r.json()
    assert body["n_qubits"] == 5
    assert "hidden" not in body and "coupling_map" not in body
    assert "HIDDEN-DO-NOT-LEAK" not in r.text


def test_nothing_hidden_in_openapi_or_errors(client):
    assert "HIDDEN-DO-NOT-LEAK" not in client.get("/openapi.json").text
    r = client.post("/experiments", json=dict(SIMPLE_EXP, measure=[9]), headers=A)
    assert "HIDDEN" not in r.text


def test_cz_accepted_on_any_pair(client):
    """The layout is hidden: rejecting uncoupled pairs (for free!) would leak it."""
    for pair in ([0, 3], [2, 4], [1, 3]):
        exp = dict(SIMPLE_EXP, operations=[{"op": "cz", "qubits": pair}])
        assert client.post("/experiments", json=exp, headers=A).status_code == 200


def test_simulator_crash_is_generic_and_not_charged(client):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail: hidden value 5.123")

    client.app.state.simulator.run = boom
    r = client.post("/experiments", json=SIMPLE_EXP, headers=A)
    assert r.status_code == 500
    assert "5.123" not in r.text
    assert status(client, A)["query_cost_total"] == 0


def test_admin_disabled_without_key(monkeypatch):
    from qhack.platform.settings import Settings

    monkeypatch.delenv("ADMIN_KEY", raising=False)
    assert Settings.from_env().admin_key is None
    monkeypatch.setenv("ADMIN_KEY", "short")
    assert Settings.from_env().admin_key is None


# ---------- experiments and query cost ----------


def test_experiment_charges_query_cost_and_returns_iq(client):
    cost = pricing.experiment_cost(Experiment.model_validate(SIMPLE_EXP), 200)
    r = client.post("/experiments", json=SIMPLE_EXP, headers=A)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["cost"] == pytest.approx(cost)
    assert body["query_cost_total"] == pytest.approx(cost)
    res = body["result"]
    assert res["qubits"] == [0, 1]
    assert len(res["i"]) == 2 and len(res["i"][0]) == 500
    st = status(client, A)
    assert st["query_cost_total"] == pytest.approx(cost)
    assert st["efficiency"] == pytest.approx(1 / (1 + cost / Q0))
    assert status(client, B)["query_cost_total"] == 0


def test_pricing_formula():
    def cost(ops, measure=(0,), shots=500):
        exp = {"operations": ops, "measure": list(measure), "shots": shots}
        return pricing.experiment_cost(Experiment.model_validate(exp), 200)

    pulse = {"op": "pulse", "qubit": 0, "amplitude": 0.1, "frequency_ghz": 5.0, "duration_ns": 1000}
    assert cost([]) == pytest.approx(1.0)
    assert cost([pulse]) == pytest.approx(2.0)  # 1 + T/T0
    assert cost([{"op": "cz", "qubits": [0, 1]}]) == pytest.approx(1.2)  # nominal CZ, 200 ns
    assert cost([{"op": "idle", "duration_ns": 1000}]) == pytest.approx(1.02)  # idles at 1/50
    assert cost([pulse, {"op": "idle", "duration_ns": 50_000}]) == pytest.approx(3.0)
    assert cost([{"op": "set_flux", "qubit": 0, "flux": 0.1}]) == pytest.approx(1.0)  # instant
    assert cost([], shots=1) == pytest.approx(0.2)  # min shot factor
    assert cost([], measure=(0, 1, 2)) == pytest.approx(1.5)


def test_invalid_experiment_is_free(client):
    assert (
        client.post("/experiments", json=dict(SIMPLE_EXP, measure=[7]), headers=A).status_code
        == 400
    )
    bad_cz = dict(SIMPLE_EXP, operations=[{"op": "cz", "qubits": [2, 2]}])
    assert client.post("/experiments", json=bad_cz, headers=A).status_code == 400
    assert status(client, A)["query_cost_total"] == 0


def test_schema_errors_are_422(client):
    r = client.post("/experiments", json=dict(SIMPLE_EXP, shots=10**6), headers=A)
    assert r.status_code == 422


def test_safety_cap(tmp_path):
    c = make_client(tmp_path, cap=1.0)
    exp = dict(SIMPLE_EXP, measure=[0], operations=[], shots=500)  # cost 1.0
    assert c.post("/experiments", json=exp, headers=A).status_code == 200
    assert c.post("/experiments", json=exp, headers=A).status_code == 402
    assert status(c, A)["query_cost_total"] == pytest.approx(1.0)


def test_cap_holds_under_parallel_requests(tmp_path):
    c = make_client(tmp_path, cap=5.0)
    exp = dict(SIMPLE_EXP, measure=[0], operations=[], shots=500)  # cost 1.0 each
    with ThreadPoolExecutor(8) as pool:
        codes = list(
            pool.map(lambda _: c.post("/experiments", json=exp, headers=A).status_code, range(12))
        )
    assert codes.count(200) == 5 and codes.count(402) == 7
    assert status(c, A)["query_cost_total"] == pytest.approx(5.0)


def test_results_are_reproducible(client):
    first = client.post("/experiments", json=SIMPLE_EXP, headers=A).json()
    again = client.get(f"/experiments/{first['query_number']}/result", headers=A).json()
    assert again == first["result"]
    assert client.get(f"/experiments/{first['query_number']}/result", headers=B).status_code == 404


def test_history(client):
    client.post("/experiments", json=SIMPLE_EXP, headers=A)
    client.post("/calibration", json={"parameter": "q0.t1_us"}, headers=A)
    hist = client.get("/experiments", headers=A).json()
    assert [h["kind"] for h in hist] == ["experiment", "calibration"]
    assert [h["query_number"] for h in hist] == [1, 2]
    assert client.get("/experiments", headers=B).json() == []


def test_quote_is_free(client):
    assert client.post("/experiments/quote", json=SIMPLE_EXP, headers=A).json()["cost"] > 0
    assert status(client, A)["query_cost_total"] == 0


def test_quote_checks_like_a_run(client):
    """A quote must not price what a run would reject (found by the handout pilot)."""
    twice = SIMPLE_EXP | {"measure": [0, 0]}
    same_pair = SIMPLE_EXP | {"operations": [{"op": "cz", "qubits": [1, 1]}]}
    for exp in (twice, same_pair):
        quoted = client.post("/experiments/quote", json=exp, headers=A)
        ran = client.post("/experiments", json=exp, headers=A)
        assert quoted.status_code == ran.status_code == 400
        assert quoted.json() == ran.json()
    assert status(client, A)["query_cost_total"] == 0


def test_sequences_longer_than_200_us_are_refused_for_free(client):
    """Spec §8.4: at most 200 µs in total, a CZ without duration_ns at the nominal 200 ns. Checked before charging,
    alike in experiments, quotes and task attempts."""

    def idle(ns):
        return {"op": "idle", "duration_ns": ns}

    cz = {"op": "cz", "qubits": [0, 1]}
    exactly = [idle(199_800), cz]  # 199 800 + 200 = 200 000 ns
    tenths = [idle(0.1)] * 10 + [idle(199_999)]  # floats that add up to the cap
    for ops in (exactly, tenths):
        exp = SIMPLE_EXP | {"operations": ops}
        assert client.post("/experiments/quote", json=exp, headers=A).status_code == 200
        assert client.post("/experiments", json=exp, headers=A).status_code == 200
    task = {"task_id": "ghz5", "operations": exactly}
    assert client.post("/submissions/task", json=task, headers=A).status_code == 200
    q = status(client, A)["query_cost_total"]

    longer = (
        [idle(199_801), cz],
        [idle(200_000), idle(1)],
        [idle(199_500), cz | {"duration_ns": 1000}],
    )
    for ops in longer:
        exp = SIMPLE_EXP | {"operations": ops}
        quoted = client.post("/experiments/quote", json=exp, headers=A)
        ran = client.post("/experiments", json=exp, headers=A)
        assert quoted.status_code == ran.status_code == 400
        assert quoted.json() == ran.json() and "200000 ns" in ran.json()["detail"]
        task = {"task_id": "ghz5", "operations": ops}
        assert client.post("/submissions/task", json=task, headers=A).status_code == 400
    too_long_cz = SIMPLE_EXP | {
        "operations": [cz | {"duration_ns": 1001}]
    }  # the contract: at most 1000 ns
    assert client.post("/experiments", json=too_long_cz, headers=A).status_code == 422
    assert status(client, A)["query_cost_total"] == q


def test_calibration(client):
    r = client.post("/calibration", json={"parameter": "q0.t1_us"}, headers=A)
    assert r.status_code == 200
    assert r.json()["cost"] == pricing.CALIBRATION_REPORT_COST
    assert client.post("/calibration", json={"parameter": "secret"}, headers=A).status_code == 400


def test_rate_limit(tmp_path):
    c = make_client(tmp_path, rate=2)
    exp = dict(SIMPLE_EXP, shots=1)
    codes = [c.post("/experiments", json=exp, headers=A).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


# ---------- submissions and scoring ----------


def _fake_scores(client, scores):
    it = iter(scores)
    client.app.state.scorer.score_task = lambda device, sub: TaskScore(
        fidelity=0.5 + (s := next(it)) / 2, score=s
    )


def test_task_submissions_unlimited_best_counts(client):
    _fake_scores(client, [0.2, 0.6, 0.4, 0.1])
    sub = {"task_id": "ghz5", "operations": SIMPLE_EXP["operations"]}
    results = [client.post("/submissions/task", json=sub, headers=A).json() for _ in range(4)]
    assert [r["score"] for r in results] == [0.2, 0.6, 0.4, 0.1]
    assert results[-1]["best_score"] == 0.6
    assert results[-1]["query_cost_total"] == pytest.approx(4 * pricing.TASK_SUBMISSION_COST)
    assert "fidelity" not in results[-1]  # only F' is shown
    st = status(client, A)
    expected = 250 * 0.6 / (1 + 4 * pricing.TASK_SUBMISSION_COST / Q0)
    assert st["live_score"] == pytest.approx(expected)


def test_the_score_has_3_decimals_wherever_a_team_sees_it(client):
    _fake_scores(client, [0.123456789, 0.4567891])
    sub = {"task_id": "ghz5", "operations": []}
    first = client.post("/submissions/task", json=sub, headers=A).json()
    assert first["score"] == first["best_score"] == 0.123
    second = client.post("/submissions/task", json=sub, headers=A).json()
    assert second["score"] == second["best_score"] == 0.457
    assert status(client, A)["best_scores"]["ghz5"] == 0.457
    board = client.get("/leaderboard").json()
    assert board[0]["best_scores"]["ghz5"] == 0.457
    assert "123456789" not in client.get("/experiments", headers=A).text


def test_unknown_task_is_free(client):
    r = client.post("/submissions/task", json={"task_id": "nope", "operations": []}, headers=A)
    assert r.status_code == 400
    assert status(client, A)["query_cost_total"] == 0


def test_leaderboard_ranks_by_live_score(client):
    _fake_scores(client, [0.3, 0.9])
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=A)
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=B)
    board = client.get("/leaderboard").json()
    assert [r["team"] for r in board] == ["beta", "alpha"]
    assert board[0]["best_scores"]["ghz5"] == 0.9
    assert "HIDDEN" not in str(board) and "fidelity" not in str(board)


def test_leaderboard_ties_are_read_on_the_digits_shown(client, monkeypatch):
    """Live scores equal to the 3 decimals shown: the lower Q first, whatever the digits nobody sees."""
    rows = {
        name: StatusResponse.model_construct(
            team=name, live_score=live, query_cost_total=q, best_scores={"ghz5": 0.4}
        )
        for name, live, q in (("alpha", 100.0004, 50.0), ("beta", 100.0001, 10.0))
    }
    monkeypatch.setattr(services, "status_of", lambda p, session, team: rows[team.name])
    board = client.get("/leaderboard").json()
    assert [(r["team"], r["live_score"]) for r in board] == [("beta", 100.0), ("alpha", 100.0)]


def test_two_tasks_both_count_everywhere(client):
    """Each task's best F' counts with its points: status, leaderboard and the landing page show both."""
    best = {"ghz5": 0.6, "w5": 0.2}
    client.app.state.scorer.score_task = lambda device, sub: TaskScore(
        fidelity=0.9, score=best[sub.task_id]
    )
    for task, score in best.items():
        r = client.post("/submissions/task", json={"task_id": task, "operations": []}, headers=A)
        assert r.json()["best_score"] == score
    st = status(client, A)
    assert st["best_scores"] == best
    expected = (250 * 0.6 + 250 * 0.2) / (1 + 2 * pricing.TASK_SUBMISSION_COST / Q0)
    assert st["live_score"] == pytest.approx(expected)
    (row,) = [r for r in client.get("/leaderboard").json() if r["team"] == "alpha"]
    assert row["best_scores"] == best and row["live_score"] == pytest.approx(expected, abs=1e-3)
    landing = client.get("/").text
    assert all(f'class="task-id">{t}<' in landing for t in best)
    assert landing.count("250 PTS") == 2


def test_discovery_report(client):
    rep = {
        "estimates": {"q0.t1_us": {"value": 40.0, "uncertainty": 3.0}},
        "claims": {"coupled_pairs": [[0, 1], [1, 2]]},
    }
    r = client.post("/submissions/discovery", json=rep, headers=A)
    assert r.json() == {"status": "received", "n_estimates": 1, "n_claims": 2}
    assert status(client, A)["query_cost_total"] == 0  # free


def test_an_admin_key_with_letters_outside_ascii_works(tmp_path):
    """curl in a UTF-8 terminal sends such a key as UTF-8; the header arrives decoded as latin-1."""
    key = "chiave-segreta-" + chr(0xE8) + "-lunga"
    client = make_client(tmp_path, admin_key=key)
    assert client.get("/admin/teams", headers={"X-Admin-Key": key.encode()}).status_code == 200
    assert (
        client.get("/admin/teams", headers={"X-Admin-Key": b"chiave-segreta-e-lunga"}).status_code
        == 403
    )


def test_admin(client):
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=A)
    assert client.get("/admin/teams").status_code == 403
    # a key with a non-ASCII letter (headers arrive as latin-1) is just a wrong key, not a 500
    assert (
        client.get("/admin/teams", headers={"X-Admin-Key": "chiavé".encode("latin-1")}).status_code
        == 403
    )
    teams = client.get("/admin/teams", headers=ADMIN_H).json()
    assert {t["team"] for t in teams} == {"alpha", "beta"}
    # an environment value that isn't valid UTF-8 (on Linux, its bytes come as surrogates): compared, not a 500
    odd = "chiave-" + bytes([0xE8]).decode("utf-8", "surrogateescape") + "-segreta-lunga"
    assert not is_admin("chiave-segreta-lunga", odd)
    assert is_admin("chiave-" + chr(0xE8) + "-segreta-lunga", odd)  # its very bytes, sent as such
    log = client.get("/admin/teams/1/log", headers=ADMIN_H).json()
    assert log["queries"][0]["kind"] == "task"


def test_leaderboard_adds_the_law_bonus_once_published(tmp_path):
    """After the event (FINAL_BONUS_PATH): each row gets its law bonus and final score, ranked by the final."""
    bonus = tmp_path / "bonus.json"
    client = make_client(tmp_path, final_bonus_path=bonus, leaderboard_cache_s=0)
    _fake_scores(client, [0.3, 0.9])
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=A)
    client.post("/submissions/task", json={"task_id": "ghz5", "operations": []}, headers=B)
    board = client.get("/leaderboard").json()
    assert [r["team"] for r in board] == ["beta", "alpha"]
    assert all(r["law_bonus"] is None and r["final_score"] is None for r in board)  # no file yet

    bonus.write_text(json.dumps({"alpha": 500.0, "beta": 1.5}), encoding="utf-8")
    board = client.get("/leaderboard").json()
    assert [r["team"] for r in board] == ["alpha", "beta"]
    alpha, beta = board
    assert alpha["law_bonus"] == 500.0 and beta["law_bonus"] == 1.5
    assert alpha["final_score"] == pytest.approx(alpha["live_score"] + 500.0, abs=0.01)
    assert alpha["rank"] == 1 and beta["rank"] == 2

    bonus.write_text(
        "not json", encoding="utf-8"
    )  # a broken file: back to the live ranking, no error
    board = client.get("/leaderboard").json()
    assert [r["team"] for r in board] == ["beta", "alpha"] and board[0]["final_score"] is None
