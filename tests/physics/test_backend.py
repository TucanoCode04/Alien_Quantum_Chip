"""The physics backend through the real API (SIMULATOR=physics)."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from qhack.platform.app import create_app
from qhack.platform.auth import hash_key
from qhack.platform.db import Team
from qhack.platform.settings import REPO_ROOT, Settings

KEY = {"X-API-Key": "key-physics"}


@pytest.fixture
def client(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        device_config=REPO_ROOT / "device_configs" / "physics_dev_device.yaml",
        simulator="physics",
        admin_key=None,
        query_cost_cap=1e6,
        q0=300.0,
        rate_limit_per_minute=1000,
    )
    app = create_app(settings)
    with app.state.sessionmaker() as s:
        s.add(Team(name="physics", api_key_hash=hash_key("key-physics"), query_cost_cap=1e6))
        s.commit()
    return TestClient(app)


def run(client, ops, measure, shots=1000):
    r = client.post(
        "/experiments", headers=KEY, json={"operations": ops, "measure": measure, "shots": shots}
    )
    assert r.status_code == 200, r.text
    res = r.json()["result"]
    return np.array(res["i"]), np.array(res["q"])


def pulse(amp, q=0, f=5.1183, duration=40.0):
    return {
        "op": "pulse",
        "qubit": q,
        "amplitude": amp,
        "frequency_ghz": f,
        "duration_ns": duration,
    }


def test_rabi_moves_the_iq_cloud(client):
    i0, _ = run(client, [], [0])
    i_pi, _ = run(client, [pulse(0.5)], [0])  # roughly a π-pulse on q0 for the dev parameters
    assert i0.mean() > 0.8 and i_pi.mean() < 0.0


def test_results_are_deterministic_and_rerunnable(client):
    r = client.post(
        "/experiments",
        headers=KEY,
        json={"operations": [pulse(0.3)], "measure": [0, 2], "shots": 50},
    ).json()
    again = client.get(f"/experiments/{r['query_number']}/result", headers=KEY).json()
    assert again == r["result"]


def test_task_scoring_is_deterministic(client):
    body = {"task_id": "ghz5", "operations": [pulse(0.25)]}
    a = client.post("/submissions/task", headers=KEY, json=body).json()
    b = client.post("/submissions/task", headers=KEY, json=body).json()
    assert a["score"] == b["score"] and 0.0 <= a["score"] <= 1.0
    assert "fidelity" not in a


def test_empty_circuit_scores_zero(client):
    r = client.post("/submissions/task", headers=KEY, json={"task_id": "ghz5", "operations": []})
    assert r.json()["score"] == pytest.approx(0.0, abs=1e-9)


def test_calibration_report_is_close(client):
    r = client.post("/calibration", headers=KEY, json={"parameter": "q0.t1_us"}).json()
    rep = r["report"]
    assert math.isclose(rep["value"], 62.0, rel_tol=0.25) and rep["uncertainty"] > 0


def test_ghz_fidelity_accepts_any_relative_phase():
    from qhack.physics.params import BaseParams
    from qhack.physics.simulator import ghz_fidelity

    p = BaseParams.model_validate(
        {"qubits": [{"f_max_ghz": 5, "alpha_ghz": -0.2, "asym": 0.4, "drive_ghz_per_au": 0.05}] * 2}
    )
    b = 1 * 3 + 1  # |11>
    for phi in (0.0, 1.0, 2.5):
        psi = np.zeros(9, complex)
        psi[0], psi[b] = 1 / np.sqrt(2), np.exp(1j * phi) / np.sqrt(2)
        assert ghz_fidelity(np.outer(psi, psi.conj()), p) == pytest.approx(1.0)
    mixed = np.zeros((9, 9), complex)
    mixed[0, 0] = mixed[b, b] = 0.5  # classical mixture: no coherence
    assert ghz_fidelity(mixed, p) == pytest.approx(0.5)
