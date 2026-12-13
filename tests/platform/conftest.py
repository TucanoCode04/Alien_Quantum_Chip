import pytest
from fastapi.testclient import TestClient

from qhack.platform import cli
from qhack.platform.app import create_app
from qhack.platform.auth import hash_key
from qhack.platform.db import Team
from qhack.platform.settings import REPO_ROOT, Settings

ADMIN = "test-admin-key-0123456789"
Q0 = 300.0


def make_client(tmp_path, cap: float = 1000.0, rate: int = 1000, **overrides):
    """A test app with teams alpha and beta. `overrides`: any Settings field."""
    fields = {
        "database_url": f"sqlite:///{tmp_path / 'test.db'}",
        "device_config": REPO_ROOT / "device_configs" / "dev_device.yaml",
        "simulator": "stub",
        "admin_key": ADMIN,
        "query_cost_cap": cap,
        "q0": Q0,
        "rate_limit_per_minute": rate,
    }
    settings = Settings(**(fields | overrides))
    app = create_app(settings)
    with app.state.sessionmaker() as s:
        for name, key in [("alpha", "key-alpha"), ("beta", "key-beta")]:
            s.add(Team(name=name, api_key_hash=hash_key(key), query_cost_cap=cap))
        s.commit()
    return TestClient(app)


@pytest.fixture
def client(tmp_path):
    return make_client(tmp_path)


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A running app, and the CLI pointed at the same database (as with `docker exec`)."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.delenv("ADMIN_KEY", raising=False)
    return make_client(tmp_path)


def run(capsys, *argv) -> str:
    """An organiser command, as with `docker exec qhack python -m qhack.platform.cli ...`: its output."""
    capsys.readouterr()
    cli.main([str(a) for a in argv])
    return capsys.readouterr().out


A = {"X-API-Key": "key-alpha"}
B = {"X-API-Key": "key-beta"}
ADMIN_H = {"X-Admin-Key": ADMIN}

SIMPLE_EXP = {
    "operations": [
        {"op": "pulse", "qubit": 0, "amplitude": 0.5, "frequency_ghz": 5.1, "duration_ns": 20},
        {"op": "cz", "qubits": [0, 1]},
        {"op": "idle", "duration_ns": 100},
    ],
    "measure": [0, 1],
    "shots": 500,
}
