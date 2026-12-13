"""The server checks its device file when it starts: a file the simulator can't use stops it at once."""

import pytest
import yaml

from qhack.physics import simulator as physics
from qhack.platform.settings import REPO_ROOT

from .conftest import make_client

DEVICES = REPO_ROOT / "device_configs"


@pytest.fixture(autouse=True)
def fresh_parameters(monkeypatch):
    """The physics caches each device's parameters by id(device): once an earlier test's device is freed, a new
    device can get its id and, with it, the old parameters (not on the server, which keeps one device; Davide has
    it in MESSAGES.md §1.0). Each test here starts with an empty cache."""
    monkeypatch.setattr(physics, "_params_cache", {})


def broken(tmp_path, change):
    """A copy of the physics dev device, changed by `change`."""
    d = yaml.safe_load((DEVICES / "physics_dev_device.yaml").read_text(encoding="utf-8"))
    change(d)
    path = tmp_path / "device.yaml"
    path.write_text(yaml.safe_dump(d), encoding="utf-8")
    return path


def t2_above_2_t1(d):
    d["hidden"]["qubits"][0]["t2_us"] = 3 * d["hidden"]["qubits"][0]["t1_us"]


def unknown_report(d):
    d["public"]["calibration_parameters"].append("q0.t9_us")


def unknown_task(d):
    d["public"]["tasks"].append({"id": "ghz9", "description": "nine qubits", "points": 10})


@pytest.mark.parametrize("change", [t2_above_2_t1, unknown_report, unknown_task])
def test_a_device_file_the_simulator_cannot_use_stops_the_server(tmp_path, change):
    path = broken(tmp_path, change)
    with pytest.raises(RuntimeError, match="the device file does not work with the simulator"):
        make_client(tmp_path, device_config=path, simulator="physics")


def test_the_stubs_device_file_with_the_physics_stops_the_server(tmp_path):
    with pytest.raises(RuntimeError, match="the device file does not work with the simulator"):
        make_client(tmp_path, device_config=DEVICES / "dev_device.yaml", simulator="physics")


@pytest.mark.parametrize(
    ("name", "simulator"),
    [
        ("dev_device.yaml", "stub"),
        ("physics_dev_device.yaml", "physics"),
        ("challenge_device.yaml", "physics"),
    ],
)
def test_every_device_file_of_the_repo_starts_with_its_simulator(tmp_path, name, simulator):
    client = make_client(tmp_path, device_config=DEVICES / name, simulator=simulator)
    assert client.get("/health").json()["status"] == "ok"
