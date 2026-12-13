import pytest
import yaml

from qhack.contracts import (
    DeviceConfig,
    Experiment,
    InvalidExperiment,
    StubSimulator,
    circuit_duration_ns,
    query_rng,
)
from qhack.platform.settings import REPO_ROOT

DEVICE = DeviceConfig.model_validate(
    yaml.safe_load((REPO_ROOT / "device_configs" / "dev_device.yaml").read_text())
)

ALL_OPS = {
    "operations": [
        {"op": "set_flux", "qubit": 2, "flux": 0.1},
        {"op": "pulse", "qubit": 0, "amplitude": 0.3, "frequency_ghz": 5.1, "duration_ns": 20},
        {"op": "cz", "qubits": [0, 1]},
        {"op": "cz", "qubits": [3, 4], "duration_ns": 150},
        {"op": "idle", "duration_ns": 100},
    ],
    "measure": [0, 1],
    "shots": 100,
}


def test_experiment_parses_from_json():
    exp = Experiment.model_validate(ALL_OPS)
    assert [op.op for op in exp.operations] == ["set_flux", "pulse", "cz", "cz", "idle"]


def test_circuit_duration():
    exp = Experiment.model_validate(ALL_OPS)
    assert circuit_duration_ns(exp.operations, 200) == pytest.approx(20 + 200 + 150 + 100)


def test_stub_is_deterministic_and_shaped_right():
    exp = Experiment(measure=[0, 3], shots=300)
    sim = StubSimulator()
    a = sim.run(DEVICE, exp, query_rng(DEVICE, 1, 7))
    b = sim.run(DEVICE, exp, query_rng(DEVICE, 1, 7))
    c = sim.run(DEVICE, exp, query_rng(DEVICE, 2, 7))
    assert a == b and a != c
    assert a.qubits == [0, 3]
    assert len(a.i) == len(a.q) == 2 and len(a.i[0]) == 300


def test_validation_is_structural_only():
    sim = StubSimulator()
    any_pair = Experiment.model_validate(
        {"operations": [{"op": "cz", "qubits": [0, 4]}], "measure": [0], "shots": 1}
    )
    sim.validate(DEVICE, any_pair)  # layout hidden: any pair is accepted
    same = Experiment.model_validate(
        {"operations": [{"op": "cz", "qubits": [2, 2]}], "measure": [0], "shots": 1}
    )
    with pytest.raises(InvalidExperiment):
        sim.validate(DEVICE, same)


def test_public_info_has_no_layout():
    assert "coupling_map" not in DEVICE.public.model_dump()


def test_cz_duration_is_bounded():
    from pydantic import ValidationError

    from qhack.contracts import MAX_CIRCUIT_DURATION_NS, MAX_CZ_NS

    ok = {
        "operations": [{"op": "cz", "qubits": [0, 1], "duration_ns": MAX_CZ_NS}],
        "measure": [0],
        "shots": 1,
    }
    Experiment.model_validate(ok)
    ok["operations"][0]["duration_ns"] = MAX_CZ_NS + 1
    with pytest.raises(ValidationError):
        Experiment.model_validate(ok)
    assert MAX_CIRCUIT_DURATION_NS >= 200_000  # a single 200 µs idle (a long T1 delay) stays legal


@pytest.mark.parametrize(
    "op",
    [
        {
            "op": "pulse",
            "qubit": 0,
            "amplitude": 0.1,
            "frequency_ghz": 5.0,
            "duration_ns": 40,
            "phase_rad": "nan",
        },
        {
            "op": "pulse",
            "qubit": 0,
            "amplitude": 0.1,
            "frequency_ghz": 5.0,
            "duration_ns": 40,
            "drag": "inf",
        },
        {"op": "pulse", "qubit": 0, "amplitude": 0.1, "frequency_ghz": "inf", "duration_ns": 40},
        {"op": "pulse", "qubit": 0, "amplitude": 0.1, "frequency_ghz": 5.0, "duration_ns": 1e-300},
        {"op": "pulse", "qubit": 0, "amplitude": 0.1, "frequency_ghz": 5.0, "duration_ns": 0.4},
        {"op": "set_flux", "qubit": 0, "flux": "nan"},
        {"op": "cz", "qubits": [0, 1], "duration_ns": "nan"},
        {"op": "idle", "duration_ns": "nan"},
    ],
)
def test_operations_refuse_non_finite_numbers_and_tiny_pulses(op):
    """Security pass of 9 Dec: these used to pass validation and make the physics fail after the charge."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Experiment.model_validate({"operations": [op], "measure": [0], "shots": 1})


def test_the_shortest_pulse_is_accepted():
    from qhack.contracts import MIN_PULSE_NS

    op = {
        "op": "pulse",
        "qubit": 0,
        "amplitude": 0.1,
        "frequency_ghz": 5.0,
        "duration_ns": MIN_PULSE_NS,
    }
    Experiment.model_validate({"operations": [op], "measure": [0], "shots": 1})
