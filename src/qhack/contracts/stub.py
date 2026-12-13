"""Fake simulator/scorer so the platform can be built and tested before the physics exists.

It does no physics: each measured qubit is |0> or |1> with 50 % probability, drawn as
two Gaussian IQ clouds. Good enough to develop and test the API.
"""

import numpy as np

from .device import DeviceConfig
from .experiment import Experiment, MeasurementResult
from .simulator import InvalidExperiment
from .submissions import CalibrationReport, TaskScore, TaskSubmission


def validate_basic(device: DeviceConfig, measured: list[int], ops) -> None:
    """Structural checks every simulator must do. Never depends on hidden physics."""
    n = device.public.n_qubits
    for q in measured:
        if not 0 <= q < n:
            raise InvalidExperiment(f"qubit {q} does not exist (device has {n} qubits)")
    if len(set(measured)) != len(measured):
        raise InvalidExperiment("a qubit is measured twice")
    for k, op in enumerate(ops):
        if op.op == "cz":
            a, b = op.qubits
            if a == b or not (0 <= a < n and 0 <= b < n):
                raise InvalidExperiment(f"operation {k}: CZ needs two distinct existing qubits")
        elif op.op in ("pulse", "set_flux") and not 0 <= op.qubit < n:
            raise InvalidExperiment(f"operation {k}: qubit {op.qubit} does not exist")


class StubSimulator:
    def validate(self, device: DeviceConfig, exp: Experiment) -> None:
        validate_basic(device, exp.measure, exp.operations)

    def run(
        self, device: DeviceConfig, exp: Experiment, rng: np.random.Generator
    ) -> MeasurementResult:
        k, s = len(exp.measure), exp.shots
        bits = rng.integers(0, 2, size=(k, s))
        centers = np.where(bits == 0, 1.0, -1.0)
        i = centers + rng.normal(0, 0.3, size=(k, s))
        q = rng.normal(0, 0.3, size=(k, s))
        return MeasurementResult(qubits=list(exp.measure), i=i.tolist(), q=q.tolist())

    def calibration_report(
        self, device: DeviceConfig, parameter: str, rng: np.random.Generator
    ) -> CalibrationReport:
        if parameter not in device.public.calibration_parameters:
            raise InvalidExperiment(f"unknown calibration parameter {parameter!r}")
        return CalibrationReport(
            parameter=parameter, value=float(rng.normal(1, 0.1)), uncertainty=0.1
        )


class StubScorer:
    def score_task(self, device: DeviceConfig, sub: TaskSubmission) -> TaskScore:
        return TaskScore(fidelity=0.0, score=0.0)
