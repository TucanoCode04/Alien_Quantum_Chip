"""Interfaces between platform and physics.  SHARED CONTRACT: both must approve changes."""

from typing import Protocol

import numpy as np

from .device import DeviceConfig
from .experiment import Experiment, MeasurementResult
from .submissions import CalibrationReport, TaskScore, TaskSubmission


class InvalidExperiment(ValueError):
    """Raised by the physics side. The message is shown to participants: no hidden info in it!"""


class Simulator(Protocol):
    def validate(self, device: DeviceConfig, exp: Experiment) -> None:
        """Raise InvalidExperiment if the experiment is structurally invalid.

        Structure only (indices, ranges). Invalid experiments are FREE, so any check that
        depends on hidden physics (e.g. the layout) would be a free oracle.
        """

    def run(
        self, device: DeviceConfig, exp: Experiment, rng: np.random.Generator
    ) -> MeasurementResult: ...

    def calibration_report(
        self, device: DeviceConfig, parameter: str, rng: np.random.Generator
    ) -> CalibrationReport: ...


class Scorer(Protocol):
    def score_task(self, device: DeviceConfig, sub: TaskSubmission) -> TaskScore:
        """F and F' of the prepared state vs. the task target, on the true model."""


def query_rng(device: DeviceConfig, team_number: int, query_number: int) -> np.random.Generator:
    """Deterministic RNG per (device, team, query). The platform must always use this,
    so any result can be recomputed later from the logged request alone."""
    return np.random.default_rng([device.seed, team_number, query_number])
