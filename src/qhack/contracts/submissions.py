"""Calibration reports and submissions.  SHARED CONTRACT: both must approve changes."""

from typing import Any

from pydantic import BaseModel, Field

from .experiment import Operation


class CalibrationRequest(BaseModel):
    parameter: str  # must be one of PublicDeviceInfo.calibration_parameters


class CalibrationReport(BaseModel):
    """A paid, noisy reading of one standard parameter."""

    parameter: str
    value: float
    uncertainty: float


class TaskSubmission(BaseModel):
    """An attempt at a target task: the operations that should prepare the target state.

    Scored on the true model. Unlimited attempts; each one costs query units.
    """

    task_id: str
    operations: list[Operation] = Field(max_length=500)


class TaskScore(BaseModel):
    """fidelity = F on the true model; score = F' = max(0, (F - F_base) / (1 - F_base)).

    F_base = fidelity of the obvious textbook circuit that ignores the hidden laws.
    Only `score` is shown to teams.
    """

    fidelity: float
    score: float


class Estimate(BaseModel):
    value: float
    uncertainty: float = Field(gt=0)


class DiscoveryReport(BaseModel):
    """The structured law claim, graded automatically and revealed only at the end.

    estimates: numeric parameters with error bars, e.g. {"q2.t1_us": {...}}
    claims:    structured statements about the hidden laws (format published in the handout)
    """

    estimates: dict[str, Estimate] = Field(default_factory=dict)
    claims: dict[str, Any] = Field(default_factory=dict)
