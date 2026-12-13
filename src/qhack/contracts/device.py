"""Device configuration.  SHARED CONTRACT: both must approve changes.

There is ONE device, the same for every team. Loaded from a YAML file (DEVICE_CONFIG).
"""

from typing import Any

from pydantic import BaseModel


class TaskSpec(BaseModel):
    """A target task, shown to teams."""

    id: str  # e.g. "ghz5"
    description: str
    points: float  # P_t in the scoring formula


class PublicDeviceInfo(BaseModel):
    """Everything teams are allowed to know (served by GET /device). Approximate on purpose.

    Deliberately NOT published: the physical layout / which qubits are coupled.
    """

    name: str
    story: str
    n_qubits: int
    approx_frequencies_ghz: list[float]  # at flux 0, by (scrambled) label, only approximately right
    nominal_cz_duration_ns: float
    calibration_parameters: list[str]  # what can be bought with POST /calibration
    tasks: list[TaskSpec]
    notes: str = ""


class DeviceConfig(BaseModel):
    """`hidden` is the ground truth. Only physics code reads it. The platform must NEVER return it."""

    seed: int
    public: PublicDeviceInfo
    hidden: dict[str, Any]
