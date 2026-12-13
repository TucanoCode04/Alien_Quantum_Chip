"""What a participant can ask the device to do.  SHARED CONTRACT: both must approve changes.

Lab-like on purpose:
- pulse amplitudes are in hardware units (a.u.), not rotation angles: teams calibrate them (Rabi)
- drive frequencies are absolute: published qubit frequencies are only approximate (spectroscopy)
- qubit frequency is tuned through flux (a.u.), not set directly
- readout returns raw IQ points, not bits: teams build their own classifier
- the chip layout is hidden and labels are scrambled: CZ is accepted on ANY pair
  (on pairs that aren't physically coupled it simply doesn't entangle)
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_SHOTS = 2_000
MAX_OPERATIONS = 500
MAX_CZ_NS = 1_000  # θ = π·T/T_nom: 1 µs already covers several full turns
# Total duration of one sequence (circuit_duration_ns, CZ at its real nominal length): enforced by the platform,
# which knows the nominal CZ. Bounds the simulation time (a T1 curve needs delays up to ~150 µs, so a single
# 200 µs idle, the old per-idle limit, stays legal). Decided 2026-12-08 (spec §8.4).
MAX_CIRCUIT_DURATION_NS = 200_000
# Shortest pulse: below ~1e-300 ns the physics fails AFTER the query is charged (then refunded: free computing
# time). 0.5 ns is far below anything useful (a full-strength pulse rotates < 1 rad) and is the engine's step.
# Every number in an operation must be finite (NaN and ±infinity refused). Decided 9 Dec after the security pass.
MIN_PULSE_NS = 0.5
_FINITE = ConfigDict(allow_inf_nan=False)


class SetFlux(BaseModel):
    """Set the flux bias of a qubit (a.u.). Changes the qubit frequency; persists until changed."""

    model_config = _FINITE
    op: Literal["set_flux"] = "set_flux"
    qubit: int = Field(ge=0)
    flux: float = Field(ge=-0.5, le=0.5)


class Pulse(BaseModel):
    """Gaussian microwave drive pulse on one qubit."""

    model_config = _FINITE
    op: Literal["pulse"] = "pulse"
    qubit: int = Field(ge=0)
    amplitude: float = Field(ge=-1.0, le=1.0)  # hardware units, NOT an angle
    frequency_ghz: float = Field(gt=0)  # absolute drive frequency
    phase_rad: float = 0.0  # 0 = X axis, pi/2 = Y axis
    duration_ns: float = Field(ge=MIN_PULSE_NS, le=1_000)
    drag: float = 0.0  # DRAG coefficient


class CZ(BaseModel):
    """Two-qubit gate. Accepted on any pair of distinct qubits (the layout is hidden)."""

    model_config = _FINITE
    op: Literal["cz"] = "cz"
    qubits: tuple[int, int]
    duration_ns: float | None = Field(default=None, gt=0, le=MAX_CZ_NS)  # None = nominal duration


class Idle(BaseModel):
    """Wait. All qubits evolve freely."""

    model_config = _FINITE
    op: Literal["idle"] = "idle"
    duration_ns: float = Field(gt=0, le=200_000)


Operation = Annotated[SetFlux | Pulse | CZ | Idle, Field(discriminator="op")]


class Experiment(BaseModel):
    """Start in |0...0> (flux 0 on every qubit), apply operations, then read out `measure`."""

    operations: list[Operation] = Field(default_factory=list, max_length=MAX_OPERATIONS)
    measure: list[int] = Field(min_length=1)
    shots: int = Field(ge=1, le=MAX_SHOTS)


class MeasurementResult(BaseModel):
    """Raw IQ readout. For measured qubit k (= measure[k]) and shot s: point (i[k][s], q[k][s]).

    All qubits are read out simultaneously in the same shot, so shot s is correlated across qubits.
    """

    qubits: list[int]
    i: list[list[float]]
    q: list[list[float]]


def circuit_duration_ns(operations: list, nominal_cz_ns: float) -> float:
    """Total duration of a sequence (operations run one after another; flux changes are instant)."""
    total = 0.0
    for op in operations:
        if op.op in ("pulse", "idle"):
            total += op.duration_ns
        elif op.op == "cz":
            total += op.duration_ns if op.duration_ns is not None else nominal_cz_ns
    return total
