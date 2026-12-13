"""The discovery report's format (handout §5), checked when a team sends it.

Structural checks only (spec §8.4): qubit labels in range, known effect types and parameter names, finite numbers,
sizes. Nothing here depends on the chip's hidden parameters, so whether a report is accepted tells nothing about
the chip. The grader (grading.py) reads reports through the same models.
"""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from qhack.contracts import DeviceConfig, DiscoveryReport, Estimate

EFFECT_TYPES = (
    "crosstalk",
    "dephasing",
    "extra_decay",
    "frequency_shift",
    "leakage",
    "readout",
    "other",
)
# The standard estimates: q<k>.<field> for every qubit k, plus the public calibration parameters
STANDARD_FIELDS = ("freq_ghz", "t1_us", "t2_us")
MAX_ESTIMATES = 100
MAX_PAIRS = 20
MAX_EFFECTS = 30
MAX_PARAMETERS = 10  # per effect
MAX_EVIDENCE = 50  # query numbers per effect
MAX_TEXT = 2000  # characters of `condition` or `description`
MAX_NAME = 60  # characters of a parameter's name


class Effect(BaseModel):
    """One effect a team found: `qubits`, `type`, free-text `condition` and `description`, its `parameters` (each a
    value with an uncertainty, units in the name) and the query numbers of its `evidence`."""

    model_config = ConfigDict(extra="forbid")

    qubits: list[int] = Field(min_length=1)
    type: Literal[EFFECT_TYPES]
    condition: str = Field(default="", max_length=MAX_TEXT)
    description: str = Field(default="", max_length=MAX_TEXT)
    parameters: dict[str, Estimate] = Field(default_factory=dict, max_length=MAX_PARAMETERS)
    evidence: list[int] = Field(default_factory=list, max_length=MAX_EVIDENCE)


class Claims(BaseModel):
    """The `claims` of a report: the coupled pairs (where CZ entangles) and the effects."""

    model_config = ConfigDict(extra="forbid")

    coupled_pairs: list[tuple[int, int]] = Field(default_factory=list, max_length=MAX_PAIRS)
    effects: list[Effect] = Field(default_factory=list, max_length=MAX_EFFECTS)


class ReportFormatError(ValueError):
    """What is wrong with a report: a list of {"loc", "msg", "type"}, like FastAPI's 422 answers (loc starts at
    "body", so that clients print it the same way)."""

    def __init__(self, errors: list[dict]):
        super().__init__(
            "; ".join(".".join(map(str, e["loc"][1:])) + ": " + e["msg"] for e in errors)
        )
        self.errors = errors


def estimate_names(device: DeviceConfig) -> set[str]:
    """Every name an estimate may have on this device."""
    n = device.public.n_qubits
    return {f"q{k}.{f}" for k in range(n) for f in STANDARD_FIELDS} | set(
        device.public.calibration_parameters
    )


def check_report(report: DiscoveryReport, device: DeviceConfig) -> Claims:
    """The report's claims, parsed. Raises ReportFormatError with every problem found."""
    errors: list[dict] = []

    def problem(loc: tuple, msg: str, kind: str = "value_error") -> None:
        errors.append({"loc": ["body", *loc], "msg": msg, "type": kind})

    n = device.public.n_qubits
    names = estimate_names(device)
    if len(report.estimates) > MAX_ESTIMATES:
        problem(("estimates",), f"at most {MAX_ESTIMATES} estimates", "too_long")
    for name, est in report.estimates.items():
        if name not in names:
            problem(
                ("estimates", name),
                f"unknown name: use q<k>.freq_ghz, q<k>.t1_us or q<k>.t2_us (k from 0 to {n - 1}), or a "
                "calibration parameter from GET /device",
            )
        _check_finite(("estimates", name), est, problem)

    try:
        claims = Claims.model_validate(report.claims)
    except ValidationError as exc:
        for e in exc.errors():
            problem(("claims", *e["loc"]), e["msg"], e["type"])
        raise ReportFormatError(errors) from None

    def check_qubits(loc: tuple, qubits) -> None:
        for q in qubits:
            if not 0 <= q < n:
                problem(loc, f"qubit {q} does not exist (the chip has {n} qubits: 0 to {n - 1})")
        if len(set(qubits)) < len(qubits):
            problem(loc, "a qubit is listed twice")

    for k, pair in enumerate(claims.coupled_pairs):
        check_qubits(("claims", "coupled_pairs", k), pair)
    for k, effect in enumerate(claims.effects):
        loc = ("claims", "effects", k)
        check_qubits((*loc, "qubits"), effect.qubits)
        for name, est in effect.parameters.items():
            if not 0 < len(name) <= MAX_NAME or not name.strip():
                problem(
                    (*loc, "parameters", name), f"a parameter's name has 1 to {MAX_NAME} characters"
                )
            _check_finite((*loc, "parameters", name), est, problem)
        if any(q < 1 for q in effect.evidence):
            problem((*loc, "evidence"), "query numbers start at 1")
    if errors:
        raise ReportFormatError(errors)
    return claims


def _check_finite(loc: tuple, est: Estimate, problem) -> None:
    if not (math.isfinite(est.value) and math.isfinite(est.uncertainty)):
        problem(loc, "value and uncertainty must be finite numbers")
