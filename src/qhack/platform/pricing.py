"""Query cost of each request (adds to Q in the scoring). Constants are placeholders [TBD in playtesting].

experiment cost = shot_factor × (1 + T / T0) × (1 + EXTRA_QUBIT × (measured qubits − 1))
  shot_factor = max(shots / REFERENCE_SHOTS, MIN_SHOT_FACTOR)
  T           = T_active + IDLE_WEIGHT × T_idle   (pulses and CZs fully, idles at 1/50; flux changes take no time)
"""

from qhack.contracts import Experiment, TaskSubmission, circuit_duration_ns

REFERENCE_SHOTS = 500
MIN_SHOT_FACTOR = 0.2  # very small shot counts don't make queries almost free
T0_NS = 1_000.0
IDLE_WEIGHT = (
    0.02  # waiting is cheap, so coherence curves stay affordable (spec §7.2, decided 8 Dec)
)
EXTRA_QUBIT = 0.25
CALIBRATION_REPORT_COST = 3.0
TASK_SUBMISSION_COST = 5.0  # a score is very informative: it must not be a free experiment


def priced_duration_ns(operations: list, nominal_cz_ns: float) -> float:
    """T in the formula: pulse and CZ durations count fully, idle durations at IDLE_WEIGHT."""
    idle = sum(op.duration_ns for op in operations if op.op == "idle")
    active = circuit_duration_ns(operations, nominal_cz_ns) - idle
    return active + IDLE_WEIGHT * idle


def experiment_cost(exp: Experiment, nominal_cz_ns: float) -> float:
    shot_factor = max(exp.shots / REFERENCE_SHOTS, MIN_SHOT_FACTOR)
    duration = priced_duration_ns(exp.operations, nominal_cz_ns)
    qubit_factor = 1 + EXTRA_QUBIT * (len(exp.measure) - 1)
    return round(shot_factor * (1 + duration / T0_NS) * qubit_factor, 3)


def calibration_cost(parameter: str) -> float:
    return CALIBRATION_REPORT_COST


def task_cost(sub: TaskSubmission) -> float:
    return TASK_SUBMISSION_COST


def as_dict() -> dict:
    return {
        "formula": "shot_factor * (1 + T/T0) * (1 + extra_qubit * (measured_qubits - 1))",
        "shot_factor": "max(shots / reference_shots, min_shot_factor)",
        "T": "in ns: pulse and CZ durations + idle_weight * idle durations (flux changes take no time)",
        "reference_shots": REFERENCE_SHOTS,
        "min_shot_factor": MIN_SHOT_FACTOR,
        "t0_ns": T0_NS,
        "idle_weight": IDLE_WEIGHT,
        "extra_qubit": EXTRA_QUBIT,
        "calibration_report_cost": CALIBRATION_REPORT_COST,
        "task_submission_cost": TASK_SUBMISSION_COST,
    }
