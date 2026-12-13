"""Fast simulator vs the independent QuTiP reference (docs/physics_model.md §7).

Agreement target: trace distance <= 2e-3 on every case.
"""

import math

import numpy as np
import pytest

from tests.physics.qutip_reference import (
    envelope_area,
    flux_frequency_ghz,
    reference_density_matrix,
)

engine = pytest.importorskip("qhack.physics.engine")

TOLERANCE = 2e-3


def qubit(f_max, alpha=-0.21, asym=0.35, k=0.05, t1=None, t2=None):
    return {
        "f_max_ghz": f_max,
        "alpha_ghz": alpha,
        "asym": asym,
        "drive_ghz_per_au": k,
        "t1_us": t1,
        "t2_us": t2,
    }


def chip(*qubits, cz_pairs=(), zz=(), nominal=200.0):
    return {
        "n_levels": 3,
        "qubits": list(qubits),
        "cz_pairs": [list(p) for p in cz_pairs],
        "nominal_cz_ns": nominal,
        "zz": [list(z) for z in zz],
    }


def amp(k, duration, angle):
    return angle / (2 * math.pi * k * envelope_area(duration))


def pulse(q, amplitude, freq, duration=40.0, **extra):
    op = {"op": "pulse", "qubit": q, "amplitude": amplitude, "frequency_ghz": freq}
    op["duration_ns"] = duration
    op.update(extra)  # phase_rad / drag left out on purpose sometimes: API defaults apply
    return op


def idle(t):
    return {"op": "idle", "duration_ns": t}


def flux(q, phi):
    return {"op": "set_flux", "qubit": q, "flux": phi}


def cz(a, b, duration=None):
    return {"op": "cz", "qubits": [a, b], "duration_ns": duration}


QA, QB, QC = 5.12, 5.47, 4.86  # f_max of three qubits (GHz)
KA, KB, KC = 0.05, 0.08, 0.03

ONE_Q = chip(qubit(QA, k=KA))
ONE_Q_DECOH = chip(qubit(QA, k=KA, t1=45.0, t2=30.0))
TWO_Q = chip(
    qubit(QA, k=KA, t1=60.0, t2=40.0),
    qubit(QB, alpha=-0.19, k=KB, t1=35.0, t2=50.0),
    cz_pairs=[(0, 1)],
)
THREE_Q = chip(
    qubit(QA, k=KA, t1=60.0, t2=40.0),
    qubit(QB, alpha=-0.19, asym=0.5, k=KB, t1=35.0, t2=50.0),
    qubit(QC, alpha=-0.23, asym=0.2, k=KC, t1=80.0, t2=25.0),
    cz_pairs=[(0, 1), (2, 1)],
    zz=[(0, 1, 0.0002), (1, 2, -0.00015)],
)
F_A_TUNED = flux_frequency_ghz(QA, -0.21, 0.35, 0.15)

CASES = {
    "resonant_pi": (ONE_Q, [pulse(0, amp(KA, 40, math.pi), QA, 40, phase_rad=0.0, drag=0.0)]),
    "detuned_pulse": (ONE_Q, [pulse(0, amp(KA, 60, math.pi), QA + 0.006, 60)]),
    "phase_and_drag": (
        ONE_Q,
        [pulse(0, amp(KA, 30, math.pi / 2), QA, 30, phase_rad=1.1, drag=0.4)],
    ),
    "strong_pulse_leakage": (
        chip(qubit(QB, alpha=-0.2, k=KB)),
        [pulse(0, 0.95, QB - 0.02, 20, phase_rad=-0.6)],
    ),
    "sequence_detuned_drive_with_idles": (
        ONE_Q_DECOH,
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA - 0.003, 40, phase_rad=0.3),
            idle(137.0),
            pulse(0, amp(KA, 40, math.pi / 2), QA - 0.003, 40, phase_rad=0.3),
            idle(61.5),
            pulse(0, amp(KA, 25, math.pi / 4), QA - 0.003, 25, phase_rad=2.0, drag=-0.3),
        ],
    ),
    "flux_before_and_during": (
        ONE_Q_DECOH,
        [
            flux(0, 0.15),
            pulse(0, amp(KA, 40, math.pi / 2), F_A_TUNED, 40),
            idle(90.0),
            flux(0, -0.07),
            idle(45.0),
            flux(0, 0.0),
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40, phase_rad=math.pi / 2),
        ],
    ),
    "cz_coupled_nominal": (
        TWO_Q,
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
            pulse(1, amp(KB, 40, math.pi / 2), QB, 40, phase_rad=math.pi / 2),
            cz(1, 0),
            pulse(1, amp(KB, 40, math.pi / 2), QB, 40, phase_rad=-math.pi / 2),
        ],
    ),
    "cz_coupled_non_nominal": (
        TWO_Q,
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
            pulse(1, amp(KB, 40, math.pi / 2), QB, 40),
            cz(0, 1, 137.0),
        ],
    ),
    "cz_uncoupled_pair_with_flux": (
        THREE_Q,
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
            pulse(2, amp(KC, 40, math.pi / 2), QC, 40),
            flux(2, 0.1),
            cz(0, 2),
            flux(2, 0.0),
        ],
    ),
    "static_zz_no_decoherence": (
        chip(qubit(QA, k=KA), qubit(QB, k=KB), zz=[(0, 1, 0.0005)]),
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
            pulse(1, amp(KB, 40, math.pi / 2), QB, 40),
            idle(400.0),
        ],
    ),
    "decoherence_null_t1_or_t2": (
        chip(qubit(QA, k=KA, t1=None, t2=12.0), qubit(QB, k=KB, t1=20.0, t2=None)),
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
            pulse(1, amp(KB, 40, math.pi), QB, 40),
            idle(3_000.0),
        ],
    ),
    "ghz3_realistic": (
        THREE_Q,
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40, phase_rad=math.pi / 2, drag=0.2),
            pulse(1, amp(KB, 40, math.pi / 2), QB, 40, phase_rad=math.pi / 2, drag=0.2),
            cz(0, 1),
            pulse(1, amp(KB, 40, math.pi / 2), QB, 40, phase_rad=-math.pi / 2, drag=0.2),
            pulse(2, amp(KC, 50, math.pi / 2), QC, 50, phase_rad=math.pi / 2),
            cz(1, 2),
            pulse(2, amp(KC, 50, math.pi / 2), QC, 50, phase_rad=-math.pi / 2),
        ],
    ),
    "long_idle_with_decoherence": (
        chip(qubit(QA, k=KA, t1=45.0, t2=30.0), qubit(QB, k=KB, t1=70.0, t2=55.0)),
        [
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
            pulse(1, amp(KB, 40, math.pi), QB, 40),
            idle(25_000.0),
            pulse(0, amp(KA, 40, math.pi / 2), QA, 40),
        ],
    ),
}


def trace_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    diff = 0.5 * (diff + diff.conj().T)
    return 0.5 * float(np.abs(np.linalg.eigvalsh(diff)).sum())


@pytest.mark.parametrize("name", list(CASES))
def test_engine_matches_qutip_reference(name):
    params, operations = CASES[name]
    expected = reference_density_matrix(params, operations)
    got = np.asarray(engine.simulate_density_matrix(params, operations), dtype=complex)
    assert got.shape == expected.shape, f"{name}: shape {got.shape} != {expected.shape}"
    distance = trace_distance(got, expected)
    assert distance <= TOLERANCE, f"{name}: trace distance {distance:.3e} > {TOLERANCE:.0e}"
