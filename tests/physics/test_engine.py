"""Analytic sanity checks of the fast engine (the QuTiP comparison lives in test_vs_qutip.py)."""

import math

import numpy as np
import pytest

from qhack.physics.engine import _envelope, simulate_density_matrix


def qubit(**kw):
    base = {"f_max_ghz": 5.0, "alpha_ghz": -0.25, "asym": 0.4, "drive_ghz_per_au": 0.05}
    return base | kw


def params(*qubits, **kw):
    return {"qubits": list(qubits)} | kw


def pi_amplitude(duration=40.0, k=0.05, angle=math.pi):
    tau = np.linspace(0, duration, 20001)
    g, _ = _envelope(tau, duration)
    return angle / (2 * math.pi * k * np.trapezoid(g, tau))


def pulse(q=0, amp=None, f=5.0, phase=0.0, duration=40.0, drag=0.0):
    amp = pi_amplitude(duration) if amp is None else amp
    return {
        "op": "pulse",
        "qubit": q,
        "amplitude": amp,
        "frequency_ghz": f,
        "phase_rad": phase,
        "duration_ns": duration,
        "drag": drag,
    }


def pops(rho):
    return np.real(np.diag(rho))


def check_physical(rho):
    assert abs(np.trace(rho) - 1) < 1e-10
    assert np.allclose(rho, rho.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() > -1e-10


def test_pi_pulse_excites():
    rho = simulate_density_matrix(params(qubit()), [pulse()])
    check_physical(rho)
    assert pops(rho)[1] > 0.98  # the rest is leakage to |2>


def test_two_pi_pulses_return():
    rho = simulate_density_matrix(params(qubit(alpha_ghz=-2.0)), [pulse(), pulse()])
    assert pops(rho)[0] > 0.999


def test_half_pi_axes():
    amp = pi_amplitude(angle=math.pi / 2)
    for phase, expect in ((0.0, (0, -1)), (math.pi / 2, (1, 0))):
        rho = simulate_density_matrix(params(qubit(alpha_ghz=-2.0)), [pulse(amp=amp, phase=phase)])
        x, y = 2 * rho[0, 1].real, -2 * rho[0, 1].imag  # <σx>, <σy> with ρ01 = (x - i y)/2
        assert np.allclose((x, y), expect, atol=5e-3)  # small AC Stark shift from |2>


def test_t1_decay():
    q = qubit(alpha_ghz=-2.0, t1_us=30.0)
    for t in (5_000, 20_000):
        rho = simulate_density_matrix(params(q), [pulse(), {"op": "idle", "duration_ns": t}])
        assert pops(rho)[1] == pytest.approx(math.exp(-(t + 20) / 30_000), abs=3e-3)


def test_ramsey_t2_and_flux_detuning():
    q = qubit(alpha_ghz=-2.0, t1_us=50.0, t2_us=20.0)
    amp = pi_amplitude(angle=math.pi / 2)
    t = 10_000.0
    ops = [pulse(amp=amp), {"op": "set_flux", "qubit": 0, "flux": 0.02}]
    ops += [{"op": "idle", "duration_ns": t}]
    rho = simulate_density_matrix(params(q), ops)
    from qhack.physics.params import QubitParams

    df = QubitParams(**q).frequency_ghz(0.02) - 5.0
    coh = rho[1, 0]  # rotates as exp(-i 2π df t)
    assert abs(coh) == pytest.approx(0.5 * math.exp(-t / 20_000), abs=3e-3)
    expected_phase = np.angle(np.exp(-1j * 2 * math.pi * df * t) * -1j)
    assert np.angle(coh * np.exp(-1j * expected_phase)) == pytest.approx(0, abs=0.02)


def test_cz_only_on_coupled_pairs():
    amp = pi_amplitude(angle=math.pi / 2)
    q = qubit(alpha_ghz=-2.0)
    prep = [pulse(0, amp=amp), pulse(1, amp=amp)]
    cz = {"op": "cz", "qubits": [0, 1], "duration_ns": None}
    coupled = simulate_density_matrix(params(q, q, cz_pairs=[[0, 1]]), [*prep, cz])
    free = simulate_density_matrix(params(q, q), [*prep, cz])
    i11, i10 = 3 * 1 + 1, 3 * 1 + 0
    ratio = coupled[i11, i10] / free[i11, i10]
    assert ratio == pytest.approx(-1, abs=1e-6)
