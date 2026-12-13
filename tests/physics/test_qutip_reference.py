"""Self-checks of the QuTiP reference against analytic physics (docs/physics_model.md).

These make sure the reference itself is right before it is used to judge the fast simulator.
"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from tests.physics.qutip_reference import (
    envelope,
    envelope_area,
    flux_frequency_ghz,
    reference_density_matrix,
)

F0 = 5.10  # GHz
F1 = 5.43


def qubit(f_max=F0, alpha=-0.21, asym=0.35, k=0.05, t1=None, t2=None):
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


def pi_amplitude(k, duration, angle=math.pi):
    """Amplitude with 2 pi K a  int(g) = angle (spec §3)."""
    return angle / (2 * math.pi * k * envelope_area(duration))


def pulse(q, amplitude, freq, duration=40.0, phase=0.0, drag=0.0):
    return {
        "op": "pulse",
        "qubit": q,
        "amplitude": amplitude,
        "frequency_ghz": freq,
        "phase_rad": phase,
        "duration_ns": duration,
        "drag": drag,
    }


def idle(t):
    return {"op": "idle", "duration_ns": t}


def rho01(rho):
    """0-1 coherence <0|rho|1> of a single 3-level qubit."""
    return rho[0, 1]


def bloch(rho):
    c = rho01(rho)
    return np.array([2 * c.real, -2 * c.imag, (rho[0, 0] - rho[1, 1]).real])


def reduced(rho, keep, n):
    """Partial trace keeping qubit `keep` (3 levels each)."""
    t = rho.reshape([3] * (2 * n))
    others = [q for q in range(n) if q != keep]
    # trace pairs (q, q + n) for every other qubit, highest first
    for q in sorted(others, reverse=True):
        t = np.trace(t, axis1=q, axis2=q + t.ndim // 2)
    return t


def idx(*levels):
    n = len(levels)
    return sum(lv * 3 ** (n - 1 - q) for q, lv in enumerate(levels))


# ---------------------------------------------------------------- basic properties


def test_density_matrix_is_physical():
    p = chip(qubit(t1=30.0, t2=20.0), qubit(f_max=F1, t1=50.0, t2=60.0), cz_pairs=[(0, 1)])
    ops = [
        pulse(0, 0.4, F0, 30, phase=0.3, drag=0.5),
        pulse(1, 0.7, F1 + 0.01, 25),
        {"op": "set_flux", "qubit": 0, "flux": 0.12},
        {"op": "cz", "qubits": [1, 0], "duration_ns": None},
        idle(333.0),
    ]
    rho = reference_density_matrix(p, ops)
    assert rho.shape == (9, 9)
    assert abs(np.trace(rho) - 1) < 1e-8
    assert np.allclose(rho, rho.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(rho).min() > -1e-8


def test_initial_state_is_ground():
    rho = reference_density_matrix(chip(qubit(), qubit()), [])
    expected = np.zeros((9, 9))
    expected[0, 0] = 1
    assert np.allclose(rho, expected)


def test_flux_formula():
    assert flux_frequency_ghz(5.1, -0.2, 0.35, 0.0) == pytest.approx(5.1)
    # hand value: phi = 0.5 -> (f_max - alpha) sqrt(d) + alpha
    assert flux_frequency_ghz(5.1, -0.2, 0.35, 0.5) == pytest.approx(5.3 * math.sqrt(0.35) - 0.2)
    assert flux_frequency_ghz(5.1, -0.2, 0.35, -0.2) < 5.1


def test_envelope_area_matches_numeric():
    taus = np.linspace(0, 40, 40001)
    g = np.array([envelope(t, 40.0)[0] for t in taus])
    assert np.trapezoid(g, taus) == pytest.approx(envelope_area(40.0), rel=1e-8)
    assert envelope(0.0, 40.0)[0] == pytest.approx(0.0, abs=1e-15)
    assert envelope(20.0, 40.0)[0] == pytest.approx(1.0)
    # analytic derivative vs finite difference
    h = 1e-5
    for tau in (5.0, 13.0, 31.0):
        fd = (envelope(tau + h, 40.0)[0] - envelope(tau - h, 40.0)[0]) / (2 * h)
        assert envelope(tau, 40.0)[1] == pytest.approx(fd, rel=1e-6)


# ---------------------------------------------------------------- single-qubit drive


@pytest.mark.parametrize("angle, level", [(math.pi, 1), (2 * math.pi, 0)])
def test_pi_and_2pi_pulse(angle, level):
    k = 0.05
    p = chip(qubit(alpha=-1.5, k=k))
    a = pi_amplitude(k, 60.0, angle)
    rho = reference_density_matrix(p, [pulse(0, a, F0, 60.0)])
    pops = np.diag(rho).real
    assert pops[level] > 0.9995
    assert pops[2] < 1e-4


def test_phase_axes():
    """phase 0 rotates about +X, phase pi/2 about +Y (spec §3, H_d with e^{-i(delta t - phase)})."""
    k = 0.05
    p = chip(qubit(alpha=-1.5, k=k))
    a = pi_amplitude(k, 60.0, math.pi / 2)
    bx = bloch(reference_density_matrix(p, [pulse(0, a, F0, 60.0, phase=0.0)]))
    by = bloch(reference_density_matrix(p, [pulse(0, a, F0, 60.0, phase=math.pi / 2)]))
    # R_x(+pi/2)|0> points along -y
    assert np.allclose(bx, [0, -1, 0], atol=3e-3)
    # R_y(+pi/2)|0> points along +x
    assert np.allclose(by, [1, 0, 0], atol=3e-3)


def test_drive_against_independent_schrodinger_solver():
    """A detuned DRAG pulse with leakage, vs a plain scipy integration of the spec's Hamiltonian."""
    f_max, alpha, k = 5.2, -0.2, 0.08
    amp, freq, phase, drag, dur = 0.8, 5.207, 0.7, 0.6, 24.0
    rho = reference_density_matrix(
        chip(qubit(f_max=f_max, alpha=alpha, k=k)), [pulse(0, amp, freq, dur, phase, drag)]
    )
    b = np.diag(np.sqrt([1.0, 2.0]), 1)
    n = b.T @ b
    h0 = 2 * np.pi * alpha / 2 * n @ (n - np.eye(3))
    delta = 2 * np.pi * (freq - f_max)

    def rhs(t, psi):
        g, dg = envelope(t, dur)
        e = 2 * np.pi * k * amp * (g + 1j * drag * dg) * np.exp(-1j * (delta * t - phase))
        h = h0 + 0.5 * (e * b.T + np.conj(e) * b)
        return -1j * h @ psi

    sol = solve_ivp(rhs, [0, dur], np.array([1, 0, 0], complex), rtol=1e-11, atol=1e-12)
    psi = sol.y[:, -1]
    assert np.abs(rho - np.outer(psi, psi.conj())).max() < 1e-6
    assert np.abs(psi[2]) ** 2 > 1e-7  # leakage really is present in this case


def test_absolute_time_drive_phase():
    """Qubit flux-tuned to f(phi), drive at f(phi): the drive phase follows the absolute clock, so the
    drive stays locked to the qubit. Exact consequence: the state equals the untuned (flux 0, drive at
    f_max) state rotated by exp(-i Delta n t_total), for any idle in between; two pi/2 pulses make a pi."""
    k, alpha, asym, flux = 0.05, -1.5, 0.35, 0.18
    f_phi = flux_frequency_ghz(F0, alpha, asym, flux)
    p = chip(qubit(alpha=alpha, asym=asym, k=k, t1=40.0, t2=30.0))
    a = pi_amplitude(k, 40.0, math.pi / 2)
    delta = 2 * np.pi * (f_phi - F0)
    for gap in (0.0, 73.3, 311.0):
        tuned = reference_density_matrix(
            p,
            [
                {"op": "set_flux", "qubit": 0, "flux": flux},
                pulse(0, a, f_phi, 40.0, phase=0.4),
                idle(gap) if gap else idle(1e-9),
                pulse(0, a, f_phi, 40.0, phase=0.4),
            ],
        )
        untuned = reference_density_matrix(
            p,
            [
                pulse(0, a, F0, 40.0, phase=0.4),
                idle(gap) if gap else idle(1e-9),
                pulse(0, a, F0, 40.0, phase=0.4),
            ],
        )
        t_total = 80.0 + (gap if gap else 1e-9)
        u = np.diag(np.exp(-1j * delta * np.arange(3) * t_total))
        assert np.abs(tuned - u @ untuned @ u.conj().T).max() < 1e-5
        # pi/2 + pi/2 = pi up to T1 decay
        assert tuned[1, 1].real > 0.99


def test_detuned_drive_fringes():
    """Flux-tuned qubit driven at f_max (detuned): short pi/2 pulses separated by an idle give
    Ramsey fringes at the detuning; the second pulse's phase is set by the absolute time."""
    k, alpha, flux = 0.1, -1.5, 0.05
    f_phi = flux_frequency_ghz(F0, alpha, 0.35, flux)
    detune = 2 * np.pi * (f_phi - F0)
    p = chip(qubit(alpha=alpha, k=k))
    dur = 4.0  # short and strong: |detuning| * dur << 1 is NOT required, compare to the exact model below
    a = pi_amplitude(k, dur, math.pi / 2)
    for gap in (10.0, 37.0, 50.0):
        rho = reference_density_matrix(
            p,
            [
                {"op": "set_flux", "qubit": 0, "flux": flux},
                pulse(0, a, F0, dur),
                idle(gap),
                pulse(0, a, F0, dur),
            ],
        )
        # ideal instant-pulse prediction (qubit frame): P1 = cos^2(detune * (gap + dur) / 2)
        p1_ideal = math.cos(detune * (gap + dur) / 2) ** 2
        assert rho[1, 1].real == pytest.approx(p1_ideal, abs=0.03)


# ---------------------------------------------------------------- decoherence


def test_t1_decay():
    k, t1 = 0.05, 25.0
    p = chip(qubit(alpha=-1.5, k=k, t1=t1, t2=15.0))
    pi = pulse(0, pi_amplitude(k, 40.0), F0, 40.0)
    p1_start = reference_density_matrix(p, [pi])[1, 1].real
    for t in (5_000.0, 30_000.0):
        p1 = reference_density_matrix(p, [pi, idle(t)])[1, 1].real
        assert p1 / p1_start == pytest.approx(math.exp(-t / (t1 * 1000)), rel=2e-5)


@pytest.mark.parametrize("t1, t2", [(25.0, 18.0), (None, 18.0), (25.0, None), (30.0, 60.0)])
def test_ramsey_t2_decay(t1, t2):
    k = 0.05
    p = chip(qubit(alpha=-1.5, k=k, t1=t1, t2=t2))
    half = pulse(0, pi_amplitude(k, 40.0, math.pi / 2), F0, 40.0)
    c0 = abs(rho01(reference_density_matrix(p, [half])))
    if t2 is not None:
        rate = 1 / (t2 * 1000)
    else:  # null T2 read as "no pure dephasing": only the T1 contribution
        rate = 1 / (2 * t1 * 1000)
    for t in (3_000.0, 15_000.0):
        c = abs(rho01(reference_density_matrix(p, [half, idle(t)])))
        assert c / c0 == pytest.approx(math.exp(-rate * t), rel=2e-5)


def test_t2_larger_than_2t1_rejected():
    with pytest.raises(ValueError):
        reference_density_matrix(chip(qubit(t1=10.0, t2=25.0)), [idle(10.0)])


def test_ramsey_flux_phase():
    """After a pi/2 pulse, a flux offset makes <0|rho|1> rotate at 2 pi (f(phi) - f_max)."""
    k, alpha, asym, flux = 0.05, -1.5, 0.35, 0.21
    p = chip(qubit(alpha=alpha, asym=asym, k=k, t1=40.0, t2=30.0))
    half = pulse(0, pi_amplitude(k, 40.0, math.pi / 2), F0, 40.0)
    c0 = rho01(reference_density_matrix(p, [half]))
    delta = 2 * np.pi * (flux_frequency_ghz(F0, alpha, asym, flux) - F0)
    for t in (17.0, 250.0, 1234.5):
        c = rho01(
            reference_density_matrix(
                p, [half, {"op": "set_flux", "qubit": 0, "flux": flux}, idle(t)]
            )
        )
        # rho_01(t) = rho_01(0) exp(+i Delta t) exp(-t/T2)
        expected = c0 * np.exp(1j * delta * t) * math.exp(-t / 30_000.0)
        assert abs(c - expected) < 1e-5


# ---------------------------------------------------------------- two qubits


def _plus_plus_ops(k):
    """Both qubits to an equal superposition (phase 0: (|0> - i|1>)/sqrt 2 each)."""
    a = pi_amplitude(k, 60.0, math.pi / 2)
    return [pulse(0, a, F0, 60.0), pulse(1, a, F1, 60.0)]


def _conditional_phase(rho):
    """arg <01|rho|11> - arg <00|rho|10>: the phase picked up by |11> relative to the rest."""
    r1 = rho[idx(0, 1), idx(1, 1)]
    r0 = rho[idx(0, 0), idx(1, 0)]
    return np.angle(r1 / r0)


@pytest.mark.parametrize("duration", [None, 120.0, 260.0])
def test_cz_coupled_pair(duration):
    k = 0.05
    p = chip(qubit(alpha=-1.5, k=k), qubit(f_max=F1, alpha=-1.5, k=k), cz_pairs=[(0, 1)])
    prep = _plus_plus_ops(k)
    before = reference_density_matrix(p, prep)
    rho = reference_density_matrix(
        p, prep + [{"op": "cz", "qubits": [1, 0], "duration_ns": duration}]
    )
    t = 200.0 if duration is None else duration
    theta = math.pi * t / 200.0
    # e^{i theta} on |11> makes <01|rho|11> pick up e^{-i theta}
    got = _conditional_phase(before) - _conditional_phase(rho)
    assert np.angle(np.exp(1j * (got - theta))) == pytest.approx(0.0, abs=1e-6)
    # exactly the diagonal phase unitary (free evolution at flux 0 commutes with it and does nothing
    # on the populated 0/1 subspace up to solver tolerance)
    u = np.ones(9, complex)
    u[idx(1, 1)] = np.exp(1j * theta)
    assert np.abs(rho - np.diag(u) @ before @ np.diag(u).conj()).max() < 1e-5


def test_cz_uncoupled_pair_is_free_evolution():
    k = 0.05
    p = chip(
        qubit(k=k, t1=40.0, t2=30.0),
        qubit(f_max=F1, k=k, t1=50.0, t2=35.0),
        qubit(f_max=4.9, k=k, t1=60.0, t2=20.0),
        cz_pairs=[(0, 1), (1, 2)],
        zz=[(0, 2, 0.0003)],
    )
    a = pi_amplitude(k, 40.0, math.pi / 2)
    prep = [
        pulse(0, a, F0, 40.0),
        pulse(2, a, 4.9, 40.0),
        {"op": "set_flux", "qubit": 2, "flux": 0.1},
    ]
    with_cz = reference_density_matrix(
        p, prep + [{"op": "cz", "qubits": [0, 2], "duration_ns": 180.0}]
    )
    with_idle = reference_density_matrix(p, prep + [idle(180.0)])
    assert np.abs(with_cz - with_idle).max() < 1e-6


def test_static_zz_conditional_phase():
    k, zz = 0.05, 0.0004
    p = chip(qubit(alpha=-1.5, k=k), qubit(f_max=F1, alpha=-1.5, k=k), zz=[(0, 1, zz)])
    prep = _plus_plus_ops(k)
    before = _conditional_phase(reference_density_matrix(p, prep))
    for t in (100.0, 700.0):
        got = _conditional_phase(reference_density_matrix(p, prep + [idle(t)])) - before
        expected = 2 * np.pi * zz * t
        assert np.angle(np.exp(1j * (got - expected))) == pytest.approx(0.0, abs=1e-6)
