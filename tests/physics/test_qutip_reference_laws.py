"""Self-checks of the full-chip QuTiP reference (docs/physics_model.md §8) against analytic results only."""

import cmath
import math
import time

import numpy as np
import pytest
from scipy.optimize import brentq

from tests.physics.qutip_reference import (
    envelope_area,
    flux_frequency_ghz,
    reference_density_matrix,
)
from tests.physics.qutip_reference_laws import (
    _Chip,
    _simulate,
    reference_density_matrix_laws,
    reference_iq_samples,
    tls_rate,
)

ALPHA = -0.2


def qubit(f_max, alpha=ALPHA, asym=0.35, k=0.05, t1=None, t2=None, **extra):
    return {
        "f_max_ghz": f_max,
        "alpha_ghz": alpha,
        "asym": asym,
        "drive_ghz_per_au": k,
        "t1_us": t1,
        "t2_us": t2,
        **extra,
    }


def chip(*qubits, cz_pairs=(), nominal=200.0, **extra):
    return {
        "n_levels": 3,
        "qubits": list(qubits),
        "cz_pairs": [list(p) for p in cz_pairs],
        "nominal_cz_ns": nominal,
        **extra,
    }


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


def pi_amplitude(k, duration, angle=math.pi):
    return angle / (2 * math.pi * k * envelope_area(duration))


def ket(levels, n_levels=3):
    v = np.zeros(n_levels ** len(levels), dtype=complex)
    v[int(np.ravel_multi_index(levels, [n_levels] * len(levels)))] = 1.0
    return v


def idx(*levels):
    return int(np.ravel_multi_index(levels, [3] * len(levels)))


def flux_for(f_target, f_max, alpha=ALPHA, asym=0.35):
    if abs(f_target - f_max) < 1e-12:
        return 0.0
    return brentq(lambda p: flux_frequency_ghz(f_max, alpha, asym, p) - f_target, 0.0, 0.5)


def assert_physical(rho):
    assert abs(np.trace(rho) - 1.0) < 1e-8
    assert np.allclose(rho, rho.conj().T, atol=1e-10)
    assert np.linalg.eigvalsh(rho).min() > -1e-8


# ------------------------------------------------------------------ base chip unchanged


def test_no_laws_matches_base_reference():
    params = chip(qubit(5.1, t1=30, t2=20), qubit(5.4, t1=40, t2=50), cz_pairs=[(0, 1)])
    ops = [
        pulse(0, pi_amplitude(0.05, 40, math.pi / 2), 5.1),
        pulse(1, pi_amplitude(0.05, 40), 5.4, drag=0.3),
        {"op": "set_flux", "qubit": 1, "flux": 0.12},
        {"op": "cz", "qubits": [0, 1], "duration_ns": 150},
        idle(300),
    ]
    rho = reference_density_matrix_laws(params, ops)
    assert np.allclose(rho, reference_density_matrix(params, ops), atol=1e-7)


# ------------------------------------------------------------------ exchange J (§8.1)

J_GHZ = 0.002


def test_resonant_swap_sin_squared():
    """|10> with qubit 0 tuned into resonance with qubit 1: P(01) = sin^2(J t), full swap at pi/(2J)."""
    f_a, f_b = 5.3, 5.1
    params = chip(qubit(f_a), qubit(f_b), cz_pairs=[(0, 1)], exchange=[[0, 1, J_GHZ]])
    flux0 = [flux_for(f_b, f_a), 0.0]
    j = 2 * math.pi * J_GHZ
    t_swap = math.pi / (2 * j)
    for t in (t_swap / 3, t_swap / 2, t_swap):
        rho = _simulate(params, [idle(t)], rho0=ket((1, 0)), flux0=flux0)
        assert rho[idx(0, 1), idx(0, 1)].real == pytest.approx(math.sin(j * t) ** 2, abs=1e-6)
        assert rho[idx(1, 0), idx(1, 0)].real == pytest.approx(math.cos(j * t) ** 2, abs=1e-6)


def _dressed_ket(params, levels, flux0):
    s = _Chip(params).dressing(flux0, 0.0).full()
    return s @ levels


def _exact_zz(f_a, f_b, j_ghz, alpha_a=ALPHA, alpha_b=ALPHA):
    """zeta = E11 - E10 - E01 + E00 from an exact diagonalisation of the lab RWA Hamiltonian (GHz)."""
    h = np.zeros((9, 9))
    for xa in range(3):
        for xb in range(3):
            h[idx(xa, xb), idx(xa, xb)] = (
                f_a * xa + alpha_a / 2 * xa * (xa - 1) + f_b * xb + alpha_b / 2 * xb * (xb - 1)
            )
            if xb >= 1 and xa <= 1:
                k = idx(xa + 1, xb - 1)
                h[k, idx(xa, xb)] = h[idx(xa, xb), k] = j_ghz * math.sqrt((xa + 1) * xb)
    vals, vecs = np.linalg.eigh(h)
    e = {}
    for levels in ((0, 0), (1, 0), (0, 1), (1, 1)):
        e[levels] = vals[np.argmax(np.abs(vecs[idx(*levels)]))]
    return e[(1, 1)] - e[(1, 0)] - e[(0, 1)] + e[(0, 0)]


def test_dressed_states_are_stationary():
    """A dressed eigenstate stays put in the returned (dressed) rho, even though J has time phases."""
    params = chip(qubit(5.3), qubit(5.0), cz_pairs=[(0, 1)], exchange=[[0, 1, 0.005]])
    for levels in ((1, 0), (0, 1), (1, 1)):
        psi = _dressed_ket(params, ket(levels), [0.0, 0.0])
        rho = _simulate(params, [idle(337.0)], rho0=psi)
        assert rho[idx(*levels), idx(*levels)].real == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("cz_ns", [None, 120.0])
def test_dispersive_zz_ramsey_and_cz_phase(cz_ns):
    """Conditional phase of a Ramsey on q0 vs q1 = zeta T (- theta of a CZ applied as S P S^dag)."""
    f_a, f_b, jg = 5.3, 5.0, 0.005
    params = chip(qubit(f_a), qubit(f_b), cz_pairs=[(0, 1)], exchange=[[0, 1, jg]])
    plus = np.array([1, 1, 0]) / math.sqrt(2)
    t_total = 1000.0
    if cz_ns is None:
        ops, theta = [idle(t_total)], 0.0
    else:
        ops = [idle(t_total - cz_ns), {"op": "cz", "qubits": [0, 1], "duration_ns": cz_ns}]
        theta = math.pi * cz_ns / 200.0
    phases = []
    for c in (0, 1):
        psi = _dressed_ket(params, np.kron(plus, np.eye(3)[c]), [0.0, 0.0])
        rho = _simulate(params, ops, rho0=psi)
        phases.append(cmath.phase(rho[idx(0, c), idx(1, c)]))
    conditional = (phases[1] - phases[0] + math.pi) % (2 * math.pi) - math.pi
    zeta_exact = 2 * math.pi * _exact_zz(f_a, f_b, jg)
    expected = (zeta_exact * t_total - theta + math.pi) % (2 * math.pi) - math.pi
    assert conditional == pytest.approx(expected, abs=1e-5)
    # second-order formula 2J^2(a_a+a_b)/((D+a_a)(D-a_b)), accurate to O(J^2/(D+a)^2)
    d = f_a - f_b
    zeta_2nd = 2 * jg**2 * (2 * ALPHA) / ((d + ALPHA) * (d - ALPHA))
    assert _exact_zz(f_a, f_b, jg) == pytest.approx(zeta_2nd, rel=0.02)


# ------------------------------------------------------------------ blockade (§8.2)


@pytest.mark.parametrize("q1_excited", [False, True])
def test_blockade_shifts_line_by_chi(q1_excited):
    chi = 0.05
    params = chip(qubit(5.1), qubit(5.4), blockade=[[0, 1, chi]])
    dur = 400.0
    amp = pi_amplitude(0.05, dur)
    rho0 = ket((0, 1 if q1_excited else 0))
    shifted = _simulate(params, [pulse(0, amp, 5.1 + chi, dur)], rho0=rho0)
    bare = _simulate(params, [pulse(0, amp, 5.1, dur)], rho0=rho0)
    p_shifted = sum(shifted[idx(1, c), idx(1, c)].real for c in range(3))
    p_bare = sum(bare[idx(1, c), idx(1, c)].real for c in range(3))
    if q1_excited:
        assert p_shifted > 0.999 and p_bare < 1e-3
    else:
        assert p_bare > 0.999 and p_shifted < 1e-3


# ------------------------------------------------------------------ memory (§8.3)


def _memory_params(t1_us=None, chi=0.01):
    return chip(
        qubit(5.1),
        qubit(5.4),
        memory={"host": 0, "chi_ghz": chi, "absorb_per_au_ns": 0.01, "t1_us": t1_us},
    )


def _p_memory(rho_full):
    return float(np.real(sum(rho_full[k, k] for k in range(1, rho_full.shape[0], 2))))


def test_memory_pump_weight_and_other_qubits_do_not_pump():
    params = _memory_params()
    amp, dur = 0.2, 40.0
    eps = 1 - math.exp(-0.01 * amp * dur)
    ops = []
    for k in range(1, 4):
        ops = ops + [pulse(0, (-1) ** k * amp, 5.1 + 0.05 * k, dur), pulse(1, 0.5, 5.4, 40.0)]
        rho = _simulate(params, ops, full=True)
        assert _p_memory(rho) == pytest.approx(1 - (1 - eps) ** k, abs=1e-12)
    assert_physical(reference_density_matrix_laws(params, ops))


def test_memory_decay():
    params = _memory_params(t1_us=2.0)
    amp, dur, wait = 1.0, 200.0, 1500.0
    eps = 1 - math.exp(-0.01 * amp * dur)
    rho = _simulate(params, [pulse(0, amp, 5.1, dur), idle(wait)], full=True)
    assert _p_memory(rho) == pytest.approx(eps * math.exp(-wait / 2000.0), abs=1e-8)


def test_memory_shifts_host_by_chi():
    """Host coherence with g = 1 rotates at 2 pi chi in the frame: rho_01 ~ exp(+i 2 pi chi t)."""
    chi, t = 0.01, 37.0
    params = _memory_params(chi=chi)
    plus = np.array([1, 1, 0]) / math.sqrt(2)
    psi = np.kron(np.kron(plus, np.eye(3)[0]), np.array([0, 1]))
    rho = _simulate(params, [idle(t)], rho0=psi, full=True)
    i0 = 2 * idx(0, 0) + 1
    i1 = 2 * idx(1, 0) + 1
    assert rho[i0, i1] == pytest.approx(0.5 * cmath.exp(1j * 2 * math.pi * chi * t), abs=1e-8)


# ------------------------------------------------------------------ TLS (§8.4)


def test_tls_enhanced_t1():
    t1_us = 50.0
    f_max = 5.1
    tls = {"f_ghz": 4.9, "fwhm_mhz": 10.0, "t1_us_at_peak": 2.0}
    params = chip(qubit(f_max, t1=t1_us, tls=tls))
    wait = 1000.0
    for f in (4.9, 4.905, 4.95, f_max):  # on peak, half width, far, f12 = f_max + alpha on peak
        flux = flux_for(f, f_max)
        gamma = tls_rate(f, tls)
        assert gamma == pytest.approx(
            (1 / 2000) / (1 + (2 * (f - 4.9) * 1000 / 10) ** 2), rel=1e-12
        )
        rho = _simulate(params, [idle(wait)], rho0=ket((1,)), flux0=[flux])
        assert rho[1, 1].real == pytest.approx(
            math.exp(-wait * (1 / (t1_us * 1000) + gamma)), rel=1e-6
        )
        rho = _simulate(params, [idle(wait)], rho0=ket((2,)), flux0=[flux])
        g12 = tls_rate(f + ALPHA, tls)
        assert rho[2, 2].real == pytest.approx(
            math.exp(-wait * (2 / (t1_us * 1000) + 2 * g12)), rel=1e-6
        )
    assert tls_rate(4.9, tls) == pytest.approx(1 / 2000)
    assert tls_rate(4.905, tls) == pytest.approx(0.5 / 2000)


# ------------------------------------------------------------------ readout decay (§8.5)

CENTERS = [1.0 + 0.0j, -1.0 + 0.5j, 0.2 - 1.0j]


def test_readout_decay_fraction_and_mean():
    rng = np.random.default_rng(1)
    t_r, w, shots = 2.0, 1000.0, 40_000
    T = t_r * 1000
    i, q = reference_iq_samples(1, CENTERS, 0.0, t_r, w, shots, rng)
    z = i + 1j * q
    decayed = np.mean(np.abs(z - CENTERS[1]) > 1e-12)
    p = 1 - math.exp(-w / T)
    assert decayed == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / shots))
    frac1 = (T / w) * (1 - math.exp(-w / T))
    mean = CENTERS[0] + (CENTERS[1] - CENTERS[0]) * frac1
    assert abs(z.mean() - mean) < 4 * np.std(z) / math.sqrt(shots)

    i, q = reference_iq_samples(2, CENTERS, 0.0, t_r, w, shots, rng)
    z = i + 1j * q
    in2 = (T / 2) * (1 - math.exp(-2 * w / T)) / w
    in1 = 2 * (T * (1 - math.exp(-w / T)) - (T / 2) * (1 - math.exp(-2 * w / T))) / w
    mean = CENTERS[2] * in2 + CENTERS[1] * in1 + CENTERS[0] * (1 - in1 - in2)
    assert abs(z.mean() - mean) < 4 * np.std(z) / math.sqrt(shots)


def test_readout_no_decay_is_gaussian():
    rng = np.random.default_rng(2)
    i, q = reference_iq_samples(1, CENTERS, 0.3, None, 1000.0, 20_000, rng)
    assert i.mean() == pytest.approx(-1.0, abs=0.01)
    assert q.mean() == pytest.approx(0.5, abs=0.01)
    assert i.std() == pytest.approx(0.3, rel=0.03)
    assert q.std() == pytest.approx(0.3, rel=0.03)
    i, q = reference_iq_samples(0, CENTERS, 0.0, 2.0, 1000.0, 100, rng)
    assert np.allclose(i + 1j * q, CENTERS[0])


# ------------------------------------------------------------------ everything together


def test_three_qubits_all_laws_physical():
    params = chip(
        qubit(5.10, t1=40, t2=30, tls={"f_ghz": 5.02, "fwhm_mhz": 20.0, "t1_us_at_peak": 1.0}),
        qubit(5.45, t1=50, t2=60),
        qubit(4.85, alpha=-0.22, t1=60, t2=40),
        cz_pairs=[(0, 1), (1, 2)],
        exchange=[[0, 1, 0.002], [1, 2, 0.0015]],
        blockade=[[0, 2, 0.04]],
        zz=[[1, 2, 0.0003]],
        memory={"host": 1, "chi_ghz": 0.004, "absorb_per_au_ns": 0.005, "t1_us": 3.0},
    )
    ops = [
        pulse(0, pi_amplitude(0.05, 40, math.pi / 2), 5.10),
        pulse(1, pi_amplitude(0.05, 40), 5.45, drag=0.2),
        {"op": "set_flux", "qubit": 0, "flux": 0.08},
        {"op": "cz", "qubits": [0, 1], "duration_ns": None},
        pulse(2, pi_amplitude(0.05, 60, math.pi / 2), 4.85, duration=60.0, phase=0.4),
        {"op": "set_flux", "qubit": 1, "flux": 0.15},
        idle(300.0),
        {"op": "cz", "qubits": [1, 2], "duration_ns": 150.0},
        {"op": "set_flux", "qubit": 0, "flux": 0.0},
        idle(200.0),
    ]
    start = time.perf_counter()
    rho = reference_density_matrix_laws(params, ops)
    elapsed = time.perf_counter() - start
    assert rho.shape == (27, 27)
    assert_physical(rho)
    assert elapsed < 120.0
