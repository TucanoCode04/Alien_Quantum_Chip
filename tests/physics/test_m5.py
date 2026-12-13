"""M5: realistic anomalies and the red herring (spec §5.4, §5.5, Notes §15).

* TLS defect: extra relaxation γ(f) = γ_peak / (1 + (2(f − f_tls)/FWHM)²), each transition at its own frequency.
  Checked against the exact decay law (T1 curves) on and off the defect.
* Readout decay: |1> decays during the readout window; checked against the exact statistics of the streaks.
* Leakage: a strongly driven qubit; short π-pulses populate |2>, DRAG at −1/α removes most of it.
* Red herring: the dev device keeps one qubit (q0) free of every law and anomaly.
"""

import math
import pathlib

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq

from qhack.physics.engine import run_operations
from qhack.physics.params import BaseParams
from qhack.physics.readout import sample_iq

TWO_PI = 2 * math.pi
DEV = yaml.safe_load(
    (
        pathlib.Path(__file__).resolve().parents[2] / "device_configs" / "physics_dev_device.yaml"
    ).read_text(encoding="utf-8")
)["hidden"]


def one_qubit(**extra):
    q = {
        "f_max_ghz": 5.3312,
        "alpha_ghz": -0.207,
        "asym": 0.37,
        "drive_ghz_per_au": 0.048,
        "t1_us": 45.0,
    }
    q.update(extra)
    return BaseParams.model_validate({"qubits": [q], "cz_pairs": []})


def pulse(amp, f, T=40.0, drag=0.0, q=0):
    return {
        "op": "pulse",
        "qubit": q,
        "amplitude": amp,
        "frequency_ghz": f,
        "duration_ns": T,
        "drag": drag,
    }


def pi_amp(k, T=40.0):
    return 1 / (2 * 0.535335 * T * k)


def pops(p, ops, q=0):
    rho = run_operations(p, ops).rho
    n, lv = p.n_qubits, p.n_levels
    r = np.moveaxis(rho.reshape((lv,) * (2 * n)), (q, n + q), (0, 1)).reshape(
        lv, lv, lv ** (n - 1), -1
    )
    return np.real(np.einsum("aaii->a", r))


# ------------------------------------------------------------------ TLS defect

TLS = {"f_ghz": 5.28, "fwhm_mhz": 2.0, "t1_us_at_peak": 0.5}


def t1_experiment(p, flux, wait):
    """Tune, π-pulse at the tuned frequency, wait, tune back: P1 after the wait."""
    qp = p.qubits[0]
    f = qp.frequency_ghz(flux)
    ops = [
        {"op": "set_flux", "qubit": 0, "flux": flux},
        pulse(pi_amp(qp.drive_ghz_per_au), f),
        {"op": "idle", "duration_ns": wait},
    ]
    return pops(p, ops)[1]


def test_tls_t1_on_and_off_the_defect():
    p = one_qubit(tls=TLS)
    qp = p.qubits[0]
    on = brentq(lambda x: qp.frequency_ghz(x) - TLS["f_ghz"], 0.0, 0.5)
    off = brentq(lambda x: qp.frequency_ghz(x) - (TLS["f_ghz"] - 0.02), 0.0, 0.5)  # 10 FWHM away
    for flux, f in ((on, TLS["f_ghz"]), (off, TLS["f_ghz"] - 0.02)):
        rate = qp.gamma1 + qp.tls.gamma(f)
        ratio = t1_experiment(p, flux, 600.0) / t1_experiment(p, flux, 100.0)
        assert ratio == pytest.approx(math.exp(-rate * 500.0), rel=2e-3), (f, ratio)
    assert t1_experiment(p, on, 1000.0) < 0.2  # T1 ≈ 0.5 µs on the defect
    assert t1_experiment(p, off, 1000.0) > 0.95


def test_tls_relaxes_each_transition_at_its_own_frequency():
    """Put f12 = f01 + α on the defect: |2> decays fast (rate 2γ1 + γ_tls(f12)·2), |1> does not."""
    qp = one_qubit().qubits[0]
    # put the DEFECT at f12 of the untuned qubit (5.1242 GHz)
    p = one_qubit(tls={**TLS, "f_ghz": qp.f_max_ghz + qp.alpha_ghz})
    qp = p.qubits[0]
    a01 = pi_amp(qp.drive_ghz_per_au)
    to2 = [pulse(a01, qp.f_max_ghz), pulse(a01 / math.sqrt(2), qp.f_max_ghz + qp.alpha_ghz)]
    p_before = pops(p, to2)[2]
    p_after = pops(p, to2 + [{"op": "idle", "duration_ns": 300.0}])[2]
    rate2 = 2 * qp.gamma1 + 2 * qp.tls.gamma(qp.f_max_ghz + qp.alpha_ghz)
    assert p_before > 0.9
    assert p_after / p_before == pytest.approx(math.exp(-rate2 * 300.0), rel=5e-3)
    # |1> is far from the defect: its T1 is the intrinsic one
    assert t1_experiment(p, 0.0, 1000.0) > 0.97


def test_dev_device_tls_dip_lies_between_q1_and_q4():
    p = BaseParams.model_validate(DEV)
    q1, q4 = p.qubits[1], p.qubits[4]
    assert q4.f_max_ghz < q1.tls.f_ghz < q1.f_max_ghz
    assert (
        1 / (q1.gamma1 + q1.tls.gamma(q1.f_max_ghz)) / 1e3 > 0.95 * q1.t1_us
    )  # T1 at flux 0 barely changed


# ------------------------------------------------------------------ readout decay


def test_readout_decay_statistics():
    """|1> shots: a fraction 1 − e^(−w/T) decays inside the window; the mean point moves towards |0> by the
    exact average E[(w − τ)/w · 1{τ < w}] = 1 − (T/w)(1 − e^(−w/T)). |0> shots are untouched."""
    decay_us, window = 4.0, 800.0
    ro = {
        "centers": [[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]],
        "sigma": 0.05,
        "decay_us": decay_us,
        "window_ns": window,
    }
    p = one_qubit(readout=ro)
    rho1 = np.zeros((3, 3), complex)
    rho1[1, 1] = 1
    rho0 = np.zeros((3, 3), complex)
    rho0[0, 0] = 1
    rng = np.random.default_rng(1)
    i1, _ = sample_iq(rho1, p, [0], 200_000, rng)
    i0, _ = sample_iq(rho0, p, [0], 20_000, rng)
    t = decay_us * 1e3
    # fraction of shots on the streak, beyond 6σ = 15% of the way from |1>: those that decayed before 0.85·w
    frac = np.mean(i1[0] > -1 + 6 * 0.05)
    assert frac == pytest.approx(1 - math.exp(-0.85 * window / t), abs=0.005)
    mean_shift = 1 - (t / window) * (
        1 - math.exp(-window / t)
    )  # in units of the |1>→|0> distance (2)
    assert np.mean(i1[0]) == pytest.approx(-1 + 2 * mean_shift, abs=0.005)
    assert np.mean(i0[0] < 0) < 1e-3  # P(1|0): only Gaussian tails
    assert np.mean(i1[0] > 0) > 0.05  # P(0|1) ≫ P(1|0)


def test_readout_decay_cascades_from_two():
    """|2> decays twice as fast to |1>, then to |0>: some shots end on |0> after two jumps."""
    ro = {
        "centers": [[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]],
        "sigma": 0.01,
        "decay_us": 0.3,
        "window_ns": 800.0,
    }
    p = one_qubit(readout=ro)
    rho2 = np.zeros((3, 3), complex)
    rho2[2, 2] = 1
    i, q = sample_iq(rho2, p, [0], 50_000, np.random.default_rng(2))
    stayed = np.mean(np.hypot(i[0], q[0] + 1) < 0.05)
    assert stayed == pytest.approx(math.exp(-2 * 800 / 300), abs=0.005)
    assert np.all(q[0] < 0.05) and np.all(
        q[0] > -1.05
    )  # every point inside the triangle of the centres


def test_no_decay_means_unchanged_samples():
    """Qubits without decay_us draw exactly the same random numbers as before M5."""
    p = one_qubit()
    rho = np.diag([0.3, 0.6, 0.1]).astype(complex)
    a = sample_iq(rho, p, [0], 1000, np.random.default_rng(5))
    rng = np.random.default_rng(5)
    outcomes = rng.choice(3, size=1000, p=[0.3, 0.6, 0.1])
    c = np.array(p.qubits[0].readout.centers)[outcomes]
    assert np.allclose(a[0][0], c[:, 0] + rng.normal(0, p.qubits[0].readout.sigma, 1000))


# ------------------------------------------------------------------ leakage


def test_dev_device_q2_leaks_with_short_pulses_and_drag_helps():
    p = BaseParams.model_validate(DEV)
    qp = p.qubits[2]
    a = pi_amp(qp.drive_ghz_per_au, 6.0)
    assert a <= 1
    leak = pops(p, [pulse(a, qp.f_max_ghz, T=6.0, q=2)], q=2)[2]
    assert leak > 0.08  # a third IQ cloud
    alpha = TWO_PI * qp.alpha_ghz
    fixed = pops(p, [pulse(a, qp.f_max_ghz, T=6.0, drag=-1 / alpha, q=2)], q=2)[2]
    assert fixed < leak / 5
    assert (
        pops(p, [pulse(pi_amp(qp.drive_ghz_per_au), qp.f_max_ghz, q=2)], q=2)[2] < 1e-3
    )  # 40 ns: none


# ------------------------------------------------------------------ red herring


def test_dev_device_q0_is_clean():
    """Spec §5.5: one qubit with no law and no anomaly (teams who 'find' something there lose points)."""
    p = BaseParams.model_validate(DEV)
    assert all(0 not in (i, j) for i, j, _ in p.blockade)
    assert p.memory is None or p.memory.host != 0
    q0 = p.qubits[0]
    assert q0.tls is None and q0.readout.decay_us is None
    assert q0.drive_ghz_per_au < 0.1  # ordinary drive: no leakage at usable pulse lengths
