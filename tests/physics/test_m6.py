"""M6: F_base of the textbook circuit, and the engine's speed-ups validated against their exact counterparts."""

import copy
import pathlib

import numpy as np
import pytest
import yaml

from qhack.physics import engine
from qhack.physics.params import BaseParams
from qhack.physics.simulator import task_fidelity, textbook_circuit, textbook_fidelity, w_fidelity

from .test_invariants import random_circuit

ROOT = pathlib.Path(__file__).resolve().parents[2]
DEVICES = ["physics_dev_device.yaml"] + (
    ["challenge_device.yaml"]
    if (ROOT / "device_configs" / "challenge_device.yaml").exists()
    else []
)


def load(name):
    return yaml.safe_load((ROOT / "device_configs" / name).read_text(encoding="utf-8"))["hidden"]


@pytest.mark.parametrize("name", DEVICES)
def test_yaml_f_base_is_the_textbook_fidelity(name):
    """The YAML value must be recomputed whenever the device changes (spec §7.1)."""
    hidden = load(name)
    p = BaseParams.model_validate(hidden)
    public = yaml.safe_load((ROOT / "device_configs" / name).read_text(encoding="utf-8"))["public"]
    assert {t["id"] for t in public["tasks"]} == set(
        hidden["tasks"]
    )  # every public task has its F_base
    for task, entry in hidden["tasks"].items():
        assert entry["f_base"] == pytest.approx(textbook_fidelity(task, p), abs=1e-3), task


def _ideal_dev() -> BaseParams:
    hidden = copy.deepcopy(load("physics_dev_device.yaml"))
    hidden.update(blockade=[], memory=None)
    for q in hidden["qubits"]:
        q["t1_us"] = q["t2_us"] = None
        q.pop("tls", None)
    return BaseParams.model_validate(hidden)


def test_textbook_w_works_without_the_laws():
    """Sanity: the textbook W circuit (split steps along a spanning tree) really makes a W state."""
    p = _ideal_dev()
    assert textbook_fidelity("w5", p) > 0.97
    ops = textbook_circuit("w5", p)
    assert sum(op["op"] == "cz" for op in ops) == 3 * (p.n_qubits - 1)


def _single_excitations(n, levels=3):
    return [levels ** (n - 1 - k) for k in range(n)]


def test_w_fidelity_accepts_any_local_phases():
    p = _ideal_dev()
    n, dim = p.n_qubits, p.n_levels**p.n_qubits
    idx = _single_excitations(n)
    rng = np.random.default_rng(3)
    for _ in range(5):
        psi = np.zeros(dim, complex)
        psi[idx] = np.exp(1j * rng.uniform(0, 2 * np.pi, n)) / np.sqrt(n)
        assert w_fidelity(np.outer(psi, psi.conj()), p) == pytest.approx(1.0, abs=1e-12)
    one = np.zeros((dim, dim), complex)
    one[idx[2], idx[2]] = 1.0  # a single excitation on one qubit: overlap 1/n
    assert w_fidelity(one, p) == pytest.approx(1 / n)
    ghz = np.zeros(dim, complex)
    ghz[[0, sum(p.n_levels**k for k in range(n))]] = 1 / np.sqrt(2)
    assert w_fidelity(np.outer(ghz, ghz.conj()), p) == pytest.approx(0.0)
    mixed = np.zeros((dim, dim), complex)
    mixed[idx, idx] = 1 / n  # the excitation on a random qubit, no coherence: 1/n
    assert w_fidelity(mixed, p) == pytest.approx(1 / n)


def test_w_fidelity_finds_the_best_phases():
    """The coordinate ascent against a brute-force search over the phases, on states the chip really makes
    (the textbook circuit on the challenge-like dev device, with its laws: imperfect, phase-scrambled)."""
    from scipy.optimize import minimize

    p = BaseParams.model_validate(load("physics_dev_device.yaml"))
    ops = textbook_circuit("w5", p)
    rng = np.random.default_rng(0)
    idx = _single_excitations(p.n_qubits)
    for cut in (len(ops), len(ops) - 3, len(ops) - 8):
        rho = engine.run_operations(p, ops[:cut]).rho
        m = rho[np.ix_(idx, idx)]

        def neg(ph, m=m):
            v = np.exp(1j * np.concatenate([[0.0], ph]))
            return -np.real(v.conj() @ m @ v) / p.n_qubits

        brute = max(-minimize(neg, rng.uniform(0, 2 * np.pi, 4)).fun for _ in range(30))
        assert w_fidelity(rho, p) == pytest.approx(brute, abs=1e-6)


def test_textbook_ghz_works_without_the_laws():
    """Sanity: the textbook circuit is a real GHZ circuit; only the hidden laws break it."""
    p = _ideal_dev()
    assert textbook_fidelity("ghz5", p) > 0.93
    ops = textbook_circuit("ghz5", p)
    assert sum(op["op"] == "cz" for op in ops) == p.n_qubits - 1  # a spanning tree


def test_laws_break_the_textbook_circuit_on_the_dev_device():
    p = BaseParams.model_validate(load("physics_dev_device.yaml"))
    assert textbook_fidelity("ghz5", p) < task_fidelity("ghz5", p, [])  # worse than doing nothing


def dist(a, b):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum()


@pytest.mark.parametrize("seed", range(3))
def test_pulse_block_selection_matches_all_inclusive_blocks(seed, monkeypatch):
    """PAIR_TOL picks which far pairs join a pulse block; with every pair inside the result is exact (up to the
    split stepping). Random dev circuits, including blockade lines and short pulses."""
    p = BaseParams.model_validate(load("physics_dev_device.yaml"))
    ops = random_circuit(p, np.random.default_rng(200 + seed), 8)
    fast = engine.run_operations(p, ops).rho
    monkeypatch.setattr(engine, "PAIR_TOL", -1.0)
    full = engine.run_operations(p, ops).rho
    assert dist(fast, full) < 1e-3


@pytest.mark.parametrize("q", [0, 1, 3])
def test_calibration_t1_agrees_with_a_simulated_t1_curve(q):
    """The report is what a measurement finds (q1: the TLS tail shortens T1 at flux 0 from 45 to 43.5 µs)."""
    from qhack.physics.simulator import measured_value

    p = BaseParams.model_validate(load("physics_dev_device.yaml"))
    qp = p.qubits[q]
    pi = {"op": "pulse", "qubit": q, "amplitude": 1 / (2 * 0.535335 * 40 * qp.drive_ghz_per_au),
          "frequency_ghz": measured_value(p, q, "freq_ghz")[0], "duration_ns": 40.0}  # fmt: skip

    def p1(wait):
        rho = engine.run_operations(p, [pi, {"op": "idle", "duration_ns": wait}]).rho
        r = np.moveaxis(rho.reshape((3,) * 10), (q, 5 + q), (0, 1)).reshape(3, 3, 81, 81)
        return float(np.real(np.trace(r[1, 1])))  # P(q in |1>): trace over the other qubits

    t1 = 20_000.0 / np.log(p1(1000.0) / p1(21_000.0)) / 1e3
    assert t1 == pytest.approx(measured_value(p, q, "t1_us")[0], rel=0.01)


def test_calibration_report_does_not_give_the_true_value_away():
    """Security pass of 9 Dec: the quoted uncertainty was 5 % of the TRUE value, so true = uncertainty / 0.05.
    Now it is 5 % of the reported (noisy) value: dividing gives the report back, never the true value."""
    from qhack.contracts import DeviceConfig
    from qhack.physics.simulator import PhysicsSimulator, measured_value

    d = yaml.safe_load((ROOT / "device_configs" / "physics_dev_device.yaml").read_text("utf-8"))
    device = DeviceConfig.model_validate(d)
    p = BaseParams.model_validate(d["hidden"])
    true = measured_value(p, 1, "t1_us")[0]
    for seed in range(20):
        rep = PhysicsSimulator().calibration_report(device, "q1.t1_us", np.random.default_rng(seed))
        assert rep.uncertainty / 0.05 == pytest.approx(rep.value, rel=1e-12)
        assert abs(rep.uncertainty / 0.05 - true) > 1e-6


@pytest.mark.parametrize(
    ("t1", "t2", "turns"),
    [(2.0, None, 0.5), (2.0, None, 1.0), (None, 5.0, 0.25), (None, 5.0, 0.5), (66.0, 52.0, 1.0)],
)
def test_long_drive_decoheres_during_the_pulse(t1, t2, turns):
    """Found 9 Dec by the independent black-box test: without couplings, a pulse got its decoherence half before
    and half after, so a 1000 ns 2π pulse came back to |0> exactly (Lindblad: P1 = 0.087 with T1 = 2 µs), and
    pure dephasing did nothing during a drive. Now the drive's own Rabi rate sizes the chunks. Reference: an
    independent 2-level Lindblad (resonant drive, weak: |α| = 268 MHz ≫ the 1 MHz Rabi rate)."""
    import math

    from scipy.integrate import solve_ivp

    h = copy.deepcopy(load("challenge_device.yaml"))
    q = {**h["qubits"][1], "t1_us": t1, "t2_us": t2}
    p = BaseParams.model_validate({"qubits": [q], "cz_pairs": []})
    qp = p.qubits[0]
    T = 1000.0
    tau = (np.arange(100_000) + 0.5) / 100_000 * T
    g = engine._envelope(tau, T)[0]
    amp = turns / (qp.drive_ghz_per_au * g.mean() * T)  # rotation 2π·turns
    op = {
        "op": "pulse",
        "qubit": 0,
        "amplitude": amp,
        "frequency_ghz": qp.f_max_ghz,
        "duration_ns": T,
    }
    p1 = float(np.real(engine.run_operations(p, [op]).rho[1, 1]))

    sm = np.array([[0, 1], [0, 0]], complex)
    gphi = qp.gamma_phi or 0.0

    def rhs(t, y):
        r = y.reshape(2, 2)
        w = 2 * math.pi * qp.drive_ghz_per_au * amp * np.interp(t, tau, g)
        H = 0.5 * w * np.array([[0, 1], [1, 0]])
        d = -1j * (H @ r - r @ H) + qp.gamma1 * (
            sm @ r @ sm.T - 0.5 * (sm.T @ sm @ r + r @ sm.T @ sm)
        )
        z = np.diag([0.0, 1.0])  # pure dephasing: coherence decays at γ_φ
        d += 2 * gphi * (z @ r @ z - 0.5 * (z @ r + r @ z))
        return d.ravel()

    ref = solve_ivp(
        rhs, (0, T), np.array([1, 0, 0, 0], complex), rtol=1e-10, atol=1e-12, max_step=1.0
    )
    assert p1 == pytest.approx(float(np.real(ref.y[3, -1])), abs=5e-4)


def test_device_params_cache_never_mixes_devices():
    """Filippo's finding (9 Dec): the cache was keyed by id(device) alone, and a freed device's id is reused by the
    next device of the same shape, which then got the old one's parameters. Load and free variants of one file."""
    import gc

    from qhack.contracts import DeviceConfig
    from qhack.physics.simulator import device_params

    raw = yaml.safe_load(
        (ROOT / "device_configs" / "physics_dev_device.yaml").read_text(encoding="utf-8")
    )
    for i in range(50):
        variant = copy.deepcopy(raw)
        variant["hidden"]["qubits"][0]["f_max_ghz"] = 5.0 + 0.001 * i
        dev = DeviceConfig.model_validate(variant)
        assert device_params(dev).qubits[0].f_max_ghz == pytest.approx(5.0 + 0.001 * i)
        del dev
        gc.collect()
