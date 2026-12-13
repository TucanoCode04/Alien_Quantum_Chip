"""The engine against an INDEPENDENT QuTiP reference of the full chip (exchange, blockade, memory, TLS, readout
decay), written from docs/physics_model.md only by a separate agent that never saw the engine
(tests/physics/qutip_reference_laws.py, self-checked against analytic results in test_qutip_reference_laws.py).

The reference is brute force: full Lindblad equation with time-dependent exchange phases, the memory mode as a real
tensor factor, TLS jump operators. The engine's approximations (near/far split, dressed kicks, branches, chunked
dissipation) must stay within the agreement target of physics_model.md §8.6 (trace distance ≤ 2e-3).

Chip: a 3-qubit chain 0–1–2 with dev-like J, a blockade on the non-coupled pair (0, 2), the memory mode on the
middle qubit, a TLS defect below q2, decoherence everywhere. χ = 120 MHz is chosen with no "conditional collision"
(an exchange transition that is near only when a blockade partner is excited), where the two codes classify
near/far differently by design (engine: near in any configuration; reference: per configuration).
"""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from qhack.physics.engine import run_operations
from qhack.physics.params import BaseParams
from qhack.physics.readout import sample_iq

from .qutip_reference_laws import reference_density_matrix_laws, reference_iq_samples

J = 0.00177
CHI = 0.12
TLS = {"f_ghz": 5.200, "fwhm_mhz": 2.0, "t1_us_at_peak": 0.5}
CHIP = {
    "qubits": [
        {"f_max_ghz": 5.1183, "alpha_ghz": -0.214, "asym": 0.42, "drive_ghz_per_au": 0.061, "t1_us": 30.0,
         "t2_us": 25.0},
        {"f_max_ghz": 4.9671, "alpha_ghz": -0.221, "asym": 0.45, "drive_ghz_per_au": 0.055, "t1_us": 30.0,
         "t2_us": 25.0},
        {"f_max_ghz": 5.2359, "alpha_ghz": -0.211, "asym": 0.37, "drive_ghz_per_au": 0.048, "t1_us": 30.0,
         "t2_us": 25.0, "tls": TLS},
    ],
    "cz_pairs": [[0, 1], [1, 2]],
    "nominal_cz_ns": 200.0,
    "exchange": [[0, 1, J], [1, 2, J]],
    "blockade": [[0, 2, CHI]],
    "memory": {"host": 1, "chi_ghz": 0.006, "absorb_per_au_ns": 0.016, "t1_us": 3.0},
    "exchange_cut": 20.0,
}  # fmt: skip
P = BaseParams.model_validate(CHIP)


def dist(a, b):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum()


def pulse(q, frac=1.0, f=None, T=40.0, ph=0.0, drag=0.0):
    qp = P.qubits[q]
    return {"op": "pulse", "qubit": q, "amplitude": frac / (2 * 0.535335 * T * qp.drive_ghz_per_au),
            "frequency_ghz": qp.f_max_ghz if f is None else f, "duration_ns": T, "phase_rad": ph,
            "drag": drag}  # fmt: skip


def idle(t):
    return {"op": "idle", "duration_ns": t}


def flux_to(q, f):
    qp = P.qubits[q]
    return {
        "op": "set_flux",
        "qubit": q,
        "flux": brentq(lambda x: qp.frequency_ghz(x) - f, 0.0, 0.5),
    }


def back(q):
    return {"op": "set_flux", "qubit": q, "flux": 0.0}


F = [q.f_max_ghz for q in P.qubits]
CASES = {
    # entangling: CZ on a coupled pair (+ the always-on dispersive ZZ), dressed basis matters for coherences
    "cz_ramsey": [pulse(0, 0.5), pulse(1, 0.5), {"op": "cz", "qubits": [0, 1], "duration_ns": 200.0},
                  pulse(1, 0.5, ph=1.0), idle(300.0)],
    # near-resonant exchange: q0 tuned onto q1 for a full swap time 1/(4J), then back
    "swap": [pulse(0), flux_to(0, F[1]), idle(1 / (4 * J)), back(0), idle(50.0)],
    "half_swap": [pulse(0), pulse(2, 0.5), flux_to(0, F[1]), idle(1 / (8 * J)), back(0)],
    # blockade: q0's line moves by χ only when q2 is excited (superposition of both)
    "blockade": [pulse(2, 0.5), pulse(0, f=F[0] + CHI), pulse(0, 0.5), idle(100.0)],
    # memory: pulses on the host pump the hidden mode, which shifts the host by χ_g: a Ramsey sees it
    "memory": [pulse(1), pulse(1), pulse(1), pulse(1, 0.5), idle(150.0), pulse(1, 0.5, ph=0.3), idle(500.0),
               pulse(0, 0.5)],
    # TLS: q2 tuned onto the defect, decays fast; then back; plus a spectator in superposition
    "tls": [pulse(0, 0.5), flux_to(2, TLS["f_ghz"]), pulse(2, f=TLS["f_ghz"]), idle(400.0), back(2)],
    # leakage + DRAG on a short pulse, then a |1>-|2> pulse
    "leakage": [pulse(1, T=10.0, drag=0.3), pulse(1, 0.7, f=F[1] + P.qubits[1].alpha_ghz), idle(100.0)],
}  # fmt: skip


@pytest.mark.parametrize("name", list(CASES))
def test_engine_matches_independent_reference(name):
    ops = CASES[name]
    err = dist(run_operations(P, ops).rho, reference_density_matrix_laws(CHIP, ops))
    assert err < 2e-3, err


def random_ops(rng, n_ops=8, tune=True, chi=CHI):
    ops, tuned = [], False
    for _ in range(n_ops):
        kind = rng.choice(["pulse", "pulse", "pulse", "cz", "idle", "flux"])
        if kind == "pulse":
            q = int(rng.integers(3))
            shift = float(rng.choice([0.0, P.qubits[q].alpha_ghz, chi if q in (0, 2) else 0.0]))
            f = (F[1] if (tuned and q == 0) else F[q]) + shift
            ops.append(pulse(q, float(rng.uniform(0.3, 1.1)), f=f, T=float(rng.choice([20.0, 40.0])),
                             ph=float(rng.uniform(0, 2 * math.pi))))  # fmt: skip
        elif kind == "cz":
            a, b = (int(x) for x in rng.choice(3, 2, replace=False))
            ops.append(
                {"op": "cz", "qubits": [a, b], "duration_ns": float(rng.choice([80.0, 200.0]))}
            )
        elif kind == "idle":
            ops.append(idle(float(rng.uniform(10, 300))))
        elif tune:
            ops.append(back(0) if tuned else flux_to(0, F[1]))
            tuned = not tuned
    return ops


@pytest.mark.parametrize("seed", range(3))
def test_random_circuits_match_independent_reference(seed):
    """Every law on, χ = 120 MHz, no flux tuning."""
    ops = random_ops(np.random.default_rng(seed), tune=False)
    err = dist(run_operations(P, ops).rho, reference_density_matrix_laws(CHIP, ops))
    assert err < 2e-3, (err, ops)


@pytest.mark.parametrize("seed", range(3))
def test_random_circuits_with_tuning_match_independent_reference(seed):
    """Flux steps (q0 onto q1: a real swap) with a blockade SMALLER than the near window (χ = 20 MHz < cut·J).

    With a bigger χ, tuning q0 onto q1 makes (0,1) near when q2 is in |0> but far (detuned by χ) when q2 is in
    |1>: a conditional collision made with flux. There the engine keeps the transition bare in every
    configuration and the reference dresses it per configuration, so the two report (and carry through flux
    steps) the state in bases that differ by O(J/χ) ≈ 1e-2: a convention, of the same order as the
    non-adiabaticity of a real flux step (physics_model.md §8.6).

    Memory off here: the two codes also differ in whether the dressing follows the hidden mode (reference: S
    depends on g and jumps at each pump; engine: one S), an O(J·χ_g/Δ²) ≈ 5e-4 convention per pump that adds up
    over the many host pulses of these circuits. The memory itself is checked by the other tests."""
    chip = {**CHIP, "blockade": [[0, 2, 0.02]], "memory": None}
    ops = random_ops(np.random.default_rng(10 + seed), chi=0.02)
    err = dist(
        run_operations(BaseParams.model_validate(chip), ops).rho,
        reference_density_matrix_laws(chip, ops),
    )
    assert err < 2e-3, (err, ops)


@pytest.mark.parametrize("level", [1, 2])
def test_readout_decay_matches_independent_sampler(level):
    """Same distribution of IQ points (different random streams): compare means, spreads and the decayed
    fraction."""
    ro = {
        "centers": [[1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]],
        "sigma": 0.05,
        "decay_us": 1.0,
        "window_ns": 800.0,
    }
    p = BaseParams.model_validate(
        {"qubits": [{**CHIP["qubits"][0], "readout": ro}], "cz_pairs": []}
    )
    rho = np.zeros((3, 3), complex)
    rho[level, level] = 1
    n = 100_000
    i_e, q_e = sample_iq(rho, p, [0], n, np.random.default_rng(3))
    centers_c = [complex(x, y) for x, y in ro["centers"]]  # the reference takes complex I + iQ
    i_r, q_r = reference_iq_samples(level, centers_c, ro["sigma"], ro["decay_us"], ro["window_ns"], n,
                                    np.random.default_rng(4))  # fmt: skip
    c = np.array(ro["centers"][level])
    for a, b in ((i_e[0], i_r), (q_e[0], q_r)):
        assert np.mean(a) == pytest.approx(np.mean(b), abs=0.01)
        assert np.std(a) == pytest.approx(np.std(b), rel=0.02)
    moved_e = np.mean(np.hypot(i_e[0] - c[0], q_e[0] - c[1]) > 0.3)
    moved_r = np.mean(np.hypot(i_r - c[0], q_r - c[1]) > 0.3)
    assert moved_e == pytest.approx(moved_r, abs=0.006)
