"""Invariants of the engine on the FULL dev device (every law and anomaly on).

Properties that must hold whatever the physics details, so they catch bookkeeping bugs (indices, branches, caches,
frames) that comparisons on small chips can miss:
  * ρ stays a density matrix (Hermitian, trace 1, positive) through random circuits;
  * the same circuit gives the same ρ (deterministic; caches do not leak between operations);
  * RELABELLING the qubits (permuting their order in the parameters and the circuit) permutes ρ, exactly;
  * exact free evolution composes: idle(a)·idle(b) = idle(a + b);
  * trivial operations: a CZ on an uncoupled pair = an idle; a zero-amplitude pulse ≈ an idle;
  * the memory branches stay positive and their weights add up.
"""

import math
import pathlib

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq

from qhack.physics.engine import run_operations
from qhack.physics.params import BaseParams

DEV = yaml.safe_load(
    (
        pathlib.Path(__file__).resolve().parents[2] / "device_configs" / "physics_dev_device.yaml"
    ).read_text(encoding="utf-8")
)["hidden"]
P = BaseParams.model_validate(DEV)


def pi_amp(p, q, T=40.0):
    return 1 / (2 * 0.535335 * T * p.qubits[q].drive_ghz_per_au)


def random_circuit(p: BaseParams, rng: np.random.Generator, n_ops: int = 10) -> list[dict]:
    """A random but physically sensible circuit: pulses near each qubit's lines (f, f + blockade χ, f + α),
    CZs on any pair, idles, and flux steps (including onto a coupled partner: near-resonant exchange)."""
    n = p.n_qubits
    chis = {q: [c for i, j, c in p.blockade if q in (i, j)] for q in range(n)}
    ops, flux = [], [0.0] * n
    for _ in range(n_ops):
        kind = rng.choice(["pulse", "pulse", "pulse", "cz", "idle", "flux"])
        if kind == "pulse":
            q = int(rng.integers(n))
            qp = p.qubits[q]
            f = qp.frequency_ghz(flux[q]) + rng.choice([0.0, *chis[q], qp.alpha_ghz])
            T = float(rng.choice([12.0, 20.0, 40.0]))
            amp = float(min(1.0, pi_amp(p, q, T) * rng.uniform(0.2, 1.2)))
            ops.append({"op": "pulse", "qubit": q, "amplitude": amp, "frequency_ghz": float(f),
                        "duration_ns": T, "phase_rad": float(rng.uniform(0, 2 * math.pi)),
                        "drag": float(rng.choice([0.0, 0.4]))})  # fmt: skip
        elif kind == "cz":
            a, b = (int(x) for x in rng.choice(n, 2, replace=False))
            ops.append(
                {"op": "cz", "qubits": [a, b], "duration_ns": float(rng.choice([100.0, 200.0]))}
            )
        elif kind == "idle":
            ops.append({"op": "idle", "duration_ns": float(rng.uniform(5, 800))})
        else:
            q = int(rng.integers(n))
            partners = [b if a == q else a for a, b, _ in p.exchange if q in (a, b)]
            target = None
            if partners and rng.random() < 0.5:  # onto a partner's line if reachable: a real swap
                fq = p.qubits[partners[int(rng.integers(len(partners)))]].frequency_ghz(0.0)
                if p.qubits[q].frequency_ghz(0.5) < fq < p.qubits[q].f_max_ghz:
                    target = brentq(
                        lambda x, fq=fq, q=q: p.qubits[q].frequency_ghz(x) - fq, 0.0, 0.5
                    )
            flux[q] = float(target if target is not None else rng.choice([0.0, 0.05, 0.12]))
            ops.append({"op": "set_flux", "qubit": q, "flux": flux[q]})
    return ops


def assert_density_matrix(rho, tol=1e-8):
    assert np.allclose(rho, rho.conj().T, atol=1e-10)
    assert abs(np.trace(rho).real - 1) < 1e-9
    assert np.linalg.eigvalsh(rho).min() > -tol


@pytest.mark.parametrize("seed", range(6))
def test_random_circuits_keep_a_density_matrix_and_are_deterministic(seed):
    ops = random_circuit(P, np.random.default_rng(seed))
    st = run_operations(P, ops)
    assert_density_matrix(st.rho)
    for br in st._br:
        if br is not None:  # each memory branch is itself a positive (unnormalised) matrix
            assert np.linalg.eigvalsh(br).min() > -1e-8
    again = run_operations(P, ops).rho
    assert np.array_equal(st.rho, again)


def permuted(p_dict: dict, perm: list[int]) -> dict:
    """The same chip with qubit k renamed perm[k] (perm = new label of each old qubit)."""
    d = {k: v for k, v in p_dict.items()}
    n = len(d["qubits"])
    new = [None] * n
    for old, q in enumerate(d["qubits"]):
        new[perm[old]] = q
    d["qubits"] = new
    for key in ("cz_pairs",):
        d[key] = [[perm[a], perm[b]] for a, b in d.get(key, [])]
    for key in ("zz", "blockade", "exchange"):
        d[key] = [[perm[a], perm[b], z] for a, b, z in d.get(key, [])]
    if d.get("memory"):
        d["memory"] = {**d["memory"], "host": perm[d["memory"]["host"]]}
    return d


def permute_ops(ops, perm):
    out = []
    for op in ops:
        op = dict(op)
        if "qubit" in op:
            op["qubit"] = perm[op["qubit"]]
        if "qubits" in op:
            op["qubits"] = [perm[q] for q in op["qubits"]]
        out.append(op)
    return out


def permute_rho(rho, perm, n, lv=3):
    """ρ of the relabelled chip: tensor axis of old qubit k moves to position perm[k]."""
    src = list(range(n)) + [n + k for k in range(n)]
    dst = [perm[k] for k in range(n)] + [n + perm[k] for k in range(n)]
    t = np.moveaxis(rho.reshape((lv,) * (2 * n)), src, dst)
    return t.reshape(lv**n, lv**n)


@pytest.mark.parametrize("seed", range(3))
def test_relabelling_the_qubits_permutes_rho(seed):
    """The strongest bookkeeping check: every index (blocks, exchange pairs, spectators, memory host, TLS qubit,
    readout) must follow the labels. Only exact floating-point reorderings may differ."""
    rng = np.random.default_rng(100 + seed)
    perm = [int(x) for x in rng.permutation(P.n_qubits)]
    ops = random_circuit(P, rng, n_ops=8)
    rho = run_operations(P, ops).rho
    p2 = BaseParams.model_validate(permuted(DEV, perm))
    rho2 = run_operations(p2, permute_ops(ops, perm)).rho
    assert np.abs(permute_rho(rho, perm, P.n_qubits) - rho2).max() < 1e-9


def test_free_evolution_composes():
    """idle(a) then idle(b) = idle(a + b): exact free evolution (memory branch live, TLS qubit tuned)."""
    tune = {"op": "set_flux", "qubit": 1, "flux": 0.06}
    pre = [
        {"op": "pulse", "qubit": 4, "amplitude": pi_amp(P, 4) / 2, "frequency_ghz": P.qubits[4].f_max_ghz,
         "duration_ns": 40.0},
        {"op": "pulse", "qubit": 1, "amplitude": pi_amp(P, 1) / 2, "frequency_ghz": P.qubits[1].f_max_ghz,
         "duration_ns": 40.0},
        {"op": "pulse", "qubit": 3, "amplitude": pi_amp(P, 3), "frequency_ghz": P.qubits[3].f_max_ghz,
         "duration_ns": 40.0},
        tune,
    ]  # fmt: skip
    split = [{"op": "idle", "duration_ns": 400.0}, {"op": "idle", "duration_ns": 834.0}]
    # without the exchange everything in free evolution is exact (memory decay formula, TLS, blockade)
    p_nox = BaseParams.model_validate({**DEV, "exchange": []})
    one = run_operations(p_nox, pre + [{"op": "idle", "duration_ns": 1234.0}]).rho
    two = run_operations(p_nox, pre + split).rho
    assert np.abs(one - two).max() < 1e-10
    # with it, the far-exchange residual phase is split around the decoherence (Notes §9, item 4): the chunking
    # changes with the split, a documented second-order error
    one = run_operations(P, pre + [{"op": "idle", "duration_ns": 1234.0}]).rho
    two = run_operations(P, pre + split).rho
    assert (
        np.abs(one - two).max() < 3e-4
    )  # chunks of 40 ns (engine.DT_EXCHANGE_NS): ≈ 2.5e-4 budget


def test_cz_on_an_uncoupled_pair_is_an_idle():
    pre = [{"op": "pulse", "qubit": 0, "amplitude": pi_amp(P, 0) / 2, "frequency_ghz": P.qubits[0].f_max_ghz,
            "duration_ns": 40.0}]  # fmt: skip
    assert not P.is_coupled(0, 3)
    a = run_operations(P, pre + [{"op": "cz", "qubits": [0, 3], "duration_ns": 150.0}]).rho
    b = run_operations(P, pre + [{"op": "idle", "duration_ns": 150.0}]).rho
    assert np.abs(a - b).max() < 1e-9  # the two halves vs one idle: only rounding


def test_zero_amplitude_pulse_is_an_idle():
    """Only the Strang splitting of decoherence differs (a pulse applies it half before / half after)."""
    pre = [{"op": "pulse", "qubit": 2, "amplitude": pi_amp(P, 2) / 2, "frequency_ghz": P.qubits[2].f_max_ghz,
            "duration_ns": 40.0}]  # fmt: skip
    z = {"op": "pulse", "qubit": 0, "amplitude": 0.0, "frequency_ghz": 5.0, "duration_ns": 40.0}
    a = run_operations(P, pre + [z]).rho
    b = run_operations(P, pre + [{"op": "idle", "duration_ns": 40.0}]).rho
    assert 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum() < 1e-5


def test_laws_off_gives_the_base_chip():
    """Turning every hidden feature off in the dev device gives exactly the base-chip engine (nothing leaks)."""
    base = {k: v for k, v in DEV.items() if k not in ("blockade", "memory", "exchange")}
    base["qubits"] = [
        {k: v for k, v in q.items() if k != "tls"} | {"readout": {**q["readout"], "decay_us": None}}
        for q in DEV["qubits"]
    ]
    off = {**DEV, "blockade": [], "memory": None, "exchange": []}
    off["qubits"] = [{**q, "tls": None} for q in DEV["qubits"]]
    ops = random_circuit(P, np.random.default_rng(7))
    a = run_operations(BaseParams.model_validate(off), ops).rho
    b = run_operations(BaseParams.model_validate(base), ops).rho
    assert np.array_equal(a, b)
