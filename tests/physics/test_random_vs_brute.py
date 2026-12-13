"""Random circuits on a 3-qubit chain (dev-like J, a blockade, decoherence) against the M3 brute-force reference
(full exchange at all times, no near/far split, no blocks, no chunks). Hand-picked cases test what we thought of;
random ones reach regimes we did not (several flux steps, pulses at shifted lines, partial CZs, long idles)."""

import math

import numpy as np
import pytest
from scipy.optimize import brentq

from qhack.physics.engine import run_operations

from .test_m3 import brute_force, chip
from .test_m3 import trace_distance as dist


def random_ops(p, rng, n_ops=7):
    n = p.n_qubits
    ops, flux = [], [0.0] * n
    for _ in range(n_ops):
        kind = rng.choice(["pulse", "pulse", "pulse", "cz", "idle", "flux"])
        if kind == "pulse":
            q = int(rng.integers(n))
            qp = p.qubits[q]
            shifts = [0.0, qp.alpha_ghz] + [c for i, j, c in p.blockade if q in (i, j)]
            f = qp.frequency_ghz(flux[q]) + float(rng.choice(shifts))
            T = float(rng.choice([20.0, 40.0]))
            amp = rng.uniform(0.3, 1.1) / (2 * 0.535335 * T * qp.drive_ghz_per_au)
            ops.append({"op": "pulse", "qubit": q, "amplitude": float(amp), "frequency_ghz": f,
                        "duration_ns": T, "phase_rad": float(rng.uniform(0, 2 * math.pi)), "drag": 0.0})  # fmt: skip
        elif kind == "cz":
            a, b = (int(x) for x in rng.choice(n, 2, replace=False))
            ops.append(
                {"op": "cz", "qubits": [a, b], "duration_ns": float(rng.choice([60.0, 120.0]))}
            )
        elif kind == "idle":
            ops.append({"op": "idle", "duration_ns": float(rng.uniform(10, 300))})
        else:
            # tune qubit 1 (the middle) onto a neighbour (near-resonant swap) or back to 0
            q, other = 1, int(rng.choice([0, 2]))
            fo = p.qubits[other].frequency_ghz(0.0)
            qp = p.qubits[q]
            if flux[q] == 0.0 and qp.frequency_ghz(0.5) < fo < qp.f_max_ghz:
                flux[q] = brentq(lambda x, qp=qp, fo=fo: qp.frequency_ghz(x) - fo, 0.0, 0.5)
            else:
                flux[q] = 0.0
            ops.append({"op": "set_flux", "qubit": q, "flux": float(flux[q])})
    return ops


@pytest.mark.parametrize("seed", range(5))
def test_random_circuit_matches_brute_force(seed):
    # middle qubit highest so it can be tuned down onto either neighbour; blockade on the outer pair
    p = chip(n=3, j=0.00177, blockade=[(0, 2, 0.03)], t1=30.0, t2=25.0)
    d = p.model_dump()
    d["qubits"][1]["f_max_ghz"] = 5.3312  # 1 above 0 (5.1183) and 2 (5.2359)
    p = type(p).model_validate(d)
    ops = random_ops(p, np.random.default_rng(seed))
    err = dist(run_operations(p, ops).rho, brute_force(p, ops))
    assert err < 4e-3, (err, ops)
