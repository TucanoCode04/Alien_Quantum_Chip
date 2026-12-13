"""The engine against the INDEPENDENT QuTiP reference (tests/physics/qutip_reference_laws.py) on pieces of the REAL
challenge device: every 3-qubit piece keeps the challenge parameters (frequencies, α, drives, T1/T2, J, blockade χ,
memory, TLS, readout), relabelled 0–1–2, with every coupling whose two qubits are both inside.

  A = q1–q0–q4: memory host q1, leakage on q4
  B = q0–q4–q3: blockade (0,3) 20 MHz, TLS on q3, leakage on q4
  C = q2–q0–q1: the hub with the clean qubit and the memory host
(Pieces since the redesign of 10 Dec; before it the memory was on q2, with a second blockade pair (2,4).)

Same agreement target as test_engine_vs_reference_laws.py (physics_model.md §8.6): trace distance ≤ 2e-3.
Brute force means the reference is slow: a few seconds per case.
"""

import math
import pathlib

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq

from qhack.physics.engine import run_operations
from qhack.physics.params import BaseParams

from .qutip_reference_laws import reference_density_matrix_laws

ROOT = pathlib.Path(__file__).resolve().parents[2]
CH = yaml.safe_load(
    (ROOT / "device_configs" / "challenge_device.yaml").read_text(encoding="utf-8")
)["hidden"]


def piece(labels: list[int]) -> dict:
    """The challenge chip restricted to `labels` (old labels, in the new order 0, 1, 2)."""
    new = {old: k for k, old in enumerate(labels)}
    keep = lambda a, b: a in new and b in new
    mem = CH.get("memory")
    return {
        "n_levels": 3,
        "qubits": [CH["qubits"][old] for old in labels],
        "cz_pairs": [[new[a], new[b]] for a, b in CH["cz_pairs"] if keep(a, b)],
        "nominal_cz_ns": CH["nominal_cz_ns"],
        "exchange": [[new[a], new[b], j] for a, b, j in CH["exchange"] if keep(a, b)],
        "exchange_cut": CH["exchange_cut"],
        "blockade": [[new[a], new[b], c] for a, b, c in CH["blockade"] if keep(a, b)],
        "memory": ({**mem, "host": new[mem["host"]]} if mem and mem["host"] in new else None),
    }


PIECES = {"A": piece([1, 0, 4]), "B": piece([0, 4, 3]), "C": piece([2, 0, 1])}


def dist(a, b):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum()


def tools(chip: dict):
    p = BaseParams.model_validate(chip)

    def pulse(q, frac=1.0, f=None, T=40.0, ph=0.0, drag=0.0):
        qp = p.qubits[q]
        return {"op": "pulse", "qubit": q, "amplitude": frac / (2 * 0.535335 * T * qp.drive_ghz_per_au),
                "frequency_ghz": qp.f_max_ghz if f is None else f, "duration_ns": T, "phase_rad": ph,
                "drag": drag}  # fmt: skip

    def flux_to(q, f):
        qp = p.qubits[q]
        return {
            "op": "set_flux",
            "qubit": q,
            "flux": brentq(lambda x: qp.frequency_ghz(x) - f, 0.0, 0.5),
        }

    return p, pulse, flux_to


def idle(t):
    return {"op": "idle", "duration_ns": t}


def cz(a, b, t=200.0):
    return {"op": "cz", "qubits": [a, b], "duration_ns": t}


def cases() -> dict[str, tuple[str, list[dict]]]:
    out = {}
    # A: q1 (memory host) – q0 – q4 (leakage)
    p, pulse, _ = tools(PIECES["A"])
    f = [q.f_max_ghz for q in p.qubits]
    alpha2 = p.qubits[2].alpha_ghz
    out["A_ghz3"] = ("A", [pulse(0, 0.5, ph=math.pi / 2), pulse(1, 0.5, ph=math.pi / 2), cz(0, 1),
                           pulse(1, 0.5, ph=-math.pi / 2), pulse(2, 0.5, ph=math.pi / 2), cz(1, 2),
                           pulse(2, 0.5, ph=-math.pi / 2)])  # fmt: skip
    out["A_memory"] = ("A", [pulse(0), pulse(0), pulse(0), pulse(0, 0.5), idle(200.0), pulse(0, 0.5, ph=0.4),
                             idle(2000.0), pulse(1, 0.5)])  # fmt: skip
    out["A_leakage"] = ("A", [pulse(2, T=6.0), pulse(2, 0.7, f=f[2] + alpha2), idle(50.0)])
    out["A_drag"] = ("A", [pulse(2, T=6.0, drag=-1 / (2 * math.pi * alpha2)), idle(50.0)])
    # B: q0 – q4 – q3 (TLS); blockade between the ends (new 0 and 2)
    p, pulse, flux_to = tools(PIECES["B"])
    f = [q.f_max_ghz for q in p.qubits]
    chi = PIECES["B"]["blockade"][0][2]
    tls = p.qubits[2].tls.f_ghz
    out["B_blockade"] = (
        "B",
        [pulse(2, 0.5), pulse(0, f=f[0] + chi), pulse(0, 0.5, f=f[0] + chi), idle(80.0)],
    )
    # q3 parked on its defect: there its 1→2 line also meets q4 (|11>↔|20> near): the worst spot of the
    # 9 Dec security fix (chunk sizes no longer follow the TLS rate). q0 stays in |0>: with q0 excited the
    # transition is detuned by χ (a flux-made conditional collision, a documented convention difference).
    out["B_tls_parked"] = ("B", [pulse(1, 0.5), flux_to(2, tls), pulse(2, f=tls), idle(2000.0),
                                 {"op": "set_flux", "qubit": 2, "flux": 0.0}])  # fmt: skip
    out["B_swap_34"] = ("B", [pulse(2), flux_to(2, f[1]), idle(1 / (4 * 0.00177)),
                              {"op": "set_flux", "qubit": 2, "flux": 0.0}, idle(50.0)])  # fmt: skip
    out["B_cz_chain"] = ("B", [pulse(0, 0.5), pulse(1, 0.5), cz(0, 1), pulse(2, 0.5), cz(1, 2, 120.0),
                               pulse(1, 0.5, ph=1.0), idle(300.0)])  # fmt: skip
    # C: q2 (clean) – q0 (hub) – q1 (memory host)
    p, pulse, flux_to = tools(PIECES["C"])
    f = [q.f_max_ghz for q in p.qubits]
    out["C_ghz3"] = ("C", [pulse(1, 0.5, ph=math.pi / 2), pulse(0, 0.5, ph=math.pi / 2), cz(1, 0),
                           pulse(0, 0.5, ph=-math.pi / 2), pulse(2, 0.5, ph=math.pi / 2), cz(1, 2),
                           pulse(2, 0.5, ph=-math.pi / 2)])  # fmt: skip
    out["C_swap_hub"] = ("C", [pulse(1), flux_to(1, f[0]), idle(1 / (8 * 0.00177)),
                               {"op": "set_flux", "qubit": 1, "flux": 0.0}])  # fmt: skip
    return out


CASES = cases()


@pytest.mark.parametrize("name", list(CASES))
def test_challenge_pieces_match_independent_reference(name):
    chip_name, ops = CASES[name]
    chip = PIECES[chip_name]
    err = dist(
        run_operations(BaseParams.model_validate(chip), ops).rho,
        reference_density_matrix_laws(chip, ops),
    )
    assert err < 2e-3, err


def random_ops(chip: dict, rng: np.random.Generator, n_ops: int = 8) -> list[dict]:
    """Pulses near each qubit's lines (f, f + α, f + χ for blockade members), CZs on any pair, idles. No flux."""
    p, pulse, _ = tools(chip)
    chis = {q: [c for a, b, c in chip["blockade"] if q in (a, b)] for q in range(3)}
    ops = []
    for _ in range(n_ops):
        kind = rng.choice(["pulse", "pulse", "pulse", "cz", "idle"])
        if kind == "pulse":
            q = int(rng.integers(3))
            shift = float(rng.choice([0.0, p.qubits[q].alpha_ghz, *chis[q]]))
            ops.append(pulse(q, float(rng.uniform(0.3, 1.1)), f=p.qubits[q].f_max_ghz + shift,
                             T=float(rng.choice([20.0, 40.0])), ph=float(rng.uniform(0, 2 * math.pi))))  # fmt: skip
        elif kind == "cz":
            a, b = (int(x) for x in rng.choice(3, 2, replace=False))
            ops.append(cz(a, b, float(rng.choice([80.0, 200.0]))))
        else:
            ops.append(idle(float(rng.uniform(10, 400))))
    return ops


@pytest.mark.parametrize("seed", range(2))
@pytest.mark.parametrize("chip_name", list(PIECES))
def test_random_circuits_on_challenge_pieces_match_reference(chip_name, seed):
    chip = PIECES[chip_name]
    ops = random_ops(chip, np.random.default_rng(1000 * ord(chip_name) + seed))
    err = dist(
        run_operations(BaseParams.model_validate(chip), ops).rho,
        reference_density_matrix_laws(chip, ops),
    )
    assert err < 2e-3, (err, ops)
