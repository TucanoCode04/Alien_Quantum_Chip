"""M4: the memory law (spec §5.2, Notes §14.2).

A hidden two-level mode g sits on a host qubit. Every pulse on the host excites g with probability
ε = 1 − exp(−κ|A|T) (incoherently, at the end of the pulse); while g is excited the host's frequency is higher by
χ_g; g decays with its own T1.

  * BRUTE FORCE: g written out as a real two-level system (ρ of the qubits ⊗ g), the Lindblad equation integrated
    with solve_ivp (χ_g n_host n_g in H, √γ_g σ_− as a jump), the pump as a Kraus map at each host pulse's end.
    Independent of the engine's two-branch representation and of its exact decay formula.
  * SIGNATURE tests: repeated identical pulses stop adding up; the memory fades over an idle; a Ramsey after a
    few pulses shows the host's shift; no host pulse = no effect.
"""

import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from qhack.physics.engine import _envelope, run_operations
from qhack.physics.params import BaseParams

TWO_PI = 2 * math.pi


def chip(n=1, chi_g=0.006, kappa=0.016, t1_g=3.0, t1=None, t2=None, blockade=(), host=0):
    base = [(5.2359, -0.211, 0.40, 0.052), (5.5874, -0.198, 0.33, 0.067)]
    qubits = [
        {"f_max_ghz": f, "alpha_ghz": a, "asym": d, "drive_ghz_per_au": k, "t1_us": t1, "t2_us": t2}
        for f, a, d, k in base[:n]
    ]
    return BaseParams.model_validate(
        {
            "qubits": qubits,
            "cz_pairs": [],
            "blockade": [list(x) for x in blockade],
            "memory": {"host": host, "chi_ghz": chi_g, "absorb_per_au_ns": kappa, "t1_us": t1_g},
        }
    )


def pulse(q, amp, f, T=40.0, phase=0.0, drag=0.0):
    return {"op": "pulse", "qubit": q, "amplitude": amp, "frequency_ghz": f, "duration_ns": T,
            "phase_rad": phase, "drag": drag}  # fmt: skip


def idle(t):
    return {"op": "idle", "duration_ns": t}


def pi_amp(p, q, T=40.0):
    return 1 / (2 * 0.535335 * T * p.qubits[q].drive_ghz_per_au)


# ------------------------------------------------------------------ brute-force reference


def brute_force(p: BaseParams, ops: list[dict]) -> np.ndarray:
    """ρ of the qubits after the circuit (g traced out), with g as an explicit two-level factor (last)."""
    n, lv = p.n_qubits, p.n_levels
    mem = p.memory
    b1 = np.diag(np.sqrt(np.arange(1, lv)), 1).astype(complex)
    dims = [lv] * n + [2]

    def op_on(o, q):
        out = np.eye(1)
        for i, d in enumerate(dims):
            out = np.kron(out, o if i == q else np.eye(d))
        return out

    b = [op_on(b1, q) for q in range(n)]
    num = [x.conj().T @ x for x in b]
    sm = op_on(np.array([[0, 1], [0, 0]], complex), n)  # σ_− of g
    ng = sm.conj().T @ sm
    dim = lv**n * 2
    jumps = []
    for q, qp in enumerate(p.qubits):
        if qp.gamma1:
            jumps.append(math.sqrt(qp.gamma1) * b[q])
        if qp.gamma_phi:
            jumps.append(math.sqrt(2 * qp.gamma_phi) * num[q])
    if mem.gamma:
        jumps.append(math.sqrt(mem.gamma) * sm)
    h0 = TWO_PI * mem.chi_ghz * num[mem.host] @ ng
    for q, qp in enumerate(p.qubits):
        h0 = h0 + TWO_PI * qp.alpha_ghz / 2 * (num[q] @ num[q] - num[q])  # flux 0: no detuning
    for i, j, ghz in p.blockade:
        h0 = h0 + TWO_PI * ghz * num[i] @ num[j]
    rho = np.zeros((dim, dim), complex)
    rho[0, 0] = 1
    t = 0.0

    def evolve(rho, t0, t1, drive=None):
        def rhs(tt, y):
            r = y.reshape(dim, dim)
            h = h0.copy()
            if drive:
                k, amp, dur, delta, phase, drag = drive
                g, gd = _envelope(np.array([tt - t0]), dur)
                e = amp * (g[0] + 1j * drag * gd[0])
                term = 0.5 * e * np.exp(-1j * (delta * tt - phase)) * b[k].conj().T
                h = h + term + term.conj().T
            out = -1j * (h @ r - r @ h)
            for L in jumps:
                ld = L.conj().T @ L
                out += L @ r @ L.conj().T - 0.5 * (ld @ r + r @ ld)
            return out.ravel()

        sol = solve_ivp(rhs, (t0, t1), rho.ravel(), method="DOP853", rtol=1e-10, atol=1e-12)
        return sol.y[:, -1].reshape(dim, dim)

    for op in ops:
        if op["op"] == "idle":
            rho = evolve(rho, t, t + op["duration_ns"])
            t += op["duration_ns"]
        else:
            k, dur = op["qubit"], op["duration_ns"]
            qp = p.qubits[k]
            drive = (
                k,
                TWO_PI * qp.drive_ghz_per_au * op["amplitude"],
                dur,
                TWO_PI * (op["frequency_ghz"] - qp.f_max_ghz),
                op.get("phase_rad", 0.0),
                op.get("drag", 0.0),
            )
            rho = evolve(rho, t, t + dur, drive)
            t += dur
            if k == mem.host:  # the pump: g 0 → 1 with probability ε (Kraus map)
                eps = mem.absorb(op["amplitude"], dur)
                k0 = op_on(np.diag([math.sqrt(1 - eps), 1.0]).astype(complex), n)
                k1 = op_on(np.array([[0, 0], [math.sqrt(eps), 0]], complex), n)
                rho = k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T
    r = rho.reshape(lv**n, 2, lv**n, 2)
    return np.einsum("agbg->ab", r)  # trace out g


def dist(a, b):
    return 0.5 * np.abs(np.linalg.eigvalsh(a - b)).sum()


CASES = {
    # three π-pulses in a row: the 2nd and 3rd see the host partly shifted
    "three pi": lambda p: [pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz)] * 3,
    # π/2, long idle (the coherence in branch 1 rotates at χ_g while g decays), π/2
    "ramsey": lambda p: [
        pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz),
        pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz),
        idle(700.0),
        pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz, phase=0.3),
    ],
    # strong absorption, short g lifetime: decay during pulses and idles matters
    "fast decay": lambda p: [
        pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz),
        idle(150.0),
        pulse(0, pi_amp(p, 0) / 2, p.qubits[0].f_max_ghz + 0.006),
        idle(90.0),
        pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz),
    ],
}


@pytest.mark.parametrize("name", list(CASES))
def test_memory_matches_brute_force(name):
    kw = {"t1": 20.0, "t2": 15.0}
    if name == "fast decay":
        kw |= {"kappa": 0.05, "t1_g": 0.2, "chi_g": 0.02}
    p = chip(**kw)
    ops = CASES[name](p)
    d = dist(run_operations(p, ops).rho, brute_force(p, ops))
    assert d < 2e-3, d


def test_memory_with_blockade_and_two_qubits_matches_brute_force():
    """The host has a blockade partner; pulses on both; the non-host pulse must not pump g."""
    p = chip(n=2, t1=20.0, t2=15.0, blockade=[(0, 1, 0.03)], kappa=0.03, t1_g=1.0)
    f0, f1 = p.qubits[0].f_max_ghz, p.qubits[1].f_max_ghz
    ops = [
        pulse(0, pi_amp(p, 0), f0),
        pulse(1, pi_amp(p, 1) / 2, f1),
        idle(200.0),
        pulse(0, pi_amp(p, 0), f0 + 0.03),
        pulse(1, pi_amp(p, 1), f1 + 0.03),
    ]
    d = dist(run_operations(p, ops).rho, brute_force(p, ops))
    assert d < 3e-3, d


# ------------------------------------------------------------------ signatures


def p1(p, ops, q=0):
    rho = run_operations(p, ops).rho
    lv, n = p.n_levels, p.n_qubits
    r = np.moveaxis(rho.reshape((lv,) * (2 * n)), (q, n + q), (0, 1))
    r = r.reshape(lv, lv, lv ** (n - 1), lv ** (n - 1))
    return float(np.real(np.einsum("aaii->a", r)[1]))


def test_repeated_pulses_stop_adding_up():
    """Four π/2-pulses should give |0> → |1> → |0> ... (2 π/2 = π); with memory the later ones are detuned."""
    p, p_off = chip(), chip(kappa=0.0)
    f, a = p.qubits[0].f_max_ghz, pi_amp(p, 0) / 2
    for k in (2, 4):
        ops = [pulse(0, a, f)] * k
        clean, mem = p1(p_off, ops), p1(p, ops)
        assert abs(clean - (1.0 if k == 2 else 0.0)) < 0.01
        assert abs(mem - clean) > 0.005, (k, mem, clean)  # visible, but looks like "miscalibration"


def test_memory_fades_over_an_idle():
    """Pump g with strong pulses far off the host's line (any frequency pumps g, the host stays in |0>); a
    Ramsey on the host right away is shifted, after 5 T1_g it is back to the unpumped result."""
    p = chip(t1_g=0.5)
    f, a = p.qubits[0].f_max_ghz, pi_amp(p, 0)
    pump = [pulse(0, 1.0, f + 0.5, T=100.0)] * 2  # ε = 0.8 each; 500 MHz off: no host excitation
    probe = [pulse(0, a / 2, f), idle(40.0), pulse(0, a / 2, f)]  # resonant Ramsey

    def ramsey_p1(wait):
        return p1(p, pump + [idle(wait)] + probe)

    baseline = p1(p, probe)
    assert p1(p, pump) < 1e-3  # the pump pulses do not touch the host
    assert baseline - ramsey_p1(0.0) > 0.1  # host shifted by 6 MHz while g is excited
    assert abs(ramsey_p1(2500.0) - baseline) < 5e-3  # faded


def test_no_host_pulse_no_memory():
    p = chip(n=2, host=1)
    st = run_operations(p, [pulse(0, pi_amp(p, 0), p.qubits[0].f_max_ghz)] * 3)
    assert st._br[1] is None


def test_branch_weights():
    """After k host pulses with no decay, the weight of branch 1 is 1 − (1 − ε)^k."""
    p = chip(t1_g=None)
    f, a = p.qubits[0].f_max_ghz, pi_amp(p, 0)
    eps = p.memory.absorb(a, 40.0)
    st = run_operations(p, [pulse(0, a, f)] * 3)
    w1 = np.trace(st._br[1]).real
    assert abs(w1 - (1 - (1 - eps) ** 3)) < 1e-12
    assert abs(np.trace(st.rho).real - 1) < 1e-12


def test_zero_shift_equals_no_memory_on_the_dev_device():
    """χ_g = 0: both branches evolve identically, so ρ must equal the engine without memory, exactly. Exercises
    every branch path on the dev device (blockade, exchange, a near-resonant swap with kicks, CZ, flux)."""
    import pathlib

    import yaml
    from scipy.optimize import brentq

    path = (
        pathlib.Path(__file__).resolve().parents[2] / "device_configs" / "physics_dev_device.yaml"
    )
    hidden = yaml.safe_load(path.read_text(encoding="utf-8"))["hidden"]
    hidden["memory"] = {"host": 4, "chi_ghz": 0.0, "absorb_per_au_ns": 0.02, "t1_us": 2.0}
    p_mem = BaseParams.model_validate(hidden)
    p_off = BaseParams.model_validate({**hidden, "memory": None})
    q4, q1 = (
        p_mem.qubits[4],
        p_mem.qubits[1],
    )  # coupled pair (4, 1); q1 is higher: tune it down onto q4
    flux = brentq(lambda x: q1.frequency_ghz(x) - q4.f_max_ghz, 0.0, 0.5)
    ops = [
        pulse(4, pi_amp(p_mem, 4), q4.f_max_ghz),
        pulse(2, pi_amp(p_mem, 2) / 2, p_mem.qubits[2].f_max_ghz),
        {"op": "set_flux", "qubit": 1, "flux": flux},
        idle(70.0),  # near-resonant swap: exchange kicks in both branches
        pulse(4, pi_amp(p_mem, 4) / 2, q4.f_max_ghz),  # pulse with the near pair in the block
        {"op": "set_flux", "qubit": 1, "flux": 0.0},
        {"op": "cz", "qubits": [2, 4]},
        pulse(3, pi_amp(p_mem, 3), p_mem.qubits[3].f_max_ghz),
    ]
    st = run_operations(p_mem, ops)
    assert st._br[1] is not None and np.trace(st._br[1]).real > 0.1
    assert np.abs(st.rho - run_operations(p_off, ops).rho).max() < 1e-10
